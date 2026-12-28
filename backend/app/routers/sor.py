# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Reading and verifying the open project's audit ledger (services/sor_ledger.py). Nothing here writes to it."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional, TypedDict

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current
from ..enums import Role, SorActorType, SorCategory
from ..models import SorAuditEvent, SorAuditEventRow
from ..services import sor_ledger

router = APIRouter(route_class=DeclaredRoute)

ADMIN_ONLY_ENTITIES = ("api_key", "credential", "source")  # a viewer may not list these, so sees no state of theirs here


class SorEventList(TypedDict):
    events: list[SorAuditEventRow]
    total: int
    chain_head_seq: int
    chain_head_hash: str


class SorSummary(TypedDict):
    total_events: int
    by_category: dict[str, int]
    active_actors_7d: int
    sign_ins_7d: int
    config_changes_7d: int
    last_sign_in_at: Optional[str]
    chain_head_seq: int
    chain_head_hash: str


def _utc(at: datetime) -> datetime:
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def _like(value: str) -> str:
    escaped = value.replace("\x00", "").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


@router.get("/sor/events")
def list_events(category: Optional[SorCategory] = None, action: Optional[str] = None, actor: Optional[str] = None,
                entity_type: Optional[str] = None, q: Optional[str] = None, since: Optional[datetime] = None,
                until: Optional[datetime] = None, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0, le=10**12),
                p: Principal = Depends(current), db: Session = Depends(get_db)) -> SorEventList:
    """Newest first. `actor` matches an email or an id, `q` the summary, names, ids and action."""
    e = SorAuditEvent
    where = [e.project_id == p.project_id]
    if category:
        where.append(e.category == category)
    if action:
        where.append(e.action == action.replace("\x00", ""))
    if actor:
        where.append(or_(e.actor_email.ilike(_like(actor)), e.actor_id.ilike(_like(actor))))
    if entity_type:
        where.append(e.entity_type == entity_type.replace("\x00", ""))
    if q:
        where.append(or_(*(column.ilike(_like(q)) for column in (e.summary, e.entity_name, e.entity_id, e.action, e.actor_email))))
    if since:
        where.append(e.occurred_at >= _utc(since))
    if until:
        where.append(e.occurred_at <= _utc(until))
    total = db.scalar(select(func.count()).select_from(e).where(*where)) or 0
    rows = db.scalars(select(e).where(*where).order_by(e.seq.desc()).limit(limit).offset(offset))
    events = [row.as_dict() for row in rows]
    if p.role == Role.VIEWER:
        for event in events:
            if event["entity_type"] in ADMIN_ONLY_ENTITIES:
                event["before_state"] = event["after_state"] = None
    seq, newest = sor_ledger.head(db, p.project_id)
    return {"events": events, "total": total, "chain_head_seq": seq, "chain_head_hash": newest}


@router.get("/sor/summary")
def summary(p: Principal = Depends(current), db: Session = Depends(get_db)) -> SorSummary:
    e = SorAuditEvent
    mine = e.project_id == p.project_id
    recent = e.occurred_at >= datetime.now(timezone.utc) - timedelta(days=7)
    by_category = {str(c): 0 for c in SorCategory}
    for category, count in db.execute(select(e.category, func.count()).where(mine).group_by(e.category)):
        by_category[str(category)] = count
    actors = select(e.actor_type, e.actor_id).where(mine, recent, e.actor_type != SorActorType.SYSTEM).distinct().subquery()
    sign_in = e.action == "auth.sign_in"
    last = db.scalar(select(func.max(e.occurred_at)).where(mine, sign_in))
    seq, newest = sor_ledger.head(db, p.project_id)
    return {
        "total_events": sum(by_category.values()),
        "by_category": by_category,
        "active_actors_7d": db.scalar(select(func.count()).select_from(actors)) or 0,
        "sign_ins_7d": db.scalar(select(func.count()).select_from(e).where(mine, recent, sign_in)) or 0,
        "config_changes_7d": db.scalar(select(func.count()).select_from(e).where(mine, recent, e.category == SorCategory.CONFIGURATION)) or 0,
        "last_sign_in_at": last.isoformat() if last else None,
        "chain_head_seq": seq,
        "chain_head_hash": newest,
    }


@router.post("/sor/verify")
def verify(p: Principal = Depends(current), db: Session = Depends(get_db)) -> sor_ledger.Verification:
    return sor_ledger.verify_chain(db, p.project_id)
