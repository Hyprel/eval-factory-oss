# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The Observability page's system log: the project's actions, jobs and logged warnings and errors (activity.py),
from our own `activity` table. Admins see their project's rows; viewers have no logs (permissions.py).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Optional, TypedDict

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current
from ..models import Activity, ActivityRow, ModelUse
from ..enums import ActivityKind, ActivityLevel, ActivityStatus

router = APIRouter(route_class=DeclaredRoute)


class LogRow(ActivityRow):
    started_by: Optional[str]  # the action that started this job, by name


class LogPage(TypedDict):
    items: list[LogRow]
    next_before_id: Optional[int]


class LogByName(TypedDict):
    name: str
    kind: ActivityKind
    count: int
    errors: int
    refused: int
    error_rate: float
    p50_ms: Optional[float]
    p95_ms: Optional[float]


class ModelUsed(ModelUse):
    model: str


class LogByModel(ModelUsed):
    error_rate: float


class LogTotals(TypedDict):
    count: int
    errors: int
    error_rate: float
    p95_ms: Optional[float]
    warnings: int
    logged_errors: int


class ObservabilitySummary(TypedDict):
    window_hours: int
    totals: LogTotals
    by_name: list[LogByName]
    by_model: list[LogByModel]


def _pct(durations: list[float], q: float) -> Optional[float]:
    """Nearest-rank percentile of already sorted values."""
    if not durations:
        return None
    return round(durations[max(math.ceil(q * len(durations)) - 1, 0)], 1)


def _rate(errors: int, count: int) -> float:
    return round(errors / count, 4) if count else 0.0


@router.get("/observability/logs")
def list_logs(
    before_id: Optional[int] = None, name: Optional[str] = None, status: Optional[str] = None, kind: Optional[str] = None,
    level: Optional[str] = None, trace_id: Optional[str] = None, limit: int = Query(50, ge=1, le=200),
    p: Principal = Depends(current), db: Session = Depends(get_db),
) -> LogPage:
    """The project's system log (actions, jobs, logged warnings and errors), newest first. Pass the returned
    ``next_before_id`` back as ``before_id`` for the next, older page."""
    q = select(Activity).where(Activity.project_id == p.project_id)
    if before_id:
        q = q.where(Activity.id < before_id)
    if name:
        q = q.where(Activity.name == name)
    if status:
        q = q.where(Activity.status == status)
    if kind:
        q = q.where(Activity.kind == kind)
    if level:
        q = q.where(Activity.level == level)
    if trace_id:
        q = q.where(Activity.trace_id == trace_id)
    rows = db.scalars(q.order_by(Activity.id.desc()).limit(limit + 1)).all()
    more, rows = len(rows) > limit, rows[:limit]
    parents = {r.parent_trace_id for r in rows if r.parent_trace_id}
    names: dict[Optional[str], str] = dict(db.execute(select(Activity.trace_id, Activity.name).where(
        Activity.project_id == p.project_id, Activity.kind != ActivityKind.LOG, Activity.trace_id.in_(parents))).all()) if parents else {}
    items: list[LogRow] = [{**r.as_dict(), "started_by": names.get(r.parent_trace_id)} for r in rows]
    return {"items": items, "next_before_id": rows[-1].id if more else None}


@router.get("/observability/summary")
def summary(hours: int = Query(24, ge=1, le=720), p: Principal = Depends(current), db: Session = Depends(get_db)) -> ObservabilitySummary:
    """Error rate and latency per action/job name and per model over the last `hours`, for the project, plus the
    number of logged warnings and errors. Log rows count only in ``warnings`` and ``logged_errors``."""
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    every = db.scalars(select(Activity).where(Activity.project_id == p.project_id, Activity.started_at >= since)).all()
    rows = [r for r in every if r.kind != ActivityKind.LOG]
    logs = [r for r in every if r.kind == ActivityKind.LOG]
    groups: dict[tuple[str, ActivityKind], list[Activity]] = {}
    models: dict[str, ModelUsed] = {}
    for r in rows:
        groups.setdefault((r.name, r.kind), []).append(r)
        for model, m in (r.models or {}).items():
            agg = models.setdefault(model, {"model": model, "calls": 0, "errors": 0, "tokens": 0})
            agg["calls"] += m.get("calls", 0)
            agg["errors"] += m.get("errors", 0)
            agg["tokens"] += m.get("tokens", 0)
    by_name: list[LogByName] = []
    for (name, kind), group in groups.items():
        durations = sorted(r.duration_ms for r in group)
        errors = sum(r.status == ActivityStatus.ERROR for r in group)
        by_name.append({
            "name": name, "kind": kind, "count": len(group), "errors": errors,
            "refused": sum(r.status == ActivityStatus.REFUSED for r in group), "error_rate": _rate(errors, len(group)),
            "p50_ms": _pct(durations, 0.5), "p95_ms": _pct(durations, 0.95),
        })
    by_name.sort(key=lambda g: (-g["errors"], -g["count"]))
    by_model: list[LogByModel] = [{**m, "error_rate": _rate(m["errors"], m["calls"])} for m in models.values()]
    by_model.sort(key=lambda m: -m["calls"])
    errors = sum(r.status == ActivityStatus.ERROR for r in rows)
    totals: LogTotals = {
        "count": len(rows), "errors": errors,
        "error_rate": _rate(errors, len(rows)), "p95_ms": _pct(sorted(r.duration_ms for r in rows), 0.95),
        "warnings": sum(r.level == ActivityLevel.WARNING for r in logs), "logged_errors": sum(r.level == ActivityLevel.ERROR for r in logs),
    }
    return {"window_hours": hours, "totals": totals, "by_name": by_name, "by_model": by_model}
