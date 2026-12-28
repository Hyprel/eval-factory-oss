# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The loop console: every failed production conversation and how far its fix has come."""
from __future__ import annotations

from typing import NotRequired, Optional, TypedDict, Unpack

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import loop_ledger, windows
from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current
from ..models import CallLog
from ..simulation import production

router = APIRouter(route_class=DeclaredRoute)


class FactsOptions(TypedDict, total=False):
    """What `loop_ledger.Facts` takes besides the project, the agent and the window."""

    limit: Optional[int]
    call_id: int


def _facts(db: Session, p: Principal, agent_id: Optional[int], window: Optional[windows.Window] = None, **kw: Unpack[FactsOptions]) -> loop_ledger.Facts:
    # read-only: released issues move on after each scored conversation and in the periodic sweep
    # (loop_stages.sweep), never because someone opened a page. The pages read the newest loop_ledger.LIMIT failing
    # conversations; only the summary passes limit=None
    return loop_ledger.Facts(db, p.project_id, agent_id, window=window, **kw)


class LoopAgentCount(TypedDict):
    id: int
    name: str
    total: int
    closed: int


# the period the conversation counts cover: the tiles' window, or any date (`days` and `from` and `to` are null then)
LoopWindow = TypedDict("LoopWindow", {"days": Optional[int], "tz": str, "from": Optional[str], "to": Optional[str],
                                      "previous_from": NotRequired[str], "previous_to": NotRequired[str], "all_time": bool, "failed_no_agent": int})


class LoopSummary(loop_ledger.LedgerSummary):
    agents: list[LoopAgentCount]
    issues: loop_ledger.LedgerIssueSummary
    window: LoopWindow


@router.get("/loop/summary")
def loop_summary(agent_id: Optional[int] = None, days: Optional[int] = Query(default=None, ge=1, le=windows.MAX_DAYS),
                 p: Principal = Depends(current), db: Session = Depends(get_db)) -> LoopSummary:
    """How many observations have reached each milestone, for the project or one agent. With `days`, the failing
    conversations of the same window as Overview's tiles (windows.py), else of any date; `window` says which. Every one
    is counted (no cap). Root-cause (issue) counts are all time either way (`issues.window`)."""
    win = windows.for_project(p.project, days) if days else None
    facts = _facts(db, p, agent_id, win, limit=None)
    items = [loop_ledger.item(facts, c) for c in facts.calls]
    by_agent: dict[Optional[int], list[loop_ledger.LedgerItem]] = {}
    for it in items:
        by_agent.setdefault(it["agent_id"], []).append(it)
    # failing production conversations of the same window with no agent: on the tile, never in the loop
    no_agent = select(func.count(CallLog.id)).where(CallLog.project_id == p.project_id, CallLog.agent_id.is_(None), CallLog.success.is_(False), production())
    if win:
        no_agent = no_agent.where(win.current(CallLog.started_at.expression))
    failed_no_agent = 0 if agent_id else int(db.scalar(no_agent) or 0)
    window: LoopWindow = (
        {**win.describe(), "all_time": False, "failed_no_agent": failed_no_agent} if win
        else {"days": None, "tz": windows.project_tz(p.project), "from": None, "to": None, "all_time": True, "failed_no_agent": failed_no_agent})
    return {
        **loop_ledger.summary(items),
        "agents": [{"id": aid, "name": facts.agents[aid].name, "total": len(rows), "closed": sum(1 for r in rows if r["position"] == "closed")} for aid, rows in by_agent.items() if aid in facts.agents],
        # the headline counts issues (confirmed observations), not conversations
        "issues": loop_ledger.issue_summary(facts),
        "window": window,
    }


class LoopIssueList(TypedDict):
    items: list[loop_ledger.LedgerIssue]
    total: int
    verify_min: int


@router.get("/loop/issues")
def loop_issues(
    agent_id: Optional[int] = None,
    status: Optional[str] = Query(default=None, description="Where the issue stands: escalated, back, open, fix, uat, ready, confirming or closed"),
    q: Optional[str] = None,
    p: Principal = Depends(current),
    db: Session = Depends(get_db),
) -> LoopIssueList:
    """Every issue: needs a person first, then in progress, then closed, each with its five milestones."""
    facts = _facts(db, p, agent_id)
    rows = loop_ledger.issue_rows(facts)
    if status:
        rows = [r for r in rows if r["state"] == status]
    if q and q.strip():
        needle = q.strip().lower()
        rows = [r for r in rows if needle in " ".join([r["title"], r["agent_name"], r["metric_name"], *(c["external_id"] for c in r["calls"])]).lower()]
    return {"items": rows, "total": len(rows), "verify_min": loop_ledger.loop_stages.VERIFY_MIN}


@router.get("/loop/issues/{issue_id}")
def loop_issue(issue_id: int, limit: int = Query(default=60, ge=1, le=1000), p: Principal = Depends(current),
               db: Session = Depends(get_db)) -> loop_ledger.LedgerDossier:
    """One root cause in full: the conversations grouped under it, every fix attempt and where it stopped, the live checks."""
    facts = _facts(db, p, None)
    issue = next((i for i in facts.issues if i.id == issue_id), None)
    if issue is None:
        raise HTTPException(404, "Root cause not found")
    return loop_ledger.issue_dossier(facts, issue, limit)


class LedgerItemList(TypedDict):
    items: list[loop_ledger.LedgerItem]
    total: int


@router.get("/loop/items")
def loop_items(
    agent_id: Optional[int] = None,
    milestone: Optional[str] = Query(default=None, description="Where the observation sits: flagged, rca, replay, released, confirmed, closed or escalated"),
    status: Optional[str] = Query(default=None, description="Status of that milestone, e.g. failed or in_progress"),
    q: Optional[str] = None,
    limit: int = Query(default=200, ge=1, le=300),
    p: Principal = Depends(current),
    db: Session = Depends(get_db),
) -> LedgerItemList:
    """Observations, newest first, each with its five computed milestones."""
    facts = _facts(db, p, agent_id)
    items = [loop_ledger.item(facts, c) for c in facts.calls]
    filtered = bool(milestone or status or (q and q.strip()))
    if milestone:
        items = [it for it in items if it["position"] == milestone]
    if status:
        items = [it for it in items if any(s["status"] == status and (not milestone or milestone in ("closed", "escalated") or s["key"] == milestone) for s in it["progress"])]
    if q and q.strip():
        needle = q.strip().lower()
        items = [it for it in items if needle in " ".join([it["external_id"] or "", it["agent_name"], *it["failed_metrics"], *(i["title"] for i in it["issues"])]).lower()]
    if filtered:
        total = len(items)
    else:  # the list reads the newest loop_ledger.LIMIT; the count is every failing conversation in scope
        ids = list(facts.agents)
        total = int(db.scalar(select(func.count(CallLog.id)).where(
            CallLog.project_id == p.project_id, CallLog.agent_id.in_(ids), CallLog.success.is_(False), production()))) if ids else 0
        total = max(total, len(items))  # cited failing conversations are already in `items`
    return {"items": items[:limit], "total": total}


@router.get("/loop/items/{call_id}")
def loop_item(call_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> loop_ledger.LedgerDetail:
    call = db.get(CallLog, call_id)
    if call is None or call.project_id != p.project_id:
        raise HTTPException(404, "Conversation not found")
    facts = _facts(db, p, call.agent_id, call_id=call.id)
    if call.id not in {c.id for c in facts.calls + facts.cited}:  # a cited conversation that passes now still opens from its issue
        raise HTTPException(404, "This conversation is not in the loop: no eval failed it")
    return loop_ledger.detail(facts, call)
