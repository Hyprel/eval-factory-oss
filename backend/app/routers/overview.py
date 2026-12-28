# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The home page's voice band: production calls that have a recording, and how fast the agent answered on them."""
from __future__ import annotations

from datetime import datetime
from typing import Optional, TypedDict, Union

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import windows
from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current
from ..models import Agent, CallLog, Metric
from ..simulation import production
from ..services import alerts as alert_service
from ..services import scores as score_store
from ..services.health import Health
from ..services.recording import _has_recording, _stored_missing

router = APIRouter(route_class=DeclaredRoute)


def _pct(ordered: list[int], p: float) -> int:
    return ordered[min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))]


def _recorded():
    """SQL: the same rule as `_has_recording` (a stored copy, a platform link, or ElevenLabs audio)."""
    return ((CallLog.recording_path != "") | (CallLog.recording_url != "")
            | ((CallLog.source == "elevenlabs") & CallLog.call_metadata["has_audio"].as_boolean().is_(True)))


class VoiceLatency(TypedDict):
    avg_ms: Optional[int]
    p95_ms: Optional[int]
    turns: int


class VoiceCall(TypedDict):
    id: int
    agent_id: Optional[int]
    agent_name: str
    at: Union[datetime, str]  # the call's start as the platform gave it (a datetime, written as ISO text), else when it was stored
    duration_s: float
    success: Optional[bool]
    unscored: int
    source: str
    recording_missing: bool  # the stored file is gone and the platform cannot give it again: nothing to listen to


class VoiceAgent(TypedDict):
    id: int
    name: str


class OverviewMetric(TypedDict):
    metric_id: int
    name: str
    health: Optional[Health]  # the same object /metrics, /monitor and /alerts give; null for an informational metric


class VoiceOverview(TypedDict):
    days: int
    range: windows.WindowRange
    calls: int
    recorded_ever: bool  # has the project ever had a recorded production call (any date)? None ever: the card is hidden
    passed: int
    failed: int
    incomplete: int
    latency: VoiceLatency
    recent: list[VoiceCall]
    voice_agent: Optional[VoiceAgent]  # the first agent that can be phoned for a test call
    deciding_metrics: int  # 0: no conversation has an outcome
    metrics: list[OverviewMetric]


@router.get("/overview/voice")
def voice(days: int = Query(default=30, ge=1, le=windows.MAX_DAYS), recent: int = 3, p: Principal = Depends(current), db: Session = Depends(get_db)) -> VoiceOverview:
    """Voice conversations in the same window the Overview uses. UAT calls go to a copy of the agent and are left out."""
    win = windows.for_project(p.project, days)
    days, started = win.days, CallLog.started_at.expression  # the time the Overview's tiles go by
    # a recording needs audio somewhere: a URL, a stored file, or ElevenLabs audio; narrow in SQL, then apply the exact rule
    maybe = (CallLog.recording_url != "") | (CallLog.recording_path != "") | (CallLog.source == "elevenlabs")
    rows = db.scalars(select(CallLog).where(CallLog.project_id == p.project_id, win.current(started), production(), maybe)
                      .order_by(windows.stamp().desc(), CallLog.id.desc())).all()
    calls = [c for c in rows if _has_recording(c)]
    # has the project ever had a recorded production call? None ever: the page hides the card instead of an empty one
    recorded_ever = bool(calls) or db.execute(
        select(CallLog.id).where(CallLog.project_id == p.project_id, production(), _recorded()).limit(1)).first() is not None
    agents = db.scalars(select(Agent).where(Agent.project_id == p.project_id).order_by(Agent.id)).all()
    names = {a.id: a.name for a in agents}

    # every agent turn counts once, so a long call weighs more than a short one
    turns: list[int] = []
    for c in calls:
        lat = c.latency or {}
        if lat.get("turn_ms"):
            turns += [int(v) for v in lat["turn_ms"]]
        elif lat.get("avg_ms") is not None:
            turns.append(int(lat["avg_ms"]))
    ordered = sorted(turns)
    # the test-call button goes to the agent that took the latest voice call, else the first one that can be phoned
    phoneable = [a for a in agents if a.provider == "elevenlabs" and (a.provider_config or {}).get("agent_id")]
    latest = calls[0].agent_id if calls else None
    phone = next((a for a in phoneable if a.id == latest), phoneable[0] if phoneable else None)
    metrics = db.scalars(select(Metric).where(Metric.project_id == p.project_id, Metric.archived_at.is_(None)).order_by(Metric.id)).all()
    health_of = alert_service.metric_health(db, p.project_id, metrics, win.start)
    return {
        "days": days,
        "range": win.describe(),
        "calls": len(calls),
        "recorded_ever": recorded_ever,
        "passed": sum(1 for c in calls if c.success is True),
        "failed": sum(1 for c in calls if c.success is False),
        "incomplete": sum(1 for c in calls if c.success is None and (c.unscored or 0) > 0),
        "latency": {"avg_ms": round(sum(ordered) / len(ordered)) if ordered else None, "p95_ms": _pct(ordered, 0.95) if ordered else None, "turns": len(ordered)},
        "recent": [
            {"id": c.id, "agent_id": c.agent_id, "agent_name": names.get(c.agent_id, ""), "at": c.call_started_at or c.created_at.isoformat(),
             "duration_s": c.duration_s, "success": c.success, "unscored": c.unscored or 0, "source": c.source,
             "recording_missing": _stored_missing(c)}  # one existence check each, for the few calls listed only
            for c in calls[: max(0, min(recent, 20))]
        ],
        "voice_agent": {"id": phone.id, "name": phone.name} if phone else None,
        "deciding_metrics": score_store.deciding_count(db, p.project_id),
        "metrics": [{"metric_id": m.id, "name": m.name, "health": health_of[m.id]} for m in metrics],
    }
