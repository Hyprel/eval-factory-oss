# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The conversations list, one conversation, moving and deleting it. Conversations come from Postgres, what was said and
scored from ClickHouse: while that is down these answer 503, never without the texts or the results."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, NotRequired, Optional, TypedDict

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
)
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..services import conversations as conversation_store
from ..services import scores as score_store
from ..services import titles
from .. import (
    analytics_store,
    call_link,
    model_errors,
    simulation,
    windows,
)
from ..call_link import UnscoredMetric
from ..db import get_db, long_list, page_queries
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, current, owned
from ..eval import engine
from ..models import Agent, CallLog, CallLogRow, Feedback, FeedbackRow, Project, Span, TestCheck
from ..enums import CallEnvironment, CallStatus, EvalState, ScoreStatus
from ..services import recording as recording_service
from ..services import deletion, scoring

router = APIRouter(route_class=DeclaredRoute)


_BOOL_TEXT = {"yes": ("true",), "true": ("true",), "no": ("false",), "false": ("false",)}  # breakdowns list a JSON true as yes
SEARCH_DAYS = 31  # how far back words are searched when no date is given


class CallScore(score_store.ScoreView):
    feedback: Optional[FeedbackRow]
    counts: bool
    decides: bool
    not_counted: Optional[str]
    error_kind: Optional[str]


class CallBrief(TypedDict):
    """A conversation in the list: its row without the transcript, and what the list adds to it."""

    id: int
    project_id: int
    agent_id: Optional[int]
    source: str
    external_id: str
    status: CallStatus
    success: Optional[bool]
    unscored: int
    duration_s: float
    ended_reason: str
    recording_url: str
    customer_number: str
    latency: dict[str, Any]
    metadata: dict[str, Any]
    dynamic_variables: dict[str, Any]
    error: str
    environment: Optional[CallEnvironment]
    call_started_at: Optional[str]
    created_at: str
    agent_name: str
    title: str
    title_source: titles.TitleSource
    turns: int
    has_recording: bool
    failed_metrics: list[str]
    metrics_scored: int
    metrics_not_scored: int


class CallPage(TypedDict):
    items: list[CallBrief]
    total: int
    searched_from: NotRequired[str]  # with `q`: what was said is searched from here on (ids and numbers at any time)


class CallDetail(CallLogRow):
    title: str
    title_source: titles.TitleSource
    has_recording: bool
    recording_missing: bool
    scores: list[CallScore]
    span_count: int
    unscored_metrics: list[UnscoredMetric]
    audio_delivery: list[TestCheck]  # what listening to the recording told; never part of the outcome


def _utc(at: datetime) -> datetime:
    """Within what a conversation's start can be: a date far outside asks for the same."""
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    return min(max(at, analytics_store.FIRST_START), analytics_store.LAST_START)


def _scores(db: Session, call: CallLog) -> list[CallScore]:
    """Each metric's newest result up to its live version, with `counts`: whether it counts now, for one that
    doesn't, `not_counted`: a short reason (switched off, another agent's metric ...), and `decides`: whether it can pass or
    fail the conversation (a Deciding metric's, or an expert's review)."""
    rows = score_store.with_counts(db, call)
    labels = {f.metric_id: f.as_dict() for f in db.scalars(select(Feedback).where(Feedback.call_log_id == call.id))}
    ignored = [s["metric_id"] for s, counts, _ in rows if not counts]
    why = score_store.not_counted_labels(db, call, ignored)
    # error_kind: what an errored result's failure was (billing, auth, model ...), for the call page's message
    return [{**s, "feedback": labels.get(s["metric_id"]) if s["metric_id"] else None, "counts": counts, "decides": decides, "not_counted": None if counts else why.get(s["metric_id"]),
             "error_kind": model_errors.score_error_kind(s["metric_type"], s["explanation"]) if s["status"] == ScoreStatus.ERROR else None}
            for s, counts, decides in rows]


def _spoken(db: Session, rows: Sequence[CallLog]) -> tuple[dict[int, int], set[int]]:
    """Per conversation how many turns the agent and the caller spoke, and which conversations have a transcript at all: one
    may hold only a person's turns or tool calls."""
    turns = conversation_store.spoken_turns(rows)
    silent = conversation_store.transcripts_of(db, [c for c in rows if not turns[c.id]])
    return turns, {c.id for c in rows if turns[c.id] or silent[c.id]}


def _titles(db: Session, project: Any, rows: Sequence[CallLog]) -> dict[int, titles.Title]:
    """Each conversation's title, in the project's time zone. One with no summary or intent in its metadata needs what the caller
    said first: that turn alone, for the whole page in one question, never the transcripts and never per row."""
    zone = windows.tz_of(windows.project_tz(project))
    wordless = [c for c in rows if titles.title_from(c.call_metadata, "", windows.when(c), zone)["title_source"] == "time"]
    said = conversation_store.first_customer_turns(wordless) if wordless else {}
    return {c.id: titles.title_from(c.call_metadata, said.get(c.id, ""), windows.when(c), zone) for c in rows}


@router.get("/calls")
def list_calls(agent_id: Optional[str] = None, limit: int = 100, offset: int = 0, paged: bool = False, q: str = "", success: str = "", environment: str = "",
               metric_id: Annotated[Optional[int], Query(ge=1, le=2**31 - 1)] = None, metric_passed: Optional[bool] = None, metric_value: Optional[str] = None,
               meta_key: str = "", meta_value: str = "",
               from_: Optional[datetime] = Query(default=None, alias="from"), to: Optional[datetime] = None,
               days: Optional[int] = Query(default=None, ge=1, le=windows.MAX_DAYS), metric_status: str = "", no_label: bool = False,
               p: Principal = Depends(current), db: Session = Depends(get_db)) -> CallPage | list[CallBrief]:
    """Conversations, newest first. `agent_id` is an agent's id, `all` (or nothing) for every agent, or `none` for the
    conversations linked to no agent. `environment` is `production`, `uat`, `simulation`, or `test` (everything that is not production).
    `days` is the
    same window as /monitor's (1 to 365, in the project's time zone), so a tile's link lists exactly what the tile counts.
    `days`, `from` and `to` go by the first start time a conversation came with, as the dashboards do; the list shows and
    sorts by the corrected one. `q` finds ids and numbers at any time, and words within these dates, or in the last 31
    days without any (`searched_from`).
    `success=scored` is passed or failed. `metric_status` (ok, not_applicable, not_derivable, error) narrows `metric_id` to results of
    that kind. `no_label=true` with `meta_key` (or with a label metric's `metric_id`) lists the conversations a breakdown
    puts under "(no label)"."""
    no_agent = isinstance(agent_id, str) and agent_id.strip().lower() == "none"
    agent_id = None if no_agent else windows.agent_scope(agent_id)  # pyright: ignore[reportAssignmentType]
    stamp = windows.stamp()
    stmt = select(CallLog).where(CallLog.project_id == p.project_id)
    if no_agent:
        stmt = stmt.where(CallLog.agent_id.is_(None))
    since = max((_utc(at) for at in (from_, windows.for_project(p.project, days).start if days else None) if at), default=None)
    until = _utc(to) + timedelta(microseconds=1) if to else None  # `to` itself is included
    if since:
        stmt = stmt.where(CallLog.started_at >= since)
    if until:
        stmt = stmt.where(CallLog.started_at < until)
    if agent_id:
        stmt = stmt.where(CallLog.agent_id == agent_id)
    if environment == CallEnvironment.UAT:
        stmt = stmt.where(CallLog.environment == CallEnvironment.UAT)
    elif environment == CallEnvironment.PRODUCTION:  # customer traffic: not UAT calls, not the loop's simulated checks
        stmt = stmt.where(simulation.production())
    elif environment == CallEnvironment.SIMULATION:
        stmt = stmt.where(CallLog.environment == simulation.SIMULATION)
    elif environment == "test":  # everything that is not production
        stmt = stmt.where(~simulation.production())
    if success in ("true", "false"):
        stmt = stmt.where(CallLog.success.is_(success == "true"))
    elif success == "scored":  # passed or failed: what the Scored tile counts
        stmt = stmt.where(CallLog.success.is_not(None))
    elif success == "incomplete":  # a metric with a pass rule could not be scored, and none failed
        stmt = stmt.where(CallLog.success.is_(None), CallLog.unscored > 0)
    elif success == "none":  # not those in progress: their rows read Waiting, Transcribing or Scoring
        stmt = stmt.where(CallLog.success.is_(None), func.coalesce(CallLog.unscored, 0) == 0,
                          CallLog.status.not_in((CallStatus.RECEIVED, CallStatus.TRANSCRIBING, CallStatus.EVALUATING)))
    with analytics_store.page(), page_queries(db):
        searched_from = None
        if q.strip():
            now = datetime.now(timezone.utc)
            searched_from = since or min(until or now, now) - timedelta(days=SEARCH_DAYS)
            # the text as typed: % and _ are not wildcards
            like = "%" + q.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            stmt = stmt.where(CallLog.external_id.ilike(like, escape="\\") | CallLog.customer_number.ilike(like, escape="\\")
                              | conversation_store.about(q, searched_from, until, p.project_id))
        if metric_id and no_label:
            # a label metric's "(no label)" row: no completed result with a value for it (as /monitor's breakdown reads them)
            stmt = stmt.where(~score_store.calls_with_result(db, p.project_id, metric_id, has_value=True, start=since, end=until))
        elif metric_id:
            stmt = stmt.where(score_store.calls_with_result(
                db, p.project_id, metric_id, passed=metric_passed, value=metric_value, start=since, end=until,
                status=metric_status if metric_status in (*ScoreStatus, EvalState.NOT_DERIVABLE) else None))
        from .monitor import usable_meta_key  # the rule /monitor's breakdowns use; imported here as check_alerts is

        if meta_key and not usable_meta_key(meta_key):
            # a key /calls cannot filter on is refused, never dropped: a dropped filter lists every conversation
            raise HTTPException(422, "meta_key must be 1 to 80 letters, digits, spaces, dots, dashes or underscores.")
        if meta_key:
            # the values /monitor's breakdown counts: a string of 1 to 60 characters, or true/false (listed as yes/no)
            kind = func.json_typeof(CallLog.call_metadata[meta_key])
            text_ = CallLog.call_metadata[meta_key].as_string()
            is_label = ((kind == "string") & (func.length(text_).between(1, 60))) | (kind == "boolean")
            if no_label:
                stmt = stmt.where(~func.coalesce(is_label, False))
            else:
                as_bool = _BOOL_TEXT.get(meta_value.lower(), ())
                stmt = stmt.where(((kind == "string") & (text_ == meta_value) & (func.length(text_) <= 60))
                                  | ((kind == "boolean") & text_.in_(as_bool or ("-",))))
        with long_list(db):  # the ids a metric or a search found
            total = db.scalar(select(func.count()).select_from(stmt.subquery())) if paged else None
            rows = db.scalars(stmt.order_by(stamp.desc(), CallLog.id.desc()).limit(max(1, min(limit, 500))).offset(max(0, offset))).all()
        names: dict[Optional[int], str] = {a.id: a.name for a in db.scalars(select(Agent).where(Agent.project_id == p.project_id))}
        turns, said = _spoken(db, rows)
        results = score_store.outcomes(db, p.project_id, rows)
        # the metrics that apply, once per agent on the page
        on = {agent: {m.id for m in engine.select_metrics(db, p.project_id, agent_id=agent)} for agent in {c.agent_id for c in rows if c.id in said}}
        named = _titles(db, p.project, rows)
        out: list[CallBrief] = []
        for c in rows:
            # a pass's coverage, for the list's verdict ("partial" when metrics that apply have no result yet)
            scored, not_scored = (results[c.id].scored, len(on[c.agent_id] - results[c.id].have)) if c.id in said else (0, 0)
            out.append(CallBrief(**c.as_dict(exclude=("transcript",)), agent_name=names.get(c.agent_id, ""),
                                 **named[c.id], turns=turns[c.id],
                                 has_recording=recording_service._has_recording(c), failed_metrics=results[c.id].failed,
                                 metrics_scored=scored, metrics_not_scored=not_scored))
    if not paged:
        return out
    page: CallPage = {"items": out, "total": total or 0}
    if searched_from:
        page["searched_from"] = searched_from.isoformat()
    return page


@router.get("/calls/{call_id}")
def get_call(call_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> CallDetail:
    call = owned(db, CallLog, call_id, p)
    with analytics_store.page():
        return detail(db, call)


def detail(db: Session, call: CallLog) -> CallDetail:
    """For a route that has just changed the conversation: its answer does not wait for a turn (`page`), as the change stands."""
    span_count = db.scalar(select(func.count()).select_from(Span).where(Span.project_id == call.project_id, Span.call_log_id == call.id))
    missing = recording_service._stored_missing(call)
    transcript = conversation_store.transcript_of(db, call)
    project = db.get(Project, call.project_id)
    zone = windows.tz_of(windows.project_tz(project))
    return {**call.as_dict(), "transcript": transcript, **titles.title_of(call.call_metadata, transcript, windows.when(call), zone), "has_recording": recording_service._has_recording(call) and not missing, "recording_missing": missing,
            "scores": _scores(db, call), "span_count": span_count or 0, "unscored_metrics": call_link.unscored_metrics(db, call),
            "audio_delivery": list((call.call_metadata or {}).get("audio_delivery") or [])}


class CallPatch(BaseModel):
    agent_id: Optional[int] = None


@router.patch("/calls/{call_id}")
def update_call(call_id: int, body: CallPatch, p: Principal = Depends(current), db: Session = Depends(get_db)) -> CallDetail:
    """Link the conversation to one of the project's agents, move it to another, or unlink it (`agent_id`: null).

    Its verdict is recomputed for the new agent from the results it has (no model calls). `unscored_metrics` lists
    the metrics that now apply but have no result: score them with POST /calls/{id}/evaluate and their ids."""
    call = owned(db, CallLog, call_id, p)
    if "agent_id" in body.model_fields_set:  # the same agent again only recomputes the verdict
        if body.agent_id is not None:
            agent = db.get(Agent, body.agent_id)
            if agent is None or agent.project_id != p.project_id:
                raise HTTPException(422, f"Agent {body.agent_id} is not one of this project's agents")
        try:
            moved = call_link.relink(db, call, body.agent_id)
        except call_link.LinkRefused as exc:
            raise HTTPException(409, str(exc)) from exc
        db.commit()
        for agent_id in moved:  # a released issue may close or reopen on the conversations it now has (no model calls)
            scoring._advance(agent_id)
    return {**detail(db, call), "unscored_metrics": call_link.unscored_metrics(db, call)}


@router.delete("/calls/{call_id}")
def delete_call(call_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    call = owned(db, CallLog, call_id, p)
    deletion.delete_conversation(db, call.id, reason="user")
    return {"ok": True}
