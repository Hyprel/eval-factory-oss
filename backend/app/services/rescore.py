# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Re-scoring conversations after a metric changed: the most recent ones, or "the others", those without a result of its live
version.

A run over the most recent ones keeps its list of conversations. "The others" can be all of a project, so such a run keeps
only where it is: newest first, each step takes the next ones that still have no result, and nothing is paid for twice."""
from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Any, Optional, TypedDict

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from .. import analytics_store
from ..db import session_scope
from ..enums import EvalRunKind, EvalRunStatus
from ..principal import Principal
from ..eval import engine
from ..models import (
    Agent,
    CallLog,
    EvalRun,
    Metric,
    utcnow,
)
from ..simulation import production
from ..transcript import has_speech
from . import compare, conversations, copied, jobs, runs, scores
from .errors import AnalyticsUnavailable, Conflict
from .runs import ENGINE_VERSION

log = logging.getLogger(__name__)


# re-score history

class RescoreProgress(TypedDict):
    run: int
    total: int
    done: int
    failed: int
    started_at: str
    finished_at: Optional[str]


RESCORE_BUSY = "This metric is already re-scoring conversations. Wait for that run to finish before starting another."
STILL_COPYING = "Older results of this project are still being copied. Try again when that is done: a few minutes for some thousand conversations."
NONE_LEFT = "Every conversation this metric applies to has a result of its current version already."
STORE_AWAY = "The store of results did not answer. Start it again."
STEP = 25  # conversations of a run taken at a time
PARALLEL = 8  # of them given to the lane at once: more than it runs, so that one slow conversation does not hold the others


def _latest(db: Session, m: Metric) -> Optional[EvalRun]:
    return db.scalars(select(EvalRun).where(EvalRun.project_id == m.project_id, EvalRun.kind == EvalRunKind.RESCORE, EvalRun.scope["metric_id"].as_integer() == m.id)
                      .order_by(EvalRun.id.desc()).limit(1)).first()


def progress(db: Session, m: Metric) -> Optional[RescoreProgress]:
    """How far the metric's latest re-score is, or how it ended."""
    run = _latest(db, m)
    return _progress_of(run) if run is not None else None


def _progress_of(run: EvalRun) -> RescoreProgress:
    done = int(run.scope.get("done") or 0) + len(run.scope.get("finished") or [])
    return {"run": run.id, "total": run.total, "done": done, "failed": int(run.scope.get("failed") or 0),
            "started_at": run.created_at.isoformat(), "finished_at": run.finished_at.isoformat() if run.finished_at else None}


def running(db: Session, m: Metric) -> bool:
    run = _latest(db, m)
    return run is not None and run.status == EvalRunStatus.RUNNING


def start(db: Session, p: Principal, m: Metric, limit: int) -> tuple[int, RescoreProgress]:
    """Queue a re-score of the metric's most recent conversations: how many, and its progress. One run per metric at a
    time: two presses meet at the metric's row, so the same conversations are never paid for twice."""
    call_ids = _backfill_calls(db, p, m, limit)  # before the lock, which scoring would wait for
    _alone(db, m)
    return _begin(db, p, m, len(call_ids), {"call_ids": call_ids, "done": 0})


def start_others(db: Session, p: Principal, m: Metric) -> tuple[int, RescoreProgress]:
    """Queue "Score the others": every conversation of customers that the metric counts on and that has no result of its live
    version, however many. One run per metric at a time, as `start`."""
    if copied.of(db, m.project_id).under_way:
        raise Conflict(STILL_COPYING)
    left = len(scores.without_result(db, m, production()))
    _alone(db, m)
    if not left:
        raise Conflict(NONE_LEFT)
    return _begin(db, p, m, left, {"others": True, "below": None, "batch": [], "done": 0})


def _alone(db: Session, m: Metric) -> None:
    db.refresh(m, with_for_update={"key_share": True})
    if running(db, m):
        raise Conflict(RESCORE_BUSY)


def _begin(db: Session, p: Principal, m: Metric, total: int, scope: dict[str, Any]) -> tuple[int, RescoreProgress]:
    run = EvalRun(project_id=m.project_id, kind=EvalRunKind.RESCORE, status=EvalRunStatus.RUNNING, engine_version=ENGINE_VERSION,
                  metric_versions={str(m.id): m.version or 1}, scope={"metric_id": m.id, **scope, "given": [], "finished": [], "failed": 0},
                  total=total,
                  requested_by=str((p.user or {}).get("email") or "")[:320])
    db.add(run)
    db.flush()
    _next(db, run)
    db.commit()
    return total, _progress_of(run)


def _next(db: Session, run: EvalRun) -> None:
    jobs.enqueue(db, "bulk_rescore", lock=f"metric:{run.scope['metric_id']}", queueing_lock=f"metric:{run.scope['metric_id']}", run_id=run.id)


async def step(run_id: int) -> None:
    """The `bulk_rescore` job: give the run's next PARALLEL conversations to `score_conversation` in the slow lane, each under
    its conversation's lock, so that a re-score and a live scoring of one never overlap. The last of them to end asks for this
    job again; it takes STEP conversations at a time, so that a long run gives way to others of its lane."""
    with session_scope() as db:
        run = db.get(EvalRun, run_id)
        if run is None or run.status != EvalRunStatus.RUNNING:
            return
        compared, others = run.kind == EvalRunKind.DRAFT, bool(run.scope.get("others"))
    if compared:  # saved against draft: one job, whose rows count nowhere
        await compare.execute(run_id)
        return
    asked = await asyncio.to_thread(_batch, run_id) if others else None  # it asks ClickHouse
    with session_scope() as db:
        run = db.get_one(EvalRun, run_id, with_for_update=True)
        batch = asked if asked is not None else run.scope["call_ids"][run.scope.get("done", 0):run.scope.get("done", 0) + STEP]
        todo = [c for c in batch if c not in set(run.scope["finished"])]
        if todo:
            analytics_store.ping()  # away: this job waits and is tried again, and nothing is paid for
            run.scope = {**run.scope, "given": todo[:PARALLEL]}
            for call_id in todo[:PARALLEL]:
                jobs.enqueue(db, "score_conversation", queue="slow", queueing_lock=f"rescore:{run_id}:{call_id}", call_id=call_id,
                             metric_ids=[run.scope["metric_id"]], run_id=run_id)
            return
        more = bool(batch) if others else run.scope.get("done", 0) + len(batch) < len(run.scope["call_ids"])
        through = batch if others else ([] if more else list(run.scope["call_ids"]))
    if through:
        from .. import loop_stages

        # a backfilled failure on a released issue's metric is diagnosed, not left to settle as undiagnosed
        await loop_stages.follow_up(through)
    with session_scope() as db:
        run = db.get(EvalRun, run_id, with_for_update=True)
        if run is None or run.status != EvalRunStatus.RUNNING:
            return
        scope = {**run.scope, "done": run.scope.get("done", 0) + len(run.scope["finished"]), "finished": [], "given": []}
        if others and batch:
            scope |= {"below": min(batch), "batch": []}
        run.scope = scope
        if more:
            _next(db, run)
        else:
            run.status, run.finished_at = EvalRunStatus.DONE, utcnow()


async def score(run_id: int, call_id: int, metric_ids: list[int]) -> None:
    """One conversation of a re-score: a `score_conversation` job with a run. Its results go under the run, in place of
    the live ones of the same scoring version."""
    with session_scope() as db:
        run = db.get(EvalRun, run_id)
        if run is None or not _awaited(run, call_id):
            return
        away = call_id in run.scope.get("away", [])
    failed = False
    try:
        if await asyncio.to_thread(_has_words, call_id):  # else each request would be paid for and read an empty call
            await asyncio.to_thread(analytics_store.ping)  # away: the answer would be paid for and lost
            if away:  # it answers again: a failure from here on is the conversation's own
                _mark_away(run_id, call_id, False)
            with runs.writing_under(run_id):
                await engine.evaluate_call(call_id, metric_ids)
    except AnalyticsUnavailable:  # no fault of the conversation: the job is tried again, and then the whole run has failed
        _mark_away(run_id, call_id, True)
        raise
    except Exception:  # noqa: BLE001 - one bad call must not stop the rest
        log.warning("re-score %s: conversation %s could not be scored", run_id, call_id, exc_info=True)
        failed = True
    _finished(run_id, call_id, failed)


def score_stopped(run_id: int, call_id: int, again: bool) -> None:
    """A conversation's job ended without finishing it, and `again`: whether it is tried once more. When it was the last of a
    run over a list, the run ends here: the job that would end it waits for the slow lane, whose worker may be the one that died."""
    if not again:
        _finished(run_id, call_id, True, close=True)


def _awaited(run: EvalRun, call_id: int) -> bool:
    """Whether the run still waits for this conversation: a job that runs again after its step is over must not count."""
    return run.status == EvalRunStatus.RUNNING and call_id in run.scope["given"] and call_id not in run.scope["finished"]


def _mark_away(run_id: int, call_id: int, away: bool) -> None:
    with session_scope() as db:
        if (run := db.get(EvalRun, run_id, with_for_update=True)) is not None:
            others = set(run.scope.get("away", [])) - {call_id}
            run.scope = {**run.scope, "away": sorted(others | {call_id} if away else others)}


def _has_words(call_id: int) -> bool:
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        return call is not None and has_speech(conversations.mirrored(call))


def _batch(run_id: int) -> list[int]:
    """The step's conversations of a run over "the others". They are written down first, so a step that was cut off goes on
    with the same ones. None: the run is through."""
    with session_scope() as db:
        run = db.get_one(EvalRun, run_id)
        if run.scope["batch"]:
            return list(run.scope["batch"])
        metric, below = db.get(Metric, int(run.scope["metric_id"])), run.scope["below"]
        if metric is None:
            return []
        where = [production()] if below is None else [production(), CallLog.id < below]
        found = scores.without_result(db, metric, *where, limit=STEP)
        run.scope = {**run.scope, "batch": found}
        return found


def _finished(run_id: int, call_id: int, failed: bool, *, close: bool = False) -> None:
    with session_scope() as db:
        run = db.get(EvalRun, run_id, with_for_update=True)
        if run is None or not _awaited(run, call_id):
            return
        if failed and call_id in run.scope.get("away", []):
            run.status, run.error, run.finished_at = EvalRunStatus.FAILED, STORE_AWAY, utcnow()
            return
        run.scope = {**run.scope, "finished": [*run.scope["finished"], call_id], "failed": run.scope["failed"] + failed}
        if set(run.scope["given"]) <= set(run.scope["finished"]):
            done = run.scope.get("done", 0) + len(run.scope["finished"])
            if close and not run.scope.get("others") and done >= len(run.scope["call_ids"]):
                run.status, run.finished_at = EvalRunStatus.DONE, utcnow()
            else:
                _next(db, run)


def stopped(run_id: int, reason: str, again: bool) -> None:
    if again:
        return
    with session_scope() as db:
        if (run := db.get(EvalRun, run_id)) is not None and run.status == EvalRunStatus.RUNNING:
            run.status, run.error, run.finished_at = EvalRunStatus.FAILED, reason, utcnow()


RECONCILE_AFTER = timedelta(minutes=5)


def reconcile() -> int:
    """Re-scores on record whose job is gone: record them as failed, or their metric could never be re-scored again.
    Returns how many."""
    with session_scope() as db:
        lost = db.scalars(select(EvalRun.id).where(
            EvalRun.kind.in_((EvalRunKind.RESCORE, EvalRunKind.DRAFT)), EvalRun.status == EvalRunStatus.RUNNING, EvalRun.created_at < utcnow() - RECONCILE_AFTER,
            text("""NOT EXISTS (SELECT FROM procrastinate_jobs j WHERE j.task_name IN ('bulk_rescore', 'score_conversation')
                    AND j.status IN ('todo', 'doing') AND (j.args->>'run_id')::bigint = eval_runs.id)"""))).all()
    for run_id in lost:
        stopped(run_id, INTERRUPTED, False)
    return len(lost)


INTERRUPTED = "Interrupted by a server restart. Start it again."


def _backfill_calls(db: Session, p: Principal, m: Metric, limit: int) -> list[int]:
    """The production conversations a re-score of `m` covers, newest first: those without a result of its live version, or,
    when all have one, the most recent ones of the agents it is on for. While older results are being copied nobody knows
    which have one, so then it is the most recent ones too."""
    known = limit and not copied.of(db, m.project_id).under_way
    if missing := scores.without_result(db, m, production(), limit=limit) if known else []:
        return missing
    # the agents it is switched off for (or that are scored on their own metrics only) keep no result of it
    agents = [m.agent_id] if m.agent_id else list(db.scalars(select(Agent.id).where(Agent.project_id == p.project_id)))
    on_for = [a for a in agents if any(x.id == m.id and on for x, on in engine.agent_metrics(db, p.project_id, a))]
    who = CallLog.agent_id.in_(on_for) if m.agent_id else (CallLog.agent_id.is_(None) | CallLog.agent_id.in_(on_for))
    return list(db.scalars(
        select(CallLog.id).where(CallLog.project_id == p.project_id, who, production())  # production only
        .order_by(CallLog.id.desc()).limit(limit)
    )) if limit else []
