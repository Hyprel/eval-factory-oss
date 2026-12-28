# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Score a stored conversation: what the `score_conversation` job does, and asking for it."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from types import CoroutineType
from typing import Any, Optional

from anyio.to_thread import run_sync as run_in_threadpool
from pydantic import JsonValue
from sqlalchemy import and_, case, func, select, text, update
from sqlalchemy.orm import Session

from .. import (
    analytics_store,
    insights,
    simulation,
    telemetry,
)
from ..config import settings
from ..connectors import registry
from ..db import session_scope
from ..eval.engine import evaluate_call, metric_dict, select_metrics
from ..models import CallLog, utcnow
from ..enums import CallEnvironment, CallStatus, SorCategory
from ..transcript import has_speech
from . import conversations, jobs, scores, sor_ledger

log = logging.getLogger(__name__)

INTERRUPTED = "Interrupted by a server restart before it finished. Score it again."
# the loop's checks and test runs: not put on the Insights map, and they raise no alert
_UNPLACED = (simulation.SIMULATION, CallEnvironment.TEST)


async def _score(call_id: int, only_ids: Optional[list[int]] = None) -> None:
    """Score one conversation; a replayed check without timing or tool-success verdicts (made-up clock, stand-in tools)."""
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        replay = call is not None and simulation.is_replay(call)
    if replay:
        await simulation.score_replay(call_id, only_ids)
    else:
        await evaluate_call(call_id, only_ids)


async def _follow_loop(call_id: int) -> Optional[int]:
    """After a conversation is scored: a released issue can close or reopen on it. A failure reopens it unless
    diagnosis puts it down to another cause (which becomes its own issue). Returns the project id."""
    from .. import loop_stages

    with session_scope() as db:
        call = db.get(CallLog, call_id)
        project_id = call.project_id if call else None
        agent_id = call.agent_id if call else None
        if call is not None and call.environment == CallEnvironment.TEST:
            return project_id
    if agent_id:
        try:
            await loop_stages.recheck(agent_id, call_ids=[call_id])
        except Exception:  # noqa: BLE001 - the issue still moves on below; an undiagnosed failure settles later
            log.exception("Diagnosing conversation %s against released issues failed", call_id)
        await run_in_threadpool(_advance, agent_id)  # off the event loop: it may wait on a row another task holds
    return project_id


def _advance(agent_id: int) -> None:
    from .. import loop_stages

    with session_scope() as db:
        loop_stages.advance(db, agent_id)


async def _place(call_id: int) -> None:
    """Put it on the Insights map; never raises."""
    if insights.cfg.live and insights.features.enabled("insights"):
        await insights._on_conversation(call_id)


def ask(db: Session, call_id: int, metric_ids: Optional[list[int]] = None, *, schedule_in_s: float = 0) -> bool:
    """Have the conversation scored once this session commits. A request for some metrics waits beside one for all of
    them: the two are not the same work."""
    if metric_ids is None:
        return jobs.enqueue(db, "score_conversation", call_id=call_id, schedule_in_s=schedule_in_s)
    wanted: list[JsonValue] = [*sorted(set(metric_ids))]
    return jobs.enqueue(db, "score_conversation", queueing_lock=f"score:{call_id}:{','.join(map(str, wanted))}", call_id=call_id,
                        metric_ids=wanted, schedule_in_s=schedule_in_s)


def _quiet_in(call: CallLog) -> float:
    """Seconds until a traced conversation has been quiet for OTEL_SCORE_DELAY_S; 0 for any other."""
    if not registry.enriches(call.source) or call.last_ingested_at is None:
        return 0
    return max(0.0, (call.last_ingested_at + timedelta(seconds=settings.otel_score_delay_s) - utcnow()).total_seconds())


def _decided_before(db: Session, call: CallLog, since: datetime) -> bool:
    """Of the verdicts the engine would keep (the day's run, which every scoring of the day shares), some are from before
    `since`."""
    run_id = scores.live_run(db, call.project_id, [metric_dict(m) for m in select_metrics(db, call.project_id, agent_id=call.agent_id)])
    kept = {r["metric_id"] for r in scores.scored_results(call, run_id, conversations.inputs_sha256(call))}
    return bool(kept) and any(r.run_id == run_id and r.created_at < since
                              for r in analytics_store.read_scores([conversations.ref_of(call)], metric_ids=sorted(kept))[call.id])


async def run(call_id: int, metric_ids: Optional[list[int]] = None, *, again: bool = False, since: Optional[datetime] = None) -> None:
    """The `score_conversation` job. `again`: an earlier attempt did not finish; what it decided is kept. `since`: when the
    first attempt began. Verdicts from before it are what "Score again" was to replace: with any of those left, everything
    is scored anew, because the engine keeps all of the day's verdicts or none.

    A conversation that is completed by now is scored all the same: something else may have scored one metric of it."""
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None:
            return
        if not again and (wait := _quiet_in(call)):
            ask(db, call_id, metric_ids, schedule_in_s=wait)
            return
        if not has_speech(conversations.mirrored(call)):
            if call.status in (CallStatus.RECEIVED, CallStatus.EVALUATING):
                call.status = CallStatus.STORED
            return
        if again:  # engine._evaluate_call keeps the verdicts of a run that failed
            call.status = CallStatus.EVALUATING if since and _decided_before(db, call, since) else CallStatus.FAILED
        call.error = ""
        check = call.environment in _UNPLACED
    await _score(call_id, metric_ids)
    if metric_ids is None and not check:
        await _place(call_id)
    project_id = await _follow_loop(call_id)
    if project_id and not check:
        await run_in_threadpool(_audit_verdict, project_id, call_id)
        with session_scope() as db:
            jobs.enqueue(db, "evaluate_alerts", project_id=project_id)


def _audit_verdict(project_id: int, call_id: int) -> None:
    """The ledger's summary of one scoring; never raises."""
    try:
        with session_scope() as db:
            call = db.get(CallLog, call_id)
            if call is None:
                return
            status, success = str(call.status), call.success
        verdict = {True: "passed", False: "failed", None: "not decided"}[success]
        sor_ledger.record_detached(
            project_id=project_id, actor=sor_ledger.SYSTEM, action="verdict.score", category=SorCategory.EVALUATION,
            entity_type="conversation", entity_id=call_id, entity_name=f"Conversation {call_id}",
            summary=f"Scored conversation {call_id}: {verdict}", after={"status": status, "success": success})
    except Exception:  # noqa: BLE001
        log.error("audit entry verdict.score of conversation %s was not written", call_id, exc_info=True)


async def score_now(call_id: int) -> None:
    """Score a check or test call inside the job that placed it."""
    await _score(call_id)
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        project_id = call.project_id if call else None
        check = call is not None and call.environment in _UNPLACED
        test = call is not None and call.environment == CallEnvironment.TEST
    if not check:
        await _place(call_id)
        await _follow_loop(call_id)
    # a check call is one of a batch: the confirm run diagnoses the batch together once every call is scored, so each
    # failure on a reopened issue is cited, not only the first (simulate._run_confirm, _run_confirm_replay)
    if project_id and not test:
        with session_scope() as db:
            jobs.enqueue(db, "evaluate_alerts", project_id=project_id)


def stopped(call_id: int, reason: str, again: bool) -> None:
    """An attempt ended early. `again`: another follows, so the page keeps showing it as in progress; else it failed."""
    with session_scope() as db:
        status, error = (CallStatus.EVALUATING, "") if again else (CallStatus.FAILED, reason)
        db.execute(update(CallLog).where(CallLog.id == call_id, CallLog.status.in_((CallStatus.RECEIVED, CallStatus.EVALUATING, CallStatus.FAILED)))
                   .values(status=status, error=error))


RECONCILE_AFTER = timedelta(minutes=5)
# Sync still brings their audio inside the web process, four at a time: one that waits its turn there has no job either.
RECONCILE_SYNCED_AFTER = timedelta(minutes=45)
_seen: set[int] = set()  # "evaluating" without a job at the last look


def reconcile(limit: int = 500) -> int:
    """Conversations that look in progress but have no job: what waited when a release without a queue was replaced, or was
    lost between a commit and its job. Those waiting are queued; a transcription is failed, as nobody knows any more
    whether it was to be scored. Returns how many it settled.

    One being scored without a job of its own may be part of a re-score or a test call, or a script's: it is queued only
    when nothing of that kind runs, and when it looked the same the last time."""
    global _seen
    ours = and_(CallLog.intake.is_not(True), CallLog.call_metadata["simulated"].as_string() == "true")  # not a sender's own label
    synced = [source for source in registry.SYNC if registry.audio_by_id(source)]
    settled, seen = 0, set[int]()
    with session_scope() as db:
        others = db.scalar(text("""SELECT EXISTS (SELECT FROM procrastinate_jobs WHERE status = 'doing'
                                   AND task_name IN ('bulk_rescore', 'run_simulation', 'run_uat', 'run_confirm', 'run_test_suite'))"""))
        rows = db.execute(select(CallLog, ours).where(
            CallLog.status.in_((CallStatus.RECEIVED, CallStatus.EVALUATING, CallStatus.TRANSCRIBING)),
            func.coalesce(CallLog.last_ingested_at, CallLog.created_at) < case(
                (and_(CallLog.source.in_(synced), CallLog.status == CallStatus.RECEIVED), utcnow() - RECONCILE_SYNCED_AFTER), else_=utcnow() - RECONCILE_AFTER),
            text("NOT EXISTS (SELECT FROM procrastinate_jobs j WHERE j.lock = 'conv:' || call_logs.id AND j.status IN ('todo', 'doing'))"),
        ).order_by(CallLog.id).limit(limit).with_for_update(of=CallLog, skip_locked=True)).all()
        for call, simulated in rows:
            if call.status == CallStatus.EVALUATING:
                if others or call.id not in _seen:
                    seen.add(call.id)
                    continue
            settled += 1
            if call.status == CallStatus.TRANSCRIBING or (simulated and call.status == CallStatus.EVALUATING):
                call.status, call.error = CallStatus.FAILED, INTERRUPTED
            elif simulated or call.source == "seed" or call.environment == CallEnvironment.TEST or not has_speech(conversations.mirrored(call)):
                call.status = CallStatus.STORED  # nothing was going to score it
            elif call.status == CallStatus.RECEIVED and registry.audio_by_id(call.source) and not call.intake:
                jobs.enqueue(db, "finish_elevenlabs", call_id=call.id)  # its audio first
            else:
                ask(db, call.id)
    _seen = seen
    return settled


# Called by files of the live connectors (routers/calls_intake.py, services/trace_scoring.py, reparse.py, elevenlabs_import.py), which
# still start work themselves. They go when those files enqueue it (contract §5.7).

_bg: set[asyncio.Task[Any]] = set()
_resuming: set[int] = set()


def _spawn(coro: CoroutineType[Any, Any, object]) -> None:
    task = asyncio.create_task(telemetry.traced("conversations", coro))
    _bg.add(task)
    task.add_done_callback(_bg.discard)


def _spawn_eval(call_id: int) -> None:
    with session_scope() as db:
        ask(db, call_id)


async def _score_and_alert(call_id: int) -> None:
    from .. import elevenlabs_import

    if call_id not in elevenlabs_import._in_flight:
        return _spawn_eval(call_id)
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.id == call_id).with_for_update()).first()  # `reconcile` passes over a locked one
        if call is not None and not _taken_over(db, call):
            ask(db, call_id)


def _taken_over(db: Session, call: CallLog) -> bool:
    """`reconcile` took this conversation of a Sync for lost and gave it to a worker, which scores it."""
    return bool(db.scalar(text("""SELECT EXISTS (SELECT FROM procrastinate_jobs j JOIN procrastinate_events e ON e.job_id = j.id AND e.type = 'deferred'
                                  WHERE j.task_name = 'finish_elevenlabs' AND (j.args->>'call_id')::int = :c AND e.at >= :t)"""),
                          {"c": call.id, "t": call.last_ingested_at or call.created_at}))
