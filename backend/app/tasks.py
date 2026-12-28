# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The jobs app.worker runs (contract §5.3): each task calls the service that does the work. services/jobs.py has their
lanes, locks, attempts and time limits; what happens to a job that a stopped or killed worker left behind is decided here."""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any, Concatenate, Optional, cast

from procrastinate import JobContext
from procrastinate.jobs import Job, Status
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import activity, features, loop_stages, raw_payloads, telemetry
from .config import settings
from .connectors import registry
from .db import session_scope
from .enums import SourceRunStartedBy
from .models import Agent, AlertRule, CallLog, DeletedConversation, EvalRun, Metric, SimRun, Source, SuiteRun
from .services import alerts, backfill, conversations, deletion, ingest, jobs, loop_jobs, recording, releases, rescore, scores, scoring, sim_jobs
from .services import pull, retention as retention_service
from .services.jobs import JOBS, TaskName, app
from .test_suites import runner as test_runner

log = logging.getLogger(__name__)

STALLED_S = 120  # a worker that gave no sign of life for this long is dead

# Decided by name, not by the attempts a task has: Procrastinate's retry_job() would also repeat a task without any.
SAFE_TO_RETRY_TASKS = frozenset({
    "score_conversation", "fetch_recording", "transcribe", "finish_elevenlabs", "evaluate_alerts", "deliver_alert",
    "purge_conversation", "erase_deleted", "bulk_rescore", "restate_metric", "copy_results", "settle_move", "build_insights", "poll_sources", "pull_source",
    "replay_unstored", "sweep", "retention", "recover_stalled"})
# They place calls or change an agent on its platform.
NEVER_RETRY_STALLED = frozenset({
    "loop_job", "publish_version", "run_simulation", "run_uat", "run_confirm", "run_test_suite"})


def _task[**P](name: TaskName) -> Callable[[Callable[Concatenate[JobContext, P], Awaitable[None]]], None]:
    spec = JOBS[name]

    def register(work: Callable[Concatenate[JobContext, P], Awaitable[None]]) -> None:
        made = app.task(name=name, queue=spec.queue, retry=spec, lock=(spec.lock or None) if spec.cron else None, lock_mode="mutex",
                        queueing_lock=(spec.waiting or None) if spec.cron else None, priority=int(spec.first), pass_context=True)(work)
        if spec.cron:
            app.periodic(cron=spec.cron)(cast(Any, made))  # they all take `timestamp`

    return register


RETIME_S = 60.0  # one timing from audio before a scoring


@_task("score_conversation")
async def score_conversation(context: JobContext, call_id: int, metric_ids: Optional[list[int]] = None, retime: Optional[str] = None,
                             run_id: Optional[int] = None) -> None:
    """`retime`: the format of a delivery without turn times; they are taken from the audio before the scoring."""
    if run_id is not None:  # a conversation of a re-score, which has its times
        await rescore.score(run_id, call_id, metric_ids or [])
        return
    if retime is not None:
        try:
            async with asyncio.timeout(RETIME_S):
                await registry.retime(retime, call_id)
        except TimeoutError:
            log.warning("timing conversation %s from its audio took over %s s: it is scored without", call_id, RETIME_S)
    again, since = context.job.attempts > 0, None
    if again:
        with session_scope() as db:
            since = jobs.began(db, context.job.id or 0)
    await scoring.run(call_id, metric_ids, again=again, since=since)


@_task("fetch_recording")
async def fetch_recording(context: JobContext, call_id: int) -> None:
    await recording.fetch(call_id)


@_task("transcribe")
async def transcribe(context: JobContext, call_id: int, evaluate: bool, agent_channel: Optional[int] = None) -> None:
    await recording.transcribe(call_id, evaluate, agent_channel)


@_task("finish_elevenlabs")
async def finish_elevenlabs(context: JobContext, call_id: int) -> None:
    await recording.finish_elevenlabs(call_id, last=not JOBS["finish_elevenlabs"].attempts_left(context.job.attempts, {}))


@_task("evaluate_alerts")
async def evaluate_alerts(context: JobContext, project_id: int) -> None:
    alerts.evaluate(project_id)


@_task("deliver_alert")
async def deliver_alert(context: JobContext, alert_id: int, fired_at: str, delivery_id: int = 0) -> None:
    await alerts.deliver(alert_id, fired_at, delivery_id)


@_task("bulk_rescore")
async def bulk_rescore(context: JobContext, run_id: int) -> None:
    await rescore.step(run_id)


@_task("restate_metric")
async def restate_metric(context: JobContext, metric_id: int, from_version: int, to_version: int) -> None:
    """Its last commit moves the live version, so an attempt that is cut off anywhere leaves the pages as they were."""
    halt = threading.Event()
    await _in_thread(context, partial(scores.restate_metric, metric_id, from_version, to_version, halt), halt.set)


@_task("copy_results")
async def copy_results(context: JobContext, project_id: int) -> None:
    halt = threading.Event()
    await _in_thread(context, partial(backfill.step, project_id, halt), halt.set)


@_task("settle_move")
async def settle_move(context: JobContext, call_id: int) -> None:
    await _in_thread(context, partial(conversations.settle_move, call_id))


@_task("run_simulation")
async def run_simulation(context: JobContext, sim_id: int) -> None:
    await sim_jobs.run_sim(sim_id)


@_task("run_uat")
async def run_uat(context: JobContext, agent_id: int, number: int) -> None:
    await sim_jobs._run_uat(agent_id, number)


@_task("run_confirm")
async def run_confirm(context: JobContext, agent_id: int, number: int, count: int) -> None:
    await sim_jobs.run_confirm(agent_id, number, count)


@_task("run_test_suite")
async def run_test_suite(context: JobContext, suite_run_id: int) -> None:
    await test_runner.run(suite_run_id)


@_task("loop_job")
async def loop_job(context: JobContext, agent_id: int, step: str, args: dict[str, Any]) -> None:
    await loop_jobs.run_step(agent_id, step, args, again=JOBS["loop_job"].attempts_left(context.job.attempts, {"step": step}))


@_task("publish_version")
async def publish_version(context: JobContext, agent_id: int, number: int) -> None:
    await releases.run(agent_id, number)


async def _in_thread[T](context: JobContext, work: Callable[[], T], stop: Callable[[], None] = lambda: None) -> T:
    """`asyncio.to_thread`, but a job that is cancelled ends only when its thread has, so that its lock is not free while the
    thread still works (contract B3 §4.3). `stop` tells the thread to end. One that goes on for OVERRUN_S ends the process."""
    running = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        return await asyncio.shield(running)
    except asyncio.CancelledError:
        stop()
        stopping = context.should_abort()
        done, _ = await asyncio.wait([running], timeout=ENDING_S if stopping else OVERRUN_S)
        if done:
            running.exception()  # how it ended is on its record; unread, asyncio would log it
        elif not stopping:
            log.critical("job %s (%s): its thread does not end: ending this worker", context.job.id, context.job.task_name)
            os._exit(OVERRUN_EXIT)
        raise


@_task("purge_conversation")
async def purge_conversation(context: JobContext, deleted_id: int) -> None:
    """Its record is `deleted_conversations.files_removed_at`; one whose tries are used up is found by the nightly `retention`."""
    lock = (context.job.lock or "").removeprefix("conv:")
    halt = threading.Event()
    purge = partial(deletion.purge_conversation, deleted_id=deleted_id, conversation_id=int(lock) if lock.isdigit() else None, halt=halt)
    await _in_thread(context, partial(_in_session, purge), halt.set)


@_task("erase_deleted")
async def erase_deleted(context: JobContext) -> None:
    halt = threading.Event()
    await _in_thread(context, partial(_in_session, partial(_erase, halt=halt)), halt.set)


def _erase(db: Session, halt: threading.Event) -> None:
    began = time.monotonic()
    retention_service.purge_deleted(db, halt=halt)
    if time.monotonic() - began >= retention_service.BUDGET_S and retention_service.erase_left(db):
        jobs.enqueue(db, "erase_deleted", schedule_in_s=60)


_pulls: set[pull.Halt] = set()  # of the pulls that run now
_told_to_stop = False


def stop_pulls() -> None:
    """The worker is told to stop: connector processes are killed at once, not after the jobs' grace time. A pull is safe to
    repeat, and its job goes back to the queue."""
    global _told_to_stop
    _told_to_stop = True
    for halt in list(_pulls):
        halt.now(pull.INTERRUPTED)


@_task("pull_source")
async def pull_source(context: JobContext, source_id: int, started_by: str) -> None:
    halt = pull.Halt()
    _pulls.add(halt)
    try:
        if _told_to_stop:
            halt.now(pull.INTERRUPTED)
        late = f"Stopped: the connector did not finish within {_span(JOBS['pull_source'].limit_s)}"
        await _in_thread(context, partial(pull.pull_source, source_id, started_by=SourceRunStartedBy(started_by), halt=halt),
                         lambda: halt.now(pull.INTERRUPTED if context.should_abort() else late))
    finally:
        _pulls.discard(halt)


# Periodic tasks are given the time they were due.


@_task("poll_sources")
async def poll_sources(context: JobContext, timestamp: int = 0) -> None:
    await _in_thread(context, pull.poll_sources)


@_task("replay_unstored")
async def replay_unstored(context: JobContext, timestamp: int = 0) -> None:
    """In a thread: it parses and stores one payload after another, and other jobs of this lane go on meanwhile."""
    stop = threading.Event()
    if any(counts := await _in_thread(context, partial(_replay, stop), stop.set)):
        log.info("replay_unstored: stored %s, failed %s, left %s", *counts)


def _replay(stop: threading.Event) -> tuple[int, int, int]:
    with session_scope() as db:
        counts = ingest.replay_unstored(db, stop)
    return counts["stored"], counts["failed"], counts["skipped"]


@_task("sweep")
async def sweep(context: JobContext, timestamp: int = 0) -> None:
    """What only time settles, and work on record that has no job (services' `reconcile`)."""
    for feature, look in (("conversations", scoring.reconcile), ("metrics", rescore.reconcile), ("metrics", backfill.reconcile), ("simulations", sim_jobs.reconcile),
                          ("loop", loop_jobs.reconcile), ("loop", releases.reconcile), ("loop", loop_stages.sweep),
                          ("alerts", alerts.check_all), ("test_suites", test_runner.reconcile)):
        if features.enabled(feature):
            try:
                if found := await _in_thread(context, look):
                    log.info("sweep: %s settled %s", look.__module__, found)
            except Exception:  # noqa: BLE001 - the others still run; the next sweep tries again
                log.exception("sweep: %s failed", look.__module__)


KEEP_DONE_H, KEEP_OTHER_H = 7 * 24, 30 * 24


# The erase comes first, for what the day left. What this run hides is erased by the `erase_deleted` job that it queues: right after
# many DELETEs ClickHouse is short of memory for it.
CLEANING = (retention_service.purge_left, retention_service.purge_deleted, retention_service.erase_hidden, retention_service.delete_expired,
            retention_service.sweep_superseded)


@_task("retention")
async def retention(context: JobContext, timestamp: int = 0) -> None:
    """The nightly clean-up: old logs, saved originals and finished jobs, and what a project's own retention says."""
    began, failed, halt = time.monotonic(), None, threading.Event()
    for clean in CLEANING:
        try:
            await _in_thread(context, partial(_in_session, partial(clean, halt=halt)), halt.set)
        except Exception as exc:  # noqa: BLE001 - the others still run; raised below
            log.exception("retention: %s failed", clean.__name__)
            failed = exc
    await _in_thread(context, partial(activity.prune, settings.log_retention_days))
    await _in_thread(context, partial(raw_payloads.prune, settings.raw_payload_days, halt), halt.set)
    manager = context.app.job_manager
    await manager.delete_old_jobs(nb_hours=KEEP_DONE_H)
    await manager.delete_old_jobs(nb_hours=KEEP_OTHER_H, include_failed=True, include_cancelled=True, include_aborted=True)
    if time.monotonic() - began >= retention_service.BUDGET_S:
        await _in_thread(context, partial(_in_session, _go_on))
    if failed is not None:
        raise failed


def _go_on(db: Session) -> None:
    """A run that used up its time queues the next one behind the jobs that wait in its lane, instead of holding its place."""
    if retention_service.expired_left(db):
        jobs.enqueue(db, "retention", schedule_in_s=60)


def _in_session(work: Callable[[Session], Any]) -> None:
    with session_scope() as db:
        work(db)


@_task("recover_stalled")
async def recover_stalled(context: JobContext, timestamp: int = 0) -> None:
    """Jobs whose worker died. They stay "running" and hold their lock until someone decides about them."""
    manager = context.app.job_manager
    for job in await manager.get_stalled_jobs(seconds_since_heartbeat=STALLED_S):
        spec = JOBS.get(job.task_name)  # pyright: ignore[reportArgumentType] - a name this release does not know
        again = job.task_name in SAFE_TO_RETRY_TASKS and spec is not None and (bool(spec.cron) or spec.attempts_left(job.attempts, dict(job.task_kwargs)))
        try:
            if again:
                await manager.retry_job(job)
            else:
                await manager.finish_job(job, status=Status.FAILED, delete_job=False)
        except Exception:  # noqa: BLE001 - it ended after all, or another worker decided first
            log.info("job %s (%s) was settled meanwhile", job.id, job.task_name, exc_info=True)
            continue
        log.warning("job %s (%s) was left behind by a dead worker: %s", job.id, job.task_name, "it runs again" if again else "failed")
        _stopped(job, _interrupted(job.task_name), again)
    if features.enabled("simulations"):  # here, not only in `sweep`: a person watches a call, and long jobs can keep the sweep waiting
        try:
            await _in_thread(context, sim_jobs.reconcile)
        except Exception:  # noqa: BLE001 - the next minute tries again
            log.exception("could not look for calls without a job")


def _scoring_stopped(args: dict[str, Any], reason: str, again: bool) -> None:
    if args.get("run_id") is not None:
        rescore.score_stopped(args["run_id"], args["call_id"], again)
    scoring.stopped(args["call_id"], reason, again)


# How each record says that its job ended early: (its arguments, the reason, whether another attempt follows).
STOPPED: dict[str, Callable[[dict[str, Any], str, bool], None]] = {
    "score_conversation": lambda args, reason, again: _scoring_stopped(args, reason, again),
    "deliver_alert": lambda args, reason, again: alerts.delivery_stopped(args["alert_id"], args["fired_at"], reason, again, args.get("delivery_id", 0)),
    "bulk_rescore": lambda args, reason, again: rescore.stopped(args["run_id"], reason, again),
    "loop_job": lambda args, reason, again: loop_jobs.stopped(args["agent_id"], args["step"], args["args"], reason, again),
    "publish_version": lambda args, reason, again: releases.stopped(args["agent_id"], args["number"], reason),
    "run_simulation": lambda args, reason, again: sim_jobs.call_stopped(args["sim_id"], reason),
    "run_uat": lambda args, reason, again: sim_jobs.run_stopped(args["agent_id"], args["number"], "uat", reason),
    "run_confirm": lambda args, reason, again: sim_jobs.run_stopped(args["agent_id"], args["number"], "confirm", reason),
    "run_test_suite": lambda args, reason, again: test_runner.stopped(args["suite_run_id"], reason),
    "transcribe": lambda args, reason, again: recording.transcription_stopped(args["call_id"], reason, again),
    "finish_elevenlabs": lambda args, reason, again: None if again else scoring.stopped(args["call_id"], reason, False),
}


def _interrupted(task: str) -> str:
    own = {"deliver_alert": alerts.INTERRUPTED, "bulk_rescore": rescore.INTERRUPTED, "loop_job": loop_jobs.JOB_INTERRUPTED,
           "publish_version": releases.INTERRUPTED, "run_test_suite": test_runner.INTERRUPTED}
    # only what is left of those that are never repeated phones anybody
    return own.get(task) or (scoring.INTERRUPTED if task in SAFE_TO_RETRY_TASKS else jobs.INTERRUPTED)


def _stopped(job: Job, reason: str, again: bool) -> None:
    if (record := STOPPED.get(job.task_name)) is not None:
        try:
            record(dict(job.task_kwargs), reason, again)
        except Exception:  # noqa: BLE001 - `sweep` finds a record whose job is gone
            log.exception("could not record how job %s (%s) ended", job.id, job.task_name)


# Jobs run on an event loop of their own, in a thread beside Procrastinate's. On one loop they could stop each other for good:
# a job's `enqueue` waits in Postgres for the row Procrastinate is just taking, and Procrastinate cannot commit while the job
# keeps the loop. It also keeps the worker's sign of life going, whatever a job does.
_jobs_loop: Optional[asyncio.AbstractEventLoop] = None
ON_THE_WORKERS_LOOP = frozenset({"recover_stalled", "retention"})  # they use its connections, and enqueue only from a thread
OVERRUN_S = 120.0  # how long after its time limit a job that cannot be cancelled may still go on
ENDING_S = 8.0  # the same when the worker is stopped
OVERRUN_EXIT = 70


@contextmanager
def jobs_loop() -> Iterator[None]:
    """While this is open, `guard` runs the jobs on the other loop."""
    global _jobs_loop
    made = asyncio.new_event_loop()
    thread = threading.Thread(target=made.run_forever, daemon=True, name="jobs")
    thread.start()
    _jobs_loop = made
    try:
        yield
    finally:
        _jobs_loop = None
        made.call_soon_threadsafe(made.stop)
        thread.join(5)


async def _on(loop: asyncio.AbstractEventLoop, work: Callable[[], Awaitable[Any]], what: str, stopping: Callable[[], bool]) -> Any:
    """Run `work` on `loop`. Cancelled, it cancels the work and waits until that has ended, so that no lock is given away
    while the work still goes on. Work that does not end ends the process: the container starts again, and recover_stalled
    decides about its jobs."""
    ended: concurrent.futures.Future[asyncio.Task[Any]] = concurrent.futures.Future()
    begun: list[asyncio.Task[Any]] = []

    async def body() -> Any:
        return await work()

    def begin() -> None:
        begun.append(loop.create_task(body()))
        begun[0].add_done_callback(ended.set_result)

    loop.call_soon_threadsafe(begin)
    waiting = asyncio.wrap_future(ended)
    try:
        task = await asyncio.shield(waiting)
    except asyncio.CancelledError:
        loop.call_soon_threadsafe(lambda: begun[0].cancel())
        await asyncio.wait([waiting], timeout=ENDING_S if stopping() else OVERRUN_S)
        if not waiting.done() and not stopping():
            log.critical("%s does not stop at its time limit: ending this worker", what)
            os._exit(OVERRUN_EXIT)
        raise
    return task.result()


# Whose work a job is: the first of these ids among its arguments says so.
OWNERS = {"call_id": CallLog, "suite_run_id": SuiteRun, "sim_id": SimRun, "alert_id": AlertRule, "run_id": EvalRun, "source_id": Source, "deleted_id": DeletedConversation,
          "agent_id": Agent, "metric_id": Metric}


def _whose(args: dict[str, Any]) -> tuple[Optional[int], Optional[int]]:
    """The project and the agent that the Logs and Traces pages show a job under. None when what it is about is gone."""
    if "project_id" in args:
        return args["project_id"], None
    for name, model in OWNERS.items():
        if name in args:
            with session_scope() as db:
                agent = model.id if model is Agent else getattr(model, "agent_id", None)
                found = db.execute(select(model.project_id, *([agent] if agent is not None else [])).where(model.id == args[name])).first()
            return (found[0], found[1] if len(found) > 1 else None) if found else (None, None)
    return None, None


async def guard(call_next: Callable[[], Awaitable[Any]], context: JobContext, worker: Any) -> Any:
    """Around every job: its time limit, its trace, and its record when it does not end well."""
    job, spec = context.job, JOBS.get(context.job.task_name)  # pyright: ignore[reportArgumentType]
    if spec is None or job.task_name not in context.app.tasks:
        return await call_next()  # Procrastinate says that it does not know the task
    args: dict[str, Any] = dict(job.task_kwargs)

    async def work() -> Any:
        if spec.cron:  # every minute: not worth a trace each
            return await call_next()
        try:
            project, agent = _whose(args)
        except Exception:  # noqa: BLE001 - a job is not lost for its line in the log
            log.warning("could not tell whose job %s (%s) is", job.id, job.task_name, exc_info=True)
            project = agent = None
        name = f"loop {args['step']}" if job.task_name == "loop_job" else job.task_name
        with telemetry.job(f"job: {name.replace('_', ' ')}", project, agent=agent, source=spec.source,
                           **{k: v for k, v in args.items() if isinstance(v, int)}):
            return await call_next()

    limit = asyncio.timeout(spec.limit_s)
    try:
        async with limit:
            if _jobs_loop is None or job.task_name in ON_THE_WORKERS_LOOP:
                return await work()
            return await _on(_jobs_loop, work, f"job {job.id} ({job.task_name})", context.should_abort)
    except BaseException as exc:
        if limit.expired():
            reason = f"Stopped: it was not finished after {_span(spec.limit_s)}."
        elif isinstance(exc, asyncio.CancelledError):  # the worker is asked to stop, and its 30 s are over
            reason = _interrupted(job.task_name)
        else:
            reason = str(exc)[:1000] or type(exc).__name__
        _stopped(job, reason, spec.attempts_left(job.attempts, args))
        raise


def _span(seconds: float) -> str:
    return f"{seconds / 60:g} minutes" if seconds >= 60 else f"{seconds:g} seconds"
