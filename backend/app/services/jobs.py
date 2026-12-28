# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Background work: a row in Postgres, written in the same transaction as the data it is about, and done by app.worker
(contract §5). JOBS says for each task where it runs, what it may not run beside, how often it is tried and for how long.
A job that may run for an hour or more is in the `long` lane, so that it keeps no short one waiting; the nightly
`retention` is the one exception."""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Optional, cast, get_args

import procrastinate
import psycopg
from procrastinate import exceptions
from procrastinate.connector import Notify
from procrastinate.jobs import Job
from procrastinate.retry import BaseRetryStrategy, RetryDecision
from pydantic import JsonValue
from sqlalchemy import CursorResult, text
from sqlalchemy.orm import Session

from ..config import settings
from ..models import utcnow

TaskName = Literal["score_conversation", "fetch_recording", "transcribe", "finish_elevenlabs", "evaluate_alerts", "deliver_alert",
                   "purge_conversation", "erase_deleted", "bulk_rescore", "restate_metric", "copy_results", "settle_move", "loop_job", "publish_version",
                   "run_simulation", "run_uat", "run_confirm", "run_test_suite", "build_insights", "poll_sources", "pull_source",
                   "replay_unstored", "sweep", "retention", "recover_stalled"]
Queue = Literal["fast", "slow", "long"]

log = logging.getLogger(__name__)
INTERRUPTED = "Interrupted. A call may already have been placed; check before running it again."


async def _settle(conn: psycopg.AsyncConnection[Any]) -> None:
    """The async twin of app.db._settle: UTC, and only the schema our tables are in."""
    await conn.execute("SET TIME ZONE 'UTC'")
    await conn.execute("SELECT set_config('search_path', quote_ident(current_schema()), false) WHERE current_schema() IS NOT NULL")
    await conn.commit()


class Connector(procrastinate.PsycopgConnector):
    """Procrastinate stops the whole worker, and the calls in it, when the one connection it hears of new jobs on
    cannot be made again at once. Until it can, the worker finds jobs by looking every few seconds. Everything else it asks
    goes through the pool, which waits up to 30 s for the database."""

    async def listen_notify(self, on_notification: Notify, channels: Iterable[str]) -> None:
        names = list(channels)
        while True:
            try:
                return await super().listen_notify(on_notification, names)
            except exceptions.ConnectorException:
                log.warning("the connection that hears of new jobs is lost; trying again", exc_info=True)
                await asyncio.sleep(1)


# Opened by app.worker only, with open_async(): open() would skip _settle. The web process writes jobs through its own
# database session (enqueue), which needs no open app.
POOL = 4  # connections of its pool, part of the worker's budget (app.worker); the one it listens on comes on top
app = procrastinate.App(connector=Connector(kwargs=dict(settings.database.connect), configure=_settle, min_size=1, max_size=POOL))


def _doubling(first: int, times: int) -> tuple[int, ...]:
    return tuple(first * 2 ** i for i in range(times))


@dataclass(frozen=True)
class Spec(BaseRetryStrategy):
    queue: Queue
    limit_s: int  # the longest one attempt may take
    waits: tuple[int, ...] = ()  # seconds before each further attempt; none: it is tried once
    lock: str = ""  # jobs with the same lock never overlap; {names} are arguments of the job
    waiting: str = ""  # at most one job with this name waits
    cron: str = ""  # periodic: the next tick is its next attempt
    first: bool = False  # goes before everything else that waits in its lane; it does not interrupt what runs
    source: str = "platform"  # what the Traces page calls its model calls
    retried: Callable[[dict[str, Any]], bool] = field(default=lambda _args: True)

    def attempts_left(self, attempts: int, args: dict[str, Any]) -> bool:
        return attempts < len(self.waits) and self.retried(args)

    def get_retry_decision(self, *, exception: BaseException, job: Job) -> Optional[RetryDecision]:
        if not self.attempts_left(job.attempts, dict(job.task_kwargs)):
            return None
        return RetryDecision(retry_in={"seconds": self.waits[job.attempts]})


MINUTE, HOUR = 60, 3600
AGAIN = (60, 300, 900)
RETRIED_STEPS = ("diagnose", "root_cause", "fix", "replay")  # of loop_job; the automatic chain goes on to place calls

JOBS: dict[TaskName, Spec] = {
    "score_conversation": Spec("fast", 15 * MINUTE, (10, 60, 300), "conv:{call_id}", "score:{call_id}", source="eval"),
    "fetch_recording": Spec("fast", 5 * MINUTE, AGAIN, "conv:{call_id}", "rec:{call_id}", source="eval"),
    "transcribe": Spec("fast", 25 * MINUTE, (60,), "conv:{call_id}", "stt:{call_id}", source="eval"),
    "finish_elevenlabs": Spec("fast", 15 * MINUTE, AGAIN, "conv:{call_id}", "el:{call_id}", source="eval"),
    "evaluate_alerts": Spec("fast", MINUTE, (10, 60, 300), "alerts:{project_id}", "alerts:{project_id}"),
    "deliver_alert": Spec("fast", 30, _doubling(10, 5), "alert:{alert_id}"),
    "purge_conversation": Spec("fast", 5 * MINUTE, _doubling(60, 10), waiting="purge:{deleted_id}"),
    "erase_deleted": Spec("slow", 30 * MINUTE, AGAIN, "erase", "erase"),
    "bulk_rescore": Spec("slow", 20 * MINUTE, AGAIN, source="eval"),
    "restate_metric": Spec("slow", 30 * MINUTE, AGAIN, "metric:{metric_id}", "restate:{metric_id}:{to_version}", source="eval"),
    # one project at a time, and a minute or so per job, so that it holds up nobody in its lane
    "copy_results": Spec("slow", 30 * MINUTE, AGAIN, "copy", "copy:{project_id}"),
    "settle_move": Spec("fast", 5 * MINUTE, AGAIN, "conv:{call_id}", "move:{call_id}"),
    "loop_job": Spec("slow", 45 * MINUTE, (60,), "agent:{agent_id}", "loop:{agent_id}:{step}",
                     retried=lambda args: args.get("step") in RETRIED_STEPS, source="loop"),
    "publish_version": Spec("slow", 2 * MINUTE, (), "agent:{agent_id}", "publish:{agent_id}:{number}", first=True, source="loop"),
    "run_simulation": Spec("slow", 15 * MINUTE, (), waiting="sim:{sim_id}", source="simulate"),
    "run_uat": Spec("long", HOUR, (), "agent:{agent_id}", "uat:{agent_id}:{number}", first=True, source="simulate"),
    "run_confirm": Spec("long", HOUR, (), "agent:{agent_id}", "confirm:{agent_id}:{number}", first=True, source="simulate"),
    "run_test_suite": Spec("long", 3 * HOUR, (), "test_run:{suite_run_id}", "test_run:{suite_run_id}", first=True, source="simulate"),
    "build_insights": Spec("long", HOUR, (60,), "facet:{facet_id}", "facet:{facet_id}", source="insights"),
    "poll_sources": Spec("fast", MINUTE, (), "poll_sources", "poll_sources", cron="* * * * *"),
    "pull_source": Spec("long", HOUR, AGAIN, "source:{source_id}", "source:{source_id}"),
    "replay_unstored": Spec("slow", 10 * MINUTE, (), "replay_unstored", "replay_unstored", cron="*/5 * * * *"),
    "sweep": Spec("slow", 10 * MINUTE, (), "sweep", "sweep", cron="*/5 * * * *"),
    "retention": Spec("slow", HOUR, (), "retention", "retention", cron="0 2 * * *"),
    # no lock: a copy killed while it ran would block every later one, and nothing would be recovered any more
    "recover_stalled": Spec("fast", MINUTE, (), "", "recover", cron="* * * * *", first=True),
}
assert set(JOBS) == set(get_args(TaskName))
NEEDS_LOCK = ("purge_conversation", "bulk_rescore", "run_simulation")  # conv:, metric:, agent:, which their arguments do not name


def enqueue(db: Session, task: TaskName, *, lock: Optional[str] = None, queueing_lock: Optional[str] = None,
            schedule_in_s: float = 0, queue: Optional[Queue] = None, **args: JsonValue) -> bool:
    """Have `task` run once this session commits; a rollback takes it back. What is not given comes from JOBS. False: an
    equal job is already waiting. Arguments are ids, step names and numbers, never conversation text, numbers of
    callers or keys: the row is readable to whoever reads the database.

    A second transaction with the same queueing lock waits here until the first one ends."""
    spec = JOBS[task]
    if lock is None and task in NEEDS_LOCK:
        raise ValueError(f"{task} needs its lock named")
    lock = lock or spec.lock.format(**args) or None
    queueing_lock = queueing_lock or spec.waiting.format(**args) or None
    try:
        with db.begin_nested():  # or the duplicate's error would end the caller's whole transaction
            # Asked for in here, not before: the session sends SAVEPOINT only when its connection is used inside the block.
            raw = db.connection().connection.driver_connection
            app.configure_task(task, connection=raw, queue=queue or spec.queue, lock=lock, lock_mode="mutex", queueing_lock=queueing_lock, priority=int(spec.first),
                               schedule_in={"seconds": schedule_in_s} if schedule_in_s > 0 else None).defer(**args)
    except exceptions.AlreadyEnqueued:
        return False
    return True


def add_to_waiting(db: Session, queueing_lock: str, **args: JsonValue) -> bool:
    """Give the job that waits under this queueing lock these arguments too, if any. Its row stays locked until this session
    commits, so no worker takes it before (they pass over locked rows). False: none waits."""
    changed = db.execute(text("UPDATE procrastinate_jobs SET args = args || CAST(:a AS jsonb) WHERE queueing_lock = :q AND status = 'todo'"),
                         {"a": json.dumps(args), "q": queueing_lock})
    return bool(cast(CursorResult[Any], changed).rowcount)


def began(db: Session, job_id: int) -> Optional[datetime]:
    """When the job's first attempt began, on this machine's clock: the database's may differ."""
    ago = db.scalar(text("SELECT now() - min(at) FROM procrastinate_events WHERE job_id = :i AND type = 'started'"), {"i": job_id})
    return utcnow() - ago if ago is not None else None
