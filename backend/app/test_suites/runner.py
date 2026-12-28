# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Job run_test_suite: the conversations of one run, four at a time and one per test profile's account, each committed as
it finishes."""
from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any, Optional
from uuid import uuid4

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from .. import intake_body, intake_mask
from ..db import session_scope
from ..enums import CallEnvironment, CallStatus, Channel, TestExecutionMode, TestResultStatus, TestRunStatus
from ..eval import sandbox
from ..latency import latency_stats
from ..models import CallLog, Project, SuiteResult, SuiteRun, TestCheck, utcnow
from ..services import conversations, ingest
from ..services import test_suites as service
from ..services.errors import DomainError
from . import grading, voice_runner
from . import target as chat
from .conversation import Talk, converse, masked_with

log = logging.getLogger(__name__)

PARALLEL = 4
INTERRUPTED = "Interrupted before it finished. Run it again."
UNFINISHED = (TestResultStatus.QUEUED, TestResultStatus.RUNNING)
ORDER = {"fail": 0, "error": 1, "not_applicable": 2, "pass": 3}


async def run(run_id: int) -> None:
    with session_scope() as db:
        found = db.get(SuiteRun, run_id, with_for_update=True)
        if found is None or found.status != TestRunStatus.QUEUED:
            return  # never run twice
        found.status, found.started_at = TestRunStatus.RUNNING, utcnow()
        job = {"run_id": run_id, "project_id": found.project_id, "agent_id": found.agent_id, "mode": str(found.execution_mode),
               "channel": found.channel, "snapshot": found.snapshot}
        waiting = db.execute(select(SuiteResult.id, SuiteResult.position).where(SuiteResult.run_id == run_id).order_by(SuiteResult.position)).all()
        try:
            job["cfg"] = service.model(db, db.get_one(Project, found.project_id))
        except DomainError as exc:  # it was there at launch
            job["cfg"], job["no_model"] = None, str(exc.detail)
    if job["cfg"] is None:
        stopped(run_id, job["no_model"])
        return
    sandbox.TENANT.set(str(job["project_id"]))  # a Python adapter runs as this project's code
    slots = asyncio.Semaphore(PARALLEL)
    accounts: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)  # by test profile id
    cases, repeats = job["snapshot"]["cases"], job["snapshot"]["repeats"]

    async def one(result_id: int, position: int) -> None:
        # Many staging bots keep their session under an account number, so two conversations of one profile would mix.
        # The account is taken before one of the four places, so that a conversation waiting for it holds none.
        profile = cases[position // repeats]["profile"] if job["mode"] == TestExecutionMode.LIVE_HTTP else None
        async with accounts[profile["id"]] if profile else nullcontext(), slots:
            try:
                await _result(job, result_id, position)
            except Exception as exc:  # noqa: BLE001 - one conversation never ends the run
                log.exception("test run %s: result %s failed", run_id, result_id)
                _save(result_id, TestResultStatus.INCONCLUSIVE, error=f"The conversation could not be completed ({type(exc).__name__})")

    await asyncio.gather(*(one(result_id, position) for result_id, position in waiting))
    with session_scope() as db:
        found = db.get(SuiteRun, run_id, with_for_update=True)
        if found is not None and found.status == TestRunStatus.RUNNING:
            found.status, found.finished_at = TestRunStatus.COMPLETED, utcnow()


async def _result(job: Mapping[str, Any], result_id: int, position: int) -> None:
    snapshot, cfg = job["snapshot"], job["cfg"]
    case = snapshot["cases"][position // snapshot["repeats"]]
    project_id = job["project_id"]
    live = job["mode"] == TestExecutionMode.LIVE_HTTP
    with session_scope() as db:
        result = db.get(SuiteResult, result_id)
        if result is None or result.status != TestResultStatus.QUEUED:
            return  # the suite was deleted, or the run was stopped
        result.status, result.started_at = TestResultStatus.RUNNING, utcnow()
    talk, started, error = Talk(), utcnow(), ""
    call: Optional[voice_runner.Call] = None
    try:
        target = snapshot["chat_target"] if live else None
        secret = None
        if target is not None:
            with session_scope() as db:
                secret = chat.secret_of(db, project_id, target)
        if job["channel"] == Channel.VOICE:  # a launch refuses one without a chat target
            call = await voice_runner.play(talk, project_id=project_id, cfg=cfg, case=case, target=snapshot["chat_target"], secret=secret,
                                           offline=snapshot["offline_voice"])
            error = call.error
        else:
            await converse(talk, cfg=cfg, case=case, agent=snapshot["agent"], target=target, secret=secret)
    except Exception as exc:  # noqa: BLE001 - the bot's or the model's failure: inconclusive, with what was said
        error, talk.ended = str(exc) or type(exc).__name__, "error"
    measured: dict[str, Any] = {"turns": talk.sent, "ended_reason": talk.ended,
                                "avg_latency_ms": round(sum(talk.latencies_ms) / len(talk.latencies_ms)) if talk.latencies_ms else None}
    call_id = await _store(job, result_id, case["name"], talk, started) if talk.turns else None
    if call is not None:
        measured["voice"] = await voice_runner.record(project_id, call_id, call, case, talk)
    checks: list[TestCheck] = []
    if not error:
        checks = await grading.statements(cfg, talk.turns, case["expected_outcome"])
        if call_id is not None:
            checks += await grading.metrics(call_id, case["metric_ids"])
        if call is not None:
            checks = await voice_runner.checks(cfg, call, case, checks, project_id=project_id, talk=talk)
        checks.sort(key=lambda c: ORDER[c["status"]])
    status = TestResultStatus.INCONCLUSIVE if error else grading.verdict([c for c in checks if c.get("verdict_role") != "observational"])
    # graded on what was really said; what is kept of it is masked
    said = [check.get(field) or "" for check in checks for field in ("quote", "explanation")]
    *masked, error = await _masked(project_id, case["name"], talk.turns, [*said, error[:1000]])
    for check, quote, explanation in zip(checks, masked[::2], masked[1::2], strict=True):
        check["explanation"] = explanation
        if "quote" in check:
            check["quote"] = quote
    _save(result_id, status, checks=checks, metrics=measured, error=error)


async def _masked(project_id: int, case_name: str, turns: list[dict[str, Any]], texts: list[str]) -> list[str]:
    """What is written about a conversation, masked with it."""
    if not any(texts):
        return texts
    return await asyncio.to_thread(intake_mask.mask_value, project_id, await masked_with(project_id, case_name, turns, texts))


async def _store(job: Mapping[str, Any], result_id: int, case_name: str, talk: Talk, started: Any) -> int:
    """The conversation, saved as any other is, in the environment `test` and linked to its result at once."""
    rec: dict[str, Any] = {
        "external_id": f"test-{job['run_id']}-{result_id}-{uuid4().hex[:8]}",
        "transcript": [dict(turn) for turn in talk.turns],
        "duration_s": talk.turns[-1]["end_time"],
        "call_started_at": started,
        "ended_reason": talk.ended,
        "metadata": {"test_run_id": job["run_id"], "test_result_id": result_id, "test_case": case_name, "execution_mode": job["mode"]},
    }
    if talk.latencies_ms:  # a model standing in for the bot says nothing about the bot's speed
        rec["latency"] = latency_stats(rec["transcript"])
    rec = await intake_mask.mask_record_async(job["project_id"], rec)
    with session_scope() as db:
        call = ingest._upsert(db, job["project_id"], job["agent_id"], "api", rec, environment=CallEnvironment.TEST)
        call.channel, call.status = job["channel"], CallStatus.STORED
        db.flush()
        conversations.write_fact(db, call)
        result = db.get(SuiteResult, result_id)
        if result is not None:
            result.call_log_id = call.id
        return call.id


def _save(result_id: int, status: TestResultStatus, *, checks: Optional[list[TestCheck]] = None, metrics: Optional[dict[str, Any]] = None, error: str = "") -> None:
    with session_scope() as db:
        result = db.get(SuiteResult, result_id, with_for_update=True)
        if result is None or result.status not in UNFINISHED:
            return
        # a bot can say half an emoji or a NUL: one stored as it came made the whole run unreadable
        result.status, result.error, result.finished_at = status, intake_body._storable(error), utcnow()
        result.checks, result.metrics = intake_body._storable(list(checks or [])), intake_body._storable(metrics or {})


# a run that ended early


def _fail(db: Session, run: SuiteRun, reason: str) -> None:
    run.status, run.error, run.finished_at = TestRunStatus.FAILED, reason, utcnow()
    results = db.scalars(select(SuiteResult).where(SuiteResult.run_id == run.id).with_for_update()).all()
    for result in results:
        if result.status in UNFINISHED:
            result.status, result.error, result.finished_at = TestResultStatus.INCONCLUSIVE, reason, utcnow()
    ids = [r.call_log_id for r in results if r.call_log_id is not None]
    for call in db.scalars(select(CallLog).where(CallLog.id.in_(ids), CallLog.status == CallStatus.EVALUATING).with_for_update()):
        call.status, call.error = CallStatus.FAILED, reason


def stopped(run_id: int, reason: str) -> None:
    """The job ended early. It is never tried again: the bot may already have acted on what it was told."""
    with session_scope() as db:
        run = db.get(SuiteRun, run_id, with_for_update=True)
        if run is not None and run.status in (TestRunStatus.QUEUED, TestRunStatus.RUNNING):
            _fail(db, run, reason)


def reconcile() -> int:
    """Runs on record that no job does any more. The rows are locked first and their jobs looked at then: a launch commits
    its run with its job."""
    found = 0
    with session_scope() as db:
        active = select(SuiteRun).where(SuiteRun.status.in_((TestRunStatus.QUEUED, TestRunStatus.RUNNING))).with_for_update(skip_locked=True)
        for run in db.scalars(active).all():
            if not db.scalar(text("SELECT EXISTS (SELECT FROM procrastinate_jobs WHERE task_name = 'run_test_suite' AND status IN ('todo', 'doing') "
                                  "AND (args->>'suite_run_id')::int = :i)"), {"i": run.id}):
                _fail(db, run, INTERRUPTED)
                found += 1
    return found
