# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The loop's background jobs: diagnose, root cause, fix, replay and the automatic chain."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from datetime import datetime, timedelta
from types import CoroutineType
from typing import Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field, JsonValue
from sqlalchemy import String, cast, select, text
from sqlalchemy.orm import Session, object_session

from .. import fixer, issue_merge, loop_stages, memory, platform_ids, prompt_versions, root_cause, stack
from ..config import settings
from ..db import session_scope
from ..github_sync.client import GitHubClient, GitHubError
from ..github_sync.source import EmptyFolder, GitHubRepoSource
from ..rca.local_source import LocalRepoSource, RepoUnavailable
from ..rca.types import RepoSnapshot, RepoSource
from ..principal import Principal
from . import evidence as evidence_store
from . import jobs
from . import scores as scores_service
from .. import simulation
from ..simulation import production
from ..integrations.elevenlabs import ElevenLabsClient, first_message_of
from ..providers.llm import LLMError
from ..security import decrypt_secret
from ..models import (
    Agent,
    AgentVersion,
    AgentVersionRow,
    CallLog,
    Credential,
    Issue,
    Metric,
    Project,
    RootCauseResult,
    Score,
    SetAsideHunk,
    SmeNote,
    utcnow,
)
from ..tracker_models import AgentRepository
from ..enums import CallEnvironment, IssueStatus, RepoSourceKind, ScoreStatus, VersionSource, VersionStatus
from .errors import Conflict, DomainError, Invalid, NotFound, UpstreamFailed


log = logging.getLogger(__name__)
CONCURRENCY = 3


EVIDENCE_CAP = issue_merge.EVIDENCE_CAP  # conversations kept as evidence per issue


DIAGNOSE_BATCH = 25  # failing conversations read per Diagnose press


PROPOSE_BATCH = 5  # issues per drafting call: twenty at once made long replies that broke


class AgentVersionOut(AgentVersionRow):
    """A version as the loop shows it: its row and what is worked out from its test record (_version_out)."""

    unreplayed: int  # conversations its issues gained since the replay
    green: bool
    uat_status: str  # "" | running | passed | failed | untested (nothing could test it on the agent's platform)
    stale: bool
    releasable: bool


class AutoState(TypedDict):
    """The automatic chain's last word for an agent."""

    state: Literal["fix", "replay", "uat", "done", "stopped"]
    text: str
    at: str


class LoopJobStarted(TypedDict):
    status: Literal["running", "done", "failed"]


class LoopJob(LoopJobStarted, total=False):
    """A background step (Find issues, Draft fix, root cause analysis) of an agent: what its record holds. A running job
    has only its status and start; a finished one the rest, and Find issues also its counts."""

    started_at: str
    finished_at: str
    text: str
    error: str
    queued: list[int]  # conversations waiting for the next Find issues run, or issues for the next root cause analysis
    issue_ids: list[int]  # the issues a root cause analysis reads, or a Draft fix is drafting (a job from before this was kept has none)
    set_aside: list[SetAsideHunk]  # a Draft fix whose every edit was set aside
    failing: int
    new: int
    updated: int
    returning: int
    merged: int
    merged_ids: list[list[int]]
    merged_names: list[str]


class DiagnoseCounts(TypedDict):
    """What a Find issues pass did to the agent's issues (the count of each, and which merged into which)."""

    new: int
    updated: int  # counts the returning ones
    returning: int
    merged: int  # issues that were there before the pass and were folded into another such issue
    merged_ids: list[list[int]]  # [gone, kept]
    merged_names: list[str]


class DiagnoseJobCounts(DiagnoseCounts):
    failing: int  # the agent's failing conversations when the pass ended


class LoopSettings(TypedDict):
    auto: bool
    auto_default: bool
    auto_set: bool  # the project chose; false: it follows auto_default
    root_cause: bool  # Find issues goes on to a root cause analysis; off unless the project switched it on


class VersionAnswer(TypedDict):
    version: AgentVersionOut


def _versions(db: Session, agent: Agent) -> list[AgentVersion]:
    return db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent.id).order_by(AgentVersion.number)).all()  # pyright: ignore[reportReturnType]


def _version_out(version: AgentVersion) -> AgentVersionOut:
    test = version.test or {}
    rows = test.get("rows") or []
    controls = test.get("controls") or {}
    # conversations its issues gained since the replay (a merge, new evidence) were not replayed: not green until they are
    missing = loop_stages.unreplayed(object_session(version), version)
    unreplayed = len({c for ids in missing.values() for c in ids})
    green = bool(rows) and all(r.get("passed") == r.get("total") for r in rows) and controls.get("passed") == controls.get("total") and not missing
    uat = loop_stages.uat_of(version)
    uat_status = uat.get("status") or ""
    stale = _stale(version)
    d: AgentVersionOut = {
        **version.as_dict(), "test": {**test, "uat": uat} if uat else test, "unreplayed": unreplayed, "green": green, "uat_status": uat_status, "stale": stale,
        # a stale draft cannot be released (deploy refuses it), whatever its UAT said
        # an untested one can be, but deploy also wants a person to say so (DeployIn.accept_untested)
        "releasable": green and uat_status in ("passed", "untested") and not stale,
    }
    if version.status == VersionStatus.SET_ASIDE or (version.source == VersionSource.FIX and version.status == VersionStatus.DRAFT and not version.issue_ids):
        d["releasable"] = False  # its issues all left it: it fixes nothing on record
    return d


def _stale(version: AgentVersion) -> bool:
    """A loop draft whose changes sit on a prompt that is no longer the agent's: releasing it would undo whatever
    changed the prompt since (a Setup edit, a sync, a rollback). Revising it rebuilds it on the current prompt."""
    if version.source != VersionSource.FIX or version.status != VersionStatus.DRAFT:
        return False
    db = object_session(version)
    agent = db.get(Agent, version.agent_id) if db is not None else None
    if agent is None:
        return False
    base = _base_prompt(_versions(db, agent), version)  # pyright: ignore[reportArgumentType]
    return base is not None and not prompt_versions.same(base, agent.description)


def _base_prompt(versions: list[AgentVersion], draft: AgentVersion) -> Optional[str]:
    """The prompt a draft's changes sit on: recorded on the draft when it was made (a version numbered between the two
    can be a Setup edit saved while the fix was being drafted); for older drafts the version before it."""
    if draft.base_prompt is not None:
        return draft.base_prompt
    root = loop_stages.built_on(versions, draft)
    return root.prompt if root is not None else None


async def platform_first_message(db: Session, agent: Agent) -> str:
    """The opening line the ElevenLabs agent speaks today, read from the platform; "" for other agents or on any error."""
    agent_id = (agent.provider_config or {}).get("agent_id") or ""
    if agent.provider != "elevenlabs" or platform_ids.sync_error(agent.provider, agent.provider_config):
        return ""  # no id, or one that is not an ElevenLabs id: never read some other path on the platform
    try:
        key = stack.require_secret(db, agent.project_id, "elevenlabs", agent.credential_id).value
        return first_message_of(await asyncio.wait_for(ElevenLabsClient(key).get_agent(agent_id), timeout=15))
    except Exception:  # noqa: BLE001 - drafting and replay must not fail because the platform could not be read
        return ""


async def current_first_message(db: Session, agent: Agent, own: Optional[str], versions: list[AgentVersion]) -> str:
    """The opening line that applies: the version's own (`own`), else the newest released version's, else the platform's.
    Only ElevenLabs agents have one; for others this is always ""."""
    if agent.provider != "elevenlabs":
        return ""
    if own is not None:
        return own
    released = [v for v in versions if v.status in (VersionStatus.LIVE, VersionStatus.RETIRED) and v.first_message is not None]
    newest = max(released, key=lambda v: v.number).first_message if released else None
    if newest is not None:
        return newest
    return await platform_first_message(db, agent)


def _llm(db: Session, p: Principal):
    try:
        return stack.judge_llm(db, p.project)
    except stack.MissingCredential as exc:
        raise Invalid(str(exc)) from exc


# background jobs
#
# Find issues, Draft fix and Replay take minutes; Cloudflare gives a request about 100 s. Each runs as a job: the
# request records it as running and answers at once, the page polls GET /loop. Find issues, Draft fix and the root cause analysis are recorded
# on the agent (`agent.loop_jobs[step]`), a replay on its draft (`version.test["replay"]`), each as
# {status: running | done | failed, started_at, finished_at, text, error}. A second run of the same step is refused
# while one runs (a note's Find issues, and an analysis of another issue, wait in `queued` instead and run when it ends).
#
# The work is a `loop_job` in the queue (services/jobs.py), one at a time per agent. A run on record whose job is gone was cut
# off: `reconcile` records it as failed, and until then a read older than JOB_STALE_AFTER shows it so, without saving that.
# Every write re-reads the row under FOR UPDATE and changes a job only if it is still the run it expects (same started_at).

RUN_INLINE = False  # tests flip this to run a job inside its request


JOB_INTERRUPTED = "Interrupted: the server restarted during this run. Start it again."


JOB_STALE_AFTER = timedelta(minutes=30)  # a run this old with no job in the queue was cut off


RECONCILE_AFTER = timedelta(minutes=5)  # a run gets its job right after it is recorded


BUSY = {
    "diagnose": "Find issues is already running for this agent. Wait for it to finish.",
    "fix": "A fix is already being drafted for this agent. Wait for it to finish.",
    "replay": "This version is already being replayed. Wait for it to finish.",
    "root_cause": "This issue is already being analysed. Wait for it to finish.",
}


# Set while a job runs that is tried again when it fails: its record then stays "running" until the last attempt.
_another_attempt: ContextVar[bool] = ContextVar("another_attempt", default=False)


def _job_of(agent: Agent, step: str, version: Optional[AgentVersion] = None) -> dict[str, Any]:
    if step == "replay":
        return dict(((version.test or {}) if version is not None else {}).get("replay") or {})
    return dict((agent.loop_jobs or {}).get(step) or {})


def _job_now(agent: Agent, step: str, version: Optional[AgentVersion] = None) -> dict[str, Any]:
    """The job as the page shows it: one that is running on record but was cut off long ago (_orphaned) reads as failed."""
    job = _job_of(agent, step, version)
    number = version.number if version is not None else None
    if job.get("status") != "running" or not _orphaned(agent.id, step, number, job):
        return job
    # a job saves its result before its task ends: it may have done both since this request read the row
    row = agent if version is None else version
    if (db := object_session(row)) is not None:
        db.refresh(row)
        job = _job_of(agent, step, version)
    return {**job, "status": "failed", "error": JOB_INTERRUPTED} if job.get("status") == "running" else job


def _job_out(agent: Agent, step: str) -> Optional[LoopJob]:
    job = {k: v for k, v in _job_now(agent, step).items() if k != "by"}
    return LoopJob(**job) if job else None


def _version_now(agent: Agent, version: AgentVersion) -> AgentVersionOut:
    out = _version_out(version)
    if replay := _job_now(agent, "replay", version):
        out["test"] = {**(out["test"] or {}), "replay": replay}
    return out


def _put_job(agent: Agent, step: str, version: Optional[AgentVersion], job: dict[str, Any]) -> None:
    if step == "replay" and version is not None:
        version.test = {**(version.test or {}), "replay": job}
    else:
        agent.loop_jobs = {**(agent.loop_jobs or {}), step: job}


def _task_alive(agent_id: int, step: str, number: Optional[int]) -> bool:
    """Whether a job that runs this step waits or runs. The automatic chain runs Draft fix and Replay itself."""
    steps = [step, "auto"] if step in ("fix", "replay") else [step]
    with session_scope() as db:
        return db.scalar(text("""SELECT EXISTS (SELECT FROM procrastinate_jobs WHERE task_name = 'loop_job' AND status IN ('todo', 'doing')
                AND (args->>'agent_id')::int = :agent AND args->>'step' = ANY(:steps)
                AND (args->>'step' <> 'replay' OR (args->'args'->>'number')::int = :number))"""), {"agent": agent_id, "steps": steps, "number": number}) or False


def _job_running(db: Session, agent: Agent, step: str, version: Optional[AgentVersion] = None) -> bool:
    """Whether the step runs now: on record as running and not cut off (see _orphaned). Reads only; a caller about to
    start the step writes over a cut-off run under its row lock."""
    job = _job_of(agent, step, version)
    number = version.number if step == "replay" and version is not None else None
    return job.get("status") == "running" and not _orphaned(agent.id, step, number, job)


def _orphaned(agent_id: int, step: str, number: Optional[int], job: dict[str, Any]) -> bool:
    """Running on record, started longer ago than JOB_STALE_AFTER, and no job in the queue: it was cut off."""
    try:
        young = utcnow() - datetime.fromisoformat(job.get("started_at") or "") <= JOB_STALE_AFTER
    except ValueError:
        young = False
    return not young and not _task_alive(agent_id, step, number)


def _update_job(agent_id: int, step: str, number: Optional[int], started_at: Optional[str], **fields: object) -> bool:
    """Change one run of a job, in its own transaction: the row is read again under FOR UPDATE and changed only when
    that run (`started_at`) is still the one on record and running, so no copy read earlier can overwrite a newer
    state. True when it changed something."""
    with session_scope() as db:
        agent = db.scalars(select(Agent).where(Agent.id == agent_id).with_for_update(key_share=True)).first()
        if agent is None:
            return False
        version = None
        if step == "replay":
            version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number).with_for_update(key_share=True)).first()
            if version is None:
                return False
        job = _job_of(agent, step, version)
        if job.get("status") != "running" or job.get("started_at") != started_at:
            return False
        _put_job(agent, step, version, {**job, **fields})
        return True


def _new_job(step: str, ids: Optional[list[int]]) -> dict[str, Any]:
    job: dict[str, Any] = {"status": "running", "started_at": utcnow().isoformat()}
    return {**job, "issue_ids": ids} if step in ("root_cause", "fix") and ids is not None else job


def _start_job(db: Session, agent: Agent, step: str, queue: Optional[list[int]] = None, by: str = "", ids: Optional[list[int]] = None) -> bool:
    """Record a Find issues, Draft fix or root cause job as running, under the agent's row lock. When one already runs:
    with `queue` (a note's conversations, the issues to analyse) they wait on it and False comes back; otherwise 409.
    `ids`: the issues a Draft fix is drafting for, kept on the job so the page marks only their rows."""
    db.refresh(agent, with_for_update={"key_share": True})
    if _job_running(db, agent, step):
        if queue:
            job = _job_of(agent, step)
            _put_job(agent, step, None, {**job, "queued": sorted({*(job.get("queued") or []), *queue})})
            db.commit()
            return False
        db.rollback()
        raise Conflict(BUSY[step])
    _put_job(agent, step, None, {**_new_job(step, ids if step == "fix" else queue), **({"by": by} if by else {})})  # who asked: not for the queue's arguments
    db.commit()
    return True


def _take_queued(agent_id: int, step: str = "diagnose") -> list[int]:
    """What waited on the job that just ended (conversations on Find issues, issues on a root cause analysis): it starts
    the next run (recorded as running now, under the row lock), or [] when nothing waited."""
    with session_scope() as db:
        agent = db.scalars(select(Agent).where(Agent.id == agent_id).with_for_update(key_share=True)).first()
        job = _job_of(agent, step) if agent is not None else {}
        queued = list(job.get("queued") or [])
        if not queued or job.get("status") == "running":
            return []
        _put_job(agent, step, None, _new_job(step, queued))  # pyright: ignore[reportArgumentType]
        return queued


async def _launch[T](make: Callable[[bool], CoroutineType[Any, Any, T]], agent_id: int, step: str, number: Optional[int] = None, **args: JsonValue) -> Optional[T]:
    """Queue the step, with what `run_step` needs in `args` (None at once), or, with RUN_INLINE, run what `make(reraise)`
    builds inside this request, where its errors reach the caller as before and its result comes back."""
    if RUN_INLINE:
        return await make(True)
    if number is not None:
        args["number"] = number
    with session_scope() as db:
        jobs.enqueue(db, "loop_job", queueing_lock=f"loop:{agent_id}:{step}" + (f":{number}" if number is not None else ""), agent_id=agent_id, step=step, args=args)
    return None


async def run_step(agent_id: int, step: str, args: dict[str, Any], *, again: bool) -> None:
    """The `loop_job` job. `again`: another attempt follows if this one fails."""
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        if agent is None:
            return
        project_id, by = agent.project_id, str(_job_of(agent, step).get("by") or "") if step == "fix" else ""
    _another_attempt.set(again)
    if step == "diagnose":
        await run_diagnose(agent_id, project_id, args.get("call_ids"), again, args.get("limit"), bool(args.get("only_new")))
    elif step == "root_cause":
        await run_root_cause(agent_id, project_id, args["issue_ids"], again)
    elif step == "fix":
        await run_fix(agent_id, project_id, args["issue_ids"], args.get("base_version"), again, by, bool(args.get("fresh")))
    elif step == "replay":
        await run_replay(agent_id, project_id, args["number"], again)
    elif step == "auto":
        await auto_chain(agent_id, project_id)
    else:
        raise ValueError(f"no loop step named {step}")


def stopped(agent_id: int, step: str, args: dict[str, Any], reason: str, again: bool) -> None:
    """The job of a step ended early (its time was up, its worker was stopped or killed)."""
    if again:
        return
    with session_scope() as db:
        agent = db.scalars(select(Agent).where(Agent.id == agent_id).with_for_update(key_share=True)).first()
        if agent is None:
            return
        for name in ("fix",) if step == "auto" else (step,) if step != "replay" else ():
            if (job := _job_of(agent, name)).get("status") == "running":
                _put_job(agent, name, None, _cut_off(job, reason))
        if step in ("replay", "auto"):
            wanted = select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.source == VersionSource.FIX)
            for version in db.scalars(wanted.where(AgentVersion.number == args["number"]) if step == "replay" else wanted):
                if (job := _job_of(agent, "replay", version)).get("status") == "running":
                    _put_job(agent, "replay", version, _cut_off(job, reason))
        if step == "auto" and (auto_of(agent) or {}).get("state") in AUTO_BUSY:
            _put_job(agent, "auto", None, dict(_auto_state("stopped", reason)))


def reconcile() -> int:
    """Runs on record whose job is gone (the server went down between the two, or came from a release without a queue):
    record them as failed. Returns how many."""
    now, found = utcnow(), 0
    running = "%running%"  # a cheap filter in SQL; the JSON is checked exactly below

    def gone(agent_id: int, step: str, job: dict[str, Any], number: Optional[int] = None) -> bool:
        if job.get("status") != "running":
            return False
        try:
            young = now - datetime.fromisoformat(job.get("started_at") or "") < RECONCILE_AFTER
        except ValueError:
            young = False
        return not young and not _task_alive(agent_id, step, number)

    with session_scope() as db:
        for agent in db.scalars(select(Agent).where(cast(Agent.loop_jobs, String).like(running)).with_for_update(key_share=True)):
            for step in ("diagnose", "fix", "root_cause"):
                if gone(agent.id, step, job := _job_of(agent, step)):
                    _put_job(agent, step, None, _cut_off(job, JOB_INTERRUPTED))
                    found += 1
        wanted = select(AgentVersion).where(AgentVersion.source == VersionSource.FIX, cast(AgentVersion.test, String).like(running))
        for version in db.scalars(wanted.with_for_update(key_share=True)):
            job = dict((version.test or {}).get("replay") or {})
            if gone(version.agent_id, "replay", job, version.number):
                version.test = {**version.test, "replay": _cut_off(job, JOB_INTERRUPTED)}
                found += 1
    return found


def _cut_off(job: dict[str, Any], reason: str) -> dict[str, Any]:
    return {**job, "status": "failed", "error": reason, "finished_at": utcnow().isoformat()}


def _job_error(exc: BaseException) -> str:
    """What the page shows for a failed job: the message, not the exception's class."""
    if isinstance(exc, DomainError):
        return str(exc.detail)[:600]
    if isinstance(exc, LLMError):
        return str(exc)[:600]
    return f"{type(exc).__name__}: {exc}"[:600]


def _started_at(agent_id: int, step: str, number: Optional[int]) -> Optional[str]:
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number)).first() if step == "replay" else None
        return _job_of(agent, step, version).get("started_at") if agent is not None else None


async def _run_job[T](agent_id: int, step: str, number: Optional[int], work: Callable[[], Awaitable[tuple[T, str] | tuple[T, str, Mapping[str, object]]]], reraise: bool = False) -> Optional[T]:
    """Run `work()` (which returns (result, summary)) as the job and record how it ended; its result, or None when it
    failed (reraise: the error is raised after it is recorded)."""
    started = _started_at(agent_id, step, number)
    status, error, text, extra, ended = "failed", "", "", {}, True
    try:
        out = await work()  # (result, summary) or (result, summary, more fields for the job)
        result, text = out[0], out[1]
        extra = out[2] if len(out) > 2 else {}
        status, error = "done", ""
        return result
    except asyncio.CancelledError:  # out of time, or the worker stops: `stopped` says so
        ended = False
        raise
    except Exception as exc:  # noqa: BLE001 - a job reports how it failed on the page instead of dying silently
        if _another_attempt.get() and not isinstance(exc, DomainError):  # another attempt would refuse it as well
            ended = False
            raise
        error = _job_error(exc)
        if getattr(exc, "set_aside", None):  # every edit set aside: keep them on the job, to show them
            extra = {"set_aside": exc.set_aside}  # pyright: ignore[reportAttributeAccessIssue]
        if reraise and not _another_attempt.get():
            raise
        return None
    finally:
        if ended:
            _update_job(agent_id, step, number, started, status=status, error=error, text=text, finished_at=utcnow().isoformat(), **extra)


def _job_context(db: Session, agent_id: int, project_id: int, by: str = "") -> tuple[Agent, Principal]:
    """The agent and a principal for a job; `by` is who started it, so what it makes says who."""
    project, agent = db.get(Project, project_id), db.get(Agent, agent_id)
    if project is None or agent is None or agent.project_id != project_id:
        raise NotFound("The agent is gone")
    return agent, Principal(project=project, user={"email": by} if by else None)


# the automatic chain, per project


def auto_on(project: Optional[Project]) -> bool:
    """Whether a new or returning root cause goes on to a fix, a replay and UAT by itself in this project. A project
    that never chose follows the server default (LOOP_AUTO), so existing projects keep the behaviour they had."""
    chosen = ((project.settings if project is not None else None) or {}).get("loop_auto")
    return chosen if isinstance(chosen, bool) else bool(settings.loop_auto)


def root_cause_on(project: Optional[Project]) -> bool:
    """Whether Find issues goes on to analyse the cause of the issues it touched. Off unless the project chose it: every
    issue costs up to root_cause.CONVERSATIONS more model calls."""
    return ((project.settings if project is not None else None) or {}).get("loop_root_cause") is True


def _auto_settings(project: Project) -> LoopSettings:
    return {"auto": auto_on(project), "auto_default": bool(settings.loop_auto), "auto_set": isinstance((project.settings or {}).get("loop_auto"), bool),
            "root_cause": root_cause_on(project)}


def _failing_query(project_id: int, agent: Agent):
    """The agent's failing conversations Diagnose may read."""
    # UAT calls and test runs test a draft and stay out, except one an expert wrote a note on: that note goes round the loop like any other.
    # The loop's simulated check calls stay out too: recheck diagnoses them against the released issue (loop_stages.recheck)
    noted = select(SmeNote.call_log_id).where(SmeNote.project_id == project_id)
    return select(CallLog).where(
        CallLog.project_id == project_id, CallLog.agent_id == agent.id, CallLog.success.is_(False),
        production() | CallLog.id.in_(noted),
    )


def _failing_count(db: Session, agent: Agent) -> int:
    """How many failing production conversations the loop page lists for the agent (GET /calls, at most 50)."""
    q = select(CallLog.id).where(CallLog.project_id == agent.project_id, CallLog.agent_id == agent.id, CallLog.success.is_(False), production())
    return len(db.scalars(q.limit(50)).all())


def _diagnose_calls(db: Session, agent: Agent, project_id: int, call_ids: Optional[list[int]], limit: Optional[int] = None, only_new: bool = False) -> list[CallLog]:
    """The failing conversations one Diagnose press reads: `limit` caps a press with no call_ids. `only_new`:
    just the ones no issue cites and diagnosis has not read, never a batch filled up with the others."""
    q = _failing_query(project_id, agent)
    if call_ids:
        # exactly the conversations asked for, however old
        return list(db.scalars(q.where(CallLog.id.in_(call_ids)).order_by(CallLog.created_at.desc()).limit(50)).all())
    # the backlog first: conversations no issue cites and diagnosis has not read, then the newest
    everyone = db.scalars(q.order_by(CallLog.created_at.desc(), CallLog.id.desc())).all()
    cited = {e.get("call_id") for i in db.scalars(select(Issue).where(Issue.agent_id == agent.id)).all() for e in i.evidence or []}
    fresh = [c for c in everyone if c.id not in cited]
    examined = loop_stages._examined(db, [c.id for c in fresh])
    first = [c for c in fresh if c.id not in examined]
    batch = min(limit or DIAGNOSE_BATCH, DIAGNOSE_BATCH)
    if only_new:
        return first[:batch]
    picked = {c.id for c in first[:batch]}
    return first[:batch] + [c for c in everyone if c.id not in picked][: max(0, batch - len(picked))]


async def run_diagnose(agent_id: int, project_id: int, call_ids: Optional[list[int]] = None, reraise: bool = False, limit: Optional[int] = None, only_new: bool = False) -> None:
    """The Find issues job; then, as runs of their own, the conversations that were queued on it meanwhile."""
    while True:
        await _run_job(agent_id, "diagnose", None, lambda ids=call_ids, cap=limit, new=only_new: _diagnose_work(agent_id, project_id, ids, cap, new), reraise)
        call_ids, limit, only_new = _take_queued(agent_id), None, False
        if not call_ids:
            return


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def diagnose_summary(read: int, counts: DiagnoseCounts) -> str:
    """"Analyzed 3 conversations: found 1 new issue, updated 2 issues (1 returning), merged 1 issue into another"."""
    parts = []
    if counts["new"]:
        parts.append(f"found {_plural(counts['new'], 'new issue')}")
    if counts["updated"]:
        parts.append(f"updated {_plural(counts['updated'], 'issue')}" + (f" ({counts['returning']} returning)" if counts["returning"] else ""))
    merged = counts.get("merged") or 0
    if counts.get("merged_names"):  # which issue went into which (production QA)
        parts.append("merged " + "; ".join(counts["merged_names"]))
    elif merged:
        parts.append(f"merged {_plural(merged, 'issue')} into {'another' if merged == 1 else 'others'}")
    return f"Analyzed {_plural(read, 'conversation')}: {', '.join(parts) or 'no root cause found'}"


async def _diagnose_work(agent_id: int, project_id: int, call_ids: Optional[list[int]], limit: Optional[int] = None, only_new: bool = False) -> tuple[bool, str, DiagnoseJobCounts]:
    """Diagnose the failing conversations and file what is found as issues; starts the automatic chain when a root
    cause is new or came back. Returns a one-line summary for the job, and its counts."""
    with session_scope() as db:
        agent, p = _job_context(db, agent_id, project_id)
        counts, read, touched = await _diagnose_in(db, agent, p, call_ids, limit, only_new)
        db.commit()
        # the failing conversations as the page counts them: its summary stands until this number changes
        failing = _failing_count(db, agent)
        chain, explain = auto_on(db.get(Project, project_id)), root_cause_on(db.get(Project, project_id))
    found = bool(counts["new"] or counts["returning"])
    if found and chain:  # a new or reopened root cause goes on to a fix, replay and UAT by itself, if the project wants it
        start_auto(agent_id, project_id)
    if touched and explain:
        await _explain(agent_id, project_id, touched)
    return found, diagnose_summary(read, counts), {"failing": failing, **counts}


async def _diagnose_in(db: Session, agent: Agent, p: Principal, call_ids: Optional[list[int]], limit: Optional[int] = None, only_new: bool = False) -> tuple[DiagnoseCounts, int, list[int]]:
    """What this pass did to the agent's issues, {new, updated, returning, merged} (updated counts the returning ones;
    merged counts issues that were there before this pass and were folded into another such issue), after merging; how many
    conversations were read; and the issues it found or updated."""
    created: set[int] = set()  # issues this pass opened
    reopened: set[int] = set()  # released or closed issues this pass opened again
    touched: set[int] = set()  # every issue this pass added evidence to
    llm = _llm(db, p)
    calls = _diagnose_calls(db, agent, p.project_id, call_ids, limit, only_new)
    if not calls:
        raise NotFound("No failing conversations to diagnose")
    # a failure whose issue is already released or closed is settled: the conversation predates the fix, and
    # diagnosing it again would reopen what production has confirmed. One handed to a person is settled too
    settled = set()
    for i in db.scalars(select(Issue).where(Issue.agent_id == agent.id, Issue.status.in_((IssueStatus.FIXED, IssueStatus.VERIFIED, IssueStatus.ESCALATED, IssueStatus.RESOLVED)))).all():
        for e in i.evidence or []:
            settled.add((e.get("call_id"), i.metric_id))
            # one root cause can explain several failed metrics on a conversation; all of them are settled
            settled.update((e.get("call_id"), ("name", n)) for n in e.get("metrics") or [])

    # every known cause with its title, so the model can tell whether a new finding is the same root cause
    open_causes = {i.cause: i.title for i in db.scalars(select(Issue).where(Issue.agent_id == agent.id).order_by(Issue.id)).all()}
    # what each judge was asked, so the root cause is read against the rule that failed and not just its name
    judge_prompts = {m.id: (m.prompt or m.description or "") for m in db.scalars(select(Metric).where(Metric.project_id == p.project_id)).all()}
    guidance = loop_stages.sme_guidance(db, p.project_id, agent.id)
    sem = asyncio.Semaphore(CONCURRENCY)

    # everything this request writes before the model is asked happens here and is committed, so no transaction
    # is held open while the diagnosis calls run
    prepared: list[tuple[CallLog, list[fixer.FailedMetric]]] = []
    expert: dict[int, list[Metric]] = {}
    for call in calls:
        # an expert's note becomes an eval, so its fix can be replayed, tested in UAT and confirmed like any other
        checks = memory.expert_checks(db, call)
        judge_prompts.update({m.id: m.prompt for m in checks})
        # only results that count now (verdict.score_counts): a metric switched off for this agent sends no results to the
        # paid diagnosis model and opens no issue
        failed: list[fixer.FailedMetric] = [
            {"metric_id": s.metric_id, "metric_name": s.metric_name, "explanation": s.explanation or "", "judge_prompt": judge_prompts.get(s.metric_id, "")}  # pyright: ignore[reportArgumentType, reportCallIssue]
            for s in scores_service.rows(db, call_ids=[call.id], passed=False, status=ScoreStatus.OK, counting=True)
            if (call.id, s.metric_id) not in settled and (call.id, ("name", s.metric_name)) not in settled and not (checks and s.metric_id is None and s.metric_type == memory.SME_METRIC_TYPE)
        ]
        expert[call.id] = checks
        if call.environment in (CallEnvironment.UAT, CallEnvironment.TEST):
            # what a draft failed in UAT or a test run is the draft's business; only the expert's own note is a finding about the agent
            failed = [f for f in failed if f["metric_id"] in {m.id for m in checks}]
        prepared.append((call, failed))
    db.commit()

    async def one(call: CallLog, failed: list[fixer.FailedMetric]) -> list[memory.Finding]:
        if not failed:
            return []
        async with sem:
            return await fixer.diagnose(call, failed, llm, open_causes, guidance)

    results = await asyncio.gather(*(one(c, f) for c, f in prepared))
    versions = _versions(db, agent)
    there = evidence_store.still_there(db, [c.id for c, _ in prepared], agent_id=agent.id, metric_ids=[f["metric_id"] for _, failed in prepared for f in failed if f["metric_id"]])

    for (call, failed), findings in zip(prepared, results):
        if call.id not in there:  # deleted while the model was asked: the others keep their findings
            continue
        # an expert's note the model could quote nothing for still stands, as a root cause in the expert's words
        named = {n for f in findings for n in (f.get("metric_names") or [f.get("metric_name")])}
        findings = [*findings, *(memory.note_finding(db, m) for m in expert.get(call.id, []) if m.name not in named and any(f["metric_id"] == m.id for f in failed))]
        if failed and not findings:
            loop_stages.mark_examined(db, call)  # looked at, nothing to say: not a new failure any more
        # one entry per root cause per conversation: findings that share a cause fold into one
        by_cause: dict[str, dict] = {}
        for f in findings:
            names = list(f.get("metric_names") or ([f["metric_name"]] if f.get("metric_name") else []))
            if f["cause"] in by_cause:
                kept = by_cause[f["cause"]]
                kept["metric_names"] += [n for n in names if n not in kept["metric_names"]]
            else:
                by_cause[f["cause"]] = {**f, "metric_names": names}
        for f in by_cause.values():
            # one issue per root cause, whatever metric it failed this time; the same cause restated under another slug
            # is the same issue, and a closed one comes back as returning, not as new
            issue = issue_merge.find_issue(list(db.scalars(select(Issue).where(Issue.agent_id == agent.id).order_by(Issue.id)).all()), f["cause"], f.get("title") or "", f.get("metric_id"))
            if issue is None:
                issue = Issue(
                    project_id=p.project_id,
                    agent_id=agent.id,
                    title=f["title"],
                    kind=f["kind"],
                    cause=f["cause"],
                    metric_id=f["metric_id"],
                    metric_name=f["metric_name"],
                    evidence=[],
                    status=IssueStatus.OPEN,
                )
                db.add(issue)
                db.flush()
                created.add(issue.id)
            touched.add(issue.id)
            issue_merge.refill_title(issue, f.get("title"))
            if issue.metric_id is None and f["metric_id"] and issue.metric_name == f["metric_name"]:  # its eval was removed and written again: watch the new one
                issue.metric_id = f["metric_id"]
            # a released or closed issue is open again only when it fails on a conversation that happened after
            # its release (one a person resolved: after that); an older conversation is evidence, not a regression
            if loop_stages.comes_back(issue, versions, call):
                loop_stages.reopen_returning(issue)
                reopened.add(issue.id)
            evidence = [e for e in (issue.evidence or []) if e.get("call_id") != call.id]
            evidence.append({"call_id": call.id, "quote": f["quote"], "span": f["span"], "note": f["note"], "metrics": f["metric_names"]})
            issue.evidence = evidence[-EVIDENCE_CAP:]
    db.commit()  # the findings are saved, and no row stays locked while the grouping model is asked
    # titles before the merge, to name what merged into what (a merged-away issue is deleted)
    titles = {i.id: i.title for i in db.scalars(select(Issue).where(Issue.agent_id == agent.id)).all()}
    # new findings may duplicate an open issue under another slug: fold them in now, so they do not pile up
    merged: dict[int, int] = {}
    await issue_merge.consolidate(db, agent, llm, merged)

    def into(i: int) -> int:
        while i in merged:
            i = merged[i]
        return i

    # an issue is new only when everything merged into it was opened by this pass: a finding folded into an issue
    # that was already there updated (perhaps renamed) that issue, it found nothing new
    groups: dict[int, set[int]] = {}
    for i in touched | set(merged):
        groups.setdefault(into(i), set()).add(i)
    new = {s for s, members in groups.items() if members | {s} <= created}
    updated = {into(i) for i in touched} - new
    # merged: issues that were there before this pass and now live on in another one that was too (the open count drops
    # by this many); a finding this pass opened and folded into an issue, either way round, is an update, not a merge
    merged_away = sum(max(0, len((members | {s}) - created) - 1) for s, members in groups.items())
    # the same issues by id and title: an issue that was there before this pass, folded into another that was too
    pairs = sorted([gone, into(gone)] for gone in merged if gone not in created and into(gone) not in created)

    def short(i: int) -> str:
        t = " ".join((titles.get(i) or "").split())
        return t if len(t) <= 48 else t[:47].rstrip() + "…"

    names = [f"#{gone} ({short(gone)}) into #{kept}" for gone, kept in pairs]
    return {"new": len(new), "updated": len(updated), "returning": len({into(i) for i in reopened}), "merged": merged_away,
            "merged_ids": pairs, "merged_names": names}, len(calls), sorted(new | updated)


# root cause analysis (root_cause.py): advice on an issue's card. No other step waits for it, reads it or fails with it


class _UnavailableSource:
    """A repository that cannot be read for a known reason: _read_code says it on the analysis."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def snapshot(self, hints: Sequence[str] = ()) -> RepoSnapshot:
        raise RepoUnavailable(self.reason)


def _code_source(db: Session, agent: Agent) -> Optional[RepoSource]:
    """Where the agent's code is read from; None unless its repository may be sent to a model."""
    repo = db.get(AgentRepository, agent.id)
    if repo is None or repo.project_id != agent.project_id or repo.send_code is not True:
        return None
    if repo.source == RepoSourceKind.LOCAL:
        return LocalRepoSource(repo.project_id, repo.repository, branch=repo.branch, subpath=repo.path)
    cred = db.scalars(select(Credential).where(Credential.project_id == agent.project_id, Credential.provider == "github",
                                               Credential.name == "default")).first()
    if cred is None:
        return _UnavailableSource("Connect GitHub under Settings → Integrations first.")
    try:
        client = GitHubClient(decrypt_secret(cred.secret_enc))
    except Exception as exc:  # noqa: BLE001 - a token that cannot be used must not stop the analysis
        return _UnavailableSource(str(exc) if isinstance(exc, GitHubError) else "The saved GitHub token could not be read. Connect GitHub again.")
    return GitHubRepoSource(client, repo.repository, repo.branch, repo.path)


async def _read_code(source: Optional[RepoSource], hints: tuple[str, ...] = ()) -> tuple[Optional[RepoSnapshot], str, str]:
    """(the code, why it could not be read, the version to keep on the analysis). Code that cannot be read never stops an
    analysis."""
    if source is None:
        return None, "", ""
    try:
        snapshot = await asyncio.to_thread(source.snapshot, hints)
        return snapshot, "", root_cause.repository_of(snapshot)
    except Exception as exc:  # noqa: BLE001 - the conversations are still analysed, without the code
        why = str(exc) if isinstance(exc, (RepoUnavailable, GitHubError)) else type(exc).__name__
        log.warning("root cause analysis goes on without the agent's code: %s", why)
        # an empty folder was looked at: until the commit or folder changes, there is nothing to analyse again
        version = root_cause.version_of(source.repository, source.subpath, exc.commit) if isinstance(source, GitHubRepoSource) and isinstance(exc, EmptyFolder) else ""
        return None, f"The agent's code could not be read, so it was not part of this analysis: {why}", version


async def _code_now(source: Optional[RepoSource]) -> Optional[str]:
    """What an analysis made now would name as its code (root_cause.repository_of); None when it cannot be looked at. For
    GitHub that is one request for the branch's commit, not a download of its files."""
    if not isinstance(source, GitHubRepoSource):
        _, unread, version = await _read_code(source)
        return None if unread else version
    try:
        commit = await asyncio.to_thread(asyncio.run, source.client.resolve_commit(source.repository, f"heads/{source.branch}"))
    except GitHubError as exc:
        log.warning("whether the agent's code changed could not be looked up: %s", exc)
        return None
    return root_cause.version_of(source.repository, source.subpath, commit)


async def _explain(agent_id: int, project_id: int, issue_ids: list[int]) -> None:
    """After Find issues: analyse the issues it touched, as a job of its own. Whatever goes wrong, Find issues stands."""
    try:
        with session_scope() as db:
            code = _code_source(db, _job_context(db, agent_id, project_id)[0])
        repository = await _code_now(code)
        with session_scope() as db:
            agent, _ = _job_context(db, agent_id, project_id)
            issues = db.scalars(select(Issue).where(Issue.agent_id == agent.id, Issue.id.in_(issue_ids)).order_by(Issue.id)).all()
            due = [i.id for i in issues if not root_cause.up_to_date(db, i, repository)][:root_cause.AUTO_ISSUES]
            started = bool(due) and _start_job(db, agent, "root_cause", queue=due)
        if started:
            await _launch(lambda reraise: run_root_cause(agent_id, project_id, due, reraise), agent_id, "root_cause", issue_ids=[*due])
    except Exception:  # noqa: BLE001 - advice that could not be made must not fail the step it follows
        log.exception("root cause analysis after Find issues did not run (agent %s)", agent_id)


async def run_root_cause(agent_id: int, project_id: int, issue_ids: list[int], reraise: bool = False) -> None:
    """The root cause job; then, as runs of their own, the issues that were queued on it meanwhile."""
    while issue_ids:
        await _run_job(agent_id, "root_cause", None, lambda ids=issue_ids: _root_cause_work(agent_id, project_id, ids), reraise)
        issue_ids = _take_queued(agent_id, "root_cause")


async def _root_cause_work(agent_id: int, project_id: int, issue_ids: list[int]) -> tuple[int, str]:
    """Analyse each issue and put the result on it. No transaction is open while the model is asked."""
    with session_scope() as db:
        agent, p = _job_context(db, agent_id, project_id)
        llm = _llm(db, p)
        guidance = loop_stages.sme_guidance(db, project_id, agent_id)
        issues = db.scalars(select(Issue).where(Issue.agent_id == agent_id, Issue.id.in_(issue_ids)).order_by(Issue.id)).all()
        cases = {i.id: root_cause.cases(db, agent, i, guidance) for i in issues}
        code = _code_source(db, agent) if any(cases.values()) else None
    hints = tuple(dict.fromkeys(h for found in cases.values() for c in found for h in c.hints))
    snapshot, unread, version = await _read_code(code, hints)  # no transaction is open while a repository is read
    if snapshot is not None:
        cases = {i: root_cause.with_code(found, snapshot) for i, found in cases.items()}
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(case: root_cause.Case) -> RootCauseResult:
        async with sem:
            return await root_cause.analyse(case, llm)

    async def issue(issue_id: int, found: list[root_cause.Case]) -> bool:
        results = list(await asyncio.gather(*(one(c) for c in found)))
        with session_scope() as db:  # saved issue by issue: a restart loses only those still being read
            root_cause.locked(db, issue_id)
            there = evidence_store.still_there(db, [r["call_id"] for r in results])
            if not (results := [r for r in results if r["call_id"] in there]):
                return False
            combined = root_cause.combine(results, llm.describe(), version)
            if unread:
                combined["reason"] = f"{combined['reason']} {unread}".strip()
            return root_cause.save(db, issue_id, combined)

    saved = sum(await asyncio.gather(*(issue(i, found) for i, found in cases.items() if found)))
    if not saved and cases:
        raise UpstreamFailed("The cause could not be analysed, so nothing was changed. Try again.")
    return saved, f"Analysed the cause of {_plural(saved, 'issue')}" + (f". {unread}" if unread else "")


def _being_analysed(db: Session, agent: Agent, issue_id: int) -> bool:
    job = _job_of(agent, "root_cause")
    return issue_id in [*(job.get("issue_ids") or []), *(job.get("queued") or [])] and _job_running(db, agent, "root_cause")


# the automatic chain
#
# A root cause does not wait for a person to press Fix, Replay and UAT: the same three steps run one after the other.
# The chain stops where a step does not pass, and always before release: going live stays a person's decision.

AUTO_BUSY = ("fix", "replay", "uat")


def _auto_state(state: Literal["fix", "replay", "uat", "done", "stopped"], text: str) -> AutoState:
    return {"state": state, "text": text, "at": utcnow().isoformat()}


def _auto(agent_id: int, state: Literal["fix", "replay", "uat", "done", "stopped"], text: str) -> AutoState:
    """Record where the agent's chain is, beside its loop jobs."""
    said = _auto_state(state, text)
    with session_scope() as db:
        agent = db.scalars(select(Agent).where(Agent.id == agent_id).with_for_update(key_share=True)).first()
        if agent is not None:
            _put_job(agent, "auto", None, dict(said))
    return said


def auto_of(agent: Agent) -> Optional[AutoState]:
    said = _job_of(agent, "auto")
    return AutoState(state=said["state"], text=said["text"], at=said["at"]) if said else None


def _auto_now(agent: Agent, versions: list[AgentVersion]) -> Optional[AutoState]:
    """The chain's last word. Voice UAT finishes after the chain has handed over, so its result is read from the draft."""
    auto = auto_of(agent)
    draft = versions[-1] if versions else None
    if auto and auto["state"] == "uat" and draft is not None:
        status = loop_stages.uat_of(draft).get("status")
        if status == "passed":
            return {**auto, "state": "done", "text": f"Draft v{draft.number} passed replay and UAT; it is ready to release"}
        if status == "failed":
            return {**auto, "state": "stopped", "text": f"Draft v{draft.number} passed replay but failed UAT"}
    return auto


async def auto_chain(agent_id: int, project_id: int) -> Mapping[str, Any]:
    """Draft a fix for every open root cause no draft covers, replay it, and send it to UAT when the replay passes."""
    from . import sim_jobs  # imports this module

    with session_scope() as db:
        project, agent = db.get(Project, project_id), db.get(Agent, agent_id)
        if project is None or agent is None or agent.project_id != project_id:
            return {}
        p = Principal(project=project)
        try:
            versions = _versions(db, agent)
            draft = versions[-1] if versions and versions[-1].source == VersionSource.FIX and versions[-1].status == VersionStatus.DRAFT else None
            if draft is not None and loop_stages.uat_of(draft).get("status") == "running":
                return _auto(agent_id, "stopped", f"UAT is running on draft v{draft.number}; the new root causes wait for it")
            issues = _needs_draft(db, agent, versions)[:20]
            if not issues:
                return _auto(agent_id, "done", "Every open root cause already has a draft")
            platform_ids.require_prompt(agent)  # as Draft fix does
            n = len(issues)
            _auto(agent_id, "fix", f"Drafting a fix for {n} root cause{'' if n == 1 else 's'}")
            # the same jobs the buttons start, run in this task: the page shows them and refuses a second click
            _start_job(db, agent, "fix", ids=[i.id for i in issues])
            number = await run_fix(agent_id, project_id, [i.id for i in issues], reraise=True, by="automatic chain")
            _auto(agent_id, "replay", f"Replaying the failed conversations on draft v{number}")
            db.expire_all()
            draft = _replayable(db, agent, number)  # pyright: ignore[reportArgumentType]
            if _job_running(db, agent, "replay", draft):
                raise Conflict(BUSY["replay"])
            draft.test = {**{k: v for k, v in (draft.test or {}).items() if k in ("call_ids", "control_ids", "locked_ids")},
                          "replay": {"status": "running", "started_at": utcnow().isoformat()}}
            db.commit()
            if not await run_replay(agent_id, project_id, number, reraise=True):  # pyright: ignore[reportArgumentType]
                return _auto(agent_id, "stopped", f"Draft v{number} did not pass replay, so it was not sent to UAT")
            _auto(agent_id, "uat", f"Draft v{number} passed replay; UAT is running")
            db.expire_all()
            status = (await sim_jobs.start_uat(agent_id, number, p, db))["version"]["uat_status"]  # pyright: ignore[reportArgumentType]
            return _auto(agent_id, "uat" if status == "running" else "done", {"running": f"Draft v{number} passed replay; UAT calls are running", "passed": f"Draft v{number} passed replay and UAT; it is ready to release",
                                                                      "untested": f"Draft v{number} passed replay but was not tested on the agent's platform; a person decides whether to release it"}.get(status, f"Draft v{number}: UAT {status or 'did not start'}"))
        except DomainError as exc:
            db.rollback()
            return _auto(agent_id, "stopped", str(exc.detail))
        except Exception as exc:  # noqa: BLE001 - the chain reports where it stopped; the steps stay available by hand
            db.rollback()
            return _auto(agent_id, "stopped", _job_error(exc)[:300])


def _needs_draft(db: Session, agent: Agent, versions: Optional[list[AgentVersion]] = None) -> list[Issue]:
    """Open root causes no draft carries. A root cause any draft already cites has had its fix drafted, even when that
    draft is not the latest one; Try again takes an issue out of the drafts that carried it."""
    versions = list(_versions(db, agent)) if versions is None else versions
    covered = {i for v in versions if v.source == VersionSource.FIX and v.status == VersionStatus.DRAFT for i in v.issue_ids or []}
    return [i for i in db.scalars(select(Issue).where(Issue.agent_id == agent.id, Issue.status == IssueStatus.OPEN).order_by(Issue.id)).all() if i.id not in covered]


def start_auto(agent_id: int, project_id: int) -> bool:
    """Queue the chain unless it already waits or runs for this agent."""
    with session_scope() as db:
        agent = db.scalars(select(Agent).where(Agent.id == agent_id, Agent.project_id == project_id).with_for_update(key_share=True)).first()
        if agent is None or agent.provider == platform_ids.CONTACT_CENTER or _task_alive(agent_id, "auto", None):
            return False
        _put_job(agent, "auto", None, dict(_auto_state("fix", "Starting")))
        return jobs.enqueue(db, "loop_job", agent_id=agent_id, step="auto", args={})


class FixIn(BaseModel):
    issue_ids: list[int] = Field(min_length=1, max_length=20)
    base_version: Optional[int] = None
    # a new draft for just these issues, on the agent's prompt now: never a revision of a draft (base_version
    # is ignored), and an issue whose fix is ready to release is left on that fix, not drafted again
    fresh: bool = False


def _uat_findings(db: Session, base: AgentVersion, issues: list[Issue]) -> str:
    """What the judge said about the UAT calls that still failed on the draft being revised."""
    uat = (base.test or {}).get("uat") or {}
    if uat.get("status") != "failed":
        return ""
    by_id = {i.id: i for i in issues}
    lines = []
    for row in uat.get("rows") or []:
        issue = by_id.get(row.get("issue_id"))
        if issue is None or not row.get("failing") or not issue.metric_id:
            continue
        scores = db.scalars(select(Score).where(Score.call_log_id.in_(row["failing"]), Score.metric_id == issue.metric_id, Score.passed.is_(False))).all()
        for s in scores[:2]:
            lines.append(f"- issue {issue.id}, check \"{issue.metric_name}\", on a UAT voice call: {(s.explanation or '').strip()[:700]}")
    return "\n".join(lines)


def _fix_issues(db: Session, agent: Agent, body: FixIn) -> list[Issue]:
    issues = db.scalars(select(Issue).where(Issue.id.in_(body.issue_ids), Issue.agent_id == agent.id)).all()
    if not issues:
        raise NotFound("No issues to fix")
    issues = [i for i in issues if i.status != IssueStatus.ESCALATED]  # handed to a person: Try again first
    if not issues:
        raise Conflict("These issues are with a person. Press Try again on one to put it back in the loop.")
    if body.fresh:
        issues = [i for i in issues if i.status == IssueStatus.OPEN]
        if not issues:
            raise Conflict("Only an open issue can get a new fix.")
        versions = list(_versions(db, agent))
        issues = [i for i in issues if loop_stages.issue_status(db, i, versions)["stage"] != "release"]
        if not issues:
            raise Conflict("These issues have a fix ready to release. Release it instead of drafting another.")
    return issues


async def run_fix(agent_id: int, project_id: int, issue_ids: list[int], base_version: Optional[int] = None, reraise: bool = False,
                  by: str = "", fresh: bool = False) -> Optional[int]:
    """The Draft fix job; the new draft's number. `by` is who asked for it."""
    return await _run_job(agent_id, "fix", None, lambda: _fix_work(agent_id, project_id, FixIn(issue_ids=issue_ids, base_version=base_version, fresh=fresh), by), reraise)


async def _fix_work(agent_id: int, project_id: int, body: FixIn, by: str = "") -> tuple[int, str]:
    with session_scope() as db:
        agent, p = _job_context(db, agent_id, project_id, by)
        version = await _draft_fix(db, agent, p, body)
        db.commit()
        return version.number, f"Drafted v{version.number}"


async def _draft_fix(db: Session, agent: Agent, p: Principal, body: FixIn) -> AgentVersion:
    issues = _fix_issues(db, agent, body)
    llm = _llm(db, p)

    versions = _versions(db, agent)
    if not versions:
        prompt_versions.add_version(db, agent.id, project_id=p.project_id, prompt=agent.description or "", status=VersionStatus.LIVE, source=VersionSource.MANUAL,
                                    note="What the agent says today", created_by=prompt_versions.who(p))
        db.commit()  # in a short transaction of its own: nothing stays locked while the model is asked
        versions = _versions(db, agent)
    if body.fresh:  # a fix of its own on the agent's prompt now: the live version, else the newest that is not a loop draft
        base = prompt_versions.live_of(versions) or next((v for v in reversed(versions) if v.source != VersionSource.FIX or v.status not in (VersionStatus.DRAFT, VersionStatus.SET_ASIDE)), versions[-1])
    else:
        base = next((v for v in versions if v.number == body.base_version), versions[-1])
    # revising a draft keeps what it already fixed: its other issues and their changes travel with the new version
    revising = base.source == VersionSource.FIX and base.status == VersionStatus.DRAFT and not body.fresh
    asked = {i.id for i in issues}
    # an issue handed to a person no longer travels with the draft, nor does its change
    kept = db.scalars(select(Issue).where(Issue.id.in_([i for i in base.issue_ids or [] if i not in asked]), Issue.agent_id == agent.id, Issue.status == IssueStatus.OPEN)).all() if revising else []
    kept_ids = {i.id for i in kept}
    kept_hunks = [h for h in base.hunks or [] if h.get("issue_id") in kept_ids] if revising else []
    current = agent.description or ""
    # a new fix builds on the prompt the agent uses now, whichever version was picked; a revision on its draft
    base_prompt = base.prompt if revising else current
    base_line = base.first_message  # the opening line the new draft carries when its hunks do not set one
    aside: list[dict] = []
    root = loop_stages.built_on(versions, base) if revising else None
    # the prompt changed under the draft (a Setup edit, a sync, a rollback): its kept changes move onto the current one
    root_prompt = _base_prompt(versions, base) if revising else None
    stale = revising and root_prompt is not None and not prompt_versions.same(root_prompt, current)
    if revising and (stale or any(i not in asked and i not in kept_ids for i in base.issue_ids or [])):
        base_prompt, kept_hunks, aside = fixer.rebuild(current if stale else (root_prompt or ""), kept_hunks)
        base_line = fixer.new_first_message(kept_hunks) or (root.first_message if root else None)

    findings = _uat_findings(db, base, list(issues)) if revising else ""
    opening = await current_first_message(db, agent, base_line, versions)
    guidance = loop_stages.sme_guidance(db, p.project_id, agent.id)
    db.commit()  # no transaction stays open while the model is asked; the draft is written in a short one at the end
    # a few issues per model call: each batch patches the prompt the earlier batches produced
    prompt, hunks, rationales = base_prompt, [], []
    ordered = sorted(issues, key=lambda i: i.id)
    drafted: list[Issue] = []
    missed, failure = [], ""
    for start in range(0, len(ordered), PROPOSE_BATCH):
        batch = ordered[start:start + PROPOSE_BATCH]
        mine = "\n".join(line for line in findings.splitlines() if any(line.startswith(f"- issue {i.id},") for i in batch))
        extra = {**({"findings": mine} if mine else {}), **({"first_message": opening} if opening else {})}
        try:
            proposed, rationale = await fixer.propose(prompt, batch, llm, guidance, **extra)
        except Exception as exc:
            if not drafted:
                raise
            # the batches already paid for stay: the draft covers them, and the rest are left for the next draft
            missed, failure = ordered[start:], str(exc)[:200]
            break
        applied = [h for h in proposed if not h.get("set_aside")]
        aside += [h for h in proposed if h.get("set_aside")]
        prompt = fixer.apply_hunks(prompt, applied)
        opening = fixer.new_first_message(applied) or opening
        hunks += applied
        drafted += batch
        if rationale:
            rationales.append(rationale)
    if not hunks:
        detail = (f"The fixer only proposed edits that were set aside ({aside[0]['set_aside']}). Read them below, then try again or edit the prompt by hand."
                  if aside else "The fixer returned no patch. Try again or edit the prompt by hand.")
        raise NothingApplied(detail, aside)
    note = ""
    if missed:
        note = (f"Fix for {', '.join('#%d' % i.id for i in [*kept, *drafted])}; not drafted: {', '.join('#%d' % i.id for i in missed)} "
                f"(the model call failed: {failure})")[:300]
        rationales.append(f"Not drafted, because the model call for them failed: {', '.join('#%d' % i.id for i in missed)}.")
    version = _new_draft(db, p, agent, versions, [*kept, *drafted], [*kept_hunks, *hunks], prompt, " ".join(rationales)[:1000], note=note, first_message=base_line,
                         base_prompt=current if (not revising or stale) else root_prompt)
    version.set_aside = aside
    return version


class NothingApplied(Invalid):
    """422: the fixer's every edit was set aside. The edits travel with the error so they stay visible."""

    def __init__(self, detail: str, set_aside: list[dict[str, Any]]):
        super().__init__(detail)
        self.set_aside = set_aside


def _new_draft(db: Session, p: Principal, agent: Agent, versions: list[AgentVersion], issues: list[Issue], hunks: list[dict[str, Any]], prompt: str, rationale: str,
               note: str = "", first_message: Optional[str] = None, base_prompt: Optional[str] = None) -> AgentVersion:
    """A new draft for these issues, with the conversations it is replayed on frozen now.

    Its opening line is the one a hunk proposes, else `first_message` carried from the version it builds on (None: not set)."""
    call_ids = sorted({e["call_id"] for i in issues for e in i.evidence or [] if e.get("call_id")})
    if not call_ids:
        raise Invalid("These issues have no calls behind them")
    # every closed issue is a permanent test: its calls are replayed with this fix too
    locked = [i for i in loop_stages.locked_issues(db, agent.id) if i.id not in {x.id for x in issues}]
    call_ids = sorted({*call_ids, *(e["call_id"] for i in locked for e in i.evidence or [] if e.get("call_id"))})
    controls = db.scalars(
        select(CallLog)
        .where(CallLog.project_id == p.project_id, CallLog.agent_id == agent.id, CallLog.success.is_(True),
               production())  # neither UAT calls nor simulated check calls are known-good calls
        .order_by(CallLog.id)
        .limit(25)
    ).all()
    # a check call stored before environment "simulation" existed carries its marks in metadata only
    controls = [c for c in controls if not simulation._old_check(c)][:5]
    version = prompt_versions.add_version(
        db,
        agent.id,
        project_id=p.project_id,
        prompt=prompt,
        status=VersionStatus.DRAFT,
        source=VersionSource.FIX,
        note=note or f"Fix for {', '.join('#%d' % i.id for i in issues)}",
        issue_ids=[i.id for i in issues],
        hunks=hunks,
        rationale=rationale,
        first_message=fixer.new_first_message(hunks) or first_message,
        test={"call_ids": call_ids, "control_ids": [c.id for c in controls], "locked_ids": [i.id for i in locked]},
        created_by=prompt_versions.who(p),
        base_prompt=base_prompt,
    )
    return version


def _replayable(db: Session, agent: Agent, number: int) -> AgentVersion:
    version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent.id, AgentVersion.number == number)).first()
    if version is None:
        raise NotFound(f"Version {number} not found")
    if version.source != VersionSource.FIX or version.status != VersionStatus.DRAFT:
        raise Conflict("Only a draft from the loop can be tested")
    return version


async def run_replay(agent_id: int, project_id: int, number: int, reraise: bool = False) -> Optional[bool]:
    """The Replay job; whether the draft came out green."""
    return await _run_job(agent_id, "replay", number, lambda: _replay_work(agent_id, project_id, number), reraise)


async def _replay_work(agent_id: int, project_id: int, number: int) -> tuple[bool, str]:
    with session_scope() as db:
        agent, p = _job_context(db, agent_id, project_id)
        version = _replayable(db, agent, number)
        call_ids = list((version.test or {}).get("call_ids") or [])
        control_ids = list((version.test or {}).get("control_ids") or [])
        locked_ids = list((version.test or {}).get("locked_ids") or [])
        issues = db.scalars(select(Issue).where(Issue.id.in_([*(version.issue_ids or []), *locked_ids])).order_by(Issue.id)).all()
        # conversations its issues gained since the draft was made (a merge, new evidence) are replayed too, and join the
        # frozen set: a draft is only ready once its replay covered every conversation it would close
        gained = [c for i in issues if i.id in (version.issue_ids or []) and i.status == IssueStatus.OPEN for c in (e.get("call_id") for e in i.evidence or [])
                  if c is not None and c not in call_ids]
        call_ids = sorted({*call_ids, *gained})
        calls = db.scalars(select(CallLog).where(CallLog.id.in_(call_ids))).all()
        controls = db.scalars(select(CallLog).where(CallLog.id.in_(control_ids))).all()
        llm = _llm(db, p)
        opening = await current_first_message(db, agent, version.first_message, _versions(db, agent))
        result = await fixer.test(db, list(calls), list(controls), list(issues), version.prompt, llm, **({"first_message": opening} if opening else {}))
        for row in result.get("rows") or []:
            if row.get("issue_id") in locked_ids:
                row["locked"] = True  # a closed issue kept as a permanent test
        # the job's own block is written by _run_job when this returns; keep what it holds now
        version.test = {**result, "locked_ids": locked_ids, "replay": (version.test or {}).get("replay") or {}}
        db.commit()
        out = _version_out(version)
        if out["green"]:
            return True, "Every issue passes on replay"
        missed = sum(len(v) for v in loop_stages.unreplayed(db, version).values())
        if missed:  # evidence arrived while this replay ran: one more replay covers it
            return False, f"{missed} new conversation{'s' if missed != 1 else ''} arrived during the replay; replay again"
        return False, "Some conversations still fail on replay"
