# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Simulated calls in the background: single runs, UAT and checks of the live agent."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from collections.abc import Iterable
from dataclasses import replace
from typing import Any, Callable, Literal, Optional, TypedDict

from anyio import to_thread
from sqlalchemy import String, cast, select, text
from sqlalchemy.orm import Session

from .. import intake_mask, loop_stages, platform_ids, stack, voicesim
from ..db import let_go_on_error, session_scope
from ..integrations.elevenlabs import (
    ElevenLabsClient,
    ElevenLabsError,
    conversation_to_record,
)
from ..models import (
    Agent,
    AgentVersion,
    CallLog,
    Issue,
    Metric,
    Project,
    Score,
    SimRun,
    utcnow,
)
from ..principal import Principal
from ..providers.llm import LLMConfig
from ..simulation import SIMULATION, label_stand_ins
from . import evidence as evidence_store
from . import ingest as ingestion
from . import jobs, scoring
from . import recording as recording_service
from ..transcript import has_speech
from ..transcript import normalize as normalize_transcript
from .loop_jobs import JOB_INTERRUPTED, VersionAnswer, _version_out
from ..enums import CallEnvironment, IssueStatus, ScoreStatus, SimEnvironment, SimPurpose, SimStatus, VersionSource, VersionStatus
from .errors import Conflict, Invalid, NotFound


log = logging.getLogger(__name__)


PARALLEL = 3         # calls on the line at once


FAST_CALLER = {"anthropic": "claude-haiku-5-5"}  # the caller has to answer within a breath


ACTIVE = (SimStatus.QUEUED, SimStatus.CALLING, SimStatus.IMPORTING, SimStatus.SCORING)


def _fail(sims: Iterable[SimRun], reason: str) -> None:
    for sim in sims:
        sim.status, sim.error, sim.finished_at = SimStatus.FAILED, reason, utcnow()
        sim.log = [*(sim.log or []), {"at": _now(), "text": reason}]


def call_stopped(sim_id: int, reason: str) -> None:
    """The job of a single test call ended early. It is never tried again: the phone may have rung already."""
    with session_scope() as db:
        _fail(db.scalars(select(SimRun).where(SimRun.id == sim_id, SimRun.status.in_(ACTIVE)).with_for_update()), reason)


def run_stopped(agent_id: int, number: int, key: Literal["uat", "confirm"], reason: str) -> None:
    """The same for a UAT run (`uat`) or a check of the live agent (`confirm`), with the calls it had open."""
    with session_scope() as db:
        version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number).with_for_update(key_share=True)).first()
        block = ((version.test or {}).get(key) or {}) if version is not None else {}
        if version is None or block.get("status") != "running":
            return
        version.test = {**version.test, key: _ended(block, reason)}
        _fail(db.scalars(select(SimRun).where(SimRun.id.in_(block.get("sim_ids") or []), SimRun.status.in_(ACTIVE))), reason)


def _ended(block: dict[str, Any], reason: str) -> dict[str, Any]:
    if reason == jobs.INTERRUPTED and block.get("mode") == "replay":  # it phones nobody
        reason = JOB_INTERRUPTED
    return {**block, "status": "failed", "error": reason, "finished_at": _now()}


RECONCILE_AFTER = timedelta(minutes=20)  # for a call without any job, as scripts place them: longer than one may take
RUN_TASKS = {SimPurpose.UAT: "run_uat", SimPurpose.CONFIRM: "run_confirm"}


def reconcile() -> int:
    """Calls and runs on record that no job does any more, as when the database was away while they ended: record them as
    failed. Nothing is placed here. Returns how many.

    The rows are locked first and their jobs looked at then. A press commits its record with its job, and a job ends after its
    last write, so a call whose job waits, runs or is just being written is never taken for lost."""
    before, found = utcnow() - RECONCILE_AFTER, 0
    with session_scope() as db:
        for sim in db.scalars(select(SimRun).where(SimRun.status.in_(ACTIVE)).with_for_update(skip_locked=True)).all():
            batch = RUN_TASKS.get(sim.purpose)
            open_ = _job_open(db, batch, sim.agent_id, sim.version_number) if batch else _job_open(db, "run_simulation", sim_id=sim.id)
            if open_ is False or (open_ is None and sim.created_at < before):
                _fail([sim], jobs.INTERRUPTED)
                found += 1
        wanted = select(AgentVersion).where(cast(AgentVersion.test, String).like("%running%"))
        for version in db.scalars(wanted.with_for_update(key_share=True, skip_locked=True)).all():
            for key in ("uat", "confirm"):
                block = (version.test or {}).get(key) or {}
                if block.get("status") != "running":
                    continue
                open_ = _job_open(db, f"run_{key}", version.agent_id, version.number)
                if open_ is False or (open_ is None and str(block.get("started_at") or "") < before.isoformat()):
                    version.test = {**version.test, key: _ended(block, jobs.INTERRUPTED)}
                    found += 1
    return found


def _job_open(db: Session, task: str, agent_id: Optional[int] = None, number: Optional[int] = None, sim_id: Optional[int] = None) -> Optional[bool]:
    """Whether a job for this waits or runs. False: its jobs have all ended. None: it never had one."""
    return db.scalar(text("""SELECT bool_or(status IN ('todo', 'doing')) FROM procrastinate_jobs WHERE task_name = :t AND CASE WHEN CAST(:s AS int) IS NULL
                             THEN (args->>'agent_id')::int = :a AND (args->>'number')::int = :n ELSE (args->>'sim_id')::int = :s END"""),
                     {"t": task, "a": agent_id, "n": number, "s": sim_id})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set(sim_id: int, **fields: Any) -> None:
    with session_scope() as db:
        sim = db.get(SimRun, sim_id)
        if sim is not None:
            for key, value in fields.items():
                setattr(sim, key, value)


def _logger(sim_id: int) -> Callable[[str], None]:
    """Its lines say what the caller says. Nothing is added once the conversation that the call was written from is deleted."""
    with session_scope() as db:
        written_from = db.scalar(select(SimRun.source_call_id).where(SimRun.id == sim_id))

    def log(text: str) -> None:
        with session_scope() as db:
            sim = db.scalars(select(SimRun).where(SimRun.id == sim_id).with_for_update()).first()  # a deletion blanks the log
            if sim is not None and sim.source_call_id == written_from:
                sim.log = [*(sim.log or []), {"at": _now(), "text": text}][-200:]

    return log


def _caller_llm(llm: LLMConfig) -> LLMConfig:
    return replace(llm, model=FAST_CALLER.get(llm.provider, llm.model))


def _caller_variables(call: CallLog) -> dict[str, str | int | float | bool]:
    """The variables the first call was placed with. The platform's own (system__…) are set by it on every call and are refused when sent."""
    return {k: v for k, v in (call.dynamic_variables or {}).items() if not str(k).startswith("system__") and isinstance(v, (str, int, float, bool))}


def replay_scenario(call: CallLog) -> str:
    """Who to be when phoning in again about the same thing: the caller of an earlier conversation."""
    said = [str(t.get("content") or "").strip() for t in call.transcript or [] if t.get("role") == "caller" and str(t.get("content") or "").strip()]
    known = str((call.call_metadata or {}).get("scenario") or "").strip()
    if "About you:\n" in known:  # this conversation was itself a call-back: keep who the caller is, not the earlier script
        known = known.split("About you:\n", 1)[1].split("\n\nWhat you said last time", 1)[0].strip()
    parts = ["You are the same customer who made an earlier call. Call again about exactly the same thing."]
    if known:
        parts.append(f"About you:\n{known}")
    if said:
        parts.append("What you said last time, in order (ask for the same thing in the same way, answer anything new the agent asks, and drop a line once it no longer fits the conversation):\n" + "\n".join(f"- {s[:300]}" for s in said[:8]))
    return "\n\n".join(parts)


async def run_sim(sim_id: int) -> Optional[int]:
    """Place the call, bring the conversation in, score it. Returns the conversation's id, or None when it failed."""
    log = _logger(sim_id)
    try:
        with session_scope() as db:
            sim = db.scalars(select(SimRun).where(SimRun.id == sim_id).with_for_update()).first()
            if sim is None or sim.status != SimStatus.QUEUED:  # placed already: never twice
                return None
            agent = db.get(Agent, sim.agent_id)  # pyright: ignore[reportOptionalMemberAccess]
            project = db.get(Project, sim.project_id)  # pyright: ignore[reportOptionalMemberAccess]
            cfg = agent.provider_config or {}  # pyright: ignore[reportOptionalMemberAccess]
            target = (cfg.get("uat") or {}).get("agent_id") if sim.environment == SimEnvironment.UAT else cfg.get("agent_id")  # pyright: ignore[reportOptionalMemberAccess]
            if not target:
                raise voicesim.VoiceSimError("This agent has no UAT copy yet" if sim.environment == SimEnvironment.UAT else "This agent has no ElevenLabs agent ID")  # pyright: ignore[reportOptionalMemberAccess]
            key = stack.require_secret(db, project.id, "elevenlabs", agent.credential_id).value  # pyright: ignore[reportOptionalMemberAccess]
            script, scenario, variables = list(sim.script or []), sim.scenario or "", dict(sim.variables or {})  # pyright: ignore[reportOptionalMemberAccess]
            caller = voicesim.scripted(script) if script else voicesim.improvised(_caller_llm(stack.judge_llm(db, project)), scenario)  # pyright: ignore[reportArgumentType]
            project_id, agent_id, environment, version, purpose, source_call_id = project.id, agent.id, sim.environment, sim.version_number, sim.purpose, sim.source_call_id  # pyright: ignore[reportOptionalMemberAccess]
            sim.status = SimStatus.CALLING  # pyright: ignore[reportOptionalMemberAccess]
        log(f"Calling the {'UAT copy of the ' if environment == SimEnvironment.UAT else ''}agent")
        result = await voicesim.place_call(key, target, caller, variables=variables, max_turns=7, log=log)
        _set(sim_id, status=SimStatus.IMPORTING, external_id=result["conversation_id"])
        log("Waiting for ElevenLabs to finish the transcript and recording")
        conv = await voicesim.wait_for_conversation(ElevenLabsClient(key), result["conversation_id"], log)
        rec = conversation_to_record(conv)
        if not has_speech(rec["transcript"]):
            raise voicesim.VoiceSimError("The call connected but nothing was said")
        rec["metadata"] = {
            **(rec.get("metadata") or {}),
            "simulated": True, "sim_id": sim_id, "purpose": purpose, "environment": environment,
            **({"version": version} if version else {}),
            **({"replay_of": source_call_id} if source_call_id else {}),
            **({"scenario": scenario} if scenario else {}),
        }
        rec = await intake_mask.mask_record_async(project_id, rec)
        with session_scope() as db:
            call = ingestion._upsert(db, project_id, agent_id, "elevenlabs", rec, environment=_call_environment(environment, purpose))
            call_id = call.id
        _set(sim_id, status=SimStatus.SCORING, call_log_id=call_id)
        log("Scoring the conversation with the evals")
        await scoring.score_now(call_id)
        try:
            await recording_service._fetch_recording(call_id)
        except Exception as exc:  # noqa: BLE001 - the player fetches it again on demand
            log(f"The recording is not ready yet ({type(exc).__name__})")
        with session_scope() as db:
            call = db.get(CallLog, call_id)
            failed = [s.metric_name for s in db.scalars(select(Score).where(Score.call_log_id == call_id, Score.passed.is_(False)).order_by(Score.id))]
        log("Passed every eval" if not failed else "Failed: " + ", ".join(failed))
        _set(sim_id, status=SimStatus.DONE, finished_at=utcnow())
        return call_id
    except Exception as exc:  # noqa: BLE001 - one bad call must not take the run down; the reason is shown
        log(f"The call failed: {exc}")
        _set(sim_id, status=SimStatus.FAILED, error=str(exc)[:1000], finished_at=utcnow())
        return None


async def _recheck_batch(agent_id: int) -> None:
    """After a run of check calls is scored: diagnose its failures together (a failure reopens an issue unless diagnosis
    finds another cause), then move the issues on."""
    try:
        await loop_stages.recheck(agent_id)
    except Exception:  # noqa: BLE001 - the issues still move on; an undiagnosed failure settles later
        log.exception("Diagnosing check calls failed for agent %s", agent_id)
    await to_thread.run_sync(_advance, agent_id)  # off the event loop: it may wait on a row another task holds


def _advance(agent_id: int) -> int:
    """Move the agent's issues on; how many failures still wait for diagnosis."""
    with session_scope() as s:
        loop_stages.advance(s, agent_id)
        return len(loop_stages.waiting(s, agent_id))


def _call_environment(environment: SimEnvironment, purpose: SimPurpose) -> CallEnvironment:
    """Where a placed call is stored: UAT calls as "uat", the loop's check calls as simulations (they judge the release
    but are not customer traffic), and a person's own test call to production as production, as Test calls says."""
    if environment == SimEnvironment.UAT:
        return CallEnvironment.UAT
    return SIMULATION if purpose == SimPurpose.CONFIRM else CallEnvironment.PRODUCTION


# UAT


def _patch_test(agent_id: int, number: int, key: str, change: Callable[[dict[str, Any]], None]) -> None:
    """Update one block of a version's test record."""
    with session_scope() as db:
        version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number)).first()
        if version is None:
            return
        test = dict(version.test or {})
        block = dict(test.get(key) or {})
        change(block)
        test[key] = block
        version.test = test


def _step(agent_id: int, number: int, key: str, text: str, state: str = "done") -> None:
    def change(block: dict[str, Any]) -> None:
        steps = [s for s in block.get("steps") or [] if s.get("text") != text]
        block["steps"] = [*steps, {"text": text, "state": state, "at": _now()}]

    _patch_test(agent_id, number, key, change)


async def ensure_uat_agent(agent_id: int) -> tuple[str, bool]:
    """The ElevenLabs id of this agent's UAT copy, creating the copy when there is none. Returns (id, created)."""
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        cfg = dict(agent.provider_config or {})  # pyright: ignore[reportOptionalMemberAccess]
        key = stack.require_secret(db, agent.project_id, "elevenlabs", agent.credential_id).value  # pyright: ignore[reportOptionalMemberAccess]
        name, source = agent.name, cfg.get("agent_id", "")  # pyright: ignore[reportOptionalMemberAccess]
        existing = (cfg.get("uat") or {}).get("agent_id") or ""
    client = ElevenLabsClient(key)
    if existing:
        try:
            await client.get_agent(existing)
            return existing, False
        except ElevenLabsError as exc:
            if exc.status_code != 404:  # only a copy that is gone is replaced; any other error must not leave a second copy behind
                raise
    copy_id = await client.duplicate_agent(source, f"[UAT] {name}"[:100])
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        if agent is None:
            log.warning("Agent %s was deleted while its UAT copy was made; the copy %s stays in the ElevenLabs account", agent_id, copy_id)
            raise RuntimeError("The agent was deleted while its UAT copy was being made")
        agent.provider_config = {**(agent.provider_config or {}), "uat": {"agent_id": copy_id, "created_at": _now()}}
    return copy_id, True


def _uat_sources(db: Session, version: AgentVersion, limit: int) -> list[CallLog]:
    """The conversations to phone in again: the first one behind each issue, most issues first."""
    picked: list[int] = []
    issues = db.scalars(select(Issue).where(Issue.id.in_(version.issue_ids or [])).order_by(Issue.id)).all()
    for depth in range(3):
        for issue in issues:
            ids = [e.get("call_id") for e in issue.evidence or [] if e.get("call_id")]
            if depth < len(ids) and ids[depth] not in picked:
                picked.append(ids[depth])
    found = {c.id: c for c in db.scalars(select(CallLog).where(CallLog.id.in_(picked))).all()}
    return [found[i] for i in picked if i in found and any(t.get("role") == "caller" for t in found[i].transcript or [])][:limit]


def _has_caller(call: CallLog) -> bool:
    return any(t.get("role") == "caller" for t in call.transcript or [])


def _uat_issue_sources(db: Session, version: AgentVersion) -> list[CallLog]:
    """One conversation per issue in the draft, so every issue is judged on a call of its own.

    An issue's call is the first conversation behind it that has caller turns. Two issues behind the same
    conversation share that call: it is evidence for both. An issue with no such conversation gets no call.
    """
    issues = db.scalars(select(Issue).where(Issue.id.in_(version.issue_ids or [])).order_by(Issue.id)).all()
    wanted = [e.get("call_id") for i in issues for e in i.evidence or [] if e.get("call_id")]
    found = {c.id: c for c in db.scalars(select(CallLog).where(CallLog.id.in_(wanted))).all()} if wanted else {}
    picked: list[int] = []
    for issue in issues:
        ids = [e.get("call_id") for e in issue.evidence or [] if e.get("call_id") in found and _has_caller(found[e.get("call_id")])]
        if any(i in picked for i in ids):
            continue  # already covered by a call placed for another issue
        if ids:
            picked.append(ids[0])
    return [found[i] for i in picked]


class UatVerdict(TypedDict):
    """One issue's verdict on the UAT calls: how many of its metric's scores passed."""

    issue_id: int
    title: str
    metric_name: str
    passed: int
    total: int
    failing: list[Optional[int]]  # the new conversations whose score failed


class UatRegression(TypedDict):
    """A check that passed on the original conversation and fails on the new one."""

    call_id: int
    metric_name: str


def _verdicts(db: Session, version: AgentVersion, pairs: list[tuple[int, int]]) -> tuple[list[UatVerdict], list[UatRegression]]:
    """Per issue: did its metric pass on the new calls. Plus anything that passed before and fails now."""
    rows = []
    for issue in db.scalars(select(Issue).where(Issue.id.in_(version.issue_ids or [])).order_by(Issue.id)).all():
        behind = {e.get("call_id") for e in issue.evidence or []}
        mine = [new for old, new in pairs if old in behind]  # only its own call: another issue's call says nothing about this one
        scores = (
            db.scalars(select(Score).where(Score.call_log_id.in_(mine), Score.metric_id == issue.metric_id, Score.status == ScoreStatus.OK, Score.passed.is_not(None))).all()
            if issue.metric_id and mine
            else []
        )
        rows.append({
            "issue_id": issue.id, "title": issue.title, "metric_name": issue.metric_name,
            "passed": sum(1 for s in scores if s.passed), "total": len(scores), "failing": sorted({s.call_log_id for s in scores if not s.passed}),  # pyright: ignore[reportArgumentType]
        })
    # regressions are judged on the evals written for this agent; project-wide ones vary too much between two calls
    own = set(db.scalars(select(Metric.id).where(Metric.agent_id == version.agent_id)))
    # a check that already has its own unfixed root cause on this agent is known to fail, and this draft does not
    # claim to fix it: it stays with that root cause instead of blocking every other fix
    own -= set(db.scalars(select(Issue.metric_id).where(
        Issue.agent_id == version.agent_id, Issue.status.in_((IssueStatus.OPEN, IssueStatus.ESCALATED)), Issue.id.not_in(version.issue_ids or [0]), Issue.metric_id.is_not(None),
    )))
    regressions = []
    for old, new in pairs:
        was_ok = {s.metric_id for s in db.scalars(select(Score).where(Score.call_log_id == old, Score.passed.is_(True))).all() if s.metric_id in own}
        for s in db.scalars(select(Score).where(Score.call_log_id == new, Score.passed.is_(False), Score.status == ScoreStatus.OK)).all():
            if s.metric_id in was_ok:
                regressions.append({"call_id": new, "metric_name": s.metric_name})
    return rows, regressions


async def _call_batch(agent_id: int, number: int, key: str, environment: SimEnvironment, purpose: SimPurpose, sources: list[tuple[int, str, dict[str, Any]]]) -> list[tuple[int, int]]:
    """Phone in each source conversation again. Returns [(source conversation, new conversation)] for the calls that came back."""
    sem = asyncio.Semaphore(PARALLEL)
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        there = evidence_store.still_there(db, [source for source, _, _ in sources])  # their briefs were written a while ago
        sources = [s for s in sources if s[0] in there]
        sims = [SimRun(project_id=agent.project_id, agent_id=agent_id, environment=environment, purpose=purpose, version_number=number, scenario=scenario, variables=variables, source_call_id=source) for source, scenario, variables in sources]  # pyright: ignore[reportOptionalMemberAccess]
        db.add_all(sims)
        db.flush()
        sim_ids = [s.id for s in sims]
    _patch_test(agent_id, number, key, lambda block: block.update(sim_ids=[*(block.get("sim_ids") or []), *sim_ids]))

    async def one(sim_id: int) -> Optional[int]:
        async with sem:
            return await run_sim(sim_id)

    # every call is waited for, also when one could not even record how it ended: none may go on after its job
    results = await asyncio.gather(*(one(s) for s in sim_ids), return_exceptions=True)
    return [(source, new) for (source, _, _), new in zip(sources, results) if isinstance(new, int)]


async def _run_uat(agent_id: int, number: int) -> None:
    key = "uat"
    try:
        _step(agent_id, number, key, "Preparing the UAT copy of the agent", "running")
        uat_id, created = await ensure_uat_agent(agent_id)
        _step(agent_id, number, key, "Preparing the UAT copy of the agent")
        _patch_test(agent_id, number, key, lambda b: b.update(agent_id=uat_id, created_copy=created))
        with session_scope() as db:
            agent = db.get(Agent, agent_id)
            version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number)).first()
            secret = stack.require_secret(db, agent.project_id, "elevenlabs", agent.credential_id).value  # pyright: ignore[reportOptionalMemberAccess]
            prompt, first_message = version.prompt, version.first_message  # pyright: ignore[reportOptionalMemberAccess]
            sources = [(c.id, replay_scenario(c), _caller_variables(c)) for c in _uat_issue_sources(db, version)]  # pyright: ignore[reportArgumentType]
        text = f"Loading draft v{number} into the UAT copy"
        _step(agent_id, number, key, text, "running")
        uat_client = ElevenLabsClient(secret)
        await uat_client.set_system_prompt(uat_id, prompt)
        if first_message is not None:  # the draft changes the opening line the platform speaks before the prompt
            await uat_client.set_first_message(uat_id, first_message)
        _step(agent_id, number, key, text)
        if not sources:
            raise voicesim.VoiceSimError("None of the conversations behind these issues has caller turns to phone in again")
        text = f"Phoning in {len(sources)} failed conversation{'s' if len(sources) != 1 else ''} again"
        _step(agent_id, number, key, text, "running")
        pairs = await _call_batch(agent_id, number, key, SimEnvironment.UAT, SimPurpose.UAT, sources)
        _step(agent_id, number, key, text)
        with session_scope() as db:
            version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number)).first()
            rows, regressions = _verdicts(db, version, pairs)  # pyright: ignore[reportArgumentType]
        missing = len(sources) - len(pairs)
        judged = [r for r in rows if r["total"]]
        still_failing = any(r["passed"] < r["total"] for r in judged)
        # every issue has to be judged on its own call and pass; a call that never came back is not a pass
        ok = bool(rows) and len(judged) == len(rows) and not still_failing and not regressions
        if ok:
            error = ""
        elif missing:
            error = f"{missing} of {len(sources)} UAT calls did not complete. Open Test calls to see why, then run UAT again."
        elif still_failing:
            error = "The draft still fails the check it was meant to fix"
        elif regressions and len(judged) == len(rows):
            error = "A check that passed before fails on the draft"
        else:
            unjudged = len(rows) - len(judged)
            error = f"The UAT calls gave the evals nothing to judge for {unjudged} of {len(rows)} issue{'s' if len(rows) != 1 else ''}. Listen to the calls, then run UAT again."
        _patch_test(agent_id, number, key, lambda b: b.update(
            status="passed" if ok else "failed", rows=rows, regressions=regressions, call_ids=[new for _, new in pairs], finished_at=_now(), error=error,
        ))
    except Exception as exc:  # noqa: BLE001
        message = str(exc)[:600]
        _patch_test(agent_id, number, key, lambda b: b.update(status="failed", error=message, finished_at=_now()))


def _draft(db: Session, agent: Agent, number: int) -> AgentVersion:
    version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent.id, AgentVersion.number == number)).first()
    if version is None:
        raise NotFound(f"Version {number} not found")
    return version


async def start_uat(agent_id: int, number: int, p: Principal, db: Session) -> VersionAnswer:
    """Test a draft in UAT. ElevenLabs agents are phoned on their UAT copy. An agent on another platform cannot be: its
    draft is `untested`, and a person decides on the release. With no platform at all the replay stands as the UAT run."""
    agent = db.get(Agent, agent_id)
    if agent is None or agent.project_id != p.project_id:
        raise NotFound(f"Agent {agent_id} not found")
    version = _draft(db, agent, number)
    with let_go_on_error(db):
        db.refresh(version, with_for_update={"key_share": True})  # two presses at once start one run
        if version.source != VersionSource.FIX or version.status != VersionStatus.DRAFT:
            raise Conflict("Only a draft from the loop goes through UAT")
        if not _version_out(version)["green"]:
            raise Conflict("Replay the draft first; UAT starts once every issue passes on replay")
        if ((version.test or {}).get("uat") or {}).get("status") == "running":
            raise Conflict("UAT is already running for this version")
        voice = agent.provider == "elevenlabs" and bool((agent.provider_config or {}).get("agent_id"))
        if voice:
            try:
                stack.require_secret(db, p.project_id, "elevenlabs", agent.credential_id)
            except stack.MissingCredential as exc:
                raise Invalid(str(exc)) from exc
            version.test = {**(version.test or {}), "uat": {"status": "running", "mode": "voice", "started_at": _now(), "steps": [], "sim_ids": []}}
            jobs.enqueue(db, "run_uat", agent_id=agent.id, number=number)
            db.commit()
        else:
            rows = [{"issue_id": r.get("issue_id"), "title": r.get("title"), "passed": r.get("passed"), "total": r.get("total"), "failing": r.get("failing") or []} for r in (version.test or {}).get("rows") or []]
            platform = platform_ids.no_uat(agent.provider, agent.provider_config)
            step = (f"UAT calls cannot be placed on {platform} yet, so this draft was only replayed as text, not tested on the agent" if platform
                    else "No voice platform is connected for this agent, so the replay of the failed conversations stands as its UAT run")
            version.test = {**(version.test or {}), "uat": {
                "status": "untested" if platform else "passed", "mode": "replay", "started_at": _now(), "finished_at": _now(), "rows": rows, "regressions": [], "call_ids": [],
                "steps": [{"text": step, "state": "done", "at": _now()}],
            }}
            db.commit()
    return {"version": _version_out(version)}


async def run_confirm(agent_id: int, number: int, count: int) -> None:
    """The `run_confirm` job: check calls to the live agent, or replays where there is no platform to phone."""
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        if agent is None:
            return
        voice, project = _is_voice(agent), db.get_one(Project, agent.project_id)
        try:
            llm = None if voice else _replay_llm(db, project)
        except Invalid as exc:  # the model was taken away since the press
            run_stopped(agent_id, number, "confirm", exc.detail)
            return
    if llm is None:
        await _run_confirm(agent_id, number, count)
    else:
        await _run_confirm_replay(agent_id, number, llm)


async def _run_confirm(agent_id: int, number: int, count: int) -> None:
    key = "confirm"
    try:
        with session_scope() as db:
            version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number)).first()
            base = _uat_sources(db, version, count)  # pyright: ignore[reportArgumentType]
            if not base:
                raise voicesim.VoiceSimError("None of the conversations behind these issues has caller turns to phone in again")
            sources = [(c.id, replay_scenario(c), _caller_variables(c)) for c in (base * count)[:count]]
        text = f"Phoning the production agent {len(sources)} time{'s' if len(sources) != 1 else ''}"
        _step(agent_id, number, key, text, "running")
        pairs = await _call_batch(agent_id, number, key, SimEnvironment.PRODUCTION, SimPurpose.CONFIRM, sources)
        _step(agent_id, number, key, text)
        await _recheck_batch(agent_id)
        missing = len(sources) - len(pairs)
        # "failed" is what the page shows an error for; the calls that did come back still count towards closing the issue
        _patch_test(agent_id, number, key, lambda b: b.update(
            status="failed" if missing else "done", call_ids=[new for _, new in pairs], finished_at=_now(),
            error=f"{missing} of {len(sources)} check calls did not complete. Open Test calls to see why, then send them again." if missing else "",
        ))
    except Exception as exc:  # noqa: BLE001
        message = str(exc)[:600]
        _patch_test(agent_id, number, key, lambda b: b.update(status="failed", error=message, finished_at=_now()))


REPLAY_PARALLEL = 4  # replayed check conversations in flight at once


REPLAY_MAX = 12       # at most this many check conversations per run


def _is_voice(agent: Agent) -> bool:
    return agent.provider == "elevenlabs" and bool((agent.provider_config or {}).get("agent_id"))


def _replay_llm(db: Session, project: Project) -> LLMConfig:
    """The model that plays both sides of a replayed check. The mock model would only write fake conversations."""
    try:
        llm = stack.judge_llm(db, project)
    except stack.MissingCredential as exc:
        raise Invalid(f"{exc} Check conversations are replayed by the model; without one there is nothing to run.") from exc
    if llm.provider == "mock":
        raise Invalid("Check conversations are replayed by the model, and this project uses the mock model. Choose a real model under Settings → Models.")
    return llm


async def _run_confirm_replay(agent_id: int, number: int, llm: LLMConfig) -> None:
    """No platform to phone: replay the conversations behind the issues on the released prompt and score them as simulated
    checks (simulation.score_replay: no timing or tool-success verdicts)."""
    from .. import fixer

    key = "confirm"
    try:
        with session_scope() as db:
            version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number)).first()
            agent = db.get(Agent, agent_id)
            project_id, prompt = agent.project_id, version.prompt  # pyright: ignore[reportOptionalMemberAccess]
            opening = version.first_message or ""  # no platform here, so only a line the version sets applies  # pyright: ignore[reportOptionalMemberAccess]
            count = min(max(loop_stages.VERIFY_MIN, len(version.issue_ids or [])), REPLAY_MAX)  # pyright: ignore[reportOptionalMemberAccess]
            base = _uat_sources(db, version, count)  # pyright: ignore[reportArgumentType]
            if not base:
                raise voicesim.VoiceSimError("None of the conversations behind these issues has caller turns to replay")
            sources = (base * count)[:count]
            for c in base:
                db.expunge(c)  # read outside this session by the replay
        n = len(sources)
        text = f"Replaying {n} check conversation{'s' if n != 1 else ''} on the released prompt v{number}"
        _step(agent_id, number, key, text, "running")
        sem = asyncio.Semaphore(REPLAY_PARALLEL)
        stamp = int(datetime.now(timezone.utc).timestamp())

        async def one(k: int, source: CallLog) -> Optional[int]:
            async with sem:
                turns = await (fixer._replay(llm, prompt, source, opening) if opening else fixer._replay(llm, prompt, source))
            transcript = normalize_transcript(label_stand_ins(turns))
            if not transcript:
                raise voicesim.VoiceSimError(f"The replay of conversation {source.id} came back empty")
            rec = {
                "external_id": f"check-v{number}-{source.id}-{k}-{stamp}",
                "transcript": transcript,
                "duration_s": transcript[-1].get("end_time") or 0.0,
                "call_started_at": utcnow(),  # after the release, so it counts as a live check
                "metadata": {"check": True, "simulated": True, "replayed_from": source.id, "prompt_version": number},
                # the replay ran with these filled into the prompt; the judge needs them to check stated amounts
                "dynamic_variables": source.dynamic_variables or {},
            }
            rec = await intake_mask.mask_record_async(project_id, rec)
            with session_scope() as db:
                if not evidence_store.still_there(db, [source.id]):  # deleted while it was replayed
                    return None
                # judges the release; never counted as production traffic
                call = ingestion._upsert(db, project_id, agent_id, "api", rec, environment=SIMULATION)
                call_id = call.id
            await scoring.score_now(call_id)  # awaited: the scores must exist before the issues are judged
            return call_id

        call_ids = [c for c in await asyncio.gather(*(one(k, s) for k, s in enumerate(sources))) if c is not None]
        _step(agent_id, number, key, text)
        await _recheck_batch(agent_id)
        note = (
            f"No platform is connected for this agent, so {n} check conversation{'s were' if n != 1 else ' was'} replayed on the released prompt: "
            "a model played the caller and the released prompt played the agent. They are simulations: not counted as production, "
            "and not scored on timing or tool results, which a replay does not really have."
        )
        _step(agent_id, number, key, note)
        _patch_test(agent_id, number, key, lambda b: b.update(status="done", call_ids=call_ids, finished_at=_now(), error=""))
    except Exception as exc:  # noqa: BLE001
        message = str(exc)[:600]
        _patch_test(agent_id, number, key, lambda b: b.update(status="failed", error=message, finished_at=_now()))
