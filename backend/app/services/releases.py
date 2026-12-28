# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Releasing a version of an agent's prompt: making it the current one here, and writing it to the agent's platform.

What is written to a platform is what customers hear from then on, so it is a job that is tried once (`publish_version`).
Who asked and how it ended are kept on the version (`test["publish"]`); the request waits for it and answers as before."""
from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any, Optional

import httpx
from anyio import to_thread
from sqlalchemy import String, cast, select, text
from sqlalchemy.orm import Session

from .. import loop_stages, platform_ids, prompt_versions, stack
from ..db import let_go_on_error, session_scope
from ..enums import IssueStatus, ReopenedBy, VersionSource, VersionStatus
from ..integrations.elevenlabs import ElevenLabsClient
from ..integrations.vapi import VapiClient
from ..models import Agent, AgentVersion, Issue, utcnow
from . import jobs, loop_jobs
from .errors import Conflict, DomainError, Invalid

WAIT_S = 60.0  # how long a request waits for its turn; Cloudflare gives it about 100 s


class PlatformFailed(DomainError):
    status = 424  # not 502: Cloudflare replaces a 502's body with its own page, hiding the platform's message


class NoAnswer(PlatformFailed):
    """The request may have arrived all the same."""


async def push(db: Session, agent: Agent, prompt: str, first_message: Optional[str] = None) -> None:
    """Write the prompt (and on ElevenLabs the version's opening line, when it sets one) to the agent's platform;
    raises before anything changes locally."""
    cfg = agent.provider_config or {}
    # without the id the platform call has no target: say so before touching anything
    problem = platform_ids.sync_error(agent.provider, cfg) if agent.provider in ("vapi", "elevenlabs") else None
    if problem:
        raise Invalid(problem)
    try:
        if agent.provider == "vapi":
            secret = stack.require_secret(db, agent.project_id, "vapi", agent.credential_id)
            await VapiClient(secret.value).set_system_prompt(cfg.get("assistant_id", ""), prompt)
        elif agent.provider == "elevenlabs":
            secret = stack.require_secret(db, agent.project_id, "elevenlabs", agent.credential_id)
            client = ElevenLabsClient(secret.value)
            await client.set_system_prompt(cfg.get("agent_id", ""), prompt)
            if first_message is not None:
                await client.set_first_message(cfg.get("agent_id", ""), first_message)
        else:
            raise Invalid("Only Vapi and ElevenLabs agents can be published automatically. Copy the prompt instead.")
        agent.platform_prompt = prompt  # what the platform holds now, to tell a later edit made there
    except stack.MissingCredential as exc:
        raise Invalid(str(exc)) from exc
    except DomainError:
        raise
    except httpx.TransportError as exc:  # often without a text of its own
        raise NoAnswer(str(exc) or type(exc).__name__) from exc
    except Exception as exc:
        raise PlatformFailed(str(exc) or type(exc).__name__) from exc


async def platform_prompt(db: Session, agent: Agent) -> Optional[str]:
    """The prompt on the agent's platform now; None when it cannot be read (no id, no key, an error)."""
    cfg = agent.provider_config or {}
    if agent.provider not in ("vapi", "elevenlabs") or platform_ids.sync_error(agent.provider, cfg):
        return None
    try:
        secret = stack.require_secret(db, agent.project_id, agent.provider, agent.credential_id).value
        if agent.provider == "vapi":
            from ..integrations.vapi import assistant_summary

            info = assistant_summary(await asyncio.wait_for(VapiClient(secret).get_assistant(cfg.get("assistant_id", "")), timeout=15))
        else:
            from ..integrations.elevenlabs import agent_summary

            info = agent_summary(await asyncio.wait_for(ElevenLabsClient(secret).get_agent(cfg.get("agent_id", "")), timeout=15))
    except Exception:  # noqa: BLE001 - the warning is a courtesy; publishing does not depend on it
        return None
    return info.get("system_prompt") or ""


def _reopen_after_rollback(db: Session, agent: Agent, versions: list[AgentVersion], restored: AgentVersion) -> list[int]:
    """Issues released or confirmed whose fix the restored prompt does not carry go back to open. Decided by
    content, not version numbers: a rollback makes a new, higher-numbered version, so numbers say nothing about which
    fixes a prompt holds."""
    reopened = []
    for issue in db.scalars(select(Issue).where(Issue.agent_id == agent.id, Issue.status.in_((IssueStatus.FIXED, IssueStatus.VERIFIED))).order_by(Issue.id)).all():
        fixing = loop_stages.release_of(issue, versions)
        if fixing is not None and not prompt_versions.carries_fix(restored.prompt, restored.first_message, fixing, issue.id):
            issue.status, issue.verified_at, issue.reopened_by = IssueStatus.OPEN, None, ReopenedBy.PROMPT
            reopened.append(issue.id)
    return reopened


def ours(db: Session, agent: Agent, remote: str) -> bool:
    """The platform's prompt is the agent's prompt here, or one this app released or sent there without hearing how it ended:
    whoever put it there, it was not edited on the platform."""
    if prompt_versions.same(remote, agent.description):
        return True
    return any(prompt_versions.same(remote, v.prompt) for v in loop_jobs._versions(db, agent)
               if v.status in (VersionStatus.LIVE, VersionStatus.RETIRED) or _record(v).get("sent"))


def release(db: Session, agent: Agent, version: AgentVersion, by: str, untested: bool) -> tuple[AgentVersion, list[int]]:
    """Make a version the current one: that version (a new one after a rollback) and the issues this opened again. Does
    not commit."""
    versions = loop_jobs._versions(db, agent)
    if version.status == VersionStatus.RETIRED:
        # a rollback: the older prompt comes back as a new version, with who and when
        reopened = _reopen_after_rollback(db, agent, list(versions), version)
        prompt_versions.record(db, agent, version.prompt, f"Rolled back to v{version.number}", by, first_message=version.first_message)
        made = prompt_versions.live_of(loop_jobs._versions(db, agent))
        if made is None or not prompt_versions.same(made.prompt, version.prompt):  # the prompt was already this one: make the version itself current
            _only_live(versions, version)
            made = version
        return made, reopened
    if untested:  # kept on the version: who released it without a test on the platform
        version.test = {**(version.test or {}), "uat": {**loop_stages.uat_of(version), "accepted_by": by, "accepted_at": utcnow().isoformat()}}
    agent.description = version.prompt
    if version.status != VersionStatus.LIVE:  # the live checks that close an issue count from this moment
        version.released_at = utcnow()
        version.released_by = by
    _only_live(versions, version)
    # released is not closed: the issue stays under watch until live conversations pass its metric. Only a fix
    # release does this; a manual version's issue_ids are issues it watches, and one reopened since stays open
    for issue_id in (version.issue_ids or []) if version.source == VersionSource.FIX else []:
        issue = db.get(Issue, issue_id)
        if issue is not None and issue.status == IssueStatus.OPEN:
            issue.status, issue.reopened_by = IssueStatus.FIXED, None
    return version, []


def _only_live(versions: list[AgentVersion], live: AgentVersion) -> None:
    for v in versions:
        v.status = VersionStatus.LIVE if v.number == live.number else (VersionStatus.RETIRED if v.status == VersionStatus.LIVE else v.status)
    live.status = VersionStatus.LIVE


def _record(version: AgentVersion) -> dict[str, Any]:
    return dict((version.test or {}).get("publish") or {})


def _put(version: AgentVersion, **fields: object) -> None:
    version.test = {**(version.test or {}), "publish": {**_record(version), **fields}}


def _locked(db: Session, agent_id: int, number: int) -> Optional[AgentVersion]:
    return db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number).with_for_update(key_share=True)).first()


def _what(version: AgentVersion) -> tuple[object, ...]:
    """What a person who presses Publish has seen of the version."""
    return version.status, version.prompt, version.first_message, _record(version)


def _enqueue(db: Session, agent: Agent, version: AgentVersion, by: str, untested: bool) -> None:
    _put(version, status="running", started_at=utcnow().isoformat(), by=by, untested=untested, sent=False, error="", code=0, made=None, reopened=[])
    if not loop_jobs.RUN_INLINE:
        # a person waits for the answer, so not behind the long jobs of the slow lane
        jobs.enqueue(db, "publish_version", queue="fast", agent_id=agent.id, number=version.number)
    db.commit()


async def publish(db: Session, agent: Agent, version: AgentVersion, by: str, untested: bool) -> tuple[AgentVersion, list[int]]:
    """Write the version to the agent's platform and release it, through the queue; what `release` answers. Raises when
    the platform refused, or when other work on this agent did not end within WAIT_S: then nothing was published."""
    read = _what(version)
    with let_go_on_error(db):
        db.refresh(version, with_for_update={"key_share": True})
        if _record(version).get("status") == "running":
            raise Conflict("This version is already being published. Wait for it to finish.")
        if _what(version) != read:  # another press was first, and has ended: this one was not made knowing that
            raise Conflict("This version was published or changed a moment ago. Reload the page to see how it stands.")
        _enqueue(db, agent, version, by, untested)
    agent_id, number = agent.id, version.number
    if loop_jobs.RUN_INLINE:
        await run(agent_id, number)
    done = await _ended(agent_id, number)
    db.expire_all()
    if done["status"] != "done":
        failed = DomainError(str(done["error"]))
        failed.status = int(done["code"] or PlatformFailed.status)
        raise failed
    made = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == done["made"])).one()
    return made, list(done["reopened"])


async def _ended(agent_id: int, number: int) -> dict[str, Any]:
    end, busy = asyncio.get_running_loop().time() + WAIT_S, False
    while True:
        with session_scope() as db:
            version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number)).first()
            found = _record(version) if version is not None else {"status": "failed", "error": "The version was deleted", "code": 404}
        if found.get("status") != "running":
            return found
        if asyncio.get_running_loop().time() > end:
            # in a thread, which may wait for the row: given up on, the job could still publish after the refusal
            if not await to_thread.run_sync(_take_back, agent_id, number):  # it has begun
                return {"status": "failed", "code": 503, "error": "The platform has not answered yet. Reload the page in a minute to see whether it was published."}
            raise Conflict("Other work on this agent is still running, so nothing was published. Try again when it is done." if busy else
                           "The background worker did not get to it in time, so nothing was published. Try again in a few minutes.")
        busy = busy or _agent_busy(agent_id)  # also when that work ended just now: a worker needs seconds to notice
        await asyncio.sleep(0.1)


def _agent_busy(agent_id: int) -> bool:
    with session_scope() as db:
        return bool(db.scalar(text("SELECT EXISTS (SELECT FROM procrastinate_jobs WHERE lock = :l AND status = 'doing')"), {"l": f"agent:{agent_id}"}))


def _take_back(agent_id: int, number: int) -> bool:
    """Withdraw a job that has not begun, so that nothing is published after the person was told it was not."""
    with session_scope() as db:
        version = _locked(db, agent_id, number)
        waiting = db.execute(text("""UPDATE procrastinate_jobs SET status = 'cancelled' WHERE task_name = 'publish_version' AND status = 'todo'
                                     AND (args->>'agent_id')::int = :a AND (args->>'number')::int = :n RETURNING id"""), {"a": agent_id, "n": number}).all()
        if waiting and version is not None:
            _put(version, status="failed", error="It did not get its turn within a minute, so nothing was published. Try again.", finished_at=utcnow().isoformat())
        return bool(waiting)


async def run(agent_id: int, number: int) -> None:
    """The `publish_version` job. It notes that it is about to write to the platform before it does: a second job for the
    same request writes nothing."""
    with session_scope() as db:
        version = _locked(db, agent_id, number)
        if version is None or _record(version).get("status") != "running" or _record(version).get("sent"):
            return
        _put(version, sent=True)
        asked = _record(version)
    try:
        with session_scope() as db:
            agent, version = db.get_one(Agent, agent_id), _get(db, agent_id, number)
            await push(db, agent, version.prompt, **({"first_message": version.first_message} if version.first_message is not None else {}))
            made, reopened = release(db, agent, version, str(asked.get("by") or ""), bool(asked.get("untested")))
            db.flush()
            _put(version, status="done", made=made.number, reopened=reopened, finished_at=utcnow().isoformat())
    except NoAnswer as exc:
        stopped(agent_id, number, f"No answer from the platform ({exc.detail})")
    except DomainError as exc:
        _failed(agent_id, number, exc.detail, exc.status)


def _get(db: Session, agent_id: int, number: int) -> AgentVersion:
    return db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id, AgentVersion.number == number)).one()


def _failed(agent_id: int, number: int, reason: str, code: int) -> None:
    with session_scope() as db:
        version = _locked(db, agent_id, number)
        if version is not None and _record(version).get("status") == "running":
            _put(version, status="failed", error=reason, code=code, finished_at=utcnow().isoformat())


def stopped(agent_id: int, number: int, reason: str) -> None:
    """It ended without an answer: what the platform holds now is not known when the request was already on its way."""
    with session_scope() as db:
        version = _locked(db, agent_id, number)
        if version is not None and _record(version).get("status") == "running":
            _end_unknown(db, version, reason)


def _end_unknown(db: Session, version: AgentVersion, reason: str) -> None:
    error = f"{reason.rstrip('.')}. Nothing was written to the platform; publish it again."
    if _record(version).get("sent"):
        platform = platform_ids.PLATFORM.get(db.get_one(Agent, version.agent_id).provider, "the platform")
        error = f"It is not known whether v{version.number} reached {platform}. Check the agent's prompt there, or publish v{version.number} again. ({reason.rstrip('.')}.)"
    _put(version, status="failed", error=error, code=PlatformFailed.status, finished_at=utcnow().isoformat())


RECONCILE_AFTER = timedelta(minutes=5)
INTERRUPTED = "Interrupted by a server restart"


def reconcile() -> int:
    """Releases on record whose job is gone: record them as failed, or the version could never be published again. Nothing
    is published here. Returns how many."""
    before, found = (utcnow() - RECONCILE_AFTER).isoformat(), 0
    with session_scope() as db:
        # the rows first, then the jobs: a press waits for its version's row, so none can come in between
        for version in db.scalars(select(AgentVersion).where(cast(AgentVersion.test, String).like("%publish%running%")).with_for_update(key_share=True)):
            record = _record(version)
            if record.get("status") != "running" or str(record.get("started_at") or "") > before or _job_of(db, version):
                continue
            _end_unknown(db, version, INTERRUPTED)
            found += 1
    return found


def _job_of(db: Session, version: AgentVersion) -> bool:
    return bool(db.scalar(text("""SELECT EXISTS (SELECT FROM procrastinate_jobs WHERE task_name = 'publish_version' AND status IN ('todo', 'doing')
                                  AND (args->>'agent_id')::int = :a AND (args->>'number')::int = :n)"""), {"a": version.agent_id, "n": version.number}))
