# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Every change to an agent's prompt is a version, with who made it and when.

The agent's prompt (`agent.description`) is what judging and drafting read, and the live version is its snapshot.
A Setup edit, a Sync from the platform and a rollback each save the new prompt as a manual version that goes live;
the one before is retired, never lost. An agent edited before versions were kept gets its old prompt saved first.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .models import Agent, AgentVersion, Issue, utcnow
from .enums import IssueStatus, ReopenedBy, VersionSource, VersionStatus

if TYPE_CHECKING:
    from .deps import Principal

UNRECORDED_NOTE = "The prompt in use, recorded as a version (it was changed before every change was kept)"


def who(p: "Principal") -> str:
    """Who made a change: the signed-in member's email or name, else "API key"."""
    user = getattr(p, "user", None) or {}
    return str(user.get("email") or user.get("name") or ("API key" if getattr(p, "api_key", None) is not None else ""))[:200]


def versions_of(db: Session, agent_id: int) -> list[AgentVersion]:
    return list(db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id).order_by(AgentVersion.number)).all())


def live_of(versions: list[AgentVersion]) -> Optional[AgentVersion]:
    live = [v for v in versions if v.status == VersionStatus.LIVE]
    return max(live, key=lambda v: v.number) if live else None


def same(a: Optional[str], b: Optional[str]) -> bool:
    """Two prompts that differ only in whitespace are the same prompt: no version, no stale draft, no warning."""
    return " ".join((a or "").split()) == " ".join((b or "").split())


def drifted(agent: Agent, versions: list[AgentVersion]) -> bool:
    """The agent's prompt is not its live version's: it changed somewhere no version recorded."""
    live = live_of(versions)
    return live is not None and not same(live.prompt, agent.description)


def add_version(db: Session, agent_id: int, **fields: object) -> AgentVersion:
    """Insert a version with the next free number, chosen at insert time inside a savepoint and chosen again if a
    concurrent insert (a Setup save during a Draft fix job) took it first."""
    for attempt in range(5):
        number = (db.scalar(select(func.max(AgentVersion.number)).where(AgentVersion.agent_id == agent_id)) or 0) + 1
        version = AgentVersion(agent_id=agent_id, number=number, **fields)
        try:
            with db.begin_nested():
                db.add(version)
                db.flush()
            return version
        except IntegrityError:
            if attempt == 4:
                raise
    raise RuntimeError("unreachable")


def watched_issue_ids(db: Session, agent: Agent, prompt: str) -> list[int]:
    """Issues released and still being confirmed whose fix the prompt still carries: a manual version that goes live
    keeps them, so check conversations can still be run on it."""
    from . import loop_stages  # imports models only, but keep this module light

    versions = versions_of(db, agent.id)
    out = []
    for issue in db.scalars(select(Issue).where(Issue.agent_id == agent.id, Issue.status == IssueStatus.FIXED).order_by(Issue.id)).all():
        fixing = loop_stages.release_of(issue, versions)
        if fixing is not None and carries_fix(prompt, None, fixing, issue.id):
            out.append(issue.id)
    return out


def carries_fix(prompt: str, first_message: Optional[str], fixing: AgentVersion, issue_id: int) -> bool:
    """Whether `prompt` (and opening line) still holds the change `fixing` made for the issue: every `after` of its
    hunks for that issue is in it. With no hunk to go by, the fixing version's own prompt is the reference."""
    hunks = [h for h in fixing.hunks or [] if h.get("issue_id") == issue_id and not h.get("set_aside")]
    if not hunks:
        return same(prompt, fixing.prompt)
    flat = " ".join((prompt or "").split())
    for h in hunks:
        after = " ".join((h.get("after") or "").split())
        if h.get("target") == "first_message":
            if first_message is not None and not same(first_message, h.get("after")):
                return False
        elif after and after not in flat:
            return False
    return True


def current_greeting(agent: Agent, versions: list[AgentVersion]) -> Optional[str]:
    """The opening line the agent has as far as we know: the newest released version's (one that records it), else
    the one last synced from the platform; None when neither is known."""
    released = [v for v in versions if v.status in (VersionStatus.LIVE, VersionStatus.RETIRED) and v.first_message is not None]
    if released:
        return max(released, key=lambda v: v.number).first_message
    synced = (agent.provider_config or {}).get("first_message")
    return synced if isinstance(synced, str) else None


def greeting_changed(agent: Agent, versions: list[AgentVersion], first_message: Optional[str]) -> bool:
    """`first_message` is a new opening line: one was known before and this one differs (beyond whitespace)."""
    known = current_greeting(agent, versions)
    return first_message is not None and known is not None and not same(first_message, known)


def record(db: Session, agent: Agent, prompt: Optional[str], note: str, by: str, *, first_message: Optional[str] = None,
           greeting_versions: bool = False) -> Optional[AgentVersion]:
    """Make `prompt` the agent's prompt as a new live manual version (the live one retires). None when nothing changes:
    `prompt` None, the same prompt, or one that differs only in whitespace (then the text is kept, with no version).
    With `greeting_versions` (a Sync), the same prompt with a new opening line (`first_message`) is a version too, so
    each version's greeting is the one that applied; a greeting seen for the first time is not a change.

    The prompt it replaces is saved first when no version holds it: before the agent's first version, or after an
    unrecorded edit. A prompt equal to the agent's but not to its live version (an edit made before every change was
    kept) is recorded too. Issues still being confirmed whose fix the new prompt carries stay on the new version."""
    if prompt is None:
        return None
    old = agent.description or ""
    versions = versions_of(db, agent.id)
    live = live_of(versions)
    unrecorded = live is not None and not same(live.prompt, old)
    if same(prompt, old) and not unrecorded and not (greeting_versions and greeting_changed(agent, versions, first_message)):
        agent.description = prompt
        return None
    if old.strip() and (live is None or unrecorded) and not same(prompt, old):
        note_old = "The prompt before this change" if live is None else UNRECORDED_NOTE
        add_version(db, agent.id, project_id=agent.project_id, prompt=old, status=VersionStatus.RETIRED, source=VersionSource.MANUAL, note=note_old)
    for v in versions_of(db, agent.id):
        if v.status == VersionStatus.LIVE:
            v.status = VersionStatus.RETIRED
    # an edit that drops a released fix puts its issue back in the loop, as a rollback does
    reopened = reopen_dropped(db, agent, prompt, first_message)
    rewatch_restored(db, agent, prompt, first_message)
    now = utcnow()
    version = add_version(db, agent.id, project_id=agent.project_id, prompt=prompt, status=VersionStatus.LIVE, source=VersionSource.MANUAL, note=note[:300], created_by=by,
                          released_at=now, released_by=by, first_message=first_message, issue_ids=watched_issue_ids(db, agent, prompt))
    agent.description = prompt
    db.flush()
    version.reopened = reopened  # not stored: what the caller tells the user
    return version


def reopen_dropped(db: Session, agent: Agent, prompt: str, first_message: Optional[str] = None) -> list[int]:
    """Issues released or confirmed whose fix `prompt` (and opening line, when given) no longer carries go back to
    open; their ids. Judged from the fixing version's hunks, as a rollback is."""
    from . import loop_stages

    versions = versions_of(db, agent.id)
    reopened = []
    for issue in db.scalars(select(Issue).where(Issue.agent_id == agent.id, Issue.status.in_((IssueStatus.FIXED, IssueStatus.VERIFIED))).order_by(Issue.id)).all():
        fixing = loop_stages.release_of(issue, versions)
        if fixing is not None and not carries_fix(prompt, first_message, fixing, issue.id):
            issue.status, issue.verified_at, issue.reopened_by = IssueStatus.OPEN, None, ReopenedBy.PROMPT
            reopened.append(issue.id)
    return reopened


def rewatch_restored(db: Session, agent: Agent, prompt: str, first_message: Optional[str] = None) -> list[int]:
    """Issues a prompt change reopened (reopened_by "prompt") whose fix `prompt` carries again go back under watch
    ("fixed"); their ids. An issue reopened by a failing conversation is not touched."""
    from . import loop_stages

    versions = versions_of(db, agent.id)
    back = []
    for issue in db.scalars(select(Issue).where(Issue.agent_id == agent.id, Issue.status == IssueStatus.OPEN, Issue.reopened_by == ReopenedBy.PROMPT).order_by(Issue.id)).all():
        fixing = loop_stages.release_of(issue, versions)
        if fixing is not None and carries_fix(prompt, first_message, fixing, issue.id):
            issue.status, issue.reopened_by = IssueStatus.FIXED, None
            back.append(issue.id)
    return back


def record_unversioned(db: Session, dry_run: bool = False) -> dict[int, int]:
    """For data from before every change was kept: each agent whose prompt differs from its live version gets the prompt
    saved as a new live version. Counts per project; idempotent. With dry_run nothing is written."""
    counts: dict[int, int] = {}
    for agent in db.scalars(select(Agent).order_by(Agent.id)).all():
        versions = versions_of(db, agent.id)
        if not drifted(agent, versions):
            continue
        counts[agent.project_id] = counts.get(agent.project_id, 0) + 1
        if dry_run:
            continue
        record(db, agent, agent.description or "", UNRECORDED_NOTE, "")
    if not dry_run:
        db.flush()
    return counts
