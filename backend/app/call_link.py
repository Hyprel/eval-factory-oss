# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Linking a conversation to an agent, or moving it to another one.

The agent decides which metrics apply to a conversation (its own metrics, the ones switched off for it, "own metrics
only"), so a new agent re-decides which stored results count and the verdict follows, without model calls. Metrics
that now apply but have no result are listed, never run: scoring them is the user's explicit choice.
"""
from __future__ import annotations

from typing import Optional, TypedDict

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from .services import conversations as conversation_store
from .services import evidence as evidence_store
from .services import scores as score_store
from . import loop_stages, simulation
from .eval import engine
from .models import CallLog, Issue, SmeNote, Span, utcnow
from .enums import IssueStatus

LOOP_CALL = ("This conversation was placed by the loop for its agent (a UAT call or a simulated check) or by one of its test suites, "
             "so it stays with that agent.")


class UnscoredMetric(TypedDict):
    id: int
    name: str


class LinkRefused(Exception):
    """The conversation cannot move to another agent."""


def follow_agent(db: Session, call: CallLog) -> None:
    """Make what hangs off the conversation follow its agent: its trace spans and its SME notes (the loop and memory
    read notes by agent)."""
    db.execute(update(Span).where(Span.call_log_id == call.id).values(agent_id=call.agent_id))
    db.execute(update(SmeNote).where(SmeNote.call_log_id == call.id).values(agent_id=call.agent_id))


def agent_changed(db: Session, call: CallLog, before: Optional[int]) -> None:
    """After the conversation moved from agent `before` to its agent now: its spans and notes follow, and its verdict
    is recomputed from the results that count for the new agent. No model calls.

    For the loop it has only just arrived on the new agent: `linked_at` starts the wait for diagnosis afresh (an
    undiagnosed failure settles against a released issue only some minutes after that, loop_stages._settle_stale),
    and a "diagnosis found nothing" from the old agent's issues no longer stands. The old agent's open issues stop
    citing it, unless it is all an issue cites (a draft or replay on that issue still needs a conversation); released
    and closed issues keep their history.

    A move is undoable: what it takes from the old agent's loop (the examined mark, its evidence in open issues, the
    old `linked_at`) is kept in `moved_from[<agent id>]`, and a return to that agent puts it back (evidence only in
    issues still open) without starting the stale timer again. A move to an agent it never had is as above."""
    meta = dict(call.call_metadata or {})
    stash = dict(meta.pop("moved_from", None) or {})
    examined = meta.pop("loop_examined", None)
    linked_before = meta.pop("linked_at", None)
    taken: list[dict] = []
    cited = False  # an open issue of the old agent still cites it (its only evidence): diagnosed there all the same
    if before:
        for issue in db.scalars(select(Issue).where(Issue.agent_id == before, Issue.status == IssueStatus.OPEN)).all():
            kept = [e for e in evidence_store.entries(issue) if str(e.get("call_id")) != str(call.id)]
            if kept and len(kept) < len(evidence_store.entries(issue)):
                taken += [{"issue_id": issue.id, "entry": e} for e in evidence_store.entries(issue) if str(e.get("call_id")) == str(call.id)]
                evidence_store.set_entries(issue, kept)
            elif not kept and evidence_store.entries(issue):
                cited = True
    key = str(before) if before else "none"
    if examined or taken or cited:
        stash[key] = {"loop_examined": examined, "linked_at": linked_before, "evidence": taken}
    else:
        stash.pop(key, None)
    back = stash.pop(str(call.agent_id) if call.agent_id else "none", None)
    if back:  # it was diagnosed on this agent before the move: put the diagnosis back
        if back.get("loop_examined"):
            meta["loop_examined"] = back["loop_examined"]
        if back.get("linked_at"):
            meta["linked_at"] = back["linked_at"]
        for item in back.get("evidence") or []:
            issue = db.get(Issue, item.get("issue_id"))
            if issue is None or issue.agent_id != call.agent_id or issue.status != IssueStatus.OPEN:
                continue
            if any(str(e.get("call_id")) == str(call.id) for e in evidence_store.entries(issue)):
                continue
            evidence_store.set_entries(issue, [*evidence_store.entries(issue), item["entry"]][-loop_stages.EVIDENCE_CAP:])
    else:
        meta["linked_at"] = utcnow().isoformat()
    if stash:
        meta["moved_from"] = stash
    call.call_metadata = meta
    if before is None:  # its first agent: one that names no channel takes this agent's
        conversation_store.settle_channel(db, call, agent_before=None)
    follow_agent(db, call)
    engine.reconcile_calls(db, [call.id])
    conversation_store.restamp(call)


def unscored_metrics(db: Session, call: CallLog) -> list[UnscoredMetric]:
    """Metrics switched on for the conversation's agent that have no result on it yet. Empty without a transcript:
    there is nothing to score."""
    if not conversation_store.mirrored(call):
        return []
    have = score_store.metric_ids_on(db, call.id)
    return [{"id": m.id, "name": m.name} for m in engine.select_metrics(db, call.project_id, agent_id=call.agent_id) if m.id not in have]


def relink(db: Session, call: CallLog, agent_id: Optional[int]) -> list[int]:
    """Set the conversation's agent (None unlinks it) and recompute its verdict. The agent must already be checked
    to belong to the conversation's project. Returns the agents whose loop may have moved (old and new; none when
    the agent stays). The caller commits."""
    if call.environment in simulation.NOT_PRODUCTION and agent_id != call.agent_id:
        raise LinkRefused(LOOP_CALL)
    before = call.agent_id
    call.agent_id = agent_id
    if before == agent_id:
        engine.reconcile_calls(db, [call.id])
    else:
        agent_changed(db, call, before)
    db.refresh(call)
    return [] if before == agent_id else [a for a in (before, agent_id) if a]


def sync_note_agents(db: Session, *, dry_run: bool = False) -> dict[int, int]:
    """Give every SME note its conversation's agent, for notes written before linking moved them.
    Idempotent. Returns {project_id: notes changed} for projects with any. With dry_run nothing is written; the
    caller commits."""
    stale = (select(SmeNote.id, SmeNote.project_id, CallLog.agent_id).join(CallLog, CallLog.id == SmeNote.call_log_id)
             .where(SmeNote.agent_id.is_distinct_from(CallLog.agent_id)))
    report: dict[int, int] = {}
    by_agent: dict[Optional[int], list[int]] = {}
    for note_id, project_id, agent_id in db.execute(stale).all():
        report[project_id] = report.get(project_id, 0) + 1
        by_agent.setdefault(agent_id, []).append(note_id)
    if not dry_run:
        for agent_id, ids in by_agent.items():
            db.execute(update(SmeNote).where(SmeNote.id.in_(ids)).values(agent_id=agent_id))
    return dict(sorted(report.items()))
