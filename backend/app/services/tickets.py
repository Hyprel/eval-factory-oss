# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""One ticket per problem: what a root cause's ticket says, and filing it in Jira.

Filing holds an advisory lock on the problem's fingerprint, saves a draft `tracker_links` row before Jira is called and
looks for the ticket's marker first, so a second click, a second server or a crash between the two finds the ticket that was
made. That search is all there is after a create whose answer never came: one Jira has not indexed yet is not found."""
from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Optional

from sqlalchemy import ColumnElement, func, select, text
from sqlalchemy.orm import Session

from .. import intake_mask
from ..db import engine
from ..enums import Cause
from ..issue_merge import shown_title
from ..jira.client import JiraClient, JiraError, JiraTracker
from ..models import Agent, CallLog, Issue
from ..simulation import production
from ..tracker_models import TrackerLink
from ..trackers import CodeRef, Evidence, Ticket, TicketFacts, TicketState, build, fingerprint, move
from . import evidence as evidence_store
from . import scores as score_store
from .errors import Conflict

TRACKER = "jira"
_CODE_SOURCES = ("code", "codebase")


def _cited(issue: Issue) -> list[dict[str, Any]]:
    """The evidence that still names a conversation."""
    return [e for e in evidence_store.entries(issue) if isinstance(e.get("call_id"), int)]


def blocked(issue: Issue) -> str:
    """Why no ticket can be made for this root cause; "" when one can."""
    found = issue.root_cause
    if found is None:
        return "Run the root-cause analysis first: a ticket says why it happens."
    if found["results"] and all(r["error"] for r in found["results"]):
        return "The root-cause analysis failed on every conversation. Run it again."
    if found["cause"] == Cause.NO_FAILURE.value:
        return "The analysis found no real failure here, so there is nothing to file."
    if not _cited(issue):
        return "No conversation of this root cause is left to show in a ticket."
    if issue.metric_id is None:
        return "This root cause's metric was deleted, so its ticket could not be recognised again."
    return ""


def fingerprint_of(issue: Issue) -> Optional[str]:
    if blocked(issue):
        return None
    assert issue.root_cause is not None and issue.metric_id is not None
    return fingerprint(issue.agent_id, issue.metric_id, Cause(issue.root_cause["cause"]))


def _code(issue: Issue) -> tuple[tuple[CodeRef, ...], list[str]]:
    """The lines of code the analysis quoted and verified. One without a known commit is named in the ticket's text."""
    found = issue.root_cause
    assert found is not None
    commit = re.search(r"@([0-9a-fA-F]{7,64})$", found.get("repository", ""))
    refs, named = [], []
    for c in found.get("citations") or []:
        start, end = c["start_line"], c["end_line"]
        if not (c["verified"] and start and c["source"] in _CODE_SOURCES):
            continue
        lines = f"{start}-{end}" if end and end > start else str(start)
        if commit:
            refs.append(CodeRef(commit[1], c["ref"], lines))
        else:
            named.append(f"Code: {c['ref']}:{lines}")
    return tuple(refs), named


def _facts(db: Session, agent: Agent, issue: Issue) -> TicketFacts:
    if why := blocked(issue):
        raise Conflict(why)
    found, metric_id = issue.root_cause, issue.metric_id
    assert found is not None and metric_id is not None
    mine = (CallLog.project_id == agent.project_id, CallLog.agent_id == agent.id, production())

    def count(has: ColumnElement[bool]) -> int:
        return db.scalar(select(func.count()).select_from(CallLog).where(*mine, has)) or 0

    failed = count(score_store.calls_with_result(db, agent.project_id, metric_id, passed=False))
    total = count(score_store.calls_with_result(db, agent.project_id, metric_id, status="ok"))
    cited = _cited(issue)
    total = max(total, failed)
    if total == 0:  # its results are gone; the conversations it cites are what is known to have failed
        failed = total = len(cited)
    refs, named = _code(issue)
    claim = [found["reason"].strip() or shown_title(issue)]
    if found["next_step"].strip():
        claim.append(f"Suggested next step: {found['next_step'].strip()}")
    return TicketFacts(
        agent_id=agent.id, agent_name=agent.name, metric_id=metric_id, metric_name=issue.metric_name, cause=Cause(found["cause"]),
        claim="\n\n".join(claim + named), failed=failed, total=total,
        evidence=tuple(Evidence(e["call_id"], str(e.get("quote") or "")) for e in reversed(cited)),
        code_refs=refs)


def ticket_of(db: Session, agent: Agent, issue: Issue) -> Ticket:
    """What the ticket says, masked. Conflict when there is nothing to make it from."""
    def mask(value: str) -> str:
        return intake_mask.mask_text(agent.project_id, value)

    facts = _facts(db, agent, issue)
    ticket = build(facts, mask)
    title = " ".join(f"{mask(agent.name)}: {mask(shown_title(issue))}".split())
    return replace(ticket, title=title if len(title) <= 255 else title[:254] + "…")


def link_of(db: Session, issue: Issue) -> Optional[TrackerLink]:
    """The issue's own ticket, else the one already made for the same problem."""
    mine = db.scalars(select(TrackerLink).where(TrackerLink.project_id == issue.project_id, TrackerLink.tracker == TRACKER,
                                                TrackerLink.issue_id == issue.id)
                      .order_by(TrackerLink.external_key.is_(None), TrackerLink.id.desc())).first()
    if mine is not None and mine.external_key is not None:
        return mine
    same = None
    if problem := fingerprint_of(issue):
        same = db.scalars(select(TrackerLink).where(TrackerLink.project_id == issue.project_id, TrackerLink.tracker == TRACKER,
                                                    TrackerLink.fingerprint == problem)).first()
    return same or mine


@contextmanager
def _one_filing(project_id: int, problem: str) -> Iterator[None]:
    """A lock of its own connection, so the commits of the filing keep it and a dead process frees it."""
    key = {"key": f"ticket:{project_id}:{problem}"}
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        if not conn.scalar(text("SELECT pg_try_advisory_lock(hashtextextended(:key, 0))"), key):
            raise Conflict("This ticket is being filed right now. Try again in a moment.")
        try:
            yield
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(hashtextextended(:key, 0))"), key)


async def _send(tracker: JiraTracker, ticket: Ticket, board_id: Optional[str]) -> tuple[str, bool, str]:
    """The ticket's key, whether it was there already, and what went wrong after it was made."""
    if found := await tracker.find(ticket.marker):
        return found, True, ""
    key = await tracker.create(ticket)
    if board_id:
        try:
            await tracker.client.move_to_board(board_id, key)
        except JiraError as exc:
            return key, False, f"Filed as {key}, but it could not be put on the board. {exc}"
    return key, False, ""


def file(db: Session, agent: Agent, issue: Issue, client: JiraClient, project_key: str, issue_type_id: str, board_id: Optional[str],
         actor: str) -> tuple[TrackerLink, str]:
    """The problem's ticket, made now unless there is one, and a warning ("" for none). JiraError when Jira refuses: the
    draft row stays, and the next try looks for the marker before it makes anything."""
    ticket = ticket_of(db, agent, issue)
    with _one_filing(agent.project_id, ticket.fingerprint):
        link = link_of(db, issue)
        if link is not None and link.external_key is not None:
            if link.issue_id is None:  # its root cause is gone; this one is the same problem
                link.issue_id = issue.id
                db.commit()
            return link, ""
        if link is None or link.fingerprint != ticket.fingerprint:  # a draft of an older analysis is left as it is
            link = db.scalars(select(TrackerLink).where(TrackerLink.project_id == agent.project_id, TrackerLink.tracker == TRACKER,
                                                        TrackerLink.fingerprint == ticket.fingerprint)).first()
        if link is None:
            link = TrackerLink(project_id=agent.project_id, agent_id=agent.id, tracker=TRACKER, fingerprint=ticket.fingerprint,
                               state=TicketState.DRAFT)
            db.add(link)
        link.issue_id, link.project_key, link.issue_type_id, link.board_id, link.created_by = issue.id, project_key, issue_type_id, board_id, actor
        state = move(link.state or TicketState.DRAFT, TicketState.FILED, by=actor)
        db.commit()
        key, was_there, warning = asyncio.run(_send(JiraTracker(client, project_key, issue_type_id), ticket, board_id))
        if was_there:  # it may be in another project than the one asked for, and no board was touched
            link.project_key, link.board_id = key.rsplit("-", 1)[0], None
        link.state, link.external_key, link.url = state, key, client.browse(key)
        db.commit()
        return link, warning
