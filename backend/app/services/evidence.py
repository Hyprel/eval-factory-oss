# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The conversations an issue cites: one row of `issue_conversations` each, as many as there are.

Until step 5d the loop still works on `issues.evidence`, a JSON list, oldest first (`entries`, `set_entries`). Whatever a
flush changes in that list is written to the rows in the same transaction, also where the loop sets it directly.
A conversation taken out of an issue keeps its row, with `detached_at` set."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import timedelta
from typing import Any, Optional, TypedDict

from sqlalchemy import and_, case, event, func, inspect, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import set_committed_value

from ..models import CallLog, DeletedConversation, Issue, IssueConversation, Metric, utcnow


def still_there(db: Session, conversation_ids: Iterable[int], *, agent_id: Optional[int] = None, metric_ids: Iterable[int] = ()) -> set[int]:
    """Those of these conversations that exist, and do so until this transaction ends. For whoever read a conversation, was busy
    (a model was asked) and now saves something about it: asked in the transaction that saves, before its first write. A deletion
    waits for it and then finds what was saved. Locked in a deletion's order, or the two wait for each other: first the metrics and
    the agent's issues that are written too, the conversations last."""
    if metrics := sorted(set(metric_ids)):
        db.execute(select(Metric.id).where(Metric.id.in_(metrics)).order_by(Metric.id).with_for_update(read=True, key_share=True))
    if agent_id is not None:  # read again as well: a deletion took its quotes out meanwhile
        db.scalars(select(Issue).where(Issue.agent_id == agent_id).order_by(Issue.id).with_for_update(key_share=True).execution_options(populate_existing=True)).all()
    ids = sorted(set(conversation_ids))
    return set(db.scalars(select(CallLog.id).where(CallLog.id.in_(ids)).order_by(CallLog.id).with_for_update(read=True, key_share=True))) if ids else set()


def deleted_of(db: Session, project_id: int, conversation_ids: Iterable[int]) -> set[int]:
    """Those of these conversations whose deletion is on record. The others stay until this transaction ends, as with `still_there`."""
    wanted = set(conversation_ids)
    if not (missing := wanted - still_there(db, wanted)):
        return set()
    return set(db.scalars(select(DeletedConversation.conversation_id).where(DeletedConversation.project_id == project_id, DeletedConversation.conversation_id.in_(missing))))


class EvidenceIn(TypedDict):
    call_id: int
    quote: str
    span: str
    note: str
    metrics: list[str]


class EvidenceView(EvidenceIn):
    added_at: str


def entries(issue: Any) -> list[dict[str, Any]]:
    """The issue's evidence, oldest first; a copy, to be saved with `set_entries`."""
    return list(issue.evidence or [])


def set_entries(issue: Any, values: Sequence[Any]) -> None:
    """Exactly these from now on: a conversation left out is detached."""
    issue.evidence = list(values)


def evidence_of(db: Session, issue_ids: Sequence[int], *, limit: Optional[int] = None) -> dict[int, list[EvidenceView]]:
    """Newest first, at most `limit` per issue (`evidence_totals` says how many there are)."""
    out: dict[int, list[EvidenceView]] = {i: [] for i in issue_ids}
    db.flush()  # sessions here do not autoflush
    newest = (IssueConversation.added_at.desc(), IssueConversation.conversation_id.desc())
    place = func.row_number().over(partition_by=IssueConversation.issue_id, order_by=newest).label("place")
    ranked = select(IssueConversation, place).where(IssueConversation.issue_id.in_(list(issue_ids)), IssueConversation.detached_at.is_(None)).subquery()
    q = select(ranked).order_by(ranked.c.issue_id, ranked.c.place)
    for r in db.execute(q if limit is None else q.where(ranked.c.place <= limit)):
        out[r.issue_id].append({"call_id": r.conversation_id, "quote": r.quote, "span": r.span, "note": r.note, "metrics": r.metrics or [],
                                "added_at": r.added_at.isoformat()})
    return out


def evidence_totals(db: Session, issue_ids: Sequence[int]) -> dict[int, int]:
    """How many conversations each issue cites."""
    db.flush()
    q = (select(IssueConversation.issue_id, func.count()).where(IssueConversation.issue_id.in_(list(issue_ids)), IssueConversation.detached_at.is_(None))
         .group_by(IssueConversation.issue_id))
    return {**dict.fromkeys(issue_ids, 0), **{issue_id: n for issue_id, n in db.execute(q)}}


def add_evidence(db: Session, issue_id: int, new: Sequence[EvidenceIn]) -> None:
    """A conversation the issue already cites is not added twice: the new finding replaces the old one and the metrics add up."""
    issue = db.get_one(Issue, issue_id)
    have = entries(issue)
    for e in new:
        before = [h for h in have if _id(h) == e["call_id"]]
        metrics = dict.fromkeys(m for h in (*before, e) for m in h.get("metrics") or [])
        have = [*(h for h in have if _id(h) != e["call_id"]), {**e, "metrics": list(metrics)}]
    set_entries(issue, have)


def detach_evidence(db: Session, issue_ids: Sequence[int], conversation_id: int) -> list[EvidenceView]:
    """Take one conversation out of these issues; what was removed."""
    db.flush()
    cited = [r for r in db.scalars(select(IssueConversation).where(
        IssueConversation.issue_id.in_(list(issue_ids)), IssueConversation.conversation_id == conversation_id, IssueConversation.detached_at.is_(None))
        .order_by(IssueConversation.issue_id).execution_options(populate_existing=True))]
    removed: list[EvidenceView] = [{"call_id": r.conversation_id, "quote": r.quote, "span": r.span, "note": r.note, "metrics": r.metrics or [],
                                    "added_at": r.added_at.isoformat()} for r in cited]
    for issue in db.scalars(select(Issue).where(Issue.id.in_(list(issue_ids)))):
        have = entries(issue)
        keep = [e for e in have if _id(e) != conversation_id]
        if len(keep) < len(have):
            set_entries(issue, keep)
    db.execute(update(IssueConversation).where(IssueConversation.issue_id.in_([r.issue_id for r in cited]), IssueConversation.conversation_id == conversation_id)
               .values(detached_at=utcnow()).execution_options(synchronize_session=False))
    db.flush()
    return removed


def _id(entry: Any) -> Optional[int]:
    """The conversation of an entry of the list; older ones may hold it as text."""
    raw = entry.get("call_id") if isinstance(entry, dict) else None
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        return None
    try:
        number = int(raw)
    except ValueError:
        return None
    return number if 0 < number < 2**31 else None


def _text(value: Any) -> str:
    """What a text column can hold: JSON can carry a NUL or half a surrogate pair."""
    return str(value or "").replace("\x00", "").encode("utf-8", "replace").decode()


def _by_conversation(values: Any) -> dict[int, dict[str, Any]]:
    """One row's worth per conversation: the first entry wins, later ones add their metrics."""
    found: dict[int, dict[str, Any]] = {}
    for e in values if isinstance(values, list) else []:
        conversation_id = _id(e)
        if conversation_id is None:
            continue
        row = found.setdefault(conversation_id, {"quote": _text(e.get("quote")), "span": _text(e.get("span"))[:200],
                                                 "note": _text(e.get("note") or e.get("explanation")), "metrics": []})
        metrics = e.get("metrics")
        row["metrics"] += [m for m in dict.fromkeys(metrics if isinstance(metrics, list) else []) if m and m not in row["metrics"]]
    return found


@event.listens_for(Session, "after_flush")
def _write_rows(db: Session, _context: object) -> None:
    for issue in [i for i in (*db.new, *db.dirty) if isinstance(i, Issue)]:
        change = inspect(issue).attrs.evidence.history
        if not change.has_changes():
            continue
        _leave_out_deleted(db, issue)
        now = _by_conversation(issue.evidence)
        # against the list this session read, not against the rows: what another session added meanwhile stays
        before = _by_conversation(change.deleted[0]) if change.deleted else None
        if before is None and issue not in db.new:  # it was replaced without being read
            before = dict.fromkeys(db.scalars(select(IssueConversation.conversation_id).where(IssueConversation.issue_id == issue.id)), {})
        _detach_rows(db, issue.id, (before or {}).keys() - now.keys())
        _attach_rows(db, issue, {c: row for c, row in now.items() if row != (before or {}).get(c)})


def _leave_out_deleted(db: Session, issue: Issue) -> None:
    """A list read before a deletion still quotes the conversation. The issue's row is locked by the flush, as a deletion does first."""
    if gone := deleted_of(db, issue.project_id, _by_conversation(issue.evidence)):
        kept = [e for e in entries(issue) if _id(e) not in gone]
        db.execute(update(Issue).where(Issue.id == issue.id).values(evidence=kept, updated_at=Issue.updated_at).execution_options(synchronize_session=False))
        set_committed_value(issue, "evidence", kept)


def _detach_rows(db: Session, issue_id: int, conversation_ids: Iterable[int]) -> None:
    if ids := sorted(conversation_ids):
        db.execute(update(IssueConversation).where(IssueConversation.issue_id == issue_id, IssueConversation.conversation_id.in_(ids),
                                                   IssueConversation.detached_at.is_(None))
                   .values(detached_at=utcnow()).execution_options(synchronize_session=False))


def _attach_rows(db: Session, issue: Issue, rows: dict[int, dict[str, Any]]) -> None:
    if not rows:
        return
    # only this project's, and locked as the foreign key does: one that is being deleted is left out instead of failing the flush
    there = set(db.scalars(select(CallLog.id).where(CallLog.id.in_(list(rows)), CallLog.project_id == issue.project_id)
                           .order_by(CallLog.id).with_for_update(read=True, key_share=True)))
    at = utcnow()
    values = [{**row, "issue_id": issue.id, "conversation_id": c, "added_at": at + timedelta(microseconds=n)}
              for n, (c, row) in enumerate(rows.items()) if c in there]  # a microsecond apart: the order of the list
    if not values:
        return
    add = pg_insert(IssueConversation)
    table, new = IssueConversation, add.excluded
    # a new finding is new evidence; the same words with one more metric are not
    same = and_(table.detached_at.is_(None), table.quote == new.quote, table.span == new.span, table.note == new.note)
    db.execute(add.on_conflict_do_update(index_elements=["issue_id", "conversation_id"], set_={
        "quote": new.quote, "span": new.span, "note": new.note, "metrics": new.metrics, "detached_at": None,
        "added_at": case((same, table.added_at), else_=new.added_at)}), values)
