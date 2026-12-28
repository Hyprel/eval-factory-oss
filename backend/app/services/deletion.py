# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The one place conversations are removed (contract §2, decision 5, and §8.5; docs/backend/app/deletion.md).

One Postgres transaction takes the rows and every copy of the words we know of, writes the marks that keep the conversation
from coming back, and queues `purge_conversation`. After the commit ClickHouse hides its rows. The job does the rest: the
files, ClickHouse once more, and the copies another session may have written back meanwhile. services/retention.py erases what
ClickHouse only hid. Every step can be repeated. Logs hold ids and counts only."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from datetime import datetime
from typing import Any, Literal, NamedTuple, Optional, cast

from sqlalchemy import JSON, ColumnElement, and_, bindparam, case, delete, func, or_, select, text, update
from sqlalchemy import String as SqlString
from sqlalchemy import cast as sql_cast
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from .. import analytics_store, raw_payloads, recording_store
from ..connectors import registry
from ..enums import DeletionReason, PayloadStatus, SimStatus
from ..insights_models import InsightItem, InsightMap
from ..models import (
    Agent,
    AgentVersion,
    CallLog,
    ContextSnapshot,
    ConversationSource,
    DeletedConversation,
    HumanLabel,
    Issue,
    IssueConversation,
    Memory,
    Metric,
    MetricVersion,
    Project,
    RawPayload,
    RootCause,
    Score,
    SimRun,
    SmeNote,
    Span,
    utcnow,
)
from . import context, conversations, evidence, jobs, labels, scores
from .errors import AnalyticsUnavailable

log = logging.getLogger(__name__)

Reason = Literal["user", "retention", "agent", "merged"]
ERASE_AFTER_S = 600  # so that one rewrite of a month covers every deletion of the last minutes
DEADLOCK, LOCK_TIMEOUT = "40P01", "55P03"  # Postgres's names for them
SKIP_AFTER = "2s"  # a run that does not wait gives up a lock it could not ask for politely after this long
SECOND_LOOK_WAITS = "10s"  # and the clean-up afterwards, which is tried again
AT_ONCE = 5000  # ids in one statement of Postgres
TRIES = 4  # of the transaction, when Postgres ends it to resolve a deadlock
CHECK_NAMED = "Expert check: "  # memory._check_name
SOURCE_DELETED = "The conversation this call was written from was deleted"


# Asked in the transaction of the deletion: what a conversation has to be like to go, or None for none at all.
Only = Callable[[], Optional[Sequence[ColumnElement[bool]]]]


class CheckAppeared(RuntimeError):
    """A check was made from an expert's note between the look for checks and the lock on the conversation."""


class Removed(NamedTuple):
    """What is left to do once the rows are gone."""

    refs: list[analytics_store.ConversationRef]
    originals: list[int]  # of raw_payloads: the saved originals, and the addresses of the recordings


def delete_conversation(db: Session, conversation_id: int, *, reason: Reason) -> None:
    """Remove the conversation with everything written about it, and commit. No query finds it when this returns. A
    ClickHouse that is down does not fail the deletion: `purge_conversation` hides its rows later."""
    project_id = db.scalar(select(CallLog.project_id).where(CallLog.id == conversation_id))
    if project_id is None:
        return
    gone = committed(db, project_id, [conversation_id], reason=reason)
    if gone.refs:
        log.info("Conversation %s deleted (%s)", conversation_id, reason)
        clear(gone)


def committed(db: Session, project_id: int, conversation_ids: Collection[int], *, reason: Reason, wait: bool = True, only: Optional[Only] = None) -> Removed:
    """`remove` in a transaction of its own, begun again when Postgres ends it to resolve a deadlock (a loop that saves its
    issues, a scoring): nothing of it was written then. With `wait=False` nothing is deleted when some other lock takes too long."""
    left = TRIES
    while True:
        left -= 1
        try:
            gone = remove(db, project_id, conversation_ids, reason=reason, wait=wait, only=only)
            db.commit()
            return gone
        except CheckAppeared:
            db.rollback()
            if not left:
                raise
        except OperationalError as exc:
            db.rollback()
            state = getattr(exc.orig, "sqlstate", "")
            if state == LOCK_TIMEOUT and not wait:
                log.info("%s conversations of project %s are left for the next run: something of theirs is in use", len(conversation_ids), project_id)
                return Removed([], [])
            if state != DEADLOCK or not left:
                raise


def clear(gone: Removed) -> None:
    """After the commit: hide the rows in ClickHouse and take away the files, as far as that works now."""
    if not gone.refs:
        return
    try:
        analytics_store.delete_conversations(gone.refs)
    except AnalyticsUnavailable:
        log.warning("ClickHouse is down: the rows of %s deleted conversations are still there", len(gone.refs))
    raw_payloads.purge(gone.originals)


def remove(db: Session, project_id: int, conversation_ids: Iterable[int], *, reason: Reason, wait: bool = True, only: Optional[Only] = None) -> Removed:
    """Take these conversations of one project out of Postgres in the caller's transaction; `clear` what this returns after
    the commit. `wait=False` leaves out those another session works on, or whose issue or check it does. `only` is asked first, may
    lock what its answer rests on, and is applied once the rows are locked: what changed since they were chosen counts.

    A merge empties a trace's own conversation, and what was said lives on in another one: no mark, no job, and its saved
    originals, labels, test calls and what was made from its notes stay."""
    wanted = sorted({int(i) for i in conversation_ids})
    db.flush()  # what the caller changed; sessions here do not autoflush
    if not wait:
        db.execute(text(f"SET LOCAL lock_timeout = '{SKIP_AFTER}'"))
    conditions = only() if only is not None else ()
    if conditions is None:
        return Removed([], [])
    if reason != "merged":  # trace intake holds the locks it needs, in an order of its own
        _in_line(db, project_id, wanted, wait=wait)
    checks = [] if reason == "merged" else _checks(db, project_id, wanted)
    used = _lock_used(db, project_id, wanted, checks, wait=wait)
    wanted = [i for i in wanted if i not in used]
    # locked last: whoever writes a result or evidence holds the metric or the issue first, and then asks for this row
    rows = db.execute(select(CallLog.id, CallLog.project_id, CallLog.source, CallLog.external_id, CallLog.started_at, CallLog.content_version,
                             CallLog.recording_path, CallLog.context_snapshot_id)
                      .where(CallLog.project_id == project_id, CallLog.id.in_(wanted)).order_by(CallLog.id).with_for_update(skip_locked=not wait)).all()
    if conditions:  # a statement of its own: the one that locks does not see a label given just before it got the row
        still = set(db.scalars(select(CallLog.id).where(CallLog.id.in_([r.id for r in rows]), *conditions)))
        rows = [r for r in rows if r.id in still]
    ids = [r.id for r in rows]
    if not ids:
        return Removed([], [])
    refs = [analytics_store.ConversationRef(r.project_id, r.id, r.started_at, r.content_version) for r in rows]
    originals: list[int] = []
    receipts: list[tuple[int, int]] = []
    if reason != "merged":
        sources, traces = _sources(db, rows), _traces(db, project_id, ids)
        originals = _forget_originals(db, project_id, rows, sources, traces)
        originals += raw_payloads.forget_recordings(db, project_id, {r.id: r.recording_path for r in rows if r.recording_path})
        receipts = _mark(db, project_id, rows, sources, traces, reason)

    if reason != "merged" and set(now := _checks(db, project_id, ids)) - set(checks):  # the loop committed one since. Nobody can write another now
        if reason != "agent":
            raise CheckAppeared  # it has to be locked before the conversations: begin again
        checks = now  # the caller's transaction holds more than this and cannot begin again here; the check goes as well
    _forget_copies(db, project_id, ids, [c for c in checks if c[2] in ids], merged=reason == "merged")
    db.execute(delete(Span).where(Span.project_id == project_id, or_(Span.source_call_id.in_(ids), Span.call_log_id.in_(ids))))
    if reason != "merged":
        for label_of in db.scalars(select(HumanLabel.conversation_id).where(HumanLabel.conversation_id.in_(ids)).distinct()).all():
            labels.blank_labels(db, cast(int, label_of))
    # results, evidence rows, Insights entries, notes and sources go with it (ON DELETE CASCADE)
    db.execute(delete(CallLog).where(CallLog.project_id == project_id, CallLog.id.in_(ids)).execution_options(synchronize_session=False))
    # what they ran on holds the prompt the platform sent with them: it goes unless another conversation points at it
    context.drop_unused(db, project_id, ContextSnapshot.id.in_([r.context_snapshot_id for r in rows if r.context_snapshot_id]))
    if reason in ("user", "agent"):  # a retention run does its own purge: thousands of jobs would stand before live scoring
        for conversation_id, deleted_id in receipts:
            jobs.enqueue(db, "purge_conversation", lock=f"conv:{conversation_id}", deleted_id=deleted_id)
        jobs.enqueue(db, "erase_deleted", schedule_in_s=ERASE_AFTER_S)  # last: another deletion waits here until this one commits
    return Removed(refs, originals)


def _in_line(db: Session, project_id: int, ids: list[int], *, wait: bool) -> None:
    """The lock intake takes (contract §4.6), so that a delivery comes either before the deletion or after its mark."""
    named = db.execute(select(CallLog.id, CallLog.external_id).where(CallLog.project_id == project_id, CallLog.id.in_(ids))).all()
    lock = func.pg_advisory_xact_lock if wait else func.pg_try_advisory_xact_lock
    for conversation_id, external_id in sorted(named, key=lambda r: r.external_id):
        got = db.scalar(select(lock(func.hashtextextended(f"{project_id}:{external_id}", 0))))
        if not wait and not got:
            ids.remove(conversation_id)


def _lock_used(db: Session, project_id: int, ids: list[int], checks: list[tuple[int, int, int]], *, wait: bool) -> set[int]:
    """Lock the checks made from these and the issues that cite them. Returns the conversations of those that another session holds,
    when that is not waited for."""
    metrics = {m for m, _, _ in checks}
    got = set(db.scalars(select(Metric.id).where(Metric.id.in_(metrics)).order_by(Metric.id).with_for_update(skip_locked=not wait)))
    used = {conversation for metric, _, conversation in checks if metric not in got}
    issues = set(_citing(db, project_id, ids))
    held = issues - set(db.scalars(select(Issue.id).where(Issue.id.in_(issues)).order_by(Issue.id).with_for_update(key_share=True, skip_locked=not wait)))
    if held and not wait:
        for cited, analysis in db.execute(select(Issue.evidence, Issue.root_cause).where(Issue.id.in_(held))):
            used |= {i for e in [*(cited or []), *((analysis or {}).get("results") or [])] if (i := evidence._id(e)) is not None}
    return used


def lock_cited(db: Session, project_id: int, ids: Collection[int]) -> None:
    """Lock the issues that cite these conversations. Before any of their rows is changed, the order `remove` takes: who
    holds an issue may ask for its conversations."""
    _lock_used(db, project_id, list(ids), [], wait=True)


def chunks[T](items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _hashed(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()  # as services/ingest.py looks for it


def _sources(db: Session, rows: Sequence[Any]) -> dict[int, set[str]]:
    out = {r.id: {r.source} for r in rows}
    for conversation_id, source in db.execute(select(ConversationSource.conversation_id, ConversationSource.source)
                                              .where(ConversationSource.conversation_id.in_(list(out)))):
        out[conversation_id].add(source)
    return out


class Traces(NamedTuple):
    of: dict[int, set[str]]
    shared: set[str]  # with a conversation that stays


def _traces(db: Session, project_id: int, ids: list[int]) -> Traces:
    of: defaultdict[int, set[str]] = defaultdict(set)
    for conversation_id, trace in db.execute(select(Span.call_log_id, Span.trace_id).where(Span.project_id == project_id, Span.call_log_id.in_(ids)).distinct()):
        of[cast(int, conversation_id)].add(trace)
    every = sorted({t for found in of.values() for t in found})
    shared = db.scalars(select(Span.trace_id).where(Span.project_id == project_id, Span.trace_id.in_(every), Span.call_log_id.is_not(None),
                                                    Span.call_log_id.not_in(ids)).distinct())
    return Traces(of, set(shared) if every else set())


def _forget_originals(db: Session, project_id: int, rows: Sequence[Any], sources: dict[int, set[str]], traces: Traces) -> list[int]:
    """Each platform's originals under the conversation's id, and those of its traces, whoever sent the conversation itself.
    One that holds several conversations goes for all of them."""
    refs: defaultdict[str, set[str]] = defaultdict(set)
    for r in rows:
        for source in sources[r.id]:
            refs[source].add(r.external_id)
        refs[registry.TRACE_SOURCE] |= traces.of.get(r.id, set())
    return [i for source in sorted(refs) for i in raw_payloads.forget(db, project_id, source, sorted(refs[source]))]


def _mark(db: Session, project_id: int, rows: Sequence[Any], sources: dict[int, set[str]], traces: Traces, reason: Reason) -> list[tuple[int, int]]:
    """One mark per platform that sent the conversation and per trace of its own. Returns each conversation's first mark, which
    its job is named after. A trace that another conversation shares is not marked: that one still receives its spans."""
    made: list[tuple[int, DeletedConversation]] = []
    for r in rows:
        marks = {(source, _hashed(r.external_id)) for source in sources[r.id]}
        marks |= {(registry.TRACE_SOURCE, _hashed(trace)) for trace in traces.of.get(r.id, set()) - traces.shared}
        made += [(r.id, DeletedConversation(project_id=project_id, source=source, external_id_sha256=hashed, conversation_id=r.id,
                                            started_at=r.started_at, reason=DeletionReason(reason))) for source, hashed in sorted(marks)]
    db.add_all(m for _, m in made)
    db.flush()
    first: dict[int, int] = {}
    for conversation_id, mark in made:
        first[conversation_id] = min(mark.id, first.get(conversation_id, mark.id))
    return list(first.items())


# two conversations become one


def hand_over(db: Session, gone: CallLog, kept: CallLog) -> list[int]:
    """A re-parse found one trace in two conversations (routers/otel.py): what people and metrics gave `gone` goes to `kept`,
    before `gone` is removed. Where only one row may exist, the later one stays. ClickHouse is written before the commit.
    Returns the recording that could not move over (`_hand_over_recording`): `raw_payloads.purge` it after the commit."""
    from .. import memory

    _lock_used(db, gone.project_id, [gone.id], [], wait=True)  # the issues before the conversations, as `remove` does
    # not key_share: who is adding a note or a result to one of them right now is waited for, and what they add moves too
    recordings = {i: (path, meta or {}) for i, path, meta in db.execute(
        select(CallLog.id, CallLog.recording_path, CallLog.call_metadata).where(CallLog.id.in_((gone.id, kept.id))).order_by(CallLog.id).with_for_update())}
    let_go = _hand_over_recording(db, kept, gone.id, recordings[gone.id], recordings[kept.id])
    _hand_over_results(gone, kept)
    _hand_over_citations(db, gone.project_id, gone.id, kept.id)
    labels.move(db, gone.id, kept.id)
    db.execute(update(SmeNote).where(SmeNote.call_log_id == gone.id).values(call_log_id=kept.id))
    rows = db.scalars(select(Score).where(Score.call_log_id.in_((gone.id, kept.id))).order_by(Score.created_at, Score.id)).all()
    latest = {s.metric_id: s for s in rows if s.metric_id}
    for row in rows:
        if row.metric_id and latest[row.metric_id] is not row:
            db.delete(row)
        else:
            row.call_log_id = kept.id
    db.flush()
    memory.sync_sme_score(db, kept)  # one expert's review for all the notes, and the verdict
    if kept.context_snapshot_id is None and gone.context_snapshot_id:  # else `remove` drops `gone`'s, if unused
        kept.context_snapshot_id = gone.context_snapshot_id
        context.pin(db, kept, first=False)  # with the prompt as `kept`'s spans say it now
    conversations.restamp(kept)  # merging can change its channel or agent, and its own results still carry the old ones
    return let_go


def _hand_over_recording(db: Session, kept: CallLog, gone_id: int, gone: tuple[str, dict[str, Any]], own: tuple[str, dict[str, Any]]) -> list[int]:
    """One conversation holds one recording. `kept` takes the other's when it has none, or only a platform's copy where the other
    is a person's upload. Whichever is left without a conversation is written down to be removed, as a replaced one is."""
    (path, meta), (own_path, own_meta) = gone, own
    if not path:
        return []
    if own_path and not (meta.get("recording_source") == "upload" and own_meta.get("recording_source") == "provider"):
        return raw_payloads.forget_recordings(db, kept.project_id, {gone_id: path})
    about = ("recording_source", "agent_channel", "agent_channel_source", "audio_delivery")  # what the row says about the file itself
    kept.recording_path = path
    kept.call_metadata = {**{k: v for k, v in (kept.call_metadata or {}).items() if k not in about}, **{k: meta[k] for k in about if k in meta}}
    return raw_payloads.forget_recordings(db, kept.project_id, {kept.id: own_path}) if own_path else []


def _hand_over_results(gone: CallLog, kept: CallLog) -> None:
    """Copy to `kept` the results of `gone` in ClickHouse that are later than its own of the same metric."""
    was, now = conversations.ref_of(gone), conversations.ref_of(kept)
    found = analytics_store.read_scores([was, now], scoped=True)
    own: dict[tuple[int, int], datetime] = {}  # by metric and scope: a draft's row and the conversation's are both kept
    for r in found[kept.id]:
        key = r.metric_id, r.run_scope_id
        own[key] = max(r.created_at, own.get(key, r.created_at))
    analytics_store.write_scores([r.model_copy(update={
        "conversation_id": kept.id, "conversation_started_at": now.started_at, "agent_id": kept.agent_id or 0, "agent_version": kept.agent_version or "",
        "environment": str(kept.environment), "channel": str(conversations.stored_channel(kept)),
        "content_version": now.content_version if r.content_version == was.content_version else 0})
        for r in found[gone.id] if (key := (r.metric_id, r.run_scope_id)) not in own or r.created_at > own[key]])


def _hand_over_citations(db: Session, project_id: int, gone: int, kept: int) -> None:
    """Issues that cite `gone` cite `kept`; an issue that cites both keeps one link."""
    for issue in db.scalars(select(Issue).where(Issue.id.in_(_citing(db, project_id, [gone]))).execution_options(populate_existing=True)):
        changes: dict[str, Any] = {"evidence": _cited_as(evidence.entries(issue), gone, kept), "updated_at": Issue.updated_at}
        if issue.root_cause and issue.root_cause.get("results"):
            found = {**issue.root_cause, "results": _cited_as(issue.root_cause["results"], gone, kept)}
            if citations := issue.root_cause.get("citations"):
                found["citations"] = [{**c, "ref": str(kept)} if c["source"] == "transcript" and c["ref"] == str(gone) else c for c in citations]
            changes["root_cause"] = found
        db.execute(update(Issue).where(Issue.id == issue.id).values(**changes).execution_options(synchronize_session=False))
        db.expire(issue)
    theirs = {link.issue_id: link for link in db.scalars(select(IssueConversation).where(IssueConversation.conversation_id == kept))}
    for link in db.scalars(select(IssueConversation).where(IssueConversation.conversation_id == gone).order_by(IssueConversation.issue_id)):
        if (other := theirs.get(link.issue_id)) is not None:
            if other.detached_at is None or link.detached_at is not None:
                continue  # this one goes with its conversation
            db.delete(other)
            db.flush()
        link.conversation_id = kept
    db.flush()


def _cited_as(entries: Sequence[Any], gone: int, kept: int) -> list[Any]:
    """The entries with `gone` named `kept`; where both are named, `kept`'s stays."""
    both = any(evidence._id(e) == kept for e in entries)
    return [{**e, "call_id": kept} if evidence._id(e) == gone else e for e in entries if not (both and evidence._id(e) == gone)]


# copies of what was said, outside the conversation


def _forget_copies(db: Session, project_id: int, ids: list[int], checks: list[tuple[int, int, int]], *, merged: bool) -> None:
    _forget_quotes(db, project_id, ids, merged=merged)
    if not merged:
        _forget_notes(db, project_id, ids, checks)
        # test calls written from it; one that has not been placed yet has nothing left to say
        mine = SimRun.project_id == project_id, SimRun.source_call_id.in_(ids)
        db.execute(update(SimRun).where(*mine, SimRun.status == SimStatus.QUEUED).values(status=SimStatus.FAILED, error=SOURCE_DELETED, finished_at=utcnow())
                   .execution_options(synchronize_session=False))
        db.execute(update(SimRun).where(*mine).values(scenario="", script=[], variables={}, log=[], source_call_id=None)
                   .execution_options(synchronize_session=False))
    db.execute(update(SimRun).where(SimRun.project_id == project_id, SimRun.call_log_id.in_(ids)).values(call_log_id=None, external_id="")
               .execution_options(synchronize_session=False))
    facets = db.scalars(select(InsightItem.facet_id).where(InsightItem.project_id == project_id, InsightItem.call_log_id.in_(ids)).distinct()).all()
    if facets:
        db.execute(delete(InsightItem).where(InsightItem.project_id == project_id, InsightItem.call_log_id.in_(ids)).execution_options(synchronize_session=False))
        _clean_topics(db, project_id, facets)


def _checks(db: Session, project_id: int, ids: Collection[int]) -> list[tuple[int, int, int]]:
    """(metric, note, conversation) of the checks the loop wrote from experts' notes on these (memory.expert_checks), also of
    those a person deleted: an archived metric keeps its text, under `<slug>~<id>`."""
    notes = {f"expert_check_{n}": (n, c) for n, c in db.execute(select(SmeNote.id, SmeNote.call_log_id).where(SmeNote.project_id == project_id,
                                                                                                             SmeNote.call_log_id.in_(list(ids))))}
    if not notes:
        return []
    slug = func.split_part(Metric.slug, "~", 1)
    return [(m, *notes[s]) for m, s in db.execute(select(Metric.id, slug).where(Metric.project_id == project_id, slug.in_(list(notes))).order_by(Metric.id))]


def _blank_name(note_id: int, conversation_id: int) -> str:
    return f"Expert check {note_id} (conversation {conversation_id} was deleted)"


TEXTS = ("description", "prompt", "criteria", "code", "trigger_prompt", "trigger_code", "enum_values")


def _forget_notes(db: Session, project_id: int, ids: Collection[int], checks: list[tuple[int, int, int]]) -> None:
    """What was made from experts' notes on these conversations: checks are archived and lose their words, a rule that no other
    note backs is switched off and loses its text."""
    for metric_id, note_id, conversation_id in checks:
        metric = db.get_one(Metric, metric_id, populate_existing=True)
        name, known = _blank_name(note_id, conversation_id), metric.name
        others = list(db.scalars(select(Score.call_log_id).where(Score.metric_id == metric_id, Score.call_log_id.not_in(list(ids))).distinct()))
        living = set(db.scalars(select(Metric.name).where(Metric.project_id == project_id, Metric.id != metric_id, Metric.archived_at.is_(None))))
        by_name = [and_(Issue.metric_id.is_(None), Issue.metric_name == known)] if known not in living else []
        db.execute(update(Issue).where(Issue.project_id == project_id, or_(Issue.cause == f"expert_note_{note_id}", Issue.metric_id == metric_id, *by_name))
                   .values(metric_name=name, title=case((Issue.cause == f"expert_note_{note_id}", name), else_=Issue.title), updated_at=Issue.updated_at)
                   .execution_options(synchronize_session=False))
        scores.archive_metric(db, metric)
        versions = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == metric_id)).all()
        _rename_in_json(db, project_id, {known, *(str(v.snapshot.get("name") or "") for v in versions)}, name, living)
        said: dict[str, str] = {}

        def blank(value: Any) -> Any:
            """The same words get the same stand-in, so the versions still differ where they did."""
            return said.setdefault(value, f"removed ({len(said) + 1})") if isinstance(value, str) and value else [] if isinstance(value, list) else value

        for key in TEXTS:
            setattr(metric, key, blank(getattr(metric, key)))
        metric.name = name
        for version in versions:
            version.snapshot = {**version.snapshot, **{k: blank(version.snapshot[k]) for k in TEXTS if k in version.snapshot}, "name": name}
            version.note = ""
        db.flush()
        db.execute(update(Score).where(Score.metric_id == metric_id).values(metric_name=name).execution_options(synchronize_session=False))
        scores.reconcile_calls(db, [c for c in others if c])  # it counts for none of the others any more
    notes = set(db.scalars(select(SmeNote.id).where(SmeNote.project_id == project_id, SmeNote.call_log_id.in_(list(ids)))))
    if not notes:
        return
    for rule in db.scalars(select(Memory).where(Memory.project_id == project_id)):
        if notes & set(rule.note_ids or []):
            rule.note_ids = [i for i in rule.note_ids if i not in notes]
            if not rule.note_ids:
                rule.enabled, rule.text = False, ""
    db.flush()


NAMES_IN = (Issue.evidence, Issue.root_cause, IssueConversation.metrics, AgentVersion.test, AgentVersion.hunks, AgentVersion.set_aside, Agent.loop_jobs)


def _rename_in_json(db: Session, project_id: int, names: Iterable[str], new: str, living: Collection[str]) -> None:
    """The loop writes down which checks a conversation failed by name, and a check is named after its note. A name that a person
    gave it is theirs: it stays, and so does one that another living metric (`living`: their names) has as well."""
    for name in sorted(n for n in names if n.startswith(CHECK_NAMED) and n not in living):
        old = json.dumps(name)  # as SQLAlchemy stored it, with its quotes: never a part of a longer name
        for column in NAMES_IN:
            _replace(db, project_id, column, old, json.dumps(new))
        if not any(n.startswith(name) for n in living):  # here the names stand in one sentence
            _replace(db, project_id, SimRun.log, old[1:-1], new)


def _replace(db: Session, project_id: int, column: Any, old: str, new: str) -> None:
    table: Any = column.class_
    held = sql_cast(column, SqlString)
    ours = (IssueConversation.issue_id.in_(select(Issue.id).where(Issue.project_id == project_id)) if table is IssueConversation
            else table.project_id == project_id)
    values: dict[Any, Any] = {column.key: sql_cast(func.replace(held, old, new), JSON)}
    if table is Issue:
        values["updated_at"] = Issue.updated_at
    db.execute(update(table).where(ours, func.strpos(held, old) > 0).values(values).execution_options(synchronize_session=False))


def _citing(db: Session, project_id: int, ids: Collection[int]) -> list[int]:
    """The issues that quote one of these, in their evidence or their analysis; older entries may hold the id as text. Asked for some
    at a time: Postgres refuses a pattern with ten thousand numbers."""
    found: set[int] = set()
    for some in chunks(sorted(ids), 1000):
        named = rf'"call_id":\s*"?({"|".join(str(int(i)) for i in some)})\M'
        found.update(db.scalars(select(Issue.id).where(Issue.project_id == project_id, or_(sql_cast(Issue.evidence, SqlString).regexp_match(named),
                                                                                           sql_cast(Issue.root_cause, SqlString).regexp_match(named)))))
    return sorted(found)


def _forget_quotes(db: Session, project_id: int, ids: Collection[int], *, merged: bool = False) -> int:
    """Take these out of what issues cite, and out of their analysis. An issue left with no conversation loses its title, which was
    written from them; not in a merge, where what was said lives on. `updated_at` stays: the loop reads it as a release's time."""
    gone = set(ids)
    citing = _citing(db, project_id, gone)
    for issue in db.scalars(select(Issue).where(Issue.id.in_(citing)).order_by(Issue.id).with_for_update(key_share=True).execution_options(populate_existing=True)):
        kept = [e for e in evidence.entries(issue) if evidence._id(e) not in gone]
        changes: dict[str, Any] = {"evidence": kept, "updated_at": Issue.updated_at}
        if issue.root_cause:
            changes["root_cause"] = _without(issue.root_cause, gone)
        others = select(IssueConversation.conversation_id).where(IssueConversation.issue_id == issue.id, IssueConversation.detached_at.is_(None),
                                                                 IssueConversation.conversation_id.not_in(list(gone)))
        if not merged and not kept and not changes.get("root_cause", {}).get("results") and db.scalar(others.limit(1)) is None:
            changes["title"] = ""
        db.execute(update(Issue).where(Issue.id == issue.id).values(**changes).execution_options(synchronize_session=False))
        db.expire(issue)
    return len(citing)


def _without(found: RootCause, ids: set[int]) -> RootCause:
    """The analysis without these conversations. Its summary is copied from one of them, so it goes when it says what they did.
    Its citations hold quotes and snippets and do not say which conversation led to them, so all of them go."""
    results = found.get("results") or []
    left = [r for r in results if evidence._id(r) not in ids]
    said = [t for r in results if evidence._id(r) in ids for t in (r.get("evidence"), r.get("reason"), r.get("next_step"), r.get("error")) if t]
    out = cast(RootCause, {**found, "results": left, **({"citations": []} if "citations" in found else {})})
    if not left or any(t in str(found.get(k) or "") for t in said for k in ("evidence", "reason", "next_step")):
        out = cast(RootCause, {**out, "reason": "", "evidence": "", "evidence_verified": False, "next_step": ""})
    return out


_LIVE_WORDS = text("SELECT w FROM unnest(CAST(:words AS text[])) w WHERE EXISTS "
                   "(SELECT 1 FROM insight_items i WHERE i.facet_id = :facet AND strpos(lower(i.text), lower(w)) > 0)").bindparams(bindparam("words"))


def _clean_topics(db: Session, project_id: int, facet_ids: Optional[Collection[int]] = None) -> int:
    """Leave on each map of topics only examples and keywords that a conversation still has. Groups, names and places stay;
    the next rebuild draws them again."""
    wanted = select(InsightMap.id, InsightMap.facet_id, InsightMap.groups).where(InsightMap.project_id == project_id)
    changed = 0
    for map_id, facet_id, groups in db.execute(wanted if facet_ids is None else wanted.where(InsightMap.facet_id.in_(list(facet_ids)))).all():
        parts = [p for g in groups or [] for p in (g, *(g.get("subs") or []))]
        examples = sorted({t for p in parts for t in p.get("samples") or []})
        words = sorted({w for p in parts for w in p.get("keywords") or []})
        short = func.left(InsightItem.text, 220)  # as insights._samples cuts them
        live = set(db.scalars(select(short).where(InsightItem.facet_id == facet_id, short.in_(examples)).distinct())) if examples else set()
        live_words = set(db.scalars(_LIVE_WORDS, {"words": words, "facet": facet_id})) if words else set()

        def kept(part: dict[str, Any]) -> dict[str, Any]:
            out = {**part, "keywords": [w for w in part.get("keywords") or [] if w in live_words]}
            if "samples" in part:
                out["samples"] = [t for t in part["samples"] or [] if t in live]
            if "subs" in part:
                out["subs"] = [kept(s) for s in part["subs"] or []]
            return out

        if (now := [kept(g) for g in groups or []]) != groups:
            db.execute(update(InsightMap).where(InsightMap.id == map_id).values(groups=now).execution_options(synchronize_session=False))
            changed += 1
    return changed


# afterwards, in a worker


class Mark(NamedTuple):
    id: int
    project_id: int
    conversation_id: int
    started_at: datetime
    source: str
    external_id_sha256: str


def marks_where(db: Session, *where: ColumnElement[bool], limit: Optional[int] = None) -> list[Mark]:
    q = select(*(getattr(DeletedConversation, name) for name in Mark._fields)).where(*where).order_by(DeletedConversation.id)
    return [Mark(*r) for r in db.execute(q if limit is None else q.limit(limit))]


def purge_conversation(db: Session, deleted_id: int, *, conversation_id: Optional[int] = None, halt: Optional[threading.Event] = None) -> None:
    """The `purge_conversation` job: one settles every mark of the conversation. `conversation_id`, from the job's lock, is for
    a conversation an admin has uploaded again since: that took the mark away, and the files of the deleted one still have to go."""
    mark = db.get(DeletedConversation, deleted_id)
    if mark is not None:
        if mark.files_removed_at is not None:
            return
        conversation_id = mark.conversation_id
        purge(db, mark.project_id, [conversation_id], halt)
        # asked again: when that upload came after the line that read the mark, `purge` found none and removed nothing
        if db.scalar(select(DeletedConversation.id).where(DeletedConversation.id == deleted_id)) is not None:
            return
    if conversation_id is not None and not _alive(db, [conversation_id]):
        addresses = select(RawPayload.id).where(RawPayload.source == raw_payloads.RECORDING, RawPayload.refs.contains([str(conversation_id)]))
        raw_payloads.purge(db.scalars(addresses).all(), halt)
        db.commit()
        if halt and halt.is_set():
            return
        if db.scalars(addresses).all():
            raise RuntimeError("A recording of a deleted conversation could not be removed")
        for project_id in db.scalars(select(Project.id)).all():
            if halt and halt.is_set():
                return
            _, failed = _remove_recordings(db, project_id, [conversation_id], halt)
            if failed is not None:
                raise failed


def purge(db: Session, project_id: int, conversation_ids: Collection[int], halt: Optional[threading.Event] = None) -> int:
    """What is left of deleted conversations of one project: their files, then ClickHouse and the copies in Postgres once more.
    Sets `files_removed_at` for those that are done, and commits. What fails is raised at the end, after everything else was
    tried; it can all be repeated. Returns how many are done: 0 once `halt` is set, which ends it between two files."""
    alive = _alive(db, conversation_ids)
    if alive:  # an id was given out again, as after a restored backup: the new conversation is nobody's to delete
        log.error("%s marks of deleted conversations name one that exists: nothing of it is removed", len(alive))
    marks = marks_where(db, DeletedConversation.project_id == project_id, DeletedConversation.files_removed_at.is_(None),
                        DeletedConversation.conversation_id.in_(set(conversation_ids) - alive))
    if not marks:
        return 0
    ids = sorted({m.conversation_id for m in marks})
    unhidden: Optional[Exception] = None
    try:
        analytics_store.delete_conversations(_refs(marks))
        _rename_checks(db, project_id, ids, halt)
    except AnalyticsUnavailable as exc:  # the files need not wait for it
        unhidden = exc
    stuck, failed = _remove_recordings(db, project_id, ids, halt)
    left = _remove_originals(db, project_id, marks, halt)
    if halt and halt.is_set():
        return 0  # nothing is marked: the next run does all of it again
    if left:
        log.warning("the saved originals or recordings of %s deleted conversations could not be removed", len(left))
        stuck |= left
        failed = failed or RuntimeError("Saved originals or recordings of deleted conversations could not be removed")
    _second_look(db, project_id, ids)
    done = [] if unhidden else [i for i in ids if i not in stuck]
    if done:
        db.execute(update(DeletedConversation).where(DeletedConversation.id.in_([m.id for m in marks if m.conversation_id not in stuck]))
                   .values(files_removed_at=utcnow()).execution_options(synchronize_session=False))
        jobs.enqueue(db, "erase_deleted", schedule_in_s=ERASE_AFTER_S)
    db.commit()
    if (problem := unhidden or failed) is not None:
        raise problem
    return len(done)


def hide_project(project_id: int) -> None:
    """After a whole project was deleted (the demo): its rows in ClickHouse. The nightly sweep finds what this could not do."""
    try:
        analytics_store.delete_project(project_id)
    except AnalyticsUnavailable:
        log.warning("ClickHouse is down: the rows of deleted project %s are still there", project_id)


def again(db: Session, marks: Sequence[Mark], halt: Optional[threading.Event] = None) -> None:
    """Before the erase: hide these once more, and take out what a session that had read it before the deletion wrote back. Any
    number of them: some at a time, each committed. Once `halt` is set the rest is left."""
    projects: set[int] = set()
    for some in chunks(marks, AT_ONCE):
        if halt and halt.is_set():
            return
        alive = _alive(db, {m.conversation_id for m in some})
        gone = [m for m in some if m.conversation_id not in alive]
        analytics_store.delete_conversations(_refs(gone), if_there=True)
        by_project: defaultdict[int, set[int]] = defaultdict(set)
        for m in gone:
            by_project[m.project_id].add(m.conversation_id)
        for project_id, ids in sorted(by_project.items()):
            if halt and halt.is_set():
                return
            _second_look(db, project_id, ids)
            db.commit()
        projects |= by_project.keys()
    for project_id in sorted(projects):
        if halt and halt.is_set():
            return
        _clean_topics(db, project_id)
        db.commit()


def _second_look(db: Session, project_id: int, ids: Collection[int]) -> None:
    db.execute(text(f"SET LOCAL lock_timeout = '{SECOND_LOOK_WAITS}'"))
    _forget_quotes(db, project_id, ids)


def _refs(marks: Sequence[Mark]) -> list[analytics_store.ConversationRef]:
    return [analytics_store.ConversationRef(*r) for r in sorted({(m.project_id, m.conversation_id, m.started_at, 0) for m in marks})]


def _alive(db: Session, conversation_ids: Collection[int]) -> set[int]:
    return {i for some in chunks(sorted(conversation_ids), AT_ONCE) for i in db.scalars(select(CallLog.id).where(CallLog.id.in_(some)))}


def _remove_recordings(db: Session, project_id: int, ids: Collection[int], halt: Optional[threading.Event]) -> tuple[set[int], Optional[Exception]]:
    """The conversations some recording of which is still there, and why."""
    db.commit()  # no transaction stays open while a bucket is slow
    try:
        found = recording_store.written_for(project_id, ids)
    except Exception as exc:  # noqa: BLE001 - the caller goes on with the rest and raises it at the end
        log.warning("could not look for the recordings of %s deleted conversations (%s)", len(ids), type(exc).__name__)
        return set(ids), exc
    every = [u for uris in found.values() for u in uris]
    in_use = {p for some in chunks(every, AT_ONCE) for p in db.scalars(select(CallLog.recording_path).where(CallLog.recording_path.in_(some)))}
    db.commit()
    stuck: set[int] = set()
    failed: Optional[Exception] = None
    for conversation_id, uris in found.items():
        for uri in uris:
            if halt and halt.is_set():
                return set(ids), failed
            try:
                if uri not in in_use and (store := recording_store.store_for(uri)) is not None:
                    store.delete(uri)
            except Exception as exc:  # noqa: BLE001 - as above
                log.warning("could not remove a recording of deleted conversation %s (%s)", conversation_id, type(exc).__name__)
                stuck.add(conversation_id)
                failed = exc
    return stuck, failed


def _remove_originals(db: Session, project_id: int, marks: Sequence[Mark], halt: Optional[threading.Event]) -> set[int]:
    """Remove the originals `remove` marked as deleted, and the recordings it wrote down; the conversations some of whose are still there."""
    of_mark, numbers = {(m.source, m.external_id_sha256): m.conversation_id for m in marks}, {m.conversation_id for m in marks}

    def mine() -> dict[int, set[int]]:
        rows = db.execute(select(RawPayload.id, RawPayload.source, RawPayload.refs).where(RawPayload.project_id == project_id, RawPayload.status == PayloadStatus.DELETED)).all()
        db.commit()
        found = {i: {int(ref) for ref in refs} & numbers if source == raw_payloads.RECORDING else
                 {of_mark[key] for ref in refs or () if (key := (source, _hashed(ref))) in of_mark} for i, source, refs in rows}
        return {i: of for i, of in found.items() if of}

    if found := mine():
        raw_payloads.purge(found, halt)
        found = mine()
    return set().union(*found.values())


def _rename_checks(db: Session, project_id: int, ids: Collection[int], halt: Optional[threading.Event]) -> None:
    """The name of a check holds the note's words, and ClickHouse has it on every result: give those the new name too."""
    ends = tuple(_blank_name(0, i).removeprefix("Expert check 0 ") for i in ids)
    for metric_id, name in db.execute(select(Metric.id, Metric.name).where(Metric.project_id == project_id, Metric.archived_at.is_not(None),
                                                                           Metric.slug.like("expert\\_check\\_%"))).all():
        if halt and halt.is_set():
            return
        if name.endswith(ends):
            analytics_store.rename_metric(project_id, metric_id, name)
