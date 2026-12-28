# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What people say about results (`human_labels`), and whether the current results agree with them.

Each person has one active label per metric version and conversation. A new one archives the one it replaces, a removed one
is archived too, and nobody's label changes another's. A label keeps the masked text its reviewer saw (`pinned_text`).

Until step 5d the newest active label of each result is also written to `feedback`, under the same id: the conversation page,
the metric preview and the previous release still read that table."""
from __future__ import annotations

import hashlib
from collections.abc import Collection, Sequence
from typing import Any, Optional

from pydantic import JsonValue
from sqlalchemy import and_, delete, null, or_, select, update
from sqlalchemy.orm import Session, aliased, defer

from .. import analytics_store, intake_mask
from ..enums import ArchivedReason, EvalType, ScoreStatus
from ..eval.context import format_transcript
from ..models import (
    CallLog,
    Feedback,
    FeedbackHistoryEntry,
    FeedbackRow,
    HumanLabel,
    Metric,
    Score,
    utcnow,
)
from ..principal import Principal
from . import conversations, scores
from .scores import ScoreView

ACTIVE = HumanLabel.archived_at.is_(None)
HISTORY_KEEP = 20  # replaced labels shown per label


# Agreement is measured against the metric's CURRENT result on each labelled call, so it moves after an edit and a
# re-score. A label's `agrees` flag only says what the reviewer thought of the result shown when they labelled.


def _correct_value(f: HumanLabel) -> Any:
    """What the reviewer says the result should be: the value they gave, or the judged value they marked right."""
    if f.expected_value is not None:
        return f.expected_value
    return f.judged_value if f.agrees else None


def _matches_now(f: HumanLabel, score: Optional[ScoreView]) -> Optional[bool]:
    """Whether the current result agrees with the label; None when it can't be told (no usable result, or a value
    marked wrong without the correct one and the result has since changed)."""
    if score is None or score["status"] != ScoreStatus.OK:
        return None
    correct = _correct_value(f)
    if correct is not None:
        return _same_value(score["value"], correct)
    if not f.agrees and f.judged_value is not None and _same_value(score["value"], f.judged_value):
        return False  # still the very value the reviewer rejected
    return None


def _same_value(a: Any, b: Any) -> bool:
    """Equality that keeps types apart: a bool only equals a bool (True is not 1 after a binary metric becomes a score),
    numbers compare numerically (4 == 4.0), anything else with ==."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    return a == b


def _agreement(matches: list[Optional[bool]]) -> tuple[Optional[float], int]:
    known = [x for x in matches if x is not None]
    return (round(sum(1 for x in known if x) / len(known), 3) if known else None), len(known)


def _current_scores(db: Session, call_ids: Collection[int | None]) -> dict[tuple[int, int], ScoreView]:
    """Each metric's result as the conversation's page shows it (from ClickHouse), keyed by (metric_id, call_log_id)."""
    found = scores.scores_of(db, [i for i in call_ids if i is not None])
    return {(view["metric_id"], call_id): view for call_id, views in found.items() for view in views if view["metric_id"] is not None}


def _active(db: Session, metric_ids: Collection[int]) -> list[HumanLabel]:
    """The active labels of these metrics, newest first, without the text they pin."""
    if not metric_ids:
        return []
    q = select(HumanLabel).options(defer(HumanLabel.pinned_text)).where(HumanLabel.metric_id.in_(metric_ids), HumanLabel.conversation_id.is_not(None), ACTIVE)
    return list(db.scalars(q.order_by(HumanLabel.created_at.desc(), HumanLabel.id.desc())))


def _label_matches(db: Session, metric_ids: list[int]) -> dict[int, list[Optional[bool]]]:
    """_matches_now for every active label of these metrics, reading the labelled conversations once."""
    labels = _active(db, metric_ids)
    current = _current_scores(db, {f.conversation_id for f in labels})
    out: dict[int, list[Optional[bool]]] = {}
    for f in labels:
        out.setdefault(f.metric_id, []).append(_matches_now(f, current.get((f.metric_id, f.conversation_id or 0))))
    return out


# giving and removing a label


class NotYours(Exception):
    """The label is another person's."""


def reviewer_of(p: Principal) -> tuple[str, Optional[str]]:
    """Who is labelling: a member's name (their email when they have none), or the API key's name."""
    if p.user:
        email = p.user.get("email") or None
        return ((p.user.get("name") or "").strip() or email or str(p.user.get("id") or "")), email
    if p.api_key is not None:
        return f"API key: {p.api_key.name}", None
    return "", None


UNKNOWN = "unknown"  # labels from before reviewers were recorded


def reviewer_key(reviewer: str, email: Optional[str]) -> str:
    """One person, whatever name they show."""
    return ((email or "").strip().lower() or reviewer.strip() or UNKNOWN)[:320]


def texts_shown(db: Session, calls: Sequence[CallLog]) -> dict[int, str]:
    """What a label pins: each conversation's text as its reviewer reads it, masked. Not the old transcript column where
    there is a copy in ClickHouse: the copy was masked when it was made, the column was not."""
    copied = [c for c in calls if c.content_version]
    steps = analytics_store.read_steps([conversations.ref_of(c) for c in copied]) if copied else {}
    turns: dict[int, list[Any]] = {c.id: list(conversations.transcript_of_steps(steps[c.id])) for c in copied}
    turns |= {c.id: intake_mask.mask_turns(c.project_id, conversations.mirrored(c)) for c in calls if not c.content_version}
    # JSON can carry a NUL or half a surrogate pair, a text column cannot
    return {i: format_transcript(t).replace("\x00", "").encode("utf-8", "replace").decode() for i, t in turns.items()}


def _pin(text: str) -> dict[str, str]:
    return {"pinned_text": text, "pinned_sha256": hashlib.sha256(text.encode()).hexdigest()}


def give(db: Session, p: Principal, score: Score, *, agrees: bool, expected_value: Any, comment: str) -> Optional[HumanLabel]:
    """The caller's label on this result, in place of their own earlier one. None when the conversation is gone."""
    call = db.get(CallLog, score.call_log_id)
    if call is None:
        return None
    # read and masked before the lock: this may ask ClickHouse, and the lock holds up others
    text = texts_shown(db, [call])[call.id]
    shown = next(v for v in scores.scores_of(db, [call.id])[call.id] if v["metric_id"] == score.metric_id)  # what the page says of it
    comment, expected = intake_mask.mask_text(call.project_id, comment), intake_mask.mask_value(call.project_id, expected_value)
    if not agrees and expected_value is None and score.eval_type == EvalType.BINARY and isinstance(shown["value"], bool):
        expected = not shown["value"]  # a thumbs-down on a yes/no verdict implies the opposite
    if not _lock(db, call.id):
        return None
    reviewer, email = reviewer_of(p)
    now = utcnow()
    label = HumanLabel(project_id=call.project_id, conversation_id=call.id, metric_id=score.metric_id, metric_version=shown["scoring_version"],
                       reviewer_key=reviewer_key(reviewer, email), reviewer=reviewer[:320], reviewer_email=email, agrees=agrees,
                       judged_state=shown["state"], judged_value=shown["value"], expected_value=expected, comment=comment,
                       created_at=now, **_pin(text))
    # `now` on both sides links the two: see _histories
    db.execute(update(HumanLabel).where(HumanLabel.conversation_id == call.id, HumanLabel.metric_id == label.metric_id, ACTIVE,
                                        HumanLabel.metric_version == label.metric_version, HumanLabel.reviewer_key == label.reviewer_key)
               .values(archived_at=now, archived_reason=ArchivedReason.REPLACED).execution_options(synchronize_session=False))
    db.add(label)
    db.flush()
    _mirror(db, label.metric_id, call.id)
    return label


def remove(db: Session, p: Principal, label_id: int) -> bool:
    """Archive the caller's label. False when the project has no such active label; NotYours when someone else gave it."""
    label = db.scalar(select(HumanLabel).options(defer(HumanLabel.pinned_text)).where(HumanLabel.id == label_id, HumanLabel.project_id == p.project_id, ACTIVE))
    if label is None:
        return False
    if label.reviewer_key not in (reviewer_key(*reviewer_of(p)), UNKNOWN):  # nobody could remove an unknown person's otherwise
        raise NotYours
    if label.conversation_id is not None:
        _lock(db, label.conversation_id)
    gone = db.execute(update(HumanLabel).where(HumanLabel.id == label_id, ACTIVE).values(archived_at=utcnow(), archived_reason=ArchivedReason.REMOVED)
                      .returning(HumanLabel.id).execution_options(synchronize_session=False)).first()
    if gone and label.conversation_id is not None:
        _mirror(db, label.metric_id, label.conversation_id)
    return gone is not None


def move(db: Session, gone: int, kept: int) -> None:
    """Every label of conversation `gone` becomes `kept`'s. Of two active ones of a person on a result, the one given later
    stays active and the other is its history."""
    q = select(HumanLabel).options(defer(HumanLabel.pinned_text)).where(HumanLabel.conversation_id.in_((gone, kept)))
    rows = db.scalars(q.order_by(HumanLabel.created_at, HumanLabel.id)).all()
    newest = {(f.metric_id, f.metric_version, f.reviewer_key): f for f in rows if f.archived_at is None}
    for f in rows:
        if f.archived_at is None and (later := newest[f.metric_id, f.metric_version, f.reviewer_key]) is not f:
            f.archived_at, f.archived_reason = later.created_at, ArchivedReason.REPLACED
    db.flush()  # one active label per person and result: the older is archived before the two are together
    for f in rows:
        f.conversation_id = kept
    db.execute(delete(Feedback).where(Feedback.call_log_id == gone))
    db.flush()
    for metric_id in sorted({f.metric_id for f in rows}):
        _mirror(db, metric_id, kept)


def blank_labels(db: Session, conversation_id: int) -> int:
    """For deleting a conversation, in its transaction and before its row goes (contract §8.5): its labels are archived and
    lose the text, the values and the comment, also those archived before. The verdict and the reviewer stay. Returns how
    many labels there were."""
    mine = HumanLabel.conversation_id == conversation_id
    db.execute(update(HumanLabel).where(mine, ACTIVE).values(archived_at=utcnow(), archived_reason=ArchivedReason.CONVERSATION_DELETED)
               .execution_options(synchronize_session=False))
    blanked = db.execute(update(HumanLabel).where(mine).values(pinned_text=None, pinned_sha256=None, judged_value=null(), expected_value=null(), comment="")
                         .returning(HumanLabel.id).execution_options(synchronize_session=False)).all()
    db.execute(delete(Feedback).where(Feedback.call_log_id == conversation_id))
    return len(blanked)


def pin_missing(db: Session, calls: Sequence[CallLog]) -> int:
    """Give the labels on these conversations the text they lack: those from before texts were kept (backfill_analytics)."""
    by_id = {c.id: c for c in calls}
    lacking = HumanLabel.conversation_id.in_(list(by_id)), HumanLabel.pinned_text.is_(None)
    wanted = [i for i in db.scalars(select(HumanLabel.conversation_id).where(*lacking).distinct()) if i]
    texts = texts_shown(db, [by_id[i] for i in wanted])
    n = 0
    for i in wanted:
        n += len(db.execute(update(HumanLabel).where(HumanLabel.conversation_id == i, HumanLabel.pinned_text.is_(None))
                            .values(**_pin(texts[i])).returning(HumanLabel.id).execution_options(synchronize_session=False)).all())
    return n


def take_over(db: Session, project_id: int) -> int:
    """Labels that a release from before `human_labels` gave after the migration had copied the others: they are only in
    `feedback`, under an id no label has. One it changed meanwhile keeps its id there, and is newer than its label."""
    label = aliased(HumanLabel)
    q = (select(Feedback, label.id).outerjoin(label, label.id == Feedback.id)
         .where(Feedback.project_id == project_id, or_(label.id.is_(None), and_(label.archived_at.is_(None), Feedback.updated_at > label.created_at))))
    taken = 0
    for f, known in db.execute(q.order_by(Feedback.id)).all():
        if not f.call_log_id or not _lock(db, f.call_log_id):
            continue
        made = db.scalar(select(Score.metric_version).where(Score.metric_id == f.metric_id, Score.call_log_id == f.call_log_id))
        key, at = reviewer_key(f.reviewer or "", f.reviewer_email), f.updated_at or f.created_at
        version = made or db.get_one(Metric, f.metric_id).version or 1
        db.execute(update(HumanLabel).where(or_(HumanLabel.id == known, and_(HumanLabel.conversation_id == f.call_log_id, HumanLabel.metric_id == f.metric_id,
                                                                             HumanLabel.metric_version == version, HumanLabel.reviewer_key == key)), ACTIVE)
                   .values(archived_at=at, archived_reason=ArchivedReason.REPLACED).execution_options(synchronize_session=False))
        db.add(HumanLabel(project_id=project_id, conversation_id=f.call_log_id, metric_id=f.metric_id, metric_version=version, reviewer_key=key,
                          reviewer=(f.reviewer or "")[:320], reviewer_email=f.reviewer_email, agrees=f.agrees, judged_value=f.judged_value,
                          expected_value=f.expected_value, comment=f.comment or "", created_at=at))
        db.flush()
        _mirror(db, f.metric_id, f.call_log_id)
        taken += 1
    return taken


def _lock(db: Session, conversation_id: int) -> bool:
    """One label at a time per conversation, and none while it is being deleted. False when it is gone."""
    return db.scalar(select(CallLog.id).where(CallLog.id == conversation_id).with_for_update(key_share=True)) is not None


def _mirror(db: Session, metric_id: int, conversation_id: int) -> None:
    """Make `feedback` hold the newest active label of this result, or none."""
    db.execute(delete(Feedback).where(Feedback.metric_id == metric_id, Feedback.call_log_id == conversation_id))
    label = db.scalar(select(HumanLabel).options(defer(HumanLabel.pinned_text)).where(HumanLabel.metric_id == metric_id, HumanLabel.conversation_id == conversation_id, ACTIVE)
                      .order_by(HumanLabel.created_at.desc(), HumanLabel.id.desc()).limit(1))
    if label is None:
        return
    db.execute(Feedback.__table__.insert().values(  # pyright: ignore[reportAttributeAccessIssue]
        id=label.id, project_id=label.project_id, metric_id=metric_id, call_log_id=conversation_id, agrees=label.agrees, judged_value=label.judged_value,
        expected_value=label.expected_value, comment=label.comment, reviewer=label.reviewer, reviewer_email=label.reviewer_email,
        history=_histories(db, [label])[label.id], created_at=label.created_at, updated_at=label.created_at))


# reading labels


def _replaced(o: HumanLabel) -> FeedbackHistoryEntry:
    return {"agrees": o.agrees, "judged_value": o.judged_value, "expected_value": o.expected_value, "comment": o.comment, "reviewer": o.reviewer,
            "reviewer_email": o.reviewer_email, "at": o.created_at.isoformat()}


def _histories(db: Session, labels: Collection[HumanLabel]) -> dict[int, list[FeedbackHistoryEntry]]:
    """The labels each of these replaced, oldest first. A replaced label was archived at the very time its successor was given."""
    replaced: dict[tuple[int, Optional[int]], list[HumanLabel]] = {}
    q = (select(HumanLabel).options(defer(HumanLabel.pinned_text))
         .where(HumanLabel.metric_id.in_({f.metric_id for f in labels}), HumanLabel.conversation_id.in_({f.conversation_id for f in labels}),
                HumanLabel.archived_reason == ArchivedReason.REPLACED))
    for old in db.scalars(q):
        replaced.setdefault((old.metric_id, old.conversation_id), []).append(old)
    out: dict[int, list[FeedbackHistoryEntry]] = {}
    for f in labels:
        before = replaced.get((f.metric_id, f.conversation_id), [])
        found: dict[int, HumanLabel] = {}
        times = {f.created_at}
        while more := [o for o in before if o.archived_at in times and o.id not in found]:
            found |= {o.id: o for o in more}
            times = {o.created_at for o in more}
        out[f.id] = [_replaced(o) for o in sorted(found.values(), key=lambda o: (o.created_at, o.id))[-HISTORY_KEEP:]]
    return out


class LabelRow(FeedbackRow):
    metric_version: int


def _row(f: HumanLabel, history: list[FeedbackHistoryEntry]) -> LabelRow:
    at = f.created_at.isoformat()
    return {"id": f.id, "project_id": f.project_id, "metric_id": f.metric_id, "call_log_id": f.conversation_id, "agrees": f.agrees,
            "judged_value": f.judged_value, "expected_value": f.expected_value, "comment": f.comment, "reviewer": f.reviewer,
            "reviewer_email": f.reviewer_email, "history": history, "created_at": (history[0]["at"] if history else None) or at, "updated_at": at,
            "metric_version": f.metric_version}


def label_out(db: Session, label: HumanLabel) -> LabelRow:
    return _row(label, _histories(db, [label])[label.id])


class FeedbackLabel(LabelRow):
    label: str
    current_value: Optional[JsonValue]
    correct_value: Optional[JsonValue]  # the value the reviewer says is right (their correction, or the judged value they marked right)
    matches_now: Optional[bool]
    explanation: str


def labelled(db: Session, metric_id: int) -> list[FeedbackLabel]:
    """Every active label of the metric, newest first, beside the current result."""
    analytics_store.ping()  # with no label yet, too: the page must not show "nothing to compare" while results cannot be read
    labels = _active(db, [metric_id])
    call_ids = {f.conversation_id for f in labels}
    current = _current_scores(db, call_ids)
    names = dict(db.execute(select(CallLog.id, CallLog.external_id).where(CallLog.id.in_(call_ids))).all())
    histories = _histories(db, labels)
    out: list[FeedbackLabel] = []
    for f in labels:
        score = current.get((metric_id, f.conversation_id or 0))
        out.append({
            **_row(f, histories[f.id]),
            "label": f"Call {names.get(f.conversation_id or 0) or f.conversation_id}",
            "current_value": score["value"] if score else None,
            "correct_value": _correct_value(f),
            "matches_now": _matches_now(f, score),
            "explanation": (score["explanation"] if score else "") or "",
        })
    return out
