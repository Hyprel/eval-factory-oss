# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What time deletes (contract §8.5, §8.6; docs/backend/app/deletion.md): conversations older than their project keeps them,
rows of ClickHouse that nothing points to any more, and the bytes of what is hidden.

Each step commits as it goes, so one that is killed is simply run again. None works longer than its budget: the slow lane has
two places, and other jobs wait for them. Logs hold ids and counts only."""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from typing import NamedTuple, Optional

from sqlalchemy import ColumnElement, String, and_, cast, exists, func, literal, or_, select, text, tuple_, update
from sqlalchemy.orm import Session

from .. import analytics_store
from ..analytics_store import Held
from ..models import CallLog, DeletedConversation, Feedback, HumanLabel, Metric, Project, SmeNote, utcnow
from . import deletion
from .errors import AnalyticsUnavailable

log = logging.getLogger(__name__)

INCLUDES_LABELLED = "retention_includes_labelled"  # in Project.settings; off: a conversation with an active label is kept
BATCH = 500  # conversations in one transaction
PURGE_AT = 2500  # and in one DELETE of ClickHouse: few large ones cost it less than many small ones (analytics_store.delete_conversations)
BUDGET_S = 300.0  # of one run of each step; what is left is done by a run that queues again behind other work
GIVE_UP_FILES = timedelta(days=1)  # files that cannot be removed do not hold up the erase in ClickHouse for longer
SETTLED = timedelta(hours=1)  # ClickHouse rows younger than this may belong to a write that is not committed yet
FEW = 20  # conversations that may be missing in Postgres in an install however small


# which conversations


def too_old(project_id: int, days: int, *, includes_labelled: bool) -> list[ColumnElement[bool]]:
    """The conversations a limit of `days` deletes, for the run and for the preview alike."""
    where = [CallLog.project_id == project_id, CallLog.started_at < utcnow() - timedelta(days=days)]
    if not includes_labelled:
        where += [~kept for kept in SPARED]
    return where


LABELLED = (exists(select(HumanLabel.id).where(HumanLabel.conversation_id == CallLog.id, HumanLabel.archived_at.is_(None)).correlate(CallLog)),
            # a label that the previous release gave last is only here until the project's older results are copied (labels.take_over)
            exists(select(Feedback.id).where(Feedback.call_log_id == CallLog.id).correlate(CallLog)))
NOTED = exists(select(SmeNote.id).where(SmeNote.call_log_id == CallLog.id).correlate(CallLog))
# What a person did to a conversation that keeps it, unless the project's setting says otherwise. An expert's note is here because the
# check the loop made from it is archived with the conversation. One condition each, never joined by OR: Postgres would then look
# through all labels for every conversation.
SPARED = (*LABELLED, NOTED)


class Preview(NamedTuple):
    deletes: int
    spared_labelled: int  # as old, and kept because someone labelled them
    spared_noted: int  # as old, not labelled, and kept because of an expert's note
    archives_checks: int  # checks made from experts' notes that go with what is deleted


def preview(db: Session, project_id: int, days: Optional[int], *, includes_labelled: bool) -> Preview:
    """What a run would delete if it started now."""
    if days is None:
        return Preview(0, 0, 0, 0)
    every = too_old(project_id, days, includes_labelled=True)
    goes = too_old(project_id, days, includes_labelled=includes_labelled)

    def count(*where: ColumnElement[bool]) -> int:
        return db.scalar(select(func.count()).select_from(CallLog).where(*where)) or 0

    old, deletes = count(*every), count(*goes)
    spared_labelled = 0 if includes_labelled else old - count(*every, *(~label for label in LABELLED))
    checks = db.scalar(select(func.count(Metric.id.distinct())).select_from(SmeNote).join(CallLog, CallLog.id == SmeNote.call_log_id)
                       .join(Metric, and_(Metric.project_id == project_id, Metric.archived_at.is_(None), Metric.slug == literal("expert_check_") + cast(SmeNote.id, String)))
                       .where(*goes)) or 0
    return Preview(deletes, spared_labelled, max(0, old - deletes - spared_labelled), checks)


def _limit(db: Session, project_id: int, *, lock: bool = False) -> Optional[list[ColumnElement[bool]]]:
    """What the project's limit deletes now, None when it has none. `lock`: a change of the setting waits until this transaction ends."""
    q = select(Project.retention_days, Project.settings).where(Project.id == project_id)
    kept = db.execute(q.with_for_update(read=True) if lock else q).first()
    if kept is None or kept.retention_days is None:
        return None
    return too_old(project_id, kept.retention_days, includes_labelled=bool((kept.settings or {}).get(INCLUDES_LABELLED)))


def delete_expired(db: Session, halt: Optional[threading.Event] = None) -> int:
    """Delete what is older than its project keeps it, 500 at a time, oldest first; how many. Commits each batch. One that
    another session works on is left for the next run, and so is the rest while ClickHouse is down (AnalyticsUnavailable)."""
    stop, total = time.monotonic() + BUDGET_S, 0
    for project_id in db.scalars(select(Project.id).where(Project.retention_days.is_not(None)).order_by(Project.id)).all():
        after: Optional[tuple[datetime, int]] = None
        gone: list[int] = []
        n, more = 0, True
        while more and time.monotonic() < stop and not (halt and halt.is_set()):
            if not gone:
                analytics_store.ping()  # down: nothing more goes until it can be hidden there too
            if (old := _limit(db, project_id)) is None:  # for every batch: an admin may switch it off while this runs
                break
            if after is not None:
                old.append(tuple_(CallLog.started_at, CallLog.id) > after)
            batch = db.execute(select(CallLog.id, CallLog.started_at).where(*old).order_by(CallLog.started_at, CallLog.id).limit(BATCH)).all()
            if not batch:
                break
            after = (batch[-1].started_at, batch[-1].id)
            removed = deletion.committed(db, project_id, [r.id for r in batch], reason="retention", wait=False,
                                         only=partial(_limit, db, project_id, lock=True))  # and once more when they are locked
            n += len(removed.refs)
            gone += [r.id for r in removed.refs]
            if len(gone) >= PURGE_AT:
                more, gone = _purge(db, project_id, gone, halt), []
        _purge(db, project_id, gone, halt)
        if n:
            log.info("retention: %s conversations of project %s deleted", n, project_id)
        total += n
    db.commit()
    return total


def _purge(db: Session, project_id: int, ids: Collection[int], halt: Optional[threading.Event]) -> bool:
    """Hide them in ClickHouse and take their files. A failure is logged: `purge_left` finds them again. False: ClickHouse
    is down."""
    if not ids or (halt and halt.is_set()):
        return True
    try:
        deletion.purge(db, project_id, ids, halt)
    except Exception as exc:  # noqa: BLE001 - their rows are gone; the rest is tried again
        db.rollback()
        log.warning("%s deleted conversations of project %s are not cleaned up yet (%s)", len(ids), project_id, type(exc).__name__)
        return not isinstance(exc, AnalyticsUnavailable)
    return True


def expired_left(db: Session) -> bool:
    """Whether a run that starts now would find something to delete."""
    for project_id in db.scalars(select(Project.id).where(Project.retention_days.is_not(None))).all():
        if (old := _limit(db, project_id)) is not None and db.scalar(select(CallLog.id).where(*old).limit(1)) is not None:
            return True
    return False


# what deletions left behind


def purge_left(db: Session, halt: Optional[threading.Event] = None) -> int:
    """Finish deletions whose job is gone: its tries are used up, its worker was killed, or the queue was emptied when a backup
    was restored. How many are done."""
    stop, done, after = time.monotonic() + BUDGET_S, 0, 0
    while time.monotonic() < stop and not (halt and halt.is_set()):
        marks = deletion.marks_where(db, DeletedConversation.files_removed_at.is_(None), DeletedConversation.id > after, limit=PURGE_AT)
        db.commit()
        if not marks:
            break
        after = marks[-1].id
        by_project: defaultdict[int, set[int]] = defaultdict(set)
        for m in marks:
            by_project[m.project_id].add(m.conversation_id)
        for project_id, ids in sorted(by_project.items()):
            _purge(db, project_id, ids, halt)
        done += db.scalar(select(func.count()).select_from(DeletedConversation).where(DeletedConversation.id.in_([m.id for m in marks]),
                                                                                     DeletedConversation.files_removed_at.is_not(None))) or 0
        db.commit()
    return done


def purge_deleted(db: Session, halt: Optional[threading.Event] = None) -> int:
    """Rewrite the months of deleted conversations without them, so that the bytes are gone too. One statement per table and month
    covers every deletion that waits; only those read before it began are marked. Commits after each month; how many marks. A month
    that fails does not hold up the others: what went wrong is raised at the end."""
    stop, total = time.monotonic() + BUDGET_S, 0
    failed: Optional[Exception] = None
    waiting = deletion.marks_where(db, DeletedConversation.purged_at.is_(None),
                                   or_(DeletedConversation.files_removed_at.is_not(None), DeletedConversation.deleted_at < utcnow() - GIVE_UP_FILES))
    db.commit()
    by_month: defaultdict[int, list[deletion.Mark]] = defaultdict(list)
    for m in waiting:
        by_month[analytics_store.partition_of(m.started_at)].append(m)
    for month, marks in sorted(by_month.items(), reverse=True):
        if time.monotonic() > stop or (halt and halt.is_set()):
            break
        try:
            deletion.again(db, marks, halt)
            if halt and halt.is_set():
                break  # not all of the month was hidden again: it stays to be done
            if not analytics_store.purge_partitions([month], halt):
                break  # the month's marks stay open, and the next try finishes it
            for some in deletion.chunks([m.id for m in marks], deletion.AT_ONCE):
                db.execute(update(DeletedConversation).where(DeletedConversation.id.in_(some)).values(purged_at=utcnow()).execution_options(synchronize_session=False))
            db.commit()
        except Exception as exc:  # noqa: BLE001 - raised below
            db.rollback()
            log.warning("the erase of %s failed for %s marks of deleted conversations (%s)", month, len(marks), type(exc).__name__)
            failed = failed or exc
            continue
        total += len(marks)
    if total:
        log.info("erased from ClickHouse: %s marks of deleted conversations", total)
    if failed is not None:
        raise failed
    return total


def erase_left(db: Session) -> bool:
    """Whether a deletion still waits for `purge_deleted`."""
    return db.scalar(select(DeletedConversation.id).where(DeletedConversation.purged_at.is_(None), DeletedConversation.files_removed_at.is_not(None)).limit(1)) is not None


def erase_hidden(db: Session, halt: Optional[threading.Event] = None) -> int:
    """The same for rows without a mark: what the sweep and a merge hid. Returns how many months."""
    db.commit()
    months = analytics_store.months_with_hidden_rows()
    stop, done = time.monotonic() + BUDGET_S, 0
    for month in months:
        if time.monotonic() > stop or (halt and halt.is_set()):
            break
        if not analytics_store.purge_partitions([month], halt):
            break
        done += 1
    return done


# what nothing points to


def sweep_superseded(db: Session, halt: Optional[threading.Event] = None) -> int:
    """Hide versions of conversations that readers no longer see, and rows of conversations that do not exist (a merge, a deleted
    project, a write whose commit failed). `erase_hidden` takes the bytes. Returns how many conversations it touched.

    Brakes, for a Postgres that does not fit this ClickHouse (a restored backup, a wrong address): a conversation whose visible
    version is not there keeps every version. And nothing at all is removed when Postgres is empty, lacks more than half of the
    conversations, or never gave out the number of one. A conversation whose deletion is on record is not missing."""
    seen, missing, orphans, superseded = set[int](), set[int](), _Found(), _Found()
    for table in analytics_store.TABLES:
        for project_id, held in analytics_store.held_rows(table, int(SETTLED.total_seconds())):
            pointers = _pointers(db, project_id, held)
            gone = {i: h for i, h in held.items() if i not in pointers}
            orphans.add(table, project_id, gone)
            seen |= held.keys()
            missing |= gone.keys() - _on_record(db, project_id, gone)
            if table != "eval_scores":  # results stay with the metric version they were made for
                superseded.add(table, project_id, _superseded(project_id, held, pointers))
            if halt and halt.is_set():
                return 0  # the brakes need everything that is there: nothing is removed on a part of it
    last = db.scalar(text("SELECT pg_sequence_last_value(pg_get_serial_sequence('call_logs', 'id'))")) or 0
    never_given = max(seen, default=0) > last
    if never_given or len(missing) > max(FEW, len(seen) // 2) or (missing and db.scalar(select(CallLog.id).limit(1)) is None):
        log.error("sweep: %s of %s conversations in ClickHouse do not exist in Postgres%s. Nothing is removed: check that both databases belong together",
                  len(missing), len(seen), ", which was set back: it never gave out the highest number" if never_given else "")
        return 0
    db.commit()
    for found, versions in ((orphans, False), (superseded, True)):
        for (table, project_id), what in found.rows.items():
            analytics_store.delete_held(table, project_id, what, versions=versions, halt=halt)
    if halt and halt.is_set():
        return 0
    touched = len({i for found in (orphans, superseded) for what in found.rows.values() for i in what})
    if touched:
        log.info("sweep: rows of %s conversations removed", touched)
    return touched


@dataclass
class _Found:
    rows: dict[tuple[str, int], dict[int, Held]] = field(default_factory=dict)

    def add(self, table: str, project_id: int, what: Mapping[int, Held]) -> None:
        if what:
            self.rows.setdefault((table, project_id), {}).update(what)


def _on_record(db: Session, project_id: int, ids: Iterable[int]) -> set[int]:
    return {i for some in deletion.chunks(sorted(ids), deletion.AT_ONCE) for i in db.scalars(select(DeletedConversation.conversation_id).where(
        DeletedConversation.project_id == project_id, DeletedConversation.conversation_id.in_(some)))}


def _superseded(project_id: int, held: Mapping[int, Held], pointers: Mapping[int, int]) -> dict[int, Held]:
    """The versions nobody reads, but only where the one that is read is there. Version 0 holds the spans."""
    old = {i: Held(h.versions - {0, pointers[i]}, h.days) for i, h in held.items() if i in pointers and h.versions - {0, pointers[i]}}
    seen = analytics_store.with_version(project_id, sorted((i, pointers[i]) for i in old if pointers[i]))
    if lost := [i for i in old if pointers[i] and i not in seen]:
        log.error("sweep: the visible version of %s conversations of project %s is not in ClickHouse; their other versions are kept", len(lost), project_id)
    return {i: h for i, h in old.items() if not pointers[i] or i in seen}


def _pointers(db: Session, project_id: int, ids: Iterable[int]) -> dict[int, int]:
    """The visible version of each conversation that exists. Read after ClickHouse, so one stored meanwhile is there."""
    out: dict[int, int] = {}
    for some in deletion.chunks(sorted(ids), 10_000):
        out |= {i: v for i, v in db.execute(select(CallLog.id, CallLog.content_version).where(CallLog.project_id == project_id, CallLog.id.in_(some)))}
        db.commit()
    return out
