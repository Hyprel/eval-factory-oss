# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Bring ClickHouse up to date with what was stored before it was read (contract §4.7), without a model call.

0. The migration and the start of the app fix which version of each metric the results up to now count as (`fix_versions`).
1. Old results that still wait to be judged by a metric's new pass rule are.
2. Conversations stored before ClickHouse (content_version 0) are copied with their results.
3. Every result is copied again, once per project, under that version, as the pages counted them until the switch. Versions
   decide from then on.
4. Labels the previous release gave at the last moment are taken over, and moved ones get the text of their conversation.

The app does 1 to 4 by itself, with a job per project (`step`); `python -m app.backfill_analytics` does the same by hand.
Until a project is through, its pages leave out the conversations not reached and say how many (services/copied.py).
Stopping and running again loses and repeats nothing, and scoring and intake can go on meanwhile."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from typing import Any, NamedTuple, Optional

from sqlalchemy import Text, case, cast, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from .. import analytics_store, intake_mask
from ..analytics_store import Quote, ScoreRecord
from ..evalcore.schema import Span
from ..config import settings
from ..db import engine, session_scope
from ..enums import EvalRunKind, EvalRunStatus
from ..models import CallLog, EvalRun, HumanLabel, Metric, Project, Score, utcnow
from ..models import Span as SpanRow
from . import conversations, copied, ingest, jobs, labels, scores
from .copied import RESULTS_COPY
from .errors import AnalyticsUnavailable, Busy

log = logging.getLogger(__name__)
LOCKED_AT_ONCE = 100  # conversations whose results are written in one transaction: scoring them waits that long
COPIED_AT_ONCE = 8
TEXT_AT_ONCE = 8_000_000  # bytes of stored text in one batch of first copies, which the app and one insert hold whole
STEPS_AT_ONCE = 20_000  # steps of one batch: its locks are held while each is written
_ROUNDS = 3
_TRIES = 3  # a conversation that raised this often is given up: it stays counted, and a run by hand tries it again
STEP_S = 60  # how long one job copies before the next one goes on
AGAIN_S = 3600  # when what could not be copied is tried again
_LOCK = 726202004  # with the project's id: the advisory lock of whoever copies its results


# which version old results count as


def fix_versions(db: Session, *, serving: bool, project_id: Optional[int] = None) -> None:
    """Decide which version of each metric the results up to now count as: the newest one, as the pages counted them until the
    switch. Quick, and done before anybody uses this release: by the migration, and again when the app starts, because the
    previous release may still have taken an edit in between. The results themselves are copied afterwards (`run`).

    An edit made in this release is never touched: it moves the live version itself (scores.metric_edited), or leaves a new
    pass rule waiting. A metric whose newest version is neither live nor waiting was edited by the previous release.
    `serving`: from now on projects are made by this release, so a new one has nothing to copy."""
    runs = {r.project_id: r for r in db.scalars(select(EvalRun).where(EvalRun.live_key == RESULTS_COPY))}
    since = min((datetime.fromisoformat(r.scope["served_from"]) for r in runs.values() if r.scope.get("served_from")), default=None)
    projects = select(Project.id, Project.created_at).order_by(Project.id)
    for pid, made in db.execute(projects if project_id is None else projects.where(Project.id == project_id)).all():
        run, ours = runs.get(pid), since is not None and made > since
        if run is None:
            versions = {} if ours else _settle(db, pid, everything=True)
            old = not ours and db.scalar(select(CallLog.id).where(CallLog.project_id == pid).limit(1)) is not None
            db.execute(pg_insert(EvalRun).values(
                project_id=pid, kind=EvalRunKind.MANUAL, status=EvalRunStatus.RUNNING if old else EvalRunStatus.DONE, live_key=RESULTS_COPY,
                engine_version=scores.ENGINE_VERSION, metric_versions={str(i): v for i, v in versions.items()},
                scope={"last_id": 0, **({"served_from": utcnow().isoformat()} if serving else {})}, finished_at=None if old else utcnow())
                .on_conflict_do_nothing(index_elements=["project_id", "live_key"]))
            continue
        if versions := _settle(db, pid, everything=False):
            log.info("project %s: %s metrics were edited by the previous release; its results are copied again", pid, len(versions))
            run.metric_versions = {**run.metric_versions, **{str(i): v for i, v in versions.items()}}
            run.scope = {k: v for k, v in run.scope.items() if k == "served_from"} | {"last_id": 0}
            run.status, run.finished_at = EvalRunStatus.RUNNING, None
        if serving and not run.scope.get("served_from"):
            run.scope = {**run.scope, "served_from": utcnow().isoformat()}
    db.flush()


def _settle(db: Session, project_id: int, *, everything: bool) -> dict[int, int]:
    """Make the newest version live; metric -> that version. `everything`: every metric, else those the previous release edited."""
    metrics = db.execute(select(Metric.id, Metric.scoring_version).where(Metric.project_id == project_id)).all()
    known = scores.histories(db, (m.id for m in metrics))
    ids = [m.id for m in metrics if everything or _edited_before(known[m.id], m.scoring_version)]
    if not ids:
        return {}
    db.execute(select(Metric.id).where(Metric.id.in_(ids)).order_by(Metric.id).with_for_update(key_share=True))
    known = scores.histories(db, ids)
    out = {i: max(h.live, h.home(h.newest)) for i, h in known.items()}
    for i, version in out.items():
        db.execute(update(Metric).where(Metric.id == i).values(scoring_version=version, updated_at=Metric.updated_at))
    return out


def _edited_before(h: scores.History, scoring_version: Optional[int]) -> bool:
    if scoring_version is None:
        return len(h.starts) > 1
    return h.home(h.newest) > h.live and h.pending() is None


# copying


def remaining(project_id: Optional[int] = None) -> int:
    """Conversations that are not in ClickHouse yet, or whose older results are not copied."""
    with session_scope() as db:
        q = select(func.count()).select_from(CallLog).where(CallLog.content_version == 0)
        n = db.scalar(q if project_id is None else q.where(CallLog.project_id == project_id)) or 0
        for pid in _unfinished(db):
            if project_id in (None, pid):
                n += db.scalar(select(func.count()).select_from(CallLog).where(
                    CallLog.project_id == pid, CallLog.content_version > 0, copied.of(db, pid).missing())) or 0
        for pid, ids in _given_up(db, project_id):  # copied, but their results are not
            n += db.scalar(select(func.count()).select_from(CallLog).where(
                CallLog.project_id == pid, CallLog.content_version > 0, CallLog.id.in_(ids))) or 0
        return int(n)


def _given_up(db: Session, project_id: Optional[int]) -> list[tuple[int, list[int]]]:
    """The conversations that a finished copy left out, by project."""
    q = select(EvalRun.project_id, EvalRun.scope).where(EvalRun.live_key == RESULTS_COPY, EvalRun.status == EvalRunStatus.DONE)
    if project_id is not None:
        q = q.where(EvalRun.project_id == project_id)
    return [(pid, scope["failed"]) for pid, scope in db.execute(q.order_by(EvalRun.project_id)) if scope.get("failed")]


def failures(project_id: Optional[int] = None) -> list[tuple[int, int, str]]:
    """(project, conversation, error) of those a copy could not do, for whoever runs it by hand."""
    q = select(EvalRun.project_id, EvalRun.scope).where(EvalRun.live_key == RESULTS_COPY)
    with session_scope() as db:
        runs = db.execute((q if project_id is None else q.where(EvalRun.project_id == project_id)).order_by(EvalRun.project_id)).all()
    return [(pid, i, scope.get("errors", {}).get(str(i), {}).get("error", "see the log"))
            for pid, scope in runs for i in scope.get("failed") or ()]


def _unfinished(db: Session) -> list[int]:
    return list(db.scalars(select(EvalRun.project_id).where(EvalRun.live_key == RESULTS_COPY, EvalRun.status == EvalRunStatus.RUNNING)
                           .order_by(EvalRun.project_id)))


def queue(db: Session) -> int:
    """Have a job go on with each project whose older results are not all copied. One that waits already is enough."""
    return sum(jobs.enqueue(db, "copy_results", project_id=pid) for pid in _unfinished(db))


def reconcile() -> int:
    """For the sweep: a copy that is not through and has no job, because its attempts are used up, gets one."""
    with session_scope() as db:
        busy = set(db.scalars(text("SELECT (args->>'project_id')::int FROM procrastinate_jobs WHERE task_name = 'copy_results' AND status IN ('todo', 'doing')")))
        return sum(jobs.enqueue(db, "copy_results", project_id=pid) for pid in _unfinished(db) if pid not in busy)


def step(project_id: int, halt: Optional[threading.Event] = None) -> None:
    """The `copy_results` job: copies for about a minute, and queues the next one. What could not be copied, such as a
    conversation that cannot be masked, stays counted as missing and is tried again every hour."""
    with _alone(project_id, wait=False) as mine:
        through = _some(project_id, 500, time.monotonic() + STEP_S, halt)[1] if mine else False
    with session_scope() as db:
        if project_id in _unfinished(db):
            jobs.enqueue(db, "copy_results", project_id=project_id, schedule_in_s=AGAIN_S if through else 0 if mine else STEP_S)


def run(project_id: Optional[int] = None, batch: int = 500) -> int:
    """How many conversations were copied for the first time. One that cannot be copied is logged and stays `remaining`."""
    total = 0
    with session_scope() as db:
        projects = [project_id] if project_id is not None else list(db.scalars(select(Project.id).order_by(Project.id)))
    for pid in projects:
        with _alone(pid, wait=True), session_scope() as db:  # by hand, for a project the app has not seen since it started
            seen = db.scalar(select(EvalRun.id).where(EvalRun.project_id == pid, EvalRun.live_key == RESULTS_COPY)) is not None
            if not seen:
                fix_versions(db, serving=True, project_id=pid)
                db.execute(update(EvalRun).where(EvalRun.project_id == pid, EvalRun.live_key == RESULTS_COPY).values(status=EvalRunStatus.RUNNING, finished_at=None))
            elif _given_up(db, pid):
                _take_up_again(db, pid)
        through = False
        while not through:
            with _alone(pid, wait=True):
                copied_now, through = _some(pid, batch, time.monotonic() + STEP_S)
            total += copied_now
    return total


def _take_up_again(db: Session, project_id: int) -> None:
    """Asked for by hand: those given up are tried once more. The sweep finds the ones without a copy; `failed` keeps the
    ones whose results are left."""
    run = db.scalars(select(EvalRun).where(EvalRun.project_id == project_id, EvalRun.live_key == RESULTS_COPY).with_for_update()).one()
    left = db.scalars(select(CallLog.id).where(CallLog.id.in_(run.scope["failed"]), CallLog.content_version > 0))
    errors = {i: e for i, e in run.scope.get("errors", {}).items() if int(i) not in run.scope["failed"]}  # tries count anew
    run.scope = {**run.scope, "first_id": 0, "failed": sorted(left), "errors": errors}
    run.status, run.finished_at = EvalRunStatus.RUNNING, None


@contextmanager
def _alone(project_id: int, *, wait: bool) -> Iterator[bool]:
    """One copy of a project at a time, whoever runs it. The lock ends with its transaction, so a killed one holds nothing."""
    with engine.connect() as conn:
        mine = bool(conn.scalar(text("SELECT pg_try_advisory_xact_lock(:k, :p)"), {"k": _LOCK, "p": project_id}))
        if not mine and wait:
            log.info("project %s is being copied by another process: waiting for it", project_id)
            conn.execute(text("SELECT pg_advisory_xact_lock(:k, :p)"), {"k": _LOCK, "p": project_id})
            mine = True
        yield mine
        conn.rollback()


def _some(project_id: int, batch: int, until: float, halt: Optional[threading.Event] = None) -> tuple[int, bool]:
    """Copy until that moment: how many conversations were copied for the first time, and whether the end was reached."""
    _judge_waiting(project_id, halt)  # before the copy, which takes each stored verdict as it is
    if halt and halt.is_set():
        return 0, False
    copy, again = _copy_of(project_id), 0
    if copy.running and copy.through:  # only what failed the last time is left
        again = _try_failed_again(project_id, copy, halt)
        copy = _copy_of(project_id)
    n, through = _copy_conversations(project_id, copy, batch, until, halt)
    if through and copy.running and not copy.through:
        with analytics_store.bulk():
            through = _copy_results(project_id, copy, batch, until, halt)
    if through:
        with session_scope() as db:
            labels.take_over(db, project_id)
        _pin_labels(project_id, halt)
        if halt and halt.is_set():
            return n + again, False
        _finish(project_id)
    return n + again, through


def _judge_waiting(project_id: int, halt: Optional[threading.Event]) -> None:
    with session_scope() as db:
        waiting = scores.waiting(db, db.scalars(select(Metric.id).where(Metric.project_id == project_id, Metric.archived_at.is_(None))))
    for todo in waiting.values():
        scores.restate_metric(todo.metric_id, todo.from_version, todo.to_version, halt)


def _pin_labels(project_id: int, halt: Optional[threading.Event]) -> None:
    lacking = select(HumanLabel.conversation_id).where(HumanLabel.project_id == project_id, HumanLabel.pinned_text.is_(None))
    last = 0
    while True:
        with session_scope() as db:
            calls = list(db.scalars(select(CallLog).where(CallLog.project_id == project_id, CallLog.id > last, CallLog.id.in_(lacking))
                                    .order_by(CallLog.id).limit(LOCKED_AT_ONCE)))
            db.expunge_all()
        if not calls:
            return
        for call in calls:
            if halt and halt.is_set():
                return
            try:
                with session_scope() as db:
                    labels.pin_missing(db, [call])
            except (AnalyticsUnavailable, OperationalError):  # passes: the job runs again, and finds the label still without
                raise
            except Exception as exc:  # noqa: BLE001 - one conversation does not end the run
                log.warning("the labels of conversation %s stay without its text (%s)", call.id, type(exc).__name__)
        last = calls[-1].id


class _Copy(NamedTuple):
    run_id: int
    counted_as: dict[int, int]  # metric id -> the version its results from before the switch count as
    running: bool
    through: bool  # every conversation was reached; those in `failed` could not be copied
    first_id: int  # up to here, conversations without a copy were tried
    last_id: int  # up to here, results are copied
    failed: frozenset[int]


def _copy_of(project_id: int) -> _Copy:
    with session_scope() as db:
        run = db.scalars(select(EvalRun).where(EvalRun.project_id == project_id, EvalRun.live_key == RESULTS_COPY)).one()
        scope = run.scope
        return _Copy(run.id, {int(i): v for i, v in run.metric_versions.items()}, run.status == EvalRunStatus.RUNNING, bool(scope.get("through")),
                     int(scope.get("first_id") or 0), int(scope.get("last_id") or 0), frozenset(scope.get("failed") or ()))


def _keep(copy: _Copy, failed: Iterable[int] = (), **where: Any) -> None:
    """Write down how far it is. Meanwhile the app may have started again and begun the copy anew: then that counts."""
    if not copy.running:
        return
    with session_scope() as db:
        run = db.scalars(select(EvalRun).where(EvalRun.id == copy.run_id).with_for_update()).one()
        if {int(i): v for i, v in run.metric_versions.items()} == copy.counted_as:
            run.scope = {**run.scope, **where, "failed": sorted({*(run.scope.get("failed") or ()), *failed})}


def _broke(run_id: int, call_id: int, exc: Exception) -> None:
    """An error nobody expected. Only its type is kept and logged: its message can quote the conversation."""
    log.warning("conversation %s was not copied (%s)", call_id, type(exc).__name__)
    with session_scope() as db:
        run = db.scalars(select(EvalRun).where(EvalRun.id == run_id).with_for_update()).one()
        errors = run.scope.get("errors", {})
        tries = errors.get(str(call_id), {}).get("tries", 0) + 1
        run.scope = {**run.scope, "errors": {**errors, str(call_id): {"error": type(exc).__name__, "tries": tries}}}


def _finish(project_id: int) -> None:
    """Done once nothing is missing. A conversation that failed keeps the copy open: pages and the doctor go on counting it as
    not copied. Once all that is left keeps raising, the copy ends without them: `remaining` still counts them."""
    with session_scope() as db:
        run = db.scalars(select(EvalRun).where(EvalRun.project_id == project_id, EvalRun.live_key == RESULTS_COPY).with_for_update()).one()
        if run.status != EvalRunStatus.RUNNING:
            return
        failed = sorted(db.scalars(select(CallLog.id).where(CallLog.project_id == project_id, CallLog.id.in_(run.scope.get("failed") or ()))))
        run.scope = {**run.scope, "through": True, "failed": failed}
        errors = run.scope.get("errors", {})
        if any(errors.get(str(i), {}).get("tries", 0) < _TRIES for i in failed):
            log.warning("project %s: %s conversations could not be copied, the first is %s; they are tried again", project_id, len(failed), failed[0])
            return
        if failed:
            log.warning("project %s: gave up on conversations %s after %s tries; `python -m app.backfill_analytics` tries them again",
                        project_id, failed, _TRIES)
        run.status, run.finished_at = EvalRunStatus.DONE, utcnow()


def _try_failed_again(project_id: int, copy: _Copy, halt: Optional[threading.Event]) -> int:
    """How many conversations were copied for the first time."""
    left, n = list[int](), 0
    for call_id in sorted(copy.failed):
        if halt and halt.is_set():
            left.append(call_id)
            continue
        with session_scope() as db:
            version = db.scalar(select(CallLog.content_version).where(CallLog.id == call_id))
        if version is None:  # deleted meanwhile
            continue
        if not (_try_conversation(call_id, copy) if version == 0 else not _results_one_by_one(project_id, [call_id], copy, halt)):
            left.append(call_id)
        elif version == 0:
            n += 1
    with session_scope() as db:
        run = db.scalars(select(EvalRun).where(EvalRun.id == copy.run_id).with_for_update()).one()
        run.scope = {**run.scope, "failed": left}
    return n


def _try_conversation(call_id: int, copy: _Copy) -> bool:
    try:
        with session_scope() as db:  # one transaction each: it never holds one conversation while it waits for another
            return _copy_conversation(db, call_id, copy)
    except (Busy, intake_mask.MaskingQuarantinedError) as exc:
        log.warning("conversation %s was not copied (%s)", call_id, type(exc).__name__)
        return False
    except AnalyticsUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever it is, one conversation does not end the run
        _broke(copy.run_id, call_id, exc)
        return False


def _copy_conversations(project_id: int, copy: _Copy, batch: int, until: float, halt: Optional[threading.Event]) -> tuple[int, bool]:
    """In batches, one insert per table each: every insert is a file part, and thousands of parts within minutes used up
    ClickHouse's memory. What a batch leaves is copied one by one."""
    n, last = 0, copy.first_id if copy.running else 0
    while True:
        with session_scope() as db:
            q = select(CallLog.id).where(CallLog.project_id == project_id, CallLog.content_version == 0, CallLog.id > last)
            ids = list(db.scalars(q.order_by(CallLog.id).limit(batch)))
        if not ids:
            return n, True
        if time.monotonic() > until or (halt and halt.is_set()):
            return n, False
        done = set[int]()
        with ThreadPoolExecutor(COPIED_AT_ONCE) as pool:
            for some in _batches(ids):
                if halt and halt.is_set():
                    break
                done |= _copy_together(project_id, some, copy, halt)
                rest = [i for i in some if i not in done]
                tried = pool.map(lambda i: not (halt and halt.is_set()) and _try_conversation(i, copy), rest)
                done |= {i for i, ok in zip(rest, tried) if ok}
        if halt and halt.is_set():
            return n + len(done), False  # those not tried are no failures: nothing is written down, the next run looks again
        n, last = n + len(done), ids[-1]
        with session_scope() as db:  # not one that an intake copied meanwhile
            failed = db.scalars(select(CallLog.id).where(CallLog.id.in_([i for i in ids if i not in done]), CallLog.content_version == 0)).all()
        _keep(copy, failed, first_id=last)


def _batches(ids: Sequence[int]) -> Iterator[list[int]]:
    """At most LOCKED_AT_ONCE conversations, TEXT_AT_ONCE bytes of text and STEPS_AT_ONCE steps; a longer conversation is a
    batch of its own."""
    def size(*columns: Any) -> Any:
        return sum(func.coalesce(func.octet_length(cast(c, Text)), 0) for c in columns)

    spans = select(func.sum(size(SpanRow.input, SpanRow.output, SpanRow.attributes))).where(SpanRow.call_log_id == CallLog.id)
    results = select(func.sum(size(Score.explanation, Score.evidence, Score.details, Score.value))).where(Score.call_log_id == CallLog.id)
    copies = select(func.count()).select_from(Score).where(Score.call_log_id == CallLog.id).scalar_subquery()
    held = (size(CallLog.transcript) + size(CallLog.call_metadata) * (1 + copies) + func.coalesce(spans.scalar_subquery(), 0)
            + func.coalesce(results.scalar_subquery(), 0))  # every result carries the metadata too
    steps = case((func.json_typeof(CallLog.transcript) == "array", func.json_array_length(CallLog.transcript)), else_=0)
    with session_scope() as db:
        sizes = {i: (n, count) for i, n, count in db.execute(select(CallLog.id, held, steps).where(CallLog.id.in_(ids)))}
    some, total, many = list[int](), 0, 0
    for i in ids:
        n, count = sizes.get(i, (0, 0))
        if some and (len(some) == LOCKED_AT_ONCE or total + n > TEXT_AT_ONCE or many + count > STEPS_AT_ONCE):
            yield some
            some, total, many = [], 0, 0
        some.append(i)
        total, many = total + n, many + count
    if some:
        yield some


class _Ready(NamedTuple):
    """One conversation masked for its first copy, with what that was made from."""

    external_id: str
    said: tuple[Any, ...]
    masked: conversations.Masked
    details: conversations.Details
    texts: _Texts


def _said(call: CallLog, spans: Sequence[Span], rows: Sequence[Score]) -> tuple[Any, ...]:
    """Everything that is masked: when any of it changes, what was masked is out of date."""
    return (call.external_id, call.transcript, call.call_metadata, call.ended_reason, list(spans),
            sorted((r.id, r.explanation, r.evidence, r.details, r.value) for r in rows if r.metric_id))


def _prepare(call_id: int) -> Optional[_Ready]:
    """None: left to `_try_conversation`, which says why."""
    try:
        with session_scope() as db:
            call = db.get(CallLog, call_id)
            if call is None or call.content_version:
                return None
            rows = scores.rows(db, call_ids=[call_id], archived=True)
            spans = conversations.legacy_spans(db, call)
            db.expunge_all()
        texts = _masked_texts(call.project_id, rows)
        masked = conversations.masked_copy(call, conversations.mirrored(call), spans)
        return _Ready(call.external_id, _said(call, spans, rows), masked, conversations.details(call), texts)
    except Exception:  # noqa: BLE001 - it is tried on its own, where the same error is raised or counted
        return None


def _copy_together(project_id: int, ids: Sequence[int], copy: _Copy, halt: Optional[threading.Event]) -> set[int]:
    """The first copy of several conversations in one transaction and one insert per table; which of them it copied.
    Left out: one that cannot be masked, is in use by someone else, or changed since it was masked."""
    ready = dict[int, _Ready]()
    for i in ids:  # one at a time: masking is CPU work, so more at once is no faster and holds more text
        if halt and halt.is_set():
            break
        if (made := _prepare(i)) is not None:
            ready[i] = made
    if not ready:
        return set()
    try:
        return _write_together(project_id, ready, copy)
    except AnalyticsUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - one of them may be the reason: each is tried on its own
        log.warning("project %s: a batch of %s conversations was not copied (%s); they are copied one by one",
                    project_id, len(ready), type(exc).__name__)
        return set()


def _write_together(project_id: int, ready: Mapping[int, _Ready], copy: _Copy) -> set[int]:
    done = set[int]()
    with session_scope() as db:  # commits only after ClickHouse has the rows
        db.info[ingest.NO_WAIT] = True
        known = scores.histories(db, (m for r in ready.values() for m, _, _ in r.texts.values()), lock=True)
        mine = []
        for call_id, r in ready.items():  # before the rows, as intake takes them
            try:
                ingest.lock(db, project_id, r.external_id)
            except Busy:
                continue
            mine.append(call_id)
        q = select(CallLog).where(CallLog.id.in_(mine), CallLog.content_version == 0).order_by(CallLog.id)
        calls = list(db.scalars(q.with_for_update(skip_locked=True)))
        rows: dict[int, list[Score]] = {c.id: [] for c in calls}
        for row in scores.rows(db, call_ids=list(rows), archived=True):
            rows[row.call_log_id or 0].append(row)
        held = analytics_store.read_steps([conversations.ref_of(c) for c in calls])  # spans a broken-off write left
        with analytics_store.together():
            for call in calls:
                r = ready[call.id]
                if _said(call, conversations.legacy_spans(db, call), rows[call.id]) != r.said:
                    continue
                made_from = conversations.inputs_sha256(call)
                conversations.copy_legacy(db, call, conversations.mirrored(call), masked=r.masked, held=held[call.id], details=r.details)
                analytics_store.write_scores(_records(call, rows[call.id], r.texts, [], known, copy, made_from,
                                                      conversations.flatten(r.details[0])))
                done.add(call.id)
    return done


def _copy_conversation(db: Session, call_id: int, copy: _Copy) -> bool:
    call = db.get(CallLog, call_id)
    if call is None:
        return False
    texts = _masked_texts(call.project_id, scores.rows(db, call_ids=[call_id], archived=True))
    known = scores.histories(db, (m for m, _, _ in texts.values()), lock=True)
    ingest.lock(db, call.project_id, call.external_id)
    with ingest._busy():  # whoever holds the row longer than the lock above waits for: it is tried again, like a held id
        there = db.scalar(select(CallLog.id).where(CallLog.id == call_id).with_for_update())
    if there is None:  # deleted meanwhile
        return False
    db.refresh(call)
    if call.content_version:  # an intake copied it meanwhile
        return False
    made_from = conversations.inputs_sha256(call)
    conversations.copy_legacy(db, call, conversations.mirrored(call))
    rows = scores.rows(db, call_ids=[call_id], archived=True)
    if {r.id for r in rows if r.metric_id} == set(texts):  # otherwise scored this very moment: ClickHouse has those results
        analytics_store.write_scores(_records(call, rows, texts, [], known, copy, made_from, conversations.flat_metadata(call)))
    return True


def _mask(project_id: int, value: dict[str, Any]) -> dict[str, Any]:
    return intake_mask.mask_delivery(project_id, "backfill", value)[0] if settings.pii_masking and value else value


_Texts = dict[int, tuple[int, int, dict[str, Any]]]  # a result's row id -> (metric id, conversation id, its masked text)


def _masked_texts(project_id: int, rows: Sequence[Score]) -> _Texts:
    """Done before anything is locked: it is the slow part."""
    out: _Texts = {}
    by_call: dict[int, list[Score]] = {}
    for r in rows:
        if r.metric_id and r.call_log_id:
            by_call.setdefault(r.call_log_id, []).append(r)
    for call_id, mine in by_call.items():
        said = {str(r.id): {"explanation": r.explanation or "", "evidence": r.evidence or [], "details": r.details or {},
                            **({"value": r.value} if isinstance(r.value, str) else {})} for r in mine}
        masked = _mask(project_id, said)
        out.update({r.id: (r.metric_id or 0, call_id, masked[str(r.id)]) for r in mine})
    return out


def _records(call: CallLog, rows: Sequence[Score], texts: _Texts, held: Sequence[ScoreRecord],
             known: Mapping[int, scores.History], copy: _Copy, made_from: str, metadata: dict[str, str]) -> list[ScoreRecord]:
    """The rows ClickHouse lacks of one conversation's results. `held`: those it has, the newest of which is kept as it is
    apart from its version and its masked text."""
    out: list[ScoreRecord] = []
    for row in rows:
        if row.id not in texts or (history := known.get(row.metric_id or 0)) is None:
            continue
        metric_id, _, text = texts[row.id]
        there = [r for r in held if r.metric_id == metric_id and not r.target_step_idx and not r.target_span_id]
        newest = max(there, key=lambda r: (r.created_at, r.scoring_version), default=None)
        version = max(row.metric_version, copy.counted_as.get(metric_id, 0))
        fresh = scores.record_of(call, {**row.as_dict(), **text, "metric_version": version}, copy.run_id, inputs_sha256=made_from,
                                 has_rule=row.passed is not None, created_at=row.created_at, metadata=metadata, run_kind=EvalRunKind.RESCORE)
        if newest is not None:
            if (newest.value, newest.state in _ANSWERED) == (fresh.value, fresh.state in _ANSWERED):
                fresh = fresh.model_copy(update={name: getattr(newest, name) for name in _KEPT} | {
                    "details": {**fresh.details, "inputs_sha256": newest.details.get("inputs_sha256", made_from)}})
            elif newest.created_at > row.created_at:  # scored just now: its row in Postgres follows
                continue
        have = {r.scoring_version: r for r in there}
        out += [r for r in scores.under_its_versions(fresh, history) if not _same(have.get(r.scoring_version), r)]
        if row.metric_version < version:
            row.metric_version = version
    return out


_ANSWERED = ("pass", "fail")
_KEPT = ("run_kind", "run_id", "role", "content_version", "engine_version", "judge_model", "judge_tokens_in", "judge_tokens_out", "created_at")


def _same(have: Optional[ScoreRecord], wanted: ScoreRecord) -> bool:
    def stored(r: ScoreRecord) -> dict[str, Any]:
        row = r.model_dump(exclude={"created_at", "conversation_started_at"})  # ClickHouse keeps those to the ms or second
        return {**row, "quotes": [Quote(**q).model_dump() for q in row["quotes"]]}

    return have is not None and stored(have) == stored(wanted)


def _copy_results(project_id: int, copy: _Copy, batch: int, until: float, halt: Optional[threading.Event]) -> bool:
    """Whether the end was reached. One that fails is written down and does not hold up the ones after it."""
    last = copy.last_id
    while True:
        with session_scope() as db:
            ids = list(db.scalars(select(CallLog.id).where(CallLog.project_id == project_id, CallLog.id > last).order_by(CallLog.id)
                                  .limit(min(batch, LOCKED_AT_ONCE))))
        if not ids:
            return True
        if time.monotonic() > until or (halt and halt.is_set()):
            return False
        try:
            left = _copy_results_of(project_id, ids, copy, wait=False)
        except AnalyticsUnavailable:
            raise
        except Exception:  # noqa: BLE001 - one of them may be the reason: each is tried on its own
            left = ids
        left = _results_one_by_one(project_id, left, copy, halt)
        if halt and halt.is_set():
            return False
        last = ids[-1]
        _keep(copy, left, last_id=last)


def _results_one_by_one(project_id: int, ids: Sequence[int], copy: _Copy, halt: Optional[threading.Event]) -> list[int]:
    """Those in use, or scored meanwhile. The ones that still fail."""
    left, broken = list(ids), dict[int, Exception]()
    for _ in range(_ROUNDS):
        still = list[int]()
        for i in left:
            try:
                if (halt and halt.is_set()) or _copy_results_of(project_id, [i], copy, wait=True):
                    still.append(i)
            except AnalyticsUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001 - one conversation does not end the run
                broken[i] = exc
        left = still
    for i, exc in broken.items():
        _broke(copy.run_id, i, exc)
    return sorted([*left, *broken])


def _copy_results_of(project_id: int, ids: Sequence[int], copy: _Copy, *, wait: bool) -> list[int]:
    """The conversations left out: locked by someone else, or scored since their results were read. A batch waits for no
    conversation, because whoever holds one may be waiting for another of the batch."""
    try:
        with session_scope() as db:
            rows = scores.rows(db, call_ids=ids, archived=True)
            db.expunge_all()
        texts = _masked_texts(project_id, rows)
        plain = {}
        with session_scope() as db:
            for c in db.scalars(select(CallLog).where(CallLog.id.in_(ids), CallLog.content_version > 0).options(conversations.defer_mirror())):
                plain[c.id] = conversations.flatten(intake_mask.mask_record(project_id, {"metadata": c.call_metadata})["metadata"])
    except intake_mask.MaskingQuarantinedError:
        if len(ids) == 1:
            log.warning("the results of conversation %s cannot be masked", ids[0])
        return list(ids)
    with session_scope() as db:
        known = scores.histories(db, (m for m, _, _ in texts.values()), lock=True)
        lock = select(CallLog).where(CallLog.id.in_(list(plain))).order_by(CallLog.id)
        calls = list(db.scalars(lock.with_for_update(skip_locked=not wait)))
        now: dict[int, list[Score]] = {c.id: [] for c in calls}
        for r in scores.rows(db, call_ids=list(now), archived=True):
            now[r.call_log_id or 0].append(r)
        held = analytics_store.read_scores([conversations.ref_of(c) for c in calls])
        out: list[ScoreRecord] = []
        left = [i for i in plain if i not in now]
        for c in calls:
            if {r.id for r in now[c.id] if r.metric_id} != {i for i, (_, call_id, _) in texts.items() if call_id == c.id}:
                left.append(c.id)
                continue
            out += _records(c, now[c.id], texts, held[c.id], known, copy, conversations.inputs_sha256(c), plain[c.id])
        analytics_store.write_scores(out)
    return sorted(left)
