# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Read a source's new conversations with its connector and store them (contract §7.4, docs/backend/app/pull.md).
`fetch` runs in a child process, which a time limit or a stop can kill (contract B3 §4.2).

The cursor is a cutoff: it moves only in the transaction that records a `done` run. Nothing here logs or stores an
exception's message, which may quote a row or a password."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import select as os_select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext, suppress
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TypedDict

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from hyprel_ingest.discover import describe, discover
from hyprel_ingest.sdk import Cursor, OtlpTraces
from hyprel_ingest.validate import rebuild, validate

from .. import intake_mask
from ..config import settings
from ..connectors import registry
from ..connectors.base import IntakeReport, PayloadUnreadable, Rejection, SourceConfig
from ..connectors.canonical import CANONICAL
from ..connectors.otlp import TraceResult
from ..db import engine, session_scope
from ..enums import CallStatus, SourceRunStartedBy, SourceRunStatus
from ..evalcore.normalize import infer_capabilities
from ..evalcore.schema import Conversation
from ..models import Agent, CallLog, Credential, Project, Source, SourceRun, Span, utcnow
from ..principal import Principal
from ..raw_payloads import Original, keep
from ..security import decrypt_secret
from ..transcript import has_speech
from . import ingest as ingestion
from . import jobs
from . import recording as recording_service
from .errors import Invalid

log = logging.getLogger(__name__)

BATCH = 50
MAX_PER_RUN = 500  # of a source that set no limit of its own
DRY_RUN_READ, DRY_RUN_SHOWN = 50, 5
STORED_REJECTIONS = 1000  # of a run's rejections, how many are listed; all are counted
INTERRUPTED = "Interrupted: the worker was stopped before the connector finished"
_BACKEND = Path(__file__).resolve().parents[2]
# ENV, HARDENED and ALLOW_PRIVATE_PROVIDER_URLS hold no secret: a connector refuses a custom API address by them
_CHILD_ENV = frozenset({"PATH", "HOME", "LANG", "TZ", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "TMPDIR",
                        "ENV", "HARDENED", "ALLOW_PRIVATE_PROVIDER_URLS",
                        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"})


class DryRunFailed(Invalid):
    """`fetch` failed; the detail is the exception's class and the connector's file and line."""


class DryRunTimeout(Invalid):
    status = 504


class DryRun(TypedDict):
    last_cutoff: datetime
    cutoff: datetime
    report: IntakeReport
    conversations: list[Conversation]


class ConnectorUnavailable(Exception):
    """No usable connector of that name is in the connectors folder."""


class CredentialUnusable(Exception):
    """The source's credential is missing, of another kind or project, or lacks a needed key."""


class CursorMoved(Exception):
    """Another run moved the cursor while this one worked."""


class PullFailed(Exception):
    """A run failed, so the job is tried again. The message is `source_runs.error`, never the failure's own, which the
    worker would log."""


class _Told(Exception):
    """A failure whose message is what `source_runs.error` says: ours or `describe`'s, never the connector's."""


class Halt:
    """How a run is told to end from outside its thread: at its job's time limit, or when the worker stops. The
    connector's whole process group is killed at once, and the run fails for `reason`."""

    def __init__(self) -> None:
        self.reason = ""
        self._group = 0
        self._lock = threading.Lock()

    def now(self, reason: str) -> None:
        self.reason = self.reason or reason
        self.kill()

    def check(self) -> None:
        if self.reason:
            raise _Told(self.reason)

    def watch(self, group: int) -> None:
        with self._lock:
            self._group = group
        if self.reason:
            self.kill()

    def kill(self) -> None:
        with self._lock:
            if self._group:
                with suppress(ProcessLookupError, PermissionError):  # macOS: PermissionError when only the dead are left
                    os.killpg(self._group, signal.SIGKILL)

    def forget(self) -> None:
        """Before the process is reaped: its number may go to another one after that."""
        with self._lock:
            self._group = 0


def _reap(proc: subprocess.Popen[bytes], halt: Halt) -> int:
    """Waits for the process to end and returns its code. Its group is killed before the process is reaped: until then its
    number cannot go to another process."""
    with suppress(ChildProcessError):  # reaped by another thread
        if sys.platform == "darwin":  # no os.waitid there
            with closing(os_select.kqueue()) as ends:
                ends.control([os_select.kevent(proc.pid, os_select.KQ_FILTER_PROC, fflags=os_select.KQ_NOTE_EXIT)], 1)
        else:
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
    halt.kill()
    halt.forget()
    return proc.wait()


def _lines(proc: subprocess.Popen[bytes], halt: Halt) -> Iterator[bytes]:
    """The whole lines the process writes, until it has ended and the pipe holds no more. Not until the pipe closes: a
    process the connector forked may hold it open for as long as it likes."""
    assert proc.stdout is not None
    pipe, ready = proc.stdout.fileno(), os_select.poll()
    ready.register(pipe, os_select.POLLIN)
    held: list[bytes] = []
    while True:
        halt.check()
        ended = proc.returncode is not None  # looked at first: all that an ended process wrote is in the pipe by then
        if ready.poll(0 if ended else 100):
            if not (part := os.read(pipe, 1 << 16)):
                return
            *whole, rest = part.split(b"\n")
            for piece in whole:
                halt.check()
                yield b"".join([*held, piece])
                held = []
            held.append(rest)
        elif ended:
            return


def _received(proc: subprocess.Popen[bytes], halt: Halt) -> Iterator[Any]:
    """What `hyprel_ingest.cli pull` sends, one item at a time. Only its last line makes the reading complete."""
    for line in _lines(proc, halt):
        sent = json.loads(line)
        if "conversation" in sent:
            yield sent["conversation"]
        elif "otlp" in sent:
            yield OtlpTraces(payload=sent["otlp"])
        elif "rejected" in sent:
            reason, detail = sent["rejected"]
            yield Rejection(ref="", reason_code=reason, detail=detail)
        elif "error" in sent:
            raise _Told(sent["error"])
        else:
            return
    code = _reap(proc, halt)
    halt.check()
    # a SIGKILL that was not ours is the system's, out of memory
    raise _Told("The connector process ran out of memory" if code == -signal.SIGKILL else f"The connector process ended with code {code}")


@contextmanager
def _fetching(request: dict[str, Any], halt: Halt) -> Iterator[Iterator[Any]]:
    """`connector.fetch` in a process and a session of its own; yields what it sends. Nothing of it is left when this
    closes. Its stderr may quote rows or passwords, so nobody reads it."""
    proc = subprocess.Popen([sys.executable, "-m", "hyprel_ingest.cli", "pull"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, env=_child_environment(), start_new_session=True)
    assert proc.stdin is not None and proc.stdout is not None

    try:
        halt.watch(proc.pid)
        # what the connector started ends with it, and `_lines` learns that the process has ended
        threading.Thread(target=_reap, args=(proc, halt), daemon=True, name="pull-connector").start()
        with suppress(BrokenPipeError):  # it ended before it read: the stream says how
            proc.stdin.write(json.dumps(request).encode() + b"\n")
            proc.stdin.flush()  # and stays open: its end tells the child that this worker is gone
        yield _received(proc, halt)
    finally:
        halt.kill()
        _reap(proc, halt)
        with suppress(BrokenPipeError):
            proc.stdin.close()
        proc.stdout.close()


def max_per_run(source: Source) -> int:
    """How many new conversations one run of the source may store. Kept in `cursor`, beside `last_cutoff`:
    `config` goes to the connector."""
    return source.cursor.get("max_conversations_per_run", MAX_PER_RUN)


def secrets_of(db: Session, source: Source) -> dict[str, str]:
    """Decrypted only for the call to `fetch`."""
    if source.credential_id is None:
        return {}
    credential = db.get(Credential, source.credential_id)
    if credential is None or credential.project_id != source.project_id or credential.provider != "connector":
        raise CredentialUnusable()
    value = json.loads(decrypt_secret(credential.secret_enc))
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        raise CredentialUnusable()
    return value


def _window(source: Source, now: datetime) -> tuple[Cursor, datetime]:
    return Cursor.model_validate(source.cursor), now - timedelta(minutes=source.quiet_window_minutes)


@contextmanager
def _one_run(source_id: int) -> Iterator[bool]:
    """True while this is the only run of the source anywhere. A lock of its own connection, so the run's commits keep
    it and a dead process frees it."""
    key = {"key": f"source-run:{source_id}"}
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        got = bool(conn.scalar(text("SELECT pg_try_advisory_lock(hashtextextended(:key, 0))"), key))
        try:
            yield got
        finally:
            if got:
                conn.execute(text("SELECT pg_advisory_unlock(hashtextextended(:key, 0))"), key)


class _Masking:
    """`raw_payloads.keep` on an event loop of its own thread. The run holds row and advisory locks while it masks, and
    awaiting on the run's own loop would let a scoring task in that waits for one of them."""

    def __init__(self) -> None:
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="pull-mask")
        self._runner = asyncio.Runner()

    def run(self, coroutine: Any) -> Any:
        return self._thread.submit(self._runner.run, coroutine).result()

    def close(self) -> None:
        self._thread.submit(self._runner.close).result()
        self._thread.shutdown()


class _Run:
    def __init__(self, db: Session, source: Source, cursor: Cursor, cutoff: datetime, masking: _Masking, halt: Halt,
                 limit: int = MAX_PER_RUN):
        self.db, self.cursor, self.cutoff, self.masking, self.halt = db, cursor, cutoff, masking, halt
        self.source_id, self.project_id, self.agent_id = source.id, source.project_id, source.agent_id
        self.name, self.evaluate = source.connector, source.evaluate
        self.report = IntakeReport()
        self.limit, self.capped = limit, False
        self.position = self.untimed = 0
        self.capabilities: set[str] = set()
        stored = db.scalars(select(CallLog.capabilities).where(CallLog.project_id == self.project_id, CallLog.source == self.name)
                            .order_by(CallLog.last_ingested_at.desc()).limit(200))
        self.held = {c for row in stored for c in row or []}  # what this source's conversations carried before the run

    @property
    def room(self) -> int:
        """How many more new conversations may be stored: updated, skipped and rejected ones take none, or what is read again
        would spend the limit on every run."""
        return self.limit - self.report.accepted

    def store(self, batch: list[Any]) -> None:
        for item in batch:
            self.halt.check()
            if self.room <= 0:  # there is more than the limit lets this run store
                self.capped = True
                return
            self.position += 1
            self._take(item)

    def _take(self, item: Any) -> None:
        if isinstance(item, Rejection):  # refused where it was read: it has no JSON form, or is too large
            self._reject(item.reason_code, item.detail)
            return
        if isinstance(item, OtlpTraces):
            self.db.commit()  # the trace writer commits on its own session and takes the same conversation locks
            self._traces(item)
            return
        if isinstance(item, Mapping):
            item = {**item, "source_type": self.name, "agent_id": self.agent_id}
        if found := validate(item, self.cursor, self.cutoff, position=self.position):
            self.report.rejected.append(found[0])
            return
        conv = rebuild(item, self.position)
        assert isinstance(conv, Conversation)
        try:
            self._store(conv)
        except intake_mask.MaskingQuarantinedError:
            self._reject("masking_blocked", "masking failed closed")
        except Invalid:  # a value the analytics store cannot hold; refused before anything is written
            self._reject("invalid_conversation", "conversation: a time is out of range")

    def _reject(self, reason: Any, detail: str) -> None:
        self.report.rejected.append(Rejection(ref=f"conversation {self.position}", reason_code=reason, detail=detail))

    def _store(self, conv: Conversation) -> None:
        keeping = keep(self.project_id, self.name, CANONICAL.name, conv.model_dump_json().encode(), agent_id=self.agent_id)
        original: Original = self.masking.run(keeping.__aenter__())
        try:
            parsed = CANONICAL.parse(original.body, SourceConfig(agent_id=self.agent_id))
            self.report.rejected += parsed.report.rejected
            for made in parsed.conversations:
                original.add_ref(made.external_id)
                made = made.model_copy(update={"source_type": self.name})
                result = ingestion.ingest_canonical(self.db, self.project_id, made, via="pull", by=None, policy_version=original.policy_version,
                                                    evaluate=self.evaluate)
                if result.rejection is not None:  # beside a call: part of it could not be merged, the rest was written
                    self.report.rejected.append(result.rejection)
                    original.rejected(result.rejection)
                if result.call is None:
                    continue
                if result.rejection is None:
                    original.stored()
                self._follow_audio(result.call)
                setattr(self.report, result.outcome, getattr(self.report, result.outcome) + 1)
                if made.steps:  # a recording not transcribed yet says nothing about what the source can carry
                    self.capabilities |= infer_capabilities(made)
                    self.untimed += all(s.start_ms is None for s in made.steps)
        except BaseException as exc:
            self.masking.run(keeping.__aexit__(type(exc), exc, exc.__traceback__))
            raise
        self.masking.run(keeping.__aexit__(None, None, None))

    def _follow_audio(self, call: CallLog) -> None:
        """A recording link may expire, so the audio is brought here now. A call with no words is transcribed too."""
        if not call.recording_url:
            return
        if has_speech(call.transcript) or not recording_service._can_transcribe(self.db, self.project_id):
            ingestion.fetch_recording(call, self.db)
        elif call.status != CallStatus.TRANSCRIBING:
            agent = self.db.get(Agent, call.agent_id) if call.agent_id else None
            choice = (call.call_metadata or {}).get("agent_channel") or ((agent.provider_config or {}) if agent else {}).get("default_agent_channel")
            call.status, call.error = CallStatus.TRANSCRIBING, ""
            jobs.enqueue(self.db, "transcribe", call_id=call.id, evaluate=self.evaluate,
                         agent_channel=recording_service.AGENT_CHANNELS.get(str(choice)))

    def _traces(self, item: OtlpTraces) -> None:
        """OTLP goes the way `POST /v1/traces` goes: the same format, masking and writer."""
        keeping = keep(self.project_id, "otel", "otlp_traces_json", json.dumps(item.payload).encode(), agent_id=self.agent_id)
        try:
            original: Original = self.masking.run(keeping.__aenter__())
        except intake_mask.MaskingQuarantinedError:
            self._reject("masking_blocked", "masking failed closed")
            return
        try:
            try:
                parsed = registry.PLUGINS["otlp_traces_json"].parse(original.body, SourceConfig(agent_id=self.agent_id))
            except PayloadUnreadable:
                self._reject("unparseable", "resourceSpans: not an OTLP/JSON export")
            else:
                assert isinstance(parsed, TraceResult)
                if parsed.spans:
                    self._store_spans(parsed.spans, list(parsed.report.rejected), original)
                else:
                    self.report.rejected += parsed.report.rejected
                    original.not_stored("no spans")
        except BaseException as exc:
            self.masking.run(keeping.__aexit__(type(exc), exc, exc.__traceback__))
            raise
        self.masking.run(keeping.__aexit__(None, None, None))

    def _store_spans(self, spans: list[Any], problems: list[Rejection], original: Original) -> None:
        from ..routers import otel  # late: the span writer lives in the route's module

        gone: set[str] = set()  # traces of deleted conversations
        with session_scope() as db:
            project = db.get_one(Project, self.project_id)
            traces = {s.trace_id for s in spans}
            held = select(Span.call_log_id).where(Span.project_id == self.project_id, Span.trace_id.in_(traces),
                                                  Span.call_log_id.is_not(None)).distinct()
            before = set(db.scalars(held))
            former, sessions = otel._ids_before_masking("otlp_traces_json", spans, original)
            touched = otel._store(db, Principal(project=project), spans, str(self.agent_id) if self.agent_id else None,
                                  policy_version=original.policy_version, problems=problems, gone=gone, former=former, sessions=sessions)
            after = set(db.scalars(held))
            # a session stored before under other trace ids is not new: only new conversations take the run's limit
            before |= set(db.scalars(select(Span.call_log_id).where(Span.project_id == self.project_id, Span.call_log_id.in_(after - before),
                                                                    Span.trace_id.not_in(traces)).distinct()))
            for call_id in touched:
                if self.evaluate:
                    jobs.enqueue(db, "score_conversation", queue="slow", call_id=call_id, queueing_lock=f"score:{call_id}")
                elif (call := db.get(CallLog, call_id)) is not None:
                    ingestion._settle(call, False)
        if gone == {s.trace_id for s in spans}:
            original.deleted()
        elif problems:
            original.rejected(problems[0])
        else:
            original.stored()
        self.report.rejected += problems
        self.report.rejected += [Rejection(ref=trace, reason_code="deleted", detail="the conversation was deleted") for trace in sorted(gone)]
        self.report.accepted += len(after - before)
        self.report.updated += len(set(touched) & before)
        self.report.skipped += len((after & before) - set(touched))

    def warnings(self) -> list[str]:
        found = list(self.report.warnings)
        if self.untimed:
            found.append(f"{self.untimed} conversations have no turn times")
        if self.capabilities and (lost := self.held - self.capabilities):
            found.append(f"fewer capabilities than before: {', '.join(sorted(lost))}")
        if self.capped:
            found.append(f"Reached the {self.limit}-conversation per-run safety cap — remaining conversations will be picked up "
                         "next run, or raise the limit in settings")
        return found


def _without_id(r: Rejection) -> Rejection:
    """Of a deleted conversation only a hash of its id is kept (contract §4.4), so a run does not write it down again."""
    return r.model_copy(update={"ref": "a deleted conversation"}) if r.reason_code == "deleted" else r


def _row(source_id: int, started_by: SourceRunStartedBy, status: SourceRunStatus, cursor: Cursor, cutoff: datetime, report: IntakeReport,
         warnings: list[str], error: str, started_at: datetime, clock: float) -> SourceRun:
    return SourceRun(source_id=source_id, started_by=started_by, status=status, last_cutoff=cursor.last_cutoff, cutoff=cutoff,
                     accepted=report.accepted, updated=report.updated, skipped=report.skipped, rejected=len(report.rejected),
                     rejections=[_without_id(r).model_dump() for r in report.rejected[:STORED_REJECTIONS]], warnings=warnings, error=error,
                     started_at=started_at, duration_ms=int((time.monotonic() - clock) * 1000))


def _finish(run: _Run, started_by: SourceRunStartedBy, started_at: datetime, clock: float) -> None:
    """The last transaction: the last batch, the run's row and the cursor, all or nothing."""
    db, report = run.db, run.report
    warnings = run.warnings()
    stored = db.scalar(select(Source.cursor).where(Source.id == run.source_id).with_for_update())
    if stored is None or Cursor.model_validate(stored).last_cutoff != run.cursor.last_cutoff:
        raise CursorMoved()
    # a run that stores nothing and refuses something must not pass over its data
    failed = not (report.accepted + report.updated + report.skipped) and any(r.reason_code != "deleted" for r in report.rejected)
    status = SourceRunStatus.FAILED if failed else SourceRunStatus.DONE
    if not failed and not run.capped:  # a connector gives no order, so a capped run's window is read again
        db.get_one(Source, run.source_id).cursor = {**stored, "last_cutoff": run.cutoff.isoformat()}
    db.add(_row(run.source_id, started_by, status, run.cursor, run.cutoff, report, warnings, "", started_at, clock))
    db.commit()


def _due(db: Session, source: Source, now: datetime, *, done_only: bool) -> bool:
    recent = select(SourceRun.id).where(SourceRun.source_id == source.id,
                                        SourceRun.started_at > now - timedelta(minutes=source.poll_interval_minutes))
    if done_only:
        recent = recent.where(SourceRun.status == SourceRunStatus.DONE)
    return db.scalar(recent.limit(1)) is None


def _pull(db: Session, source_id: int, now: datetime, folder: Path, started_by: SourceRunStartedBy, halt: Halt) -> None:
    source = db.get(Source, source_id, populate_existing=True)
    if source is None:
        return
    if started_by == SourceRunStartedBy.SCHEDULE and not (source.enabled and _due(db, source, now, done_only=True)):
        return
    cursor, cutoff = _window(source, now)
    if cutoff <= cursor.last_cutoff:
        return
    clock, masking, run, error = time.monotonic(), _Masking(), None, ""
    try:
        entry = next((d for d in discover(folder) if d.name == source.connector), None)
        if entry is None or entry.connector is None:
            raise ConnectorUnavailable()
        entry.connector.Config.model_validate(source.config or {})
        secrets = secrets_of(db, source)
        if missing := set(entry.connector.secret_names) - set(secrets):
            log.warning("source %s: the credential has no %s", source_id, ", ".join(sorted(missing)))
            raise CredentialUnusable()
        run = _Run(db, source, cursor, cutoff, masking, halt, max_per_run(source))
        request = {"connectors_path": str(folder.resolve()), "connector": source.connector, "config": source.config or {},
                   "secrets": secrets, "agent_id": source.agent_id, "last_cutoff": cursor.last_cutoff.isoformat(), "cutoff": cutoff.isoformat()}
        db.commit()  # no transaction stays open while the connector reads
        batch: list[Any] = []
        with _fetching(request, halt) as items:
            for item in items:
                if batch and len(batch) >= min(BATCH, run.room):  # read first, then store: nothing is locked while the connector reads
                    run.store(batch)
                    db.commit()  # never the cursor
                    batch = []
                batch.append(item)
                if run.room <= 0:  # this one shows there are more: stop reading, which ends the connector's process
                    break
        run.store(batch)  # the last batch waits for the last transaction
        halt.check()
        _finish(run, started_by, now, clock)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - every failure ends the run; sys.exit() must not stop the worker
        db.rollback()
        error = halt.reason or (str(exc) if isinstance(exc, _Told) else describe(exc, folder))
    finally:
        masking.close()
    if not error:
        return
    # outside the `except`: nothing raised from here carries the failure's message
    log.warning("source %s: the run failed: %s", source_id, error)
    with session_scope() as own:
        if own.get(Source, source_id) is not None:
            own.add(_row(source_id, started_by, SourceRunStatus.FAILED, cursor, cutoff, run.report if run else IntakeReport(), [],
                         error, now, clock))
    raise PullFailed(error)


def pull_source(source_id: int, *, db: Session | None = None, now: datetime | None = None, connectors_path: Path | None = None,
                started_by: SourceRunStartedBy = SourceRunStartedBy.SCHEDULE, halt: Halt | None = None) -> None:
    """One run of one source; returns at once while another is under way. A scheduled one also does nothing for a
    disabled source, or within `poll_interval_minutes` of a `done` run. A run that raised is recorded as `failed` and raises
    PullFailed. `halt` ends it from another thread. Not for an event loop's thread."""

    async def run() -> None:
        try:
            with _one_run(source_id) as alone:
                if alone:
                    with nullcontext(db) if db is not None else session_scope() as session:
                        _pull(session, source_id, now or utcnow(), Path(connectors_path or settings.connectors_path), started_by,
                              halt or Halt())
        finally:
            while others := asyncio.all_tasks() - {asyncio.current_task()}:  # work started by the commits above
                await asyncio.wait(others)

    asyncio.run(run())


def poll_sources(*, now: datetime | None = None) -> None:
    """Queue a run of every enabled source that no run has started for within its poll interval."""
    now = now or utcnow()
    with session_scope() as db:
        for source in db.scalars(select(Source).where(Source.enabled.is_(True)).order_by(Source.id)):
            if _due(db, source, now, done_only=False):
                jobs.enqueue(db, "pull_source", source_id=source.id, started_by=SourceRunStartedBy.SCHEDULE.value)


def _child_environment() -> dict[str, str]:
    """Only what a process needs to start and reach the network: none of our keys or addresses are handed to connector code.
    This keeps them out of its way, not out of its reach: it runs as the same user as the worker, so it can read them from
    the worker's /proc/<pid>/environ."""
    env = {k: v for k, v in os.environ.items() if k in _CHILD_ENV or k.startswith("LC_")}
    if settings.hardened:  # also when the server read ENV from a .env file
        env["ENV"] = settings.env
    if not settings.private_urls_allowed:  # a connector checks the addresses it is given by this
        env["ALLOW_PRIVATE_PROVIDER_URLS"] = "false"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_BACKEND), os.environ.get("PYTHONPATH")]))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _child(command: str, request: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """One `python -m hyprel_ingest.cli` command: the web process never imports connector code."""
    try:
        done = subprocess.run([sys.executable, "-m", "hyprel_ingest.cli", command], input=json.dumps(request).encode(), capture_output=True,
                              env=_child_environment(), timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        raise DryRunTimeout(f"the connector did not finish in {timeout_s:g} s") from None
    try:
        return json.loads(done.stdout)
    except ValueError:  # it died: its output and stderr may quote rows or secrets, so only the exit code is told
        raise DryRunFailed(f"the connector process ended with code {done.returncode}") from None


def _folder(connectors_path: Path | None = None) -> str:
    return str(Path(connectors_path or settings.connectors_path).resolve())


def list_connectors() -> list[dict[str, Any]]:
    """Every connector of the folder, one that cannot be used with its `error`."""
    return _child("list", {"connectors_path": _folder()}, 60)["connectors"]


def check_config(connector: str, config: dict[str, Any]) -> list[str]:
    """The secret names the connector needs. Invalid when it cannot be used or `config` does not fit its Config."""
    answer = _child("config", {"connectors_path": _folder(), "connector": connector, "config": config}, 60)
    if "error" in answer:
        raise Invalid(answer["error"])
    return answer["secret_names"]


def dry_run_source(db: Session, source: Source, *, now: datetime | None = None, connectors_path: Path | None = None,
                   timeout_s: float = 60.0) -> DryRun:
    """`fetch` for the source's next window, in a subprocess: what it would store, masked. Writes nothing."""
    cursor, cutoff = _window(source, now or utcnow())
    try:
        secrets = secrets_of(db, source)
    except Exception as exc:  # noqa: BLE001 - a decrypt or JSON error may quote the secret
        raise DryRunFailed(type(exc).__name__) from None
    request = {"connectors_path": _folder(connectors_path), "connector": source.connector,
               "config": source.config or {}, "secrets": secrets, "agent_id": source.agent_id, "limit": DRY_RUN_READ,
               "last_cutoff": cursor.last_cutoff.isoformat(), "cutoff": cutoff.isoformat()}
    project_id = source.project_id
    db.commit()  # nothing was written; no transaction stays open while the connector reads
    if cutoff <= cursor.last_cutoff:
        return DryRun(last_cutoff=cursor.last_cutoff, cutoff=cutoff, report=IntakeReport(), conversations=[])
    answer = _child("dry-run", request, timeout_s)
    if "error" in answer:
        raise DryRunFailed(answer["error"])
    report = IntakeReport.model_validate(answer["report"])
    shown: list[Conversation] = []
    for position, data in enumerate(answer["conversations"], start=1):
        if len(shown) == DRY_RUN_SHOWN:
            break
        body = json.dumps(data).encode()
        if settings.pii_masking:
            try:
                body, _ = intake_mask.mask_delivery(project_id, CANONICAL.name, body)
            except intake_mask.MaskingQuarantinedError:
                report.accepted -= 1
                report.rejected.append(Rejection(ref=f"conversation {position}", reason_code="masking_blocked", detail="masking failed closed"))
                continue
        shown += [Conversation.model_validate(c.model_dump(exclude={"record", "agent_ref"}, warnings=False))
                  for c in CANONICAL.parse(body, SourceConfig()).conversations]
    return DryRun(last_cutoff=cursor.last_cutoff, cutoff=cutoff, report=report, conversations=shown)
