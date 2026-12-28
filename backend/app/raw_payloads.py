# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Provider payloads, saved before they are parsed, so a payload our parser reads wrongly is never lost.

`keep` saves the body (secrets removed) and a `raw_payloads` row before the route parses it, and writes the outcome when
the route is done. `reparse.py` parses the saved bodies again after a parser fix. Rows and objects go after
`RAW_PAYLOAD_DAYS`, or when their conversation is deleted. Saving never raises into the request. See
docs/backend/app/raw_payloads.md.
"""
from __future__ import annotations

import asyncio
import contextvars
import gzip
import hashlib
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import timedelta
from functools import partial
from typing import Any, AsyncIterator, Iterable, Mapping, Optional

from google.protobuf.message import Message
from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session, sessionmaker

from . import intake_mask, recording_store, telemetry, unread_fields
from .config import settings
from .db import make_engine, session_scope
from .deps import Principal
from .enums import ActivityKind, ActivityLevel, ActivityStatus, ApiKeyScope, PayloadStatus
from .models import Activity, ApiKey, CallLog, ConversationSource, DeletedConversation, Project, RawPayload, Span, utcnow
from .connectors import registry
from .connectors.base import Rejection
from .recording_store import BucketStore, LocalStore, bucket_store
from .services.errors import AnalyticsUnavailable, Busy

log = logging.getLogger(__name__)

REMOVED = "[removed]"
BUCKET_TIMEOUT_S = 5
BUCKET_PAUSE_S = 30.0
QUEUE_S = 5.0  # a payload that waited this long for a thread is not uploaded, so a slow bucket cannot build up a queue

# Threads and connections of its own: a slow bucket holds up neither the app's other threads nor its main pool, and slow
# work on those (recording uploads) does not hold up an answer. Outcomes have their own, so none waits behind an upload.
_threads = ThreadPoolExecutor(10, thread_name_prefix="raw-payloads")
_outcomes = ThreadPoolExecutor(4, thread_name_prefix="raw-payload-outcomes")
_engine = make_engine(pool_size=5, max_overflow=5, pool_timeout=5)
_saving = sessionmaker(bind=_engine, expire_on_commit=False, autoflush=False)

_down_until = 0.0
_stores: dict[tuple[str, str, str], BucketStore | LocalStore] = {}


# redaction

_SECRET_ENDS = ("authorization", "apikey", "password", "passwd", "secret", "cookie", "privatekey", "accesskey", "credentials", "signature", "token")
_SECRET_START = re.compile(r"(?i)secret[_-]")
_NOT_ALNUM = re.compile(r"[^a-z0-9]")
_BEARER = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{16,}")
_SK = re.compile(r"(?<![A-Za-z0-9])sk[-_][A-Za-z0-9_-]{16,}")
_URL_KEY = re.compile(r"(?i)([?&]api[_-]?key=)[^&#\s\"'\\]+")
_HOOK = re.compile(r"(/hooks/[A-Za-z0-9_-]+/)[A-Za-z0-9_-]+")
_PAIR = re.compile(r'(\\?")([^"\\]{1,100})\1(\s*:\s*)(\\?")((?:[^"\\]|\\(?!"))*)\4')
_HEADER_ATTRIBUTE = (".request.header.", ".response.header.")


def _name(key: str) -> str:
    return _NOT_ALNUM.sub("", key.lower())


def _secret_name(key: str) -> bool:
    return _name(key).endswith(_SECRET_ENDS) or _SECRET_START.match(key) is not None


def _secret_key(key: str) -> bool:
    return _secret_name(key) or _name(key).endswith("headers") or any(h in key for h in _HEADER_ATTRIBUTE)


def _pair(m: re.Match[str]) -> str:
    if not _secret_name(m.group(2)):
        return m.group(0)
    q = m.group(1)
    return f"{q}{m.group(2)}{q}{m.group(3)}{m.group(4)}{REMOVED}{m.group(4)}"


def _text(s: str) -> str:
    s = _BEARER.sub(rf"\g<1>{REMOVED}", s)
    s = _SK.sub(REMOVED, s)
    s = _URL_KEY.sub(rf"\g<1>{REMOVED}", s)
    s = _HOOK.sub(rf"\g<1>{REMOVED}", s)
    return _PAIR.sub(_pair, s)


class _Redactor:
    def __init__(self) -> None:
        self.changed = False

    def text(self, s: str) -> str:
        out = _text(s)
        self.changed = self.changed or out != s
        return out

    def strings(self, v: Any) -> Any:
        if isinstance(v, str):
            self.changed = self.changed or v != REMOVED
            return REMOVED
        if isinstance(v, dict):
            return {k: self.strings(x) for k, x in v.items()}
        if isinstance(v, list):
            return [self.strings(x) for x in v]
        return v

    def value(self, v: Any) -> Any:
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, list):
            return [self.value(x) for x in v]
        if not isinstance(v, dict):
            return v
        named = [v[k] for k in ("key", "name") if isinstance(v.get(k), str)]  # {"key": ..., "value": ...} or {"name": ..., "value": ...}
        out = {}
        for k, x in v.items():
            hidden = _secret_key(k) or (k == "value" and any(map(_secret_key, named)))
            out[k] = self.strings(x) if hidden else self.value(x)
        return out

    def leaf(self, v: Any, hide: bool) -> Any:
        if isinstance(v, bytes):
            if hide:
                self.changed = self.changed or v != REMOVED.encode()
            return REMOVED.encode() if hide else v
        if hide:
            self.changed = self.changed or v != REMOVED
            return REMOVED
        return self.text(v)

    def message(self, msg: Message, hide: bool = False) -> None:
        """Any protobuf message: a message with a string `key` and a `value` is a key and its value, as above."""
        names = {f.name: f for f in msg.DESCRIPTOR.fields}
        pair = "key" in names and "value" in names and names["key"].type == names["key"].TYPE_STRING
        if pair:
            hide = hide or _secret_key(msg.key)  # pyright: ignore[reportAttributeAccessIssue]
        for fd, value in msg.ListFields():
            many = fd.is_repeated
            if fd.type == fd.TYPE_MESSAGE:
                for m in value if many else [value]:
                    self.message(m, hide)
            elif fd.type in (fd.TYPE_STRING, fd.TYPE_BYTES) and not (pair and fd.name == "key"):
                if many:
                    for i, v in enumerate(value):
                        if (new := self.leaf(v, hide)) != v:
                            value[i] = new
                elif (new := self.leaf(value, hide)) != value:
                    setattr(msg, fd.name, new)


def redact(body: bytes, format: str) -> Optional[bytes]:
    """`body` with secrets replaced by "[removed]": the rules are in docs/backend/app/raw_payloads.md. The same bytes when
    nothing was found. None for a binary body that does not decode, and for bytes that are not text and have no decoder
    in the registry: they are not saved."""
    r = _Redactor()
    if (entry := registry.get(format)) is not None and entry.message is not None:
        msg = entry.message()
        try:
            msg.ParseFromString(body)
        except Exception:  # noqa: BLE001 - whatever the protobuf backend raises for bytes that are not a message
            return None
        r.message(msg)
        return msg.SerializeToString() if r.changed else body
    try:
        out = r.value(json.loads(body))
        return json.dumps(out).encode() if r.changed else body
    except (ValueError, RecursionError):  # not JSON: the text rules only
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            return None
        done = r.text(text)
        return done.encode() if done != text else body


def _same(real: Any, saved: Any) -> bool:
    """`saved` is `real` with its secrets removed, whatever keys a parser fix added or dropped."""
    real = _Redactor().value(real)
    if isinstance(real, dict) and isinstance(saved, dict):
        return all(real[k] == saved[k] for k in real.keys() & saved.keys())
    return real == saved


def _moved(old: list[Any], new: list[Any]) -> bool:
    """An item that lost a secret is the saved copy of an old item in another place."""
    return any(REMOVED in repr(n) and not _same(o, n) and any(_same(x, n) for x in old) for o, n in zip(old, new))


def keep_real(old: Any, new: Any) -> Any:
    """`new`, except that a value with "[removed]" in it does not replace a real one."""
    if isinstance(new, str):
        return old if REMOVED in new and isinstance(old, str) and REMOVED not in old else new
    if isinstance(new, dict) and isinstance(old, dict):
        return {k: keep_real(old[k], v) if k in old else v for k, v in new.items()}
    if isinstance(new, list) and isinstance(old, list) and len(new) == len(old) and not _moved(old, new):
        return [keep_real(o, n) for o, n in zip(old, new)]
    if isinstance(new, list) and isinstance(old, list):  # items came or went: pair up the ones that hold a secret, in order
        real = [o for o in old if REMOVED in repr(_Redactor().value(o))]
        if len(real) == sum(REMOVED in repr(n) for n in new):
            left = iter(real)
            return [keep_real(o, n) if REMOVED in repr(n) and _same(o := next(left), n) else n for n in new]
    return new


# what a payload is about

def _ref(value: Any) -> str:
    return str(value).replace("\x00", "").strip()[:200]  # Postgres text cannot hold a NUL


def refs_in(body: bytes, format: str) -> list[str]:
    """The ids this payload is about, as `raw_payloads.refs` holds them. Empty when the body cannot be read or the format has no entry."""
    entry = registry.get(format)
    if entry is None:
        return []
    try:
        values = entry.refs(body)
    except Exception:  # noqa: BLE001 - an unreadable body has no refs; the parser says why
        return []
    return list(dict.fromkeys(ref for v in values if isinstance(v, (str, int)) and not isinstance(v, bool) and (ref := _ref(v))))


# keeping

class Original:
    """What `keep` hands the route: say how it ended, and what else the payload is about."""

    def __init__(self, agent_id: Optional[int] = None, by: Optional[Principal] = None):
        self.id: Optional[int] = None
        self.agent_id = agent_id
        self.sent_with = None if by is None else ApiKeyScope.INGEST if by.intake_only else ApiKeyScope.ADMIN
        self.refs: list[str] = []
        self.status = PayloadStatus.NOT_STORED
        self.note = ""
        self.audio = ""  # where the audio sent with it was stored
        self.body: Any = None  # what the route parses: the body as given, masked while PII masking is on
        self.policy_version: Optional[int] = None  # the masking policy `body` was masked with; None while masking is off
        self.sent: Any = None  # the body as given: only to learn which ids masking changed, never to parse or store

    def stored(self) -> None:
        self.status, self.note = PayloadStatus.STORED, ""

    def not_stored(self, reason: str = "") -> None:
        self.status, self.note = PayloadStatus.NOT_STORED, reason

    def rejected(self, rejection: Rejection) -> None:
        """Kept for review: the reason names a field or a rule, never what was said. One of a deleted conversation is
        not kept at all (contract §6.4)."""
        if rejection.reason_code == "deleted":
            return self.deleted()
        self.status, self.note = PayloadStatus.FAILED, f"{rejection.reason_code}: {rejection.detail}"

    def deleted(self) -> None:
        self.status, self.note = PayloadStatus.DELETED, ""

    def add_ref(self, value: Any) -> None:
        ref = _ref(value or "")
        if ref and ref not in self.refs:
            self.refs.append(ref)


def _store() -> BucketStore | LocalStore:
    key = (settings.recordings_bucket, settings.raw_payloads_prefix, str(settings.data_dir))
    if key not in _stores:
        _stores.clear()
        _stores[key] = bucket_store(settings.raw_payloads_prefix) or LocalStore(settings.data_dir / "raw")
    return _stores[key]


def _address(store: BucketStore | LocalStore, name: str) -> str:
    if isinstance(store, BucketStore):
        return f"{store.scheme}://{store.bucket_name}/" + "/".join(x for x in (store.prefix, name) if x)
    return str(store.root / name)


def _place(store: BucketStore | LocalStore, row: RawPayload) -> str:
    """Where the body of this row goes. Made from the row alone, so an upload that timed out here and finished there can still be deleted."""
    name = hashlib.sha256(f"{row.id}:{row.sha256}".encode()).hexdigest()[:32]
    return _address(store, f"p{row.project_id}/{row.source}/{name}.gz")


def _reach(uri: str) -> Optional[BucketStore | LocalStore]:
    """The store that can read this address on this machine: the configured one, or this machine's folder. None for an
    address in a bucket that is not the one set here, or another machine's path."""
    if not uri:
        return None
    store = _store()
    if store.owns(uri):
        return store
    local = LocalStore(settings.data_dir / "raw")
    return local if local.owns(uri) else None


def _alert(project_id: int, format: str, reason: str) -> None:
    message = f"could not save the original of a {format} delivery, so it cannot be parsed again if the parser reads it wrongly: {reason}"
    log.error(message)
    if telemetry.current_project() is not None:  # activity.DBHandler writes the project's row
        return
    try:
        with _saving.begin() as db:
            db.add(Activity(project_id=project_id, trace_id="", kind=ActivityKind.LOG, level=ActivityLevel.ERROR, name=log.name, message=message,
                            status=ActivityStatus.ERROR, duration_ms=0.0, started_at=utcnow()))
    except Exception:  # noqa: BLE001 - the log line above stands
        log.exception("could not write the system log row")


def _begin(o: Original, project_id: int, source: str, format: str, body: Any, asked: float) -> None:
    global _down_until
    raw = bytes(body) if isinstance(body, (bytes, bytearray)) else json.dumps(body, default=str).encode()
    o.refs = refs_in(raw, format)
    unsaved = ""
    try:
        saved = redact(raw, format)
        if saved is None:
            unsaved = "the body could not be decoded"
    except Exception as exc:  # noqa: BLE001 - a bug in redaction must not cost the request
        saved, unsaved = None, f"redaction failed ({type(exc).__name__})"
    store = _store()
    if not unsaved and isinstance(store, BucketStore) and time.monotonic() < _down_until:
        unsaved = "the bucket failed a moment ago and is not tried again yet"
    if not unsaved and time.monotonic() - asked > QUEUE_S:
        unsaved = "too many payloads are waiting to be saved"
    uri = ""
    sha = hashlib.sha256(raw if saved is None else saved).hexdigest()
    with _saving.begin() as db:
        row = db.scalars(select(RawPayload).where(RawPayload.project_id == project_id, RawPayload.source == source, RawPayload.format == format,
                                                  RawPayload.sha256 == sha, RawPayload.status != PayloadStatus.DELETED).order_by(RawPayload.id.desc()).limit(1)).first()
        if row is None:
            row = RawPayload(project_id=project_id, agent_id=o.agent_id, source=source, format=format, refs=o.refs, status=PayloadStatus.RECEIVED, sha256=sha, sent_with=o.sent_with,
                             size=len(raw if saved is None else saved), received_at=utcnow())
            db.add(row)
        else:
            if audio := audio_of(row):  # an earlier try stored this, and this one brings its own
                forget_recordings(db, project_id, {None: audio})
            row.status, row.note, row.received_at = PayloadStatus.RECEIVED, "", utcnow()
            row.refs = list(dict.fromkeys([*row.refs, *o.refs]))
            o.refs = list(row.refs)
            if o.sent_with == ApiKeyScope.ADMIN:  # the same bytes from both: what the wider right may do
                row.sent_with = o.sent_with
            row.agent_id = o.agent_id or row.agent_id
        db.flush()
        o.id = row.id
        if row.uri:  # sent again: the first copy is there
            unsaved = ""
        elif not unsaved:
            uri = row.uri = _place(store, row)
    if uri and saved is not None:
        try:
            store.write(uri, gzip.compress(saved, mtime=0), BUCKET_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 - any failure: the row stays, without an object
            unsaved = f"{type(exc).__name__}: {exc}"[:300]
            if isinstance(store, BucketStore):
                _down_until = time.monotonic() + BUCKET_PAUSE_S
            with _saving.begin() as db:
                if (row := db.get(RawPayload, o.id)) is not None:
                    row.uri = ""
    if unsaved:
        _alert(project_id, format, unsaved)
    unread_fields.warn(format, raw)


def _finish(o: Original) -> bool:
    """Write how it ended. True when it is of a deleted conversation, and is to be removed."""
    with _saving.begin() as db:
        row = db.get(RawPayload, o.id)
        if row is None or row.status == PayloadStatus.DELETED:
            return False
        # a request that failed takes its audio away: when that did not work, the address stays with the payload
        left = o.audio if o.audio and o.status != PayloadStatus.STORED and _still_there(o.audio) else ""
        row.status, row.note = o.status, with_audio(o.note.replace("\x00", "")[:2000], left)
        row.agent_id = o.agent_id or row.agent_id
        if (refs := list(dict.fromkeys([*row.refs, *o.refs]))) != row.refs:
            row.refs = refs
        if row.status == PayloadStatus.NOT_STORED and _marked(db, row):  # such as a status update that says nothing yet
            row.status = PayloadStatus.DELETED
        return row.status == PayloadStatus.DELETED


def _marked(db: Session, row: RawPayload) -> bool:
    hashes = [hashlib.sha256(ref.encode()).hexdigest() for ref in row.refs or ()]
    return db.scalar(select(DeletedConversation.id).where(DeletedConversation.project_id == row.project_id, DeletedConversation.source == row.source,
                                                          DeletedConversation.external_id_sha256.in_(hashes)).limit(1)) is not None


def _quarantined(project_id: int, source: str, format: str, agent_id: Optional[int], reason: str) -> None:
    """A row that says a delivery was refused. No body, hash or ref: nothing of an unmasked body is kept."""
    with _saving.begin() as db:
        db.add(RawPayload(project_id=project_id, agent_id=agent_id, source=source, format=format, refs=[], status=PayloadStatus.FAILED,
                          note=reason, sha256="", size=0, received_at=utcnow()))


_AUDIO = re.compile(r" ?\[audio: ([^\]]+)\]")  # in a note: where the audio is that was sent with this payload, while no conversation names it


def audio_of(row: RawPayload) -> str:
    return found[1] if (found := _AUDIO.search(row.note or "")) else ""


def with_audio(note: str, uri: str) -> str:
    return (_AUDIO.sub("", note) + (f" [audio: {uri}]" if uri else "")).strip()


async def audio_stored(o: Original, uri: str) -> None:
    """Write down where the audio sent with this payload is, before its conversation is written. Without this, a server that
    stops in between, or a backup made in between, leaves a file that nothing names. Never raises."""
    if o.id is None:
        return
    o.audio = uri

    def write() -> None:
        with _saving.begin() as db:
            if (row := db.get(RawPayload, o.id)) is not None and row.status == PayloadStatus.RECEIVED:
                row.note = with_audio(row.note, uri)

    try:
        await asyncio.get_running_loop().run_in_executor(_outcomes, write)
    except Exception:  # noqa: BLE001 - saving never breaks intake
        log.exception("could not write down the audio of payload %s", o.id)


def ends(db: Session, row: RawPayload, status: PayloadStatus, note: str) -> None:
    """How a replay or a re-parse of this payload ended. Its audio stays on record until a conversation names it."""
    audio = audio_of(row)
    if audio:
        db.flush()
        audio = "" if _named(db, [audio]) else audio
    row.status, row.note = status, with_audio(note, audio)


def _named(db: Session, uris: Iterable[str]) -> set[str]:
    return set(db.scalars(select(CallLog.recording_path).where(CallLog.recording_path.in_(list(uris)))))


def _still_there(uri: str) -> bool:
    try:
        return recording_store.exists(uri)
    except Exception:  # noqa: BLE001 - the store does not answer
        return True


async def _end(o: Original) -> None:
    if o.id is None:
        return
    try:
        loop = asyncio.get_running_loop()
        if await loop.run_in_executor(_outcomes, _finish, o):
            await loop.run_in_executor(_outcomes, purge, [o.id])
    except Exception:  # noqa: BLE001 - the row stays "received"; a re-parse reads it
        log.exception("could not write the outcome of payload %s", o.id)


@asynccontextmanager
async def keep(project_id: int, source: str, format: str, body: Any, *, agent_id: Optional[int] = None, enabled: bool = True, db: Optional[Session] = None,
               by: Optional[Principal] = None) -> AsyncIterator[Original]:
    """Save `body` (bytes, or a JSON-able object) before the route parses it, and write how it ended when the block exits.
    An exception inside marks it failed and goes on unchanged. Nothing here raises into the route. `enabled=False`
    saves nothing (a delivery that is not kept) and the block runs as before. `by`: who sent it through the intake API, as in
    `calls.ingest`; a re-parse may then change only what they could.

    `db` is the route's session: its connection goes back to the pool while this waits. Held, slow uploads would take
    every connection, and the next request would block the event loop waiting for one.

    With PII masking on, the body is masked first, also when `enabled=False`, and everything saved and parsed is the
    masked one: the route reads `original.body`, never its own variable. A body that cannot be masked raises
    MaskingQuarantinedError."""
    original = Original(agent_id, by)
    original.body = original.sent = body
    if settings.pii_masking:
        if db is not None:
            db.commit()
        try:
            original.body, original.policy_version = await intake_mask.mask_delivery_async(project_id, format, body)
        except intake_mask.MaskingQuarantinedError as exc:
            log.warning("refused a %s delivery: %s", format, exc)
            if enabled:
                try:
                    await asyncio.get_running_loop().run_in_executor(_threads, _quarantined, project_id, source, format, agent_id, str(exc))
                except Exception:  # noqa: BLE001 - the log line above stands
                    log.exception("could not record a refused %s payload", format)
            raise
        body = original.body
    if enabled:
        if db is not None:
            db.commit()
        try:
            begin = partial(_begin, original, project_id, source, format, body, time.monotonic())
            await asyncio.get_running_loop().run_in_executor(_threads, contextvars.copy_context().run, begin)
        except Exception:  # noqa: BLE001 - saving never breaks intake
            log.exception("could not save a %s payload", format)
    try:
        yield original
    except (AnalyticsUnavailable, Busy):  # nothing is wrong with the payload: it stays "received", and replay_unstored stores it
        original.status, original.note = PayloadStatus.RECEIVED, ""
        if db is not None:
            db.rollback()
        await _end(original)
        raise
    except Exception as exc:
        # with masking on, the message may quote what was sent: only its type is kept
        if original.status != PayloadStatus.DELETED:  # a refusal the route raises stays what it is
            original.status, original.note = PayloadStatus.FAILED, (type(exc).__name__ if settings.pii_masking else str(exc) or type(exc).__name__)
        if db is not None:
            db.rollback()
        await _end(original)
        raise
    if db is not None:
        db.commit()
    await _end(original)


# reading, deleting

def load(row: RawPayload) -> bytes:
    """The saved body (secrets removed). FileNotFoundError when it was not saved or cannot be reached from this machine."""
    store = _reach(row.uri)
    if store is None:
        raise FileNotFoundError(row.uri or "the body was not saved")
    return gzip.decompress(store.get(row.uri))


def forget(db: Session, project_id: int, source: str, refs: Iterable[str]) -> list[int]:
    """Mark the originals of this project and source that are about any of `refs` as deleted, in the caller's transaction.
    Returns their ids: `purge` them after the commit."""
    refs = list(refs)
    if not refs:
        return []
    rows = db.scalars(select(RawPayload).where(RawPayload.project_id == project_id, RawPayload.source == source, RawPayload.status != PayloadStatus.DELETED,
                                               RawPayload.refs.overlap(refs))).all()
    for row in rows:
        row.status = PayloadStatus.DELETED
    return [r.id for r in rows]


SETTLED = timedelta(hours=1)  # audio of an earlier try of a delivery: that request may still be running, and its conversation name it
RECORDING = "recording"  # `source` and `format` of a row that is no payload, but a recording that has to go: `uri` says where it is


def forget_recordings(db: Session, project_id: int, uris: Mapping[Optional[int], str]) -> list[int]:
    """In the transaction that lets go of these recordings ({conversation: address}), write down where they are. A file's name
    does not tell whose it is: `/calls/add` stores audio before the conversation has a number. Returns ids: `purge` them after the
    commit. What fails, or is never reached, is done by the deletion's job or by `prune`. Not for an address this server cannot reach."""
    rows = [RawPayload(project_id=project_id, source=RECORDING, format=RECORDING, refs=[] if call_id is None else [str(call_id)], status=PayloadStatus.DELETED,
                       uri=uri, sha256="", size=0, received_at=utcnow()) for call_id, uri in uris.items() if recording_store.store_for(uri) is not None]
    db.add_all(rows)
    db.flush()
    return [row.id for row in rows]


def forget_call(db: Session, call: CallLog) -> list[int]:
    """`forget` for a conversation about to be deleted: its external id, and the trace ids of its spans."""
    refs = [call.external_id, *db.scalars(select(Span.trace_id).where(Span.project_id == call.project_id, Span.call_log_id == call.id).distinct()).all()]
    sources = {call.source, registry.TRACE_SOURCE, *db.scalars(select(ConversationSource.source).where(ConversationSource.conversation_id == call.id))}
    return [row_id for source in sorted(sources) for row_id in forget(db, call.project_id, source, refs)]


def sender(db: Session, row: RawPayload) -> Optional[Principal]:
    """`by` for storing this payload again: someone with the right it was sent with. None when no one sent it through the
    intake API (a webhook, a sync), or it was saved before that was recorded."""
    if row.sent_with is None:
        return None
    return Principal(project=db.get_one(Project, row.project_id), api_key=ApiKey(scope=row.sent_with))


def bodies(db: Session, project_id: int) -> list[str]:
    """Where the bodies of this project's payloads are, for `discard` after the project and its rows are deleted."""
    store = _store()
    return [row.uri or _place(store, row) for row in db.scalars(select(RawPayload).where(RawPayload.project_id == project_id))]


def discard(uris: Iterable[str]) -> None:
    """Remove these bodies, best effort: their rows are gone, so a failure is logged and not tried again."""
    for uri in uris:
        if (store := _reach(uri) or recording_store.store_for(uri)) is None:
            continue
        try:
            store.delete(uri)
        except Exception as exc:  # noqa: BLE001 - the others still go
            log.warning("could not delete saved payload %s: %s", uri, exc)


def _remove(db: Session, rows: Iterable[RawPayload], stop: Optional[threading.Event] = None) -> int:
    """Each row's object, then the row. A recording that a conversation names is that one's, and one that a payload waits to be
    stored with stays until that is done."""
    gone = []
    rows = list(rows)
    recordings = {row.id: uri for row in rows if (uri := row.uri if row.source == RECORDING else audio_of(row))}
    named = _named(db, recordings.values()) if recordings else set()
    waiting = {audio_of(r): r.id for r in db.scalars(select(RawPayload).where(RawPayload.status == PayloadStatus.RECEIVED, RawPayload.note.contains("[audio: ")))} if recordings else {}
    for row in rows:
        if stop is not None and stop.is_set():
            break
        recording = recordings.get(row.id, "")
        if recording in named:
            recording = ""
        if recording and (waiting.get(recording, row.id) != row.id or (row.source == RECORDING and not row.refs and row.received_at > utcnow() - SETTLED)):
            continue
        sound = recording_store.store_for(recording)
        store = None if row.source == RECORDING else _reach(row.uri) if row.uri else _store()
        if (recording and sound is None) or (store is None and row.source != RECORDING):
            continue
        uri = row.uri or (_place(store, row) if store is not None else "")
        try:
            if sound is not None:
                sound.delete(recording)
            if store is not None:
                store.delete(uri)
        except Exception as exc:  # noqa: BLE001 - the row stays, so the object is tried again
            log.warning("could not delete saved payload %s: %s", uri, exc)
            continue
        gone.append(row.id)
    if gone:
        db.execute(delete(RawPayload).where(RawPayload.id.in_(gone)))
    return len(gone)


def purge(ids: Iterable[int], stop: Optional[threading.Event] = None) -> None:
    """Remove the objects of these rows, then the rows. Best effort: what fails stays for `prune`, and so does what is left
    once `stop` is set."""
    ids = list(ids)
    if not ids:
        return
    try:
        with session_scope() as db:
            # locked: a request and the job of the same deletion come here at the same time, and the later one finds nothing left
            _remove(db, db.scalars(select(RawPayload).where(RawPayload.id.in_(ids)).order_by(RawPayload.id).with_for_update()).all(), stop)
    except Exception:  # noqa: BLE001
        log.exception("could not purge saved payloads")


def prune(days: int, stop: Optional[threading.Event] = None) -> int:
    """Remove rows older than `days` and every deleted one, each only after its object is gone; returns how many. A row
    whose object this machine cannot reach stays, and so does what is left once `stop` is set. Never raises."""
    removed, last = 0, 0
    try:
        cutoff = utcnow() - timedelta(days=days)
        while True:
            with session_scope() as db:
                rows = db.scalars(select(RawPayload).where(RawPayload.id > last, or_(RawPayload.received_at < cutoff, RawPayload.status == PayloadStatus.DELETED))
                                  .order_by(RawPayload.id).limit(500)).all()
                if not rows or (stop is not None and stop.is_set()):
                    return removed
                last = rows[-1].id
                removed += _remove(db, rows, stop)
    except Exception:  # noqa: BLE001
        log.exception("could not prune saved payloads")
        return removed
