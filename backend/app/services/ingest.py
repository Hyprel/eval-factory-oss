# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Store a conversation that was sent or synced: the one place intake routes write it."""
from __future__ import annotations

import hashlib
import math
import threading
import uuid
from datetime import datetime, timedelta, timezone
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from typing import Any, Literal, NamedTuple, Optional, cast

from sqlalchemy import delete, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, object_session

from .. import analytics_store, call_link, intake_mask
from ..config import settings
from ..connectors import registry
from ..connectors.base import ParsedConversation, Rejection
from ..principal import Principal
from ..intake_body import storable_record
from ..latency import latency_stats
from ..transcript import has_speech
from ..models import CallLog, ConversationSource, DeletedConversation, Project, RawPayload, TranscriptTurn, utcnow
from ..enums import CallEnvironment, CallStatus, Channel, ExternalIdSource, PayloadStatus, StartedAtSource
from ..evalcore.merge import merge
from ..evalcore.schema import Conversation, Environment, InternalNote, Retrieval, Step, normalize_steps
from . import context, conversations, jobs
from .conversations import SERVER_METADATA
from . import recording as recording_service
from . import scores as scores_service
from .errors import AnalyticsUnavailable, Busy, Conflict, Invalid


# A conversation kept without being scored: evaluate=false, or nothing to score. It is done, and its verdict reads
# "Not scored" until it is scored (Score again, or a re-send with evaluate=true). "received" means scoring is on its
# way, which the frontend shows as in progress.
STORED = CallStatus.STORED


def _settle(call: CallLog, scoring: bool) -> None:
    """Set a just-stored conversation's status by whether it is about to be scored: "received" when it is, "stored"
    when it is not. A conversation scored, failed, transcribing or being scored keeps its status."""
    if scoring and call.status == STORED:
        call.status = CallStatus.RECEIVED
    elif not scoring and call.status == CallStatus.RECEIVED:
        call.status = STORED


_scoring_inputs = conversations.scoring_inputs


def _mark_stale(db: Session, call: CallLog, inputs_before: Optional[str], *, rescoring: bool) -> None:
    """A repeat that changed what metrics read on a conversation that has results, and is not scored again
    (evaluate=false): its results were made on an earlier version, so metadata.scores_stale says so until the next
    full scoring clears it (engine._evaluate_call). Verdicts are left as they are."""
    if rescoring or inputs_before is None or inputs_before == _scoring_inputs(call):
        return
    if not scores_service.rows(db, call_ids=[call.id]):
        return
    call.call_metadata = {**(call.call_metadata or {}), "scores_stale": True}  # JSON column: reassign


def _scored_already(call: CallLog) -> bool:
    """Scored, or being scored, with nothing left to retry: not failed, no judge errors. An identical repeat that
    arrives while scoring runs is skipped; if that scoring then fails (status failed, also after a restart) or ends
    with judge errors (unscored), this is false again, so the next delivery scores it."""
    return call.status == CallStatus.EVALUATING or (call.status == CallStatus.COMPLETED and not call.unscored)


def fetch_recording(call: CallLog, db: Optional[Session] = None) -> None:
    """Bring a conversation's recording here, in the background, unless it is kept already. `db`: queue it in the
    transaction that stores the conversation; without it the conversation is committed by now."""
    if recording_service._has_recording(call) and not recording_service._kept_elsewhere(call.recording_path):
        if db is None:
            recording_service._spawn_recording_fetch(call.id)
        else:
            jobs.enqueue(db, "fetch_recording", call_id=call.id)


class MaskingRequired(Invalid):
    """The project masks, and these words were not masked."""


class IngestResult(NamedTuple):
    call: Optional[CallLog]
    outcome: Literal["accepted", "updated", "skipped", "rejected"]
    rejection: Optional[Rejection]


Via = Literal["webhook", "api", "otel", "sync", "pull", "reparse", "internal"]


def ingest_canonical(db: Session, project_id: int, conv: Conversation, *, via: Via, by: Optional[Principal],
                     policy_version: Optional[int], evaluate: bool = True) -> IngestResult:
    """Write one parsed conversation (contract §4.6). Does not commit; the caller does, and scoring starts then.

    "rejected" with no call: nothing was written. A rejection beside a call: part of it could not be merged; the rest was
    written."""
    conv = normalize_steps(conv)
    rec = dict(conv.record) if isinstance(conv, ParsedConversation) else _record_of(conv)
    if settings.pii_masking and policy_version is None:
        if via != "internal":
            raise MaskingRequired("This project masks personal data, and the conversation was not masked")
        rec = intake_mask.mask_record(project_id, rec)
        conv = conv.model_copy(update={"steps": conversations.steps_of_transcript(rec["transcript"]), "external_id": rec["external_id"]})
    rec = storable_record(rec)
    lock(db, project_id, conv.external_id)
    marker = _deleted(db, project_id, conv.source_type, conv.external_id)
    if marker and not (via == "api" and (by is None or not by.intake_only)):
        return IngestResult(None, "rejected", Rejection(ref=conv.external_id, reason_code="deleted", detail="the conversation was deleted"))
    known = _existing(db, project_id, conv.source_type, conv.external_id, agent_id=conv.agent_id)
    inputs = _scoring_inputs(known) if known is not None else None
    before = inputs if known is not None and _scored_already(known) else None
    version = known.content_version if known is not None else 0
    problems: list[Rejection] = []
    call = _write(db, project_id, conv.agent_id, conv.source_type, rec, conv, by=by, problems=problems)
    if via == "webhook" and by is not None and not by.intake_only:  # a platform's delivery: not for an Ingest key to change
        call.intake = False
    rejection = next(iter(problems), None)
    same = known is not None and conversations.words_version(db, call) == version and inputs == _scoring_inputs(call)
    # an identical redelivery of one already scored, or waiting to be, asks for nothing
    unchanged = same and (before is not None or call.status == CallStatus.RECEIVED)
    _mark_stale(db, call, inputs, rescoring=evaluate and has_speech(call.transcript))
    will_score = evaluate and has_speech(call.transcript) and not unchanged
    if not unchanged and (will_score or via != "otel"):  # a trace does not change what a conversation waits for
        _settle(call, will_score)
    if will_score:
        jobs.enqueue(db, "score_conversation", queue="slow" if via == "pull" else None, call_id=call.id, queueing_lock=f"score:{call.id}")
    if known is None:
        if via == "api" and (by is None or not by.intake_only):  # an Admin's recreation: traces may attach to it again
            db.execute(delete(DeletedConversation).where(DeletedConversation.project_id == project_id,
                                                         DeletedConversation.external_id_sha256 == _hashed(conv.external_id)))
        return IngestResult(call, "accepted", rejection)
    return IngestResult(call, "skipped" if same else "updated", rejection)


def _record_of(conv: Conversation) -> dict[str, Any]:
    """The legacy record that says what a conversation says."""
    turns = conversations.transcript_of_steps(conv.steps)
    rec: dict[str, Any] = {"external_id": conv.external_id, "transcript": turns, "latency": conv.latency}
    if conv.ended_at and conv.started_at:
        rec["duration_s"] = round((conv.ended_at - conv.started_at).total_seconds(), 3)
    elif turns and (turns[-1].get("end_time") or 0) > 0:
        rec["duration_s"] = turns[-1].get("end_time")
    for key, value in (("ended_reason", conv.end_reason), ("recording_url", conv.recording_url), ("customer_number", conv.customer_number),
                       ("metadata", conv.metadata), ("dynamic_variables", conv.dynamic_variables), ("call_started_at", conv.started_at)):
        if value:
            rec[key] = value
    return rec


INGEST_REFUSED = "An Ingest key cannot change this conversation. Send another external_id, or use an Admin key."


AGENT_KEPT = "The agent was not changed: moving a conversation to another agent needs an Admin key."


RECORDING_KEPT = "The audio was not stored: replacing a recording needs an Admin key."


def from_intake(db: Session, call: CallLog) -> bool:
    """Was this conversation sent through the intake API, and by nothing else since? Only such a one may an Ingest key
    send again. One stored before `intake` was recorded counts when only the intake API makes its source: not a platform's,
    which a sync makes too."""
    if call.environment in (CallEnvironment.UAT, CallEnvironment.SIMULATION, CallEnvironment.TEST):
        return False
    if call.intake is not None:
        return call.intake
    demo = (db.get_one(Project, call.project_id).settings or {}).get("demo")
    return call.source in registry.INTAKE_ONLY_SOURCES and not demo


def for_ingest_key(db: Session, call: CallLog) -> None:
    """Refuse a change by an Ingest key to a conversation that is not its kind, without saying what is stored."""
    if not from_intake(db, call):
        raise Conflict(INGEST_REFUSED)


def refuse_ingest_key(db: Session, project_id: int, external_id: str) -> None:
    """Refuse an Ingest key's transcript for an id that only a webhook or a sync wrote (contract §6.3)."""
    rows = db.scalars(select(CallLog).where(CallLog.project_id == project_id, CallLog.external_id == external_id)).all()
    if rows and not any(from_intake(db, r) for r in rows):
        raise Conflict(INGEST_REFUSED)


def merge_metadata(current: Optional[dict[str, Any]], incoming: Optional[dict[str, Any]]) -> dict[str, Any]:
    """A conversation's metadata after a sender's update: merged into what it has, not replacing it, and the sender
    cannot set SERVER_METADATA keys."""
    return {**(current or {}), **{k: v for k, v in (incoming or {}).items() if k not in SERVER_METADATA}}


def _existing(db: Session, project_id: int, source: str, external_id: Optional[str], *, source_hint: str = "",
              agent_id: Optional[int] = None) -> Optional[CallLog]:
    """The conversation a delivery from `source` belongs to (contract §2, decision 13).

    A platform has one conversation per external id of its own; it takes over one only OpenTelemetry has seen, and
    never another platform's, nor one a trace filed under another agent. OpenTelemetry attaches when there is no doubt: the platform or agent it names has the id,
    or only one conversation of the project does. Otherwise it keeps a conversation of its own."""
    if not external_id:
        return None
    rows = list(db.scalars(select(CallLog).where(CallLog.project_id == project_id, CallLog.external_id == external_id)
                           .order_by(CallLog.id)))
    own = next((r for r in rows if r.source == source), None)
    if not registry.enriches(source):
        return own or next((r for r in rows if registry.enriches(r.source) and r.agent_id in (None, agent_id)), None)
    if source_hint:
        return next((r for r in rows if r.source == source_hint), own)
    if agent_id is not None and len(named := [r for r in rows if r.agent_id == agent_id]) == 1:
        return named[0]
    return rows[0] if len(rows) == 1 else own


@contextmanager
def _busy() -> Iterator[None]:
    """A wait for another writer of the conversation that outlasted lock_timeout, or that Postgres ended to resolve a
    deadlock, is "try again", not a server error."""
    try:
        yield
    except OperationalError as exc:
        if getattr(exc.orig, "sqlstate", "") not in ("55P03", "40P01"):
            raise
        raise Busy("This conversation is being written by another request. Try again.") from exc


NO_WAIT = "ingest.no_wait"  # in `Session.info`: this session holds many conversations and waits for none of them


def lock(db: Session, project_id: int, external_id: str) -> None:
    """One writer at a time for one conversation, held until the transaction ends. Never await while holding it: the
    next request for this conversation waits here, and on the event loop it would stall the one that holds it."""
    key = func.hashtextextended(f"{project_id}:{external_id}", 0)
    if db.info.get(NO_WAIT):
        if not db.scalar(select(func.pg_try_advisory_xact_lock(key))):
            raise Busy("This conversation is being written by another request. Try again.")
        return
    db.execute(text("SET LOCAL lock_timeout = '5s'"))
    with _busy():
        db.execute(select(func.pg_advisory_xact_lock(key)))


def _hashed(external_id: str) -> str:
    return hashlib.sha256(external_id.encode()).hexdigest()


def _deleted(db: Session, project_id: int, source: str, external_id: str) -> bool:
    return db.scalar(select(DeletedConversation.id).where(DeletedConversation.project_id == project_id, DeletedConversation.source == source,
                                                          DeletedConversation.external_id_sha256 == _hashed(external_id)).limit(1)) is not None


def was_deleted(db: Session, project_id: int, external_id: str) -> bool:
    """A conversation of any source with this id was deleted."""
    return db.scalar(select(DeletedConversation.id).where(DeletedConversation.project_id == project_id,
                                                          DeletedConversation.external_id_sha256 == _hashed(external_id)).limit(1)) is not None


def _environment(value: str) -> CallEnvironment:
    """What a sender says. "test" is the server's alone (`_upsert(environment=...)`): it takes a conversation out of production."""
    return CallEnvironment(value) if value in set(CallEnvironment) - {CallEnvironment.TEST} else CallEnvironment.UNKNOWN


def _upsert(db: Session, project_id: int, agent_id: Optional[int], source: str, rec: dict[str, Any], *, by: Optional[Principal] = None,
            environment: Optional[CallEnvironment] = None) -> CallLog:
    """The adapter from a platform's or the intake API's record to `_write`. `by`: who sent it through the intake API;
    None for everything else (a sync, a webhook, the loop, the demo), after which an Ingest key can no longer change the
    conversation. `environment`: where a call this server placed belongs, whatever the record says."""
    rec = storable_record(rec)
    given = str(rec.get("external_id") or "")
    external_id = given or f"call-{uuid.uuid4()}"
    rec["external_id"] = external_id
    conv = Conversation(
        source_type=source, external_id=external_id[:200], external_id_source="provided" if given else "generated", agent_id=agent_id,
        environment=cast(Environment, _environment(str(rec.pop("environment", "") or "").strip().lower()).value if by is not None
                         else CallEnvironment.PRODUCTION.value),
        started_at=rec.get("call_started_at"), end_reason=rec.get("ended_reason"), recording_url=str(rec.get("recording_url") or ""),
        customer_number=rec.get("customer_number") or "", metadata=rec.get("metadata") or {},
        dynamic_variables=rec.get("dynamic_variables") or {}, latency=rec.get("latency") or {},
        steps=conversations.steps_of_transcript(rec.get("transcript") or []))
    return _write(db, project_id, agent_id, source, rec, conv, by=by, environment=environment)


def _storable_times(conv: Conversation, rec: dict[str, Any]) -> None:
    """Refuse a start or a length the analytics store cannot hold, before anything is written."""
    if (at := conv.started_at) is not None:
        at = at.replace(tzinfo=timezone.utc) if at.tzinfo is None else at
        if not analytics_store.FIRST_START <= at <= analytics_store.LAST_START:
            raise Invalid("started_at must be between 1970-01-01 and 2106-02-07")
    if (seconds := rec.get("duration_s")) is not None:
        if not (math.isfinite(float(seconds)) and 0 <= round(float(seconds) * 1000) <= analytics_store.MAX_DURATION_MS):
            raise Invalid("duration_s must be between 0 and 4294967")


def _platform_first(call: CallLog, made: Conversation, rec: dict[str, Any]) -> dict[str, Any]:
    """What a trace may change on a platform's conversation: only what is still empty (contract §6.3)."""
    rec = {**rec, "ended_reason": made.end_reason or "", "customer_number": made.customer_number, "latency": made.latency,
           "metadata": made.metadata, "dynamic_variables": made.dynamic_variables}
    held = {"recording_url": call.recording_url, "duration_s": call.duration_s, "call_started_at": call.call_started_at}
    return {k: v for k, v in rec.items() if not held.get(k)}


def _write(db: Session, project_id: int, agent_id: Optional[int], source: str, rec: dict[str, Any], conv: Conversation,
           *, by: Optional[Principal], environment: Optional[CallEnvironment] = None,
           problems: Optional[list[Rejection]] = None) -> CallLog:
    """The one writer of a conversation's content (contract §2, decision 4). Does not commit."""
    rec = storable_record(rec)
    _storable_times(conv, rec)
    external_id = conv.external_id
    lock(db, project_id, external_id)
    call = _existing(db, project_id, source, external_id, agent_id=agent_id)
    if call is not None:
        with _busy():
            db.refresh(call, with_for_update=True)
    elif _deleted(db, project_id, source, external_id):
        if by is None or by.intake_only:
            raise Conflict("This conversation was deleted")
        db.execute(delete(DeletedConversation).where(DeletedConversation.project_id == project_id, DeletedConversation.source == source,
DeletedConversation.external_id_sha256 == _hashed(external_id)))
    if call is not None and by is not None and by.intake_only:
        for_ingest_key(db, call)
        agent_id = call.agent_id or agent_id
        if recording_service._has_recording(call):
            rec = {k: v for k, v in rec.items() if k != "recording_url"}
    trace_on_platform = call is not None and registry.enriches(source) and not registry.enriches(call.source)
    if call is not None and trace_on_platform:  # a trace does not move a platform's conversation
        agent_id = call.agent_id or agent_id
    before = call.agent_id if call is not None else None
    held, named = call is not None, conversations.named_channel(call) if call is not None else None
    relinked = call is not None and bool(agent_id) and agent_id != call.agent_id
    incoming = [s for s in normalize_steps(conv).steps if s.kind != "span"]
    stored: list[Step] = []
    merged = incoming
    tags = conv.tags
    if call is not None:
        known = conversations.read_conversation(db, call)
        same_source = not trace_on_platform and (source == call.source or db.get(ConversationSource, (call.id, source)) is not None)
        made, unmerged = merge(known, conv, same_source=same_source)
        if problems is not None:
            problems.extend(unmerged)
        if trace_on_platform:
            rec, conv = _platform_first(call, made, rec), conv.model_copy(update={"agent_version": made.agent_version})
        stored = [s for s in known.steps if s.kind != "span"]
        merged = [s for s in normalize_steps(made).steps if s.kind != "span"]
        tags = made.tags
    if call is None:
        call = CallLog(project_id=project_id, source=source, external_id=external_id)
        db.add(call)
        call.intake = by is not None
        call.environment = _environment(conv.environment)
        call.channel = Channel(conv.channel)
        call.external_id_source = ExternalIdSource(conv.external_id_source)
        call.started_at = conv.started_at or utcnow()
        call.started_at_source = StartedAtSource.PROVIDED if conv.started_at else StartedAtSource.RECEIVED
        call.transcript = []
    else:
        if registry.enriches(call.source):  # a platform takes over a conversation only OpenTelemetry had seen, never the reverse
            call.source = source
        if by is None:
            call.intake = False
        if call.environment == CallEnvironment.UNKNOWN and conv.environment != CallEnvironment.UNKNOWN:
            call.environment = _environment(conv.environment)
    if environment is not None:
        call.environment = environment
    call.agent_id = agent_id or call.agent_id
    call.agent_version = conv.agent_version or call.agent_version
    call.tags = list(tags)
    call.last_ingested_at = utcnow()
    transcript: list[Any] = rec.get("transcript", [])
    if not _same_steps(merged, incoming):  # the merge kept some of what was stored
        transcript = call.transcript or [] if _same_steps(merged, stored) else conversations.transcript_of_steps(merged)
    if call.status == CallStatus.FAILED and transcript and transcript != (call.transcript or []):
        # a new transcript replaces what failed (e.g. a transcription that found no speech): the old error is stale
        call.status, call.error = CallStatus.RECEIVED, ""
    call.transcript = transcript
    if "duration_s" in rec:
        call.duration_s = rec["duration_s"]
    if "ended_reason" in rec:
        call.ended_reason = rec["ended_reason"]
    if "recording_url" in rec:
        url = str(rec["recording_url"] or "").strip()
        # only web links are kept: this value ends up in an audio player and a download link
        call.recording_url = url[:1000] if url.lower().startswith(("https://", "http://")) else ""
    if "customer_number" in rec:
        call.customer_number = rec["customer_number"] or ""
    # without provider timings, fall back to the gaps between caller and agent turns, but only when turns have real
    # end times: a turn that "ends" where it starts would make the gap the caller's speaking time
    timed = any(t.get("role") in ("caller", "agent") and t.get("end_time") is not None and (t.get("end_time") or 0) > (t.get("start_time") or 0)
                for t in transcript)
    call.latency = rec.get("latency") or (latency_stats(transcript) if timed else {})
    if "metadata" in rec:
        # merged, not replaced: a repeat must not drop what the server keeps here (loop state, a move's stash, the
        # transcription summary), and a move below must see it; the sender cannot set those keys
        call.call_metadata = merge_metadata(call.call_metadata, rec["metadata"])
    conversations.settle_channel(db, call, agent_before=before, renamed=held and conversations.named_channel(call) != named)
    if "dynamic_variables" in rec:
        call.dynamic_variables = rec["dynamic_variables"] or {}
    if "call_started_at" in rec:
        call.call_started_at = rec["call_started_at"]
    if rec.get("agent_snapshot"):  # a repeat that does not say keeps what an earlier one said
        call.agent_snapshot = rec["agent_snapshot"]
    context.pin(db, call, first=not held)  # a delivery about a stored conversation, a trace too, is not its first
    db.flush()
    conversations.publish(db, call, merged, fact=False)
    if conv.spans:
        analytics_store.write_spans(conversations.ref_of(call), conv.spans)
        conversations.mirror_spans(db, call, conv.spans)
    add_source(db, call.id, source)
    if relinked:  # a repeat that names another agent moves the conversation: its notes and spans follow
        call_link.agent_changed(db, call, before)
    conversations.write_fact(db, call, spans=conv.spans)
    return call


def publish_trace(db: Session, call: CallLog, transcript: list[TranscriptTurn], notes: list[InternalNote]) -> None:
    """Make what a conversation's spans say the visible version: the turns, the planner's and router's notes, and the
    retrievals kept."""
    call.transcript = transcript
    if object_session(call) is None:  # a row that is only being read
        return
    said: list[Step] = conversations.steps_of_transcript(transcript)
    kept = [s for s in conversations.stored_steps(db, call) if isinstance(s, Retrieval)] if call.content_version else []
    conversations.publish(db, call, sorted([*said, *notes, *kept], key=lambda s: s.start_ms or 0.0))


def add_source(db: Session, conversation_id: int, source: str) -> None:
    db.execute(pg_insert(ConversationSource).values(conversation_id=conversation_id, source=source)
               .on_conflict_do_update(index_elements=["conversation_id", "source"], set_={"last_seen_at": func.now()}))


def _same_steps(left: Sequence[Step], right: Sequence[Step]) -> bool:
    return [s.model_dump(mode="json") for s in left] == [s.model_dump(mode="json") for s in right]


REPLAY_AFTER = timedelta(minutes=5)
GIVE_UP_AFTER = timedelta(hours=24)
PUT_BACK = "put back by a re-parse at "  # the note of a payload reparse.run could not store then begins so: then the time; why
TO_SCORE = " to score"  # follows the time when that run had --score


def replay_unstored(db: Session, stop: Optional[threading.Event] = None) -> dict[str, int]:
    """Store what arrived and was never stored (the analytics store was down, or the server stopped): payloads still
    "received" after 5 minutes are parsed again, and those still there after 24 hours are marked failed. Commits each.
    `replayed`: tried; `stored`, `failed`: how they ended; `skipped`: left for later, or nothing to keep.
    Each conversation's scoring is queued in the commit that stores it: nothing else would score again one that had a
    verdict and now has new words. Once `stop` is set, no further payload is taken; the next run takes them."""
    from .. import raw_payloads, reparse

    counts = {"replayed": 0, "stored": 0, "failed": 0, "skipped": 0}
    now = utcnow()
    waiting = db.scalars(select(RawPayload.id).where(RawPayload.status == PayloadStatus.RECEIVED, RawPayload.received_at <= now - REPLAY_AFTER)
                         .order_by(RawPayload.received_at, RawPayload.id)).all()
    for row_id in waiting:
        if stop is not None and stop.is_set():
            break
        row = db.get(RawPayload, row_id, with_for_update=True)
        if row is None or row.status != PayloadStatus.RECEIVED:
            db.rollback()
            continue
        since, gave_up, score = row.received_at, "not stored within 24 hours of arriving", True
        if row.note.startswith(PUT_BACK):  # it may have arrived long ago: its 24 hours count from when it was put back
            at, _, reason = row.note.removeprefix(PUT_BACK).partition("; ")
            score = at.endswith(TO_SCORE)  # a re-parse without --score calls no model, also when this finishes it
            with suppress(ValueError):  # a time that cannot be read: count from its arrival
                since = datetime.fromisoformat(at.removesuffix(TO_SCORE)).astimezone(timezone.utc)
                gave_up = f"not stored within 24 hours of a re-parse putting it back ({reason})"
        if since <= now - GIVE_UP_AFTER:
            raw_payloads.ends(db, row, PayloadStatus.FAILED, gave_up)
            db.commit()
            counts["failed"] += 1
            continue
        counts["replayed"] += 1
        try:
            done = reparse._process(db, row, {"read": 0}, score, True)
            if done is None:  # a newer delivery of the conversation is stored
                done = (PayloadStatus.NOT_STORED, "a newer payload of this conversation is stored", [])
            status, note, to_score = done
            raw_payloads.ends(db, row, status, note)
            stored_calls = [db.get_one(CallLog, call_id) for call_id in to_score]
            for call in stored_calls:
                fetch_recording(call, db)  # before the scoring: both hold the conversation's lock, so a timing finds the audio
                _queue_scoring(db, call.id, row.format)
            db.commit()
        except (AnalyticsUnavailable, Busy, reparse.Unavailable):
            db.rollback()
            counts["skipped"] += 1
            continue
        except Exception as exc:  # noqa: BLE001 - this payload fails; the rest go on
            db.rollback()
            if (failed := db.get(RawPayload, row_id)) is not None:
                # the message may quote what was sent: only a rejection's reason is kept
                raw_payloads.ends(db, failed, PayloadStatus.FAILED, str(exc)[:2000] if isinstance(exc, reparse.Rejected) else type(exc).__name__)
                db.commit()
            counts["failed"] += 1
            continue
        counts["stored" if status == PayloadStatus.STORED else "failed" if status == PayloadStatus.FAILED else "skipped"] += 1
    return counts


def _queue_scoring(db: Session, call_id: int, format: str) -> None:
    """In the caller's transaction. A scoring of the conversation that waits already does for this one: it is locked, so
    that no worker takes it, and reads the old words, before the new ones are committed. Where the format gives no turn
    times the job takes them from the audio first (a paid call)."""
    retime: dict[str, Any] = {"retime": format} if registry.retimes(format) else {}
    while not jobs.enqueue(db, "score_conversation", call_id=call_id, **retime):
        if jobs.add_to_waiting(db, f"score:{call_id}", **retime):
            return
