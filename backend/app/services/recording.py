# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Recordings: where one comes from, bringing it here, and transcribing it."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from .. import (
    audio_channels,
    intake_mask,
    raw_payloads,
    recording_store,
    recordings,
    stack,
)
from ..db import session_scope
from ..connectors import registry
from ..integrations import bolna, deepgram, sarvam
from ..integrations.elevenlabs import (
    speech_to_text,
    speech_to_text_stereo,
)
from ..latency import latency_stats
from ..models import Agent, CallLog
from ..transcript import has_speech
from ..enums import CallStatus
from . import conversations
from . import ingest as ingestion
from . import jobs, scoring

log = logging.getLogger(__name__)


def _can_transcribe(db: Session, project_id: int) -> bool:
    """The project has a key to transcribe with: ElevenLabs (Scribe), or else Deepgram."""
    return bool({"elevenlabs", "deepgram"} & stack.available_providers(db, project_id))


# Which channel of a stereo recording is the agent (the upload's `agent_channel`); "auto" lets transcription decide.
AGENT_CHANNELS = {"auto": None, "left": 0, "right": 1}


def _set_agent_channel(call: CallLog, channel: Optional[int], source: str = "") -> None:
    """Record which channel of the call's stereo recording is the agent (metadata `agent_channel`, left or right, and
    `agent_channel_source`: "user", "auto:speaks_first" or "auto:bare_greeting"), or (None) clear it. Only ever set
    for a recording that is really stereo, so the player never maps lanes by a choice that did not apply."""
    meta = {k: v for k, v in (call.call_metadata or {}).items() if k not in ("agent_channel", "agent_channel_source")}
    if channel is not None:
        meta.update(agent_channel="left" if channel == 0 else "right", agent_channel_source=source)
    call.call_metadata = meta


def _stereo_choice(data: bytes, choice: str) -> Optional[int]:
    """The uploader's left/right when the file has distinct channels; None otherwise (auto, mono, unreadable)."""
    channel = AGENT_CHANNELS[choice]
    return channel if channel is not None and audio_channels.distinct_channels(data) >= 2 else None


async def _transcribe(api_key: str, audio: bytes, filename: str, agent_channel: Optional[int],
                      debug: Optional[dict[str, Any]] = None) -> tuple[list[dict[str, Any]], Optional[int], str]:
    """Turns from Scribe, and the agent's channel and how it was chosen when the recording has one speaker per channel
   ; (turns, None, "") otherwise.

    A recording with two or more distinct channels is transcribed channel by channel; anything else (mono, a format
    whose channels are not read, or one mix on both channels) goes through the diarized single-channel request, which
    fills `debug` with its summary (counts and timings, no text).
    """
    if audio_channels.distinct_channels(audio) >= 2:
        stereo = await speech_to_text_stereo(api_key, audio, filename, agent_channel)
        if stereo is not None:
            return stereo
    return await speech_to_text(api_key, audio, filename, debug=debug), None, ""


async def _transcribe_deepgram(api_key: str, audio: bytes, agent_channel: Optional[int]) -> tuple[list[dict[str, Any]], Optional[int], str]:
    """`_transcribe` with Deepgram."""
    if audio_channels.distinct_channels(audio) >= 2:
        return await deepgram.transcribe_stereo(api_key, audio, agent_channel)
    return await deepgram.transcribe_mono(api_key, audio), None, ""


class _Unusable(RuntimeError):
    """Another attempt would end the same way."""


async def transcribe(call_id: int, evaluate: bool, agent_channel: Optional[int] = None) -> None:
    """The `transcribe` job: a recording's transcript from ElevenLabs Scribe, or Deepgram when the project has only that
    key, and then its scoring. A recording still only at its link (a pulled call) is brought here first.

    A transcript that arrives while this runs wins. What another attempt may solve is raised; anything else marks the call
    failed with the error. A stereo recording's agent channel is kept in the metadata (`_set_agent_channel`), which the
    player maps its lanes by; only when the stereo transcription was used.
    """
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None or has_speech(call.transcript):  # deleted right after the upload, or done already
            return
        uri, project_id, link = call.recording_path, call.project_id, call.recording_url
        elevenlabs = stack.get_secret(db, call.project_id, "elevenlabs")
        fallback = None if elevenlabs else stack.get_secret(db, call.project_id, "deepgram")
    debug: dict = {}
    try:
        if not elevenlabs and not fallback:
            raise _Unusable("the project has no ElevenLabs or Deepgram key")
        if not uri and link:
            uri = await _fetch_recording(call_id)
        try:
            audio = await recording_store.read(uri)
        except FileNotFoundError:
            raise _Unusable("the recording is missing") from None
        # never pay Scribe for an empty file; anything else the user sent is transcribed as it is (no format heuristics)
        if problem := recordings.empty_problem(audio):
            raise _Unusable(f"the recording holds no audio: {problem}")
        if elevenlabs:
            turns, agent_channel, source = await _transcribe(elevenlabs.value, audio, uri.rsplit("/", 1)[-1], agent_channel, debug)
        else:
            assert fallback is not None
            turns, agent_channel, source = await _transcribe_deepgram(fallback.value, audio, agent_channel)
        error = "" if turns else "Transcription found no speech in the recording"
    except _Unusable as exc:
        turns, error, agent_channel, source = [], f"{TRANSCRIPTION_FAILED}: {exc}", None, ""
    try:
        turns = await intake_mask.mask_turns_async(project_id, turns)
    except intake_mask.MaskingQuarantinedError:
        turns, error = [], "Masking failed: the transcript was not stored"
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None or has_speech(call.transcript):
            return
        # system and tool turns stored earlier stay, beside what was said
        conversations.set_transcript(db, call, sorted([*call.transcript, *turns], key=lambda t: t.get("start_time") or 0.0) if call.transcript else turns)
        call.status, call.error = (CallStatus.FAILED, error) if error else (CallStatus.RECEIVED if evaluate else ingestion.STORED, "")
        _set_agent_channel(call, agent_channel if turns else None, source)
        # what Scribe gave for a mono recording (counts per speaker, timings, settings, fallback), no text
        meta = {k: v for k, v in (call.call_metadata or {}).items() if k != "stt_debug"}
        call.call_metadata = {**meta, "stt_debug": debug} if debug else meta
        if turns:
            call.latency = latency_stats(turns)
            call.duration_s = call.duration_s or turns[-1]["end_time"]
            if evaluate:
                scoring.ask(db, call_id)


TRANSCRIPTION_FAILED = "Transcription failed"  # the page tells a failed transcription from a failed scoring by these words


def transcription_stopped(call_id: int, reason: str, again: bool) -> None:
    if again:
        return
    with session_scope() as db:
        db.execute(update(CallLog).where(CallLog.id == call_id, CallLog.status == CallStatus.TRANSCRIBING)
                   .values(status=CallStatus.FAILED, error=f"{TRANSCRIPTION_FAILED}: {reason}"))


async def _transcribe_and_score(call_id: int, evaluate: bool, agent_channel: Optional[int] = None) -> None:
    """For routers/calls_intake.py, which starts it with scoring._spawn."""
    with session_scope() as db:
        jobs.enqueue(db, "transcribe", call_id=call_id, evaluate=evaluate, agent_channel=agent_channel)


_warned_elsewhere = False


def _kept_elsewhere(uri: str) -> bool:
    """A recording in a bucket that this server cannot read (no RECORDINGS_BUCKET, or another one): left alone, logged once."""
    global _warned_elsewhere
    reason = recording_store.elsewhere(uri)
    if reason and not _warned_elsewhere:
        _warned_elsewhere = True
        log.warning("not fetching recordings stored in a bucket this server is not set up for: %s", reason)
    return bool(reason)


def _has_recording(call: CallLog) -> bool:
    """From the row alone (no storage lookup per row, so the list stays cheap): a stored copy, a platform link, or
    ElevenLabs audio. A stored copy that turns out to be missing is fetched again when played; GET /calls/{id} also
    checks that a stored copy exists (`_stored_missing`)."""
    if call.recording_path:
        return True
    return bool(call.recording_url) or (registry.audio_by_id(call.source) and bool((call.call_metadata or {}).get("has_audio")))


def _stored_missing(call: CallLog) -> bool:
    """The row points at a stored recording that is gone, and the platform cannot give it again. One existence
    check (a file stat, or one bucket metadata request), so only for a single conversation, never for the list. A
    recording in a bucket this server is not set up for, or a store that cannot be reached, is not called missing."""
    uri = call.recording_path
    refetchable = bool(call.recording_url) or (registry.audio_by_id(call.source) and bool((call.call_metadata or {}).get("has_audio")))
    if not uri or refetchable or recording_store.elsewhere(uri):
        return False
    try:
        return not recording_store.exists(uri)
    except Exception:  # noqa: BLE001 - storage unreachable: the player says why
        return False


def _lock_recording(db: Session, call_id: int) -> str:
    """The row's recording_path as committed now, with the row locked until this session commits: what a replace
    deletes afterwards is exactly what it replaced, even if `_fetch_recording` committed in between. Commit without
    awaiting anything in between: sessions here are synchronous, so a lock held across an await could stall the loop."""
    return db.scalar(select(CallLog.recording_path).where(CallLog.id == call_id).with_for_update()) or ""


async def _commit_recording(db: Session, call: CallLog, new_uri: str, *let_go: str) -> None:
    """Commit a row that now points at `new_uri`. The new object is written before this and what is `let_go` deleted only
    after it, so a failed commit leaves the row on the old recording and no orphan behind. The addresses are committed with it:
    what cannot be deleted now is tried again every night."""
    left: list[int] = []
    try:
        for uri in {*let_go} - {"", new_uri}:
            left += raw_payloads.forget_recordings(db, call.project_id, {call.id: uri})
        db.commit()
    except BaseException:
        db.rollback()  # the row is let go before anything is awaited
        if new_uri:
            await recording_store.aremove(new_uri)
        raise
    await asyncio.to_thread(raw_payloads.purge, left)


def recording_origin(source: str, external_id: str, recording_url: str, meta: Optional[dict[str, Any]]) -> str:
    """Where the stored recording came from: "provider" (the platform's copy, which it can give again), "upload" (the
    user's own file), or "legacy" (stored before metadata.recording_source existed, on an ElevenLabs conversation
    marked has_audio: the audio fetch wrote those, but so could POST /calls/{id}/recording, so `provider_copy` reads
    the file to decide). Every other call stored before recording_source existed is taken for an upload."""
    meta = meta or {}
    refetchable = (registry.audio_by_id(source) and bool(external_id)) or bool(recording_url)
    kind = meta.get("recording_source")
    if kind:
        return "provider" if kind == "provider" and refetchable else "upload"
    return "legacy" if registry.audio_by_id(source) and bool(external_id) and meta.get("has_audio") is True else "upload"


async def provider_copy(source: str, external_id: str, recording_url: str, meta: Optional[dict[str, Any]], uri: str) -> bool:
    """The stored recording is the platform's and the platform can give it again, so one with no audio in it may be
    discarded and fetched again. A user's upload never is. A legacy file counts as the platform's only when it is
    empty (under MIN_AUDIO_BYTES after any tag, as one real call's 45 bytes): a user's old upload has content."""
    origin = recording_origin(source, external_id, recording_url, meta)
    if origin == "legacy":
        return bool(uri) and await recording_store.stored_empty(uri)
    return origin == "provider"


def _set_recording_source(call: CallLog, kind: str) -> None:
    call.call_metadata = {**(call.call_metadata or {}), "recording_source": kind}


async def _discard_recording(call_id: int, uri: str) -> bool:
    """Forget a stored recording that holds no audio: the row stops pointing at it (only if it still does), timings
    taken from it are dropped so the real audio is timed, and the object is deleted. True when it was discarded."""
    with session_scope() as db:
        row = db.scalars(select(CallLog).where(CallLog.id == call_id).with_for_update()).first()
        if row is None or row.recording_path != uri:
            return False
        row.recording_path = ""
        meta = dict(row.call_metadata or {})
        if (meta.get("timings") or {}).get("source") == "audio":
            meta.pop("timings")
        row.call_metadata = meta
        left = raw_payloads.forget_recordings(db, row.project_id, {call_id: uri})
    await asyncio.to_thread(raw_payloads.purge, left)
    return True


async def _fetch_recording(call_id: int) -> str:
    """Bring the platform's recording into the recording store. Returns its URI, or raises RecordingError
    (ElsewhereError for a bucket row this server cannot read: it is neither fetched again nor rewritten).

    A stored copy that holds no audio (a provider once answered with only an MP3 tag) is discarded and fetched again
    when the platform can give it again; a download with no audio in it raises RecordingError, as "no audio yet"."""
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None:
            raise recordings.RecordingError("This conversation no longer exists")
        current, project_id = call.recording_path, call.project_id
        origin = (call.source, call.external_id, call.recording_url, dict(call.call_metadata or {}))
    if reason := recording_store.elsewhere(current):
        raise recording_store.ElsewhereError(reason)
    if current:
        provider = await provider_copy(*origin, current)
        # checked from its size (and the first bytes of a small file), so a repeat delivery costs no download. An
        # upload is the user's own file: kept as it is whatever it holds; only a missing one is fetched again
        problem = await recording_store.stored_problem(current, quick=True)
        if problem == "" or (problem is not None and not provider):
            return current
        if problem:
            log.warning("stored recording of call %s holds no audio (%s): fetching it again", call_id, problem)
            await _discard_recording(call_id, current)
            current = ""
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None:
            raise recordings.RecordingError("This conversation no longer exists")
        agent = db.get(Agent, call.agent_id) if call.agent_id else None
        url, headers = call.recording_url, None
        if by_id := registry.audio_request(db, call.source, call.project_id, agent.credential_id if agent else None, call.external_id):
            url, headers = by_id
        elif url and sarvam.sends_key(url):
            secret = stack.get_secret(db, call.project_id, "sarvam_agents", agent.credential_id if agent else None)
            if not secret:
                raise recordings.RecordingError("Add a Sarvam Voice Agents key under Settings → Credentials to fetch this recording")
            headers = {"X-API-Key": secret.value}
        elif url and bolna.sends_key(url):
            secret = stack.get_secret(db, call.project_id, "bolna", agent.credential_id if agent else None)
            headers = {"Authorization": f"Bearer {secret.value}"} if secret else None
    if not url:
        raise recordings.RecordingError("This conversation has no recording")
    data = await recordings.download(url, headers)
    if problem := recordings.audio_problem(data):
        raise recordings.RecordingError(f"The platform's recording holds no audio: {problem}")
    new_uri = await recording_store.put(project_id, call_id, data)
    left: list[int] = []
    try:  # compare and swap: replace only the path read above (or an emptied one), under a row lock
        with session_scope() as db:
            row = db.scalars(select(CallLog).where(CallLog.id == call_id).with_for_update()).first()
            if row is None:
                raise recordings.RecordingError("This conversation no longer exists")
            now = row.recording_path
            if now in (current, ""):
                row.recording_path = new_uri
                _set_recording_source(row, "provider")
                if now and now != new_uri:  # exactly the path we replaced
                    left = raw_payloads.forget_recordings(db, project_id, {call_id: now})
    except BaseException:
        await recording_store.aremove(new_uri)
        raise
    if now not in (current, ""):  # another upload or fetch landed meanwhile: keep it, drop ours
        await recording_store.aremove(new_uri)
        return now
    await asyncio.to_thread(raw_payloads.purge, left)
    return new_uri


async def fetch(call_id: int) -> None:
    """The `fetch_recording` job. The player fetches again on demand and shows why it cannot, so a recording in a bucket
    this server cannot read, or a conversation that is gone, needs no other attempt."""
    with session_scope() as db:
        if db.get(CallLog, call_id) is None:
            return
    try:
        await _fetch_recording(call_id)
    except recording_store.ElsewhereError:
        pass


class NoAudioYet(RuntimeError):
    """ElevenLabs gives a conversation's audio some minutes after it ended."""


async def finish_elevenlabs(call_id: int, *, last: bool) -> None:
    """The `finish_elevenlabs` job, for a synced conversation: its audio, the times of its turns, then its scoring. When
    there is no audio yet it is scored without, and the metrics that read times run again once the audio is here."""
    from .. import elevenlabs_import

    got, timed, why = await elevenlabs_import._attempt(call_id)
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.id == call_id).with_for_update()).first()
        if call is None:
            return
        waiting = call.status in (CallStatus.RECEIVED, CallStatus.EVALUATING)
        if waiting:
            scoring.ask(db, call_id)
    if timed and not waiting:
        await elevenlabs_import.rescore_code_metrics(call_id)
    if got:
        return
    if not last:
        raise NoAudioYet(why or elevenlabs_import.NO_AUDIO)
    elevenlabs_import._set_audio(call_id, False, f"{elevenlabs_import.NO_AUDIO} ({why})" if why else elevenlabs_import.NO_AUDIO)


def _spawn_recording_fetch(call_id: int) -> None:
    """For services/ingest.py, which has committed by now."""
    with session_scope() as db:
        jobs.enqueue(db, "fetch_recording", call_id=call_id)


async def _locate(uri: str) -> tuple[Optional[str], int]:
    """(a file on this machine, 0) when one holds the recording (local store, the bucket's cache), else (None,
    size) to stream from the bucket. FileNotFoundError when it is missing."""
    if not uri:
        raise FileNotFoundError(uri)
    path = await recording_store.local_file(uri)
    if path is not None:
        return str(path), 0
    size = await recording_store.size(uri)
    if size is None:
        raise FileNotFoundError(uri)
    return None, size
