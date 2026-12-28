# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ElevenLabs conversations brought in by Sync: their audio and real turn timings.

ElevenLabs lists a conversation as `done` before its audio is always ready, so the `has_audio` read at sync time can
be false for a conversation that has audio a minute later. Each synced call therefore tries to fetch its audio
whatever `has_audio` said, tries again after RETRY_DELAYS_S when ElevenLabs has none yet, and records why when it
never comes (`metadata.audio_error`). A later Sync tries again for known calls that still have no stored recording.

ElevenLabs gives each turn a whole-second start and no end, so once the audio is here its words are timed with
Scribe and matched to the turns (`align_turns`); the response latency comes from those times (`measured_latency`).
Timing runs before the first scoring; when the audio comes later, the code metrics that scored the call are run again.
"""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Literal, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from .services import conversations as conversation_store
from . import recording_store, stack
from .db import session_scope
from .integrations.elevenlabs import align_turns, speech_to_words
from .latency import measured_latency
from .models import Agent, CallLog, TranscriptTurn
from .recordings import audio_problem, empty_problem
from .simulation import SIMULATION

if TYPE_CHECKING:
    from .connectors.base import ParsedConversation
    from .services.ingest import IngestResult

log = logging.getLogger(__name__)

RETRY_DELAYS_S: tuple[float, ...] = (60, 300, 900)  # after the first attempt: about 1, 6 and 21 minutes after sync
NO_AUDIO = "ElevenLabs has no audio for this conversation"
CONCURRENCY = 4  # synced calls fetched (and, later, timed) at once

_in_flight: set[int] = set()
_gates: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}


def _gate() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    if loop not in _gates:
        _gates.clear()  # a semaphore belongs to one event loop; drop those of loops that are gone
        _gates[loop] = asyncio.Semaphore(CONCURRENCY)
    return _gates[loop]


def store_synced(db: Session, project_id: int, agent_id: Optional[int], said: "ParsedConversation | dict[str, Any]", evaluate: bool,
                 *, via: Literal["webhook", "sync", "internal"] = "internal", policy_version: Optional[int] = None) -> "IngestResult":
    """Store one conversation from Sync or the webhook and finish it in the background: audio, then scoring. `said`: the
    parsed conversation, or a record still to be masked. A result without a call: it was refused, and nothing is written."""
    from .connectors import records
    from .connectors.base import ParsedConversation, SourceConfig
    from .services import ingest as ingestion
    from .services import scoring

    if isinstance(said, dict):
        record = said
        parsed = records.one(lambda: record, source="elevenlabs", config=SourceConfig(agent_id=agent_id, environment="production"),
                             what="an ElevenLabs conversation")
        if parsed.report.rejected:
            return ingestion.IngestResult(None, "rejected", parsed.report.rejected[0])
        built = parsed.conversations[0]
        assert isinstance(built, ParsedConversation)  # records.one builds only these
        said = built
    result = ingestion.ingest_canonical(db, project_id, said.model_copy(update={"agent_id": agent_id}), via=via, by=None,
                                        policy_version=policy_version, evaluate=False)
    if (call := result.call) is None:
        db.rollback()
        return result
    ingestion._settle(call, evaluate)  # complete() scores it only when asked: otherwise it is stored, not scored
    db.commit()
    scoring._resuming.discard(call.id)
    _in_flight.add(call.id)
    scoring._spawn(complete(call.id, evaluate))
    return result


async def refresh_known(db: Session, project_id: int, conversation_ids: Sequence[str]) -> list[int]:
    """Known calls among these conversations that still have no stored recording, or a stored one with no audio in it
    (a tag-only MP3, as ElevenLabs gave for one real call): fetch their audio again, in the background. Returns their ids
    (none already being fetched). A stored recording is only read when it is small (`stored_problem(quick=True)`)."""
    from .services import recording as recording_service
    from .services import scoring

    if not conversation_ids:
        return []
    rows = db.execute(select(CallLog.id, CallLog.recording_path, CallLog.external_id, CallLog.recording_url, CallLog.call_metadata).where(
        CallLog.project_id == project_id, CallLog.source == "elevenlabs", CallLog.external_id.in_(conversation_ids),
    ).order_by(CallLog.id)).all()
    ids = []
    for call_id, path, external_id, url, meta in rows:
        if call_id in _in_flight or recording_store.elsewhere(path or ""):
            continue
        if path and not await recording_service.provider_copy("elevenlabs", external_id, url, meta, path):
            continue  # a user's upload: never replaced
        try:
            if path and await recording_store.stored_problem(path, quick=True) == "":
                continue  # has its audio
        except Exception:  # noqa: BLE001 - storage unreachable: leave it for the next Sync
            log.warning("could not check the stored recording of call %s", call_id, exc_info=True)
            continue
        ids.append(call_id)
    for call_id in ids:
        _in_flight.add(call_id)
        scoring._spawn(complete(call_id, evaluate=False, rescore=True))
    return ids


def _set_audio(call_id: int, has_audio: Optional[bool], error: Optional[str]) -> None:
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None:
            return
        meta = dict(call.call_metadata or {})
        if has_audio is not None:
            meta["has_audio"] = has_audio
        if error:
            meta["audio_error"] = error
        else:
            meta.pop("audio_error", None)
        call.call_metadata = meta  # a new dict, so the JSON column is saved


async def fetch_audio(call_id: int) -> tuple[bool, str]:
    """(True, "") once the call's audio is in the recording store; (False, why) when ElevenLabs has none (yet)."""
    from . import recordings
    from .services import recording as recording_service

    try:
        await recording_service._fetch_recording(call_id)
    except recording_store.ElsewhereError:  # already stored, in a bucket this server cannot read: leave it be
        return True, ""
    except recordings.RecordingError as exc:
        return False, str(exc)
    except Exception as exc:  # noqa: BLE001 - a network or storage failure: tried again later
        return False, f"{type(exc).__name__}: {exc}"
    _set_audio(call_id, True, None)
    return True, ""


SPOKEN = ("agent", "caller")


def _has_timings(transcript: list[TranscriptTurn]) -> bool:
    return any(isinstance(t, dict) and t.get("role") in SPOKEN and t.get("end_time") is not None
               and (t.get("end_time") or 0) > (t.get("start_time") or 0) for t in transcript or [])


async def add_timings(call_id: int) -> bool:
    """Time the turns of a synced ElevenLabs call from its stored audio and store the latency they give. True when the
    call's timings changed. A simulated check keeps its result as scored (a replay's timing is not applicable);
    a call with timings already, no stored audio or no ElevenLabs key is left alone. Never raises."""
    from .services import recording as recording_service

    try:
        with session_scope() as db:
            call = db.get(CallLog, call_id)
            if call is None or call.source != "elevenlabs" or call.environment == SIMULATION:
                return False
            if not call.recording_path or _has_timings(conversation_store.mirrored(call)) or (call.call_metadata or {}).get("timings"):
                return False  # nothing to time from, or timed already (a call is sent to Scribe once)
            agent = db.get(Agent, call.agent_id) if call.agent_id else None
            secret = stack.get_secret(db, call.project_id, "elevenlabs", agent.credential_id if agent else None)
            if not secret:
                return False
            uri, transcript, key = call.recording_path, conversation_store.mirrored(call), secret.value
            # the platform's audio is held to the strict check; a user's upload only to "not empty"
            origin = recording_service.recording_origin(call.source, call.external_id, call.recording_url, call.call_metadata)
            check = audio_problem if origin == "provider" else empty_problem  # a legacy file: only "not empty"
        audio = await recording_store.read(uri)
        if problem := check(audio):  # never send a file with no sound in it to Scribe
            log.warning("not timing ElevenLabs conversation %s: its stored recording holds no audio (%s)", call_id, problem)
            return False
        words = await speech_to_words(key, audio, uri.rsplit("/", 1)[-1])
        timed, aligned, spoken = await asyncio.to_thread(align_turns, transcript, words)
    except Exception:  # noqa: BLE001 - the call keeps no latency, as before; logged for the operator
        log.exception("Timing ElevenLabs conversation %s from its audio failed", call_id)
        return False
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None or conversation_store.mirrored(call) != transcript:
            return False  # replaced meanwhile
        conversation_store.rewrite_mirror(call, timed)
        # half the turns or more must be found in the audio for the figures to describe the call
        call.latency = measured_latency(timed) if aligned and 2 * aligned >= spoken else {}
        call.call_metadata = {**(call.call_metadata or {}), "timings": {"source": "audio", "aligned_turns": aligned, "spoken_turns": spoken}}
        return bool(aligned)


async def rescore_code_metrics(call_id: int) -> Optional[tuple[Optional[bool], Optional[bool]]]:
    """Run again the code metrics that already scored this call (free: no model calls; LLM-judge scores are left as
    they are) and refresh the verdict. (verdict before, after), or None when no code metric had scored it."""
    from .eval.engine import evaluate_call
    from .latency_backfill import _code_metric_ids

    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None:
            return None
        metric_ids, before = _code_metric_ids(db, call), call.success
    if not metric_ids:
        return None
    return before, await evaluate_call(call_id, only_ids=metric_ids)


async def _attempt(call_id: int) -> tuple[bool, bool, str]:
    """(audio here, timings changed, why not)."""
    async with _gate():
        got, why = await fetch_audio(call_id)
        return got, got and await add_timings(call_id), why


async def resume(call_id: int) -> None:
    """`complete` for a call that a restart cut off before its scoring. Returns once it is scored; the audio, when
    ElevenLabs has none yet, is tried for again in the background."""
    from .services import scoring

    got = call_id in _in_flight  # a Sync is fetching the audio already
    if not got:
        _in_flight.add(call_id)
        try:
            got, _, _ = await _attempt(call_id)
        finally:
            _in_flight.discard(call_id)
    await scoring._score_and_alert(call_id)
    if not got and call_id not in _in_flight:
        _in_flight.add(call_id)
        scoring._spawn(complete(call_id, evaluate=False, rescore=True))


async def complete(call_id: int, evaluate: bool, rescore: bool = False) -> None:
    """Fetch the audio of a synced call, score it when asked, and keep trying for the audio when ElevenLabs has
    none yet. Never raises: it runs in the background."""
    from .services import scoring

    try:
        got, timed, why = await _attempt(call_id)
        if evaluate:
            await scoring._score_and_alert(call_id)
        elif timed and rescore:
            await rescore_code_metrics(call_id)
        for delay in RETRY_DELAYS_S if not got else ():
            await asyncio.sleep(delay)
            got, timed, why = await _attempt(call_id)
            if got:
                if timed:  # scored without timings: the latency metrics measure now
                    await rescore_code_metrics(call_id)
                break
        if not got:
            _set_audio(call_id, False, f"{NO_AUDIO} ({why})" if why else NO_AUDIO)
    except Exception:  # noqa: BLE001
        log.exception("Finishing ElevenLabs conversation %s failed", call_id)
    finally:
        _in_flight.discard(call_id)
