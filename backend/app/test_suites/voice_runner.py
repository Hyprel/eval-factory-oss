# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""One test conversation as a simulated phone call: the chat
target with a voice around it, the simulated customer given only what it heard, and the checks only a call has."""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Optional, cast

from pydantic import JsonValue

from .. import intake_mask, recording_store, stack
from ..db import session_scope
from ..eval import audio_judge
from ..models import CallLog, TestCheck, VoiceMarker, VoiceRecord, VoiceTurnRecord
from ..providers.llm import LLMConfig
from ..transcript import tool_call, tool_result
from ..services import recording as recording_service
from ..services.test_suites import DEFAULT_VOICE
from ..voice_sim import audio
from ..voice_sim.session import Answer, CallerMove, ChatVoiceTarget, Conditions, Heard, VoiceSessionResult, VoiceTurn, run_session
from ..voice_sim.speech import CartesiaTTS, DeepgramSTT, DeepgramTTS, LocalSTT, LocalTTS, Speech, SpeechError, STTProvider, Transcript, TTSProvider
from . import target as chat
from . import voice_eval
from .conversation import DEFAULT_BEHAVIOR, Customer, Talk, agent_ends, masked_with

log = logging.getLogger(__name__)

PHONE = "This is a phone call: speak in short, spoken sentences."
BARGE_IN_MS = 1200
DEAD_AIR_MS = 3000
CARTESIA_VOICES = {"kavita": CartesiaTTS.KAVITA, "vikas": CartesiaTTS.VIKAS}
THALIA, ARCAS = "aura-2-thalia-en", "aura-2-arcas-en"
NOISE: dict[str, tuple[audio.NoiseKind, float]] = {"cafe_20db": ("cafe", 20.0), "mumbai_traffic_12db": ("traffic", 12.0)}


@dataclass
class Call:
    """A call that was made: what the session recorded, and what the bot did on it."""

    result: VoiceSessionResult
    tool_calls: list[dict[str, Any]]
    offline: bool

    @property
    def error(self) -> str:
        return (self.result.error or "The call failed") if self.result.ended == "error" else ""


@dataclass
class _Audible(TTSProvider):
    """A voice that must be heard: words that come back as silence are the provider's failure, not an agent or a caller
    who said nothing."""

    tts: TTSProvider

    async def synthesize(self, text: str, language: str = "en-IN") -> Speech:
        speech = await self.tts.synthesize(text, language)
        if not len(audio.trim_silence(audio.read_wav(speech.wav))):
            raise SpeechError(f"{speech.provider} answered with silence instead of speech")
        return speech


@dataclass
class _Written(STTProvider):
    """What writes the caller down. It is given speech only, so no words back is its failure: the agent was never told."""

    stt: STTProvider

    async def transcribe(self, wav: bytes, language: str = "en-IN") -> Transcript:
        said = await self.stt.transcribe(wav, language)
        if not said.text.strip():
            raise SpeechError(f"{said.provider} wrote down no words of what the caller said")
        return said


class _Bot(ChatVoiceTarget):
    """The chat target with a voice, keeping each answer: the customer needs its tool calls as the call goes."""

    def __init__(self, target: Mapping[str, Any], secret: Optional[chat.Secret], *, stt: STTProvider, tts: TTSProvider,
                 variables: Mapping[str, str]) -> None:
        super().__init__(target, secret, stt=stt, tts=tts, variables=variables)
        self.answers: list[Answer] = []

    async def reply(self, heard: Heard) -> Optional[Answer]:
        answer = await super().reply(heard)
        if answer is not None:
            self.answers.append(answer)
        return answer


PRESSED = "[pressed "


def _caller_words(turn: VoiceTurn) -> str:
    """What the caller said and pressed, as the transcript has it."""
    return " ".join(filter(None, (turn.content, f"{PRESSED}{turn.dtmf_digits}]" if turn.dtmf_digits else "")))


def _said_and_pressed(words: str) -> tuple[str, str]:
    """`_caller_words` taken apart again, masked. The keys are hidden when the mask took in what marks them."""
    said, marked, keys = words.rpartition(PRESSED)
    return (said.removesuffix(" "), keys.removesuffix("]")) if marked else (words, "[hidden]")


class _Caller:
    """The simulated customer on the phone: what it hears goes into `talk`, and what it says and presses comes out."""

    def __init__(self, customer: Customer, bot: _Bot, talk: Talk, case: Mapping[str, Any], keys: list[str]) -> None:
        self.customer, self.bot, self.talk, self.case, self.keys = customer, bot, talk, case, keys
        self.heard = 0  # turns of the call already in `talk`
        self.replies = 0
        self.finished = False  # the customer has no more to say
        self.hung_up = False  # what the agent said or did ended the call

    def hear(self, turns: Sequence[VoiceTurn]) -> None:
        """What happened since the last time, as the caller heard it."""
        for turn in turns[self.heard:]:
            start, end = turn.start_ms / 1000, turn.end_ms / 1000
            if turn.role == "caller":
                self.talk.turns.append({"role": "caller", "content": _caller_words(turn), "start_time": start, "end_time": end})
                self.talk.sent += 1
                continue
            answer = self.bot.answers[self.replies]
            self.replies += 1
            self.talk.latencies_ms.append(answer.timings_ms["target"])
            for i, call in enumerate(answer.tool_calls):
                call_id = f"{self.talk.sent}-{i}"
                self.talk.turns.append({**tool_call(call["name"], call.get("arguments") or {}, call_id, start)})
                if call.get("output") is not None:
                    self.talk.turns.append({**tool_result(call["output"], call_id, start, call["name"])})
            words = (turn.heard_content or "").strip()
            if words:
                self.talk.turns.append({"role": "agent", "content": words, "start_time": start, "end_time": end})
            over = agent_ends(self.case, words, [str(call["name"]) for call in answer.tool_calls])
            if over:
                self.talk.ended, self.hung_up = over, True
        self.heard = len(turns)

    async def next(self, turns: Sequence[VoiceTurn]) -> Optional[CallerMove]:
        self.hear(turns)
        if self.hung_up:
            return None
        words = None
        if not self.finished:
            words = await self.customer.next(self.talk)
            self.finished = words is None
        keys = self.keys.pop(0) if self.keys and self.talk.sent else ""  # from the second turn on
        if words is None:
            # keys left when the customer's own business is done are pressed without words
            return CallerMove("", keys) if keys and self.talk.ended in ("goal_settled", "script_done") else None
        return CallerMove(words, keys)


async def _speech(project_id: int, voice: Mapping[str, Any], language: str, offline: bool) -> tuple[TTSProvider, TTSProvider, STTProvider]:
    """(the caller's voice, the agent's, what writes the caller down). Keys are decrypted here, for this call only."""
    tones = LocalTTS(engine="stub"), LocalTTS(engine="stub"), LocalSTT()
    if offline:
        return tones
    with session_scope() as db:
        cartesia, deepgram = (found.value if (found := stack.get_secret(db, project_id, name)) else "" for name in ("cartesia", "deepgram"))
    # a keyed provider with no key fails at its first word: it is never swapped for another
    if voice["provider"] == "cartesia":
        other = next(name for name in CARTESIA_VOICES if name != voice["voice"])
        return (CartesiaTTS(cartesia, voice=CARTESIA_VOICES[voice["voice"]], speed=voice["pace"]),
                CartesiaTTS(cartesia, voice=CARTESIA_VOICES[other]), DeepgramSTT(deepgram))
    if voice["provider"] == "deepgram":
        return DeepgramTTS(deepgram, voice=THALIA, speed=voice["pace"]), DeepgramTTS(deepgram, voice=ARCAS), DeepgramSTT(deepgram)
    local = LocalTTS(engine="macos")
    if deepgram and await local.has_voice(language):
        return local, local, DeepgramSTT(deepgram)
    return tones


async def play(talk: Talk, *, project_id: int, cfg: LLMConfig, case: Mapping[str, Any], target: Mapping[str, Any],
               secret: Optional[chat.Secret], offline: bool) -> Call:
    """One call. `talk` is filled as it goes; a bot, speech or model failure is in the Call, with what was recorded."""
    persona = case["persona"] or {}
    voice = persona.get("voice_config") or DEFAULT_VOICE
    triggers = case.get("voice_triggers") or {}
    caller_tts, agent_tts, stt = await _speech(project_id, voice, case["language"], offline)
    on_phone = {**case, "persona": {**persona, "behavior": f"{persona.get('behavior') or DEFAULT_BEHAVIOR}\n{PHONE}"}}
    bot = _Bot(target, secret, stt=_Written(stt), tts=_Audible(agent_tts), variables=(case["profile"] or {}).get("main_agent_variables", {}))
    # dtmf is cut after each "#": one group is pressed per turn
    caller = _Caller(Customer(cfg, on_phone), bot, talk, case, re.findall(r"[^#]*#|[^#]+", triggers.get("dtmf") or ""))
    noise, snr_db = NOISE.get(voice["noise"], (None, 0.0))
    silence = triggers.get("silence_ms")
    conditions = Conditions(noise=noise, snr_db=snr_db, phone_line=voice["phone_line_8khz"],
                            interrupt_ms={2: BARGE_IN_MS, 3: BARGE_IN_MS} if triggers.get("barge_in") else {},
                            silence_ms={2: silence} if silence else {})
    result = await run_session(caller, bot, _Audible(caller_tts), language=case["language"], conditions=conditions, max_turns=case["max_turns"])
    caller.hear(result.turns)
    talk.ended = "error" if result.ended == "error" else talk.ended or result.ended
    return Call(result, [call for answer in bot.answers for call in answer.tool_calls], offline)


# what is kept


async def _keep_recording(project_id: int, call_id: int, wav: bytes) -> Optional[str]:
    """The address the recording plays at, or None when it could not be stored: that changes no verdict."""
    try:
        uri = await recording_store.put(project_id, call_id, wav)
        with session_scope() as db:
            row = db.get(CallLog, call_id, with_for_update=True)
            if row is None:  # deleted meanwhile
                recording_store.remove(uri)
                return None
            row.recording_path = uri
            recording_service._set_agent_channel(row, recording_service.AGENT_CHANNELS["right"], "user")
    except Exception:  # noqa: BLE001 - whatever the store does, the conversation keeps its verdict
        log.exception("test conversation %s: its recording could not be stored", call_id)
        return None
    return f"/api/v1/calls/{call_id}/audio"


def _marker(kind: Literal["latency", "barge_in", "dead_air", "dtmf"], at_ms: int, label: str, duration_ms: Optional[int] = None) -> VoiceMarker:
    return {"kind": kind, "at_ms": at_ms, "duration_ms": duration_ms, "label": label}


def _markers(turns: Sequence[VoiceTurnRecord], result: VoiceSessionResult, duration_ms: int, latency_limit: Optional[float]) -> list[VoiceMarker]:
    found = [_marker("barge_in", t["end_ms"], "The caller cut in") for t in turns if t["interrupted"]]
    found += [_marker("dtmf", key.start_ms, f"The caller pressed {key.digit}") for turn in result.turns for key in turn.dtmf_events]
    quiet_from = 0
    for start, end in [*((t["start_ms"], t["end_ms"]) for t in turns if t["end_ms"] > t["start_ms"]), (duration_ms, duration_ms)]:
        if start - quiet_from > DEAD_AIR_MS:
            found.append(_marker("dead_air", quiet_from, f"Nobody spoke for {(start - quiet_from) / 1000:.1f} s", start - quiet_from))
        quiet_from = max(quiet_from, end)
    if latency_limit is not None:
        found += [_marker("latency", int(at), f"The agent took {wait / 1000:.1f} s to answer", int(wait))
                  for at, wait in voice_eval.waits(_timeline(turns, duration_ms)) if wait > latency_limit]
    return sorted(found, key=lambda m: m["at_ms"])


def _timeline(turns: Sequence[VoiceTurnRecord], duration_ms: int) -> dict[str, object]:
    """The call as voice_eval reads it: an agent turn holds what the caller heard of it."""
    return {"duration_ms": duration_ms, "turns": [{"speaker": t["speaker"], "start_ms": t["start_ms"], "end_ms": t["end_ms"],
                                                   "content": t["text"] if t["speaker"] == "caller" else t["heard_text"]} for t in turns]}


def _records(call: Call) -> tuple[list[VoiceTurnRecord], int]:
    turns: list[VoiceTurnRecord] = [{"speaker": t.role, "start_ms": t.start_ms, "end_ms": t.end_ms, "text": t.content,
                                     "heard_text": None if t.role == "caller" else t.heard_content or "", "interrupted": t.interrupted}
                                    for t in sorted(call.result.turns, key=lambda t: t.start_ms)]
    return turns, len(audio.split_stereo(call.result.wav)[0]) // audio.PER_MS


def _thresholds(case: Mapping[str, Any]) -> dict[str, float]:
    """The case's limits. Every call is checked for unanswered turns, none allowed unless the case says more."""
    given = (case.get("voice_checks") or {}).get("thresholds") or {}
    return {"max_unanswered_turns": 0, **{key: value for key, value in given.items() if value is not None}}


async def _masked_words(project_id: int, call: Call, case: Mapping[str, Any], talk: Talk) -> tuple[list[tuple[str, str]], str]:
    """(what each turn said, what was heard of it) in `_records`' order, and the keys pressed, all masked as one conversation
    with the transcript: a key is a PIN only after the question, or after "my PIN is"."""
    turns = sorted(call.result.turns, key=lambda t: t.start_ms)
    # an agent's message is in two fields, which the masker both reads after the turn before; a number can be half said, half pressed
    said = [{"role": t.role, "text": _caller_words(t) if t.role == "caller" else t.content, "content": t.heard_content or ""} for t in turns]
    kept = await masked_with(project_id, case["name"], talk.turns, said)
    words = await asyncio.to_thread(intake_mask.mask_value, project_id, [text for turn in kept for text in (turn["text"], turn["content"])])
    keys, out = "", []
    for turn, text, heard in zip(turns, words[::2], words[1::2], strict=True):
        if turn.dtmf_digits:
            text, pressed = _said_and_pressed(text)
            keys += pressed
        out.append((text, heard))
    return out, str(await asyncio.to_thread(intake_mask.mask_value, project_id, keys))


async def record(project_id: int, call_id: Optional[int], call: Call, case: Mapping[str, Any], talk: Talk) -> VoiceRecord:
    """Store the recording with its conversation, and describe the call, its text masked as the transcript is."""
    turns, duration_ms = _records(call)
    markers = _markers(turns, call.result, duration_ms, _thresholds(case).get("max_latency_ms"))
    words, digits = await _masked_words(project_id, call, case, talk)
    for turn, (text, heard) in zip(turns, words, strict=True):
        turn["text"], turn["heard_text"] = text, None if turn["speaker"] == "caller" else heard
    if digits != "".join(t.dtmf_digits for t in call.result.turns):  # one key a marker would spell out what was masked
        for marker in markers:
            if marker["kind"] == "dtmf":
                marker["label"] = "The caller pressed a key"
    url = await _keep_recording(project_id, call_id, call.result.wav) if call_id is not None else None
    return {"mode": call.result.mode, "offline": call.offline, "duration_ms": duration_ms, "audio_url": url, "turns": turns, "markers": markers,
            "dtmf_digits": digits, "response_ms": list(call.result.timing.response_ms), "providers": call.result.providers}


# the checks


def _outcome(output: object) -> str:
    if isinstance(output, Mapping) and (output.get("ok") is False or output.get("success") is False or output.get("error")
                                        or output.get("status") == "error"):
        return "error"
    return "ok"


def _ledger(tool_calls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{"name": c.get("name"), "arguments": c.get("arguments"), **({"outcome": _outcome(c["output"])} if c.get("output") is not None else {})}
            for c in tool_calls]


def _measured(call: Call, case: Mapping[str, Any]) -> list[TestCheck]:
    """Layers 1 and 2: the tool calls against the case's assertions, the timings against its limits."""
    turns, duration_ms = _records(call)
    found = voice_eval.evaluate_voice(_timeline(turns, duration_ms), _ledger(call.tool_calls),
                                      assertions=(case.get("voice_checks") or {}).get("assertions") or [], thresholds=_thresholds(case))
    out: list[TestCheck] = []
    for c in found:
        out.append({"kind": "tool" if c["layer"] == 1 else "timing", "layer": 1 if c["layer"] == 1 else 2, "verdict_role": "deciding",
                    "status": "error" if c["status"] == "inconclusive" else c["status"], "explanation": c["detail"], "check": c["check"],
                    "name": c["name"], "measured": cast(JsonValue, c["measured"]), "threshold": cast(JsonValue, c["threshold"])})
    return out


async def _mask_values(project_id: int, case: Mapping[str, Any], talk: Talk, found: Sequence[TestCheck]) -> None:
    """The values of the assertions' checks, masked with the transcript. An end state's, expected at a path, is masked under the path's
    last key, which often says what it is: ["customer", "dob"]. Limits and timings are numbers of ours."""
    assertions = (case.get("voice_checks") or {}).get("assertions") or []
    kept = []
    for check, assertion in zip(found, assertions):  # one check per assertion comes first
        path = assertion.get("path") if assertion.get("kind") == "state_equals" else None
        key = next((step for step in reversed(path) if isinstance(step, str)), "value") if isinstance(path, list) else "value"
        kept += [{key: check.get("measured")}, {key: check.get("threshold")}]
    if not kept:
        return
    values = [next(iter(one.values())) for one in await masked_with(project_id, case["name"], talk.turns, kept)]
    values = await asyncio.to_thread(intake_mask.mask_value, project_id, values)
    for check, measured, threshold in zip(found, values[::2], values[1::2]):
        check["measured"], check["threshold"] = measured, threshold


def _audio_cfg(project_id: Optional[int], cfg: LLMConfig) -> LLMConfig:
    """Who listens (`audio_judge.listener`); a key that cannot be read leaves it to the judge."""
    if cfg.provider == "vertex_ai" or project_id is None:
        return cfg
    try:
        with session_scope() as db:
            return audio_judge.listener(db, project_id, cfg) or cfg
    except Exception as exc:  # noqa: BLE001 - listening never breaks the deciding checks
        log.warning("project %s: its Vertex AI key could not be read (%s)", project_id, type(exc).__name__)
        return cfg


async def _listened(cfg: LLMConfig, wav: bytes) -> list[TestCheck]:
    """Layer 4: what only listening can tell. Observed, never a pass or a fail."""
    try:
        heard = await audio_judge.judge_audio(wav, model=audio_judge.OpenAIAudioModel(cfg), data_class="test_conversation")
    except Exception as exc:  # noqa: BLE001 - whatever the judge does, the deciding checks keep their verdict
        log.exception("a test call could not be listened to")
        return [audio_judge.check("audio", None, f"The call could not be listened to ({type(exc).__name__})")]
    return audio_judge.to_checks(heard)


async def checks(cfg: LLMConfig, call: Call, case: Mapping[str, Any], graded: Sequence[TestCheck], *, project_id: int, talk: Talk) -> list[TestCheck]:
    """Every check of a call, in the four layers; `graded` are the statements and metrics, as in chat."""
    third: list[TestCheck] = [{**c, "layer": 3, "verdict_role": "deciding"} for c in graded]
    measured = _measured(call, case)
    await _mask_values(project_id, case, talk, measured)
    return measured + third + await _listened(_audio_cfg(project_id, cfg), call.result.wav)
