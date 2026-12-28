# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""One simulated call: a caller and the agent under test take turns, and what was said, what was actually heard and when
all come from one recording (left the caller, right the agent)."""
from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel

from .. import netguard
from ..providers import llm
from ..test_suites import target as chat
from . import audio
from .audio import PER_MS, AudioError, DtmfEvent, NoiseKind, Pcm, Span, Speaker, Timing, Word
from .speech import Speech, SpeechError, STTProvider, Transcript, TTSProvider

CALLER_PAUSE_MS = 400
NO_REPLY_MS = 4000
MAX_ANSWER_BYTES = 16 * 1024 * 1024  # some six minutes of speech
MAX_SPOKEN_CHARS = 5000  # as long: a runaway model must not run up a speech bill


@dataclass(frozen=True)
class CallerMove:
    say: str = ""
    dtmf: str = ""


class Caller(Protocol):
    async def next(self, turns: Sequence[VoiceTurn]) -> CallerMove | None: ...


class ScriptedCaller:
    def __init__(self, moves: Sequence[CallerMove]) -> None:
        self._moves = iter(list(moves))

    async def next(self, turns: Sequence[VoiceTurn]) -> CallerMove | None:
        return next(self._moves, None)


class _Move(BaseModel):
    say: str
    dtmf: str


class LLMCaller:
    def __init__(self, cfg: llm.LLMConfig, *, persona: str, goal: str, variables: Mapping[str, str] = {}, script: str = "",
                 language: str = "en-IN") -> None:
        self._cfg = cfg
        self._system = "\n".join([
            "You are the caller in a phone call with a voice agent. Stay in character and say only your next turn, as spoken.",
            f"Persona: {persona}",
            f"Goal: {goal}",
            f"The only facts you know about yourself (invent no others): {json.dumps(dict(variables), ensure_ascii=False)}",
            *([f"Script to follow:\n{script}"] if script else []),
            f"Speak in the language {language}.",
            'Answer with JSON {"say": "...", "dtmf": "..."}. "dtmf" holds keypad keys (0-9 * #) to press, else "". '
            'Leave both empty to hang up once the call is over.',
        ])

    async def next(self, turns: Sequence[VoiceTurn]) -> CallerMove | None:
        lines = [f"agent: {t.heard_content}{' (you interrupted here)' if t.interrupted else ''}" if t.role == "agent"
                 else f"you: {t.content}{f' [pressed {t.dtmf_digits}]' if t.dtmf_digits else ''}" for t in turns]
        heard = "\n".join(lines) or "(nothing yet: you speak first)"
        reply = await llm.chat_json(self._cfg, [{"role": "system", "content": self._system},
                                                {"role": "user", "content": f"The call so far:\n{heard}\n\nYour next turn."}],
                                    schema=_Move, name="voice_caller", data_class="test_conversation")
        say, keys = str(reply.get("say") or "").strip(), str(reply.get("dtmf") or "")
        keys = "".join(k for k in keys if k in "0123456789*#")  # not A-D: "n/a" is no key
        if say or keys:
            return CallerMove(say, keys)
        if not turns:
            raise llm.LLMError("the model gave the caller nothing to open the call with")
        return None


@dataclass(frozen=True)
class Heard:
    wav: bytes
    dtmf_digits: str
    language: str


@dataclass(frozen=True)
class Answer:
    wav: bytes
    content: str
    tool_calls: list[dict[str, Any]]
    transcript: str | None
    timings_ms: dict[str, int]
    words: tuple[Word, ...] = ()
    extra_ms: int = 0  # spent here after the agent had answered: not part of the caller's wait
    error: str | None = None  # the agent answered, but the answer could not be spoken or written down: the call ends


class VoiceTarget(Protocol):
    mode: Literal["local_simulated_voice", "native_audio"]

    async def reply(self, heard: Heard) -> Answer | None: ...

    def providers(self) -> dict[str, dict[str, str]]: ...


def _since(began: float) -> int:
    return round((time.monotonic() - began) * 1000)


async def _speak(tts: TTSProvider, text: str, language: str) -> Speech:
    if len(text) > MAX_SPOKEN_CHARS:
        raise SpeechError(f"{len(text)} characters are too long to speak: the limit is {MAX_SPOKEN_CHARS}")
    return await tts.synthesize(text, language)


def _heard_by(t: Transcript) -> dict[str, str]:
    return {"provider": t.provider, "model": t.model, "model_version": t.model_version}


class ChatVoiceTarget:
    """A chat bot with a voice put around it: what it hears is what the speech to text made of the caller."""

    mode: Literal["local_simulated_voice", "native_audio"] = "local_simulated_voice"

    def __init__(self, target: Mapping[str, Any], secret: chat.Secret | None, *, stt: STTProvider, tts: TTSProvider,
                 variables: Mapping[str, str] = {}) -> None:
        self._target, self._secret, self._stt, self._tts, self._variables = target, secret, stt, tts, variables
        self._session = uuid.uuid4().hex
        self._history: list[dict[str, str]] = []  # the call as the bot had it: what it was sent and what it answered
        self._sent = 0
        self._served: dict[str, dict[str, str]] = {}

    async def reply(self, heard: Heard) -> Answer | None:
        timings, transcript = {"stt": 0}, ""
        if len(audio.read_wav(heard.wav)):  # keys alone leave nothing to transcribe
            began = time.monotonic()
            said = await self._stt.transcribe(heard.wav, heard.language)
            timings["stt"] = _since(began)
            self._served["stt"] = _heard_by(said)
            transcript = said.text.strip()
        message = " ".join(part for part in (transcript, heard.dtmf_digits) if part)
        if not message:
            return None
        self._sent += 1
        self._history.append({"role": "user", "content": message})
        bot = await chat.send(self._target, self._secret, self._session, message, self._variables, history=list(self._history), number=self._sent)
        if bot.content.strip():
            self._history.append({"role": "assistant", "content": bot.content})
        timings["target"] = bot.latency_ms
        wav, timings["tts"] = audio.write_wav(np.zeros(0, np.int16)), 0
        if bot.content.strip():  # an answer that is only tool calls is silent
            began = time.monotonic()
            try:
                speech = await _speak(self._tts, bot.content, heard.language)
            except SpeechError as exc:  # what the bot did is done: its tool calls must not be lost with its voice
                return Answer(wav, bot.content, bot.tool_calls, transcript, timings, error=str(exc))
            timings["tts"] = _since(began)
            self._served["tts"] = {"provider": speech.provider, "model": speech.model, "voice": speech.voice}
            wav = speech.wav
        return Answer(wav, bot.content, bot.tool_calls, transcript, timings)

    def providers(self) -> dict[str, dict[str, str]]:
        return dict(self._served)


class AudioVoiceTarget:
    """An agent that takes and answers audio itself."""

    mode: Literal["local_simulated_voice", "native_audio"] = "native_audio"

    def __init__(self, url: str, secret: str | None, *, stt: STTProvider | None = None, variables: Mapping[str, str] = {}) -> None:
        self._url, self._secret, self._stt, self._variables = url, secret, stt, variables
        self._session = uuid.uuid4().hex
        self._served: dict[str, dict[str, str]] = {}

    async def reply(self, heard: Heard) -> Answer:
        began = time.monotonic()
        answer = await self._ask(heard)
        timings = {"target": _since(began)}
        # the audio is taken out before the key is removed from the text, and rewritten so that only samples are kept
        encoded = answer.pop("audio", None)
        try:
            pcm = audio.read_wav(base64.b64decode(encoded, validate=True)) if isinstance(encoded, str) else None
        except ValueError:  # bad base64, or AudioError
            pcm = None
        if pcm is None:
            raise chat.TargetError("The agent's answer has no 16 kHz mono WAV in \"audio\"")
        key = chat._written(self._secret) if self._secret else None
        answer = chat._redacted(answer, key)
        content, transcript, calls = answer.get("content"), answer.get("transcript"), answer.get("tool_calls") or []
        if not isinstance(content, (str, type(None))) or not isinstance(transcript, (str, type(None))):
            raise chat.TargetError("The agent's \"content\" and \"transcript\" must be text")
        if not isinstance(calls, list) or not all(isinstance(c, dict) and c.get("name") for c in calls):
            raise chat.TargetError("The agent's \"tool_calls\" must be a list of {name, arguments, output}")
        wav, words, extra, error = audio.write_wav(pcm), (), 0, None
        if content is None and self._stt:
            began = time.monotonic()
            try:
                said = await self._stt.transcribe(wav, heard.language)
                self._served["stt"] = _heard_by(said)
                content = chat._redacted(said.text, key)
                words = tuple(replace(w, text=chat._redacted(w.text, key)) for w in said.words)
            except SpeechError as exc:
                error = str(exc)
            timings["stt"] = extra = _since(began)
        return Answer(wav, content or "", calls, transcript, timings, words, extra, error)

    async def _ask(self, heard: Heard) -> dict[str, Any]:
        body = {"session_id": self._session, "audio": base64.b64encode(heard.wav).decode(), "dtmf": heard.dtmf_digits,
                "language": heard.language, "variables": dict(self._variables)}
        headers = {"Authorization": f"Bearer {self._secret}"} if self._secret else {}
        try:
            response = await asyncio.wait_for(netguard.request("POST", self._url, headers=headers, json=body, timeout=chat.TURN_S,
                                                               max_bytes=MAX_ANSWER_BYTES, https_unless_private=bool(self._secret)), chat.TURN_S)
        except Exception as exc:  # a header the library refuses names its value: say the type only
            raise chat.TargetError(f"The agent could not be reached ({type(exc).__name__})") from None
        if not 200 <= response.status_code < 300:
            raise chat.TargetError(f"The agent answered {response.status_code}")
        try:
            answer = response.json()
            json.dumps(answer)  # nested too deep to be stored
        except (ValueError, RecursionError):
            raise chat.TargetError("The agent's answer is not JSON") from None
        if not isinstance(answer, dict):
            raise chat.TargetError("The agent's answer is not a JSON object")
        if answer.get("error"):
            said = chat._redacted(str(answer["error"]), chat._written(self._secret) if self._secret else None)
            raise chat.TargetError(f"The agent reported an error: {said[:300]}")
        return answer

    def providers(self) -> dict[str, dict[str, str]]:
        return dict(self._served)


@dataclass(frozen=True)
class Conditions:
    noise: NoiseKind | None = None
    snr_db: float = 15.0
    phone_line: bool = False
    seed: int = 0
    interrupt_ms: Mapping[int, int] = field(default_factory=dict)  # caller turn (from 1) -> into the reply before it
    silence_ms: Mapping[int, int] = field(default_factory=dict)  # caller turn -> extra silence before it


@dataclass(frozen=True)
class VoiceTurn:
    role: Speaker
    content: str
    start_ms: int
    end_ms: int
    heard_content: str | None
    interrupted: bool = False
    dtmf_digits: str = ""
    dtmf_events: tuple[DtmfEvent, ...] = ()
    timings_ms: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class VoiceSessionResult:
    mode: str
    wav: bytes
    turns: tuple[VoiceTurn, ...]
    tool_calls: tuple[dict[str, Any], ...]
    timing: Timing
    ended: Literal["caller_done", "max_turns", "error"]
    error: str | None
    providers: dict[str, dict[str, str]]


def _channel(parts: Sequence[tuple[int, Pcm]], length: int) -> Pcm:
    out = np.zeros(length, np.int16)
    for at, pcm in parts:
        out[at:at + len(pcm)] = pcm
    return out


async def run_session(caller: Caller, target: VoiceTarget, caller_tts: TTSProvider, *, language: str = "en-IN",
                      conditions: Conditions = Conditions(), max_turns: int = 10,
                      clock: Callable[[], float] = time.monotonic) -> VoiceSessionResult:
    # places are kept in samples and turned into milliseconds once, so that an overlap comes out exact
    turns: list[VoiceTurn] = []
    left: list[tuple[int, Pcm]] = []
    right: list[tuple[int, Pcm]] = []
    tool_calls: list[dict[str, Any]] = []
    served: dict[str, dict[str, str]] = {}
    ended: Literal["caller_done", "max_turns", "error"] = "max_turns"
    error = None
    length = 0  # of the recording so far
    quiet_until = CALLER_PAUSE_MS * PER_MS  # where the next caller turn starts, before any extra silence
    interrupting = False  # the next caller turn cuts in, so no silence goes before it
    try:
        for number in range(1, max_turns + 1):
            move = await caller.next(tuple(turns))
            if move is None:
                ended = "caller_done"
                break
            speech = np.zeros(0, np.int16)
            if move.say.strip():
                spoken = await _speak(caller_tts, move.say, language)
                served["caller_tts"] = {"provider": spoken.provider, "model": spoken.model, "voice": spoken.voice}
                speech = audio.trim_silence(audio.read_wav(spoken.wav))
                if conditions.noise:
                    speech = audio.mix_noise(speech, conditions.snr_db, conditions.noise, conditions.seed)
                if conditions.phone_line:
                    speech = audio.phone_line(speech)
            start = quiet_until + (0 if interrupting else max(0, conditions.silence_ms.get(number, 0)) * PER_MS)
            tones, events = audio.dtmf(move.dtmf, start_ms=(start + len(speech)) // PER_MS)
            digits = "".join(e.digit for e in events)
            sent = np.concatenate([speech, tones])
            left.append((start, sent))
            interrupting = False
            end = start + len(sent)
            length = max(length, end)  # the agent it cut off may still be fading out
            turns.append(VoiceTurn("caller", move.say, start // PER_MS, end // PER_MS, None, dtmf_digits=digits, dtmf_events=events))

            began = clock()
            answer = await target.reply(Heard(audio.write_wav(speech), digits, language))
            elapsed = clock() - began
            if answer is None:
                quiet_until = end + NO_REPLY_MS * PER_MS
                length = max(length, quiet_until)
                continue
            # silence the answer opens with is still waiting for the caller, so the turn starts where the speech does
            voice, lead = audio.speech_in(audio.read_wav(answer.wav))
            words = [replace(w, start_ms=w.start_ms - lead // PER_MS, end_ms=w.end_ms - lead // PER_MS) for w in answer.words]
            at = end + max(0, round(elapsed * audio.RATE) - answer.extra_ms * PER_MS) + lead
            turns[-1] = replace(turns[-1], heard_content=answer.transcript)
            tool_calls += [{"turn": len(turns), "name": c.get("name"), "arguments": c.get("arguments"), "output": c.get("output")}
                           for c in answer.tool_calls]
            turn = VoiceTurn("agent", answer.content, at // PER_MS, (at + len(voice)) // PER_MS, answer.content if len(voice) else "",
                             timings_ms=dict(answer.timings_ms))
            quiet_until = at + len(voice) + CALLER_PAUSE_MS * PER_MS
            interrupt = conditions.interrupt_ms.get(number + 1)
            if interrupt is not None and number < max_turns:
                cut = audio.cut_agent(voice, answer.content, interrupt, words)
                if cut.interrupted:
                    interrupting = True
                    quiet_until = at + max(interrupt, 0) * PER_MS
                    voice = cut.agent
                    turn = replace(turn, end_ms=(at + len(voice)) // PER_MS, heard_content=cut.heard_content, interrupted=True)
            turns.append(turn)
            right.append((at, voice))
            length = max(length, at + len(voice))
            if answer.error:
                ended, error = "error", answer.error
                break
            if not len(voice):  # the caller hears nothing, as when there is no answer
                length = quiet_until = at + NO_REPLY_MS * PER_MS
    except (SpeechError, chat.TargetError, AudioError, llm.LLMError) as exc:
        ended, error = "error", str(exc)

    wav = audio.write_stereo(_channel(left, length), _channel(right, length))
    timing = audio.measure([Span(t.role, t.start_ms, t.end_ms) for t in turns], length // PER_MS)
    return VoiceSessionResult(target.mode, wav, tuple(turns), tuple(tool_calls), timing, ended, error,
                              {**served, **target.providers()})
