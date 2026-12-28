# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A simulated caller that phones an ElevenLabs agent with real audio.

The caller's lines are spoken with ElevenLabs text-to-speech and streamed into the agent's
realtime conversation in 20 ms frames, the way a browser or phone would send them. The agent
hears a voice, answers with its own, and ElevenLabs stores the conversation and its recording
like any other call, so it can be pulled in and scored afterwards.
"""
from __future__ import annotations

import asyncio
import audioop  # stdlib until Python 3.13; this project pins 3.12
import base64
import inspect
import json
import re
import time
from typing import Any, Awaitable, Callable, Literal, Optional, TypedDict
from urllib.parse import urlsplit

import websockets

from . import outbound
from .config import url_origin
from .integrations import elevenlabs
from .integrations.elevenlabs import ElevenLabsClient
from .providers.llm import LLMConfig, chat, http

SR = 16000
FRAME_BYTES = SR * 2 * 20 // 1000  # 20 ms of 16-bit mono
SILENCE = b"\x00" * FRAME_BYTES
CALLER_VOICE = "21m00Tcm4TlvDq8ikWAM"  # a stock ElevenLabs voice
TTS_MODEL = "eleven_flash_v2_5"
END = "[END]"

CALLER_SYSTEM = (
    "You are playing a customer on a phone call with a company's AI voice agent. Stay in character.\n"
    "Who you are and what you want:\n{scenario}\n\n"
    "Rules: speak the way people speak on the phone, one short sentence per turn, two at most, under 25 words. "
    "Never play the agent. Give details only when asked. Stick to the one thing you called about: do not add new "
    "requests. As soon as the agent has answered it, or cannot help, or says goodbye, say a brief thanks and then "
    f"reply with exactly {END} and nothing else on your next turn. Never go past six turns.\n"
    "Your words are read out loud and transcribed by the agent, so write for the ear: give years and dates in "
    "words (\"the fourteenth of March, nineteen eighty-eight\"), and when asked for a policy number or a date of "
    "birth, give exactly what was asked in one short sentence and nothing else in that turn."
)

_CODE = re.compile(r"\b([A-Z]{1,4})-?(\d{3,})\b")


def speakable(text: str) -> str:
    """Reference codes one character at a time ("CH-48213" becomes "C H, 4 8 2 1 3"): read as a word or a big number they are misheard."""
    return _CODE.sub(lambda m: f"{' '.join(m.group(1))}, {' '.join(m.group(2))}", text)

class CallerTurn(TypedDict):
    """One thing said on a simulated call: the agent's reply, or the caller's line."""

    role: Literal["agent", "caller"]
    text: str


class ToolAttempt(TypedDict):
    """A client tool the agent asked for on a simulated call, and what it was answered."""

    name: str
    parameters: dict[str, Any]
    result: str
    is_error: bool


ToolHandler = Callable[[str, dict[str, Any]], Awaitable[tuple[str, bool]] | tuple[str, bool]]


class PlacedCall(TypedDict):
    conversation_id: str
    history: list[CallerTurn]
    ended_reason: str
    seconds: float
    variables: dict[str, Any]
    tool_attempts: list[ToolAttempt]


NextLine = Callable[[list[CallerTurn]], Awaitable[Optional[str]]]


class VoiceSimError(RuntimeError):
    pass


def scripted(lines: list[str]) -> NextLine:
    """Say these lines in order, one per turn, then hang up."""
    queue = [s.strip() for s in lines if s and s.strip()]

    async def next_line(_history: list[CallerTurn]) -> Optional[str]:
        return queue.pop(0) if queue else None

    return next_line


def improvised(llm: LLMConfig, scenario: str) -> NextLine:
    """Let the model play the caller from a description of who is calling and why."""

    async def next_line(history: list[CallerTurn]) -> Optional[str]:
        messages = [{"role": "system", "content": CALLER_SYSTEM.format(scenario=scenario.strip() or "A customer with a routine question.")}]
        for turn in history:
            messages.append({"role": "user" if turn["role"] == "agent" else "assistant", "content": turn["text"]})
        if not history or history[-1]["role"] != "agent":
            messages.append({"role": "user", "content": "(The call has connected. Say why you are calling.)"})
        reply = (await chat(llm, messages, max_tokens=120, name="voice sim: caller line", data_class="masked")).strip().strip('"')
        if not reply or END in reply:
            return None
        return reply[:400]

    return next_line


async def speak(api_key: str, text: str, voice: str = CALLER_VOICE) -> bytes:
    """Text to 16 kHz PCM16 mono."""
    resp = await http().post(
        f"{elevenlabs.base()}/v1/text-to-speech/{voice}",
        params={"output_format": "pcm_16000"},
        headers={"xi-api-key": api_key, "Content-Type": "application/json"},
        json={"text": speakable(text), "model_id": TTS_MODEL},
        timeout=60,
    )
    if resp.status_code >= 400:
        raise VoiceSimError(f"ElevenLabs text-to-speech returned {resp.status_code}: {resp.text[:300]}")
    pcm = resp.content
    return pcm[: len(pcm) - (len(pcm) % 2)]


def _fmt(value: str) -> tuple[str, int]:
    codec, _, rate = (value or "pcm_16000").partition("_")
    return codec, int(rate or SR)


class _Line:
    """One open conversation: frames out on a steady clock, agent audio and text in."""

    def __init__(self, ws: Any, log: Callable[[str], None], tool_handler: Optional[ToolHandler] = None):
        self.ws, self.log = ws, log
        self.tool_handler = tool_handler
        self.tool_attempts: list[ToolAttempt] = []
        self.conversation_id = ""
        self.ready = asyncio.Event()
        self.closed = asyncio.Event()
        self.out = bytearray()          # caller audio waiting to be sent
        self.in_fmt = ("pcm", SR)       # what the agent expects from us
        self.out_fmt = ("pcm", SR)      # what the agent sends
        self.agent_until = 0.0          # when the agent's audio received so far would finish playing
        self.agent_spoke = False        # since the caller last finished a line
        self.agent_texts: list[str] = []
        self.heard: list[str] = []      # what ElevenLabs transcribed from the caller
        self.close_reason = ""          # why ElevenLabs ended the conversation, when it says
        self._rate_state = None

    async def read(self) -> None:
        try:
            async for raw in self.ws:
                try:
                    data = json.loads(raw)
                except ValueError:
                    continue
                kind = data.get("type")
                if kind == "conversation_initiation_metadata":
                    meta = data.get("conversation_initiation_metadata_event") or {}
                    self.conversation_id = meta.get("conversation_id", "")
                    self.out_fmt = _fmt(meta.get("agent_output_audio_format", ""))
                    self.in_fmt = _fmt(meta.get("user_input_audio_format", ""))
                    self.ready.set()
                elif kind == "audio":
                    chunk = base64.b64decode((data.get("audio_event") or {}).get("audio_base_64", ""))
                    codec, rate = self.out_fmt
                    seconds = len(chunk) / (rate if codec == "ulaw" else rate * 2)
                    self.agent_until = max(self.agent_until, time.monotonic()) + seconds
                    self.agent_spoke = True
                elif kind == "agent_response":
                    text = ((data.get("agent_response_event") or {}).get("agent_response") or "").strip()
                    if text:
                        self.agent_texts.append(text)
                        self.agent_spoke = True
                elif kind == "agent_response_correction":
                    fixed = ((data.get("agent_response_correction_event") or {}).get("corrected_agent_response") or "").strip()
                    if fixed and self.agent_texts:
                        self.agent_texts[-1] = fixed
                elif kind == "user_transcript":
                    text = ((data.get("user_transcription_event") or {}).get("user_transcript") or "").strip()
                    if text:
                        self.heard.append(text)
                elif kind == "interruption":
                    self.agent_until = time.monotonic()
                elif kind == "ping":
                    await self.ws.send(json.dumps({"type": "pong", "event_id": (data.get("ping_event") or {}).get("event_id")}))
                elif kind == "client_tool_call":
                    call = data.get("client_tool_call") or {}
                    result, is_error = await self.run_tool(str(call.get("tool_name") or ""), call.get("parameters") or {})
                    await self.ws.send(json.dumps({"type": "client_tool_result", "tool_call_id": call.get("tool_call_id"), "result": result, "is_error": is_error}))
        except websockets.ConnectionClosed:
            pass
        except Exception as exc:  # noqa: BLE001
            self.log(f"The call dropped: {type(exc).__name__} {exc}".rstrip())
        finally:
            if getattr(self.ws, "close_code", None) not in (None, 1000, 1001):
                self.close_reason = str(getattr(self.ws, "close_reason", "") or "")
            self.ready.set()
            self.closed.set()

    async def run_tool(self, name: str, parameters: dict[str, Any]) -> tuple[str, bool]:
        """Answer a client tool call with the handler, or with an error: the simulator never claims a tool worked."""
        if self.tool_handler is None:
            result, is_error = f"Tool '{name}' is not configured in the simulator", True
        else:
            try:
                answer: Any = self.tool_handler(name, parameters)
                if inspect.isawaitable(answer):
                    answer = await answer
                match answer:
                    case (str() as result, bool() as is_error) if isinstance(answer, tuple):
                        pass
                    case _:
                        result, is_error = f"Tool '{name}' returned an invalid result in the simulator", True
            except Exception as exc:  # noqa: BLE001 - a broken handler fails the tool, not the call
                # the type only: a message can carry URLs and tokens, and this is sent to ElevenLabs
                result, is_error = f"Tool '{name}' failed in the simulator: {type(exc).__name__}", True
        self.tool_attempts.append({"name": name, "parameters": parameters, "result": result, "is_error": is_error})
        self.log(f"Tool {name}: {'error' if is_error else 'ok'}")
        return result, is_error

    def _encode(self, pcm: bytes) -> bytes:
        codec, rate = self.in_fmt
        if rate != SR:
            pcm, self._rate_state = audioop.ratecv(pcm, 2, 1, SR, rate, self._rate_state)
        return audioop.lin2ulaw(pcm, 2) if codec == "ulaw" else pcm

    async def send(self) -> None:
        """One 20 ms frame every 20 ms: speech when there is some, silence otherwise."""
        tick = time.monotonic()
        while not self.closed.is_set():
            if len(self.out) >= FRAME_BYTES:
                frame = bytes(self.out[:FRAME_BYTES])
                del self.out[:FRAME_BYTES]
            elif self.out:
                frame = bytes(self.out) + b"\x00" * (FRAME_BYTES - len(self.out))
                self.out.clear()
            else:
                frame = SILENCE
            try:
                await self.ws.send(json.dumps({"user_audio_chunk": base64.b64encode(self._encode(frame)).decode()}))
            except websockets.ConnectionClosed:
                self.closed.set()
                return
            tick += 0.02
            await asyncio.sleep(max(0.0, tick - time.monotonic()))

    async def agent_turn(self, start_timeout: float, quiet: float = 2.0, limit: float = 75.0) -> None:
        """Wait for the agent to start speaking and then to stop."""
        deadline = time.monotonic() + start_timeout
        while not self.agent_spoke and not self.closed.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        stop = time.monotonic() + limit
        while self.agent_spoke and not self.closed.is_set() and time.monotonic() < stop:
            if time.monotonic() > self.agent_until + quiet:
                return
            await asyncio.sleep(0.1)


_MISSING = re.compile(r"Missing required dynamic variables[^{]*\{([^}]*)\}")


def _placeholder(name: str) -> str:
    """A believable value for a variable the agent insists on and nobody supplied."""
    low = name.lower()
    if any(k in low for k in ("msisdn", "phone", "mobile", "number")):
        return "+919812345678"
    if "name" in low:
        return "Asha Verma"
    return "test"


async def place_call(
    api_key: str,
    agent_id: str,
    next_line: NextLine,
    *,
    variables: Optional[dict[str, Any]] = None,
    max_turns: int = 6,
    max_seconds: float = 180.0,
    voice: str = CALLER_VOICE,
    log: Callable[[str], None] = lambda _m: None,
    tool_handler: Optional[ToolHandler] = None,
) -> PlacedCall:
    """Phone the agent, hold the conversation, hang up. Returns the ElevenLabs conversation id and what was said.

    `tool_handler` answers the agent's client tools; without one each is answered with an error.

    Some agents refuse a call that arrives without the variables their tools need (the caller's number,
    for one). When ElevenLabs names what is missing, the call is placed again with stand-in values.
    """
    variables = dict(variables or {})
    for _ in range(3):
        try:
            return await _place_once(api_key, agent_id, next_line, variables, max_turns, max_seconds, voice, log, tool_handler)
        except VoiceSimError as exc:
            missing = [n.strip(" '\"") for n in (_MISSING.search(str(exc)) or [None, ""])[1].split(",") if n.strip(" '\"")]
            missing = [n for n in missing if n not in variables]
            if not missing:
                raise
            for name in missing:
                variables[name] = _placeholder(name)
            log(f"The agent needs {', '.join(missing)} to take a call; dialling again with stand-in values")
    raise VoiceSimError("The agent kept refusing the call")


def _elevenlabs_socket(url: str) -> bool:
    """Is this socket address ElevenLabs' own (or the test stub's)? It comes in an answer and goes to the proxy by name."""
    parts, ours = urlsplit(url), urlsplit(elevenlabs.ws_base())
    return parts.scheme == ours.scheme and (url_origin(parts) == url_origin(ours) or (
        parts.scheme == "wss" and parts.port in (None, 443) and (parts.hostname or "").endswith(".elevenlabs.io")))


async def _place_once(api_key: str, agent_id: str, next_line: NextLine, variables: dict[str, Any], max_turns: int, max_seconds: float, voice: str, log: Callable[[str], None], tool_handler: Optional[ToolHandler] = None) -> PlacedCall:
    client = ElevenLabsClient(api_key)
    try:
        url = await client.signed_url(agent_id)
    except Exception as exc:  # noqa: BLE001 - public agents accept the plain address
        log(f"No signed address ({type(exc).__name__}); dialling the public one")
        url = f"{elevenlabs.ws_base()}/v1/convai/conversation?agent_id={agent_id}"
    if not _elevenlabs_socket(url):
        raise VoiceSimError("ElevenLabs gave a conversation address that is not its own; not dialled")
    history: list[CallerTurn] = []
    started = time.monotonic()
    try:
        ws = await websockets.connect(url, max_size=None, open_timeout=20, **outbound.websocket_options(url))
    except Exception as exc:  # noqa: BLE001
        raise VoiceSimError(f"Could not reach the ElevenLabs agent: {type(exc).__name__} {exc}".rstrip()) from exc
    line = _Line(ws, log, tool_handler)
    reader = asyncio.create_task(line.read())
    sender: Optional[asyncio.Task] = None
    ended = "caller_hangup"
    try:
        init: dict[str, Any] = {"type": "conversation_initiation_client_data"}
        if variables:
            init["dynamic_variables"] = variables
        await ws.send(json.dumps(init))
        try:
            await asyncio.wait_for(line.ready.wait(), timeout=15)
        except asyncio.TimeoutError:
            raise VoiceSimError("ElevenLabs did not start the conversation") from None
        await asyncio.sleep(0.5)  # a refused call is closed right after it is announced
        if line.closed.is_set() or not line.conversation_id:
            raise VoiceSimError(line.close_reason or "ElevenLabs closed the line before the conversation started")
        log(f"Connected: conversation {line.conversation_id}")
        sender = asyncio.create_task(line.send())

        def take_agent() -> None:
            # "..." is what ElevenLabs records when the agent started to answer and stopped to let the caller finish
            texts = [t for t in line.agent_texts if t.strip(" .…")]
            line.agent_texts.clear()
            if texts:
                text = " ".join(texts)
                history.append({"role": "agent", "text": text})
                log(f"Agent: {text}")

        await line.agent_turn(start_timeout=4.0)  # the greeting, when the agent speaks first
        take_agent()
        for _ in range(max_turns):
            if line.closed.is_set():
                ended = "agent_hangup"
                break
            if time.monotonic() - started > max_seconds:
                ended = "time_limit"
                break
            said = await next_line(history)
            if not said:
                break
            pcm = await speak(api_key, said, voice)
            history.append({"role": "caller", "text": said})
            log(f"Caller: {said}")
            line.out.extend(pcm)
            while line.out and not line.closed.is_set():
                await asyncio.sleep(0.05)
            # only what the agent says after the caller has finished is its answer; anything it began during
            # a pause in the caller's sentence was cut off by the rest of that sentence
            line.agent_spoke = False
            await line.agent_turn(start_timeout=25.0)
            take_agent()
        else:
            ended = "turn_limit"
        await asyncio.sleep(0.6)
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass
        for task in (sender, reader):
            if task is not None:
                try:
                    await asyncio.wait_for(task, timeout=3)
                except Exception:  # noqa: BLE001
                    task.cancel()
    log(f"Call ended after {int(time.monotonic() - started)} s ({ended.replace('_', ' ')})")
    if line.close_reason and not history:
        raise VoiceSimError(line.close_reason)
    return {"conversation_id": line.conversation_id, "history": history, "ended_reason": ended, "seconds": time.monotonic() - started, "variables": variables, "tool_attempts": line.tool_attempts}


async def wait_for_conversation(client: ElevenLabsClient, conversation_id: str, log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """ElevenLabs finishes the transcript and recording a few seconds after the hang-up."""
    last: dict[str, Any] = {}
    for delay in (2, 2, 3, 3, 4, 5, 6, 8, 10, 10):
        await asyncio.sleep(delay)
        try:
            last = await client.get_conversation(conversation_id)
        except Exception as exc:  # noqa: BLE001
            log(f"Waiting for ElevenLabs to finish the conversation ({type(exc).__name__})")
            continue
        if last.get("status") in ("done", "failed") and last.get("transcript"):
            return last
    if last.get("transcript"):
        return last
    raise VoiceSimError("ElevenLabs did not return a transcript for this call")
