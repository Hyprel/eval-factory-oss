# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Voice scoring foundations (Track 1, Phase 0), from the outside: talk-over and unanswered turns in latency,
interrupted speech on `TurnView`, the transcription language, and client tools on a simulated call.

No database, no network: ElevenLabs is an in-process double."""
import asyncio
import base64
import json
import re
from typing import Any

import httpx
import pytest

from app import voicesim
from app.evalcore.schema import Conversation, ToolCall, ToolResult, Turn, TurnView
from app.integrations import elevenlabs
from app.latency import latency_stats


def said(role: str, start: float | None, end: float | None) -> dict[str, Any]:
    return {"role": role, "content": "words", "start_time": start, "end_time": end}


# --- latency: talk-over and unanswered turns -------------------------------------------------------------------------

def test_replies_after_the_caller_finished_keep_every_existing_number():
    out = latency_stats([
        said("caller", 0.0, 1.0), said("agent", 1.4, 2.0),
        said("caller", 3.0, 4.0), said("agent", 4.9, 6.0),
        said("caller", 7.0, 8.0), said("agent", 8.0, 9.0),  # starting exactly as the caller stops is not talk-over
    ])
    assert {k: out[k] for k in ("source", "turn_ms", "avg_ms", "p50_ms", "p95_ms", "max_ms")} == {
        "source": "caller_observed", "turn_ms": [400, 900, 0], "avg_ms": 433, "p50_ms": 400, "p95_ms": 900, "max_ms": 900}
    assert out.get("overlap_count", 0) == 0
    assert out.get("overlap_ms", []) == []
    assert out["unanswered_turns"] == 0


def test_talk_over_is_recorded_as_positive_milliseconds_and_left_out_of_response_times():
    out = latency_stats([
        said("caller", 0.0, 2.0), said("agent", 1.25, 3.0),   # 750 ms early
        said("caller", 4.0, 5.0), said("agent", 5.6, 6.0),    # 600 ms wait
        said("caller", 7.0, 9.0), said("agent", 8.7996, 10.0),  # 200.4 ms early, rounded
    ])
    assert out["overlap_count"] == 2
    assert out["overlap_ms"] == [750, 200]
    assert out["max_overlap_ms"] == 750
    assert out["turn_ms"] == [600]
    assert (out["avg_ms"], out["p50_ms"], out["p95_ms"], out["max_ms"]) == (600, 600, 600, 600)


def test_a_call_where_every_reply_talked_over_still_reports_the_overlaps():
    out = latency_stats([
        said("caller", 0.0, 2.0), said("agent", 1.5, 3.0),
        said("caller", 4.0, 6.0), said("agent", 4.8, 7.0),
    ])
    assert out.get("overlap_count") == 2
    assert out["overlap_ms"] == [500, 1200]
    assert out["max_overlap_ms"] == 1200
    assert out.get("turn_ms", []) == []
    assert out["unanswered_turns"] == 0


def test_caller_turns_with_no_reply_are_counted():
    out = latency_stats([
        said("caller", 0.0, 1.0),                              # followed by another caller turn
        said("caller", 3.0, 4.0), said("agent", 4.5, 5.0),
        said("caller", 6.0, 7.0),                              # the transcript ends here
    ])
    assert out.get("unanswered_turns") == 2
    assert out["turn_ms"] == [500]


def test_a_call_the_agent_never_answered_reports_it():
    out = latency_stats([said("caller", 0.0, 1.0)])
    assert out.get("unanswered_turns") == 1
    assert out.get("turn_ms", []) == []
    assert out.get("overlap_count", 0) == 0


def test_talk_over_is_a_reply_not_an_unanswered_turn():
    out = latency_stats([said("caller", 0.0, 2.0), said("agent", 1.0, 3.0), said("caller", 4.0, 5.0)])
    assert out.get("overlap_count") == 1
    assert out["unanswered_turns"] == 1


@pytest.mark.parametrize("transcript", [
    [said("caller", 0.0, None), said("caller", 2.0, None)],            # no end time: the wait is unknown
    [said("caller", 0.0, 1.0), said("agent", None, None)],             # an untimed reply is still a reply
    [said("caller", 0.0, 1.0), said("human_agent", 2.0, 3.0)],         # a person answered
])
def test_turns_that_are_not_known_to_be_unanswered_are_not_counted(transcript):
    assert latency_stats(transcript).get("unanswered_turns", 0) == 0


# --- TurnView --------------------------------------------------------------------------------------------------------

def conversation(*steps: Any) -> Conversation:
    return Conversation(source_type="vapi", external_id="voice-1", steps=list(steps))


def test_turns_carry_what_was_interrupted_and_what_was_heard():
    views = conversation(
        Turn(role="assistant", content="Your balance is forty rupees", interrupted=True, heard_content="Your balance is"),
        Turn(role="user", content="wait"),
        Turn(role="assistant", content="Sure", interrupted=False, heard_content=""),
    ).turns
    dumped = [v.model_dump() for v in views]
    assert [(d.get("interrupted", "missing"), d.get("heard_content", "missing")) for d in dumped] == [
        (True, "Your balance is"), (None, None), (False, "")]


def test_turn_view_defaults_are_none_including_tool_views():
    views = conversation(
        ToolCall(call_id="c1", name="lookup"),
        ToolResult(call_id="c1", name="lookup", status="ok", result="found"),
    ).turns
    assert [v.role for v in views] == ["assistant", "tool"]
    for view in [*views, TurnView(idx=1, role="user")]:
        dumped = view.model_dump()
        assert dumped.get("interrupted", "missing") is None
        assert dumped.get("heard_content", "missing") is None


# --- transcription language ------------------------------------------------------------------------------------------

def stereo_reply() -> dict[str, Any]:
    def channel(index: int, text: str, start: float) -> dict[str, Any]:
        words = [{"text": w, "start": start + i * 0.3, "end": start + i * 0.3 + 0.2, "type": "word"}
                 for i, w in enumerate(text.split())]
        return {"channel_index": index, "words": words}

    return {"transcripts": [channel(0, "hello how can I help", 0.0), channel(1, "mera card block karo", 3.0)]}


def collapsed_reply() -> dict[str, Any]:
    """Every word on one speaker, so the mono path asks a second time without role labels."""
    return {"words": [{"text": "haan", "start": i * 0.5, "end": i * 0.5 + 0.3, "speaker_id": "agent", "type": "word"}
                      for i in range(60)]}


@pytest.fixture
def scribe(monkeypatch):
    """The fields of every speech-to-text request, as ElevenLabs would receive them."""
    sent: list[dict[str, str]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        fields = dict(re.findall(rb'name="([^"]+)"\r\n\r\n([^\r]*)\r\n', request.content))
        form = {k.decode(): v.decode() for k, v in fields.items()}
        sent.append(form)
        return httpx.Response(200, json=stereo_reply() if form.get("use_multi_channel") else collapsed_reply())

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    monkeypatch.setattr(elevenlabs, "http", lambda: client)
    return sent


async def transcribe_mono(**language: Any) -> None:
    await elevenlabs.speech_to_text("key", b"not-really-audio", "call.wav", **language)


async def transcribe_stereo(**language: Any) -> None:
    assert await elevenlabs.speech_to_text_stereo("key", b"not-really-audio", "call.wav", 0, **language) is not None


PATHS = [pytest.param(transcribe_mono, 2, id="mono"), pytest.param(transcribe_stereo, 1, id="stereo")]


@pytest.mark.parametrize("transcribe,requests", PATHS)
async def test_by_default_scribe_detects_the_language(scribe, transcribe, requests):
    await transcribe()
    assert len(scribe) == requests
    assert [f.get("language_code") for f in scribe] == [None] * requests


@pytest.mark.parametrize("language", [None, "", "auto", "multi"])
@pytest.mark.parametrize("transcribe,requests", PATHS)
async def test_automatic_language_values_are_not_sent(scribe, transcribe, requests, language):
    await transcribe(language_code=language)
    assert len(scribe) == requests
    assert all("language_code" not in f for f in scribe)


@pytest.mark.parametrize("language", ["en", "hi", "ta", "te", "kn", "mr", "bn"])
@pytest.mark.parametrize("transcribe,requests", PATHS)
async def test_an_explicit_language_is_sent_on_every_request(scribe, transcribe, requests, language):
    await transcribe(language_code=language)
    assert [f.get("language_code") for f in scribe] == [language] * requests


async def test_a_language_does_not_stick_to_the_next_call(scribe):
    await transcribe_mono(language_code="hi")
    scribe.clear()
    await transcribe_mono()
    assert all("language_code" not in f for f in scribe)


def test_shared_mono_settings_pin_no_language():
    assert "language_code" not in getattr(elevenlabs, "MONO_SETTINGS", {})


# --- client tools on a simulated call --------------------------------------------------------------------------------

class AgentSocket:
    """An ElevenLabs conversation that greets, invokes client tools, and keeps what the caller's side answers."""

    close_code = 1000
    close_reason = ""

    def __init__(self, calls: list[dict[str, Any]]):
        self.calls = calls
        self.results: list[dict[str, Any]] = []
        self.answered = asyncio.Event()
        self._inbox: asyncio.Queue[str | None] = asyncio.Queue()

    def _say(self, message: dict[str, Any]) -> None:
        self._inbox.put_nowait(json.dumps(message))

    async def send(self, raw: str) -> None:
        message = json.loads(raw)
        if message.get("type") == "conversation_initiation_client_data":
            self._say({"type": "conversation_initiation_metadata", "conversation_initiation_metadata_event": {
                "conversation_id": "conv_1", "agent_output_audio_format": "pcm_16000", "user_input_audio_format": "pcm_16000"}})
            self._say({"type": "audio", "audio_event": {"audio_base_64": base64.b64encode(b"\x00\x00").decode()}})
            self._say({"type": "agent_response", "agent_response_event": {"agent_response": "Hello"}})
            for call in self.calls:
                self._say({"type": "client_tool_call", "client_tool_call": call})
        elif message.get("type") == "client_tool_result":
            self.results.append(message)
            if len(self.results) >= len(self.calls):
                self.answered.set()

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        message = await self._inbox.get()
        if message is None:
            raise StopAsyncIteration
        return message

    async def close(self) -> None:
        self._inbox.put_nowait(None)


def tool_call(name: str, call_id: str, **parameters: Any) -> dict[str, Any]:
    return {"tool_name": name, "tool_call_id": call_id, "parameters": parameters}


async def run_call(monkeypatch, calls: list[dict[str, Any]], **options: Any) -> tuple[AgentSocket, Any, list[str]]:
    socket = AgentSocket(calls)

    async def connect(*_args: Any, **_kwargs: Any) -> AgentSocket:
        return socket

    async def signed_url(_self: Any, _agent_id: str) -> str:
        return f"{elevenlabs.ws_base()}/v1/convai/conversation?agent_id=agent_1"

    async def hang_up_once_tools_are_answered(_history: Any) -> None:
        await asyncio.wait_for(socket.answered.wait(), timeout=5)
        return None

    monkeypatch.setattr(voicesim.websockets, "connect", connect)
    monkeypatch.setattr(voicesim.ElevenLabsClient, "signed_url", signed_url)
    logs: list[str] = []
    placed = await voicesim.place_call("key", "agent_1", hang_up_once_tools_are_answered, log=logs.append, **options)
    return socket, placed, logs


async def test_a_tool_nobody_configured_is_reported_as_an_error_and_recorded(monkeypatch):
    socket, placed, logs = await run_call(monkeypatch, [tool_call("block_card", "t1", last4="1234")])
    [answer] = socket.results
    assert answer["tool_call_id"] == "t1"
    assert answer["is_error"] is True
    assert answer["result"] != "ok"
    assert "not configured" in str(answer["result"]).lower()
    assert "simulat" in str(answer["result"]).lower()
    assert "block_card" in "\n".join(logs) + json.dumps(placed, default=str)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_a_configured_handler_answers_each_tool_call(monkeypatch, is_async):
    invoked: list[tuple[str, dict[str, Any]]] = []

    def answer_for(name: str, parameters: dict[str, Any]) -> tuple[str, bool]:
        invoked.append((name, parameters))
        return ("card blocked", False) if name == "block_card" else ("no such account", True)

    async def answer_later(name: str, parameters: dict[str, Any]) -> tuple[str, bool]:
        await asyncio.sleep(0)
        return answer_for(name, parameters)

    socket, _placed, _logs = await run_call(
        monkeypatch, [tool_call("block_card", "t1", last4="1234"), tool_call("find_account", "t2", id=7)],
        tool_handler=answer_later if is_async else answer_for)
    assert invoked == [("block_card", {"last4": "1234"}), ("find_account", {"id": 7})]
    assert [(r["tool_call_id"], r["result"], r["is_error"]) for r in socket.results] == [
        ("t1", "card blocked", False), ("t2", "no such account", True)]
