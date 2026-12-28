# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Deepgram transcribes a recording when the project has a Deepgram key and no ElevenLabs key. Deepgram is never called:
its HTTP client is a MockTransport."""
from __future__ import annotations

import io
import time
import wave
from urllib.parse import parse_qs

import httpx
import pytest
from app import audio_channels, stack
from app.integrations import deepgram
from app.main import app
from app.services import recording as recording_service
from background import worker  # noqa: F401
from conftest import sign_in
from fastapi.testclient import TestClient
from test_stereo import AGENT_LEFT, MONO, make_wav, tone


def utterance(start: float, end: float, text: str, **extra):
    return {"start": start, "end": end, "transcript": text, **extra}


class FakeDeepgram:
    """Answers /v1/listen. A split side is told apart by its samples."""

    def __init__(self, left=(), right=(), mono=()):
        self.left, self.right, self.mono, self.requests = list(left), list(right), list(mono), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        query = {k: v[0] for k, v in parse_qs(request.url.query.decode()).items()}
        assert request.url.host == "api.deepgram.com" and request.url.path == "/v1/listen"
        assert request.headers["authorization"] == "Token dg-test"
        assert {k: query[k] for k in ("model", "language", "smart_format", "utterances")} == {
            "model": "nova-3", "language": "multi", "smart_format": "true", "utterances": "true"}
        self.requests.append((query, request.content))
        if "diarize" in query or "multichannel" in query:
            said = self.mono
        else:
            said = self.left if request.content == deepgram.split_wav(AGENT_LEFT)[0] else self.right
        return httpx.Response(200, json={"results": {"utterances": said}})


@pytest.fixture()
def heard(monkeypatch):
    def install(fake: FakeDeepgram) -> FakeDeepgram:
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
        monkeypatch.setattr(deepgram, "http", lambda: client)
        return fake
    return install


def test_a_stereo_wav_is_split_into_its_two_sides():
    left, right = deepgram.split_wav(make_wav([tone(440, 0.5), tone(660, 0.5)]))
    for side, freq in ((left, 440), (right, 660)):
        with wave.open(io.BytesIO(side)) as w:
            assert w.getnchannels() == 1 and w.getframerate() == 8000
            assert w.readframes(w.getnframes()) == make_wav([tone(freq, 0.5)])[44:]
        assert audio_channels.distinct_channels(side) == 1


@pytest.mark.parametrize(("chosen", "agent", "source", "roles"), [
    (None, 0, "auto:speaks_first", ["agent", "caller", "agent"]),
    (1, 1, "user", ["caller", "agent", "caller"]),
])
async def test_each_side_is_sent_and_merged_by_time(heard, chosen, agent, source, roles):
    fake = heard(FakeDeepgram(left=[utterance(0.0, 0.9, "Thank you for calling Banyan Bank."), utterance(3.0, 3.5, "Sure.")],
                              right=[utterance(1.1, 2.0, "My card has not arrived.")]))
    turns, channel, why = await deepgram.transcribe_stereo("dg-test", AGENT_LEFT, chosen)
    assert (channel, why, [t["role"] for t in turns]) == (agent, source, roles)
    assert [t["start_time"] for t in turns] == [0.0, 1.1, 3.0] and len(fake.requests) == 2


async def test_a_bare_greeting_gives_the_call_to_the_other_side(heard):
    heard(FakeDeepgram(left=[utterance(0.0, 0.3, "Hello?")], right=[utterance(0.6, 2.0, "Hi, this is Meridian Support.")]))
    turns, channel, why = await deepgram.transcribe_stereo("dg-test", AGENT_LEFT, None)
    assert (channel, why, [t["role"] for t in turns]) == (1, "auto:bare_greeting", ["caller", "agent"])


async def test_stereo_that_cannot_be_split_here_is_split_by_deepgram(heard):
    fake = heard(FakeDeepgram(mono=[utterance(0.0, 1.0, "Good morning.", channel=1), utterance(1.5, 2.0, "Hi.", channel=0)]))
    turns, channel, _ = await deepgram.transcribe_stereo("dg-test", b"ID3not-a-wav", None)
    assert [(t["role"], t["content"]) for t in turns] == [("agent", "Good morning."), ("caller", "Hi.")] and channel == 1
    assert fake.requests[0][0]["multichannel"] == "true"


async def test_mono_is_diarized(heard):
    fake = heard(FakeDeepgram(mono=[utterance(0.0, 1.0, "Thank you for calling.", speaker=1), utterance(1.0, 1.4, "How can I help?", speaker=1),
                                    utterance(1.8, 2.4, "My card is lost.", speaker=0)]))
    turns = await deepgram.transcribe_mono("dg-test", MONO)
    assert [(t["role"], t["content"]) for t in turns] == [("agent", "Thank you for calling. How can I help?"), ("caller", "My card is lost.")]
    assert fake.requests[0][0]["diarize"] == "true"


async def test_a_refusal_tells_only_the_status(monkeypatch):
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(401, text="dg-test is wrong")))
    monkeypatch.setattr(deepgram, "http", lambda: client)
    with pytest.raises(deepgram.DeepgramError, match="^Deepgram answered 401$"):
        await deepgram.transcribe_mono("dg-test", MONO)


@pytest.mark.parametrize(("keys", "can"), [({"deepgram"}, True), ({"elevenlabs"}, True), ({"elevenlabs", "deepgram"}, True), ({"openai"}, False)])
def test_either_key_can_transcribe(monkeypatch, keys, can):
    monkeypatch.setattr(stack, "available_providers", lambda db, pid: keys)
    assert recording_service._can_transcribe(None, 1) is can  # type: ignore[arg-type]


@pytest.mark.parametrize(("keys", "used"), [(("deepgram",), "deepgram"), (("elevenlabs", "deepgram"), "elevenlabs")])
def test_an_upload_is_transcribed_with_the_key_there_is_and_elevenlabs_first(monkeypatch, heard, keys, used):
    fake = heard(FakeDeepgram(left=[utterance(0.0, 0.9, "Thank you for calling Banyan Bank.")], right=[utterance(1.1, 2.0, "Hi.")]))

    async def scribe(api_key, audio, filename, agent_channel):
        return [{"role": "agent", "content": "From Scribe.", "start_time": 0.0, "end_time": 1.0}], 0, "auto:speaks_first"

    monkeypatch.setattr(recording_service, "speech_to_text_stereo", scribe)
    monkeypatch.setattr(stack, "available_providers", lambda db, pid: set(keys))
    monkeypatch.setattr(stack, "get_secret", lambda db, pid, provider, *a: type("S", (), {"value": "dg-test"})() if provider in keys else None)
    with TestClient(app) as client:
        sign_in(client, f"Deepgram upload {used}")
        made = client.post("/api/v1/calls/add", data={"evaluate": "false"}, files={"file": ("call.wav", AGENT_LEFT, "audio/wav")}).json()
        for _ in range(100):
            call = client.get(f"/api/v1/calls/{made['id']}").json()
            if call["status"] != "transcribing":
                break
            time.sleep(0.05)
    assert call["status"] == "stored", call["error"]
    assert call["metadata"]["agent_channel"] == "left"
    assert call["transcript"][0]["content"] == ("From Scribe." if used == "elevenlabs" else "Thank you for calling Banyan Bank.")
    assert len(fake.requests) == (0 if used == "elevenlabs" else 2)
