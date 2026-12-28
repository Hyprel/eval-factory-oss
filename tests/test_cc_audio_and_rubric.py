# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A recorded production or contact center call is listened to (observed only), and a human representative is not failed
for the tool calls a transcript of theirs cannot hold."""
from __future__ import annotations

import asyncio
import io
import json
import secrets
import wave

import numpy as np
import pytest
from app import recording_store
from app.config import settings
from app.db import session_scope
from app.eval import audio_judge, engine, judge
from app.main import app
from app.models import Agent, CallLog
from app.providers import llm
from app.voice_sim import audio
from conftest import sign_in
from fastapi.testclient import TestClient

LOUD = (8000 * np.sin(np.arange(16000) / 3)).astype(np.int16)
QUIET = np.zeros(16000, np.int16)
GOOD = json.dumps({d: {"score": 4, "reason": "fine"} for d in audio_judge.DIMENSIONS})


class Listener:
    name = "fake/listener"

    def __init__(self, reply=GOOD):
        self.reply, self.asked = reply, []

    async def ask(self, system, text, clips):
        self.asked.append((system, text, clips))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _wav(channels: list[np.ndarray], rate: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.stack(channels, axis=1).astype("<i2").tobytes())
    return out.getvalue()


def test_call_audio_goes_only_when_asked_and_raw_never():
    for refused in ("call_audio", "raw"):
        with pytest.raises(llm.MaskingBlockedError):
            llm.assert_route_allowed(refused)  # pyright: ignore[reportArgumentType]
    llm.assert_route_allowed("call_audio", allow_call_audio=True)
    with pytest.raises(llm.MaskingBlockedError):
        llm.assert_route_allowed("raw", allow_call_audio=True, allow_source_code=True)
    assert "call_audio" in llm._UNTRACED and "call_audio" not in llm._SENDABLE


@pytest.mark.parametrize("rate", [8000, 22050, 24000, 44100, 48000])
async def test_common_sample_rates_are_heard_at_16k(rate):
    tone = (8000 * np.sin(np.arange(rate) / 3)).astype(np.int16)
    model = Listener()
    verdict = await audio_judge.judge_audio(_wav([tone, tone // 2], rate), model=model, data_class="synthetic")
    assert verdict.status == "scored", verdict.reason
    assert all(abs(len(audio.read_wav(c.wav)) - 16000) <= 2 for c in model.asked[0][2])


async def test_the_agent_on_the_left_is_the_one_heard_and_timed():
    # the agent speaks first on the left; the caller, on the right, answers: read the other way round, the times differ
    stereo = _wav([np.concatenate([LOUD, QUIET, QUIET]), np.concatenate([QUIET, QUIET, LOUD // 2])], 16000)
    heard = {}
    for side in ("left", "right"):
        model = Listener()
        await audio_judge.judge_audio(stereo, model=model, data_class="synthetic", agent_channel=side)
        _, text, clips = model.asked[0]
        heard[side] = (text, {c.speaker: int(np.abs(audio.read_wav(c.wav)).max()) for c in clips})
    assert heard["left"][1]["agent"] > heard["left"][1]["caller"]
    assert heard["right"][1]["agent"] < heard["right"][1]["caller"]
    assert "response times: []" in heard["left"][0]  # nobody answered the caller, who spoke last
    assert "response times: [1000]" in heard["right"][0]


@pytest.mark.parametrize("recording", [_wav([LOUD], 8000), _wav([LOUD, LOUD], 16000)])
async def test_a_single_track_is_sent_as_one_clip_only_when_allowed(recording):
    model = Listener()
    refused = await audio_judge.judge_audio(recording, model=model, data_class="synthetic")
    assert refused.status == "could_not_judge" and not model.asked
    verdict = await audio_judge.judge_audio(recording, model=model, data_class="synthetic", allow_mono=True)
    assert verdict.status == "scored", verdict.reason
    system, text, clips = model.asked[0]
    assert [c.speaker for c in clips] == ["agent"]
    assert "single-channel" in text and "two recordings" not in system


def test_only_a_contact_center_call_gets_the_note():
    call = CallLog(transcript=[{"role": "agent", "content": "Your card is blocked."}], call_metadata={})
    for provider, expected in (("contact_center", True), ("vapi", False)):
        data = engine.data_for_call(call, Agent(name="a", provider=provider))
        sent = judge.build_judge_messages({"name": "m", "prompt": "p"}, data)[1]["content"]
        assert (judge.CONTACT_CENTER_NOTE in sent) is expected


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"CC audio {secrets.token_hex(4)}")
        yield c


def _recorded(client, **fields) -> int:
    queue = client.post("/api/v1/agents", json={"name": "Meridian Support", "provider": "contact_center"}).json()
    with session_scope() as db:
        project_id = db.get_one(Agent, queue["id"]).project_id
        call = CallLog(project_id=project_id, agent_id=queue["id"], source="upload",
                       transcript=[{"role": "agent", "content": "Hello."}], **fields)
        db.add(call)
        db.flush()
        call.recording_path = recording_store.get_store().put(project_id, call.id, _wav([LOUD, LOUD // 2], 8000))
        return call.id


def _listens(monkeypatch, listener: Listener) -> None:
    monkeypatch.setattr(audio_judge, "audio_model_config", lambda db, project: llm.LLMConfig("openai", "listen-1", "k"))
    monkeypatch.setattr(audio_judge, "OpenAIAudioModel", lambda cfg: listener)


def test_a_recorded_call_is_listened_to_without_changing_its_outcome(client, monkeypatch):
    listener = Listener()
    _listens(monkeypatch, listener)
    cid = _recorded(client, call_metadata={"agent_channel": "left"})
    success = asyncio.run(engine.evaluate_call(cid))
    got = client.get(f"/api/v1/calls/{cid}").json()
    assert (got["status"], got["success"]) == ("completed", success)
    assert [c["check"] for c in got["audio_delivery"]] == list(audio_judge.DIMENSIONS)
    assert {(c["kind"], c["verdict_role"], c["status"], c["measured"]) for c in got["audio_delivery"]} == {
        ("audio", "observational", "not_applicable", 4)}

    # re-scoring some metrics leaves what was heard, and it is no input of a score
    listener.asked.clear()
    asyncio.run(engine.evaluate_call(cid, []))
    assert not listener.asked
    assert client.get(f"/api/v1/calls/{cid}").json()["audio_delivery"] == got["audio_delivery"]
    with session_scope() as db:
        call = db.get_one(CallLog, cid)
        before = engine.conversations.inputs_sha256(call)
        call.call_metadata = {k: v for k, v in call.call_metadata.items() if k != "audio_delivery"}
        assert engine.conversations.inputs_sha256(call) == before


def test_a_reason_that_repeats_the_call_is_masked(client, monkeypatch):
    said = json.dumps({d: {"score": 2, "reason": "rushed through jane.doe@example.com"} for d in audio_judge.DIMENSIONS})
    _listens(monkeypatch, Listener(said))
    cid = _recorded(client)
    monkeypatch.setattr(settings, "pii_masking", True)
    asyncio.run(engine.evaluate_call(cid))
    with session_scope() as db:
        stored = db.get_one(CallLog, cid).call_metadata["audio_delivery"]
    assert len(stored) == 5 and "jane.doe@example.com" not in json.dumps(stored)


def test_a_judge_that_fails_leaves_the_call_completed(client, monkeypatch):
    _listens(monkeypatch, Listener(RuntimeError("boom")))
    cid = _recorded(client)
    asyncio.run(engine.evaluate_call(cid))
    got = client.get(f"/api/v1/calls/{cid}").json()
    assert got["status"] == "completed"
    assert [(c["check"], c["measured"]) for c in got["audio_delivery"]] == [("audio", None)]
    assert "could not be used" in got["audio_delivery"][0]["explanation"]

    async def broken(*args, **kwargs):
        raise OSError("storage is down")

    monkeypatch.setattr(recording_store, "read", broken)
    other = _recorded(client)
    asyncio.run(engine.evaluate_call(other))
    got = client.get(f"/api/v1/calls/{other}").json()
    assert (got["status"], got["audio_delivery"]) == ("completed", [])


@pytest.mark.parametrize("off", ["switch", "test call"])
def test_nothing_is_sent_for_a_test_call_or_when_switched_off(client, monkeypatch, off):
    listener = Listener()
    _listens(monkeypatch, listener)
    if off == "switch":
        monkeypatch.setattr(settings, "allow_audio_judging", False)
    cid = _recorded(client, environment="test" if off == "test call" else "production")
    asyncio.run(engine.evaluate_call(cid))
    assert not listener.asked
    assert client.get(f"/api/v1/calls/{cid}").json()["audio_delivery"] == []
