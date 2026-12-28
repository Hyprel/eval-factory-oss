# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The audio judge only observes: two mono clips go out, scores or "could not judge" come back, never pass or fail."""
import json
import traceback

import httpx
import numpy as np
import pytest

from app import netguard
from app.eval import audio_judge as judge
from app.providers import llm
from app.voice_sim import audio

KEY = "test-key-123456"
LOUD = (8000 * np.sin(np.arange(16000) / 3)).astype(np.int16)
STEREO = audio.write_stereo(LOUD, np.concatenate([np.zeros(16000, np.int16), LOUD // 2]))
GOOD = {d: {"score": 4, "reason": "fine"} for d in judge.DIMENSIONS}


class Model:
    name = "fake/listener"

    def __init__(self, reply):
        self.reply, self.asked = reply, []

    async def ask(self, system, text, clips):
        self.asked.append((text, clips))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


async def test_scores_from_two_mono_clips_on_the_same_clock():
    model = Model(json.dumps(GOOD))
    verdict = await judge.judge_audio(STEREO, model=model, data_class="synthetic")
    assert (verdict.status, verdict.verdict_role, verdict.model) == ("scored", "observational", model.name)
    assert verdict.scores["tone"] == judge.DimensionScore(4, "fine")
    text, clips = model.asked[0]
    assert [c.speaker for c in clips] == ["agent", "caller"]
    assert [len(audio.read_wav(c.wav)) for c in clips] == [32000, 32000]
    assert "response times: [0]" in text


@pytest.mark.parametrize("reply", ["no json", json.dumps({}), json.dumps({**GOOD, "tone": {"score": 6}}),
                                   json.dumps({**GOOD, "tone": {"score": 3.5}}), json.dumps({**GOOD, "tone": {"score": True}}),
                                   json.dumps({**GOOD, "tone": {"score": "4"}}), RuntimeError(f"boom {KEY}")])
async def test_anything_unusable_is_no_judgement(reply):
    verdict = await judge.judge_audio(STEREO, model=Model(reply), data_class="synthetic")
    assert (verdict.status, verdict.scores) == ("could_not_judge", {})
    assert KEY not in repr(verdict)


@pytest.mark.parametrize("recording", [audio.write_stereo(LOUD, LOUD), audio.write_wav(LOUD), b"junk"])
async def test_without_two_channels_nothing_is_sent(recording):
    model = Model(json.dumps(GOOD))
    assert (await judge.judge_audio(recording, model=model, data_class="synthetic")).status == "could_not_judge"
    assert not model.asked


async def test_no_model_and_raw_data():
    verdict = await judge.judge_audio(STEREO, model=None, data_class="synthetic")
    assert verdict.status == "could_not_judge" and "No audio model" in verdict.reason
    model = Model(json.dumps(GOOD))
    with pytest.raises(llm.MaskingBlockedError):
        await judge.judge_audio(STEREO, model=model, data_class="raw")
    assert not model.asked
    with pytest.raises(TypeError):
        judge.AudioVerdict("scored", {}, "", "", verdict_role="gate")


async def test_openai_audio_request_and_failures(monkeypatch):
    calls = []
    answers = iter([httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]}), httpx.Response(429, text=KEY)])

    async def request(method, url, **kwargs):
        calls.append((url, kwargs))
        return next(answers)

    monkeypatch.setattr(netguard, "request", request)
    model = judge.OpenAIAudioModel(llm.LLMConfig("openai", "listen-1", KEY))
    clips = [judge.AudioClip("agent", b"a"), judge.AudioClip("caller", b"c")]
    assert await model.ask("system", "times", clips) == "hi"
    url, kwargs = calls[0]
    assert url == "https://api.openai.com/v1/chat/completions" and kwargs["https_unless_private"] is True
    parts = kwargs["json"]["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["text", "text", "input_audio", "text", "input_audio"]
    assert "agent" in parts[1]["text"] and parts[2]["input_audio"]["format"] == "wav"
    with pytest.raises(llm.LLMError) as caught:
        await model.ask("system", "times", clips)
    assert "429" in str(caught.value) and KEY not in str(caught.value)

    async def broken(*args, **kwargs):
        raise httpx.LocalProtocolError(f"Illegal header value Bearer {KEY}")

    monkeypatch.setattr(netguard, "request", broken)
    with pytest.raises(llm.LLMError) as caught:
        await model.ask("system", "times", clips)
    assert KEY not in "".join(traceback.format_exception(caught.value))


async def test_a_server_that_repeats_the_key_does_not_get_it_into_the_verdict(monkeypatch):
    said = json.dumps({**{d: {"score": 4, "reason": f"Bearer {KEY}"} for d in judge.DIMENSIONS}, "reason": KEY})

    async def request(*args, **kwargs):
        return httpx.Response(200, json={"choices": [{"message": {"content": said}}]})

    monkeypatch.setattr(netguard, "request", request)
    model = judge.OpenAIAudioModel(llm.LLMConfig("custom_openai", "listener", KEY, "https://models.example.com/v1"))
    verdict = await judge.judge_audio(STEREO, model=model, data_class="synthetic")
    assert verdict.status == "scored" and KEY not in repr(verdict)


async def test_a_silent_agent_is_not_scored():
    model = Model(json.dumps(GOOD))
    verdict = await judge.judge_audio(audio.write_stereo(LOUD, LOUD[:0]), model=model, data_class="synthetic")
    assert verdict.status == "could_not_judge" and not model.asked
