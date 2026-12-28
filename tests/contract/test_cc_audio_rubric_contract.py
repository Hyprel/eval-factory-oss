# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract: the call_audio data class, the native audio judge on telephony and mono recordings, audio delivery
on production calls, and the judge rubric for human contact center calls.

No Postgres or ClickHouse: rows live in an in-memory SQLite, recordings in a temporary folder, and what would reach
ClickHouse or a model is stubbed. Every name is made up.
  uv run --frozen pytest -q --noconftest -p no:cacheprovider tests/contract/test_cc_audio_rubric_contract.py
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import wave
from typing import Any

import numpy as np
import pytest
import sqlalchemy as sa
from pydantic import TypeAdapter
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import db as app_db
from app import recording_store, stack
from app.config import settings
from app.enums import CallEnvironment, CallStatus
from app.eval import audio_judge, engine, judge
from app.models import Agent, Base, CallLog, Project
from app.providers import llm
from app.routers import calls_read


@compiles(postgresql.JSONB, "sqlite")
def _as_json(element: Any, compiler: Any, **kw: Any) -> str:
    return "JSON"


DIMENSIONS = ("tone", "empathy", "pacing", "clarity", "interruption_handling")
CARD, EMAIL = "4111 1111 1111 1111", "priya.nair@example.com"


# the privacy gate

def test_call_audio_is_refused_unless_the_caller_allows_it():
    with pytest.raises(llm.MaskingBlockedError):
        llm.assert_route_allowed("call_audio")
    llm.assert_route_allowed("call_audio", allow_call_audio=True)


def test_allowing_call_audio_does_not_allow_raw_data():
    with pytest.raises(llm.MaskingBlockedError):
        llm.assert_route_allowed("raw", allow_call_audio=True)


def test_call_audio_is_never_kept_in_traces():
    assert "call_audio" in llm._UNTRACED


# recordings: a tone for speech, silence elsewhere

def _voice(rate: int, seconds: float, hz: int, spans: list[tuple[float, float]]) -> np.ndarray:
    pcm = np.zeros(int(rate * seconds), np.int16)
    for start, end in spans:
        a, b = int(start * rate), int(end * rate)
        pcm[a:b] = (8000 * np.sin(2 * np.pi * hz * np.arange(b - a) / rate)).astype(np.int16)
    return pcm


def _wav(rate: int, *channels: np.ndarray) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.stack(channels, axis=1).astype("<i2").tobytes())
    return out.getvalue()


# left speaks 0-1 s and 4-5 s, right speaks 1.5-2.5 s and 5.6-6.6 s: with right as the agent it answers after 500 and
# 600 ms; with left as the agent it answers once, after 1500 ms
def _left(rate: int) -> np.ndarray:
    return _voice(rate, 7, 220, [(0, 1), (4, 5)])


def _right(rate: int) -> np.ndarray:
    return _voice(rate, 7, 440, [(1.5, 2.5), (5.6, 6.6)])


def _stereo(rate: int = 16000) -> bytes:
    return _wav(rate, _left(rate), _right(rate))


class Listener:
    name = "stub-audio"

    def __init__(self) -> None:
        self.asked: list[tuple[str, list[Any]]] = []

    async def ask(self, system: str, text: str, clips: Any) -> str:
        self.asked.append((text, list(clips)))
        return json.dumps({**{name: {"score": 3, "reason": f"heard {name}"} for name in DIMENSIONS}, "reason": "overall"})


def _heard(model: Listener, speaker: str) -> tuple[float, float]:
    """(dominant pitch in Hz, length in seconds) of the clip the model was given for `speaker`, at any sample rate."""
    [clip] = [c for c in model.asked[0][1] if c.speaker == speaker]
    with wave.open(io.BytesIO(clip.wav)) as w:
        rate, pcm = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), "<i2")
    spectrum = np.abs(np.fft.rfft(pcm.astype(np.float64)))
    return float(np.argmax(spectrum) * rate / len(pcm)), len(pcm) / rate


def _response_times(model: Listener) -> list[int]:
    found = re.search(r"response times[^\[]*\[([^\]]*)\]", model.asked[0][0], re.I)
    assert found, model.asked[0][0]
    return [int(float(n)) for n in re.findall(r"-?[\d.]+", found.group(1))]


def _all_scored(verdict: Any) -> None:
    assert (verdict.status, verdict.reason if verdict.status != "scored" else "") == ("scored", "")
    assert {name: s.score for name, s in verdict.scores.items()} == {name: 3 for name in DIMENSIONS}


@pytest.mark.parametrize("channel", [{}, {"agent_channel": "right"}], ids=["default", "right"])
async def test_the_right_channel_is_the_agent(channel):
    model = Listener()
    _all_scored(await audio_judge.judge_audio(_stereo(), model=model, data_class="synthetic", **channel))
    assert _heard(model, "agent")[0] == pytest.approx(440, abs=3)
    assert _heard(model, "caller")[0] == pytest.approx(220, abs=3)
    assert _response_times(model) == pytest.approx([500, 600], abs=40)


async def test_agent_channel_left_swaps_the_clips_and_the_measured_times():
    model = Listener()
    _all_scored(await audio_judge.judge_audio(_stereo(), model=model, data_class="synthetic", agent_channel="left"))
    assert _heard(model, "agent")[0] == pytest.approx(220, abs=3)
    assert _heard(model, "caller")[0] == pytest.approx(440, abs=3)
    assert _response_times(model) == pytest.approx([1500], abs=40)


async def test_an_8khz_telephony_recording_is_scored_on_its_own_clock():
    model = Listener()
    _all_scored(await audio_judge.judge_audio(_stereo(8000), model=model, data_class="synthetic"))
    for speaker, hz in (("agent", 440), ("caller", 220)):
        pitch, seconds = _heard(model, speaker)
        assert pitch == pytest.approx(hz, abs=3), speaker
        assert seconds == pytest.approx(7, abs=0.1), speaker
    assert _response_times(model) == pytest.approx([500, 600], abs=60)


@pytest.mark.parametrize("rate", [16000, 8000])
async def test_mono_is_not_judged_by_default(rate):
    model = Listener()
    verdict = await audio_judge.judge_audio(_wav(rate, _right(rate)), model=model, data_class="synthetic")
    assert verdict.status == "could_not_judge"
    assert model.asked == []


@pytest.mark.parametrize("rate", [16000, 8000])
async def test_mono_is_scored_when_allowed(rate):
    model = Listener()
    _all_scored(await audio_judge.judge_audio(_wav(rate, _right(rate)), model=model, data_class="synthetic", allow_mono=True))
    assert len(model.asked) == 1 and model.asked[0][1]


async def test_the_audio_judge_refuses_call_audio_without_permission():
    model = Listener()
    with pytest.raises(llm.MaskingBlockedError):
        await audio_judge.judge_audio(_stereo(), model=model, data_class="call_audio")
    assert model.asked == []


async def test_the_audio_judge_takes_call_audio_with_permission():
    model = Listener()
    _all_scored(await audio_judge.judge_audio(_stereo(), model=model, data_class="call_audio", allow_call_audio=True))


# scoring a stored call

@pytest.fixture
def store(monkeypatch, tmp_path):
    """A database and a recording folder of the test's own, with nothing that reaches ClickHouse."""
    made = sa.create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    for table in Base.metadata.tables.values():  # SQLite has no arrays: they are kept as JSON while a test runs
        for column in table.columns:
            if isinstance(column.type, sa.ARRAY):
                monkeypatch.setattr(column, "type", sa.JSON())
    Base.metadata.create_all(made)
    sessions = sessionmaker(made, expire_on_commit=False, autoflush=False)

    @contextlib.contextmanager
    def scope():
        session = sessions()
        try:
            yield session
            session.commit()
        finally:
            session.close()

    for name, module in list(sys.modules.items()):
        if name == "app" or name.startswith("app."):
            if hasattr(module, "session_scope"):
                monkeypatch.setattr(module, "session_scope", scope)
    monkeypatch.setattr(app_db, "SessionLocal", sessions)
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(engine.conversations, "ensure_in_clickhouse", lambda *a, **k: None)
    monkeypatch.setattr(engine, "live_run", lambda *a, **k: None)
    monkeypatch.setattr(engine, "stored_results", lambda *a, **k: {})
    monkeypatch.setattr(engine, "mirror_results", lambda *a, **k: None)
    monkeypatch.setattr(engine, "reconcile_calls", lambda *a, **k: {})
    monkeypatch.setattr(stack, "judge_llm", lambda *a, **k: llm.LLMConfig(provider="openai", model="stub-audio", api_key="not-a-key"))
    monkeypatch.setattr(stack, "get_secret", lambda *a, **k: None)
    return scope


@pytest.fixture
def judged(monkeypatch):
    """The audio judge replaced by a stub: `calls` holds what it was asked, `answer` what it does next."""
    class Judged:
        calls: list[tuple[bytes, dict[str, Any]]] = []
        answer: Any = None

    seen = Judged()
    seen.calls = []
    real = audio_judge.judge_audio

    async def stub(stereo_wav: bytes, **kwargs: Any) -> Any:
        seen.calls.append((stereo_wav, kwargs))
        if isinstance(seen.answer, BaseException):
            raise seen.answer
        if seen.answer is not None:
            return seen.answer
        scores = {name: audio_judge.DimensionScore(n, f"{name}: the agent read card {CARD} and email {EMAIL} aloud.")
                  for name, n in zip(DIMENSIONS, (3, 3, 2, 4, 3))}
        return audio_judge.AudioVerdict("scored", scores, "overall", "stub-audio")

    for name, module in list(sys.modules.items()):
        if name.startswith("app.") and getattr(module, "judge_audio", None) is real:
            monkeypatch.setattr(module, "judge_audio", stub)
    return seen


OLD = [{"kind": "audio", "check": "tone", "name": "Tone", "text": "Tone", "status": "not_applicable", "explanation": "kept from before",
        "layer": 4, "verdict_role": "observational", "measured": 5, "threshold": None}]


async def _stored_call(scope: Any, *, provider: str = "contact_center", environment: CallEnvironment = CallEnvironment.PRODUCTION,
                       metadata: dict[str, Any] | None = None, recording: bool = True) -> int:
    with scope() as db:
        project = Project(name="Banyan Bank")
        db.add(project)
        db.flush()
        agent = Agent(project_id=project.id, name="Cards Desk", provider=provider)
        db.add(agent)
        db.flush()
        call = CallLog(project_id=project.id, agent_id=agent.id, source="api", external_id="cc-42", environment=environment, success=True,
                       status=CallStatus.RECEIVED, call_metadata=metadata or {},
                       transcript=[{"role": "caller", "content": "My card is blocked."}, {"role": "agent", "content": "I can help."}])
        db.add(call)
        db.flush()
        call_id, project_id = call.id, project.id
    if recording:
        uri = await recording_store.put(project_id, call_id, _stereo(8000))
        with scope() as db:
            db.get_one(CallLog, call_id).recording_path = uri
    return call_id


def _row(scope: Any, call_id: int) -> CallLog:
    with scope() as db:
        return db.get_one(CallLog, call_id)


@pytest.mark.parametrize("provider", ["contact_center", "vapi"])
@pytest.mark.parametrize("environment", [CallEnvironment.PRODUCTION, CallEnvironment.UNKNOWN])
async def test_scoring_a_recorded_call_listens_to_it_and_keeps_five_observations(store, judged, provider, environment):
    call_id = await _stored_call(store, provider=provider, environment=environment)
    await engine._evaluate_call(call_id, None)

    assert len(judged.calls) == 1
    wav, kwargs = judged.calls[0]
    assert wav[:4] == b"RIFF"
    assert kwargs["allow_mono"] is True
    assert kwargs["data_class"] == "call_audio"
    assert kwargs["allow_call_audio"] is True
    assert kwargs.get("agent_channel", "right") == "right"

    call = _row(store, call_id)
    assert (call.status, call.success) == (CallStatus.COMPLETED, True)
    checks = call.call_metadata["audio_delivery"]
    assert {c["check"]: c["measured"] for c in checks} == dict(zip(DIMENSIONS, (3, 3, 2, 4, 3)))
    assert len(checks) == 5
    for check in checks:
        assert check["verdict_role"] == "observational"
        assert check["kind"] == "audio"
        assert check["status"] not in ("pass", "fail")
        assert check["explanation"]


@pytest.mark.parametrize("channel", ["left", "right"])
async def test_the_agent_channel_comes_from_the_call(store, judged, channel):
    call_id = await _stored_call(store, metadata={"agent_channel": channel, "queue_name": "Cards Desk"})
    await engine._evaluate_call(call_id, None)
    assert [kwargs["agent_channel"] for _, kwargs in judged.calls] == [channel]
    assert _row(store, call_id).call_metadata["queue_name"] == "Cards Desk"


async def test_explanations_are_scrubbed_of_personal_data(store, judged, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    call_id = await _stored_call(store)
    await engine._evaluate_call(call_id, None)
    checks = _row(store, call_id).call_metadata["audio_delivery"]
    assert len(checks) == 5
    kept = json.dumps(checks)
    assert CARD not in kept and EMAIL not in kept
    assert "the agent read card" in kept  # scrubbed, not thrown away


async def test_explanations_are_kept_as_said_when_masking_is_off(store, judged, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)
    call_id = await _stored_call(store)
    await engine._evaluate_call(call_id, None)
    kept = json.dumps(_row(store, call_id).call_metadata["audio_delivery"])
    assert CARD in kept and EMAIL in kept


@pytest.mark.parametrize("answer", [RuntimeError("the audio model fell over"), llm.LLMError("stub-audio answered 500"),
                                    audio_judge.AudioVerdict("could_not_judge", {}, "No audio model is configured", "")],
                         ids=["crash", "model-error", "could-not-judge"])
async def test_listening_never_fails_the_call_or_changes_its_verdict(store, judged, answer):
    judged.answer = answer
    call_id = await _stored_call(store)
    await engine._evaluate_call(call_id, None)
    assert len(judged.calls) == 1
    call = _row(store, call_id)
    assert (call.status, call.success, call.error) == (CallStatus.COMPLETED, True, "")


@pytest.mark.parametrize("case", ["partial", "test", "no-recording"])
async def test_no_listening_and_no_overwrite(store, judged, case):
    call_id = await _stored_call(store, metadata={"audio_delivery": OLD}, recording=case != "no-recording",
                                 environment=CallEnvironment.TEST if case == "test" else CallEnvironment.PRODUCTION)
    await engine._evaluate_call(call_id, [999] if case == "partial" else None)
    assert judged.calls == []
    if case != "no-recording":
        assert _row(store, call_id).call_metadata["audio_delivery"] == OLD


def _detail(scope: Any, call_id: int, monkeypatch: Any) -> dict[str, Any]:
    """GET /calls/{id}'s answer, as the route's declared response type lets it out."""
    monkeypatch.setattr(calls_read, "_scores", lambda *a, **k: [])
    monkeypatch.setattr(calls_read.conversation_store, "transcript_of", lambda *a, **k: [])
    monkeypatch.setattr(calls_read.call_link, "unscored_metrics", lambda *a, **k: [])
    with scope() as db:
        answer = calls_read.detail(db, db.get_one(CallLog, call_id))
    return TypeAdapter(calls_read.CallDetail).dump_python(TypeAdapter(calls_read.CallDetail).validate_python(answer))


async def test_call_detail_shows_the_audio_delivery(store, judged, monkeypatch):
    call_id = await _stored_call(store)
    await engine._evaluate_call(call_id, None)
    shown = _detail(store, call_id, monkeypatch)["audio_delivery"]
    assert {c["check"]: c["measured"] for c in shown} == dict(zip(DIMENSIONS, (3, 3, 2, 4, 3)))


async def test_call_detail_of_a_call_never_listened_to_has_an_empty_audio_delivery(store, monkeypatch):
    call_id = await _stored_call(store, recording=False)
    assert _detail(store, call_id, monkeypatch)["audio_delivery"] == []


# the rubric for human contact center calls

@pytest.mark.parametrize("provider,human", [("contact_center", True), ("custom", False), ("vapi", False), (None, False)])
def test_data_for_call_says_whether_it_is_a_contact_center_call(provider, human):
    agent = None if provider is None else Agent(id=1, project_id=1, name="Desk", provider=provider, description="", provider_config={})
    call = CallLog(id=1, project_id=1, agent_id=1 if agent else None, source="api", external_id="cc-1", transcript=[{"role": "agent", "content": "Hello."}],
                   call_metadata={}, dynamic_variables={}, latency={}, duration_s=4.0, ended_reason="")
    assert engine.data_for_call(call, agent).get("is_contact_center") is human


async def _judge_prompt(monkeypatch: Any, **data: Any) -> str:
    """Everything the judge model is sent for one metric."""
    sent: list[str] = []

    async def reply(cfg: Any, messages: list[dict[str, Any]], *args: Any, **kwargs: Any) -> dict[str, Any]:
        for message in messages:
            content = message["content"]
            sent.append(content if isinstance(content, str) else "\n\n".join(p["text"] for p in content))
        return {"text": json.dumps({"applicable": True, "quotes": [], "explanation": "ok", "value": True}), "tool_calls": [], "raw": None}

    monkeypatch.setattr(judge, "chat_turn", reply)
    metric = {"name": "Correct fee information", "prompt": "Pass if every fee stated matches policy.", "eval_type": "binary",
              "pass_condition": {"op": "==", "value": True}}
    call = {"mode": "voice", "source": "production", "agent_description": "The late fee is 500 rupees.", "metadata": {}, "dynamic_variables": {},
            "transcript": "Agent: Your late fee is 500 rupees.", "call_duration": 9, **data}
    verdict = await judge.judge(llm.LLMConfig(provider="openai", model="stub", api_key="not-a-key"), metric, call, data_class="masked")
    assert sent, verdict.explanation
    return "\n".join(sent)


def _added(prompt: str, without: str) -> str:
    """The lines of `prompt` that `without` does not have."""
    before = set(without.splitlines())
    return "\n".join(line for line in prompt.splitlines() if line not in before)


async def test_the_judge_is_told_a_human_call_has_no_tool_records(monkeypatch):
    plain = await _judge_prompt(monkeypatch)
    note = _added(await _judge_prompt(monkeypatch, is_contact_center=True), plain)
    assert note, "nothing was added for a contact center call"
    for said in (r"human", r"contact[- ]cent(er|re)", r"tool (call|result)", r"\b(not|never|don't)\b[^.]*\b(penali[sz]|fail|mark[^.]{0,20}down)",
                 r"account|CRM", r"polic", r"\bfees?\b", r"contradict"):
        assert re.search(said, note, re.I), f"the note does not mention {said!r}: {note}"


@pytest.mark.parametrize("data", [{}, {"is_contact_center": False}], ids=["absent", "false"])
async def test_an_ai_call_gets_no_contact_center_note(monkeypatch, data):
    assert not re.search(r"contact[- ]cent(er|re)", await _judge_prompt(monkeypatch, **data), re.I)
