# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Real response latency for ElevenLabs calls.

ElevenLabs gives each transcript turn a whole-second start (`time_in_call_secs`) and no end or word timestamps, so the
turns are timed from the call's own audio: Scribe's word timestamps are matched to the ElevenLabs turns' words in
order, and each turn starts at its first matched word and ends at its last. ElevenLabs is never called.
"""
import secrets
import time

import httpx
import pytest
from app.services import ingest as ingestion
from app import recordings
from app import elevenlabs_import
from app.db import session_scope
from app.integrations import elevenlabs
from app.integrations.elevenlabs import ElevenLabsClient, align_turns, conversation_to_record
from app.latency import latency_stats, measured_latency
from app.latency_backfill import backfill_elevenlabs_latency
from app.main import app
from app.models import CallLog, Metric, Score
from app.recordings import RecordingError
from conftest import sign_in
from real_audio import mp3
from fastapi.testclient import TestClient
from sqlalchemy import select

EL_ID = "agent_01jxyz8k2m3n4p5q6r7s8t9v0w"
MP3 = mp3()  # a tag and MPEG frames: a body with no frames is "no audio"

# As GET /v1/convai/conversations/{id} returns it: whole-second starts only (a real call has the same shape)
CONV = {
    "conversation_id": "conv_timed_1", "agent_id": EL_ID, "status": "done", "has_audio": True,
    "metadata": {"call_duration_secs": 21, "start_time_unix_secs": 1765000000},
    "transcript": [
        {"role": "agent", "message": "Welcome to Kaveri Bank. How can I help you today?", "time_in_call_secs": 0},
        {"role": "user", "message": "I want to check my savings balance.", "time_in_call_secs": 3},
        {"role": "agent", "message": "Sure. Your balance is 52,310.75 rupees.", "time_in_call_secs": 6,
         "tool_calls": [{"tool_name": "balance", "params_as_json": "{}", "request_id": "r1"}]},
        {"role": "user", "message": "Thanks, that's all.", "time_in_call_secs": 12},
        {"role": "agent", "message": "Thank you for calling. Goodbye!", "time_in_call_secs": 14},
    ],
}


def scribe_words(*spoken: tuple[float, str], word_s: float = 0.3) -> dict:
    """Scribe's reply for the call audio: each (start, text) run of words, a word every `word_s` seconds."""
    words = []
    for start, text in spoken:
        t = start
        for token in text.split():
            if words:
                words.append({"text": " ", "start": words[-1]["end"], "end": t, "type": "spacing"})
            words.append({"text": token, "start": round(t, 2), "end": round(t + word_s - 0.05, 2), "type": "word"})
            t += word_s
    return {"language_code": "en", "words": words}


# What the audio says, with Scribe's usual differences: numbers spelt out, a filler word, different punctuation
AUDIO = scribe_words(
    (0.3, "Welcome to Kaveri Bank, how can I help you today?"),  # 10 words: ends 3.25
    (4.1, "Um, I want to check my savings balance."),              # 8 words: ends 6.45
    (7.6, "Sure. Your balance is fifty-two thousand three hundred ten rupees seventy five paise."),  # 13 words
    (13.2, "Thanks, that's all."),                                  # 3 words: ends 14.05
    (15.0, "Thank you for calling. Goodbye!"),
)


def spoken(transcript):
    return [t for t in transcript if t["role"] in ("agent", "caller")]


def test_turns_take_their_times_from_the_matching_words():
    rec = conversation_to_record(CONV)
    timed, aligned, total = align_turns(rec["transcript"], AUDIO)
    assert (aligned, total) == (5, 5)
    turns = spoken(timed)
    assert [(t["start_time"], t["end_time"]) for t in turns] == [
        (0.3, 3.25), (4.4, 6.45), (7.6, 10.55), (13.2, 14.05), (15.0, 16.45)]
    # the caller turn starts at "I" (the filler is not in the ElevenLabs text); the agent's number is spoken differently,
    # so that turn ends at its last matched word ("rupees")
    assert [t["role"] for t in timed] == ["agent", "caller", "tool_call", "agent", "caller", "agent"]
    assert timed[2]["start_time"] == 6  # tool turns keep their ElevenLabs instant
    assert measured_latency(timed)["turn_ms"] == [1150, 950]


def test_a_turn_the_audio_does_not_have_stays_untimed_and_gives_no_latency():
    rec = conversation_to_record(CONV)
    audio = scribe_words((0.3, "Welcome to Kaveri Bank, how can I help you today?"), (4.1, "I want to check my savings balance."),
                         (13.2, "Thanks, that's all."), (15.0, "Thank you for calling. Goodbye!"))
    timed, aligned, total = align_turns(rec["transcript"], audio)
    assert (aligned, total) == (4, 5)
    turns = spoken(timed)
    assert turns[2]["end_time"] is None and turns[2]["start_time"] == 6  # the balance answer is not in the audio
    # the caller's "Thanks" has no measured agent reply before it, and the one after it is measured
    assert measured_latency(timed)["turn_ms"] == [950]
    assert latency_stats([{"role": "caller", "start_time": 1.0, "end_time": 2.0}, {"role": "agent", "start_time": None, "end_time": None}]) == {}


def test_no_words_means_nothing_is_timed():
    rec = conversation_to_record(CONV)
    timed, aligned, total = align_turns(rec["transcript"], {"words": []})
    assert aligned == 0 and timed == rec["transcript"]


def test_alignment_of_a_long_call_stays_fast():
    lines = [(i * 6.0, f"line {i} about the card the account and the balance of the customer number {i}") for i in range(400)]
    conv = {"transcript": [{"role": "agent" if i % 2 else "user", "message": text, "time_in_call_secs": int(start)} for i, (start, text) in enumerate(lines)]}
    rec = conversation_to_record(conv)
    began = time.perf_counter()
    _, aligned, total = align_turns(rec["transcript"], scribe_words(*lines, word_s=0.25))
    assert aligned == total == 400 and time.perf_counter() - began < 5


class FakeScribe:
    def __init__(self, reply: dict):
        self.reply, self.forms = reply, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/speech-to-text"
        boundary = request.headers["content-type"].split("boundary=", 1)[1]
        form = {}
        for part in request.content.decode("latin-1").split("--" + boundary)[1:]:
            if 'name="' in part and "filename=" not in part:
                form[part.split('name="', 1)[1].split('"', 1)[0]] = part.split("\r\n\r\n", 1)[1].removesuffix("\r\n")
        self.forms.append(form)
        return httpx.Response(200, json=self.reply)


@pytest.fixture()
def platform(monkeypatch):
    state = {"audio": {CONV["conversation_id"]: MP3}, "conversations": {CONV["conversation_id"]: CONV}}

    async def list_conversations(self, agent_id=None, limit=50):
        return [{"conversation_id": cid, "status": "done"} for cid in state["conversations"]]

    async def get_conversation(self, cid):
        return state["conversations"][cid]

    async def download(url, headers=None):
        cid = url.rsplit("/conversations/", 1)[1].split("/", 1)[0]
        if cid not in state["audio"]:
            raise RecordingError("The recording link answered 404")
        return state["audio"][cid]

    monkeypatch.setattr(ElevenLabsClient, "list_conversations", list_conversations)
    monkeypatch.setattr(ElevenLabsClient, "get_conversation", get_conversation)
    monkeypatch.setattr(recordings, "download", download)
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    fake = FakeScribe(AUDIO)
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    monkeypatch.setattr(elevenlabs, "http", lambda: client)
    state["scribe"] = fake
    return state


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"EL timings {secrets.token_hex(3)}")
        assert c.post("/api/v1/credentials", json={"provider": "elevenlabs", "secret": "sk_test"}).status_code == 200
        c.agent = c.post("/api/v1/agents", json={"name": "Asha", "provider": "elevenlabs", "provider_config": {"agent_id": EL_ID}}).json()["id"]
        c.project = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def until(check, what: str, seconds: float = 5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        got = check()
        if got:
            return got
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def test_a_synced_call_gets_real_response_latency_from_its_audio(client, platform):
    (cid,) = client.post("/api/v1/calls/sync", json={"agent_id": client.agent, "evaluate": False}).json()["ids"]
    call = until(lambda: (c := client.get(f"/api/v1/calls/{cid}").json())["latency"] and c, "the timings")
    assert call["latency"]["turn_ms"] == [1150, 950] and call["latency"]["avg_ms"] == 1050
    assert [t["end_time"] for t in spoken(call["transcript"])] == [3.25, 6.45, 10.55, 14.05, 16.45]
    assert call["metadata"]["timings"] == {"source": "audio", "aligned_turns": 5, "spoken_turns": 5}
    (form,) = platform["scribe"].forms
    # words with times only: no diarization or role detection (the ElevenLabs transcript already says who spoke)
    assert form["timestamps_granularity"] == "word" and "diarize" not in form and "detect_speaker_roles" not in form


def test_a_simulated_call_is_not_timed(client, platform):
    with session_scope() as db:
        call = ingestion._upsert(db, client.project, client.agent, "elevenlabs", {**conversation_to_record(CONV), "external_id": "sim-1"})
        call.environment = "simulation"
        call.recording_path = ""
        cid = call.id
    import asyncio
    assert asyncio.run(elevenlabs_import.add_timings(cid)) is False
    assert platform["scribe"].forms == []


@pytest.fixture()
def old_call(client, platform):
    """A synced call stored before this fix: no end times, no latency, no stored audio, and a latency score of N/A."""
    with session_scope() as db:
        rec = {**conversation_to_record(CONV), "external_id": CONV["conversation_id"]}
        call = ingestion._upsert(db, client.project, client.agent, "elevenlabs", rec)
        call.status, call.success = "completed", None
        latency = db.scalars(select(Metric).where(Metric.project_id == client.project, Metric.builtin_key == "response_latency")).one()
        db.add(Score(project_id=client.project, call_log_id=call.id, metric_id=latency.id, metric_name=latency.name, metric_slug=latency.slug,
                     metric_type="custom_code", eval_type="numeric", value=None, passed=None, status="not_applicable",
                     explanation="No timing was recorded for this call."))
        return {"id": call.id, "project": client.project, "metric": latency.id}


async def test_backfill_dry_run_counts_calls_to_time_and_calls_nothing(old_call, platform):
    report = await backfill_elevenlabs_latency(dry_run=True, project_id=old_call["project"], timings=True)
    assert report[old_call["project"]] == {"calls": 0, "rescored": 0, "to_time": 1}
    assert platform["scribe"].forms == []
    with session_scope() as db:
        assert db.get(CallLog, old_call["id"]).recording_path in (None, "")


async def test_backfill_times_old_calls_and_rescores_their_latency(old_call, platform):
    report = await backfill_elevenlabs_latency(project_id=old_call["project"], timings=True)
    row = report[old_call["project"]]
    assert (row["calls"], row["rescored"], row["timed"], row["no_audio"]) == (0, 1, 1, 0)
    with session_scope() as db:
        call = db.get(CallLog, old_call["id"])
        assert call.recording_path and call.latency["turn_ms"] == [1150, 950]
        score = db.scalars(select(Score).where(Score.call_log_id == call.id, Score.metric_id == old_call["metric"])).one()
        assert score.value == 1050 and score.passed is True
    again = await backfill_elevenlabs_latency(project_id=old_call["project"], timings=True)
    assert old_call["project"] not in again  # nothing left to do
    assert len(platform["scribe"].forms) == 1


async def test_backfill_counts_calls_elevenlabs_has_no_audio_for(old_call, platform):
    platform["audio"].clear()
    report = await backfill_elevenlabs_latency(project_id=old_call["project"], timings=True)
    assert report[old_call["project"]] == {"calls": 0, "rescored": 0, "verdicts_changed": 0, "timed": 0, "untimed": 0, "no_audio": 1}
    assert platform["scribe"].forms == []


async def test_backfill_sends_a_call_to_scribe_once_even_when_its_words_do_not_match(old_call, platform):
    platform["scribe"].reply = {"words": [{"text": "Unrelated", "start": 0.1, "end": 0.5, "type": "word"}]}
    report = await backfill_elevenlabs_latency(project_id=old_call["project"], timings=True)
    assert (report[old_call["project"]]["timed"], report[old_call["project"]]["untimed"]) == (0, 1)
    with session_scope() as db:
        call = db.get(CallLog, old_call["id"])
        assert call.latency == {} and call.call_metadata["timings"]["aligned_turns"] == 0
    again = await backfill_elevenlabs_latency(project_id=old_call["project"], timings=True)
    assert old_call["project"] not in again and len(platform["scribe"].forms) == 1


def test_an_untimed_caller_turn_ends_the_measured_wait():
    """A timed caller turn, then one not found in the audio, then the agent: the reply's wait is unknown (it would
    otherwise include the second turn's speaking time, the original bug's original symptom)."""
    tr = [{"role": "caller", "content": "hi", "start_time": 0.0, "end_time": 1.0},
          {"role": "caller", "content": "card blocked yesterday", "start_time": 2, "end_time": None},
          {"role": "agent", "content": "sure", "start_time": 6.5, "end_time": 7.0}]
    assert measured_latency(tr) == {}
    assert latency_stats(tr) == {}
