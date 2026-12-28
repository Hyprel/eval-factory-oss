# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ElevenLabs latency, interim fix: ElevenLabs transcripts give each turn a start time only, so no
response latency is computed for them and the starter latency metric reports N/A instead of a false Failed."""
from app.services import ingest as ingestion
from app.db import session_scope
from app.eval import engine
from app.eval.builtin import STARTER_METRICS
from app.eval.context import build_data
from app.integrations.elevenlabs import conversation_to_record
from app.main import app
from fastapi.testclient import TestClient
from conftest import sign_in

CONV = {
    "conversation_id": "conv_lat_1",
    "status": "done",
    "metadata": {"call_duration_secs": 20, "start_time_unix_secs": 1765000000},
    "transcript": [
        {"role": "agent", "message": "Hello, how can I help?", "time_in_call_secs": 0},
        {"role": "user", "message": "I want to check my balance, please, for my savings account.", "time_in_call_secs": 3},
        {"role": "agent", "message": "Sure, one moment.", "time_in_call_secs": 9},
        {"role": "user", "message": "Thanks.", "time_in_call_secs": 12},
    ],
}
LATENCY = next(m for m in STARTER_METRICS if m["builtin_key"] == "response_latency")


def test_elevenlabs_turns_have_no_made_up_end_time():
    rec = conversation_to_record(CONV)
    spoken = [t for t in rec["transcript"] if t["role"] in ("agent", "caller")]
    assert [t["start_time"] for t in spoken] == [0, 3, 9, 12]
    assert all(t["end_time"] is None for t in spoken)
    assert rec["latency"] == {} and rec["duration_s"] == 20


def test_upsert_computes_no_latency_without_real_end_times():
    with TestClient(app) as c:
        sign_in(c, "EL latency")
        project_id = c.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        call = ingestion._upsert(db, project_id, None, "elevenlabs", conversation_to_record(CONV))
        assert call.latency == {}
        # a transcript whose turns all end where they start (old ElevenLabs rows, [mm:ss] text) has no real end
        # times either: start-to-start gaps would count the caller's speaking time as agent latency
        flat = [{"role": "caller", "content": "hi", "start_time": 1.0, "end_time": 1.0},
                {"role": "agent", "content": "hello", "start_time": 5.0, "end_time": 5.0}]
        assert ingestion._upsert(db, project_id, None, "api", {"external_id": "flat-1", "transcript": flat}).latency == {}
        # real end times still give the response gap
        timed = [{"role": "caller", "content": "hi", "start_time": 1.0, "end_time": 2.0},
                 {"role": "agent", "content": "hello", "start_time": 2.8, "end_time": 4.0}]
        assert ingestion._upsert(db, project_id, None, "api", {"external_id": "timed-1", "transcript": timed}).latency["turn_ms"] == [800]


async def test_latency_metric_is_not_applicable_without_timings():
    rec = conversation_to_record(CONV)
    data = build_data(source="production", mode="voice", transcript=rec["transcript"], duration_s=20, ended_reason="", latency=rec["latency"])
    r = await engine.score_one({**LATENCY, "id": 1}, data, None)
    assert r["status"] == "not_applicable" and r["passed"] is None and r["value"] is None


async def test_latency_metric_still_scores_measured_calls():
    data = build_data(source="production", mode="voice", transcript=[], duration_s=20, ended_reason="", latency={"turn_ms": [4000, 3000]})
    r = await engine.score_one({**LATENCY, "id": 1}, data, None)
    assert r["status"] == "ok" and r["value"] == 3500 and r["passed"] is False


def test_observe_with_elevenlabs_transcript_keeps_a_duration():
    """POST /observability/v1/observe with transcript_type elevenlabs: duration from the last turn's start."""
    with TestClient(app) as c:
        sign_in(c, "EL observe")
        key = c.post("/api/v1/api-keys", json={"name": "el"}).json()["key"]
        agent = c.post("/api/v1/agents", json={"name": "EL obs", "provider": "elevenlabs"}).json()
        resp = c.post("/observability/v1/observe/", headers={"X-API-Key": key, "Authorization": ""},
                      json={"agent": agent["id"], "call_id": "el-obs-1", "transcript_type": "elevenlabs", "transcript_json": CONV["transcript"]})
        assert resp.status_code == 201, resp.text
        call = c.get(f"/api/v1/calls/{resp.json()['id']}").json()
        assert call["duration_s"] == 12 and call["latency"] == {}
