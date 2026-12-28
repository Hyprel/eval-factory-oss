# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""a conversation stored without scoring (evaluate=false, or nothing to score) gets the terminal status
"stored", on every way in, instead of staying "received" (which reads as "about to be scored") for good. "received"
still means scoring is on its way, and a stored conversation can be scored later: Score again, or a re-send with
evaluate=true. Nothing here calls a model or the network."""
import asyncio
import json
import secrets
import time
import uuid

import pytest
from background import Asked, taken
from app.connectors import records
from app.connectors.base import SourceConfig
from app.services import ingest as ingestion
from app.services import recording as recording_service
from app.services import trace_scoring
from app import stack
from app.db import session_scope
from app.integrations import bolna
from app.integrations.elevenlabs import ElevenLabsClient
from app.integrations.vapi import VapiClient
from app import main
from app.main import app
from app.models import CallLog
from fastapi.testclient import TestClient

from conftest import sign_in
from real_audio import mp3

MP3 = mp3(frames=40)
TURNS = [{"role": "agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 1.5},
         {"role": "caller", "content": "My balance please.", "start_time": 2.0, "end_time": 3.0}]
VAPI_ID = str(uuid.uuid4())
BOLNA_ID = str(uuid.uuid4())
EL_ID = "agent_01jxyz8k2m3n4p5q6r7s8t9v0w"


@pytest.fixture()
def client(monkeypatch):
    """Scoring is recorded, not run; recordings are not fetched."""
    with TestClient(app) as c:
        sign_in(c, f"Not scored {secrets.token_hex(3)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        c.scored = Asked()
        yield c


def add(client, ext, turns=TURNS, **fields):
    r = client.post("/api/v1/calls/add", data={"external_id": ext, "transcript": json.dumps(turns), **fields})
    assert r.status_code == 200, r.text
    return r.json()


def status(cid: int) -> str:
    with session_scope() as db:
        return db.get(CallLog, cid).status


def listed(client, cid: int, **params) -> list[int]:
    return [c["id"] for c in client.get("/api/v1/calls", params={"limit": 200, **params}).json() if c["id"] == cid]


def test_a_transcript_added_with_evaluate_false_is_stored_not_scored(client):
    made = add(client, f"ns-{secrets.token_hex(4)}", evaluate="false")
    assert made["status"] == "stored" and client.scored == []
    call = client.get(f"/api/v1/calls/{made['id']}").json()
    assert call["status"] == "stored" and call["success"] is None and not call["unscored"]
    assert listed(client, made["id"], success="none") == [made["id"]]  # the "Not scored" filter finds it


def test_a_transcript_added_to_be_scored_is_received(client):
    made = add(client, f"ns-{secrets.token_hex(4)}")
    assert made["status"] == "received" and client.scored == [made["id"]]


@pytest.mark.parametrize("state", ["received", "transcribing", "evaluating"])
def test_the_not_scored_filter_leaves_out_what_is_in_progress(client, state):
    cid = add(client, f"ns-{secrets.token_hex(4)}")["id"]
    with session_scope() as db:
        db.get(CallLog, cid).status = state
    assert listed(client, cid) == [cid] and listed(client, cid, success="none") == []
    assert client.get("/api/v1/calls", params={"success": "none", "paged": True}).json()["total"] == 0


def test_a_stored_call_resent_with_evaluate_true_is_scored(client):
    ext = f"ns-{secrets.token_hex(4)}"
    cid = add(client, ext, evaluate="false")["id"]
    again = add(client, ext)  # identical inputs: a stored call was never scored, so it is scored now
    assert again["id"] == cid and again["status"] == "received" and client.scored == [cid]


def test_score_again_scores_a_stored_call(client):
    cid = add(client, f"ns-{secrets.token_hex(4)}", evaluate="false")["id"]
    r = client.post(f"/api/v1/calls/{cid}/evaluate", json={})
    assert r.status_code == 202 and r.json()["status"] == "evaluating", r.text
    assert client.scored == [cid]


def test_a_resend_with_evaluate_false_keeps_a_scored_call_completed(client):
    ext = f"ns-{secrets.token_hex(4)}"
    cid = add(client, ext)["id"]
    with session_scope() as db:
        db.get(CallLog, cid).status = "completed"
    add(client, ext, TURNS + [{"role": "agent", "content": "Anything else?"}], evaluate="false")
    assert status(cid) == "completed"  # its results stay (marked stale), not turned into "not scored"


def test_audio_alone_with_no_transcription_is_stored(client):
    r = client.post("/api/v1/calls/add", data={"external_id": f"ns-{secrets.token_hex(4)}"}, files={"file": ("call.mp3", MP3, "audio/mpeg")})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "stored" and "warning" in r.json() and client.scored == []


@pytest.mark.parametrize("evaluate,expected", [("false", "stored"), ("true", "received")])
def test_a_transcribed_upload_is_stored_unless_scoring_was_asked_for(client, monkeypatch, evaluate, expected):
    async def scribe(*args, **kwargs):
        return TURNS

    monkeypatch.setattr(recording_service, "speech_to_text", scribe)
    monkeypatch.setattr(recording_service, "_can_transcribe", lambda db, pid: True)
    monkeypatch.setattr(stack, "get_secret", lambda *a, **k: type("S", (), {"value": "sk_test"})())
    made = client.post("/api/v1/calls/add", data={"evaluate": evaluate}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()
    assert made["status"] == "transcribing"
    asyncio.run(recording_service.transcribe(**taken("transcribe")))
    assert status(made["id"]) == expected
    assert client.scored == ([made["id"]] if evaluate == "true" else [])


def ingest(db, project_id, source, rec, evaluate=True):
    """What a platform's record does when it arrives: parsed, written, committed."""
    conv = records.one(lambda: rec, source=source, config=SourceConfig(environment="production"), what="a conversation").conversations[0]
    call = ingestion.ingest_canonical(db, project_id, conv, via="sync", by=None, policy_version=None, evaluate=evaluate).call
    db.commit()
    ingestion.fetch_recording(call)
    return call


def test_ingest_stores_what_it_does_not_score(client):
    with session_scope() as db:
        skipped = ingest(db, client.pid, "vapi", {"external_id": f"v-{secrets.token_hex(4)}", "transcript": TURNS}, evaluate=False)
        empty = ingest(db, client.pid, "bolna", {"external_id": f"b-{secrets.token_hex(4)}", "transcript": []})
        wanted = ingest(db, client.pid, "vapi", {"external_id": f"v-{secrets.token_hex(4)}", "transcript": TURNS})
        ids = skipped.id, empty.id, wanted.id
    assert [status(i) for i in ids] == ["stored", "stored", "received"]
    assert client.scored == [ids[2]]


def test_the_observe_webhook_still_scores(client):
    key = client.post("/api/v1/api-keys", json={"name": "observe"}).json()["key"]
    body = {"call_id": f"obs-{secrets.token_hex(4)}", "transcript_type": "generic", "transcript_json": [
        {"role": "Main Agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 1.5},
        {"role": "Testing Agent", "content": "My balance please.", "start_time": 2.0, "end_time": 3.0}]}
    r = client.post("/observability/v1/observe/", json=body, headers={"X-API-Key": key, "Authorization": ""})
    assert r.status_code == 201, r.text
    assert r.json()["status"] == "received" and client.scored == [r.json()["id"]]


def test_the_bolna_webhook_still_scores(client):
    agent = client.post("/api/v1/agents", json={"name": "Ravi", "provider": "bolna", "provider_config": {"agent_id": BOLNA_ID}}).json()
    path = client.get(f"/api/v1/agents/{agent['id']}/webhook").json()["path"]
    execution = {"id": f"exec-{secrets.token_hex(4)}", "status": "completed", "transcript": "assistant: Hello, how can I help?\nuser: My balance please."}
    r = client.post(path, json=execution)
    assert r.status_code == 200 and r.json()["stored"] is True, r.text
    assert status(r.json()["id"]) == "received" and client.scored == [r.json()["id"]]


def _sync(client, provider, cfg, evaluate):
    assert client.post("/api/v1/credentials", json={"provider": provider, "secret": "sk_test"}).status_code == 200
    agent = client.post("/api/v1/agents", json={"name": provider, "provider": provider, "provider_config": cfg}).json()["id"]
    r = client.post("/api/v1/calls/sync", json={"agent_id": agent, "evaluate": evaluate})
    assert r.status_code == 200, r.text
    (cid,) = r.json()["ids"]
    return cid


@pytest.mark.parametrize("evaluate,expected", [(False, "stored"), (True, "received")])
def test_vapi_sync(client, monkeypatch, evaluate, expected):
    async def list_calls(self, assistant_id=None, created_after=None, limit=50):
        return [{"id": f"vapi-{secrets.token_hex(4)}", "status": "ended", "assistantId": VAPI_ID, "messages": [
            {"role": "bot", "message": "Hello, how can I help?", "secondsFromStart": 0.5},
            {"role": "user", "message": "My balance please.", "secondsFromStart": 2.0}]}]

    monkeypatch.setattr(VapiClient, "list_calls", list_calls)
    cid = _sync(client, "vapi", {"assistant_id": VAPI_ID}, evaluate)
    assert status(cid) == expected and client.scored == ([cid] if evaluate else [])


@pytest.mark.parametrize("evaluate,expected", [(False, "stored"), (True, "received")])
def test_bolna_sync(client, monkeypatch, evaluate, expected):
    async def list_executions(self, agent_id, limit=50, days=28):
        return [{"id": f"exec-{secrets.token_hex(4)}", "status": "completed", "transcript": "assistant: Hello, how can I help?\nuser: My balance please."}]

    monkeypatch.setattr(bolna.BolnaClient, "list_executions", list_executions)
    cid = _sync(client, "bolna", {"agent_id": BOLNA_ID}, evaluate)
    assert status(cid) == expected and client.scored == ([cid] if evaluate else [])


@pytest.mark.parametrize("evaluate,expected", [(False, "stored"), (True, "received")])
def test_elevenlabs_sync(client, monkeypatch, evaluate, expected):
    from app import elevenlabs_import

    finished = []

    async def complete(call_id, evaluate, rescore=False):  # audio and scoring run in the background: recorded here
        finished.append((call_id, evaluate))

    conv = {"conversation_id": f"conv_{secrets.token_hex(4)}", "agent_id": EL_ID, "status": "done", "has_audio": False,
            "metadata": {"call_duration_secs": 8, "start_time_unix_secs": 1765000000},
            "transcript": [{"role": "agent", "message": "Hello, how can I help?", "time_in_call_secs": 0},
                           {"role": "user", "message": "My balance please.", "time_in_call_secs": 3}]}

    async def list_conversations(self, agent_id=None, limit=50, *args, **kwargs):
        return [{"conversation_id": conv["conversation_id"], "status": "done"}]

    async def get_conversation(self, cid):
        return conv

    monkeypatch.setattr(ElevenLabsClient, "list_conversations", list_conversations)
    monkeypatch.setattr(ElevenLabsClient, "get_conversation", get_conversation)
    monkeypatch.setattr(elevenlabs_import, "complete", complete)
    cid = _sync(client, "elevenlabs", {"agent_id": EL_ID}, evaluate)
    assert status(cid) == expected and finished == [(cid, evaluate)]


def test_otel_conversation_without_turns_is_stored_and_one_with_turns_is_scored(client, monkeypatch):
    key = client.post("/api/v1/api-keys", json={"name": "otel"}).json()["key"]
    scheduled = []
    monkeypatch.setattr(trace_scoring, "_schedule", scheduled.append)
    session = f"sess-{secrets.token_hex(4)}"
    t0 = int(time.time() - 600) * 10**9

    def export(spans):
        return {"resourceSpans": [{"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "ns-test"}}]},
                                   "scopeSpans": [{"spans": spans}]}]}

    def one(kind, name, attrs, at_ms):
        return {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": name, "kind": 1,
                "startTimeUnixNano": str(t0 + at_ms * 10**6), "endTimeUnixNano": str(t0 + (at_ms + 300) * 10**6), "status": {"code": 1},
                "attributes": [{"key": "session.id", "value": {"stringValue": session}},
                               {"key": "openinference.span.kind", "value": {"stringValue": kind}},
                               *[{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()]]}

    def send(spans):
        r = client.post("/v1/traces", json=export(spans), headers={"X-API-Key": key})
        assert r.status_code == 200, r.text

    send([one("TOOL", "lookup_order", {"tool.name": "lookup_order", "input.value": "{}", "output.value": "{}"}, 0)])  # a tool span: no turns
    with session_scope() as db:
        cid = db.query(CallLog.id).filter(CallLog.project_id == client.pid, CallLog.source == "otel", CallLog.external_id == session).scalar()
    assert status(cid) == "stored" and scheduled == []

    send([one("AGENT", "support_agent", {"input.value": "My balance please.", "output.value": "It is 500 rupees."}, 1000)])
    assert status(cid) == "received" and scheduled == [cid]  # back to "about to be scored" while the wait runs


# a scoring lost to a restart


def test_a_call_waiting_to_be_scored_at_shutdown_keeps_waiting(client):
    """It is in the queue, which no restart touches; one being scored is found by the worker's own recovery."""
    with session_scope() as db:
        waiting = CallLog(project_id=client.pid, source="api", external_id=f"w-{secrets.token_hex(4)}", status="received", transcript=TURNS)
        busy = CallLog(project_id=client.pid, source="api", external_id=f"b-{secrets.token_hex(4)}", status="evaluating", transcript=TURNS)
        db.add_all([waiting, busy])
        db.flush()
        ids = waiting.id, busy.id
    asyncio.run(main.shutdown())
    assert [status(i) for i in ids] == ["received", "evaluating"]
    with session_scope() as db:  # tidy: a sweep would score them
        for i in ids:
            db.get(CallLog, i).status = "stored"
