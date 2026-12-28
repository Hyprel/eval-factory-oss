# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""API-level checks on an isolated database: ingestion parity, code triggers, sandbox, tenancy."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from background import worker  # noqa: F401
from app.services import recording as recording_service
from app import recordings
from app.db import session_scope
from app.main import app
from app.models import Credential
from fastapi.testclient import TestClient
from sqlalchemy import delete
from conftest import SESSIONS, sign_in
from real_audio import mp3 as real_mp3

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "observe_call_log.json").read_text())
MOCK = {"provider": "mock"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": MOCK}}).status_code == 200
        yield c


def wait_call(c, cid):
    for _ in range(60):
        call = c.get(f"/api/v1/calls/{cid}").json()
        if call["status"] in ("completed", "failed"):
            return call
        time.sleep(0.25)
    raise AssertionError("call was never evaluated")


def observe(c, key, **extra):
    body = {"transcript_type": "generic", **{k: FIXTURE[k] for k in ("call_id", "call_ended_reason", "customer_number", "timestamp", "metadata", "transcript_json")}, **extra}
    return c.post("/observability/v1/observe/", json=body, headers={"X-API-Key": key, "Authorization": ""})


def test_observe_format_call_scores_like_the_reference(client):
    key = client.post("/api/v1/api-keys", json={"name": "forwarder"}).json()["key"]
    r = observe(client, key)
    assert r.status_code == 201, r.text
    call = wait_call(client, r.json()["id"])
    theirs = FIXTURE["reference_verdicts"]

    assert call["latency"]["turn_ms"] == [int(x) for x in theirs["latency_turns_ms"]]
    assert abs(call["latency"]["avg_ms"] - theirs["Latency (in ms)"]) < 1
    roles = [t["role"] for t in call["transcript"]]
    assert roles.count("tool_call") == 1 and roles.count("tool_result") == 1
    scores = {s["metric_name"]: s for s in call["scores"]}
    assert scores["Tool Calls Succeeded"]["value"] is theirs["Tool Call Success"]
    assert scores["Agent Response Latency"]["value"] == 3467
    assert scores["Call Ended Cleanly"]["passed"] is True

    # sending the same call again updates it instead of duplicating it
    again = observe(client, key)
    assert again.json()["id"] == r.json()["id"]


def test_observe_requires_a_key(client):
    assert observe(client, "not-a-key").status_code == 401


def test_code_trigger_gates_a_metric(client):
    key = client.post("/api/v1/api-keys", json={"name": "t"}).json()["key"]
    cid = observe(client, key, call_id="trigger_call").json()["id"]
    wait_call(client, cid)
    draft = {"name": "Gated", "type": "custom_code", "eval_type": "binary", "code": "_result = True", "trigger": "code"}

    def preview(trigger_code):
        r = client.post("/api/v1/metrics/preview", json={"metric": {**draft, "trigger_code": trigger_code}, "call_ids": [cid]})
        assert r.status_code == 200, r.text
        return r.json()["results"][0] if isinstance(r.json(), dict) else r.json()[0]

    assert preview("_result = len(data['tool_calls']) > 0")["status"] == "ok"
    skipped = preview("_result = data['call_duration'] > 3600\n_explanation = 'short call'")
    assert skipped["status"] == "not_applicable" and skipped["explanation"] == "short call"
    assert preview("_result = 1/0")["status"] == "error"
    assert client.post("/api/v1/metrics", json={**draft, "trigger_code": "def ("}).status_code == 422


@pytest.mark.parametrize("code", [
    "import os\n_result = True",
    "import socket\n_result = True",
    "_result = open('/etc/passwd').read()",
    "_result = __import__('subprocess').run(['id'])",
])
def test_metric_code_cannot_reach_outside(client, code):
    key = client.post("/api/v1/api-keys", json={"name": "s"}).json()["key"]
    cid = observe(client, key, call_id="sandbox_call").json()["id"]
    wait_call(client, cid)
    r = client.post("/api/v1/metrics/preview", json={"metric": {"name": "x", "type": "custom_code", "eval_type": "binary", "code": code}, "call_ids": [cid]})
    out = r.json()["results"][0] if isinstance(r.json(), dict) else r.json()[0]
    assert out["status"] == "error", out


@pytest.mark.skipif(__import__("shutil").which("sandbox-exec") is None, reason="needs the macOS seatbelt; on Linux run the server inside a container")
def test_metric_code_cannot_reach_the_network(client):
    """The __builtins__ escape hatch: without the seatbelt this needs an OS-level sandbox."""
    key = client.post("/api/v1/api-keys", json={"name": "s"}).json()["key"]
    cid = observe(client, key, call_id="sandbox_call").json()["id"]
    wait_call(client, cid)
    code = "import json\n_result = json.__builtins__['open']('/etc/hosts').read()[:5]\n_result = json.__builtins__['__import__']('socket').create_connection(('1.1.1.1', 53), 2) is not None"
    r = client.post("/api/v1/metrics/preview", json={"metric": {"name": "x", "type": "custom_code", "eval_type": "binary", "code": code}, "call_ids": [cid]})
    out = r.json()["results"][0] if isinstance(r.json(), dict) else r.json()[0]
    assert out["status"] == "error", out


def test_rows_from_another_project_are_invisible(client):
    from app.db import session_scope
    from app.models import Agent, CallLog, Metric, Project

    with session_scope() as db:
        other = Project(name="Someone else", settings={})
        db.add(other)
        db.flush()
        call = CallLog(project_id=other.id, external_id="theirs", transcript=[{"role": "agent", "content": "secret", "start_time": 0, "end_time": 1}])
        metric = Metric(project_id=other.id, name="Theirs", slug="theirs", prompt="secret prompt")
        agent = Agent(project_id=other.id, name="Their agent")
        db.add_all([call, metric, agent])
        db.flush()
        call_id, metric_id, agent_id = call.id, metric.id, agent.id

    assert client.post("/api/v1/metrics", json={"name": "on their agent", "prompt": "Did it help?", "agent_id": agent_id}).status_code == 404
    mine_id = client.post("/api/v1/metrics", json={"name": "mine", "prompt": "Did it help?"}).json()["id"]
    assert client.patch(f"/api/v1/metrics/{mine_id}", json={"agent_id": agent_id}).status_code == 404

    assert client.get(f"/api/v1/calls/{call_id}").status_code == 404
    assert client.delete(f"/api/v1/calls/{call_id}").status_code == 404
    assert client.patch(f"/api/v1/metrics/{metric_id}", json={"name": "mine now"}).status_code == 404
    assert call_id not in {c["id"] for c in client.get("/api/v1/calls").json()}
    assert metric_id not in {m["id"] for m in client.get("/api/v1/metrics").json()}
    preview = client.post("/api/v1/metrics/preview", json={"metric_id": metric_id, "call_ids": [call_id]})
    assert preview.status_code == 404
    mine = client.post("/api/v1/metrics/preview", json={"metric": {"name": "x", "type": "custom_code", "code": "_result = True"}, "call_ids": [call_id]})
    assert mine.status_code != 200 or not (mine.json()["results"] if isinstance(mine.json(), dict) else mine.json())


def test_unknown_agent_reference_does_not_drop_the_call(client):
    key = client.post("/api/v1/api-keys", json={"name": "u"}).json()["key"]
    r = observe(client, key, call_id="unknown_agent", agent=987654, voice_recording_url="javascript:alert(1)")
    assert r.status_code == 201 and r.json()["agent"] is None and "warning" in r.json()
    assert client.get(f"/api/v1/calls/{r.json()['id']}").json()["recording_url"] == ""


def test_forwarded_recording_is_downloaded_and_kept(client, monkeypatch):
    """An observe-format call with voice_recording_url gets its audio copied onto this server."""
    audio = real_mp3()  # MPEG frames: a body with none is "no audio"
    fetched = []

    async def download(url, headers=None):
        fetched.append(url)
        return audio

    monkeypatch.setattr(recordings, "download", download)
    key = client.post("/api/v1/api-keys", json={"name": "rec"}).json()["key"]
    r = observe(client, key, call_id="with_audio", voice_recording_url="https://storage.example.com/call.mp3")
    assert r.status_code == 201, r.text
    for _ in range(40):
        if fetched:
            break
        time.sleep(0.05)
    assert fetched == ["https://storage.example.com/call.mp3"]
    got = client.get(f"/api/v1/calls/{r.json()['id']}/recording")
    assert got.status_code == 200 and got.content == audio
    assert len(fetched) == 1  # served from disk, not fetched again


def test_retell_transcript(client):
    key = client.post("/api/v1/api-keys", json={"name": "r"}).json()["key"]
    items = [
        {"role": "agent", "content": "Hello, how can I help?", "words": [{"word": "Hello,", "start": 0.2, "end": 0.6}, {"word": "help?", "start": 1.2, "end": 1.6}]},
        {"role": "user", "content": "Cancel my order.", "words": [{"word": "Cancel", "start": 2.5, "end": 2.9}, {"word": "order.", "start": 3.2, "end": 3.6}]},
        {"role": "tool_call_invocation", "tool_call_id": "t1", "name": "cancel_order", "arguments": "{\"order\": 7}"},
        {"role": "tool_call_result", "tool_call_id": "t1", "content": "{\"ok\": true}"},
        {"role": "agent", "content": "Done, it is cancelled.", "words": [{"word": "Done,", "start": 5.1, "end": 5.4}, {"word": "cancelled.", "start": 6.0, "end": 6.5}]},
    ]
    r = client.post("/observability/v1/observe/", json={"call_id": "retell_1", "transcript_type": "retell", "transcript_json": items},
                    headers={"X-API-Key": key, "Authorization": ""})
    assert r.status_code == 201, r.text
    call = wait_call(client, r.json()["id"])
    assert [t["role"] for t in call["transcript"]] == ["agent", "caller", "tool_call", "tool_result", "agent"]
    assert call["latency"]["turn_ms"] == [1500]
    assert call["source"] == "retell"


def test_vapi_end_of_call_webhook(client):
    key = client.post("/api/v1/api-keys", json={"name": "v"}).json()["key"]
    t0 = 1796700000000
    report = {"message": {
        "type": "end-of-call-report", "endedReason": "customer-ended-call",
        "startedAt": "2026-12-07T10:00:00.000Z", "endedAt": "2026-12-07T10:00:12.000Z",
        "call": {"id": "vapi-call-1", "assistantId": "asst_unknown", "type": "webCall"},
        "artifact": {"recordingUrl": "https://example.test/rec.wav", "messages": [
            {"role": "system", "message": "You are a receptionist.", "time": t0, "secondsFromStart": 0},
            {"role": "bot", "message": "Hi, this is Ava.", "time": t0 + 500, "endTime": t0 + 2000, "secondsFromStart": 0.5, "duration": 1500},
            {"role": "user", "message": "I want to book a visit.", "time": t0 + 3000, "endTime": t0 + 5000, "secondsFromStart": 3.0, "duration": 2000},
            {"role": "bot", "message": "Sure, what day?", "time": t0 + 6200, "endTime": t0 + 7400, "secondsFromStart": 6.2, "duration": 1200},
        ]},
    }}
    hdr = {"X-API-Key": key, "Authorization": ""}
    assert client.post("/observability/v1/vapi/observe/", json={"message": {"type": "status-update"}}, headers=hdr).json() == {"ignored": "status-update"}
    r = client.post("/observability/v1/vapi/observe/", json=report, headers=hdr)
    assert r.status_code == 201, r.text
    call = wait_call(client, r.json()["id"])
    assert [t["role"] for t in call["transcript"]] == ["agent", "caller", "agent"]
    assert call["duration_s"] == 12 and call["ended_reason"] == "customer-ended-call"
    assert call["latency"]["turn_ms"] == [1200]
    assert call["recording_url"] == "https://example.test/rec.wav"


def test_add_accepts_transcript_or_audio(client):
    key = client.post("/api/v1/api-keys", json={"name": "add"}).json()["key"]
    hdr = {"X-API-Key": key, "Authorization": ""}
    transcript = "Agent: Hello\nCaller: I want to book a table.\nAgent: Sure, when would you like?"

    made = client.post("/api/v1/calls/add", data={"external_id": "added-transcript", "transcript": transcript}, headers=hdr)
    assert made.status_code == 200, made.text
    call = wait_call(client, made.json()["id"])
    assert call["source"] == "api" and call["external_id"] == "added-transcript"
    assert [t["role"] for t in call["transcript"]] == ["agent", "caller", "agent"]
    assert call["scores"]

    mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 64
    audio = client.post("/api/v1/calls/add", data={"external_id": "added-audio", "metadata": '{"queue": "front-desk"}'}, files={"file": ("call.mp3", mp3, "audio/mpeg")}, headers=hdr)
    assert audio.status_code == 200, audio.text
    assert audio.json()["status"] == "stored" and audio.json()["has_recording"] is True and "warning" in audio.json()
    cid = audio.json()["id"]

    # the same external id, now with a transcript: score it and keep the audio
    again = client.post("/api/v1/calls/add", data={"external_id": "added-audio", "transcript": transcript}, headers=hdr)
    assert again.status_code == 200 and again.json()["id"] == cid
    scored = wait_call(client, cid)
    assert scored["status"] == "completed" and scored["has_recording"] is True and scored["scores"]
    # the recording cannot be listened to, and the conversation says so without that changing anything above
    assert [(c["check"], c["measured"]) for c in scored["audio_delivery"]] == [("audio", None)]
    assert scored["metadata"] == {"queue": "front-desk", "recording_source": "upload", "audio_delivery": scored["audio_delivery"]}

    assert client.post("/api/v1/calls/add", data={}, headers=hdr).status_code == 422
    assert client.post("/api/v1/calls/add", data={"transcript": "nobody: hi"}, headers=hdr).status_code == 422
    assert client.post("/api/v1/calls", json={"transcript": transcript}, headers=hdr).status_code == 405


def test_add_transcribes_with_elevenlabs_when_the_project_has_a_key(client, monkeypatch):
    turns = [
        {"role": "agent", "content": "Thanks for calling.", "start_time": 0.0, "end_time": 1.2},
        {"role": "caller", "content": "I want to book a table.", "start_time": 1.5, "end_time": 3.0},
    ]
    seen = {}

    async def scribe(api_key, audio, filename, **kwargs):
        seen["key"] = api_key
        seen["audio"] = audio
        return turns

    async def broken(api_key, audio, filename, **kwargs):
        raise RuntimeError("Scribe is down")

    monkeypatch.setattr(recording_service, "speech_to_text", scribe)
    cred = client.post("/api/v1/credentials", json={"provider": "elevenlabs", "secret": "sk_test"}).json()
    try:
        mp3 = real_mp3()
        made = client.post("/api/v1/calls/add", files={"file": ("call.mp3", mp3, "audio/mpeg")}).json()
        assert made["status"] == "transcribing" and "warning" not in made
        call = wait_call(client, made["id"])
        assert call["status"] == "completed" and seen["key"] == "sk_test" and call["scores"]
        assert seen["audio"] == mp3  # read from the recording store
        assert [t["role"] for t in call["transcript"]] == ["agent", "caller"] and call["duration_s"] == 3.0

        monkeypatch.setattr(recording_service, "speech_to_text", broken)
        failed = wait_call(client, client.post("/api/v1/calls/add", files={"file": ("call.mp3", mp3, "audio/mpeg")}).json()["id"])
        assert failed["status"] == "failed" and "Scribe is down" in failed["error"]

        # the project's only ElevenLabs key is required: deleting it is refused
        refused = client.delete(f"/api/v1/credentials/{cred['id']}")
        assert refused.status_code == 409 and "ElevenLabs" in refused.json()["detail"]
        assert client.get("/api/v1/settings").json()["missing_credentials"] == []
    finally:
        with session_scope() as db:
            db.execute(delete(Credential).where(Credential.id == cred["id"]))
    assert client.get("/api/v1/settings").json()["missing_credentials"] == ["elevenlabs"]


def test_backfill_rescores_history(client):
    key = client.post("/api/v1/api-keys", json={"name": "b"}).json()["key"]
    cid = observe(client, key, call_id="backfill_call").json()["id"]
    wait_call(client, cid)
    # added after the call was scored, so the call has no result of it yet (a switched-off metric is refused)
    m = client.post("/api/v1/metrics", json={"name": "Used a tool", "type": "custom_code", "eval_type": "binary",
                                             "code": "_result = len(data['tool_calls']) > 0"}).json()
    assert "Used a tool" not in {s["metric_name"] for s in client.get(f"/api/v1/calls/{cid}").json()["scores"]}
    queued = client.post(f"/api/v1/metrics/{m['id']}/backfill", json={}).json()["queued"]
    assert queued["calls"] >= 1
    for _ in range(40):
        scores = {s["metric_name"]: s for s in client.get(f"/api/v1/calls/{cid}").json()["scores"]}
        if "Used a tool" in scores:
            break
        time.sleep(0.25)
    assert scores["Used a tool"]["value"] is True


def test_monitor_alerts_and_paged_calls(client):
    key = client.post("/api/v1/api-keys", json={"name": "m"}).json()["key"]
    # Stamp the calls now: the fixture's fixed timestamp falls out of the 7-day monitor window as the calendar moves on.
    now = datetime.now(timezone.utc).isoformat()
    for i, intent in enumerate(["billing", "billing", "cards"]):
        wait_call(client, observe(client, key, call_id=f"mon_{i}", timestamp=now, metadata={"intent": intent, "tier": "head"}).json()["id"])
    mon = client.get("/api/v1/monitor?days=7").json()
    assert mon["totals"]["calls"] >= 3 and len(mon["daily"]) >= 7
    lat = next(m for m in mon["metrics"] if m["name"] == "Agent Response Latency")
    assert lat["evaluations"] >= 3 and lat["avg_value"] > 1000 and lat["pass_rate"] < 0.9 and len(lat["daily"]) == len(mon["daily"])
    rates = [m["pass_rate"] for m in mon["metrics"] if m["pass_rate"] is not None]
    assert rates == sorted(rates)  # worst first
    intents = next(b for b in mon["breakdowns"] if b["key"] == "intent")
    # the calls with no intent are their own "(no label)" row, so shares are of all calls
    assert {v["value"]: v["calls"] for v in intents["values"] if not v["no_label"]} == {"billing": 2, "cards": 1}
    assert all(v["scored"] <= v["calls"] for v in intents["values"])

    page = client.get("/api/v1/calls", params={"paged": "true", "limit": 2, "meta_key": "intent", "meta_value": "billing"}).json()
    assert page["total"] == 2 and len(page["items"]) == 2 and "failed_metrics" in page["items"][0]
    failing = client.get("/api/v1/calls", params={"paged": "true", "metric_id": lat["metric_id"], "metric_passed": "false", "q": "mon_"}).json()
    first = failing["items"][0]
    assert failing["total"] == 3 and "Agent Response Latency" in first["failed_metrics"]
    assert isinstance(client.get("/api/v1/calls").json(), list)

    rule = client.post("/api/v1/alerts", json={"metric_id": lat["metric_id"], "threshold": 0.9, "min_evaluations": 3, "window_hours": 24 * 30}).json()
    assert rule["status"] == "breached" and rule["current"]["pass_rate"] < 0.9 and rule["metric_name"] == "Agent Response Latency"
    mon = client.get("/api/v1/monitor?days=7").json()
    assert next(m for m in mon["metrics"] if m["metric_id"] == lat["metric_id"])["threshold"] == 0.9
    assert {"calls", "pass_rate"} <= set(mon["previous"])
    quiet = client.patch(f"/api/v1/alerts/{rule['id']}", json={"min_evaluations": 5000}).json()
    assert quiet["status"] == "no_data"
    assert client.post("/api/v1/alerts", json={"metric_id": lat["metric_id"], "webhook_url": "ftp://x"}).status_code == 422
    assert client.delete(f"/api/v1/alerts/{rule['id']}").json() == {"ok": True}


def test_projects_are_isolated_and_switchable(client):
    me = client.get("/api/v1/auth/me").json()
    mine = len(client.get("/api/v1/agents").json())
    home = client.headers["cookie"]
    sign_in(client, "Second workspace", email=me["user"]["email"])  # a second organization, opened in a new session
    try:
        assert client.get("/api/v1/auth/me").json()["project"]["name"] == "Second workspace"
        assert client.get("/api/v1/agents").json() == []  # a new project starts without the sample agent
        assert len(client.get("/api/v1/metrics").json()) > 0  # but with the starter metrics
        rows = client.get("/api/v1/projects").json()
        assert [r["current"] for r in rows].count(True) == 1 and len(rows) >= 2
    finally:
        client.headers["cookie"] = home
    assert client.get("/api/v1/auth/me").json()["project"]["id"] == me["project"]["id"]
    assert len(client.get("/api/v1/agents").json()) == mine
    key = client.post("/api/v1/api-keys", json={"name": "ci", "scope": "admin"}).json()["key"]
    rows = client.get("/api/v1/projects", headers={"X-API-Key": key, "cookie": ""}).json()
    assert [(r["id"], r["current"]) for r in rows] == [(me["project"]["id"], True)]


def test_members_cannot_manage_keys_or_settings(client):
    member = sign_in(None, role="viewer")
    assert client.get("/api/v1/settings", headers=member).status_code == 200
    assert client.get("/api/v1/agents", headers=member).status_code == 200
    assert client.post("/api/v1/api-keys", json={"name": "x"}, headers=member).status_code == 403
    assert client.post("/api/v1/credentials", json={"provider": "openai", "secret": "sk-x"}, headers=member).status_code == 403
    assert client.patch("/api/v1/settings", json={"settings": {}}, headers=member).status_code == 403
    assert client.get("/api/v1/auth/me", headers=member).json()["role"] == "viewer"


def test_sessions_need_a_project_and_this_origin(client):
    assert client.get("/api/v1/agents", headers={"cookie": ""}).status_code == 401
    assert client.get("/api/v1/agents", headers={"cookie": "test_session=unknown"}).status_code == 401
    lost = sign_in(None)
    SESSIONS[lost["cookie"].partition("=")[2]]["organization"] = None  # signed in, but no project open
    assert client.get("/api/v1/agents", headers=lost).status_code == 403
    assert client.post("/api/v1/agents", json={"name": "x"}, headers={"origin": "https://elsewhere.example"}).status_code == 403
    assert client.get("/api/v1/agents", headers={"origin": "https://elsewhere.example"}).status_code == 200  # reads are not refused
