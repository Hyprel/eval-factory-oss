# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Answers of the conversation routes that no other test reached: the forwarder addresses without a trailing slash, the
answers that carry a key only sometimes, and the Bolna hook for a call with no conversation. Each answer is also checked
against its declaration (tests/response_check.py), so a renamed or dropped key fails the request that made it."""
import secrets

import pytest
from app.services import recording as recording_service
from app.services import scoring
from app.main import app
from conftest import sign_in
from fastapi.testclient import TestClient

OBSERVE = ["/observability/v1/observe/", "/observability/v1/observe"]
VAPI = ["/observability/v1/vapi/observe/", "/observability/v1/vapi/observe"]
CHAT = [{"role": "Main Agent", "content": "Hello"}, {"role": "Testing Agent", "content": "Hi, my card is lost"}]


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(scoring, "_spawn_eval", lambda call_id: None)
    monkeypatch.setattr(recording_service, "_spawn_recording_fetch", lambda call_id: None)
    with TestClient(app) as c:
        sign_in(c, f"Calls declared {secrets.token_hex(3)}")
        c.headers_for_key = {"X-API-Key": c.post("/api/v1/api-keys", json={"name": "forwarder"}).json()["key"], "Authorization": ""}
        yield c


@pytest.mark.parametrize("path", OBSERVE)
def test_observe_answers_the_call_and_warns_only_about_an_agent_it_does_not_have(client, path):
    agent = client.post("/api/v1/agents", json={"name": "Observed"}).json()["id"]
    body = {"transcript_type": "generic", "transcript_json": CHAT}

    known = client.post(path, json={**body, "call_id": f"known-{secrets.token_hex(3)}", "agent": str(agent)}, headers=client.headers_for_key)
    assert known.status_code == 201 and known.json()["agent"] == agent and "warning" not in known.json(), known.text

    unknown = client.post(path, json={**body, "call_id": f"unknown-{secrets.token_hex(3)}", "agent": "no-such-agent"}, headers=client.headers_for_key)
    assert unknown.status_code == 201 and unknown.json()["agent"] is None
    assert unknown.json()["warning"].startswith("No agent here matches 'no-such-agent'")


@pytest.mark.parametrize("path", VAPI)
def test_the_vapi_address_stores_an_end_of_call_report_and_says_what_it_ignored(client, path):
    report = {"type": "end-of-call-report", "call": {"id": f"vapi-{secrets.token_hex(3)}", "assistantId": "none"},
              "artifact": {"messages": [{"role": "assistant", "message": "Hello", "time": 0, "secondsFromStart": 0},
                                        {"role": "user", "message": "Hi", "time": 1, "secondsFromStart": 2}]}}
    stored = client.post(path, json={"message": report}, headers=client.headers_for_key)
    assert stored.status_code == 201 and set(stored.json()) == {"id", "call_id"}, stored.text

    other = client.post(path, json={"message": {"type": "status-update"}}, headers=client.headers_for_key)
    assert other.status_code == 200 and other.json() == {"ignored": "status-update"}
    empty = client.post(path, json={"message": {"type": "end-of-call-report", "call": {"id": "no-turns"}}}, headers=client.headers_for_key)
    assert empty.status_code == 200 and empty.json() == {"ignored": "empty call"}


def test_the_bolna_hook_says_why_it_stored_nothing_and_what_it_stored(client):
    made = client.post("/api/v1/agents", json={"name": "Bolna declared", "provider": "bolna", "provider_config": {"agent_id": "bolna-declared"}}).json()
    token = client.get(f"/api/v1/agents/{made['id']}/webhook").json()["token"]
    path = f"/api/v1/hooks/bolna/{token}"
    done = {"id": f"exec-{secrets.token_hex(3)}", "agent_id": "bolna-declared", "status": "completed", "transcript": "assistant: Hello\nuser: Hi"}

    assert client.post(path, json={**done, "transcript": ""}).json() == {"ok": True, "stored": False, "reason": "no conversation took place"}
    stored = client.post(path, json=done).json()
    assert stored["ok"] is True and stored["stored"] is True and isinstance(stored["id"], int) and "reason" not in stored
