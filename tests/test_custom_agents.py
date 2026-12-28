# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Agents that run in the team's own code: created with a name and a channel, and refused what only a platform can do."""
import secrets

import pytest
from app.db import session_scope
from app.main import app
from app.models import Agent, CallLog
from fastapi.testclient import TestClient
from sqlalchemy import select

from conftest import sign_in


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Custom {secrets.token_hex(3)}")
        yield c


def make(client, **body):
    return client.post("/api/v1/agents", json={"provider": "custom", "name": "In-house", "channel": "chat", **body})


@pytest.mark.parametrize("body", [{"channel": None}, {"channel": "fax"}, {"name": None}, {"name": "  "}], ids=["no-channel", "bad-channel", "no-name", "blank-name"])
def test_a_custom_agent_needs_a_name_and_a_channel(client, body):
    assert make(client, **body).status_code == 422


def test_the_prompt_is_one_field_and_the_rest_is_kept_in_the_settings(client):
    made = make(client, instructions="Be brief.", git_url="https://git.example.com/agent")
    assert made.status_code == 200, made.text
    agent = made.json()
    assert (agent["channel"], agent["description"], agent["provider"]) == ("chat", "Be brief.", "custom")
    assert agent["provider_config"] == {"git_url": "https://git.example.com/agent"}
    changed = client.patch(f"/api/v1/agents/{agent['id']}", json={"instructions": "Be kind.", "git_url": "", "channel": "voice"}).json()
    assert (changed["description"], changed["channel"]) == ("Be kind.", "voice")
    assert changed["provider_config"] == {"git_url": ""}
    assert client.get(f"/api/v1/agents/{agent['id']}").json()["channel"] == "voice"


def test_the_old_knowledge_box_is_refused_with_text_and_ignored_without(client):
    """Kept nowhere now, so text sent in it would vanish without a word. A client that always sends the key keeps working."""
    agent = make(client).json()["id"]
    text = {"knowledge_base": "Opening hours: 9 to 5."}
    for answer in (make(client, **text), client.patch(f"/api/v1/agents/{agent}", json={"name": "Renamed", **text})):
        assert answer.status_code == 422 and "POST /api/v1/agents/{id}/knowledge" in answer.json()["detail"], answer.text
    assert client.get(f"/api/v1/agents/{agent}").json()["name"] == "In-house"  # nothing of the refused request was saved
    for empty in ("", "  ", None):
        made = make(client, knowledge_base=empty)
        assert made.status_code == 200 and not made.json()["provider_config"], made.text
        assert client.patch(f"/api/v1/agents/{agent}", json={"knowledge_base": empty}).status_code == 200
    assert not client.get(f"/api/v1/agents/{agent}").json()["provider_config"]


def test_what_needs_a_platform_is_refused(client):
    agent = make(client).json()["id"]
    refused = [
        ("sync", client.post(f"/api/v1/agents/{agent}/sync")),
        ("sync", client.post("/api/v1/calls/sync", json={"agent_id": agent})),
        ("import", client.post("/api/v1/agents/import", json={"provider": "custom", "external_id": "x"})),
        ("publish", client.post(f"/api/v1/agents/{agent}/versions/1/deploy", json={"push": True})),
        ("run UAT calls for", client.post(f"/api/v1/agents/{agent}/versions/1/uat")),
        ("phone", client.post(f"/api/v1/agents/{agent}/simulate", json={"scenario": "asks for hours"})),
    ]
    for action, answer in refused:
        assert (answer.status_code, answer.json()["detail"]) == (409, f"This agent runs in your own code, so Eval Factory cannot {action} it.")


def test_a_fix_waits_for_the_prompt(client):
    agent = make(client).json()["id"]
    answer = client.post(f"/api/v1/agents/{agent}/loop/fix", json={"issue_ids": [1]})
    assert answer.status_code == 409 and "prompt" in answer.json()["detail"]


def test_a_custom_agent_accepts_a_conversation(client):
    agent = make(client).json()["id"]
    added = client.post("/api/v1/calls/add", data={"agent_id": agent, "transcript": "agent: Hi\nuser: Hello", "evaluate": "false"})
    assert added.status_code == 200 and added.json()["agent_id"] == agent


def test_the_three_ways_the_agent_page_shows_all_reach_the_agent_with_a_project_key(client):
    """components/QuickConnect.tsx: the same paths, header and fields."""
    agent = make(client).json()["id"]
    headers = {"X-API-Key": client.post("/api/v1/api-keys", json={"name": "k"}).json()["key"]}
    client.cookies.clear()
    observed = client.post("/observability/v1/observe/", headers=headers,
                           json={"agent_id": agent, "call_id": "call-1", "transcript_json": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]})
    assert observed.status_code == 201, observed.text
    added = client.post("/api/v1/calls/add", headers=headers, data={"agent_id": agent, "external_id": "call-2", "transcript": "user: Hi\nagent: Hello"})
    assert added.status_code == 200, added.text
    span = {"traceId": "cd" * 16, "spanId": "02" * 8, "name": "reply", "startTimeUnixNano": "1700000001000000000", "endTimeUnixNano": "1700000002000000000"}
    body = {"resourceSpans": [{"resource": {"attributes": [{"key": "hyprel.agent_id", "value": {"stringValue": str(agent)}}]}, "scopeSpans": [{"spans": [span]}]}]}
    traced = client.post("/v1/traces", headers=headers, json=body)
    assert traced.status_code == 200, traced.text
    with session_scope() as db:
        rows = db.execute(select(CallLog.source, CallLog.agent_id).join(Agent, Agent.id == CallLog.agent_id).where(Agent.id == agent)).all()
    assert len(rows) == 3 and "otel" in {source for source, _ in rows}
