# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Queues of human support reps: agents with provider `contact_center`."""
from __future__ import annotations

import secrets

import pytest
from app.main import app
from conftest import sign_in
from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Contact center {secrets.token_hex(4)}")
        yield c


def queue(client, **config):
    return client.post("/api/v1/agents", json={"name": "Meridian Support", "provider": "contact_center", "channel": "chat",
                                               "provider_config": config})


def test_a_queue_is_voice_and_keeps_its_settings(client):
    made = queue(client, queue_name="Cards", department="Support", genesys_queue_id="q-1", default_agent_channel="right")
    assert made.status_code == 200 and made.json()["channel"] == "voice", made.text
    assert made.json()["provider_config"]["department"] == "Support"
    changed = client.patch(f"/api/v1/agents/{made.json()['id']}", json={"channel": "chat"})
    assert changed.json()["channel"] == "voice"


@pytest.mark.parametrize("value", ["both", "", None, 0])
def test_an_unknown_stereo_side_is_refused(client, value):
    assert queue(client, default_agent_channel=value).status_code == 422
    made = queue(client).json()
    assert client.patch(f"/api/v1/agents/{made['id']}", json={"provider_config": {"default_agent_channel": value}}).status_code == 422


def test_the_list_can_be_split_by_kind(client):
    human = queue(client).json()["id"]
    ai = client.post("/api/v1/agents", json={"name": "Bot", "provider": "custom", "channel": "chat"}).json()["id"]

    def ids(query: str) -> set[int]:
        return {a["id"] for a in client.get(f"/api/v1/agents{query}").json()}

    assert {human, ai} <= ids("")
    assert human in ids("?kind=contact_center") and ai not in ids("?kind=contact_center")
    assert ai in ids("?kind=ai") and human not in ids("?kind=ai")
    assert client.get("/api/v1/agents?kind=other").status_code == 422


def test_no_prompt_fix_for_a_human_queue(client):
    made = queue(client).json()
    refused = client.post(f"/api/v1/agents/{made['id']}/loop/fix", json={"issue_ids": [1]})
    assert refused.status_code == 422
    assert refused.json()["detail"] == "Prompt fixes are not available for human contact center queues"
