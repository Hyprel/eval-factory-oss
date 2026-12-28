# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The import picker (GET /integrations/{provider}/agents): Vapi's assistants come with what Sync reads, ElevenLabs' agents
with an id and a name. No platform is called: the clients are patched. The answer is also checked against its
declaration (tests/response_check.py), which no other test did before this route was declared."""
import secrets

import pytest
from app import stack
from app.integrations.elevenlabs import ElevenLabsClient
from app.integrations.vapi import VapiClient
from app.main import app
from conftest import sign_in
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def platform(monkeypatch):
    async def list_assistants(self, limit=100):
        return [
            {"id": "asst_1", "name": "Meera - Front desk", "firstMessage": "Hello.", "updatedAt": "2026-12-01T10:00:00Z",
             "model": {"provider": "openai", "model": "gpt-4.1", "messages": [{"role": "system", "content": "Be brief."}],
                       "tools": [{"type": "function", "function": {"name": "book_slot", "description": "Books"}}]},
             "voice": {"provider": "11labs"}, "transcriber": {"provider": "deepgram"}},
            {"id": "asst_2"},
        ]

    async def list_agents(self):
        return [{"agent_id": "agent_1", "name": "Asha - Kaveri Bank", "created_at_unix_secs": 1}, {"agent_id": "agent_2", "name": "Ravi"}]

    monkeypatch.setattr(VapiClient, "list_assistants", list_assistants)
    monkeypatch.setattr(ElevenLabsClient, "list_agents", list_agents)
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: type("S", (), {"value": "k"})())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Remote agents {secrets.token_hex(3)}")
        yield c


def test_vapi_lists_its_assistants_with_what_sync_reads(client):
    found = client.get("/api/v1/integrations/vapi/agents").json()
    assert [a["id"] for a in found] == ["asst_1", "asst_2"]
    assert found[0]["name"] == "Meera - Front desk" and found[0]["model"] == "openai/gpt-4.1" and found[0]["system_prompt"] == "Be brief."
    assert found[0]["tools"] == [{"name": "book_slot", "description": "Books"}]
    assert found[1]["name"] == "Untitled assistant" and found[1]["updated_at"] is None


def test_elevenlabs_lists_its_agents_by_id_and_name_only(client):
    assert client.get("/api/v1/integrations/elevenlabs/agents").json() == [
        {"id": "agent_1", "name": "Asha - Kaveri Bank"},
        {"id": "agent_2", "name": "Ravi"},
    ]


def test_another_platform_has_no_list(client):
    assert client.get("/api/v1/integrations/bolna/agents").status_code == 404
