# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A platform error on Sync reads as a short sentence, not the platform's raw JSON.

ElevenLabs and Vapi are never called: their HTTP client is replaced by an httpx MockTransport.
"""
import asyncio
import logging
import secrets

import httpx
import pytest
from app.services import sim_jobs
from app.integrations import elevenlabs, vapi
from app.integrations.elevenlabs import ElevenLabsClient, ElevenLabsError
from app.integrations.vapi import VapiClient, VapiError
from app.main import app
from conftest import sign_in
from fastapi.testclient import TestClient

EL_ID = "agent_ax8tzq5jbhw8pzgq5ewd0nz5mk3j"
VAPI_ID = "0b4c8f1e-2d3a-4b5c-9d6e-7f8a9b0c1d2e"
RAW = '{"detail":{"status":"not_found","type":"not_found","code":"document_not_found","request_id":"req_123"}}'


def answering(monkeypatch, module, status: int, body: str = RAW):
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(status, text=body, headers={"content-type": "application/json"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(module, "http", lambda: client)
    return seen


@pytest.mark.parametrize("status,expected", [
    (401, "ElevenLabs rejected the API key"),
    (403, "ElevenLabs rejected the API key"),
    (404, "ElevenLabs has no agent with this ID. Check the agent ID on the agent's page."),
    (429, "ElevenLabs is rate limiting requests. Try again in a few minutes."),
    (500, "ElevenLabs could not complete the request (HTTP 500). Try again later."),
    (400, "ElevenLabs could not complete the request (HTTP 400)."),
])
def test_elevenlabs_agent_errors_are_short_sentences(monkeypatch, caplog, status, expected):
    answering(monkeypatch, elevenlabs, status)
    with caplog.at_level(logging.WARNING), pytest.raises(ElevenLabsError) as err:
        asyncio.run(ElevenLabsClient("sk_test").get_agent(EL_ID))
    msg = str(err.value)
    assert msg.startswith(expected)
    assert "document_not_found" not in msg and "request_id" not in msg and "/v1/" not in msg
    assert err.value.status_code == status
    assert "document_not_found" in caplog.text  # the raw body stays in the server log


def test_elevenlabs_conversation_list_404_names_the_agent(monkeypatch):
    answering(monkeypatch, elevenlabs, 404)
    with pytest.raises(ElevenLabsError) as err:
        asyncio.run(ElevenLabsClient("sk_test").list_conversations(EL_ID))
    assert str(err.value) == "ElevenLabs has no agent with this ID. Check the agent ID on the agent's page."


def test_elevenlabs_conversation_404_names_the_conversation(monkeypatch):
    answering(monkeypatch, elevenlabs, 404)
    with pytest.raises(ElevenLabsError) as err:
        asyncio.run(ElevenLabsClient("sk_test").get_conversation("conv_x"))
    assert str(err.value) == "ElevenLabs has no conversation with this ID."


@pytest.mark.parametrize("status,expected", [
    (401, "Vapi rejected the API key"),
    (403, "Vapi rejected the API key"),
    (404, "Vapi has no assistant with this ID. Check the Vapi assistant ID on the agent's page."),
    (429, "Vapi is rate limiting requests. Try again in a few minutes."),
    (502, "Vapi could not complete the request (HTTP 502). Try again later."),
])
def test_vapi_errors_are_short_sentences(monkeypatch, caplog, status, expected):
    answering(monkeypatch, vapi, status, '{"message":"Not Found","statusCode":404,"error":"raw_vapi_body"}')
    with caplog.at_level(logging.WARNING), pytest.raises(VapiError) as err:
        asyncio.run(VapiClient("pk_test").get_assistant(VAPI_ID))
    assert str(err.value).startswith(expected)
    assert "raw_vapi_body" not in str(err.value)
    assert "raw_vapi_body" in caplog.text


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Platform errors {secrets.token_hex(3)}")
        for provider in ("elevenlabs", "vapi"):
            assert c.post("/api/v1/credentials", json={"provider": provider, "secret": "sk_test"}).status_code == 200
        c.el = c.post("/api/v1/agents", json={"name": "Asha", "provider": "elevenlabs", "provider_config": {"agent_id": EL_ID}}).json()["id"]
        c.vapi = c.post("/api/v1/agents", json={"name": "Ravi", "provider": "vapi", "provider_config": {"assistant_id": VAPI_ID}}).json()["id"]
        yield c


def test_call_sync_with_an_unknown_elevenlabs_agent_says_so(client, monkeypatch):
    answering(monkeypatch, elevenlabs, 404)
    r = client.post("/api/v1/calls/sync", json={"agent_id": client.el, "evaluate": False})
    assert r.status_code == 424, r.text
    assert r.json()["detail"] == "ElevenLabs has no agent with this ID. Check the agent ID on the agent's page."


def test_prompt_sync_with_an_unknown_elevenlabs_agent_says_so(client, monkeypatch):
    answering(monkeypatch, elevenlabs, 404)
    r = client.post(f"/api/v1/agents/{client.el}/sync")
    assert r.status_code == 424, r.text
    assert r.json()["detail"] == "ElevenLabs has no agent with this ID. Check the agent ID on the agent's page."


def test_prompt_sync_with_an_unknown_vapi_assistant_says_so(client, monkeypatch):
    answering(monkeypatch, vapi, 404)
    r = client.post(f"/api/v1/agents/{client.vapi}/sync")
    assert r.status_code == 424, r.text
    assert r.json()["detail"] == "Vapi has no assistant with this ID. Check the Vapi assistant ID on the agent's page."


def test_call_sync_rate_limited_says_try_later(client, monkeypatch):
    answering(monkeypatch, vapi, 429)
    r = client.post("/api/v1/calls/sync", json={"agent_id": client.vapi, "evaluate": False})
    assert r.status_code == 424, r.text
    assert r.json()["detail"] == "Vapi is rate limiting requests. Try again in a few minutes."


def test_a_gone_uat_copy_is_replaced_but_another_error_is_raised(client, monkeypatch):
    # sim_jobs.ensure_uat_agent replaces a copy on a 404 status code, not on "returned 404" in the message
    from app.db import session_scope
    from app.models import Agent

    with session_scope() as db:
        agent = db.get(Agent, client.el)
        agent.provider_config = {**agent.provider_config, "uat": {"agent_id": "agent_gonecopy0000000000000000"}}

    def platform(status: int):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/duplicate"):
                return httpx.Response(200, json={"agent_id": "agent_newcopy"})
            return httpx.Response(status, text=RAW)
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(elevenlabs, "http", lambda: platform(404))
    assert asyncio.run(sim_jobs.ensure_uat_agent(client.el)) == ("agent_newcopy", True)
    monkeypatch.setattr(elevenlabs, "http", lambda: platform(500))
    with pytest.raises(ElevenLabsError):
        asyncio.run(sim_jobs.ensure_uat_agent(client.el))


def test_a_uat_copy_made_for_an_agent_deleted_meanwhile_is_named_in_the_log(client, monkeypatch, caplog):
    from app.db import session_scope
    from app.models import Agent

    with session_scope() as db:
        source = db.get(Agent, client.el)
        agent = Agent(project_id=source.project_id, name="Short-lived", provider="elevenlabs", credential_id=source.credential_id,
                      provider_config={"agent_id": "agent_source"})
        db.add(agent)
        db.flush()
        agent_id = agent.id

    async def duplicate_agent(self, source_id, name):
        with session_scope() as db:
            db.delete(db.get(Agent, agent_id))
        return "agent_leftover"

    monkeypatch.setattr(elevenlabs.ElevenLabsClient, "duplicate_agent", duplicate_agent)
    with pytest.raises(RuntimeError, match="deleted"):
        asyncio.run(sim_jobs.ensure_uat_agent(agent_id))
    assert "agent_leftover" in caplog.text
