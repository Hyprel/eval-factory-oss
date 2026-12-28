# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Agent and conversation sync with Vapi and ElevenLabs (QA-AGT-1..4, R1, R2).

Import names the agent after the platform's agent; a greeting-only change on the platform is a version; Sync records
the greeting, model, tools and when; a new platform id drops the old agent's synced details; ElevenLabs tools are read
from tool_ids and built_in_tools; conversation sync says how many calls it skipped because another agent has them.
No platform is called: the Vapi and ElevenLabs clients are patched.
"""
import secrets

import pytest
from app import stack
from app.db import session_scope
from app.integrations.elevenlabs import ElevenLabsClient, agent_summary
from app.integrations.vapi import VapiClient
from app.main import app
from app.models import Agent, AgentVersion, CallLog
from conftest import sign_in
from fastapi.testclient import TestClient

VAPI_ID = "3f1c2a9e-1b2c-4d5e-8f90-123456789abc"
VAPI_ID_2 = "9a8b7c6d-1b2c-4d5e-8f90-123456789abc"
EL_ID = "agent_01jxyz8k2m3n4p5q6r7s8t9v0w"
EL_ID_2 = "agent_01jxyz8k2m3n4p5q6r7s8t9v0x"
PLATFORM: dict = {}


def el_agent() -> dict:
    """An ElevenLabs agent as GET /v1/convai/agents/{id} returns it today: tools by id, built-in tools by kind."""
    return {
        "agent_id": EL_ID,
        "name": PLATFORM.get("el_name", "Asha - Kaveri Bank"),
        "conversation_config": {
            "agent": {
                "first_message": PLATFORM.get("el_greeting", "Namaste, this is Asha from Kaveri Bank."),
                "language": "en",
                "prompt": {
                    "prompt": PLATFORM.get("el_prompt", "You are Asha."),
                    "llm": "gemini-2.0-flash",
                    "tool_ids": ["tool_8a7b6c5d4e3f"],
                    "built_in_tools": {
                        "end_call": {"name": "end_call", "type": "system", "description": "", "params": {"system_tool_type": "end_call"}},
                        "language_detection": None,
                        "transfer_to_agent": None,
                        "transfer_to_number": {"name": "transfer_to_number", "type": "system", "description": "To a person"},
                        "skip_turn": None,
                    },
                },
            }
        },
    }


@pytest.fixture(autouse=True)
def platform(monkeypatch):
    PLATFORM.clear()

    async def get_assistant(self, assistant_id):
        return {"id": assistant_id, "name": PLATFORM.get("vapi_name", "Meera - Front desk"),
                "model": {"provider": "openai", "model": "gpt-4.1", "messages": [{"role": "system", "content": PLATFORM.get("vapi_prompt", "Be brief.")}],
                          "tools": [{"type": "function", "function": {"name": "book_slot", "description": "Books"}}]},
                "firstMessage": PLATFORM.get("vapi_greeting", "Hello.")}

    async def get_agent(self, agent_id):
        return el_agent()

    monkeypatch.setattr(VapiClient, "get_assistant", get_assistant)
    monkeypatch.setattr(ElevenLabsClient, "get_agent", get_agent)
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: type("S", (), {"value": "k"})())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Platform sync {secrets.token_hex(3)}")
        yield c


def versions(agent_id):
    with session_scope() as db:
        return [(v.number, v.status, v.note, v.prompt, v.first_message) for v in db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id).order_by(AgentVersion.number)]


def vapi_agent(client, name="Front desk", prompt="Be brief."):
    return client.post("/api/v1/agents", json={"name": name, "provider": "vapi", "description": prompt, "provider_config": {"assistant_id": VAPI_ID}}).json()


def test_import_names_the_agent_after_the_platform_agent(client):
    resp = client.post("/api/v1/agents/import", json={"provider": "vapi", "external_id": VAPI_ID})
    assert resp.status_code == 200, resp.text
    assert resp.json()["name"] == "Meera - Front desk"
    resp = client.post("/api/v1/agents/import", json={"provider": "elevenlabs", "external_id": EL_ID})
    assert resp.status_code == 200, resp.text
    assert resp.json()["name"] == "Asha - Kaveri Bank"


def test_import_of_an_unnamed_platform_agent_gets_a_default_name(client):
    PLATFORM["vapi_name"] = None
    out = client.post("/api/v1/agents/import", json={"provider": "vapi", "external_id": VAPI_ID}).json()
    assert out["name"] and out["name"] != "Imported agent"


def test_sync_renames_an_agent_still_called_imported_agent_but_never_a_named_one(client):
    agent = vapi_agent(client, name="Imported agent")
    assert client.post(f"/api/v1/agents/{agent['id']}/sync").json()["name"] == "Meera - Front desk"
    named = vapi_agent(client, name="My front desk")
    assert client.post(f"/api/v1/agents/{named['id']}/sync").json()["name"] == "My front desk"


# QA-AGT-4: greeting-only change is a version


def test_a_greeting_only_change_on_the_platform_is_a_version(client):
    agent = vapi_agent(client, prompt="Be brief.")
    assert client.post(f"/api/v1/agents/{agent['id']}/sync").status_code == 200
    assert versions(agent["id"]) == []  # same prompt as the platform's, greeting recorded on the agent, nothing to version yet
    PLATFORM["vapi_greeting"] = "Hi, Meera here."
    out = client.post(f"/api/v1/agents/{agent['id']}/sync").json()
    assert out["reopened"] == []
    rows = versions(agent["id"])
    assert rows[-1][1:] == ("live", "Synced from Vapi", "Be brief.", "Hi, Meera here.")
    count = len(rows)
    assert client.post(f"/api/v1/agents/{agent['id']}/sync").status_code == 200
    assert len(versions(agent["id"])) == count  # neither changed: no version
    assert client.get(f"/api/v1/agents/{agent['id']}").json()["provider_config"]["first_message"] == "Hi, Meera here."


def test_a_prompt_change_on_sync_still_records_the_greeting(client):
    agent = vapi_agent(client, prompt="Local.")
    PLATFORM["vapi_prompt"], PLATFORM["vapi_greeting"] = "Platform.", "Hello there."
    client.post(f"/api/v1/agents/{agent['id']}/sync")
    assert versions(agent["id"])[-1][1:] == ("live", "Synced from Vapi", "Platform.", "Hello there.")


def test_an_edit_in_setup_keeps_the_current_greeting_on_its_version(client):
    agent = vapi_agent(client, prompt="Local.")
    PLATFORM["vapi_prompt"], PLATFORM["vapi_greeting"] = "Platform.", "Hello there."
    client.post(f"/api/v1/agents/{agent['id']}/sync")
    assert client.patch(f"/api/v1/agents/{agent['id']}", json={"description": "Platform, edited."}).status_code == 200
    assert versions(agent["id"])[-1][1:] == ("live", "Edited in Setup", "Platform, edited.", "Hello there.")


# QA-AGT-2: synced details are recorded with a time


def test_sync_records_greeting_model_tools_and_when(client):
    agent = vapi_agent(client)
    cfg = client.post(f"/api/v1/agents/{agent['id']}/sync").json()["provider_config"]
    assert cfg["first_message"] == "Hello." and cfg["model"] == "openai/gpt-4.1"
    assert [t["name"] for t in cfg["tools"]] == ["book_slot"]
    assert cfg["synced_at"]


# QA-AGT-3: a new platform id drops the old details


def test_changing_the_platform_id_drops_the_old_agents_synced_details(client):
    agent = vapi_agent(client)
    cfg = client.post(f"/api/v1/agents/{agent['id']}/sync").json()["provider_config"]
    # the Setup form sends the stored config back with the new id
    out = client.patch(f"/api/v1/agents/{agent['id']}", json={"provider_config": {**cfg, "assistant_id": VAPI_ID_2}}).json()["provider_config"]
    assert out["assistant_id"] == VAPI_ID_2
    for key in ("first_message", "model", "tools", "synced_at"):
        assert key not in out


def test_saving_with_the_same_id_keeps_the_synced_details(client):
    agent = vapi_agent(client)
    cfg = client.post(f"/api/v1/agents/{agent['id']}/sync").json()["provider_config"]
    out = client.patch(f"/api/v1/agents/{agent['id']}", json={"name": "Still Meera", "provider_config": cfg}).json()["provider_config"]
    assert out["first_message"] == "Hello." and out["model"] == "openai/gpt-4.1" and out["synced_at"] == cfg["synced_at"]


def test_a_new_elevenlabs_id_keeps_other_settings(client):
    agent = client.post("/api/v1/agents", json={"name": "Asha", "provider": "elevenlabs", "provider_config": {"agent_id": EL_ID, "secret": "s3cret"}}).json()
    cfg = client.post(f"/api/v1/agents/{agent['id']}/sync").json()["provider_config"]
    assert cfg["secret_set"] is True
    out = client.patch(f"/api/v1/agents/{agent['id']}", json={"provider_config": {"agent_id": EL_ID_2, "first_message": cfg["first_message"]}}).json()["provider_config"]
    assert "first_message" not in out and out["secret_set"] is True


def test_elevenlabs_tools_come_from_tool_ids_and_built_in_tools():
    names = [t["name"] for t in agent_summary(el_agent())["tools"]]
    assert names == ["end_call", "transfer_to_number", "tool_8a7b6c5d4e3f"]


def test_elevenlabs_inline_tools_are_still_read_and_not_listed_twice():
    a = el_agent()
    a["conversation_config"]["agent"]["prompt"]["tools"] = [{"id": "tool_8a7b6c5d4e3f", "name": "check_balance", "description": "Balance", "type": "webhook"}]
    names = [t["name"] for t in agent_summary(a)["tools"]]
    assert names == ["check_balance", "end_call", "transfer_to_number"]


# R2: calls under another agent are counted


def test_conversation_sync_reports_calls_already_under_another_agent(client, monkeypatch):
    mine = vapi_agent(client, name="Mine")
    other = vapi_agent(client, name="Other")
    with session_scope() as db:
        db.add(CallLog(project_id=db.get(Agent, other["id"]).project_id, agent_id=other["id"], source="vapi", external_id="call-taken",
                       transcript=[{"role": "agent", "content": "Hi", "start_time": 0}]))

    async def list_calls(self, assistant_id=None, limit=25):
        return [{"id": "call-taken", "status": "ended"}]

    monkeypatch.setattr(VapiClient, "list_calls", list_calls)
    resp = client.post("/api/v1/calls/sync", json={"agent_id": mine["id"], "evaluate": False})
    assert resp.status_code == 200, resp.text
    assert resp.json()["imported"] == 0 and resp.json()["skipped_other_agent"] == 1
    # the agent that has it skips it as already its own: not counted
    assert client.post("/api/v1/calls/sync", json={"agent_id": other["id"], "evaluate": False}).json()["skipped_other_agent"] == 0
