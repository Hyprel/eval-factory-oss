# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Platform ids: Sync refuses an agent with no id instead of importing the whole account, ids are
checked on create, update and import, and platform failures come back as 424 (Cloudflare hides 502 bodies)."""
import pytest
from app.services import loop_jobs
from app.db import session_scope
from app.integrations.elevenlabs import ElevenLabsClient
from app.integrations.vapi import VapiClient
from app.main import app
from app.models import Agent
from fastapi.testclient import TestClient
from conftest import sign_in

VAPI_ID = "3f2a9c1e-7b4d-4e8a-9c0f-1a2b3c4d5e6f"
EL_ID = "agent_01jxyz8k2m3n4p5q6r7s8t9v0w"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Platform ids")
        for provider in ("vapi", "elevenlabs", "bolna"):
            assert c.post("/api/v1/credentials", json={"provider": provider, "secret": "sk_test"}).status_code == 200
        yield c


@pytest.fixture()
def listed(monkeypatch):
    """Records every list call made to a platform; none of them reach the network."""
    seen = []

    async def vapi_calls(self, assistant_id=None, created_after=None, limit=50):
        seen.append(("vapi", assistant_id))
        return []

    async def el_conversations(self, agent_id=None, limit=50, *args, **kwargs):
        seen.append(("elevenlabs", agent_id))
        return []

    monkeypatch.setattr(VapiClient, "list_calls", vapi_calls)
    monkeypatch.setattr(ElevenLabsClient, "list_conversations", el_conversations)
    return seen


def _create(client, provider, cfg=None, name="Agent"):
    body = {"name": name, "provider": provider}
    if cfg is not None:
        body["provider_config"] = cfg
    return client.post("/api/v1/agents", json=body)


@pytest.mark.parametrize("provider,label", [("vapi", "Vapi assistant ID"), ("elevenlabs", "ElevenLabs agent ID"), ("bolna", "Bolna agent ID")])
def test_sync_refuses_an_agent_without_a_platform_id(client, listed, provider, label):
    agent = _create(client, provider).json()
    resp = client.post("/api/v1/calls/sync", json={"agent_id": agent["id"], "limit": 5})
    assert resp.status_code == 422
    assert label in resp.json()["detail"]
    assert listed == []  # the account was never listed


def test_sync_refuses_a_malformed_stored_id(client, listed):
    agent = _create(client, "vapi").json()
    with session_scope() as db:
        db.get(Agent, agent["id"]).provider_config = {"assistant_id": "../assistant"}
    resp = client.post("/api/v1/calls/sync", json={"agent_id": agent["id"]})
    assert resp.status_code == 422 and "Vapi assistant ID" in resp.json()["detail"]
    assert listed == []


def test_sync_filters_by_the_agent_id(client, listed):
    vapi = _create(client, "vapi", {"assistant_id": VAPI_ID}).json()
    el = _create(client, "elevenlabs", {"agent_id": EL_ID}).json()
    assert client.post("/api/v1/calls/sync", json={"agent_id": vapi["id"]}).json() == {"imported": 0, "ids": [], "skipped_other_agent": 0}
    assert client.post("/api/v1/calls/sync", json={"agent_id": el["id"]}).json() == {"imported": 0, "ids": [], "skipped_other_agent": 0}
    assert listed == [("vapi", VAPI_ID), ("elevenlabs", EL_ID)]


def test_platform_failure_is_424_with_the_message(client, monkeypatch):
    async def boom(self, *args, **kwargs):
        raise RuntimeError("ElevenLabs said: invalid api key")

    monkeypatch.setattr(ElevenLabsClient, "list_conversations", boom)
    el = _create(client, "elevenlabs", {"agent_id": EL_ID}).json()
    resp = client.post("/api/v1/calls/sync", json={"agent_id": el["id"]})
    assert resp.status_code == 424
    assert "invalid api key" in resp.json()["detail"]


def test_prompt_sync_refuses_an_agent_without_an_id(client, monkeypatch):
    async def never(self, *args, **kwargs):
        raise AssertionError("the platform must not be called")

    monkeypatch.setattr(ElevenLabsClient, "get_agent", never)
    agent = _create(client, "elevenlabs").json()
    resp = client.post(f"/api/v1/agents/{agent['id']}/sync")
    assert resp.status_code == 422 and "ElevenLabs agent ID" in resp.json()["detail"]


@pytest.mark.parametrize("provider,cfg", [
    ("vapi", {"assistant_id": "not-a-uuid"}),
    ("vapi", {"assistant_id": 12345}),
    ("elevenlabs", {"agent_id": "../../v1/convai/agents"}),
    ("elevenlabs", {"agent_id": "agent 01"}),
    ("bolna", {"agent_id": "a/b"}),
    ("elevenlabs", {"agent_id": "x" * 129}),
])
def test_create_refuses_a_malformed_id(client, provider, cfg):
    resp = _create(client, provider, cfg)
    assert resp.status_code == 422, resp.text
    assert "ID" in resp.json()["detail"]


def test_create_trims_ids_and_drops_blank_ones(client):
    vapi = _create(client, "vapi", {"assistant_id": f"  {VAPI_ID}\n"}).json()
    assert vapi["provider_config"]["assistant_id"] == VAPI_ID
    el = _create(client, "elevenlabs", {"agent_id": "   "}).json()
    assert "agent_id" not in el["provider_config"]
    legacy = _create(client, "elevenlabs", {"agent_id": "J3Pbu5gP6NNKBscdCdwB"})  # older ElevenLabs ids have no prefix
    assert legacy.status_code == 200


def test_update_checks_the_id_but_still_allows_other_edits(client):
    agent = _create(client, "elevenlabs").json()
    # an agent saved without an id can still be renamed
    assert client.patch(f"/api/v1/agents/{agent['id']}", json={"name": "Renamed"}).status_code == 200
    bad = client.patch(f"/api/v1/agents/{agent['id']}", json={"provider_config": {"agent_id": "bad id!"}})
    assert bad.status_code == 422 and "ElevenLabs agent ID" in bad.json()["detail"]
    ok = client.patch(f"/api/v1/agents/{agent['id']}", json={"provider_config": {"agent_id": EL_ID}})
    assert ok.status_code == 200 and ok.json()["provider_config"]["agent_id"] == EL_ID
    # switching platform checks the stored id against the new platform's format
    moved = client.patch(f"/api/v1/agents/{agent['id']}", json={"provider": "vapi", "provider_config": {"assistant_id": EL_ID}})
    assert moved.status_code == 422 and "UUID" in moved.json()["detail"]


def test_import_refuses_a_malformed_id(client):
    resp = client.post("/api/v1/agents/import", json={"provider": "vapi", "external_id": "nope"})
    assert resp.status_code == 422
    before = client.get("/api/v1/agents").json()
    assert not any(a["name"] == "Imported agent" for a in before)


def _loop_agent(provider, cfg):
    from types import SimpleNamespace
    return SimpleNamespace(provider=provider, provider_config=cfg, credential_id=None, project_id=1)


@pytest.fixture()
def platform(monkeypatch):
    """Every write or read the loop makes to a platform; a fake key, so nothing reaches the network."""
    from types import SimpleNamespace
    from app.services import releases
    seen = []
    monkeypatch.setattr(releases.stack, "require_secret", lambda *a, **k: SimpleNamespace(value="k"))
    for cls, name in ((VapiClient, "set_system_prompt"), (ElevenLabsClient, "set_system_prompt"), (ElevenLabsClient, "set_first_message"), (ElevenLabsClient, "get_agent")):
        async def call(self, *args, _name=f"{cls.__name__}.{name}", **kwargs):
            seen.append((_name, args))
            return {}
        monkeypatch.setattr(cls, name, call)
    return seen


@pytest.mark.parametrize("provider,cfg,label", [
    ("vapi", {}, "Vapi assistant ID"),
    ("elevenlabs", {"agent_id": ""}, "ElevenLabs agent ID"),
    ("elevenlabs", {"agent_id": "../agents"}, "ElevenLabs agent ID"),
])
async def test_push_refuses_an_agent_without_a_usable_id(platform, provider, cfg, label):
    from app.services import releases
    from app.services.errors import DomainError
    with pytest.raises(DomainError) as err:
        await releases.push(None, _loop_agent(provider, cfg), "new prompt", "Hi")
    assert err.value.status == 422 and label in err.value.detail
    assert platform == []


async def test_push_platform_failure_is_424(platform, monkeypatch):
    from app.services import releases
    from app.services.errors import DomainError

    async def boom(self, *args, **kwargs):
        raise RuntimeError("Vapi said: assistant not found")

    monkeypatch.setattr(VapiClient, "set_system_prompt", boom)
    agent = _loop_agent("vapi", {"assistant_id": VAPI_ID})
    with pytest.raises(DomainError) as err:
        await releases.push(None, agent, "new prompt")
    assert err.value.status == 424 and "assistant not found" in err.value.detail


async def test_push_with_a_good_id_reaches_the_platform(platform):
    from app.services import releases
    agent = _loop_agent("elevenlabs", {"agent_id": EL_ID})
    await releases.push(None, agent, "new prompt", "Hi")
    assert [name for name, _ in platform] == ["ElevenLabsClient.set_system_prompt", "ElevenLabsClient.set_first_message"]
    assert all(args[0] == EL_ID for _, args in platform)


async def test_platform_first_message_skips_a_malformed_id(platform):
    assert await loop_jobs.platform_first_message(None, _loop_agent("elevenlabs", {"agent_id": "../agents"})) == ""
    assert await loop_jobs.platform_first_message(None, _loop_agent("elevenlabs", {})) == ""
    assert platform == []
    await loop_jobs.platform_first_message(None, _loop_agent("elevenlabs", {"agent_id": EL_ID}))
    assert platform == [("ElevenLabsClient.get_agent", (EL_ID,))]
