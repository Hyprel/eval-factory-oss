# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""whether a new root cause goes on to a fix, a replay and UAT by itself is a project's choice, not only the
server's. Unset, a project follows the server default (LOOP_AUTO, on), so nothing changes for existing projects."""
import secrets

import pytest
from app.services import loop_jobs
from app import fixer
from app.config import settings
from app.db import session_scope
from app.main import app
from app.models import CallLog, Project
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"AutoSetting {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def _noted_failure(client) -> tuple[int, int]:
    """An agent with one conversation an expert failed: diagnosing it opens a new root cause."""
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Auto {secrets.token_hex(3)}", "provider": "vapi", "description": "Collect dues."}).json()
    with session_scope() as db:
        call = CallLog(project_id=pid, agent_id=agent["id"], source="api", external_id=f"a-{secrets.token_hex(3)}",
                       transcript=[{"role": "agent", "content": "Your balance is 4,000 rupees."}], success=True)
        db.add(call)
        db.flush()
        call_id = call.id
    assert client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "Identity was not confirmed before the balance was read out."}).status_code == 200
    return agent["id"], call_id


@pytest.fixture
def started(monkeypatch):
    async def nothing_to_quote(call, failed, llm, open_causes, guidance=""):
        return []

    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(fixer, "diagnose", nothing_to_quote)
    monkeypatch.setattr(settings, "loop_auto", True)
    monkeypatch.setattr(loop_jobs, "start_auto", lambda agent_id, project_id: calls.append((agent_id, project_id)) or True)
    return calls


def test_unset_follows_the_server_default(client, started):
    s = client.get("/api/v1/loop/settings").json()
    assert s == {"auto": True, "auto_default": True, "auto_set": False, "root_cause": False}
    agent_id, call_id = _noted_failure(client)
    assert client.get(f"/api/v1/agents/{agent_id}/loop").json()["auto_on"] is True
    assert client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).status_code == 200
    assert [a for a, _ in started] == [agent_id]


def test_switched_off_for_the_project_the_chain_waits_for_a_person(client, started):
    r = client.patch("/api/v1/loop/settings", json={"auto": False})
    assert r.status_code == 200, r.text
    assert r.json() == {"auto": False, "auto_default": True, "auto_set": True, "root_cause": False}
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        assert db.get(Project, pid).settings["loop_auto"] is False
        assert db.get(Project, pid).settings["judge_llm"]["provider"] == "mock"  # other settings are kept

    agent_id, call_id = _noted_failure(client)
    loop_data = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert loop_data["auto_on"] is False
    r = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]})
    assert r.status_code == 200, r.text
    assert started == []  # a root cause was found, and the chain did not start
    assert r.json()["jobs"]["diagnose"]["new"] == 1

    # the chain can still be run by hand
    assert client.post(f"/api/v1/agents/{agent_id}/loop/auto").json()["started"] is True
    assert [a for a, _ in started] == [agent_id]

    # back on
    assert client.patch("/api/v1/loop/settings", json={"auto": True}).json()["auto"] is True


def test_the_setting_belongs_to_one_project(client, started):
    assert client.patch("/api/v1/loop/settings", json={"auto": False}).status_code == 200
    other = TestClient(app)
    with other:
        sign_in(other, f"Other {secrets.token_hex(3)}")
        assert other.get("/api/v1/loop/settings").json()["auto"] is True
    assert client.get("/api/v1/loop/settings").json()["auto"] is False
    assert client.patch("/api/v1/loop/settings", json={"auto": True}).status_code == 200


def test_only_admins_change_it_and_it_must_be_true_or_false(client):
    assert client.patch("/api/v1/loop/settings", json={"auto": "sometimes"}).status_code == 422
    assert client.patch("/api/v1/loop/settings", json={}).status_code == 422
    project = client.get("/api/v1/auth/me").json()["project"]["name"]
    member = TestClient(app)
    with member:
        sign_in(member, project, role="viewer")
        assert member.get("/api/v1/loop/settings").status_code == 200
        assert member.patch("/api/v1/loop/settings", json={"auto": False}).status_code == 403
