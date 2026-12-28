"""Metrics are assigned per agent: a project-wide metric can be switched off for one agent and keeps running for the rest."""
import asyncio
import json
import secrets

import pytest
from app.config import settings
from app.db import session_scope
from app.eval import engine, sandbox
from app.main import app
from app.models import Agent, CallLog, Metric
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"AM {secrets.token_hex(3)}")
        yield c


def _setup(client) -> tuple[int, int, int, int, int]:
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        a, b = Agent(project_id=pid, name="A", provider="mock"), Agent(project_id=pid, name="B", provider="mock")
        db.add_all([a, b])
        db.flush()
        tag = secrets.token_hex(3)
        shared = Metric(project_id=pid, name=f"Shared {tag}", slug=f"shared_{tag}", type="custom_code", eval_type="binary", code="result = True", enabled=True)
        own = Metric(project_id=pid, agent_id=a.id, name=f"Own {tag}", slug=f"own_{tag}", type="custom_code", eval_type="binary", code="result = True", enabled=True)
        db.add_all([shared, own])
        db.flush()
        return pid, a.id, b.id, shared.id, own.id


def _runs(pid: int, agent_id: int) -> set[int]:
    with session_scope() as db:
        return {m.id for m in engine.select_metrics(db, pid, agent_id=agent_id)}


def test_project_metric_switched_off_for_one_agent_only(client):
    pid, a, b, shared, own = _setup(client)
    listed = {m["id"]: m for m in client.get(f"/api/v1/agents/{a}/metrics").json()["metrics"]}
    assert listed[shared]["scope"] == "project" and listed[shared]["on"] and listed[own]["scope"] == "agent"
    assert own not in {m["id"] for m in client.get(f"/api/v1/agents/{b}/metrics").json()["metrics"]}

    r = client.put(f"/api/v1/agents/{a}/metrics/{shared}", json={"on": False})
    assert r.status_code == 200 and not {m["id"]: m for m in r.json()["metrics"]}[shared]["on"]
    assert shared not in _runs(pid, a) and own in _runs(pid, a)
    assert shared in _runs(pid, b)

    assert client.put(f"/api/v1/agents/{a}/metrics/{shared}", json={"on": True}).status_code == 200
    assert shared in _runs(pid, a)


def test_own_metric_switch_and_other_agents_metric_refused(client):
    pid, a, b, shared, own = _setup(client)
    assert client.put(f"/api/v1/agents/{a}/metrics/{own}", json={"on": False}).status_code == 200
    assert own not in _runs(pid, a)
    assert client.put(f"/api/v1/agents/{b}/metrics/{own}", json={"on": True}).status_code == 422


def test_own_metrics_only_and_back(client):
    pid, a, b, shared, own = _setup(client)
    r = client.put(f"/api/v1/agents/{a}/metrics-scope", json={"own_only": True})
    assert r.status_code == 200 and r.json()["own_only"] is True
    assert _runs(pid, a) == {own}
    assert client.put(f"/api/v1/agents/{a}/metrics-scope", json={"own_only": False}).json()["own_only"] is False
    assert shared in _runs(pid, a)


def test_tab_shows_on_exactly_what_scoring_runs(client):
    """The agent's Metrics tab and scoring read one rule, so 'on' always matches what runs, whatever the switches say."""
    pid, a, b, shared, own = _setup(client)
    client.put(f"/api/v1/agents/{a}/metrics/{shared}", json={"on": False})
    client.put(f"/api/v1/agents/{b}/metrics-scope", json={"own_only": True})
    for agent in (a, b):
        listed = client.get(f"/api/v1/agents/{agent}/metrics").json()["metrics"]
        assert {m["id"] for m in listed if m["on"]} == _runs(pid, agent)


def test_only_the_conversations_own_projects_code_ever_reaches_the_sandbox(client, monkeypatch):
    """What the sandbox is given (run_code, and run_batch later) is the metrics chosen for the conversation: never
    another project's, not even one asked for by its id. A batch shares one `data`, the conversation's."""
    monkeypatch.setattr(settings, "allow_custom_code", True)
    monkeypatch.setattr(settings, "sandbox_url", "")
    foreign_pid, _, _, foreign, _ = _setup(client)
    with session_scope() as db:
        db.get_one(Metric, foreign).code = "_result = 'ANOTHER PROJECT'"
    sign_in(client, f"AM other {secrets.token_hex(3)}")
    pid, a, _, mine, own = _setup(client)
    assert pid != foreign_pid
    with session_scope() as db:
        for mid in (mine, own):
            db.get_one(Metric, mid).code = f"_result = True  # mine {mid}"
        call = CallLog(project_id=pid, agent_id=a, external_id=f"am-{secrets.token_hex(4)}",
                       transcript=[{"role": "caller", "content": "Hi"}, {"role": "agent", "content": "Hello"}])
        db.add(call)
        db.flush()
        cid = call.id

    given: list[str] = []
    real = sandbox._run_local

    async def seen(payload: bytes):
        given.append(json.loads(payload)["code"])
        return await real(payload)

    monkeypatch.setattr(sandbox, "_run_local", seen)
    asyncio.run(engine.evaluate_call(cid, [mine, own, foreign]))
    assert given and all("# mine" in code for code in given), given
    given.clear()
    asyncio.run(engine.evaluate_call(cid))
    assert given and not any("ANOTHER PROJECT" in code for code in given), given
