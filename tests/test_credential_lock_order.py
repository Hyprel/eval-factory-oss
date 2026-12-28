# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Deleting a credential locks the project first and the credential second, like whoever adds a row that names both. The other way
round the two waited for each other, and Postgres ended one with a 500."""
import json
import secrets

import pytest
from app.config import settings
from app.db import session_scope
from app.main import app
from app.models import Agent, AgentVersion, Project
from conftest import sign_in
from fastapi.testclient import TestClient
from held import Hold, Work, after_statement
from sqlalchemy import select


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from test_pull_sdk import LISTED

    (tmp_path / "listed.py").write_text(LISTED.replace('name = "listed"', 'name = "listed"\n    secret_names = ("token",)'))
    monkeypatch.setattr(settings, "connectors_path", tmp_path)
    with TestClient(app, raise_server_exceptions=False) as c:
        sign_in(c, f"Lock order {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


@pytest.fixture()
def after_its_first_lock():
    """Holds the first request that locks a project or a credential, right after it has that lock."""
    with after_statement(r"FROM (credentials|projects)\b.*FOR (NO KEY )?UPDATE") as hold:
        yield hold


def credential(client, name: str = "k", provider: str = "connector", secret: object = None) -> int:
    made = client.post("/api/v1/credentials", json={"provider": provider, "name": name, "secret": secret or {"token": "synthetic"}})
    assert made.status_code == 200, made.text
    return made.json()["id"]


def together(client, hold: Hold, credential_id: int, other) -> tuple[int, int]:
    """The delete has its first lock, `other` runs until it waits or ends, the delete goes on. Both answers."""
    deleting = Work(lambda: client.delete(f"/api/v1/credentials/{credential_id}"))
    deleting.reaches(hold)
    second = Work(other)
    second.waits_or_ends()
    hold.go.set()
    return deleting.end().status_code, second.end().status_code


def test_a_new_source_that_takes_the_credential(client, after_its_first_lock):
    taken = credential(client)
    answers = together(client, after_its_first_lock, taken, lambda: client.post("/api/v1/sources", json={"name": "S", "connector": "listed", "credential_id": taken}))
    assert answers == (409, 201)  # the source was first, so its credential stays


def test_the_demo_project_is_deleted(client, request):
    first = credential(client, "a", "openai", "sk-synthetic-1")
    credential(client, "b", "openai", "sk-synthetic-2")
    hold = request.getfixturevalue("after_its_first_lock")  # only now: saving a model key locks the project too
    with session_scope() as db:
        db.get_one(Project, client.pid).settings = {"demo": True}
    assert together(client, hold, first, lambda: client.delete("/api/v1/demo")) == (200, 200)


def test_a_transaction_that_changed_the_agent_and_adds_a_version(client):
    """It needs the project only as a foreign key does, so the delete must not lock it harder than an update."""
    used = credential(client)
    with session_scope() as db:
        agent = Agent(project_id=client.pid, name="G", provider="mock", credential_id=used)
        db.add(agent)
        db.flush()
        agent_id = agent.id
    with session_scope() as db:
        db.scalars(select(Agent).where(Agent.id == agent_id).with_for_update(key_share=True)).one().loop_jobs = json.loads('{"x": 1}')
        db.flush()
        deleting = Work(lambda: client.delete(f"/api/v1/credentials/{used}"))
        assert deleting.waits_or_ends()
        db.add(AgentVersion(project_id=client.pid, agent_id=agent_id, number=1, prompt="p"))
    assert deleting.end().status_code == 200
