# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""3a: every conversation has a title (`title`, `title_source`) in the list and on its page, and
`GET /calls?environment=test` lists everything that is not production. The title rule itself is tests/test_titles.py."""
import secrets
from datetime import datetime, timezone

import pytest
from app import analytics_store
from app.db import session_scope
from app.main import app
from app.models import CallLog, Project
from app.services import conversations
from sqlalchemy import text
from conftest import sign_in
from fastapi.testclient import TestClient

START = datetime(2026, 12, 9, 6, 40, tzinfo=timezone.utc)  # 12:10 in Kolkata
TALK = [{"role": "agent", "content": "Meridian Bank, how can I help?"}, {"role": "caller", "content": "  Where is\n my   card? "}]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Conversation titles")
        yield c


def _add(project_id: int, copied: bool = False, **fields) -> int:
    fields.setdefault("transcript", TALK)
    with session_scope() as db:
        row = CallLog(project_id=project_id, source="api", external_id=f"t-{secrets.token_hex(4)}", status="completed", success=True,
                      call_started_at=START, **fields)
        db.add(row)
        db.flush()
        if copied:
            conversations.publish(db, row)  # into ClickHouse, where the words are read from
        return row.id


def test_the_list_and_the_page_carry_the_title(client):
    project = client.get("/api/v1/auth/me").json()["project"]
    with session_scope() as db:
        db.get(Project, project["id"]).timezone = "Asia/Kolkata"
    by_summary = _add(project["id"], call_metadata={"summary": "Card replacement status", "intent": "card"})
    by_intent = _add(project["id"], call_metadata={"intent": "address change"})
    by_message = _add(project["id"], call_metadata={"summary": 12})
    by_time = _add(project["id"], transcript=[], call_metadata={})
    expected = {by_summary: ("Card replacement status", "summary"), by_intent: ("address change", "intent"),
                by_message: ("Where is my card?", "first_message"), by_time: ("Conversation at 2026-12-09 12:10", "time")}

    listed = {c["id"]: c for c in client.get("/api/v1/calls", params={"limit": 200}).json()}
    paged = {c["id"]: c for c in client.get("/api/v1/calls", params={"paged": "true", "limit": 200}).json()["items"]}
    for call_id, (title, source) in expected.items():
        for row in (listed[call_id], paged[call_id], client.get(f"/api/v1/calls/{call_id}").json()):
            assert (row["title"], row["title_source"]) == (title, source)


def test_environment_test_lists_everything_that_is_not_production(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Env {secrets.token_hex(3)}", "provider": "vapi", "description": "x"}).json()["id"]
    ids = {env: _add(project_id, agent_id=agent, environment=env) for env in (None, "production", "unknown", "uat", "simulation")}
    page = lambda **kw: {c["id"] for c in client.get("/api/v1/calls", params={"limit": 200, "agent_id": agent, **kw}).json()}  # noqa: E731
    assert page(environment="test") == {ids["uat"], ids["simulation"]}
    assert page(environment="production") == {ids[None], ids["production"], ids["unknown"]}
    assert page(environment="uat") == {ids["uat"]}
    assert page(environment="simulation") == {ids["simulation"]}
    assert page() == set(ids.values())
    paged = client.get("/api/v1/calls", params={"paged": "true", "agent_id": agent, "environment": "test"}).json()
    assert paged["total"] == 2


def test_the_list_reads_only_the_first_caller_turn_of_a_copied_conversation(client, monkeypatch):
    project = client.get("/api/v1/auth/me").json()["project"]
    long_turn = "word " * 40
    said = {"plain": TALK, "blank_first": [{"role": "caller", "content": " \u200b "}, {"role": "caller", "content": "Second turn"}],
            "long": [{"role": "agent", "content": "Hello"}, {"role": "caller", "content": long_turn}, {"role": "caller", "content": "later"}],
            "agent_only": [{"role": "agent", "content": "Hello?"}]}
    ids = {name: _add(project["id"], copied=True, transcript=turns, call_metadata={}) for name, turns in said.items()}
    with_summary = _add(project["id"], copied=True, call_metadata={"summary": "From the summary"})

    read = analytics_store.read_transcripts

    spoken = {ids["plain"], ids["blank_first"], ids["long"], with_summary}

    def refused(refs, *a, **k):  # the list's own check of a conversation with no spoken turn (agent_only) does read its transcript
        if {r.id for r in refs} & spoken:
            raise AssertionError("the list must not read whole transcripts for titles")
        return read(refs, *a, **k)

    asked: list[str] = []
    ask = analytics_store._query
    monkeypatch.setattr(analytics_store, "read_transcripts", refused)
    monkeypatch.setattr(analytics_store, "_query", lambda *a, **k: asked.append(a[0]) or ask(*a, **k))
    rows = {c["id"]: c for c in client.get("/api/v1/calls", params={"limit": 200}).json()}

    assert (rows[ids["plain"]]["title"], rows[ids["plain"]]["title_source"]) == ("Where is my card?", "first_message")
    assert rows[ids["blank_first"]]["title_source"] == "time"  # the first caller turn is blank: not the next one
    assert rows[ids["agent_only"]]["title_source"] == "time"
    assert rows[ids["long"]]["title"] == "word " * 15 + "word…" and len(rows[ids["long"]]["title"]) <= 81
    assert rows[with_summary]["title"] == "From the summary"
    first_turn_questions = [sql for sql in asked if "argMin(content, idx)" in sql]
    assert len(first_turn_questions) == 1 and "* EXCEPT" not in first_turn_questions[0]  # one question for the page, one turn each


def test_a_copied_conversation_is_titled_from_clickhouse_and_one_not_copied_from_the_old_column(client):
    project = client.get("/api/v1/auth/me").json()["project"]
    copied = _add(project["id"], copied=True, call_metadata={})
    waiting = _add(project["id"], call_metadata={})
    with session_scope() as db:  # the old column now says something else: a masked copy is what ClickHouse holds
        db.execute(text("UPDATE call_logs SET transcript = CAST(:t AS json) WHERE id IN (:a, :b)"),
                   {"t": '[{"role": "caller", "content": "Only the old column says this"}]', "a": copied, "b": waiting})
    rows = {c["id"]: c for c in client.get("/api/v1/calls", params={"limit": 200}).json()}
    assert rows[copied]["title"] == "Where is my card?"
    assert rows[waiting]["title"] == "Only the old column says this"
