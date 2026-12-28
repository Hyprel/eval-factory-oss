# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""PR 4B contract, the server's side. Section 2: `call_title` on GET /api/v1/traces. Section 5: the simulated caller of a
prompt replay is the project's own model. No model is called: the provider request is stubbed. Fictional values only."""
import asyncio
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from app import fixer
from app.db import engine, session_scope
from app.main import app
from app.models import CallLog, Span
from app.providers import llm
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import event

AT = datetime(2026, 12, 9, 6, 40, tzinfo=timezone.utc)


def signed_in(org: str):
    client = TestClient(app)
    client.__enter__()
    sign_in(client, org)
    client.project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    return client


@pytest.fixture(scope="module")
def mine():
    client = signed_in("Walkthrough traces")
    yield client
    client.__exit__(None, None, None)


@pytest.fixture(scope="module")
def theirs():
    client = signed_in("Someone else (walkthrough)")
    yield client
    client.__exit__(None, None, None)


def new_agent(client, name: str = "Meridian Bank Assist") -> int:
    return client.post("/api/v1/agents", json={"name": name, "provider": "vapi", "description": "x"}).json()["id"]


def new_call(client, agent: int, *, metadata=None, said: str = "") -> int:
    with session_scope() as db:
        call = CallLog(project_id=client.project_id, agent_id=agent, source="api", external_id=f"wt-{secrets.token_hex(6)}",
                       status="completed", success=True, call_started_at=AT, duration_s=36,
                       transcript=[{"role": "caller", "content": said}] if said else [], call_metadata=metadata or {})
        db.add(call)
        db.flush()
        return call.id


def new_trace(client, agent: int, *, call: int | None = None, about: int | None = None, at: int = 0) -> str:
    """One stored trace: `call` as a customer's span hangs off a conversation, `about` as the platform's own work names one."""
    trace_id = secrets.token_hex(16)
    started = AT + timedelta(seconds=at)
    with session_scope() as db:
        db.add(Span(project_id=client.project_id, agent_id=agent, call_log_id=call, source_call_id=about,
                    source="replay" if about else "otel", trace_id=trace_id, span_id=secrets.token_hex(8), name="agent turn",
                    kind="LLM", start_time=started, end_time=started + timedelta(seconds=1), duration_ms=1000.0))
    return trace_id


def rows_of(client, agent: int) -> dict[str, dict]:
    answer = client.get("/api/v1/traces", params={"agent_id": agent, "limit": 200})
    assert answer.status_code == 200, answer.text
    return {row["trace_id"]: row for row in answer.json()["items"]}


def listed_titles(client, agent: int) -> dict[int, str]:
    page = client.get("/api/v1/calls", params={"paged": "true", "agent_id": agent, "limit": 100}).json()
    return {item["id"]: item["title"] for item in page["items"]}


def test_call_title_is_the_title_the_conversations_list_shows(mine):
    agent = new_agent(mine)
    calls = {
        "summary": new_call(mine, agent, metadata={"summary": "Card replacement request"}, said="Where is my card?"),
        "intent": new_call(mine, agent, metadata={"intent": "payment_plan"}, said="I need more time."),
        "first_message": new_call(mine, agent, said="My card was declined at the pharmacy this morning and I do not know why, "
                                                     "could somebody please look at the account for me today?"),
        "time": new_call(mine, agent),
    }
    traces = {kind: new_trace(mine, agent, call=call, at=i) for i, (kind, call) in enumerate(calls.items())}
    listed, rows = listed_titles(mine, agent), rows_of(mine, agent)
    assert set(listed) == set(calls.values())
    for kind, call in calls.items():
        row = rows[traces[kind]]
        assert row["call_id"] == call
        assert row["call_title"] == listed[call], kind
    assert rows[traces["summary"]]["call_title"] == "Card replacement request"


def test_the_platforms_own_work_about_a_conversation_carries_its_title(mine):
    agent = new_agent(mine)
    call = new_call(mine, agent, metadata={"summary": "Booking a cleaning"})
    trace_id = new_trace(mine, agent, about=call)
    row = rows_of(mine, agent)[trace_id]
    assert (row["call_id"], row["call_title"]) == (call, "Booking a cleaning")


def test_a_trace_without_a_conversation_has_a_null_title(mine):
    agent = new_agent(mine)
    trace_id = new_trace(mine, agent)
    row = rows_of(mine, agent)[trace_id]
    assert row["call_id"] is None
    assert "call_title" in row and row["call_title"] is None


def test_another_projects_conversation_is_never_named(mine, theirs):
    secret = "Their private conversation about a loan"
    their_call = new_call(theirs, new_agent(theirs, "Their Desk"), metadata={"summary": secret}, said=secret)
    agent = new_agent(mine)
    ours = [new_trace(mine, agent, call=their_call), new_trace(mine, agent, about=their_call, at=1)]
    answer = mine.get("/api/v1/traces", params={"agent_id": agent})
    assert secret not in answer.text
    rows = rows_of(mine, agent)
    assert [rows[t]["call_title"] for t in ours] == [None, None]


def queries_for(client, agent: int) -> tuple[int, dict[str, dict]]:
    seen: list[str] = []

    def count(conn, cursor, statement, parameters, context, executemany):
        seen.append(statement)

    event.listen(engine, "before_cursor_execute", count)
    try:
        rows = rows_of(client, agent)
    finally:
        event.remove(engine, "before_cursor_execute", count)
    return len(seen), rows


def test_the_titles_take_no_more_queries_for_more_rows(mine):
    counts = []
    for size in (2, 12):
        agent = new_agent(mine)
        for i in range(size):
            # no summary or intent: the title has to be read from the transcript, the dearest of the sources
            new_trace(mine, agent, call=new_call(mine, agent, said=f"Question number {i} about my card"), at=i)
        count, rows = queries_for(mine, agent)
        assert len(rows) == size
        assert sorted(r["call_title"] for r in rows.values()) == sorted(f"Question number {i} about my card" for i in range(size))
        counts.append(count)
    assert counts[0] == counts[1], f"SQL statements for 2 rows and for 12 rows: {counts}"


# section 5: the replay's caller

CALL = SimpleNamespace(id=None, agent_id=None, call_metadata={}, dynamic_variables={}, transcript=[
    {"role": "caller", "content": "Hello, I want to move my appointment.", "start_time": 0},
    {"role": "agent", "content": "Sure, which day?", "start_time": 2},
    {"role": "caller", "content": "Friday, please.", "start_time": 5},
])


def replay(monkeypatch, config: llm.LLMConfig) -> list[tuple[str, str, str, bool]]:
    """Every request the replay sends to a provider, as (provider, model, system text, whether it is the caller's)."""
    sent: list[tuple[str, str, str, bool]] = []

    async def turn(client, cfg, messages, *args, **kwargs):
        system = str(messages[0]["content"])
        caller = system.startswith("You are replaying")
        sent.append((cfg.provider, cfg.model, system, caller))
        return {"text": fixer.REPLAY_END if caller else "Which day would suit you?", "tool_calls": [], "raw": None}

    monkeypatch.setattr(llm, "_anthropic_turn", turn)
    monkeypatch.setattr(llm, "_openai_turn", turn)
    out = asyncio.run(fixer._replay(config, "You book appointments for a dental clinic.", CALL))
    assert [t["role"] for t in out] == ["caller", "agent"]
    assert [s[3] for s in sent] == [False, True], "one agent turn, then one caller turn"
    return sent


def test_an_anthropic_projects_caller_uses_its_own_model_not_a_built_in_small_one(monkeypatch):
    config = llm.LLMConfig("anthropic", "claude-sonnet-contract-model", api_key="sk-fake-contract")
    sent = replay(monkeypatch, config)
    assert [(p, m) for p, m, _, _ in sent] == [(config.provider, config.model)] * 2


def test_an_openai_compatible_projects_caller_uses_its_own_model(monkeypatch):
    """Guard: already true on origin/main, where only Anthropic projects were given another model."""
    config = llm.LLMConfig("custom_openai", "acme-contract-model", api_key="sk-fake-contract", base_url="http://127.0.0.1:1/v1")
    sent = replay(monkeypatch, config)
    assert [(p, m) for p, m, _, _ in sent] == [(config.provider, config.model)] * 2


def test_prompt_improvement_names_no_model():
    source = (Path(fixer.__file__)).read_text(encoding="utf-8")
    named = re.findall(r"""["'](?:claude|gpt|gemini)-[\w.\-]+["']""", source)
    assert not named, f"fixer.py hard codes {named}: the project's configured model is the one to use"
