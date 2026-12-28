"""The agents list carries what the Agents page shows per agent, without a query per agent."""
import secrets
from datetime import timedelta

import pytest
from app.db import engine, session_scope
from app.main import app
from app.models import Agent, AgentMetricOff, AgentVersion, CallLog, Issue, utcnow
from fastapi.testclient import TestClient
from sqlalchemy import event
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Stats {secrets.token_hex(3)}")
        yield c


def _project_id(client) -> int:
    return client.get("/api/v1/auth/me").json()["project"]["id"]


def _listed(client):
    """GET /api/v1/agents, and how many SELECTs it took."""
    statements: list[str] = []

    def count(conn, cursor, statement, *_a):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", count)
    try:
        r = client.get("/api/v1/agents")
    finally:
        event.remove(engine, "before_cursor_execute", count)
    assert r.status_code == 200, r.text
    return r, len([s for s in statements if s.lstrip().upper().startswith("SELECT")])


def test_agent_list_stats(client):
    pid = _project_id(client)
    # a rate is only given while some metric decides
    made = client.post("/api/v1/metrics", json={"name": "Done", "type": "llm_judge", "eval_type": "binary", "prompt": "Did the agent help?",
                                                "category": "Test", "role": "deciding"})
    assert made.status_code == 200, made.text
    now = utcnow()
    with session_scope() as db:
        voice = Agent(project_id=pid, name="Voice", provider="elevenlabs", provider_config={"agent_id": "agent_x"})
        quiet = Agent(project_id=pid, name="Quiet", provider="vapi", provider_config={})
        db.add_all([voice, quiet])
        db.flush()
        calls = [
            CallLog(project_id=pid, agent_id=voice.id, external_id="a", success=True, call_started_at=now - timedelta(days=1)),
            CallLog(project_id=pid, agent_id=voice.id, external_id="b", success=False, call_started_at=now - timedelta(hours=2)),
            CallLog(project_id=pid, agent_id=voice.id, external_id="c", success=True, call_started_at=now - timedelta(days=45)),
            # UAT calls never count, however recent
            CallLog(project_id=pid, agent_id=voice.id, external_id="d", success=False, environment="uat", call_started_at=now),
        ]
        issues = [
            Issue(project_id=pid, agent_id=voice.id, title=f"I{n}", cause=f"c{n}", metric_name="m", status=status)
            for n, status in enumerate(["verified", "verified", "open", "fixed", "escalated"])
        ]
        versions = [
            AgentVersion(project_id=pid, agent_id=voice.id, number=1, status="retired"),
            AgentVersion(project_id=pid, agent_id=voice.id, number=2, status="live", source="fix"),
            AgentVersion(project_id=pid, agent_id=voice.id, number=3, status="draft", source="fix"),
        ]
        db.add_all([*calls, *issues, *versions])
        db.flush()
        voice_id, quiet_id = voice.id, quiet.id

    r, selects = _listed(client)
    by_id = {a["id"]: a for a in r.json()}
    # a handful of grouped queries (auth, agents, calls, issues, versions, and five for the metrics that decide for each
    # agent), not one per agent
    assert selects <= 10

    v = by_id[voice_id]
    assert v["voice"] is True
    assert v["conversation_count"] == 3
    assert v["failed_count"] == 1
    assert v["recent_count"] == 2
    assert v["recent_pass_rate"] == pytest.approx(0.5)
    assert v["last_conversation_at"].startswith((now - timedelta(hours=2)).strftime("%Y-%m-%dT%H"))
    assert v["issues"] == {"closed": 2, "in_progress": 2, "needs_person": 1, "open": 1, "released": 1}
    assert v["issue_count"] == 5 and v["open_issues"] == 1
    assert v["live_version"] == 2

    q = by_id[quiet_id]
    assert q["voice"] is False
    assert q["conversation_count"] == 0 and q["recent_count"] == 0 and q["recent_pass_rate"] is None
    assert q["last_conversation_at"] is None and q["live_version"] is None
    assert q["issues"]["closed"] == 0

    # the agent page reads the same figures
    one = client.get(f"/api/v1/agents/{voice_id}").json()
    assert one["issues"] == v["issues"] and one["live_version"] == 2 and one["recent_count"] == 2

    # twelve more agents, each with a conversation, a Deciding metric of its own and the shared one switched off
    for n in range(12):
        with session_scope() as db:
            more = Agent(project_id=pid, name=f"More {n}", provider="vapi", provider_config={})
            db.add(more)
            db.flush()
            db.add(CallLog(project_id=pid, agent_id=more.id, external_id=f"m{n}", success=True, call_started_at=now))
            db.add(AgentMetricOff(agent_id=more.id, metric_id=made.json()["id"]))
            more_id = more.id
        own = client.post("/api/v1/metrics", json={"name": f"Own {n}", "type": "llm_judge", "eval_type": "binary", "prompt": "Did the agent help?",
                                                   "category": "Test", "role": "deciding", "agent_id": more_id})
        assert own.status_code == 200, own.text
    r, with_more = _listed(client)
    assert len(r.json()) == 14 and with_more == selects
