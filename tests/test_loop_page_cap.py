# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Only the windowed loop summary counts every failing conversation; the loop pages (items, issues, one issue,
one conversation, SME journeys) read at most the newest `loop_ledger.LIMIT`, and one conversation's page loads only
that conversation, so no page pulls every failing call of all time into one giant IN list."""
import secrets

import pytest
from app import loop_ledger
from app.db import session_scope
from app.services.scores import refresh_call_outcome
from app.main import app
from app.models import Agent, CallLog, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def project():
    with TestClient(app) as c:
        sign_in(c, f"Loop page cap {secrets.token_hex(4)}")
        pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        ids = []
        with session_scope() as db:
            agent = Agent(project_id=pid, name="Ravi", provider="mock")
            db.add(agent)
            db.flush()
            m = Metric(project_id=pid, name="Rule", slug=f"rule_{secrets.token_hex(3)}", type="custom_code", eval_type="binary", code="result = True", enabled=True, role="deciding")
            db.add(m)
            db.flush()
            for i in range(8):
                call = CallLog(project_id=pid, agent_id=agent.id, source="api", external_id=f"pc-{i}", status="completed", transcript=[])
                db.add(call)
                db.flush()
                db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_slug=m.slug, metric_type="custom_code",
                             eval_type="binary", status="ok", value=False, passed=False))
                db.flush()
                refresh_call_outcome(db, call)
                ids.append(call.id)
        yield c, pid, agent.id, ids


def test_pages_read_at_most_the_limit(project, monkeypatch):
    c, pid, _, ids = project
    monkeypatch.setattr(loop_ledger, "LIMIT", 3)
    with session_scope() as db:
        assert len(loop_ledger.Facts(db, pid).calls) == 3
        assert len(loop_ledger.Facts(db, pid, limit=None).calls) == 8
    items = c.get("/api/v1/loop/items").json()
    # the list is the newest LIMIT; the count is still every failing conversation
    assert len(items["items"]) == 3 and items["total"] == 8
    s = c.get("/api/v1/loop/summary", params={"days": 30}).json()
    assert s["total"] == 8  # the windowed summary counts all of them


def test_one_conversation_loads_only_that_call(project, monkeypatch):
    c, pid, agent_id, ids = project
    monkeypatch.setattr(loop_ledger, "LIMIT", 3)
    with session_scope() as db:
        facts = loop_ledger.Facts(db, pid, agent_id, call_id=ids[0])
        assert [x.id for x in facts.calls] == [ids[0]] and facts.cited == []
    # the oldest one, outside the newest LIMIT, still opens
    r = c.get(f"/api/v1/loop/items/{ids[0]}")
    assert r.status_code == 200, r.text
