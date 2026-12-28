# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""the agent page shows two conversation counts, the header's (last 30 days) and the Setup card's (all time).
Both count the same conversations (production only) and give a pass rate over the same ones (those with a verdict), so
the API says how many had a verdict in each window and the page can label both figures."""
import secrets
from datetime import timedelta

import pytest
from app.db import session_scope
from app.main import app
from app.models import Agent, CallLog, utcnow
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Counts {secrets.token_hex(3)}")
        yield c


def test_both_windows_say_how_many_conversations_had_a_verdict(client):
    # a rate is only given while some metric decides
    made = client.post("/api/v1/metrics", json={"name": "Done", "type": "llm_judge", "eval_type": "binary", "prompt": "Did the agent help?",
                                                "category": "Test", "role": "deciding"})
    assert made.status_code == 200, made.text
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    now = utcnow()
    with session_scope() as db:
        agent = Agent(project_id=pid, name="Counted", provider="vapi", provider_config={})
        db.add(agent)
        db.flush()
        db.add_all([
            CallLog(project_id=pid, agent_id=agent.id, external_id="r-pass", success=True, call_started_at=now - timedelta(days=1)),
            CallLog(project_id=pid, agent_id=agent.id, external_id="r-fail", success=False, call_started_at=now - timedelta(days=2)),
            # no verdict yet (not scored, or incomplete): counted as a conversation, out of the pass rate
            CallLog(project_id=pid, agent_id=agent.id, external_id="r-none", success=None, call_started_at=now - timedelta(days=3)),
            CallLog(project_id=pid, agent_id=agent.id, external_id="old-pass", success=True, call_started_at=now - timedelta(days=60)),
            CallLog(project_id=pid, agent_id=agent.id, external_id="old-none", success=None, call_started_at=now - timedelta(days=61)),
            # UAT: never counted, in either window
            CallLog(project_id=pid, agent_id=agent.id, external_id="uat", success=False, environment="uat", call_started_at=now),
        ])
        db.flush()
        agent_id = agent.id

    a = client.get(f"/api/v1/agents/{agent_id}").json()
    # last 30 days (the header)
    assert a["recent_count"] == 3 and a["recent_scored"] == 2 and a["recent_pass_rate"] == pytest.approx(0.5)
    # all time (the Setup card)
    assert a["conversation_count"] == 5 and a["scored_count"] == 3 and a["conversation_pass_rate"] == pytest.approx(2 / 3)
    assert a["recent_days"] == 30

    listed = {x["id"]: x for x in client.get("/api/v1/agents").json()}[agent_id]
    assert (listed["recent_scored"], listed["scored_count"]) == (2, 3)
