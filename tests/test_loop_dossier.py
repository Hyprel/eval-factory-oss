"""One root cause in full: its grouped conversations, each fix attempt with where it stopped, and nothing from other projects."""
import secrets

import pytest
from app.db import session_scope
from app.main import app
from app.models import Agent, AgentVersion, CallLog, Issue, Metric
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"D {secrets.token_hex(3)}")
        yield c


def test_dossier_shows_grouping_and_why_each_attempt_stopped(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    tag = secrets.token_hex(3)
    with session_scope() as db:
        agent = Agent(project_id=pid, name="A", provider="mock")
        db.add(agent)
        db.flush()
        metric = Metric(project_id=pid, agent_id=agent.id, name=f"Company Name Said {tag}", slug=f"company_{tag}", type="custom_code", eval_type="binary", code="result = True")
        calls = [CallLog(project_id=pid, agent_id=agent.id, source="api", external_id=f"c{n}-{tag}", success=False) for n in range(3)]
        db.add_all([metric, *calls])
        db.flush()
        issue = Issue(project_id=pid, agent_id=agent.id, title="Never said the company name", cause=f"name-{tag}", metric_id=metric.id, metric_name=metric.name, status="open",
                      evidence=[{"call_id": str(calls[0].id), "quote": "Hello, this is the desk.", "span": "00:00", "note": "No company name."},
                                {"call_id": calls[1].id, "quote": "Hello.", "explanation": "Same opening.", "metrics": [metric.name]}])
        db.add(issue)
        db.flush()
        db.add_all([
            AgentVersion(project_id=pid, agent_id=agent.id, number=1, prompt="p", status="live", source="manual"),
            AgentVersion(project_id=pid, agent_id=agent.id, number=2, prompt="p2", status="draft", source="fix", issue_ids=[issue.id],
                         hunks=[{"issue_id": issue.id, "target": "first_message", "before": "Hello, this is the desk.", "after": "Hello, this is Acme.", "why": "name the company"}],
                         test={"rows": [{"issue_id": issue.id, "title": issue.title, "passed": 1, "total": 2, "failing": [calls[1].id]}]}),
            AgentVersion(project_id=pid, agent_id=agent.id, number=3, prompt="p3", status="draft", source="fix", issue_ids=[issue.id], hunks=[],
                         test={"rows": [{"issue_id": issue.id, "title": issue.title, "passed": 2, "total": 2, "failing": []}],
                               "uat": {"status": "failed", "mode": "voice", "error": "A check that passed before fails on the draft", "call_ids": [calls[2].id],
                                       "rows": [{"issue_id": issue.id, "passed": 1, "total": 1, "failing": []}],
                                       "regressions": [{"call_id": calls[2].id, "metric_name": "Payment Date Captured"}]}}),
        ])
        issue_id, first_call = issue.id, calls[0].id

    d = client.get(f"/api/v1/loop/issues/{issue_id}").json()
    assert [m["call_id"] for m in d["members"]] and {m["call_id"] for m in d["members"]} == {first_call, first_call + 1}
    assert d["members"][-1]["quotes"][0]["text"] == "Hello, this is the desk." and d["members"][-1]["why"] == "No company name."
    by_version = {a["version"]: a for a in d["attempts"]}
    assert by_version[2]["outcome"]["state"] == "failed" and "1 of 2" in by_version[2]["outcome"]["text"]
    assert by_version[2]["edits"][0]["target"] == "first_message"
    assert by_version[3]["outcome"]["state"] == "failed" and "Payment Date Captured" in by_version[3]["outcome"]["text"]
    assert d["live_checks"] is None
    assert d["call_names"][str(first_call + 2)]["external_id"].startswith("c2-")
    assert client.get("/api/v1/loop/issues/99999999").status_code == 404
