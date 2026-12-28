"""The Loop page counts issues, not conversations: GET /loop/summary's `issues` block and GET /loop/issues."""
import secrets
from datetime import timedelta

import pytest
from app import loop_stages
from app.db import session_scope
from app.main import app
from app.models import AgentVersion, CallLog, Issue, Metric, Score, utcnow
from fastapi.testclient import TestClient
from conftest import sign_in

BASE = "Greet the caller. Answer claim questions."


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Loop issues {secrets.token_hex(3)}")
        yield c


def new_agent(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Issues {secrets.token_hex(3)}", "provider": "vapi", "description": BASE}).json()
    with session_scope() as db:
        m = Metric(project_id=project_id, agent_id=agent["id"], name="Check", slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                   prompt="Check?\n\n{{transcript}}", pass_condition={"op": "==", "value": True})
        db.add(m)
        db.flush()
        metric_id = m.id
        db.add(AgentVersion(project_id=project_id, agent_id=agent["id"], number=1, prompt=BASE, status="retired", source="manual", released_at=utcnow() - timedelta(days=3)))
    return project_id, agent["id"], metric_id


def add_call(project_id, agent_id, metric_id, passed, *, started=None, environment=None):
    with session_scope() as db:
        call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"li-{secrets.token_hex(4)}", status="completed", success=passed,
                       transcript=[], duration_s=8, call_started_at=started or utcnow() - timedelta(days=2), environment=environment)
        db.add(call)
        db.flush()
        db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=metric_id, metric_name="Check", metric_type="llm_judge", eval_type="binary", status="ok",
                     value=passed, passed=passed))
        return call.id


def add_issue(project_id, agent_id, metric_id, calls, *, status="open", title="Issue", **extra):
    with session_scope() as db:
        issue = Issue(project_id=project_id, agent_id=agent_id, title=title, kind="business", cause=f"c_{secrets.token_hex(3)}", metric_id=metric_id,
                      metric_name="Check", evidence=[{"call_id": c, "quote": "q", "span": "", "note": ""} for c in calls], status=status, **extra)
        db.add(issue)
        db.flush()
        return issue.id


def test_issue_summary_and_list(client):
    project_id, agent_id, metric_id = new_agent(client)
    failed = [add_call(project_id, agent_id, metric_id, False) for _ in range(5)]
    passed = [add_call(project_id, agent_id, metric_id, True) for _ in range(2)]
    add_call(project_id, agent_id, metric_id, False, environment="uat")  # a UAT call is never production
    add_call(project_id, agent_id, metric_id, False, started=utcnow() - timedelta(days=45))  # outside the 30 days scored

    open_id = add_issue(project_id, agent_id, metric_id, failed[:2], title="No fix yet")
    person = add_issue(project_id, agent_id, metric_id, [failed[2]], status="escalated", title="Needs a tool", escalated_reason="It needs a refund tool.",
                       escalated_at=utcnow(), escalated_version=2)
    closed = add_issue(project_id, agent_id, metric_id, [failed[3]], title="Was fixed")
    with session_scope() as db:
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt=BASE + " Fixed.", status="live", source="fix", issue_ids=[closed],
                            released_at=utcnow() - timedelta(days=1)))
        db.get(Issue, closed).status = "fixed"
    # three live conversations after the release pass the same eval: scoring (or the periodic sweep) closes it; a
    # read no longer does. These rows skip scoring, so the sweep stands in.
    for _ in range(3):
        add_call(project_id, agent_id, metric_id, True, started=utcnow() - timedelta(hours=1))
    loop_stages.sweep()

    s = client.get("/api/v1/loop/summary", params={"agent_id": agent_id}).json()["issues"]
    assert s["total"] == 3
    assert s["closed"] == 1
    assert s["escalated"] == 1
    assert s["open"] == 1
    assert s["in_progress"] == 1
    assert s["reached"] == {"rca": 3, "fix": 2, "uat": 1, "released": 1, "closed": 1}
    # failed[4] is the one failed production conversation no issue cites (the 45-day-old one counts too: the agent page reads the newest 50)
    assert s["unanalyzed"] == 2
    # scored in 30 days: 5 failed + 2 passed + 3 live checks; the UAT and the old call are left out
    assert s["scored"] == 10
    assert s["flagged"] == 5
    assert len(passed) == 2

    rows = client.get("/api/v1/loop/issues", params={"agent_id": agent_id}).json()["items"]
    assert [r["id"] for r in rows] == [person, open_id, closed]  # needs a person, in progress, closed
    by = {r["id"]: r for r in rows}
    assert by[person]["state"] == "escalated"
    assert by[person]["reason"] == "It needs a refund tool."
    uat = next(m for m in by[person]["progress"] if m["key"] == "replay")
    assert uat["status"] == "failed" and uat["detail"].startswith("Needs a person: It needs a refund tool.")
    assert by[open_id]["state"] == "open" and by[open_id]["conversations"] == 2
    assert {c["id"] for c in by[open_id]["calls"]} == set(failed[:2])
    assert by[closed]["state"] == "closed"
    assert by[closed]["fixed_in"] == 2
    assert by[closed]["live"] == {"passed": 3, "needed": 3}
    assert [m["status"] for m in by[closed]["progress"]] == ["complete", "complete", "passed", "complete", "passed"]

    only = client.get("/api/v1/loop/issues", params={"agent_id": agent_id, "status": "escalated"}).json()
    assert only["total"] == 1 and only["items"][0]["id"] == person
    found = client.get("/api/v1/loop/issues", params={"agent_id": agent_id, "q": "refund"}).json()
    assert found["total"] == 0  # search reads titles, agents and evals, not reasons
    found = client.get("/api/v1/loop/issues", params={"agent_id": agent_id, "q": "needs a tool"}).json()
    assert [r["id"] for r in found["items"]] == [person]


def test_issue_milestones_match_conversation_ledger(client):
    """An issue's milestones and its conversation's milestones come from the same rules."""
    project_id, agent_id, metric_id = new_agent(client)
    call = add_call(project_id, agent_id, metric_id, False)
    issue = add_issue(project_id, agent_id, metric_id, [call])
    other = add_issue(project_id, agent_id, metric_id, [add_call(project_id, agent_id, metric_id, False)])
    with session_scope() as db:  # replay passed this issue but not the other one in the same draft: not tested in UAT yet
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt=BASE, status="draft", source="fix", issue_ids=[issue, other],
                            test={"rows": [{"issue_id": issue, "passed": 1, "total": 1, "failing": []}, {"issue_id": other, "passed": 0, "total": 1, "failing": []}],
                                  "controls": {"passed": 0, "total": 0}}))
    row = next(r for r in client.get("/api/v1/loop/issues", params={"agent_id": agent_id}).json()["items"] if r["id"] == issue)
    conv = client.get(f"/api/v1/loop/items/{call}").json()
    assert row["state"] == "fix"
    assert [(m["key"], m["status"]) for m in row["progress"]][2:] == [(m["key"], m["status"]) for m in conv["progress"]][2:]
    assert next(m for m in row["progress"] if m["key"] == "replay")["status"] == "in_progress"
    assert "uat" not in row["reached"]


def test_summary_keeps_conversation_fields(client):
    project_id, agent_id, metric_id = new_agent(client)
    add_call(project_id, agent_id, metric_id, False)
    s = client.get("/api/v1/loop/summary", params={"agent_id": agent_id}).json()
    assert s["total"] == 1 and len(s["milestones"]) == 5
    assert s["issues"]["total"] == 0 and s["issues"]["unanalyzed"] == 1
