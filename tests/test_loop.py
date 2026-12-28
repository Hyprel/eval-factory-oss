# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The fix loop: diagnose a failed call, patch it, replay the test set, deploy when green.

The fixer itself (an LLM) is stubbed: these tests are the endpoint contract, not the model's judgement.
"""
import secrets

import pytest
from app import fixer
from app.db import session_scope
from app.main import app
from app.models import CallLog, Issue, Metric, Score
from app.services import releases
from fastapi.testclient import TestClient
from conftest import sign_in

METRIC = "Payment Date Captured"
TRANSCRIPT = [
    {"role": "agent", "content": "Hello, this is Acme Collections.", "start_time": 0, "end_time": 4},
    {"role": "caller", "content": "I can't pay that today.", "start_time": 5, "end_time": 7},
    {"role": "agent", "content": "Policy is full payment before the due date.", "start_time": 9, "end_time": 13},
]
STATE = {"red": False}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def stub_fixer(monkeypatch):
    STATE["red"] = False

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        return [
            {
                "cause": "payment_date",
                "title": "Payment date never asked",
                "kind": "business",
                "metric_id": failed[0]["metric_id"],
                "metric_name": failed[0]["metric_name"],
                "quote": TRANSCRIPT[2]["content"],
                "span": "00:09",
                "note": "Quoted policy instead of asking.",
            }
        ]

    async def propose(prompt, issues, llm, guidance=""):
        return [{"issue_id": issues[0].id, "before": "", "after": "Ask for the date they can pay."}], "One clause."

    async def test(db, calls, controls, issues, prompt, llm):
        rows = []
        for issue in issues:
            ids = [c.id for c in calls if c.id in {e["call_id"] for e in issue.evidence or []}]
            rows.append(
                {
                    "issue_id": issue.id,
                    "title": issue.title,
                    "passed": 0 if STATE["red"] else len(ids),
                    "total": len(ids),
                    "failing": ids if STATE["red"] else [],
                }
            )
        return {
            "call_ids": [c.id for c in calls],
            "control_ids": [c.id for c in controls],
            "rows": rows,
            "controls": {"passed": len(controls), "total": len(controls), "regressions": []},
        }

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", test)


def make_failure(client):
    """One agent, one failing metric and one failing call, inserted straight into the database."""
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": "Loop agent", "provider": "vapi", "description": "Collections agent."}).json()
    with session_scope() as db:
        metric = Metric(
            project_id=project_id,
            agent_id=agent["id"],
            name=METRIC,
            slug=f"loop_{secrets.token_hex(3)}",
            type="llm_judge",
            eval_type="binary",
            prompt="Did the agent agree a payment date?\n\n{{transcript}}",
            pass_condition={"op": "==", "value": True},
        )
        db.add(metric)
        db.flush()
        call = CallLog(
            project_id=project_id,
            agent_id=agent["id"],
            source="seed",
            external_id=f"loop-{secrets.token_hex(4)}",
            status="completed",
            success=False,
            transcript=TRANSCRIPT,
            duration_s=13,
        )
        db.add(call)
        db.flush()
        db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=metric.id, metric_name=METRIC, metric_type="llm_judge", eval_type="binary", status="ok", value=False, passed=False))
        return agent["id"], call.id


def test_diagnose_fix_test_deploy(client):
    agent_id, call_id = make_failure(client)
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert loop["counts"] == {"failing": 1, "issues": 0} and loop["versions"] == []
    summary = client.get("/api/v1/agents").json()[0]
    assert (summary["issue_count"], summary["open_issues"]) == (0, 0)

    diagnosed = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()
    assert diagnosed["counts"]["issues"] == 1
    issue = diagnosed["issues"][0]
    assert issue["cause"] == "payment_date" and issue["evidence"][0]["span"] == "00:09"

    fixed = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue["id"]]}).json()["version"]
    assert fixed["number"] == 2 and fixed["status"] == "draft" and fixed["issue_ids"] == [issue["id"]]
    assert "date they can pay" in fixed["prompt"]

    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 409
    tested = client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={}).json()["version"]
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})  # a draft is released only after UAT
    assert tested["green"] is True and tested["test"]["rows"][0]["passed"] == 1

    deployed = client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={})
    assert deployed.status_code == 200, deployed.text
    assert {v["number"]: v["status"] for v in deployed.json()["versions"]} == {1: "retired", 2: "live"}
    assert deployed.json()["pushed"] is False
    assert "date they can pay" in client.get(f"/api/v1/agents/{agent_id}").json()["description"]
    after = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert [i["status"] for i in after["issues"]] == ["fixed"]
    summary = client.get("/api/v1/agents").json()[0]
    assert (summary["issue_count"], summary["open_issues"]) == (1, 0)


def test_a_red_round_cannot_deploy(client):
    agent_id, call_id = make_failure(client)
    issue = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"][0]
    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue["id"]]})
    STATE["red"] = True
    tested = client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={}).json()["version"]
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    assert tested["green"] is False
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 409


def test_publish_pushes_the_prompt_before_going_live(client, monkeypatch):
    agent_id, call_id = make_failure(client)
    issue = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"][0]
    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue["id"]]})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    pushed = []

    async def push(db, agent, prompt):
        pushed.append(prompt)

    monkeypatch.setattr(releases, "push", push)
    published = client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={"push": True})
    assert published.status_code == 200, published.text
    assert published.json()["pushed"] is True and "date they can pay" in pushed[0]


def test_a_failed_push_changes_nothing(client):
    agent_id, call_id = make_failure(client)
    issue = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"][0]
    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue["id"]]})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={"push": True}).status_code == 422
    statuses = {v["number"]: v["status"] for v in client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"]}
    assert statuses == {1: "live", 2: "draft"}


def test_diagnosing_twice_does_not_duplicate_the_issue(client):
    agent_id, call_id = make_failure(client)
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]})
    again = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()
    assert len(again["issues"]) == 1 and len(again["issues"][0]["evidence"]) == 1


def test_a_blank_root_cause_title_is_refilled_by_the_next_finding_and_a_set_one_is_kept(client):
    agent_id, call_id = make_failure(client)
    issue_id = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"][0]["id"]

    def set_title(title):
        with session_scope() as db:
            db.get(Issue, issue_id).title = title

    def diagnose_again():
        issues = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"]
        assert [i["id"] for i in issues] == [issue_id]
        return issues[0]["title"]

    set_title("Named by a person")
    assert diagnose_again() == "Named by a person"
    set_title("")
    assert diagnose_again() == "Payment date never asked"
