# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A draft is ready for an issue only when its replay covered every conversation the issue cites.

When an issue gains conversations its newest draft's replay did not cover (a merge folded another issue into it, or
diagnosis added new evidence), the draft is no longer green: the issue goes back to replay, the draft cannot go to UAT or
be released, and replaying it again plays the new conversations too."""
import secrets

import pytest
from app import fixer
from app.db import session_scope
from app.main import app
from app.models import AgentVersion, CallLog, Issue, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in

QUOTE = "I cannot tell you the fee."
TRANSCRIPT = [{"role": "caller", "content": "What is the fee?", "start_time": 0}, {"role": "agent", "content": QUOTE, "start_time": 2}]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Merge ready {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def setup(client):
    """Ravi: issue A (3 conversations, draft v6 passed replay 3/3 and UAT) and issue B (1 conversation, draft v4), both
    named the same, so the grouping without a model merges B into A."""
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Ravi {secrets.token_hex(2)}", "provider": "vapi", "description": "Answer fee questions."}).json()
    with session_scope() as db:
        m = Metric(project_id=pid, agent_id=agent["id"], name="Exact fees", slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                   prompt="Exact fees?", pass_condition={"op": "==", "value": True})
        db.add(m)
        db.flush()
        calls = []
        for _ in range(4):
            c = CallLog(project_id=pid, agent_id=agent["id"], source="seed", external_id=f"r-{secrets.token_hex(4)}", status="completed", success=False,
                        transcript=TRANSCRIPT, duration_s=5)
            db.add(c)
            db.flush()
            db.add(Score(project_id=pid, call_log_id=c.id, metric_id=m.id, metric_name=m.name, metric_type="llm_judge", eval_type="binary", status="ok",
                         value=False, passed=False))
            calls.append(c.id)
        a = Issue(project_id=pid, agent_id=agent["id"], title="Fee not stated", kind="business", cause="fee_a", metric_id=m.id, metric_name=m.name,
                  evidence=[{"call_id": c, "quote": QUOTE, "span": "", "note": ""} for c in calls[:3]], status="open")
        b = Issue(project_id=pid, agent_id=agent["id"], title="Fee not stated", kind="business", cause="fee_b", metric_id=m.id, metric_name=m.name,
                  evidence=[{"call_id": calls[3], "quote": QUOTE, "span": "", "note": ""}], status="open")
        db.add_all([a, b])
        db.flush()
        n, base = 3, "Answer fee questions."  # the agent's prompt: the drafts are not stale
        v4 = AgentVersion(project_id=pid, agent_id=agent["id"], number=n + 1, prompt="Answer fee questions. Say the fee.", status="draft", source="fix",
                          issue_ids=[b.id], hunks=[{"issue_id": b.id, "before": "", "after": "Say the fee."}], base_prompt=base,
                          test={"call_ids": [calls[3]], "control_ids": []})
        v6 = AgentVersion(project_id=pid, agent_id=agent["id"], number=n + 2, prompt="Answer fee questions. Quote the exact fee.", status="draft", source="fix",
                          issue_ids=[a.id], hunks=[{"issue_id": a.id, "before": "", "after": "Quote the exact fee."}], base_prompt=base,
                          test={"call_ids": calls[:3], "control_ids": [], "rows": [{"issue_id": a.id, "title": a.title, "passed": 3, "total": 3, "failing": []}],
                                "controls": {"passed": 0, "total": 0, "regressions": []}, "uat": {"status": "passed", "rows": [{"issue_id": a.id, "passed": 3, "total": 3}]}})
        db.add_all([v4, v6])
        db.flush()
        return agent["id"], a.id, b.id, v6.number, calls, m.id


def _loop(client, agent_id):
    return client.get(f"/api/v1/agents/{agent_id}/loop").json()


def _issue(data, issue_id):
    return next(i for i in data["issues"] if i["id"] == issue_id)


def _version(data, number):
    return next(v for v in data["versions"] if v["number"] == number)


def test_a_merge_takes_the_draft_off_ready_until_it_is_replayed_on_the_new_conversation(client):
    agent_id, a, b, v6, calls, _ = setup(client)
    data = _loop(client, agent_id)
    assert _issue(data, a)["stage"] == "release" and _version(data, v6)["releasable"]

    out = client.post(f"/api/v1/agents/{agent_id}/loop/consolidate").json()
    assert out["merged"] == 1
    data = _loop(client, agent_id)
    issue = _issue(data, a)
    assert len({e["call_id"] for e in issue["evidence"]}) == 4 and b not in {i["id"] for i in data["issues"]}
    assert issue["stage"] == "fix"
    # merges are same-metric only, so only the conversation the merge brought in waits for a replay
    assert issue["note"] == f"Draft v{v6} not replayed on 1 new conversation; replay it"
    assert issue["unreplayed"] == [calls[3]]
    version = _version(data, v6)
    assert not version["green"] and not version["releasable"] and version["unreplayed"] == 1

    # the /loop page says the same
    rows = client.get("/api/v1/loop/issues", params={"agent_id": agent_id}).json()["items"]
    row = next(r for r in rows if r["id"] == a)
    assert row["state"] == "fix" and "not replayed on 1 new conversation" in row["note"]
    steps = {s["key"]: s for s in row["progress"]}
    assert steps["replay"]["status"] == "in_progress" and steps["released"]["status"] == "blocked"
    item = client.get(f"/api/v1/loop/items/{calls[3]}").json()
    assert {s["key"]: s for s in item["progress"]}["replay"]["status"] == "in_progress"
    assert next(f for f in item["fixes"] if f["issue_id"] == a)["replay"] == "not_run"

    # neither UAT nor a release takes a draft that was not replayed on every conversation
    refused = client.post(f"/api/v1/agents/{agent_id}/versions/{v6}/deploy", json={})
    assert refused.status_code == 409 and "not replayed on 1 conversation" in refused.json()["detail"]
    assert client.post(f"/api/v1/agents/{agent_id}/versions/{v6}/uat").status_code == 409


def test_replaying_again_plays_the_new_conversation_and_makes_the_draft_green(client, monkeypatch):
    agent_id, a, _, v6, calls, metric_id = setup(client)
    client.post(f"/api/v1/agents/{agent_id}/loop/consolidate")
    played = []

    async def replay(llm, prompt, call, first_message=""):
        played.append(call.id)
        return [{"role": "caller", "content": "What is the fee?", "start_time": 0}, {"role": "agent", "content": "It is 5 rupees.", "start_time": 3}]

    async def score(call, transcript, prompt, metrics, llm, guidance="", knowledge=()):
        return {m.id: True for m in metrics}

    monkeypatch.setattr(fixer, "_replay", replay)
    monkeypatch.setattr(fixer, "_score", score)
    r = client.post(f"/api/v1/agents/{agent_id}/versions/{v6}/test")
    assert r.status_code == 200
    assert calls[3] in played
    data = _loop(client, agent_id)
    version = _version(data, v6)
    assert calls[3] in version["test"]["call_ids"]
    row = next(x for x in version["test"]["rows"] if x["issue_id"] == a)
    assert row["passed"] == row["total"] == 4 and sorted(row["covers"]) == sorted(calls)
    assert version["green"] and version["unreplayed"] == 0
    issue = _issue(data, a)
    assert issue["stage"] == "uat" and not issue.get("unreplayed")


def test_new_evidence_from_diagnosis_takes_the_draft_off_ready(client):
    agent_id, a, b, v6, calls, _ = setup(client)
    with session_scope() as db:
        db.delete(db.get(Issue, b))
        issue = db.get(Issue, a)
        issue.evidence = [*issue.evidence, {"call_id": calls[3], "quote": QUOTE, "span": "", "note": ""}]
    data = _loop(client, agent_id)
    assert _issue(data, a)["stage"] == "fix" and not _version(data, v6)["releasable"]


def test_a_conversation_that_no_longer_exists_does_not_hold_the_draft_back(client):
    agent_id, a, b, v6, calls, _ = setup(client)
    with session_scope() as db:
        db.delete(db.get(Issue, b))
        issue = db.get(Issue, a)
        issue.evidence = [*issue.evidence, {"call_id": 10**9, "quote": QUOTE, "span": "", "note": ""}]
    data = _loop(client, agent_id)
    assert _issue(data, a)["stage"] == "release" and _version(data, v6)["releasable"]
