# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The loop closes in production: a released fix is watched on live conversations, then closed or reopened.

The fixer (an LLM) is stubbed, as in test_loop.py; these tests cover where things sit in the five stages.
"""
import secrets

import pytest
from app import fixer, loop_stages
from app.db import session_scope
from app.main import app
from app.models import CallLog, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in

METRIC = "Payment Date Captured"
TRANSCRIPT = [
    {"role": "agent", "content": "Hello, this is Acme Collections.", "start_time": 0, "end_time": 4},
    {"role": "caller", "content": "I can't pay that today.", "start_time": 5, "end_time": 7},
    {"role": "agent", "content": "Policy is full payment before the due date.", "start_time": 9, "end_time": 13},
]
STATE: dict = {"cause": "payment_date", "seen": []}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def stub_fixer(monkeypatch):
    STATE.update(cause="payment_date", seen=[])

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        STATE["seen"].append(failed)
        return [
            {
                "cause": STATE["cause"],
                "title": STATE["cause"].replace("_", " "),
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
            rows.append({"issue_id": issue.id, "title": issue.title, "passed": len(ids), "total": len(ids), "failing": []})
        return {"call_ids": [c.id for c in calls], "control_ids": [c.id for c in controls], "rows": rows, "controls": {"passed": len(controls), "total": len(controls), "regressions": []}}

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", test)


def new_agent(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Stage agent {secrets.token_hex(3)}", "provider": "vapi", "description": "Collections agent."}).json()
    with session_scope() as db:
        metric = Metric(
            project_id=project_id, agent_id=agent["id"], name=METRIC, slug=f"stage_{secrets.token_hex(3)}", type="llm_judge", eval_type="binary",
            prompt="Did the agent agree a payment date?\n\n{{transcript}}", pass_condition={"op": "==", "value": True},
        )
        db.add(metric)
        db.flush()
        return project_id, agent["id"], metric.id


def add_call(project_id, agent_id, metric_id, passed, explanation=""):
    """A scored conversation, as it would arrive from production."""
    with session_scope() as db:
        call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"stage-{secrets.token_hex(4)}", status="completed", success=passed, transcript=TRANSCRIPT, duration_s=13)
        db.add(call)
        db.flush()
        db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=metric_id, metric_name=METRIC, metric_type="llm_judge", eval_type="binary", status="ok", value=passed, passed=passed, explanation=explanation))
        return call.id


def arrive_failing(project_id, agent_id, metric_id):
    """A failing conversation arriving after a release: scored, then diagnosed against the released issue, as ingest does
    (calls._score_and_alert -> loop_stages.recheck). The stubbed diagnosis finds STATE["cause"]."""
    import asyncio

    from app import loop_stages

    call_id = add_call(project_id, agent_id, metric_id, False)
    asyncio.run(loop_stages.recheck(agent_id, call_ids=[call_id]))
    return call_id


def stages(loop):
    return {s["key"]: s["count"] for s in loop["stages"]}


def release(client, agent_id, call_id, number=2):
    """Diagnose, draft, replay and release; returns the issue."""
    issue = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"][-1]
    assert client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue["id"]]}).status_code == 200
    assert client.post(f"/api/v1/agents/{agent_id}/versions/{number}/test", json={}).json()["version"]["green"] is True
    client.post(f"/api/v1/agents/{agent_id}/versions/{number}/uat", json={})  # a draft is released only after UAT
    assert client.post(f"/api/v1/agents/{agent_id}/versions/{number}/deploy", json={}).status_code == 200
    return issue


def test_an_issue_walks_the_five_stages_and_closes_on_live_conversations(client):
    project_id, agent_id, metric_id = new_agent(client)
    call_id = add_call(project_id, agent_id, metric_id, False)
    url = f"/api/v1/agents/{agent_id}/loop"

    assert stages(client.get(url).json()) == {"detect": 1, "diagnose": 0, "fix": 0, "uat": 0, "release": 0, "verify": 0, "escalated": 0}

    loop = client.post(f"{url}/diagnose", json={"call_ids": [call_id]}).json()
    issue = loop["issues"][0]
    assert stages(loop) == {"detect": 0, "diagnose": 1, "fix": 0, "uat": 0, "release": 0, "verify": 0, "escalated": 0} and issue["stage"] == "diagnose"

    client.post(f"{url}/fix", json={"issue_ids": [issue["id"]]})
    loop = client.get(url).json()
    assert stages(loop)["fix"] == 1 and "not replayed" in loop["issues"][0]["note"]

    client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    assert stages(client.get(url).json())["release"] == 1

    client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={})
    loop = client.get(url).json()
    assert stages(loop)["verify"] == 1 and loop["closed"] == 0 and loop["counts"]["issues"] == 0
    assert loop["issues"][0]["status"] == "fixed" and loop["issues"][0]["live"]["passed"] == 0
    assert next(v for v in loop["versions"] if v["number"] == 2)["released_at"]

    # two passing live conversations are not enough; the third closes the loop
    add_call(project_id, agent_id, metric_id, True)
    add_call(project_id, agent_id, metric_id, True)
    loop = client.get(url).json()
    assert loop["issues"][0]["status"] == "fixed" and loop["issues"][0]["live"]["passed"] == 2
    add_call(project_id, agent_id, metric_id, True)
    assert client.get(url).json()["issues"][0]["status"] == "fixed"  # opening the page moves nothing on
    loop_stages.sweep()
    loop = client.get(url).json()
    assert loop["issues"][0]["status"] == "verified" and loop["issues"][0]["stage"] == "closed"
    assert loop["closed"] == 1 and stages(loop)["verify"] == 0


def test_a_failing_live_conversation_reopens_a_released_issue(client):
    project_id, agent_id, metric_id = new_agent(client)
    issue = release(client, agent_id, add_call(project_id, agent_id, metric_id, False))
    add_call(project_id, agent_id, metric_id, True)
    again = arrive_failing(project_id, agent_id, metric_id)

    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    reopened = next(i for i in loop["issues"] if i["id"] == issue["id"])
    assert reopened["status"] == "open" and reopened["reopened"] == 1 and reopened["stage"] == "diagnose"
    assert again in [e["call_id"] for e in reopened["evidence"]]
    assert loop["reopened"] == 1 and loop["counts"]["issues"] == 1 and stages(loop)["detect"] == 0


def test_a_closed_issue_is_replayed_with_every_later_fix(client):
    project_id, agent_id, metric_id = new_agent(client)
    first_call = add_call(project_id, agent_id, metric_id, False)
    first = release(client, agent_id, first_call)
    for _ in range(3):
        add_call(project_id, agent_id, metric_id, True)
    loop_stages.sweep()  # what scoring does; opening the page moves nothing on
    assert client.get(f"/api/v1/agents/{agent_id}/loop").json()["issues"][0]["status"] == "verified"

    # a different problem shows up later
    STATE["cause"] = "no_company_name"
    with session_scope() as db:
        other = Metric(project_id=project_id, agent_id=agent_id, name="Company Named", slug=f"stage_{secrets.token_hex(3)}", type="llm_judge", eval_type="binary", prompt="Did it say the company name?", pass_condition={"op": "==", "value": True})
        db.add(other)
        db.flush()
        other_id = other.id
    second_call = add_call(project_id, agent_id, other_id, False)
    loop = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [second_call]}).json()
    second = next(i for i in loop["issues"] if i["cause"] == "no_company_name")

    draft = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [second["id"]]}).json()["version"]
    assert draft["issue_ids"] == [second["id"]] and draft["test"]["locked_ids"] == [first["id"]]
    assert first_call in draft["test"]["call_ids"] and second_call in draft["test"]["call_ids"]

    tested = client.post(f"/api/v1/agents/{agent_id}/versions/{draft['number']}/test", json={}).json()["version"]
    client.post(f"/api/v1/agents/{agent_id}/versions/{draft['number']}/uat", json={})
    rows = {r["issue_id"]: r for r in tested["test"]["rows"]}
    assert rows[first["id"]].get("locked") is True and not rows[second["id"]].get("locked")
    assert tested["test"]["locked_ids"] == [first["id"]]

    # releasing the second fix leaves the closed issue closed
    client.post(f"/api/v1/agents/{agent_id}/versions/{draft['number']}/deploy", json={})
    after = {i["id"]: i["status"] for i in client.get(f"/api/v1/agents/{agent_id}/loop").json()["issues"]}
    assert after == {first["id"]: "verified", second["id"]: "fixed"}


def test_root_cause_reads_the_judge_prompt_and_its_reasoning(client):
    project_id, agent_id, metric_id = new_agent(client)
    call_id = add_call(project_id, agent_id, metric_id, False, explanation="The agent quoted policy and never asked for a date.")
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]})
    failed = STATE["seen"][0][0]
    assert "payment date" in failed["judge_prompt"] and "never asked for a date" in failed["explanation"]
    text = fixer._failed_metric(failed)
    assert "What the judge checks:" in text and "Why it failed:" in text


def statuses(client, call_id):
    return {m["key"]: m["status"] for m in client.get(f"/api/v1/loop/items/{call_id}").json()["progress"]}


def test_the_ledger_follows_one_conversation_through_five_milestones(client):
    project_id, agent_id, metric_id = new_agent(client)
    call_id = add_call(project_id, agent_id, metric_id, False, explanation="Never asked for a date.")
    assert statuses(client, call_id) == {"flagged": "complete", "rca": "pending", "replay": "blocked", "released": "blocked", "confirmed": "blocked"}

    issue = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"][0]
    assert statuses(client, call_id) == {"flagged": "complete", "rca": "complete", "replay": "pending", "released": "blocked", "confirmed": "blocked"}

    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue["id"]]})
    assert statuses(client, call_id)["replay"] == "in_progress"
    client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    assert statuses(client, call_id) == {"flagged": "complete", "rca": "complete", "replay": "passed", "released": "pending", "confirmed": "blocked"}

    client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={})
    assert statuses(client, call_id) == {"flagged": "complete", "rca": "complete", "replay": "passed", "released": "complete", "confirmed": "in_progress"}

    for _ in range(3):
        add_call(project_id, agent_id, metric_id, True)
    loop_stages.sweep()  # what scoring or the periodic sweep does; reads no longer move issues on
    detail = client.get(f"/api/v1/loop/items/{call_id}").json()
    assert {m["key"]: m["status"] for m in detail["progress"]}["confirmed"] == "passed" and detail["position"] == "closed"
    assert detail["failed_scores"][0]["explanation"] == "Never asked for a date."
    assert detail["issue_rows"][0]["quote"] and detail["fixes"][0]["version"] == 2 and detail["fixes"][0]["replay"] == "passed"
    assert detail["live"][0]["passed"] == 3
    kinds = [e["type"] for e in detail["events"]]
    assert kinds == sorted(kinds, key=["received", "flagged", "rca", "fix", "replay_pass", "uat_pass", "released", "live_pass", "confirmed"].index)
    assert kinds[0] == "received" and kinds[-1] == "confirmed" and kinds.count("live_pass") == 3


def test_a_live_failure_shows_on_the_ledger_and_sends_it_back(client):
    project_id, agent_id, metric_id = new_agent(client)
    call_id = add_call(project_id, agent_id, metric_id, False)
    release(client, agent_id, call_id)
    again = arrive_failing(project_id, agent_id, metric_id)
    assert statuses(client, call_id) == {"flagged": "complete", "rca": "complete", "replay": "pending", "released": "blocked", "confirmed": "failed"}
    # the new failing conversation is an observation of its own, already tied to the reopened issue
    assert statuses(client, again)["rca"] == "complete"
    summary = client.get("/api/v1/loop/summary", params={"agent_id": agent_id}).json()
    assert summary["total"] == 2 and summary["back"] == 2 and summary["closed"] == 0


def test_summary_counts_and_filters(client):
    project_id, agent_id, metric_id = new_agent(client)
    first = add_call(project_id, agent_id, metric_id, False)
    second = add_call(project_id, agent_id, metric_id, False)
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [first]})

    summary = client.get("/api/v1/loop/summary", params={"agent_id": agent_id}).json()
    assert {m["key"]: m["count"] for m in summary["milestones"]} == {"flagged": 2, "rca": 1, "replay": 0, "released": 0, "confirmed": 0}
    assert summary["total"] == 2 and summary["verify_min"] == 3 and summary["agents"][0]["id"] == agent_id

    waiting = client.get("/api/v1/loop/items", params={"agent_id": agent_id, "milestone": "rca"}).json()
    assert [it["id"] for it in waiting["items"]] == [second]
    assert [it["id"] for it in client.get("/api/v1/loop/items", params={"agent_id": agent_id, "milestone": "replay"}).json()["items"]] == [first]
    assert client.get("/api/v1/loop/items", params={"agent_id": agent_id, "q": "payment date"}).json()["total"] == 2
    assert client.get("/api/v1/loop/items", params={"agent_id": agent_id, "q": "no such thing"}).json()["total"] == 0

    # a passing conversation is not an observation
    passing = add_call(project_id, agent_id, metric_id, True)
    assert client.get(f"/api/v1/loop/items/{passing}").status_code == 404


def test_an_expert_note_becomes_a_check_and_goes_round_the_same_loop(client):
    """An expert fails a conversation every eval passed. The reason becomes an eval, so the fix is replayed, tested and confirmed on it."""
    project_id, agent_id, metric_id = new_agent(client)
    call_id = add_call(project_id, agent_id, metric_id, True)
    reason = "The agent never offered a payment plan. It must offer one before quoting policy."
    assert client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": reason}).json()["success"] is False

    loop = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).json()
    issue = loop["issues"][0]
    assert issue["metric_name"] == "Expert check: The agent never offered a payment plan" and issue["metric_id"] not in (None, metric_id)
    seen = STATE["seen"][-1]
    assert [f["metric_id"] for f in seen] == [issue["metric_id"]] and reason in seen[0]["judge_prompt"] and seen[0]["explanation"] == reason
    check = next(m for m in client.get("/api/v1/metrics").json() if m["id"] == issue["metric_id"])
    assert check["agent_id"] == agent_id and check["category"] == "Expert" and "{{transcript}}" in check["prompt"]

    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue["id"]]})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 200
    for _ in range(3):  # live conversations are judged on the expert's check like on any other eval
        add_call(project_id, agent_id, issue["metric_id"], True)
    loop_stages.sweep()
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert loop["issues"][0]["status"] == "verified" and loop["closed"] == 1


def test_analyzing_again_leaves_settled_conversations_alone(client):
    project_id, agent_id, metric_id = new_agent(client)
    call_id = add_call(project_id, agent_id, metric_id, False)
    release(client, agent_id, call_id)
    for _ in range(3):
        add_call(project_id, agent_id, metric_id, True)
    loop_stages.sweep()
    assert client.get(f"/api/v1/agents/{agent_id}/loop").json()["closed"] == 1

    STATE["seen"].clear()
    STATE["cause"] = "a_different_reading"  # were the old conversation diagnosed again, this would open a second issue
    again = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    assert again.status_code == 200 and STATE["seen"] == []
    assert [(i["status"], i["reopened"] or 0) for i in again.json()["issues"]] == [("verified", 0)]

    new_call = add_call(project_id, agent_id, metric_id, False)  # a new failure is still picked up
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    assert len(STATE["seen"]) == 1 and new_call
