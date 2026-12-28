"""Handing an issue to a person: the honest end state for what a prompt change cannot fix.

The model, voice and ElevenLabs are stubbed; nothing here leaves the process.
"""
import secrets
from datetime import timedelta
from types import SimpleNamespace

import pytest
from app import fixer, stack
from app.db import session_scope
from app.main import app
from app.models import Agent, AgentVersion, CallLog, Issue, Metric, Score, utcnow
from fastapi.testclient import TestClient
from conftest import sign_in

TRANSCRIPT = [
    {"role": "agent", "content": "Hello, this is Acme.", "start_time": 0, "end_time": 2},
    {"role": "caller", "content": "Where is my claim?", "start_time": 3, "end_time": 5},
    {"role": "agent", "content": "Your claim is on hold.", "start_time": 6, "end_time": 8},
]
BASE = "Greet the caller. Answer claim questions."
HUNK_A = {"before": "Greet the caller.", "after": "Greet the caller by name.", "why": "A"}
HUNK_B = {"before": "", "after": "Say why a claim is on hold.", "why": "B"}
SEEN: dict = {"diagnosed": []}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        # a project of its own, so the agents made here do not show up in other modules' lists
        sign_in(c, f"Escalate {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    SEEN["diagnosed"] = []

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        SEEN["diagnosed"].append(call.id)
        return [{"cause": "hold_without_reason", "title": "Put on hold without a reason", "kind": "business", "metric_id": failed[0]["metric_id"],
                 "metric_name": failed[0]["metric_name"], "quote": "Your claim is on hold.", "span": "00:06", "note": "No reason given."}]

    async def propose(prompt, issues, llm, guidance="", findings=""):
        return [{"issue_id": i.id, "before": "", "after": f"New rule for {i.title}."} for i in issues], "Drafted."

    async def replay(db, calls, controls, issues, prompt, llm):
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in issues]
        return {"call_ids": [c.id for c in calls], "control_ids": [], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []}}

    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: SimpleNamespace(value="test-key"))
    monkeypatch.setattr(fixer, "diagnose", diagnose)
    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", replay)


def new_agent(client, names=("Check A", "Check B")):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Esc {secrets.token_hex(3)}", "provider": "vapi", "description": BASE}).json()
    ids = []
    with session_scope() as db:
        for name in names:
            m = Metric(project_id=project_id, agent_id=agent["id"], name=name, slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                       prompt=f"{name}?\n\n{{{{transcript}}}}", pass_condition={"op": "==", "value": True})
            db.add(m)
            db.flush()
            ids.append(m.id)
        db.add(AgentVersion(project_id=project_id, agent_id=agent["id"], number=1, prompt=BASE, status="live", source="manual", released_at=utcnow() - timedelta(days=1)))
    return project_id, agent["id"], ids


def add_call(project_id, agent_id, metric_id, name, passed, *, started=None, environment=None, explanation=""):
    with session_scope() as db:
        call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"esc-{secrets.token_hex(4)}", status="completed", success=passed,
                       transcript=TRANSCRIPT, duration_s=8, call_started_at=started, environment=environment)
        db.add(call)
        db.flush()
        db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=metric_id, metric_name=name, metric_type="llm_judge", eval_type="binary", status="ok",
                     value=passed, passed=passed, explanation=explanation))
        return call.id


def add_issue(project_id, agent_id, metric_id, name, *, cause=None, status="open", calls=None):
    calls = calls or [add_call(project_id, agent_id, metric_id, name, False)]
    with session_scope() as db:
        issue = Issue(project_id=project_id, agent_id=agent_id, title=f"Issue on {name}", kind="business", cause=cause or f"c_{secrets.token_hex(3)}",
                      metric_id=metric_id, metric_name=name, evidence=[{"call_id": c, "quote": "q", "span": "", "note": ""} for c in calls], status=status)
        db.add(issue)
        db.flush()
        return issue.id


def add_draft(project_id, agent_id, number, issue_ids, hunks, *, rows=None, uat=None):
    test = {"call_ids": [], "control_ids": [], "locked_ids": []}
    if rows is not None:
        test.update(rows=rows, controls={"passed": 0, "total": 0, "regressions": []})
    if uat is not None:
        test["uat"] = uat
    with session_scope() as db:
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=number, prompt=fixer.apply_hunks(BASE, hunks), status="draft", source="fix",
                            issue_ids=issue_ids, hunks=hunks, rationale="Two clauses.", test=test))


def row(issue_id, passed, total, failing=()):
    return {"issue_id": issue_id, "title": "t", "passed": passed, "total": total, "failing": list(failing)}


def failed_uat_draft(client):
    """Two issues in draft v2; replay passed both, UAT passed A and failed B on a UAT call the judge explained."""
    project_id, agent_id, (ma, mb) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    b = add_issue(project_id, agent_id, mb, "Check B")
    uat_call = add_call(project_id, agent_id, mb, "Check B", False, environment="uat",
                        explanation="The agent put the caller on hold without a reason. It never said what was missing. Then it ended the call.")
    add_draft(project_id, agent_id, 2, [a, b], [{**HUNK_A, "issue_id": a}, {**HUNK_B, "issue_id": b}],
              rows=[row(a, 1, 1), row(b, 1, 1)],
              uat={"status": "failed", "mode": "voice", "rows": [row(a, 1, 1), row(b, 0, 1, [uat_call])], "regressions": [], "call_ids": [uat_call]})
    return project_id, agent_id, a, b


def version(loop, number):
    return next(v for v in loop["versions"] if v["number"] == number)


def test_escalate_from_failed_uat_draft_makes_the_next_draft_without_it(client):
    project_id, agent_id, a, b = failed_uat_draft(client)
    r = client.post(f"/api/v1/agents/{agent_id}/issues/{b}/escalate", json={})
    assert r.status_code == 200, r.text
    loop = r.json()
    v3 = version(loop, 3)
    assert v3["status"] == "draft" and v3["source"] == "fix" and v3["issue_ids"] == [a]
    assert [h["issue_id"] for h in v3["hunks"]] == [a]
    assert v3["prompt"] == "Greet the caller by name. Answer claim questions."
    assert "Say why a claim is on hold." not in v3["prompt"]
    assert not v3["test"].get("rows") and not v3["test"].get("uat") and v3["releasable"] is False
    assert version(loop, 2)["status"] == "draft"  # left as a revision leaves the draft it replaces

    # the reason defaults to the judge on the failed UAT call, two sentences
    (esc,) = loop["escalated"]
    assert esc["id"] == b and esc["version"] == 2 and esc["attempts"] == 1 and esc["at"]
    assert esc["reason"] == "The agent put the caller on hold without a reason. It never said what was missing."
    issue_b = next(i for i in loop["issues"] if i["id"] == b)
    assert issue_b["status"] == "escalated" and issue_b["stage"] == "escalated"
    assert next(s["count"] for s in loop["stages"] if s["key"] == "escalated") == 1
    assert loop["counts"]["issues"] == 1

    # the new draft has to be replayed and pass UAT before it can go out
    deploy = f"/api/v1/agents/{agent_id}/versions/3/deploy"
    assert client.post(deploy, json={}).status_code == 409
    assert client.post(f"/api/v1/agents/{agent_id}/versions/3/test", json={}).status_code == 200
    assert client.post(deploy, json={}).status_code == 409
    assert client.post(f"/api/v1/agents/{agent_id}/versions/3/uat", json={}).status_code == 200
    assert client.post(deploy, json={}).status_code == 200
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert {i["id"]: i["status"] for i in loop["issues"]} == {a: "fixed", b: "escalated"}


def test_escalate_the_only_issue_in_a_draft_makes_no_new_draft(client):
    project_id, agent_id, (ma, mb) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    add_draft(project_id, agent_id, 2, [a], [{**HUNK_B, "issue_id": a}], rows=[row(a, 0, 1, [1])])
    loop = client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={"reason": "Needs a refund tool."}).json()
    assert [v["number"] for v in loop["versions"]] == [1, 2] and version(loop, 2)["status"] == "draft"
    assert loop["escalated"][0]["reason"] == "Needs a refund tool." and loop["escalated"][0]["version"] == 2

    # a later fix that starts from that draft does not carry the issue or its change
    b = add_issue(project_id, agent_id, mb, "Check B")
    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [b], "base_version": 2})
    assert r.status_code == 200, r.text
    v = r.json()["version"]
    assert v["issue_ids"] == [b] and "Say why a claim is on hold." not in v["prompt"] and v["prompt"].startswith(BASE)
    # and the issue with a person cannot be drafted for until it is tried again
    assert client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [a]}).status_code == 409


def test_escalate_with_no_draft_and_the_reason_defaults(client):
    project_id, agent_id, (ma, mb) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    b = add_issue(project_id, agent_id, mb, "Check B")
    loop = client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate").json()  # no body at all
    assert [v["number"] for v in loop["versions"]] == [1]
    (esc,) = loop["escalated"]
    assert esc == {**esc, "id": a, "reason": "Set aside for a person to look at.", "version": None, "attempts": 0}
    # with a failed replay and no UAT, the reason says so
    add_draft(project_id, agent_id, 2, [b], [{**HUNK_B, "issue_id": b}], rows=[row(b, 0, 2, [1, 2])])
    loop = client.post(f"/api/v1/agents/{agent_id}/issues/{b}/escalate", json={"reason": "  "}).json()
    esc = next(e for e in loop["escalated"] if e["id"] == b)
    assert esc["reason"] == "Still failed Check B on replay of v2: 0 of 2 conversations passed." and esc["attempts"] == 1
    # only an open issue can be handed over
    assert client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={}).status_code == 409


def test_reopen_puts_it_back_as_open(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    assert client.post(f"/api/v1/agents/{agent_id}/issues/{a}/reopen").status_code == 409
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={"reason": "Platform setting."})
    loop = client.post(f"/api/v1/agents/{agent_id}/issues/{a}/reopen").json()
    issue = next(i for i in loop["issues"] if i["id"] == a)
    assert issue["status"] == "open" and issue["stage"] == "diagnose" and issue["escalated_reason"] is None and issue["escalated_at"] is None
    assert loop["escalated"] == [] and loop["counts"]["issues"] == 1


def test_attempts_count_failed_replays_and_failed_or_unjudged_uat(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    add_draft(project_id, agent_id, 2, [a], [], rows=[row(a, 0, 1, [1])])                                                   # replay failed
    add_draft(project_id, agent_id, 3, [a], [], rows=[row(a, 1, 1)], uat={"status": "failed", "rows": [row(a, 0, 0)]})      # UAT unjudged
    add_draft(project_id, agent_id, 4, [a], [], rows=[row(a, 1, 1)], uat={"status": "failed", "rows": [row(a, 0, 1, [9])]})  # UAT failed
    add_draft(project_id, agent_id, 5, [a], [], rows=[row(a, 1, 1)], uat={"status": "running", "rows": [row(a, 0, 0)]})     # not finished
    add_draft(project_id, agent_id, 6, [a], [], rows=[row(a, 1, 1)])                                                         # replay passed, no UAT
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert next(i for i in loop["issues"] if i["id"] == a)["attempts"] == 3


def test_diagnose_leaves_an_escalated_issue_with_a_person_and_attaches_new_evidence(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    first = add_call(project_id, agent_id, ma, "Check A", False)
    a = add_issue(project_id, agent_id, ma, "Check A", cause="hold_without_reason", calls=[first])
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={"reason": "Needs a tool."})
    later = add_call(project_id, agent_id, ma, "Check A", False, started=utcnow() + timedelta(seconds=5))
    loop = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).json()
    assert first not in SEEN["diagnosed"] and later in SEEN["diagnosed"]
    assert [i["id"] for i in loop["issues"]] == [a]
    issue = loop["issues"][0]
    assert issue["status"] == "escalated" and issue["escalated_reason"] == "Needs a tool." and (issue["reopened"] or 0) == 0
    assert {e["call_id"] for e in issue["evidence"]} == {first, later}


def test_advance_never_closes_an_escalated_issue(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A", status="escalated")
    with session_scope() as db:
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt="p", status="retired", source="fix", issue_ids=[a], hunks=[],
                            released_at=utcnow() - timedelta(hours=1), test={}))
    for _ in range(4):
        add_call(project_id, agent_id, ma, "Check A", True, started=utcnow())
    add_call(project_id, agent_id, ma, "Check A", False, started=utcnow())
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    issue = loop["issues"][0]
    assert issue["status"] == "escalated" and issue["stage"] == "escalated" and loop["closed"] == 0
    client.get(f"/api/v1/loop/summary?agent_id={agent_id}")
    with session_scope() as db:
        assert db.get(Issue, a).status == "escalated"


def test_ledger_position_milestones_and_summary(client):
    project_id, agent_id, a, b = failed_uat_draft(client)
    client.post(f"/api/v1/agents/{agent_id}/issues/{b}/escalate", json={"reason": "Needs a refund tool."})
    _, agent2, (mc,) = new_agent(client, ("Check C",))
    c = add_issue(project_id, agent2, mc, "Check C")
    client.post(f"/api/v1/agents/{agent2}/issues/{c}/escalate", json={"reason": "Platform setting."})

    with session_scope() as db:
        call_b = db.get(Issue, b).evidence[0]["call_id"]
        call_a = db.get(Issue, a).evidence[0]["call_id"]
        call_c = db.get(Issue, c).evidence[0]["call_id"]
    items = {it["id"]: it for it in client.get(f"/api/v1/loop/items?agent_id={agent_id}").json()["items"]}
    steps = {s["key"]: (s["status"], s["detail"]) for s in items[call_b]["progress"]}
    assert items[call_b]["position"] == "escalated" and items[call_a]["position"] != "escalated"
    assert steps["flagged"][0] == "complete" and steps["rca"][0] == "complete"
    assert steps["replay"] == ("failed", "Needs a person: Needs a refund tool.")
    assert steps["released"][0] == "blocked" and steps["confirmed"][0] == "blocked"
    c_steps = {s["key"]: (s["status"], s["detail"]) for s in client.get(f"/api/v1/loop/items/{call_c}").json()["progress"]}
    assert c_steps["replay"] == ("failed", "Set aside before a fix: Platform setting.")

    summary = client.get(f"/api/v1/loop/summary?agent_id={agent_id}").json()
    assert summary["escalated"] == 1 and summary["closed"] == 0 and summary["total"] == 2  # the UAT call is not a production observation
    filtered = client.get(f"/api/v1/loop/items?agent_id={agent_id}&milestone=escalated").json()["items"]
    assert [it["id"] for it in filtered] == [call_b]
    assert client.get(f"/api/v1/loop/items?agent_id={agent_id}&milestone=escalated&status=failed").json()["total"] == 1
    detail = client.get(f"/api/v1/loop/items/{call_b}").json()
    assert any(e["type"] == "escalated" and e["text"] == "Handed to a person: Needs a refund tool." for e in detail["events"])


def test_escalated_beats_closed_on_a_conversation_with_two_issues(client):
    project_id, agent_id, (ma, mb) = new_agent(client)
    shared = add_call(project_id, agent_id, ma, "Check A", False)
    with session_scope() as db:
        db.add(Score(project_id=project_id, call_log_id=shared, metric_id=mb, metric_name="Check B", metric_type="llm_judge", eval_type="binary", status="ok", value=False, passed=False))
    add_issue(project_id, agent_id, ma, "Check A", status="verified", calls=[shared])
    add_issue(project_id, agent_id, mb, "Check B", status="escalated", calls=[shared])
    summary = client.get(f"/api/v1/loop/summary?agent_id={agent_id}").json()
    assert summary["total"] == 1 and summary["escalated"] == 1 and summary["closed"] == 0


def test_another_projects_user_gets_404(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    other = sign_in(None, f"Other {secrets.token_hex(3)}")  # a member of another project only
    assert client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={}, headers=other).status_code == 404
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={})
    assert client.post(f"/api/v1/agents/{agent_id}/issues/{a}/reopen", headers=other).status_code == 404
    # an issue of another agent in the same project is not found through this one
    _, agent2, _ = new_agent(client)
    assert client.post(f"/api/v1/agents/{agent2}/issues/{a}/reopen").status_code == 404
    with session_scope() as db:
        assert db.get(Issue, a).status == "escalated" and db.get(Agent, agent_id) is not None
