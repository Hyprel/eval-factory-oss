# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Fixes to the loop's backend that the review tests do not cover on their own.

LLM, voice and ElevenLabs are stubbed as in test_review_findings.py.
"""
import asyncio
import secrets
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
from background import worker  # noqa: F401
from app.services import recording as recording_service
from app.services import scoring
from app import fixer, stack, voicesim
from app.db import SessionLocal, session_scope
from app.integrations.elevenlabs import ElevenLabsClient
from app.main import app
from app.models import (
    Agent,
    AgentVersion,
    CallLog,
    Issue,
    KnowledgeDocument,
    Memory,
    Metric,
    Score,
    utcnow,
)
from app.providers.llm import LLMConfig
from fastapi.testclient import TestClient
from sqlalchemy.orm import object_session
from conftest import sign_in

TRANSCRIPT = [
    {"role": "agent", "content": "Hello, this is Acme.", "start_time": 0, "end_time": 2},
    {"role": "caller", "content": "Where is my claim?", "start_time": 3, "end_time": 5},
    {"role": "agent", "content": "Your claim is on hold.", "start_time": 6, "end_time": 8},
]
REAL_TEST = fixer.test  # the stubs below replace it for the HTTP tests; the replay test calls the real one
STATE: dict = {"fail_markers": set(), "fail_next": 0, "placed": 0, "session_seen": []}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    STATE.update(fail_markers=set(), fail_next=0, placed=0, session_seen=[])

    async def place_call(api_key, agent_id, next_line, *, variables=None, max_turns=8, max_seconds=240.0, voice="", log=lambda _m: None):
        STATE["placed"] += 1
        if (variables or {}).get("marker") in STATE["fail_markers"]:
            raise voicesim.VoiceSimError("ElevenLabs text-to-speech returned 429: too many requests")
        if STATE["fail_next"]:
            STATE["fail_next"] -= 1
            raise voicesim.VoiceSimError("The line dropped")
        return {"conversation_id": f"conv_{secrets.token_hex(5)}", "history": [], "ended_reason": "caller_hangup", "seconds": 5.0, "variables": variables}

    async def wait_for_conversation(client, conversation_id, log=lambda _m: None):
        return {"conversation_id": conversation_id, "status": "done",
                "transcript": [{"role": "agent", "message": "Hello.", "time_in_call_secs": 0}, {"role": "user", "message": "Hi.", "time_in_call_secs": 2}],
                "metadata": {"call_duration_secs": 5}}

    async def score(call_id):
        with session_scope() as db:
            call = db.get(CallLog, call_id)
            for m in db.query(Metric).filter(Metric.agent_id == call.agent_id).all():
                db.add(Score(project_id=call.project_id, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_type="llm_judge", eval_type="binary", status="ok", value=True, passed=True))
            call.success = True

    async def nothing(*_a, **_k):
        return None

    async def duplicate_agent(self, agent_id, name):
        return f"uat_of_{agent_id}"

    async def get_agent(self, agent_id):
        return {"agent_id": agent_id}

    async def set_system_prompt(self, agent_id, prompt):
        return None

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        sess = object_session(call)
        STATE["session_seen"].append({"pending": bool(sess.new or sess.dirty or sess.deleted), "in_transaction": sess.in_transaction()})
        return [{"cause": "hold_without_reason", "title": "Put on hold without a reason", "kind": "business", "metric_id": failed[0]["metric_id"],
                 "metric_name": failed[0]["metric_name"], "quote": "Your claim is on hold.", "span": "00:06", "note": "No reason given."}]

    async def propose(prompt, issues, llm, guidance=""):
        return [{"issue_id": issues[0].id, "before": "", "after": "Say why a claim is on hold."}], "One clause."

    async def replay(db, calls, controls, issues, prompt, llm):
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in issues]
        return {"call_ids": [c.id for c in calls], "control_ids": [], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []}}

    monkeypatch.setattr(voicesim, "place_call", place_call)
    monkeypatch.setattr(voicesim, "wait_for_conversation", wait_for_conversation)
    monkeypatch.setattr(scoring, "_score_and_alert", score)
    monkeypatch.setattr(recording_service, "_fetch_recording", nothing)
    monkeypatch.setattr(ElevenLabsClient, "duplicate_agent", duplicate_agent)
    monkeypatch.setattr(ElevenLabsClient, "get_agent", get_agent)
    monkeypatch.setattr(ElevenLabsClient, "set_system_prompt", set_system_prompt)
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: SimpleNamespace(value="test-key"))
    monkeypatch.setattr(fixer, "diagnose", diagnose)
    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", replay)


def agent_with_metrics(client, provider, names):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Fixes {secrets.token_hex(3)}", "provider": provider, "description": "Answer claim questions."}).json()
    ids = []
    with session_scope() as db:
        if provider == "elevenlabs":
            row = db.get(Agent, agent["id"])
            row.provider_config = {**(row.provider_config or {}), "agent_id": "prod_agent"}
        for name in names:
            m = Metric(project_id=project_id, agent_id=agent["id"], name=name, slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                       prompt=f"{name}?\n\n{{{{transcript}}}}", pass_condition={"op": "==", "value": True})
            db.add(m)
            db.flush()
            ids.append(m.id)
    return project_id, agent["id"], ids


def add_call(project_id, agent_id, metric_id, name, passed, *, started=None, environment=None, variables=None):
    with session_scope() as db:
        call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"fx-{secrets.token_hex(4)}", status="completed", success=passed,
                       transcript=TRANSCRIPT, duration_s=8, call_started_at=started, environment=environment, dynamic_variables=variables or {})
        db.add(call)
        db.flush()
        if metric_id is not None:
            db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=metric_id, metric_name=name, metric_type="llm_judge", eval_type="binary", status="ok", value=passed, passed=passed))
        return call.id


def wait(check, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


def version(client, agent_id, number=2):
    return next(v for v in client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"] if v["number"] == number)


def draft_with_issues(project_id, agent_id, metric_ids, markers):
    """One open issue per metric, each behind its own failed conversation, and a draft that passed replay."""
    issue_ids = []
    with session_scope() as db:
        issues = []
        for n, (m, marker) in enumerate(zip(metric_ids, markers)):
            call_id = add_call(project_id, agent_id, m, f"Check {n}", False, variables={"marker": marker})
            issue = Issue(project_id=project_id, agent_id=agent_id, title=f"Issue {marker}", kind="business", cause=f"c_{marker}", metric_id=m, metric_name=f"Check {n}",
                          evidence=[{"call_id": call_id, "quote": "q", "span": "", "note": ""}], status="open")
            db.add(issue)
            issues.append(issue)
        db.flush()
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in issues]
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt="p", status="draft", source="fix", issue_ids=[i.id for i in issues], hunks=[],
                            test={"call_ids": [e["call_id"] for i in issues for e in i.evidence], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []}}))
        issue_ids = [i.id for i in issues]
    return issue_ids


def release_one(client, agent_id, call_id):
    issue = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"][-1]
    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue["id"]]})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    if version(client, agent_id)["uat_status"] == "running":
        wait(lambda: version(client, agent_id)["uat_status"] == "passed")
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 200
    return issue


# UAT: one call per issue, missing calls are not passes


def test_uat_places_one_call_per_issue_beyond_three(client):
    project_id, agent_id, metrics = agent_with_metrics(client, "elevenlabs", ["A", "B", "C", "D"])
    draft_with_issues(project_id, agent_id, metrics, ["a", "b", "c", "d"])
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={}).status_code == 200
    v = wait(lambda: (x := version(client, agent_id))["uat_status"] != "running" and x)
    uat = v["test"]["uat"]
    assert STATE["placed"] == 4 and len(uat["call_ids"]) == 4
    assert all(r["total"] == 1 and r["passed"] == 1 for r in uat["rows"]) and len(uat["rows"]) == 4
    assert uat["status"] == "passed" and uat["error"] == "" and v["releasable"] is True


def test_uat_says_how_many_calls_did_not_complete(client):
    project_id, agent_id, metrics = agent_with_metrics(client, "elevenlabs", ["A", "B", "C"])
    issue_ids = draft_with_issues(project_id, agent_id, metrics, ["a", "b", "c"])
    STATE["fail_markers"] = {"a", "c"}
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    v = wait(lambda: (x := version(client, agent_id))["uat_status"] != "running" and x)
    uat = v["test"]["uat"]
    assert uat["status"] == "failed" and v["releasable"] is False
    assert uat["error"] == "2 of 3 UAT calls did not complete. Open Test calls to see why, then run UAT again."
    by_issue = {r["issue_id"]: (r["passed"], r["total"]) for r in uat["rows"]}
    assert by_issue == {issue_ids[0]: (0, 0), issue_ids[1]: (1, 1), issue_ids[2]: (0, 0)}


def test_uat_with_no_call_back_still_lists_every_issue(client):
    project_id, agent_id, metrics = agent_with_metrics(client, "elevenlabs", ["A", "B"])
    draft_with_issues(project_id, agent_id, metrics, ["a", "b"])
    STATE["fail_markers"] = {"a", "b"}
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    uat = wait(lambda: (x := version(client, agent_id))["uat_status"] != "running" and x)["test"]["uat"]
    assert uat["status"] == "failed" and uat["error"] == "2 of 2 UAT calls did not complete. Open Test calls to see why, then run UAT again."
    assert [r["total"] for r in uat["rows"]] == [0, 0]


# reopening follows the release


def test_released_issue_keeps_its_status_for_a_pre_release_failure_and_reopens_for_a_later_one(client):
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Hold explained"])
    issue = release_one(client, agent_id, add_call(project_id, agent_id, m, "Hold explained", False))
    with session_scope() as db:
        released_at = db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id, AgentVersion.number == 2).one().released_at
    old = add_call(project_id, agent_id, m, "Hold explained", False, started=released_at - timedelta(hours=1))
    loop = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).json()
    row = next(i for i in loop["issues"] if i["id"] == issue["id"])
    assert row["status"] == "fixed" and row["reopened"] == 0
    assert old in {e["call_id"] for e in row["evidence"]}

    # closed, then a failure after the release: open again
    with session_scope() as db:
        db.get(Issue, issue["id"]).status = "verified"
    later = add_call(project_id, agent_id, m, "Hold explained", False, started=utcnow() + timedelta(seconds=5))
    loop = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [later]}).json()
    row = next(i for i in loop["issues"] if i["id"] == issue["id"])
    assert row["status"] == "open" and row["reopened"] == 1


# no write lock across model calls


def test_diagnose_commits_expert_checks_before_asking_the_model(client):
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Hold explained"])
    first = add_call(project_id, agent_id, m, "Hold explained", False)
    second = add_call(project_id, agent_id, m, "Hold explained", False)
    for call_id in (first, second):
        assert client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": f"Never say a claim is on hold without saying why ({call_id})."}).status_code == 200
    r = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [first, second]})
    assert r.status_code == 200 and {"issues", "failing", "versions", "stages"} <= set(r.json())
    assert len(STATE["session_seen"]) == 2
    assert all(not s["pending"] and not s["in_transaction"] for s in STATE["session_seen"]), STATE["session_seen"]
    with session_scope() as db:
        assert db.query(Metric).filter(Metric.agent_id == agent_id, Metric.slug.like("expert_check_%")).count() == 2


# replay: same guidance as live scoring, bounded


def test_replay_runs_at_most_four_at_once_and_judges_with_expert_guidance(client, monkeypatch):
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Hold explained"])
    ids = [add_call(project_id, agent_id, m, "Hold explained", False) for _ in range(10)]
    with session_scope() as db:
        db.add(Memory(project_id=project_id, agent_id=agent_id, text="A hold must always come with its reason.", applies_to="judge", enabled=True, batch=1, note_ids=[]))
    live = {"now": 0, "most": 0}
    seen_guidance = []

    async def slow_replay(llm, prompt, call):
        live["now"] += 1
        live["most"] = max(live["most"], live["now"])
        await asyncio.sleep(0.02)
        live["now"] -= 1
        return [{"role": "caller", "content": "Where is my claim?", "start_time": 0}, {"role": "agent", "content": "On hold because of a missing form.", "start_time": 3}]

    async def judge(metric, data, llm, llm_error=""):
        seen_guidance.append(data.get("sme_guidance"))
        return {"passed": True}

    monkeypatch.setattr(fixer, "_replay", slow_replay)
    monkeypatch.setattr(fixer, "score_one", judge)

    db = SessionLocal()
    try:
        calls = db.query(CallLog).filter(CallLog.id.in_(ids)).all()
        issue = SimpleNamespace(id=1, title="Hold", metric_id=m, evidence=[{"call_id": i} for i in ids])
        result = asyncio.run(REAL_TEST(db, calls, [], [issue], "prompt", LLMConfig(provider="mock", model="mock")))
    finally:
        db.close()
    # an issue is replayed on its newest REPLAY_PER_ISSUE conversations, and the row says how many it cites
    assert result["rows"][0]["passed"] == fixer.REPLAY_PER_ISSUE == 8 and result["rows"][0]["sampled_from"] == 10
    assert live["most"] == 4
    assert seen_guidance and all(g and "A hold must always come with its reason." in g for g in seen_guidance)


# failed production check calls are visible


def test_check_calls_that_did_not_complete_are_reported(client):
    project_id, agent_id, (m,) = agent_with_metrics(client, "elevenlabs", ["Hold explained"])
    release_one(client, agent_id, add_call(project_id, agent_id, m, "Hold explained", False, variables={"marker": "x"}))
    STATE["fail_next"] = 1
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/confirm", json={}).status_code == 200
    confirm = wait(lambda: (c := version(client, agent_id)["test"].get("confirm") or {}).get("status") not in (None, "running") and c)
    assert confirm["status"] == "failed"
    assert confirm["error"] == "1 of 3 check calls did not complete. Open Test calls to see why, then send them again."
    assert len(confirm["call_ids"]) == 2


# UAT calls stay out of metric stats


def test_metric_stats_leave_out_uat_calls(client):
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Hold explained"])
    add_call(project_id, agent_id, m, "Hold explained", True)
    for _ in range(3):
        add_call(project_id, agent_id, m, "Hold explained", False, environment="uat")
    stats = next(x for x in client.get("/api/v1/metrics").json() if x["id"] == m)["stats"]
    assert stats["evaluations"] == 1 and stats["pass_rate"] == 1.0


# an expert check that is removed


def _expert_issue(client):
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Hold explained"])
    call_id = add_call(project_id, agent_id, m, "Hold explained", True)
    note = client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "Never say a claim is on hold without saying why."}).json()["note"]
    return project_id, agent_id, call_id, note


def test_removing_a_note_deletes_its_open_issue_that_no_version_cites(client):
    _, agent_id, call_id, note = _expert_issue(client)
    issue = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"][-1]
    assert issue["metric_name"].startswith("Expert check")
    assert client.delete(f"/api/v1/sme/{note['id']}").status_code == 200
    assert issue["id"] not in {i["id"] for i in client.get(f"/api/v1/agents/{agent_id}/loop").json()["issues"]}


def test_a_released_issue_whose_note_is_removed_says_so(client):
    _, agent_id, call_id, note = _expert_issue(client)
    issue = release_one(client, agent_id, call_id)
    assert client.delete(f"/api/v1/sme/{note['id']}").status_code == 200
    row = next(i for i in client.get(f"/api/v1/agents/{agent_id}/loop").json()["issues"] if i["id"] == issue["id"])
    assert row["status"] == "fixed" and row["metric_id"] is None
    assert "its check was removed" in row["note"] and row["live"]["needed"] == 0
    steps = {s["key"]: s for s in client.get(f"/api/v1/loop/items/{call_id}").json()["progress"]}
    assert steps["confirmed"]["status"] == "in_progress" and "was removed" in steps["confirmed"]["detail"]


def test_an_issue_that_lost_its_check_takes_the_new_one_on_diagnosis(client):
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Hold explained"])
    call_id = add_call(project_id, agent_id, m, "Hold explained", False)
    with session_scope() as db:
        issue = Issue(project_id=project_id, agent_id=agent_id, title="Hold", kind="business", cause="hold_without_reason", metric_id=None,
                      metric_name="Hold explained", evidence=[], status="open")
        db.add(issue)
        db.flush()
        issue_id = issue.id
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]})
    with session_scope() as db:
        assert db.get(Issue, issue_id).metric_id == m


def test_replay_judges_with_the_conversations_knowledge_and_an_errored_control_is_not_passing(client, monkeypatch):
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Hold explained"])
    fees = "A late fee is 500 rupees."
    with session_scope() as db:
        db.add(KnowledgeDocument(project_id=project_id, agent_id=agent_id, name="Fees", kind="text", text=fees, bytes=len(fees), sha256="0" * 64))
    failed, control = (add_call(project_id, agent_id, m, "Hold explained", p) for p in (False, True))
    seen = []

    async def replay(llm, prompt, call):
        return [{"role": "caller", "content": f"conversation {call.id}", "start_time": 0}, {"role": "agent", "content": "The late fee is 500 rupees.", "start_time": 3}]

    async def judge(metric, data, llm, llm_error=""):
        seen.append([d["text"] for d in data.get("knowledge") or []])
        if data["transcript_json"][0]["content"] == f"conversation {control}":
            return {"passed": None, "status": "error", "applicable": True}
        return {"passed": True, "status": "ok", "applicable": True}

    monkeypatch.setattr(fixer, "_replay", replay)
    monkeypatch.setattr(fixer, "score_one", judge)
    db = SessionLocal()
    try:
        calls, controls = ([db.get_one(CallLog, i)] for i in (failed, control))
        issue = SimpleNamespace(id=1, title="Hold", metric_id=m, evidence=[{"call_id": failed}])
        result = asyncio.run(REAL_TEST(db, calls, controls, [issue], "prompt", LLMConfig(provider="mock", model="mock")))
    finally:
        db.close()
    assert seen == [[fees], [fees]]
    assert result["controls"] == {"passed": 0, "total": 1, "regressions": [], "unjudged": [control]}
