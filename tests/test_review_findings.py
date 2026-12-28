# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Review findings on rahul/dev-2: each test states the behaviour the loop should have and fails today.

LLM, voice and ElevenLabs are stubbed as in test_voice_uat.py and test_loop_stages.py.
"""
import secrets
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
from background import worker  # noqa: F401
from app.services import alerts as alert_service
from app.services import recording as recording_service
from app.services import scoring
from app import fixer, loop_stages, stack, voicesim
from app.db import session_scope
from app.integrations.elevenlabs import ElevenLabsClient
from app.main import app
from app.models import Agent, AgentVersion, AlertRule, CallLog, Issue, Metric, Score, utcnow
from fastapi.testclient import TestClient
from conftest import sign_in

TRANSCRIPT = [
    {"role": "agent", "content": "Hello, this is Acme.", "start_time": 0, "end_time": 2},
    {"role": "caller", "content": "Where is my claim?", "start_time": 3, "end_time": 5},
    {"role": "agent", "content": "Your claim is on hold.", "start_time": 6, "end_time": 8},
]
STATE: dict = {"fail_marker": None, "diagnose_empty": set()}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    STATE.update(fail_marker=None, diagnose_empty=set())

    async def place_call(api_key, agent_id, next_line, *, variables=None, max_turns=8, max_seconds=240.0, voice="", log=lambda _m: None):
        if STATE["fail_marker"] and (variables or {}).get("marker") == STATE["fail_marker"]:
            raise voicesim.VoiceSimError("ElevenLabs text-to-speech returned 429: too many requests")
        return {"conversation_id": f"conv_{secrets.token_hex(5)}", "history": [], "ended_reason": "caller_hangup", "seconds": 5.0, "variables": variables}

    async def wait_for_conversation(client, conversation_id, log=lambda _m: None):
        return {"conversation_id": conversation_id, "status": "done",
                "transcript": [{"role": "agent", "message": "Hello.", "time_in_call_secs": 0}, {"role": "user", "message": "Hi.", "time_in_call_secs": 2}],
                "metadata": {"call_duration_secs": 5}}

    async def score(call_id):
        """Every metric of the agent passes on a UAT call (the judge finds nothing wrong on an unrelated call)."""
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
        if call.id in STATE["diagnose_empty"]:
            return []  # the model's quote was not verbatim, so the finding is dropped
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
    agent = client.post("/api/v1/agents", json={"name": f"Review {secrets.token_hex(3)}", "provider": provider, "description": "Answer claim questions."}).json()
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
        call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"rv-{secrets.token_hex(4)}", status="completed", success=passed,
                       transcript=TRANSCRIPT, duration_s=8, call_started_at=started, environment=environment, dynamic_variables=variables or {})
        db.add(call)
        db.flush()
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


def release_one(client, agent_id, call_id):
    issue = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"][-1]
    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue["id"]]})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})  # replay-mode UAT for a non-voice agent
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 200
    return issue


# gate integrity


def test_uat_does_not_pass_an_issue_whose_own_call_never_came_back(client):
    """Issue A's UAT call fails to connect; A must not be judged on issue B's call and declared passed."""
    project_id, agent_id, (ma, mb) = agent_with_metrics(client, "elevenlabs", ["Check A", "Check B"])
    call_a = add_call(project_id, agent_id, ma, "Check A", False, variables={"marker": "A"})
    call_b = add_call(project_id, agent_id, mb, "Check B", False, variables={"marker": "B"})
    with session_scope() as db:
        a = Issue(project_id=project_id, agent_id=agent_id, title="A", kind="business", cause="a", metric_id=ma, metric_name="Check A", evidence=[{"call_id": call_a, "quote": "q", "span": "", "note": ""}], status="open")
        b = Issue(project_id=project_id, agent_id=agent_id, title="B", kind="business", cause="b", metric_id=mb, metric_name="Check B", evidence=[{"call_id": call_b, "quote": "q", "span": "", "note": ""}], status="open")
        db.add_all([a, b])
        db.flush()
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in (a, b)]
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt="p", status="draft", source="fix", issue_ids=[a.id, b.id], hunks=[],
                            test={"call_ids": [call_a, call_b], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []}}))
        issue_a = a.id
    STATE["fail_marker"] = "A"
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={}).status_code == 200
    v = wait(lambda: (x := next(v for v in client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"] if v["number"] == 2))["uat_status"] != "running" and x)
    row_a = next(r for r in v["test"]["uat"]["rows"] if r["issue_id"] == issue_a)
    # today: row_a == {passed: 1, total: 1} judged on B's UAT call, and the draft is releasable
    assert not (row_a["total"] and row_a["passed"] == row_a["total"]), f"issue A passed UAT on a call that was not its own: {row_a}"
    assert v["releasable"] is False


# lifecycle


def test_a_closed_issue_is_not_reopened_by_a_conversation_from_before_its_release(client):
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Hold explained"])
    first = add_call(project_id, agent_id, m, "Hold explained", False)
    issue = release_one(client, agent_id, first)
    with session_scope() as db:
        released_at = db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id, AgentVersion.number == 2).one().released_at
    for _ in range(3):
        add_call(project_id, agent_id, m, "Hold explained", True, started=utcnow() + timedelta(seconds=5))
    loop_stages.sweep()  # what scoring does
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert loop["issues"][0]["status"] == "verified"
    # an older failing conversation (from before the release) that was never diagnosed, e.g. it fell outside the 25 or had no verbatim quote
    add_call(project_id, agent_id, m, "Hold explained", False, started=released_at - timedelta(hours=2))
    loop = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).json()
    closed = next(i for i in loop["issues"] if i["id"] == issue["id"])
    assert closed["status"] == "verified", f"closed issue reopened by a pre-release conversation: {closed['status']}, reopened={closed['reopened']}"


def test_a_released_issue_whose_metric_is_deleted_can_still_close(client):
    """forget_note deletes an expert check's metric; Issue.metric_id becomes NULL and the issue can never leave verify."""
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Expert check: hold"])
    first = add_call(project_id, agent_id, m, "Expert check: hold", False)
    release_one(client, agent_id, first)
    with session_scope() as db:
        for s in db.query(Score).filter(Score.metric_id == m).all():
            db.delete(s)
        db.delete(db.get(Metric, m))  # what memory.forget_note does
    for _ in range(5):
        add_call(project_id, agent_id, None, "", True, started=utcnow() + timedelta(seconds=5))
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    issue = loop["issues"][0]
    assert issue["status"] != "fixed" or issue["live"]["needed"] == 0, f"stuck: {issue['note']}"


def test_an_undiagnosable_failure_does_not_stay_new_forever(client):
    """LoopTab puts 'N new failing conversations, Analyze' ahead of 'Send 3 check calls' whenever detect > 0."""
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Hold explained"])
    first = add_call(project_id, agent_id, m, "Hold explained", False)
    stray = add_call(project_id, agent_id, m, "Hold explained", False)
    STATE["diagnose_empty"] = {stray}
    release_one(client, agent_id, first)
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})  # Analyze again: still nothing to say about it
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert loop["issues"][0]["status"] == "fixed"
    detect = next(s["count"] for s in loop["stages"] if s["key"] == "detect")
    assert detect == 0, "a released fix with one undiagnosable failing call: the headline asks to Analyze instead of offering check calls, forever"


def test_uat_calls_do_not_count_in_production_alerts(client):
    project_id, agent_id, (m,) = agent_with_metrics(client, "vapi", ["Hold explained"])
    for _ in range(3):
        add_call(project_id, agent_id, m, "Hold explained", False, environment="uat")
    with session_scope() as db:
        rule = AlertRule(project_id=project_id, name="r", metric_id=m, agent_id=agent_id, window_hours=24, threshold=0.8, min_evaluations=1, enabled=True)
        db.add(rule)
        db.flush()
        state = alert_service._alert_state(db, rule)
    assert state["status"] == "no_data", f"UAT calls counted in a production alert: {state}"
