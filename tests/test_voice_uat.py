# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Simulated voice calls, UAT on a copy of the agent, and the production check calls that close the loop.

No phone line and no ElevenLabs here: the call, the platform client and the judge are stubbed. What is tested
is the plumbing around them: a call arrives as a scored conversation, UAT calls stay out of production numbers,
a draft cannot be released before UAT passes, and check calls after the release close the issue.
"""
import secrets
import time
from types import SimpleNamespace

import pytest
from background import worker  # noqa: F401
from app.services import sim_jobs
from app.services import recording as recording_service
from app.services import scoring
from app import fixer, stack, voicesim
from app.db import session_scope
from app.integrations.elevenlabs import ElevenLabsClient
from app.main import app
from app.models import Agent, CallLog, Metric, Score
from app.providers.llm import LLMConfig
from fastapi.testclient import TestClient
from conftest import sign_in

METRIC = "Identity Verified First"
STATE: dict = {"uat_passes": True, "duplicated": 0, "prompts": [], "calls": [], "check_failures": 0, "replays": []}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    STATE.update(uat_passes=True, duplicated=0, prompts=[], calls=[], check_failures=0, replays=[])

    async def place_call(api_key, agent_id, next_line, *, variables=None, max_turns=8, max_seconds=240.0, voice="", log=lambda _m: None):
        STATE["calls"].append({"agent_id": agent_id, "variables": variables})
        log("Agent: Hello.")
        return {"conversation_id": f"conv_{secrets.token_hex(5)}", "history": [], "ended_reason": "caller_hangup", "seconds": 5.0, "variables": variables}

    async def wait_for_conversation(client, conversation_id, log=lambda _m: None):
        return {
            "conversation_id": conversation_id, "agent_id": "x", "status": "done",
            "transcript": [{"role": "agent", "message": "Hello.", "time_in_call_secs": 0}, {"role": "user", "message": "Where is my claim?", "time_in_call_secs": 2}],
            "metadata": {"call_duration_secs": 5},  # no start time: the arrival time orders it against the release
        }

    async def score(call_id):
        """Stands in for the judge: UAT calls pass or fail as the test says; production calls pass once a fix is live."""
        with session_scope() as db:
            call = db.get(CallLog, call_id)
            metric = db.query(Metric).filter(Metric.agent_id == call.agent_id).first()
            meta = call.call_metadata or {}
            passed = STATE["uat_passes"] if call.environment == "uat" else meta.get("purpose") == "confirm"
            if meta.get("check") is True:  # a replayed check: passes unless the test asks for failures
                passed = STATE["check_failures"] <= 0
                STATE["check_failures"] -= 1
            db.add(Score(project_id=call.project_id, call_log_id=call.id, metric_id=metric.id, metric_name=METRIC, metric_type="llm_judge", eval_type="binary", status="ok", value=passed, passed=passed))
            call.success, call.status = passed, "completed"
            agent_id = call.agent_id
        from app import loop_stages

        with session_scope() as db:
            loop_stages.advance(db, agent_id)

    async def nothing(*_a, **_k):
        return None

    async def duplicate_agent(self, agent_id, name):
        STATE["duplicated"] += 1
        return f"uat_of_{agent_id}"

    async def get_agent(self, agent_id):
        return {"agent_id": agent_id}

    async def set_system_prompt(self, agent_id, prompt):
        STATE["prompts"].append((agent_id, prompt))

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        return [{"cause": "no_identity_check", "title": "Shared claim details before checking identity", "kind": "business", "metric_id": failed[0]["metric_id"],
                 "metric_name": failed[0]["metric_name"], "quote": "Your claim is on hold.", "span": "00:02", "note": "Never asked who was calling."}]

    async def propose(prompt, issues, llm, guidance=""):
        return [{"issue_id": issues[0].id, "before": "", "after": "Ask for the policy number and date of birth first."}], "One clause."

    async def replay(db, calls, controls, issues, prompt, llm):
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in issues]
        return {"call_ids": [c.id for c in calls], "control_ids": [], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []}}

    async def replay_one(llm, prompt, call):
        STATE["replays"].append((call.id, prompt))
        return [{"role": "caller", "content": "Where is my claim?", "start_time": 0.0}, {"role": "agent", "content": "First, your policy number and date of birth please.", "start_time": 3.0}]

    monkeypatch.setattr(fixer, "_replay", replay_one)
    monkeypatch.setattr(voicesim, "place_call", place_call)
    monkeypatch.setattr(voicesim, "wait_for_conversation", wait_for_conversation)
    monkeypatch.setattr(scoring, "score_now", score)
    monkeypatch.setattr(scoring, "_score", lambda call_id, only_ids=None: score(call_id))
    monkeypatch.setattr(recording_service, "_fetch_recording", nothing)
    monkeypatch.setattr(ElevenLabsClient, "duplicate_agent", duplicate_agent)
    monkeypatch.setattr(ElevenLabsClient, "get_agent", get_agent)
    monkeypatch.setattr(ElevenLabsClient, "set_system_prompt", set_system_prompt)
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: SimpleNamespace(value="test-key"))
    monkeypatch.setattr(fixer, "diagnose", diagnose)
    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", replay)


def voice_agent(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Helpline {secrets.token_hex(3)}", "provider": "elevenlabs", "description": "Answer claim questions."}).json()
    with session_scope() as db:
        row = db.get(Agent, agent["id"])
        row.provider_config = {**(row.provider_config or {}), "agent_id": "prod_agent"}
        metric = Metric(project_id=project_id, agent_id=agent["id"], name=METRIC, slug=f"idv_{secrets.token_hex(3)}", type="llm_judge", eval_type="binary",
                        prompt="Was identity checked first?\n\n{{transcript}}", pass_condition={"op": "==", "value": True}, role="deciding")
        db.add(metric)
    return project_id, agent["id"]


def wait(check, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


def finished_sim(client, sim_id):
    return wait(lambda: (s := client.get(f"/api/v1/simulations/{sim_id}").json())["status"] in ("done", "failed") and s)


def version(client, agent_id, number=2):
    return next(v for v in client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"] if v["number"] == number)


def failed_call_and_draft(client, agent_id):
    """One failed production call, diagnosed, with a draft that passed replay."""
    sim = client.post(f"/api/v1/agents/{agent_id}/simulate", json={"scenario": "You are Asha, asking about a claim."})
    assert sim.status_code == 200, sim.text
    call = finished_sim(client, sim.json()["id"])["call"]
    assert call["success"] is False
    issue = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).json()["issues"][-1]
    assert client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue["id"]]}).status_code == 200
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={}).json()["version"]["green"] is True
    return call["id"], issue


def test_a_simulated_call_arrives_as_a_scored_conversation(client):
    _, agent_id = voice_agent(client)
    sim = client.post(f"/api/v1/agents/{agent_id}/simulate", json={"scenario": "You are Asha, asking about a claim."}).json()
    done = finished_sim(client, sim["id"])
    assert done["status"] == "done" and done["call"]["failed_metrics"] == [METRIC]
    assert STATE["calls"][0]["agent_id"] == "prod_agent"
    call = client.get(f"/api/v1/calls/{done['call']['id']}").json()
    assert call["source"] == "elevenlabs" and call["metadata"]["simulated"] is True and call["environment"] == "production"
    assert [s["id"] for s in client.get(f"/api/v1/agents/{agent_id}/simulations").json()] == [sim["id"]]


def test_a_call_needs_a_voice_agent_and_a_caller(client):
    chat = client.post("/api/v1/agents", json={"name": f"Chat {secrets.token_hex(3)}", "provider": "vapi", "description": "x"}).json()
    assert client.post(f"/api/v1/agents/{chat['id']}/simulate", json={"scenario": "hello"}).status_code == 422
    _, agent_id = voice_agent(client)
    assert client.post(f"/api/v1/agents/{agent_id}/simulate", json={}).status_code == 422
    assert client.post(f"/api/v1/agents/{agent_id}/simulate", json={"scenario": "hi", "environment": "uat"}).status_code == 409  # no UAT copy yet


def test_uat_runs_on_a_copy_and_gates_the_release(client):
    _, agent_id = voice_agent(client)
    call_id, issue = failed_call_and_draft(client, agent_id)

    blocked = client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={})
    assert blocked.status_code == 409 and "UAT" in blocked.json()["detail"]

    STATE["uat_passes"] = False
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={}).json()["version"]["uat_status"] == "running"
    failed = wait(lambda: (v := version(client, agent_id))["uat_status"] != "running" and v)
    assert failed["uat_status"] == "failed" and failed["releasable"] is False
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 409

    STATE["uat_passes"] = True
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    passed = wait(lambda: (v := version(client, agent_id))["uat_status"] != "running" and v)
    uat = passed["test"]["uat"]
    assert passed["uat_status"] == "passed" and passed["releasable"] is True and uat["mode"] == "voice"
    assert uat["rows"][0]["issue_id"] == issue["id"] and uat["rows"][0]["passed"] == uat["rows"][0]["total"] == 1

    # one copy, made once, loaded with the draft both times; the production agent was never written to
    assert STATE["duplicated"] == 1
    assert {a for a, _ in STATE["prompts"]} == {"uat_of_prod_agent"} and "date of birth" in STATE["prompts"][-1][1]
    assert [c["agent_id"] for c in STATE["calls"]] == ["prod_agent", "uat_of_prod_agent", "uat_of_prod_agent"]

    # UAT conversations are kept, marked, and out of every production number
    uat_calls = client.get("/api/v1/calls", params={"agent_id": agent_id, "environment": "uat"}).json()
    assert len(uat_calls) == 2 and all(c["environment"] == "uat" for c in uat_calls)
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert [c["id"] for c in loop["failing"]] == [call_id] and loop["uat_agent"] == "uat_of_prod_agent"


def test_check_calls_after_the_release_close_the_loop(client):
    _, agent_id = voice_agent(client)
    call_id, issue = failed_call_and_draft(client, agent_id)
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    wait(lambda: version(client, agent_id)["uat_status"] == "passed")
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 200

    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert loop["issues"][0]["status"] == "fixed" and loop["issues"][0]["stage"] == "verify" and loop["closed"] == 0

    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/confirm", json={}).status_code == 200
    wait(lambda: (version(client, agent_id)["test"].get("confirm") or {}).get("status") == "done")
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert loop["issues"][0]["status"] == "verified" and loop["closed"] == 1
    assert [c["agent_id"] for c in STATE["calls"]][-3:] == ["prod_agent"] * 3

    steps = {s["key"]: s["status"] for s in client.get(f"/api/v1/loop/items/{call_id}").json()["progress"]}
    assert steps == {"flagged": "complete", "rca": "complete", "replay": "passed", "released": "complete", "confirmed": "passed"}


def released_chat_agent(client):
    """An agent with no voice platform: one failed conversation sent in by API, diagnosed, fixed, replayed and released."""
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Bank chat {secrets.token_hex(3)}", "provider": "vapi", "description": "Answer account questions."}).json()
    with session_scope() as db:
        db.get(Agent, agent["id"]).provider = "websocket"  # like the demo's bank agent: conversations arrive by API, nothing to phone
        db.add(Metric(project_id=project_id, agent_id=agent["id"], name=METRIC, slug=f"idv_{secrets.token_hex(3)}", type="llm_judge", eval_type="binary",
                      prompt="Was identity checked first?\n\n{{transcript}}", pass_condition={"op": "==", "value": True}))
    transcript = '[{"role": "caller", "content": "Mera account balance kitna hai?"}, {"role": "agent", "content": "Your balance is Rs 42,000."}]'
    r = client.post("/api/v1/calls/add", data={"transcript": transcript, "agent_id": str(agent["id"]), "external_id": f"api-{secrets.token_hex(4)}"})
    assert r.status_code == 200, r.text
    call_id = r.json()["id"]
    wait(lambda: client.get(f"/api/v1/calls/{call_id}").json()["scores"])
    issue = client.post(f"/api/v1/agents/{agent['id']}/loop/diagnose", json={}).json()["issues"][-1]
    assert client.post(f"/api/v1/agents/{agent['id']}/loop/fix", json={"issue_ids": [issue["id"]]}).status_code == 200
    assert client.post(f"/api/v1/agents/{agent['id']}/versions/2/test", json={}).json()["version"]["green"] is True
    assert client.post(f"/api/v1/agents/{agent['id']}/versions/2/uat", json={}).json()["version"]["uat_status"] == "passed"
    assert client.post(f"/api/v1/agents/{agent['id']}/versions/2/deploy", json={}).status_code == 200
    return agent["id"], call_id, issue


def test_replayed_checks_close_the_loop_for_an_agent_with_no_platform(client, monkeypatch):
    agent_id, call_id, issue = released_chat_agent(client)
    # the mock model would only write fake conversations: refused up front
    refused = client.post(f"/api/v1/agents/{agent_id}/versions/2/confirm", json={})
    assert refused.status_code == 422 and "mock" in refused.json()["detail"]
    assert STATE["replays"] == []

    monkeypatch.setattr(sim_jobs, "_replay_llm", lambda db, project: LLMConfig("anthropic", "test-model"))
    r = client.post(f"/api/v1/agents/{agent_id}/versions/2/confirm", json={})
    assert r.status_code == 200, r.text
    run = wait(lambda: (c := version(client, agent_id)["test"].get("confirm") or {}).get("status") not in (None, "running") and c)
    assert run["status"] == "done" and run["mode"] == "replay" and len(run["call_ids"]) == 3
    assert any("replayed on the released prompt: a model played the caller and the released prompt played the agent" in s["text"] for s in run["steps"])
    assert [c for c, _ in STATE["replays"]] == [call_id] * 3 and "date of birth" in STATE["replays"][0][1]

    for k, new_id in enumerate(run["call_ids"]):
        call = client.get(f"/api/v1/calls/{new_id}").json()
        assert call["environment"] != "uat" and call["external_id"].startswith(f"check-v2-{call_id}-")
        assert {key: call["metadata"][key] for key in ("check", "simulated", "replayed_from", "prompt_version")} == {"check": True, "simulated": True, "replayed_from": call_id, "prompt_version": 2}
        assert [s["passed"] for s in call["scores"]] == [True]
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert loop["issues"][0]["id"] == issue["id"] and loop["issues"][0]["status"] == "verified"


def test_a_replayed_check_keeps_the_source_calls_variables(client, monkeypatch):
    """Check calls are scored with the account values the source call carried, so {{dynamic_variables}} metrics can check them."""
    agent_id, call_id, _ = released_chat_agent(client)
    variables = {"customer_name": "Ravi Kumar", "outstanding": 12500}
    with session_scope() as db:
        db.get(CallLog, call_id).dynamic_variables = variables
    monkeypatch.setattr(sim_jobs, "_replay_llm", lambda db, project: LLMConfig("anthropic", "test-model"))
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/confirm", json={}).status_code == 200
    run = wait(lambda: (c := version(client, agent_id)["test"].get("confirm") or {}).get("status") not in (None, "running") and c)
    assert run["status"] == "done" and run["call_ids"]
    with session_scope() as db:
        assert [db.get(CallLog, i).dynamic_variables for i in run["call_ids"]] == [variables] * len(run["call_ids"])


def test_a_failed_replayed_check_reopens_the_issue(client, monkeypatch):
    agent_id, _, issue = released_chat_agent(client)
    monkeypatch.setattr(sim_jobs, "_replay_llm", lambda db, project: LLMConfig("anthropic", "test-model"))
    STATE["check_failures"] = 1
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/confirm", json={}).status_code == 200
    run = wait(lambda: (c := version(client, agent_id)["test"].get("confirm") or {}).get("status") not in (None, "running") and c)
    assert run["status"] == "done"
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    reopened = next(i for i in loop["issues"] if i["id"] == issue["id"])
    assert reopened["status"] == "open" and reopened["reopened"] == 1


def test_checks_still_run_after_a_setup_edit_follows_the_release(client, monkeypatch):
    """A manual edit after a release makes a manual version live. It keeps the issues still being confirmed whose fix
    it carries, so check conversations run on the agent's live prompt and close them."""
    agent_id, _, issue = released_chat_agent(client)
    live = version(client, agent_id)["prompt"]
    assert client.patch(f"/api/v1/agents/{agent_id}", json={"description": live + "\nBe warm."}).status_code == 200
    edited = client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"][-1]
    assert edited["status"] == "live" and edited["source"] == "manual" and edited["issue_ids"] == [issue["id"]]
    monkeypatch.setattr(sim_jobs, "_replay_llm", lambda db, project: LLMConfig("anthropic", "test-model"))
    r = client.post(f"/api/v1/agents/{agent_id}/versions/{edited['number']}/confirm", json={})
    assert r.status_code == 200, r.text
    run = wait(lambda: (c := version(client, agent_id, edited["number"])["test"].get("confirm") or {}).get("status") not in (None, "running") and c)
    assert run["status"] == "done" and "Be warm." in STATE["replays"][-1][1]  # checked on the live prompt
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert next(i for i in loop["issues"] if i["id"] == issue["id"])["status"] == "verified"
