# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Check conversations after a release are simulations, not production.

- A replayed check is stored as environment "simulation": it judges the released fix, and no production figure counts it.
- Timing and tool-success metrics are not run on a replay (its clock is made up and its tools are stand-ins): not applicable.
- An issue closes or reopens on its own metric only, and reopens only when diagnosis finds the same cause; a different
  cause becomes an issue of its own.

Model calls are stubbed: the judge (engine.score_one), the replay, and diagnosis.
"""
import asyncio
import secrets
import threading
import time
from datetime import timedelta

import pytest
from background import idle, score_again, worker  # noqa: F401
from app.services import sim_jobs
from app import fixer, loop_stages
from app.db import session_scope
from app.enums import CallEnvironment
from app.services import ingest, scoring
from app.eval import engine
from app.main import app
from app.models import Agent, CallLog, Metric, Score, utcnow
from app.providers.llm import LLMConfig
from app.replay_tools import NOT_AVAILABLE
from app.routers import simulate as simulate_router
from app.transcript import tool_call, tool_result
from both_stores import copy_to_clickhouse
from conftest import sign_in
from fastapi.testclient import TestClient

FEES = "Exact Fees and Timelines"
POLITE = "Polite Throughout"
LATENCY = "Agent Response Latency"
TOOLS = "Tool Calls Succeeded"
TRANSCRIPT = [
    {"role": "caller", "content": "When do I get my refund?", "start_time": 0, "end_time": 2},
    {"role": "agent", "content": "You will get it within 24 hours.", "start_time": 3, "end_time": 6},
]
STATE: dict = {}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Simulated checks")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    STATE.clear()
    STATE.update(run=[], check_fails=set(), live_fails=set(), cause="refund_24h", diagnose_calls=[], diagnose_error=False, no_findings=False)

    async def score_one(metric, data, llm, llm_error=""):
        """The judge: every metric passes unless the test says it fails on check calls (check_fails) or on live calls (live_fails)."""
        check = (data.get("metadata") or {}).get("check") is True
        STATE["run"].append((metric["name"], check))
        passed = metric["name"] not in (STATE["check_fails"] if check else STATE["live_fails"])
        return {"metric_id": metric.get("id"), "metric_name": metric["name"], "metric_slug": metric.get("slug", ""), "metric_version": 1,
                "metric_type": metric.get("type", "llm_judge"), "eval_type": "binary", "status": "ok", "value": passed, "passed": passed,
                "explanation": "stub", "evidence": [], "details": {}, "latency_ms": 0}

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        STATE["diagnose_calls"].append((call.id, [f["metric_name"] for f in failed]))
        if STATE.get("diagnose_started") is not None:  # a slow diagnosis: the test looks at the loop meanwhile
            STATE["diagnose_started"].set()
            await asyncio.to_thread(STATE["diagnose_release"].wait, 10)
        if STATE["diagnose_error"]:
            raise RuntimeError("model down")
        if STATE["no_findings"]:  # nothing quotable, or the quote was not found verbatim
            return []
        cause = STATE["cause"]
        return [{"cause": cause, "title": cause.replace("_", " "), "kind": "business", "metric_id": failed[0]["metric_id"],
                 "metric_name": failed[0]["metric_name"], "metric_names": [failed[0]["metric_name"]],
                 "quote": "within", "span": "00:03", "note": f"diagnosed as {cause}"}]

    async def propose(prompt, issues, llm, guidance="", findings="", first_message=""):
        return [{"issue_id": issues[0].id, "before": "", "after": "Never promise a refund date."}], "One clause."

    async def replay_test(db, calls, controls, issues, prompt, llm, first_message=""):
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in issues]
        return {"call_ids": [c.id for c in calls], "control_ids": [], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []}}

    async def replay_one(llm, prompt, call, first_message=""):
        # the fake clock and a stand-in tool that answered not_available, as fixer._converse writes them
        return [
            {"role": "caller", "content": "When do I get my refund?", "start_time": 0.0},
            {"role": "agent", "content": "Refunds take 5 to 7 working days; within a minute I can block the card.", "start_time": 3.0},
            tool_call("raise_dispute", {}, "t1", 7.0),
            tool_result(NOT_AVAILABLE, "t1", 7.5, "raise_dispute", is_error=True),
        ]

    monkeypatch.setattr(engine, "score_one", score_one)
    monkeypatch.setattr(fixer, "diagnose", diagnose)
    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", replay_test)
    monkeypatch.setattr(fixer, "_replay", replay_one)
    monkeypatch.setattr(sim_jobs, "_replay_llm", lambda db, project: LLMConfig("anthropic", "claude-sonnet-5-5"))


def wait(check, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


def version(client, agent_id, number=2):
    return next(v for v in client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"] if v["number"] == number)


def metric(db, project_id, agent_id, name, **kw):
    fields = {"type": "llm_judge", "eval_type": "binary", "prompt": f"{name}?\n\n{{{{transcript}}}}", "pass_condition": {"op": "==", "value": True}, "role": "deciding", **kw}
    m = Metric(project_id=project_id, agent_id=agent_id, name=name, slug=f"m_{secrets.token_hex(4)}", **fields)
    db.add(m)
    db.flush()
    return m.id


def released_agent(client):
    """A chat agent (no voice platform, own metrics only) with one failed production conversation on FEES, diagnosed,
    fixed, replayed, UAT'd by replay and released. Returns (project id, agent id, source call id, issue, metric ids)."""
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Asha {secrets.token_hex(3)}", "provider": "vapi", "description": "Card helpline."}).json()
    with session_scope() as db:
        from app.models import Agent

        row = db.get(Agent, agent["id"])
        row.provider = "websocket"
        row.provider_config = {**(row.provider_config or {}), "eval_scope": "agent"}  # only this agent's metrics score it
        ids = {
            FEES: metric(db, project_id, agent["id"], FEES),
            POLITE: metric(db, project_id, agent["id"], POLITE),
            LATENCY: metric(db, project_id, agent["id"], LATENCY, type="custom_code", eval_type="numeric", builtin_key="response_latency",
                            code="lat = data.get('latency') or {}\n_result = 3000", pass_condition={"op": "<=", "value": 2500}),
            TOOLS: metric(db, project_id, agent["id"], TOOLS, type="custom_code", builtin_key="tool_call_success",
                          code="calls = data.get('tool_calls') or []\n_result = False"),
        }
        call = CallLog(project_id=project_id, agent_id=agent["id"], source="seed", external_id=f"prod-{secrets.token_hex(4)}", status="completed",
                       success=False, transcript=TRANSCRIPT, duration_s=6, call_started_at=utcnow() - timedelta(minutes=5))
        db.add(call)
        db.flush()
        db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=ids[FEES], metric_name=FEES, metric_type="llm_judge", eval_type="binary",
                     status="ok", value=False, passed=False))
        call_id = call.id
    issue = client.post(f"/api/v1/agents/{agent['id']}/loop/diagnose", json={"call_ids": [call_id]}).json()["issues"][-1]
    assert issue["cause"] == "refund_24h" and issue["metric_name"] == FEES
    assert client.post(f"/api/v1/agents/{agent['id']}/loop/fix", json={"issue_ids": [issue["id"]]}).status_code == 200
    assert client.post(f"/api/v1/agents/{agent['id']}/versions/2/test", json={}).json()["version"]["green"] is True
    assert client.post(f"/api/v1/agents/{agent['id']}/versions/2/uat", json={}).json()["version"]["uat_status"] == "passed"
    assert client.post(f"/api/v1/agents/{agent['id']}/versions/2/deploy", json={}).status_code == 200
    STATE["diagnose_calls"].clear()
    return project_id, agent["id"], call_id, issue, ids


def confirm(client, agent_id):
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/confirm", json={}).status_code == 200
    run = wait(lambda: (c := version(client, agent_id)["test"].get("confirm") or {}).get("status") not in (None, "running") and c)
    assert run["status"] == "done", run
    return run


def issue_row(client, agent_id, issue_id):
    return next(i for i in client.get(f"/api/v1/agents/{agent_id}/loop").json()["issues"] if i["id"] == issue_id)


# stored as simulation, scored fairly


def test_replayed_checks_are_simulations_without_timing_or_tool_verdicts_and_the_fix_verifies(client):
    STATE["check_fails"] = {LATENCY, TOOLS}  # what the made-up clock and the stand-in tools would have scored
    _, agent_id, source, issue, ids = released_agent(client)
    run = confirm(client, agent_id)
    assert len(run["call_ids"]) == 3

    for call_id in run["call_ids"]:
        call = client.get(f"/api/v1/calls/{call_id}").json()
        assert call["environment"] == "simulation"
        assert call["metadata"]["replayed_from"] == source and call["metadata"]["check"] is True
        assert call["latency"] == {}  # no timing invented from the replay's clock
        by_name = {s["metric_name"]: s for s in call["scores"]}
        assert by_name[LATENCY]["status"] == "not_applicable" and by_name[LATENCY]["passed"] is None
        assert by_name[TOOLS]["status"] == "not_applicable" and by_name[TOOLS]["passed"] is None
        assert "replay" in by_name[LATENCY]["explanation"].lower()
        assert by_name[FEES]["passed"] is True and call["success"] is True
    # timing and tool metrics were never run on a replayed check
    assert not [name for name, check in STATE["run"] if check and name in (LATENCY, TOOLS)]
    assert issue_row(client, agent_id, issue["id"])["status"] == "verified"


def test_check_replays_stay_out_of_production_counts(client):
    STATE["check_fails"] = {POLITE}  # the checks fail a metric that is not the issue's: they still must not count
    project_id, agent_id, source, issue, ids = released_agent(client)
    run = confirm(client, agent_id)
    checks = set(run["call_ids"])

    production = client.get("/api/v1/calls", params={"agent_id": agent_id, "environment": "production"}).json()
    assert [c["id"] for c in production] == [source]
    simulated = client.get("/api/v1/calls", params={"agent_id": agent_id, "environment": "simulation"}).json()
    assert {c["id"] for c in simulated} == checks

    copy_to_clickhouse(project_id)
    monitor = client.get("/api/v1/monitor", params={"agent_id": agent_id}).json()
    assert monitor["totals"]["calls"] == 1 and monitor["totals"]["failed"] == 1

    stats = next(a for a in client.get("/api/v1/agents").json() if a["id"] == agent_id)
    assert stats["conversation_count"] == 1 and stats["failed_count"] == 1

    polite = next(m for m in client.get("/api/v1/metrics").json() if m["id"] == ids[POLITE])
    assert polite["stats"]["evaluations"] == 0  # only the check calls were scored on it

    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert not checks & {c["id"] for c in loop["failing"]}  # failed checks are not production failures to diagnose
    summary = client.get("/api/v1/loop/summary", params={"agent_id": agent_id}).json()["issues"]
    assert summary["scored"] == 1 and summary["flagged"] == 1 and summary["unanalyzed"] == 0
    # the issue's own metric passed on every check: closed, whatever else the checks failed
    assert issue_row(client, agent_id, issue["id"])["status"] == "verified"


def test_a_test_conversation_moves_no_issue_alert_or_count(client):
    """A test suite's conversation is environment `test`: scored on request, and judged by nothing in production."""
    project_id, agent_id, source, issue, ids = released_agent(client)
    alert = client.post("/api/v1/alerts", json={"metric_id": ids[FEES], "agent_id": agent_id, "threshold": 1, "min_evaluations": 1}).json()

    def seen():
        copy_to_clickhouse(project_id)
        stats = next(a for a in client.get("/api/v1/agents").json() if a["id"] == agent_id)
        rule = next(r for r in client.get("/api/v1/alerts").json() if r["id"] == alert["id"])
        overview = client.get("/api/v1/overview/voice", params={"agent_id": agent_id}).json()
        return {"monitor": client.get("/api/v1/monitor", params={"agent_id": agent_id}).json()["totals"],
                "overview": {k: v for k, v in overview.items() if k != "range"},  # it ends now
                "agent": (stats["conversation_count"], stats["failed_count"]),
                "alert": rule, "issue": issue_row(client, agent_id, issue["id"]),
                "loop": client.get("/api/v1/loop/summary", params={"agent_id": agent_id}).json()["issues"]}

    before = seen()
    STATE["live_fails"] = {FEES, POLITE}
    made = []
    for i in range(3):
        rec = {"external_id": f"test-{secrets.token_hex(4)}-{i}", "transcript": TRANSCRIPT, "duration_s": 6, "call_started_at": utcnow()}
        with session_scope() as db:
            made.append(ingest._upsert(db, project_id, agent_id, "api", rec, environment=CallEnvironment.TEST).id)
        asyncio.run(scoring.score_now(made[-1]))
    for call_id in made:
        call = client.get(f"/api/v1/calls/{call_id}").json()
        assert call["environment"] == "test" and call["success"] is False
    assert seen() == before
    assert STATE["diagnose_calls"] == []
    assert [c["id"] for c in client.get("/api/v1/calls", params={"agent_id": agent_id, "environment": "production"}).json()] == [source]


def test_a_voice_check_call_is_a_simulation_but_scored_on_every_metric(client, monkeypatch):
    """A check call placed to the production agent has real timing and tools: every metric runs, but it is not customer traffic."""
    from app import voicesim
    from app.services import recording as recording_service

    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Voice {secrets.token_hex(3)}", "provider": "elevenlabs", "description": "x"}).json()
    with session_scope() as db:
        from app.models import Agent, SimRun

        db.get(Agent, agent["id"]).provider_config = {"agent_id": "prod_agent", "eval_scope": "agent"}
        metric(db, project_id, agent["id"], FEES)
        metric(db, project_id, agent["id"], LATENCY, type="custom_code", eval_type="numeric", builtin_key="response_latency", code="_result = 1",
               pass_condition={"op": "<=", "value": 2500})
        sim = SimRun(project_id=project_id, agent_id=agent["id"], environment="production", purpose="confirm", version_number=2, scenario="s", variables={})
        db.add(sim)
        db.flush()
        sim_id = sim.id

    async def place_call(*_a, **_k):
        return {"conversation_id": f"conv_{secrets.token_hex(4)}"}

    async def wait_for_conversation(_c, conversation_id, _log=None):
        return {"conversation_id": conversation_id, "agent_id": "prod_agent", "status": "done", "metadata": {"call_duration_secs": 5},
                "transcript": [{"role": "agent", "message": "Hello.", "time_in_call_secs": 0}, {"role": "user", "message": "Refund?", "time_in_call_secs": 2}]}

    async def nothing(*_a, **_k):
        return None

    from types import SimpleNamespace

    from app import stack

    monkeypatch.setattr(voicesim, "place_call", place_call)
    monkeypatch.setattr(voicesim, "wait_for_conversation", wait_for_conversation)
    monkeypatch.setattr(recording_service, "_fetch_recording", nothing)
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: SimpleNamespace(value="k"))
    import asyncio

    call_id = asyncio.run(sim_jobs.run_sim(sim_id))
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        assert call.environment == "simulation"
        names = {s.metric_name: s.status for s in db.query(Score).filter(Score.call_log_id == call_id)}
    assert names == {FEES: "ok", LATENCY: "ok"}


def test_a_manual_test_call_to_production_stays_a_production_conversation(client):
    """Only the loop's check calls are simulations; a person's test call to production counts, as the page says."""
    from app.services.sim_jobs import _call_environment

    assert _call_environment("production", "manual") == "production"
    assert _call_environment("production", "confirm") == "simulation"
    assert _call_environment("uat", "uat") == "uat"


# reopen only on the same cause


def test_a_check_failing_the_issues_metric_for_another_reason_opens_a_new_issue(client):
    STATE["check_fails"] = {FEES}
    _, agent_id, _, issue, ids = released_agent(client)
    STATE["cause"] = "card_block_timeline"  # the check fails the same metric, but for a different mistake
    run = confirm(client, agent_id)

    assert sorted(c for c, _ in STATE["diagnose_calls"]) == sorted(run["call_ids"])
    assert all(metrics == [FEES] for _, metrics in STATE["diagnose_calls"])
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    old = next(i for i in loop["issues"] if i["id"] == issue["id"])
    assert old["status"] == "fixed" and (old["reopened"] or 0) == 0
    new = next(i for i in loop["issues"] if i["cause"] == "card_block_timeline")
    assert new["status"] == "open" and new["metric_name"] == FEES
    assert {e["call_id"] for e in new["evidence"]} == set(run["call_ids"])
    # judged elsewhere, they are neither passes nor fails of the fixed issue
    assert old["live"]["failed"] == 0 and old["live"]["passed"] == 0
    # nothing is diagnosed twice
    client.get(f"/api/v1/agents/{agent_id}/loop")
    assert len(STATE["diagnose_calls"]) == 3


def test_a_check_failing_for_the_same_reason_reopens_the_issue(client):
    STATE["check_fails"] = {FEES}
    _, agent_id, _, issue, _ = released_agent(client)
    run = confirm(client, agent_id)
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "open" and row["reopened"] == 1
    assert set(run["call_ids"]) <= {e["call_id"] for e in row["evidence"]}


def test_when_diagnosis_cannot_run_a_failure_still_reopens(client):
    STATE["check_fails"] = {FEES}
    _, agent_id, _, issue, _ = released_agent(client)
    STATE["diagnose_error"] = True
    confirm(client, agent_id)
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "open" and row["reopened"] == 1


def test_a_live_production_failure_on_another_cause_does_not_reopen(client):
    """The same rule for customer conversations that arrive after the release: diagnosed on arrival."""
    STATE["live_fails"] = {FEES}
    project_id, agent_id, _, issue, _ = released_agent(client)
    STATE["cause"] = "wrong_branch_hours"
    r = client.post("/api/v1/calls/add", data={"transcript": '[{"role": "caller", "content": "Refund?"}, {"role": "agent", "content": "within a week"}]',
                                               "agent_id": str(agent_id), "external_id": f"live-{secrets.token_hex(4)}"})
    assert r.status_code == 200, r.text
    call_id = r.json()["id"]
    wait(lambda: any(c == call_id for c, _ in STATE["diagnose_calls"]))
    wait(lambda: any(i["cause"] == "wrong_branch_hours" for i in client.get(f"/api/v1/agents/{agent_id}/loop").json()["issues"]))
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "fixed" and (row["reopened"] or 0) == 0


def test_an_undiagnosed_failure_holds_the_issue_open_to_verification(client):
    """A failure nobody has diagnosed yet neither reopens nor lets the issue close."""
    project_id, agent_id, _, issue, ids = released_agent(client)
    with session_scope() as db:
        for passed in (True, True, True, False):
            call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"x-{secrets.token_hex(4)}", status="completed",
                           success=passed, transcript=TRANSCRIPT, duration_s=6, call_started_at=utcnow() + timedelta(seconds=2))
            db.add(call)
            db.flush()
            db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=ids[FEES], metric_name=FEES, metric_type="llm_judge", eval_type="binary",
                         status="ok", value=passed, passed=passed))
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "fixed" and row["live"]["passed"] == 3 and len(row["live"]["pending"]) == 1
    assert "waiting for diagnosis" in row["note"]
    # Diagnose finds another cause in it: that becomes its own issue, and the released fix closes on its three passes
    STATE["cause"] = "skipped_greeting"
    loop = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": row["live"]["pending"]}).json()
    assert any(i["cause"] == "skipped_greeting" and i["status"] == "open" for i in loop["issues"])
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "verified" and (row["reopened"] or 0) == 0


def test_mark_simulated_calls_marks_old_check_calls_and_clears_their_timing_and_tool_verdicts(client):
    from app.simulation import mark_simulated_calls

    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Old {secrets.token_hex(3)}", "provider": "vapi", "description": "x"}).json()
    with session_scope() as db:
        lat = metric(db, project_id, agent["id"], LATENCY, type="custom_code", eval_type="numeric", builtin_key="response_latency", code="_result = 1",
                     pass_condition={"op": "<=", "value": 2500})
        fees = metric(db, project_id, agent["id"], FEES)

        def add(meta, environment=None, scores=()):
            c = CallLog(project_id=project_id, agent_id=agent["id"], source="api", external_id=f"o-{secrets.token_hex(4)}", status="completed",
                        success=not any(p is False for _, _, p in scores), transcript=TRANSCRIPT, call_metadata=meta, environment=environment,
                        latency={"turn_ms": [3000]})
            db.add(c)
            db.flush()
            for mid, name, passed in scores:
                db.add(Score(project_id=project_id, call_log_id=c.id, metric_id=mid, metric_name=name, metric_type="custom_code", eval_type="binary",
                             status="ok", value=passed, passed=passed))
            return c.id

        replay = add({"check": True, "simulated": True, "replayed_from": 1, "prompt_version": 4}, scores=[(lat, LATENCY, False), (fees, FEES, True)])
        voice_check = add({"simulated": True, "purpose": "confirm", "sim_id": 9})
        manual = add({"simulated": True, "purpose": "manual", "sim_id": 10})
        uat = add({"simulated": True, "purpose": "uat"}, environment="uat")
        customer = add({})
        cheque = add({"check": True, "payment": "cheque"})  # a customer's own field, not the platform's
    with session_scope() as db:
        dry = mark_simulated_calls(db, dry_run=True)
        assert db.get(CallLog, replay).environment == "unknown"  # a dry run writes nothing
    assert dry[project_id] == {"calls": 2, "replays": 1, "scores_cleared": 1}
    with session_scope() as db:
        done = mark_simulated_calls(db)
    assert done[project_id] == dry[project_id]
    with session_scope() as db:
        assert [db.get(CallLog, i).environment for i in (replay, voice_check, manual, uat, customer, cheque)] == ["simulation", "simulation", "unknown", "uat", "unknown", "unknown"]
        r = db.get(CallLog, replay)
        assert r.success is True and r.latency == {}
        s = db.query(Score).filter(Score.call_log_id == replay, Score.metric_id == lat).one()
        assert s.status == "not_applicable" and s.passed is None
    with session_scope() as db:
        assert mark_simulated_calls(db).get(project_id) is None  # idempotent: nothing left to do


def seeded(project_id, agent_id, metric_id, passed, *, age_minutes=0, started=None):
    """A conversation after the release, scored on the issue's metric, stored straight in the database (not diagnosed).
    `age_minutes`: how long ago it arrived and was scored."""
    with session_scope() as db:
        call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"s-{secrets.token_hex(4)}", status="completed",
                       success=passed, transcript=TRANSCRIPT, duration_s=6, call_started_at=started or utcnow() + timedelta(seconds=2))
        if age_minutes:
            call.created_at = utcnow() - timedelta(minutes=age_minutes)
        db.add(call)
        db.flush()
        score = Score(project_id=project_id, call_log_id=call.id, metric_id=metric_id, metric_name=FEES, metric_type="llm_judge", eval_type="binary",
                      status="ok", value=passed, passed=passed)
        if age_minutes:
            score.created_at = utcnow() - timedelta(minutes=age_minutes)
        db.add(score)
        return call.id


def test_diagnosis_with_no_finding_reopens_the_issue(client):
    """An empty diagnosis is not another cause: the fix did not hold."""
    STATE["check_fails"] = {FEES}
    _, agent_id, _, issue, _ = released_agent(client)
    STATE["no_findings"] = True
    run = confirm(client, agent_id)
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "open" and row["reopened"] == 1
    # every check call that failed the issue's metric is cited, not only the first
    notes = {e["call_id"]: e["note"] for e in row["evidence"]}
    assert all("no other cause" in notes[c] for c in run["call_ids"])


def test_score_again_on_a_replayed_check_skips_timing_and_tools_and_follows_the_loop(client):
    STATE["check_fails"] = {LATENCY, TOOLS}
    _, agent_id, _, issue, ids = released_agent(client)
    run = confirm(client, agent_id)
    call_id = run["call_ids"][0]
    again = score_again(client, call_id)
    by_name = {s["metric_name"]: s["status"] for s in again["scores"]}
    assert by_name[LATENCY] == "not_applicable" and by_name[TOOLS] == "not_applicable" and again["success"] is True
    only = score_again(client, call_id, metric_ids=[ids[LATENCY]])
    assert {s["metric_name"]: s["status"] for s in only["scores"]}[LATENCY] == "not_applicable" and only["success"] is True


def test_score_again_diagnoses_a_new_failure_against_the_released_issue(client):
    project_id, agent_id, _, issue, ids = released_agent(client)
    call_id = seeded(project_id, agent_id, ids[FEES], True)
    STATE["live_fails"] = {FEES}  # scored again, it now fails; diagnosis finds the issue's own cause
    score_again(client, call_id)
    assert [c for c, _ in STATE["diagnose_calls"]] == [call_id]
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "open" and row["reopened"] == 1


def test_a_stale_undiagnosed_failure_counts_against_the_issue(client):
    project_id, agent_id, _, issue, ids = released_agent(client)
    seeded(project_id, agent_id, ids[FEES], False, age_minutes=30)
    loop_stages.sweep()
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "open" and row["reopened"] == 1


def test_the_recheck_button_diagnoses_waiting_failures(client, monkeypatch):
    from app import issue_merge

    merged = []

    async def consolidate(db, agent, llm):
        merged.append(agent.id)
        return 0

    project_id, agent_id, _, issue, ids = released_agent(client)
    monkeypatch.setattr(issue_merge, "consolidate", consolidate)
    waiting = seeded(project_id, agent_id, ids[FEES], False)
    assert issue_row(client, agent_id, issue["id"])["live"]["pending"] == [waiting]
    STATE["cause"] = "card_block_timeline"
    assert client.post(f"/api/v1/agents/{agent_id}/loop/recheck", json={}).json() == {"diagnosed": 1, "remaining": 0}
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    old = next(i for i in loop["issues"] if i["id"] == issue["id"])
    assert old["status"] == "fixed" and old["live"]["pending"] == [] and old["live"]["unrelated"] == [waiting]
    assert any(i["cause"] == "card_block_timeline" for i in loop["issues"])
    assert merged == [agent_id]  # new issues are folded into duplicates, as Diagnose does


def test_scoring_still_moves_the_loop_and_alerts_when_recheck_fails(client, monkeypatch):
    from app.services import alerts as alert_service
    from app.services import scoring
    from app.services import alerts as alert_service
    from app.services import scoring

    advanced, alerted = [], []
    real_advance = loop_stages.advance

    async def boom(*_a, **_k):
        raise RuntimeError("recheck crashed")

    def alerts(project_id):
        alerted.append(project_id)

    def advance(db, agent_id):
        advanced.append(agent_id)
        return real_advance(db, agent_id)

    monkeypatch.setattr(loop_stages, "recheck", boom)
    monkeypatch.setattr(loop_stages, "advance", advance)
    monkeypatch.setattr(alert_service, "evaluate", alerts)
    project_id, agent_id, _, _, ids = released_agent(client)
    call_id = seeded(project_id, agent_id, ids[FEES], True)
    import asyncio

    asyncio.run(scoring.run(call_id))
    idle()
    assert advanced[-1] == agent_id and alerted == [project_id]


def all_builtins() -> dict:
    import importlib

    out = {}
    for name in ("app.eval.builtin", "app.eval.library", "app.eval.library_india", "app.eval.library_rbi", "app.eval.library_qa"):
        for value in vars(importlib.import_module(name)).values():
            if isinstance(value, list):
                out.update({d["builtin_key"]: d for d in value if isinstance(d, dict) and d.get("builtin_key")})
    return out


def test_only_timing_and_tool_result_metrics_are_skipped_on_replays():
    from app.simulation import live_only

    builtins = all_builtins()
    skipped = {k for k, d in builtins.items() if live_only(d)}
    assert skipped == {"response_latency", "latency_p95", "longest_wait", "turn_timing_recorded", "no_long_silences", "rbi_calling_hours", "tool_call_success"}
    # replays can judge tool choices and arguments, turn-taking and hand-offs
    for kept in ("tool_arguments_match", "issue_resolved", "unsupported_claims", "no_duplicate_tool_calls", "handled_without_handoff", "agent_always_responded",
                 "conversation_length", "agent_share_of_talking", "call_ended_cleanly", "holds_announced"):
        assert kept in builtins and not live_only(builtins[kept]), kept


def test_custom_metrics_are_classified_by_what_they_read():
    from app.simulation import live_only

    assert live_only({"type": "custom_code", "code": "_result = max((data.get('latency') or {}).get('turn_ms') or [0])"})
    assert live_only({"type": "custom_code", "code": "_result = data['call_duration'] < 300"})
    assert live_only({"type": "custom_code", "code": "_result = data.get('call_started_at', '')[11:13] < '19'"})
    assert live_only({"type": "llm_judge", "prompt": "Was the wait reasonable? {{latency}}"})
    assert live_only({"type": "custom_code", "code": "_result = all(not c.get('is_error') for c in data.get('tool_calls') or [])"})
    # tool choices and arguments, transcript timestamps for evidence, talk stats: all judgeable on a replay
    assert not live_only({"type": "custom_code", "code": "_result = len({c.get('name') for c in data.get('tool_calls') or []}) <= 3"})
    assert not live_only({"type": "llm_judge", "prompt": "Did the agent call the right tool with the right account? {{tool_calls}}"})
    assert not live_only({"type": "custom_code", "code": "_evidence = [t.get('start_time') for t in data['transcript_json']]\n_result = True"})
    assert not live_only({"type": "custom_code", "code": "_result = (data.get('stats') or {}).get('agent_turns', 0) > 1"})


def test_score_again_while_diagnosis_runs_gives_one_outcome(client):
    """Released 1 h ago; a 30-minute-old call that passed fails on Score again; diagnosis is slow and finds another cause,
    and the loop is read meanwhile. Exactly one outcome: a new issue for the other cause, not a reopen as well."""
    project_id, agent_id, source, issue, ids = released_agent(client)
    with session_scope() as db:
        from app.models import AgentVersion

        db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id, AgentVersion.number == 2).one().released_at = utcnow() - timedelta(hours=1)
        db.get(CallLog, source).call_started_at = utcnow() - timedelta(hours=2)  # the failure the fix was for came before it
    call_id = seeded(project_id, agent_id, ids[FEES], True, age_minutes=30, started=utcnow() - timedelta(minutes=30))
    STATE.update(live_fails={FEES}, cause="card_block_timeline", diagnose_started=threading.Event(), diagnose_release=threading.Event())
    done = []
    worker = threading.Thread(target=lambda: done.append(client.post(f"/api/v1/calls/{call_id}/evaluate", json={}).status_code))
    worker.start()
    try:
        assert STATE["diagnose_started"].wait(10)
        during = issue_row(client, agent_id, issue["id"])
        assert during["status"] == "fixed" and (during["reopened"] or 0) == 0  # in flight: not settled as stale
    finally:
        STATE["diagnose_release"].set()
        worker.join(15)
    assert done == [202]
    idle()
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    row = next(i for i in loop["issues"] if i["id"] == issue["id"])
    assert row["status"] == "fixed" and (row["reopened"] or 0) == 0 and row["live"]["unrelated"] == [call_id]
    assert [i["cause"] for i in loop["issues"] if call_id in {e["call_id"] for e in i["evidence"]}] == ["card_block_timeline"]


def test_a_fresh_result_on_an_old_call_is_not_stale(client):
    """Staleness counts from when the failing result was stored, not from when the call arrived."""
    project_id, agent_id, _, issue, ids = released_agent(client)
    call_id = seeded(project_id, agent_id, ids[FEES], False, started=utcnow() + timedelta(seconds=2))
    with session_scope() as db:
        db.get(CallLog, call_id).created_at = utcnow() - timedelta(hours=2)  # arrived long ago, scored just now
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "fixed" and row["live"]["pending"] == [call_id]


def test_a_metric_backfill_diagnoses_its_failures(client):
    project_id, agent_id, _, issue, ids = released_agent(client)
    call_id = seeded(project_id, agent_id, ids[FEES], True)
    STATE.update(live_fails={FEES}, cause="card_block_timeline")
    assert client.post(f"/api/v1/metrics/{ids[FEES]}/backfill", json={"calls": 5}).status_code == 200
    wait(lambda: any(i["cause"] == "card_block_timeline" for i in client.get(f"/api/v1/agents/{agent_id}/loop").json()["issues"]))
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "fixed" and call_id in row["live"]["unrelated"]


def test_the_recheck_endpoint_is_capped_and_one_at_a_time(client, monkeypatch):
    from app import loop_stages

    project_id, agent_id, _, issue, ids = released_agent(client)
    first, second = seeded(project_id, agent_id, ids[FEES], False), seeded(project_id, agent_id, ids[FEES], False)
    STATE["cause"] = "card_block_timeline"
    simulate_router._rechecking.add(agent_id)
    try:
        assert client.post(f"/api/v1/agents/{agent_id}/loop/recheck", json={}).status_code == 409
    finally:
        simulate_router._rechecking.discard(agent_id)
    monkeypatch.setattr(loop_stages, "RECHECK_LIMIT", 1)
    assert client.post(f"/api/v1/agents/{agent_id}/loop/recheck", json={}).json() == {"diagnosed": 1, "remaining": 1}
    assert [c for c, _ in STATE["diagnose_calls"]] == [first]
    assert client.post(f"/api/v1/agents/{agent_id}/loop/recheck", json={}).json() == {"diagnosed": 1, "remaining": 0}
    assert [c for c, _ in STATE["diagnose_calls"]] == [first, second]


def test_replayed_stand_in_tool_results_are_labelled_and_the_judge_is_told():
    from app.eval.judge import REPLAY_NOTE, build_judge_messages
    from app.simulation import STAND_IN_RESULT, label_stand_ins

    turns = label_stand_ins([tool_call("raise_dispute", {}, "t1", 1.0), tool_result(NOT_AVAILABLE, "t1", 1.5, "raise_dispute", is_error=True),
                             tool_result({"balance": 42000}, "t2", 2.0, "get_balance")])
    assert turns[1]["content"] == STAND_IN_RESULT and turns[1]["data"]["result"] == STAND_IN_RESULT
    assert turns[2]["data"]["result"] == {"balance": 42000}
    metric = {"name": "Issue resolved", "prompt": "Was it resolved?", "eval_type": "binary"}
    replay = build_judge_messages(metric, {"metadata": {"replayed_from": 7, "check": True}, "transcript": "x"})[1]["content"]
    live = build_judge_messages(metric, {"metadata": {}, "transcript": "x"})[1]["content"]
    assert REPLAY_NOTE in replay and REPLAY_NOTE not in live


def test_a_replayed_check_stores_labelled_stand_ins(client):
    _, agent_id, _, _, _ = released_agent(client)
    run = confirm(client, agent_id)
    from app.simulation import STAND_IN_RESULT

    transcript = client.get(f"/api/v1/calls/{run['call_ids'][0]}").json()["transcript"]
    assert [t["content"] for t in transcript if t["role"] == "tool_result"] == [STAND_IN_RESULT]


# with stale-scores: only results that count (phase 1 merge)


def switch(client, agent_id, metric_id, on):
    assert client.put(f"/api/v1/agents/{agent_id}/metrics/{metric_id}", json={"on": on}).status_code == 200


def test_diagnose_sends_no_result_of_a_metric_switched_off_for_the_agent(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent_id = client.post("/api/v1/agents", json={"name": f"Ravi {secrets.token_hex(3)}", "provider": "vapi", "description": "Card helpline."}).json()["id"]
    with session_scope() as db:
        from app.models import Agent

        row = db.get(Agent, agent_id)
        row.provider = "websocket"
        row.provider_config = {**(row.provider_config or {}), "eval_scope": "agent"}
        fees, polite = metric(db, project_id, agent_id, FEES), metric(db, project_id, agent_id, POLITE)
        call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"prod-{secrets.token_hex(4)}", status="completed",
                       success=False, transcript=TRANSCRIPT, duration_s=6)
        db.add(call)
        db.flush()
        for mid, name in ((fees, FEES), (polite, POLITE)):
            db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=mid, metric_name=name, metric_type="llm_judge", eval_type="binary",
                         status="ok", value=False, passed=False))
        call_id = call.id
    switch(client, agent_id, polite, False)  # its failing result is kept, but no longer counts
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]})
    assert STATE["diagnose_calls"] == [(call_id, [FEES])]


def test_results_of_a_metric_switched_off_for_the_agent_neither_close_nor_reopen_a_released_issue(client):
    project_id, agent_id, _, issue, ids = released_agent(client)
    switch(client, agent_id, ids[FEES], False)
    for _ in range(3):
        seeded(project_id, agent_id, ids[FEES], True)
    failing = seeded(project_id, agent_id, ids[FEES], False, age_minutes=30)  # old enough to settle against the issue, if it counted
    loop_stages.sweep()
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "fixed" and row["reopened"] == 0
    assert row["live"]["passed"] == 0 and row["live"]["pending"] == [] and row["live"]["failing"] == []
    assert client.post(f"/api/v1/agents/{agent_id}/loop/recheck", json={}).json() == {"diagnosed": 0, "remaining": 0}
    assert STATE["diagnose_calls"] == []
    # switched back on, the kept results count again: the old failure settles against the issue
    switch(client, agent_id, ids[FEES], True)
    loop_stages.sweep()
    row = issue_row(client, agent_id, issue["id"])
    assert row["status"] == "open" and row["reopened"] == 1 and failing in {e["call_id"] for e in row["evidence"]}


def test_rescore_skips_check_calls_made_by_the_confirm_replay(client):
    project_id, agent_id, source, issue, ids = released_agent(client)
    run = confirm(client, agent_id)
    with session_scope() as db:
        assert {db.get(CallLog, c).environment for c in run["call_ids"]} == {"simulation"}
    STATE["run"].clear()
    queued = client.post(f"/api/v1/metrics/{ids[POLITE]}/backfill", json={"calls": 50}).json()["queued"]
    assert queued["calls"] == 1  # the production conversation only
    wait(lambda: (POLITE, False) in STATE["run"])
    time.sleep(0.2)
    assert [r for r in STATE["run"] if r[1]] == []  # no check call was scored again


def test_find_issues_leaves_check_calls_to_the_recheck(client):
    STATE["check_fails"] = {FEES}
    _, agent_id, source, issue, _ = released_agent(client)
    run = confirm(client, agent_id)  # the issue reopens on the failing checks
    assert issue_row(client, agent_id, issue["id"])["status"] == "open"
    STATE["diagnose_calls"].clear()
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    assert not {c for c, _ in STATE["diagnose_calls"]} & set(run["call_ids"])


def test_the_judge_is_told_a_replayed_check_is_not_a_production_call():
    from app.eval.judge import build_judge_messages

    metric = {"name": "Polite", "prompt": "Was the agent polite?", "eval_type": "binary"}
    replay = build_judge_messages(metric, {"metadata": {"replayed_from": 7, "check": True}, "transcript": "x", "mode": "text"})[1]["content"]
    live = build_judge_messages(metric, {"metadata": {}, "transcript": "x", "mode": "voice"})[1]["content"]
    assert "- Call type: replayed check conversation (text)" in replay and "production call" not in replay
    assert "- Call type: production call (voice)" in live  # unchanged for live calls


def remove(model, row_id):
    """What DELETE does to the row, from inside a stub that already runs on the app's event loop."""
    with session_scope() as db:
        db.delete(db.get(model, row_id))


def diagnosing_deletes(monkeypatch, model, row_id):
    """The first diagnosis of a batch finds the row deleted by somebody else meanwhile."""
    stub, left = fixer.diagnose, [row_id]

    async def diagnose(*args, **kwargs):
        if left:
            remove(model, left.pop())
        return await stub(*args, **kwargs)

    monkeypatch.setattr(fixer, "diagnose", diagnose)


def test_a_conversation_deleted_during_diagnosis_does_not_lose_the_others_results(client, monkeypatch):
    project_id, agent_id, _, issue, ids = released_agent(client)
    kept, deleted, also_kept = [seeded(project_id, agent_id, ids[FEES], False) for _ in range(3)]
    diagnosing_deletes(monkeypatch, CallLog, deleted)
    assert asyncio.run(loop_stages.recheck(agent_id)) == 3
    with session_scope() as db:
        assert db.get(CallLog, deleted) is None
        for call_id in (kept, also_kept):
            assert str(issue["id"]) in db.get(CallLog, call_id).call_metadata["loop_recheck"]
    assert issue_row(client, agent_id, issue["id"])["status"] == "open"


def test_an_agent_deleted_during_diagnosis_ends_the_recheck_quietly(client, monkeypatch):
    project_id, agent_id, _, _, ids = released_agent(client)
    seeded(project_id, agent_id, ids[FEES], False)
    STATE["cause"] = "another_cause"  # filed as an issue of its own, which needs the agent
    diagnosing_deletes(monkeypatch, Agent, agent_id)
    asyncio.run(loop_stages.recheck(agent_id))
    with session_scope() as db:
        assert db.get(Agent, agent_id) is None


def scoring_deletes(monkeypatch, error=None):
    """The conversation is deleted while its metrics run; then scoring ends, or fails with `error`."""
    score_all = engine.score_all

    async def deleted_meanwhile(metrics, data, resolver, on_result=None):
        results = await score_all(metrics, data, resolver, on_result)
        remove(CallLog, STATE["call_id"])
        if error:
            raise error
        return results

    monkeypatch.setattr(engine, "score_all", deleted_meanwhile)


def test_score_again_on_a_conversation_deleted_meanwhile_says_it_is_gone(client, monkeypatch):
    project_id, agent_id, _, _, ids = released_agent(client)
    STATE["call_id"] = call_id = seeded(project_id, agent_id, ids[FEES], True)
    scoring_deletes(monkeypatch)
    assert client.post(f"/api/v1/calls/{call_id}/evaluate", json={}).status_code == 202
    idle()
    r = client.get(f"/api/v1/calls/{call_id}")
    assert r.status_code == 404 and str(call_id) in r.json()["detail"]


def test_score_again_on_a_replayed_check_deleted_meanwhile_says_it_is_gone(client, monkeypatch):
    _, agent_id, _, _, _ = released_agent(client)
    STATE["call_id"] = call_id = confirm(client, agent_id)["call_ids"][0]
    scoring_deletes(monkeypatch)
    assert client.post(f"/api/v1/calls/{call_id}/evaluate", json={}).status_code == 202
    idle()
    r = client.get(f"/api/v1/calls/{call_id}")
    assert r.status_code == 404 and str(call_id) in r.json()["detail"]


def test_a_scoring_failure_on_a_deleted_conversation_keeps_its_own_error(client, monkeypatch):
    project_id, agent_id, _, _, ids = released_agent(client)
    STATE["call_id"] = seeded(project_id, agent_id, ids[FEES], True)
    scoring_deletes(monkeypatch, RuntimeError("provider down"))
    with pytest.raises(RuntimeError, match="provider down"):
        asyncio.run(engine.evaluate_call(STATE["call_id"]))
