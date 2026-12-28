# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""An errored metric result (the judge failed) is not scored: never a pass, never a fail.

A conversation fails when a Deciding metric failed; otherwise it is incomplete when a Deciding metric errored or has no
result; it passes only when a Deciding metric passed and none is unknown."""
import asyncio
import secrets
from datetime import datetime, timezone

import pytest
from app.db import session_scope
from app.eval import engine
from app.eval.judge import Verdict
from app.eval.verdict import call_outcome, outcome_label
from app.services.scores import recompute_errored_outcomes
from app.main import app
from app.models import CallLog, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in

TRANSCRIPT = [{"role": "agent", "content": "Hello, how can I help?", "start_time": 0, "end_time": 2},
              {"role": "caller", "content": "Just checking my balance.", "start_time": 3, "end_time": 5}]


def ok(passed, metric_id=1):
    return {"metric_id": metric_id, "eval_type": "binary", "status": "ok", "passed": passed}


def err(metric_id=2, eval_type="binary"):
    return {"metric_id": metric_id, "eval_type": eval_type, "status": "error", "passed": None}


def test_outcome_rules():
    decide = {1, 2, 3}
    assert call_outcome([ok(True), ok(True, 2), ok(True, 3)], decide) == (True, 0)
    assert call_outcome([ok(True), err()], {1, 2}) == (None, 1)                # incomplete, not passed
    assert call_outcome([ok(True), err(), err(3)], decide) == (None, 2)
    assert call_outcome([ok(False), err()], {1, 2}) == (False, 1)              # a scored fail still fails
    assert call_outcome([err()], {2}) == (None, 1)
    assert call_outcome([ok(True)], {1, 2}) == (None, 1)                       # a Deciding metric with no result at all
    assert call_outcome([], {1}) == (None, 0)                                  # nothing has scored it: not scored
    assert call_outcome([ok(False), ok(True, 2)], {2}) == (True, 0)            # only a Deciding metric decides
    assert call_outcome([ok(True, 5), err()], set()) == (None, 0)
    assert call_outcome([ok(True), {"metric_id": 6, "status": "not_applicable", "passed": None}], {1, 6}) == (True, 0)
    assert call_outcome([ok(False, None)], set()) == (False, 0)                # an expert's review decides too
    assert [outcome_label(*o) for o in [(True, 0), (False, 2), (None, 1), (None, 0)]] == ["passed", "failed", "incomplete", None]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Judge errors")  # a project of its own: the monitor totals below count only these calls
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def _setup(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent_id = client.post("/api/v1/agents", json={"name": f"Judge errors {secrets.token_hex(3)}", "provider": "vapi", "description": "Support agent."}).json()["id"]
    with session_scope() as db:
        metrics = []
        for name in ("Greeted", "Resolved"):
            m = Metric(project_id=project_id, agent_id=agent_id, name=f"{name} {secrets.token_hex(3)}", slug=f"je_{secrets.token_hex(4)}",
                       type="llm_judge", eval_type="binary", prompt=f"{name}?", pass_condition={"op": "==", "value": True}, role="deciding")
            db.add(m)
            db.flush()
            metrics.append(m.id)
        call = CallLog(project_id=project_id, agent_id=agent_id, source="api", external_id=f"je-{secrets.token_hex(4)}", status="received",
                       transcript=TRANSCRIPT, duration_s=5, call_started_at=datetime.now(timezone.utc))
        db.add(call)
        db.flush()
        return project_id, agent_id, metrics, call.id


def _judge_with(outcomes: dict):
    """A judge that answers each metric id with True/False, or fails like an unreachable model (None)."""
    async def fake(_llm, metric, _data, *, data_class):
        value = outcomes[metric["id"]]
        if value is None:
            return Verdict(status="error", explanation="Judge failed: custom_openai/claude-sonnet-5-5 failed: Connection error")
        return Verdict(value=value, explanation="ok")
    return fake


def test_errored_judge_is_incomplete_everywhere(client, monkeypatch):
    _, agent_id, (greeted, resolved), call_id = _setup(client)

    monkeypatch.setattr(engine, "judge", _judge_with({greeted: True, resolved: None}))
    assert asyncio.run(engine.evaluate_call(call_id, [greeted, resolved])) is None
    call = client.get(f"/api/v1/calls/{call_id}").json()
    assert call["success"] is None and call["unscored"] == 1 and call["status"] == "completed"
    assert {s["metric_id"]: s["status"] for s in call["scores"]} == {greeted: "ok", resolved: "error"}

    ids = lambda success: [c["id"] for c in client.get("/api/v1/calls", params={"agent_id": agent_id, "success": success}).json()]  # noqa: E731
    assert ids("incomplete") == [call_id] and ids("true") == [] and ids("false") == [] and ids("none") == []

    totals = client.get("/api/v1/monitor", params={"agent_id": agent_id}).json()["totals"]
    assert totals["incomplete"] == 1 and totals["scored"] == 0 and totals["passed"] == 0 and totals["pass_rate"] is None
    assert totals["judge_errors"] == 1
    per = {m["metric_id"]: m for m in client.get("/api/v1/monitor", params={"agent_id": agent_id}).json()["metrics"]}
    assert per[resolved]["errors"] == 1 and per[resolved]["evaluations"] == 0 and per[resolved]["pass_rate"] is None
    agent = client.get(f"/api/v1/agents/{agent_id}").json()
    assert agent["incomplete_count"] == 1 and agent["conversation_pass_rate"] is None

    # an alert on the errored metric neither breaches nor reads healthy; it reports the errors
    alert = client.post("/api/v1/alerts", json={"metric_id": resolved, "agent_id": agent_id, "threshold": 0.9, "min_evaluations": 1}).json()
    assert alert["status"] == "no_data" and alert["current"] == {"pass_rate": None, "rate_low": 0.0, "rate_high": 1.0, "evaluations": 0, "errors": 1}

    # a scored failure still fails the conversation, whatever else errored
    monkeypatch.setattr(engine, "judge", _judge_with({greeted: False, resolved: None}))
    assert asyncio.run(engine.evaluate_call(call_id, [greeted])) is False
    call = client.get(f"/api/v1/calls/{call_id}").json()
    assert call["success"] is False and call["unscored"] == 1

    # once the judge is back, scoring again decides it
    monkeypatch.setattr(engine, "judge", _judge_with({greeted: True, resolved: True}))
    assert asyncio.run(engine.evaluate_call(call_id, [greeted, resolved])) is True
    call = client.get(f"/api/v1/calls/{call_id}").json()
    assert call["success"] is True and call["unscored"] == 0
    assert client.get("/api/v1/alerts").json()[-1]["current"]["errors"] == 0


def test_recompute_fixes_conversations_stored_as_passed(client):
    """Rows scored before this rule stored success=True despite an errored result; the startup recompute corrects them."""
    project_id, _, (greeted, resolved), call_id = _setup(client)
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        call.status, call.success = "completed", True
        for mid, status, passed in ((greeted, "ok", True), (resolved, "error", None)):
            m = db.get(Metric, mid)
            db.add(Score(project_id=project_id, call_log_id=call_id, metric_id=mid, metric_name=m.name, metric_slug=m.slug,
                         eval_type="binary", status=status, value=passed, passed=passed, explanation="" if passed else "Judge failed: Connection error"))
    with session_scope() as db:
        assert recompute_errored_outcomes(db) >= 1
    with session_scope() as db:
        assert recompute_errored_outcomes(db) == 0  # idempotent
        call = db.get(CallLog, call_id)
        assert (call.success, call.unscored) == (None, 1)
