# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Stale scores: a conversation's verdict only counts results of
metrics that still apply to it, judged by their current pass rule. Expert (SME) reviews always count."""
import asyncio
import secrets

import pytest
from app.db import session_scope
from app.eval import engine
from app.main import app
from app.memory import SME_METRIC_NAME, SME_METRIC_SLUG, SME_METRIC_TYPE
from app.models import Agent, CallLog, Metric, Score
from fastapi.testclient import TestClient
from sqlalchemy import select
from both_stores import copy_to_clickhouse
from conftest import sign_in


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Stale {secrets.token_hex(4)}")  # a project of its own (with only the starter metrics, never scored here)
        yield c


def _pid(client) -> int:
    return client.get("/api/v1/auth/me").json()["project"]["id"]


def _metric(db, pid: int, name: str, *, agent_id=None, eval_type="binary", pass_condition=None) -> int:
    tag = secrets.token_hex(3)
    m = Metric(project_id=pid, agent_id=agent_id, name=f"{name} {tag}", slug=f"{name.lower()}_{tag}", type="custom_code", eval_type=eval_type,
               code="result = True", enabled=True, pass_condition=pass_condition or {}, role="deciding")
    db.add(m)
    db.flush()
    return m.id


def _call(db, pid: int, agent_id, results: list[tuple], metadata=None) -> int:
    """A scored conversation. results: (metric_id or None, value, passed[, metric_type])."""
    c = CallLog(project_id=pid, agent_id=agent_id, source="api", external_id=f"c-{secrets.token_hex(4)}", status="completed",
                transcript=[{"role": "agent", "content": "Hello"}], call_metadata=metadata or {})
    db.add(c)
    db.flush()
    for r in results:
        mid, value, passed = r[:3]
        mtype = r[3] if len(r) > 3 else "custom_code"
        m = db.get(Metric, mid) if mid else None
        db.add(Score(project_id=pid, call_log_id=c.id, metric_id=mid, metric_name=m.name if m else (SME_METRIC_NAME if mtype == SME_METRIC_TYPE else "Gone"),
                     metric_slug=m.slug if m else (SME_METRIC_SLUG if mtype == SME_METRIC_TYPE else "gone"), metric_type=mtype,
                     eval_type=m.eval_type if m else "binary", status="ok", value=value, passed=passed))
    db.flush()
    from app.services.scores import refresh_call_outcome
    refresh_call_outcome(db, c)
    return c.id


def _state(cid: int) -> tuple:
    with session_scope() as db:
        c = db.get(CallLog, cid)
        scores = {(s.metric_id, s.metric_type): s.passed for s in db.scalars(select(Score).where(Score.call_log_id == cid))}
        return c.success, scores


def _setup(client):
    pid = _pid(client)
    with session_scope() as db:
        a, b = Agent(project_id=pid, name="A", provider="mock"), Agent(project_id=pid, name="B", provider="mock")
        db.add_all([a, b])
        db.flush()
        good, bad = _metric(db, pid, "Good"), _metric(db, pid, "Bad")
        ca = _call(db, pid, a.id, [(good, True, True), (bad, False, False)])
        cb = _call(db, pid, b.id, [(good, True, True), (bad, False, False)])
        return pid, a.id, b.id, good, bad, ca, cb


# delete removes the scores and recomputes


def test_delete_metric_removes_its_scores_and_recomputes_verdicts_keeping_expert_reviews(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    with session_scope() as db:
        expert = _call(db, pid, a, [(good, True, True), (bad, False, False), (None, False, False, SME_METRIC_TYPE)])
    assert _state(ca)[0] is False
    r = client.delete(f"/api/v1/metrics/{bad}")
    assert r.status_code == 200
    for cid in (ca, cb):
        success, scores = _state(cid)
        assert success is True and set(scores) == {(good, "custom_code"), (bad, "custom_code")}  # kept (contract §8.2), not counted
        assert not _failed_list(client, cid)
    success, scores = _state(expert)
    assert success is False and (None, SME_METRIC_TYPE) in scores  # the expert's review still fails it


# switching off keeps results, stops counting them


def _failed_list(client, cid: int) -> list:
    rows = client.get("/api/v1/calls", params={"limit": 500}).json()
    rows = rows["items"] if isinstance(rows, dict) else rows
    return next(r for r in rows if r["id"] == cid).get("failed_metrics", [])


def test_switching_a_metric_off_for_one_agent_keeps_history_and_switching_on_restores_it(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    assert client.put(f"/api/v1/agents/{a}/metrics/{bad}", json={"on": False}).status_code == 200
    success, scores = _state(ca)
    assert success is True and scores[(bad, "custom_code")] is False  # kept, not counted
    assert not any("Bad" in n for n in _failed_list(client, ca))
    assert _state(cb)[0] is False  # still on for B
    assert client.get(f"/api/v1/metrics/{bad}").json()["stats"]["evaluations"] == 1  # B's result only
    assert client.put(f"/api/v1/agents/{a}/metrics/{bad}", json={"on": True}).status_code == 200
    assert _state(ca)[0] is False  # the old verdict is back, nothing re-scored


def test_switching_a_metric_off_for_the_project_and_back(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    assert client.patch(f"/api/v1/metrics/{bad}", json={"enabled": False}).status_code == 200
    assert _state(ca)[0] is True and _state(cb)[0] is True
    assert (bad, "custom_code") in _state(ca)[1]
    assert bad not in [m["metric_id"] for m in client.get("/api/v1/monitor").json()["metrics"]]
    assert client.patch(f"/api/v1/metrics/{bad}", json={"enabled": True}).status_code == 200
    assert _state(ca)[0] is False and _state(cb)[0] is False


def test_own_metrics_only_and_back(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    assert client.put(f"/api/v1/agents/{a}/metrics-scope", json={"own_only": True}).status_code == 200
    success, scores = _state(ca)
    assert success is None and len(scores) == 2  # nothing counts: not scored, but nothing deleted
    assert _state(cb)[0] is False
    assert client.put(f"/api/v1/agents/{a}/metrics-scope", json={"own_only": False}).status_code == 200
    assert _state(ca)[0] is False


def test_score_again_ignores_results_of_metrics_that_no_longer_apply(client, monkeypatch):
    pid, a, b, good, bad, ca, cb = _setup(client)
    with session_scope() as db:  # switched off without going through the API, as before this fix
        from app.models import AgentMetricOff
        db.add(AgentMetricOff(agent_id=a, metric_id=bad))

    async def fake(rules, data):  # code metrics of a wave go to the sandbox in one request
        return {key: {"result": True} for key in rules}

    monkeypatch.setattr(engine, "run_batch", fake)
    assert asyncio.run(engine.evaluate_call(ca)) is True
    assert (bad, "custom_code") in _state(ca)[1]  # not re-run, kept


def test_score_again_with_a_switched_off_metric_is_refused(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    client.put(f"/api/v1/agents/{a}/metrics/{bad}", json={"on": False})
    r = client.post(f"/api/v1/calls/{ca}/evaluate", json={"metric_ids": [bad]})
    assert r.status_code == 409 and "switched off" in r.json()["detail"]


# pass rule change


def test_changing_the_pass_rule_recomputes_passed_and_verdicts(client):
    pid = _pid(client)
    with session_scope() as db:
        rating = _metric(db, pid, "Rating", eval_type="score", pass_condition={"op": ">=", "value": 4})
        cid = _call(db, pid, None, [(rating, 3, False)])
    assert _state(cid)[0] is False
    assert client.patch(f"/api/v1/metrics/{rating}", json={"pass_condition": {"op": ">=", "value": 3}}).status_code == 200
    success, scores = _state(cid)
    assert success is True and scores[(rating, "custom_code")] is True


# narrowing "Applies to"


def test_narrowing_applies_to_and_widening_again(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    assert client.patch(f"/api/v1/metrics/{bad}", json={"agent_id": a}).status_code == 200
    assert _state(ca)[0] is False  # still A's metric
    success, scores = _state(cb)
    assert success is True and (bad, "custom_code") in scores
    assert client.patch(f"/api/v1/metrics/{bad}", json={"agent_id": None}).status_code == 200
    assert _state(cb)[0] is False


# one rule: SQL score_counts == engine.agent_metrics


def test_score_counts_matches_agent_metrics(client):
    from app.services.scores import score_counts
    from app.models import AgentMetricOff
    pid, a, b, good, bad, ca, cb = _setup(client)
    with session_scope() as db:
        own_b = _metric(db, pid, "OwnB", agent_id=b)
        off = _metric(db, pid, "Off")
        db.get(Metric, off).enabled = False
        db.add(AgentMetricOff(agent_id=a, metric_id=good))
        db.get(Agent, b).provider_config = {"eval_scope": "agent"}
        ids = [good, bad, own_b, off]
        calls = [_call(db, pid, ag, [(m, True, True) for m in ids]) for ag in (a, b, None)]
    with session_scope() as db:
        for cid in calls:
            c = db.get(CallLog, cid)
            want = {m.id for m, on in engine.agent_metrics(db, pid, c.agent_id) if on} & set(ids)
            got = set(db.scalars(select(Score.metric_id).where(Score.call_log_id == cid, score_counts())))
            assert got == want, (c.agent_id, got, want)


# re-score respects the switches


def test_select_metrics_by_id_respects_switches(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    client.put(f"/api/v1/agents/{a}/metrics/{bad}", json={"on": False})
    with session_scope() as db:
        assert [m.id for m in engine.select_metrics(db, pid, agent_id=a, only_ids=[bad])] == []
        assert [m.id for m in engine.select_metrics(db, pid, agent_id=b, only_ids=[bad])] == [bad]
        db.get(Metric, bad).enabled = False
    with session_scope() as db:
        assert engine.select_metrics(db, pid, agent_id=b, only_ids=[bad]) == []


def test_backfill_skips_switched_off_agents_simulated_calls_and_disabled_metrics(client, monkeypatch):
    pid, a, b, good, bad, ca, cb = _setup(client)
    with session_scope() as db:
        sim = _call(db, pid, b, [], metadata={"simulated": True, "check": True})
        db.get(CallLog, sim).environment = "simulation"
        uat = _call(db, pid, b, [])
        db.get(CallLog, uat).environment = "uat"
        _call(db, pid, None, [])
    seen: list[int] = []

    async def fake(call_id, only_ids=None):
        seen.append(call_id)

    monkeypatch.setattr(engine, "evaluate_call", fake)
    client.put(f"/api/v1/agents/{a}/metrics/{bad}", json={"on": False})
    r = client.post(f"/api/v1/metrics/{bad}/backfill", json={"calls": 50})
    assert r.status_code == 200 and r.json()["queued"]["calls"] == 2  # B's real call and the unlinked one
    client.patch(f"/api/v1/metrics/{bad}", json={"enabled": False})
    assert client.post(f"/api/v1/metrics/{bad}/backfill", json={"calls": 50}).status_code == 409


@pytest.mark.parametrize("sim", ["maybe", 5, {"x": 1}, [1], "yes", None, "", 1.5])
def test_backfill_survives_any_customer_metadata(client, monkeypatch, sim):
    pid, a, b, good, bad, ca, cb = _setup(client)
    with session_scope() as db:
        _call(db, pid, b, [], metadata={"simulated": sim})

    async def fake(call_id, only_ids=None):
        return None

    monkeypatch.setattr(engine, "evaluate_call", fake)
    r = client.post(f"/api/v1/metrics/{bad}/backfill", json={"calls": 50})
    assert r.status_code == 200 and r.json()["queued"]["calls"] == 3


def test_deleting_an_agent_reconciles_its_calls(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    with session_scope() as db:
        own = _metric(db, pid, "OwnA", agent_id=a)
        cid = _call(db, pid, a, [(good, True, True), (bad, True, True), (own, False, False)])
    assert _state(cid)[0] is False
    assert client.delete(f"/api/v1/agents/{a}").status_code == 200
    success, scores = _state(cid)
    assert success is True and set(scores) == {(good, "custom_code"), (bad, "custom_code")}


def test_forgetting_a_note_refreshes_every_call_its_check_scored(client):
    from app import memory
    from app.models import SmeNote
    pid, a, b, good, bad, ca, cb = _setup(client)
    with session_scope() as db:
        note = SmeNote(project_id=pid, agent_id=a, call_log_id=ca, reason="Too slow", author="t")
        db.add(note)
        db.flush()
        check = Metric(project_id=pid, agent_id=a, name="Expert check: slow", slug=memory._check_slug(note.id), type="llm_judge", eval_type="binary",
                       prompt="x", enabled=True, pass_condition={"op": "==", "value": True}, role="deciding")
        db.add(check)
        db.flush()
        other = _call(db, pid, a, [(good, True, True), (bad, True, True), (check.id, False, False)])
        note_id = note.id
    assert _state(other)[0] is False
    assert client.delete(f"/api/v1/sme/{note_id}").status_code == 200
    assert _state(other)[0] is True


def test_monitor_ignores_orphaned_scores(client):
    pid = _pid(client)
    with session_scope() as db:
        good = _metric(db, pid, "Good")
        _call(db, pid, None, [(good, True, True), (None, False, False, "llm_judge")])
    copy_to_clickhouse(pid)
    metrics = client.get("/api/v1/monitor").json()["metrics"]
    assert [m["metric_id"] for m in metrics] == [good]


def test_reconcile_project_dry_run_then_fix_then_nothing_left(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    with session_scope() as db:
        orphan = _call(db, pid, b, [(good, True, True), (bad, True, True), (None, False, False, "llm_judge")])
        db.get(CallLog, orphan).success = False  # as stored before this fix, when the orphan still counted
        from app.models import AgentMetricOff
        db.add(AgentMetricOff(agent_id=a, metric_id=bad))  # switched off behind the app's back: verdict is stale
    with session_scope() as db:
        dry = engine.reconcile_project(db, pid, dry_run=True)
    assert {k: dry[k] for k in ("calls", "scores_removed", "passed_changed", "verdicts_changed")} == \
        {"calls": 2, "scores_removed": 1, "passed_changed": 0, "verdicts_changed": 2}
    reasons = {(e["metric_id"], e["reason"]): (e["rows"], e["verdict_changes"]) for e in dry["by_metric"]}
    assert reasons == {(None, engine.REMOVED): (1, 1), (bad, engine.NOT_COUNTED["agent"]): (1, 1)}
    assert _state(ca)[0] is False and _state(orphan)[0] is False  # nothing written
    with session_scope() as db:
        assert engine.reconcile_project(db, pid) == dry
    assert _state(ca)[0] is True and _state(orphan)[0] is True and _state(cb)[0] is False
    assert (bad, "custom_code") in _state(ca)[1]  # kept
    with session_scope() as db:
        assert engine.reconcile_project(db, pid)["calls"] == 0


def test_call_page_marks_results_that_do_not_count(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    client.put(f"/api/v1/agents/{a}/metrics/{bad}", json={"on": False})
    scores = {s["metric_id"]: s for s in client.get(f"/api/v1/calls/{ca}").json()["scores"]}
    assert scores[good]["counts"] is True and scores[good]["not_counted"] is None
    assert scores[bad]["counts"] is False and scores[bad]["not_counted"] == "switched off for this agent: not counted"
    client.patch(f"/api/v1/metrics/{bad}", json={"agent_id": b})
    scores = {s["metric_id"]: s for s in client.get(f"/api/v1/calls/{ca}").json()["scores"]}
    assert scores[bad]["not_counted"] == "applies to another agent: not counted"
    client.patch(f"/api/v1/metrics/{bad}", json={"enabled": False})
    scores = {s["metric_id"]: s for s in client.get(f"/api/v1/calls/{cb}").json()["scores"]}
    assert scores[bad]["not_counted"] == "switched off: not counted"


def test_alert_on_a_switched_off_metric_says_so(client):
    pid, a, b, good, bad, ca, cb = _setup(client)
    copy_to_clickhouse(pid)  # alerts count what the dashboards count
    r = client.post("/api/v1/alerts", json={"metric_id": bad, "threshold": 0.9, "min_evaluations": 1, "window_hours": 24 * 90})
    assert r.status_code == 200 and r.json()["status"] == "breached" and r.json()["warning"] is None
    alert = r.json()["id"]
    client.patch(f"/api/v1/metrics/{bad}", json={"enabled": False})
    row = next(x for x in client.get("/api/v1/alerts").json() if x["id"] == alert)
    assert row["status"] == "metric_off" and "switched off" in row["reason"]  # not a quiet "no data"
    r = client.post("/api/v1/alerts", json={"metric_id": bad, "threshold": 0.9})
    assert r.status_code == 200 and "switched off" in r.json()["warning"]
    client.patch(f"/api/v1/metrics/{bad}", json={"enabled": True})
    r = client.post("/api/v1/alerts", json={"metric_id": bad, "agent_id": a, "threshold": 0.9})
    assert r.json()["warning"] is None
    client.put(f"/api/v1/agents/{a}/metrics/{bad}", json={"on": False})
    row = next(x for x in client.get("/api/v1/alerts").json() if x["id"] == r.json()["id"])
    assert row["status"] == "metric_off" and "this agent" in row["reason"]
