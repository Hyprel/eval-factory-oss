# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What the Metrics table reads, from the real API: `/metrics` (all-time agreement, pass rule, on/off) and `/monitor` (the
period's counts, the bounds a judge outage leaves, the target, coverage). One project shaped like the page's picture:
a failing, a not-judged, a passing, a too-few, a no-rule, a switched-off and a never-measured metric."""
import secrets
from datetime import datetime, timedelta, timezone

import pytest
from app.db import session_scope
from app.eval.verdict import call_outcome
from app.main import app
from app.models import Agent, CallLog, Metric, Score
from fastapi.testclient import TestClient

from both_stores import copy_to_clickhouse
from conftest import sign_in

RESULT = {"pass": ("ok", True), "fail": ("ok", False), "error": ("error", None), "na": ("not_applicable", None)}


def _metric(db, pid, name, *, agent_id=None, kind="llm_judge", eval_type="binary", rule=True, enabled=True) -> int:
    m = Metric(project_id=pid, agent_id=agent_id, name=name, slug=f"mt_{secrets.token_hex(4)}", type=kind, eval_type=eval_type,
               prompt="Did it?" if kind == "llm_judge" else "", code="def evaluate(data):\n    return True\n" if kind == "custom_code" else "",
               pass_condition={"op": "==", "value": True} if rule else {}, enabled=enabled, enum_values=["billing", "dispute"] if eval_type == "enum" else [])
    db.add(m)
    db.flush()
    return m.id


def _conversation(db, pid, agent_id, results: dict[int, str], rules: dict[int, dict]) -> int:
    """One production conversation: `results` maps a metric id to pass, fail, error, na, or a label for a label metric."""
    rows = {mid: RESULT.get(r, ("ok", None)) for mid, r in results.items()}
    scores = [{"metric_id": mid, "eval_type": "binary" if r in RESULT else "enum", "status": s, "passed": p} for (mid, (s, p)), r in zip(rows.items(), results.values())]
    success, unscored = call_outcome(scores, rules)
    call = CallLog(project_id=pid, agent_id=agent_id, source="api", external_id=f"mt-{secrets.token_hex(5)}", status="completed", transcript=[{"role": "agent", "content": "Hello"}],
                   duration_s=30.0, call_started_at=datetime.now(timezone.utc) - timedelta(hours=1), success=success, unscored=unscored)
    db.add(call)
    db.flush()
    for (mid, (status, passed)), r in zip(rows.items(), results.values()):
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=mid, metric_name="m", metric_slug="m", eval_type="binary" if r in RESULT else "enum", status=status,
                     value=passed if r in RESULT else r, passed=passed, explanation="Judge failed: Connection error" if r == "error" else ""))
    return call.id


def seed(client):
    """Returns the ids by name. Acme: 22 conversations, Meridian: 30, so 52 in all."""
    sign_in(client, f"Metrics table {secrets.token_hex(3)}")
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    ids: dict[str, int] = {}
    with session_scope() as db:
        acme = Agent(project_id=pid, name="Acme collections", provider="mock")
        meridian = Agent(project_id=pid, name="Meridian Bank Assist", provider="mock")
        db.add_all([acme, meridian])
        db.flush()
        ids["acme"], ids["meridian"] = acme.id, meridian.id
        spec = {
            "date": dict(name="Payment Date Captured", agent_id=acme.id),
            "latency": dict(name="Agent Response Latency", agent_id=acme.id, kind="custom_code"),
            "made_up": dict(name="No Made-Up Information"),
            "tools": dict(name="Tool Calls Succeeded", kind="custom_code"),
            "identity": dict(name="Identity Verified First", agent_id=meridian.id),
            "intent": dict(name="Customer Intent", kind="custom_code", eval_type="enum", rule=False),
            "old": dict(name="Retired Check", enabled=False),
            "never": dict(name="Never Ran", agent_id=meridian.id),
        }
        for key, kw in spec.items():
            ids[key] = _metric(db, pid, **kw)
        rules = {mid: ({} if key == "intent" else {"op": "==", "value": True}) for key, mid in ids.items() if key not in ("acme", "meridian")}
        for i in range(22):  # Acme: the date metric judged 20 of 22 (6 pass, 14 fail); latency 22 of 22 (5 pass, 17 fail)
            r = {ids["latency"]: "pass" if i < 5 else "fail", ids["made_up"]: "pass", ids["tools"]: "pass" if i else "fail", ids["intent"]: "billing"}
            if i < 20:
                r[ids["date"]] = "pass" if i < 6 else "fail"
            _conversation(db, pid, acme.id, r, rules)
        for i in range(30):  # Meridian: identity judged 8 times (6 pass, 2 fail), made-up errored on 12 of them, the rest pass
            r = {ids["made_up"]: "error" if i < 12 else "pass", ids["tools"]: "pass", ids["intent"]: "dispute"}
            if i < 8:
                r[ids["identity"]] = "pass" if i < 6 else "fail"
            _conversation(db, pid, meridian.id, r, rules)
    copy_to_clickhouse(pid)
    return ids


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def label(client, metric_id, agrees, n):
    with session_scope() as db:
        calls = [s.call_log_id for s in db.query(Score).filter(Score.metric_id == metric_id, Score.status == "ok").order_by(Score.id).limit(n)]
    for call_id in calls[: agrees]:
        assert client.post("/api/v1/feedback", json={"metric_id": metric_id, "call_log_id": call_id, "agrees": True}).status_code == 200
    for call_id in calls[agrees:]:
        assert client.post("/api/v1/feedback", json={"metric_id": metric_id, "call_log_id": call_id, "agrees": False, "expected_value": True}).status_code == 200


def answers(client, ids):
    listed = {m["id"]: m for m in client.get("/api/v1/metrics").json()}
    monitor = client.get("/api/v1/monitor", params={"days": 30}).json()
    return listed, {m["metric_id"]: m for m in monitor["metrics"]}, monitor


def test_the_numbers_the_table_reads(client):
    ids = seed(client)
    label(client, ids["date"], agrees=6, n=10)
    listed, period, monitor = answers(client, ids)
    assert monitor["rules"] == {"min_scored": 10, "default_target": 0.9}

    date = period[ids["date"]]  # failing: 6 of 20 passed, and no error could change that
    assert (date["passed"], date["failed"], date["errors"], date["pass_rate"], date["has_rule"], date["target"]) == (6, 14, 0, 0.3, True, 0.9)
    assert (date["rate_low"], date["rate_high"]) == (0.3, 0.3)
    assert date["coverage"] == {"scored": 20, "eligible": 22}

    made_up = period[ids["made_up"]]  # 40 passed, none failed, 12 errored: 100% on paper, but the errors could still change the answer
    assert (made_up["passed"], made_up["failed"], made_up["errors"], made_up["pass_rate"]) == (40, 0, 12, 1.0)
    assert (made_up["rate_low"], made_up["rate_high"]) == (0.7692, 1.0)
    assert made_up["coverage"] == {"scored": 52, "eligible": 52}

    tools = period[ids["tools"]]  # passing: 51 of 52, nothing errored
    assert (tools["passed"], tools["failed"], tools["errors"], tools["has_rule"]) == (51, 1, 0, True)
    assert tools["rate_low"] == tools["rate_high"] == tools["pass_rate"]

    identity = period[ids["identity"]]  # too few: 8 judged, fewer than the 10 a rate needs
    assert (identity["passed"], identity["failed"], identity["too_few"]) == (6, 2, True)
    assert identity["coverage"] == {"scored": 8, "eligible": 30}

    assert period[ids["intent"]]["has_rule"] is False  # records a label, decides nothing
    assert ids["old"] not in period and ids["never"] not in period  # switched off, and never measured: no row in the period

    assert listed[ids["old"]]["enabled"] is False
    assert listed[ids["intent"]]["pass_rule"] == "informational" and listed[ids["tools"]]["pass_rule"] != "informational"
    stats = listed[ids["date"]]["stats"]  # all time, and the only agreement there is
    assert (stats["labels"], stats["agreement_labels"], stats["agreement"], stats["window"]) == (10, 10, 0.6, "all_time")
    assert listed[ids["tools"]]["stats"]["agreement"] is None and listed[ids["tools"]]["stats"]["labels"] == 0

    only_acme = {m["metric_id"]: m for m in client.get("/api/v1/monitor", params={"days": 30, "agent_id": ids["acme"]}).json()["metrics"]}
    assert only_acme[ids["made_up"]]["coverage"] == {"scored": 22, "eligible": 22} and only_acme[ids["made_up"]]["errors"] == 0
    assert ids["identity"] not in only_acme
