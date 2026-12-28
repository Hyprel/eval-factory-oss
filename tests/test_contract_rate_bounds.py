# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract for PR A (no false green): GET /api/v1/monitor and GET /api/v1/alerts carry the bounds a rate can
have once unknown (judge error) results are counted either way, so a page never shows a colour that errors could change.

With u unknown results: rate_low = passed / (passed + failed + u), rate_high = (passed + u) / (passed + failed + u); both
null when the bottom is 0; rounded to 4 places. Totals use u = incomplete conversations, a metric row and an alert use
u = errors. Status, last_status, pass_rate, evaluations, errors and the webhooks that fire stay exactly as they are."""
import secrets
from datetime import datetime, timedelta, timezone

import pytest
from app.db import session_scope
from app.enums import AlertStatus
from app.eval.verdict import call_outcome
from app.main import app
from app.models import Agent, AlertRule, CallLog, Metric, Score
from app.services import alerts as alert_service
from fastapi.testclient import TestClient
from sqlalchemy import text

from both_stores import copy_to_clickhouse
from conftest import sign_in

# (passed, failed, errors, rate_low, rate_high, alert status, alert pass rate), threshold 0.9 and 10 evaluations to judge.
# Bounds worked out from the formula above, e.g. 38/2/1: 38 / 41 = 0.92683 and 39 / 41 = 0.95122.
CASES = [
    pytest.param(10, 0, 40, 0.2, 1.0, "ok", 1.0, id="10-pass-40-err-outage"),                    # 10 of 10 scored passed: still ok, errors could say anything
    pytest.param(19, 1, 0, 0.95, 0.95, "ok", 0.95, id="19-1-0-no-errors"),
    pytest.param(38, 2, 1, 0.9268, 0.9512, "ok", 0.95, id="38-2-1-errors-cannot-change-the-verdict"),   # even the worst case stays above 0.9
    pytest.param(18, 2, 1, 0.8571, 0.9048, "ok", 0.9, id="18-2-1-errors-could-change-the-verdict"),     # rate exactly 0.9: the bounds straddle it
    pytest.param(20, 20, 2, 0.4762, 0.5238, "breached", 0.5, id="20-20-2"),
    pytest.param(9, 0, 0, 1.0, 1.0, "no_data", 1.0, id="9-0-0-too-few"),
    pytest.param(0, 10, 30, 0.0, 0.75, "breached", 0.0, id="0-10-30"),
    pytest.param(0, 0, 20, 0.0, 1.0, "no_data", None, id="0-0-20-only-errors"),
    pytest.param(1, 1, 1, 0.3333, 0.6667, "no_data", 0.5, id="1-1-1-rounds-to-4-places"),
]


def _rate(passed, failed):
    return round(passed / (passed + failed), 4) if passed + failed else None


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _project(client) -> int:
    """A project of its own: totals and alerts count only what the test put there."""
    sign_in(client, f"Rate bounds {secrets.token_hex(4)}")
    return client.get("/api/v1/auth/me").json()["project"]["id"]


def _metric(db, pid, name="Resolved", enabled=True) -> int:
    m = Metric(project_id=pid, name=f"{name} {secrets.token_hex(3)}", slug=f"rb_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
               prompt=f"{name}?", pass_condition={"op": "==", "value": True}, enabled=enabled, role="deciding")
    db.add(m)
    db.flush()
    return m.id


def _agent(db, pid, name="Asha") -> int:
    a = Agent(project_id=pid, name=f"{name} {secrets.token_hex(3)}", provider="mock")
    db.add(a)
    db.flush()
    return a.id


def _call(db, pid, agent_id, results: dict[int, str]):
    """One production conversation scored on each metric: results maps metric id to "pass", "fail", "error" or "na"."""
    status = {"pass": ("ok", True), "fail": ("ok", False), "error": ("error", None), "na": ("not_applicable", None)}
    scores = [{"metric_id": mid, "eval_type": "binary", "status": status[r][0], "passed": status[r][1]} for mid, r in results.items()]
    success, unscored = call_outcome(scores, set(results))  # every metric here is Deciding (contract §6)
    call = CallLog(project_id=pid, agent_id=agent_id, source="api", external_id=f"rb-{secrets.token_hex(5)}", status="completed",
                   transcript=[{"role": "agent", "content": "Hello"}], duration_s=30.0, call_started_at=datetime.now(timezone.utc) - timedelta(hours=1),
                   success=success, unscored=unscored)
    db.add(call)
    db.flush()
    for mid, r in results.items():
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=mid, metric_name="m", metric_slug="m", eval_type="binary", status=status[r][0],
                     value=status[r][1], passed=status[r][1], explanation="Judge failed: Connection error" if r == "error" else ""))


def _many(db, pid, agent_id, mid, passed, failed, errors):
    for result, n in (("pass", passed), ("fail", failed), ("error", errors)):
        for _ in range(n):
            _call(db, pid, agent_id, {mid: result})


def _alert(db, pid, mid, *, agent_id=None, threshold=0.9, min_evaluations=10, webhook_url="") -> int:
    rule = AlertRule(project_id=pid, name=f"Resolved below {round(threshold * 100)}%", metric_id=mid, agent_id=agent_id, window_hours=24,
                     threshold=threshold, min_evaluations=min_evaluations, webhook_url=webhook_url)
    db.add(rule)
    db.flush()
    return rule.id


def _scenario(client, passed, failed, errors, *, threshold=0.9, min_evaluations=10):
    pid = _project(client)
    with session_scope() as db:
        mid = _metric(db, pid)
        agent = _agent(db, pid)
        _many(db, pid, agent, mid, passed, failed, errors)
        alert_id = _alert(db, pid, mid, threshold=threshold, min_evaluations=min_evaluations)
    copy_to_clickhouse(pid)
    return pid, mid, alert_id


def _row(monitor, mid):
    return next(m for m in monitor["metrics"] if m["metric_id"] == mid)


def _alert_out(client, alert_id):
    return next(a for a in client.get("/api/v1/alerts").json() if a["id"] == alert_id)


def _bounds(d):
    return d["rate_low"], d["rate_high"]


def _deliveries(pid_alert_ids) -> int:
    with session_scope() as db:
        return db.execute(text("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'deliver_alert' AND (args->>'alert_id')::int = ANY(:ids)"),
                          {"ids": list(pid_alert_ids)}).scalar_one()


# items 1 and 2: the bounds, and item 3 on the same stored data: nothing else changes

@pytest.mark.parametrize(("passed", "failed", "errors", "low", "high", "status", "rate"), CASES)
def test_monitor_and_alert_carry_the_bounds_and_change_nothing_else(client, passed, failed, errors, low, high, status, rate):
    """One conversation per result, one metric: so a conversation is incomplete exactly when its one result errored. Totals,
    the metric row and the alert all carry the same bounds; the counts, pass rate and alert status are what they were before."""
    pid, mid, alert_id = _scenario(client, passed, failed, errors)
    scored, calls = passed + failed, passed + failed + errors
    monitor = client.get("/api/v1/monitor", params={"days": 30}).json()
    totals, row = monitor["totals"], _row(monitor, mid)
    assert (totals["calls"], totals["scored"], totals["passed"], totals["failed"], totals["pass_rate"], totals["incomplete"], totals["judge_errors"]) == (
        calls, scored, passed, failed, rate, errors, errors)
    assert (row["evaluations"], row["scored"], row["pass_rate"], row["errors"], row["too_few"]) == (scored, scored, rate, errors, scored < 10)
    out = _alert_out(client, alert_id)
    current = out["current"]
    assert out["status"] == status
    assert (current["pass_rate"], current["evaluations"], current["errors"]) == (rate, scored, errors)
    for block in (totals, row, current):
        assert _bounds(block) == (low, high)
        if not errors:
            assert _bounds(block) == (rate, rate)


def test_bounds_are_null_when_the_bottom_is_zero(client):
    # no conversations at all
    _project(client)
    empty = client.get("/api/v1/monitor", params={"days": 30}).json()
    assert empty["totals"]["calls"] == 0 and _bounds(empty["totals"]) == (None, None)

    # a metric that only ever answered "not applicable": a row with nothing to put in a rate, and an alert with no results
    pid = _project(client)
    with session_scope() as db:
        mid, agent = _metric(db, pid), _agent(db, pid)
        for _ in range(3):
            _call(db, pid, agent, {mid: "na"})
        alert_id = _alert(db, pid, mid)
    copy_to_clickhouse(pid)
    monitor = client.get("/api/v1/monitor", params={"days": 30}).json()
    assert _bounds(_row(monitor, mid)) == (None, None) and _row(monitor, mid)["pass_rate"] is None
    assert _bounds(_alert_out(client, alert_id)["current"]) == (None, None)


def test_totals_use_incomplete_conversations_and_a_metric_row_uses_errors(client):
    """Two metrics. A conversation that failed on one and errored on the other is failed (not unknown) in the totals, but its
    error still counts against the second metric's own bounds."""
    pid = _project(client)
    with session_scope() as db:
        a, b, agent = _metric(db, pid, "Greeted"), _metric(db, pid, "Resolved"), _agent(db, pid)
        for _ in range(3):
            _call(db, pid, agent, {a: "pass", b: "pass"})
        _call(db, pid, agent, {a: "fail", b: "error"})   # failed: a scored fail decides, whatever else errored
        _call(db, pid, agent, {a: "pass", b: "error"})   # incomplete: nothing failed, one result unknown
    copy_to_clickhouse(pid)
    monitor = client.get("/api/v1/monitor", params={"days": 30}).json()
    totals = monitor["totals"]
    assert (totals["passed"], totals["failed"], totals["incomplete"]) == (3, 1, 1)
    assert _bounds(totals) == (0.6, 0.8)                       # 3/5 and 4/5
    assert (_row(monitor, a)["passed"], _row(monitor, a)["failed"], _row(monitor, a)["errors"]) == (4, 1, 0)
    assert _bounds(_row(monitor, a)) == (0.8, 0.8)
    assert (_row(monitor, b)["passed"], _row(monitor, b)["failed"], _row(monitor, b)["errors"]) == (3, 0, 2)
    assert _bounds(_row(monitor, b)) == (0.6, 1.0)             # 3/5 and 5/5


def test_metric_off_gives_null_bounds(client):
    pid, mid, alert_id = _scenario(client, 3, 0, 7)
    assert client.patch(f"/api/v1/metrics/{mid}", json={"enabled": False}).status_code == 200
    out = _alert_out(client, alert_id)
    assert out["status"] == "metric_off"
    assert _bounds(out["current"]) == (None, None)


def test_per_agent_alert_counts_only_that_agents_conversations(client):
    pid = _project(client)
    with session_scope() as db:
        mid, asha, meera = _metric(db, pid), _agent(db, pid, "Asha"), _agent(db, pid, "Meera")
        _many(db, pid, asha, mid, 5, 0, 3)
        _many(db, pid, meera, mid, 0, 10, 0)
        for_asha = _alert(db, pid, mid, agent_id=asha, min_evaluations=1)
        everyone = _alert(db, pid, mid, min_evaluations=1)
    copy_to_clickhouse(pid)
    one = _alert_out(client, for_asha)
    assert one["agent_id"] == asha and one["current"]["errors"] == 3 and _bounds(one["current"]) == (0.625, 1.0)    # 5/8, 8/8
    both = _alert_out(client, everyone)
    assert both["agent_id"] is None and _bounds(both["current"]) == (0.2778, 0.4444)                                # 5/18, 8/18
    # the same numbers on Overview when one agent is picked
    monitor = client.get("/api/v1/monitor", params={"days": 30, "agent_id": asha}).json()
    assert _bounds(monitor["totals"]) == (0.625, 1.0) and _bounds(_row(monitor, mid)) == (0.625, 1.0)


def test_create_and_update_answers_carry_the_bounds(client):
    pid, mid, alert_id = _scenario(client, 2, 0, 18)
    made = client.post("/api/v1/alerts", json={"metric_id": mid, "threshold": 0.9, "min_evaluations": 10})
    assert made.status_code == 200, made.text
    assert _bounds(made.json()["current"]) == (0.1, 1.0)
    changed = client.patch(f"/api/v1/alerts/{made.json()['id']}", json={"threshold": 0.5})
    assert changed.status_code == 200, changed.text
    assert _bounds(changed.json()["current"]) == (0.1, 1.0)


# item 3: nothing else changes (these pass on today's code too)

def test_last_status_and_queued_webhooks_are_unchanged(client):
    """evaluate() stores last_status and queues a webhook only for a breach, from the same status as today: an alert with
    errors but a passing rate stays `ok` and queues nothing, an alert with no results stores nothing and queues nothing, a
    real breach queues exactly one, and a second pass does not queue it again."""
    pid = _project(client)
    hook = "https://hooks.example.test/alert"
    with session_scope() as db:
        mid, agent = _metric(db, pid), _agent(db, pid)
        _many(db, pid, agent, mid, 10, 0, 40)
        outage = _alert(db, pid, mid, webhook_url=hook)                     # ok: 10 of 10 scored passed, 40 errors
        mid2 = _metric(db, pid, "Polite")
        _many(db, pid, agent, mid2, 10, 10, 1)
        breached = _alert(db, pid, mid2, webhook_url=hook)
        mid3 = _metric(db, pid, "Refunded")
        _many(db, pid, agent, mid3, 0, 0, 10)
        silent = _alert(db, pid, mid3, webhook_url=hook)                    # no_data: nothing to compare
    copy_to_clickhouse(pid)  # alerts read what the dashboards read
    alert_service.evaluate(pid)
    alert_service.evaluate(pid)
    with session_scope() as db:
        stored = {i: db.get(AlertRule, i).last_status for i in (outage, breached, silent)}
    assert stored[outage] == "ok" and stored[breached] == "breached" and stored[silent] == AlertStatus.UNCHECKED
    assert _deliveries([outage]) == 0 and _deliveries([silent]) == 0
    assert _deliveries([breached]) == 1
