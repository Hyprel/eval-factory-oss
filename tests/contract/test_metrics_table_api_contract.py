# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract for track 6b (metrics table): the API answers the page reads.

The table joins two answers: GET /monitor?days=&agent_id= (this period's counts, bounds, target, coverage and `health`
per metric) and GET /metrics (the metric list: enabled, `health` over 30 days, and all-time stats with the human-label
agreement). The page shows the server's `health` (bucket3-contract section 11) and works none out: off; insufficient_data
under 20 results (passed + failed + errors); failing if the target is missed even if every errored result had passed;
passing if it is met even if every one had failed; else cannot_measure. Scaled to at most about 100 conversations a test:
990 passed 10 failed is 99 and 1, 10 passed 990 errors is 10 and 90 (the same shape: errors could decide it).

Every number the page shows must come from these answers, so each test also holds the answer to the key set the
mocks of e2e/tests/x13-metrics-table.spec.ts use (e2e/fixtures/api/metrics-table-shapes.json)."""
import json
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from app.db import session_scope
from app.eval.verdict import call_outcome
from app.main import app
from app.models import Agent, AlertRule, CallLog, Metric, Score
from fastapi.testclient import TestClient

from both_stores import copy_to_clickhouse
from conftest import sign_in

SHAPES = json.loads((Path(__file__).resolve().parents[2] / "e2e/fixtures/api/metrics-table-shapes.json").read_text())
MIN_SCORED, MIN_RESULTS, DEFAULT_TARGET = 10, 20, 0.9
PAST, FAIL, ERR, NA = "pass", "fail", "error", "na"
STATUS = {PAST: ("ok", True), FAIL: ("ok", False), ERR: ("error", None), NA: ("not_applicable", None)}


def _to4(num: int, other: int) -> float:
    x = round(num / (num + other), 4)
    return 0.9999 if other and x >= 1 else 0.0001 if num and x <= 0 else x


def _bounds(passed: int, failed: int, errors: int):
    """The pass rate if every errored result had failed, and if every one had passed."""
    if not passed + failed + errors:
        return None, None
    return _to4(passed, failed + errors), _to4(passed + errors, failed)


def health(row):
    return row["health"]["state"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _project(client) -> int:
    """A project of its own: /monitor and /metrics count only what the test put there."""
    sign_in(client, f"Metrics table {secrets.token_hex(4)}")
    assert client.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
    return client.get("/api/v1/auth/me").json()["project"]["id"]


def _metric(db, pid, name, *, eval_type="binary", rule=None) -> int:
    rule = {"op": "==", "value": True} if rule is None else rule
    m = Metric(project_id=pid, name=f"{name} {secrets.token_hex(3)}", slug=f"mt_{secrets.token_hex(4)}", type="llm_judge", eval_type=eval_type,
               prompt=f"{name}?", pass_condition=rule, enum_values=["resolved", "escalated"] if eval_type == "enum" else [])
    db.add(m)
    db.flush()
    return m.id


def _agent(db, pid, name="Asha") -> int:
    a = Agent(project_id=pid, name=f"{name} {secrets.token_hex(3)}", provider="mock")
    db.add(a)
    db.flush()
    return a.id


def _call(db, pid, agent_id, results: dict[int, str], *, ago=timedelta(hours=1), informational: dict[int, str] | None = None) -> int:
    """One production conversation. `results` maps a binary metric id to "pass", "fail", "error" or "na"; `informational`
    maps a label metric id to the label it found."""
    scores = [{"metric_id": mid, "eval_type": "binary", "status": STATUS[r][0], "passed": STATUS[r][1]} for mid, r in results.items()]
    success, unscored = call_outcome(scores, deciding=())  # these metrics are Observational: none decides an outcome
    call = CallLog(project_id=pid, agent_id=agent_id, source="api", external_id=f"mt-{secrets.token_hex(5)}", status="completed",
                   transcript=[{"role": "agent", "content": "Hello"}, {"role": "caller", "content": "Hi"}], duration_s=30.0,
                   call_started_at=datetime.now(timezone.utc) - ago, success=success, unscored=unscored)
    db.add(call)
    db.flush()
    for mid, r in results.items():
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=mid, metric_name="m", metric_slug="m", eval_type="binary", status=STATUS[r][0],
                     value=STATUS[r][1], passed=STATUS[r][1], explanation="Judge failed: Connection error" if r == ERR else ""))
    for mid, label in (informational or {}).items():
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=mid, metric_name="m", metric_slug="m", eval_type="enum", status="ok", value=label))
    return call.id


def _sequence(*parts: tuple[str, int]) -> list[str]:
    return [kind for kind, n in parts for _ in range(n)]


def _monitor(client, **params):
    r = client.get("/api/v1/monitor", params={"days": 30, **params})
    assert r.status_code == 200, r.text
    return r.json()


def _row(monitor, mid):
    return next((m for m in monitor["metrics"] if m["metric_id"] == mid), None)


def _listed(client, mid):
    return next(m for m in client.get("/api/v1/metrics").json() if m["id"] == mid)


def _same_keys(got, name, *, ignore=()):
    """The answer has the keys the mocks have: a mock with others would test a page against an answer that does not exist."""
    expected, seen = sorted(SHAPES[name]), sorted(set(got) - set(ignore))
    assert seen == expected, f"{name}: the API sends keys {sorted(set(seen) ^ set(expected))} that the mocks of the e2e spec do not have (or lack them)"


# 100 conversations, a dozen metrics: each metric's results go on the first conversations, in this order
# name -> (results, a threshold of an alert on it or None)
CASES = {
    "passing_99_1": (_sequence((PAST, 99), (FAIL, 1)), None, "passing"),                    # 990 passed, 10 failed, no errors
    "outage_10_90": (_sequence((PAST, 10), (ERR, 90)), None, "cannot_measure"),                  # 10 passed, 990 errors
    "tolerable_95_5": (_sequence((PAST, 95), (ERR, 5)), None, "passing"),                    # even all 5 failing leaves 95%
    "two_of_three": (_sequence((PAST, 2), (ERR, 1)), None, "insufficient_data"),             # 3 results: too few to judge
    "straddle_80_10_10": (_sequence((PAST, 80), (FAIL, 10), (ERR, 10)), None, "cannot_measure"),  # 88.9% seen, but 90% if the errors passed
    "failing_40_50_5": (_sequence((PAST, 40), (FAIL, 50), (ERR, 5)), None, "failing"),       # errors cannot lift it to 90%
    "few_passes_many_errors": (_sequence((PAST, 5), (ERR, 15)), None, "cannot_measure"),     # 5 scored, but 20 results to judge
    "nineteen_passes": (_sequence((PAST, 19)), None, "insufficient_data"),
    "twenty_passes": (_sequence((PAST, 20)), None, "passing"),
    "alert_target_95_5": (_sequence((PAST, 95), (ERR, 5)), 0.96, "cannot_measure"),              # the same counts, a stricter alert
}


@pytest.fixture(scope="module")
def _built(client):
    """One project, 100 conversations, every metric of CASES on the first of them, plus the metrics with no numbers."""
    pid = _project(client)
    with session_scope() as db:
        agent = _agent(db, pid)
        ids = {name: _metric(db, pid, name) for name in CASES}
        for name, (_, threshold, _) in CASES.items():
            if threshold is not None:
                db.add(AlertRule(project_id=pid, name="Stricter", metric_id=ids[name], window_hours=24, threshold=threshold, min_evaluations=10))
        ids["only_na"] = _metric(db, pid, "only_na")
        ids["only_errors"] = _metric(db, pid, "only_errors")
        ids["never_scored"] = _metric(db, pid, "never_scored")
        ids["off"] = _metric(db, pid, "off")
        ids["label"] = _metric(db, pid, "label", eval_type="enum", rule={})
        for i in range(100):
            results = {ids[name]: seq[i] for name, (seq, _, _) in CASES.items() if i < len(seq)}
            if i < 5:
                results[ids["only_na"]] = NA
            if 40 <= i < 52:
                results[ids["only_errors"]] = ERR
            _call(db, pid, agent, results, informational={ids["label"]: "resolved"} if i < 20 else None)
        db.get(Metric, ids["off"]).enabled = False
    copy_to_clickhouse(pid)
    return ids, client.headers["cookie"]


@pytest.fixture
def big(client, _built):
    """The metric ids of that project, with the client signed in to it (other tests sign in to projects of their own)."""
    ids, cookie = _built
    client.headers["cookie"] = cookie
    return ids


@pytest.mark.parametrize("name", list(CASES))
def test_a_metric_row_carries_what_its_health_is_worked_out_from(client, big, name):
    """The counts, the two bounds and the target of each state of the contract, and the server's `health` of them."""
    results, threshold, state = CASES[name]
    row = _row(_monitor(client), big[name])
    passed, failed, errors = (results.count(k) for k in (PAST, FAIL, ERR))
    low, high = _bounds(passed, failed, errors)
    assert (row["passed"], row["failed"], row["errors"], row["scored"], row["evaluations"]) == (passed, failed, errors, passed + failed, passed + failed), (
        f"{name}: expected {passed} passed, {failed} failed, {errors} errors in the period; got {row['passed']}, {row['failed']}, {row['errors']}")
    assert (row["rate_low"], row["rate_high"]) == (low, high), f"{name}: expected bounds {low} and {high}; got {row['rate_low']} and {row['rate_high']}"
    assert row["pass_rate"] == (round(passed / (passed + failed), 4) if passed + failed else None)
    assert row["has_rule"] is True and row["not_measured"] is False
    assert row["target"] == (threshold if threshold is not None else DEFAULT_TARGET)
    assert row["target_source"] == ("alert" if threshold is not None else "default")
    said = row["health"]
    assert said["state"] == state, f"{name}: expected {state}, the server says {said}"
    assert (said["passed"], said["failed"], said["unknown"], said["applicable"]) == (passed, failed, errors, len(results))
    assert (said["target"], said["min_results"]) == (row["target"], MIN_RESULTS)


def test_not_judged_wins_only_when_the_errors_could_change_the_answer(client, big):
    """The same 5 errors: 95 passed leaves 95% even if all failed (Passing); at a 96% alert target the answer could change."""
    rows = {name: _row(_monitor(client), big[name]) for name in ("tolerable_95_5", "alert_target_95_5")}
    same = [(r["passed"], r["failed"], r["errors"], r["rate_low"], r["rate_high"]) for r in rows.values()]
    assert same[0] == same[1] == (95, 0, 5, 0.95, 1.0)
    assert (rows["tolerable_95_5"]["target"], rows["alert_target_95_5"]["target"]) == (0.9, 0.96)
    assert (health(rows["tolerable_95_5"]), health(rows["alert_target_95_5"])) == ("passing", "cannot_measure")


def test_too_few_is_judged_on_results_not_on_scored_alone(client, big):
    """5 passed and 15 errors: only 5 are scored, but 20 results are enough to judge, so the errors are what is said."""
    row = _row(_monitor(client), big["few_passes_many_errors"])
    assert (row["passed"], row["failed"], row["errors"]) == (5, 0, 15)
    assert health(row) == "cannot_measure"


def test_nothing_measured_is_a_row_with_no_rate_or_no_row_at_all(client, big):
    """A metric whose only results are not-applicable (or errors) is a row with `not_measured`; one never scored is absent."""
    monitor = _monitor(client)
    na = _row(monitor, big["only_na"])
    assert na["not_measured"] is True and na["evaluations"] == 0 and na["pass_rate"] is None and na["not_applicable"] == 5
    errored = _row(monitor, big["only_errors"])
    assert errored["not_measured"] is True and errored["pass_rate"] is None and (errored["passed"], errored["failed"], errored["errors"]) == (0, 0, 12)
    assert (errored["rate_low"], errored["rate_high"]) == (0.0, 1.0)
    assert (health(na), na["health"]["applicable"]) == ("insufficient_data", 0)
    assert (health(errored), errored["health"]["unknown"]) == ("insufficient_data", 12)
    assert health(_listed(client, big["never_scored"])) == "insufficient_data"
    assert _row(monitor, big["never_scored"]) is None, "a metric with no result at all is not in /monitor: the page must show it as nothing measured"
    stats = _listed(client, big["never_scored"])["stats"]
    assert stats["pass_rate"] is None and stats["evaluations"] == 0 and stats["agreement"] is None


def test_a_metric_with_no_pass_rule_has_no_rate_to_judge(client, big):
    row = _row(_monitor(client), big["label"])
    assert row["has_rule"] is False and row["pass_rate"] is None and row["evaluations"] == 20 and row["passed"] == row["failed"] == 0


def test_the_rules_the_page_reads_are_sent(client, big):
    """Minimum results and default target come from the server, not from the page."""
    assert _row(_monitor(client), big["passing_99_1"])["health"]["min_results"] == MIN_RESULTS
    assert _monitor(client)["rules"] == {"min_scored": MIN_SCORED, "default_target": DEFAULT_TARGET}


def test_coverage_is_results_over_the_conversations_the_metric_applies_to(client, big):
    """100 conversations, each metric has a result on the first n of them: coverage is n of 100, so 3 of 100 for "two of three"."""
    monitor = _monitor(client)
    for name, (results, _, _) in CASES.items():
        assert _row(monitor, big[name])["coverage"] == {"scored": len(results), "eligible": 100}, f"{name}: coverage is results of the metric over the period's conversations"


def test_a_switched_off_metric_is_off_in_the_list(client, big):
    """Off comes from the metric list's `enabled`, and its health says so too."""
    assert _listed(client, big["off"])["enabled"] is False
    assert health(_listed(client, big["off"])) == "off"
    assert _listed(client, big["passing_99_1"])["enabled"] is True


def test_the_answers_have_exactly_the_keys_the_mocks_have(client, big):
    monitor = _monitor(client)
    _same_keys(monitor, "monitor")
    _same_keys(_row(monitor, big["passing_99_1"]), "monitor_metric")
    listed = _listed(client, big["passing_99_1"])
    _same_keys(listed, "metric", ignore=("stats", "scoring", "role"))
    _same_keys(listed["stats"], "metric_stats")
    _same_keys(listed["scoring"], "metric_scoring")
    agents = client.get("/api/v1/agents").json()
    assert agents, "the project has an agent"
    _same_keys(agents[0], "agent")


def test_two_of_three_conversations_scored_is_coverage_two_of_three(client):
    """3 conversations, a result on 2 of them: coverage is exactly 2 of 3, 67%; and 2 results are too few to judge."""
    pid = _project(client)
    with session_scope() as db:
        agent = _agent(db, pid)
        mid = _metric(db, pid, "Greeted")
        _call(db, pid, agent, {mid: PAST})
        _call(db, pid, agent, {mid: FAIL})
        _call(db, pid, agent, {})
    copy_to_clickhouse(pid)
    row = _row(_monitor(client), mid)
    assert row["coverage"] == {"scored": 2, "eligible": 3}
    assert (row["passed"], row["failed"], row["errors"]) == (1, 1, 0) and health(row) == "insufficient_data"


def test_period_and_agent_scope_every_column_alike(client):
    """The period and the agent filter the counts and the coverage together; the metric list's numbers are all-time."""
    pid = _project(client)
    with session_scope() as db:
        asha, ravi = _agent(db, pid, "Asha"), _agent(db, pid, "Ravi")
        mid, unlabelled = _metric(db, pid, "Resolved"), _metric(db, pid, "Greeted")
        calls = []
        for _ in range(4):
            calls.append(_call(db, pid, asha, {mid: PAST, unlabelled: PAST}))
        for _ in range(2):
            calls.append(_call(db, pid, asha, {mid: FAIL, unlabelled: PAST}))
        for _ in range(4):
            _call(db, pid, ravi, {mid: PAST, unlabelled: PAST}, ago=timedelta(days=3))
        for _ in range(3):
            _call(db, pid, asha, {mid: FAIL, unlabelled: PAST}, ago=timedelta(days=40))
    copy_to_clickhouse(pid)

    def seen(**params):
        row = _row(_monitor(client, **params), mid)
        return (row["passed"], row["failed"], row["coverage"]["eligible"]) if row else None

    assert seen(days=7) == (8, 2, 10) == seen(days=30)
    assert seen(days=90) == (8, 5, 13)
    assert seen(days=30, agent_id=asha) == (4, 2, 6)
    assert seen(days=90, agent_id=asha) == (4, 5, 9)
    assert seen(days=30, agent_id=ravi) == (4, 0, 4)
    assert _monitor(client, days=7)["range"]["days"] == 7 and _monitor(client, agent_id=asha)["scope"]["agent_id"] == asha

    in_list = _listed(client, mid)["health"]
    assert (in_list["passed"], in_list["failed"]) == (8, 2), "the list's health is the last 30 days, as /monitor opens"

    listed = _listed(client, mid)["stats"]
    assert listed["window"] == "all_time" and listed["evaluations"] == 13 and listed["pass_rate"] == 0.615, "the list's pass rate is all-time (8 of 13), not this period's"

    for call, agrees in zip(calls[:3], (True, True, False)):
        r = client.post("/api/v1/feedback", json={"metric_id": mid, "call_log_id": call, "agrees": agrees, "expected_value": None})
        assert r.status_code == 200, r.text
    stats = _listed(client, mid)["stats"]
    assert (stats["labels"], stats["agreement_labels"], stats["agreement"]) == (3, 3, 0.667), "agreement and how many labels it rests on"
    none = _listed(client, unlabelled)["stats"]
    assert (none["labels"], none["agreement_labels"], none["agreement"]) == (0, 0, None), "no human labels: agreement is null, never 0"


def test_switching_a_metric_off_and_on_again_answers_the_new_state(client):
    pid = _project(client)
    with session_scope() as db:
        mid = _metric(db, pid, "Resolved")
    for enabled in (False, True):
        r = client.patch(f"/api/v1/metrics/{mid}", json={"enabled": enabled})
        assert r.status_code == 200 and r.json()["enabled"] is enabled, r.text
        assert _listed(client, mid)["enabled"] is enabled
