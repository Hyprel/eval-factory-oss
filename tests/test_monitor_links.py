# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What /monitor returns so Overview and Online evals can link and explain exactly:
a /calls link on every tile, metric row and breakdown row that lists what it counts; metrics that measured nothing
with the reason; one target rule and one "too few to judge" threshold; breakdown shares over all calls with a
"(no label)" row; useful breakdown keys first; pass rates that never round a failure away."""
import secrets
from datetime import datetime, timedelta

import pytest
from app.main import app
from app.routers import monitor as monitor_router
from fastapi.testclient import TestClient
from conftest import sign_in
from ovr_seed import seed


@pytest.fixture(scope="module")
def project():
    with TestClient(app) as c:
        sign_in(c, f"Links {secrets.token_hex(4)}")
        pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c, seed(pid)


def _open(c, link) -> int:
    assert link["path"] == "/calls"
    r = c.get("/api/v1/calls", params={**link["query"], "paged": "true", "limit": 1})
    assert r.status_code == 200, (link, r.text)
    return r.json()["total"]


@pytest.mark.parametrize("days", (7, 30, 90))
@pytest.mark.parametrize("scope", ("all", "asha"))
def test_every_link_opens_what_it_counts(project, days, scope):
    c, data = project
    agent = "all" if scope == "all" else data["asha"]
    m = c.get("/api/v1/monitor", params={"days": days, "agent_id": agent}).json()
    t = m["totals"]
    for key in ("calls", "scored", "passed", "failed", "incomplete"):
        link = t["links"][key]
        assert link["query"]["days"] == str(days) and link["query"]["environment"] == "production"
        assert link["query"]["agent_id"] == str(agent)
        assert _open(c, link) == t[key], key
    for row in m["metrics"]:
        counts = {"failed": row["failed"], "passed": row["passed"], "evaluated": row["evaluations"],
                  "not_applicable": row["not_applicable"], "errors": row["errors"]}
        for key, want in counts.items():
            assert _open(c, row["links"][key]) == want, (row["name"], key)
        assert row["link"] in row["links"].values()
    for b in m["breakdowns"]:
        assert sum(v["calls"] for v in b["values"]) == t["calls"], b["key"]
        assert abs(sum(v["share"] for v in b["values"]) - 1) < 0.001 if t["calls"] else True
        for v in b["values"]:
            assert _open(c, v["link"]) == v["calls"], (b["key"], v["value"])


def test_no_agent_on_the_request_links_to_every_agent(project):
    c, _ = project
    m = c.get("/api/v1/monitor", params={"days": 30}).json()
    assert m["totals"]["links"]["calls"]["query"]["agent_id"] == "all"


def test_rules_target_and_too_few(project):
    c, data = project
    m = c.get("/api/v1/monitor", params={"days": 30}).json()
    assert m["rules"] == {"min_scored": 10, "default_target": 0.9}
    rule = next(r for r in m["metrics"] if r["metric_id"] == data["rule"])
    assert (rule["target"], rule["target_source"]) == (0.9, "default")
    assert rule["scored"] == 8 and rule["too_few"] is True
    assert m["totals"]["too_few"] is True and m["totals"]["target"] == 0.9

    alert = c.post("/api/v1/alerts", json={"metric_id": data["rule"], "threshold": 0.95, "window_hours": 24 * 90, "min_evaluations": 1}).json()
    try:
        rule = next(r for r in c.get("/api/v1/monitor", params={"days": 30}).json()["metrics"] if r["metric_id"] == data["rule"])
        assert (rule["target"], rule["target_source"]) == (0.95, "alert")
        assert rule["alert"]["breached"] is True and rule["alert"]["alerts"][0]["id"] == alert["id"]
    finally:
        c.delete(f"/api/v1/alerts/{alert['id']}")


def test_a_metric_that_never_applied_is_listed_with_the_reason(project):
    c, data = project
    m = c.get("/api/v1/monitor", params={"days": 30}).json()
    timing = next(r for r in m["metrics"] if r["metric_id"] == data["timing"])
    assert timing["not_measured"] is True and timing["evaluations"] == 0 and timing["not_applicable"] == 9
    assert timing["not_measured_reason"] == "Not measured on any of the 9 conversations in this period. Most common reason: No timing data in these conversations."
    assert timing["link"] == timing["links"]["not_applicable"]
    rule = next(r for r in m["metrics"] if r["metric_id"] == data["rule"])
    assert rule["not_measured"] is False and rule["not_measured_reason"] is None
    measured = m["totals"]["measured"]
    assert (measured["metrics"], measured["not_measured"]) == (2, 1)
    assert measured["not_measured_names"] == [timing["name"]]


def test_not_measured_reason_is_one_sentence_with_thousands():
    """The row shows the server's sentence as it is: it starts once with "Not measured" and counts read 1,001."""
    def m(na=0, errors=0, missing=0, reasons=(None,)):
        return monitor_router._add_up([])._replace(not_applicable=na, errored=errors, not_derivable=missing), reasons[0]

    def reason(told):
        return monitor_router._not_measured_reason(*told)

    assert reason(m(na=1000, errors=1, reasons=["No timing data."])) == \
        "Not measured on any of the 1,001 conversations in this period. Most common reason: No timing data."
    assert reason(m(na=1234)) == "Not applicable on any of the 1,234 conversations in this period."
    assert reason(m(errors=5000)) == "The judge could not score it on any of the 5,000 conversations in this period."
    assert reason(m(missing=2)) == "Not measured on any of the 2 conversations in this period: they do not hold what it needs."
    assert reason(m(na=1)) == "Not applicable on the one conversation in this period."  # not "any of the 1 conversations"
    # a per-call reason quoted verbatim no longer speaks of "this call" under a period heading
    assert reason(m(na=40, reasons=["No timing was recorded for this call."])) == \
        "Not measured on any of the 40 conversations in this period. Most common reason: No timing was recorded for these conversations."
    assert reason(m(errors=1, reasons=["Nothing to judge in this conversation."])).endswith("Nothing to judge in that conversation.")


def test_latest_call_at_is_the_newest_production_call_in_scope_whatever_the_period(project):
    """Data freshness: the newest production conversation for the scope, even when the period holds none of it."""
    c, data = project
    now = data["now"]

    def latest(days, agent):
        value = c.get("/api/v1/monitor", params={"days": days, "agent_id": agent}).json()["latest_call_at"]
        return datetime.fromisoformat(value) if value else None

    # every agent: the call an hour ago (Meera's UAT call 30 minutes ago and the simulation call never count); any period
    for days in (1, 7, 90):
        got = latest(days, "all")
        assert got is not None and got.utcoffset() == timedelta(0)
        assert abs(got - (now - timedelta(hours=1))) < timedelta(seconds=1)
    # Meera's newest production call is 3 days ago (not her UAT call), so her 1-day period is empty but the date is still there
    assert c.get("/api/v1/monitor", params={"days": 1, "agent_id": data["meera"]}).json()["totals"]["calls"] == 0
    assert abs(latest(1, data["meera"]) - (now - timedelta(days=3))) < timedelta(seconds=1)
    assert latest(30, 999_999_999) is None  # an agent with no conversation


def test_breakdown_has_a_no_label_row_and_shares_of_all_calls(project):
    c, _ = project
    m = c.get("/api/v1/monitor", params={"days": 30}).json()
    tier = next(b for b in m["breakdowns"] if b["key"] == "tier")
    rows = {v["value"]: v for v in tier["values"]}
    assert rows["gold"]["calls"] == 3 and rows["gold"]["share"] == round(3 / 9, 4)
    none = tier["values"][-1]
    assert none["no_label"] is True and none["value"] == "(no label)" and none["calls"] == 4
    assert tier["labelled"] == 5 and tier["total"] == 9


def test_pass_rate_never_rounds_a_failure_away():
    rate = monitor_router._rate
    assert rate(569, 2) == 0.9965          # Tool Calls Succeeded, project 38: not 100%
    assert rate(99999, 1) < 1 and rate(1, 99999) > 0
    assert rate(5, 0) == 1 and rate(0, 5) == 0 and rate(0, 0) is None


def test_breakdown_keys_by_usefulness_not_alphabet():
    """Project 38's keys (reconciliation, 587 calls in 30 days): a constant import label (source_dataset, 585 of 587 one
    value) no longer pushes out transferred_to_human."""
    total = 587

    def vals(**counts):
        return {k: {"value": k, "calls": n, "passed": 0, "failed": 0} for k, n in counts.items()}

    counts = {
        "intent": vals(**{f"i{i}": 70 for i in range(8)}, rest=27),
        "tier": vals(gold=200, silver=200, bronze=187),
        "customer": vals(**{f"c{i}": 9 for i in range(60)}),
        "intent_family": vals(collections=300, servicing=287),
        "recorded_sentiment": vals(Neutral=563, Negative=12),
        "source_dataset": vals(meridian=585, other=2),
        "transferred_to_human": vals(no=487, yes=100),
    }
    keys = monitor_router._breakdown_keys(counts, total)
    assert "source_dataset" not in keys and "transferred_to_human" in keys
    assert keys[:2] == ["intent", "tier"]  # the preferred keys stay first
    assert len(keys) == 6


def test_one_agents_alert_neither_sets_the_all_agents_target_nor_marks_it_breached(project):
    """an alert on one agent watches that agent's calls only. The all-agents row keeps the default target and
    isn't flagged by it; the agent's own view uses it."""
    c, data = project
    agent = data["asha"]
    alert = c.post("/api/v1/alerts", json={"metric_id": data["rule"], "agent_id": agent, "threshold": 0.95,
                                           "window_hours": 24 * 90, "min_evaluations": 1}).json()
    try:
        everyone = next(r for r in c.get("/api/v1/monitor", params={"days": 30}).json()["metrics"] if r["metric_id"] == data["rule"])
        assert (everyone["target"], everyone["target_source"]) == (0.9, "default")
        assert everyone["alert"]["breached"] is False
        assert [a["applies"] for a in everyone["alert"]["alerts"]] == [False]
        own = next(r for r in c.get("/api/v1/monitor", params={"days": 30, "agent_id": agent}).json()["metrics"] if r["metric_id"] == data["rule"])
        assert (own["target"], own["target_source"]) == (0.95, "alert")
        assert [a["applies"] for a in own["alert"]["alerts"]] == [True]
    finally:
        c.delete(f"/api/v1/alerts/{alert['id']}")


def test_a_long_reason_is_cut_at_a_word_with_an_ellipsis():
    """reasons are stored up to 300 characters; a longer one ends at a word with "…", not "marked not ap"."""
    clip = monitor_router._clip
    assert clip("short reason.") == "short reason."
    long = "so the metric is marked not applicable " * 10
    out = clip(long)
    assert out.endswith("…") and len(out) <= 301 and not out[:-1].endswith((" ap", " applic"))
    assert out[:-1].split()[-1] in long.split()
