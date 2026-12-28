# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-4 contract §11 and §13 item 14: one health function, and the same object on every route.

Two groups. The first is the pure function. `TestOnTheRoutes` needs routers/monitor.py, routers/alerts.py and
services/alerts.py, and can be left out with `-k "not OnTheRoutes"`."""
import pytest
from app.db import engine
from background import idle, worker  # noqa: F401
from sqlalchemy import text
from test_b3_4_support import Project, client, turns  # noqa: F401


def health(*args, **kwargs):
    from app.services.health import health as made  # pyright: ignore[reportMissingImports]

    return made(*args, **kwargs)


def field(result, name: str):
    return result[name] if isinstance(result, dict) else getattr(result, name)


# the pure function

TABLE = [(990, 10, 0, "passing"), (10, 0, 990, "cannot_measure"), (0, 0, 1000, "cannot_measure"), (0, 50, 950, "cannot_measure"),
         (790, 210, 0, "failing"), (412, 6, 12, "passing"), (6, 14, 2, "failing"), (2, 17, 0, "insufficient_data")]


@pytest.mark.parametrize("passed,failed,unknown,state", TABLE)
def test_every_row_of_the_table(passed, failed, unknown, state):
    got = health(True, passed, failed, unknown, 0.9)
    applicable = passed + failed + unknown
    assert field(got, "state") == state
    assert [field(got, k) for k in ("passed", "failed", "unknown", "applicable", "target", "min_results")] == [passed, failed, unknown, applicable, 0.9, 20]
    assert field(got, "rate") == (pytest.approx(passed / (passed + failed), abs=1e-4) if passed + failed else None)
    assert field(got, "rate_low") == pytest.approx(passed / applicable, abs=1e-4)
    assert field(got, "rate_high") == pytest.approx((passed + unknown) / applicable, abs=1e-4)


@pytest.mark.parametrize("passed,failed,unknown,target,state", [
    (18, 2, 0, 0.9, "passing"),            # exactly at the target
    (17, 3, 0, 0.9, "failing"),
    (18, 0, 2, 0.9, "passing"),            # rate_low exactly at the target
    (17, 1, 2, 0.9, "cannot_measure"),     # rate_high 0.95, rate_low 0.85
    (0, 2, 18, 0.9, "cannot_measure"),     # rate_high exactly at the target is not failing
    (20, 0, 0, 1.0, "passing"),
    (19, 0, 1, 1.0, "cannot_measure"),
    (19, 1, 0, 1.0, "failing"),
    (0, 20, 0, 0.0, "passing"),
])
def test_the_boundaries(passed, failed, unknown, target, state):
    assert field(health(True, passed, failed, unknown, target), "state") == state


@pytest.mark.parametrize("passed,failed,unknown,target,state", [
    (7, 93, 0, 0.07, "passing"),               # 0.07 * 100 is 7.000000000000001
    (0, 93, 7, 0.07, "cannot_measure"),        # rate_high is the target exactly
    (57, 43, 0, 0.57, "passing"),              # 0.57 * 100 is 56.99999999999999
    (29, 71, 0, 0.29, "passing"),
    (22499, 2501, 0, 0.9, "failing"),          # 0.89996 is below 0.9, though it rounds to it
    (8999, 0, 1001, 0.9, "cannot_measure"),    # 0.8999
])
def test_no_float_or_rounding_surprises(passed, failed, unknown, target, state):
    assert field(health(True, passed, failed, unknown, target), "state") == state


@pytest.mark.parametrize("applicable,min_results,enough", [(19, None, False), (20, None, True), (4, 5, False), (5, 5, True), (1, 1, True)])
def test_exactly_min_results_is_enough(applicable, min_results, enough):
    got = health(True, applicable, 0, 0, 0.9, **({} if min_results is None else {"min_results": min_results}))
    assert field(got, "state") == ("passing" if enough else "insufficient_data")
    assert field(got, "min_results") == (min_results or 20)


def test_unknown_counts_towards_min_results():
    assert field(health(True, 0, 0, 20, 0.9), "state") == "cannot_measure"


def test_rates_over_nothing_are_null():
    got = health(True, 0, 0, 0, 0.9)
    assert field(got, "state") == "insufficient_data"
    assert [field(got, k) for k in ("rate", "rate_low", "rate_high", "applicable")] == [None, None, None, 0]


@pytest.mark.parametrize("counts", [(20, 0, 0), (0, 20, 0), (0, 0, 0)])
def test_off_comes_first(counts):
    assert field(health(False, *counts, 0.9), "state") == "off"


@pytest.mark.parametrize("given,shown", [
    (None, {"error": 0, "not_derivable": 0, "overdue": 0}),
    ({"not_derivable": 5, "overdue": 3}, {"error": 0, "not_derivable": 5, "overdue": 3}),
    ({"error": 8}, {"error": 8, "not_derivable": 0, "overdue": 0}),
], ids=["not given", "two of three", "one of three"])
def test_it_says_what_the_unknown_ones_are(given, shown):
    assert field(health(True, 10, 2, 8, 0.9, unknown_by=given), "unknown_by") == shown


# the same object on the four routes

CODE = """
v = data['metadata'].get('KEY')
if v == 'e':
    raise ValueError('scripted error')
_result = {'p': True, 'f': False}.get(v)
"""
# per metric: how many of 22 conversations pass, fail, error; the rest do not apply
PLAN = {"a": (20, 2, 0), "b": (15, 7, 0), "c": (2, 0, 20), "d": (2, 17, 0)}
STATES = {"a": "passing", "b": "failing", "c": "cannot_measure", "d": "insufficient_data"}


def metadata(i: int) -> dict:
    out = {}
    for key, (passed, failed, errored) in PLAN.items():
        out[key] = "p" if i < passed else "f" if i < passed + failed else "e" if i < passed + failed + errored else "n"
    return out


def found(value, metric_id: int) -> list:
    """Every `health` beside this metric's id, wherever the answer keeps it."""
    out = []
    if isinstance(value, dict):
        if "health" in value and (value.get("metric_id") == metric_id or ("slug" in value and value.get("id") == metric_id)):
            out.append(value["health"])
        for inner in value.values():
            out += found(inner, metric_id)
    elif isinstance(value, list):
        for inner in value:
            out += found(inner, metric_id)
    return out


def the_health(answer, metric_id: int, route: str) -> dict:
    got = found(answer, metric_id)
    assert got, f"{route} has no health for metric {metric_id}"
    assert all(h == got[0] for h in got), f"{route} gives two different objects: {got}"
    return got[0]


class TestOnTheRoutes:
    @pytest.fixture()
    def measured(self, client):
        project = Project(client)
        metrics = {key: project.code_metric(f"health-{key}", CODE.replace("KEY", key)) for key in PLAN}
        alerts = {key: project.post("/api/v1/alerts", {"metric_id": m["id"], "threshold": 0.9, "min_evaluations": 20, "window_hours": 24})
                  for key, m in metrics.items()}
        agent = project.agent()
        for i in range(22):
            project.call(turns(("caller", "Hello"), ("agent", "Hi")), agent, metadata=metadata(i), evaluate="true")
        idle(180)
        return project, metrics, alerts

    def test_every_state_is_the_same_object_on_metrics_alerts_and_monitor(self, measured):
        project, metrics, _ = measured
        answers = {route: project.get(f"/api/v1/{route}") for route in ("metrics", "alerts", "monitor")}
        for key, metric in metrics.items():
            passed, failed, errored = PLAN[key]
            seen = {route: the_health(answer, metric["id"], route) for route, answer in answers.items()}
            got = seen["metrics"]
            assert got["state"] == STATES[key], (key, got)
            assert (got["passed"], got["failed"], got["unknown"], got["applicable"]) == (passed, failed, errored, passed + failed + errored), (key, got)
            assert got["unknown_by"] == {"error": errored, "not_derivable": 0, "overdue": 0}, (key, got)
            assert (got["target"], got["min_results"]) == (0.9, 20), (key, got)
            assert seen["alerts"] == got and seen["monitor"] == got, (key, seen)

    def test_the_overview_gives_the_same_object(self, measured):
        project, metrics, _ = measured
        answer = project.request("GET", "/api/v1/overview")
        if answer.status_code == 404:
            answer = project.request("GET", "/api/v1/overview/voice")
        assert answer.status_code == 200, answer.text[:300]
        listed = project.get("/api/v1/metrics")
        for metric in metrics.values():
            assert the_health(answer.json(), metric["id"], "overview") == the_health(listed, metric["id"], "metrics")

    def test_a_disabled_metric_and_a_disabled_alert_are_off(self, measured):
        project, metrics, alerts = measured
        project.patch(f"/api/v1/alerts/{alerts['a']['id']}", {"enabled": False})
        assert the_health(project.get("/api/v1/alerts"), metrics["a"]["id"], "alerts")["state"] == "off"
        project.patch(f"/api/v1/metrics/{metrics['b']['id']}", {"enabled": False})
        for route in ("metrics", "alerts"):
            assert the_health(project.get(f"/api/v1/{route}"), metrics["b"]["id"], route)["state"] == "off", route

    def test_the_target_is_the_strictest_alert_in_scope(self, measured):
        project, metrics, _ = measured
        project.post("/api/v1/alerts", {"metric_id": metrics["a"]["id"], "threshold": 0.95, "min_evaluations": 20, "window_hours": 24})
        got = the_health(project.get("/api/v1/metrics"), metrics["a"]["id"], "metrics")
        assert (got["target"], got["state"]) == (0.95, "failing"), got

    def test_an_informational_metric_has_no_health(self, client):
        project = Project(client)
        metric = project.code_metric("length", "_result = data['call_duration']", eval_type="numeric", role="informational")
        project.evaluate(project.call(turns(("caller", "Hi"), ("agent", "Hello")), project.agent()))
        listed = [m for m in project.get("/api/v1/metrics") if m["id"] == metric["id"]]
        assert listed and "health" in listed[0] and listed[0]["health"] is None, listed
        assert all(h is None for h in found(project.get("/api/v1/monitor"), metric["id"]))

    def test_a_result_that_is_overdue_is_unknown_and_one_from_before_the_version_is_not(self, client):
        project = Project(client)
        metric = project.code_metric("late", "_result = True")
        alert = project.post("/api/v1/alerts", {"metric_id": metric["id"], "threshold": 0.9, "min_evaluations": 1, "window_hours": 72})
        agent = project.agent()
        overdue, before, fresh = (project.call(turns(("caller", "Hi"), ("agent", "Hello")), agent) for _ in range(3))
        with engine.begin() as conn:  # time passes: the version began 2 hours ago
            conn.execute(text("UPDATE metrics SET created_at = now() - interval '2 hours', updated_at = now() - interval '2 hours' WHERE id = :m"), {"m": metric["id"]})
            conn.execute(text("UPDATE metric_versions SET created_at = now() - interval '2 hours' WHERE metric_id = :m"), {"m": metric["id"]})
            for call, age in ((overdue, "1 hour"), (before, "3 hours"), (fresh, "1 minute")):
                conn.execute(text(f"UPDATE call_logs SET created_at = now() - interval '{age}', last_ingested_at = now() - interval '{age}' WHERE id = :c"),
                             {"c": call})
        got = next(a["health"] for a in project.get("/api/v1/alerts") if a["id"] == alert["id"])
        assert got["unknown_by"]["overdue"] == 1, got
        assert (got["passed"], got["unknown"], got["state"]) == (0, 1, "cannot_measure"), got

    def test_switching_a_metric_on_for_one_agent_leaves_the_others_overdue(self, client):
        """The time a metric was switched on is kept for each agent: that agent's older conversations were not waiting for
        it, and the other agents' still are."""
        project = Project(client)
        metric = project.code_metric("late", "_result = True")
        alert = project.post("/api/v1/alerts", {"metric_id": metric["id"], "threshold": 0.9, "min_evaluations": 1, "window_hours": 72})
        newcomer, veteran = project.agent(), project.agent()

        def switch(agent: int, on: bool):
            answer = project.request("PUT", f"/api/v1/agents/{agent}/metrics/{metric['id']}", json={"on": on})
            assert answer.status_code == 200, answer.text

        def overdue() -> int:
            return next(a["health"] for a in project.get("/api/v1/alerts") if a["id"] == alert["id"])["unknown_by"]["overdue"]

        switch(newcomer, False)
        came = [project.call(turns(("caller", "Hi"), ("agent", "Hello")), agent) for agent in (newcomer, veteran)]
        with engine.begin() as conn:  # time passes: the version began 3 hours ago, both conversations came 1 hour ago
            conn.execute(text("UPDATE metrics SET created_at = now() - interval '3 hours', updated_at = now() - interval '3 hours' WHERE id = :m"), {"m": metric["id"]})
            conn.execute(text("UPDATE metric_versions SET created_at = now() - interval '3 hours' WHERE metric_id = :m"), {"m": metric["id"]})
            for call in came:
                conn.execute(text("UPDATE call_logs SET created_at = now() - interval '1 hour', last_ingested_at = now() - interval '1 hour' WHERE id = :c"),
                             {"c": call})
        assert overdue() == 1  # the veteran's; the metric is off for the newcomer
        switch(newcomer, True)
        assert overdue() == 1, "switching it on for one agent changed what is overdue"
