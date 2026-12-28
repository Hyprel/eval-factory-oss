# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-4 contract §12.1 and §13 items 20 and 18: saved against draft, and the harvester routes gone.

`draft` is sent as a whole metric definition, as the preview route takes one. A `ResultView` has the fields a score has on
`GET /calls/{id}`."""
import json
import re

import pytest
from app.db import engine
from app.main import app
from background import idle, worker  # noqa: F401
from sqlalchemy import event
from test_b3_4_support import Hook, Project, Say, Use, client, evidence, lookups, model, quote, turns, verdict  # noqa: F401

DRAFT = "DRAFT-PROMPT-7f3a"


def draft_of(metric: dict, **more) -> dict:
    return {"name": metric["name"], "type": "llm_judge", "eval_type": "binary", "category": "Quality",
            "prompt": f"{metric['marker']} {DRAFT}: Pass when the caller got a clear next step.", **more}


def case_of(request) -> int:
    found = re.search(r"CASE-(\d\d)", request.user)
    assert found, request.user[:300]
    return int(found.group(1))


def said(view: dict) -> str:
    """pass, fail, error, not_derivable or not_applicable."""
    return str(view["state"])


RESULT_FIELDS = {"state", "status", "value", "passed", "explanation", "evidence", "details", "latency_ms"}


class Comparison:
    """A judge metric over `n` conversations. `saved` and `draft` map a conversation's number to True, False, "cannot_tell"
    or "garbled"; what is not listed passes."""

    def __init__(self, client, fake, n: int = 10, **judge):
        self.project, self.model = Project(client, fake, **judge), fake
        self.saved: dict[int, object] = {}
        self.draft: dict[int, object] = {}
        fake.script = self.answer
        self.metric = self.project.metric()
        agent = self.project.agent()
        self.calls = [self.project.call(turns(("caller", f"CASE-{i:02d} where is my parcel"), ("agent", "It arrives on Friday.")), agent)
                      for i in range(n)]

    def answer(self, request):
        number, drafted = case_of(request), DRAFT in request.system + request.user
        got = (self.draft if drafted else self.saved).get(number, True)
        if got == "garbled":
            return Say("no verdict from me")
        return verdict(got, explanation="Draft wording." if drafted else "Saved wording.",
                       quotes=[quote("supporting" if got is True else "violating", f"CASE-{number:02d} where is my parcel", 0)])

    def score(self, calls=None):
        for call_id in calls if calls is not None else self.calls:
            self.project.evaluate(call_id, self.metric)

    def body(self, calls=None) -> dict:
        return {"metric_id": self.metric["id"], "draft": draft_of(self.metric), "call_ids": calls if calls is not None else self.calls}

    def run(self, calls=None) -> dict:
        answer = self.project.request("POST", "/api/v1/metrics/compare", json=self.body(calls))
        assert answer.status_code == 202, f"{answer.status_code}: {answer.text[:800]}"
        idle(120)
        got = self.project.get(f"/api/v1/metrics/compare/{answer.json()['run_id']}")
        assert got["status"] not in ("queued", "pending", "running"), got["status"]
        return {**got, "run_id": answer.json()["run_id"], "by_call": {row["call_id"]: row for row in got["rows"]}}

    def dashboards(self) -> str:
        calls = [self.project.get(f"/api/v1/calls/{c}") for c in self.calls]
        monitor = self.project.get("/api/v1/monitor")
        monitor.pop("range")  # the period ends now, so it moves between any two reads
        return json.dumps([self.project.get("/api/v1/metrics"), monitor,
                           [{k: c[k] for k in ("status", "success", "unscored", "scores")} for c in calls]], sort_keys=True)


@pytest.fixture()
def flipped(client, model):
    """§13 item 20: ten stored results, six passes and four fails; the draft flips one of each."""
    made = Comparison(client, model)
    made.saved = dict.fromkeys(range(6, 10), False)
    made.draft = {**made.saved, 0: False, 6: True}
    made.score()
    model.clear()
    return made


def test_a_draft_that_flips_two_of_ten(flipped):
    before = flipped.dashboards()
    got = flipped.run()
    summary = got["summary"]
    assert (summary["total"], summary["changed"], summary["newly_failing"], summary["newly_passing"]) == (10, 2, 1, 1), summary
    assert (summary["saved_unknown"], summary["draft_unknown"]) == (0, 0), summary
    assert sorted(got["by_call"]) == sorted(flipped.calls) and len(got["rows"]) == 10
    changed = {c for c, row in got["by_call"].items() if row["changed"]}
    assert changed == {flipped.calls[0], flipped.calls[6]}
    for i, call_id in enumerate(flipped.calls):
        row = got["by_call"][call_id]
        assert said(row["saved"]) == ("pass" if i < 6 else "fail"), (i, row["saved"])
        assert said(row["draft"]) == ("fail" if i in (0, 7, 8, 9) else "pass"), (i, row["draft"])
        for side in ("saved", "draft"):
            assert RESULT_FIELDS <= set(row[side]), (side, sorted(RESULT_FIELDS - set(row[side])))
            assert any(f"CASE-{i:02d}" in q["quote"] for q in evidence(row[side])), (i, side, row[side])
    assert [r for r in flipped.model.requests if DRAFT not in r.system + r.user] == [], "stored results are not judged again"
    assert len(flipped.model.requests) == 10
    assert flipped.dashboards() == before


def test_the_estimate_makes_no_model_call(flipped):
    estimate = flipped.project.post("/api/v1/metrics/compare/estimate", flipped.body())
    idle()
    assert flipped.model.requests == [], "the estimate asked the model"
    assert estimate["model_calls"] == 10 and estimate["tokens_in"] > 0, estimate
    flipped.run()
    [first] = [r for r in flipped.model.requests if "CASE-00" in r.user]
    lines = [line.strip() for line in first.said.splitlines() if "CASE-00" in line or DRAFT in line]
    assert lines and all(line in estimate["prompt"] for line in lines), estimate["prompt"][:1500]
    assert "CASE-01" not in estimate["prompt"], "the prompt is that of the first conversation"


def test_the_cost_is_null_for_a_model_with_no_known_price(client, model):
    made = Comparison(client, model, n=2, provider="custom_openai", model="house-model-7")
    estimate = made.project.post("/api/v1/metrics/compare/estimate", made.body())
    assert estimate["cost_usd"] is None and estimate["model_calls"] == 4, estimate
    assert model.requests == []


def test_a_conversation_without_a_stored_result_is_judged_in_the_run_and_stays_unscored(client, model):
    made = Comparison(client, model, n=3)
    made.saved, made.draft = {2: False}, {2: False, 1: False}
    before = made.dashboards()
    got = made.run()
    assert (got["summary"]["total"], got["summary"]["changed"], got["summary"]["newly_failing"]) == (3, 1, 1), got["summary"]
    assert [said(got["by_call"][c]["saved"]) for c in made.calls] == ["pass", "pass", "fail"]
    assert len(model.requests) == 6
    assert made.dashboards() == before
    assert all(made.project.get(f"/api/v1/calls/{c}")["scores"] == [] for c in made.calls)


def test_unknown_results_are_counted_on_the_side_that_has_them(client, model):
    made = Comparison(client, model, n=4)
    made.saved = {0: "cannot_tell"}
    made.draft = {0: "cannot_tell", 1: "garbled", 2: "cannot_tell"}
    made.score()
    summary = made.run()["summary"]
    assert (summary["saved_unknown"], summary["draft_unknown"], summary["changed"]) == (1, 3, 2), summary
    assert (summary["newly_failing"], summary["newly_passing"]) == (0, 0), summary


def test_a_comparison_reaches_no_alert(client, model):
    with Hook().serve() as hook:
        made = Comparison(client, model, n=3)
        made.draft = dict.fromkeys(range(3), False)
        made.score()
        alert = made.project.post("/api/v1/alerts", {"metric_id": made.metric["id"], "threshold": 0.9, "min_evaluations": 3,
                                                     "window_hours": 24, "webhook_url": f"{hook.url}/hooks/x"})
        def shown() -> dict:  # whatever the alert says about its window and state
            return next(a for a in made.project.get("/api/v1/alerts") if a["id"] == alert["id"])

        before = shown()
        got = made.run()
        idle()
        assert got["summary"]["newly_failing"] == 3
        assert hook.seen == []
        assert shown() == before


def test_both_sides_carry_their_look_ups(client, model):
    project = Project(client, model)

    def answer(request):
        if "read_tool_call" in request.lookups and not request.tool_results:
            return Use(("read_tool_call", {"step": 1}))
        return verdict(True)

    model.script = answer
    metric = project.metric()
    call = project.call(turns(("caller", "CASE-00 where is it"), ("tool", "find_order", {"id": "A1"}, {"note": "x" * 3000}),
                              ("agent", "Friday.")), project.agent())
    project.evaluate(call, metric)
    answered = project.request("POST", "/api/v1/metrics/compare", json={"metric_id": metric["id"], "draft": draft_of(metric), "call_ids": [call]})
    assert answered.status_code == 202, answered.text
    idle()
    [row] = project.get(f"/api/v1/metrics/compare/{answered.json()['run_id']}")["rows"]
    for side in ("saved", "draft"):
        assert [t["tool"] for t in lookups(row[side])] == ["read_tool_call"], (side, row[side])


def test_a_code_draft_shows_its_log(client):
    project = Project(client)
    metric = project.code_metric("has-reply", "_result = True")
    call = project.call(turns(("caller", "Hello"), ("agent", "Hi")), project.agent())
    project.evaluate(call, metric)
    draft = {"name": "has-reply", "type": "custom_code", "eval_type": "binary", "code": "print('draft-log-line')\n_result = False"}
    answered = project.request("POST", "/api/v1/metrics/compare", json={"metric_id": metric["id"], "draft": draft, "call_ids": [call]})
    assert answered.status_code == 202, answered.text
    idle()
    got = project.get(f"/api/v1/metrics/compare/{answered.json()['run_id']}")
    assert got["summary"]["newly_failing"] == 1, got["summary"]
    assert "draft-log-line" in json.dumps(got["rows"][0]["draft"]), got["rows"][0]["draft"]


def test_one_to_fifty_conversations(client, model):
    made = Comparison(client, model, n=51)
    for calls in ([], made.calls):
        for url in ("/api/v1/metrics/compare", "/api/v1/metrics/compare/estimate"):
            answer = made.project.request("POST", url, json=made.body(calls))
            assert answer.status_code == 422, f"{url} with {len(calls)}: {answer.status_code} {answer.text[:300]}"
    assert made.project.post("/api/v1/metrics/compare/estimate", made.body(made.calls[:50]))["model_calls"] == 100
    assert model.requests == []


def test_another_projects_conversation_metric_and_run_are_not_found(client, model):
    mine = Comparison(client, model, n=2)
    theirs = Comparison(client, model, n=1)
    run = mine.run()
    for url in ("/api/v1/metrics/compare", "/api/v1/metrics/compare/estimate"):
        for body in (mine.body([mine.calls[0], theirs.calls[0]]), {**mine.body(), "metric_id": theirs.metric["id"]}):
            answer = mine.project.request("POST", url, json=body)
            assert answer.status_code == 404, f"{url}: {answer.status_code} {answer.text[:300]}"
    assert mine.project.request("GET", f"/api/v1/metrics/compare/{run['run_id']}").status_code == 200
    assert theirs.project.request("GET", f"/api/v1/metrics/compare/{run['run_id']}").status_code == 404


# §13 item 18 (B3-3's change)

class TestHarvesterIsGone:
    def test_its_routes_answer_404_and_no_table_of_it_is_read(self, client):
        project = Project(client)
        statements: list[str] = []

        def note(conn, cursor, statement, *args):
            statements.append(statement)

        event.listen(engine, "before_cursor_execute", note)
        try:
            for url in ("/api/v1/harvester", "/api/v1/intent-harvester", "/api/v1/intent-harvester/status", "/api/v1/intent-harvester/x/sources"):
                assert project.request("GET", url).status_code == 404, url
            assert project.request("POST", "/api/v1/intent-harvester/runs", json={}).status_code == 404
            for url in ("/api/v1/auth/me", "/api/v1/monitor", "/api/v1/metrics"):
                project.get(url)
        finally:
            event.remove(engine, "before_cursor_execute", note)
        assert not [s for s in statements if "harvester" in s.lower()]
        assert not [path for path in app.openapi()["paths"] if "harvest" in path]
