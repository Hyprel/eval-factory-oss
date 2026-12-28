# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Steps a6 and a8 of B2-5: the conversations list and page read ClickHouse, and an edit of a metric starts a new scoring
version. What the contract tests (tests/contract/test_b2_5_*) do not cover."""
from __future__ import annotations

import inspect
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from app import analytics_store, simulation, starter_upgrade
from app.config import settings
from app.db import session_scope
from app.eval.builtin import RETIRED_STARTER_CODE
from app.main import app
from app.models import AlertRule, CallLog, Issue, Metric, MetricVersion, Score, Span
from app.routers import calls_read
from app.routers import metrics as metric_routes
from app.services import backfill, conversations
from app.services import scores as score_store
from app.services.errors import AnalyticsUnavailable
from b2_5_versions_support import WORDS, live, mirror, new_call, new_metric, result, score, sql, verdict, view
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

PHONE = "+91 98765 43210"
STRICTER = {"op": ">=", "value": 5}
READS = ("_query", "_command", "_insert")


def tenant(c: TestClient) -> dict:
    headers = sign_in(None, f"Calls and metrics {secrets.token_hex(4)}")
    return {"headers": headers, "pid": c.get("/api/v1/auth/me", headers=headers).json()["project"]["id"]}


@pytest.fixture()
def client():
    with TestClient(app) as c:
        mine = tenant(c)
        c.headers.update(mine["headers"])
        c.pid = mine["pid"]
        yield c


def ok(answer, status: int = 200):
    assert answer.status_code == status, answer.text
    return answer.json()


def patch(client, mid: int, **fields):
    return ok(client.patch(f"/api/v1/metrics/{mid}", json=fields))


def shown(client, call: int, mid: int) -> dict:
    return next(s for s in ok(client.get(f"/api/v1/calls/{call}"))["scores"] if s["metric_id"] == mid)


def listed(client, **params) -> list[int]:
    return [c["id"] for c in ok(client.get("/api/v1/calls", params=params))]


@pytest.fixture()
def down(monkeypatch):
    """ClickHouse answers nothing from `down()` on; `down.back()` ends that."""
    real = {name: getattr(analytics_store, name) for name in READS}

    def refuse(*_a, **_k):
        raise AnalyticsUnavailable("Results cannot be read right now.")

    def start():
        for name in READS:
            monkeypatch.setattr(analytics_store, name, refuse)

    def back():
        for name, made in real.items():
            monkeypatch.setattr(analytics_store, name, made)

    start.back = back
    return start


@pytest.fixture()
def queue(monkeypatch):
    """The queue of a server that has workers: it keeps the job, and nobody runs it."""
    jobs: list[dict] = []
    monkeypatch.setattr(metric_routes.jobs, "enqueue", lambda db, task, **args: jobs.append({"task": task, **args}) or True)
    return jobs


# editing a metric


def test_an_edit_says_what_scoring_the_others_costs(client):
    mid, calls = new_metric(client), [new_call(client.pid, environment="production") for _ in range(5)]
    new_call(client.pid, environment="uat")
    for call in calls:
        score(call, result(mid, 4))
    assert ok(client.get(f"/api/v1/metrics/{mid}"))["scoring"] == {
        "version": 1, "judging": 0, "coverage": {"scored": 5, "eligible": 5}, "to_score": 0, "model_calls": 0, "copying": 0, "several_per_call": True}
    assert patch(client, mid, prompt="Rate the tone.")["scoring"] == {
        "version": 2, "judging": 0, "coverage": {"scored": 0, "eligible": 5}, "to_score": 5, "model_calls": 5, "copying": 0, "several_per_call": True}
    score(calls[1], result(mid, 4))
    [listed_] = [m for m in ok(client.get("/api/v1/metrics")) if m["id"] == mid]
    assert listed_["scoring"]["coverage"] == {"scored": 1, "eligible": 5} and listed_["stats"]["evaluations"] == 1
    with session_scope() as db:
        left = score_store.without_result(db, db.get_one(Metric, mid), simulation.production())
        assert left == sorted({*calls} - {calls[1]}, reverse=True) and len(left) == listed_["scoring"]["to_score"]
        assert score_store.without_result(db, db.get_one(Metric, mid), simulation.production(), limit=2) == left[:2]
    assert patch(client, mid, type="custom_code", code="_result = 4")["scoring"]["model_calls"] == 0


def test_restoring_a_version_is_an_edit(client):
    mid, call = new_metric(client), new_call(client.pid)
    score(call, result(mid, 4))
    patch(client, mid, pass_condition=STRICTER)
    assert (live(mid), verdict(call)) == (2, False)
    back = ok(client.post(f"/api/v1/metrics/{mid}/versions/1/restore"))
    assert (back["scoring"]["version"], back["scoring"]["judging"], live(mid)) == (3, 0, 3)  # only the rule differs: judged again
    assert shown(client, call, mid)["passed"] is verdict(call) is mirror(call, mid).passed is True
    patch(client, mid, prompt="Rate the tone.")
    assert ok(client.post(f"/api/v1/metrics/{mid}/versions/1/restore"))["scoring"]["coverage"]["scored"] == 0
    assert shown(client, call, mid)["stale"] and verdict(call) is True


def test_many_results_wait_for_the_job_and_no_page_shows_a_part(client, queue, monkeypatch):
    mid, calls = new_metric(client), [new_call(client.pid) for _ in range(3)]
    for call in calls:
        score(call, result(mid, 4))
    monkeypatch.setattr(score_store, "RESTATE_IN_SAVE", 2)
    saved = patch(client, mid, pass_condition=STRICTER)
    assert (saved["scoring"]["version"], saved["scoring"]["judging"], saved["pass_condition"]) == (1, 3, STRICTER)
    assert queue == [{"task": "restate_metric", "metric_id": mid, "from_version": 1, "to_version": 2, "schedule_in_s": 0}]
    late = new_call(client.pid)
    score(late, result(mid, 4))  # scored with the new rule while no worker runs: it is shown, by the rule that counts
    for call in [*calls, late]:
        assert (shown(client, call, mid)["passed"], shown(client, call, mid)["stale"]) == (True, False)
    assert [verdict(c) for c in calls] == [True] * 3
    assert ok(client.get(f"/api/v1/metrics/{mid}"))["stats"]["pass_rate"] == 1.0
    job = queue[0]
    score_store.restate_metric(job["metric_id"], job["from_version"], job["to_version"])
    assert [verdict(c) for c in [*calls, late]] == [shown(client, c, mid)["passed"] for c in [*calls, late]] == [False] * 4
    done = ok(client.get(f"/api/v1/metrics/{mid}"))
    assert (done["stats"]["pass_rate"], done["scoring"]["version"], done["scoring"]["judging"]) == (0.0, 2, 0)


def test_few_results_are_judged_in_the_save_with_a_job_behind_it(client, queue):
    mid, call = new_metric(client), new_call(client.pid)
    score(call, result(mid, 4))
    assert patch(client, mid, pass_condition=STRICTER)["scoring"]["judging"] == 0
    assert [j["schedule_in_s"] for j in queue] == [metric_routes.JOB_AFTER_S] and verdict(call) is False
    assert score_store.restate_metric(mid, 1, 2) == 0


@pytest.mark.parametrize("repaired_by", ["the next save", "the copy command"])
def test_an_edit_while_clickhouse_is_down_is_saved_and_only_late(client, down, repaired_by):
    mid, call = new_metric(client), new_call(client.pid)
    score(call, result(mid, 4))
    down()
    saved = patch(client, mid, pass_condition=STRICTER)
    assert saved["pass_condition"] == STRICTER
    assert saved["scoring"] == {"version": 1, "judging": 1, "coverage": None, "to_score": None, "model_calls": None, "copying": 0, "several_per_call": True}
    assert verdict(call) is True and live(mid) == 1
    down.back()
    assert shown(client, call, mid)["passed"] is True
    if repaired_by == "the next save":
        patch(client, mid, category="Tone")
    else:
        backfill.run(client.pid)
    assert (live(mid), verdict(call), shown(client, call, mid)["passed"]) == (2, False, False)


def test_a_prompt_edit_while_clickhouse_is_down_moves_the_version_at_once(client, down):
    mid = new_metric(client)
    down()
    assert patch(client, mid, prompt="Rate the tone.")["scoring"]["version"] == 2


def test_people_editing_at_once_get_a_version_each_and_the_last_rule_counts(client):
    mid, calls = new_metric(client), [new_call(client.pid) for _ in range(4)]
    for value, call in enumerate(calls, 2):
        score(call, result(mid, value))
    with ThreadPoolExecutor(6) as pool:
        saved = list(pool.map(lambda i: patch(client, mid, pass_condition={"op": ">=", "value": i % 5 + 1}, note=str(i)), range(12)))
    assert len(saved) == 12
    with session_scope() as db:
        versions = list(db.scalars(select(MetricVersion.version).where(MetricVersion.metric_id == mid).order_by(MetricVersion.version)))
        metric = db.get_one(Metric, mid)
        assert versions == list(range(1, metric.version + 1)) and metric.scoring_version == metric.version
        least = metric.pass_condition["value"]
    assert [shown(client, c, mid)["passed"] for c in calls] == [verdict(c) for c in calls] == [v >= least for v in (2, 3, 4, 5)]


def test_the_second_of_two_editors_is_told(client):
    mid = new_metric(client)
    seen = ok(client.get(f"/api/v1/metrics/{mid}"))["updated_at"]
    after = patch(client, mid, pass_condition=STRICTER, base_updated_at=seen)["updated_at"]
    assert client.patch(f"/api/v1/metrics/{mid}", json={"prompt": "Mine.", "base_updated_at": seen}).status_code == 409
    patch(client, mid, prompt="Mine.", base_updated_at=after)  # judging the results again was no edit


def test_a_deleted_metric_is_gone_everywhere_but_on_its_conversations(client):
    mid, call = new_metric(client, name="Solved"), new_call(client.pid)
    score(call, result(mid, 1))
    with session_scope() as db:
        db.add(AlertRule(project_id=client.pid, name="Drops", metric_id=mid))
    assert ok(client.delete(f"/api/v1/metrics/{mid}")) == {"ok": True, "scores_removed": 0, "calls": 1}
    assert (verdict(call), listed(client, metric_id=mid)) == (None, [])
    page = ok(client.get(f"/api/v1/calls/{call}"))
    assert [(s["value"], s["counts"], s["not_counted"]) for s in page["scores"]] == [(1, False, "metric deleted: not counted")]
    assert ok(client.get("/api/v1/calls"))[0]["failed_metrics"] == [] and ok(client.get("/api/v1/alerts")) == []
    for method, path, body in (("GET", "", None), ("PATCH", "", {"name": "x"}), ("DELETE", "", None), ("GET", "/versions", None),
                               ("POST", "/versions/1/restore", None), ("POST", "/duplicate", None)):
        assert client.request(method, f"/api/v1/metrics/{mid}{path}", json=body).status_code == 404, (method, path)
    again = new_metric(client, name="Solved")
    score(call, result(again, 5))
    with session_scope() as db:
        assert score_store.stored_results(db, call_log_id=call)["solved"]["value"] == 5  # not the deleted one's, which had the same slug
        assert score_store.failures(db, [call]) == {}


def test_a_library_metric_can_be_added_again_after_it_was_deleted(client):
    key = ok(client.get("/api/v1/metrics/library"))["items"][0]["key"]
    [first] = ok(client.post("/api/v1/metrics/library/install", json={"keys": [key]}))["installed"]
    ok(client.delete(f"/api/v1/metrics/{first['id']}"))
    [again] = ok(client.post("/api/v1/metrics/library/install", json={"keys": [key]}))["installed"]
    assert again["slug"] == first["slug"] and again["id"] != first["id"]


def test_an_issue_of_a_deleted_metric_lives_on_without_it(client):
    mid = new_metric(client)
    agent = ok(client.post("/api/v1/agents", json={"name": "Asha", "provider": "custom", "channel": "voice"}))["id"]
    with session_scope() as db:
        issue = Issue(project_id=client.pid, agent_id=agent, title="Synthetic", cause="synthetic", metric_id=mid, metric_name="Quality")
        db.add(issue)
        db.flush()
        kept = issue.id
    ok(client.delete(f"/api/v1/metrics/{mid}"))
    with session_scope() as db:
        assert (db.get_one(Issue, kept).metric_id, db.get_one(Issue, kept).metric_name) == (None, "Quality")


def test_an_upgraded_starter_metric_starts_a_new_version(client):
    key, retired = next(iter(RETIRED_STARTER_CODE.items()))
    mid = new_metric(client, type="custom_code", eval_type="numeric", code=retired[0], pass_condition={})
    sql("UPDATE metrics SET builtin_key = :k, scoring_version = NULL WHERE id = :m", k=key, m=mid)
    call = new_call(client.pid)
    score(call, result(mid, 4))
    with session_scope() as db:
        assert mid in starter_upgrade.upgrade_starter_metrics(db)["upgraded"]
    assert live(mid) == 2 and shown(client, call, mid)["stale"]


# the list and the page


def test_words_are_searched_in_the_last_31_days_unless_a_date_is_given(client):
    now, word = datetime.now(timezone.utc), f"zebra{secrets.token_hex(3)}"
    said = [{**WORDS[0], "content": f"Is the {word.upper()} here?"}, WORDS[1]]
    near, far = (new_call(client.pid, transcript=said, call_started_at=now - timedelta(days=d)) for d in (30, 40))
    with session_scope() as db:
        far_id = db.get_one(CallLog, far).external_id
    page = ok(client.get("/api/v1/calls", params={"q": word, "paged": True}))
    assert [c["id"] for c in page["items"]] == [near] and page["total"] == 1
    assert abs(datetime.fromisoformat(page["searched_from"]) - (now - timedelta(days=31))) < timedelta(minutes=1)
    assert listed(client, q=word, days=60) == [near, far]
    assert listed(client, q=word, **{"from": (now - timedelta(days=45)).isoformat(), "to": (now - timedelta(days=35)).isoformat()}) == [far]
    assert listed(client, q=far_id) == [far]  # an id at any time
    assert "searched_from" not in ok(client.get("/api/v1/calls", params={"paged": True}))


def test_the_search_finds_what_the_visible_version_says(client):
    word = f"giraffe{secrets.token_hex(3)}"
    call, waiting = new_call(client.pid), new_call(client.pid, copied=False, transcript=[{**WORDS[0], "content": f"Old {word}_1"}])
    with session_scope() as db:
        conversations.set_transcript(db, db.get_one(CallLog, call), [{**WORDS[0], "content": f"My {word}"}])
        db.commit()
        assert listed(client, q=word) == [waiting, call]
        conversations.set_transcript(db, db.get_one(CallLog, call), WORDS)
    assert listed(client, q=word) == [waiting] and listed(client, q=f"{word}%") == [] == listed(client, q=f"{word}x1")


def test_the_page_says_what_clickhouse_holds_and_the_old_column_until_it_is_copied(client):
    copied, waiting = new_call(client.pid), new_call(client.pid, copied=False)
    sql("UPDATE call_logs SET transcript = '[]' WHERE id = :c", c=copied)
    for call in (copied, waiting):
        page = ok(client.get(f"/api/v1/calls/{call}"))
        assert [(t["role"], t["content"]) for t in page["transcript"]] == [("caller", WORDS[0]["content"]), ("agent", WORDS[1]["content"])]
    assert {c["id"]: c["turns"] for c in ok(client.get("/api/v1/calls"))} == {copied: 2, waiting: 2}


def test_a_filter_finds_conversations_that_are_not_copied_yet(client):
    mid, copied, waiting = new_metric(client), new_call(client.pid), new_call(client.pid, copied=False)
    score(copied, result(mid, 4))
    with session_scope() as db:
        db.add(Score(project_id=client.pid, call_log_id=waiting, **result(mid, 4)))
    other = new_call(client.pid)
    assert listed(client, metric_id=mid, metric_passed=True) == listed(client, metric_id=mid, metric_value="4") == [waiting, copied]
    assert listed(client, metric_id=mid, no_label=True) == [other] and listed(client, metric_id=mid, metric_passed=False) == []
    assert ok(client.get(f"/api/v1/metrics/{mid}"))["stats"]["evaluations"] == 2


def test_the_date_filter_goes_by_the_first_start(client):
    now = datetime.now(timezone.utc)
    call = new_call(client.pid, call_started_at=now - timedelta(days=10))
    sql("UPDATE call_logs SET call_started_at = now() WHERE id = :c", c=call)
    assert listed(client, days=5) == [] and listed(client, days=12) == [call]


def test_a_list_of_many_rows_asks_clickhouse_a_few_times(client, monkeypatch):
    mid, calls = new_metric(client), [new_call(client.pid) for _ in range(30)]
    for call in calls:
        score(call, result(mid, 1))
    asked, ask = [], analytics_store._query
    monkeypatch.setattr(analytics_store, "_query", lambda *a, **k: asked.append(a[0]) or ask(*a, **k))
    found = ok(client.get("/api/v1/calls"))
    # the turn counts, the results, and the words of the rows with no summary or intent to title them (one question for all 30)
    assert len(found) == 30 and len(asked) == 3 and all(len(c["failed_metrics"]) == 1 for c in found)
    assert {(c["title"], c["title_source"]) for c in found} == {(WORDS[0]["content"], "first_message")}  # read from ClickHouse, not per row
    asked.clear()
    with session_scope() as db:
        texts = conversations.transcripts_of(db, list(db.scalars(select(CallLog).where(CallLog.id.in_(calls)))))
    assert len(asked) == 1 and {len(t) for t in texts.values()} == {2} and set(texts) == set(calls)


def test_a_conversation_with_only_a_persons_turns_still_waits_for_its_metrics(client):
    new_metric(client)
    call = new_call(client.pid, transcript=[{"role": "human_agent", "content": "Good morning.", "start_time": 0, "end_time": 1}])
    [row] = ok(client.get("/api/v1/calls"))
    unscored = ok(client.get(f"/api/v1/calls/{call}"))["unscored_metrics"]
    assert (row["turns"], row["metrics_not_scored"]) == (0, len(unscored)) and unscored


def test_without_clickhouse_a_page_says_so_and_a_delete_still_works(client, down):
    mid, call = new_metric(client), new_call(client.pid)
    score(call, result(mid, 4))
    down()
    for path in (f"/calls/{call}", "/calls", "/calls?q=order", f"/calls?metric_id={mid}", "/metrics", f"/metrics/{mid}"):
        answer = client.get(f"/api/v1{path}")
        assert (answer.status_code, set(answer.json()), answer.headers["retry-after"]) == (503, {"detail"}, "5"), path
    ok(client.delete(f"/api/v1/calls/{call}"))
    ok(client.delete(f"/api/v1/metrics/{mid}"))
    with session_scope() as db:
        assert db.get(CallLog, call) is None


def test_nothing_that_asks_clickhouse_runs_on_the_event_loop():
    for route in (calls_read.list_calls, calls_read.get_call, calls_read.update_call, calls_read.delete_call, metric_routes.list_metrics,
                  metric_routes.get_metric, metric_routes.update_metric, metric_routes.restore, metric_routes.delete_metric):
        assert not inspect.iscoroutinefunction(route), route.__name__


# masking


def test_a_conversation_from_before_masking_is_masked_when_scoring_copies_it(client, monkeypatch):
    mid = new_metric(client)
    fields = {"transcript": [{**WORDS[0], "content": f"Call me on {PHONE}"}, WORDS[1]], "call_metadata": {"note": f"ring {PHONE}", "plan": "gold"},
              "ended_reason": f"asked for {PHONE}"}
    call = new_call(client.pid, copied=False, **fields)
    at = datetime(2026, 5, 6, 9, tzinfo=timezone.utc)
    with session_scope() as db:
        db.add(Span(project_id=client.pid, trace_id=secrets.token_hex(16), span_id=secrets.token_hex(8), source="otel", call_log_id=call, name="llm", kind="LLM",
                    start_time=at, end_time=at, input=f"user: {PHONE}", output="ok", attributes={"caller": PHONE}))
    monkeypatch.setattr(settings, "pii_masking", True)
    score(call, result(mid, 4))  # through ensure_in_clickhouse

    def held() -> str:
        with session_scope() as db:
            stored = db.get_one(CallLog, call)
            assert (stored.transcript, stored.call_metadata, stored.ended_reason) == tuple(fields.values())  # Postgres stays as it is
            ref = conversations.ref_of(stored)
        steps, fact = analytics_store.read_steps([ref])[call], analytics_store.read_fact(ref)
        assert len(steps) == 3 and fact.metadata["plan"] == "gold"
        kept = [*steps, fact, *analytics_store.read_scores([ref])[call]]
        return json.dumps([r.model_dump(mode="json") for r in kept])

    assert "98765" not in held() and "43210" not in held()
    with session_scope() as db:  # and when its summary is written again later
        db.get_one(CallLog, call).agent_version = "2"
        conversations.write_fact(db, db.get_one(CallLog, call))
        conversations.publish(db, db.get_one(CallLog, call))
    assert "98765" not in held() and "43210" not in held()


def test_a_conversation_that_cannot_be_masked_is_not_copied(client, monkeypatch):
    call = new_call(client.pid, copied=False)
    monkeypatch.setattr(settings, "pii_masking", True)

    def refuses(*_a):
        raise conversations.intake_mask.MaskingQuarantinedError("no")

    monkeypatch.setattr(conversations.intake_mask, "mask_record", refuses)
    with pytest.raises(conversations.intake_mask.MaskingQuarantinedError), session_scope() as db:
        conversations.ensure_in_clickhouse(db, db.get_one(CallLog, call))
    with session_scope() as db:
        assert db.get_one(CallLog, call).content_version == 0


# two projects


def test_no_route_shows_or_changes_another_projects_conversations_or_metrics(client):
    word = f"okapi{secrets.token_hex(3)}"
    mid, call = new_metric(client), new_call(client.pid, transcript=[{**WORDS[0], "content": word}])
    score(call, result(mid, 4))
    other = tenant(client)
    agent = ok(client.post("/api/v1/agents", json={"name": "Theirs", "provider": "custom", "channel": "voice"}, headers=other["headers"]))["id"]

    def ask(method: str, path: str, **kwargs):
        return client.request(method, f"/api/v1{path}", headers=other["headers"], **kwargs)

    draft = {"name": "D", "type": "llm_judge", "prompt": "x"}
    for method, path, body in [
        ("GET", f"/calls/{call}", None), ("PATCH", f"/calls/{call}", {"agent_id": None}), ("DELETE", f"/calls/{call}", None),
        ("GET", f"/metrics/{mid}", None), ("PATCH", f"/metrics/{mid}", {"pass_condition": STRICTER}), ("DELETE", f"/metrics/{mid}", None),
        ("POST", f"/metrics/{mid}/duplicate", None), ("GET", f"/metrics/{mid}/versions", None), ("POST", f"/metrics/{mid}/versions/1/restore", None),
        ("PUT", f"/agents/{agent}/metrics/{mid}", {"on": False}), ("POST", "/metrics/preview", {"metric_id": mid, "call_ids": [call]}),
        ("POST", "/metrics/render-prompt", {"metric": draft, "call_id": call}),
    ]:
        assert ask(method, path, json=body).status_code == 404, (method, path)
    assert ok(ask("POST", "/metrics/preview", json={"metric": draft, "call_ids": [call]}))["results"] == []
    for params in ({}, {"q": word}, {"metric_id": mid}, {"metric_id": mid, "metric_passed": True}, {"metric_id": mid, "no_label": True}):
        assert ok(ask("GET", "/calls", params=params)) == [], params
    assert mid not in [m["id"] for m in ok(ask("GET", "/metrics"))]
    assert listed(client, q=word) == listed(client, metric_id=mid, metric_passed=True) == [call]
    assert (live(mid), verdict(call), view(call, mid)["passed"]) == (1, True, True)
    ok(ask("GET", f"/agents/{agent}/metrics"))
    assert mid not in [m["id"] for m in ok(ask("GET", f"/agents/{agent}/metrics"))["metrics"]]
    assert client.get(f"/api/v1/agents/{agent}/metrics").status_code == client.put(f"/api/v1/agents/{agent}/metrics-scope", json={"own_only": True}).status_code == 404


def test_what_a_turn_said_beside_its_words_comes_back(client):
    said = [{"role": "agent", "content": "Hello.", "start_time": None, "end_time": None, "indic_text": "नमस्ते"},
            {"role": "tool_call", "content": "find({})", "start_time": 1.0, "end_time": 1.0, "data": {"id": "t1", "name": "find", "arguments": {}}},
            {"role": "tool_result", "content": "none", "start_time": 2.0, "end_time": 2.0,
             "data": {"id": "t1", "name": "find", "result": "none", "is_error": False, "stand_in": True}}]
    call = new_call(client.pid, transcript=said)
    assert ok(client.get(f"/api/v1/calls/{call}"))["transcript"] == said
