# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-5, first part, put together: what the workers, the dashboards and the metric versions do to each other."""
from __future__ import annotations

import asyncio
import json
import secrets
from concurrent.futures import ThreadPoolExecutor

import pytest
from app import analytics_store
from app.config import settings
from app.db import session_scope
from app.eval import engine
from app.main import app
from app.models import AlertRule, CallLog, Metric
from app.services import alerts, conversations, ingest, rescore
from app.services import scores as score_store
from app.services.errors import AnalyticsUnavailable, Busy
from b2_5_versions_support import WORDS, live, mirror, new_call, new_metric, result, rows, score, verdict
from background import idle, worker  # noqa: F401
from conftest import sign_in
from fastapi.testclient import TestClient

PHONE = "+91 98765 43210"


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Combined {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def ok(answer, status: int = 200):
    assert answer.status_code == status, answer.text
    return answer.json()


@pytest.fixture()
def judge(monkeypatch):
    """Scores a conversation with 4 and writes down which; `broken`: those it cannot score."""
    asked: list[int] = []

    async def evaluate(call_id, only_ids=None):
        asked.append(call_id)
        await asyncio.sleep(0)
        if call_id in evaluate.broken:
            raise RuntimeError("synthetic")
        if evaluate.away:
            raise AnalyticsUnavailable("synthetic")
        await asyncio.to_thread(score, call_id, result(only_ids[0], 4))

    evaluate.broken, evaluate.away, evaluate.asked = set(), False, asked
    monkeypatch.setattr(engine, "evaluate_call", evaluate)
    return evaluate


def customers(pid: int, n: int) -> list[int]:
    return [new_call(pid, environment="production") for _ in range(n)]


# "Score the others"


def test_the_others_are_all_those_without_a_result_and_each_is_scored_once(client, judge, monkeypatch):
    monkeypatch.setattr(rescore, "STEP", 7)
    mid, calls = new_metric(client), customers(client.pid, 20)
    new_call(client.pid, environment="uat")
    for call in calls[5:8]:
        score(call, result(mid, 4))
    judge.broken = {calls[2]}
    said = ok(client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}))
    assert said["queued"] == {"calls": 17} and said["progress"]["total"] == 17
    idle()
    assert sorted(judge.asked) == sorted({*calls} - {*calls[5:8]})
    ended = ok(client.get(f"/api/v1/metrics/{mid}/backfill"))
    assert not ended["running"] and (ended["progress"]["done"], ended["progress"]["failed"]) == (17, 1)
    assert ok(client.get(f"/api/v1/metrics/{mid}"))["scoring"]["to_score"] == 1  # the one that broke can be asked for again
    judge.broken = set()
    assert ok(client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}))["queued"] == {"calls": 1}
    idle()
    assert client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}).json()["detail"] == rescore.NONE_LEFT


def test_more_than_500_can_be_scored(client, monkeypatch):
    mid = new_metric(client)
    monkeypatch.setattr(score_store, "without_result", lambda db, m, *_, limit=None: list(range(100_000, 0, -1))[:limit])
    monkeypatch.setattr(rescore, "_next", lambda db, run: None)
    said = ok(client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}))
    assert said["queued"] == {"calls": 100_000}


def test_pressed_by_several_at_once_one_run_starts(client, judge):
    mid, _ = new_metric(client), customers(client.pid, 3)
    with ThreadPoolExecutor(4) as pool:
        said = sorted(pool.map(lambda _: client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}).status_code, range(4)))
    idle()
    assert said == [200, 409, 409, 409] and len(judge.asked) == 3


def test_one_that_was_scored_meanwhile_is_not_paid_for_again(client, judge, monkeypatch):
    monkeypatch.setattr(rescore, "STEP", 2)
    mid, calls = new_metric(client), customers(client.pid, 6)
    real = score_store.without_result

    def and_then(db, metric, *where, limit=None):
        found = real(db, metric, *where, limit=limit)
        if limit and calls[0] not in found:
            score(calls[0], result(mid, 5))  # the oldest, which would be the last
        return found

    monkeypatch.setattr(score_store, "without_result", and_then)
    ok(client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}))
    idle()
    assert sorted(judge.asked) == calls[1:]


def test_while_clickhouse_is_away_the_run_waits_instead_of_paying(client, judge):
    mid, calls = new_metric(client), customers(client.pid, 12)
    judge.away = True
    ok(client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}))
    idle()  # its attempts follow each other at once here
    run = ok(client.get(f"/api/v1/metrics/{mid}/backfill"))["progress"]
    assert (run["done"], run["failed"]) == (0, 0) and len(judge.asked) <= 4 * rescore.PARALLEL
    judge.away = False
    judge.asked.clear()
    ok(client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}))
    idle()
    assert sorted(judge.asked) == calls


# scoring while a metric is edited


def test_a_late_result_of_the_old_prompt_does_not_replace_the_new_one(client):
    """Two jobs score one conversation: its own, which began before the edit, and "Score the others"."""
    mid, call = new_metric(client), new_call(client.pid, environment="production")
    old = result(mid, 5)
    ok(client.patch(f"/api/v1/metrics/{mid}", json={"prompt": "Rate the tone."}))
    score(call, result(mid, 1))
    score(call, old)
    kept = mirror(call, mid)
    assert kept is not None and (kept.metric_version, kept.value, verdict(call)) == (2, 1, False)
    assert rows(call, mid) == {1: (5, "pass"), 2: (1, "fail")}
    [shown] = [s for s in ok(client.get(f"/api/v1/calls/{call}"))["scores"] if s["metric_id"] == mid]
    assert (shown["value"], shown["passed"], shown["stale"]) == (1, False, False)


def test_a_rescore_during_a_restatement_loses_no_result(client, judge, monkeypatch):
    monkeypatch.setattr(score_store, "RESTATE_IN_SAVE", 0)
    monkeypatch.setattr(score_store, "RESTATE_BATCH", 2)
    mid, calls = new_metric(client), customers(client.pid, 12)
    for call in calls[:6]:
        score(call, result(mid, 3))
    real, others = score_store._restate, []

    def meanwhile(*args):
        written = real(*args)
        if not others:
            others.append(ThreadPoolExecutor(1).submit(lambda: [score(c, result(mid, 4)) for c in calls[6:]]))
        return written

    monkeypatch.setattr(score_store, "_restate", meanwhile)
    ok(client.patch(f"/api/v1/metrics/{mid}", json={"pass_condition": {"op": ">=", "value": 4}}))
    idle()
    others[0].result(20)
    assert live(mid) == 2
    assert [verdict(c) for c in calls] == [False] * 6 + [True] * 6
    seen = ok(client.get("/api/v1/monitor"))["metrics"]
    assert [(m["passed"], m["failed"], m["coverage"]) for m in seen] == [(6, 6, {"scored": 12, "eligible": 12})]


# the limit on pages that wait for ClickHouse


@pytest.fixture()
def full(monkeypatch):
    """Every turn is taken."""
    monkeypatch.setattr(analytics_store, "PAGE_WAIT_S", 0.05)
    for _ in range(analytics_store.PAGES_AT_ONCE):
        assert analytics_store._pages.acquire(timeout=5)
    yield
    for _ in range(analytics_store.PAGES_AT_ONCE):
        analytics_store._pages.release()


def test_with_all_turns_taken_a_page_says_so_and_an_edit_is_still_saved(client, full, monkeypatch):
    from app.routers import metrics as metric_routes

    monkeypatch.setattr(metric_routes, "JOB_AFTER_S", 0)
    mid, call = new_metric(client), new_call(client.pid, environment="production")
    score(call, result(mid, 3))
    for path in ("/calls", f"/calls/{call}", "/metrics", f"/metrics/{mid}", "/monitor", "/traces"):
        answer = client.get(f"/api/v1{path}")
        assert answer.status_code == 503 and answer.headers["Retry-After"] == "1", path
    saved = ok(client.patch(f"/api/v1/metrics/{mid}", json={"pass_condition": {"op": ">=", "value": 4}}))
    assert saved["version"] == 2 and saved["scoring"]["coverage"] is None
    idle()  # jobs take no turn
    assert (live(mid), verdict(call)) == (2, False)
    assert client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}).status_code == 503
    with pytest.raises(Busy), analytics_store.page():
        pass


def test_a_write_that_broke_off_counts_nowhere(client):
    """Rows in ClickHouse of a conversation that Postgres says is not copied yet."""
    mid, call = new_metric(client), new_call(client.pid, environment="production")
    score(call, result(mid, 4))
    with session_scope() as db:
        db.get_one(CallLog, call).content_version = 0
    m = ok(client.get(f"/api/v1/metrics/{mid}"))
    assert m["stats"]["evaluations"] == 1  # the stored result, once
    assert [c["id"] for c in ok(client.get("/api/v1/calls", params={"metric_id": mid, "metric_passed": True}))] == [call]
    with session_scope() as db:
        assert score_store.without_result(db, db.get_one(Metric, mid)) == []


def test_results_of_named_metrics_only(client):
    one, two, call = new_metric(client), new_metric(client), new_call(client.pid)
    score(call, result(one, 4), result(two, 5))
    with session_scope() as db:
        ref = conversations.ref_of(db.get_one(CallLog, call))
    assert {r.metric_id for r in analytics_store.read_scores([ref])[call]} == {one, two}
    assert {r.metric_id for r in analytics_store.read_scores([ref], metric_ids=[two])[call]} == {two}
    assert analytics_store.read_scores([ref], metric_ids=[]) == {call: []}


# what else the parts share


def test_an_archived_metric_is_watched_by_no_alert(client):
    mid = new_metric(client)
    ok(client.delete(f"/api/v1/metrics/{mid}"))
    with session_scope() as db:
        rule = AlertRule(project_id=client.pid, metric_id=mid, name="Left behind", threshold=0.9, webhook_url="https://example.invalid/hook", last_status="ok")
        db.add(rule)
        db.flush()
        assert alerts._alert_state(db, rule)["reason"] == "The metric was deleted."
    alerts.evaluate(client.pid)
    assert client.post("/api/v1/alerts", json={"metric_id": mid}).status_code == 404


@pytest.mark.parametrize("copied_first", [True, False])
def test_what_a_row_from_before_masking_says_is_masked_before_intake_merges_into_it(client, monkeypatch, copied_first):
    external_id = f"old-{secrets.token_hex(4)}"
    call = new_call(client.pid, copied=False, external_id=external_id, ended_reason=f"asked for {PHONE}",
                    call_metadata={"note": f"ring {PHONE}", "plan": "gold", "linked_at": "2026-12-01T00:00:00"})
    monkeypatch.setattr(settings, "pii_masking", True)
    if copied_first:
        with session_scope() as db:
            conversations.ensure_in_clickhouse(db, db.get_one(CallLog, call))
    with session_scope() as db:
        assert ingest._upsert(db, client.pid, None, "api", {"external_id": external_id, "transcript": WORDS, "metadata": {"tier": "new"}}).id == call
    with session_scope() as db:
        stored = db.get_one(CallLog, call)
        fact = analytics_store.read_fact(conversations.ref_of(stored))
        assert stored.call_metadata["linked_at"] == "2026-12-01T00:00:00" and stored.call_metadata["plan"] == "gold"
    assert fact is not None and fact.metadata["tier"] == "new" and fact.metadata["plan"] == "gold"
    assert "98765" not in json.dumps(fact.model_dump(mode="json")) and "43210" not in fact.end_reason


# what the pages say about an edit


def test_online_evals_say_when_a_metric_was_edited_and_a_conversation_says_what_is_older(client):
    mid, calls = new_metric(client), customers(client.pid, 3)
    for call in calls:
        score(call, result(mid, 4))

    def shown() -> dict:
        [m] = ok(client.get("/api/v1/monitor"))["metrics"]
        return {k: m[k] for k in ("edited_on", "judging", "coverage", "passed", "failed")}

    def on(call: int) -> tuple:
        [s] = ok(client.get(f"/api/v1/calls/{call}"))["scores"]
        return s["stale"], s["metric_changed"]

    assert shown() == {"edited_on": None, "judging": 0, "coverage": {"scored": 3, "eligible": 3}, "passed": 3, "failed": 0}
    ok(client.patch(f"/api/v1/metrics/{mid}", json={"pass_condition": {"op": ">=", "value": 5}}))
    assert shown() == {"edited_on": None, "judging": 0, "coverage": {"scored": 3, "eligible": 3}, "passed": 0, "failed": 3}  # one step, no mark
    ok(client.patch(f"/api/v1/metrics/{mid}", json={"prompt": "Rate the tone."}))
    score(calls[0], result(mid, 5))
    today = ok(client.get("/api/v1/monitor"))["daily"][-1]["date"]
    assert shown() == {"edited_on": today, "judging": 0, "coverage": {"scored": 1, "eligible": 3}, "passed": 1, "failed": 0}
    assert [on(c) for c in calls] == [(False, False), (True, True), (True, True)]


def test_while_old_results_are_judged_online_evals_say_so_and_keep_the_old_numbers(client, monkeypatch):
    from app.routers import metrics as metric_routes

    mid, calls = new_metric(client), customers(client.pid, 2)
    for call in calls:
        score(call, result(mid, 4))
    monkeypatch.setattr(score_store, "RESTATE_IN_SAVE", 0)
    held: list[dict] = []
    monkeypatch.setattr(metric_routes.jobs, "enqueue", lambda db, task, **args: held.append(args) or True)
    saved = ok(client.patch(f"/api/v1/metrics/{mid}", json={"pass_condition": {"op": ">=", "value": 5}}))
    [m] = ok(client.get("/api/v1/monitor"))["metrics"]
    assert saved["scoring"]["judging"] == m["judging"] == 2 and (m["passed"], m["failed"]) == (2, 0)
    score_store.restate_metric(held[0]["metric_id"], held[0]["from_version"], held[0]["to_version"])
    [m] = ok(client.get("/api/v1/monitor"))["metrics"]
    assert (m["judging"], m["passed"], m["failed"]) == (0, 0, 2)


def test_results_that_are_only_in_clickhouse_yet_can_be_told_apart(client):
    """While a conversation is being scored its results have no row in Postgres."""
    one, two, call = new_metric(client), new_metric(client), new_call(client.pid)
    with session_scope() as db:
        row = db.get_one(CallLog, call)
        score_store.publish_results(db, row, [result(one, 4), result(two, 4)], score_store.manual_run(db, client.pid))
    ids = [s["id"] for s in ok(client.get(f"/api/v1/calls/{call}"))["scores"]]
    assert len(ids) == len(set(ids)) == 2 and 0 not in ids


def test_a_conversation_in_which_nobody_spoke_is_not_missing_and_not_paid_for(client, judge):
    """Its recording could not be transcribed, say. It would otherwise be scored on an empty text, and never be complete."""
    mid, spoken = new_metric(client), customers(client.pid, 2)
    silent = new_call(client.pid, environment="production", transcript=[], status="failed")
    assert ok(client.get(f"/api/v1/metrics/{mid}"))["scoring"]["coverage"] == {"scored": 0, "eligible": 2}
    assert ok(client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}))["queued"] == {"calls": 2}
    idle()
    assert sorted(judge.asked) == spoken
    assert ok(client.post(f"/api/v1/metrics/{mid}/backfill", json={"calls": 50}))["queued"] == {"calls": 3}  # the most recent ones, again
    idle()
    assert sorted(judge.asked) == sorted([*spoken, *spoken]) and silent not in judge.asked
    [m] = ok(client.get("/api/v1/monitor"))["metrics"]
    assert m["coverage"] == {"scored": 2, "eligible": 2}
    with session_scope() as db:
        assert db.get_one(CallLog, silent).status == "failed"
