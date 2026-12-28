# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What the review of B2-5, first part, found: one test per case."""
from __future__ import annotations

import asyncio
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import app.db as database
import pytest
import response_check
from app import analytics_store
from app.db import engine, session_scope
from app.eval import engine as scorer
from app.main import app
from app.models import AlertRule, CallLog, Feedback, HumanLabel
from app.routers import labels as label_routes
from app.services import alerts, conversations, labels
from app.services import scores as score_store
from app.services.errors import AnalyticsUnavailable
from b2_5_versions_support import WORDS, live, mirror, new_call, new_metric, result, rows, score, sql, verdict
from background import idle, worker  # noqa: F401
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select, text

NOON = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=1)


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Review {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def ok(answer, status: int = 200):
    assert answer.status_code == status, answer.text
    return answer.json()


def total(client, **params) -> int:
    return ok(client.get("/api/v1/calls", params={"paged": True, **params}))["total"]


def customer(client, **fields) -> int:
    return new_call(client.pid, environment="production", **fields)


# 2: long lists of ids, and queries that take too long


@pytest.fixture()
def memory():
    """The work_mem of each statement that is given ids from ClickHouse, and of the ones after it."""
    found: list[tuple[bool, str]] = []

    def look(conn, cursor, statement, *_):
        if statement.startswith("SELECT") and "current_setting" not in statement:
            with conn.connection.driver_connection.cursor() as own:
                found.append(("unnest" in statement, own.execute("SELECT current_setting('work_mem')").fetchone()[0]))

    event.listen(engine, "before_cursor_execute", look)
    yield found
    event.remove(engine, "before_cursor_execute", look)


@pytest.mark.parametrize("params", [{"q": "shipped"}, {"no_label": True}, {"metric_passed": True}])
def test_a_list_of_ids_from_clickhouse_gets_the_memory_to_be_hashed(client, memory, params):
    mid, call = new_metric(client), customer(client)
    score(call, result(mid, 4))
    memory.clear()
    total(client, **params, **({} if "q" in params else {"metric_id": mid}))
    given = {size for with_ids, size in memory if with_ids}
    assert given == {"64MB"}
    assert memory[-1] == (False, "4MB")  # and nothing after it


def test_the_silent_conversations_of_a_dashboard_get_it_too(client, memory):
    new_metric(client)
    customer(client, transcript=[])
    memory.clear()
    ok(client.get("/api/v1/monitor"))
    assert [size for with_ids, size in memory if with_ids] == ["64MB"]


def test_a_page_that_takes_too_long_is_stopped_and_says_so_and_nothing_else_is(client, monkeypatch):
    customer(client)
    monkeypatch.setattr(database, "LIST_LIMIT_S", 1)
    monkeypatch.setattr(conversations, "about", lambda *_: text("(SELECT pg_sleep(4)) IS NULL"))
    answer = client.get("/api/v1/calls", params={"q": "order"})
    assert answer.status_code == 422 and "took too long" in answer.json()["detail"]
    ok(client.get("/api/v1/agents"))
    with session_scope() as db:  # a job, a migration, the copy
        assert db.scalar(text("SELECT current_setting('statement_timeout')")) == "0"


# 5: ClickHouse's memory


def test_only_a_few_counting_queries_run_at_once_however_many_pages_ask(client, monkeypatch):
    """With 300,000 conversations, three large ones at the same time run out of ClickHouse's 2 GB."""
    mid = new_metric(client)
    score(customer(client), result(mid, 4))
    real, running, most, lock = analytics_store._query, [0], [0], threading.Lock()

    def slow(sql, parameters=None, settings_=None, limit_s=None):
        if limit_s != analytics_store.COUNT_LIMIT_S:
            return real(sql, parameters, settings_, limit_s)
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        try:
            time.sleep(0.03)
            return real(sql, parameters, settings_, limit_s)
        finally:
            with lock:
                running[0] -= 1

    monkeypatch.setattr(analytics_store, "_query", slow)
    monkeypatch.setattr(analytics_store, "PAGE_WAIT_S", 20)
    with ThreadPoolExecutor(8) as pool:
        said = list(pool.map(lambda path: client.get(f"/api/v1{path}").status_code, ["/monitor", "/scores/slice", "/metrics", "/traces"] * 3))
    assert said == [200] * 12 and most == [analytics_store.COUNTS_AT_ONCE]


# 3: the event loop


def test_improve_reads_the_transcripts_beside_the_event_loop(client, monkeypatch):
    mid, call = new_metric(client), customer(client)
    score(call, result(mid, 4))
    ok(client.post("/api/v1/feedback", json={"metric_id": mid, "call_log_id": call, "agrees": False, "expected_value": 1}))

    async def improved(llm, metric, examples):
        assert "It shipped." in examples[0]["transcript"]
        return {"prompt": "Better.", "changes": [], "diagnosis": ""}

    monkeypatch.setattr(label_routes.generation, "improve_metric", improved)
    monkeypatch.setattr(label_routes.stack, "judge_llm", lambda *_: None)
    client.post(f"/api/v1/metrics/{mid}/improve")
    assert not response_check.failures


def test_the_check_of_the_event_loop_sees_a_route_that_blocks_it():
    from fastapi import FastAPI

    made = FastAPI()

    @made.get("/blocks")
    async def blocks():
        analytics_store._query("SELECT 1 AS x")

    @made.get("/fine")
    async def fine():
        await asyncio.to_thread(analytics_store._query, "SELECT 1 AS x")

    with TestClient(made) as c:
        c.get("/fine")
        assert not response_check.failures
        c.get("/blocks")
    assert len(response_check.failures) == 1 and "GET /blocks asks ClickHouse on the event loop" in response_check.failures.pop()


# 4: alerts and the Loop count what Online evals counts


def alert(client, mid: int, hours: int = 72) -> dict:
    with session_scope() as db:
        rule = AlertRule(project_id=client.pid, metric_id=mid, name="A", threshold=0.7, min_evaluations=1, window_hours=hours)
        db.add(rule)
        db.flush()
        return alerts._alert_state(db, rule)


@pytest.mark.parametrize(("edit", "right"), [({"prompt": "Rate the tone."}, (0.25, 8)), ({"pass_condition": {"op": ">=", "value": 5}}, (0.0, 20)), ({"name": "Tone"}, (0.8, 20))])
def test_an_alert_counts_only_what_online_evals_counts(client, edit, right):
    mid, calls = new_metric(client), [customer(client) for _ in range(20)]
    for i, call in enumerate(calls):
        score(call, result(mid, 4 if i % 10 < 8 else 1))
    ok(client.patch(f"/api/v1/metrics/{mid}", json=edit))
    if "prompt" in edit:
        for i, call in enumerate(calls[:8]):
            score(call, result(mid, 4 if i < 2 else 1))
    now = alert(client, mid)["current"]
    [tile] = ok(client.get("/api/v1/monitor"))["metrics"]
    assert (now["pass_rate"], now["evaluations"]) == right == (tile["pass_rate"], tile["scored"])


def test_an_alert_and_the_loop_go_by_the_first_start(client):
    mid = new_metric(client)
    agent = ok(client.post("/api/v1/agents", json={"name": "Asha"}))["id"]
    now = datetime.now(timezone.utc)
    for first, corrected in ((2, 45), (3, 45), (40, 2), (2, 2)):
        call = customer(client, agent_id=agent, started_at=now - timedelta(days=first))
        sql("UPDATE call_logs SET call_started_at = :t WHERE id = :c", t=now - timedelta(days=corrected), c=call)
        score(call, result(mid, 1))
    failed = ok(client.get("/api/v1/monitor", params={"days": 30}))["totals"]["failed"]
    loop = ok(client.get("/api/v1/loop/summary", params={"days": 30}))
    assert failed == loop["total"] == 3 == alert(client, mid, 24 * 30)["current"]["evaluations"]


# 6: a move that ClickHouse did not hear of


def test_a_moved_conversation_is_counted_for_its_new_agent_although_clickhouse_failed_right_after_the_commit(client, monkeypatch):
    mid = new_metric(client)
    old, new = (ok(client.post("/api/v1/agents", json={"name": name}))["id"] for name in ("Old", "New"))
    call = customer(client, agent_id=old)
    score(call, result(mid, 4))
    real, failed = analytics_store.restamp, []

    def fails_once(*args, **kwargs):
        if not failed:
            failed.append(1)
            raise AnalyticsUnavailable("synthetic")
        return real(*args, **kwargs)

    monkeypatch.setattr(analytics_store, "restamp", fails_once)
    ok(client.patch(f"/api/v1/calls/{call}", json={"agent_id": new}))
    idle()
    assert failed

    def of(agent: int) -> list:
        page = ok(client.get("/api/v1/monitor", params={"agent_id": agent}))
        return [page["totals"]["calls"], *[m["evaluations"] for m in page["metrics"]]]

    assert (of(old), of(new)) == ([0], [1, 1])


def test_a_move_that_worked_is_not_written_twice(client, monkeypatch):
    call = customer(client)
    agent = ok(client.post("/api/v1/agents", json={"name": "New"}))["id"]
    ok(client.patch(f"/api/v1/calls/{call}", json={"agent_id": agent}))
    idle()
    monkeypatch.setattr(analytics_store, "restamp", lambda *_a, **_k: pytest.fail("written again"))
    conversations.settle_move(call)
    conversations.settle_move(2**31 - 1)  # deleted meanwhile


# 7: nobody spoke


def test_a_system_message_alone_is_nobody_speaking(client, monkeypatch):
    mid = new_metric(client)
    said = {"system": [{"role": "system", "content": "You are helpful.", "start_time": 0, "end_time": 1}], "caller": WORDS[:1],
            "person": [{**WORDS[1], "role": "human_agent"}], "nothing": []}
    calls = {who: customer(client, transcript=words) for who, words in said.items()}

    async def evaluate(call_id, only_ids=None):
        await asyncio.to_thread(score, call_id, result(only_ids[0], 4))

    monkeypatch.setattr(scorer, "evaluate_call", evaluate)
    assert set(analytics_store.without_words(client.pid)) == {calls["system"], calls["nothing"]}
    assert ok(client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}))["queued"] == {"calls": 2}
    idle()
    assert ok(client.get(f"/api/v1/metrics/{mid}"))["scoring"]["coverage"] == {"scored": 2, "eligible": 2}
    assert client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True}).status_code == 409


# 8 and 12: odd values in the address


def test_the_last_second_of_a_period_is_in_it(client):
    mid = new_metric(client)
    for seconds in (0, 0.4, 1, 59):
        score(customer(client, started_at=NOON + timedelta(seconds=seconds)), result(mid, 4))
    for to, right in ((0, 1), (0.5, 2), (59, 4), (59.999, 4)):
        until = (NOON + timedelta(seconds=to)).isoformat()
        assert [total(client, to=until, **more) for more in ({}, {"metric_id": mid}, {"q": "shipped"})] == [right] * 3, to


@pytest.mark.parametrize("metric_id", [-1, 0, 2**40])
def test_an_impossible_metric_is_refused(client, metric_id):
    assert client.get("/api/v1/calls", params={"metric_id": metric_id}).status_code == 422


@pytest.mark.parametrize("far", [{"to": "9999-12-31T23:59:59.999999Z"}, {"from": "0001-01-01T00:00:00+05:00"}])
def test_a_date_far_outside_asks_for_everything(client, far):
    mid = new_metric(client)
    score(customer(client), result(mid, 4))
    assert [total(client, **far, **more) for more in ({}, {"metric_id": mid}, {"q": "shipped"})] == [1, 1, 1]


# 9: an errored result of the old wording


@pytest.mark.parametrize(("rule", "changed"), [({}, {"op": ">=", "value": 2}), ({"op": ">=", "value": 2}, {})], ids=["gets a rule", "loses its rule"])
def test_an_edit_of_prompt_and_rule_leaves_the_verdict_of_a_conversation_with_an_errored_result(client, rule, changed):
    role = "deciding" if rule else "observational"  # a Deciding one that errored leaves the conversation incomplete, rule or not
    fine, broken, call = new_metric(client), new_metric(client, eval_type="numeric", pass_condition=rule, role=role), customer(client)
    score(call, result(fine, 4), {**result(broken, 1), "status": "error", "value": None, "passed": None})
    before = verdict(call)
    ok(client.patch(f"/api/v1/metrics/{broken}", json={"prompt": "Count the greetings.", "pass_condition": changed}))
    with session_scope() as db:
        score_store.reconcile_calls(db, [call])
        db.commit()
        assert verdict(call) is before
        score_store.recompute_errored_outcomes(db)  # at every start
        score_store.refresh_call_outcome(db, db.get_one(CallLog, call))
    assert verdict(call) is before is (True if not rule else None)


# 10 and 11: labels


def test_labels_the_old_release_gave_after_the_migration_are_taken_over(client):
    mid, calls = new_metric(client), [customer(client) for _ in range(3)]
    for call in calls:
        score(call, result(mid, 4))
    changed = ok(client.post("/api/v1/feedback", json={"metric_id": mid, "call_log_id": calls[0], "agrees": True, "comment": "first"}))["id"]
    ok(client.post("/api/v1/feedback", json={"metric_id": mid, "call_log_id": calls[2], "agrees": True, "comment": "untouched"}))
    later = datetime.now(timezone.utc) + timedelta(seconds=1)
    with session_scope() as db:
        old = db.get_one(Feedback, changed)
        old.agrees, old.comment, old.updated_at = False, "changed by the old release", later
        db.add(Feedback(project_id=client.pid, metric_id=mid, call_log_id=calls[1], agrees=False, judged_value=4, comment="new in the old release",
                        reviewer="Asha", reviewer_email="asha@example.test"))
    with session_scope() as db:
        assert labels.take_over(db, client.pid) == 2
    with session_scope() as db:
        assert labels.take_over(db, client.pid) == 0
        assert db.scalar(select(func.count()).select_from(HumanLabel).where(HumanLabel.metric_id == mid)) == 4  # one is replaced
    listed = ok(client.get(f"/api/v1/metrics/{mid}/feedback"))
    assert {f["comment"] for f in listed["labels"]} == {"untouched", "changed by the old release", "new in the old release"}
    [shown] = [s["feedback"] for s in ok(client.get(f"/api/v1/calls/{calls[1]}"))["scores"]]
    assert shown["comment"] == "new in the old release" and shown["id"] in {f["id"] for f in listed["labels"]}


def test_a_label_says_the_version_and_the_verdict_that_were_shown(client):
    mid, call = new_metric(client), customer(client)
    score(call, result(mid, 3))
    ok(client.patch(f"/api/v1/metrics/{mid}", json={"pass_condition": {"op": ">=", "value": 4}}))
    [shown] = ok(client.get(f"/api/v1/calls/{call}"))["scores"]
    label = ok(client.post("/api/v1/feedback", json={"metric_id": mid, "call_log_id": call, "agrees": True}))
    with session_scope() as db:
        kept = db.get_one(HumanLabel, label["id"])
        assert (kept.metric_version, kept.judged_state, kept.judged_value) == (shown["metric_version"], shown["state"], 3) == (2, "fail", 3)


# the second look before the live version moves


def test_a_result_stored_only_under_the_old_version_while_others_are_judged_is_found_before_the_version_moves(client, monkeypatch):
    """Scoring of this release stores it under both versions; one of the previous release, or a write that broke off, does not."""
    monkeypatch.setattr(score_store, "RESTATE_IN_SAVE", 0)
    mid, calls = new_metric(client), [customer(client) for _ in range(3)]
    for call in calls[:2]:
        score(call, result(mid, 3))
    real, late = score_store._restate, []

    def meanwhile(*args):
        written = real(*args)
        if not late:
            late.append(1)
            with monkeypatch.context() as patched:
                patched.setattr(score_store, "under_its_versions", lambda record, _history: [record])
                score_out_of_band(calls[2], result(mid, 3, 1))
        return written

    def score_out_of_band(call, r):
        def store():
            with session_scope() as db:
                row = db.get_one(CallLog, call)
                analytics_store.write_scores([score_store.record_of(row, r, 1, has_rule=True)])
                score_store.mirror_results(db, row, [r])

        ThreadPoolExecutor(1).submit(store).result(10)

    monkeypatch.setattr(score_store, "_restate", meanwhile)
    ok(client.patch(f"/api/v1/metrics/{mid}", json={"pass_condition": {"op": ">=", "value": 4}}))
    idle()
    assert live(mid) == 2 and [rows(c, mid).get(2) for c in calls] == [(3, "fail")] * 3
    assert mirror(calls[2], mid) is not None and verdict(calls[2]) is False
