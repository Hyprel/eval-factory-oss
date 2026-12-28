# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Online evals, slices and traces read from ClickHouse beside Postgres: whose data an answer holds, pages of traces merged
from two stores, and a ClickHouse that is slow or does not answer. The contract tests are in tests/contract/test_b2_5_*.py."""
import json
import secrets
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from app import analytics_store as store
from app.db import session_scope
from app.main import app
from app.models import CallLog, Span
from app.routers import monitor as monitor_router
from app.services import conversations
from fastapi.testclient import TestClient
from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).parent / "contract"))
from test_b2_5_support import Shop, clickhouse_down, local, pg, today  # noqa: E402

AT = datetime(2026, 11, 3, 10, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def shop(client):
    return Shop(client)


def ours(shop, trace: str, at: datetime, *, status="ok", agent=None, source="eval") -> None:
    with session_scope() as db:
        db.add(Span(project_id=shop.project_id, agent_id=agent, source=source, trace_id=trace, span_id=secrets.token_hex(8), name=source, kind="AGENT",
                    start_time=at, end_time=at + timedelta(seconds=1), duration_ms=1000, status=status))


def customers(shop, *spans: tuple[str, datetime, bool], session: str = "", agent=None) -> int:
    """Traces through the OTLP route, each a single step; `True`: it failed. Returns the conversation."""
    def nanos(at: datetime) -> str:
        return str(int(at.timestamp()) * 10**9 + at.microsecond * 1000)

    session = session or f"s-{secrets.token_hex(4)}"
    sent = [{"traceId": trace, "spanId": secrets.token_hex(8), "name": "step", "kind": 1, "startTimeUnixNano": nanos(at), "endTimeUnixNano": nanos(at),
             "attributes": [{"key": "session.id", "value": {"stringValue": session}}, {"key": "llm.token_count.total", "value": {"intValue": "9"}},
                            {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}}],
             "status": {"code": 2, "message": "synthetic failure"} if failed else {"code": 1}} for trace, at, failed in spans]
    answer = shop.client.post("/v1/traces", content=json.dumps({"resourceSpans": [{"resource": {}, "scopeSpans": [{"spans": sent}]}]}),
                              params={"agent_id": agent} if agent else {}, headers={**shop.headers, "Content-Type": "application/json"})
    assert answer.status_code == 200, answer.text
    with session_scope() as db:
        return db.scalars(select(CallLog.id).where(CallLog.project_id == shop.project_id, CallLog.external_id == session)).one()


def paged(shop, limit: int, **params) -> list[str]:
    seen, before = [], None
    while True:
        page = shop.ask("GET", "/traces", params={**params, "limit": limit, **({"before": before} if before else {})})
        assert len(page["items"]) <= limit
        seen += [i["trace_id"] for i in page["items"]]
        if (before := page["next_before"]) is None:
            return seen


# whose data


def test_no_route_shows_another_projects_data(client):
    mine, theirs = Shop(client), Shop(client)
    held = {}
    for shop, state in ((mine, "pass"), (theirs, "fail")):
        metric, agent, trace = shop.metric("Same name", role="deciding"), shop.agent("Same agent"), secrets.token_hex(16)
        call = shop.conv(agent_id=agent, recording_url="https://example.invalid/a.wav", metadata={"tier": "gold"})
        shop.plant(call, metric, state)
        held[shop] = (metric, agent, trace, customers(shop, (trace, AT, False), agent=agent), call)
    metric, agent, trace, traced, call = held[theirs]

    seen = mine.monitor()
    assert (seen["totals"]["calls"], seen["totals"]["passed"], seen["totals"]["failed"]) == (1, 1, 0)
    assert [m["metric_id"] for m in seen["metrics"]] == [held[mine][0]] and seen["metrics"][0]["coverage"] == {"scored": 1, "eligible": 1}
    assert mine.monitor(agent_id=agent)["totals"]["calls"] == 0
    groups = mine.ask("GET", "/scores/slice", params={"group_by": "metric_id,agent_id"})["groups"]
    assert [(g["metric_id"], g["agent_id"], g["passed"], g["failed"]) for g in groups] == [(*held[mine][:2], 1, 0)]
    mine.ask("GET", "/scores/slice", status=404, params={"metric_id": metric})
    mine.ask("GET", "/scores/slice", status=404, params={"agent_id": agent})
    voice = mine.ask("GET", "/overview/voice")
    assert voice["calls"] == 1 and [c["id"] for c in voice["recent"]] == [held[mine][4]]
    assert paged(mine, 50) == [held[mine][2]]
    mine.ask("GET", "/traces", status=404, params={"agent_id": agent})
    mine.ask("GET", f"/traces/{trace}", status=404)
    mine.ask("GET", f"/calls/{traced}/spans", status=404)
    assert len(theirs.ask("GET", f"/traces/{trace}")["spans"]) == len(theirs.ask("GET", f"/calls/{traced}/spans")["spans"]) == 1


def test_two_projects_can_have_traces_of_the_same_id(client):
    one, two = Shop(client), Shop(client)
    trace = secrets.token_hex(16)
    first, second = customers(one, (trace, AT, False)), customers(two, (trace, AT, True))
    for shop, call, errors in ((one, first, 0), (two, second, 1)):
        [item] = shop.ask("GET", "/traces")["items"]
        assert (item["call_id"], item["errors"], item["spans"]) == (call, errors, 1)
        assert shop.ask("GET", f"/traces/{trace}")["totals"]["errors"] == errors


# pages of traces from two stores


@pytest.fixture(scope="module")
def many(client):
    """Traces of both stores: at the same moment, in both at once, and of a conversation that is gone."""
    shop = Shop(client)
    agent = shop.agent("Paged")
    want: dict[str, tuple[datetime, bool, bool]] = {}  # trace -> its place, failed, of the agent
    for i in range(24):
        trace, at, failed = secrets.token_hex(16), AT + timedelta(microseconds=i // 3), i % 4 == 0
        of_agent = agent if i % 2 else None
        if i % 3:
            customers(shop, (trace, at, failed), agent=of_agent)
        else:
            ours(shop, trace, at, status="error" if failed else "ok", agent=of_agent)
        want[trace] = (at, failed, bool(of_agent))
    for i, failed in enumerate((True, False)):  # our call of a customer's agent, which went on with our trace
        trace = secrets.token_hex(16)
        ours(shop, trace, AT - timedelta(seconds=i))
        customers(shop, (trace, AT + timedelta(seconds=2), failed))
        want[trace] = (AT - timedelta(seconds=i), failed, False)
    gone = customers(shop, (secrets.token_hex(16), AT, True), agent=agent)
    pg("DELETE FROM call_logs WHERE id = :c", c=gone)  # as while ClickHouse does not answer a delete
    return shop, agent, want


@pytest.mark.parametrize("limit", [1, 2, 7, 200])
@pytest.mark.parametrize("filters", ["none", "errors", "agent", "both"])
def test_pages_of_both_stores_neither_skip_nor_repeat(many, limit, filters):
    shop, agent, want = many
    params = {**({"errors": True} if filters in ("errors", "both") else {}), **({"agent_id": agent} if filters in ("agent", "both") else {})}
    expected = {t for t, (_, failed, of_agent) in want.items() if (failed or "errors" not in params) and (of_agent or "agent_id" not in params)}
    seen = paged(shop, limit, **params)
    assert len(seen) == len(set(seen)) and set(seen) == expected
    if "errors" not in params:
        assert seen == sorted(seen, key=lambda t: (want[t][0], t), reverse=True)


def test_each_source_by_itself(many):
    shop, _, want = many
    assert len(paged(shop, 5, source="otel")) == 16 + 2 and len(paged(shop, 5, source="eval")) == 8 + 2


def test_a_trace_in_both_stores_is_shown_whole(many):
    shop, _, want = many
    [trace] = [t for t, (at, failed, _) in want.items() if at == AT and failed and t in paged(shop, 200, source="eval") and t in paged(shop, 200, source="otel")]
    shown = shop.ask("GET", f"/traces/{trace}")
    assert [s["name"] for s in shown["spans"]] == ["eval", "step"] and shown["totals"]["errors"] == 1
    [item] = [i for i in shop.ask("GET", "/traces", params={"limit": 200})["items"] if i["trace_id"] == trace]
    assert (item["spans"], item["errors"], item["source"]) == (2, 1, "eval")


def test_a_failed_steps_text_and_the_senders_total_are_shown(shop):
    trace = secrets.token_hex(16)
    call = customers(shop, (trace, AT, True))
    for path in (f"/traces/{trace}", f"/calls/{call}/spans"):
        [span] = shop.ask("GET", path)["spans"]
        assert (span["status"], span["status_message"], span["total_tokens"], span["prompt_tokens"]) == ("error", "synthetic failure", 9, None)


def test_a_customers_conversation_not_copied_yet_keeps_its_traces(shop):
    trace = secrets.token_hex(16)
    call = customers(shop, (trace, AT, True))
    with session_scope() as db:
        store.delete_conversations([conversations.ref_of(db.get_one(CallLog, call))])
    pg("UPDATE call_logs SET content_version = 0 WHERE id = :c", c=call)
    assert paged(shop, 1) == paged(shop, 1, errors=True) == paged(shop, 1, source="otel") == [trace]
    for path in (f"/traces/{trace}", f"/calls/{call}/spans"):
        assert [s["status_message"] for s in shop.ask("GET", path)["spans"]] == ["synthetic failure"]


# Online evals


def test_an_edited_metric_stays_on_the_page_and_says_what_is_missing(shop):
    metric = shop.metric("Reworded")
    for _ in range(3):
        shop.plant(shop.conv(), metric, "pass", version=1)
    pg("UPDATE metrics SET version = 2, scoring_version = 2 WHERE id = :m", m=metric)
    of = shop.of_metric(metric)
    assert (of["evaluations"], of["pass_rate"], of["not_measured"], of["scoring_version"], of["coverage"]) == (0, None, True, 2, {"scored": 0, "eligible": 3})
    assert of["not_measured_reason"].startswith("It was edited") and of["distribution"] == []


def test_coverage_leaves_out_agents_the_metric_is_off_for(shop):
    metric, on, off = shop.metric("Covered"), shop.agent("On"), shop.agent("Off")
    for agent in (on, off, None):
        shop.conv(agent_id=agent)
    shop.plant(shop.conv(agent_id=on), metric, "error")
    shop.ask("PUT", f"/agents/{off}/metrics/{metric}", json={"on": False})
    assert shop.of_metric(metric)["coverage"] == {"scored": 1, "eligible": 3}
    assert shop.of_metric(metric, agent_id=on)["coverage"] == {"scored": 1, "eligible": 2}


def test_a_metadata_value_that_is_no_object_or_label_breaks_nothing(shop):
    for i, metadata in enumerate(({"tier": "gold", "n": None, "l": ["a"], "क": "ख"}, {"tier": "silver", "e": ""}, {"tier": "gold", "x": "y" * 61})):
        call = shop.conv(metadata=metadata)
        if i == 2:
            pg("UPDATE call_logs SET metadata = 'null' WHERE id = :c", c=call)
    [tier] = shop.monitor()["breakdowns"]
    assert {v["value"]: v["calls"] for v in tier["values"]} == {"gold": 1, "silver": 1, "(no label)": 1}


# slices


def test_a_slice_by_what_it_can_be_asked_for(shop):
    metric, other, agent = shop.metric("Sliced"), shop.metric("Other", eval_type="numeric"), shop.agent("Asha")
    for at, environment, by, state in ((local(1), "production", agent, "pass"), (local(2), "unknown", agent, "fail"), (local(3), "production", None, "error")):
        call = shop.conv(at, environment=environment, agent_id=by)
        shop.plant(call, metric, state)
        shop.plant(call, other, "pass", 2.5)

    def ask(**params):
        return shop.ask("GET", "/scores/slice", params=params)["groups"]

    [whole] = ask(metric_id=metric, group_by="metric_id")
    assert whole == {"metric_id": metric, "evaluations": 2, "passed": 1, "failed": 1, "pass_rate": 0.5, "avg_value": None, "errors": 1,
                     "not_applicable": 0, "not_derivable": 0}
    assert {g["metric_id"]: g["avg_value"] for g in ask(group_by="metric_id")} == {metric: None, other: 2.5}
    assert {g["environment"] for g in ask(group_by="environment", environment="unknown")} == {"unknown"}
    assert [(g["agent_id"], g["errors"]) for g in ask(metric_id=metric, group_by="agent_id", agent_id="none")] == [(None, 1)]
    assert len(ask(metric_id=metric)) == 3 and [g["day"] for g in ask(metric_id=metric, **{"from": local(2).date().isoformat(), "to": local(2).date().isoformat()})] == [
        local(2).date().isoformat()]
    shop.ask("PATCH", f"/metrics/{metric}", json={"enabled": False})
    assert ask(metric_id=metric) == []


@pytest.mark.parametrize("params", [
    {"from": "2026-02-02", "to": "2026-02-01"}, {"from": "2024-01-01", "to": "2026-01-01"}, {"from": "yesterday"}, {"to": "9999-12-31"},
    {"from": "0001-01-01", "to": "0001-01-02"}, {"from": "2999-01-01"}, {"environment": "simulation"}, {"agent_id": "Asha"}, {"group_by": "day,day"}, {"group_by": ""}])
def test_a_slice_that_makes_no_sense_is_refused(shop, params):
    shop.ask("GET", "/scores/slice", status=422, params=params)


def test_a_slice_says_what_is_not_copied_yet(shop):
    metric = shop.metric("Copied")
    for _ in range(2):
        shop.plant(shop.conv(), metric, "pass")
    pg("UPDATE call_logs SET content_version = 0 WHERE id = (SELECT max(id) FROM call_logs WHERE project_id = :p)", p=shop.project_id)
    answer = shop.ask("GET", "/scores/slice", params={"metric_id": metric, "from": (today() - timedelta(days=3)).isoformat(), "to": date.today().isoformat()})
    assert answer["backfill_pending"] == 1 and [g["passed"] for g in answer["groups"]] == [1]


# ClickHouse is slow, or takes a request and never answers


@pytest.fixture()
def silent(monkeypatch):
    """A server that accepts connections and says nothing."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(200)
    monkeypatch.setattr(store.settings, "clickhouse_url", f"http://a:b@127.0.0.1:{listener.getsockname()[1]}/none_test")
    monkeypatch.setattr(store.settings, "clickhouse_timeout_s", 1)
    monkeypatch.setattr(store, "COUNT_LIMIT_S", 1)  # and 5 s more before the client gives up
    store.reset()
    yield
    listener.close()
    store.reset()


def test_while_clickhouse_does_not_answer_the_rest_of_the_app_does(shop, silent):
    """More requests than there are request threads: each says so in the end, and a page that needs no ClickHouse is quick."""
    paths = ["/monitor", "/scores/slice", "/traces", f"/traces/{'a' * 32}"] * 15
    done = threading.Event()
    waited = []

    def others():
        while not done.wait(0.2):
            began = time.monotonic()
            shop.ask("GET", "/overview/voice")
            waited.append(time.monotonic() - began)

    watcher = threading.Thread(target=others)
    with ThreadPoolExecutor(len(paths)) as crowd:
        asked = [crowd.submit(shop.client.get, f"/api/v1{path}", headers=shop.headers) for path in paths]
        watcher.start()
        answers = [a.result() for a in asked]
        done.set()
    watcher.join()
    assert {a.status_code for a in answers} == {503} and all(a.headers["retry-after"] for a in answers)
    said = {a.json()["detail"] for a in answers}
    assert said == {store._UNREADABLE, "Too many pages are being worked out right now. Try again in a moment."}
    assert waited and max(waited) < 5, waited


def test_a_query_that_takes_too_long_is_a_503(shop, monkeypatch):
    def slow(*_):
        store._query("SELECT sum(sleepEachRow(0.1)) FROM numbers(50) SETTINGS max_block_size = 1", limit_s=1)

    monkeypatch.setattr(monitor_router.analytics_store, "count_values", slow)
    assert shop.ask("GET", "/monitor", status=503)["detail"] == store._UNREADABLE


def test_a_failed_page_gives_its_turn_back(shop):
    with clickhouse_down():
        for _ in range(store.PAGES_AT_ONCE + 1):
            assert shop.ask("GET", "/monitor", status=503)["detail"] == store._UNREADABLE
    assert shop.monitor()["totals"]["calls"] == 0
