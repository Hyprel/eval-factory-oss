# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The first copy of older conversations into ClickHouse writes them in batches: the same rows, in few inserts."""
from __future__ import annotations

import secrets
from datetime import timedelta
from threading import Thread
from typing import Any

import pytest
from app import analytics_store, backfill_analytics, intake_mask
from app.config import settings
from app.db import engine, session_scope
from app.models import CallLog, EvalRun, HumanLabel, Span, utcnow
from app.services import backfill, conversations, labels
from app.services import copied as copied_state
from b2_5_versions_support import new_call, new_metric, result, sql
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError
from test_results_copy import PHONE, as_before, client  # noqa: F401

SAID = [{"role": "caller", "content": f"My number is {PHONE}.", "start_time": 0, "end_time": 1},
        {"role": "tool_call", "content": "lookup()", "start_time": 1, "data": {"id": "t1", "name": "lookup", "arguments": {"phone": PHONE}}},
        {"role": "tool_result", "content": "found", "start_time": 1, "data": {"id": "t1", "name": "lookup", "result": "found"}},
        {"role": "agent", "content": "It shipped.", "start_time": 2, "end_time": 3}]
TABLES = ("conversations", "conversation_steps", "eval_scores")


def older(client, n: int, **fields: Any) -> list[int]:  # noqa: F811
    """Conversations as the previous release left them, with a tool call, a span and two results each."""
    mids, at = (new_metric(client), new_metric(client)), utcnow() - timedelta(days=1)
    calls = [new_call(client.pid, copied=False, transcript=SAID, started_at=at, call_metadata={"phone": PHONE}, **fields) for _ in range(n)]
    for call in calls:
        as_before(call, *(result(m, 4, 1) for m in mids))
        with session_scope() as db:
            db.add(Span(project_id=client.pid, call_log_id=call, trace_id=secrets.token_hex(16), span_id=secrets.token_hex(8), source="otel",
                        name="llm", kind="LLM", start_time=at, end_time=at, input=f"call {PHONE}", output="ok", prompt_tokens=3))
    return calls


@pytest.fixture()
def inserts(monkeypatch) -> list[str]:
    """The table of every insert sent to ClickHouse."""
    kind = type(analytics_store._client())
    send, sent = kind.insert, []

    def counted(self, table, *args, **kwargs):
        sent.append(table)
        return send(self, table, *args, **kwargs)

    monkeypatch.setattr(kind, "insert", counted)
    return sent


def copied(calls: list[int]) -> list[bool]:
    with session_scope() as db:
        return [bool(db.get_one(CallLog, c).content_version) for c in calls]


def held(pid: int) -> dict[str, list[str]]:
    """Every table's rows, without what differs between two copies of the same: the version and the time of writing."""
    out = {}
    for table in TABLES:
        rows = analytics_store._query(f"SELECT * EXCEPT (written_at, content_version) FROM {table} FINAL WHERE project_id = {pid}")
        out[table] = sorted(str(sorted(r.items())) for r in rows)
    return out


def test_a_batch_is_one_insert_per_table(client, inserts, monkeypatch):  # noqa: F811
    monkeypatch.setattr(backfill, "LOCKED_AT_ONCE", 10)
    calls = older(client, 25)
    inserts.clear()
    assert backfill.run(client.pid) == 25 and all(copied(calls)) and backfill.remaining(client.pid) == 0
    assert sorted(inserts) == sorted(TABLES * 3)


def test_long_conversations_make_smaller_batches(client, inserts, monkeypatch):  # noqa: F811
    monkeypatch.setattr(backfill, "TEXT_AT_ONCE", 1)
    calls = older(client, 3)
    inserts.clear()
    assert backfill.run(client.pid) == 3 and all(copied(calls)) and inserts.count("conversations") == 3


def test_a_batch_writes_the_rows_that_one_by_one_writes(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "pii_masking", True)
    calls = older(client, 4)
    with monkeypatch.context() as alone:
        alone.setattr(backfill, "_copy_together", lambda *_: set())
        assert backfill.run(client.pid) == 4
    one_by_one = held(client.pid)
    for table in TABLES:
        analytics_store._command(f"DELETE FROM {table} WHERE project_id = {client.pid}")
    sql("UPDATE call_logs SET content_version = 0, capabilities = '{}' WHERE project_id = :p", p=client.pid)
    sql("DELETE FROM eval_runs WHERE project_id = :p", p=client.pid)
    with monkeypatch.context() as together:
        together.setattr(backfill, "_try_conversation", lambda *_: False)
        assert backfill.run(client.pid) == 4 and all(copied(calls))
    batched = held(client.pid)
    for table in TABLES:
        assert batched[table] and PHONE not in str(batched[table])
    # the run's own number differs: it was made again
    without_run = {t: [r.split("('run_id'")[0] + r.partition("('source'")[2] for r in rs] for t, rs in batched.items()}
    assert without_run == {t: [r.split("('run_id'")[0] + r.partition("('source'")[2] for r in rs] for t, rs in one_by_one.items()}


@pytest.mark.parametrize("held_by", ["its row", "its external id"])
def test_a_batch_does_not_wait_for_a_conversation_someone_holds(client, monkeypatch, held_by):  # noqa: F811
    calls = older(client, 3)
    with session_scope() as db:
        external_id = db.get_one(CallLog, calls[1]).external_id
    left: list[int] = []
    monkeypatch.setattr(backfill, "_try_conversation", lambda call_id, _copy: left.append(call_id) or False)
    with engine.connect() as other:
        if held_by == "its row":
            other.execute(text("SELECT id FROM call_logs WHERE id = :c FOR UPDATE"), {"c": calls[1]})
        else:
            other.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": f"{client.pid}:{external_id}"})
        assert backfill.run(client.pid) == 2
        other.rollback()
    assert left == [calls[1]] and copied(calls) == [True, False, True] and backfill.remaining(client.pid) == 1


def test_one_that_changed_after_it_was_masked_is_copied_on_its_own(client, monkeypatch):  # noqa: F811
    calls = older(client, 3)
    prepare = backfill._prepare

    def changed_meanwhile(call_id):
        ready = prepare(call_id)
        if call_id == calls[1]:
            sql("UPDATE call_logs SET ended_reason = 'hung-up' WHERE id = :c", c=call_id)
        return ready

    monkeypatch.setattr(backfill, "_prepare", changed_meanwhile)
    assert backfill.run(client.pid) == 3 and all(copied(calls))
    ends = analytics_store._query(f"SELECT conversation_id AS id, end_reason FROM conversations FINAL WHERE project_id = {client.pid}")
    assert {r["id"]: r["end_reason"] for r in ends}[calls[1]] == "hung-up"


def test_a_batch_that_breaks_off_counts_nothing_as_copied(client, monkeypatch):  # noqa: F811
    calls = older(client, 3)
    kind = type(analytics_store._client())
    send = kind.insert

    def away(self, table, *args, **kwargs):
        if table == "conversations":
            raise OSError("away")
        return send(self, table, *args, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(kind, "insert", away)
        with pytest.raises(backfill.AnalyticsUnavailable):
            backfill.run(client.pid)
    assert not any(copied(calls))
    assert backfill.run(client.pid) == 3 and all(copied(calls)) and backfill.remaining(client.pid) == 0
    with session_scope() as db:  # the versions Postgres points at: what the broken-off try left is never read
        refs = [conversations.ref_of(db.get_one(CallLog, c)) for c in calls]
    assert [len(found) for found in analytics_store.read_steps(refs).values()] == [5] * 3
    assert [len(found) for found in analytics_store.read_scores(refs).values()] == [2] * 3


def test_a_row_held_for_longer_than_the_lock_wait_costs_only_its_conversation(client):  # noqa: F811
    calls = older(client, 3)
    with engine.connect() as other:
        other.execute(text("SELECT id FROM call_logs WHERE id = :c FOR UPDATE"), {"c": calls[1]})
        assert backfill.run(client.pid) == 2
        other.rollback()
    assert copied(calls) == [True, False, True] and backfill.remaining(client.pid) == 1
    assert backfill.run(client.pid) == 1 and all(copied(calls))


def test_nothing_is_masked_while_a_batch_holds_its_locks(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "pii_masking", True)
    calls = older(client, 100)
    conversations._masked_details.clear()
    conversations._masked_details.update({(-i, ""): ({}, "") for i in range(1, 951)})  # nearly full: it empties itself at 1,000
    locked, masked_locked = [False], list[str]()
    write = backfill._write_together

    def writing(*args):
        locked[0] = True
        try:
            return write(*args)
        finally:
            locked[0] = False

    def watched(name, real):
        def mask(*args, **kwargs):
            if locked[0]:
                masked_locked.append(name)
            return real(*args, **kwargs)
        return mask

    monkeypatch.setattr(backfill, "_write_together", writing)
    for name in ("mask_record", "mask_delivery"):
        monkeypatch.setattr(intake_mask, name, watched(name, getattr(intake_mask, name)))
    assert backfill.run(client.pid) == 100 and all(copied(calls))
    assert not masked_locked


def test_scoring_that_starts_before_the_first_copy_commits_does_not_copy_again(client):  # noqa: F811
    [call] = older(client, 1)
    seen = list[int]()

    def score() -> None:
        with session_scope() as db:
            row = db.get_one(CallLog, call)  # not copied, as far as it can know
            conversations.ensure_in_clickhouse(db, row)
            seen.append(row.content_version)

    with session_scope() as db:
        first = db.get_one(CallLog, call)
        conversations.ensure_in_clickhouse(db, first)
        version = first.content_version
        other = Thread(target=score)
        other.start()
        other.join(2)
    other.join(30)
    assert seen == [version]


HALF = [{"role": "caller", "content": "cut \ud83d", "start_time": 0, "end_time": 1}]  # half an emoji: cannot be written


def copy_status(pid: int) -> str:
    with session_scope() as db:
        return db.scalars(select(EvalRun.status).where(EvalRun.project_id == pid, EvalRun.live_key == backfill.RESULTS_COPY)).one()


def test_one_that_always_fails_is_given_up_and_listed(client, caplog, capsys):  # noqa: F811
    calls = older(client, 3)
    with session_scope() as db:
        db.get_one(CallLog, calls[1]).transcript = HALF
    assert backfill.run(client.pid) == 2
    assert copied(calls) == [True, False, True] and copy_status(client.pid) == "running"
    backfill.run(client.pid)
    backfill.run(client.pid)
    assert copy_status(client.pid) == "done" and backfill.remaining(client.pid) == 1
    with session_scope() as db:
        assert client.pid not in backfill._unfinished(db)  # nothing queues it again
    capsys.readouterr()
    assert backfill_analytics.main(["--project", str(client.pid)]) == 1
    assert f"conversation {calls[1]} of project {client.pid} was not copied (UnicodeEncodeError)" in capsys.readouterr().out
    assert "cut" not in caplog.text
    with session_scope() as db:
        db.get_one(CallLog, calls[1]).transcript = SAID
    assert backfill.run(client.pid) == 1 and backfill.remaining(client.pid) == 0  # by hand, it is tried again


def test_results_that_always_fail_stay_counted_once_given_up(client, monkeypatch):  # noqa: F811
    mid = new_metric(client)
    calls = [new_call(client.pid) for _ in range(3)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    records = backfill._records

    def failing(call, *args):
        if call.id == calls[1]:
            raise ValueError("secret words")
        return records(call, *args)

    with monkeypatch.context() as broken:
        broken.setattr(backfill, "_records", failing)
        for _ in range(3):
            backfill.run(client.pid)
        assert copy_status(client.pid) == "done" and backfill.remaining(client.pid) == 1
    with session_scope() as db:  # the pages say so too
        assert copied_state.not_copied(db, client.pid).total == 1
    backfill.run(client.pid)
    assert copy_status(client.pid) == "done" and backfill.remaining(client.pid) == 0
    with session_scope() as db:
        assert copied_state.of(db, client.pid) == copied_state.Copy()


def test_a_batch_takes_no_more_steps_than_its_limit(client, inserts, monkeypatch):  # noqa: F811
    monkeypatch.setattr(backfill, "STEPS_AT_ONCE", len(SAID), raising=False)
    calls = older(client, 3)
    inserts.clear()
    assert backfill.run(client.pid) == 3 and all(copied(calls)) and inserts.count("conversations") == 3


def test_metadata_counts_once_for_every_result_it_is_copied_onto(client, inserts, monkeypatch):  # noqa: F811
    monkeypatch.setattr(backfill, "TEXT_AT_ONCE", 50_000)
    calls = older(client, 3)
    with session_scope() as db:
        for call in calls:
            db.get_one(CallLog, call).call_metadata = {"note": "n" * 10_000}  # with two results: 30,000 bytes
    inserts.clear()
    assert backfill.run(client.pid) == 3 and all(copied(calls)) and inserts.count("conversations") == 3


def test_one_taken_up_by_hand_and_merely_in_use_is_not_given_up_at_once(client):  # noqa: F811
    [call] = older(client, 1)
    with session_scope() as db:
        db.get_one(CallLog, call).transcript = HALF
    for _ in range(3):
        backfill.run(client.pid)
    assert copy_status(client.pid) == "done"
    with engine.connect() as other:
        other.execute(text("SELECT id FROM call_logs WHERE id = :c FOR UPDATE"), {"c": call})
        backfill.run(client.pid)
        other.rollback()
    assert copy_status(client.pid) == "running"
    assert backfill.failures(client.pid) == [(client.pid, call, "see the log")]


def test_a_database_error_while_labels_get_their_text_is_not_swallowed(client, monkeypatch):  # noqa: F811
    mid = new_metric(client)
    call = new_call(client.pid)
    with session_scope() as db:
        db.add(HumanLabel(project_id=client.pid, conversation_id=call, metric_id=mid, metric_version=1, reviewer_key="r", agrees=True))

    def away(*_):
        raise OperationalError("SELECT", {}, Exception("server closed the connection"))

    monkeypatch.setattr(labels, "pin_missing", away)
    with pytest.raises(OperationalError):
        backfill._pin_labels(client.pid, None)
