# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""app.backfill_analytics: conversations stored before ClickHouse, and all results once more under the live version."""
from __future__ import annotations

import json
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from app import analytics_store, seed
from app.config import settings
from app.db import session_scope
from app.eval import engine
from app.main import app
from app.models import CallLog, EvalRun, Metric, Score, Span
from app.services import backfill, conversations
from app.services import scores as score_store
from b2_5_versions_support import WORDS, edit, live, mirror, new_call, new_metric, result, rows, score, sql, view
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

PHONE = "+91 98765 43210"


@pytest.fixture()
def client(monkeypatch):
    async def no_model(*_args, **_kwargs):
        raise AssertionError("the copy asked a model")

    monkeypatch.setattr(engine, "judge", no_model)
    with TestClient(app) as c:
        sql("DELETE FROM eval_runs WHERE live_key = :k", k=backfill.RESULTS_COPY)  # each test is its own first run
        sign_in(c, f"Results copy {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c
        all_copied()


def all_copied() -> None:
    """For the tests after these: the projects of this database need no copy, as if their app had started long ago."""
    seed.init_db()
    sql("UPDATE eval_runs SET status = 'done' WHERE live_key = :k", k=backfill.RESULTS_COPY)
    sql("DELETE FROM procrastinate_jobs WHERE task_name = 'copy_results'")


def as_before(call_id: int, *results: dict) -> None:
    """Stored as the previous release did: in Postgres under the metric's number, and in ClickHouse the same."""
    with session_scope() as db:
        call = db.get_one(CallLog, call_id)
        for r in results:
            row = Score(project_id=call.project_id, call_log_id=call_id, **r)
            db.add(row)
            db.flush()
            if call.content_version:
                analytics_store.write_scores([score_store.record_of(call, r, 1, has_rule=True, created_at=row.created_at)])
        score_store.refresh_call_outcome(db, call)


def drifted(client) -> int:
    """A metric whose prompt was edited after the migration: version 2, live version still 1."""
    mid = new_metric(client)
    sql("UPDATE metrics SET scoring_version = version WHERE id = :m", m=mid)
    assert client.patch(f"/api/v1/metrics/{mid}", json={"prompt": "Rate the tone."}).status_code == 200
    return mid


@pytest.fixture()
def written(monkeypatch):
    """How many result rows each call wrote."""
    write, counts = analytics_store.write_scores, []

    def counted(records):
        counts.append(len(records))
        write(records)

    monkeypatch.setattr(analytics_store, "write_scores", counted)
    return counts


def test_results_from_before_the_last_edit_count_as_the_live_version(client, written):
    mid = drifted(client)
    copied, legacy, newer = new_call(client.pid), new_call(client.pid, copied=False), new_call(client.pid)
    as_before(copied, result(mid, 2, 1))
    as_before(legacy, result(mid, 4, 1))
    as_before(newer, result(mid, 5, 2))
    assert backfill.run(client.pid) == 1
    assert live(mid) == 2
    assert [rows(c, mid)[2] for c in (copied, legacy, newer)] == [(2, "fail"), (4, "pass"), (5, "pass")]
    assert [view(c, mid)["stale"] for c in (copied, legacy, newer)] == [False] * 3
    assert mirror(copied, mid).metric_version == 2 and backfill.remaining(client.pid) == 0
    before = sum(written)
    assert backfill.run(client.pid) == 0 and sum(written) == before


def test_what_clickhouse_knows_of_a_result_is_kept(client):
    mid, call = drifted(client), new_call(client.pid)
    as_before(call, result(mid, 4, 1))
    with session_scope() as db:
        ref = conversations.ref_of(db.get_one(CallLog, call))
    was = analytics_store.read_scores([ref])[call][0]
    analytics_store.write_scores([was.model_copy(update={"run_id": 77, "judge_model": "m", "judge_tokens_in": 9, "content_version": 1})])
    backfill.run(client.pid)
    now = next(r for r in analytics_store.read_scores([ref])[call] if r.scoring_version == 2)
    assert (now.run_id, now.judge_model, now.judge_tokens_in, now.content_version, now.created_at) == (77, "m", 9, 1, was.created_at)


def test_versions_decide_from_the_switch_on(client):
    mid, call = drifted(client), new_call(client.pid)
    as_before(call, result(mid, 4, 1))
    backfill.run(client.pid)
    edit(client, mid, prompt="Rate the greeting.")
    backfill.run(client.pid)
    assert live(mid) == 3 and set(rows(call, mid)) == {1, 2} and view(call, mid)["stale"]


def test_a_project_made_after_the_switch_is_left_alone(client, written):
    backfill.run(client.pid)
    with TestClient(app) as other:
        sign_in(other, f"Later {secrets.token_hex(4)}")
        pid = other.get("/api/v1/auth/me").json()["project"]["id"]
        mid, call = new_metric(other), new_call(pid)
        score(call, result(mid, 4))
        edit(other, mid, prompt="Rate the tone.")
        backfill.run(pid)
    assert set(rows(call, mid)) == {1} and live(mid) == 2


def test_an_interrupted_copy_goes_on_with_the_versions_it_began_with(client, monkeypatch):
    mid, calls = drifted(client), [new_call(client.pid, copied=i % 2 == 0) for i in range(8)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    monkeypatch.setattr(backfill, "LOCKED_AT_ONCE", 2)
    write, done = analytics_store.write_scores, []

    def killed(records):
        if len(done) == 6:
            raise KeyboardInterrupt
        done.append(1)
        write(records)

    monkeypatch.setattr(analytics_store, "write_scores", killed)
    with pytest.raises(KeyboardInterrupt):
        backfill.run(client.pid)
    assert backfill.remaining(client.pid) > 0
    monkeypatch.setattr(analytics_store, "write_scores", write)
    edit(client, mid, prompt="Rate the greeting.")  # meanwhile: the old results must not become results of this
    backfill.run(client.pid)
    assert backfill.remaining(client.pid) == 0 and live(mid) == 3
    assert [set(rows(c, mid)) - {1} for c in calls] == [{2}] * 8


def test_a_pass_rule_edited_during_the_copy_reaches_every_result(client, monkeypatch):
    mid, calls = drifted(client), [new_call(client.pid) for _ in range(6)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    monkeypatch.setattr(backfill, "LOCKED_AT_ONCE", 2)
    copy, batches = backfill._copy_results_of, []

    def interrupted(*args, **kwargs):
        if len(batches) == 1:
            todo = edit(client, mid, pass_condition={"op": ">=", "value": 5})
            score_store.restate_metric(*todo[:3])
        batches.append(1)
        return copy(*args, **kwargs)

    monkeypatch.setattr(backfill, "_copy_results_of", interrupted)
    backfill.run(client.pid)
    assert live(mid) == 3
    assert [(rows(c, mid)[2], rows(c, mid)[3]) for c in calls] == [((4, "pass"), (4, "fail"))] * 6


def test_a_result_scored_a_moment_ago_is_not_written_over(client):
    mid, call = drifted(client), new_call(client.pid)
    as_before(call, result(mid, 4, 1))
    with session_scope() as db:  # the scorer keeps each result in ClickHouse first and in Postgres at the end
        score_store.publish_results(db, db.get_one(CallLog, call), [result(mid, 1, 2)], 5)
    backfill.run(client.pid)
    assert rows(call, mid)[2] == (1, "fail")


def test_a_conversation_in_use_is_waited_for_and_does_not_stop_the_others(client):
    mid, calls = drifted(client), [new_call(client.pid) for _ in range(3)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    with ThreadPoolExecutor(1) as pool, session_scope() as db:
        db.get_one(CallLog, calls[1], with_for_update=True)
        running = pool.submit(backfill.run, client.pid)
        until = time.monotonic() + 10
        while 2 not in rows(calls[2], mid) and time.monotonic() < until:
            time.sleep(0.05)
        assert 2 in rows(calls[0], mid) and 2 in rows(calls[2], mid) and 2 not in rows(calls[1], mid)
        db.commit()
        running.result(timeout=20)
    assert 2 in rows(calls[1], mid) and backfill.remaining(client.pid) == 0


def test_two_copies_at_once_beside_scoring(client):
    mid, calls = drifted(client), [new_call(client.pid, copied=i % 2 == 0) for i in range(20)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    with ThreadPoolExecutor(3) as pool:
        copies = [pool.submit(backfill.run, client.pid) for _ in range(2)]
        scoring = pool.submit(lambda: [score(c, result(mid, 1, 2)) for c in calls[::4]])
        assert sum(c.result(timeout=60) for c in copies) <= 10
        scoring.result(timeout=60)
    assert [rows(c, mid)[2] for c in calls] == [(1, "fail") if i % 4 == 0 else (4, "pass") for i in range(20)]
    assert backfill.remaining(client.pid) == 0


def test_results_of_deleted_and_archived_metrics(client):
    gone, archived, call = drifted(client), drifted(client), new_call(client.pid)
    as_before(call, result(gone, 4, 1), result(archived, 4, 1))
    with session_scope() as db:
        db.delete(db.get_one(Metric, gone))
        score_store.archive_metric(db, db.get_one(Metric, archived))
    backfill.run(client.pid)
    assert set(rows(call, gone)) == {1} and view(call, gone) is None  # nothing to count it for
    assert rows(call, archived)[2] == (4, "pass") and not view(call, archived)["stale"]
    with session_scope() as db:
        assert not {gone, archived} & {m for m, _ in score_store.counting(db, client.pid).live}


def test_everything_it_copies_is_masked_and_postgres_is_not_changed(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    mid = drifted(client)
    said = [{**WORDS[0], "content": f"Call me on {PHONE}"}, WORDS[1]]
    fields = {"transcript": said, "call_metadata": {"note": f"ring {PHONE}", "plan": "gold"}, "ended_reason": f"asked for {PHONE}"}
    legacy = new_call(client.pid, copied=False, **fields)
    started = datetime(2026, 5, 6, 9, tzinfo=timezone.utc)
    with session_scope() as db:
        db.add(Span(project_id=client.pid, trace_id="a" * 32, span_id="b" * 16, source="otel", call_log_id=legacy, name="llm", kind="LLM",
                    start_time=started, end_time=started + timedelta(seconds=1), input=f"user: {PHONE}", output="ok",
                    attributes={"caller": PHONE}))
    spoken = {**result(mid, 4, 1), "explanation": f"gave {PHONE}", "evidence": [{"quote": f"on {PHONE}", "timestamp": "00:01"}],
              "details": {"logs": PHONE}}
    as_before(legacy, spoken)
    copied = new_call(client.pid, call_metadata={"plan": "gold"})
    as_before(copied, spoken)
    backfill.run(client.pid)
    with session_scope() as db:
        call = db.get_one(CallLog, legacy)
        assert (call.transcript, call.call_metadata, call.ended_reason) == tuple(fields.values())
        refs = [conversations.ref_of(call), conversations.ref_of(db.get_one(CallLog, copied))]
    results = [r for found in analytics_store.read_scores(refs).values() for r in found if r.scoring_version == 2]
    steps, fact = analytics_store.read_steps(refs[:1])[legacy], analytics_store.read_fact(refs[0])
    assert len(results) == 2 and len(steps) == 3 and fact.metadata["plan"] == "gold"
    text = json.dumps([s.model_dump(mode="json") for s in steps] + [fact.model_dump(mode="json")] + [r.model_dump(mode="json") for r in results])
    assert "98765" not in text and "43210" not in text
    assert mirror(legacy, mid).explanation == f"gave {PHONE}"


def test_one_conversation_that_cannot_be_masked_does_not_stop_the_rest(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    mid, calls = drifted(client), [new_call(client.pid, copied=False, call_metadata={"n": i}) for i in range(3)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    mask = backfill.intake_mask.mask_record

    def refuses(project_id, record):
        if record.get("metadata", {}).get("n") == 1:
            raise backfill.intake_mask.MaskingQuarantinedError("no")
        return mask(project_id, record)

    monkeypatch.setattr(backfill.intake_mask, "mask_record", refuses)
    assert backfill.run(client.pid) == 2 and backfill.remaining(client.pid) == 1
    monkeypatch.setattr(backfill.intake_mask, "mask_record", mask)
    assert backfill.run(client.pid) == 1 and backfill.remaining(client.pid) == 0
    assert [rows(c, mid)[2] for c in calls] == [(4, "pass")] * 3


def test_the_copy_is_one_run_of_the_project(client):
    mid, call = drifted(client), new_call(client.pid)
    as_before(call, result(mid, 4, 1))
    backfill.run()
    backfill.run()
    with session_scope() as db:
        run = db.scalars(select(EvalRun).where(EvalRun.project_id == client.pid, EvalRun.live_key == backfill.RESULTS_COPY)).one()
        assert (run.kind, run.status, run.metric_versions[str(mid)]) == ("manual", "done", 2)


def test_a_copy_told_to_stop_copies_no_further_conversation_and_counts_none_as_failed(client, monkeypatch):
    mid, calls = drifted(client), [new_call(client.pid, copied=False) for _ in range(4)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    with session_scope() as db:
        backfill.fix_versions(db, serving=True, project_id=client.pid)
    sql("UPDATE eval_runs SET status = 'running', finished_at = NULL WHERE live_key = :k AND project_id = :p", k=backfill.RESULTS_COPY, p=client.pid)
    real, halt = backfill._prepare, threading.Event()

    def stopping(*args):
        out = real(*args)
        halt.set()
        return out

    monkeypatch.setattr(backfill, "COPIED_AT_ONCE", 1)
    monkeypatch.setattr(backfill, "_prepare", stopping)
    assert backfill._some(client.pid, 500, time.monotonic() + 60, halt) == (1, False)
    with session_scope() as db:
        assert sorted(bool(db.get_one(CallLog, c).content_version) for c in calls) == [False, False, False, True]
    assert backfill._copy_of(client.pid).failed == frozenset()
    monkeypatch.setattr(backfill, "_prepare", real)
    assert backfill._some(client.pid, 500, time.monotonic() + 60) == (3, True)
    assert backfill.remaining(client.pid) == 0
