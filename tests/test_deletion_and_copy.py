# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Deleting while older conversations and results are still copied to ClickHouse, and what pages say of it: the two halves of
B2-5 together. Each half has its own files (test_results_copy_release.py; test_deletion.py, test_retention.py)."""
from __future__ import annotations

import secrets
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

import pytest
from app import call_link, memory, seed
from app.config import settings
from app.db import engine, session_scope
from app.models import CallLog, utcnow
from app.services import backfill, conversations, deletion, jobs, retention
from b2_5_versions_support import new_call, new_metric, result
from sqlalchemy import event, text
from test_results_copy import as_before
from test_results_copy_release import by_the_old_release, client, seen, start  # noqa: F401

sys.path.insert(0, str(Path(__file__).parent / "contract"))
from test_b2_1_support import ch  # noqa: E402
from test_b2_5_support import TABLES, Gate, clickhouse_down, one, pg, retained, through  # noqa: E402


def stored(client, *calls: int) -> dict[str, int]:  # noqa: F811
    """In this project only: other files write results of made-up projects under the same numbers."""
    ids = ", ".join(map(str, calls))
    return {t: int(ch(f"SELECT uniqExact(conversation_id) AS n FROM {t} WHERE project_id = {client.pid} AND conversation_id IN ({ids})")[0]["n"]) for t in TABLES}


def there(*calls: int) -> list[bool]:
    return [bool(one("SELECT count(*) FROM call_logs WHERE id = :c", c=c)) for c in calls]


def older(client, n: int, *, days: int = 0, copied: bool = False, mid: int | None = None) -> list[int]:  # noqa: F811
    """Conversations as the previous release left them, with a result each."""
    at = utcnow() - timedelta(days=days)
    calls = [new_call(client.pid, copied=copied, environment="production", started_at=at) for _ in range(n)]
    for call in calls:
        as_before(call, result(mid or new_metric(client), 4, 1))
    return calls


def aged_rows() -> None:
    """As if everything in ClickHouse had been written hours ago, so that the sweep looks at it."""
    for table in TABLES:
        ch(f"CREATE TABLE aged AS {table}")
        ch(f"INSERT INTO aged SELECT * REPLACE (now64(6) - INTERVAL 3 HOUR AS written_at) FROM {table}")
        ch(f"TRUNCATE TABLE {table}")
        ch(f"INSERT INTO {table} SELECT * FROM aged")
        ch("DROP TABLE aged")


def purged() -> None:
    """The jobs of deletions. This file has no worker, so that it decides what runs when."""
    for deleted_id in pg("SELECT id FROM deleted_conversations WHERE files_removed_at IS NULL ORDER BY id"):
        with session_scope() as db:
            deletion.purge_conversation(db, deleted_id[0])


# deleted while it is copied


@pytest.mark.parametrize("copied", [False, True], ids=["the conversation", "only its results"])
def test_deleted_while_it_is_written_to_clickhouse_nothing_comes_back(client, copied):  # noqa: F811
    mid = new_metric(client)
    calls = older(client, 3, copied=copied, mid=mid)
    by_the_old_release(client, mid, prompt="Rate the tone.")  # so its results are written under another version
    start()
    failed: list[BaseException] = []

    def run(work) -> threading.Thread:
        def safely() -> None:
            try:
                work()
            except BaseException as exc:  # noqa: BLE001 - looked at below
                failed.append(exc)

        thread = threading.Thread(target=safely)
        thread.start()
        return thread

    def delete() -> None:
        with session_scope() as db:
            deletion.delete_conversation(db, calls[1], reason="user")

    with through(Gate(settings.clickhouse_url, r"INSERT INTO\s+\S*eval_scores")) as gate:
        copying = run(lambda: backfill.step(client.pid))
        assert gate.hit.wait(20), "nothing was copied"
        deleting = run(delete)
        deleting.join(1)
        gate.open()
        for thread in (copying, deleting):
            thread.join(60)
            assert not thread.is_alive(), "the copy and the delete wait for each other"
    assert not failed, failed
    backfill.step(client.pid)
    assert there(*calls) == [True, False, True] and stored(client, calls[1]) == {t: 0 for t in TABLES}
    assert stored(client, calls[0], calls[2])["eval_scores"] == 2
    now = seen(client, mid)
    assert (now["pending"], now["calls"], now["tile"], now["to_score"], now["copying"]) == (0, 2, (2, 0), 0, 0)


def test_deleted_between_being_chosen_and_being_locked_the_copy_goes_on(client, monkeypatch):  # noqa: F811
    mid = new_metric(client)
    calls = older(client, 3, mid=mid)
    start()
    real, once = backfill.ingest.lock, []

    def lock(db, project_id, external_id):
        if not once and external_id == one("SELECT external_id FROM call_logs WHERE id = :c", c=calls[1]):
            once.append(external_id)
            with session_scope() as other:
                deletion.delete_conversation(other, calls[1], reason="user")
        real(db, project_id, external_id)

    monkeypatch.setattr(backfill.ingest, "lock", lock)
    backfill.step(client.pid)
    assert once and there(*calls) == [True, False, True] and stored(client, *calls)["conversations"] == 2 and stored(client, calls[1]) == {t: 0 for t in TABLES}
    now = seen(client, mid)
    assert (now["pending"], now["tile"], now["copying"]) == (0, (2, 0), 0)


def test_a_deleted_one_that_could_not_be_masked_is_missing_no_longer(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "pii_masking", True)
    mid = new_metric(client)
    calls = older(client, 3, mid=mid)
    pg("UPDATE call_logs SET metadata = '{\"odd\": 1}' WHERE id = :c", c=calls[0])
    mask = conversations.intake_mask.mask_record

    def refuses(project_id, record):
        if (record.get("metadata") or {}).get("odd"):
            raise conversations.intake_mask.MaskingQuarantinedError("no")
        return mask(project_id, record)

    monkeypatch.setattr(conversations.intake_mask, "mask_record", refuses)
    start()
    backfill.step(client.pid)
    assert seen(client, mid)["pending"] == 1 and there(calls[0]) == [True]
    assert client.delete(f"/api/v1/calls/{calls[0]}").status_code == 200
    now = seen(client, mid)
    assert (now["pending"], now["tile"], now["to_score"]) == (0, (2, 0), 0) and backfill.remaining(client.pid) == 0
    backfill.step(client.pid)
    assert one("SELECT status FROM eval_runs WHERE project_id = :p AND live_key = :k", p=client.pid, k=backfill.RESULTS_COPY) == "done"


# retention, preview and sweep while the copy is unfinished


def test_retention_and_its_preview_do_not_care_whether_a_conversation_is_copied(client):  # noqa: F811
    mid = new_metric(client)
    old = older(client, 2, days=40, mid=mid) + older(client, 1, days=40, copied=True, mid=mid)
    young = older(client, 2, days=5, mid=mid)
    start()
    with session_scope() as db:
        assert retention.preview(db, client.pid, 30, includes_labelled=False).deletes == 3
    pg("UPDATE projects SET retention_days = 30 WHERE id = :p", p=client.pid)
    assert retained("delete_expired") == 3
    assert there(*old, *young) == [False] * 3 + [True] * 2 and stored(client, *old) == {t: 0 for t in TABLES}
    assert seen(client, mid)["pending"] == 2
    backfill.step(client.pid)
    now = seen(client, mid)
    assert (now["pending"], now["tile"], now["to_score"]) == (0, (2, 0), 0) and stored(client, *old) == {t: 0 for t in TABLES}


def test_a_label_the_previous_release_gave_last_spares_its_conversation(client):  # noqa: F811
    """Until the copy is through it is only in `feedback`."""
    mid = new_metric(client)
    labelled, other = older(client, 2, days=40, mid=mid)
    start()
    pg("INSERT INTO feedback (id, project_id, metric_id, call_log_id, agrees, comment, reviewer, history, created_at, updated_at) VALUES "
       "(900001, :p, :m, :c, false, 'wrong', 'Asha', '[]', now(), now())", p=client.pid, m=mid, c=labelled)
    pg("UPDATE projects SET retention_days = 30 WHERE id = :p", p=client.pid)
    with session_scope() as db:
        assert retention.preview(db, client.pid, 30, includes_labelled=False)[:2] == (1, 1)
    assert retained("delete_expired") == 1 and there(labelled, other) == [True, False]
    backfill.step(client.pid)
    assert pg("SELECT comment, conversation_id FROM human_labels WHERE project_id = :p", p=client.pid) == [("wrong", labelled)]
    assert retained("delete_expired") == 0


def test_the_sweep_during_a_copy_neither_stops_nor_takes_what_is_not_copied(client, caplog):  # noqa: F811
    for table in TABLES:
        ch(f"TRUNCATE TABLE {table}")
    mid = new_metric(client)
    waiting, done = older(client, 40, mid=mid), older(client, 2, copied=True, mid=mid)
    start()
    # a copy that was killed after ClickHouse had it and before Postgres did
    for table in TABLES[:2]:
        ch(f"INSERT INTO {table} SELECT * REPLACE ({waiting[0]} AS conversation_id, 5000001 AS content_version) FROM (SELECT * FROM {table} WHERE conversation_id = {done[0]})")
    aged_rows()
    before = pg("SELECT id, content_version, transcript::text FROM call_logs WHERE project_id = :p ORDER BY id", p=client.pid)
    assert retained("sweep_superseded") == 1, caplog.text  # that broken-off write, of which nobody reads anything
    assert "belong together" not in caplog.text and "other versions are kept" not in caplog.text
    assert stored(client, waiting[0])["conversation_steps"] == 0 and stored(client, *done)["conversation_steps"] == 2
    assert pg("SELECT id, content_version, transcript::text FROM call_logs WHERE project_id = :p ORDER BY id", p=client.pid) == before
    backfill.step(client.pid)
    aged_rows()
    assert retained("sweep_superseded") == 0
    now = seen(client, mid)
    assert (now["pending"], now["calls"], now["tile"]) == (0, 42, (42, 0)) and stored(client, *waiting, *done) == {t: 42 for t in TABLES}


# a move


def test_a_move_of_a_conversation_that_is_deleted_meanwhile(client):  # noqa: F811
    mid = new_metric(client)
    [call] = older(client, 1, copied=True, mid=mid)
    backfill.run(client.pid)
    agent = client.post("/api/v1/agents", json={"name": "Asha"}).json()["id"]
    with session_scope() as db:
        call_link.relink(db, db.get_one(CallLog, call), agent)
    assert one("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'settle_move' AND args->>'call_id' = :c", c=str(call)) == 1
    assert client.delete(f"/api/v1/calls/{call}").status_code == 200
    conversations.settle_move(call)
    purged()
    conversations.settle_move(call)
    assert stored(client, call) == {t: 0 for t in TABLES}


def test_a_delete_waits_for_a_move_that_is_being_settled(client):  # noqa: F811
    mid = new_metric(client)
    [call] = older(client, 1, copied=True, mid=mid)
    backfill.run(client.pid)
    agent = client.post("/api/v1/agents", json={"name": "Asha"}).json()["id"]
    pg("UPDATE call_logs SET agent_id = :a WHERE id = :c", a=agent, c=call)
    with through(Gate(settings.clickhouse_url, r"ALTER TABLE\s+\S*conversations")) as gate:
        moving = threading.Thread(target=conversations.settle_move, args=(call,))
        moving.start()
        assert gate.hit.wait(20)
        deleting = threading.Thread(target=lambda: client.delete(f"/api/v1/calls/{call}"))
        deleting.start()
        deleting.join(0.7)
        assert deleting.is_alive()
        gate.open()
        moving.join(30)
        deleting.join(30)
    assert there(call) == [False] and stored(client, call) == {t: 0 for t in TABLES}


# numbers, labels, and the checks made from notes


def test_numbers_and_agreement_after_a_delete(client):  # noqa: F811
    mid = new_metric(client)
    calls = older(client, 4, copied=True, mid=mid)
    backfill.run(client.pid)
    for call, agrees in ((calls[0], True), (calls[1], False)):
        assert client.post("/api/v1/feedback", json={"metric_id": mid, "call_log_id": call, "agrees": agrees, "comment": "c"}).status_code == 200
    listed = client.get(f"/api/v1/metrics/{mid}/feedback").json()
    assert [f["call_log_id"] for f in listed["labels"]] == [calls[1], calls[0]]
    assert client.delete(f"/api/v1/calls/{calls[1]}").status_code == 200
    now, listed = seen(client, mid), client.get(f"/api/v1/metrics/{mid}/feedback").json()
    assert (now["pending"], now["calls"], now["tile"], now["list"][0], now["to_score"]) == (0, 3, (3, 0), 3, 0)
    assert [f["call_log_id"] for f in listed["labels"]] == [calls[0]]
    [metric] = [m for m in client.get("/api/v1/metrics").json() if m["id"] == mid]
    assert (listed["total"], listed["agreement"]) == (1, 1.0) and metric["scoring"]["coverage"] == {"scored": 3, "eligible": 3}


def test_no_number_goes_below_zero_until_clickhouse_knows_of_the_delete(client):  # noqa: F811
    mid = new_metric(client)
    calls = older(client, 3, copied=True, mid=mid)
    backfill.run(client.pid)
    with clickhouse_down():
        assert client.delete(f"/api/v1/calls/{calls[0]}").status_code == 200
    now = seen(client, mid)
    assert now["to_score"] == 0 and now["pending"] == 0
    purged()
    now = seen(client, mid)
    assert (now["calls"], now["tile"], now["to_score"]) == (2, (2, 0), 0)


def test_a_blanked_check_does_not_begin_the_copy_again(client):  # noqa: F811
    """The start of the app takes a metric whose newest version does not count for one that the previous release edited."""
    agent = client.post("/api/v1/agents", json={"name": "Asha"}).json()["id"]
    call = new_call(client.pid, environment="production", agent_id=agent)
    assert client.post(f"/api/v1/calls/{call}/sme", json={"reason": "It named no price."}).status_code == 200
    with session_scope() as db:
        check = memory.expert_checks(db, db.get_one(CallLog, call))[0].id
    backfill.run(client.pid)
    for change in ({"prompt": "Was a price named? {{transcript}}"}, {"name": "Price"}, {"pass_condition": {"op": "==", "value": False}}):
        assert client.patch(f"/api/v1/metrics/{check}", json=change).status_code == 200
    state = "SELECT status, metric_versions::text, scope->>'last_id' FROM eval_runs WHERE project_id = :p AND live_key = :k"
    before = pg(state, p=client.pid, k=backfill.RESULTS_COPY)
    assert client.delete(f"/api/v1/calls/{call}").status_code == 200
    seed.init_db()
    assert pg(state, p=client.pid, k=backfill.RESULTS_COPY) == before and before[0][0] == "done"


# the settings route


def path(client) -> str:  # noqa: F811
    return f"/api/v1/projects/{client.pid}/retention"


def test_the_preview_is_stopped_like_other_pages_and_lets_the_setting_go(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr("app.db.LIST_LIMIT_S", 1)

    @event.listens_for(engine, "before_cursor_execute", retval=True)
    def held_up(conn, cursor, statement, parameters, context, executemany):
        return ("SELECT pg_sleep(5)", ()) if "count(*)" in statement and "call_logs.started_at <" in statement else (statement, parameters)

    try:
        for ask in (lambda: client.get(path(client), params={"days": 30}), lambda: client.patch(path(client), json={"retention_days": 30})):
            began = time.monotonic()
            answer = ask()
            assert (answer.status_code, time.monotonic() - began < 4) == (422, True), answer.text
    finally:
        event.remove(engine, "before_cursor_execute", held_up)
    assert client.patch(path(client), json={"retention_days": 30}).json()["retention_days"] == 30


def test_the_setting_does_not_wait_for_ever_nor_hold_up_intake(client, monkeypatch):  # noqa: F811
    with session_scope() as db:
        db.execute(text("SELECT 1 FROM projects WHERE id = :p FOR SHARE"), {"p": client.pid})  # as a batch of the nightly run
        began = time.monotonic()
        answer = client.patch(path(client), json={"retention_days": 30})
        assert answer.status_code == 503 and time.monotonic() - began < 8, answer.text
    during = []

    def meanwhile(*args, **kwargs):
        with session_scope() as db:
            db.execute(text("SET LOCAL lock_timeout = '1s'"))
            during.append(jobs.enqueue(db, "evaluate_alerts", project_id=client.pid))
            db.add(CallLog(project_id=client.pid, source="api", external_id=f"m-{secrets.token_hex(4)}", started_at=utcnow(), started_at_source="received", transcript=[]))
        return retention.Preview(0, 0, 0, 0)

    monkeypatch.setattr(retention, "preview", meanwhile)
    assert client.patch(path(client), json={"retention_days": 30}).status_code == 200 and during


def test_the_preview_of_many_conversations_is_quick(client):  # noqa: F811
    """60,000 old ones, 6,000 labels and as many notes: no part of it looks at each pair."""
    mid = new_metric(client)
    call = new_call(client.pid, started_at=utcnow() - timedelta(days=90))
    columns = [c for (c,) in pg("SELECT column_name FROM information_schema.columns WHERE table_name = 'call_logs' AND table_schema = current_schema() AND column_name <> 'id'")]
    copies = ", ".join("'q-' || g" if c == "external_id" else f"c.{c}" for c in columns)
    pg(f"INSERT INTO call_logs ({', '.join(columns)}) SELECT {copies} FROM call_logs c, generate_series(1, 60000) g WHERE c.id = :c", c=call)
    mine = "FROM call_logs WHERE project_id = :p AND id % 10 ="
    pg(f"INSERT INTO human_labels (project_id, conversation_id, metric_id, metric_version, reviewer_key, agrees) SELECT :p, id, :m, 1, 'a', true {mine} 1", p=client.pid, m=mid)
    pg(f"INSERT INTO feedback (project_id, metric_id, call_log_id, agrees, comment, reviewer, history, created_at, updated_at) SELECT :p, :m, id, true, '', '', '[]', now(), now() {mine} 1",
       p=client.pid, m=mid)
    pg(f"INSERT INTO sme_notes (project_id, call_log_id, reason, author, created_at) SELECT :p, id, 'r', 'a', now() {mine} 2", p=client.pid)
    for table in ("call_logs", "human_labels", "feedback", "sme_notes"):  # autovacuum does it within a minute
        pg(f"ANALYZE {table}")
    for more, deletes in ({"includes_labelled": False}, 48_001), ({"includes_labelled": True}, 60_001):
        began = time.monotonic()
        answer = client.get(path(client), params={"days": 30, **more})
        assert answer.status_code == 200, answer.text
        seen_ = answer.json()["preview"]
        assert abs(seen_["would_delete"] - deletes) <= 1 and time.monotonic() - began < 3
