# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Conversations that go by themselves, the sweep of ClickHouse, the erase, and the setting (services/retention.py,
routers/retention.py). The contract tests are in tests/contract/test_b2_5_deletion_contract.py."""
import asyncio
import contextlib
import json
import secrets
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from app import analytics_store, tasks
from app.config import settings
from app.db import engine, session_scope
from app.services import deletion, ingest, retention
from app.services.errors import AnalyticsUnavailable
from sqlalchemy import event, text

sys.path.insert(0, str(Path(__file__).parent / "contract"))
from test_b2_1_support import ch, client, stores, wait_until  # noqa: E402, F401
from test_b2_5_deletion_contract import a_label, aged, an_issue, copy_rows, rows_of, there  # noqa: E402
from test_b2_5_support import TABLES, Gate, Shop, clickhouse_down, given_out, in_clickhouse, in_files, in_postgres, leftovers, one, pg, retained, settle, shop, worker  # noqa: E402, F401
from test_b2_5_traps_contract import Workers  # noqa: E402


def keep(shop, days, **more) -> None:
    pg("UPDATE projects SET retention_days = :d, settings = CAST(:s AS json) WHERE id = :p", d=days, s='{"retention_includes_labelled": true}' if more.get("labelled") else "{}",
       p=shop.project_id)


@pytest.fixture(autouse=True)
def nobody_elses_limit(client):  # noqa: F811
    yield
    pg("UPDATE projects SET retention_days = NULL")


# which conversations


def test_labelled_ones_go_too_when_the_project_says_so_and_keep_only_the_verdict(shop):  # noqa: F811
    phrase = f"zebra-{secrets.token_hex(6)}"
    labelled, young = aged(shop, 31), aged(shop, 29)
    label = a_label(shop, labelled, shop.metric("Kept"), phrase)
    keep(shop, 30)
    assert retained("delete_expired") == 0
    keep(shop, 30, labelled=True)
    assert retained("delete_expired") == 1
    assert there(labelled, young) == [False, True]
    row = pg("SELECT agrees, judged_state, reviewer_key, archived_reason, conversation_id FROM human_labels WHERE id = :i", i=label)[0]
    assert tuple(row) == (False, "pass", "asha@example.test", "conversation_deleted", None)
    settle()
    assert not leftovers(phrase, hidden=True)


def test_a_label_that_was_taken_back_loses_its_words_too(shop):  # noqa: F811
    phrase = f"zebra-{secrets.token_hex(6)}"
    call = aged(shop, 31)
    a_label(shop, call, shop.metric("Removed"), phrase)
    pg("UPDATE human_labels SET archived_at = now(), archived_reason = 'removed' WHERE conversation_id = :c", c=call)
    keep(shop, 30)
    assert retained("delete_expired") == 1 and not in_postgres(phrase)


def test_each_project_has_its_own_limit(client):  # noqa: F811
    short, long, none = Shop(client), Shop(client), Shop(client)
    calls = {s: [aged(s, d) for d in (5, 40, 400)] for s in (short, long, none)}
    keep(short, 30)
    keep(long, 365)
    assert retained("delete_expired") == 3
    assert [there(*calls[s]) for s in (short, long, none)] == [[True, False, False], [True, True, False], [True, True, True]]
    assert {p for (p,) in pg("SELECT DISTINCT project_id FROM deleted_conversations WHERE reason = 'retention' AND conversation_id = ANY(:c)",
                             c=sum(calls.values(), []))} == {short.project_id, long.project_id}


def test_the_corrected_start_does_not_count(shop):  # noqa: F811
    call = aged(shop, 5)
    pg("UPDATE call_logs SET call_started_at = now() - interval '400 days' WHERE id = :c", c=call)
    keep(shop, 30)
    assert retained("delete_expired") == 0 and there(call) == [True]


def test_one_that_is_being_worked_on_waits_for_the_next_run(shop):  # noqa: F811
    from sqlalchemy import text

    busy, other = aged(shop, 31), aged(shop, 32)
    keep(shop, 30)
    with session_scope() as db:
        db.execute(text("SELECT 1 FROM call_logs WHERE id = :c FOR KEY SHARE"), {"c": busy})  # as while a result is written
        assert retained("delete_expired") == 1
        assert there(busy, other) == [True, False]
    assert retained("delete_expired") == 1 and there(busy) == [False]


def between_choosing_and_locking(monkeypatch, does) -> None:
    """`does` runs when a batch is chosen and not locked yet."""
    real = deletion.committed

    def later(*args, **kwargs):
        does()
        return real(*args, **kwargs)

    monkeypatch.setattr(deletion, "committed", later)


@pytest.mark.parametrize("what", ["a label", "a note", "off", "longer", "labelled ones spared"])
def test_what_changes_in_the_last_moment_counts(shop, monkeypatch, what):  # noqa: F811
    phrase, calls = f"zebra-{secrets.token_hex(6)}", [aged(shop, 31), aged(shop, 32)]
    metric = shop.metric("Kept")
    keep(shop, 30, labelled=what == "labelled ones spared")
    if what == "labelled ones spared":
        a_label(shop, calls[0], metric, phrase)
    does = {"a label": lambda: a_label(shop, calls[0], metric, phrase),
            "a note": lambda: shop.ask("POST", f"/calls/{calls[0]}/sme", json={"reason": phrase}, headers=shop.person("expert@example.test")),
            "off": lambda: keep(shop, None), "longer": lambda: keep(shop, 90), "labelled ones spared": lambda: keep(shop, 30)}[what]
    between_choosing_and_locking(monkeypatch, does)
    retained("delete_expired")
    assert there(*calls) == ([True, True] if what in ("off", "longer") else [True, False])
    if what not in ("off", "longer"):
        assert in_postgres(phrase)


def test_a_label_given_while_the_rows_are_being_locked_counts(shop):  # noqa: F811
    """It is committed after the run asked for its rows and before it got this one."""
    first, call = aged(shop, 40), aged(shop, 31)
    metric = shop.metric("Kept")
    keep(shop, 30)
    seen = []

    @event.listens_for(engine, "before_cursor_execute")
    def look(conn, cursor, statement, *_):
        if "FOR UPDATE SKIP LOCKED" in statement and "call_logs" in statement and not seen:
            seen.append(statement)
            a_label(shop, call, metric)

    try:
        retained("delete_expired")
    finally:
        event.remove(engine, "before_cursor_execute", look)
    assert seen and there(first, call) == [False, True]


def test_a_change_of_the_setting_waits_for_the_batch(shop, monkeypatch):  # noqa: F811
    """So its answer means that nothing goes any more."""
    call = aged(shop, 31)
    keep(shop, 30)
    waited, real, admin = [], deletion._lock_used, shop.person("admin@example.test")

    def slow(*args, **kwargs):
        change = threading.Thread(target=lambda: shop.ask("PATCH", path(shop), headers=admin, json={"retention_days": None}))
        change.start()
        change.join(0.5)
        waited.append((change, change.is_alive()))
        return real(*args, **kwargs)

    monkeypatch.setattr(deletion, "_lock_used", slow)  # nothing of the project is written yet
    assert retained("delete_expired") == 1
    [(change, still)] = waited
    change.join(20)
    assert still and not change.is_alive() and there(call) == [False]
    assert one("SELECT retention_days FROM projects WHERE id = :p", p=shop.project_id) is None


@pytest.mark.parametrize("held", ["issue", "check", "another lock"])
def test_it_does_not_wait_for_what_another_session_holds(shop, monkeypatch, held):  # noqa: F811
    monkeypatch.setattr(deletion, "SKIP_AFTER", "300ms")
    if held == "another lock":
        monkeypatch.setattr(retention, "BATCH", 1)  # one is left out with its whole batch
    busy, other = aged(shop, 32), aged(shop, 31)
    if held == "issue":
        lock = "issues WHERE id = " + str(an_issue(shop, busy, "quoted"))
    elif held == "check":
        lock = "metrics WHERE id = " + str(a_check(shop, busy))
    else:
        lock = "raw_payloads WHERE project_id = " + str(shop.project_id)
        pg("INSERT INTO raw_payloads (project_id, source, format, refs, status, note, sha256, size, uri, received_at) SELECT project_id, source, 'x', ARRAY[external_id], "
           "'stored', '', 'x', 1, '', now() FROM call_logs WHERE id = :c", c=busy)
    keep(shop, 30, labelled=True)
    with session_scope() as db:
        db.execute(text(f"SELECT 1 FROM {lock} FOR NO KEY UPDATE"))
        began = time.monotonic()
        assert retained("delete_expired") == 1
        assert time.monotonic() - began < 5 and there(busy, other) == [True, False]
    assert retained("delete_expired") == 1 and there(busy) == [False]


def test_one_that_is_being_delivered_is_skipped(shop):  # noqa: F811
    """Intake holds the lock of its id, and no row yet."""
    busy, other = aged(shop, 32), aged(shop, 31)
    keep(shop, 30)
    with session_scope() as db:
        ingest.lock(db, shop.project_id, one("SELECT external_id FROM call_logs WHERE id = :c", c=busy))
        assert retained("delete_expired") == 1 and there(busy, other) == [True, False]
    assert retained("delete_expired") == 1


# experts' notes


def a_check(shop, call: int) -> int:
    """The check the loop makes from an expert's note on this conversation."""
    from app import memory
    from app.models import CallLog

    agent = shop.agent(f"Asha {secrets.token_hex(2)}")
    pg("UPDATE call_logs SET agent_id = :a WHERE id = :c", a=agent, c=call)
    shop.ask("POST", f"/calls/{call}/sme", json={"reason": f"It named no price {secrets.token_hex(3)}."}, headers=shop.person("expert@example.test"))
    with session_scope() as db:
        return memory.expert_checks(db, db.get_one(CallLog, call))[0].id


def test_an_experts_note_keeps_its_conversation_and_the_check_made_from_it(shop):  # noqa: F811
    noted, both, plain = (aged(shop, 31) for _ in range(3))
    check = a_check(shop, noted)
    shop.ask("POST", f"/calls/{both}/sme", json={"reason": "Too slow."}, headers=shop.person("expert@example.test"))
    a_label(shop, both, shop.metric("Kept"))
    shop.ask("PATCH", f"/metrics/{check}", json={"name": "Price is named", "prompt": "Was a price named? {{transcript}}"})
    before = pg("SELECT to_jsonb(m) FROM metrics m WHERE id = :m", m=check)
    admin = shop.person("admin@example.test")

    def preview(**more) -> tuple:
        seen = shop.ask("GET", path(shop), headers=admin, params={"days": 30, **more})["preview"]
        return tuple(seen[k] for k in ("would_delete", "spared_labelled", "spared_noted", "archives_checks"))

    assert (preview(), preview(includes_labelled=True)) == ((1, 1, 1, 0), (3, 0, 0, 1))
    keep(shop, 30)
    assert retained("delete_expired") == 1 and there(noted, both, plain) == [True, True, False]
    assert pg("SELECT to_jsonb(m) FROM metrics m WHERE id = :m", m=check) == before
    keep(shop, 30, labelled=True)
    assert retained("delete_expired") == 2
    assert one("SELECT archived_at IS NOT NULL FROM metrics WHERE id = :m", m=check)


def test_switched_off_in_the_middle_it_stops(shop, monkeypatch):  # noqa: F811
    calls = [aged(shop, 31 + i) for i in range(4)]
    keep(shop, 30)
    monkeypatch.setattr(retention, "BATCH", 2)
    monkeypatch.setattr(retention, "PURGE_AT", 2)
    real = deletion.purge

    def switched_off(*args):
        keep(shop, None)
        return real(*args)

    monkeypatch.setattr(deletion, "purge", switched_off)
    assert retained("delete_expired") == 2
    assert there(*calls) == [True, True, False, False]  # the oldest first


def test_while_clickhouse_is_down_nothing_more_is_deleted_and_what_was_begun_is_finished_later(shop, monkeypatch):  # noqa: F811
    calls = [aged(shop, 31 + i) for i in range(4)]
    keep(shop, 30)
    monkeypatch.setattr(retention, "BATCH", 2)
    monkeypatch.setattr(retention, "PURGE_AT", 2)
    with clickhouse_down(), pytest.raises(AnalyticsUnavailable):
        retained("delete_expired")
    assert there(*calls) == [True] * 4

    def down(*_, **__):
        raise AnalyticsUnavailable("synthetic")

    with monkeypatch.context() as m:
        m.setattr(analytics_store, "delete_conversations", down)
        assert retained("delete_expired") == 2
    assert there(*calls) == [True, True, False, False] and any(rows_of(shop, calls[3]).values())
    assert retained("purge_left") == 2
    assert not any(rows_of(shop, calls[3]).values()) and retained("delete_expired") == 2


def test_no_job_per_conversation(shop):  # noqa: F811
    """Thousands of them would stand before the scoring of new conversations."""
    calls = [aged(shop, 31) for _ in range(5)]
    keep(shop, 30)
    assert retained("delete_expired") == 5
    assert not one("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'purge_conversation' AND lock = ANY(:l)", l=[f"conv:{c}" for c in calls])
    assert one("SELECT count(*) FROM deleted_conversations WHERE conversation_id = ANY(:c) AND files_removed_at IS NOT NULL", c=calls) == 5


# the nightly job


class Night:
    """What `tasks.retention` uses of its context."""

    class app:
        class job_manager:
            @staticmethod
            async def delete_old_jobs(**_):
                return None


def run_night() -> None:
    asyncio.run(tasks.app.tasks["retention"].func(Night()))


def test_one_night_hides_and_erases(shop):  # noqa: F811
    phrase = f"zebra-{secrets.token_hex(6)}"
    old = shop.conv(datetime.now(timezone.utc) - timedelta(days=31), ("user", phrase))
    keep(shop, 30)
    run_night()
    assert there(old) == [False] and not leftovers(phrase)
    settle()  # erase_deleted, ten minutes later
    assert not leftovers(phrase, hidden=True)
    assert one("SELECT purged_at IS NOT NULL FROM deleted_conversations WHERE conversation_id = :c", c=old)


def test_a_step_that_fails_does_not_stop_the_others(shop, monkeypatch):  # noqa: F811
    old = aged(shop, 31)
    keep(shop, 30)
    pruned = []

    def broken(db, halt):
        raise RuntimeError("synthetic")

    broken.__name__ = "broken"
    monkeypatch.setattr(tasks, "CLEANING", (broken, *tasks.CLEANING))
    monkeypatch.setattr(tasks.activity, "prune", lambda days: pruned.append(days))
    with pytest.raises(RuntimeError, match="synthetic"):
        run_night()
    assert there(old) == [False] and pruned


def test_a_run_that_used_up_its_time_queues_again_behind_the_others(shop, monkeypatch):  # noqa: F811
    calls = [aged(shop, 31) for _ in range(3)]
    keep(shop, 30)
    monkeypatch.setattr(retention, "BATCH", 1)
    monkeypatch.setattr(retention, "BUDGET_S", 0.0001)
    waiting = "SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'retention' AND status = 'todo'"
    run_night()
    assert there(*calls).count(True) >= 2 and one(waiting) == 1
    monkeypatch.setattr(retention, "BUDGET_S", 300)
    settle()  # the worker of this file does the rest
    assert there(*calls) == [False] * 3 and one(waiting) == 0


def test_a_run_with_nothing_left_does_not_queue_again(shop, monkeypatch):  # noqa: F811
    monkeypatch.setattr(retention, "BUDGET_S", 0.0001)
    pg("UPDATE deleted_conversations SET purged_at = now(), files_removed_at = now()")
    run_night()
    assert not one("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'retention'")


# the erase of a large deletion


def open_marks(shop, first: int, n: int, at: str) -> None:
    pg("INSERT INTO deleted_conversations (project_id, source, external_id_sha256, conversation_id, started_at, reason, files_removed_at) "
       "SELECT :p, 'api', md5(g::text), g, :at, 'retention', now() FROM generate_series(CAST(:f AS int), CAST(:l AS int)) g", p=shop.project_id, at=at, f=first, l=first + n - 1)


def test_seventy_thousand_marks_of_one_month_and_an_older_month(shop):  # noqa: F811
    pg("UPDATE deleted_conversations SET purged_at = now() WHERE purged_at IS NULL")
    issue = an_issue(shop, shop.conv(), "kept")
    open_marks(shop, 500_000_000, 70_000, "2026-11-10")
    open_marks(shop, 600_000_000, 1, "2026-09-10")
    pg("UPDATE issues SET evidence = CAST(:e AS json) WHERE id = :i", i=issue, e='[{"call_id": 500069999, "quote": "written back"}]')
    began = time.monotonic()
    assert retained("purge_deleted") == 70_001
    assert time.monotonic() - began < 60
    assert not one("SELECT count(*) FROM deleted_conversations WHERE purged_at IS NULL")
    assert one("SELECT evidence FROM issues WHERE id = :i", i=issue) == []


def test_a_month_that_fails_does_not_hold_up_the_others_and_is_reported(shop, monkeypatch):  # noqa: F811
    pg("UPDATE deleted_conversations SET purged_at = now() WHERE purged_at IS NULL")
    open_marks(shop, 500_000_000, 2, "2026-11-10")
    open_marks(shop, 600_000_000, 1, "2026-09-10")
    real = analytics_store.purge_partitions

    def broken(months, halt=None):
        if 202611 in months:
            raise AnalyticsUnavailable("synthetic")
        return real(months, halt)

    monkeypatch.setattr(analytics_store, "purge_partitions", broken)
    with pytest.raises(AnalyticsUnavailable):
        retained("purge_deleted")
    assert pg("SELECT conversation_id FROM deleted_conversations WHERE purged_at IS NULL ORDER BY 1") == [(500_000_000,), (500_000_001,)]


def test_a_run_that_used_up_its_time_goes_on_although_a_step_failed(shop, monkeypatch):  # noqa: F811
    aged(shop, 31), aged(shop, 31)
    keep(shop, 30)

    def broken(db, halt):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(tasks, "CLEANING", (broken,))
    monkeypatch.setattr(retention, "BUDGET_S", 0.0001)
    queued = []
    monkeypatch.setattr(tasks.jobs, "enqueue", lambda db, task, **_: queued.append(task))
    with pytest.raises(RuntimeError, match="synthetic"):
        run_night()
    assert queued == ["retention"]


# the sweep


@pytest.fixture()
def empty_clickhouse(client):  # noqa: F811
    pg("DELETE FROM call_logs WHERE id >= 990000000")
    for table in TABLES:
        ch(f"TRUNCATE TABLE {table}")


GHOSTS = 990_000_000


def in_clickhouse_only(shop, n: int) -> int:
    """`n` more conversations that Postgres does not have, two hours old; one that both have."""
    call = shop.conv()
    copy_rows("conversations", f"conversation_id = {call}", 2, conversation_id=f"{GHOSTS} + arrayJoin(range({n}))")
    return call


def known(shop, call: int, n: int) -> None:
    """Postgres has the first `n` of them."""
    columns = [c for (c,) in pg("SELECT column_name FROM information_schema.columns WHERE table_name = 'call_logs' AND table_schema = current_schema()")]
    other = {"id": f"{GHOSTS} + g", "external_id": "'ghost-' || g"}
    pg(f"INSERT INTO call_logs ({', '.join(columns)}) SELECT {', '.join(other.get(c, 'c.' + c) for c in columns)} FROM call_logs c, generate_series(0, {n - 1}) g WHERE c.id = :c", c=call)


def held() -> int:
    return int(ch("SELECT uniq(conversation_id) AS n FROM conversations")[0]["n"])


@pytest.mark.parametrize(("there", "here", "goes"), [(60, 2, 0), (60, 31, 29), (30, 10, 20), (30, 9, 0), (2000, 900, 0), (2000, 1100, 900)])
def test_the_sweep_stops_when_postgres_lacks_more_than_half(shop, empty_clickhouse, caplog, there, here, goes):  # noqa: F811
    """But for a few, in an install however small."""
    call = in_clickhouse_only(shop, there)
    known(shop, call, here)
    with given_out(GHOSTS + there):
        assert retained("sweep_superseded") == goes
    assert held() == there + 1 - goes and ("check that both databases belong together" in caplog.text) is (not goes)


def test_the_sweep_stops_when_postgres_never_gave_out_a_number(shop, empty_clickhouse, caplog):  # noqa: F811
    """As after an older backup of Postgres: the newest are only here."""
    in_clickhouse_only(shop, 3)
    assert retained("sweep_superseded") == 0
    assert held() == 4 and "was set back" in caplog.text
    with given_out(GHOSTS + 2):
        assert retained("sweep_superseded") == 3


def test_after_the_documented_step_a_new_conversation_shows_nothing_of_an_old_one(shop, empty_clickhouse):  # noqa: F811
    """docs/backend/app/deletion.md, "After a restore": Postgres is older than the ClickHouse beside it."""
    phrase, metric = f"zebra-{secrets.token_hex(6)}", shop.metric("Mood")
    last = one("SELECT last_value FROM call_logs_id_seq")
    lost = shop.conv(None, ("user", phrase))
    shop.plant(lost, metric, "fail", explanation=phrase)
    pg("DELETE FROM call_logs WHERE id = :c", c=lost)
    pg("SELECT setval('call_logs_id_seq', :n)", n=last)
    guide = (Path(__file__).parents[1] / "docs/backend/app/deletion.md").read_text()
    clickhouse, postgres = guide.partition("```sql\n")[2].partition("```")[0].split("-- Postgres\n")
    [highest] = ch(clickhouse.partition("\n")[2].strip().rstrip(";").replace("SELECT max(n)", "SELECT max(n) AS n", 1))
    pg(postgres.strip().rstrip(";").replace("<that number>", str(highest["n"])))
    new = shop.conv(None, ("user", "Somebody else."))
    assert new > lost and phrase not in json.dumps(shop.get(new))


def test_a_large_clean_up_on_record_does_not_stop_the_sweep(shop, empty_clickhouse):  # noqa: F811
    in_clickhouse_only(shop, 500)
    pg("INSERT INTO deleted_conversations (project_id, source, external_id_sha256, conversation_id, started_at, reason, files_removed_at, purged_at) "
       "SELECT :p, 'api', md5(g::text), :g + g, now(), 'retention', now(), now() FROM generate_series(0, 499) g", p=shop.project_id, g=GHOSTS)
    with given_out(GHOSTS + 500):
        assert retained("sweep_superseded") == 500
    assert held() == 1


def test_the_sweep_beside_an_empty_postgres_removes_nothing(shop, empty_clickhouse, caplog):  # noqa: F811
    in_clickhouse_only(shop, 5)
    pg("TRUNCATE call_logs CASCADE")
    with given_out(GHOSTS + 5):
        assert retained("sweep_superseded") == 0
    assert held() == 6 and "check that both databases belong together" in caplog.text


def test_the_sweep_keeps_every_version_when_the_visible_one_is_missing(shop, empty_clickhouse, caplog):  # noqa: F811
    """As after a Postgres backup older than ClickHouse is restored: what is there may be the only copy."""
    call = shop.conv()
    for table in TABLES[:2]:
        copy_rows(table, f"conversation_id = {call}", 2, content_version=7_000_001)
        ch(f"DELETE FROM {table} WHERE conversation_id = {call} AND content_version != 7000001")
    retained("sweep_superseded")
    assert rows_of(shop, call)["conversation_steps"] == 2 and "their other versions are kept" in caplog.text


def test_the_sweep_takes_the_old_words_of_one_that_has_none_now(shop, empty_clickhouse, caplog):  # noqa: F811
    call = shop.conv()
    copy_rows("conversation_steps", f"conversation_id = {call}", 2, content_version=7_000_005)
    ch(f"DELETE FROM conversation_steps WHERE conversation_id = {call} AND content_version != 7000005")
    retained("sweep_superseded")
    assert rows_of(shop, call)["conversation_steps"] == 0 and "their other versions" not in caplog.text


def test_the_sweep_leaves_other_projects_conversations_of_the_same_number(shop, empty_clickhouse):  # noqa: F811
    call = shop.conv()
    other = shop.project_id + 1_000_000
    for table in TABLES[:2]:
        copy_rows(table, f"conversation_id = {call}", 2, project_id=other)
    retained("sweep_superseded")
    assert rows_of(shop, call)["conversation_steps"] == 2
    assert ch(f"SELECT count() AS n FROM conversation_steps WHERE project_id = {other}")[0]["n"] in (0, "0")


def test_the_sweep_leaves_the_spans_of_a_living_conversation(shop, empty_clickhouse):  # noqa: F811
    call = shop.conv()
    copy_rows("conversation_steps", f"conversation_id = {call} AND idx = 1", 2, content_version=0, kind="'span'", idx=0, step_key="'trace:span'")
    copy_rows("conversation_steps", f"conversation_id = {call} AND idx = 1", 2, content_version=7_000_005)
    retained("sweep_superseded")
    assert sorted(int(r["content_version"]) for r in ch(f"SELECT DISTINCT content_version FROM conversation_steps WHERE conversation_id = {call}")) == [
        0, one("SELECT content_version FROM call_logs WHERE id = :c", c=call)]


def test_what_the_sweep_hid_is_erased_although_it_has_no_mark(shop, empty_clickhouse):  # noqa: F811
    phrase = f"zebra-{secrets.token_hex(6)}"
    call = shop.conv(None, ("user", phrase))
    copy_rows("conversation_steps", f"conversation_id = {call}", 2, conversation_id=990_000_000 + call)
    ch(f"DELETE FROM conversation_steps WHERE conversation_id = {call}")
    with given_out(990_000_000 + call):
        retained("sweep_superseded")
    assert not in_clickhouse(phrase) and in_clickhouse(phrase, hidden=True)
    assert retained("erase_hidden") == 1
    assert not in_clickhouse(phrase, hidden=True)
    assert retained("erase_hidden") == 0


def test_a_deleted_project_leaves_nothing_in_clickhouse(shop):  # noqa: F811
    call = shop.conv()
    pg("UPDATE projects SET settings = CAST(:s AS json) WHERE id = :p", s='{"demo": true}', p=shop.project_id)
    other = Shop(shop.client)
    kept = other.conv()
    shop.ask("DELETE", "/demo", headers=shop.person("admin@example.test"))
    assert not any(rows_of(shop, call).values()) and rows_of(other, kept)["conversation_steps"] == 2


# killed


STEPS = {
    "before the first batch is hidden": r"DELETE FROM\s+\S*conversations",
    "after one table of the first batch": r"DELETE FROM\s+\S*conversation_steps",
    "while it sweeps": r"max\(written_at\)",
    "at the erase": r"APPLY DELETED MASK",
    "between two erases": r"ALTER TABLE\s+\S*eval_scores\S*\s+APPLY DELETED MASK",
    "at the erase of what has no mark": r"has_lightweight_delete",
}


@pytest.mark.parametrize("when", STEPS)
def test_a_retention_run_that_is_killed_is_finished_and_takes_no_more(stores, when):  # noqa: F811
    stores.migrate()
    project, other = stores.project(), stores.project()
    phrase, kept = f"zebra-{secrets.token_hex(6)}", f"heron-{secrets.token_hex(6)}"
    gate, workers = Gate(stores.ch_url, STEPS[when]), Workers(stores)
    gate.start()
    try:
        with stores.server() as (http, _):
            for p, words, days in ((project, phrase, 40), (project, phrase, 41), (project, kept, 5), (other, kept, 40)):
                body = f'[{{"role": "user", "content": "{words}", "start_time": 0, "end_time": 1}}]'
                sent = http.post("/api/v1/calls/add", data={"transcript": body, "external_id": f"k-{secrets.token_hex(4)}", "evaluate": "false"},
                                 headers={"X-API-Key": stores.api_key(p)})
                assert sent.status_code == 200, sent.text
                # its own day: moved in both databases before anything is hidden
                move(stores, sent.json()["id"], days)
        stores.sql("UPDATE projects SET retention_days = 30 WHERE id = :p", p=project)
        stores.sql("INSERT INTO procrastinate_jobs (queue_name, task_name, lock, queueing_lock, lock_mode, args) VALUES ('slow', 'retention', 'retention', 'retention', 'mutex', '{}')")
        doomed = workers.start("slow", CLICKHOUSE_URL=gate.url)

        def reached():
            stores.sql("UPDATE procrastinate_jobs SET scheduled_at = now() WHERE status = 'todo' AND scheduled_at > now()")
            return gate.hit.is_set()

        wait_until(reached, 60, f"the run to be {when}")
        workers.kill(doomed)
        with contextlib.suppress(Exception):
            gate.stop()
        workers.finish()
        wait_until(lambda: not stores.one("SELECT count(*) FROM procrastinate_jobs WHERE status = 'doing' OR (task_name = 'retention' AND status = 'todo')"), 60, "the run to end")
        left = [*in_postgres(phrase, stores.sql), *in_clickhouse(phrase, hidden=True, url=stores.ch_url), *in_files(phrase, stores.data_dir)]
        assert not left, left
        assert stores.one("SELECT count(*) FROM call_logs") == 2 and len(ch(f"SELECT 1 AS x FROM conversation_steps WHERE content = '{kept}'", url=stores.ch_url)) == 2
    except AssertionError as failed:  # the workers say why, and only in their log
        said = Path(stores.data_dir, "worker.log").read_text(errors="replace")[-4000:]
        raise AssertionError(f"{failed}\n--- the end of worker.log ---\n{said}") from failed
    finally:
        gate.stop()
        workers.close()


def move(stores, call: int, days: int) -> None:
    """Make a stored conversation older, in both databases. The start is part of ClickHouse's sort key, so it is written again."""
    stores.sql(f"UPDATE call_logs SET started_at = started_at - interval '{days} days' WHERE id = :c", c=call)
    for table, column in (("conversations", "started_at"), ("conversation_steps", "conversation_started_at")):
        ch(f"INSERT INTO {table} SELECT * REPLACE ({column} - INTERVAL {days} DAY AS {column}) FROM {table} WHERE conversation_id = {call}", url=stores.ch_url)
        ch(f"DELETE FROM {table} WHERE conversation_id = {call} AND {column} > now() - INTERVAL 1 DAY", url=stores.ch_url)


# the setting


def path(shop) -> str:
    return f"/projects/{shop.project_id}/retention"


def test_it_is_off_and_a_limit_that_deletes_now_needs_a_number_to_agree_to(shop):  # noqa: F811
    admin = shop.person("admin@example.test")
    old, labelled, young = aged(shop, 100), aged(shop, 100), aged(shop, 10)
    aged(Shop(shop.client), 100)  # not theirs to count
    a_label(shop, labelled, shop.metric("Kept"))
    assert shop.ask("GET", path(shop), headers=admin) == {
        "retention_days": None, "retention_includes_labelled": False,
        "preview": {"retention_days": None, "retention_includes_labelled": False, "would_delete": 0, "spared_labelled": 0, "spared_noted": 0, "archives_checks": 0}}
    seen = shop.ask("GET", path(shop), headers=admin, params={"days": 90})
    assert (seen["retention_days"], seen["preview"]["would_delete"], seen["preview"]["spared_labelled"]) == (None, 1, 1)
    assert shop.ask("GET", path(shop), headers=admin, params={"days": 90, "includes_labelled": True})["preview"]["would_delete"] == 2

    refused = shop.ask("PATCH", path(shop), headers=admin, json={"retention_days": 90}, status=409)
    assert "delete 1 conversation " in refused["detail"] and "confirm_delete: 1" in refused["detail"]
    shop.ask("PATCH", path(shop), headers=admin, json={"retention_days": 90, "retention_includes_labelled": True, "confirm_delete": 1}, status=409)
    assert one("SELECT retention_days FROM projects WHERE id = :p", p=shop.project_id) is None
    shop.ask("PATCH", path(shop), headers=admin, json={"retention_days": 101})  # deletes nothing now

    shop.ask("PATCH", path(shop), headers=admin, json={"retention_days": 90, "confirm_delete": 10**9}, status=409)  # agrees to anything

    saved = shop.ask("PATCH", path(shop), headers=admin, json={"retention_days": 90, "confirm_delete": 1})
    assert (saved["retention_days"], saved["retention_includes_labelled"]) == (90, False)
    assert there(old, labelled, young) == [True] * 3  # it is the nightly run that deletes
    assert retained("delete_expired") == 1 and there(old, labelled, young) == [False, True, True]


def test_the_two_values_are_set_apart_and_other_settings_stay(shop):  # noqa: F811
    admin = shop.person("admin@example.test")
    pg("UPDATE projects SET settings = '{\"judge_llm\": {\"provider\": \"mock\"}}' WHERE id = :p", p=shop.project_id)
    shop.ask("PATCH", path(shop), headers=admin, json={"retention_days": 30})
    shop.ask("PATCH", path(shop), headers=admin, json={"retention_includes_labelled": True})
    assert tuple(pg("SELECT retention_days, settings->>'retention_includes_labelled', settings->'judge_llm'->>'provider' FROM projects WHERE id = :p",
                    p=shop.project_id)[0]) == (30, "true", "mock")
    shop.ask("PATCH", path(shop), headers=admin, json={"retention_days": None})
    assert shop.ask("GET", path(shop), headers=admin)["retention_includes_labelled"] is True
    for wrong in ({}, {"confirm_delete": 3}, {"retention_days": True}, {"retention_days": 10**9}, {"retention_includes_labelled": "yes"}, {"days": 3}):
        shop.ask("PATCH", path(shop), headers=admin, json=wrong, status=422)


@pytest.mark.parametrize("other", ["loop settings", "a deleted key"])
def test_another_change_of_the_settings_does_not_undo_this_one(shop, other):  # noqa: F811
    """Both write all the settings back."""
    admin = shop.person("admin@example.test")
    key = one("INSERT INTO credentials (project_id, provider, name, secret_enc, hint, meta, source, created_at) VALUES (:p, 'openai', 'k', '', '', '{}', 'ui', now()) RETURNING id", p=shop.project_id)
    settings_ = {"retention_includes_labelled": True, "judge_llm": {"provider": "openai", "credential_id": key}}
    pg("UPDATE projects SET settings = CAST(:s AS json) WHERE id = :p", p=shop.project_id, s=json.dumps(settings_))
    ask = (("PATCH", "/loop/settings", {"json": {"auto": True}}) if other == "loop settings" else ("DELETE", f"/credentials/{key}", {}))
    answered = []
    with session_scope() as db:
        db.execute(text("UPDATE projects SET settings = CAST(:s AS json) WHERE id = :p"), {"p": shop.project_id, "s": json.dumps({**settings_, "retention_includes_labelled": False})})
        asking = threading.Thread(target=lambda: answered.append(shop.ask(*ask[:2], headers=admin, **ask[2])))
        asking.start()
        asking.join(0.7)
        assert asking.is_alive()
    asking.join(20)
    after = one("SELECT settings FROM projects WHERE id = :p", p=shop.project_id)
    assert answered and after["retention_includes_labelled"] is False
    assert after.get("loop_auto") is True or "credential_id" not in after["judge_llm"]


def test_only_the_open_projects_admin_sees_and_sets_it(shop, client):  # noqa: F811
    other = Shop(client)
    admin = shop.person("admin@example.test")
    for method, more in (("GET", {}), ("PATCH", {"json": {"retention_days": 1}})):
        shop.ask(method, path(other), headers=admin, status=404, **more)
        shop.ask(method, path(shop), headers=shop.person("viewer@example.test", role="viewer"), status=403, **more)
        shop.ask(method, path(shop), status=403, **more)  # an API key
    assert not pg("SELECT 1 FROM projects WHERE retention_days IS NOT NULL")


def test_the_store_module_waits_long_enough_for_an_erase():
    assert analytics_store.ERASE_LIMIT_S == 25 * 60 and settings.clickhouse_timeout_s < 60


# a job told to stop looks before each item of its list (contract B3 §4.3); what is left waits for its next run


def then_stop(halt: threading.Event, real):
    def call(*args, **kwargs):
        out = real(*args, **kwargs)
        halt.set()
        return out

    return call


def stopped_run(name: str, halt: threading.Event) -> int:
    with session_scope() as db:
        return getattr(retention, name)(db, halt=halt)


def told() -> threading.Event:
    halt = threading.Event()
    halt.set()
    return halt


def deleted(shop, *calls: int) -> None:  # noqa: F811
    """Gone from Postgres; their files and ClickHouse rows are not seen to yet."""
    with session_scope() as db:
        deletion.committed(db, shop.project_id, calls, reason="retention")


def unfinished(shop) -> int:  # noqa: F811
    return one("SELECT count(*) FROM deleted_conversations WHERE project_id = :p AND files_removed_at IS NULL", p=shop.project_id)


def test_told_to_stop_retention_deletes_no_further_batch_and_cleans_up_none(shop, monkeypatch):  # noqa: F811
    calls = [aged(shop, 33 - i) for i in range(3)]
    keep(shop, 30)
    halt = threading.Event()
    monkeypatch.setattr(retention, "BATCH", 1)
    monkeypatch.setattr(deletion, "committed", then_stop(halt, deletion.committed))
    assert stopped_run("delete_expired", halt) == 1
    assert there(*calls) == [False, True, True] and unfinished(shop) == 1


def test_told_to_stop_the_clean_up_of_what_was_left_does_no_further_project(shop, monkeypatch):  # noqa: F811
    pg("UPDATE deleted_conversations SET files_removed_at = now() WHERE files_removed_at IS NULL")
    other = Shop(shop.client)
    deleted(shop, shop.conv())
    deleted(other, other.conv())
    halt = threading.Event()
    monkeypatch.setattr(deletion, "purge", then_stop(halt, deletion.purge))
    stopped_run("purge_left", halt)
    assert (unfinished(shop), unfinished(other)) == (0, 1)


@pytest.mark.parametrize("during, erased", [("purge_partitions", 2), ("delete_conversations", 0)])
def test_told_to_stop_the_erase_does_no_further_month(shop, monkeypatch, during, erased):  # noqa: F811
    """Stopped while the newest month is hidden once more, nothing of it is marked; stopped while it is rewritten, that month is done."""
    pg("UPDATE deleted_conversations SET purged_at = now() WHERE purged_at IS NULL")
    open_marks(shop, 500_000_000, 2, "2026-11-10")
    open_marks(shop, 600_000_000, 1, "2026-09-10")
    halt = threading.Event()
    monkeypatch.setattr(analytics_store, during, then_stop(halt, getattr(analytics_store, during)))
    assert stopped_run("purge_deleted", halt) == erased
    assert one("SELECT count(*) FROM deleted_conversations WHERE purged_at IS NULL") == 3 - erased
    assert retained("purge_deleted") == 3 - erased


def test_told_to_stop_no_further_month_of_hidden_rows_is_rewritten(client, monkeypatch):  # noqa: F811
    halt, rewritten = threading.Event(), []

    def rewrite(months, halt):
        rewritten.append(months)
        return True

    monkeypatch.setattr(analytics_store, "months_with_hidden_rows", lambda: [202611, 202610])
    monkeypatch.setattr(analytics_store, "purge_partitions", then_stop(halt, rewrite))
    assert stopped_run("erase_hidden", halt) == 1 and rewritten == [[202611]]


@pytest.mark.parametrize("run", ["purge_deleted", "erase_hidden"])
def test_told_to_stop_no_further_table_of_a_month_is_rewritten_and_the_month_stays_to_be_done(shop, monkeypatch, run):  # noqa: F811
    """Each table may take 25 minutes, and the worker ends two minutes after the job's 30."""
    pg("UPDATE deleted_conversations SET purged_at = now() WHERE purged_at IS NULL")
    open_marks(shop, 500_000_000, 1, "2026-11-10")
    monkeypatch.setattr(analytics_store, "months_with_hidden_rows", lambda: [202611])
    halt, rewritten, real = threading.Event(), [], analytics_store._command

    def command(sql, *args, **kwargs):
        real(sql, *args, **kwargs)
        if sql.startswith("ALTER TABLE"):
            rewritten.append(sql.split()[2])
            halt.set()

    monkeypatch.setattr(analytics_store, "_command", command)
    assert stopped_run(run, halt) == 0 and rewritten == [TABLES[0]]
    assert one("SELECT count(*) FROM deleted_conversations WHERE purged_at IS NULL") == 1
    assert retained("purge_deleted") == 1 and rewritten[1:] == list(analytics_store.TABLES)


def test_told_to_stop_no_further_file_is_removed_and_the_next_run_finishes(shop, monkeypatch):  # noqa: F811
    calls = [shop.conv(), shop.conv()]
    deleted(shop, *calls)
    halt, removed = threading.Event(), []
    store = SimpleNamespace(delete=then_stop(halt, removed.append))
    monkeypatch.setattr(deletion.recording_store, "written_for", lambda _project, ids: {i: [f"file://{i}"] for i in ids if f"file://{i}" not in removed})
    monkeypatch.setattr(deletion.recording_store, "store_for", lambda _uri: store)
    with session_scope() as db:
        assert deletion.purge(db, shop.project_id, calls, halt) == 0
    assert len(removed) == 1 and unfinished(shop) == 2
    with session_scope() as db:
        assert deletion.purge(db, shop.project_id, calls) == 2
    assert len(removed) == 2 and unfinished(shop) == 0


def test_told_to_stop_the_sweep_removes_nothing_from_a_part_of_what_is_there(shop, empty_clickhouse):  # noqa: F811
    in_clickhouse_only(shop, 3)
    with given_out(GHOSTS + 3):
        assert stopped_run("sweep_superseded", told()) == 0
        assert held() == 4
        assert retained("sweep_superseded") == 3


def test_told_to_stop_the_sweep_hides_no_further_table(shop, empty_clickhouse, monkeypatch):  # noqa: F811
    call = in_clickhouse_only(shop, 3)
    copy_rows("conversation_steps", f"conversation_id = {call}", 2, conversation_id=GHOSTS)

    def ghost_steps() -> int:
        return int(ch(f"SELECT count() AS n FROM conversation_steps WHERE conversation_id = {GHOSTS}")[0]["n"])

    halt, before = threading.Event(), ghost_steps()
    monkeypatch.setattr(analytics_store, "delete_held", then_stop(halt, analytics_store.delete_held))
    with given_out(GHOSTS + 3):
        assert stopped_run("sweep_superseded", halt) == 0
    assert before and ghost_steps() == before and held() == 1  # `conversations` was done first, the steps wait
