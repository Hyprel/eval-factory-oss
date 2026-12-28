# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-4 PR 4a: the reference harness and a run of the pull engine (BUCKET2-CONTRACT.md §7.4, §7.7, §7.8 and §7.9), against
a throwaway customer database, the test Postgres and ClickHouse, and a fake judge. Every conversation is synthetic."""
import gzip
import json
import logging
import re
import threading
from datetime import timedelta
from pathlib import Path

import hyprel_ingest as sdk
import psycopg
import pytest
from background import worker  # noqa: F401
from psycopg.rows import dict_row
from pydantic import SecretStr
from test_b2_1_support import Tenant, ch, client, clickhouse_url, free_port, judge, stored_steps, with_address  # noqa: F401
from test_b2_4a_support import (
    CONNECTORS,
    FIXTURE,
    PAIR,
    REFERENCE,
    as_utc,
    calls,
    cli_check,
    connector_class,
    connector_dir,
    cursor_of,
    customer_database,
    dry_run,
    listing,
    now,
    old_base,
    pair_table,
    pg,
    pull_module,
    run_pull,
    runs,
    set_cursor,
    source,
)

ROLE = {"agent": "assistant", "caller": "user", "assistant": "assistant", "user": "user", "human_agent": "human_agent"}


@pytest.fixture(scope="module")
def connectors(tmp_path_factory) -> Path:
    return connector_dir(tmp_path_factory.mktemp("b24a-connectors"))


@pytest.fixture(autouse=True)
def deployment(connectors, monkeypatch):
    from app.config import settings

    monkeypatch.setenv("CONNECTORS_PATH", str(connectors))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2] / "backend"))
    if hasattr(settings, "connectors_path"):
        monkeypatch.setattr(settings, "connectors_path", type(settings.connectors_path)(connectors))


@pytest.fixture()
def tenant(client):
    return Tenant(client)


@pytest.fixture()
def customer():
    with customer_database() as dsn:
        yield dsn


@pytest.fixture()
def jobs_asked(monkeypatch):
    """Records what is enqueued, and runs none of it."""
    from app.services import jobs

    asked: list[tuple[str, dict]] = []

    def record(db, task, *, lock=None, queueing_lock=None, schedule_in_s=0, queue=None, **args):
        asked.append((task, args))
        return True

    monkeypatch.setattr(jobs, "enqueue", record)
    return asked


def scored(asked) -> list[int]:
    return [args["call_id"] for task, args in asked if task == "score_conversation"]


def probe(tenant, base=None, **kwargs):
    """A source on the probe connector whose conversations all ended at `base`."""
    base = base or old_base()
    config = {"base": base.isoformat(), **kwargs.pop("config", {})}
    return source(tenant.project_id, "b24a_probe", config, last_cutoff=base - timedelta(hours=1), **kwargs), base


def outcome(run) -> tuple:
    return run.status, run.accepted, run.updated, run.skipped, run.rejected


def said(tenant, call_id: int) -> list[tuple[str, str]]:
    return [(ROLE[t["role"]], t["content"]) for t in tenant.get(call_id)["transcript"]]


def pii_text(project_id: int) -> str:
    """Every row of this database, this project's ClickHouse rows and every saved original."""
    from app.config import settings
    from app.db import Base, engine
    from sqlalchemy import select

    out = []
    with engine.connect() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name != "pii_policies":
                out += [str(row) for row in conn.execute(select(table))]
    for table in ("conversations", "conversation_steps", "eval_scores"):
        out += [json.dumps(r) for r in ch(f"SELECT * FROM {table} WHERE project_id = {project_id:d}")]
    for path in (settings.data_dir / "raw").rglob("*.gz"):
        out.append(gzip.decompress(path.read_bytes()).decode("utf-8", "replace"))
    return "\n".join(out)


def snapshot(source_id: int, project_id: int) -> dict:
    tables = {t: pg(f"SELECT * FROM {t} ORDER BY id") for t in ("sources", "source_runs", "call_logs", "raw_payloads")}
    for t in ("conversations", "conversation_steps", "eval_scores"):
        tables[t] = ch(f"SELECT count() AS n FROM {t} WHERE project_id = {project_id:d}")
    if pg("SELECT to_regclass('procrastinate_jobs')")[0][0]:
        tables["procrastinate_jobs"] = pg("SELECT count(*) FROM procrastinate_jobs")
    return tables


HANDOFF = "A\n\n(live agent) B\n\nC"


def harness_rows():
    """Every §7.2 row kind, one conversation per kind, all of them done an hour ago, and one still going on."""
    t = old_base()
    s = timedelta(seconds=30)
    rows = [("normal", t, "where is my order", "it shipped"),
            ("buffered", t, "hi", "one moment\n\nfound it"),
            ("flushed", t, "my parcel", ""), ("flushed", t + s, "it is late", "sorry about that"),
            ("opener", t, "(bot-initiated)", "your appointment is tomorrow"), ("opener", t + s, "thanks", "welcome"),
            ("handoff", t, "I want a person", HANDOFF), ("handoff", t + s, "(live agent)", "this is support\n\nI fixed it"),
            ("open", now() - timedelta(minutes=30), "started", "yes"), ("open", now() - timedelta(minutes=2), "still here", "yes")]
    expected = {
        "normal": [("user", "where is my order"), ("assistant", "it shipped")],
        "buffered": [("user", "hi"), ("assistant", "one moment"), ("assistant", "found it")],
        "flushed": [("user", "my parcel"), ("user", "it is late"), ("assistant", "sorry about that")],
        "opener": [("assistant", "your appointment is tomorrow"), ("user", "thanks"), ("assistant", "welcome")],
        "handoff": [("user", "I want a person"), ("assistant", "A"), ("human_agent", "B"), ("human_agent", "C"),
                    ("human_agent", "this is support"), ("human_agent", "I fixed it")],
    }
    return rows, expected


def test_full_harness_stores_and_scores_the_expected_turns(tenant, customer, judge):
    rows, expected = harness_rows()
    config = pair_table(customer, rows)
    found = listing(sdk.discover(CONNECTORS))
    assert found["turn_pairs.py"]["name"] == "turn_pairs" and not found["turn_pairs.py"]["error"]
    ran = cli_check(REFERENCE)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    agent = tenant.agent("Support bot")
    tenant.metric("Resolved", prompt="Was the request resolved?\n{{transcript}}")
    made = source(tenant.project_id, "turn_pairs", config, last_cutoff=old_base() - timedelta(hours=1), secret={"dsn": customer},
                  agent_id=agent, evaluate=True)

    before = snapshot(made, tenant.project_id)
    preview = dry_run(made)
    assert snapshot(made, tenant.project_id) == before
    assert len(preview["conversations"]) == 5 and preview["report"]["rejected"] == []
    assert customer not in json.dumps(preview)

    assert run_pull(made) is None
    ids = calls(tenant.project_id)
    assert set(ids) == set(expected)
    (run,) = runs(made)
    assert outcome(run) == ("done", len(expected), 0, 0, 0) and run.started_by == "manual" and run.error == ""
    for name, turns in expected.items():
        settled = tenant.settled(ids[name])
        assert said(tenant, ids[name]) == turns, name
        assert [(s.role, s.content) for s in stored_steps(ids[name]) if s.kind == "turn"] == turns, name
        assert settled["source"] == "turn_pairs" and settled["agent_id"] == agent
    assert [t["start_time"] for t in tenant.get(ids["flushed"])["transcript"]] == [0, 30, 30]
    assert judge.prompts


def expected_from(rows: list[dict]) -> list[tuple[str, str]]:
    """§7.2's table, applied to one conversation's rows."""
    turns = []
    for row in rows:
        user, bot = (row["user_message"] or ""), (row["bot_response"] or "")
        human = user.strip().lower() == "(live agent)"
        if user.strip() and not human and user.strip().lower() != "(bot-initiated)":
            turns.append(("user", user))
        for part in bot.split("\n\n"):
            part = part.strip()
            if part.lower().startswith("(live agent)"):
                human, part = True, part[len("(live agent)"):].strip()
            if part:
                turns.append(("human_agent" if human else "assistant", part))
    return turns


def load_fixture(dsn: str) -> tuple[dict, dict[str, list[dict]]]:
    """Load tests/fixtures/turn_pairs.sql; returns the reference connector's config and the rows of each conversation."""
    with psycopg.connect(dsn) as conn:
        conn.execute(FIXTURE.read_text())
    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        (table,) = conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'").fetchall()
        table = table["table_name"]
        rows = conn.execute(f'SELECT * FROM "{table}" ORDER BY event_time').fetchall()
    cls = connector_class(REFERENCE)
    field = cls.Config.model_fields.get("id_column")
    others = [c for c in rows[0] if c not in PAIR]
    keys = [c for c in others if c in cls.sample_rows[0]]
    default = field.default if field is not None and field.default in others else None
    id_column = default or next((c for c in keys if c.endswith("_id")), keys[0] if keys else others[0])
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row[id_column]), []).append(row)
    return {"table": table, "id_column": id_column, "columns": dict(zip(("time", "user", "bot"), PAIR))}, grouped


def test_the_sql_fixture_runs_through_the_harness(tenant, customer, judge):
    config, grouped = load_fixture(customer)
    every = [r for rows in grouped.values() for r in rows]
    bots = [r["bot_response"] or "" for r in every]
    users = [(r["user_message"] or "").strip().lower() for r in every]
    assert "(bot-initiated)" in users and "(live agent)" in users
    assert any(not b.strip() and u for b, u in zip(bots, users)), "no user message without a reply"
    assert any("\n\n" in b for b in bots) and any("(live agent)" in b.lower() for b in bots)
    last = {key: as_utc(rows[-1]["event_time"]) for key, rows in grouped.items()}
    edge = now() - timedelta(minutes=20)
    due = {key for key, at in last.items() if at <= edge}
    assert set(last) - due, "the fixture has no conversation still inside the quiet window"
    assert len(due) >= 2
    tenant.metric("Resolved", prompt="Was the request resolved?\n{{transcript}}")
    start = min(as_utc(r["event_time"]) for r in every) - timedelta(hours=1)
    made = source(tenant.project_id, "turn_pairs", config, last_cutoff=start, secret={"dsn": customer}, evaluate=True)
    before = snapshot(made, tenant.project_id)
    assert len(dry_run(made)["conversations"]) == min(5, len(due))
    assert snapshot(made, tenant.project_id) == before
    assert run_pull(made) is None
    ids = calls(tenant.project_id)
    assert set(ids) == due
    for key in due:
        tenant.settled(ids[key])
        assert said(tenant, ids[key]) == expected_from(grouped[key]), key


def test_reference_fetch_takes_the_half_open_window_with_all_turns(customer):
    last = now().replace(microsecond=0) - timedelta(hours=3)
    cutoff = last + timedelta(hours=2)
    early, one = last - timedelta(minutes=10), timedelta(seconds=1)
    rows = [("at-last", early, "a", "b"), ("at-last", last, "c", "d"),
            ("after-last", early, "a", "b"), ("after-last", last + one, "c", "d"),
            ("at-cutoff", early, "a", "b"), ("at-cutoff", cutoff, "c", "d"),
            ("past-cutoff", last + one, "a", "b"), ("past-cutoff", cutoff + one, "c", "d")]
    cls = connector_class(REFERENCE)
    assert cls.name == "turn_pairs" and cls.secret_names == ("dsn",)
    config = cls.Config(**pair_table(customer, rows))
    cursor = sdk.Cursor(last_cutoff=last)
    made = {c.external_id: c for c in cls().fetch(config, {"dsn": SecretStr(customer)}, cursor, cutoff)}
    assert set(made) == {"after-last", "at-cutoff"}
    for conv in made.values():
        assert [s.content for s in conv.steps] == ["a", "b", "c", "d"]
        assert conv.started_at == early and sdk.validate(conv, cursor, cutoff) == []
    assert made["after-last"].ended_at == last + one and made["at-cutoff"].ended_at == cutoff


def test_cursor_advances_to_the_cutoff_not_to_now(tenant, customer):
    last = now().replace(microsecond=0) - timedelta(hours=2)
    rows = [("at-last", last, "a", "b"),
            ("after-last", last - timedelta(minutes=5), "early", "b"), ("after-last", last + timedelta(seconds=1), "c", "d"),
            ("inside", now() - timedelta(minutes=21), "a", "b"),
            ("too-new", now() - timedelta(minutes=18), "a", "b")]
    made = source(tenant.project_id, "turn_pairs", pair_table(customer, rows), last_cutoff=last, secret={"dsn": customer})
    before = now()
    assert run_pull(made) is None
    after = now()
    ids = calls(tenant.project_id)
    assert set(ids) == {"after-last", "inside"}
    assert said(tenant, ids["after-last"]) == [("user", "early"), ("assistant", "b"), ("user", "c"), ("assistant", "d")]
    (run,) = runs(made)
    at = cursor_of(made)
    assert before - timedelta(minutes=20, seconds=2) <= at <= after - timedelta(minutes=20) + timedelta(seconds=2)
    assert run.last_cutoff == last and run.cutoff == at


def test_nothing_runs_while_the_cutoff_is_not_past_the_cursor(tenant, jobs_asked):
    at = now() - timedelta(minutes=5)
    made = source(tenant.project_id, "b24a_probe", {}, last_cutoff=at)
    assert run_pull(made) is None
    assert cursor_of(made) == at and calls(tenant.project_id) == {}


def test_a_killed_run_is_read_again_and_stores_each_once(tenant, jobs_asked, tmp_path):
    flag = tmp_path / "crash"
    flag.write_text("x")
    made, base = probe(tenant, config={"count": 200, "mode": "crash", "flag": str(flag)}, evaluate=True)
    start = cursor_of(made)
    run_pull(made)  # the crash ends the connector's own process (bucket3-contract.md §4.2), not this one
    (failed,) = runs(made)
    assert failed.status == "failed" and cursor_of(made) == start
    assert len(calls(tenant.project_id)) == 100, "every 50 conversations are committed"
    flag.unlink()
    assert run_pull(made) is None
    ids = calls(tenant.project_id)
    assert len(ids) == 200
    assert sorted(scored(jobs_asked)) == sorted(ids.values())
    _, run = runs(made)
    assert outcome(run) == ("done", 100, 0, 100, 0)
    assert cursor_of(made) > start


def test_a_failed_final_commit_leaves_neither_cursor_nor_done_row(tenant, jobs_asked):
    made, _ = probe(tenant, config={"count": 3})
    start = cursor_of(made)
    pg("CREATE OR REPLACE FUNCTION b24a_refuse() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'refused'; END $$")
    pg(f"CREATE CONSTRAINT TRIGGER b24a_refuse AFTER INSERT ON source_runs DEFERRABLE INITIALLY DEFERRED FOR EACH ROW "
       f"WHEN (NEW.source_id = {made:d} AND NEW.status = 'done') EXECUTE FUNCTION b24a_refuse()")
    try:
        run_pull(made)
        assert cursor_of(made) == start
        assert [r.status for r in runs(made) if r.status == "done"] == []
    finally:
        pg("DROP TRIGGER b24a_refuse ON source_runs")
        pg("DROP FUNCTION b24a_refuse()")
    assert run_pull(made) is None
    assert len(calls(tenant.project_id)) == 3 and cursor_of(made) > start


def test_the_same_window_again_is_all_skipped(tenant, jobs_asked):
    made, _ = probe(tenant, config={"count": 7}, evaluate=True)
    start = cursor_of(made)
    assert run_pull(made) is None
    assert len(scored(jobs_asked)) == 7
    set_cursor(made, start)
    assert run_pull(made) is None
    assert outcome(runs(made)[-1]) == ("done", 0, 0, 7, 0)
    assert len(scored(jobs_asked)) == 7 and len(calls(tenant.project_id)) == 7


def test_an_empty_window_is_done_with_zeros(tenant, jobs_asked):
    made, _ = probe(tenant, config={"count": 0})
    start = cursor_of(made)
    assert run_pull(made) is None
    (run,) = runs(made)
    assert outcome(run) == ("done", 0, 0, 0, 0)
    assert cursor_of(made) == run.cutoff > start


def test_one_unknown_role_in_ten_is_listed_and_the_rest_stored(tenant, jobs_asked):
    made, _ = probe(tenant, config={"count": 10, "mode": "role", "bad": 1})
    start = cursor_of(made)
    assert run_pull(made) is None
    (run,) = runs(made)
    assert outcome(run) == ("done", 9, 0, 0, 1)
    assert [r["reason_code"] for r in run.rejections] == ["unknown_role"]
    assert len(calls(tenant.project_id)) == 9 and cursor_of(made) > start


def test_all_unknown_roles_fail_the_run(tenant, jobs_asked):
    made, _ = probe(tenant, config={"count": 10, "mode": "role", "bad": 10})
    start = cursor_of(made)
    run_pull(made)
    (run,) = runs(made)
    assert run.status == "failed" and run.rejected == 10
    assert calls(tenant.project_id) == {} and cursor_of(made) == start


def test_a_conversation_newer_than_the_cutoff_is_not_stored(tenant, jobs_asked):
    made, _ = probe(tenant, config={"count": 1, "mode": "future"})
    run_pull(made)
    (run,) = runs(made)
    assert [r["reason_code"] for r in run.rejections] == ["outside_window"]
    assert run.status == "failed" and calls(tenant.project_id) == {}


def test_a_secret_in_an_exception_reaches_no_row_or_log(tenant, jobs_asked, caplog, capfd):
    secret = "synthetic-hunter2-Q9z"
    made, _ = probe(tenant, config={"mode": "boom"}, secret={"token": secret})
    start = cursor_of(made)
    with caplog.at_level(logging.DEBUG):
        raised = run_pull(made)
        if raised is not None:
            logging.getLogger("b24a").debug("the task raised %s", type(raised).__name__)
    (run,) = runs(made)
    assert run.status == "failed" and cursor_of(made) == start
    assert "ValueError" in run.error and re.search(r"b24a_probe\.py(:|, line | line )\d+", run.error), run.error
    assert "login failed" not in run.error
    out = capfd.readouterr()
    everything = "\n".join([str(runs(made)), str(pg("SELECT * FROM sources WHERE id = :i", i=made)), caplog.text, out.out, out.err])
    assert secret not in everything


def test_clickhouse_down_fails_the_run_and_the_retry_stores_once(tenant, jobs_asked, monkeypatch):
    from app import analytics_store
    from app.config import settings

    made, _ = probe(tenant, config={"count": 5}, evaluate=True)
    start = cursor_of(made)
    with monkeypatch.context() as down:
        down.setattr(settings, "clickhouse_url", with_address(clickhouse_url(), "127.0.0.1", free_port()))
        analytics_store.reset()
        run_pull(made)
    analytics_store.reset()
    assert [r.status for r in runs(made)] == ["failed"]
    assert cursor_of(made) == start and calls(tenant.project_id) == {}
    assert run_pull(made) is None
    assert len(calls(tenant.project_id)) == 5 and len(scored(jobs_asked)) == 5
    assert outcome(runs(made)[-1]) == ("done", 5, 0, 0, 0)


def test_poll_sources_leaves_disabled_and_recently_run_sources_alone(tenant, jobs_asked):
    due, _ = probe(tenant, config={"prefix": "due"})
    off, _ = probe(tenant, config={"prefix": "off"}, enabled=False)
    recent, _ = probe(tenant, config={"prefix": "recent"})
    pg("INSERT INTO source_runs (source_id, started_by, status, last_cutoff, cutoff, started_at, duration_ms) "
       "VALUES (:s, 'schedule', 'done', now() - interval '3 hours', now() - interval '2 hours', now() - interval '5 minutes', 1)", s=recent)
    pull_module().poll_sources()
    asked = {args["source_id"] for task, args in jobs_asked if task == "pull_source"}
    assert due in asked or runs(due), "an enabled, due source was not polled"
    assert off not in asked and runs(off) == []
    assert recent not in asked and len(runs(recent)) == 1
    stored = calls(tenant.project_id)
    assert "off-0" not in stored and "recent-0" not in stored


def test_a_scheduled_run_of_a_disabled_source_does_nothing(tenant, jobs_asked):
    made, _ = probe(tenant, config={"count": 2}, enabled=False)
    start = cursor_of(made)
    assert run_pull(made, started_by="schedule") is None
    assert runs(made) == [] and calls(tenant.project_id) == {} and cursor_of(made) == start


def test_two_runs_of_one_source_do_not_overlap(tenant, jobs_asked):
    made, _ = probe(tenant, config={"count": 60, "mode": "slow"})
    threads = [threading.Thread(target=run_pull, args=(made,)) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not any(t.is_alive() for t in threads)
    assert len(calls(tenant.project_id)) == 60
    done = sorted((r.last_cutoff, r.cutoff) for r in runs(made) if r.status == "done")
    assert done, str(runs(made))
    assert all(a[1] <= b[0] for a, b in zip(done, done[1:])), f"two runs took the same window: {done}"


CANARIES = ("4111 1111 1111 1111", "4111111111111111", "9876543210")


def test_planted_card_and_phone_are_nowhere(tenant, jobs_asked, monkeypatch, caplog, capfd, tmp_path):
    from app.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)  # originals other test files left unmasked are not this run's
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "b24a-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")
    made, _ = probe(tenant, config={"count": 2, "mode": "pii"})
    with caplog.at_level(logging.DEBUG):
        preview = json.dumps(dry_run(made))
        assert run_pull(made) is None
    assert outcome(runs(made)[-1]) == ("done", 2, 0, 0, 0)
    out = capfd.readouterr()
    stored = pii_text(tenant.project_id)
    everything = "\n".join([stored, preview, caplog.text, out.out, out.err])
    assert not [c for c in CANARIES if c in everything]
    assert "lookup_account" in stored and "lookup_account" in preview
    assert pg("SELECT count(*) FROM raw_payloads WHERE project_id = :p AND format = 'canonical'", p=tenant.project_id)[0][0] >= 1


def test_dry_run_writes_nothing_and_shows_five_of_eight(tenant, jobs_asked):
    made, _ = probe(tenant, config={"count": 8}, evaluate=True)
    before = snapshot(made, tenant.project_id)
    preview = dry_run(made)
    assert len(preview["conversations"]) == 5
    assert preview["report"]["rejected"] == []
    assert as_utc(preview["last_cutoff"]) == cursor_of(made)
    assert snapshot(made, tenant.project_id) == before
    assert jobs_asked == []


def test_dry_run_reads_at_most_fifty(tenant, jobs_asked):
    made, _ = probe(tenant, config={"count": 60})
    preview = dry_run(made)
    assert len(preview["conversations"]) == 5 and preview["report"]["accepted"] <= 50


def test_dry_run_subprocess_gets_no_keys_or_database_addresses(tenant, jobs_asked, monkeypatch, tmp_path, caplog, capfd):
    for key in ("VAULT_KEY_B24A", "DATABASE_URL_B24A", "CLICKHOUSE_URL_B24A"):
        monkeypatch.setenv(key, "canary")
    secret = "synthetic-token-Zx81"
    seen = tmp_path / "seen.json"
    made, _ = probe(tenant, config={"report": str(seen)}, secret={"token": secret})
    with caplog.at_level(logging.DEBUG):
        preview = json.dumps(dry_run(made))
    child = json.loads(seen.read_text())
    assert not [k for k in child["env"] if k.startswith(("VAULT_KEY", "DATABASE_URL", "CLICKHOUSE_URL"))]
    assert not [k for k, v in child["env"].items() if secret in v]
    assert not [a for a in child["argv"] if secret in a]
    assert any("hyprel_ingest" in a or a.endswith("cli.py") for a in child["argv"]), "Dry Run did not run fetch in `python -m hyprel_ingest.cli`"
    out = capfd.readouterr()
    assert secret not in "\n".join([preview, caplog.text, out.out, out.err])
