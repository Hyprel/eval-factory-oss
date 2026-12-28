# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A copied database is as good as a migrated one, and spreading the tests over more workers disturbs no test.

Stores.migrate(): the first one of a process on an empty database runs `python -m app.migrate`, later ones copy what it
made. Scheduling under `--dist loadgroup`: a test with a database of its own goes to any worker, every other file stays on
one worker, in order and in one piece. Both are watched from outside, some of it in a pytest run of its own with databases
of its own. Needs the test Postgres (its user may create databases) and ClickHouse."""
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import psycopg
import pytest
from sqlalchemy.engine import make_url

from test_b2_1_support import PREVIOUS_HEAD, Stores, ch, clickhouse_url, with_database

ROOT = Path(__file__).resolve().parents[2]


# What a database holds, read from the server's own catalogs

CATALOG = {
    "columns": """SELECT table_name, column_name, ordinal_position, data_type, udt_name, is_nullable, column_default,
                  character_maximum_length, numeric_precision, is_identity, is_generated, generation_expression, collation_name
                  FROM information_schema.columns WHERE table_schema = 'public' ORDER BY 1, 3""",
    "relations": """SELECT c.relname, c.relkind, c.relpersistence, c.reloptions::text FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'public' ORDER BY 1""",
    "indexes": "SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' ORDER BY 1, 2",
    "constraints": """SELECT c.conrelid::regclass::text, c.conname, pg_get_constraintdef(c.oid), c.convalidated FROM pg_constraint c
                      JOIN pg_namespace n ON n.oid = c.connamespace WHERE n.nspname = 'public' ORDER BY 1, 2""",
    "sequences": """SELECT sequencename, data_type::text, start_value, increment_by, min_value, max_value, cycle, last_value
                    FROM pg_sequences WHERE schemaname = 'public' ORDER BY 1""",
    "functions": """SELECT p.proname, pg_get_functiondef(p.oid) FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
                    WHERE n.nspname = 'public' AND p.prokind IN ('f', 'p') AND NOT EXISTS
                    (SELECT 1 FROM pg_depend d WHERE d.objid = p.oid AND d.deptype = 'e') ORDER BY 1, 2""",
    "triggers": "SELECT tgrelid::regclass::text, tgname, pg_get_triggerdef(oid), tgenabled FROM pg_trigger WHERE NOT tgisinternal ORDER BY 1, 2",
    "types": """SELECT t.typname, t.typtype, (SELECT array_agg(e.enumlabel ORDER BY e.enumsortorder)::text FROM pg_enum e WHERE e.enumtypid = t.oid)
                FROM pg_type t JOIN pg_namespace n ON n.oid = t.typnamespace WHERE n.nspname = 'public' ORDER BY 1""",
    "extensions": "SELECT extname, extversion FROM pg_extension ORDER BY 1",
    "settings": "SELECT setrole, setconfig::text FROM pg_db_role_setting WHERE setdatabase = (SELECT oid FROM pg_database WHERE datname = current_database())",
}
WHEN = re.compile(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(\.\d+)?([+-]\d\d(:?\d\d)?)?")  # a seeded row carries the time it was made


def postgres_of(store: Stores) -> dict:
    found = {name: [list(map(str, r)) for r in store.sql(query)] for name, query in CATALOG.items()}
    found["rows"] = {
        table: sorted(WHEN.sub("<time>", r[0]) for r in store.sql(f'SELECT to_jsonb(t)::text FROM "{table}" t'))
        for (table,) in store.sql("SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY 1")}
    return found


def clickhouse_of(store: Stores) -> dict:
    name, url = store.ch_database, clickhouse_url()
    tables = ch(f"""SELECT name, engine, engine_full, create_table_query, partition_key, sorting_key, primary_key, sampling_key, total_rows
                    FROM system.tables WHERE database = '{name}' ORDER BY name""", url=url)
    columns = ch(f"""SELECT table, name, type, position, default_kind, default_expression, compression_codec, is_in_sorting_key
                     FROM system.columns WHERE database = '{name}' ORDER BY table, position""", url=url)
    skips = ch(f"SELECT table, name, type_full, expr, granularity FROM system.data_skipping_indices WHERE database = '{name}' ORDER BY table, name", url=url)
    found = {"tables": tables, "columns": columns, "indices": skips}
    return json.loads(json.dumps(found).replace(name, "<database>"))


def state_of(store: Stores) -> dict:
    return {"postgres": postgres_of(store), "clickhouse": clickhouse_of(store)}


def same(a: dict, b: dict) -> None:
    for server in ("postgres", "clickhouse"):
        for part in a[server]:
            assert a[server][part] == b[server][part], f"{server} {part} differ"


@pytest.fixture()
def three():
    """Three empty databases of their own."""
    made = [Stores(), Stores(), Stores()]
    try:
        yield made
    finally:
        for store in made:
            store.close()


def test_a_first_and_a_later_migrate_make_what_app_migrate_makes(three):
    real, first, later = three
    code, out = real.run("app.migrate")
    assert code == 0, out[-3000:]
    first.migrate()
    later.migrate()
    wanted = state_of(real)
    assert wanted["postgres"]["rows"]["alembic_version"] and wanted["postgres"]["rows"]["migrations_run"]
    assert wanted["postgres"]["sequences"] and wanted["clickhouse"]["tables"], "nothing to compare"
    same(wanted, state_of(first))
    same(wanted, state_of(later))


def test_app_migrate_finds_nothing_to_do_on_a_copy(three):
    first, copy, _ = three
    first.migrate()
    copy.migrate()
    before = state_of(copy)
    code, out = copy.run("app.migrate")
    assert code == 0, out[-3000:]
    assert "migrating the database from" not in out, out[-3000:]
    same(before, state_of(copy))


def test_what_is_written_to_one_copy_is_not_seen_in_the_next(three):
    real, one, other = three
    code, out = real.run("app.migrate")
    assert code == 0, out[-3000:]
    one.migrate()
    other.migrate()
    url = clickhouse_url()
    stored = f"SELECT name FROM system.tables WHERE database = '{one.ch_database}' AND engine LIKE '%MergeTree'"
    column = ch(f"SELECT table, name, type FROM system.columns WHERE database = '{one.ch_database}' AND table IN ({stored}) AND position = 1 ORDER BY table", url=url)[0]
    table, name, kind = column["table"], column["name"], column["type"].replace("'", "\\'")
    ch(f"INSERT INTO `{one.ch_database}`.`{table}` (`{name}`) SELECT defaultValueOfTypeName('{kind}')", url=url)
    ch(f"CREATE TABLE `{one.ch_database}`.only_here (a UInt8) ENGINE = MergeTree ORDER BY a", url=url)
    one.project()
    one.sql("CREATE TABLE only_here (a int)")
    assert ch(f"SELECT count() AS n FROM `{one.ch_database}`.`{table}`", url=url)[0]["n"] == 1

    assert other.one("SELECT count(*) FROM projects") == real.one("SELECT count(*) FROM projects")
    same(state_of(real), state_of(other))
    with_a_third = Stores()
    try:
        with_a_third.migrate()
        same(state_of(real), state_of(with_a_third))
    finally:
        with_a_third.close()


@pytest.fixture()
def spawned(monkeypatch) -> list[str]:
    """The command of every process this one starts."""
    commands: list[str] = []

    class Recorded(subprocess.Popen):
        def __init__(self, args, *rest, **kwargs):
            commands.append(args if isinstance(args, str) else " ".join(map(str, args)))
            super().__init__(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", Recorded)
    return commands


def migrations_started(spawned: list[str]) -> int:
    return sum(bool(re.search(r"(^| )-m app\.migrate($| )", command)) for command in spawned)


def test_a_database_at_an_older_revision_is_really_migrated(three, spawned):
    seed, old, _ = three
    seed.migrate()  # whatever it keeps of an empty database must not be what an old one gets
    old.upgrade_to(PREVIOUS_HEAD)
    project = old.project()
    spawned.clear()
    old.migrate()
    assert migrations_started(spawned) == 1, spawned
    assert old.one("SELECT count(*) FROM projects WHERE id = :p", p=project) == 1, "its rows are gone"
    assert old.sql("SELECT version_num FROM alembic_version") == seed.sql("SELECT version_num FROM alembic_version")


@pytest.mark.parametrize("what", ["a migrated database with rows", "a database with one table of its own"])
def test_a_database_with_any_table_is_never_replaced(three, spawned, what):
    seed, used, _ = three
    seed.migrate()
    if what == "a migrated database with rows":
        used.migrate()
        used.project()
    used.sql("CREATE TABLE kept (a int)")
    used.sql("INSERT INTO kept VALUES (7)")
    spawned.clear()
    used.migrate()
    assert migrations_started(spawned) == 1, spawned
    assert used.sql("SELECT a FROM kept") == [(7,)]


# In a pytest run of its own


def admin_url() -> str:
    return make_url(os.environ["DATABASE_URL"]).set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)


def postgres_databases() -> set[str]:
    with psycopg.connect(admin_url(), autocommit=True) as conn:
        return {r[0] for r in conn.execute("SELECT datname FROM pg_database")}


def clickhouse_databases() -> set[str]:
    return {r["name"] for r in ch("SELECT name FROM system.databases", url=clickhouse_url())}


class OwnRun:
    """A pytest run whose conftest databases have names no other run uses, dropped afterwards."""

    def __init__(self):
        self.tag = f"ciq{secrets.token_hex(4)}"
        self.pg = make_url(os.environ["DATABASE_URL"]).set(database=f"{self.tag}_test").render_as_string(hide_password=False)
        self.ch = with_database(clickhouse_url(), f"{self.tag}_test")

    def pytest(self, cwd: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        outer = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
        paths = [str(ROOT / "tests"), str(ROOT / "tests" / "contract"), str(ROOT / "backend")]
        outer.update(TEST_DATABASE_URL=self.pg, TEST_CLICKHOUSE_URL=self.ch, PYTHONPATH=os.pathsep.join(paths), **env)
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args], cwd=cwd, env=outer,
                              capture_output=True, text=True, timeout=600)

    def drop(self):
        with psycopg.connect(admin_url(), autocommit=True) as conn:
            for name in postgres_databases():
                if name.startswith(self.tag):
                    conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        for name in clickhouse_databases():
            if name.startswith(self.tag):
                ch(f"DROP DATABASE IF EXISTS `{name}` SYNC", url=clickhouse_url())


@pytest.fixture()
def own_run():
    run = OwnRun()
    try:
        yield run
    finally:
        run.drop()


INNER = '''
import re
import subprocess

from test_b2_1_support import PREVIOUS_HEAD, Stores, stores  # noqa: F401 - fixture

STARTED = []
real = subprocess.Popen


class Recorded(real):
    def __init__(self, args, *rest, **kwargs):
        STARTED.append(args if isinstance(args, str) else " ".join(map(str, args)))
        super().__init__(args, *rest, **kwargs)


subprocess.Popen = Recorded


def migrated(store):
    before = len(STARTED)
    store.migrate()
    return sum(bool(re.search(r"(^| )-m app[.]migrate($| )", c)) for c in STARTED[before:])


def test_1_the_first_migrate_of_the_process_is_on_a_database_that_is_not_empty(stores):
    stores.upgrade_to(PREVIOUS_HEAD)
    stores.project("Old")
    assert migrated(stores) == 1


def test_2_the_first_empty_one_runs_app_migrate_and_is_not_the_old_one(stores):
    assert migrated(stores) == 1, "a database with rows was taken for the template"
    assert stores.one("SELECT count(*) FROM projects") == 0
    stores.project("Written after the first migrate")
    stores.sql("CREATE TABLE written_after (a int)")


def test_3_a_later_empty_one_is_copied_without_the_first_one_s_writes(stores):
    assert migrated(stores) == 0, "app.migrate ran again for an empty database"
    assert stores.one("SELECT count(*) FROM projects") == 0
    assert stores.one("SELECT to_regclass('written_after')") is None
    other = Stores()
    try:
        assert migrated(other) == 0
        assert other.pg_url.database != stores.pg_url.database
    finally:
        other.close()


def test_4_app_migrate_run_by_name_stays_real(stores):
    before = len(STARTED)
    code, out = stores.run("app.migrate")
    assert code == 0, out
    assert "migrating the database from empty" in out, out
    assert len(STARTED) == before + 1
'''


@pytest.mark.alone  # it compares the server's databases before and after, so no other test may be making any
def test_one_run_migrates_once_and_leaves_no_database_behind(own_run, tmp_path):
    (tmp_path / "test_inner.py").write_text(INNER)
    shutil.copy(ROOT / "tests" / "conftest.py", tmp_path / "conftest.py")
    postgres, clickhouse = postgres_databases(), clickhouse_databases()
    done = own_run.pytest(ROOT, "-c", str(ROOT / "pyproject.toml"), "--rootdir", str(tmp_path), "-n", "0", str(tmp_path / "test_inner.py"))
    assert done.returncode == 0, done.stdout[-6000:] + done.stderr[-3000:]
    assert "4 passed" in done.stdout, done.stdout[-3000:]
    of_conftest = {f"{own_run.tag}_test"}
    assert postgres_databases() - postgres - of_conftest == set(), "Postgres databases are left behind"
    assert clickhouse_databases() - clickhouse - of_conftest == set(), "ClickHouse databases are left behind"


# Scheduling: each dummy test writes down which worker ran it, and when in that worker's order

RECORD = '''
import json
import os
import time

import pytest
from xdist.remote import WorkerInteractor


def unit(node):
    """What --dist loadgroup keeps together: the group of the id xdist schedules by, else the test alone."""
    group = WorkerInteractor._group_name(node)
    return (node.nodeid + (f"@{group}" if group else "")).rsplit("@", 1)[-1]


def ran(request):
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    with open(os.path.join(os.environ["ORDER_DIR"], worker), "a") as log:
        log.write(json.dumps([request.node.path.name, request.node.name, unit(request.node)]) + "\\n")
    time.sleep(0.15)


@pytest.fixture()
def stores():
    return "a database of its own"


@pytest.fixture()
def lab():
    return "a database of its own"


@pytest.fixture()
def lanes_lab():
    return "a database of its own"
'''
# A file that fills the shared tables in one test and reads them in later ones: a truncate in the middle of it would empty them.
ROWS = '''
from dummies import ran, stores  # noqa: F401


def shared(statement):
    from app import models  # noqa: F401 - registers the tables
    from app.db import Base, engine

    with engine.begin() as conn:
        Base.metadata.create_all(conn, checkfirst=True)
        result = conn.exec_driver_sql(statement)
        return result.fetchall() if result.returns_rows else None


def count():
    return shared("SELECT count(*) FROM projects WHERE name = '{name}'")[0][0]


def test_00_leaves_a_row(request):
    ran(request)
    shared("INSERT INTO projects (name, settings, created_at) VALUES ('{name}', '{{}}', now())")


def test_01_own(request, stores):
    ran(request)


def test_02_reads_it(request):
    ran(request)
    assert count() == 1, "the tables were emptied in the middle of the file"


def test_03_own(request, stores):
    ran(request)


def test_04_reads_it_again(request):
    ran(request)
    assert count() == 1, "the tables were emptied in the middle of the file"


def test_05_reads_it_last(request):
    ran(request)
    assert count() == 1, "the tables were emptied in the middle of the file"
'''
PLAIN = '''
import pytest
from dummies import ran


@pytest.mark.parametrize("n", range(4))
def test_00_parametrized(request, n):
    ran(request)


class TestInAClass:
    def test_01(self, request):
        ran(request)

    def test_02(self, request):
        ran(request)


def test_03(request):
    ran(request)


def test_04(request):
    ran(request)
'''
OWN = '''
import pytest
from dummies import {fixture}, ran  # noqa: F401


@pytest.fixture()
def through_another({fixture}):
    return {fixture}


@pytest.mark.parametrize("n", range(6))
def test_direct(request, {fixture}, n):
    ran(request)


@pytest.mark.parametrize("n", range(3))
def test_indirect(request, through_another, n):
    ran(request)
'''
# The same names as a module's or a session's fixture: one database that the file's tests share.
SHARED_LAB = '''
import pytest
from dummies import ran


@pytest.fixture(scope="module")
def lab():
    return "one for the whole file"


@pytest.mark.parametrize("n", range(8))
def test_shares(request, lab, n):
    ran(request)
'''
OWN_FILES = {"test_own_stores.py": "stores", "test_own_lab.py": "lab", "test_own_lanes.py": "lanes_lab"}
MIXED = ["test_rows_a.py", "test_rows_b.py"]
SHARED_FILES = [*MIXED, "test_plain.py", "test_shared_lab.py"]  # each of them has tests that stay together


def scheduled(own_run: OwnRun, tmp_path: Path, *dist: str) -> tuple[subprocess.CompletedProcess[str], dict[str, list[tuple[str, str]]], dict[tuple[str, str], str]]:
    """The run, worker -> [(file, test id)] in the order the worker ran them, and (file, test id) -> its scheduling unit."""
    folder, order = tmp_path / "suite", tmp_path / "order"
    folder.mkdir()
    order.mkdir()
    shutil.copy(ROOT / "tests" / "conftest.py", folder / "conftest.py")
    (folder / "dummies.py").write_text(RECORD)
    for name in MIXED:
        (folder / name).write_text(ROWS.format(name=name))
    (folder / "test_plain.py").write_text(PLAIN)
    (folder / "test_shared_lab.py").write_text(SHARED_LAB)
    for name, fixture in OWN_FILES.items():
        (folder / name).write_text(OWN.format(fixture=fixture))
    done = own_run.pytest(ROOT, "-c", str(ROOT / "pyproject.toml"), "--rootdir", str(folder), *dist, str(folder), ORDER_DIR=str(order))
    logs = {p.name: [json.loads(line) for line in p.read_text().splitlines()] for p in order.iterdir()}
    ran = {worker: [(f, test) for f, test, _ in lines] for worker, lines in logs.items()}
    units = {(f, test): unit for lines in logs.values() for f, test, unit in lines}
    assert sum(map(len, ran.values())) == 2 * 6 + 8 + 8 + 3 * 9, done.stdout[-6000:] + done.stderr[-3000:]
    return done, ran, units


def passed(done: subprocess.CompletedProcess[str]) -> None:
    assert done.returncode == 0, done.stdout[-6000:] + done.stderr[-3000:]


def has_own_database(file: str, test: str) -> bool:
    return file in OWN_FILES or (file in MIXED and test.endswith("_own"))


def test_loadgroup_spreads_only_the_tests_with_a_database_of_their_own(own_run, tmp_path):
    done, ran, units = scheduled(own_run, tmp_path, "-n", "3", "--dist", "loadgroup")
    assert len(ran) == 3, ran.keys()  # xdist gives every worker a unit before any gets a second one
    # Which idle worker takes a spread test is chance, so the units are checked, not where they landed.
    sharing = Counter(units.values())
    held = {test: unit for test, unit in units.items() if has_own_database(*test) and sharing[unit] != 1}
    assert not held, f"tests with a database of their own are held together: {held}"
    of_file: dict[str, set[str]] = {}
    for (file, test), unit in units.items():
        if not has_own_database(file, test):
            of_file.setdefault(file, set()).add(unit)
    assert {f: len(u) for f, u in of_file.items()} == {f: 1 for f in SHARED_FILES}, of_file
    assert len(set().union(*of_file.values())) == len(of_file), f"two files share a unit: {of_file}"
    workers: dict[str, set[str]] = {}
    for worker, tests in ran.items():
        for file, test in tests:
            if not has_own_database(file, test):
                workers.setdefault(file, set()).add(worker)
    assert {f: len(w) for f, w in workers.items()} == {f: 1 for f in SHARED_FILES}, ran
    passed(done)


def test_no_test_or_file_comes_in_between_a_file_s_own_tests(own_run, tmp_path):
    """conftest empties the tables before each file: on one worker, a file that shares them runs in file order and nothing
    else, another file's test or a spread one, runs between its first and its last."""
    done, ran, _ = scheduled(own_run, tmp_path, "-n", "3", "--dist", "loadgroup")
    plain_order = ["test_00_parametrized[0]", "test_00_parametrized[1]", "test_00_parametrized[2]", "test_00_parametrized[3]",
                   "test_01", "test_02", "test_03", "test_04"]
    shared = {name: ["test_00_leaves_a_row", "test_02_reads_it", "test_04_reads_it_again", "test_05_reads_it_last"] for name in MIXED}
    shared |= {"test_plain.py": plain_order, "test_shared_lab.py": [f"test_shares[{n}]" for n in range(8)]}
    for file, wanted in shared.items():
        holders = [tests for tests in ran.values() if any(f == file and not has_own_database(f, t) for f, t in tests)]
        assert len(holders) == 1, f"{file}: {ran}"
        at = [i for i, (f, t) in enumerate(holders[0]) if f == file and not has_own_database(f, t)]
        span = holders[0][at[0]:at[-1] + 1]
        assert [t.split("@")[0] for _, t in (holders[0][i] for i in at)] == wanted, f"{file} ran out of order: {holders[0]}"
        assert [f for f, t in span] == [file] * len(span) and not any(has_own_database(f, t) for f, t in span), f"{file} was interrupted: {span}"
    passed(done)  # among them, the tests that read the rows an earlier test of their file left


def test_without_xdist_nothing_changes(own_run, tmp_path):
    done, ran, _ = scheduled(own_run, tmp_path, "-n", "0")
    passed(done)
    assert list(ran) == ["main"]
    files = [f for f, _ in ran["main"]]
    assert files == sorted(files), "the files ran out of order"
    assert [t for f, t in ran["main"] if f == MIXED[0]] == ["test_00_leaves_a_row", "test_01_own", "test_02_reads_it", "test_03_own",
                                                           "test_04_reads_it_again", "test_05_reads_it_last"]
