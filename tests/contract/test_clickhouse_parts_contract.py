# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""How long the tests' ClickHouse keeps a replaced data part: from the second test file a process runs, every MergeTree
table in that process's own test database has old_parts_lifetime = 1, other databases are left alone and rows stay.
Watched in pytest runs of their own over four small files. Needs the test Postgres (its user may create databases) and ClickHouse."""
import json
import re

import pytest

from test_b2_1_support import ch, clickhouse_url, with_database
from test_ci_pytest_runs_contract import FORMS, ProbeRun

FILES = ("test_one", "test_two", "test_three")  # and ProbeRun's own test_probe.py, last
SET = re.compile(r"\bold_parts_lifetime = 1(?!\d)")

# What every file does: note the tables it starts with, make some of its own, note them again. The process's first file
# makes the application's tables and one of each awkward kind; every later file adds one more table.
LOOK = '''
import json
import os

from test_b2_1_support import ch

RAN = []


def tables():
    url = os.environ["CLICKHOUSE_URL"]
    found = ch("SELECT name, engine, engine_full FROM system.tables WHERE database = currentDatabase()", url=url)
    for table in found:
        if table["engine"] != "View":
            table["rows"] = ch(f"SELECT count() AS n FROM `{table['name']}`", url=url)[0]["n"]
    return found


def make(name, engine):
    url = os.environ["CLICKHOUSE_URL"]
    ch(f"CREATE TABLE `{name}` (x UInt64) ENGINE = {engine}", url=url)
    ch(f"INSERT INTO `{name}` VALUES (1)", url=url)


def look(file):
    url = os.environ["CLICKHOUSE_URL"]
    before = tables()
    if not RAN:
        from app.analytics_store import init_schema

        init_schema()
        ch("INSERT INTO conversations (project_id) VALUES (1)", url=url)
        make("plain", "MergeTree ORDER BY x")
        make("summing", "SummingMergeTree ORDER BY x")
        make("with space", "MergeTree ORDER BY x")
        make("kept_longer", "MergeTree ORDER BY x SETTINGS old_parts_lifetime = 100")
        make("in_memory", "Memory")
        ch("CREATE VIEW seen_through AS SELECT x FROM plain", url=url)
    make(f"made_by_{file}", "MergeTree ORDER BY x")
    RAN.append(file)
    with open(f"{os.environ['SEEN']}-{os.getpid()}", "a") as out:
        out.write(json.dumps({"file": file, "before": before, "after": tables()}) + "\\n")
'''


def probe(file: str) -> str:
    return f"from parts_look import look\n\n\ndef test_probe():\n    look({file!r})\n"


def others(database: str) -> list[dict]:
    return ch("SELECT name, engine_full, total_rows FROM system.tables WHERE database = {db:String} ORDER BY name",
              url=clickhouse_url(), param_db=database)


@pytest.fixture(scope="module", params=FORMS)
def ran(request, tmp_path_factory):
    """One run of the four files, plain and under xdist, beside a database that is not the run's."""
    tmp = tmp_path_factory.mktemp(request.param)
    run = ProbeRun(tmp, probe("test_probe"))
    try:
        (run.root / "tests" / "parts_look.py").write_text(LOOK)
        for file in FILES:
            (run.root / "tests" / f"{file}.py").write_text(probe(file))
        other = f"{run.tag}_other_test"
        url = with_database(clickhouse_url(), other)
        ch(f"CREATE DATABASE `{other}`", url=clickhouse_url())
        ch("CREATE TABLE plain (x UInt64) ENGINE = MergeTree ORDER BY x", url=url)
        ch("CREATE TABLE kept_longer (x UInt64) ENGINE = ReplacingMergeTree ORDER BY x SETTINGS old_parts_lifetime = 100", url=url)
        ch("INSERT INTO plain VALUES (1)", url=url)
        ch("INSERT INTO kept_longer VALUES (1)", url=url)
        before = others(other)
        code = run.start(*FORMS[request.param], *(f"tests/{file}.py" for file in FILES)).wait(40)
        processes = [[json.loads(line) for line in path.read_text().splitlines()] for path in tmp.glob("seen-*")]
        yield {"code": code, "said": run.said()[-4000:], "processes": processes, "before": before, "after": others(other)}
    finally:
        run.drop()


def later_files(ran: dict) -> list[tuple[int, dict]]:
    """(place in its process, record) of every file that was not its process's first."""
    later = [(place, record) for process in ran["processes"] for place, record in enumerate(process) if place]
    assert later, f"no process ran a second file:\n{ran['said']}"
    return later


def test_from_the_second_file_on_every_merge_tree_table_keeps_replaced_parts_one_second(ran):
    wrong = []
    for place, record in later_files(ran):
        merge_trees = [t for t in record["before"] if t["engine"].endswith("MergeTree")]
        assert {"conversations", "conversation_steps", "eval_scores", "plain", "with space"} <= {t["name"] for t in merge_trees}
        if missing := sorted(t["name"] for t in merge_trees if not SET.search(t["engine_full"])):
            wrong.append(f"{record['file']} (file {place + 1} of its process) started with {missing}")
    assert not wrong, "without old_parts_lifetime = 1:\n" + "\n".join(wrong)


def test_a_table_of_another_database_is_left_alone(ran):
    assert ran["code"] == 0, ran["said"]
    assert [t["name"] for t in ran["before"]] == ["kept_longer", "plain"]
    assert ran["after"] == ran["before"]


def test_every_file_starts_without_an_error(ran):
    """Also the files that start where the setting is already there, and beside a Memory table and a view."""
    assert ran["code"] == 0 and "4 passed" in ran["said"], ran["said"]
    assert sorted(r["file"] for p in ran["processes"] for r in p) == sorted((*FILES, "test_probe"))


def test_rows_survive_the_start_of_another_file(ran):
    later_files(ran)
    for process in ran["processes"]:
        for earlier, later in zip(process, process[1:]):
            left = {t["name"]: t.get("rows") for t in earlier["after"]}
            found = {t["name"]: t.get("rows") for t in later["before"]}
            assert found == left, f"between {earlier['file']} and {later['file']}"
            assert left["conversations"] == left["plain"] == 1
