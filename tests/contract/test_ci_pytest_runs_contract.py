# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What a pytest run of this repository does: a test over 120 s (tests/slow_limit.py) fails it unless listed there, and its
xdist workers freeze what collection left.
Each is watched in a run of its own, over a copy of the tests' helpers, with databases of its own. Needs the test Postgres (its user may create databases) and ClickHouse."""
import ast
import os
import re
import runpy
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

import psycopg
import pytest
from sqlalchemy.engine import make_url

from test_b2_1_support import ch, clickhouse_url, with_database

ROOT = Path(__file__).resolve().parents[2]


class ProbeRun:
    """A copy of the repository's test set-up (pyproject.toml, conftest.py and the helpers beside it, not its tests) with
    the given test file in it, and the databases a run of it makes under names no other run uses."""

    def __init__(self, tmp: Path, probe: str, slow_limit: str = ""):
        self.tag = f"ciq{secrets.token_hex(4)}"
        self.tmp, self.root = tmp, tmp / "repo"
        for folder in ("tests", "tests/contract"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
            for file in (ROOT / folder).glob("*.py"):
                if not file.name.startswith("test_") or file.name.endswith("_support.py"):
                    shutil.copy(file, self.root / folder / file.name)
        shutil.copy(ROOT / "pyproject.toml", self.root)
        for folder in ("backend", "scripts", "packages"):
            (self.root / folder).symlink_to(ROOT / folder)
        (self.root / "tests" / "test_probe.py").write_text(probe)
        if slow_limit:  # in place of the repository's: a short limit, and a list that names tests of the probe
            (self.root / "tests" / "slow_limit.py").write_text(slow_limit)
        database = make_url(os.environ["DATABASE_URL"]).set(database=f"{self.tag}_test")
        paths = [str(self.root / "tests"), str(self.root / "tests" / "contract"), str(ROOT / "backend")]
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")} | {
            "TEST_DATABASE_URL": database.render_as_string(hide_password=False), "TEST_CLICKHOUSE_URL": with_database(clickhouse_url(), f"{self.tag}_test"),
            "PYTHONPATH": os.pathsep.join(paths), "SEEN": str(tmp / "seen")}

    def start(self, *args: str) -> subprocess.Popen[str]:
        out = (self.tmp / "out.log").open("w")
        return subprocess.Popen([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args, "tests/test_probe.py"],
                                cwd=self.root, env=self.env, stdout=out, stderr=subprocess.STDOUT, text=True)

    def said(self) -> str:
        return (self.tmp / "out.log").read_text()

    def drop(self):
        admin = make_url(os.environ["DATABASE_URL"]).set(drivername="postgresql", database="postgres")
        with psycopg.connect(admin.render_as_string(hide_password=False), autocommit=True) as conn:
            for (name,) in conn.execute("SELECT datname FROM pg_database WHERE datname LIKE %s", (f"{self.tag}%",)).fetchall():
                conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        for row in ch("SELECT name FROM system.databases", url=clickhouse_url()):
            if row["name"].startswith(self.tag):
                ch(f"DROP DATABASE IF EXISTS `{row['name']}` SYNC", url=clickhouse_url())


# A test over the limit, and tests/slow_limit.py, the list of those that may take longer. Each in a run of its own with a
# limit of 5 s, so that no test here waits out the real one.

FORMS = {"parallel": ("-n", "2", "--dist", "loadgroup"), "alone": ("-n", "0")}  # as CI's two runs of the tests
LISTED = '''
import time

import pytest


def test_probe_quick():
    pass


def test_probe_nearly():
    time.sleep(2.5)


def test_probe_over():
    time.sleep(6)


def test_probe_broken():
    time.sleep(6)
    raise AssertionError("broken for another reason")


@pytest.fixture()
def slow_ends():
    time.sleep(2.2)
    yield
    time.sleep(2.2)


def test_probe_phases(slow_ends):
    time.sleep(2.2)
'''


# What pytest-xdist before 3.9 did under loadgroup: the worker's own node ids end in "@group". The locked version leaves
# them alone, so this stands in for it.
SUFFIXED = '''
import pytest
from _pytest.nodeid import NodeId


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items):
    for item in items:
        item._id = NodeId.parse(f"{item.nodeid}@some-group")  # where the locked pytest keeps it
'''


def limited(tmp_path: Path, form: str, test: str, *allowed: str, suffixed: bool = False) -> tuple[int, str]:
    """(exit status, output) of the quick probe and `test`, with `allowed` on the list, ids as the contract writes them."""
    listed = {f"tests/test_probe.py::{name}": "it has to wait" for name in allowed}
    run = ProbeRun(tmp_path, LISTED, f"LIMIT_S = 5\nALLOWED = {listed!r}\n")
    plugin = ()
    if suffixed:
        (run.root / "tests" / "suffixed_ids.py").write_text(SUFFIXED)
        plugin = ("-p", "suffixed_ids", "-vv")  # -vv over the probe's -q, so that the ids the run saw are in what it said
    try:
        code = run.start(*FORMS[form], *plugin, "-k", f"quick or {test}").wait(120)
        return code, run.said()
    finally:
        run.drop()


@pytest.mark.parametrize("form", FORMS)
def test_a_listed_test_over_the_limit_passes(tmp_path, form):
    code, said = limited(tmp_path, form, "over", "test_probe_over")
    assert code == 0 and "2 passed" in said, said[-4000:]


def test_a_listed_test_passes_when_its_id_carries_a_group(tmp_path):
    """The list names tests without "@group"."""
    code, said = limited(tmp_path, "parallel", "over", "test_probe_over", suffixed=True)
    assert "test_probe_over@some-group" in said, f"the stand-in gave no id a group:\n{said[-3000:]}"
    assert code == 0 and "2 passed" in said, said[-4000:]


@pytest.mark.parametrize("form", FORMS)
def test_the_same_test_unlisted_fails_and_is_named(tmp_path, form):
    code, said = limited(tmp_path, form, "over or nearly")
    assert re.search(r"\b[123] passed", said), said[-4000:]
    assert code != 0, f"an unlisted test over the limit passes:\n{said[-3000:]}"
    assert "test_probe_over" in said, said[-4000:]
    assert "test_probe_quick" not in said and "test_probe_nearly" not in said, f"a test under the limit is named:\n{said[-3000:]}"
    words = re.sub(r"\S*/\S+| in [\d.]+s\b", "", said)  # without the paths and pytest's own timing, which hold numbers too
    assert re.search(r"(?<![0-9a-f.])5(?![0-9a-f]|\.[1-9])", words), f"the run does not say what the limit is:\n{said[-3000:]}"


@pytest.mark.parametrize("form", FORMS)
def test_a_listed_test_that_fails_for_another_reason_still_fails(tmp_path, form):
    code, said = limited(tmp_path, form, "broken", "test_probe_broken")
    assert code != 0 and "broken for another reason" in said, said[-4000:]
    assert re.search(r"(?m)^FAILED tests/test_probe\.py::test_probe_broken", said), said[-4000:]


@pytest.mark.parametrize("form", FORMS)
def test_set_up_test_and_tear_down_count_together(tmp_path, form):
    """Each takes 2.2 s, any two of them 4.4: only the three together are over 5."""
    code, said = limited(tmp_path, form, "phases")
    assert code != 0 and "test_probe_phases" in said, said[-4000:]


def test_the_list_names_tests_that_exist_and_says_why():
    path = ROOT / "tests" / "slow_limit.py"
    assert path.is_file(), "tests/slow_limit.py does not exist"
    public = runpy.run_path(str(path))
    assert public["LIMIT_S"] == 120 and isinstance(public["ALLOWED"], dict)
    for node, reason in public["ALLOWED"].items():
        assert isinstance(reason, str) and reason.strip(), f"{node}: no reason"
        file, *names = node.split("[")[0].split("::")
        assert names and "@" not in node.split("[")[0] and (ROOT / file).is_file(), f"{node} is not path::name"
        body = ast.parse((ROOT / file).read_text()).body
        for name in names:
            found = [n for n in body if isinstance(n, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and n.name == name]
            assert found, f"{node}: there is no such test"
            body = found[0].body


# gc.freeze() after collection, in the workers

FROZEN = '''
import gc
import os
from pathlib import Path


def test_probe_frozen():
    Path(os.environ["SEEN"]).write_text(str(gc.get_freeze_count()))
'''


def test_the_workers_freeze_what_collection_left(tmp_path):
    run = ProbeRun(tmp_path, FROZEN)
    try:
        assert run.start("-n", "2", "--dist", "loadgroup").wait(120) == 0, run.said()[-4000:]
        assert int((tmp_path / "seen").read_text()) > 10_000, "the worker's objects are not frozen"
    finally:
        run.drop()
