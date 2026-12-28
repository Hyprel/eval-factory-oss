# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Every test session gets its own data directory (vault key, recordings) and an empty Postgres database."""
import base64
import gc
import os
import re
import sys
import tempfile
import urllib.request
from urllib.parse import urlsplit

import psycopg
from sqlalchemy.engine import make_url

TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql+psycopg://voicebench:voicebench@127.0.0.1:5432/voicebench_test")
# Under pytest-xdist (-n) every worker process, "gw0", "gw1", ..., gets a database of its own: voicebench_gw0_test.
if _worker := os.environ.get("PYTEST_XDIST_WORKER"):
    _url = make_url(TEST_DB)
    TEST_DB = _url.set(database=f"{_url.database.removesuffix('_test')}_{_worker}_test").render_as_string(hide_password=False)


def _fresh_database(url: str) -> None:
    """Drop and recreate the test database. Only a name ending in _test is ever dropped."""
    target = make_url(url)
    if not target.database.endswith("_test"):
        raise SystemExit(f"TEST_DATABASE_URL must name a database ending in _test, not {target.database!r}")
    admin = target.set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{target.database}" WITH (FORCE)')
        conn.execute(f'CREATE DATABASE "{target.database}"')


_fresh_database(TEST_DB)


def _clickhouse(statement: str, url: str) -> str:
    """What the ClickHouse at `url` answers. The statement names its database."""
    at = urlsplit(url)
    auth = base64.b64encode(f"{at.username or 'default'}:{at.password or ''}".encode()).decode()
    request = urllib.request.Request(f"{at.scheme}://{at.hostname}:{at.port or 8123}/", data=statement.encode(),
                                     headers={"Authorization": f"Basic {auth}"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        return answer.read().decode()


def _fresh_clickhouse() -> str:
    """A ClickHouse database of its own per session and xdist worker, dropped first: conversation ids start again with
    Postgres, so a leftover row would be read as this session's. Only a name ending in _test is ever dropped."""
    url = urlsplit(os.environ.get("TEST_CLICKHOUSE_URL", "http://voicebench:voicebench@127.0.0.1:8123/voicebench_test"))
    name = url.path.strip("/")
    if _worker:
        name = f"{name.removesuffix('_test')}_{_worker}_test"
    if not name.endswith("_test"):
        raise SystemExit(f"TEST_CLICKHOUSE_URL must name a database ending in _test, not {name!r}")
    for statement in (f"DROP DATABASE IF EXISTS `{name}` SYNC", f"CREATE DATABASE `{name}`"):
        _clickhouse(statement, url.geturl())
    return url._replace(path=f"/{name}").geturl()


def drop_replaced_parts_soon(url: str) -> None:
    """Every insert is a part, and ClickHouse keeps a merged or truncated one for 8 minutes, some 40 kB of memory each. The
    tests make thousands a minute, which filled the 2 GiB every install has. With this the tables in `url`'s database keep one
    until the next clean-up, which ClickHouse does every 30 to 40 seconds."""
    name = urlsplit(url).path.strip("/")
    for table in _clickhouse(f"SELECT name FROM system.tables WHERE database = '{name}' AND engine LIKE '%MergeTree' "
                             "AND NOT match(engine_full, 'old_parts_lifetime = 1(,|$)') FORMAT TSVRaw", url).splitlines():
        _clickhouse(f"ALTER TABLE `{name}`.`{table}` MODIFY SETTING old_parts_lifetime = 1", url)


os.environ["CLICKHOUSE_URL"] = _fresh_clickhouse()
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="callbench-test-")
os.environ["DATABASE_URL"] = TEST_DB
# Tests never transcribe with a real provider: no ElevenLabs key from .env.
os.environ["ELEVENLABS_API_KEY"] = ""
os.environ["ELEVENLABS_AGENT_ID"] = ""
# Nor speak with one.
os.environ["CARTESIA_API_KEY"] = ""
os.environ["DEEPGRAM_API_KEY"] = ""
# Recordings stay in the session's data directory, never in a bucket named in .env (tests/test_recording_store.py
# swaps in a store of its own).
os.environ["RECORDINGS_BUCKET"] = ""
# Tests never send the platform's own traces to a real Langfuse from .env.
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""
os.environ.pop("CORS_ORIGINS", None)  # the default, whatever the caller's shell says (verify.sh may set one)
os.environ["LOOP_AUTO"] = "0"  # tests press each loop step themselves; the automatic chain has its own test
os.environ["INSIGHTS_EMBED_MODEL"] = "hash"  # Insights: word hashing instead of a downloaded embedding model
os.environ.pop("APP_URL", None)  # as CORS_ORIGINS above
os.environ["PIIMASK_TAG_KEY"] = "test-tag-key"  # production settings require one; masking itself is switched off below
os.environ["PIIMASK_CONFIG"] = ""

# Sessions come from the Better Auth server (auth/server.js), which the tests do not run. `sign_in` stands in for it:
# it hands the client a session cookie that the patched lookups below answer like get-session and organization/list.
import secrets  # noqa: E402

from app.services import loop_jobs  # noqa: E402
from app import deps  # noqa: E402
from app.config import settings  # noqa: E402
from app.routers import auth as auth_router  # noqa: E402

# Tests assert what was sent in; the PII tests (tests/test_pii_intake.py) switch masking back on.
settings.pii_masking = False

SESSIONS: dict[str, dict] = {}
ORGS: dict[str, dict[str, str]] = {}  # user email -> {organization id: name}


async def _fake_auth_get(path: str, cookie: str, ip: str = ""):
    """get-session and organization/list for a cookie made by `sign_in`."""
    token = cookie.partition("test_session=")[2].split(";")[0]
    session = SESSIONS.get(token)
    if session is None:
        return None
    if path == "organization/list":
        return [{"id": oid, "name": name} for oid, name in ORGS[session["user"]["email"]].items()]
    return session


deps._real_auth_get = deps.auth_get  # kept for tests of the real call
deps.auth_get = auth_router.auth_get = _fake_auth_get


def sign_in(client, org: str = "Default project", *, email: str = "", role: str = "admin", name: str = "Tester") -> dict:
    """Sign `client` (None: just return the headers) in as a member of organization `org` with `role`, as the auth
    server would. The organization's name is `org` too, so its project is called that. Every test that keeps the
    default shares one project, like the single-project accounts did before."""
    token = secrets.token_hex(8)
    email = email or f"{token}@example.test"
    ORGS.setdefault(email, {})[org] = org
    SESSIONS[token] = {
        "user": {"id": f"user-{email}", "email": email, "name": name},
        "session": {"activeOrganizationId": org},
        "role": role,
        "organization": {"id": org, "name": org},
    }
    headers = {"cookie": f"test_session={token}"}
    if client is not None:
        client.headers.update(headers)
    return headers


import pytest  # noqa: E402
import response_check  # noqa: E402
import slow_limit  # noqa: E402

_TOOK = pytest.StashKey[float]()

response_check.install()  # every JSON answer of a declared route is checked against its declaration (docs/backend/app/declared.md)


@pytest.fixture(autouse=True)
def _answers_are_what_routes_declare():
    """The check raises inside the request; this fails the test even when its client swallowed the error
    (TestClient(raise_server_exceptions=False))."""
    yield
    found = response_check.failures[:]
    response_check.failures.clear()  # here, not before the test: a module's fixture may have made a request already
    assert not found, "\n".join(found)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """No test may take over slow_limit.LIMIT_S unless slow_limit.ALLOWED names it."""
    report = yield
    before = item.stash.get(_TOOK, 0.0)
    took = item.stash[_TOOK] = before + report.duration  # set-up, the test and tear-down together
    name = re.sub(r"@[^@\]]*$", "", item.nodeid)  # xdist's "@group" at the end, not an "@" inside a parameter
    if report.passed and before <= slow_limit.LIMIT_S < took and name not in slow_limit.ALLOWED:
        report.outcome = "failed"
        report.longrepr = (f"{name} took {took:.0f} s, over the {slow_limit.LIMIT_S} s a test may take. "
                           "Make it quicker, or add it to ALLOWED in tests/slow_limit.py with the reason.")
    return report


def pytest_collection_modifyitems(items):
    """For `--dist loadgroup` (CI). A test with databases of its own (the function-scoped fixture `stores`, `lab` or
    `lanes_lab`) shares nothing with the rest of its file, so it goes to any worker by itself. Every other test stays with
    its file: one worker, in file order."""
    for item in items:
        fixtures = item._fixtureinfo.name2fixturedefs
        if not any(name in fixtures and fixtures[name][-1].scope == "function" for name in ("stores", "lab", "lanes_lab")):
            item.add_marker(pytest.mark.xdist_group(item.nodeid.split("::")[0]))


def pytest_collection_finish(session):
    if _worker:  # what collection made lives to the end: no garbage collection needs to walk it again
        gc.collect()
        gc.freeze()


def pytest_sessionfinish():
    if support := sys.modules.get("test_b2_1_support"):
        support.drop_template()


def pytest_terminal_summary(terminalreporter):
    n = sum(response_check.checked.values())
    terminalreporter.write_line(f"declared answers checked against their declaration: {n}, from {len(response_check.checked)} routes")
    if len(response_check.checked) > 80 and (main := sys.modules.get("app.main")):  # a whole run, not a few files
        terminalreporter.write_line(f"declared, but no test calls them: {', '.join(response_check.unchecked(main.app)) or 'none'}")


@pytest.fixture(autouse=True)
def _loop_jobs_inline(monkeypatch):
    """Find issues, Draft fix and Replay run as background jobs. Most loop tests check what a step does, so
    they run it inside the request as before; tests/test_loop_jobs.py turns this off to test the jobs themselves."""

    monkeypatch.setattr(loop_jobs, "RUN_INLINE", True)


def start_on_empty_tables() -> None:
    """Rows one test file leaves behind (agents and calls of the default project, ids, external ids) must not decide what
    another file sees: with pytest-xdist the files that share a database change with every run. Ids are not reset, so
    nothing a file kept in memory under an id can meet another file's row."""
    from app.db import Base, engine
    from sqlalchemy import inspect

    with engine.begin() as conn:
        have = set(inspect(conn).get_table_names())  # none yet before the first app start creates them
        if tables := ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables if t.name in have):
            conn.exec_driver_sql(f"TRUNCATE {tables} CASCADE")
    drop_replaced_parts_soon(os.environ["CLICKHOUSE_URL"])


@pytest.fixture(autouse=True, scope="module")
def _each_file_starts_on_empty_tables():
    start_on_empty_tables()


def needs_script(name: str):
    """Skip a test of a private ops script (scripts/<name>) that this checkout does not have: the open-source export
    keeps only the scripts a self-hoster runs (scripts/oss/allowlist.txt)."""
    from pathlib import Path

    present = (Path(__file__).resolve().parents[1] / "scripts" / name).is_file()
    return pytest.mark.skipif(not present, reason=f"scripts/{name} is not in this build")
