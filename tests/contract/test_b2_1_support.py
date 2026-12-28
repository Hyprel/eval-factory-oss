# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Shared helpers for the B2-1 contract tests (BUCKET2-CONTRACT.md §4.9). Holds no tests of its own.

Everything here is black box: HTTP, `python -m` commands, the signatures the contract prints, and ClickHouse's own
HTTP interface (the contract allows `clickhouse_connect` in analytics_store.py only). The ClickHouse server is the one
`CLICKHOUSE_URL` names; a test that needs it to be down points a child process at a TCP proxy or a closed port, so the
shared server is never stopped.
"""
import contextlib
import importlib
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit

import httpx
import psycopg
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
PREVIOUS_HEAD = "b7d2e91c4a60"
# What `python -m app.migrate` made of an empty database, once one test of this process has run it: (the Postgres database
# that keeps it, the ClickHouse database it was made in, the statements that make its ClickHouse tables, the files it
# wrote into the data directory: vault.key).
_migrated: tuple[str, str, list[str], dict[str, bytes]] | None = None


def find(name: str, *modules: str):
    """`name` from the first of `modules` that has it: for the types whose module the contract leaves open."""
    for module in modules:
        with contextlib.suppress(ModuleNotFoundError):
            if (found := getattr(importlib.import_module(module), name, None)) is not None:
                return found
    raise AssertionError(f"{name} is in none of {', '.join(modules)}")


def wait_until(check, seconds: float = 40.0, what: str = "the expected state"):
    end = time.monotonic() + seconds
    while True:
        if found := check():
            return found
        if time.monotonic() > end:
            raise AssertionError(f"gave up waiting for {what}")
        time.sleep(0.1)


def clickhouse_url() -> str:
    from app.config import settings

    value = getattr(settings, "clickhouse_url", "") or os.environ.get("CLICKHOUSE_URL", "")
    value = getattr(value, "get_secret_value", lambda: value)()
    if not value and (named := os.environ.get("CLICKHOUSE_URL_FILE")):
        value = Path(named).read_text().strip()
    assert value, "set CLICKHOUSE_URL to a throwaway ClickHouse: it is required (contract §4.7)"
    return str(value)


def with_database(url: str, database: str) -> str:
    return urlunsplit(urlsplit(url)._replace(path=f"/{database}"))


def with_address(url: str, host: str, port: int) -> str:
    parts = urlsplit(url)
    userinfo, at, _ = parts.netloc.rpartition("@")
    return urlunsplit(parts._replace(netloc=f"{userinfo}{at}{host}:{port}"))


def ch(query: str, url: str = "", **params) -> list[dict]:
    """Run one statement over ClickHouse's HTTP interface. A SELECT answers with its rows."""
    parts = urlsplit(url or clickhouse_url())
    scheme = "https" if parts.scheme in ("https", "clickhouses") else "http"
    target = f"{scheme}://{parts.hostname}:{parts.port or 8123}/"
    if query.lstrip().upper().startswith("SELECT"):
        query += " FORMAT JSONEachRow"
    headers = {"X-ClickHouse-User": unquote(parts.username or "default"), "X-ClickHouse-Key": unquote(parts.password or "")}
    database = parts.path.strip("/")
    query_params = {**({"database": database} if database else {}), "output_format_json_quote_64bit_integers": 0, **params}
    answer = httpx.post(target, params=query_params, headers=headers, content=query.encode(), timeout=60)
    if answer.status_code != 200:
        raise RuntimeError(answer.text)
    return [json.loads(line) for line in answer.text.splitlines() if line.strip()] if "JSONEachRow" in query else []


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Proxy:
    """A TCP proxy in front of ClickHouse. `stop` closes the listener and every open connection, `start` brings the same
    port back: to the process behind it, the server stopped and restarted."""

    def __init__(self, url: str):
        parts = urlsplit(url)
        self.upstream = (parts.hostname, parts.port or 8123)
        self.port = free_port()
        self.url = with_address(url, "127.0.0.1", self.port)
        self._listener = None
        self._open: list[socket.socket] = []

    def start(self):
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", self.port))
        listener.listen(64)
        self._listener = listener
        threading.Thread(target=self._accept, args=(listener,), daemon=True).start()

    def _accept(self, listener):
        while True:
            try:
                client, _ = listener.accept()
                if listener is not self._listener:
                    client.close()
                    return
                server = socket.create_connection(self.upstream)
            except OSError:
                return
            self._open += [client, server]
            for source, sink in ((client, server), (server, client)):
                threading.Thread(target=self._pipe, args=(source, sink), daemon=True).start()

    @staticmethod
    def _pipe(source, sink):
        with contextlib.suppress(OSError):
            while data := source.recv(65536):
                sink.sendall(data)
        for s in (source, sink):
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)

    def stop(self):
        listener, self._listener = self._listener, None
        for s in [listener, *self._open]:
            if s is None:
                continue
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)
            s.close()
        self._open = []


class Stores:
    """A Postgres database and a ClickHouse database of one test's own, and child processes that use them."""

    def __init__(self):
        tag = secrets.token_hex(5)
        self.pg_url = make_url(os.environ["DATABASE_URL"]).set(database=f"b21_{tag}_test")
        self.ch_database = f"b21_{tag}_test"
        self.ch_url = with_database(clickhouse_url(), self.ch_database)
        self._admin = self.pg_url.set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)
        self.data_dir = tempfile.mkdtemp(prefix="b21-contract-")
        with psycopg.connect(self._admin, autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{self.pg_url.database}"')
        ch(f"CREATE DATABASE {self.ch_database}", url=clickhouse_url())
        self.engine = create_engine(self.pg_url, pool_pre_ping=True)

    def close(self):
        self.engine.dispose()
        with psycopg.connect(self._admin, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{self.pg_url.database}" WITH (FORCE)')
        ch(f"DROP DATABASE IF EXISTS {self.ch_database} SYNC", url=clickhouse_url())

    def env(self, **over: str) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "CLICKHOUSE_URL", "DATABASE_URL"))}
        env.update(DATABASE_URL=self.pg_url.render_as_string(hide_password=False), CLICKHOUSE_URL=self.ch_url,
                   DATA_DIR=self.data_dir, PII_MASKING="false", LOOP_AUTO="0", PYTHONUNBUFFERED="1")
        env.update(over)
        return env

    def run(self, *args: str, timeout: float = 180, **over: str) -> tuple[int, str]:
        """`python -m <args>` from backend/: (exit status, stdout and stderr)."""
        ran = subprocess.run([sys.executable, "-m", *args], cwd=BACKEND, env=self.env(**over), capture_output=True, text=True, timeout=timeout)
        return ran.returncode, ran.stdout + ran.stderr

    def migrate(self):
        """`python -m app.migrate`. On databases with no table at all, the first run of this process is kept and copied
        from then on: the run replays every migration and costs seconds, and hundreds of tests start with it."""
        global _migrated
        empty = not (self.sql("SELECT 1 FROM pg_tables WHERE schemaname NOT IN ('pg_catalog', 'information_schema') LIMIT 1")
                     or ch(f"SELECT name FROM system.tables WHERE database = '{self.ch_database}'", url=clickhouse_url()))
        self.engine.dispose()  # a database is copied, or replaced, only with no connection to it
        if empty and _migrated:
            template, made_in, statements, files = _migrated
            with psycopg.connect(self._admin, autocommit=True) as conn:
                conn.execute(f'DROP DATABASE "{self.pg_url.database}" WITH (FORCE)')
                conn.execute(f'CREATE DATABASE "{self.pg_url.database}" TEMPLATE "{template}"')
            for statement in statements:
                ch(statement.replace(f"{made_in}.", f"{self.ch_database}."), url=clickhouse_url())
            for name, content in files.items():
                Path(self.data_dir, name).write_bytes(content)  # processes that start together would race to make the key
            return
        had = set(Path(self.data_dir).iterdir())
        code, out = self.run("app.migrate")
        assert code == 0, out[-3000:]
        if empty:
            template = f"b21_template_{secrets.token_hex(5)}_test"
            with psycopg.connect(self._admin, autocommit=True) as conn:
                conn.execute(f'CREATE DATABASE "{template}" TEMPLATE "{self.pg_url.database}"')
            tables = ch(f"SELECT create_table_query FROM system.tables WHERE database = '{self.ch_database}'", url=clickhouse_url())
            files = {path.name: path.read_bytes() for path in set(Path(self.data_dir).iterdir()) - had}
            _migrated = template, self.ch_database, [t["create_table_query"] for t in tables], files

    def upgrade_to(self, revision: str):
        from alembic import command
        from app import migrate as migrations

        with self.engine.begin() as conn:
            command.upgrade(migrations.alembic_config(conn), revision)

    def sql(self, statement: str, **values) -> list:
        with self.engine.begin() as conn:
            result = conn.execute(text(statement), values)
            return list(result.all()) if result.returns_rows else []

    def one(self, statement: str, **values):
        rows = self.sql(statement, **values)
        return rows[0][0] if rows else None

    def project(self, name: str = "Contract") -> int:
        return self.one("INSERT INTO projects (name, settings, created_at) VALUES (:n, '{}', now()) RETURNING id", n=f"{name} {secrets.token_hex(3)}")

    def api_key(self, project_id: int) -> str:
        from app.security import hash_token, new_token

        raw = new_token("cb_")
        self.sql("INSERT INTO api_keys (project_id, name, prefix, key_hash, scope, created_at) VALUES (:p, 'contract', :x, :h, 'admin', now())",
                 p=project_id, x=raw[:7], h=hash_token(raw))
        return raw

    @contextlib.contextmanager
    def server(self, **over: str):
        """The app under uvicorn, ready to answer: yields (httpx client, process)."""
        port = free_port()
        log = Path(self.data_dir) / f"server-{port}.log"
        with log.open("w") as out:
            process = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                                       cwd=BACKEND, env=self.env(**over), stdout=out, stderr=subprocess.STDOUT)
        try:
            def listening():
                assert process.poll() is None, f"the app exited at start: {log.read_text()[-3000:]}"
                with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=1):
                    return True

            wait_until(listening, 90, "the app to listen")
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
                yield client, process
        finally:
            process.terminate()
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(20)


def drop_template() -> None:
    """At the end of the session (tests/conftest.py)."""
    if _migrated:
        admin = make_url(os.environ["DATABASE_URL"]).set(drivername="postgresql", database="postgres")
        with psycopg.connect(admin.render_as_string(hide_password=False), autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{_migrated[0]}" WITH (FORCE)')


@pytest.fixture()
def stores():
    made = Stores()
    try:
        yield made
    finally:
        made.close()


@pytest.fixture(scope="module")
def client():
    """The app in this process, on conftest's databases."""
    from app.main import app
    from fastapi.testclient import TestClient

    with TestClient(app, raise_server_exceptions=False) as c:
        from app import analytics_store

        analytics_store.init_schema()
        yield c


class Tenant:
    """A project of its own, reached through the app with its admin API key."""

    def __init__(self, client):
        from app.db import session_scope
        from app.models import ApiKey, Project
        from app.security import hash_token, new_token

        raw = new_token("cb_")
        with session_scope() as db:
            project = Project(name=f"Contract {secrets.token_hex(4)}", settings={})
            db.add(project)
            db.flush()
            db.add(ApiKey(project_id=project.id, name="contract", prefix=raw[:7], key_hash=hash_token(raw), scope="admin"))
            self.project_id = project.id
        self.client = client
        self.headers = {"X-API-Key": raw}

    def add(self, turns, external_id: str = "", **form) -> httpx.Response:
        data = {"transcript": turns if isinstance(turns, str) else json.dumps(turns), "external_id": external_id or f"c-{secrets.token_hex(6)}"}
        data.update({k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in form.items()})
        return self.client.post("/api/v1/calls/add", data=data, headers=self.headers)

    def added(self, turns, external_id: str = "", **form) -> int:
        answer = self.add(turns, external_id, **form)
        assert answer.status_code == 200, answer.text
        return answer.json()["id"]

    def get(self, call_id: int) -> dict:
        answer = self.client.get(f"/api/v1/calls/{call_id}", headers=self.headers)
        assert answer.status_code == 200, answer.text
        return answer.json()

    def settled(self, call_id: int) -> dict:
        def done():
            call = self.get(call_id)
            return call if call["status"] in ("completed", "failed") else None

        call = wait_until(done, what=f"conversation {call_id} to be scored")
        assert call["status"] == "completed", call["error"]
        return call

    def score(self, call_id: int) -> dict:
        answer = self.client.post(f"/api/v1/calls/{call_id}/evaluate", json={}, headers=self.headers)
        assert answer.status_code == 202, answer.text  # §5.6; 200 before B2-2
        return self.settled(call_id)

    def agent(self, name: str) -> int:
        from app.db import session_scope
        from app.models import Agent

        with session_scope() as db:
            agent = Agent(project_id=self.project_id, name=name)
            db.add(agent)
            db.flush()
            return agent.id

    def metric(self, name: str, **fields) -> int:
        from app.db import session_scope
        from app.models import Metric

        with session_scope() as db:
            metric = Metric(project_id=self.project_id, name=name, slug=name.lower().replace(" ", "-"), **{"eval_type": "binary", **fields})
            db.add(metric)
            db.flush()
            return metric.id


class Judge:
    """Stands in for the judge model: keeps every prompt it was asked, and answers `value`."""

    def __init__(self):
        self.prompts: list[str] = []
        self.value = True

    async def __call__(self, cfg, messages, **kwargs):
        parts = [m["content"] if isinstance(m["content"], str) else "\n\n".join(p["text"] for p in m["content"]) for m in messages]
        self.prompts.append("\n\n".join(parts))
        return {"applicable": True, "value": self.value, "explanation": "Synthetic verdict.", "evidence": []}


@pytest.fixture()
def judge(monkeypatch):
    from app import stack
    from app.eval import judge as judge_module
    from app.providers import llm

    fake = Judge()
    async def chat_turn(cfg, messages, tools=None, **kwargs):  # the judge's one way to a model
        reply = await fake(cfg, messages)
        return {"text": json.dumps(reply), "tool_calls": [], "raw": None, "stop": "end"}

    monkeypatch.setattr(llm, "chat_json", fake)
    monkeypatch.setattr(judge_module, "chat_turn", chat_turn)
    monkeypatch.setattr(stack, "judge_llm", lambda db, project, override=None: llm.LLMConfig("mock", "mock"))
    return fake


def turn(idx: int, role: str, content: str, start_s: float | None = None, end_s: float | None = None):
    from app.evalcore.schema import Turn

    return Turn(idx=idx, role=role, content=content, start_ms=None if start_s is None else start_s * 1000,
                end_ms=None if end_s is None else end_s * 1000)


def conversation(steps, external_id: str = "", **fields):
    from app.evalcore.schema import Conversation

    return Conversation(**{"source_type": "api", "external_id": external_id or f"c-{secrets.token_hex(6)}", "steps": steps, **fields})


def span(span_id: str, trace_id: str = "", **fields):
    from app.evalcore.schema import Span

    return Span(**{"trace_id": trace_id or "a" * 32, "span_id": span_id, "name": "llm", "started_at": "2026-12-01T09:00:00Z", **fields})


def ingest(project_id: int, conv, via: str = "api") -> int:
    """`ingest_canonical` as an intake route calls it: it does not commit, the caller does."""
    from app.db import session_scope
    from app.services.ingest import ingest_canonical

    with session_scope() as db:
        result = ingest_canonical(db, project_id, conv, via=via, by=None, policy_version=None, evaluate=False)
        assert result.outcome != "rejected", result.rejection
        return result.call.id


def row(call_id: int):
    """The conversation's Postgres row, as a namespace of its columns."""
    from app.db import engine

    with engine.connect() as conn:
        return conn.execute(text("SELECT * FROM call_logs WHERE id = :id"), {"id": call_id}).one()


def ref(call_id: int):
    from app import analytics_store

    r = row(call_id)
    return analytics_store.ConversationRef(r.project_id, r.id, r.started_at, r.content_version)


def stored_steps(call_id: int) -> list:
    from app import analytics_store

    return analytics_store.read_steps([ref(call_id)]).get(call_id, [])


def read_back(call_id: int):
    """`read_conversation` and `transcript_of` for one conversation."""
    from app.db import session_scope
    from app.models import CallLog
    from app.services.conversations import read_conversation, transcript_of

    with session_scope() as db:
        call = db.get_one(CallLog, call_id)
        return read_conversation(db, call), transcript_of(db, call)


def otlp_json(session: str, trace: str, spans: int = 3, extra: dict[str, str] | None = None) -> bytes:
    """A synthetic OTLP/HTTP JSON export of one exchange, and the same bytes for the same arguments. `extra` attributes
    go on the resource and on every span."""
    start = 1_700_000_000_000_000_000

    def attr(key, value):
        return {"key": key, "value": {"stringValue": value}}

    made = []
    for i in range(spans):
        span_id = f"{i + 1:016x}"
        attrs = [attr("session.id", session), attr("openinference.span.kind", "AGENT" if i == 0 else "LLM")]
        if i == 0:
            attrs += [attr("input.value", "Where is synthetic order 17?"), attr("output.value", "It shipped yesterday.")]
        attrs += [attr(k, v) for k, v in (extra or {}).items()]
        made.append({"traceId": trace, "spanId": span_id, "parentSpanId": "" if i == 0 else f"{1:016x}", "name": f"step-{i}", "kind": 1,
                     "startTimeUnixNano": str(start + i * 1_000_000), "endTimeUnixNano": str(start + (i + 5) * 1_000_000),
                     "attributes": attrs, "status": {"code": 1}})
    resource = [attr("service.name", "contract-agent"), *(attr(k, v) for k, v in (extra or {}).items())]
    body = {"resourceSpans": [{"resource": {"attributes": resource}, "scopeSpans": [{"scope": {"name": "contract"}, "spans": made}]}]}
    return json.dumps(body).encode()
