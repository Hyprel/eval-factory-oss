# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Shared helpers for the B2-5 contract tests (bucket2-contract.md §8.8). Holds no tests of its own.

Everything is black box: HTTP, commands, the function signatures the contract prints, and both databases asked directly.
A test of something that is not built yet carries `pending(step, ...)`, or `waits(step)` on a parameter."""
import contextlib
import functools
import gzip
import json
import re
import secrets
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote_plus
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import text
from test_b2_1_support import Judge, Proxy, Tenant, ch, conversation, ingest, ref, turn, wait_until

try:
    from background import worker  # noqa: F401 - B2-2's: runs the jobs of the queue in a thread of this process
except ModuleNotFoundError:

    @pytest.fixture(autouse=True)
    def worker():
        """Before B2-2 this process does its own background work."""
        yield

TABLES = ("conversations", "conversation_steps", "eval_scores")
KOLKATA = "Asia/Kolkata"


class NotBuilt(AssertionError):
    """The test failed because the step it waits for is not there."""


def waits(step: str):
    """The mark of a test, or of one parameter, that `step` of docs/pr5-plan.md makes pass."""
    return pytest.mark.xfail(strict=True, raises=NotBuilt, reason=f"waits for step {step}")


def pending(step: str, *missing: str):
    """`waits(step)`, and the failure has to say one of `missing` (regular expressions). Any other failure is a mistake
    in the test, or a regression, and stays red. Remove the decorator with the step."""

    def mark(test):
        @functools.wraps(test)
        def run(*args, **kwargs):
            try:
                test(*args, **kwargs)
            except Exception as exc:
                said = f"{type(exc).__name__}: {exc}"
                if any(re.search(m, said) for m in missing):
                    raise NotBuilt(said) from exc
                exc.add_note(f"This is not what step {step} would explain ({' | '.join(missing)}).")
                raise

        return waits(step)(run)

    return mark


def pg(statement: str, **values) -> list:
    from app.db import engine

    with engine.begin() as conn:
        result = conn.execute(text(statement), values)
        return list(result.all()) if result.returns_rows else []


def one(statement: str, **values):
    rows = pg(statement, **values)
    return rows[0][0] if rows else None


def today(tz: str = KOLKATA) -> date:
    return datetime.now(ZoneInfo(tz)).date()


def local(days_ago: int, at: str = "12:00", tz: str = KOLKATA) -> datetime:
    """A moment on a day of the project's calendar."""
    hour, minute = map(int, at.split(":"))
    day = today(tz) - timedelta(days=days_ago)
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=ZoneInfo(tz)).astimezone(timezone.utc)


def said(*pairs: tuple[str, str]) -> list:
    return [turn(i + 1, role, content, i * 2, i * 2 + 1) for i, (role, content) in enumerate(pairs)]


SPOKEN = (("user", "Where is synthetic order 17?"), ("assistant", "It shipped yesterday."))
VALUES = {"pass": True, "fail": False}
STATUS = {"pass": "ok", "fail": "ok", "error": "error", "not_applicable": "not_applicable"}


class Shop(Tenant):
    """A project of its own, with conversations and results put into both stores, and people who are signed in to it."""

    def __init__(self, client, tz: str = KOLKATA):
        super().__init__(client)
        self.org = f"org-{secrets.token_hex(4)}"
        pg("UPDATE projects SET timezone = :t, org_id = :o, name = :o WHERE id = :p", t=tz, o=self.org, p=self.project_id)

    def person(self, email: str, name: str = "", role: str = "admin") -> dict:
        from conftest import sign_in

        return sign_in(None, org=self.org, email=email, name=name or email.partition("@")[0].title(), role=role)

    def decide(self, *metric_ids: int) -> None:
        """Only a Deciding metric's result counts in a conversation's outcome (bucket3-contract.md §6)."""
        for metric_id in metric_ids:
            pg("UPDATE metrics SET role = 'deciding' WHERE id = :m AND project_id = :p", m=metric_id, p=self.project_id)

    def ask(self, method: str, path: str, *, status: int = 200, headers: dict | None = None, **kwargs):
        """One request to /api/v1<path>; its answer, which must have `status`."""
        answer = self.client.request(method, f"/api/v1{path}", headers=headers or self.headers, **kwargs)
        assert answer.status_code == status, f"{method} {path} answered {answer.status_code}, not {status}: {answer.text[:500]}"
        return answer.json()

    def monitor(self, **params) -> dict:
        return self.ask("GET", "/monitor", params={"days": 30, **params})

    def of_metric(self, metric_id: int, **params) -> dict:
        found = [m for m in self.monitor(**params)["metrics"] if m["metric_id"] == metric_id]
        assert len(found) == 1, f"metric {metric_id} is {len(found)} times in /monitor"
        return found[0]

    def conv(self, at: datetime | None = None, *spoken: tuple[str, str], external_id: str = "", **fields) -> int:
        """A conversation through the write protocol, stored and not scored."""
        fields = {"environment": "production", "started_at": at or local(1), **fields}
        return ingest(self.project_id, conversation(said(*(spoken or SPOKEN)), external_id, **fields))

    def made(self, name: str, **fields) -> int:
        """A metric through the route, so that its first version is on record."""
        body = {"name": name, "type": "llm_judge", "eval_type": "binary", "prompt": f"{name}?\n{{{{transcript}}}}", "category": "Contract", **fields}
        return self.ask("POST", "/metrics", json=body)["id"]

    def plant(self, call_id: int, metric_id: int, state: str, value=..., *, version: int | None = None, mirror: bool = True, settle: bool = True,
              **fields) -> None:
        """A result as scoring leaves it: a row of eval_scores and, while the old table is filled, one of `scores`.
        `scores` has no word for not_derivable, so that one is in ClickHouse only."""
        from app import analytics_store
        from app.eval.verdict import effective_condition

        m = pg("SELECT name, slug, type, eval_type, pass_condition, version, scoring_version FROM metrics WHERE id = :m", m=metric_id)[0]
        c = pg("SELECT * FROM call_logs WHERE id = :c", c=call_id)[0]
        value = VALUES.get(state) if value is ... else value
        version = version or m.scoring_version or m.version
        has_rule = effective_condition(m.eval_type, m.pass_condition) is not None
        where = ref(call_id)
        record = {"project_id": self.project_id, "conversation_id": call_id, "conversation_started_at": where.started_at, "metric_id": metric_id,
                  "scoring_version": version, "run_id": 1, "content_version": where.content_version, "state": state, "has_rule": has_rule, "run_kind": "live", "run_scope_id": 0, "role": "observational",
                  "value": value, "value_num": float(value) if isinstance(value, (int, float)) else None, "explanation": "synthetic",
                  "metric_slug": m.slug, "metric_name": m.name, "metric_type": m.type, "eval_type": m.eval_type, "engine_version": "contract",
                  "agent_id": c.agent_id or 0, "environment": c.environment, "channel": c.channel, "source": c.source,
                  "created_at": datetime.now(timezone.utc), **fields}
        analytics_store.write_scores([analytics_store.ScoreRecord(**record)])
        if not mirror or state not in STATUS:
            return
        passed = (state == "pass") if has_rule and state in VALUES else None
        pg("DELETE FROM scores WHERE call_log_id = :c AND metric_id = :m", c=call_id, m=metric_id)
        pg("INSERT INTO scores (project_id, call_log_id, metric_id, metric_name, metric_slug, metric_version, metric_type, eval_type, status, value, "
           "passed, explanation, evidence, details, latency_ms, created_at) VALUES (:p, :c, :m, :n, :s, :v, :t, :e, :st, CAST(:val AS json), :ok, "
           ":why, '[]', '{}', 0, now())", p=self.project_id, c=call_id, m=metric_id, n=m.name, s=m.slug, v=version, t=m.type, e=m.eval_type,
           st=STATUS[state], val=None if value is None else json.dumps(value), ok=passed, why=record["explanation"])
        if settle:
            self.outcome(call_id)

    def outcome(self, call_id: int) -> None:
        from app.db import session_scope
        from app.models import CallLog
        from app.services.scores import refresh_outcome

        with session_scope() as db:
            refresh_outcome(db, db.get_one(CallLog, call_id))

    def score_now(self, call_id: int, *metric_ids: int) -> dict:
        """Score through the route: 200 when it is done (B2-1), or 202 and a job (B2-2)."""
        answer = self.client.post(f"/api/v1/calls/{call_id}/evaluate", json={"metric_ids": list(metric_ids)} if metric_ids else {}, headers=self.headers)
        assert answer.status_code in (200, 202), answer.text
        settle()
        return self.settled(call_id)

    def result(self, call_id: int, metric_id: int) -> dict:
        """The metric's one result on the conversation page."""
        found = [s for s in self.get(call_id)["scores"] if s["metric_id"] == metric_id]
        assert len(found) == 1, f"the page of conversation {call_id} shows {len(found)} results of metric {metric_id}"
        return found[0]

    def in_clickhouse(self, metric_id: int) -> dict[int, dict[int, str]]:
        """conversation -> scoring version -> state"""
        out: dict[int, dict[int, str]] = {}
        for r in ch(f"SELECT conversation_id, scoring_version, state FROM eval_scores FINAL WHERE project_id = {self.project_id} AND metric_id = {metric_id}"):
            out.setdefault(int(r["conversation_id"]), {})[int(r["scoring_version"])] = r["state"]
        return out


@pytest.fixture()
def shop(client):
    return Shop(client)


class Scripted(Judge):
    """A judge that answers by metric name and by what was said. `answers`: (metric name, words of the conversation) ->
    a value, `None` for "does not apply", or an exception. Without an entry the answer is `value`.

    Every answer cites one stretch of what was said. It has to be really there, or the judge shows no proof and will not
    fail a conversation on it (bucket3-contract.md §9.4): "synthetic order" where it was said, else "synthetic case", which
    every conversation of the golden project holds."""

    def __init__(self):
        super().__init__()
        self.answers: dict[tuple[str, str], object] = {}

    async def __call__(self, cfg, messages, **kwargs):
        prompt = "\n\n".join(m["content"] if isinstance(m["content"], str) else "\n\n".join(p["text"] for p in m["content"]) for m in messages)
        self.prompts.append(prompt)
        value = next((v for (metric, words), v in self.answers.items() if kwargs.get("metric") == metric and words in prompt), self.value)
        if isinstance(value, Exception):
            raise value
        words = "synthetic order" if "synthetic order" in prompt else "synthetic case"
        return {"applicable": value is not None, "value": value, "explanation": "Never came up." if value is None else "Synthetic verdict.",
                "evidence": [{"timestamp": "00:00", "quote": words}],
                "quotes": [{"role": "supporting", "source": "step", "step_idx": 0, "quote": words}]}

    async def turn(self, cfg, messages, tools=None, **kwargs):
        """The same answer as the judge asks for it (`chat_turn`)."""
        return {"text": json.dumps(await self(cfg, messages, **kwargs)), "tool_calls": [], "raw": None, "stop": "end"}


@pytest.fixture()
def scripted(monkeypatch):
    from app import stack
    from app.eval import judge as judge_module
    from app.providers import llm

    fake, missed, real = Scripted(), [], llm.refuse_mock

    def reached_the_mock(provider):  # only a call that no stand-in took gets this far
        if provider == "mock":
            missed.append(provider)
        return real(provider)

    monkeypatch.setattr(llm, "refuse_mock", reached_the_mock)
    monkeypatch.setattr(llm, "chat_json", fake)
    monkeypatch.setattr(judge_module, "chat_turn", fake.turn)
    monkeypatch.setattr(stack, "judge_llm", lambda db, project, override=None: llm.LLMConfig("mock", "mock"))
    yield fake
    assert not missed, f"{len(missed)} model calls went past the stand-in judge to the built-in mock"


def settle(seconds: float = 60, query=pg) -> None:
    """Every job done: first those that are due, then those scheduled for later (erase_deleted waits ten minutes), and so
    on until none is left. Before B2-2 no job waits."""
    end = time.monotonic() + seconds
    while True:
        left = query("SELECT task_name, status::text, coalesce(scheduled_at > now(), false) AS later FROM procrastinate_jobs WHERE status IN ('todo', 'doing')")
        if not left:
            return
        if all(j.status == "todo" and j.later for j in left):
            query("UPDATE procrastinate_jobs SET scheduled_at = now() WHERE status = 'todo' AND scheduled_at > now()")
        assert time.monotonic() < end, f"jobs that do not end: {[tuple(j) for j in left]}"
        time.sleep(0.05)


class Gate(Proxy):
    """A proxy that holds every request whose text matches `pattern` until `open` is called. `hit` says that one waits."""

    def __init__(self, url: str, pattern: str):
        super().__init__(url)
        self.pattern = re.compile(pattern, re.IGNORECASE)
        self.hit, self.opened = threading.Event(), threading.Event()

    def open(self) -> None:
        self.opened.set()

    def _accept(self, listener):
        import socket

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
            threading.Thread(target=self._requests, args=(client, server), daemon=True).start()
            threading.Thread(target=self._pipe, args=(server, client), daemon=True).start()

    def _requests(self, client, server):
        with contextlib.suppress(OSError):
            while data := client.recv(65536):
                if not self.opened.is_set() and self.pattern.search(unquote_plus(data.decode("latin-1"))):
                    self.hit.set()
                    self.opened.wait(60)
                server.sendall(data)
        import socket

        for s in (client, server):
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)

    def stop(self):
        self.opened.set()
        super().stop()


@contextlib.contextmanager
def through(proxy: Proxy):
    """This process reaches ClickHouse through `proxy`."""
    from app import analytics_store
    from app.config import settings

    before = settings.clickhouse_url
    proxy.start()
    settings.clickhouse_url = proxy.url
    analytics_store.reset()
    try:
        yield proxy
    finally:
        settings.clickhouse_url = before
        analytics_store.reset()
        proxy.stop()


@contextlib.contextmanager
def clickhouse_down():
    """ClickHouse does not answer; inside, `start` on what this gives brings it back."""
    from app.config import settings

    with through(Proxy(settings.clickhouse_url)) as proxy:
        proxy.stop()
        yield proxy


@contextlib.contextmanager
def given_out(number: int):
    """Inside, Postgres has given out conversation numbers up to `number`, as it has when rows with them were really written."""
    before = one("SELECT last_value FROM call_logs_id_seq")
    pg("SELECT setval('call_logs_id_seq', :n)", n=number)
    try:
        yield
    finally:
        pg("SELECT setval('call_logs_id_seq', :n)", n=before)


def in_postgres(phrase: str, query=pg) -> list[str]:
    """Where a phrase is, over every column of every table, both read from the database."""
    found = []
    columns = query("SELECT c.table_name, c.column_name, c.data_type FROM information_schema.columns c JOIN information_schema.tables t "
                    "USING (table_schema, table_name) WHERE c.table_schema = current_schema() AND t.table_type = 'BASE TABLE' ORDER BY 1, 2")
    tables: dict[str, list[tuple[str, str]]] = {}
    for table, column, kind in columns:
        tables.setdefault(table, []).append((column, f"encode(\"{column}\", 'escape')" if kind == "bytea" else f'"{column}"::text'))
    for table, held in tables.items():
        counts = ", ".join(f"count(*) FILTER (WHERE {shown} ILIKE :like)" for _, shown in held)
        for (column, _), n in zip(held, query(f'SELECT {counts} FROM "{table}"', like=f"%{phrase}%")[0]):
            if n:
                found.append(f"postgres {table}.{column}: {n}")
    return found


def in_clickhouse(phrase: str, *, hidden: bool = False, url: str = "") -> list[str]:
    """The same for ClickHouse. `hidden`: also rows a DELETE hid and that are still on disk."""
    found, more = [], {"apply_deleted_mask": 0} if hidden else {}
    columns = ch("SELECT table, name FROM system.columns WHERE database = currentDatabase() ORDER BY table, position", url=url)
    assert {c["table"] for c in columns} >= set(TABLES), "the three ClickHouse tables are not there"
    for table in sorted({c["table"] for c in columns}):
        held = [c["name"] for c in columns if c["table"] == table]
        counts = ", ".join(f"countIf(position(toString(`{name}`), '{phrase}') > 0) AS `{name}`" for name in held)
        [row] = ch(f"SELECT {counts} FROM `{table}`", url=url, **more)
        found += [f"clickhouse {table}.{name}{' (hidden or not)' if hidden else ''}: {n}" for name, n in row.items() if int(n)]
    return found


def in_files(phrase: str, folder: Path | None = None) -> list[str]:
    from app.config import settings

    root = Path(folder or settings.data_dir)
    assert root.is_dir(), root
    found = []
    for path in root.rglob("*"):
        where = path.relative_to(root)
        if phrase in str(where):
            found.append(f"file name {where}")
        if path.is_file():
            data = path.read_bytes()
            if data[:2] == b"\x1f\x8b":
                with contextlib.suppress(OSError, EOFError):
                    data = gzip.decompress(data)
            if phrase.encode() in data:
                found.append(f"file {where}")
    return found


def leftovers(phrase: str, *, hidden: bool = False) -> list[str]:
    """Every place that still holds the phrase."""
    assert re.fullmatch(r"[a-z0-9-]+", phrase), "a phrase that JSON or LIKE would write differently is not found"
    return [*in_postgres(phrase), *in_clickhouse(phrase, hidden=hidden), *in_files(phrase)]


def phrase_of(place: str) -> str:
    return f"zebra-{re.sub('[^a-z0-9]+', '-', place.lower())}-{secrets.token_hex(4)}"


def retained(name: str) -> int:
    """Run one of services/retention.py's functions as its nightly task does."""
    from app.db import session_scope
    from app.services import retention

    with session_scope() as db:
        return getattr(retention, name)(db)


__all__ = ["wait_until", "worker"]
