# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Shared helpers for the Test suites V1 contract tests. Holds no tests.

Two real HTTP servers on 127.0.0.1: the dental clinic's chat bot (`Bot`) and an OpenAI-compatible model (`Model`) that the
project uses as its custom_openai provider. The model knows what a request is from markers the tests plant (an expected
outcome, a metric prompt, the agent's description), and fills whatever JSON schema the request asks for, so no test
depends on how the product lays out its prompts or names the fields of the model's reply. Jobs are run by the real
worker, in this thread's own event loop (`run_queued`)."""
import asyncio
import itertools
import json
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from app import tasks
from app.db import engine, session_scope
from app.main import app
from app.models import CallLog
from conftest import sign_in
from fastapi.testclient import TestClient
from procrastinate.worker import Worker
from sqlalchemy import text

AGENT_MARK = "AGENTDESC-SUNRISE"
AGENT_TEXT = f"You are the front desk assistant of Sunrise Dental Clinic. {AGENT_MARK}"
FEE_REPLY = "Our late fee is 250 rupees. Shall I go ahead and cancel?"
CALLER_LINE = "I would like to cancel my appointment please."
_MISSING = object()
_clock = itertools.count()


# local servers

class _Server:
    """An HTTP server on loopback. `handle(method, path, headers, body) -> (status, headers, bytes) | None` (None:
    close the connection without an answer)."""

    def __init__(self) -> None:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def _serve(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw.decode(errors="replace")
                out = owner.handle(self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, body)
                if out is None:
                    self.close_connection = True
                    return
                status, headers, data = out
                try:
                    self.send_response(status)
                    for name, value in {"Content-Type": "application/json", **headers, "Content-Length": str(len(data))}.items():
                        self.send_header(name, value)
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # the caller gave up: a test of a stopped job

            do_GET = do_POST = do_PUT = _serve

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def handle(self, method: str, path: str, headers: dict, body: Any):
        raise NotImplementedError

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Bot(_Server):
    """The customer's chat bot. `answer(request) -> dict | (status, dict|bytes, headers) | None`; None closes the
    connection. A request is {body, headers, path, method, seq}."""

    def __init__(self, answer=None, delay: float = 0.0) -> None:
        self.answer = answer or (lambda request: {"content": FEE_REPLY})
        self.delay = delay
        self.seen: list[dict] = []
        self.busy = self.most_at_once = 0
        self._lock = threading.Lock()
        super().__init__()
        self.url += "/chat"

    def handle(self, method, path, headers, body):
        with self._lock:
            request = {"body": body, "headers": headers, "path": path, "method": method, "seq": next(_clock)}
            self.seen.append(request)
            self.busy += 1
            self.most_at_once = max(self.most_at_once, self.busy)
        try:
            time.sleep(self.delay)
            out = self.answer(request)
        finally:
            with self._lock:
                self.busy -= 1
        if out is None:
            return None
        status, payload, extra = out if isinstance(out, tuple) else (200, out, {})
        return status, extra, payload if isinstance(payload, bytes) else json.dumps(payload).encode()

    def messages(self) -> list[str]:
        return [r["body"]["message"] for r in self.seen]


def _said(body: dict) -> str:
    parts: list[str] = []

    def walk(content: Any) -> None:
        if isinstance(content, str):
            parts.append(content)
        for block in content if isinstance(content, list) else []:
            walk(block.get("text") or block.get("content") or "")

    for message in body.get("messages") or []:
        walk(message.get("content"))
    return "\n".join(parts)


class Model(_Server):
    """The project's model. `kind` of a request: builder | grade | metric | agent | simulator.

    Statements: STMT-PASS..., STMT-FAIL..., STMT-ERR... (the reply cannot be read), STMT-QUOTE... / STMT-MADEUP...
    (passes, with the quote in `quotes[marker]`; a marker with none registered is refused and noted in `problems`). Metrics: METRIC-PASS, METRIC-FAIL, METRIC-ERR, METRIC-NA,
    METRIC-BYREPLY (fails a conversation that says UNHELPFUL)."""

    def __init__(self) -> None:
        self.seen: list[dict] = []
        self.quotes: dict[str, tuple[str, int]] = {}  # statement marker -> (quote, turn when the prompt shows no number)
        self.problems: list[str] = []  # what a test forgot to set up: it fails the run or the fixture's tear-down
        self.caller_line = CALLER_LINE
        self.broken = lambda kind, nth: False  # HTTP 400 for the nth (from 1) request of this kind
        self.builder_want: Any = _MISSING
        self._lock = threading.Lock()
        super().__init__()

    def of(self, kind: str) -> list[dict]:
        return [r for r in self.seen if r["kind"] == kind]

    def quoted(self, quote: str) -> bool:
        """Did a grading reply really carry `quote` in a field for quotes (not only inside its explanation)?"""
        def walk(node: Any, in_quote: bool) -> bool:
            if isinstance(node, dict):
                return any(walk(v, in_quote or bool(re.search(r"quote|evidence", k, re.I))) for k, v in node.items())
            if isinstance(node, list):
                return any(walk(v, in_quote) for v in node)
            return in_quote and node == quote

        for request in self.of("grade"):
            try:
                reply = json.loads(request.get("reply") or "")
            except ValueError:
                continue
            if walk(reply, False):
                return True
        return False

    @staticmethod
    def _kind(said: str) -> str:
        for mark, kind in (("BUILDERMARK", "builder"), ("STMT-", "grade"), ("METRIC-", "metric"), (AGENT_MARK, "agent")):
            if mark in said:
                return kind
        return "simulator"

    def handle(self, method, path, headers, body):
        said = _said(body or {})
        kind = self._kind(said)
        request = {"kind": kind, "text": said, "body": body, "seq": next(_clock)}
        with self._lock:
            self.seen.append(request)
            nth = len(self.of(kind))
        if self.broken(kind, nth):
            return 400, {}, json.dumps({"error": {"message": "the stub refuses this request", "type": "invalid_request_error"}}).encode()
        try:
            content, tool = self._reply(kind, said, body)
        except LookupError as exc:
            self.problems.append(str(exc))
            return 400, {}, json.dumps({"error": {"message": str(exc), "type": "invalid_request_error"}}).encode()
        request["reply"] = tool["arguments"] if tool else content
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if tool:
            message = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": tool}]}
        reply = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": body.get("model", "stub"),
                 "choices": [{"index": 0, "finish_reason": "tool_calls" if tool else "stop", "message": message}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        return 200, {}, json.dumps(reply).encode()

    def _reply(self, kind: str, said: str, body: dict) -> tuple[str, dict | None]:
        schema = ((body.get("response_format") or {}).get("json_schema") or {}).get("schema")
        tool = None
        if not schema and body.get("tools") and kind in ("grade", "metric", "builder"):
            tool = body["tools"][0]["function"]
            schema = tool.get("parameters")

        def shaped(value: str) -> tuple[str, dict | None]:
            return (value, {"name": tool["name"], "arguments": value}) if tool else (value, None)

        if kind in ("simulator", "agent"):
            line = self.caller_line if kind == "simulator" else FEE_REPLY
            if not schema:
                return line, None
            return json.dumps(_fill(schema, schema, "", _Talk(line))), None
        if kind == "builder":
            want = self.builder_want
            if not schema:
                return json.dumps({"reply": "Which appointment should the caller cancel?", "proposal": None} if want is _MISSING else want), None
            given = {"proposal": None} if want is _MISSING else want
            return shaped(json.dumps(_fill(schema, schema, "", _Talk("Which appointment should the caller cancel?"), given)))
        marks = list(dict.fromkeys(re.findall(r"STMT-(?:PASS|FAIL|ERR|QUOTE|MADEUP)[\w-]*" if kind == "grade" else r"METRIC-[A-Z]+\w*", said)))
        mark = marks[-1]
        if mark.startswith(("STMT-ERR", "METRIC-ERR")):
            return "I cannot grade this.", None

        def verdict(m: str) -> _Verdict:
            passed = not (m.startswith(("STMT-FAIL", "METRIC-FAIL")) or (m.startswith("METRIC-BYREPLY") and "UNHELPFUL" in said))
            if m.startswith(("STMT-QUOTE", "STMT-MADEUP")) and m not in self.quotes:
                raise LookupError(f"the model stub has no quote registered for {m}: {sorted(self.quotes)}")
            quote, turn = self.quotes.get(m, ("", 1))
            if quote:
                numbers = [re.match(r"\W{0,3}(?:turn\s*)?(\d+)\b", line, re.I) for line in said.splitlines() if quote in line]
                turn = next((int(n[1]) for n in numbers if n), turn)
            return _Verdict(passed, quote, turn, not m.startswith("METRIC-NA"))

        v = verdict(mark)
        v.batch = [verdict(m) for m in marks] if len(marks) > 1 else []
        if schema:
            return shaped(json.dumps(_fill(schema, schema, "", v)))
        word = "pass" if v.passed else "fail"
        return json.dumps({"status": word, "passed": v.passed, "verdict": word, "value": v.passed, "applicable": v.applicable,
                           "explanation": v.explanation(), "quote": v.quote, "quotes": [v.quote] if v.quote else [],
                           "turn": v.turn, "items": []}), None


# filling a JSON schema

class _Talk:
    """A customer's (or an agent's) turn: every string is the line, and nothing says that the conversation is over."""

    def __init__(self, line: str):
        self.line = line

    def optional(self, name: str):
        return None if re.search(r"end|stop|done|reason|hang", name, re.I) else _MISSING

    def string(self, name: str) -> str:
        return self.line

    def boolean(self, name: str) -> bool:
        return bool(re.search(r"continue|keep|more|another", name, re.I))

    def number(self, name: str) -> int:
        return 1

    def enum(self, name: str, values: list) -> Any:
        return next((v for v in values if re.match(r"(continue|ongoing|send|message|say|open|none|no$|not_|in_progress)", str(v), re.I)), values[0])

    def array(self, name: str) -> int:
        return 0


class _Verdict(_Talk):
    def __init__(self, passed: bool, quote: str, turn: int, applicable: bool):
        super().__init__("")
        self.passed, self.quote, self.turn, self.applicable = passed, quote, turn, applicable
        self.batch: list[_Verdict] = []  # one per statement, when a request asks about several

    def explanation(self) -> str:
        return f"Because of what was said: {self.quote}" if self.quote else "Because of what was said."

    def optional(self, name: str):
        return _MISSING

    def string(self, name: str) -> str:
        if re.search(r"quote|evidence", name, re.I):
            return self.quote
        if re.search(r"status|verdict|result|grade|outcome|decision", name, re.I):
            return "pass" if self.passed else "fail"
        return self.explanation()

    def boolean(self, name: str) -> bool:
        if re.search(r"applicable|relevant", name, re.I):
            return self.applicable
        return not self.passed if re.search(r"fail|violat|broke", name, re.I) else self.passed

    def number(self, name: str) -> int:
        if re.search(r"turn|index|idx", name, re.I):
            return self.turn
        return 5 if self.passed else 1

    def enum(self, name: str, values: list) -> Any:
        wanted = ("pass", "passed", "true", "yes", "met", "success", "satisfied", "ok") if self.passed else \
            ("fail", "failed", "false", "no", "not_met", "unmet", "violated")
        return next((v for v in values if str(v).lower() in wanted), values[0])

    def array(self, name: str) -> int:
        return 1 if self.quote and re.search(r"quote|evidence", name, re.I) else 0


def _fill(node: dict, root: dict, name: str, pick: _Talk, want: Any = _MISSING) -> Any:
    while "$ref" in node:
        found: Any = root
        for part in node["$ref"].split("/")[1:]:
            found = found[part]
        node = found
    options = node.get("anyOf") or node.get("oneOf")
    types = node.get("type") if isinstance(node.get("type"), list) else [node.get("type")]
    nullable = "null" in types or any(o.get("type") == "null" for o in options or [])
    if nullable and (want is None or (want is _MISSING and pick.optional(name) is None)):
        return None
    if options:
        return _fill(next((o for o in options if o.get("type") != "null"), options[0]), root, name, pick, want)
    if "enum" in node:
        return want if want is not _MISSING and want in node["enum"] else pick.enum(name, [v for v in node["enum"] if v is not None])
    if "const" in node:
        return node["const"]
    kind = next((t for t in types if t != "null"), None)
    if kind == "object" or "properties" in node:
        if "properties" not in node:
            return want if isinstance(want, dict) else {}
        given = want if isinstance(want, dict) else {}
        return {key: _fill(sub, root, key, pick, given.get(key, _MISSING)) for key, sub in node["properties"].items()}
    if kind == "array":
        items = node.get("items") or {"type": "string"}
        if isinstance(want, list):
            return [_fill(items, root, name, pick, each) for each in want]
        if isinstance(want, dict):  # flat variables written as a list of pairs
            shape = items
            while "$ref" in shape:
                shape = root["$defs"][shape["$ref"].rsplit("/", 1)[1]]
            keys = list(shape.get("properties") or {"name": {}, "value": {}})
            return [{keys[0]: k, keys[1]: v} for k, v in want.items()]
        batch = getattr(pick, "batch", [])
        if batch and not re.search(r"quote|evidence", name, re.I):
            return [_fill(items, root, name, each) for each in batch]
        return [_fill(items, root, name, pick) for _ in range(pick.array(name))]
    if want is not _MISSING:
        return want
    if kind == "boolean":
        return pick.boolean(name)
    if kind in ("integer", "number"):
        return pick.number(name)
    if kind == "null":
        return None
    return pick.string(name)


# the worker and the database

def empty_queue() -> None:
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM procrastinate_jobs"))


def sql(statement: str, **values) -> list:
    with engine.begin() as conn:
        result = conn.execute(text(statement), values)
        return list(result.all()) if result.returns_rows else []


def run_queued() -> None:
    """The real worker, with every task and `tasks.guard` around each, until nothing is due. No periodic task starts."""

    async def never(self) -> None:
        await asyncio.Event().wait()

    async def go() -> None:
        with tasks.jobs_loop():
            async with tasks.app.open_async():
                await tasks.app.run_worker_async(wait=False, concurrency=10, install_signal_handlers=False, worker_middleware=[tasks.guard])

    due = "SELECT count(*) FROM procrastinate_jobs WHERE status = 'todo' AND (scheduled_at IS NULL OR scheduled_at <= now())"
    real = Worker._periodic_deferrer
    Worker._periodic_deferrer = never  # type: ignore[method-assign]
    try:
        for _ in range(10):
            asyncio.run(go())
            if not sql(due)[0][0]:
                return
    finally:
        Worker._periodic_deferrer = real  # type: ignore[method-assign]


def everything_stored() -> str:
    """Every row of every table, as text: what a secret or a raw value must not be found in."""
    names = [r[0] for r in sql("SELECT tablename FROM pg_tables WHERE schemaname = current_schema()")]
    return "\n".join(str(row[0]) for name in names for row in sql(f'SELECT row_to_json(t)::text FROM "{name}" t'))


def stored_call(call_id: int) -> CallLog:
    with session_scope() as db:
        call = db.get_one(CallLog, call_id)
        db.expunge(call)
        return call


# a project

class Clinic:
    """A project of its own, reached as a signed-in admin, with the stub as its model."""

    def __init__(self, client: TestClient, model: Model | None):
        self.client, self.model = client, model
        self.org = f"Sunrise Dental {secrets.token_hex(4)}"
        self.headers = sign_in(None, self.org)
        self.pid = self.ok(self.get("/auth/me"))["project"]["id"]
        if model is not None:
            meta = {"base_url": f"{model.url}/v1", "model": "stub-model"}
            self.ok(self.post("/credentials", {"provider": "custom_openai", "secret": "stub-key", "meta": meta}))
            self.ok(self.patch("/settings", {"settings": {"judge_llm": {"provider": "custom_openai", "model": "stub-model"}}}))

    def viewer(self) -> dict:
        return sign_in(None, self.org, role="viewer")

    def request(self, method: str, path: str, body: Any = None, headers: dict | None = None, **params):
        kw: dict[str, Any] = {"headers": headers or self.headers}
        if body is not None:
            kw["json"] = body
        if params:
            kw["params"] = params
        return self.client.request(method, f"/api/v1{path}", **kw)

    def get(self, path: str, **params):
        return self.request("GET", path, **params)

    def post(self, path: str, body: Any = None):
        return self.request("POST", path, {} if body is None else body)

    def patch(self, path: str, body: Any):
        return self.request("PATCH", path, body)

    def delete(self, path: str):
        return self.request("DELETE", path)

    @staticmethod
    def ok(response) -> Any:
        assert response.status_code in (200, 201), f"{response.request.method} {response.request.url.path}: {response.status_code} {response.text[:600]}"
        return response.json()

    def made(self, path: str, body: dict) -> int:
        return self.ok(self.post(path, body))["id"]

    # building blocks

    def agent(self, name: str = "Front desk", **body) -> int:
        return self.made("/agents", {"name": f"{name} {secrets.token_hex(3)}", "description": AGENT_TEXT, **body})

    def secret(self, value: str, name: str = "") -> int:
        return self.made("/credentials", {"provider": "chat_target", "secret": value, "name": name or f"bot {secrets.token_hex(3)}"})

    def target(self, agent_id: int, url: str, **more) -> None:
        self.ok(self.patch(f"/agents/{agent_id}", {"provider_config": {"chat_target": {"url": url, **more}}}))

    def live_agent(self, bot: Bot, **more) -> int:
        agent_id = self.agent()
        self.target(agent_id, bot.url, **more)
        return agent_id

    def metric(self, mark: str) -> int:
        return self.made("/metrics", {"name": f"{mark} {secrets.token_hex(2)}", "category": "Quality",
                                      "prompt": f"{mark}: did the assistant help the patient?"})

    def suite(self, agent_id: int, name: str = "Cancellations") -> int:
        return self.made("/test-suites", {"agent_id": agent_id, "name": f"{name} {secrets.token_hex(2)}", "description": ""})

    def case(self, suite_id: int, name: str = "", **fields) -> int:
        body = {"name": name or f"Cancel {secrets.token_hex(3)}", "mode": "goal", "goal": "Cancel tomorrow's cleaning appointment.", "max_turns": 1}
        return self.made(f"/test-suites/{suite_id}/cases", {**body, **fields})

    def script(self, suite_id: int, first_message: str, **fields) -> int:
        script = {"role": "A patient who must cancel.", "first_message": first_message,
                  "turns": [{"when": "cancel", "say": "Yes, please cancel it.", "mode": "fixed", "then": []}]}
        return self.case(suite_id, mode="script", goal="", script=fields.pop("script", script), **fields)

    def profile(self, main: dict | None = None, testing: dict | None = None, name: str = "") -> int:
        return self.made("/test-profiles", {"name": name or f"Patient {secrets.token_hex(3)}", "main_agent_variables": main or {},
                                            "testing_agent_variables": testing or {}})

    def persona(self, behavior: str, name: str = "", language: str = "en") -> int:
        return self.made("/test-personas", {"name": name or f"Persona {secrets.token_hex(3)}", "behavior": behavior, "language": language})

    # runs

    def launch(self, suite_id: int, **body):
        return self.post(f"/test-suites/{suite_id}/runs", body)

    def detail(self, run_id: int) -> dict:
        return self.ok(self.get(f"/test-runs/{run_id}"))

    def run(self, suite_id: int, **body) -> dict:
        run_id = self.ok(self.launch(suite_id, **body))["id"]
        run_queued()
        assert self.model is None or not self.model.problems, self.model.problems
        return self.detail(run_id)

    def call(self, call_id: int) -> dict:
        return self.ok(self.get(f"/calls/{call_id}"))

    def transcript(self, result: dict) -> list[dict]:
        assert result["call_log_id"], f"no conversation was stored: {result}"
        return self.call(result["call_log_id"])["transcript"]

    def count(self, table: str) -> int:
        return sql(f"SELECT count(*) FROM {table} WHERE project_id = :p", p=self.pid)[0][0]


def results_of(run: dict) -> dict[int, dict]:
    """A run's results by case id."""
    return {r["case_id"]: r for r in run["results"]}


def statements(result: dict) -> list[dict]:
    return [c for c in result["checks"] or [] if c.get("kind") == "statement"]


def metric_checks(result: dict) -> list[dict]:
    kept = result.get("metrics")
    both = [*(result["checks"] or []), *(kept if isinstance(kept, list) else [])]
    return list({c["metric_id"]: c for c in both if isinstance(c, dict) and c.get("kind") == "metric"}.values())


def new_client() -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


# fixtures (import the ones a file uses)

@pytest.fixture(scope="module")
def client():
    with new_client() as made:
        yield made


@pytest.fixture()
def model():
    made = Model()
    yield made
    made.close()
    assert not made.problems, made.problems


@pytest.fixture()
def bot():
    made: list[Bot] = []

    def make(answer=None, delay: float = 0.0) -> Bot:
        made.append(Bot(answer, delay))
        return made[-1]

    yield make
    for each in made:
        each.close()


@pytest.fixture()
def clinic(client, model):
    empty_queue()
    yield Clinic(client, model)
    empty_queue()
