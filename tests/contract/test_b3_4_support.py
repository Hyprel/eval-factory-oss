# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Shared helpers for the B3-4 contract tests (bucket3-contract.md §9 to §13). Holds no tests of its own.

The model is the outside boundary: `FakeModel` is a local HTTP server that speaks OpenAI chat completions and Anthropic
messages (streamed or not), answers from a script and keeps every raw request. A project's key is pointed at it with a
base_url, as a customer would. `Hook` is a webhook receiver and `FakeSandbox` a metric sandbox that records batches.
Everything else goes through the API.
"""
import contextlib
import json
import re
import secrets
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from app.main import app
from background import idle
from conftest import sign_in  # pyright: ignore[reportAttributeAccessIssue]
from fastapi.testclient import TestClient

LOOKUPS = ("read_tool_call", "read_retrievals", "read_trace_spans")


# local servers

class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # a client that gave up
        pass


@contextmanager
def _serving(handler):
    server = _Server(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


class _Quiet(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        pass

    def body(self) -> bytes:
        if self.headers.get("transfer-encoding", "").lower() == "chunked":
            out = b""
            while size := int(self.rfile.readline().split(b";")[0], 16):
                out += self.rfile.read(size)
                self.rfile.readline()
            self.rfile.readline()
            return out
        return self.rfile.read(int(self.headers.get("content-length") or 0))

    def send(self, status: int, data: bytes, content_type: str = "application/json", headers: dict | None = None):
        with contextlib.suppress(OSError):
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(data)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

    def send_json(self, status: int, value, headers: dict | None = None):
        self.send(status, json.dumps(value).encode(), headers=headers)


# the fake model

def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content if not isinstance(b, dict) or b.get("type") in (None, "text", "input_text"))
    return ""


class Request:
    """One model request as it crossed the wire."""

    def __init__(self, path: str, headers: dict, raw: bytes):
        self.path, self.headers, self.raw, self.at = path, headers, raw, time.monotonic()
        self.body = json.loads(raw or b"{}")
        self.api = "anthropic" if path.rstrip("/").endswith("/messages") else "openai"
        system, user, results = [], [], []
        if self.api == "anthropic":
            system.append(_text_of(self.body.get("system")))
        for message in self.body.get("messages") or []:
            role, content = message.get("role"), message.get("content")
            if self.api == "anthropic" and isinstance(content, list):
                results += [_text_of(b.get("content")) for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
            if role in ("system", "developer"):
                system.append(_text_of(content))
            elif role == "user":
                user.append(_text_of(content))
            elif role == "tool":
                results.append(_text_of(content))
        self.system = "\n".join(s for s in system if s)
        self.user = "\n".join(u for u in user if u)
        self.tool_results = results

    @property
    def said(self) -> str:
        """Everything the model was given to read: system, user turns and tool answers."""
        return "\n".join([self.system, self.user, *self.tool_results])

    @property
    def tools(self) -> dict[str, dict]:
        """name -> the tool's input schema."""
        out = {}
        for tool in self.body.get("tools") or []:
            inner = tool.get("function") or tool
            out[inner.get("name", "")] = inner.get("parameters") or inner.get("input_schema") or {}
        return out

    @property
    def lookups(self) -> dict[str, dict]:
        return {k: v for k, v in self.tools.items() if k in LOOKUPS}

    @property
    def answer_tool(self) -> str:
        """A tool the request wants the answer in, if it asks for structured output that way."""
        choice = self.body.get("tool_choice")
        if isinstance(choice, dict):
            named = (choice.get("function") or {}).get("name") or choice.get("name")
            if named:
                return named
        others = [name for name in self.tools if name not in LOOKUPS]
        return others[0] if others else ""

    @property
    def schema(self) -> dict | None:
        """The JSON schema the reply must fit: a response format, an output format, or an answer tool."""
        format_ = self.body.get("response_format") or {}
        if format_.get("type") == "json_schema":
            return format_["json_schema"].get("schema")
        format_ = (self.body.get("output_config") or {}).get("format") or self.body.get("output_format") or {}
        if format_.get("schema"):
            return format_["schema"]
        if self.answer_tool:
            return self.tools.get(self.answer_tool)
        return None


# script replies
class Say:
    """Plain text."""

    def __init__(self, text: str):
        self.text = text


class Use:
    """Tool calls: [(name, arguments)]."""

    def __init__(self, *calls: tuple[str, dict]):
        self.calls = list(calls)


class Fail:
    """An HTTP error."""

    def __init__(self, status: int, body: dict | None = None, headers: dict | None = None):
        self.status, self.headers = status, headers or {}
        self.body = body or {"type": "error", "error": {"type": "api_error", "message": "scripted failure", "code": None}}


def quote(role: str, text: str, step_idx: int | None = None, source: str = "step") -> dict:
    return {"role": role, "source": source, "step_idx": step_idx if source == "step" else None, "quote": text}


def verdict(value: object = True, *, applicable: bool = True, explanation: str = "Scripted verdict.", quotes=()) -> dict:
    """The answer of §9.4."""
    return {"applicable": applicable, "value": value, "explanation": explanation, "quotes": list(quotes)}


def _resolve(schema: dict, root: dict) -> dict:
    while isinstance(schema, dict) and "$ref" in schema:
        node = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            node = node[part]
        schema = node
    return schema if isinstance(schema, dict) else {}


def _nullable(schema: dict, root: dict) -> bool:
    schema = _resolve(schema, root)
    types = schema.get("type")
    return schema.get("nullable") is True or types == "null" or (isinstance(types, list) and "null" in types) or any(
        _nullable(s, root) for s in schema.get("anyOf", []) + schema.get("oneOf", []))


def _branch(schema: dict, root: dict, want: type | None = None) -> dict:
    """The non-null branch of a schema, preferring one that holds `want`."""
    schema = _resolve(schema, root)
    options = [_resolve(s, root) for s in schema.get("anyOf", []) + schema.get("oneOf", [])]
    options = [s for s in options if s.get("type") != "null"]
    if not options:
        return schema
    wanted = {dict: "object", list: "array", str: "string", bool: "boolean"}.get(want)
    return next((s for s in options if s.get("type") == wanted), options[0])


def _default(schema: dict, root: dict):
    if _nullable(schema, root):
        return None
    schema = _branch(schema, root)
    kind = schema.get("type")
    kind = kind[0] if isinstance(kind, list) else kind
    if "enum" in schema:
        return schema["enum"][0]
    if kind == "object" or "properties" in schema:
        props = schema.get("properties", {})
        return {k: _default(props[k], root) for k in schema.get("required", []) if k in props}
    return {"array": [], "string": "", "boolean": False, "integer": 0, "number": 0}.get(str(kind))


def _fit(value, schema: dict, root: dict):
    """`value` with whatever the schema requires beyond it filled in."""
    schema = _branch(schema, root, type(value))
    if isinstance(value, dict) and "properties" in schema:
        props = schema["properties"]
        out = {k: _fit(v, props.get(k, {}), root) for k, v in value.items() if k in props or schema.get("additionalProperties") is not False}
        out.update({k: _default(props[k], root) for k in schema.get("required", []) if k not in out and k in props})
        return out
    if isinstance(value, list) and "items" in schema:
        return [_fit(v, schema["items"], root) for v in value]
    return value


class FakeModel:
    """`script(request)` answers each request with a verdict (dict), Say, Use or Fail."""

    def __init__(self):
        self.requests: list[Request] = []
        self.errors: list[str] = []
        self.script = lambda request: verdict()
        self.url = ""
        self._lock = threading.Lock()

    def about(self, marker: str) -> list[Request]:
        """The requests whose messages hold `marker`: a metric's own words tell its judge calls from any other call."""
        return [r for r in list(self.requests) if marker in r.system or marker in r.user]

    def clear(self):
        self.requests.clear()

    def _answer(self, request: Request):
        reply = self.script(request)
        if isinstance(reply, dict):
            if request.schema:
                reply = _fit(reply, request.schema, request.schema)
            if request.answer_tool:
                return Use((request.answer_tool, reply))
            return Say(json.dumps(reply, ensure_ascii=False))
        return reply

    @contextmanager
    def serve(self):
        fake = self

        class Handler(_Quiet):
            def do_GET(self):
                self.send_json(200, {"object": "list", "data": []})

            def do_POST(self):
                try:
                    request = Request(self.path.split("?")[0], {k.lower(): v for k, v in self.headers.items()}, self.body())
                    with fake._lock:
                        fake.requests.append(request)
                    reply = fake._answer(request)
                except Exception as exc:  # a broken script must be seen, not read as the model failing
                    fake.errors.append(repr(exc))
                    return self.send_json(400, {"error": {"message": "the fake model's script failed", "type": "invalid_request_error"}})
                if isinstance(reply, Fail):
                    return self.send_json(reply.status, reply.body, reply.headers)
                made = _anthropic(request, reply) if request.api == "anthropic" else _openai(request, reply)
                if request.body.get("stream"):
                    events = _anthropic_events(made) if request.api == "anthropic" else _openai_events(request, made)
                    return self.send(200, events.encode(), "text/event-stream")
                return self.send_json(200, made)

        with _serving(Handler) as url:
            self.url = url
            yield self


def _openai(request: Request, reply) -> dict:
    message: dict = {"role": "assistant", "content": None, "refusal": None}
    if isinstance(reply, Use):
        message["tool_calls"] = [{"id": f"call_{secrets.token_hex(6)}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in reply.calls]
    else:
        message["content"] = reply.text
    return {"id": f"chatcmpl-{secrets.token_hex(6)}", "object": "chat.completion", "created": 1, "model": request.body.get("model", ""),
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if isinstance(reply, Use) else "stop", "logprobs": None}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


def _openai_events(request: Request, made: dict) -> str:
    choice = made["choices"][0]
    head = {"id": made["id"], "object": "chat.completion.chunk", "created": 1, "model": made["model"]}
    delta: dict = {"role": "assistant", "content": choice["message"]["content"]}
    if calls := choice["message"].get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(calls)]
    chunks = [{**head, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
              {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]}]
    if (request.body.get("stream_options") or {}).get("include_usage"):
        chunks.append({**head, "choices": [], "usage": made["usage"]})
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def _anthropic(request: Request, reply) -> dict:
    if isinstance(reply, Use):
        content = [{"type": "tool_use", "id": f"toolu_{secrets.token_hex(8)}", "name": n, "input": a} for n, a in reply.calls]
    else:
        content = [{"type": "text", "text": reply.text}]
    return {"id": f"msg_{secrets.token_hex(8)}", "type": "message", "role": "assistant", "model": request.body.get("model", ""), "content": content,
            "stop_reason": "tool_use" if isinstance(reply, Use) else "end_turn", "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 20}}


def _anthropic_events(made: dict) -> str:
    events = [("message_start", {"message": {**made, "content": [], "stop_reason": None}})]
    for i, block in enumerate(made["content"]):
        if block["type"] == "text":
            start, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": block["text"]}
        else:
            start, delta = {**block, "input": {}}, {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [("content_block_start", {"index": i, "content_block": start}), ("content_block_delta", {"index": i, "delta": delta}),
                   ("content_block_stop", {"index": i})]
    events += [("message_delta", {"delta": {"stop_reason": made["stop_reason"], "stop_sequence": None}, "usage": {"output_tokens": 20}}), ("message_stop", {})]
    return "".join(f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n" for name, data in events)


# webhook and sandbox

class Hook:
    """A webhook receiver: `seen` holds (path, body text); `status` and `reply` say how it answers."""

    def __init__(self):
        self.seen: list[tuple[str, str]] = []
        self.status, self.reply = 200, "ok"
        self.url = ""

    def bodies(self) -> list[dict]:
        return [json.loads(body) for _, body in list(self.seen)]

    @contextmanager
    def serve(self):
        hook = self

        class Handler(_Quiet):
            def do_POST(self):
                hook.seen.append((self.path, self.body().decode()))
                self.send(hook.status, hook.reply.encode(), "text/plain")

        with _serving(Handler) as url:
            self.url = url
            yield self


class FakeSandbox:
    """Speaks the sandbox's HTTP (§3.2), runs nothing, and keeps each request: (path, body)."""

    def __init__(self):
        self.seen: list[tuple[str, dict]] = []
        self.url = ""

    @contextmanager
    def serve(self):
        box = self
        done = {"result": True, "explanation": "stand-in", "evidence": [], "applicable": True, "logs": "", "logs_truncated": False}

        class Handler(_Quiet):
            def do_GET(self):
                self.send_json(200, {"ok": True, "workers": 4, "free": 4, "waiting": 0})

            def do_POST(self):
                body = json.loads(self.body())
                box.seen.append((self.path, body))
                if self.path.endswith("/batch"):
                    return self.send_json(200, {"results": {rule["id"]: done for rule in body["rules"]}})
                return self.send_json(200, done)

        with _serving(Handler) as url:
            self.url = url
            yield self


# a project, through the API

def turns(*said) -> list[dict]:
    """("agent" | "caller", text) pairs, or ("tool", name, arguments, result) with the result None when not recorded."""
    out, t, n = [], 0.0, 0
    for item in said:
        if item[0] == "tool":
            _, name, arguments, result = item
            n += 1
            tid = f"t{n}"
            out.append({"role": "tool_call", "content": f"{name}({json.dumps(arguments, ensure_ascii=False)})", "start_time": t, "end_time": t,
                        "data": {"id": tid, "name": name, "arguments": arguments}})
            if result is not None:
                shown = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                out.append({"role": "tool_result", "content": shown, "start_time": t + 1, "end_time": t + 1,
                            "data": {"id": tid, "name": name, "result": result}})
            t += 2.0
        else:
            out.append({"role": item[0], "content": item[1], "start_time": t, "end_time": t + 2.0})
            t += 5.0
    return out


class Project:
    """A project of its own: a signed-in admin, and its judge on `fake` when one is given."""

    def __init__(self, client, fake: FakeModel | None = None, provider: str = "openai", model: str = "gpt-4.1", role: str = "admin"):
        self.client, self.fake = client, fake
        self.org = f"b34-{secrets.token_hex(6)}"
        self.headers = sign_in(None, self.org, role=role)
        self.id = self.get("/api/v1/auth/me")["project"]["id"]
        if fake is not None:
            self.judge(provider, model)

    def judge(self, provider: str, model: str):
        assert self.fake is not None
        base = self.fake.url if provider == "anthropic" else f"{self.fake.url}/v1"
        self.post("/api/v1/credentials", {"provider": provider, "secret": "sk-b34-test", "meta": {"base_url": base, "model": model}})
        self.patch("/api/v1/settings", {"settings": {"judge_llm": {"provider": provider, "model": model}}})

    # HTTP: these answer the JSON and fail the test on an error; `request` answers the response itself
    def request(self, method: str, url: str, **kw):
        kw["headers"] = {**self.headers, **kw.get("headers", {})}
        return self.client.request(method, url, **kw)

    def _ok(self, method: str, url: str, **kw):
        answer = self.request(method, url, **kw)
        assert answer.status_code < 300, f"{method} {url} answered {answer.status_code}: {answer.text[:1500]}"
        return answer.json()

    def get(self, url: str, **params):
        return self._ok("GET", url, params=params or None)

    def post(self, url: str, body=None):
        return self._ok("POST", url, json=body if body is not None else {})

    def patch(self, url: str, body):
        return self._ok("PATCH", url, json=body)

    # what the project holds
    def agent(self, prompt: str = "You help callers.", **more) -> int:
        body = {"name": f"agent-{secrets.token_hex(3)}", "provider": "custom", "channel": "voice", "description": prompt, **more}
        return self.post("/api/v1/agents", body)["id"]

    def knowledge(self, agent_id: int, text: str, name: str = "Handbook") -> dict:
        return self.post(f"/api/v1/agents/{agent_id}/knowledge", {"name": name, "text": text})

    def metric(self, name: str = "", prompt: str = "", **more) -> dict:
        """A metric; a judge one carries a marker of its own (`marker`) in its prompt."""
        marker = f"METRIC-{secrets.token_hex(4)}"
        body = {"name": name or marker, "type": "llm_judge", "eval_type": "binary", "category": "Quality", **more}
        if body["type"] == "llm_judge":
            body["prompt"] = f"{marker}: {prompt or 'Pass when the caller was helped.'}"
        return {**self.post("/api/v1/metrics", body), "marker": marker}

    def code_metric(self, name: str, code: str, **more) -> dict:
        return self.metric(name, type="custom_code", code=code, **more)

    def call(self, transcript: list[dict], agent_id: int | None = None, **form) -> int:
        data = {"transcript": json.dumps(transcript, ensure_ascii=False), "evaluate": "false", "external_id": secrets.token_hex(8),
                **({"agent_id": str(agent_id)} if agent_id else {}), **{k: v if isinstance(v, str) else json.dumps(v) for k, v in form.items()}}
        answer = self.request("POST", "/api/v1/calls/add", data=data)
        assert answer.status_code < 300, answer.text
        return answer.json()["id"]

    def evaluate(self, call_id: int, *metrics, wait: float = 60) -> dict:
        """Score it with these metrics (or all), wait for the worker, and the conversation as the API then answers."""
        body = {"metric_ids": [m["id"] for m in metrics]} if metrics else {}
        answer = self.request("POST", f"/api/v1/calls/{call_id}/evaluate", json=body)
        assert answer.status_code == 202, answer.text
        idle(wait)
        return self.get(f"/api/v1/calls/{call_id}")

    def score(self, call_id: int, metric: dict, wait: float = 60) -> dict:
        call = self.evaluate(call_id, metric, wait=wait)
        rows = [s for s in call["scores"] if s["metric_id"] == metric["id"]]
        assert len(rows) == 1, f"expected one result of metric {metric['id']}, got {call['scores']} (status {call['status']}, {call.get('error')})"
        return rows[0]


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=False) as made:
        yield made


@pytest.fixture()
def model():
    with FakeModel().serve() as made:
        yield made
        assert not made.errors, made.errors


# reading a result

def details(score: dict) -> dict:
    return score.get("details") or {}


def outcome(score: dict) -> tuple[str, str]:
    """(state, reason_code): state is pass, fail, error, not_derivable or not_applicable."""
    return str(score["state"]), str(details(score).get("reason_code") or "")


def evidence(score: dict) -> list[dict]:
    return score.get("evidence") or score.get("quotes") or []


def unverified(score: dict) -> list[dict]:
    return score.get("unverified_quotes") or details(score).get("unverified_quotes") or []


def lookups(score: dict) -> list[dict]:
    found = details(score).get("tools") or score.get("tools") or []
    return json.loads(found) if isinstance(found, str) else found


def line_of(text: str, needle: str) -> str:
    found = [line for line in text.splitlines() if needle in line]
    assert found, f"{needle!r} is on no line of the prompt"
    return found[0]


def step_of(text: str, needle: str) -> int:
    """The step number on the line of the prompt that shows `needle` (§9.2: one numbered line per step)."""
    line = re.sub(r"\b\d{1,3}:\d{2}\b", " ", line_of(text, needle).split(needle)[0])  # not the timestamp
    numbers = re.findall(r"\d+", line)
    assert numbers, f"no step number before {needle!r} on its line: {line_of(text, needle)[:200]!r}"
    return int(numbers[0])
