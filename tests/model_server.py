# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A local model server that speaks both wire formats, Anthropic's Messages and OpenAI's Chat Completions, so the real
SDKs are tested down to the bytes they send. It answers with a script of replies and writes down what it was asked."""
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, NamedTuple, Optional

from app.providers.llm import LLMConfig


class Asked(NamedTuple):
    wire: str                 # "anthropic" | "openai"
    headers: dict[str, str]   # names in lower case
    body: dict[str, Any]

    def text(self) -> str:
        """Everything the model was told in this request, system prompt and tool answers included."""
        parts: list[str] = []

        def walk(content: Any) -> None:
            if isinstance(content, str):
                parts.append(content)
            for block in content if isinstance(content, list) else []:
                walk(block.get("text") or block.get("content") or "")

        walk(self.body.get("system"))
        for message in self.body["messages"]:
            walk(message.get("content"))
        return "\n".join(parts)


class Say(NamedTuple):
    """One reply. `tools` is [(name, arguments)]; `status` other than 200 answers with an error whose message is `text`."""
    text: str = ""
    tools: tuple = ()
    status: int = 200
    stop: str = ""            # "length" | "refusal" | "context"
    headers: dict = {}
    usage: tuple = (100, 20, 0)  # uncached input, output, read from cache


def _anthropic(say: Say, model: str, n: int) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": say.text}] if say.text else []
    content += [{"type": "tool_use", "id": f"toolu_{n}_{i}", "name": name, "input": args} for i, (name, args) in enumerate(say.tools)]
    stop = {"length": "max_tokens", "refusal": "refusal", "context": "model_context_window_exceeded"}.get(say.stop, "tool_use" if say.tools else "end_turn")
    return {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": model, "content": content, "stop_reason": stop,
            "stop_sequence": None, "usage": {"input_tokens": say.usage[0], "output_tokens": say.usage[1], "cache_read_input_tokens": say.usage[2]}}


def _openai(say: Say, model: str, n: int) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": say.text or None}
    if say.tools:
        message["tool_calls"] = [{"id": f"call_{n}_{i}", "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
                                 for i, (name, args) in enumerate(say.tools)]
    if say.stop == "refusal":
        message = {"role": "assistant", "content": None, "refusal": "I can't help with that."}
    finish = {"length": "length"}.get(say.stop, "tool_calls" if say.tools else "stop")
    total = say.usage[0] + say.usage[2]
    return {"id": f"chatcmpl-{n}", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": total, "completion_tokens": say.usage[1], "total_tokens": total + say.usage[1],
                      "prompt_tokens_details": {"cached_tokens": say.usage[2]}}}


def judged(value: Any = True, explanation: str = "ok") -> dict[str, Any]:
    """The ChatTurn a judge gets from a model, for a test that stands in for `judge.chat_turn`."""
    reply = {"applicable": True, "quotes": [], "explanation": explanation, "value": value, "items": []}
    return {"text": json.dumps(reply), "tool_calls": [], "raw": None, "stop": "end"}


def told(messages: list[dict[str, Any]]) -> str:
    """All the text of the messages a stand-in was given; a content may be a string or a list of parts."""
    return "\n".join(m["content"] if isinstance(m["content"], str) else "\n".join(p["text"] for p in m["content"]) for m in messages)


class Model:
    """`replies` in the order they are given out, or a function of the request. `asked` holds every request."""

    def __init__(self) -> None:
        self.replies: list[Say] = []
        self.answer: Optional[Callable[[Asked], Say]] = None
        self.asked: list[Asked] = []
        self.url = ""
        self._lock = threading.Lock()

    def next(self, asked: Asked) -> tuple[Say, int]:
        with self._lock:
            self.asked.append(asked)
            say = self.answer(asked) if self.answer else self.replies.pop(0) if self.replies else Say(status=400, text="the script ran out of replies")
            return say, len(self.asked)

    def config(self, provider: str, model: str = "") -> LLMConfig:
        if provider == "anthropic":
            return LLMConfig(provider, model or "claude-sonnet-5-5", "sk-ant-test", self.url)
        return LLMConfig(provider, model or "some-model", "sk-test", self.url + "/v1")


@contextmanager
def model_server():
    model = Model()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            wire = "anthropic" if self.path.endswith("/messages") else "openai"
            say, n = model.next(Asked(wire, {k.lower(): v for k, v in self.headers.items()}, body))
            if say.status != 200:
                error = {"type": "invalid_request_error", "message": say.text, "code": None}
                reply: dict[str, Any] = {"type": "error", "error": error} if wire == "anthropic" else {"error": error}
            else:
                reply = (_anthropic if wire == "anthropic" else _openai)(say, body["model"], n)
            data = json.dumps(reply).encode()
            self.send_response(say.status)
            for name, value in {"content-type": "application/json", **say.headers, "content-length": str(len(data))}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    model.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield model
    finally:
        server.shutdown()
        server.server_close()
