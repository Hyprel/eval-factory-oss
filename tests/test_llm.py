# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The model layer on the two SDKs, against a local server that speaks both wire formats (tests/model_server.py)."""
import asyncio
import json
import re
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi import HTTPException
from model_server import Say, model_server
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import fixer, stack, telemetry
from app.config import settings
from app.main import model_failed
from app.models import Project
from app.providers import llm
from app.routers import auth
from app.providers.llm import ContextTooLong, LLMConfig, LLMError, ModelOutputError

MESSAGES = [{"role": "system", "content": "Patch the prompt. Reply with JSON."}, {"role": "user", "content": 'Say "Meera from Kaveri Bank".'}]
GOOD = {"hunks": [{"issue_id": 1, "target": "prompt", "evidence": "q", "before": "", "after": 'Say "Meera from Kaveri Bank".', "why": "."}],
        "suggestions": [], "rationale": "r"}
TALK = [
    {"role": "system", "content": "You are a dental receptionist."},
    {"role": "assistant", "content": "Bright Smile, how can I help?"},
    {"role": "user", "content": "Book a cleaning."},
]
TOOLS = [{"name": "find_slot", "description": "Find a slot", "parameters": {"type": "object", "properties": {"day": {"type": "string"}}}}]
BOTH = ["anthropic", "openai"]


@pytest.fixture()
def model():
    with model_server() as server:
        yield server


@pytest.fixture()
def waits(monkeypatch):
    """Seconds slept before each retry, without sleeping them."""
    slept: list[float] = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(llm.asyncio, "sleep", sleep)
    return slept


@pytest.fixture()
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "tracer", provider.get_tracer("test"))
    return exporter


def turn(cfg, messages=TALK, tools=None, **kw):
    return asyncio.run(llm.chat_turn(cfg, messages, tools, data_class="synthetic", **kw))


def ask(cfg, messages=MESSAGES, **kw):
    return asyncio.run(llm.chat_json(cfg, messages, data_class="synthetic", **kw))


def attempts(spans):
    return [s for s in spans.get_finished_spans() if s.name.startswith("chat ")]


def test_anthropic_gets_a_system_prompt_real_turns_and_its_key(model):
    model.replies = [Say("Thursday at 2?")]
    assert turn(model.config("anthropic"), max_tokens=400)["text"] == "Thursday at 2?"
    (asked,) = model.asked
    assert asked.wire == "anthropic" and asked.headers["authorization"] == "Bearer sk-ant-test"  # as this SDK sends a key
    assert asked.body["system"] == [{"type": "text", "text": "You are a dental receptionist."}]
    assert [m["role"] for m in asked.body["messages"]] == ["user", "assistant", "user"]  # Anthropic needs a user turn first
    assert asked.body["max_tokens"] == 400 and asked.body["output_config"] == {"effort": "medium"}
    assert not {"temperature", "top_p", "top_k", "tools"} & set(asked.body)


def test_openai_gets_chat_messages_and_its_key(model):
    model.replies = [Say("Thursday at 2?")]
    assert turn(model.config("openai", "gpt-4.1"), max_tokens=400)["text"] == "Thursday at 2?"
    (asked,) = model.asked
    assert asked.wire == "openai" and asked.headers["authorization"] == "Bearer sk-test"
    assert [m["role"] for m in asked.body["messages"]] == ["system", "assistant", "user"]
    assert asked.body["max_completion_tokens"] == 400 and not {"max_tokens", "temperature", "reasoning_effort", "tools"} & set(asked.body)


@pytest.mark.parametrize("provider", BOTH)
def test_tool_calls_come_back_and_their_results_go_out(model, provider):
    model.replies = [Say(tools=(("find_slot", {"day": "Thursday"}),)), Say("2pm")]
    cfg = model.config(provider)
    first = turn(cfg, tools=TOOLS)
    (call,) = first["tool_calls"]
    assert first["stop"] == "tool" and call["name"] == "find_slot" and call["arguments"] == {"day": "Thursday"}
    followed = TALK + [{"role": "assistant", "content": first["text"], "tool_calls": first["tool_calls"], "raw": first["raw"]},
                       {"role": "tool", "tool_call_id": call["id"], "content": '{"slot": "2pm"}'}]
    assert turn(cfg, followed, TOOLS)["text"] == "2pm"
    sent = model.asked[1].body
    if provider == "anthropic":
        assert sent["tools"][0]["input_schema"]["properties"] == {"day": {"type": "string"}}
        assert sent["messages"][-2] == {"role": "assistant", "content": [{"type": "tool_use", "id": call["id"], "name": "find_slot", "input": {"day": "Thursday"}}]}
        assert sent["messages"][-1] == {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": '{"slot": "2pm"}'}]}
    else:
        assert sent["tools"] == [{"type": "function", "function": TOOLS[0]}]
        assert json.loads(sent["messages"][-2]["tool_calls"][0]["function"]["arguments"]) == {"day": "Thursday"}
        assert sent["messages"][-1] == {"role": "tool", "tool_call_id": call["id"], "content": '{"slot": "2pm"}'}


def test_thinking_blocks_go_back_to_anthropic_unchanged(model):
    raw = [{"type": "thinking", "thinking": "hm", "signature": "abc"}, {"type": "tool_use", "id": "t1", "name": "find_slot", "input": {}}]
    model.replies = [Say("ok")]
    turn(model.config("anthropic"), TALK + [{"role": "assistant", "content": "", "raw": raw}, {"role": "tool", "tool_call_id": "t1", "content": "2pm"}])
    assert model.asked[0].body["messages"][-2]["content"] == raw


def test_shared_parts_are_marked_for_anthropics_cache_and_plain_text_elsewhere(model):
    messages = [{"role": "system", "content": [{"text": "Rules.", "cache": True}]},
                {"role": "user", "content": [{"text": "The conversation.", "cache": True}, {"text": "The metric."}]}]
    model.replies = [Say("ok"), Say("ok")]
    turn(model.config("anthropic"), messages)
    turn(model.config("openai"), messages)
    marked = model.asked[0].body
    assert marked["system"] == [{"type": "text", "text": "Rules.", "cache_control": {"type": "ephemeral"}}]
    assert marked["messages"][0]["content"] == [{"type": "text", "text": "The conversation.", "cache_control": {"type": "ephemeral"}},
                                                {"type": "text", "text": "The metric."}]
    assert model.asked[1].body["messages"] == [{"role": "system", "content": "Rules."}, {"role": "user", "content": "The conversation.\n\nThe metric."}]


@pytest.mark.parametrize("provider", BOTH)
def test_the_schema_is_asked_for_and_quotes_cannot_break_the_reply(model, spans, provider):
    model.replies = [Say(json.dumps(GOOD), usage=(100, 20, 30))]
    out = ask(model.config(provider), schema=fixer.ProposeReply, name="loop: propose fix")
    assert out["hunks"][0]["after"] == 'Say "Meera from Kaveri Bank".'
    body = model.asked[0].body
    schema = body["output_config"]["format"]["schema"] if provider == "anthropic" else body["response_format"]["json_schema"]["schema"]
    assert set(schema["properties"]) == set(fixer.ProposeReply.model_json_schema()["properties"])
    assert schema["additionalProperties"] is False
    (gen,) = attempts(spans)
    assert gen.attributes["gen_ai.usage.input_tokens"] == 130 and gen.attributes["gen_ai.usage.output_tokens"] == 20
    assert gen.attributes["gen_ai.usage.cache_read.input_tokens"] == 30
    assert gen.attributes["hyprel.purpose"] == "loop: propose fix"


@pytest.mark.parametrize("model_name,temperature", [("gpt-4.1", 0), ("llama-3.3-70b-versatile", 0), ("gpt-5", None), ("o3-mini", None),
                                                    ("anthropic/claude-sonnet-5-5", None)])
def test_temperature_is_zero_only_where_the_model_takes_it(model, model_name, temperature):
    model.replies = [Say(json.dumps(GOOD))]
    ask(model.config("openai", model_name), schema=fixer.ProposeReply)
    assert model.asked[0].body.get("temperature") == temperature


def test_a_parameter_the_server_does_not_take_is_left_out_and_asked_again(model):
    model.replies = [Say(status=400, text="Unsupported value: 'temperature' does not support 0 with this model."),
                     Say(status=400, text="Unsupported parameter: 'max_completion_tokens' is not supported."),
                     Say(status=422, text="response_format type json_schema is not supported"),
                     Say("Here you go:\n```json\n" + json.dumps(GOOD) + "\n```")]
    cfg = model.config("openai", "gpt-4.1")
    out = turn(cfg, MESSAGES, schema=llm._wire_schema(cfg, fixer.ProposeReply), max_tokens=500, effort=None)
    assert llm.parse_object(out["text"])["rationale"] == "r"
    last = model.asked[-1].body
    assert "temperature" not in last and last["max_tokens"] == 500 and "max_completion_tokens" not in last
    assert last["response_format"] == {"type": "json_object"}


def test_an_output_limit_above_the_models_own_is_lowered(model):
    model.replies = [Say(status=400, text="max_tokens: 16000 > 8192, which is the maximum allowed number of output tokens for this model"), Say("ok")]
    assert turn(model.config("anthropic"), max_tokens=16000)["text"] == "ok"
    assert model.asked[1].body["max_tokens"] == 8192


@pytest.mark.parametrize("provider", BOTH)
def test_rate_limits_and_server_errors_are_retried_twice_never_waiting_past_30s(model, waits, provider):
    model.replies = [Say(status=429, text="slow down", headers={"retry-after": "600"}), Say(status=503, text="busy"), Say("ok")]
    assert turn(model.config(provider))["text"] == "ok"
    assert waits == [30.0, 1.0]
    model.replies = [Say(status=529, text="overloaded")] * 3
    with pytest.raises(LLMError):
        turn(model.config(provider))
    assert len(model.asked) == 6


@pytest.mark.parametrize("provider", BOTH)
def test_a_refused_request_is_not_retried_and_is_not_called_unreadable(model, waits, provider):
    model.replies = [Say(status=401, text="invalid x-api-key")]
    with pytest.raises(LLMError) as err:
        ask(model.config(provider), schema=fixer.ProposeReply)
    assert not isinstance(err.value, ModelOutputError) and len(model.asked) == 1 and not waits


@pytest.mark.parametrize("provider,model_name", [("openai", "gpt-4.1"), ("openai", "gpt-5"), ("groq", "llama-3.3-70b-versatile"),
                                                 ("openrouter", "openai/gpt-4.1"), ("custom_openai", "some-model")])
def test_a_filled_form_has_no_limit_of_ours_on_an_openai_compatible_server(model, monkeypatch, provider, model_name):
    """A model that thinks first spends the limit before it writes anything, so a JSON call sends none. A turn of a
    conversation keeps the limit it was given."""
    cfg = LLMConfig(provider, model_name, "sk-test", model.url + "/v1")
    model.replies = [Say(json.dumps(GOOD)), Say("ok")]
    ask(cfg, schema=fixer.ProposeReply, max_tokens=500)
    assert not {"max_tokens", "max_completion_tokens"} & set(model.asked[0].body)
    turn(cfg, max_tokens=500)
    assert 500 in (model.asked[1].body.get("max_tokens"), model.asked[1].body.get("max_completion_tokens"))


@pytest.mark.parametrize("model_name,off", [("claude-sonnet-5", True), ("claude-opus-5", True), ("claude-sonnet-5-5", False), ("claude-sonnet-4-6", False)])
def test_a_filled_form_turns_thinking_off_where_it_is_on_by_default_and_can_be(model, model_name, off):
    model.replies = [Say(json.dumps(GOOD))]
    ask(model.config("anthropic", model_name), schema=fixer.ProposeReply, max_tokens=800)
    assert model.asked[0].body.get("thinking") == ({"type": "disabled"} if off else None)
    assert model.asked[0].body["max_tokens"] == 800


@pytest.mark.parametrize("provider,said", [
    ("anthropic", "prompt is too long: 1200000 tokens > 1000000 maximum"),
    ("openai", "This model's maximum context length is 128000 tokens. However, your messages resulted in 130000 tokens."),
    ("anthropic", ""),  # stop_reason model_context_window_exceeded
])
def test_a_request_too_long_for_the_model_says_so(model, provider, said):
    model.replies = [Say(status=400, text=said)] * 2 if said else [Say(stop="context")]
    with pytest.raises(ContextTooLong):
        ask(model.config(provider), schema=fixer.ProposeReply)


@pytest.mark.parametrize("provider", BOTH)
def test_an_unreadable_reply_is_asked_for_once_more_then_fails_readably(model, spans, provider):
    model.replies = [Say('{"hunks": [{"after": "say "hi""}]}'), Say(json.dumps(GOOD))]
    assert ask(model.config(provider), schema=fixer.ProposeReply)["rationale"] == "r"
    assert len(model.asked) == 2 and len(attempts(spans)) == 2
    assert all(s.attributes["gen_ai.usage.input_tokens"] == 100 for s in attempts(spans))  # a billed attempt has its usage

    model.replies = [Say("not json"), Say('{"hunks": "wrong"}')]
    with pytest.raises(ModelOutputError) as err:
        ask(model.config(provider), schema=fixer.ProposeReply)
    assert isinstance(err.value, ValueError) and isinstance(err.value, LLMError)
    res = asyncio.run(model_failed(None, err.value))
    assert res.status_code == 424 and "could not be read" in json.loads(res.body)["detail"]


def test_without_a_schema_a_list_holding_one_object_is_that_object(model):
    model.replies = [Say('Sure: [{"value": true, "explanation": "ok"}]')]
    assert ask(model.config("anthropic"), [{"role": "user", "content": "Polite?"}]) == {"value": True, "explanation": "ok"}
    assert "output_config" not in model.asked[0].body


@pytest.mark.parametrize("provider", BOTH)
def test_a_refusal_is_an_error(model, provider):
    model.replies = [Say(stop="refusal")]
    with pytest.raises(LLMError, match="declined"):
        turn(model.config(provider))


def test_openrouter_failing_behind_a_200_is_an_error(model, monkeypatch):
    model.replies = [Say("x")]
    original = llm.openai.resources.chat.completions.AsyncCompletions.create

    async def empty(self, **kw):
        response = await original(self, **kw)
        response.choices = []
        return response

    monkeypatch.setattr(llm.openai.resources.chat.completions.AsyncCompletions, "create", empty)
    with pytest.raises(LLMError, match="without a reply"):
        turn(model.config("openrouter"))


def test_the_servers_own_openai_settings_never_reach_a_keys_address(model, monkeypatch):
    for name in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "secret-of-the-server")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.example.com")
    model.replies = [Say("ok"), Say("ok")]
    turn(LLMConfig("custom_openai", "m", "", model.url + "/v1"))
    turn(LLMConfig("anthropic", "claude-x", "", model.url))
    for asked in model.asked:
        assert "secret-of-the-server" not in json.dumps(asked.headers)


def test_the_mock_answers_on_a_developer_machine_and_is_refused_where_people_rely_on_it(monkeypatch):
    mock = LLMConfig("mock", "mock")
    assert ask(mock)["value"] is True and ask(mock, schema=fixer.ProposeReply)["value"] is True
    for env in ("production", "selfhost"):
        monkeypatch.setattr(settings, "env", env)
        for call in (lambda: ask(mock), lambda: turn(mock), lambda: llm.refuse_mock("mock")):
            with pytest.raises(LLMError, match="mock model"):
                call()
    llm.refuse_mock("openai")


@pytest.mark.parametrize("data_class", ["raw", "source_code", "anything"])
def test_only_masked_or_made_up_data_is_sent(model, data_class):
    for call in (llm.chat_turn, llm.chat, llm.chat_json):
        with pytest.raises(llm.MaskingBlockedError):
            asyncio.run(call(model.config("openai"), MESSAGES, data_class=data_class))
    assert not model.asked


def test_deepeval_is_no_dependency_and_imported_nowhere():
    root = Path(__file__).parents[1]
    for listed in ("pyproject.toml", "uv.lock"):
        assert "deepeval" not in (root / listed).read_text(), listed
    for path in [*(root / "backend").rglob("*.py"), *(root / "scripts").rglob("*.py")]:
        assert not re.search(r"^\s*(from|import) deepeval", path.read_text(), re.M), path


def test_the_mock_judge_is_refused_on_a_real_server(monkeypatch):
    project = Project(id=1, settings={"judge_llm": {"provider": "mock"}})
    monkeypatch.setattr(stack, "available_providers", lambda db, project_id: set())
    assert stack.judge_llm(None, project).provider == "mock" and stack.has_judge_key(None, project)  # a developer machine
    monkeypatch.setattr(settings, "env", "selfhost")
    assert stack.has_judge_key(None, project) is False
    with pytest.raises(stack.MissingCredential, match="tests and developer machines"):
        stack.judge_llm(None, project)
    with pytest.raises(HTTPException, match="tests and developer machines") as refused:
        auth._judge_settings(None, 1, {"provider": "mock"})  # nor can it be chosen
    assert refused.value.status_code == 422


def test_a_server_that_asks_for_each_output_limit_in_turn_is_not_asked_for_ever(model):
    def answer(asked):
        if len(model.asked) > 20:
            return Say("never stopped")
        if "max_completion_tokens" in asked.body:
            return Say(status=400, text="Unsupported parameter: 'max_completion_tokens' is not supported. Use 'max_tokens'.")
        return Say(status=400, text="Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'.")

    model.answer = answer
    with pytest.raises(LLMError):
        turn(model.config("openai", "gpt-4.1"), max_tokens=500)
    assert len(model.asked) <= 4


@contextmanager
def trickling_server(seconds: float):
    """Answers at once and then sends a byte every 0.1 s for `seconds` before the reply itself."""
    reply = json.dumps({"id": "c", "object": "chat.completion", "created": 1, "model": "m",
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "late"}}]}).encode()
    pad = int(seconds * 10)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(pad + len(reply)))
            self.end_headers()
            try:
                for _ in range(pad):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.1)
                self.wfile.write(reply)
            except OSError:  # the client gave up
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()


def test_a_server_that_keeps_sending_a_little_is_given_up_after_the_time_limit(monkeypatch, waits):
    monkeypatch.setattr(llm, "REQUEST_TIMEOUT_S", 0.4)
    with trickling_server(2.0) as url, pytest.raises(LLMError, match="no answer within 0.4 s"):
        turn(LLMConfig("custom_openai", "m", "sk-test", url))
    assert len(waits) == llm.RETRIES
