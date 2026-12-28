# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""OpenTelemetry trace intake: OTLP/HTTP in protobuf and JSON, attribute conventions, sessions, tenancy, scoring."""
import base64
import gzip
import importlib.util
import json
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import requests
from background import worker  # noqa: F401
from app.services import scoring
from app.services import traces as trace_spans
from app.config import settings
from app.main import app
from app.routers import otel
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, ArrayValue, KeyValue
from opentelemetry.proto.resource.v1.resource_pb2 import Resource
from opentelemetry.proto.trace.v1.trace_pb2 import (
    ResourceSpans,
    ScopeSpans,
    Span,
    Status,
)

PROTO = "application/x-protobuf"
T0 = (int(time.time()) - 3600) * 10**9  # an hour ago, in nanoseconds
MS = 1_000_000


@pytest.fixture(scope="module")
def client():
    """A client signed in to a project of its own (with the starter metrics), so these conversations stay out of
    the other test modules' monitor numbers. Reads go through the project's API key."""
    from app.db import session_scope
    from app.models import ApiKey, Project
    from app.security import hash_token, new_token
    from app.seed import seed_project

    with TestClient(app) as c:
        admin = new_token("cb_")
        with session_scope() as db:
            project = Project(name="OTel tests", settings={})
            db.add(project)
            db.flush()
            seed_project(db, project)
            db.add(ApiKey(project_id=project.id, name="otel tests", prefix=admin[:7], key_hash=hash_token(admin), scope="admin"))
        c.headers["X-API-Key"] = admin
        delay, settings.otel_score_delay_s = settings.otel_score_delay_s, 0.05
        try:
            yield c
        finally:
            settings.otel_score_delay_s = delay


@pytest.fixture(scope="module")
def key(client):
    """The key an exporter would be given: an ingest key."""
    from app.db import session_scope
    from app.models import ApiKey
    from app.security import hash_token, new_token

    raw = new_token("cb_")
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        db.add(ApiKey(project_id=project_id, name="otel exporter", prefix=raw[:7], key_hash=hash_token(raw)))
    return raw


def hex_id(nbytes):
    return secrets.token_hex(nbytes)


def any_value(v):
    if isinstance(v, bool):
        return AnyValue(bool_value=v)
    if isinstance(v, int):
        return AnyValue(int_value=v)
    if isinstance(v, float):
        return AnyValue(double_value=v)
    if isinstance(v, list):
        return AnyValue(array_value=ArrayValue(values=[any_value(x) for x in v]))
    return AnyValue(string_value=str(v))


def kvs(attrs):
    return [KeyValue(key=k, value=any_value(v)) for k, v in attrs.items()]


def span(trace, span_id, parent, name, start_ms, duration_ms, attrs, error=""):
    return Span(trace_id=bytes.fromhex(trace), span_id=bytes.fromhex(span_id), parent_span_id=bytes.fromhex(parent) if parent else b"", name=name,
                start_time_unix_nano=T0 + start_ms * MS, end_time_unix_nano=T0 + (start_ms + duration_ms) * MS, attributes=kvs(attrs),
                status=Status(code=Status.STATUS_CODE_ERROR, message=error) if error else Status(code=Status.STATUS_CODE_OK))


def export(spans, service="otel-test-service", **resource):
    return ExportTraceServiceRequest(resource_spans=[ResourceSpans(resource=Resource(attributes=kvs({"service.name": service, **resource})), scope_spans=[ScopeSpans(spans=spans)])])


def flat(prefix, messages):
    out = {}
    for i, (role, content) in enumerate(messages):
        out[f"{prefix}.{i}.message.role"] = role
        out[f"{prefix}.{i}.message.content"] = content
    return out


def openinference_exchange(session, question, answer, *, at_ms=0, history=(), tool_error="", root_io=True, session_on_root_only=False):
    """AGENT root -> LLM (asks for a tool) -> TOOL -> LLM (answers), the way OpenInference instruments an agent."""
    trace, root, llm1, tool, llm2 = hex_id(16), hex_id(8), hex_id(8), hex_id(8), hex_id(8)
    child = {} if session_on_root_only else {"session.id": session}
    prompt = [("system", "You are a support agent."), *history, ("user", question)]
    io = {"input.value": question, "output.value": answer} if root_io else {}
    spans = [
        span(trace, root, "", "support_agent", at_ms, 1800, {"openinference.span.kind": "AGENT", "session.id": session, "user.id": "user-7",
                                                             "metadata.channel": "chat", "tag.tags": ["otel-test", "vip"], **io}),
        span(trace, llm1, root, "ChatCompletion", at_ms + 50, 600, {
            **child, "openinference.span.kind": "LLM", "llm.model_name": "gpt-4o-mini", **flat("llm.input_messages", prompt),
            "llm.output_messages.0.message.role": "assistant",
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "lookup_order",
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"order_id": "A-17"}',
            "llm.token_count.prompt": 120, "llm.token_count.completion": 15, "llm.token_count.total": 135}),
        span(trace, tool, root, "lookup_order", at_ms + 700, 300, {**child, "openinference.span.kind": "TOOL", "tool.name": "lookup_order",
                                                                   "input.value": '{"order_id": "A-17"}', "output.value": '{"status": "shipped"}'}, error=tool_error),
        span(trace, llm2, root, "ChatCompletion", at_ms + 1050, 700, {
            **child, "openinference.span.kind": "LLM", "llm.model_name": "gpt-4o-mini",
            **flat("llm.input_messages", [*prompt, ("assistant", ""), ("tool", '{"status": "shipped"}')]),
            **flat("llm.output_messages", [("assistant", answer)]),
            "llm.token_count.prompt": 180, "llm.token_count.completion": 40, "llm.token_count.total": 220}),
    ]
    return {"trace": trace, "root": root, "llm1": llm1, "tool": tool, "llm2": llm2}, spans


def send(c, key, request, *, path="/v1/traces", compress=False, headers=None, params=None):
    body = request.SerializeToString()
    base = {"Content-Type": PROTO, "X-API-Key": key}
    if compress:
        body, base["Content-Encoding"] = gzip.compress(body), "gzip"
    return c.post(path, content=body, headers={**base, **(headers or {})}, params=params)


def conversation(c, session):
    """The stored conversation for a session id, with its scores."""
    hits = [x for x in c.get("/api/v1/calls", params={"q": session}).json() if x["external_id"] == session and x["source"] == "otel"]
    assert len(hits) == 1, hits
    return c.get(f"/api/v1/calls/{hits[0]['id']}").json()


def scored(c, call_id):
    for _ in range(80):
        call = c.get(f"/api/v1/calls/{call_id}").json()
        if call["status"] in ("completed", "failed") and call["scores"]:
            return call
        time.sleep(0.25)
    raise AssertionError("the conversation was never scored")


def turns(call):
    return [(t["role"], t["content"]) for t in call["transcript"]]


def test_protobuf_openinference_trace_becomes_a_scored_conversation(client, key):
    session = f"oi-{hex_id(4)}"
    ids, spans = openinference_exchange(session, "Where is my order A-17?", "It shipped yesterday.")
    r = send(client, key, export(spans))
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith(PROTO)
    ExportTraceServiceResponse().ParseFromString(r.content)  # an (empty) ExportTraceServiceResponse
    assert r.content == b""

    call = conversation(client, session)
    assert call["source"] == "otel" and call["span_count"] == 4
    assert turns(call) == [
        ("caller", "Where is my order A-17?"),
        ("tool_call", 'lookup_order({"order_id": "A-17"})'),
        ("tool_result", '{"status": "shipped"}'),
        ("agent", "It shipped yesterday."),
    ]
    call_turn, result_turn = call["transcript"][1], call["transcript"][2]
    assert call_turn["data"].pop("span_id")  # the span that said it
    assert call_turn["data"] == {"id": ids["tool"], "name": "lookup_order", "arguments": {"order_id": "A-17"}}
    assert result_turn["data"].pop("span_id")  # the span that said it
    assert result_turn["data"] == {"id": ids["tool"], "name": "lookup_order", "result": '{"status": "shipped"}', "is_error": False}
    assert [t["start_time"] for t in call["transcript"]] == [0.0, 0.7, 1.0, 1.8]  # seconds from the first span
    assert call["duration_s"] == 1.8 and call["call_started_at"].startswith(time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(T0 // 10**9)))
    assert call["latency"] == {"source": "otel", "unanswered_turns": 0, "turn_ms": [1800], "avg_ms": 1800, "p50_ms": 1800, "p95_ms": 1800, "max_ms": 1800}
    meta = call["metadata"]
    assert meta["trace_count"] == 1 and meta["span_count"] == 4 and meta["models"] == ["gpt-4o-mini"]
    assert (meta["prompt_tokens"], meta["completion_tokens"], meta["total_tokens"]) == (300, 55, 355)
    assert meta["user_id"] == "user-7" and meta["channel"] == "chat" and meta["tags"] == ["otel-test", "vip"]

    # scored by the project's code-based metrics once the debounce has passed
    done = scored(client, call["id"])
    scores = {s["metric_name"]: s for s in done["scores"]}
    assert scores["Tool Calls Succeeded"]["value"] is True
    assert scores["Agent Response Latency"]["value"] == 1800 and "otel" in scores["Agent Response Latency"]["explanation"]
    # a trace carries no end reason, so "Call Ended Cleanly" has nothing to judge
    assert scores["Call Ended Cleanly"]["status"] == "not_applicable" and scores["Call Ended Cleanly"]["passed"] is None


def otlp_json_value(v):
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}  # OTLP JSON writes 64-bit integers as strings
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, list):
        return {"arrayValue": {"values": [otlp_json_value(x) for x in v]}}
    if isinstance(v, dict):
        return {"kvlistValue": {"values": [{"key": k, "value": otlp_json_value(x)} for k, x in v.items()]}}
    return {"stringValue": v}


def json_span(trace, span_id, parent, name, start_ms, duration_ms, attrs, code=1):
    return {"traceId": trace, "spanId": span_id, "parentSpanId": parent, "name": name, "kind": 1,
            "startTimeUnixNano": str(T0 + start_ms * MS), "endTimeUnixNano": str(T0 + (start_ms + duration_ms) * MS),
            "attributes": [{"key": k, "value": otlp_json_value(v)} for k, v in attrs.items()], "status": {"code": code}}


def json_export(spans, service="otel-json-service"):
    return {"resourceSpans": [{"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": service}}]},
                               "scopeSpans": [{"scope": {"name": "test"}, "spans": spans}]}]}


def test_json_gen_ai_trace(client, key):
    """OTel GenAI attributes in the OTLP JSON encoding: the current message attributes on one span, the older indexed ones on the other."""
    session = f"genai-{hex_id(4)}"
    trace, root, chat1, tool, chat2 = hex_id(16), hex_id(8), hex_id(8), hex_id(8), hex_id(8)
    earlier = [{"role": "user", "parts": [{"type": "text", "content": "Hi"}]}, {"role": "assistant", "parts": [{"type": "text", "content": "Hello! How can I help?"}]}]
    spans = [
        json_span(trace, root, "", "invoke_agent travel", 0, 2500, {"gen_ai.operation.name": "invoke_agent", "gen_ai.conversation.id": session}),
        json_span(trace, chat1, root, "chat claude-sonnet", 100, 900, {
            "gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-sonnet", "gen_ai.usage.input_tokens": 50, "gen_ai.usage.output_tokens": 12,
            "gen_ai.input.messages": json.dumps([*earlier, {"role": "user", "parts": [{"type": "text", "content": "What is the weather in Oslo?"}]}]),
            "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts": [{"type": "tool_call", "id": "call_1", "name": "get_weather", "arguments": {"city": "Oslo"}}]}])}),
        json_span(trace, tool, root, "execute_tool get_weather", 1050, 400, {
            "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "get_weather", "gen_ai.tool.call.id": "call_1",
            "gen_ai.tool.call.arguments": '{"city": "Oslo"}', "gen_ai.tool.call.result": "4 degrees, light rain"}),
        json_span(trace, chat2, root, "chat claude-sonnet", 1500, 950, {
            "gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-sonnet", "gen_ai.usage.input_tokens": 80, "gen_ai.usage.output_tokens": 20,
            "gen_ai.prompt.0.role": "user", "gen_ai.prompt.0.content": "Hi", "gen_ai.prompt.1.role": "assistant", "gen_ai.prompt.1.content": "Hello! How can I help?",
            "gen_ai.prompt.2.role": "user", "gen_ai.prompt.2.content": "What is the weather in Oslo?",
            "gen_ai.completion.0.role": "assistant", "gen_ai.completion.0.content": "It is 4 degrees with light rain in Oslo."}),
    ]
    r = client.post("/v1/traces", json=json_export(spans), headers={"X-API-Key": key})
    assert r.status_code == 200 and r.json() == {"partialSuccess": {}}

    call = conversation(client, session)
    assert turns(call) == [
        ("caller", "What is the weather in Oslo?"),  # the last user message only, never the history
        ("tool_call", 'get_weather({"city": "Oslo"})'),
        ("tool_result", "4 degrees, light rain"),
        ("agent", "It is 4 degrees with light rain in Oslo."),
    ]
    assert call["transcript"][1]["data"].pop("span_id")  # the span that said it
    assert call["transcript"][1]["data"] == {"id": "call_1", "name": "get_weather", "arguments": {"city": "Oslo"}}
    meta = call["metadata"]
    assert meta["models"] == ["claude-sonnet"] and (meta["prompt_tokens"], meta["completion_tokens"], meta["total_tokens"]) == (130, 32, 162)
    assert call["latency"]["turn_ms"] == [2500]
    tree = client.get(f"/api/v1/calls/{call['id']}/spans").json()
    assert [s["kind"] for s in tree["spans"]] == ["AGENT", "LLM", "TOOL", "LLM"]
    assert tree["spans"][1]["model"] == "claude-sonnet" and tree["spans"][1]["total_tokens"] == 62


def test_a_model_span_inside_a_model_span_counts_once(client, key):
    """a wrapper's LLM span with the provider SDK's own LLM span nested inside is one model call. Totals count
    the outermost LLM span only; both stay in the tree. An LLM span under a TOOL span is a call of its own."""
    session = f"nested-llm-{hex_id(4)}"
    trace, root, outer, sdk, tool, inner = hex_id(16), hex_id(8), hex_id(8), hex_id(8), hex_id(8), hex_id(8)
    usage = {"gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-sonnet", "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 20}
    spans = [
        span(trace, root, "", "agent", 0, 2000, {"session.id": session, "openinference.span.kind": "AGENT", "input.value": "hi", "output.value": "hello"}),
        span(trace, outer, root, "chat claude-sonnet", 100, 900, usage),
        span(trace, sdk, outer, "anthropic.messages.create", 150, 800, usage),
        span(trace, tool, root, "tool summarise", 1000, 900, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "summarise"}),
        span(trace, inner, tool, "chat claude-haiku", 1100, 700, {**usage, "gen_ai.request.model": "claude-haiku", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5}),
    ]
    assert send(client, key, export(spans)).status_code == 200
    call = conversation(client, session)
    meta = call["metadata"]
    assert (meta["prompt_tokens"], meta["completion_tokens"], meta["total_tokens"]) == (110, 25, 135)
    tree = client.get(f"/api/v1/calls/{call['id']}/spans").json()
    assert [(s["kind"], s["depth"]) for s in tree["spans"]] == [("AGENT", 0), ("LLM", 1), ("LLM", 2), ("TOOL", 1), ("LLM", 2)]
    assert (tree["totals"]["llm_calls"], tree["totals"]["total_tokens"]) == (2, 135)
    scored(client, call["id"])  # no scoring task left running past the test


def test_json_ids_may_be_base64(client, key):
    trace, sid = secrets.token_bytes(16), secrets.token_bytes(8)
    one = json_span(base64.b64encode(trace).decode(), base64.b64encode(sid).decode(), "", "chat", 0, 100,
                    {"gen_ai.operation.name": "chat", "gen_ai.prompt.0.role": "user", "gen_ai.prompt.0.content": "ping", "gen_ai.completion.0.content": "pong"})
    one["status"] = {"code": "STATUS_CODE_ERROR", "message": "boom"}
    assert client.post("/v1/traces", json=json_export([one]), headers={"X-API-Key": key}).status_code == 200
    call = conversation(client, trace.hex())  # no session id: the trace id is the conversation
    assert turns(call) == [("caller", "ping"), ("agent", "pong")]
    only = client.get(f"/api/v1/calls/{call['id']}/spans").json()["spans"][0]
    assert (only["trace_id"], only["span_id"], only["status"], only["status_message"]) == (trace.hex(), sid.hex(), "error", "boom")


def test_json_with_an_unpaired_surrogate_is_stored(client, key):
    session = f"surrogate-{hex_id(4)}"
    body = json.dumps(json_export([json_span(hex_id(16), hex_id(8), "", "chat", 0, 100, {"session.id": session, "input.value": "hi \ud83d", "output.value": "hello"})]))
    assert "\\ud83d" in body  # sent as a JSON escape, which json.loads turns into a lone surrogate
    r = client.post("/v1/traces", content=body.encode(), headers={"X-API-Key": key, "Content-Type": "application/json"})
    assert r.status_code == 200, r.text
    assert turns(conversation(client, session)) == [("caller", "hi ?"), ("agent", "hello")]


def test_gzip_and_the_langfuse_path(client, key):
    session = f"gz-{hex_id(4)}"
    _, spans = openinference_exchange(session, "Is the store open?", "Yes, until 6pm.")
    r = send(client, key, export(spans), path="/api/public/otel/v1/traces", compress=True)
    assert r.status_code == 200, r.text
    assert conversation(client, session)["span_count"] == 4
    bad = client.post("/v1/traces", content=b"definitely not gzip", headers={"Content-Type": PROTO, "Content-Encoding": "gzip", "X-API-Key": key})
    assert bad.status_code == 400


def test_the_langfuse_path_answers_a_json_export_like_the_otlp_path(client, key):
    """Both paths are one function with a declaration of its own each; the second one is not in OpenAPI."""
    for path in ("/v1/traces", "/api/public/otel/v1/traces"):
        r = client.post(path, json=json_export([]), headers={"X-API-Key": key})
        assert r.status_code == 200 and r.json() == {"partialSuccess": {}}, path


@pytest.mark.parametrize("content_type, body, status", [
    (PROTO, b"\xff\xff\xff\xff not protobuf", 400),
    ("application/json", b"{not json", 400),
    ("application/json", b"[1, 2]", 400),
    ("application/json", json.dumps({"resourceSpans": "nope"}).encode(), 400),
    ("application/json", json.dumps(json_export([{"traceId": "zz", "spanId": "abc", "name": "x"}])).encode(), 400),
    ("application/json", json.dumps(json_export([{"traceId": "0" * 32, "spanId": "1" * 16, "name": "x"}])).encode(), 400),
    ("application/json", json.dumps(json_export([{"traceId": "a" * 32, "spanId": "1" * 16, "startTimeUnixNano": "soon"}])).encode(), 400),
    ("application/json", json.dumps(json_export([{"traceId": "a" * 32, "spanId": "1" * 16, "attributes": [{"value": {"stringValue": "keyless"}}]}])).encode(), 400),
    (PROTO, export([Span(trace_id=b"short", span_id=b"12345678", name="x")]).SerializeToString(), 400),
    ("text/plain", b"hello", 415),
])
def test_malformed_input_is_a_client_error(client, key, content_type, body, status):
    r = client.post("/v1/traces", content=body, headers={"Content-Type": content_type, "X-API-Key": key})
    assert r.status_code == status, r.text


def test_oversized_body_is_rejected(client, key, monkeypatch):
    monkeypatch.setattr(otel, "MAX_BODY_BYTES", 20_000)
    session = f"big-{hex_id(4)}"
    trace, sid = hex_id(16), hex_id(8)
    big = export([span(trace, sid, "", "chat", 0, 10, {"session.id": session, "input.value": "x" * 100_000})])
    assert send(client, key, big).status_code == 413
    squeezed = gzip.compress(big.SerializeToString())
    assert len(squeezed) < 20_000  # small on the wire, large once inflated
    assert send(client, key, big, compress=True).status_code == 413
    assert not [x for x in client.get("/api/v1/calls", params={"q": session}).json() if x["external_id"] == session]
    small = export([span(trace, sid, "", "chat", 0, 10, {"session.id": session, "input.value": "hello", "output.value": "hi"})])
    assert send(client, key, small).status_code == 200


def test_long_values_are_capped_in_attributes_but_not_in_the_transcript(client, key):
    session = f"long-{hex_id(4)}"
    question = "Please summarise this: " + "lorem ipsum " * 2000  # ~24k characters
    _, spans = openinference_exchange(session, question, "Here is the summary.")
    assert send(client, key, export(spans)).status_code == 200
    call = conversation(client, session)
    assert call["transcript"][0]["content"] == question
    tree = client.get(f"/api/v1/calls/{call['id']}/spans").json()
    for s in tree["spans"]:
        for name, value in s["attributes"].items():
            if isinstance(value, str) and not name.startswith("hyprel."):
                assert len(value) <= otel.MAX_ATTR_CHARS + 1, name


def test_two_traces_with_one_session_are_one_conversation(client, key):
    session = f"two-{hex_id(4)}"
    q1, a1, q2, a2 = "Where is my order A-17?", "It shipped yesterday.", "Can you send it to my office?", "Done, it now goes to your office."
    _, first = openinference_exchange(session, q1, a1)
    # the second trace starts ten seconds later and its LLM spans repeat the whole first exchange as history
    _, second = openinference_exchange(session, q2, a2, at_ms=10_000, history=[("user", q1), ("assistant", a1)], root_io=False)
    assert send(client, key, export(second)).status_code == 200  # the later trace happens to arrive first
    assert send(client, key, export(first)).status_code == 200

    call = conversation(client, session)
    assert [t for t in turns(call) if t[0] in ("caller", "agent")] == [("caller", q1), ("agent", a1), ("caller", q2), ("agent", a2)]
    assert [t["role"] for t in call["transcript"]] == ["caller", "tool_call", "tool_result", "agent"] * 2
    assert call["metadata"]["trace_count"] == 2 and call["metadata"]["span_count"] == 8 and call["span_count"] == 8
    assert call["latency"]["turn_ms"] == [1800, 1800] and call["duration_s"] == 11.8
    assert call["transcript"][4]["start_time"] == 10.0 and call["transcript"][7]["start_time"] == 11.8


def test_resending_a_batch_changes_nothing(client, key):
    session = f"again-{hex_id(4)}"
    _, spans = openinference_exchange(session, "Do you ship to Norway?", "Yes, we do.")
    assert send(client, key, export(spans)).status_code == 200
    before = conversation(client, session)
    for _ in range(2):
        assert send(client, key, export(spans)).status_code == 200
    after = conversation(client, session)
    assert after["id"] == before["id"] and after["span_count"] == 4
    assert after["transcript"] == before["transcript"] and after["metadata"] == before["metadata"]
    assert client.get(f"/api/v1/calls/{after['id']}/spans").json()["totals"]["spans"] == 4


def test_a_session_id_that_arrives_late_moves_the_trace(client, key):
    """Children exported before their root, and only the root knows the session: the batches still converge."""
    session = f"late-{hex_id(4)}"
    ids, spans = openinference_exchange(session, "What is your return policy?", "30 days, no questions asked.", session_on_root_only=True)
    root, children = spans[0], spans[1:]
    assert send(client, key, export(children)).status_code == 200
    orphan = conversation(client, ids["trace"])  # filed under the trace id for now
    assert orphan["span_count"] == 3 and turns(orphan)[0] == ("caller", "What is your return policy?")
    scored(client, orphan["id"])  # else its scoring can still be writing when the next batch deletes it
    assert send(client, key, export([root])).status_code == 200
    call = conversation(client, session)
    assert call["span_count"] == 4 and [t["role"] for t in call["transcript"]] == ["caller", "tool_call", "tool_result", "agent"]
    assert client.get(f"/api/v1/calls/{orphan['id']}").status_code == 404
    assert not [x for x in client.get("/api/v1/calls", params={"q": ids["trace"]}).json() if x["external_id"] == ids["trace"]]


def test_failed_tool_span_fails_the_tool_metric(client, key):
    session = f"err-{hex_id(4)}"
    _, spans = openinference_exchange(session, "Where is my order?", "Sorry, I could not look that up.", tool_error="upstream timeout")
    assert send(client, key, export(spans)).status_code == 200
    call = scored(client, conversation(client, session)["id"])
    assert call["transcript"][2]["data"]["is_error"] is True
    assert {s["metric_name"]: s for s in call["scores"]}["Tool Calls Succeeded"]["value"] is False
    totals = client.get(f"/api/v1/calls/{call['id']}/spans").json()["totals"]
    assert totals["errors"] == 1


@pytest.mark.alone
def test_scoring_waits_for_the_conversation_to_go_quiet(client, key, monkeypatch):
    runs = []
    real = scoring._score_and_alert

    async def counting(call_id):
        runs.append(call_id)
        await real(call_id)

    monkeypatch.setattr(scoring, "_score_and_alert", counting)
    monkeypatch.setattr(settings, "otel_score_delay_s", 0.6)
    session = f"quiet-{hex_id(4)}"
    _, first = openinference_exchange(session, "Hello?", "Hi, how can I help?")
    _, second = openinference_exchange(session, "Are you open today?", "Yes, until 6pm.", at_ms=5000)
    assert send(client, key, export(first)).status_code == 200
    assert send(client, key, export(second)).status_code == 200  # restarts the wait
    call = conversation(client, session)
    assert call["status"] == "received" and call["scores"] == [] and runs == []
    done = scored(client, call["id"])
    assert runs == [call["id"]]  # one scoring run, over both exchanges
    assert "over 2 turns" in {s["metric_name"]: s for s in done["scores"]}["Agent Response Latency"]["explanation"]


def test_agent_resolution(client, key):
    named = client.post("/api/v1/agents", json={"name": "Otel Concierge", "provider": "vapi", "description": "MOCK"}).json()
    other = client.post("/api/v1/agents", json={"name": "Otel Night Desk", "provider": "vapi", "description": "MOCK"}).json()

    def agent_of(service, attrs=None, **kwargs):
        session = f"agent-{hex_id(4)}"
        one = span(hex_id(16), hex_id(8), "", "agent", 0, 100, {"session.id": session, "input.value": "hi", "output.value": "hello", **(attrs or {})})
        assert send(client, key, export([one], service=service), **kwargs).status_code == 200
        return conversation(client, session)["agent_id"]

    assert agent_of("otel concierge") == named["id"]  # resource service.name, case-insensitively
    assert agent_of("some-unknown-service") is None  # and no agent is created for it
    assert agent_of("otel concierge", {"hyprel.agent_id": str(other["id"])}) == other["id"]  # an attribute beats the service name
    assert agent_of("otel concierge", {"agent.id": other["id"]}) == other["id"]
    assert agent_of("otel concierge", {"hyprel.agent_id": str(other["id"])}, params={"agent_id": named["id"]}) == named["id"]  # the query beats both
    assert agent_of("whatever", headers={"X-Agent-Id": str(other["id"])}) == other["id"]
    assert agent_of("otel concierge", params={"agent_id": "987654"}) == named["id"]  # an unknown reference falls through
    assert len([a for a in client.get("/api/v1/agents").json() if a["name"].startswith("Otel ")]) == 2


def test_authentication(client, key):
    session = f"auth-{hex_id(4)}"
    _, spans = openinference_exchange(session, "Hi", "Hello")
    body = export(spans)
    no_key = {"X-API-Key": "", "cookie": ""}  # neither a key nor the signed-in session
    assert send(client, key, body, headers=no_key).status_code == 401
    for path in ("/v1/traces", "/api/public/otel/v1/traces"):
        assert client.post(path, json=json_export([]), headers=no_key).status_code == 401
    assert send(client, "cb_not-a-key", body).status_code == 401
    assert send(client, key, body, headers={**no_key, "Authorization": "Bearer cb_not-a-key"}).status_code == 401
    wrong = base64.b64encode(b"pk-lf-public:cb_not-a-key").decode()
    assert send(client, key, body, headers={**no_key, "Authorization": f"Basic {wrong}"}).status_code == 401
    assert send(client, key, body, headers={**no_key, "Authorization": "Basic !!!not-base64!!!"}).status_code == 401
    as_username = base64.b64encode(f"{key}:".encode()).decode()  # the key must be the password
    assert send(client, key, body, headers={**no_key, "Authorization": f"Basic {as_username}"}).status_code == 401
    assert not [x for x in client.get("/api/v1/calls", params={"q": session}).json() if x["external_id"] == session]

    # Langfuse exporters: Basic public:secret, the secret being the API key
    basic = base64.b64encode(f"pk-lf-public:{key}".encode()).decode()
    assert send(client, key, body, headers={**no_key, "Authorization": f"Basic {basic}"}).status_code == 200
    assert send(client, key, body, headers={**no_key, "Authorization": f"Bearer {key}"}).status_code == 200
    assert conversation(client, session)["span_count"] == 4
    # the wider key handling is for the exporter endpoints only
    assert client.get("/api/v1/calls", headers={**no_key, "Authorization": f"Basic {basic}"}).status_code == 401
    assert client.get("/api/v1/calls", headers={**no_key, "Authorization": f"Bearer {key}"}).status_code == 401


def test_another_project_cannot_read_or_overwrite_spans(client, key):
    from app.db import session_scope
    from app.models import ApiKey, Project
    from app.security import hash_token

    their_key = "cb_" + secrets.token_urlsafe(24)
    with session_scope() as db:
        theirs = Project(name="Someone else (otel)", settings={})
        db.add(theirs)
        db.flush()
        db.add(ApiKey(project_id=theirs.id, name="theirs", prefix=their_key[:7], key_hash=hash_token(their_key), scope="admin"))
        their_project = theirs.id

    session = f"tenant-{hex_id(4)}"
    ids, spans = openinference_exchange(session, "What is my balance?", "It is 12 euros.")
    assert send(client, key, export(spans)).status_code == 200
    mine = conversation(client, session)
    as_them = {"X-API-Key": their_key}
    assert client.get(f"/api/v1/calls/{mine['id']}/spans", headers=as_them).status_code == 404
    assert client.get(f"/api/v1/calls/{mine['id']}", headers=as_them).status_code == 404

    # the same trace, span and session ids sent with the other project's key land in that project, not in ours
    intruder = export([span(ids["trace"], ids["root"], "", "support_agent", 0, 50, {"session.id": session, "input.value": "overwritten?", "output.value": "overwritten!"})])
    assert send(client, their_key, intruder).status_code == 200
    assert conversation(client, session)["transcript"] == mine["transcript"]
    assert client.get(f"/api/v1/calls/{mine['id']}/spans").json()["totals"]["spans"] == 4
    listed = client.get("/api/v1/calls", params={"q": session}, headers=as_them).json()
    assert len(listed) == 1 and listed[0]["id"] != mine["id"]
    their_spans = client.get(f"/api/v1/calls/{listed[0]['id']}/spans", headers=as_them).json()["spans"]
    assert [s["input"] for s in their_spans] == ["overwritten?"]
    assert client.get(f"/api/v1/calls/{listed[0]['id']}/spans").status_code == 404  # and we cannot read theirs

    from app.models import Span as SpanRow
    from sqlalchemy import select
    with session_scope() as db:
        rows = db.scalars(select(SpanRow).where(SpanRow.trace_id == ids["trace"])).all()
        assert sorted(r.project_id == their_project for r in rows) == [False, False, False, False, True]


def test_spans_endpoint_shape_and_order(client, key):
    session = f"tree-{hex_id(4)}"
    one, first = openinference_exchange(session, "Question one", "Answer one")
    two, second = openinference_exchange(session, "Question two", "Answer two", at_ms=4000, tool_error="no such order")
    nested = hex_id(8)  # a retriever call made from inside the tool
    second.append(span(two["trace"], nested, two["tool"], "search_index", 4750, 100, {"openinference.span.kind": "RETRIEVER"}))
    assert send(client, key, export(second + first)).status_code == 200
    call = conversation(client, session)
    body = client.get(f"/api/v1/calls/{call['id']}/spans").json()

    assert set(body) == {"spans", "traces", "totals"}
    assert set(body["spans"][0]) == {"id", "trace_id", "span_id", "parent_span_id", "name", "kind", "start_ms", "duration_ms", "status", "status_message", "model",
                                     "input", "output", "prompt_tokens", "completion_tokens", "total_tokens", "attributes", "depth"}
    # trace by trace, depth-first, siblings by start time
    assert [s["span_id"] for s in body["spans"]] == [one["root"], one["llm1"], one["tool"], one["llm2"], two["root"], two["llm1"], two["tool"], nested, two["llm2"]]
    assert [s["depth"] for s in body["spans"]] == [0, 1, 1, 1, 0, 1, 1, 2, 1]
    assert [s["start_ms"] for s in body["spans"]] == [0, 50, 700, 1050, 4000, 4050, 4700, 4750, 5050]
    root, llm, tool = body["spans"][0], body["spans"][1], body["spans"][6]
    assert (root["kind"], root["parent_span_id"], root["duration_ms"], root["status"], root["input"], root["output"]) == ("AGENT", "", 1800, "ok", "Question one", "Answer one")
    assert (llm["kind"], llm["model"], llm["prompt_tokens"], llm["completion_tokens"], llm["total_tokens"]) == ("LLM", "gpt-4o-mini", 120, 15, 135)
    assert json.loads(llm["input"])[-1] == {"role": "user", "content": "Question one"}
    assert (tool["kind"], tool["status"], tool["status_message"], tool["input"]) == ("TOOL", "error", "no such order", '{"order_id": "A-17"}')
    assert root["attributes"]["session.id"] == session and root["attributes"]["resource.service.name"] == "otel-test-service"

    assert body["traces"] == [
        {"trace_id": one["trace"], "start_ms": 0, "duration_ms": 1800, "span_count": 4, "error_count": 0},
        {"trace_id": two["trace"], "start_ms": 4000, "duration_ms": 1800, "span_count": 5, "error_count": 1},
    ]
    assert body["totals"] == {"spans": 9, "traces": 2, "llm_calls": 4, "tool_calls": 2, "errors": 1, "prompt_tokens": 600, "completion_tokens": 110, "total_tokens": 710}

    # a call that did not come from spans answers with an empty tree and span_count 0
    plain = client.post("/api/v1/calls/add", data={"external_id": f"plain-{hex_id(4)}", "transcript": "Agent: Hello\nCaller: Hi", "evaluate": "false"}).json()
    assert client.get(f"/api/v1/calls/{plain['id']}").json()["span_count"] == 0
    assert client.get(f"/api/v1/calls/{plain['id']}/spans").json() == {"spans": [], "traces": [], "totals": {
        "spans": 0, "traces": 0, "llm_calls": 0, "tool_calls": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
    # deleting the conversation takes its spans with it (once scored, so no scoring task writes to a deleted call)
    scored(client, call["id"])
    assert client.delete(f"/api/v1/calls/{call['id']}").json() == {"ok": True}
    assert client.get(f"/api/v1/calls/{call['id']}/spans").status_code == 404
    assert send(client, key, export(first)).status_code == 200  # the same spans sent again are answered
    assert not [c for c in client.get("/api/v1/calls", params={"q": session}).json() if c["external_id"] == session]  # and do not bring it back


class ToTestClient(requests.adapters.BaseAdapter):
    """Lets the SDK's requests-based exporter talk to the app under test without opening a socket."""

    def __init__(self, client):
        super().__init__()
        self.client, self.sent = client, []

    def send(self, request, **kwargs):
        url = urlsplit(request.url)
        self.sent.append(dict(request.headers))
        r = self.client.post(url.path + (f"?{url.query}" if url.query else ""), content=request.body, headers=dict(request.headers))
        out = requests.Response()
        out.status_code, out._content, out.url, out.request = r.status_code, r.content, request.url, request
        out.headers.update(r.headers)
        return out

    def close(self):
        pass


def test_stock_sdk_exporter_end_to_end(client, key):
    """The real OpenTelemetry SDK and OTLP/HTTP exporter, gzip on, one request per span with roots arriving last."""
    from opentelemetry.exporter.otlp.proto.http import Compression
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    spec = importlib.util.spec_from_file_location("send_trace_example", Path(__file__).parents[1] / "scripts" / "send_trace_example.py")
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    adapter = ToTestClient(client)
    http = requests.Session()
    http.mount("http://testserver", adapter)
    exporter = example.Checked(OTLPSpanExporter(endpoint="http://testserver/v1/traces", headers={"x-api-key": key}, session=http, compression=Compression.Gzip))
    session = example.emit_conversation(exporter, service_name="sdk-example", batch=False)

    assert exporter.ok and len(adapter.sent) == 8
    sent = {k.lower(): v for k, v in adapter.sent[0].items()}
    assert sent["content-type"] == PROTO and sent["content-encoding"] == "gzip"
    call = conversation(client, session)
    assert call["span_count"] == 8 and call["metadata"]["trace_count"] == 2
    assert [t["role"] for t in call["transcript"]] == ["caller", "tool_call", "tool_result", "agent"] * 2
    assert [t["content"] for t in call["transcript"] if t["role"] == "caller"] == [e[0] for e in example.EXCHANGES]
    assert [t["content"] for t in call["transcript"] if t["role"] == "agent"] == [e[4] for e in example.EXCHANGES]
    assert call["transcript"][1]["data"].pop("span_id")  # the span that said it
    assert call["transcript"][1]["data"] == {"id": "call_lookup_order", "name": "lookup_order", "arguments": {"order_id": "A-17"}}
    assert call["latency"]["turn_ms"] == [1800, 1800] and call["metadata"]["models"] == ["gpt-4o-mini"]
    assert call["metadata"]["channel"] == "chat" and call["metadata"]["tags"] == ["example"] and call["metadata"]["user_id"] == "customer-42"
    tree = client.get(f"/api/v1/calls/{call['id']}/spans").json()
    assert [s["kind"] for s in tree["spans"]] == ["AGENT", "LLM", "TOOL", "LLM"] * 2 and [s["depth"] for s in tree["spans"]] == [0, 1, 1, 1] * 2
    assert tree["spans"][0]["attributes"]["resource.telemetry.sdk.name"] == "opentelemetry"

    # the default batching processor sends everything in one request
    batched = example.emit_conversation(example.Checked(OTLPSpanExporter(endpoint="http://testserver/v1/traces", headers={"x-api-key": key}, session=http)))
    assert len(adapter.sent) == 9 and conversation(client, batched)["span_count"] == 8
    assert scored(client, call["id"])["status"] == "completed"


def _mk(span_id, parent, kind, tokens=None, trace="t" * 32):
    """A stored span for the pure counting helpers; ``tokens`` = (prompt, completion) or None for no usage."""
    from app.models import Span as Row
    prompt, completion = tokens if tokens else (None, None)
    return Row(trace_id=trace, span_id=span_id, parent_span_id=parent, kind=kind, prompt_tokens=prompt,
               completion_tokens=completion, total_tokens=prompt + completion if tokens else None)


def test_a_wrapper_without_usage_takes_its_nested_calls_tokens():
    """our ``chat`` span from chat_json has no usage; the SDK's nested span has it. One call, its
    tokens taken from the nearest nested spans that have usage, never twice."""
    spans = [_mk("r", "", "AGENT"), _mk("a", "r", "LLM"), _mk("b", "a", "LLM", (100, 20))]
    assert len(trace_spans.model_calls(spans)) == 1
    assert trace_spans._tokens(spans) == {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    # usage on the wrapper wins; the nested span's copy is not added again
    spans = [_mk("r", "", "AGENT"), _mk("a", "r", "LLM", (100, 20)), _mk("b", "a", "LLM", (100, 20))]
    assert trace_spans._tokens(spans)["total_tokens"] == 120
    # a wrapper without usage over two retried requests with usage: both requests' tokens, one call
    spans = [_mk("r", "", "AGENT"), _mk("a", "r", "LLM"), _mk("b", "a", "LLM", (100, 20)), _mk("c", "a", "LLM", (100, 25)),
             _mk("d", "c", "LLM", (100, 25))]
    assert (len(trace_spans.model_calls(spans)), trace_spans._tokens(spans)["total_tokens"]) == (1, 245)


def test_a_plain_span_between_two_model_spans_does_not_make_two_calls():
    """A retry or HTTP span between a wrapper's LLM span and the SDK's is skipped over; a TOOL span is not."""
    spans = [_mk("r", "", "AGENT"), _mk("a", "r", "LLM", (80, 20)), _mk("h", "a", "OTHER"), _mk("b", "h", "LLM", (80, 20)),
             _mk("c", "b", "CHAIN"), _mk("d", "c", "LLM", (80, 20))]
    assert [s.span_id for s in trace_spans.model_calls(spans)] == ["a"] and trace_spans._tokens(spans)["total_tokens"] == 100
    spans = [_mk("r", "", "AGENT"), _mk("a", "r", "LLM"), _mk("h", "a", "OTHER"), _mk("b", "h", "LLM", (80, 20))]
    assert (len(trace_spans.model_calls(spans)), trace_spans._tokens(spans)["total_tokens"]) == (1, 100)
    spans = [_mk("r", "", "AGENT"), _mk("a", "r", "LLM", (80, 20)), _mk("t", "a", "TOOL"), _mk("b", "t", "LLM", (5, 5))]
    assert (len(trace_spans.model_calls(spans)), trace_spans._tokens(spans)["total_tokens"]) == (2, 110)
    # a parent cycle never hangs the count
    spans = [_mk("a", "b", "LLM", (1, 1)), _mk("b", "a", "LLM", (1, 1))]
    assert len(trace_spans.model_calls(spans)) <= 2


def test_counting_a_deep_chain_of_model_spans_is_fast():
    """Spans come from customers: a 5,000-deep chain of LLM spans must not tie up a worker (linear, no recursion)."""
    spans = [_mk("s0", "", "LLM")] + [_mk(f"s{i}", f"s{i - 1}", "LLM", (1, 0)) for i in range(1, 5000)]
    t0 = time.perf_counter()
    tokens, calls = trace_spans._tokens(spans), trace_spans.model_calls(spans)
    assert time.perf_counter() - t0 < 1
    assert [s.span_id for s in calls] == ["s0"] and tokens["total_tokens"] == 1  # only s1, the nearest with usage
