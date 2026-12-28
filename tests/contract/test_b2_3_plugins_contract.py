# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-3 (live connector plugins): the registry, the plugin interface and what `parse` promises (BUCKET2-CONTRACT.md
§3.2, §6.1, §6.3, §6.7 item 1). The HTTP invariants are in tests/contract/test_b2_3_intake_and_custom_contract.py.
Every conversation here is synthetic."""
import base64
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
from abc import ABC
from typing import get_args

import pytest
from test_b2_1_support import BACKEND, Tenant, client, conversation, turn  # noqa: F401

T0 = 1_700_000_000
STARTED = "2023-11-14T22:13:20Z"
SOURCES = {
    "vapi_report": "vapi",
    "vapi_call": "vapi",
    "elevenlabs_event": "elevenlabs",
    "elevenlabs_conversation": "elevenlabs",
    "bolna_execution": "bolna",
    "koreai_session": "koreai",
    "sarvam_event": "sarvam",
    "sarvam_interaction": "sarvam",
    "observe": "api",
    "calls_add": "api",
    "otlp_traces_json": "otel",
    "otlp_traces_protobuf": "otel",
}
ASKED = "Where is synthetic order 17?"
ANSWERED = "It shipped yesterday."


def vapi_messages(asked: str = ASKED, answered: str = ANSWERED, *, tool: str = "") -> list[dict]:
    """`tool`: "" for none, "call" for a call with no result, "result" for a call and its result."""
    said = [{"role": "user", "message": asked, "secondsFromStart": 0.0, "duration": 1000}]
    if tool:
        said.append({"role": "tool_calls", "secondsFromStart": 2.0,
                     "toolCalls": [{"id": "tc-1", "function": {"name": "lookup_order", "arguments": '{"order_id": "17"}'}}]})
    if tool == "result":
        said.append({"role": "tool_call_result", "toolCallId": "tc-1", "name": "lookup_order", "result": "shipped", "secondsFromStart": 3.0})
    return [*said, {"role": "bot", "message": answered, "secondsFromStart": 4.0, "duration": 1000}]


def vapi_call(call_id: str, messages: list[dict] | None = None, **fields) -> dict:
    call = {"id": call_id, "status": "ended", "startedAt": STARTED, "endedAt": "2023-11-14T22:13:30Z",
            "endedReason": "customer-ended-call", "artifact": {"messages": vapi_messages() if messages is None else messages}}
    return {**call, **fields}


def vapi_report(call_id: str, messages: list[dict] | None = None, **artifact) -> dict:
    made = vapi_call(call_id, messages)
    extra = {key: made.pop(key) for key in ("artifact", "endedReason", "startedAt", "endedAt")}
    extra["artifact"].update(artifact)
    return {"message": {"type": "end-of-call-report", "call": made, **extra}}


def elevenlabs_conversation(conversation_id: str) -> dict:
    return {"conversation_id": conversation_id, "agent_id": "agent_01contract", "status": "done",
            "transcript": [{"role": "user", "message": ASKED, "time_in_call_secs": 0}, {"role": "agent", "message": ANSWERED, "time_in_call_secs": 2}],
            "metadata": {"start_time_unix_secs": T0, "call_duration_secs": 10}}


def bolna_execution(execution_id: str, transcript: str = f"user: {ASKED}\nassistant: {ANSWERED}", **fields) -> dict:
    return {"id": execution_id, "status": "completed", "transcript": transcript, "conversation_duration": 10, "initiated_at": STARTED, **fields}


def koreai_session(session_id: str) -> dict:
    return {"session": {"id": session_id, "status": "completed", "createdAt": STARTED, "endedAt": "2023-11-14T22:13:30Z", "durationMs": 10000},
            "messages": [{"role": "user", "content": ASKED, "timestamp": STARTED}, {"role": "assistant", "content": ANSWERED, "timestamp": "2023-11-14T22:13:22Z"}]}


def sarvam_event(interaction_id: str) -> dict:
    return {"interaction_id": interaction_id, "app_id": "app-contract", "duration": 10, "start_datetime": STARTED,
            "interaction_transcript": [{"role": "user", "en_text": ASKED}, {"role": "agent", "en_text": ANSWERED}]}


def sarvam_interaction(interaction_id: str) -> dict:
    return {"interaction": {"interaction_id": interaction_id, "start_datetime": STARTED, "end_datetime": "2023-11-14T22:13:30Z", "duration_in_seconds": 10},
            "messages": [{"role": "user", "content": ASKED}, {"role": "assistant", "content": ANSWERED}]}


def observe_body(call_id: str, turns: list[dict] | None = None, **fields) -> dict:
    return {"call_id": call_id, "transcript_json": turns or [{"role": "user", "content": ASKED}, {"role": "assistant", "content": ANSWERED}], **fields}


def span(trace: str, span_id: str, parent: str, name: str, start_s: float, end_s: float, attrs: dict[str, str]) -> dict:
    return {"traceId": trace, "spanId": span_id, **({"parentSpanId": parent} if parent else {}), "name": name, "kind": 1,
            "startTimeUnixNano": str(T0 * 10**9 + int(start_s * 1e9)), "endTimeUnixNano": str(T0 * 10**9 + int(end_s * 1e9)),
            "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()], "status": {"code": 1}}


def otlp(spans: list[dict], resource: dict[str, str] | None = None) -> bytes:
    attrs = [{"key": k, "value": {"stringValue": v}} for k, v in {"service.name": "contract-agent", **(resource or {})}.items()]
    body = {"resourceSpans": [{"resource": {"attributes": attrs}, "scopeSpans": [{"scope": {"name": "contract"}, "spans": spans}]}]}
    return json.dumps(body).encode()


def exchange(session: str, trace: str, asked: str = ASKED, answered: str = ANSWERED) -> bytes:
    attrs = {"openinference.span.kind": "AGENT", "input.value": asked, "output.value": answered, **({"session.id": session} if session else {})}
    return otlp([span(trace, "1" * 16, "", "agent", 0, 5, attrs)])


def protobuf_of(body: bytes) -> bytes:
    from google.protobuf.json_format import ParseDict
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    doc = json.loads(body)
    for group in doc["resourceSpans"]:
        for scope in group["scopeSpans"]:
            for item in scope["spans"]:
                for key in ("traceId", "spanId", "parentSpanId"):
                    if key in item:
                        item[key] = base64.b64encode(bytes.fromhex(item[key])).decode()
    return ParseDict(doc, ExportTraceServiceRequest()).SerializeToString()


TRACE = "ab" * 16
REF = "plugin-fixture-1"


def fixture_bytes(name: str) -> bytes:
    """The stored payload of every format but calls_add, whose shape only the route that saves it knows."""
    if name == "otlp_traces_json":
        return exchange(REF, TRACE)
    if name == "otlp_traces_protobuf":
        return protobuf_of(exchange(REF, TRACE))
    made = {
        "vapi_report": vapi_report(REF),
        "vapi_call": vapi_call(REF),
        "elevenlabs_event": {"type": "post_call_transcription", "data": elevenlabs_conversation(REF)},
        "elevenlabs_conversation": elevenlabs_conversation(REF),
        "bolna_execution": bolna_execution(REF),
        "koreai_session": koreai_session(REF),
        "sarvam_event": sarvam_event(REF),
        "sarvam_interaction": sarvam_interaction(REF),
        "observe": observe_body(REF),
    }[name]
    return json.dumps(made).encode()


def saved_payloads(project_id: int, format: str) -> list:
    """(row, body) of every payload saved for this project in this format, oldest first; body None when not saved."""
    from app import raw_payloads
    from app.db import session_scope
    from app.models import RawPayload
    from sqlalchemy import select

    with session_scope() as db:
        rows = db.scalars(select(RawPayload).where(RawPayload.project_id == project_id, RawPayload.format == format).order_by(RawPayload.id)).all()
        made = [(row, raw_payloads.load(row) if row.uri else None) for row in rows]
        db.expunge_all()
        return made


@pytest.fixture()
def calls_add_payload(client, monkeypatch):
    """What `POST /calls/add` saved for one conversation, with masking off."""
    from app.config import settings

    monkeypatch.setattr(settings, "pii_masking", False)
    tenant = Tenant(client)
    tenant.added([{"role": "user", "content": ASKED}, {"role": "assistant", "content": ANSWERED}], REF, evaluate=False)
    [(_, body)] = saved_payloads(tenant.project_id, "calls_add")
    assert body, "calls_add saved no payload body"
    return body


def config():
    from app.connectors.base import SourceConfig

    return SourceConfig()


def parsed(name: str, raw: bytes):
    from app.connectors import registry

    return registry.get(name).parse(raw, config())


def turns_of(conv) -> list[tuple[str, str]]:
    return [(s.role, s.content) for s in conv.steps if s.kind == "turn"]


def test_the_registry_has_exactly_the_twelve_formats():
    from app.connectors import registry
    from app.connectors.base import ConnectorPlugin
    from app.evalcore.schema import Capability

    assert set(registry.PLUGINS) == set(SOURCES)
    for name, plugin in registry.PLUGINS.items():
        assert isinstance(plugin, ConnectorPlugin), name
        assert registry.get(name) is plugin
        assert (plugin.name, plugin.source) == (name, SOURCES[name])
        assert isinstance(plugin.declares, frozenset) and plugin.declares <= set(get_args(Capability)), name
        assert "turn_text" in plugin.declares, name


def test_the_plugin_base_is_an_abc_that_needs_refs_and_parse():
    from app.connectors.base import ConnectorPlugin

    assert issubclass(ConnectorPlugin, ABC)
    assert ConnectorPlugin.enriches_existing is False

    class NoParse(ConnectorPlugin):
        name = source = "incomplete"
        declares = frozenset()

        def refs(self, raw: bytes) -> list[str]:
            return []

    class NoRefs(ConnectorPlugin):
        name = source = "incomplete"
        declares = frozenset()

        def parse(self, raw, config):
            return None

    for incomplete in (NoParse, NoRefs):
        with pytest.raises(TypeError):
            incomplete()


def test_only_the_opentelemetry_plugins_enrich_existing_conversations():
    from app.connectors import registry

    enriching = {name for name, plugin in registry.PLUGINS.items() if plugin.enriches_existing}
    assert enriching == {"otlp_traces_json", "otlp_traces_protobuf"}


def test_payload_formats_is_deleted():
    assert not (BACKEND / "app" / "payload_formats.py").exists()
    assert importlib.util.find_spec("app.payload_formats") is None


def test_ingest_has_no_branch_on_a_source_name_and_no_dict_entrypoint():
    from app.services import ingest

    code = (BACKEND / "app" / "services" / "ingest.py").read_text()
    assert not re.findall(r"\bif (?:source|provider) ==", code)
    assert not hasattr(ingest, "ingest"), "the legacy dict entrypoint is still there"
    assert callable(ingest.ingest_canonical) and callable(ingest.replay_unstored)


def test_replay_unstored_is_also_reparse_s():
    from app import reparse
    from app.services import ingest

    assert reparse.replay_unstored is ingest.replay_unstored


def check_parse(name: str, raw: bytes):
    """§6.7 item 1: the same input gives the same result, twice."""
    from app.connectors import registry

    plugin = registry.get(name)
    first, second = plugin.parse(raw, config()), plugin.parse(raw, config())
    assert first.model_dump(mode="json") == second.model_dump(mode="json"), name
    assert not first.report.rejected, (name, first.report.rejected)
    [conv] = first.conversations
    assert conv.source_type == SOURCES[name]
    assert turns_of(conv) == [("user", ASKED), ("assistant", ANSWERED)], name
    refs = plugin.refs(raw)
    if name.startswith("otlp"):
        assert conv.external_id == REF and TRACE in refs, (conv.external_id, refs)
    else:
        assert conv.external_id == REF and REF in refs, (name, conv.external_id, refs)


def block_sockets(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("parse opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.mark.parametrize("name", [n for n in SOURCES if n != "calls_add"])
def test_01_each_stored_fixture_parses_twice_to_equal_results_without_a_network(name, monkeypatch):
    raw = fixture_bytes(name)
    block_sockets(monkeypatch)
    check_parse(name, raw)


def test_01_the_stored_calls_add_payload_parses_twice_to_equal_results(calls_add_payload, monkeypatch):
    block_sockets(monkeypatch)
    check_parse("calls_add", calls_add_payload)


CHILD = """
import base64, json, socket, sys

def refuse(*args, **kwargs):
    raise AssertionError("parse opened a network connection")

from app.connectors import registry
from app.connectors.base import SourceConfig

socket.socket.connect = socket.socket.connect_ex = refuse
socket.create_connection = socket.getaddrinfo = refuse
for name, payload in json.load(sys.stdin).items():
    raw = base64.b64decode(payload)
    plugin = registry.get(name)
    first, second = (plugin.parse(raw, SourceConfig()).model_dump(mode="json") for _ in range(2))
    assert first == second, name
    assert len(first["conversations"]) == 1, (name, first["report"])
assert not [m for m in sys.modules if m == "app.routers" or m.startswith("app.routers.")], "parse imported app.routers"
"""


def test_01_parse_needs_no_database_and_no_router(calls_add_payload):
    payloads = {name: fixture_bytes(name) for name in SOURCES if name != "calls_add"} | {"calls_add": calls_add_payload}
    env = {**os.environ, "DATABASE_URL": "postgresql+psycopg://nobody@127.0.0.1:1/absent_test", "CLICKHOUSE_URL": "http://127.0.0.1:1/absent_test"}
    ran = subprocess.run([sys.executable, "-c", CHILD], cwd=BACKEND, env=env, capture_output=True, text=True, timeout=120,
                         input=json.dumps({name: base64.b64encode(raw).decode() for name, raw in payloads.items()}))
    assert ran.returncode == 0, ran.stdout + ran.stderr


NO_ID = {
    "vapi_report": vapi_report(""),
    "vapi_call": vapi_call(""),
    "elevenlabs_conversation": elevenlabs_conversation(""),
    "bolna_execution": bolna_execution(""),
    "koreai_session": koreai_session(""),
    "sarvam_event": sarvam_event(""),
    "sarvam_interaction": sarvam_interaction(""),
    "observe": observe_body(""),
}


@pytest.mark.parametrize("name", NO_ID)
def test_an_empty_external_id_is_a_rejection(name):
    result = parsed(name, json.dumps(NO_ID[name]).encode())
    assert not result.conversations
    assert [r.reason_code for r in result.report.rejected] == ["missing_external_id"]
    assert ASKED not in result.report.rejected[0].detail


@pytest.mark.parametrize("speaker", ["Advisor", "Client"])
def test_an_unknown_speaker_is_a_rejection_that_quotes_nothing(speaker):
    marker = "SECRET-SYNTHETIC-WORDS"
    body = observe_body("unknown-1", [{"role": "assistant", "content": "How can I help?"}, {"role": speaker, "content": marker}])
    result = parsed("observe", json.dumps(body).encode())
    assert not result.conversations
    assert [r.reason_code for r in result.report.rejected] == ["unknown_role"]
    assert marker not in result.report.rejected[0].detail


def test_an_external_id_over_200_characters_is_an_invalid_conversation():
    result = parsed("observe", json.dumps(observe_body("x" * 201)).encode())
    assert not result.conversations
    assert [r.reason_code for r in result.report.rejected] == ["invalid_conversation"]
    assert ASKED not in result.report.rejected[0].detail


def test_observe_takes_human_agent_and_keeps_consecutive_turns():
    said = [("user", "one"), ("user", "two"), ("assistant", "three"), ("human_agent", "four"), ("human_agent", "five")]
    body = observe_body("five-1", [{"role": role, "content": content} for role, content in said])
    [conv] = parsed("observe", json.dumps(body).encode()).conversations
    assert turns_of(conv) == said


@pytest.mark.parametrize(("given", "stored"), [("uat", "uat"), ("banana", "unknown"), ("", "unknown")])
def test_observe_and_otlp_read_the_environment(given, stored):
    [conv] = parsed("observe", json.dumps(observe_body("env-1", environment=given)).encode()).conversations
    assert conv.environment == stored
    body = otlp([span(TRACE, "1" * 16, "", "agent", 0, 5, {"openinference.span.kind": "AGENT", "input.value": ASKED, "output.value": ANSWERED})],
                {"deployment.environment.name": given} if given else None)
    [traced] = parsed("otlp_traces_json", body).conversations
    assert traced.environment == stored


def test_otlp_without_a_session_id_falls_back_to_the_trace_id():
    [conv] = parsed("otlp_traces_json", exchange("", TRACE)).conversations
    assert (conv.external_id, conv.external_id_source) == (TRACE, "trace_fallback")


@pytest.mark.parametrize("name", [n for n in SOURCES if n not in ("calls_add", "otlp_traces_protobuf")])
def test_a_body_that_cannot_be_read_raises_payload_unreadable(name):
    from app.connectors.base import PayloadUnreadable

    with pytest.raises(PayloadUnreadable):
        parsed(name, b"\x00{not json")


def test_merge_without_times_keeps_the_stored_turns_and_says_unmergeable():
    from app.evalcore.merge import merge
    from app.evalcore.schema import ToolCall

    stored = conversation([turn(1, "user", ASKED), turn(2, "assistant", ANSWERED)], "m-1", source_type="vapi", capabilities=frozenset({"turn_text"}))
    incoming = conversation([ToolCall(idx=1, call_id="tc", name="lookup", start_ms=10)], "m-1", source_type="otel",
                            capabilities=frozenset({"tool_calls"}))
    merged, rejected = merge(stored, incoming, same_source=False)
    assert [r.reason_code for r in rejected] == ["unmergeable_steps"]
    assert turns_of(merged) == turns_of(stored)
    assert not [s for s in merged.steps if s.kind == "tool_call"]
