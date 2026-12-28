# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Reading OTLP trace exports: the bytes to raw spans, a span to its fields, and a conversation's spans to what was said.
Pure: no database, network, clock or web app.

Spans are read by their attribute conventions: OpenInference (`openinference.span.kind`, `llm.*`, `input.value`,
`tool.name`, `session.id`), OpenTelemetry GenAI (`gen_ai.*`), Langfuse (`langfuse.observation.*`), LiveKit Agents
(`lk.*`) and ElevenLabs (`elevenlabs.*`). A trace is one exchange (caller turn, tool calls, agent turn) unless its
turn spans carry several, or the message history of its model calls shows several; those are then read one by one.
"""
from __future__ import annotations

import base64
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional, TypedDict

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from ..enums import SpanStatus
from ..evalcore.schema import InternalNote
from ..latency import latency_stats
from ..models import Span, TranscriptTurn
from ..services import traces as trace_spans
from ..telemetry import MAX_IO_CHARS
from ..transcript import tool_call, tool_result

_NOTE = re.compile(r"(?i)(?:^|[._\-\s/:])(planner|router|reasoning|critic)(?:$|[._\-\s/:])")
_NODE_KEYS = ("gen_ai.agent.name", "agent.name", "langgraph_node", "graph.node.id", "metadata.langgraph_node")


MAX_ATTR_CHARS = 8000  # any one string inside `attributes`


MAX_ATTRS = 400  # attributes kept per span


MAX_ITEMS = 200  # entries kept per list or map inside an attribute


MAX_DEPTH = 6


MAX_METADATA_KEYS = 100


KINDS = {"LLM", "TOOL", "AGENT", "CHAIN", "RETRIEVER", "EMBEDDING", "GUARDRAIL", "EVALUATOR"}


SESSION_KEYS = ("session.id", "gen_ai.conversation.id", "langfuse.session.id", "hyprel.session_id", "elevenlabs.conversation_id")
AGENT_KEYS = ("hyprel.agent_id", "agent.id")


USER_KEYS = ("user.id", "langfuse.user.id", "hyprel.user_id", "enduser.id")


METADATA_PREFIXES = ("metadata.", "langfuse.trace.metadata.", "hyprel.metadata.")


TAG_KEYS = ("tag.tags", "langfuse.trace.tags")


# What the server read out of a span for the transcript, kept beside the sender's attributes: the last user
# message and the reply text. They are taken from the full payload at intake, before anything is truncated.
USER_TEXT, AGENT_TEXT = "hyprel.user_text", "hyprel.agent_text"
# from the span's message history: how many times the user had spoken, the words before their last ones once the agent
# had answered them, and whether the history had moved on past the last ones (an agent loop answering the same turn again)
USER_TURNS, PREVIOUS_USER_TEXT, CONTINUATION = "hyprel.user_turns", "hyprel.previous_user_text", "hyprel.continuation"
# the instructions the agent ran on, when a span states them
SYSTEM_PROMPT = "hyprel.system_prompt"

# Where each convention puts the same thing. The first one present wins. LiveKit renamed `lk.x` to `lk.pii.x` in 1.7.
_PLAIN_INPUT = ("input.value", "gen_ai.prompt", "langfuse.observation.input", "lk.pii.user_transcript", "lk.user_transcript",
                "lk.pii.user_input", "lk.user_input", "elevenlabs.user.text")
_PLAIN_OUTPUT = ("output.value", "gen_ai.completion", "langfuse.observation.output", "lk.pii.response.text", "lk.response.text",
                 "elevenlabs.agent.text", "lk.pii.input_text", "lk.input_text")
_TOOL_INPUT = ("input.value", "gen_ai.tool.call.arguments", "tool.parameters", "langfuse.observation.input",
               "lk.pii.function_tool.arguments", "lk.function_tool.arguments", "elevenlabs.tool.params")
_TOOL_OUTPUT = ("output.value", "gen_ai.tool.call.result", "langfuse.observation.output", "lk.pii.function_tool.output",
                "lk.function_tool.output", "elevenlabs.tool.result")
_TOOL_NAMES = ("tool.name", "gen_ai.tool.name", "lk.function_tool.name", "elevenlabs.tool.name")
_TOOL_IDS = ("tool_call.id", "gen_ai.tool.call.id", "tool.call.id", "lk.function_tool.id")
_SYSTEM_TEXT = ("gen_ai.system_instructions", "lk.pii.instructions", "lk.instructions")
_CHAT_CONTEXT = ("lk.pii.chat_ctx", "lk.chat_ctx")
_TURN_SPANS = ("lk.", "elevenlabs.")  # these frameworks record each utterance on a span of its own


_GENAI_OPERATIONS = {"chat": "LLM", "text_completion": "LLM", "generate_content": "LLM", "execute_tool": "TOOL",
                     "invoke_agent": "AGENT", "create_agent": "AGENT", "embeddings": "EMBEDDING"}


_OTHER_KINDS = {"generation": "LLM", "tool": "TOOL", "agent": "AGENT", "chain": "CHAIN", "workflow": "CHAIN", "task": "CHAIN",
                "retriever": "RETRIEVER", "embedding": "EMBEDDING", "guardrail": "GUARDRAIL", "evaluator": "EVALUATOR"}


_USER_ROLES = {"user", "human"}


_AGENT_ROLES = {"assistant", "ai", "model", "agent", ""}


class Malformed(ValueError):
    """The request body is not a readable OTLP trace export."""


@dataclass
class RawSpan:
    trace_id: str
    span_id: str
    parent_id: str
    name: str
    start_ns: int
    end_ns: int
    status: str
    status_message: str
    attrs: dict
    resource: dict


def _span(trace_id: str, span_id: str, parent_id: str, name: Any, start_ns: int, end_ns: int, status: str, message: Any, attrs: dict[str, Any], resource: dict[str, Any]) -> RawSpan:
    if not 0 <= start_ns < 2**63 or not 0 <= end_ns < 2**63:
        raise Malformed("a span has a timestamp out of range")
    return RawSpan(trace_id, span_id, parent_id, str(name or ""), start_ns, end_ns, status, str(message or ""), attrs, resource)


def _pb_value(v: Any, depth: int = 0) -> Any:
    which = v.WhichOneof("value")
    if which is None:
        return None
    if which == "array_value":
        return [] if depth >= MAX_DEPTH else [_pb_value(x, depth + 1) for x in v.array_value.values[-MAX_ITEMS:]]
    if which == "kvlist_value":
        return {} if depth >= MAX_DEPTH else {kv.key: _pb_value(kv.value, depth + 1) for kv in v.kvlist_value.values[-MAX_ITEMS:]}
    if which == "bytes_value":
        return f"<{len(v.bytes_value)} bytes>"
    return getattr(v, which)


def _from_protobuf(body: bytes) -> list[RawSpan]:
    request = ExportTraceServiceRequest()
    try:
        request.ParseFromString(body)
    except Exception as exc:  # DecodeError, or whatever the protobuf backend in use raises for bad bytes
        raise Malformed("the body is not an OTLP ExportTraceServiceRequest") from exc
    out = []
    for group in request.resource_spans:
        resource = {kv.key: _pb_value(kv.value) for kv in group.resource.attributes}
        for scope in group.scope_spans:
            for s in scope.spans:
                if len(s.trace_id) != 16 or len(s.span_id) != 8 or len(s.parent_span_id) not in (0, 8) or not any(s.trace_id) or not any(s.span_id):
                    raise Malformed("a span has an invalid trace id or span id")
                parent = s.parent_span_id.hex() if any(s.parent_span_id) else ""
                status = {1: SpanStatus.OK, 2: SpanStatus.ERROR}.get(s.status.code, SpanStatus.UNSET)
                out.append(_span(s.trace_id.hex(), s.span_id.hex(), parent, s.name, s.start_time_unix_nano, s.end_time_unix_nano,
                                 status, s.status.message, {kv.key: _pb_value(kv.value) for kv in s.attributes}, resource))
    return out


_CAMEL = re.compile(r"(?<=[a-z0-9])([A-Z])")


_HEX = re.compile(r"[0-9a-fA-F]+")


def _utf8(text: str) -> str:
    """JSON can carry an unpaired surrogate (a lone \\ud83d), which cannot be stored; protobuf strings cannot."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-8", "replace").decode("utf-8")


def _obj(value: Any, what: str) -> dict[str, Any]:
    """A JSON object with its keys in snake_case: OTLP JSON is camelCase, the proto field names are accepted too."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise Malformed(f"{what} must be an object")
    return {_CAMEL.sub(lambda m: "_" + m.group(1).lower(), k): v for k, v in value.items()}


def _arr(value: Any, what: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise Malformed(f"{what} must be an array")
    return value


def _int(value: Any, what: str) -> int:
    """OTLP JSON writes 64-bit integers as decimal strings; plain numbers are accepted as well."""
    if isinstance(value, bool) or not isinstance(value, (int, str, float)):
        raise Malformed(f"{what} must be an integer")
    try:
        if isinstance(value, float):
            if not value.is_integer():
                raise ValueError(value)
            return int(value)
        if isinstance(value, str) and len(value) > 40:
            raise ValueError("too long")
        return int(value)
    except (ValueError, OverflowError) as exc:
        raise Malformed(f"{what} must be an integer") from exc


def _json_id(value: Any, nbytes: int, what: str, required: bool = True) -> str:
    """Ids are hex in OTLP JSON; some senders emit the protobuf-JSON default, base64, instead."""
    if value in (None, ""):
        if required:
            raise Malformed(f"a span has no {what}")
        return ""
    if not isinstance(value, str):
        raise Malformed(f"{what} must be a string")
    value = value.strip()
    if len(value) == nbytes * 2 and _HEX.fullmatch(value):
        out = value.lower()
    else:
        try:
            raw = base64.b64decode(value + "=" * (-len(value) % 4), validate=True)
        except ValueError as exc:
            raise Malformed(f"{what} is neither hex nor base64") from exc
        if len(raw) != nbytes:
            raise Malformed(f"{what} has the wrong length")
        out = raw.hex()
    if not int(out, 16):
        if required:
            raise Malformed(f"{what} is all zeros")
        return ""
    return out


def _json_value(value: Any, depth: int = 0) -> Any:
    v = _obj(value, "an attribute value")
    if "string_value" in v:
        return _utf8(str(v["string_value"]))
    if "bool_value" in v:
        return v["bool_value"] is True or str(v["bool_value"]).lower() == "true"
    if "int_value" in v:
        return _int(v["int_value"], "intValue")
    if "double_value" in v:
        try:
            return float(v["double_value"])
        except (TypeError, ValueError) as exc:
            raise Malformed("doubleValue must be a number") from exc
    if "array_value" in v:
        items = _arr(_obj(v["array_value"], "arrayValue").get("values"), "arrayValue.values")
        return [] if depth >= MAX_DEPTH else [_json_value(x, depth + 1) for x in items[-MAX_ITEMS:]]
    if "kvlist_value" in v:
        items = _arr(_obj(v["kvlist_value"], "kvlistValue").get("values"), "kvlistValue.values")
        return {} if depth >= MAX_DEPTH else _json_attrs(items[-MAX_ITEMS:], depth + 1)
    if "bytes_value" in v:
        return "<bytes>"
    return None


def _json_attrs(items: Any, depth: int = 0) -> dict[str, Any]:
    out = {}
    for item in _arr(items, "attributes"):
        kv = _obj(item, "an attribute")
        if not isinstance(kv.get("key"), str):
            raise Malformed("an attribute has no key")
        out[_utf8(kv["key"])] = _json_value(kv.get("value"), depth)
    return out


def _json_status(code: Any) -> SpanStatus:
    if isinstance(code, str):
        return {"STATUS_CODE_OK": SpanStatus.OK, "STATUS_CODE_ERROR": SpanStatus.ERROR, "1": SpanStatus.OK, "2": SpanStatus.ERROR}.get(code.strip().upper(), SpanStatus.UNSET)
    return {1: SpanStatus.OK, 2: SpanStatus.ERROR}.get(code, SpanStatus.UNSET) if isinstance(code, int) and not isinstance(code, bool) else SpanStatus.UNSET


def _from_json(body: bytes) -> list[RawSpan]:
    try:
        doc = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise Malformed("the body is not valid JSON") from exc
    out = []
    for group in _arr(_obj(doc, "the body").get("resource_spans"), "resourceSpans"):
        group = _obj(group, "a resourceSpans entry")
        resource = _json_attrs(_obj(group.get("resource"), "resource").get("attributes"))
        for scope in _arr(group.get("scope_spans") or group.get("instrumentation_library_spans"), "scopeSpans"):
            for s in _arr(_obj(scope, "a scopeSpans entry").get("spans"), "spans"):
                s = _obj(s, "a span")
                status = _obj(s.get("status"), "status")
                out.append(_span(
                    _json_id(s.get("trace_id"), 16, "traceId"), _json_id(s.get("span_id"), 8, "spanId"),
                    _json_id(s.get("parent_span_id"), 8, "parentSpanId", required=False), _utf8(str(s.get("name") or "")),
                    _int(s.get("start_time_unix_nano") or 0, "startTimeUnixNano"), _int(s.get("end_time_unix_nano") or 0, "endTimeUnixNano"),
                    _json_status(status.get("code")), _utf8(str(status.get("message") or "")), _json_attrs(s.get("attributes")), resource,
                ))
    return out


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def bounded(value: Any, depth: int = 0) -> Any:
    """A JSON-safe copy with every string, list and map capped, so one span cannot store megabytes. A list or map over
    the cap keeps its last entries: in a conversation those are the newest."""
    if isinstance(value, str):
        return clip(value, MAX_ATTR_CHARS)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if -(2**63) <= value < 2**63 else str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if depth >= MAX_DEPTH:
        return None
    if isinstance(value, list):
        return [bounded(v, depth + 1) for v in value[-MAX_ITEMS:]]
    if isinstance(value, dict):
        return {str(k)[:200]: bounded(v, depth + 1) for k, v in list(value.items())[-MAX_ITEMS:]}
    return clip(str(value), MAX_ATTR_CHARS)


def _first(attrs: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if attrs.get(key) not in (None, ""):
            return attrs[key]
    return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _loads(value: Any) -> Any:
    """The parsed value when an attribute holds a JSON object or array (or already is one), else None."""
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            return None
    return None


def _count(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        n = int(float(value)) if isinstance(value, (float, str)) else int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if 0 <= n < 2**31 else None


def _kind(attrs: dict[str, Any]) -> str:
    kind = str(attrs.get("openinference.span.kind") or "").upper()
    if kind in KINDS:
        return kind
    kind = _GENAI_OPERATIONS.get(str(attrs.get("gen_ai.operation.name") or "").lower())
    if kind:
        return kind
    kind = _OTHER_KINDS.get(str(_first(attrs, "langfuse.observation.type", "traceloop.span.kind") or "").lower())
    if kind:
        return kind
    if _first(attrs, *_TOOL_NAMES) is not None:
        return "TOOL"
    if _first(attrs, "llm.model_name", "gen_ai.request.model", "gen_ai.response.model", "llm.token_count.total", "gen_ai.usage.input_tokens") is not None:
        return "LLM"
    return "OTHER"


def _part_text(content: Any) -> str:
    """The text of a chat message whose content is a string or a list of parts."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    bits = []
    for part in content:
        if isinstance(part, str):
            bits.append(part)
        elif isinstance(part, dict) and part.get("type", "text") in ("text", "input_text", "output_text"):
            piece = part.get("text") if isinstance(part.get("text"), str) else part.get("content")
            if isinstance(piece, str):
                bits.append(piece)
    return "\n".join(b for b in bits if b)


def _as_messages(value: Any) -> list[tuple[str, str]]:
    """[(role, text)] when the value is a list of chat messages in one of the common JSON shapes, else []."""
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]  # LangChain wraps a prompt batch in another list
    if not isinstance(value, list):
        return []
    out = []
    for m in value:
        if not isinstance(m, dict):
            return []
        for wrapper in ("message", "kwargs"):  # OpenInference nests under "message", serialised LangChain under "kwargs"
            if isinstance(m.get(wrapper), dict):
                m = m[wrapper]
        role = m.get("role") or m.get("type")
        if isinstance(role, str):
            out.append((role.lower(), _part_text(m.get("content")) or _part_text(m.get("parts"))))
    return out


def _messages_in(doc: Any) -> list[tuple[str, str]]:
    """Chat messages inside a parsed input.value / output.value: a bare list, or under a well-known key."""
    if isinstance(doc, list):
        return _as_messages(doc)
    if isinstance(doc, dict):
        for key in ("messages", "input", "inputs", "output", "outputs"):
            inner = doc.get(key)
            found = _as_messages(inner.get("messages") if isinstance(inner, dict) else inner)
            if found:
                return found
    return []


_OI_INPUT = re.compile(r"llm\.input_messages\.(\d+)\.message\.(role|content|contents\.(\d+)\.message_content\.text)$")


_OI_OUTPUT = re.compile(r"llm\.output_messages\.(\d+)\.message\.(role|content|contents\.(\d+)\.message_content\.text)$")


_GENAI_PROMPT = re.compile(r"gen_ai\.prompt\.(\d+)\.(role|content)$")


_GENAI_COMPLETION = re.compile(r"gen_ai\.completion\.(\d+)\.(role|content)$")


def _flat_messages(attrs: dict[str, Any], pattern: re.Pattern[str]) -> list[tuple[str, str]]:
    """Messages spread over indexed attributes: llm.input_messages.N.message.role / .content and the like."""
    rows: dict[int, dict] = {}
    for key, value in attrs.items():
        m = pattern.match(key)
        if not m or not isinstance(value, str):
            continue
        row = rows.setdefault(int(m.group(1)), {"role": "", "text": {}})
        if m.group(2) == "role":
            row["role"] = value.lower()
        else:
            row["text"][-1 if m.group(2) == "content" else int(m.group(3))] = value
    return [(rows[i]["role"], "\n".join(t for _, t in sorted(rows[i]["text"].items()) if t)) for i in sorted(rows)]


def _input_messages(attrs: dict[str, Any]) -> list[tuple[str, str]]:
    context = _loads(_first(attrs, *_CHAT_CONTEXT))
    return (_flat_messages(attrs, _OI_INPUT) or _as_messages(_loads(attrs.get("gen_ai.input.messages")))
            or _flat_messages(attrs, _GENAI_PROMPT) or _messages_in(_loads(attrs.get("input.value")))
            or _messages_in(_loads(attrs.get("langfuse.observation.input")))
            or _as_messages(context.get("items") if isinstance(context, dict) else context))


def _history(messages: list[tuple[str, str]]) -> tuple[int, str, bool]:
    """(how often the user had spoken, what they said the time before if the agent replied to it, whether anything but a
    system message follows the last time)."""
    spoke = [i for i, (role, text) in enumerate(messages) if role in _USER_ROLES and text.strip()]
    if not spoke:
        return 0, "", False
    answered = len(spoke) > 1 and any(role in _AGENT_ROLES and text.strip() for role, text in messages[spoke[-2] + 1:spoke[-1]])
    return len(spoke), messages[spoke[-2]][1] if answered else "", any(role != "system" for role, _ in messages[spoke[-1] + 1:])


def _system_text(attrs: dict[str, Any]) -> str:
    value = _first(attrs, *_SYSTEM_TEXT)
    parts = _loads(value)
    return _part_text(parts if isinstance(parts, list) else value)


def _user_text(attrs: dict[str, Any]) -> str:
    """What the user said last, as far as this span knows. Earlier messages are history, never repeated."""
    messages = _input_messages(attrs)
    if messages:
        return next((text for role, text in reversed(messages) if role in _USER_ROLES and text.strip()), "")
    raw = _first(attrs, *_PLAIN_INPUT)
    doc = _loads(raw)
    if isinstance(doc, dict):
        return next((doc[k] for k in ("input", "question", "query", "prompt", "text", "message", "content") if isinstance(doc.get(k), str) and doc[k].strip()), "")
    return raw if isinstance(raw, str) and doc is None else ""


def _agent_text(attrs: dict[str, Any]) -> str:
    """The reply text this span produced, if it produced one (an LLM span that only calls a tool has none)."""
    messages = (_flat_messages(attrs, _OI_OUTPUT) or _as_messages(_loads(attrs.get("gen_ai.output.messages")))
                or _flat_messages(attrs, _GENAI_COMPLETION) or _messages_in(_loads(attrs.get("output.value")))
                or _messages_in(_loads(attrs.get("langfuse.observation.output"))))
    if messages:
        return next((text for role, text in reversed(messages) if role in _AGENT_ROLES and text.strip()), "")
    raw = _first(attrs, *_PLAIN_OUTPUT)
    doc = _loads(raw)
    if isinstance(doc, dict):
        choices = doc.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict) and isinstance(choices[0].get("message"), dict):
            return _part_text(choices[0]["message"].get("content"))
        found = next((doc[k] for k in ("output", "answer", "response", "text", "content", "result") if isinstance(doc.get(k), str) and doc[k].strip()), "")
        return found or _part_text(doc.get("content"))
    return raw if isinstance(raw, str) and doc is None else ""


def when(ns: int) -> datetime:
    return datetime.fromtimestamp(ns // 10**9, tz=timezone.utc) + timedelta(microseconds=(ns % 10**9) // 1000)


class SpanFields(TypedDict):
    """The column values of a Span row that one OTLP span gives."""

    parent_span_id: str
    name: str
    kind: str
    start_time: datetime
    end_time: datetime
    duration_ms: float
    status: str
    status_message: str
    model: str
    input: str
    output: str
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    attributes: dict[str, Any]


def _span_fields(raw: RawSpan, now: Optional[datetime] = None) -> SpanFields:
    """Column values for a Span row. Everything derived is read from the full attributes; only then are they capped."""
    a = raw.attrs
    kind = _kind(a)
    start_ns, end_ns = raw.start_ns or raw.end_ns, max(raw.end_ns, raw.start_ns)
    start = when(start_ns) if start_ns else now or datetime.fromtimestamp(0, tz=timezone.utc)
    prompt = _count(_first(a, "llm.token_count.prompt", "gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens"))
    completion = _count(_first(a, "llm.token_count.completion", "gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens"))
    total = _count(_first(a, "llm.token_count.total", "gen_ai.usage.total_tokens", "llm.usage.total_tokens"))
    if total is None and (prompt is not None or completion is not None):
        total = (prompt or 0) + (completion or 0)

    said = reply = previous = ""
    spoken, moved_on = 0, False
    if kind == "TOOL":
        shown_in, shown_out = _first(a, *_TOOL_INPUT), _first(a, *_TOOL_OUTPUT)
    else:
        said, reply = _user_text(a), _agent_text(a)
        messages = _input_messages(a)
        spoken, previous, moved_on = _history(messages)
        shown_in, shown_out = a.get("input.value"), a.get("output.value")
        if kind == "LLM" and shown_in in (None, ""):
            system = _system_text(a)
            if system and not any(role == "system" for role, _ in messages):
                plain = _first(a, *_PLAIN_INPUT)
                messages = [("system", system), *(messages or ([("user", _text(plain))] if plain is not None else []))]
            shown_in = [{"role": role, "content": text} for role, text in messages] if messages else None
        if shown_in in (None, ""):
            shown_in = _first(a, *_PLAIN_INPUT)
        if kind == "LLM" and shown_out in (None, ""):
            shown_out = reply or a.get("gen_ai.output.messages")
        if shown_out in (None, ""):
            shown_out = _first(a, *_PLAIN_OUTPUT)

    attributes = {}
    for key, value in a.items():
        if len(attributes) >= MAX_ATTRS:
            break
        if key not in (USER_TEXT, AGENT_TEXT, USER_TURNS, PREVIOUS_USER_TEXT, CONTINUATION, SYSTEM_PROMPT):
            attributes[str(key)[:200]] = bounded(value)
    for key, value in list(raw.resource.items())[:40]:
        attributes[("resource." + str(key))[:200]] = bounded(value)
    if said:
        attributes[USER_TEXT] = clip(said, MAX_IO_CHARS)
    if reply:
        attributes[AGENT_TEXT] = clip(reply, MAX_IO_CHARS)
    if spoken:
        attributes[USER_TURNS] = spoken
    if previous:
        attributes[PREVIOUS_USER_TEXT] = clip(previous, MAX_IO_CHARS)
    if moved_on:
        attributes[CONTINUATION] = True
    if instructions := _system_text(a):
        attributes[SYSTEM_PROMPT] = clip(instructions, MAX_IO_CHARS)

    return {
        "parent_span_id": raw.parent_id,
        "name": clip(raw.name, 290),
        "kind": kind,
        "start_time": start,
        "end_time": when(end_ns) if end_ns else start,
        "duration_ms": round((end_ns - start_ns) / 1e6, 3),
        "status": raw.status,
        "status_message": clip(raw.status_message, 2000),
        "model": clip(_text(_first(a, "llm.model_name", "gen_ai.response.model", "gen_ai.request.model", "langfuse.observation.model.name")), 190),
        "input": clip(_text(shown_in), MAX_IO_CHARS),
        "output": clip(_text(shown_out), MAX_IO_CHARS),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "attributes": attributes,
    }


def _session_key(spans: list[RawSpan]) -> str:
    for key in SESSION_KEYS:
        for s in spans:
            if s.attrs.get(key) not in (None, ""):
                return _text(s.attrs[key])[:200]
    return ""


@dataclass
class _Reply:
    text: str
    start: datetime
    end: datetime
    said: str  # the user words of the call that wrote it


@dataclass
class _Exchange:
    """One thing the caller said (empty for an opening the agent spoke unprompted) and the replies to it."""

    said: str
    start: datetime
    replies: list[_Reply]
    spoken: int = 0  # USER_TURNS of the span it was read from
    continuation: bool = False
    previous: str = ""  # PREVIOUS_USER_TEXT
    turn_span: bool = False
    observed: set[str] = field(default_factory=set)  # tool results its tool loop sent back as the user's words

    def replies_to(self, words: str) -> list[_Reply]:
        """The replies to `words` (or to them with context added), without what a router or title writer beside them wrote."""
        return [r for r in self.replies if not r.said or r.said.startswith(words)] or self.replies


# what a tool, a search or a check reads and writes is not part of the conversation
_ASIDE = {"TOOL", "RETRIEVER", "EMBEDDING", "GUARDRAIL", "EVALUATOR"}


def _turn_span(s: Span) -> bool:
    attrs = s.attributes or {}
    return bool(attrs.get(USER_TEXT) or attrs.get(AGENT_TEXT)) and any(str(k).startswith(_TURN_SPANS) for k in attrs)


def _strings(value: Any) -> Iterable[str]:
    """Every string a parsed JSON value holds."""
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            yield v
        elif isinstance(v, (dict, list)):
            stack += v.values() if isinstance(v, dict) else v


def _observation(text: str) -> bool:
    return text.lstrip().lower().startswith("observation:")


def _reads_a_tool(last: _Exchange, new: _Exchange, tools: Sequence[Span]) -> bool:
    """Whether `new` is a tool's result handed back to the model as a user message (ReAct, smolagents): a tool started
    after `last`'s latest reply did, and the words carry its result."""
    if new.turn_span or not last.said or new.said in ("", last.said):
        return False
    since = last.replies[-1].start if last.replies else last.start
    ran = [s for s in tools if since <= s.start_time <= new.start]
    if not ran:
        return False
    if _observation(new.said):
        return True
    if not last.replies:
        return False
    ran = [s for s in ran if s.start_time >= last.replies[-1].end]
    said = new.said.strip()
    return any(word == said or (len(word) >= 3 and word in said)
               for s in ran for value in (s.output, *_strings(_loads(s.output))) if (word := (value or "").strip()))


def _starts_a_turn(last: _Exchange, new: _Exchange, tools: Sequence[Span]) -> bool:
    """Whether `new` is the caller speaking again, not `last` going on."""
    if not new.said:
        return False
    if not last.said:
        return True
    if not new.turn_span:
        # A router, a title writer or a loop that adds context also sends other words. Only a model call whose history
        # holds the earlier words as answered shows a new turn.
        if new.said == last.said and (new.continuation or new.spoken == last.spoken):
            return False
        return new.previous in {last.said, *(r.said for r in last.replies), *last.observed} - {""}
    if new.said != last.said:
        return True
    if new.continuation:
        return False
    if new.spoken and last.spoken:
        return new.spoken != last.spoken
    # the same words again after a reply are a new turn, unless a tool ran in between
    return bool(last.replies) and not any(last.start <= s.start_time <= new.start for s in tools)


def _append(found: list[_Exchange], new: _Exchange, tools: Sequence[Span]) -> None:
    observation = bool(found) and _reads_a_tool(found[-1], new, tools)
    if not found or (not observation and _starts_a_turn(found[-1], new, tools)):
        # when an internal call ran before the one that carried the caller's words, the history says which they were
        if found and new.previous and not new.previous.startswith(found[-1].said) and any(r.said == new.previous for r in found[-1].replies):
            found[-1].said = new.previous
        found.append(new)
        return
    last = found[-1]
    replies = new.replies
    if observation:
        # its history is the tool loop's, not the caller's: keep only what it replied, as an answer to the caller
        last.observed.add(new.said)
        if _observation(new.said):  # the reply it answers asked for the tool: ReAct scratchpad, never spoken
            del last.replies[-1:]
        replies = [replace(r, said=last.said) for r in replies]
    else:
        last.spoken = last.spoken or new.spoken
        last.previous = last.previous or new.previous
    last.observed |= new.observed
    for reply in replies:
        # the same text from overlapping spans (a model and the speech made of it) is one reply
        if not any(r.text == reply.text and reply.start < r.end for r in last.replies):
            last.replies.append(reply)


def _exchanges(members: list[Span]) -> list[_Exchange]:
    """The exchanges a trace's model and turn spans carry, in order. A span wrapping others speaks for them, unless they
    hold several exchanges and its own words are one of them (or it has none): then it is only their container."""
    root = trace_spans._root(members)
    ids = {s.span_id for s in members}
    children: dict[str, list[Span]] = {}
    for s in members:
        children.setdefault(s.parent_span_id if s.parent_span_id in ids and s.parent_span_id != s.span_id else "", []).append(s)
    tools = [s for s in members if s.kind == "TOOL"]

    order: list[Span] = []
    seen: set[str] = set()
    stack = list(children.get("", []))
    while stack:
        s = stack.pop()
        if s.span_id not in seen and s.kind not in _ASIDE:
            seen.add(s.span_id)
            order.append(s)
            stack += children.get(s.span_id, [])

    def joined(spans: list[Span]) -> list[_Exchange]:
        out: list[_Exchange] = []
        for child in sorted((c for c in spans if c.span_id in of), key=lambda c: (c.start_time, c.id)):
            for exchange in of.pop(child.span_id):
                _append(out, exchange, tools)
        return out

    of: dict[str, list[_Exchange]] = {}
    for s in reversed(order):  # children before their parents
        below = joined(children.get(s.span_id, []))
        attrs = s.attributes or {}
        plain = s is root and s.kind != "LLM"
        said = str(attrs.get(USER_TEXT) or (s.input if plain else "") or "")
        reply = str(attrs.get(AGENT_TEXT) or (s.output if plain else "") or "")
        speaks = s is root or s.kind in ("LLM", "AGENT") or _turn_span(s) or bool(below)
        if not speaks or not (said or reply):
            of[s.span_id] = below
        elif sum(1 for x in below if x.said) > 1 and (not said or said in {x.said for x in below}):
            of[s.span_id] = below
            if reply and not below[-1].replies and not any(r.text == reply for x in below for r in x.replies):
                below[-1].replies.append(_Reply(reply, s.start_time, s.end_time, said))
        else:
            first = next((x for x in below if x.said), None)
            words = said or (first.said if first else "")
            replies = [_Reply(reply, s.start_time, s.end_time, words)] if reply else [replace(r, said=words) for x in below for r in x.replies_to(words)][-1:]
            of[s.span_id] = [_Exchange(words, s.start_time, replies, int(attrs.get(USER_TURNS) or (first.spoken if first else 0)),
                                       bool(attrs.get(CONTINUATION)), str(attrs.get(PREVIOUS_USER_TEXT) or (first.previous if first else "")),
                                       _turn_span(s) or bool(first and first.turn_span), set().union(*(x.observed for x in below)))]
    return joined(children.get("", []))


def _tool_turns(s: Span, at: Callable[[datetime], float]) -> list[TranscriptTurn]:
    attrs = s.attributes or {}
    name = _text(_first(attrs, *_TOOL_NAMES)) or s.name
    call_id = _text(_first(attrs, *_TOOL_IDS)) or s.span_id
    parsed = _loads(s.input)
    failed = s.status == SpanStatus.ERROR or str(attrs.get("lk.function_tool.is_error")).lower() == "true"
    turns = [tool_call(name, parsed if parsed is not None else s.input, call_id, at(s.start_time)),
             tool_result(s.output or (s.status_message if failed else ""), call_id, at(s.end_time), name, failed)]
    for turn in turns:  # which span said it: a trace may rebuild its own steps, and never a platform's
        turn["data"] = {**turn.get("data", {}), "span_id": s.span_id}
    return turns


@dataclass
class Derived:
    """What a conversation's spans say it was."""

    transcript: list[TranscriptTurn]
    notes: list[InternalNote]
    metadata: dict[str, Any]
    latency: dict[str, Any]
    system_prompt: str
    duration_s: float
    started_at: datetime


def note_author(s: Any) -> str:
    """Who a model call's text is from when it is not speech: a planner, a router, a critic or a reasoning step, named so by
    the span or its agent / graph node. Only a call inside another span: a root span is the exchange itself."""
    if s.kind != "LLM" or not s.parent_span_id:
        return ""
    attrs = s.attributes or {}
    for value in (s.name, *(attrs.get(key) for key in _NODE_KEYS)):
        if found := _NOTE.search(str(value or "")):
            return found.group(1).lower()
    return ""


def derive(spans: Sequence[Any]) -> Derived:
    """The conversation that stored spans (rows, or anything with their fields) describe. `spans` must not be empty."""
    origin = min(s.start_time for s in spans)

    def at(ts: datetime) -> float:
        return round((ts - origin).total_seconds(), 3)

    transcript: list[TranscriptTurn] = []
    waits: list[dict] = []
    traces = trace_spans._by_trace(spans)
    for members in traces.values():
        said_here = [s for s in members if not note_author(s)]
        exchanges = _exchanges(said_here) if said_here else []
        if not said_here:
            continue
        if sum(1 for x in exchanges if x.said) > 1 or (exchanges and any(_turn_span(s) for s in members)):
            tools = [s for s in members if s.kind == "TOOL"]
            for i, x in enumerate(exchanges):
                if x.said:
                    transcript.append({"role": "caller", "content": x.said, "start_time": at(x.start), "end_time": at(x.start)})
                since = x.start if i else members[0].start_time
                until = exchanges[i + 1].start if i + 1 < len(exchanges) else None
                events = [(s.start_time, _tool_turns(s, at)) for s in tools if since <= s.start_time and (until is None or s.start_time < until)]
                replies = x.replies_to(x.said)
                events += [(r.end, [TranscriptTurn(role="agent", content=r.text, start_time=at(r.end), end_time=at(r.end))]) for r in replies]
                for _, turns in sorted(events, key=lambda e: e[0]):
                    transcript += turns
                if x.said and replies:
                    waits += [{"role": "caller", "end_time": 0.0}, {"role": "agent", "start_time": (replies[-1].end - x.start).total_seconds()}]
            continue

        members = [s for s in members if not note_author(s)] or members[:1]
        root = trace_spans._root(members)
        derived = [s.attributes or {} for s in members if s.kind == "LLM" and not note_author(s)]
        plain = root.kind not in ("LLM", "TOOL")
        begin, finish = at(root.start_time), at(root.end_time)

        said = (root.attributes or {}).get(USER_TEXT) or next((a[USER_TEXT] for a in derived if a.get(USER_TEXT)), "") or (root.input if plain else "")
        if said:
            transcript.append({"role": "caller", "content": said, "start_time": begin, "end_time": begin})
        for s in members:
            if s.kind == "TOOL":
                transcript += _tool_turns(s, at)
        reply = (root.attributes or {}).get(AGENT_TEXT) or next((a[AGENT_TEXT] for a in reversed(derived) if a.get(AGENT_TEXT)), "") or (root.output if plain else "")
        if reply:
            transcript.append({"role": "agent", "content": reply, "start_time": finish, "end_time": finish})
        # how long the caller waited for this exchange
        wait_s = (root.duration_ms if not root.parent_span_id else trace_spans._extent_ms(members)) / 1000
        waits += [{"role": "caller", "end_time": 0.0}, {"role": "agent", "start_time": wait_s}]

    spans = [s for members in traces.values() for s in members]  # in time order, so the result does not depend on arrival order
    metadata: dict[str, Any] = {}
    tags: list[str] = []
    for s in spans:
        for key, value in (s.attributes or {}).items():
            if key in TAG_KEYS:
                found = _loads(value) if isinstance(value, str) else value
                for tag in found if isinstance(found, list) else [value]:
                    if tag not in (None, "") and str(tag) not in tags:
                        tags.append(str(tag))
            elif key in ("metadata", "langfuse.trace.metadata", "hyprel.metadata"):
                doc = _loads(value)
                for k, v in (doc.items() if isinstance(doc, dict) else ()):
                    metadata.setdefault(str(k)[:80], bounded(v))
            else:
                prefix = next((x for x in METADATA_PREFIXES if key.startswith(x) and len(key) > len(x)), None)
                if prefix:
                    metadata.setdefault(key[len(prefix):][:80], value)
    metadata = dict(list(metadata.items())[:MAX_METADATA_KEYS])
    if tags:
        metadata["tags"] = tags[-MAX_ITEMS:]
    user = next((found for s in spans if (found := _first(s.attributes or {}, *USER_KEYS)) is not None), None)
    metadata.update(trace_count=len(traces), span_count=len(spans), models=sorted({s.model for s in spans if s.model}),
                    user_id=_text(user)[:200] if user is not None else None, **trace_spans._tokens(spans))

    stats = latency_stats(waits)
    notes = [InternalNote(author=author, content=text, start_ms=at(s.start_time) * 1000, span_id=s.span_id)
             for s in spans if (author := note_author(s)) and (text := str((s.attributes or {}).get(AGENT_TEXT) or s.output or "").strip())]
    return Derived(transcript=transcript, notes=notes, metadata=metadata, latency={**stats, "source": "otel"} if stats else {},
                   system_prompt=str(next((found for s in spans if (found := (s.attributes or {}).get(SYSTEM_PROMPT))), "") or ""),
                   duration_s=round((max(s.end_time for s in spans) - origin).total_seconds(), 3), started_at=origin)
