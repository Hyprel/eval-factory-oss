# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""OTLP trace exports, JSON or protobuf. A trace adds to a conversation, so these plugins enrich an existing one."""
from __future__ import annotations

import base64
import re
from types import SimpleNamespace
from typing import Any

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from pydantic import Field

from ..evalcore.schema import Span, Step
from ..services.conversations import steps_of_transcript
from . import records
from .base import ConnectorPlugin, IntakeReport, ParsedConversation, ParseResult, PayloadUnreadable, Rejection, SourceConfig
from .otlp_decode import AGENT_KEYS, Malformed, RawSpan, _from_json, _from_protobuf, _session_key, _span_fields, _text, derive

SOURCE = "otel"


def _trace_id(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if len(value) == 32 and re.fullmatch(r"[0-9a-fA-F]+", value):
        return value.lower()
    try:
        raw = base64.b64decode(value + "=" * (-len(value) % 4), validate=True)
    except ValueError:
        return ""
    return raw.hex() if len(raw) == 16 else ""


class TraceResult(ParseResult):
    spans: list[Any] = Field(default_factory=list, exclude=True)  # the decoded spans, which the server stores


class _Otlp(ConnectorPlugin):
    source = SOURCE
    declares = frozenset({"turn_text", "turn_timestamps", "tool_calls", "tool_results", "system_prompt", "llm_spans", "retrieval_spans"})
    enriches_existing = True

    def decode(self, raw: bytes) -> list[RawSpan]:
        raise NotImplementedError

    def parse(self, raw: bytes, config: SourceConfig) -> TraceResult:
        """One conversation per session id (the trace id when a trace names none), from this batch's spans alone."""
        try:
            spans = self.decode(raw)
        except Malformed as exc:
            raise PayloadUnreadable(f"Malformed OTLP request: {exc}") from exc
        traces: dict[str, list[RawSpan]] = {}
        for span in spans:
            traces.setdefault(span.trace_id, []).append(span)
        sessions: dict[tuple[str, bool], list[RawSpan]] = {}
        for trace_id, members in traces.items():
            session = _session_key(members)
            sessions.setdefault((session or trace_id, not session), []).extend(members)
        report = IntakeReport()
        conversations = []
        for (session, fallback), members in sessions.items():
            rows = [SimpleNamespace(id=i, trace_id=m.trace_id, span_id=m.span_id, **_span_fields(m)) for i, m in enumerate(members)]
            said = derive(rows)
            steps: list[Step] = [*steps_of_transcript(said.transcript), *said.notes]
            steps = sorted(steps, key=lambda s: s.start_ms or 0.0)
            steps += [Span(trace_id=r.trace_id, span_id=r.span_id, parent_span_id=r.parent_span_id or None, name=r.name,
                           span_kind=r.kind, status=str(r.status), started_at=r.start_time, ended_at=r.end_time, model=r.model or None,
                           tokens_in=r.prompt_tokens, tokens_out=r.completion_tokens, input=r.input, output=r.output,
                           attributes=r.attributes) for r in rows]
            named = next((str(v) for m in members if (v := m.resource.get("deployment.environment.name"))), "")
            agent = next((_text(v) for m in members for key in AGENT_KEYS for at in (m.attrs, m.resource) if (v := at.get(key))), "")
            try:
                conversations.append(ParsedConversation(
                    source_type=self.source, external_id=session[:200], external_id_source="trace_fallback" if fallback else "provided",
                    agent_id=config.agent_id, environment=records.environment(named, config.environment), started_at=said.started_at,
                    metadata=said.metadata, latency=said.latency, steps=steps, agent_ref=agent[:200],
                    record={"external_id": session[:200], "transcript": said.transcript, "latency": said.latency,
                            "metadata": said.metadata, "duration_s": said.duration_s, "call_started_at": said.started_at}))
            except records.UNREADABLE as exc:
                report.rejected.append(Rejection(ref=session[:200], reason_code="invalid_conversation",
                                                 detail=f"a field of the trace has the wrong type ({type(exc).__name__})"))
        report.accepted = len(conversations)
        return TraceResult(conversations=list(conversations), report=report, spans=spans)


class OtlpJson(_Otlp):
    name = "otlp_traces_json"

    def decode(self, raw: bytes) -> list[RawSpan]:
        return _from_json(raw)

    def refs(self, raw: bytes) -> list[str]:
        d = self.decode_json(raw)
        groups = d.get("resourceSpans") or d.get("resource_spans") or []
        scopes = [sc for g in groups for sc in (g.get("scopeSpans") or g.get("scope_spans") or g.get("instrumentationLibrarySpans") or [])]
        return records.ids(*(_trace_id(s.get("traceId") or s.get("trace_id")) for sc in scopes for s in sc.get("spans") or []))


class OtlpProtobuf(_Otlp):
    name = "otlp_traces_protobuf"
    message = ExportTraceServiceRequest

    def decode(self, raw: bytes) -> list[RawSpan]:
        return _from_protobuf(raw)

    def refs(self, raw: bytes) -> list[str]:
        sent = ExportTraceServiceRequest.FromString(raw)
        return [s.trace_id.hex() for g in sent.resource_spans for sc in g.scope_spans for s in sc.spans]
