"""Send a small two-turn agent conversation with the stock OpenTelemetry SDK and OTLP/HTTP exporter.

Nothing here is specific to this server: it is the exporter an agent instrumented for Langfuse or Arize Phoenix
already uses, pointed at /v1/traces. The spans carry OpenInference attributes and one session.id, so the two
traces arrive as one conversation with two exchanges.

    VOICE_BENCH_API_KEY=<project api key> uv run python scripts/send_trace_example.py
    uv run python scripts/send_trace_example.py --api-key <key> --endpoint http://127.0.0.1:8765/v1/traces --gzip
"""
import argparse
import json
import os
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import cast

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http import Compression
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Status, StatusCode
from opentelemetry.util.types import AttributeValue

DEFAULT_ENDPOINT = "http://127.0.0.1:8765/v1/traces"
MODEL = "gpt-4o-mini"
SYSTEM = "You are the support agent for Northwind Outfitters. Look orders up before answering."
MS = 1_000_000  # nanoseconds

# (what the user asks, the tool the agent calls, its arguments, its result, what the agent answers)
EXCHANGES = [
    ("Where is my order A-17?", "lookup_order", {"order_id": "A-17"}, {"status": "shipped", "eta": "Thursday"},
     "Order A-17 has shipped and should arrive on Thursday."),
    ("Can you send it to my office instead?", "change_delivery_address", {"order_id": "A-17", "address": "office"}, {"ok": True},
     "Done. Order A-17 will now be delivered to your office address."),
]


class Checked(SpanExporter):
    """Wraps the exporter to remember whether every export call succeeded (the SDK itself only logs failures)."""

    def __init__(self, inner: SpanExporter):
        self.inner, self.results = inner, []

    def export(self, spans: Sequence[ReadableSpan]):
        result = self.inner.export(spans)
        self.results.append(result)
        return result

    def shutdown(self):
        self.inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self.inner.force_flush(timeout_millis)

    @property
    def ok(self) -> bool:
        return bool(self.results) and all(r is SpanExportResult.SUCCESS for r in self.results)


def _messages(prefix: str, messages: list[tuple[str, str]]) -> dict[str, str]:
    out = {}
    for i, (role, content) in enumerate(messages):
        out[f"{prefix}.{i}.message.role"] = role
        out[f"{prefix}.{i}.message.content"] = content
    return out


def _span(
    tracer: trace.Tracer,
    name: str,
    parent: trace.Span | None,
    start_ns: int,
    duration_ms: int,
    attributes: Mapping[str, AttributeValue],
    error: str = "",
) -> tuple[trace.Span, int]:
    context = trace.set_span_in_context(parent) if parent is not None else None
    span = tracer.start_span(name, context=context, start_time=start_ns, attributes=attributes)
    span.set_status(Status(StatusCode.ERROR, error) if error else Status(StatusCode.OK))
    return span, start_ns + duration_ms * MS


def emit_conversation(exporter: SpanExporter, session_id: str = "", service_name: str = "hyprel-example-agent", batch: bool = True) -> str:
    """Emit the conversation through `exporter` and return its session id. With batch=False every span is sent
    in a request of its own, children before their root, which is the order a slow exporter can produce."""
    session_id = session_id or f"example-{uuid.uuid4().hex[:12]}"
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("hyprel.example")
    common = {"session.id": session_id, "user.id": "customer-42"}

    history: list[tuple[str, str]] = []
    start = time.time_ns() - 30_000 * MS
    for question, tool, arguments, result, answer in EXCHANGES:
        root, root_end = _span(tracer, "support_agent", None, start, 1800, {
            **common, "openinference.span.kind": "AGENT", "input.value": question, "output.value": answer,
            "metadata": json.dumps({"channel": "chat", "example": True}), "tag.tags": ["example"],
        })
        # the model sees the whole conversation so far on every call; only the last user message is new
        prompt = [("system", SYSTEM), *history, ("user", question)]
        first, first_end = _span(tracer, "ChatCompletion", root, start + 40 * MS, 620, {
            **common, "openinference.span.kind": "LLM", "llm.model_name": MODEL, **_messages("llm.input_messages", prompt),
            "llm.output_messages.0.message.role": "assistant",
            "llm.output_messages.0.message.tool_calls.0.tool_call.id": f"call_{tool}",
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": tool,
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": json.dumps(arguments),
            "llm.token_count.prompt": 96 + 40 * len(history), "llm.token_count.completion": 18, "llm.token_count.total": 114 + 40 * len(history),
        })
        first.end(end_time=first_end)
        called, called_end = _span(tracer, tool, root, start + 700 * MS, 280, {
            **common, "openinference.span.kind": "TOOL", "tool.name": tool, "tool_call.id": f"call_{tool}",
            "input.value": json.dumps(arguments), "output.value": json.dumps(result),
        })
        called.end(end_time=called_end)
        second, second_end = _span(tracer, "ChatCompletion", root, start + 1020 * MS, 740, {
            **common, "openinference.span.kind": "LLM", "llm.model_name": MODEL,
            **_messages("llm.input_messages", [*prompt, ("assistant", ""), ("tool", json.dumps(result))]),
            **_messages("llm.output_messages", [("assistant", answer)]),
            "llm.token_count.prompt": 140 + 40 * len(history), "llm.token_count.completion": 22, "llm.token_count.total": 162 + 40 * len(history),
        })
        second.end(end_time=second_end)
        root.end(end_time=root_end)
        history += [("user", question), ("assistant", answer)]
        start = root_end + 6000 * MS  # the user reads and types the next message

    provider.force_flush()
    provider.shutdown()
    return session_id


def main() -> int:
    parser = argparse.ArgumentParser(description=cast(str, __doc__).splitlines()[0])
    parser.add_argument("--endpoint", default=os.environ.get("HYPREL_OTLP_ENDPOINT", DEFAULT_ENDPOINT))
    parser.add_argument("--api-key", default=os.environ.get("VOICE_BENCH_API_KEY", ""), help="defaults to $VOICE_BENCH_API_KEY")
    parser.add_argument("--session-id", default="")
    parser.add_argument("--service-name", default="hyprel-example-agent", help="matched against agent names on the server")
    parser.add_argument("--gzip", action="store_true")
    args = parser.parse_args()
    if not args.api_key:
        print("Set VOICE_BENCH_API_KEY or pass --api-key (create a key under Settings, or POST /api/v1/api-keys).", file=sys.stderr)
        return 2
    exporter = Checked(OTLPSpanExporter(endpoint=args.endpoint, headers={"x-api-key": args.api_key},
                                        compression=Compression.Gzip if args.gzip else Compression.NoCompression))
    session_id = emit_conversation(exporter, args.session_id, args.service_name)
    if not exporter.ok:
        print(f"Export to {args.endpoint} failed; see the exporter's log lines above.", file=sys.stderr)
        return 1
    print(f"Sent 2 traces (8 spans) to {args.endpoint} as session {session_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
