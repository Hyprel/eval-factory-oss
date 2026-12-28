# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Watching the platform itself: OpenTelemetry spans for every action and background job.

Every request gets a trace (its root span: ``hyprel.kind="action"``), and every background job starts its own
trace (``hyprel.kind="job"``), linked to the action or job that started it through ``hyprel.parent_trace_id`` and
an OTel link. Outgoing HTTP and model calls nest under whichever is current.

Tail sampling happens in this process (``_TailSampler``): the spans of a trace are held until its local root ends,
then the trace is kept if it is a job, a non-read action, a failed (5xx/ERROR) action, or an action slower than
``OBSERVABILITY_SLOW_MS``; everything else (fast reads, stray HTTP outside any action) is dropped. A kept trace goes
to the activity log (``activity.record``, on a background thread) and, when LANGFUSE_PUBLIC_KEY and
LANGFUSE_SECRET_KEY are set, to Langfuse. Model inputs and outputs are sent only with LANGFUSE_CONTENT on.

Each response carries ``X-Trace-Id`` (32 hex). ``setup`` also installs a logging record factory that sets
``record.otel_trace_id`` (32 hex, or ``-`` outside a trace), so a log format can use ``%(otel_trace_id)s``.

Langfuse gets the project as tag ``project:<id>`` and an opaque ``user.id`` (Better Auth user id or
``api-key:<id>``), never an email; the display label (email) goes only to the activity log.
"""
from __future__ import annotations

import base64
import json
import logging
import queue
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from types import CoroutineType
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional, TypeVar

from opentelemetry import propagate, trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import Link, SpanKind, StatusCode

from .config import settings

if TYPE_CHECKING:
    from starlette.middleware.base import RequestResponseEndpoint
    from starlette.requests import Request
    from starlette.responses import Response

READS = ("GET", "HEAD", "OPTIONS")
MAX_OPEN_TRACES = 5000
MAX_TRACE_AGE_S = 2 * 3600
MAX_IO_CHARS = 64_000  # a stored span input / output text, here and in OTLP intake
SOURCES = {"conversations": "eval"}  # traced() area -> agent trace source, when they differ
# router module -> agent trace source of its actions (the routers whose endpoints call a model); others "platform"
ROUTERS = {"loop": "loop", "insights": "insights", "metrics": "eval", "sme": "eval", "simulate": "simulate"}

log = logging.getLogger(__name__)
tracer = trace.get_tracer("voice-bench")
_root: ContextVar[Optional[trace.Span]] = ContextVar("telemetry_root", default=None)  # current action or job span
# Who started the current action or job, for the activity log only. A dict made per action, because identify()
# runs in the threadpool copy of the request's context and must still reach jobs the endpoint starts.
_label: ContextVar[Optional[dict]] = ContextVar("telemetry_label", default=None)
# Inputs and outputs of the model and tool spans inside an action or job (span id -> [input, output]), kept off the
# spans themselves so they reach the local agent traces without reaching Langfuse. The sampler pops each entry
# when its span ends, so the dict only holds spans still open.
_content: dict[int, list] = {}


def enabled() -> bool:
    """Whether Langfuse keys are configured."""
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key)


def basic_auth() -> str:
    """The Authorization header Langfuse takes on both its OTLP intake and its read API."""
    pair = f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}".encode()
    return "Basic " + base64.b64encode(pair).decode()


def otlp_endpoint() -> str:
    return settings.langfuse_host.rstrip("/") + "/api/public/otel/v1/traces"


def _hex(trace_id: int) -> str:
    return format(trace_id, "032x")


def _is_local_root(span: ReadableSpan) -> bool:
    return span.parent is None or span.parent.is_remote


def _keep(root: ReadableSpan) -> bool:
    """The tail-sampling rule, decided on a trace's local root once it has ended."""
    attrs = root.attributes or {}
    kind = attrs.get("hyprel.kind")
    if kind == "job":
        return True
    if kind != "action":
        return False
    if attrs.get("http.request.method") not in READS:
        return True
    if root.status.status_code == StatusCode.ERROR or int(attrs.get("http.response.status_code") or 0) >= 500:
        return True
    return (root.end_time - root.start_time) / 1e6 > settings.observability_slow_ms


def _record_worker(q: queue.Queue[tuple[list[ReadableSpan], Optional[str], dict[int, list[str]]]]) -> None:
    """Hand kept traces to the activity log and the agent traces, one at a time, off the request path."""
    while True:
        spans, user, content = q.get()
        try:
            from . import activity

            activity.record(spans, user)
        except Exception:
            log.exception("activity.record failed")
        try:
            from . import agent_traces

            agent_traces.record(spans, content)
        except Exception:
            log.exception("agent_traces.record failed")
        q.task_done()


class _TailSampler(SpanProcessor):
    """Buffer each trace's finished spans until its local root ends, then keep or drop the whole trace."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.open: dict[int, list] = {}  # trace id -> [first seen (monotonic s), user label, spans, content]
        self.exporters: list[SpanProcessor] = []
        self.queue: queue.Queue = queue.Queue(maxsize=10000)
        threading.Thread(target=_record_worker, args=(self.queue,), daemon=True, name="telemetry-activity").start()

    def _entry(self, trace_id: int) -> list[Any]:
        entry = self.open.get(trace_id)
        if entry is None:
            entry = self.open[trace_id] = [time.monotonic(), None, [], {}]
        return entry

    def label(self, trace_id: int, user: str) -> None:
        """Remember who made the request, for the activity log only."""
        with self.lock:
            self._entry(trace_id)[1] = user

    def _evict(self) -> None:
        """Forget traces whose root never ended, so the buffer cannot grow without bound."""
        cutoff = time.monotonic() - MAX_TRACE_AGE_S
        while self.open:
            oldest = next(iter(self.open))
            if len(self.open) <= MAX_OPEN_TRACES and self.open[oldest][0] >= cutoff:
                return
            del self.open[oldest]

    def on_end(self, span: ReadableSpan) -> None:
        trace_id = span.context.trace_id
        io = _content.pop(span.context.span_id, None)
        with self.lock:
            entry = self._entry(trace_id)
            entry[2].append(span)
            if io:
                entry[3][span.context.span_id] = io
            if not _is_local_root(span):
                self._evict()
                return
            _, user, spans, content = self.open.pop(trace_id)
        if not _keep(span):
            return
        for exporter in self.exporters:
            for s in spans:
                exporter.on_end(s)
        try:
            self.queue.put_nowait((spans, user, content))
        except queue.Full:
            log.warning("activity queue full; dropped trace %s", _hex(trace_id))

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        self.queue.join()
        return all(e.force_flush(timeout_millis) for e in self.exporters)

    def shutdown(self) -> None:
        for exporter in self.exporters:
            exporter.shutdown()


_sampler: Optional[_TailSampler] = None
_T = TypeVar("_T")


def _log_factory(old: Callable[..., logging.LogRecord]) -> Callable[..., logging.LogRecord]:
    def factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = old(*args, **kwargs)
        ctx = trace.get_current_span().get_span_context()
        record.otel_trace_id = _hex(ctx.trace_id) if ctx.is_valid else "-"
        return record

    return factory


def _redact_address(span: trace.Span, request: Any) -> None:
    """An outgoing request's span carries its whole address; the /api/auth proxy's can hold an invitation id."""
    if span.is_recording():
        for key in ("http.url", "url.full"):
            if value := (getattr(span, "attributes", None) or {}).get(key):
                span.set_attribute(key, redact_path(str(value)))


async def _redact_address_async(span: trace.Span, request: Any) -> None:
    _redact_address(span, request)


def setup(exporter: Optional[SpanExporter] = None) -> None:
    """Install the tracer provider (always, so the activity log works without Langfuse) and export kept traces to
    Langfuse when keys are set. Tests pass an exporter to receive the kept spans; a second call only adds it."""
    global _sampler
    if _sampler is None:
        _sampler = _TailSampler()
        provider = TracerProvider(resource=Resource.create({"service.name": "voice-bench"}))
        provider.add_span_processor(_sampler)
        trace.set_tracer_provider(provider)
        HTTPXClientInstrumentor().instrument(request_hook=_redact_address, async_request_hook=_redact_address_async)
        logging.setLogRecordFactory(_log_factory(logging.getLogRecordFactory()))
        if exporter is None and enabled():
            exporter = OTLPSpanExporter(endpoint=otlp_endpoint(), headers={"Authorization": basic_auth()})
    if exporter is not None:
        _sampler.exporters.append(BatchSpanProcessor(exporter))


def _project_attrs(project_id: Optional[int]) -> dict[str, int | list[str]]:
    if not project_id:
        return {}
    return {"hyprel.project_id": int(project_id), "langfuse.trace.tags": [f"project:{project_id}"]}


def current_project() -> Optional[int]:
    """The project of the action or job in progress, or None outside one."""
    span = _root.get()
    attrs = getattr(span, "attributes", None) or {}
    return attrs.get("hyprel.project_id")


def identify(project_id: int, user_id: Optional[str] = None, label: Optional[str] = None) -> None:
    """Tag the action's root span with the caller's project and opaque user id, once the request is authenticated.
    ``label`` (an email, say; defaults to ``user_id``) goes only to the activity log, never to a span."""
    span = _root.get()
    if span is None or not span.is_recording():
        return
    span.set_attributes(_project_attrs(project_id))
    if user_id:
        span.set_attribute("user.id", user_id)
    holder = _label.get()
    if holder is not None and (label or user_id):
        holder["who"] = label or user_id
    if _sampler and (label or user_id):
        _sampler.label(span.get_span_context().trace_id, label or user_id)


@contextmanager
def job(name: str, project_id: Optional[int] = None, /, *, agent: Optional[int] = None, source: str = "platform",
        **meta: Any) -> Iterator[trace.Span]:
    """A unit of platform work (scoring a conversation, a loop step, a harvester run), always its own trace. Started
    inside an action or job, it links to it and inherits its project unless ``project_id`` is given.

    ``source`` (root attribute ``hyprel.source``: eval, loop, replay, ...) and ``agent`` (``hyprel.agent_id``, the
    agent the work is about) label the agent trace ``agent_traces`` stores when the job calls a model or a tool."""
    attrs = {"hyprel.kind": "job", "hyprel.source": source, **_project_attrs(project_id or current_project())}
    if agent:
        attrs["hyprel.agent_id"] = int(agent)
    attrs |= {f"langfuse.observation.metadata.{k}": str(v) for k, v in meta.items() if v is not None}
    links = []
    parent = trace.get_current_span().get_span_context()
    if parent.is_valid:
        attrs["hyprel.parent_trace_id"] = _hex(parent.trace_id)
        links.append(Link(parent))
    with tracer.start_as_current_span(name, context=Context(), links=links, attributes=attrs) as span:
        who = (_label.get() or {}).get("who")
        token, label_token = _root.set(span), _label.set({"who": who})
        if _sampler and who:
            _sampler.label(span.get_span_context().trace_id, who)
        try:
            yield span
        finally:
            _root.reset(token)
            _label.reset(label_token)


def traced(area: str, coro: CoroutineType[Any, Any, _T], project_id: Optional[int] = None) -> CoroutineType[Any, Any, _T]:
    """Wrap a background coroutine before handing it to ``create_task``: it runs as a ``job`` named after its
    function (``simulate: run uat``), with its plain arguments (ids, numbers) as metadata. The area is its source
    (``conversations`` scores them, so ``eval``); an int ``agent_id`` argument is its agent."""
    name = f"{area}: {coro.__name__.strip('_').replace('_', ' ')}"
    args = coro.cr_frame.f_locals if coro.cr_frame else {}
    meta = {k: v for k, v in args.items()
            if isinstance(v, (int, float, str, bool)) and len(str(v)) <= 200 and k not in ("agent", "source")}
    project_id = project_id or meta.get("project_id")
    agent = meta.get("agent_id")
    agent = agent if isinstance(agent, int) and not isinstance(agent, bool) else None

    async def run() -> _T:
        with job(name, project_id, agent=agent, source=SOURCES.get(area, area), **meta):
            return await coro

    return run()


@contextmanager
def generation(purpose: str, model: str, provider: str, messages: list[dict[str, Any]], max_tokens: Optional[int] = None,
               metric: Optional[str] = None) -> Iterator[trace.Span]:
    """One model call as an OTel GenAI ``chat`` span. ``purpose`` (``judge``, ``loop: diagnose``) and ``metric``
    are separate so the span name stays low-cardinality. Inputs are sent only when LANGFUSE_CONTENT is on."""
    attrs: dict[str, str | int] = {"gen_ai.operation.name": "chat", "gen_ai.system": provider, "gen_ai.request.model": model,
             "hyprel.purpose": purpose}
    if max_tokens:
        attrs["gen_ai.request.max_tokens"] = max_tokens
    if metric:
        attrs["hyprel.metric"] = metric
    text = json.dumps(messages, ensure_ascii=False, default=str)
    if settings.langfuse_content:
        attrs["langfuse.observation.input"] = text
    with tracer.start_as_current_span(f"chat {model}", kind=SpanKind.CLIENT, attributes=attrs) as span:
        _hold(span, text)
        yield span


def generation_output(span: trace.Span, text: Optional[str]) -> None:
    if not text or not span.is_recording():
        return
    if settings.langfuse_content:
        span.set_attribute("langfuse.observation.output", text)
    io = _content.get(span.get_span_context().span_id)
    if io is not None:
        io[1] = text[:MAX_IO_CHARS + 1]


def set_agent(agent_id: Optional[int]) -> None:
    """Name the agent the current action or job is about (root attribute ``hyprel.agent_id``), once it is known."""
    span = _root.get()
    if agent_id and span is not None and span.is_recording():
        span.set_attribute("hyprel.agent_id", int(agent_id))


def _hold(span: trace.Span, text: str) -> None:
    """Keep a span's input for the local agent trace, when the span is inside an action or job. Held text is cut
    one character past MAX_IO_CHARS, so ``agent_traces`` still sees and marks it as clipped."""
    if span.is_recording() and _root.get() is not None:
        _content[span.get_span_context().span_id] = [text[:MAX_IO_CHARS + 1], ""]


@contextmanager
def tool(name: str, arguments: Any) -> Iterator[trace.Span]:
    """One tool call as an OTel GenAI ``execute_tool`` span named ``tool {name}``; give it its result with
    ``tool_output``. Arguments and result are sent only when LANGFUSE_CONTENT is on."""
    attrs = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name, "openinference.span.kind": "TOOL",
             "langfuse.observation.type": "tool"}
    text = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False, default=str)
    if settings.langfuse_content:
        attrs["langfuse.observation.input"] = text
    with tracer.start_as_current_span(f"tool {name}", attributes=attrs) as span:
        _hold(span, text)
        yield span


def tool_output(span: trace.Span, result: Any, failed: bool = False) -> None:
    """The tool call's result; ``failed`` marks the span ERROR."""
    if failed and span.is_recording():
        span.set_status(StatusCode.ERROR, "tool call failed")
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
    generation_output(span, text)


def usage(input_tokens: Any, output_tokens: Any, model: str = "", cache_read: Any = None) -> None:
    """Token counts (and the model that answered) for the model call in progress. `input_tokens` is the whole input,
    `cache_read` the part of it that came from the provider's prompt cache."""
    span = trace.get_current_span()
    if not span.is_recording():
        return
    if isinstance(input_tokens, int):
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
    if isinstance(output_tokens, int):
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
    if isinstance(cache_read, int):
        span.set_attribute("gen_ai.usage.cache_read.input_tokens", cache_read)
    if model:
        span.set_attribute("gen_ai.response.model", model)


def carrier() -> dict[str, str]:
    """Environment for a subprocess to continue the current trace (``TRACEPARENT``, always) and, with Langfuse
    keys set, export to the same place (the harvester)."""
    ctx: dict[str, str] = {}
    propagate.inject(ctx)
    env = {"TRACEPARENT": ctx["traceparent"]} if "traceparent" in ctx else {}
    if enabled():
        env |= {
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": otlp_endpoint(),
            "OTEL_EXPORTER_OTLP_TRACES_HEADERS": "Authorization=" + basic_auth().replace(" ", "%20"),
            "LANGFUSE_CONTENT": "1" if settings.langfuse_content else "0",
        }
    return env


def _route(path: str, params: dict[str, Any]) -> str:
    """The path with its parameters put back as names (/api/v1/metrics/7 -> /api/v1/metrics/{mid})."""
    parts = path.split("/")
    names = {str(v): k for k, v in params.items()}
    return "/".join(f"{{{names[p]}}}" if p in names else p for p in parts)


def _template(request: Request) -> Optional[str]:
    """The matched route's template, or None when no route matched."""
    ctx = (request.scope.get("fastapi") or {}).get("effective_route_context")
    if getattr(ctx, "path_format", None):
        return ctx.path_format
    route = request.scope.get("route")
    if route is None:
        return None
    return getattr(route, "path_format", None) or _route(request.url.path, request.scope.get("path_params") or {})


# A webhook's token, and an invitation's id: whoever has the id and the address it was made for can join the project.
_IN_PATH = re.compile(r"(/hooks/[^/?#\s]+/|/invite/)[^/?#\s]+|(%2Finvite%2F)[^&#%\s]+", re.IGNORECASE)
_INVITATION_QUERY = re.compile(r"(/api/auth/[^?#\s]*invitation[^?#\s]*\?)[^#\s]+", re.IGNORECASE)


def redact_path(path: str) -> str:
    """A request path or address without the credential some carry: /api/v1/hooks/bolna/<token> -> /api/v1/hooks/bolna/…,
    /invite/<id> -> /invite/…, and the whole query of the sign-in service's invitation routes."""
    return _INVITATION_QUERY.sub(r"\1…", _IN_PATH.sub(lambda m: (m[1] or m[2]) + "…", path or ""))


class AccessLogRedaction(logging.Filter):
    """uvicorn's access log line, with webhook tokens and invitation ids taken out of the path it prints."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(redact_path(a) if isinstance(a, str) else a for a in record.args)
        return True


# uvicorn configures its loggers before it imports the app, so a filter added here stays on
logging.getLogger("uvicorn.access").addFilter(AccessLogRedaction())


async def middleware(request: Request, call_next: RequestResponseEndpoint) -> Response:
    """Trace each request as an action named by its route template (``POST /api/v1/metrics/{mid}``); the
    tail sampler decides afterwards whether the trace is kept."""
    path = redact_path(request.url.path)  # never a webhook token in a span
    attrs = {"hyprel.kind": "action", "http.request.method": request.method, "url.path": path}
    # Context(): an action always starts its own trace, whatever trace context the caller's side carried.
    with tracer.start_as_current_span(f"{request.method} {path}", context=Context(), kind=SpanKind.SERVER, attributes=attrs) as span:
        token, label_token = _root.set(span), _label.set({})
        try:
            response = await call_next(request)
        finally:
            _root.reset(token)
            _label.reset(label_token)
        route = _template(request)
        span.update_name(f"{request.method} {route or 'unmatched'}")
        if route:
            span.set_attribute("http.route", route)
        endpoint = getattr(request.scope.get("route"), "endpoint", None)
        span.set_attribute("hyprel.source", ROUTERS.get(getattr(endpoint, "__module__", "").rsplit(".", 1)[-1], "platform"))
        agent = (request.scope.get("path_params") or {}).get("agent_id")
        if isinstance(agent, str) and agent.isascii() and agent.isdigit():
            span.set_attribute("hyprel.agent_id", int(agent))
        span.set_attribute("http.response.status_code", response.status_code)
        if response.status_code >= 500:
            span.set_status(StatusCode.ERROR)
        response.headers["X-Trace-Id"] = _hex(span.get_span_context().trace_id)
        return response
