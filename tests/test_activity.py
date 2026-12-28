# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""activity.py: a finished trace's spans become one row, app warnings and errors become log rows, old rows go."""
import logging
import secrets
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import pytest
from app import activity, telemetry
from app.db import session_scope
from app.models import Activity, Project, Span
from app.seed import init_db
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, Status, StatusCode
from sqlalchemy import select


@pytest.fixture
def tracer():
    """A local tracer and the exporter its finished spans land in; the global provider is left alone."""
    init_db()
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test"), exporter


def _pid() -> int:
    return secrets.randbelow(10**9) + 10**6


def _rows(pid: int) -> list[Activity]:
    with session_scope() as db:
        return db.query(Activity).filter_by(project_id=pid).all()


def _action(tracer, pid, http, child_error=False):
    with tracer.start_as_current_span("POST /api/v1/metrics/{mid}") as root:
        root.set_attributes({"hyprel.kind": "action", "hyprel.project_id": pid, "http.request.method": "POST",
                             "http.route": "/api/v1/metrics/{mid}", "http.response.status_code": http})
        with tracer.start_as_current_span("db") as child:
            if child_error:
                child.set_status(Status(StatusCode.ERROR, "db went away"))


def test_an_action_becomes_one_row(tracer):
    tracer, exporter = tracer
    pid = _pid()
    _action(tracer, pid, 200)
    activity.record(exporter.get_finished_spans(), "a@b.c")
    (row,) = _rows(pid)
    assert (row.kind, row.name, row.status, row.http_status, row.spans, row.user) == (
        "action", "POST /api/v1/metrics/{mid}", "ok", 200, 2, "a@b.c")
    assert len(row.trace_id) == 32 and row.duration_ms >= 0
    assert (row.level, row.agent_id) == ("info", None)


def test_a_4xx_is_refused_but_a_failed_child_is_an_error(tracer):
    tracer, exporter = tracer
    refused, failed = _pid(), _pid()
    _action(tracer, refused, 422)
    activity.record(exporter.get_finished_spans(), None)
    exporter.clear()
    _action(tracer, failed, 200, child_error=True)
    activity.record(exporter.get_finished_spans(), None)
    assert (_rows(refused)[0].status, _rows(refused)[0].level) == ("refused", "warning")
    (row,) = _rows(failed)
    assert (row.status, row.errors, row.error, row.level) == ("error", 1, "db went away", "error")


def test_model_calls_group_by_requested_model(tracer):
    tracer, exporter = tracer
    pid = _pid()
    with tracer.start_as_current_span("score conversation") as root:
        root.set_attributes({"hyprel.kind": "job", "hyprel.project_id": pid, "hyprel.parent_trace_id": "a" * 32,
                             "hyprel.agent_id": 7})
        for model, failed in (("gpt-4.1", False), ("gpt-4.1", True), ("claude", False)):
            with tracer.start_as_current_span("chat", kind=SpanKind.CLIENT) as call:
                call.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": model,
                                     "gen_ai.response.model": model + "-2025", "gen_ai.usage.input_tokens": 10,
                                     "gen_ai.usage.output_tokens": 5})
                if failed:
                    call.set_status(Status(StatusCode.ERROR, "rate limited"))
        with tracer.start_as_current_span("tool lookup") as tool:
            tool.set_attributes({"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup"})
            tool.set_status(Status(StatusCode.ERROR, "not_available"))
    activity.record(exporter.get_finished_spans(), None)
    (row,) = _rows(pid)
    assert (row.kind, row.parent_trace_id, row.llm_calls, row.llm_errors, row.tokens) == ("job", "a" * 32, 3, 1, 45)
    assert row.errors == 2
    assert row.models == {"gpt-4.1": {"calls": 2, "errors": 1, "tokens": 30}, "claude": {"calls": 1, "errors": 0, "tokens": 15}}
    assert (row.status, row.agent_id) == ("error", 7)


def test_a_model_call_inside_a_model_call_counts_once(tracer):
    """our ``chat`` span and the Anthropic SDK's nested ``anthropic.messages.create`` span are one request.
    Only the outermost model span counts, even with a plain span between them; a lone SDK span still counts."""
    tracer, exporter = tracer
    pid = _pid()
    with tracer.start_as_current_span("score conversation") as root:
        root.set_attributes({"hyprel.kind": "job", "hyprel.project_id": pid})
        with tracer.start_as_current_span("chat claude-sonnet-4-5", kind=SpanKind.CLIENT) as ours:
            ours.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-sonnet-4-5",
                                 "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 20})
            with tracer.start_as_current_span("retry"):
                with tracer.start_as_current_span("anthropic.messages.create", kind=SpanKind.CLIENT) as sdk:
                    sdk.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-sonnet-4-5",
                                        "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 20})
                    sdk.set_status(Status(StatusCode.ERROR, "overloaded"))
        with tracer.start_as_current_span("tool lookup") as tool:  # an SDK call with no span of ours around it
            tool.set_attributes({"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup"})
            with tracer.start_as_current_span("anthropic.messages.create", kind=SpanKind.CLIENT) as lone:
                lone.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-haiku-4-5",
                                     "gen_ai.usage.input_tokens": 7, "gen_ai.usage.output_tokens": 3})
    activity.record(exporter.get_finished_spans(), None)
    (row,) = _rows(pid)
    assert (row.llm_calls, row.llm_errors, row.tokens, row.spans) == (2, 0, 130, 6)
    assert row.models == {"claude-sonnet-4-5": {"calls": 1, "errors": 0, "tokens": 120},
                          "claude-haiku-4-5": {"calls": 1, "errors": 0, "tokens": 10}}
    assert row.errors == 1  # the failed SDK span is still an error of the trace


def test_no_project_no_row(tracer):
    tracer, exporter = tracer
    with tracer.start_as_current_span("GET /api/v1/health"):
        pass
    with session_scope() as db:
        before = db.query(Activity).count()
    activity.record(exporter.get_finished_spans(), None)
    with session_scope() as db:
        assert db.query(Activity).count() == before


def _record(level=logging.WARNING, msg="disk %s", exc_info=None):
    return logging.getLogger("app.test").makeRecord("app.test", level, __file__, 1, msg, ("full",), exc_info)


def _logs(pid: int) -> list[Activity]:
    return [r for r in _rows(pid) if r.kind == "log"]


def test_a_warning_in_a_job_becomes_a_log_row():
    init_db()
    telemetry.setup()
    pid, handler = _pid(), activity.DBHandler()
    with telemetry.job("score conversation", pid) as span:
        handler.handle(_record())
        try:
            raise ValueError("boom")
        except ValueError as exc:
            handler.handle(_record(logging.ERROR, "failed: %s", (type(exc), exc, exc.__traceback__)))
    handler.queue.join()
    trace_id = format(span.get_span_context().trace_id, "032x")
    warning, error = sorted(_logs(pid), key=lambda r: r.id)
    assert (warning.kind, warning.level, warning.status, warning.name, warning.message) == (
        "log", "warning", "ok", "app.test", "disk full")
    assert warning.trace_id == trace_id and warning.duration_ms == 0
    assert (error.level, error.status, error.message) == ("error", "error", "failed: full\nValueError: boom")


def test_the_handler_writes_on_its_own_thread(monkeypatch):
    telemetry.setup()
    handler, threads = activity.DBHandler(), []

    @contextmanager
    def watched():
        threads.append(threading.current_thread())
        yield type("Db", (), {"add": lambda self, row: None})()

    monkeypatch.setattr(activity, "session_scope", watched)
    with telemetry.job("x", _pid()):
        handler.handle(_record())
    handler.queue.join()
    assert threads and threads[0] is not threading.current_thread()


def test_a_warning_outside_a_project_is_dropped():
    init_db()
    with session_scope() as db:
        before = db.query(Activity).filter_by(kind="log").count()
    activity.DBHandler().handle(_record())
    with session_scope() as db:
        assert db.query(Activity).filter_by(kind="log").count() == before


def test_a_failing_write_does_not_recurse_or_raise(monkeypatch):
    telemetry.setup()
    handler, calls = activity.DBHandler(), []

    @contextmanager
    def broken():
        calls.append(threading.current_thread().name)  # telemetry's own thread may record the job here too
        handler.handle(_record(msg="db is %s"))  # what a failing DB would log about itself
        raise RuntimeError("db down")
        yield

    monkeypatch.setattr(activity, "session_scope", broken)
    monkeypatch.setattr(logging, "raiseExceptions", False)
    with telemetry.job("x", _pid()):
        handler.handle(_record())
    handler.queue.join()
    assert calls.count("activity-log") == 1


def test_prune_deletes_old_rows_and_platform_traces():
    init_db()
    pid, now = _pid(), datetime.now(timezone.utc)
    with session_scope() as db:
        project_id = db.scalar(select(Project.id).order_by(Project.id))
        for age in (40, 1):
            at = now - timedelta(days=age)
            db.add(Activity(project_id=pid, trace_id="", kind="log", name="app.x", started_at=at))
            for source in ("replay", "eval", "otel"):
                db.add(Span(project_id=project_id, agent_id=pid, source=source, trace_id=secrets.token_hex(16),
                            span_id=secrets.token_hex(8), start_time=at, end_time=at))
    assert activity.prune(30) >= 3
    assert [r.started_at > now - timedelta(days=2) for r in _rows(pid)] == [True]
    with session_scope() as db:
        left = db.execute(select(Span.source, Span.start_time).where(Span.agent_id == pid)).all()
    assert sorted((source, at > now - timedelta(days=2)) for source, at in left) == [("eval", True), ("otel", False), ("otel", True), ("replay", True)]


def test_a_wrapper_without_usage_takes_the_sdk_spans_tokens(tracer):
    """chat_json leaves our ``chat`` span without usage; the nested SDK span has it. One call, 120 tokens, under the
    wrapper's model."""
    tracer, exporter = tracer
    pid = _pid()
    with tracer.start_as_current_span("score conversation") as root:
        root.set_attributes({"hyprel.kind": "job", "hyprel.project_id": pid})
        with tracer.start_as_current_span("chat claude-sonnet-4-5", kind=SpanKind.CLIENT) as ours:
            ours.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-sonnet-4-5"})
            with tracer.start_as_current_span("anthropic.messages.create", kind=SpanKind.CLIENT) as sdk:
                sdk.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-sonnet-4-5-x",
                                    "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 20})
    activity.record(exporter.get_finished_spans(), None)
    (row,) = _rows(pid)
    assert (row.llm_calls, row.tokens) == (1, 120)
    assert row.models == {"claude-sonnet-4-5": {"calls": 1, "errors": 0, "tokens": 120}}
