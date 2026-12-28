# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The project's system log: one Postgres row per kept platform trace, summarised from its spans, and one row per
warning or error logged by the app.

telemetry.py hands every finished, kept trace to `record` from a background thread. `DBHandler` stores WARNING+
records logged inside a project's action or job. The rows are what the Observability page lists and aggregates.
"""
from __future__ import annotations

import logging
import queue
import threading
import traceback
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import StatusCode
from sqlalchemy import delete

from . import span_calls, telemetry
from .db import session_scope
from .models import Activity, Span
from .enums import ActivityKind, ActivityLevel, ActivityStatus

MAX_MESSAGE = 10000
LEVELS = {ActivityStatus.ERROR: ActivityLevel.ERROR, ActivityStatus.REFUSED: ActivityLevel.WARNING, ActivityStatus.OK: ActivityLevel.INFO}

log = logging.getLogger(__name__)
_busy = threading.local()


def _root(spans: Sequence[ReadableSpan]) -> Optional[ReadableSpan]:
    """The local root: the span whose parent is missing or lives in another process."""
    return next((s for s in spans if s.parent is None or s.parent.is_remote), None)


def _failed(span: ReadableSpan) -> bool:
    return span.status.status_code == StatusCode.ERROR


_OPS = {"chat": span_calls.MODEL, "execute_tool": span_calls.TOOL}
_USAGE = ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens")


def _model_calls(spans: Sequence[ReadableSpan]) -> list[tuple[ReadableSpan, list[ReadableSpan]]]:
    """Each model call (an outermost ``chat`` span) with the spans its token usage comes from: our ``chat``
    span and the Anthropic SDK's nested ``anthropic.messages.create`` are one request. See ``span_calls``."""
    return span_calls.calls(
        spans, ident=lambda s: s.context.span_id, parent=lambda s: s.parent.span_id if s.parent else None,
        kind=lambda s: _OPS.get((s.attributes or {}).get("gen_ai.operation.name")),
        has_usage=lambda s: any((s.attributes or {}).get(k) is not None for k in _USAGE))


def _used(span: ReadableSpan) -> int:
    a = span.attributes or {}
    return sum(int(a.get(k) or 0) for k in _USAGE)


def _status(root_failed: bool, http: Optional[int], errors: int) -> ActivityStatus:
    if root_failed or (http or 0) >= 500 or errors > 0:
        return ActivityStatus.ERROR
    if http and 400 <= http < 500:
        return ActivityStatus.REFUSED
    return ActivityStatus.OK


def _row(spans: Sequence[ReadableSpan], user: Optional[str]) -> Optional[Activity]:
    """The Activity row for a trace, or None when it belongs to no project."""
    root = _root(spans)
    if root is None:
        return None
    attrs = root.attributes or {}
    project_id = attrs.get("hyprel.project_id")
    if project_id is None:
        return None
    failed = [s for s in spans if _failed(s)]
    models: dict[str, dict] = {}
    llm_calls = llm_errors = tokens = 0
    for s, usage in _model_calls(spans):
        a = s.attributes or {}
        used = sum(_used(u) for u in usage)
        m = models.setdefault(str(a.get("gen_ai.request.model") or "unknown"), {"calls": 0, "errors": 0, "tokens": 0})
        m["calls"] += 1
        m["errors"] += _failed(s)
        m["tokens"] += used
        llm_calls += 1
        llm_errors += _failed(s)
        tokens += used
    http = attrs.get("http.response.status_code")
    http = int(http) if http is not None else None
    agent_id = attrs.get("hyprel.agent_id")
    status = _status(_failed(root), http, len(failed))
    first = next((s.status.description for s in [root, *failed] if _failed(s) and s.status.description), None)
    return Activity(
        project_id=int(project_id), trace_id=format(root.context.trace_id, "032x"),
        parent_trace_id=attrs.get("hyprel.parent_trace_id"), kind=str(attrs.get("hyprel.kind") or ActivityKind.ACTION),
        level=LEVELS[status], agent_id=int(agent_id) if agent_id is not None else None,
        name=root.name[:300], user=user, started_at=datetime.fromtimestamp(root.start_time / 1e9, tz=timezone.utc),
        duration_ms=round((root.end_time - root.start_time) / 1e6, 3), status=status,
        http_status=http, spans=len(spans), errors=len(failed), llm_calls=llm_calls, llm_errors=llm_errors,
        tokens=tokens, models=models, error=first[:300] if first else None,
    )


def record(spans: Sequence[ReadableSpan], user: Optional[str]) -> None:
    """Store one activity row for a finished, kept trace. `spans` = every span of the trace seen in this process,
    the local root among them (the span whose parent is None or remote). `user` = display label (email or
    `api-key:<id>`), kept in Postgres only. No-op when the root has no hyprel.project_id. Never raises."""
    try:
        row = _row(spans, user)
        if row is None:
            return
        with session_scope() as db:
            db.add(row)
    except Exception:
        log.exception("could not record activity")


class DBHandler(logging.Handler):
    """Store a log record as an Activity row (kind "log") in the project of the action or job in progress.

    ``emit`` only captures the project, trace id and message and queues them (bounded; a full queue drops the
    record), so a log call never waits on Postgres; one daemon thread writes the rows. Records outside any project
    are dropped here; they stay in the log file. The stored message is ``record.getMessage()`` plus, with exc_info,
    only the exception's last line (``ValueError: boom``): every project member can read log rows, so the
    traceback stays in the log file. The writer thread flags itself busy, so anything logged while it writes (a
    failing DB logging about itself) is skipped rather than queued again. Never raises."""

    def __init__(self, level: int = logging.NOTSET) -> None:
        super().__init__(level)
        self.queue: queue.Queue = queue.Queue(maxsize=1000)
        threading.Thread(target=self._write, daemon=True, name="activity-log").start()

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(_busy, "on", False):
            return
        try:
            project_id = telemetry.current_project()
            if project_id is None:
                return
            message = record.getMessage()
            if record.exc_info and record.exc_info[1] is not None:
                message += "\n" + traceback.format_exception_only(record.exc_info[1])[-1].strip()
            trace_id = getattr(record, "otel_trace_id", "-")
            failed = record.levelno >= logging.ERROR
            row = dict(
                project_id=int(project_id), trace_id="" if trace_id == "-" else trace_id, kind=ActivityKind.LOG,
                level=ActivityLevel.ERROR if failed else ActivityLevel.WARNING, name=record.name[:300], message=message[:MAX_MESSAGE],
                status=ActivityStatus.ERROR if failed else ActivityStatus.OK, duration_ms=0.0,
                started_at=datetime.fromtimestamp(record.created, tz=timezone.utc),
            )
            self.queue.put_nowait(row)
        except queue.Full:
            pass
        except Exception:
            self.handleError(record)

    def _write(self) -> None:
        """The writer thread: one short session per queued row."""
        _busy.on = True
        while True:
            row = self.queue.get()
            try:
                with session_scope() as db:
                    db.add(Activity(**row))
            except Exception:
                if logging.raiseExceptions:
                    traceback.print_exc()
            finally:
                self.queue.task_done()


def install() -> None:
    """Send WARNING+ records of the `app` logger tree and `uvicorn.error` to the system log."""
    handler = DBHandler(logging.WARNING)
    for name in ("app", "uvicorn.error"):
        logging.getLogger(name).addHandler(handler)


def prune(days: int) -> int:
    """Delete system log rows and the platform's agent spans (every source but "otel") older than `days`; returns
    how many. Never raises."""
    try:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        with session_scope() as db:
            logs = db.execute(delete(Activity).where(Activity.started_at < cutoff)).rowcount
            platform = db.execute(delete(Span).where(Span.source != "otel", Span.start_time < cutoff)).rowcount
            return logs + platform
    except Exception:
        log.exception("could not prune activity")
        return 0
