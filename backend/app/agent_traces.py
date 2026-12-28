# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The platform's own AI work (judging, loop, simulations, insights, harvester, replays) stored as agent traces, in
the same ``spans`` table as the traces customers send over OTLP, so the Traces page draws both the same way.

``telemetry`` hands every kept trace to ``record``. One rule: a trace with at least one model call (a ``chat``
span) or tool call is stored. Its local root becomes an AGENT span, each model call an LLM span and each tool call
a TOOL span; HTTP and other spans are left out and a kept span hangs from its nearest kept ancestor. Rows get the
root's ``hyprel.source`` (eval, loop, replay, ...), its ``hyprel.agent_id`` (or none), no conversation and the
conversation the work was about (job metadata ``call_id``) in ``source_call_id``. A span already stored is skipped,
so one duplicate never loses the trace.

The harvester runs as a subprocess: ``store_file`` stores the model calls it wrote to its spans file under the
run's job root.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional, TypedDict

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import Span as LiveSpan
from opentelemetry.trace import StatusCode
from sqlalchemy.dialects.postgresql import insert

from .db import session_scope
from .enums import SpanStatus
from .models import Span
from .routers.otel import MAX_IO_CHARS, bounded, clip, when
from .services.evidence import deleted_of

STATUS = {StatusCode.OK: SpanStatus.OK, StatusCode.ERROR: SpanStatus.ERROR, StatusCode.UNSET: SpanStatus.UNSET}
KINDS = {"chat": "LLM", "execute_tool": "TOOL"}


class RunInfo(TypedDict):
    project_id: int
    agent_id: Optional[int]
    source: str
    source_call_id: Optional[int]


def _kind(span: ReadableSpan, root: ReadableSpan) -> Optional[str]:
    """The stored kind of a span of a kept trace, or None when it is left out."""
    if span is root:
        return "AGENT"
    return KINDS.get((span.attributes or {}).get("gen_ai.operation.name"))


def _hex(n: int, width: int) -> str:
    return format(n, f"0{width}x")


def _values(run: RunInfo, kind: str, parent: str, trace_id: str, span_id: str, name: str, start_ns: int, end_ns: int,
            status: str, message: str, attrs: dict[str, Any], io: list[str]) -> dict[str, object]:
    """The column values of one stored span; ``run`` holds the project, agent, source and conversation."""
    prompt, completion = attrs.get("gen_ai.usage.input_tokens"), attrs.get("gen_ai.usage.output_tokens")
    total = (prompt or 0) + (completion or 0) if prompt is not None or completion is not None else None
    return dict(
        **run, call_log_id=None, trace_id=trace_id, span_id=span_id, parent_span_id=parent,
        name=clip(name, 290), kind=kind, start_time=when(start_ns), end_time=when(end_ns),
        duration_ms=round((end_ns - start_ns) / 1e6, 3), status=status, status_message=clip(message or "", 2000),
        model=clip(str(attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model") or ""), 190),
        input=clip(io[0] or "", MAX_IO_CHARS), output=clip(io[1] or "", MAX_IO_CHARS),
        prompt_tokens=prompt if isinstance(prompt, int) else None,
        completion_tokens=completion if isinstance(completion, int) else None, total_tokens=total,
        attributes={str(k)[:200]: bounded(v) for k, v in attrs.items()},
    )


def _row(span: ReadableSpan, kind: str, parent: str, run: RunInfo, io: list[str]) -> dict[str, object]:
    return _values(run, kind, parent, _hex(span.context.trace_id, 32), _hex(span.context.span_id, 16), span.name,
                   span.start_time, span.end_time, STATUS[span.status.status_code], span.status.description or "",
                   dict(span.attributes or {}), io)


def _run(attrs: dict[str, Any]) -> Optional[RunInfo]:
    """Project, agent, source and conversation of a trace from its root's attributes; None without a project."""
    project_id = attrs.get("hyprel.project_id")
    if not project_id:
        return None
    agent_id, call_id = attrs.get("hyprel.agent_id"), attrs.get("langfuse.observation.metadata.call_id")
    return {"project_id": int(project_id), "agent_id": int(agent_id) if agent_id else None,
            "source": str(attrs.get("hyprel.source") or "platform"),
            "source_call_id": int(call_id) if str(call_id or "").isdigit() else None}


def _insert(rows: list[dict[str, object]], run: RunInfo) -> None:
    with session_scope() as db:
        if (about := run["source_call_id"]) is not None and deleted_of(db, run["project_id"], [about]):  # deleted while the work about it ran
            return
        db.execute(insert(Span).values(rows).on_conflict_do_nothing())


def record(spans: list[ReadableSpan], content: dict[int, list[str]]) -> None:
    """Store a kept trace when it made at least one model or tool call. ``content`` maps span id -> [input, output]."""
    root = next((s for s in spans if s.parent is None or s.parent.is_remote), None)
    run = _run(dict(root.attributes or {})) if root else None
    kinds = {s.context.span_id: kind for s in spans if (kind := _kind(s, root))} if run else {}
    if len(kinds) < 2:  # the root alone: no model or tool call
        return
    by_id = {s.context.span_id: s for s in spans}
    rows = []
    for s in spans:
        kind = kinds.get(s.context.span_id)
        if kind is None:
            continue
        parent = s.parent.span_id if s is not root and s.parent else None
        while parent is not None and parent not in kinds:  # climb to the nearest kept ancestor
            up = by_id.get(parent)
            parent = up.parent.span_id if up is not None and up.parent else None
        if s is not root and parent is None:
            parent = root.context.span_id
        rows.append(_row(s, kind, _hex(parent, 16) if parent else "", run, content.get(s.context.span_id) or ["", ""]))
    if run is not None:
        _insert(rows, run)


def _status(value: object) -> SpanStatus:
    return SpanStatus(value) if value in set(SpanStatus) else SpanStatus.UNSET


def store_file(path: Path, root: LiveSpan) -> int:
    """Store the model calls a subprocess wrote to ``path`` (one JSON object per line: name, start/end ns, status,
    status_message, attributes, input, output) as LLM spans under ``root``, the running job's span, which is stored
    too (ending now). Returns how many calls were stored; a missing file or a bad line stores nothing for it."""
    attrs = dict(getattr(root, "attributes", None) or {})  # a non-recording span has none: nothing to store under
    run = _run(attrs)
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    if run is None or not lines:
        return 0
    ctx = root.get_span_context()
    trace_id, root_id = _hex(ctx.trace_id, 32), _hex(ctx.span_id, 16)
    rows = []
    for line in lines:
        try:
            d = json.loads(line)
            rows.append(_values(run, "LLM", root_id, trace_id, str(d["span_id"])[:16], str(d.get("name") or ""),
                                int(d["start_ns"]), int(d["end_ns"]), _status(d.get("status")),
                                str(d.get("status_message") or ""), dict(d.get("attributes") or {}),
                                [str(d.get("input") or ""), str(d.get("output") or "")]))
        except (ValueError, KeyError, TypeError):
            continue
    if not rows:
        return 0
    rows.append(_values(run, "AGENT", "", trace_id, root_id, root.name, root.start_time, time.time_ns(), SpanStatus.UNSET, "",
                        attrs, ["", ""]))
    _insert(rows, run)
    return len(rows) - 1
