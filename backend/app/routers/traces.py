# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The read side of traces: a conversation's spans and the project's traces (services/traces.py says where they are read)."""
from __future__ import annotations

from fastapi import APIRouter
from ..declared import DeclaredRoute
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Optional, TypedDict

from fastapi import Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import analytics_store
from ..db import get_db, page_queries
from ..deps import Principal, current, owned
from ..models import Agent, CallLog
from .calls_read import _titles
from ..enums import SpanStatus
from ..services import traces as trace_spans
from ..services.traces import StoredSpan

router = APIRouter(route_class=DeclaredRoute)


class WaterfallSpan(TypedDict):
    id: int
    trace_id: str
    span_id: str
    parent_span_id: str
    name: str
    kind: str
    start_ms: float  # from the start of the earliest span shown
    duration_ms: float
    status: SpanStatus
    status_message: str
    model: str
    input: str
    output: str
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    attributes: dict[str, Any]
    depth: int


class WaterfallTrace(TypedDict):
    trace_id: str
    start_ms: float
    duration_ms: float
    span_count: int
    error_count: int


class WaterfallTotals(trace_spans.TokenTotals):
    spans: int
    traces: int
    llm_calls: int
    tool_calls: int
    errors: int


class SpansResponse(TypedDict):
    spans: list[WaterfallSpan]
    traces: list[WaterfallTrace]
    totals: WaterfallTotals


class TraceRow(TypedDict):
    """One trace: sent by a customer's agent over OTLP ("otel") or the platform's own AI work (eval, loop, replay, ...)."""

    trace_id: str
    source: str
    name: str
    started_at: str
    duration_ms: float
    spans: int
    llm_calls: int
    tool_calls: int
    errors: int
    tokens: int
    models: list[str]
    call_id: Optional[int]
    call_title: Optional[str]  # what the conversations list calls it; null without a conversation
    agent_id: Optional[int]
    agent_name: Optional[str]


class TracePage(TypedDict):
    items: list[TraceRow]
    next_before: Optional[str]  # opaque cursor: pass it back as `before`


@router.get("/api/v1/calls/{call_id}/spans")
def call_spans(call_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SpansResponse:
    """The conversation's spans, trace by trace and depth-first by start time, ready to draw as a waterfall."""
    call = owned(db, CallLog, call_id, p)
    with analytics_store.page(), page_queries(db):
        return _waterfall(trace_spans.of_call(db, call))


def _cursor(before: str) -> trace_spans.Head:
    """``next_before`` read back: ``<iso start>|<trace id>``."""
    at, _, trace_id = before.partition("|")
    try:
        started = datetime.fromisoformat(at)
        return trace_spans.Head(started.replace(tzinfo=timezone.utc) if started.tzinfo is None else started, trace_id)
    except ValueError as exc:
        raise HTTPException(422, "before is not a cursor returned as next_before") from exc


@router.get("/api/v1/traces")
def traces(agent_id: Optional[int] = None, source: Optional[str] = None, errors: bool = False,
           before: Optional[str] = None, limit: int = Query(50, ge=1, le=200),
           p: Principal = Depends(current), db: Session = Depends(get_db)) -> TracePage:
    """The project's agent traces (OTLP and the platform's own AI work), newest first, a page at a time: pass the
    opaque ``next_before`` back as ``before``."""
    if agent_id is not None:
        owned(db, Agent, agent_id, p)
    after = _cursor(before) if before else None
    with analytics_store.page(), page_queries(db):
        page = trace_spans.newest(db, p.project_id, agent_id=agent_id, source=source, errors=errors, before=after, limit=limit + 1)
        more, page = len(page) > limit, page[:limit]
        groups = trace_spans._by_trace(trace_spans.of_traces(db, p.project_id, [t.trace_id for t in page], content=False))
        call_ids = {trace: next((s.call_id for s in members if s.call_id), None) for trace, members in groups.items()}
        calls = db.scalars(select(CallLog).where(CallLog.project_id == p.project_id, CallLog.id.in_({c for c in call_ids.values() if c}))).all() if any(call_ids.values()) else []
        titled = _titles(db, p.project, calls)
    agent_ids = {s.agent_id for members in groups.values() for s in members if s.agent_id}
    names = dict(db.execute(select(Agent.id, Agent.name).where(Agent.project_id == p.project_id, Agent.id.in_(agent_ids))).all()) if agent_ids else {}
    items: list[TraceRow] = []
    for _, trace_id in page:
        if not (members := groups.get(trace_id)):
            continue  # deleted since the page was picked
        agent = next((s.agent_id for s in members if s.agent_id), None)
        items.append({
            "trace_id": trace_id, "source": members[0].source, "name": trace_spans._root(members).name,
            "started_at": members[0].start_time.isoformat(), "duration_ms": round(trace_spans._extent_ms(members), 3), "spans": len(members),
            "llm_calls": len(trace_spans.model_calls(members)), "tool_calls": sum(1 for s in members if s.kind == "TOOL"),
            "errors": sum(1 for s in members if s.status == SpanStatus.ERROR), "tokens": trace_spans._tokens(members)["total_tokens"],
            "models": sorted({s.model for s in members if s.model}),
            "call_id": call_ids[trace_id], "call_title": titled[call_ids[trace_id]]["title"] if call_ids[trace_id] in titled else None,  # pyright: ignore[reportArgumentType]
            "agent_id": agent, "agent_name": names.get(agent),  # pyright: ignore[reportArgumentType]
        })
    return {"items": items, "next_before": f"{page[-1].started.isoformat()}|{page[-1].trace_id}" if more else None}


@router.get("/api/v1/traces/{trace_id}")
def one_trace(trace_id: str, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SpansResponse:
    """One of the project's traces, in the same waterfall shape as a conversation's spans."""
    with analytics_store.page(), page_queries(db):
        spans = trace_spans.of_traces(db, p.project_id, [trace_id])
    if not spans:
        raise HTTPException(404, "Trace not found")
    return _waterfall(spans)


def _waterfall(spans: Sequence[StoredSpan]) -> SpansResponse:
    """Spans trace by trace and depth-first by start time, with per-trace extents and totals: ``{spans, traces, totals}``."""
    origin = min((s.start_time for s in spans), default=None)

    def offset_ms(ts: datetime) -> float:
        return round((ts - origin).total_seconds() * 1000, 3)  # pyright: ignore[reportOperatorIssue]

    rows: list[WaterfallSpan] = []
    traces: list[WaterfallTrace] = []
    for trace_id, members in trace_spans._by_trace(spans).items():
        ids = {s.span_id for s in members}
        children: dict[str, list[StoredSpan]] = {}
        for s in members:
            children.setdefault(s.parent_span_id if s.parent_span_id in ids and s.parent_span_id != s.span_id else "", []).append(s)
        seen: set[str] = set()
        stack = [(s, 0) for s in reversed(children.get("", []))]
        while stack or len(seen) < len(members):
            if not stack:  # a parent cycle: show what is left as top-level rather than lose it
                stack = [(next(s for s in members if s.span_id not in seen), 0)]
            s, depth = stack.pop()
            if s.span_id in seen:
                continue
            seen.add(s.span_id)
            rows.append({
                "id": s.id, "trace_id": s.trace_id, "span_id": s.span_id, "parent_span_id": s.parent_span_id, "name": s.name, "kind": s.kind,
                "start_ms": offset_ms(s.start_time), "duration_ms": s.duration_ms, "status": s.status, "status_message": s.status_message,
                "model": s.model, "input": s.input, "output": s.output, "prompt_tokens": s.prompt_tokens, "completion_tokens": s.completion_tokens,
                "total_tokens": s.total_tokens, "attributes": s.attributes or {}, "depth": depth,
            })
            stack += [(c, depth + 1) for c in reversed(children.get(s.span_id, []))]
        traces.append({"trace_id": trace_id, "start_ms": offset_ms(members[0].start_time), "duration_ms": round(trace_spans._extent_ms(members), 3),
                       "span_count": len(members), "error_count": sum(1 for s in members if s.status == SpanStatus.ERROR)})
    totals: WaterfallTotals = {"spans": len(spans), "traces": len(traces), "llm_calls": len(trace_spans.model_calls(spans)),
              "tool_calls": sum(1 for s in spans if s.kind == "TOOL"), "errors": sum(1 for s in spans if s.status == SpanStatus.ERROR), **trace_spans._tokens(spans)}
    return {"spans": rows, "traces": traces, "totals": totals}
