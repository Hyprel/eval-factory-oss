# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Stored spans: traces, model calls and token totals, and where they are read from.

Customers' spans (source "otel") are in ClickHouse, the spans of the platform's own AI work in Postgres. A page of traces is
merged from both by start time. A customer's conversation that is not in ClickHouse yet (content_version 0) is read from its
Postgres rows."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, NamedTuple, Optional, TypedDict, TypeVar

from sqlalchemy import ColumnElement, and_, exists, func, or_, select
from sqlalchemy.orm import Session, defer

from .. import analytics_store, span_calls
from ..analytics_store import TraceSpan
from ..enums import SpanStatus
from ..models import CallLog, Span
from . import conversations

CUSTOMERS = "otel"


class TokenTotals(TypedDict):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class StoredSpan:
    """One span as the pages show it, wherever it is stored."""

    id: int  # below 0: it has no row in Postgres
    trace_id: str
    span_id: str
    parent_span_id: str
    name: str
    kind: str
    start_time: datetime
    end_time: datetime
    duration_ms: float
    status: SpanStatus
    status_message: str
    model: str
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    source: str
    agent_id: Optional[int]
    call_id: Optional[int]  # the conversation it belongs to, or the platform's work was about
    input: str = ""
    output: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)


S = TypeVar("S", Span, StoredSpan)


# spans -> conversation


def _by_trace(spans: Sequence[S]) -> dict[str, list[S]]:
    """Spans grouped per trace: traces in the order they started, spans within a trace by start time."""
    out: dict[str, list[S]] = {}
    for s in sorted(spans, key=lambda s: (s.start_time, s.id)):
        out.setdefault(s.trace_id, []).append(s)
    return out


def _root(members: list[S]) -> S:
    """The span the trace hangs from. Until the real root arrives, the earliest span whose parent is not stored."""
    ids = {s.span_id for s in members}
    return next((s for s in members if not s.parent_span_id), None) or next((s for s in members if s.parent_span_id not in ids), members[0])


def _extent_ms(members: list[S]) -> float:
    return (max(s.end_time for s in members) - members[0].start_time).total_seconds() * 1000


_SPAN_KINDS = {"LLM": span_calls.MODEL, "TOOL": span_calls.TOOL}


def _calls(spans: Sequence[S]) -> list[tuple[S, list[S]]]:
    """Each model call of stored spans with the spans its usage comes from (see ``span_calls``)."""
    return span_calls.calls(
        spans, ident=lambda s: (s.trace_id, s.span_id),
        parent=lambda s: (s.trace_id, s.parent_span_id) if s.parent_span_id and s.parent_span_id != s.span_id else None,
        kind=lambda s: _SPAN_KINDS.get(s.kind),
        has_usage=lambda s: any(getattr(s, n) is not None for n in ("prompt_tokens", "completion_tokens", "total_tokens")))


def model_calls(spans: Sequence[S]) -> list[S]:
    """The LLM spans that count as model calls: the outermost ones. An LLM span nested in another (a wrapper's span
    and the provider SDK's own, e.g. ``anthropic.messages.create`` under our ``chat`` span, even with a retry or
    HTTP span between them) is the same request, so it stays in the waterfall but is not counted again."""
    return [call for call, _ in _calls(spans)]


def _tokens(spans: Sequence[S]) -> TokenTotals:
    """Token totals of the model calls, each read once: from the call's span when it has usage, else from its nearest
    nested LLM spans that do. Wrapper spans of other kinds often repeat their children's usage and are left out."""
    used = [u for _, us in _calls(spans) for u in us]
    return {"prompt_tokens": sum(s.prompt_tokens or 0 for s in used), "completion_tokens": sum(s.completion_tokens or 0 for s in used),
            "total_tokens": sum(s.total_tokens or 0 for s in used)}


# reading both stores


def _in_postgres(project_id: int) -> ColumnElement[bool]:
    """The spans that are read from Postgres: the platform's own, and a customer's while ClickHouse does not have them."""
    copied = exists(select(CallLog.id).where(CallLog.id == Span.call_log_id, CallLog.content_version > 0))
    return and_(Span.project_id == project_id, or_(Span.source != CUSTOMERS, ~copied))


def _of_row(row: Span, content: bool) -> StoredSpan:
    more: dict[str, Any] = {"input": row.input, "output": row.output, "attributes": row.attributes or {}} if content else {}
    return StoredSpan(row.id, row.trace_id, row.span_id, row.parent_span_id, row.name, row.kind, row.start_time, row.end_time, row.duration_ms,
                      row.status, row.status_message, row.model, row.prompt_tokens, row.completion_tokens, row.total_tokens, row.source,
                      row.agent_id, row.call_log_id or row.source_call_id, **more)


def _rows(db: Session, content: bool, *where: ColumnElement[bool]) -> list[StoredSpan]:
    q = select(Span).where(*where)
    if not content:
        q = q.options(defer(Span.input), defer(Span.output), defer(Span.attributes))
    return [_of_row(row, content) for row in db.scalars(q)]


def _agents(db: Session, project_id: int, call_ids: set[int]) -> dict[int, Optional[int]]:
    """conversation -> its agent, for those of the project that are read from ClickHouse. One that is missing was deleted, or
    never committed."""
    if not call_ids:
        return {}
    return dict(db.execute(select(CallLog.id, CallLog.agent_id).where(
        CallLog.project_id == project_id, CallLog.id.in_(call_ids), CallLog.content_version > 0)).all())


def _of_customers(db: Session, project_id: int, found: Sequence[TraceSpan]) -> list[StoredSpan]:
    """Spans from ClickHouse. It has no column for a failed step's error text, the total a sender gave, or a number for the
    span: those come from the Postgres copy of the span, which is written until step 5d of docs/pr5-plan.md."""
    agents = _agents(db, project_id, {t.conversation_id for t in found})
    kept = [t for t in found if t.conversation_id in agents]
    if not kept:
        return []
    copies = {(r.trace_id, r.span_id): r for r in db.execute(
        select(Span.id, Span.trace_id, Span.span_id, Span.status_message, Span.total_tokens, Span.source)
        .where(Span.project_id == project_id, Span.trace_id.in_({t.span.trace_id[:32] for t in kept})))}
    out: list[StoredSpan] = []
    for i, (call_id, s) in enumerate(kept):
        copy, ended = copies.get((s.trace_id[:32], s.span_id[:16])), s.ended_at or s.started_at
        both = None if s.tokens_in is None and s.tokens_out is None else (s.tokens_in or 0) + (s.tokens_out or 0)
        out.append(StoredSpan(
            copy.id if copy else i - len(kept), s.trace_id, s.span_id or "", s.parent_span_id or "", s.name, s.span_kind, s.started_at, ended,
            round((ended - s.started_at).total_seconds() * 1000, 3), SpanStatus(s.status) if s.status in set(SpanStatus) else SpanStatus.UNSET,
            copy.status_message if copy else "", s.model or "", s.tokens_in, s.tokens_out, copy.total_tokens if copy else both, copy.source if copy else CUSTOMERS,
            agents[call_id], call_id, s.input, s.output, s.attributes))
    return out


def of_call(db: Session, call: CallLog) -> list[StoredSpan]:
    """The spans a customer's agent sent for this conversation."""
    if not call.content_version:
        return _rows(db, True, _in_postgres(call.project_id), Span.call_log_id == call.id)
    return _of_customers(db, call.project_id, [TraceSpan(call.id, s) for s in analytics_store.read_spans(conversations.ref_of(call))])


def of_traces(db: Session, project_id: int, trace_ids: Sequence[str], *, content: bool = True) -> list[StoredSpan]:
    """All spans of these traces, from both stores."""
    if not trace_ids:
        return []
    found = analytics_store.read_traces(project_id, trace_ids, content=content)
    rows = _rows(db, content, _in_postgres(project_id), Span.trace_id.in_(trace_ids))
    # when a customer's agent goes on with a trace of ours, intake files our spans under its conversation too
    held = {(s.trace_id, s.span_id) for s in rows}
    return [*rows, *_of_customers(db, project_id, [t for members in found.values() for t in members if (t.span.trace_id, t.span.span_id) not in held])]


class Head(NamedTuple):
    """A trace's place in the list."""

    started: datetime
    trace_id: str


def newest(db: Session, project_id: int, *, agent_id: Optional[int], source: Optional[str], errors: bool, before: Optional[Head],
           limit: int) -> list[Head]:
    """The next `limit` traces after `before`, newest first.

    Each store gives its own next traces, and the newest of both are the page, so no page skips or repeats one. A trace with
    spans in both stores (a customer's agent that we called went on with our trace) has one place: that of its Postgres part
    when that part fits the filters."""
    mine = [_in_postgres(project_id)]
    if agent_id is not None:
        mine.append(Span.agent_id == agent_id)
    if source:
        mine.append(Span.source == source)
    started, by_id = func.min(Span.start_time), Span.trace_id.collate("C")  # ids in the order ClickHouse has them
    q = select(started, Span.trace_id).where(*mine).group_by(Span.trace_id)
    if errors:
        q = q.having(func.count().filter(Span.status == SpanStatus.ERROR) > 0)
    after = q if before is None else q.having(or_(started < before.started, and_(started == before.started, by_id < before.trace_id)))
    heads = [Head(*row) for row in db.execute(after.order_by(started.desc(), by_id.desc()).limit(limit))]
    if source in (None, "", CUSTOMERS):
        theirs: list[Head] = []
        while len(theirs) < limit:
            found = analytics_store.list_traces(project_id, agent_id=agent_id, errors=errors, before=before, limit=limit)
            known = _agents(db, project_id, {t.conversation_id for t in found})
            both = {trace_id for _, trace_id in db.execute(q.where(Span.trace_id.in_([t.trace_id for t in found])))} if found else set()
            theirs += [Head(t.started_at, t.trace_id) for t in found if t.conversation_id in known and t.trace_id not in both]
            if len(found) < limit:
                break
            before = Head(found[-1].started_at, found[-1].trace_id)
        heads += theirs
    return sorted(heads, reverse=True)[:limit]
