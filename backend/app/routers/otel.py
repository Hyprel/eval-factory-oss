# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""OpenTelemetry trace intake (OTLP/HTTP).

An agent already instrumented for Langfuse or Arize Phoenix can point its stock OTLP/HTTP exporter here and
have its conversations stored, scored and shown as a span tree:

    POST /v1/traces                      protobuf or JSON, optionally gzip
    POST /api/public/otel/v1/traces      the same, on the path Langfuse exporters use
    GET  /api/v1/calls/{id}/spans        the stored spans of one conversation, ordered for a waterfall
    GET  /api/v1/traces                  the project's agent traces (OTLP and the platform's AI work), newest first
    GET  /api/v1/traces/{t}              one of them, in the waterfall shape

Spans are read by their attribute conventions: OpenInference (`openinference.span.kind`, `llm.*`, `input.value`,
`tool.name`, `session.id`), OpenTelemetry GenAI (`gen_ai.*`), Langfuse (`langfuse.observation.*`), LiveKit Agents
(`lk.*`) and ElevenLabs (`elevenlabs.*`). A trace is one exchange (caller turn, tool calls, agent turn) unless its
turn spans carry several, or the message history of its model calls shows several; those are then read one by one.
The traces that share a session id are one conversation, stored as a CallLog with source "otel". Its transcript,
timings and metadata are rebuilt from all stored spans after every batch, so batches that arrive late or out of order
converge on the same result.
"""
from __future__ import annotations

import contextlib
import logging
import zlib
from typing import Any, Callable, Iterable, Optional, TypedDict

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import analytics_store, raw_payloads
from ..connectors import records, registry
from ..connectors.base import ParsedConversation, PayloadUnreadable, Rejection, SourceConfig
from ..connectors.otlp import OtlpJson, OtlpProtobuf, TraceResult
from ..connectors.otlp_decode import (AGENT_KEYS, MAX_ATTR_CHARS, MAX_ITEMS, Derived, Malformed, RawSpan, _from_json, _from_protobuf,
                                      _json_value, _pb_value, _session_key, _span_fields, _text, bounded, clip, derive, when)
from ..telemetry import MAX_IO_CHARS
from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current_exporter
from ..enums import CallEnvironment, ExternalIdSource, PayloadStatus, StartedAtSource
from ..evalcore.schema import InternalNote, Step, ToolCall, ToolResult, Turn
from ..intake_body import BodyTooLarge, read_body
from ..models import Agent, CallLog, DeletedConversation, RawPayload, Span, utcnow
from ..raw_payloads import Original, keep
from ..services import context
from ..services import conversations as conversation_store
from ..services import ingest as ingestion
from ..services import deletion, trace_scoring
from ..services.errors import AnalyticsUnavailable
from ..services.ingest import INGEST_REFUSED, for_ingest_key, _scored_already, _scoring_inputs, _settle, _existing, add_source, lock, merge_metadata
from .compat import _agent

__all__ = ["MAX_ATTR_CHARS", "MAX_IO_CHARS", "when", "MAX_ITEMS", "Derived", "Malformed", "RawSpan", "_from_json", "_from_protobuf", "_json_value", "_pb_value",
           "_span_fields", "_rebuild", "_store", "bounded", "clip", "router"]


log = logging.getLogger(__name__)
router = APIRouter(route_class=DeclaredRoute)


class PartialSuccess(TypedDict):
    """OTLP's report of rejected spans. This server rejects a whole request or accepts it, so it is always empty."""


class OtlpExported(TypedDict):
    partialSuccess: PartialSuccess


MAX_BODY_BYTES = 20 * 1024 * 1024  # after decompression


async def _read_body(request: Request) -> bytes:
    too_big = HTTPException(413, f"The request body is larger than {MAX_BODY_BYTES} bytes")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise too_big
    try:
        raw = await read_body(request, MAX_BODY_BYTES)
    except BodyTooLarge as exc:
        raise too_big from exc
    encoding = request.headers.get("content-encoding", "").strip().lower()
    if encoding in ("", "identity"):
        return raw
    if encoding not in ("gzip", "x-gzip", "deflate"):
        raise HTTPException(415, "Unsupported Content-Encoding; send gzip or no compression")
    inflater = zlib.decompressobj(zlib.MAX_WBITS if encoding == "deflate" else 16 + zlib.MAX_WBITS)
    try:
        body = inflater.decompress(raw, MAX_BODY_BYTES + 1)  # never inflates past the cap
    except zlib.error as exc:
        raise HTTPException(400, f"The body is not valid {encoding}") from exc
    if len(body) > MAX_BODY_BYTES:
        raise too_big
    if not inflater.eof:
        raise HTTPException(400, "The compressed body is incomplete")
    return body


# storing a batch


def _chunks(items: list[str], size: int = 500) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _attach(db: Session, p: Principal, call: CallLog, policy_version: Optional[int]) -> Optional[Rejection]:
    """Add what a conversation's spans show (tool calls, their results, notes) to what another source wrote. An Ingest key
    adds only the kinds of step the conversation has none of."""
    spans = list(db.scalars(select(Span).where(Span.project_id == call.project_id, Span.call_log_id == call.id)).all())
    if not spans:  # they all moved to another conversation: what they had added goes with them
        conversation_store.drop_trace_steps(db, call)
        return None
    held = conversation_store.stored_steps(db, call)
    said = derive(spans)
    first = min(spans, key=lambda s: (bool(s.parent_span_id), s.start_time)).span_id
    steps: list[Step] = [s if s.span_id else s.model_copy(update={"span_id": first})
                         for s in [*conversation_store.steps_of_transcript(said.transcript), *said.notes]]
    kinds: tuple[tuple[type, ...], ...] = ((Turn,), (ToolCall, ToolResult), (InternalNote,))
    if p.intake_only:
        steps = [s for s in steps if not any(isinstance(s, kind) and any(isinstance(h, kind) and h.span_id is None for h in held) for kind in kinds)]
    if not any(not isinstance(s, Turn) for s in steps) and any(isinstance(h, Turn) for h in held):
        return None  # turns alone change nothing on a conversation that has its own
    conv = ParsedConversation(source_type=registry.OTLP_SOURCE, external_id=call.external_id, agent_id=call.agent_id, steps=sorted(steps, key=lambda s: s.start_ms or 0.0),
                              record={"external_id": call.external_id, "transcript": conversation_store.transcript_of_steps(steps)})
    sent_through_intake = call.intake
    result = ingestion.ingest_canonical(db, call.project_id, conv, via="otel", by=None, policy_version=policy_version, evaluate=False)
    call.intake = sent_through_intake  # adding spans does not change who may send the conversation again
    return result.rejection


SpanKey = tuple[str, str]  # (trace id, span id)


def _masked_ids(before: list[RawSpan], after: list[RawSpan]) -> tuple[dict[str, set[str]], dict[str, str]]:
    """What masking did to the ids of an export (its spans decoded `before` and `after`, in the same order): by trace id, the
    trace and session ids it had before; and each session id that changed, old to new."""
    former: dict[str, set[str]] = {}
    sessions: dict[str, str] = {}
    for a, b in zip(before, after, strict=True):
        was, now = _session_key([a]), _session_key([b])
        for old, new in ((a.trace_id, b.trace_id), (was, now)):
            if old != new:
                former.setdefault(b.trace_id, set()).add(old)
        if was != now:
            sessions[was] = now
    return former, sessions


def _ids_before_masking(format: str, masked: list[RawSpan], original: Original) -> tuple[dict[str, set[str]], dict[str, str]]:
    """`_masked_ids` of an export as it is delivered; the body as sent is decoded only when masking changed an id."""
    if original.policy_version is None or not _ids_rewritten(masked, original.sent):
        return {}, {}
    plugin = registry.PLUGINS[format]
    assert isinstance(plugin, (OtlpJson, OtlpProtobuf))
    return _masked_ids(plugin.decode(original.sent), masked)


def _ids_rewritten(masked: list[RawSpan], sent: bytes) -> bool:
    """Whether a trace or session id of the `masked` spans is not in the body as `sent`: then masking changed one, and `sent`
    has to be decoded as well to learn what it was."""
    hexed = sent.lower()
    return any(t.encode() not in hexed and bytes.fromhex(t) not in sent for t in {s.trace_id for s in masked}) \
        or any(key.encode() not in sent for s in {_session_key([s]) for s in masked} if (key := s))


def _held_under(db: Session, project_id: int, old: str, new: str, may: Callable[[CallLog], bool]) -> dict[str, CallLog]:
    """The OpenTelemetry conversations under `old` and `new` that `_take_name` changes: none when nothing is filed under `old`,
    or `may` refuses either."""
    found = {c.external_id: c for c in db.scalars(select(CallLog).where(CallLog.project_id == project_id, CallLog.source == "otel",
                                                                        CallLog.external_id.in_((old, new))))}
    return found if old in found and all(may(c) for c in found.values()) else {}


def _take_name(db: Session, project_id: int, old: str, new: str, batch: dict[int, dict[SpanKey, Span]], touch: Callable[[Optional[int]], None],
               may: Callable[[CallLog], bool] = lambda _: True) -> Optional[dict[int, int]]:
    """File the OpenTelemetry conversation under `old` under `new`, when `may` allows it for what is filed under either. Where
    there is one under `new` already, the first, with what was done to it, takes its spans. None when nothing was filed anew;
    else the conversations that became one (the one that goes -> the one that stays), for the caller to hand over."""
    found = _held_under(db, project_id, old, new, may)
    if (known := found.get(old)) is None:
        return None
    touch(known.id)
    merged: dict[int, int] = {}
    if (later := found.get(new)) is not None:  # stored a second time: left without spans, so it goes
        touch(later.id)
        for row in db.scalars(select(Span).where(Span.project_id == project_id, Span.call_log_id == later.id)):
            row.call_log_id = known.id
            batch.setdefault(known.id, {})[(row.trace_id, row.span_id)] = row
        later.external_id = f"merged:{later.id}"
        db.flush()
        merged[later.id] = known.id
    known.external_id = new
    db.flush()  # the conversations are looked for by their new ids next
    return merged


def _replace(db: Session, project_id: int, replaced: dict[SpanKey, SpanKey], renamed: dict[str, str], stored: dict[SpanKey, Span],
             already: dict[str, list[Span]], batch: dict[int, dict[SpanKey, Span]], touch: Callable[[Optional[int]], None]) -> dict[int, int]:
    """Masking replaced ids a saved payload had when it was stored (`replaced`: old to new; `renamed`: trace ids alone).
    The rows under the old ones go, and the batch stores those spans again. A conversation filed under a replaced trace id
    follows it, as do the payloads that name it. Spans of other payloads stay. Returns the conversations that became one:
    the one that goes -> the one that stays."""
    merged: dict[int, int] = {}
    for old, new in renamed.items():
        merged.update(_take_name(db, project_id, old, new, batch, touch) or {})
    if renamed:  # deleting the conversation finds its payloads by these
        for payload in db.scalars(select(RawPayload).where(RawPayload.project_id == project_id, RawPayload.source == "otel",
                                                           RawPayload.status != PayloadStatus.DELETED, RawPayload.refs.overlap(list(renamed)))):
            payload.refs = list(dict.fromkeys(renamed.get(ref, ref) for ref in payload.refs))
    for key, row in list(stored.items()):
        if row.source != "otel":
            continue
        if (new_key := replaced.get(key)) is not None:
            touch(row.call_log_id)
            already[new_key[0]].remove(row)
            del stored[key]
            db.delete(row)
        elif (parent := replaced.get((row.trace_id, row.parent_span_id))) and row.call_log_id:  # another payload's span
            row.parent_span_id = parent[1]  # only its parent's id follows
            touch(row.call_log_id)
            batch.setdefault(row.call_log_id, {})[key] = row
    db.flush()  # the conversations are looked for by their new ids next
    return merged


@ingestion._busy()  # a lock not got in time, or a deadlock: try again, and the payload waits for that
def _store(db: Session, p: Principal, raws: list[RawSpan], agent_ref: Optional[str], *, policy_version: Optional[int] = None,
           problems: Optional[list[Rejection]] = None, gone: Optional[set[str]] = None,
           replaced: Optional[dict[SpanKey, SpanKey]] = None, former: Optional[dict[str, set[str]]] = None,
           sessions: Optional[dict[str, str]] = None) -> list[int]:
    """Upsert the spans, attach each trace to its conversation and rebuild what changed. `replaced`: see `_replace`; a
    re-parse gives it, also when empty. Returns the ids of the conversations to score. Runs without awaiting, so batches
    never interleave. `former`, `sessions`: see `_masked_ids`. A conversation filed under a session id masking replaced
    follows it (an Ingest key's export only one it may send again)."""
    reparsed = replaced is not None
    replaced, former, sessions = replaced or {}, former or {}, sessions or {}
    by_trace: dict[str, list[RawSpan]] = {}
    for raw in raws:
        by_trace.setdefault(raw.trace_id, []).append(raw)
    stored: dict[tuple[str, str], Span] = {}
    already: dict[str, list[Span]] = {}  # what was stored for each of these traces before this batch
    renamed = {old: new for (old, _), (new, _) in replaced.items() if old != new}
    for ids in _chunks(list({*by_trace, *(t for t, _ in replaced)})):
        for row in db.scalars(select(Span).where(Span.project_id == p.project_id, Span.trace_id.in_(ids))):
            key = (row.trace_id, row.span_id)
            stored[key] = row
            # one under a replaced id counts for the trace it is part of now
            already.setdefault((replaced.get(key, key) if row.source == "otel" else key)[0], []).append(row)

    calls: dict[int, CallLog] = {}  # every conversation touched, including ones a trace moved away from
    created: set[int] = set()  # of those, the ones this batch created
    scored: dict[int, str] = {}  # what metrics read from each already-scored conversation, before this batch
    was: dict[int, tuple[Optional[int], Any]] = {}  # each one's agent, and the channel it named, before this batch
    by_session: dict[str, CallLog] = {}
    batch: dict[int, dict[tuple[str, str], Span]] = {}  # the span rows to write to ClickHouse, per conversation
    moved: dict[int, list[str]] = {}  # span keys that left a conversation
    into: dict[int, int] = {}  # a conversation that held spans of a trace -> the one that has the trace now
    agents: dict[str, Optional[int]] = {}

    def conversation(session: str, *, trace_id: str, held: Optional[CallLog], hint: str, agent: Optional[int], fallback: bool) -> Optional[CallLog]:
        call = by_session.get(session)
        if call is None or (held is not None and held.external_id == session and held.id != call.id):
            lock(db, p.project_id, session)
            # a trace stays where it already is; else it attaches only where there is no doubt
            call = held if held is not None and held.external_id == session else _existing(
                db, p.project_id, "otel", session, source_hint=hint, agent_id=agent)
            if call is None and any(ingestion.was_deleted(db, p.project_id, ref) for ref in (session, trace_id)):
                return None  # a deleted conversation is not recreated by its traces
            if call is None:
                first = min((when(r.start_ns or r.end_ns) for r in raws if r.start_ns or r.end_ns), default=None)
                call = CallLog(project_id=p.project_id, source="otel", external_id=session, intake=True,
                               external_id_source=ExternalIdSource.TRACE_FALLBACK if fallback else ExternalIdSource.PROVIDED,
                               started_at=first or utcnow(), started_at_source=StartedAtSource.PROVIDED if first else StartedAtSource.RECEIVED)
                said = next((str(v) for r in raws if (v := r.resource.get("deployment.environment.name"))), "")
                call.environment = CallEnvironment(records.environment(said, "unknown"))
                db.add(call)
                db.flush()
                created.add(call.id)
            else:
                if p.intake_only and registry.enriches(call.source):
                    for_ingest_key(db, call)
                if call.id not in calls and _scored_already(call):
                    scored[call.id] = _scoring_inputs(call)
            by_session[session] = call
            calls[call.id] = call
            was.setdefault(call.id, (call.agent_id, conversation_store.named_channel(call)))
        return call

    def agent_id(ref: Any) -> Optional[int]:
        ref = _text(ref).strip()[:200]
        if ref and ref not in agents:
            found = _agent(db, p, ref)
            agents[ref] = found.id if found else None
        return agents.get(ref)

    names: Optional[dict[str, int]] = None

    def existing_call(call_id: Optional[int]) -> Optional[CallLog]:
        call = db.get(CallLog, call_id) if call_id else None
        return call if call is not None and call.project_id == p.project_id else None

    def agent_named(name: Any) -> Optional[int]:
        nonlocal names
        if names is None:
            names = {}
            for a in db.scalars(select(Agent).where(Agent.project_id == p.project_id).order_by(Agent.id)):
                names.setdefault(a.name.strip().lower(), a.id)
        return names.get(_text(name).strip().lower()) if name else None

    def touch(call_id: Optional[int]) -> None:
        if (call := existing_call(call_id)) is not None and call.id not in calls:
            if _scored_already(call):
                scored[call.id] = _scoring_inputs(call)
            calls[call.id] = call

    planned: list[tuple[str, list[RawSpan], list[Span], str, Optional[CallLog], bool, set[int]]] = []
    for trace_id, spans in by_trace.items():
        before = already.get(trace_id, [])
        session = _session_key(spans)
        homes = [row.call_log_id for row in before if row.call_log_id]
        if replaced:  # a re-parse of a trace in two conversations: a session's keeps it, not one named by a trace id
            homes.sort(key=lambda i: (c := existing_call(i)) is not None and c.external_id in (trace_id, *renamed))
        if p.intake_only and before:
            # an Ingest key adds to the traces it sent. It does not touch spans of our own making, and a session id that
            # arrives late moves only a trace still filed under its own id, never one out of another conversation
            owner = existing_call(next(iter(homes), None))
            if any(row.source != "otel" for row in before):
                raise HTTPException(409, INGEST_REFUSED)
            platform = owner is not None and not registry.enriches(owner.source)
            if owner is not None and not platform:
                for_ingest_key(db, owner)
            if owner is not None and (platform or owner.external_id != trace_id):
                session = owner.external_id
        held = existing_call(next(iter(homes), None))
        fallback = False
        if not session:
            # no session id in this batch: stay with the conversation the trace already belongs to
            session, fallback = (held.external_id, False) if held else (trace_id, True)
        session = renamed.get(session, session)
        planned.append((trace_id, spans, before, session, held, fallback, set(homes)))
    # every conversation of the batch is locked in one order, so two batches that share some cannot wait for each other
    for session in sorted({plan[3] for plan in planned} | set(renamed) | set(renamed.values()) | set(sessions) | set(sessions.values())
                          | {ref for refs in former.values() for ref in refs}):
        lock(db, p.project_id, session)
    # a deletion that held one of these locks has committed by now: what it took is not there to move or replace. A merge
    # leaves no mark: its stale rows fail the write, and `_export` goes again with where the spans are now
    read = {row.call_log_id for row in stored.values() if row.call_log_id}
    removed = set(db.scalars(select(DeletedConversation.conversation_id).where(
        DeletedConversation.project_id == p.project_id, DeletedConversation.conversation_id.in_(read)))) \
        - set(db.scalars(select(CallLog.id).where(CallLog.id.in_(read))))
    for key, row in list(stored.items()):
        if row.call_log_id in removed:
            del stored[key]
            already[(replaced.get(key, key) if row.source == "otel" else key)[0]].remove(row)
            db.expunge(row)

    def may_take(call: CallLog) -> bool:
        return not p.intake_only or ingestion.from_intake(db, call)

    # the issues that cite a conversation about to be renamed or merged, before a row of it is changed, as a deletion does. None
    # can appear under an old id from here on: whoever files one there takes that id's lock, held above
    if taken_over := [c.id for pairs, may in ((renamed, lambda _: True), (sessions, may_take)) for old, new in pairs.items()
                      for c in _held_under(db, p.project_id, old, new, may).values()]:
        deletion.lock_cited(db, p.project_id, taken_over)
    merged = _replace(db, p.project_id, replaced, renamed, stored, already, batch, touch) if replaced else {}

    followed: dict[str, str] = {}
    for old, new in sorted(sessions.items()):
        if (taken := _take_name(db, p.project_id, old, new, batch, touch, may_take)) is not None:
            merged.update(taken)
            followed[old] = new
    into.update(merged)

    for trace_id, spans, before, session, held, fallback, homes in planned:
        filed = followed.get(session, session)  # the id of one read from a conversation that was filed under the old id
        homes -= removed
        held = None if held is not None and held.id in removed else held
        # agent: ?agent_id= / X-Agent-Id, then an agent id attribute on a span or the resource, then service.name
        found = agent_id(agent_ref)
        for source in ("attrs", "resource"):
            for key in AGENT_KEYS:
                found = found or next((hit for s in spans if (hit := agent_id(getattr(s, source).get(key)))), None)
        hint = next((_text(v).strip() for s in spans for at in (s.attrs, s.resource) if (v := at.get("hyprel.source"))), "")
        # a person deleted it under an id it had before masking, nothing of the trace is stored, and `conversation` would
        # find no living one to file it under: it stays deleted
        had = former.get(trace_id, set())
        deleted = not homes and any(ingestion.was_deleted(db, p.project_id, ref) for ref in had) and (
            by_session.get(filed) or _existing(db, p.project_id, "otel", filed, source_hint=hint, agent_id=found)) is None
        call = None if deleted else conversation(filed, trace_id=trace_id, held=held, hint=hint, agent=found, fallback=fallback)
        if call is None:
            if gone is not None:
                gone.add(trace_id)
            continue
        into.update((previous_id, call.id) for previous_id in homes - {call.id})
        for row in before:  # a session id that arrived late moves the whole trace
            if row.call_log_id != call.id:
                previous = existing_call(row.call_log_id)
                if previous is not None:
                    calls.setdefault(previous.id, previous)
                    moved.setdefault(previous.id, []).append(f"{row.trace_id}:{row.span_id}")
                row.call_log_id = call.id
                batch.setdefault(call.id, {})[(row.trace_id, row.span_id)] = row

        found = found or next((hit for s in spans if (hit := agent_named(s.resource.get("service.name")))), None)
        # a platform's conversation keeps its agent: a trace only fills a gap there
        call.agent_id = (call.agent_id or found) if p.intake_only or not registry.enriches(call.source) else (found or call.agent_id)

        for raw in spans:
            row = stored.get((trace_id, raw.span_id))
            if row is not None and p.intake_only and not registry.enriches(call.source):
                continue  # an Ingest key adds to a platform's conversation, never rewrites
            if row is None:
                row = Span(project_id=p.project_id, trace_id=trace_id, span_id=raw.span_id)
                db.add(row)
                stored[(trace_id, raw.span_id)] = row
            for column, value in _span_fields(raw, utcnow()).items():
                setattr(row, column, value)
            row.call_log_id = call.id
            batch.setdefault(call.id, {})[(trace_id, raw.span_id)] = row
        add_source(db, call.id, "otel")

    db.flush()
    left = [(conversation_store.ref_of(previous), keys) for previous_id, keys in moved.items() if (previous := calls.get(previous_id)) is not None]
    to_score = []
    emptied: list[analytics_store.ConversationRef] = []
    dropped: list[CallLog] = []  # left without spans
    let_go: list[int] = []  # recordings no conversation holds after a merge
    for call in calls.values():
        rows = list(batch.get(call.id, {}).values())
        agent_before, name_before = was.get(call.id) or (call.agent_id, conversation_store.named_channel(call))  # else only moved from
        if not registry.enriches(call.source):  # another source says what was said; the trace adds what it does not have
            channel = call.channel
            conversation_store.settle_channel(db, call, agent_before=agent_before)
            for row in rows:
                row.agent_id = call.agent_id
            conversation_store.ensure_in_clickhouse(db, call)
            conversation_store.write_spans(call, rows)
            db.flush()
            if replaced:  # what the replaced spans had added goes; `_attach` adds it again under the new ids
                conversation_store.drop_trace_steps(db, call, {old for (_, old), (_, new) in replaced.items() if old != new})
            if (problem := _attach(db, p, call, policy_version)) is not None and problems is not None:
                problems.append(problem)
            conversation_store.write_fact(db, call)
            if call.channel != channel:  # nothing scores it again here, and its stored results carry the channel
                conversation_store.restamp(call)
        elif _rebuild(db, call, agent_before=agent_before, name_before=name_before):
            context.pin(db, call, first=call.id in created)
            conversation_store.write_spans(call, rows)
            # the same spans again (unchanged inputs, already scored): nothing to score
            scoring = any(t["role"] in ("agent", "caller") for t in conversation_store.mirrored(call)) and scored.get(call.id) != _scoring_inputs(call)
            if scoring:
                to_score.append(call.id)
            _settle(call, scoring)  # no turns yet (e.g. tool spans only): stored, not left looking in progress
            conversation_store.write_fact(db, call)
        else:  # every span moved to another conversation
            trace_scoring._cancel(call.id)
            dropped.append(call)
    for call in dropped:  # once the others are rebuilt
        if (reparsed or call.id in merged) and call.id in into:  # two conversations became one: what was given to this one stays
            let_go += deletion.hand_over(db, call, calls[into[call.id]])
        emptied += deletion.remove(db, call.project_id, [call.id], reason="merged").refs
        db.expunge(call)
    if replaced:  # a re-parse: the old rows leave ClickHouse first. When it cannot be asked, nothing is stored and the payload waits
        old_keys = [f"{trace}:{span}" for trace, span in replaced]
        for ref, keys in [*left, *((conversation_store.ref_of(c), old_keys) for c in calls.values() if c in db)]:
            analytics_store.delete_spans(ref, keys)
        left = []
    # a re-parse, or two conversations that became one: what goes leaves ClickHouse first too, or a result handed over would
    # count twice. Its results stay until after the commit: should that fail, the next try still has them to hand over
    if emptied and (reparsed or merged):
        analytics_store.delete_conversations(emptied, keep_results=True)
    db.commit()
    raw_payloads.purge(let_go)
    # only now: a commit that failed must not have taken the spans from where Postgres still has them
    for ref, keys in left:
        try:
            analytics_store.delete_spans(ref, keys)
        except AnalyticsUnavailable:  # the move stands; the old copy stays until it is swept
            log.warning("moved spans of conversation %s were not removed", ref.id, exc_info=True)
    if emptied:
        with contextlib.suppress(AnalyticsUnavailable):  # already gone from Postgres, so nothing reads it
            analytics_store.delete_conversations(emptied)
    return to_score


def _rebuild(db: Session, call: CallLog, *, agent_before: Optional[int] = None, name_before: Any = None) -> bool:
    """Derive the conversation from all of its stored spans, and give them its agent. False when it has none left."""
    spans = db.scalars(select(Span).where(Span.project_id == call.project_id, Span.call_log_id == call.id)).all()
    if not spans:
        return False
    for s in spans:
        s.agent_id = call.agent_id
    said = derive(spans)
    if said.system_prompt:
        call.agent_snapshot = {"system_prompt": said.system_prompt}
    call.duration_s = said.duration_s
    call.call_started_at = said.started_at
    call.latency = said.latency
    call.call_metadata = merge_metadata(call.call_metadata, said.metadata)  # keeps the server's keys (loop, moves, STT)
    conversation_store.settle_channel(db, call, agent_before=agent_before, renamed=conversation_store.named_channel(call) != name_before)
    ingestion.publish_trace(db, call, said.transcript, said.notes)
    return True


# endpoints


@router.post("/v1/traces", responses={200: {"content": {"application/x-protobuf": {"schema": {"type": "string", "format": "binary"}}}}})
@router.post("/api/public/otel/v1/traces", include_in_schema=False)
async def export_traces(request: Request, agent_id: Optional[str] = None, p: Principal = Depends(current_exporter), db: Session = Depends(get_db)) -> OtlpExported | Response:
    """OTLP/HTTP trace export. Authenticate with the project's API key: X-API-Key, Bearer, or Basic (key as password)."""
    media = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media not in ("application/x-protobuf", "application/protobuf", "application/json"):
        raise HTTPException(415, "Send OTLP as application/x-protobuf or application/json")
    as_json = media == "application/json"
    body = await _read_body(request)
    ref = agent_id or request.headers.get("x-agent-id")
    found = _agent(db, p, ref) if ref else None
    async with keep(p.project_id, "otel", "otlp_traces_json" if as_json else "otlp_traces_protobuf", body,
                    agent_id=found.id if found else None, db=db, by=p) as original:
        return _export(db, p, original.body, as_json, ref, original)


def _export(db: Session, p: Principal, body: bytes, as_json: bool, ref: Optional[str], original: Original) -> OtlpExported | Response:
    plugin = registry.PLUGINS["otlp_traces_json" if as_json else "otlp_traces_protobuf"]
    try:
        parsed = plugin.parse(body, SourceConfig())
    except PayloadUnreadable as exc:
        raise HTTPException(400, str(exc)) from exc
    assert isinstance(parsed, TraceResult)
    raws: list[RawSpan] = parsed.spans
    if raws:
        problems: list[Rejection] = list(parsed.report.rejected)
        gone: set[str] = set()  # traces of deleted conversations
        former, sessions = _ids_before_masking(plugin.name, raws, original)
        try:
            touched = _store(db, p, raws, ref, policy_version=original.policy_version, problems=problems, gone=gone, former=former, sessions=sessions)
        except IntegrityError:  # another worker stored the same conversation or span first: take its rows and go again
            db.rollback()
            problems[:] = parsed.report.rejected
            gone.clear()
            touched = _store(db, p, raws, ref, policy_version=original.policy_version, problems=problems, gone=gone, former=former, sessions=sessions)
        if gone == {raw.trace_id for raw in raws}:
            original.deleted()
        elif problems:
            original.rejected(problems[0])
        else:
            original.stored()
        for call_id in touched:
            trace_scoring._schedule(call_id)
    else:
        original.not_stored("no spans")
    if as_json:
        return {"partialSuccess": {}}
    return Response(content=ExportTraceServiceResponse().SerializeToString(), media_type="application/x-protobuf")
