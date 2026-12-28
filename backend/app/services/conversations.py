# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A conversation's content, in the two places it lives until step 5d: the steps in ClickHouse under
`call_logs.content_version`, and the old `call_logs.transcript` mirror that scoring and the loop still read.

Readers use `transcripts_of` (many at once) or `read_conversation`; writers use `set_transcript` or `publish`. Steps are
written to ClickHouse first, under a new version, and the Postgres commit then points at it (contract §4.6).

A conversation stored before ClickHouse may be unmasked in Postgres, which stays as it is. What is copied from it is
masked here, with the project's policy (contract §4.8)."""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional, cast

from sqlalchemy import ARRAY, BigInteger, ColumnElement, case, event, exists, func, literal, literal_column, select, tuple_
from sqlalchemy import cast as cast_
from sqlalchemy.orm import Session, defer, object_session

from .. import analytics_store, intake_mask
from ..analytics_store import ConversationFact, ConversationRef
from ..config import settings
from ..db import session_scope
from ..evalcore.normalize import infer_capabilities
from ..evalcore.schema import Conversation, Environment, InternalNote, Retrieval, Span, Step, ToolCall, ToolResult, Turn, normalize_steps
from ..enums import Channel, SpanStatus
from ..models import CONTENT_VERSION, Agent, CallLog, TranscriptTurn
from ..models import Span as SpanRow
from ..transcript import tool_call, tool_result
from . import jobs
from .errors import AnalyticsUnavailable

log = logging.getLogger(__name__)
_MOVED = "conversations.moved"  # versions that changed only the summary, until the commit

# Metadata keys the server writes (call_link, the loop, transcription, the recording's origin, results made on an
# earlier transcript): a sender's metadata never overwrites them, and they are not the conversation's own metadata
SERVER_METADATA = frozenset({"loop_examined", "linked_at", "moved_from", "stt_debug", "recording_source", "scores_stale", "audio_delivery"})

_TO_STEP = {"agent": "assistant", "caller": "user", "system": "system", "human_agent": "human_agent"}
_TO_TURN = {role: legacy for legacy, role in _TO_STEP.items()}


def _ms(seconds: Any) -> Optional[float]:
    return None if seconds is None else round(float(seconds) * 1000, 3)


_IN_STEP = {"role", "content", "start_time", "end_time", "data"}
_AS_SENT = "as_sent"
_DATA_IN_STEP = {"span_id", "id", "name", "arguments", "result", "is_error"}


def _extras(turn: Mapping[str, Any], data: Mapping[str, Any]) -> dict[str, Any]:
    """What a stored turn says that no field of a step holds (the words in their own script, a stand-in's mark), kept in the
    step's metadata."""
    more = {k: v for k, v in data.items() if k not in _DATA_IN_STEP or (k == "is_error" and v is False)}
    of_turn = {k: v for k, v in turn.items() if k not in _IN_STEP}
    return {_AS_SENT: {"turn": of_turn, "data": more}} if of_turn or more else {}


def steps_of_transcript(transcript: Sequence[Any]) -> list[Step]:
    """The steps a stored transcript says. A role it does not use is left out: intake refuses those earlier."""
    steps: list[Step] = []
    for t in transcript or []:
        if not isinstance(t, dict):
            continue
        role = str(t.get("role") or "")
        content = str(t.get("content") or "")
        sent = t.get("data")
        data: dict[str, Any] = sent if isinstance(sent, dict) else {}
        times: dict[str, Any] = {"start_ms": _ms(t.get("start_time")), "end_ms": _ms(t.get("end_time")),
                                 "span_id": str(data.get("span_id") or "") or None, "metadata": _extras(t, data)}
        call_id = str(data.get("id") or "")
        if role in _TO_STEP:
            steps.append(Turn(role=cast(Any, _TO_STEP[role]), content=content, **times))
        elif role == "tool_call":
            name = str(data.get("name") or content.partition("(")[0] or "tool")
            steps.append(ToolCall(call_id=call_id, name=name, arguments=data.get("arguments"), **times))
        elif role == "tool_result":
            failed = bool(data.get("is_error"))
            result = data.get("result") if data.get("result") is not None else content
            outcome: Literal["ok", "error"] = "error" if failed else "ok"
            steps.append(ToolResult(call_id=call_id, name=str(data.get("name") or ""), status=outcome,
                                    result=result, error=(content or "tool call failed") if failed else None, **times))
    return steps


def transcript_of_steps(steps: Sequence[Step], *, timed: bool = True) -> list[TranscriptTurn]:
    """The mirror of these steps: what was said and done. Notes, retrievals, spans and results nobody recorded are not
    part of it. `timed`: a turn without a time gets one; else it says that it has none."""
    out: list[TranscriptTurn] = []
    for s in steps:
        start = (s.start_ms or 0.0) / 1000
        if isinstance(s, Turn):
            out.append({"role": _TO_TURN[s.role], "content": s.content, "start_time": start,
                        "end_time": start if s.end_ms is None else s.end_ms / 1000})
        elif isinstance(s, ToolCall):
            out.append(tool_call(s.name, s.arguments, s.call_id or None, start))
        elif isinstance(s, ToolResult) and s.status != "not_recorded":
            out.append(tool_result(s.result, s.call_id or None, start, s.name or None, True if s.status == SpanStatus.ERROR else None))
        else:
            continue
        turn = cast("dict[str, Any]", out[-1])
        if not timed and isinstance(s, Turn):
            turn["start_time"], turn["end_time"] = (None if ms is None else ms / 1000 for ms in (s.start_ms, s.end_ms))
        sent = s.metadata.get(_AS_SENT) or {"turn": {}, "data": {}}
        data = {**sent["data"], **({"span_id": s.span_id} if s.span_id else {})}
        if data:  # kept in the mirror, which the steps are read back from
            turn["data"] = {**turn.get("data", {}), **data}
        turn.update(sent["turn"])
    return out


def ref_of(call: CallLog) -> ConversationRef:
    # a start the column cannot hold (stored before intake refused one) is cut to what it can, the same everywhere
    at = call.started_at.replace(tzinfo=timezone.utc) if call.started_at.tzinfo is None else call.started_at
    kept = min(max(at, analytics_store.FIRST_START), analytics_store.LAST_START)
    if kept != at:
        log.warning("conversation %s: a start of %s is out of range and is cut", call.id, at.isoformat())
    return ConversationRef(call.project_id, call.id, kept, call.content_version)


def span_step(row: SpanRow) -> Span:
    return Span(trace_id=row.trace_id, span_id=row.span_id, parent_span_id=row.parent_span_id or None, name=row.name or "",
                span_kind=row.kind or "OTHER", status=str(row.status or "unset"), started_at=row.start_time, ended_at=row.end_time,
                model=row.model or None, tokens_in=row.prompt_tokens, tokens_out=row.completion_tokens, input=row.input or "",
                output=row.output or "", attributes=row.attributes or {})


def legacy_spans(db: Session, call: CallLog) -> list[Span]:
    rows = db.scalars(select(SpanRow).where(SpanRow.call_log_id == call.id, SpanRow.source == "otel")
                      .order_by(SpanRow.start_time, SpanRow.id))
    return [span_step(r) for r in rows]


def _unmasked(call: CallLog) -> bool:
    """Whether its columns may hold what intake masks today: no intake that masks has written it."""
    return settings.pii_masking and call.last_ingested_at is None


def _masked_row(call: CallLog, transcript: Sequence[Any]) -> dict[str, Any]:
    """Masked together, so a name known from one field is masked in all."""
    return intake_mask.mask_record(call.project_id, {"transcript": list(transcript), "metadata": call.call_metadata or {},
                                                     "ended_reason": call.ended_reason or ""})


_masked_details: dict[tuple[int, str], tuple[dict[str, Any], str]] = {}  # (id, hash of the row's words) -> metadata, end reason


def _details(call: CallLog) -> tuple[dict[str, Any], str]:
    """The metadata and end reason that ClickHouse may have. Kept, because every result of a conversation asks for them."""
    if not _unmasked(call):
        return call.call_metadata or {}, call.ended_reason or ""
    said = json.dumps([call.transcript, call.call_metadata, call.ended_reason], default=str)
    key = (call.id, hashlib.sha256(said.encode()).hexdigest())
    if (found := _masked_details.get(key)) is None:
        row = _masked_row(call, mirrored(call))
        if len(_masked_details) >= 1000:
            _masked_details.clear()
        found = _masked_details[key] = row["metadata"], row["ended_reason"]
    return found


Details = tuple[dict[str, Any], str]  # the metadata and end reason that ClickHouse may have


def details(call: CallLog) -> Details:
    """For a caller that masks before it locks: the cache may have been emptied by the time it writes."""
    return _details(call)


@event.listens_for(CallLog.last_ingested_at, "set")
def _first_masked_intake(call: CallLog, *_: Any) -> None:
    """Intake that masks takes over a row from before masking, and stamps it before it merges what it was sent: what the row
    says of itself is masked first, or the merge would carry it to ClickHouse as it is."""
    if call.id is None or not _unmasked(call):  # pyright: ignore[reportUnnecessaryComparison] - not stored yet
        return
    metadata, ended_reason = _details(call)
    kept = {k: v for k, v in (call.call_metadata or {}).items() if k in SERVER_METADATA}
    call.call_metadata, call.ended_reason = {**metadata, **kept}, ended_reason


def _own_steps(call: CallLog) -> list[Step]:
    """What the mirror says, as it may be copied."""
    return steps_of_transcript(_masked_row(call, mirrored(call))["transcript"] if _unmasked(call) else call.transcript or [])


def stored_steps(db: Session, call: CallLog) -> list[Step]:
    """What is visible now, without spans."""
    if not call.content_version:
        return normalize_steps(Conversation(source_type=call.source, external_id=call.external_id, steps=_own_steps(call))).steps
    return [s for s in analytics_store.read_steps([ref_of(call)])[call.id] if not isinstance(s, Span)]


def drop_trace_steps(db: Session, call: CallLog, span_ids: Optional[set[str]] = None) -> None:
    """Take away what traces added to a conversation, of these spans or of all; what a platform said stays."""
    def stays(span_id: Any) -> bool:
        return not span_id or (span_ids is not None and span_id not in span_ids)

    held = stored_steps(db, call)
    kept = [s for s in held if stays(s.span_id)]
    if len(kept) != len(held):
        call.transcript = [t for t in call.transcript or [] if stays((t.get("data") or {}).get("span_id"))]
        publish(db, call, kept)


def channel_of(call: CallLog) -> Literal["text", "voice"]:
    """The one channel rule (bucket3-contract.md §2.8): the column alone is not enough, it defaults to voice."""
    return "text" if call.channel == Channel.CHAT or named_channel(call) in analytics_store.TEXT_CHANNELS else "voice"


def named_channel(call: CallLog) -> Any:
    """The channel the conversation's own metadata names, if it names one."""
    return (call.call_metadata or {}).get("channel")


def stored_channel(call: CallLog) -> Channel:
    """`channel_of` as call_logs and ClickHouse hold it."""
    return Channel.CHAT if channel_of(call) == "text" else Channel.VOICE


def settle_channel(db: Session, call: CallLog, *, agent_before: Optional[int], renamed: bool = False) -> None:
    """Set call_logs.channel once a delivery's agent and metadata are both on the row (contract §2.8). `agent_before`: the
    agent it had until now; `renamed`: it was stored already, and now names another channel, or one where it named none.

    One that names no channel takes its agent's, the first time it has an agent: a later change of the agent's channel, or a
    move to another agent, changes nothing. What a later delivery names counts over what was stored."""
    said = named_channel(call)
    if said and renamed:
        call.channel = Channel.CHAT if said in analytics_store.TEXT_CHANNELS else Channel.VOICE
    elif not said and agent_before is None and call.agent_id is not None and db.get_one(Agent, call.agent_id).channel == Channel.CHAT:
        call.channel = Channel.CHAT
    else:
        call.channel = stored_channel(call)


def read_conversation(db: Session, call: CallLog) -> Conversation:
    if call.content_version:
        steps = analytics_store.read_steps([ref_of(call)])[call.id]
    else:
        steps = [*stored_steps(db, call), *legacy_spans(db, call)]
    return Conversation(id=call.id, source_type=call.source, external_id=call.external_id, external_id_source=call.external_id_source.value,
                        tags=list(call.tags or []), channel=stored_channel(call).value,
                        environment=cast(Environment, call.environment.value), agent_id=call.agent_id,
                        agent_version=call.agent_version, started_at=call.started_at, end_reason=call.ended_reason or None,
                        recording_url=call.recording_url or "", customer_number=call.customer_number or "",
                        dynamic_variables=call.dynamic_variables or {}, latency=call.latency or {},
                        metadata=call.call_metadata or {}, steps=steps, capabilities=frozenset(cast(Any, call.capabilities or [])))


def transcript_of(db: Session, call: CallLog) -> list[TranscriptTurn]:
    return transcripts_of(db, [call])[call.id]


def transcripts_of(db: Session, calls: Sequence[CallLog]) -> dict[int, list[TranscriptTurn]]:
    """What was said and done in each: one question to ClickHouse per thousand conversations. One that is not copied yet is
    read from its old column."""
    steps = analytics_store.read_transcripts([ref_of(c) for c in calls if c.content_version])
    return {c.id: transcript_of_steps(steps[c.id], timed=False) if c.content_version else mirrored(c) for c in calls}


def spoken_turns(calls: Sequence[CallLog]) -> dict[int, int]:
    """How many turns the AI agent and the caller spoke in each."""
    counts = analytics_store.turn_counts([ref_of(c) for c in calls if c.content_version])
    return {c.id: counts[c.id] if c.content_version else sum(t.get("role") in ("agent", "caller") for t in mirrored(c)) for c in calls}


def first_customer_turns(calls: Sequence[CallLog]) -> dict[int, str]:
    """What the caller said first in each (the first turn of the caller, however short): one question for all that are copied,
    the old column for those that are not yet."""
    said = analytics_store.first_customer_turns([ref_of(c) for c in calls if c.content_version])
    return {c.id: said[c.id] if c.content_version else _first_caller_text(mirrored(c)) for c in calls}


def _first_caller_text(transcript: Sequence[Any]) -> str:
    first = next((t for t in transcript if isinstance(t, dict) and t.get("role") == "caller"), None)
    return first["content"] if first and isinstance(first.get("content"), str) else ""


def about(text_: str, start: datetime, end: Optional[datetime], project_id: int) -> ColumnElement[bool]:
    """SQL on CallLog: something said or done in the conversation has this text, in any case. Only conversations that began
    in the period, by the frozen start ClickHouse files them under."""
    found = analytics_store.search_text(project_id, text_, start, end)
    pairs = func.unnest(cast_([i for i, _ in found], ARRAY(BigInteger)), cast_([v for _, v in found], ARRAY(BigInteger))).table_valued("id", "version").render_derived()
    # an older version may still say what the visible one no longer does
    copied = tuple_(CallLog.id, CallLog.content_version).in_(select(pairs.c.id, pairs.c.version))
    like = "%" + text_.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    not_copied = (CallLog.content_version == 0) & (CallLog.started_at >= start) & said_like(like)
    return copied | (not_copied & (CallLog.started_at < end) if end is not None else not_copied)


def _iso(at: Optional[datetime]) -> Optional[str]:
    """A time as UTC to the microsecond: the stored one reads back in UTC, a sender's keeps its offset or has none
    (taken as UTC, as the database stores it)."""
    if at is None:
        return None
    at = at.replace(tzinfo=timezone.utc) if at.tzinfo is None else at.astimezone(timezone.utc)
    return at.isoformat(timespec="microseconds")


def scoring_inputs(call: CallLog) -> str:
    """What metrics read from a conversation (engine.data_for_call), as one comparable text."""
    meta = {k: v for k, v in (call.call_metadata or {}).items() if k not in SERVER_METADATA}
    duration = float(call.duration_s or 0)  # 5 before it is stored, 5.0 after
    return json.dumps([call.transcript, call.agent_id, duration, call.ended_reason, call.latency, meta,
                       call.dynamic_variables, _iso(call.call_started_at)], sort_keys=True, default=str)


def inputs_sha256(call: CallLog) -> str:
    """Kept with each result: a result stands only for the inputs it was made from."""
    return hashlib.sha256(scoring_inputs(call).encode()).hexdigest()


def flatten(metadata: Mapping[str, Any]) -> dict[str, str]:
    """A conversation's own metadata as ClickHouse keeps it."""
    return analytics_store.flatten_metadata({k: v for k, v in metadata.items() if k not in SERVER_METADATA})


def flat_metadata(call: CallLog) -> dict[str, str]:
    return flatten(_details(call)[0])


def write_fact(db: Session, call: CallLog, steps: Optional[Sequence[Step]] = None, spans: Sequence[Span] = (), *,
               held: Optional[Sequence[Step]] = None, masked: Optional[Details] = None) -> None:
    """The summary row of the visible version. `steps`: that version's, when the caller has them; `spans`: ones just
    delivered, which carry more than their Postgres mirror does. `held`: what ClickHouse has of a version that was never
    summarised, for a caller that asked for many conversations at once. `masked`: `details` of the row as it is now.

    A committed summary is never written over: one that differs goes, with the same steps, under a new version, so a
    commit that fails leaves the old one as it was."""
    if not call.content_version:
        return
    db.flush()
    ref = ref_of(call)
    first = held is not None
    if held is None:
        held = analytics_store.read_steps([ref])[call.id]
    if steps is None:
        steps = [s for s in held if not isinstance(s, Span)]
    counted = _counted_spans(legacy_spans(db, call), [s for s in held if isinstance(s, Span)], spans)
    turns = [s for s in steps if isinstance(s, Turn)]
    duration_ms = _duration_ms(call)
    human = sum(t.role == "human_agent" for t in turns)
    metadata, end_reason = masked or _details(call)
    fact = ConversationFact(
        project_id=call.project_id, conversation_id=call.id, started_at=ref.started_at,
        ended_at=min(ref.started_at + timedelta(milliseconds=duration_ms), analytics_store.LAST_START) if duration_ms else None,
        content_version=call.content_version,
        external_id=call.external_id, external_id_source=str(call.external_id_source or "provided"), source=call.source,
        channel=str(stored_channel(call)), environment=str(call.environment or "unknown"), agent_id=call.agent_id or 0,
        agent_version=call.agent_version or "", end_reason=end_reason, duration_ms=duration_ms,
        turn_count=len(turns), ai_turn_count=sum(t.role == "assistant" for t in turns), human_turn_count=human,
        tool_call_count=sum(isinstance(s, ToolCall) for s in steps),
        tool_error_count=sum(isinstance(s, ToolResult) and s.status == SpanStatus.ERROR for s in steps),
        interrupted_count=sum(bool(t.interrupted) for t in turns), has_human_handoff=bool(human),
        has_recording=bool(call.recording_path or call.recording_url),
        tokens_in=sum(s.tokens_in or 0 for s in counted), tokens_out=sum(s.tokens_out or 0 for s in counted),
        tokens_reasoning=sum(s.tokens_reasoning or 0 for s in counted),
        tokens_cached=sum(s.tokens_cached or 0 for s in counted), cost_usd=sum(s.cost_usd or 0 for s in counted),
        tags=list(call.tags or []), metadata=flatten(metadata))
    visible = None if first else analytics_store.read_fact(ref)
    if visible is not None:
        if analytics_store.same_fact(visible, fact):
            return
        before = call.content_version
        call.content_version = fact.content_version = next_version(db)
        analytics_store.write_steps(ref_of(call), steps)
        _moved(db, call, before)
    analytics_store.write_conversation(ref_of(call), fact)


def _counted_spans(rows: Sequence[Span], held: Sequence[Span], delivered: Sequence[Span]) -> list[Span]:
    """The spans a summary adds up: those Postgres has in this transaction. ClickHouse may also hold spans of a write that
    never committed; it only adds to a row's span what Postgres has no column for (reasoning and cached tokens, cost)."""

    def key(s: Span) -> tuple[str, str]:
        return s.trace_id[:32], s.span_id[:16]

    out = {key(s): s for s in rows}
    for s in held:
        if (row := out.get(key(s))) is not None and (row.tokens_in, row.tokens_out) == (s.tokens_in, s.tokens_out):
            out[key(s)] = s
    out.update({key(s): s for s in delivered})
    return list(out.values())


def _duration_ms(call: CallLog) -> int:
    """Intake refuses a length the column cannot hold; a row stored before that is cut to what it can."""
    ms = round(float(call.duration_s or 0) * 1000)
    if not 0 <= ms <= analytics_store.MAX_DURATION_MS:
        log.warning("conversation %s: a duration of %s s is out of range and is cut", call.id, call.duration_s)
    return min(max(0, ms), analytics_store.MAX_DURATION_MS)


def _moved(db: Session, call: CallLog, before: Optional[int], *, restamped: bool = False) -> None:
    """Once this session commits, bring the conversation's results to its new version (`before`: the one it had)
    and, when it `restamped`, to its new agent, environment and channel. A rollback leaves them as they were."""
    moved: dict[int, dict[str, Any]] = db.info.setdefault(_MOVED, {})
    entry = moved.setdefault(call.id, {"before": before, "restamp": None})
    entry["ref"] = ref_of(call)
    if restamped:
        entry["restamp"] = _place(call)
    if not event.contains(db, "after_commit", _committed):
        event.listen(db, "before_commit", _committing)
        event.listen(db, "after_commit", _committed)
        event.listen(db, "after_rollback", _rolled_back)


def _place(call: CallLog) -> dict[str, Any]:
    """Where the conversation and its results are counted."""
    return {"agent_id": call.agent_id, "agent_version": call.agent_version or "", "environment": str(call.environment),
            "channel": str(stored_channel(call))}


def _committing(db: Session) -> None:
    """The inputs as they are about to be committed: only results made from these are carried to the new version."""
    for call_id, entry in db.info.get(_MOVED, {}).items():
        call = db.get(CallLog, call_id)
        entry["inputs"] = inputs_sha256(call) if call is not None else ""


def _rolled_back(db: Session) -> None:
    db.info.pop(_MOVED, None)


def settle_move(call_id: int) -> None:
    """The `settle_move` job, queued with every move: what `_committed` does for a move, unless that has worked. The row is
    held, so a further move waits, and brings a job of its own."""
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.id == call_id).options(defer_mirror()).with_for_update(read=True)).first()
        if call is None or not call.content_version:
            return
        if analytics_store.misplaced(ref_of(call), **_place(call)):
            analytics_store.restamp(ref_of(call), **_place(call))


def _committed(db: Session) -> None:
    for entry in db.info.pop(_MOVED, {}).values():
        try:
            if entry["restamp"]:
                analytics_store.restamp(entry["ref"], **entry["restamp"])
            analytics_store.carry_scores(entry["ref"], entry["before"], entry["inputs"])
        except AnalyticsUnavailable:  # the commit stands: the results read as made on an earlier version
            log.warning("results of conversation %s were not moved to its new version", entry["ref"].id, exc_info=True)


def words_version(db: Session, call: CallLog) -> int:
    """The version the conversation's words are from: a change of only its summary does not count."""
    entry = db.info.get(_MOVED, {}).get(call.id)
    return entry["before"] if entry and entry["before"] is not None else call.content_version


def mirror_spans(db: Session, call: CallLog, spans: Sequence[Span]) -> None:
    """Keep the delivered spans in the `spans` table too, which screens read until B2-5."""
    for s in spans:
        trace_id, span_id = s.trace_id[:32], s.span_id[:16]
        row = db.scalars(select(SpanRow).where(SpanRow.project_id == call.project_id, SpanRow.trace_id == trace_id,
                                               SpanRow.span_id == span_id)).first()
        if row is None:
            row = SpanRow(project_id=call.project_id, trace_id=trace_id, span_id=span_id, source="otel")
            db.add(row)
        row.call_log_id, row.agent_id = call.id, call.agent_id
        row.parent_span_id, row.name, row.kind = (s.parent_span_id or "")[:16], s.name[:300], s.span_kind[:20]
        row.status = SpanStatus(s.status) if s.status in set(SpanStatus) else SpanStatus.UNSET
        row.start_time, row.end_time = s.started_at, s.ended_at or s.started_at
        row.duration_ms = (row.end_time - row.start_time).total_seconds() * 1000
        row.model, row.input, row.output, row.attributes = (s.model or "")[:200], s.input, s.output, s.attributes
        row.prompt_tokens, row.completion_tokens = s.tokens_in, s.tokens_out
        db.flush()


def publish(db: Session, call: CallLog, steps: Optional[Sequence[Step]] = None, *, fact: bool = True,
            held: Optional[Sequence[Step]] = None, masked: Optional[Details] = None) -> bool:
    """Make `steps` (by default what the mirror says, keeping stored notes and retrievals) the visible version, when they
    differ from it. The caller's commit does the pointing. True when a version was written. `held`, `masked`: as in `write_fact`."""
    db.flush()  # the row must have its id and started_at
    visible = stored_steps(db, call) if call.content_version else None
    if steps is None:
        steps = _own_steps(call)
        kept = [s for s in visible or [] if isinstance(s, (InternalNote, Retrieval))]
        steps = sorted([*steps, *kept], key=lambda s: s.start_ms or 0.0) if kept else steps
    conv = normalize_steps(Conversation(source_type=call.source, external_id=call.external_id, steps=list(steps),
                                        recording_url=call.recording_url or "", end_reason=call.ended_reason or None,
                                        agent_version=call.agent_version, metadata=call.call_metadata or {}))
    wanted = [s for s in conv.steps if not isinstance(s, Span)]
    if visible is not None and _same(visible, wanted):
        return False
    call.content_version = next_version(db)
    call.capabilities = sorted(infer_capabilities(conv))
    analytics_store.write_steps(ref_of(call), wanted)
    if fact:
        write_fact(db, call, wanted, held=held, masked=masked)
    return True


def _same(left: Sequence[Step], right: Sequence[Step]) -> bool:
    return [s.model_dump(mode="json") for s in left] == [s.model_dump(mode="json") for s in right]


def next_version(db: Session) -> int:
    return int(db.scalar(select(CONTENT_VERSION.next_value())) or 0)


def write_spans(call: CallLog, rows: Sequence[SpanRow]) -> None:
    if rows:
        analytics_store.write_spans(ref_of(call), [span_step(r) for r in rows])


def restamp(call: CallLog) -> None:
    """The conversation moved: its scores are counted for where it is now."""
    db = object_session(call)
    if call.content_version and db is not None:
        write_fact(db, call)
        _moved(db, call, None, restamped=True)
        jobs.enqueue(db, "settle_move", call_id=call.id)  # should ClickHouse fail right after the commit


def set_transcript(db: Session, call: CallLog, transcript: Sequence[Any]) -> None:
    """Replace the mirror and publish it."""
    call.transcript = list(transcript)
    publish(db, call)


def ensure_in_clickhouse(db: Session, call: CallLog) -> None:
    """Copy a row stored before ClickHouse (content_version 0) before its first change. A copy under way commits first:
    the row is locked, as writing to it would, and read again."""
    if call.content_version:
        return
    db.flush()
    if db.scalar(select(CallLog.id).where(CallLog.id == call.id).with_for_update(key_share=True)) is None:
        return  # deleted meanwhile
    db.refresh(call)
    if not call.content_version:
        copy_legacy(db, call, mirrored(call))


Masked = tuple[list[Step], list[Span]]  # what a first copy says of a conversation: its steps and its spans


def masked_copy(call: CallLog, transcript: Sequence[Any], spans: Sequence[Span]) -> Masked:
    """What `copy_legacy` writes. The slow part, which needs nothing locked."""
    masked = _masked_spans(call.project_id, spans)
    return steps_of_transcript(_masked_row(call, transcript)["transcript"]), masked


def copy_legacy(db: Session, call: CallLog, transcript: Sequence[Any], *, masked: Optional[Masked] = None,
                held: Optional[Sequence[Step]] = None, details: Optional[Details] = None) -> None:
    """Publish the first version of an older row, with its spans, all of it masked. Raises MaskingQuarantinedError, and copies
    nothing, when it cannot be masked. `masked`, `details`: `masked_copy` and `details` of
    the row as it is now. `held`: as in `write_fact`."""
    steps, spans = masked or masked_copy(call, transcript, legacy_spans(db, call))
    publish(db, call, steps, held=held, masked=details)
    if spans:
        analytics_store.write_spans(ref_of(call), spans)


def _masked_spans(project_id: int, spans: Sequence[Span]) -> list[Span]:
    if not settings.pii_masking or not spans:
        return list(spans)
    said = {str(i): {"name": s.name, "input": s.input, "output": s.output, "attributes": s.attributes} for i, s in enumerate(spans)}
    masked, _ = intake_mask.mask_delivery(project_id, "backfill", said)
    return [s.model_copy(update=masked[str(i)]) for i, s in enumerate(spans)]


# The mirror, for code that has a row in hand or asks Postgres about it (until step 5d)

def mirrored(call: Any) -> list[Any]:
    """A copy of the stored transcript of a CallLog, or of a stand-in carrying one."""
    return list(call.transcript or [])


def rewrite_mirror(call: CallLog, transcript: Sequence[Any]) -> None:
    """Replace a stored conversation's transcript and publish it. A row not in a session is only changed."""
    db = object_session(call)
    if db is None:
        call.transcript = list(transcript)
    else:
        set_transcript(db, call, transcript)


def defer_mirror() -> Any:
    """A query option: do not read the transcript."""
    return defer(CallLog.transcript)


def said_like(like: str) -> ColumnElement[bool]:
    """SQL: a turn's text (content) matches the escaped ILIKE pattern. Reads the decoded text, not the transcript's
    JSON, so Devanagari (stored as \\u escapes) is found and keys such as "role" match nothing. A transcript that is
    not a JSON array has no turns."""
    turns = case((func.json_typeof(CallLog.transcript) == "array", CallLog.transcript), else_=literal_column("'[]'::json"))
    turn = func.json_array_elements(turns).table_valued("value").alias("turn")
    return exists(select(literal_column("1")).select_from(turn).where(turn.c.value.op("->>")(literal("content")).ilike(like, escape="\\")))


def timing_rows(db: Session, *where: ColumnElement[bool]) -> Sequence[Any]:
    """(id, project id, transcript, metadata, recording path, external id, recording url) of the conversations selected."""
    q = select(CallLog.id, CallLog.project_id, CallLog.transcript, CallLog.call_metadata, CallLog.recording_path,
               CallLog.external_id, CallLog.recording_url)
    return db.execute(q.where(*where).order_by(CallLog.id)).all()


def replace_mirror(call: CallLog, transcript: Sequence[Any]) -> None:
    """Change the stored transcript of a row not yet copied to ClickHouse."""
    call.transcript = list(transcript)
