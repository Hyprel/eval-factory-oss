# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Raw turns of any intake shape as `TurnView`s, and which capabilities a conversation actually carries."""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any, Optional

from .schema import Capability, Conversation, Role, Step, ToolCall, ToolCallView, ToolResult, Turn, TurnView, UnknownRole

_ROLES: dict[str, Role] = {
    "system": "system", "developer": "system",
    "human_agent": "human_agent", "human agent": "human_agent",
    "user": "user", "caller": "user", "customer": "user", "human": "user", "testing agent": "user",
    "assistant": "assistant", "agent": "assistant", "bot": "assistant", "ai": "assistant", "model": "assistant", "main agent": "assistant",
    "tool": "tool", "function": "tool", "tool_result": "tool", "tool_call_result": "tool", "tool-call-result": "tool",
    "function call result": "tool",
}
_CALL_ROLES = {"tool_call", "tool_calls", "tool-calls", "tool_call_invocation", "function_call", "function call"}
_EVENT_CAPS: tuple[Capability, ...] = ("tool_calls", "tool_results")


def iso_seconds(value: Any) -> Optional[float]:
    """Seconds since 1970 of an ISO-8601 time; None for anything else."""
    if not isinstance(value, str):
        return None
    try:
        at = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).timestamp()


def _number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def timestamp_seconds(value: Any) -> Optional[float]:
    """A `timestamp` field: ISO-8601, or a unix time in seconds or milliseconds, as seconds since 1970."""
    number = _number(value)
    if number is None:
        return iso_seconds(value)
    return number / 1000 if number >= 1e11 else number if number >= 1e8 else None


def clock_times(item: Mapping[str, Any]) -> list[float]:
    """The absolute times one raw turn carries: times that are only meaningful counted from the earliest of them."""
    found = [iso_seconds(item.get("start_time")), iso_seconds(item.get("end_time")), timestamp_seconds(item.get("timestamp"))]
    return [t for t in found if t is not None]


def _ms(value: Any, base: float) -> Optional[float]:
    """A time field as milliseconds from the start: a number is seconds, a clock time counts from `base`."""
    number = _number(value)
    if number is not None:
        return round(number * 1000, 3)
    at = iso_seconds(value)
    return None if at is None else round((at - base) * 1000, 3)


def _times(item: Mapping[str, Any], base: float) -> tuple[Optional[float], Optional[float]]:
    start = _number(item.get("start_ms"))
    end = _number(item.get("end_ms"))
    words = item.get("words") or []
    if start is None:
        raw = next((item[k] for k in ("start_time", "secondsFromStart", "start") if item.get(k) is not None), None)
        if raw is None and words:
            raw = words[0].get("start")
        start = _ms(raw, base)
        if start is None and (stamp := timestamp_seconds(item.get("timestamp"))) is not None:
            start = round((stamp - base) * 1000, 3)
    if end is None:
        raw = next((item[k] for k in ("end_time", "end") if item.get(k) is not None), None)
        if raw is None and words:
            raw = words[-1].get("end")
        end = _ms(raw, base)
        duration = _number(item.get("duration"))  # Vapi, in milliseconds
        if end is None and duration is not None and start is not None:
            end = start + duration
    return start, end


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        bits = [p if isinstance(p, str) else p.get("text") or p.get("content") or "" for p in content if isinstance(p, (str, dict))]
        return "\n".join(b for b in bits if isinstance(b, str) and b)
    return json.dumps(content, ensure_ascii=False, default=str)


def _arguments(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            return value
    return value


def _call(raw: Mapping[str, Any]) -> ToolCallView:
    fn = raw.get("function") or raw
    return ToolCallView(call_id=str(raw.get("id") or raw.get("call_id") or raw.get("tool_call_id") or ""),
                    name=str(fn.get("name") or ""), arguments=_arguments(fn.get("arguments")))


def normalize_turns(raw_turns: Iterable[Any]) -> list[TurnView]:
    """OpenAI messages, our stored transcript, or Vapi / Retell turns. Times are milliseconds from the start of
    the conversation (ISO-8601 and unix times count from the earliest one seen). Items with neither text nor a tool call
    are left out; a role none of these use raises UnknownRole."""
    items = [m for m in raw_turns or [] if isinstance(m, Mapping)]
    base = min((t for m in items for t in clock_times(m)), default=0.0)
    turns: list[TurnView] = []
    calls: dict[str, ToolCallView] = {}

    for item in items:
        who = str(item.get("role") or item.get("speaker") or "").strip().lower()
        sent = item.get("data")
        data: Mapping[str, Any] = sent if isinstance(sent, Mapping) else {}
        sent_calls = item.get("tool_calls") or item.get("toolCalls")
        raw_calls = sent_calls if isinstance(sent_calls, list) else []
        content = _text(next((item[k] for k in ("content", "message", "text") if item.get(k) not in (None, "")), None))
        start, end = _times(item, base)
        call_id: Optional[str] = None
        name: Optional[str] = None
        made: list[ToolCallView] = [_call(c) for c in raw_calls if isinstance(c, Mapping)]
        role: Role
        if who in _CALL_ROLES:
            role = "assistant"
            if not made:
                source = data or item
                if source.get("name") or source.get("function"):
                    made = [_call(source)]
            if made:
                content = ""  # the `name(args)` text of a stored tool_call turn repeats the call
        elif who in _ROLES:
            role = _ROLES[who]
        else:
            raise UnknownRole(who, len(turns) + 1)

        if role == "tool":
            call_id = str(item.get("tool_call_id") or item.get("toolCallId") or data.get("id") or "") or None
            name = str(item.get("name") or data.get("name") or "") or None
            result = data.get("result") if data.get("result") is not None else item.get("result")
            if not content:
                content = _text(result)
            failed = data.get("is_error") or item.get("is_error") or item.get("successful") is False
            if call_id and (made_call := calls.get(call_id)) is not None:
                made_call.result = result if result is not None else content
                if failed:
                    made_call.error = content or "tool call failed"
        elif not content and not made:
            continue

        for call in made:
            if call.call_id:
                calls[call.call_id] = call
        span_id = item.get("span_id")
        turns.append(TurnView(idx=len(turns) + 1, role=role, content=content, tool_calls=made, tool_call_id=call_id, name=name,
                          start_ms=start, end_ms=end, span_id=str(span_id) if span_id else None))
    return turns


def steps_from_turns(views: Iterable[TurnView]) -> list[Step]:
    """The steps that `Conversation.turns` reads back as `views`."""
    steps: list[Step] = []
    failed: dict[str, str] = {}
    for view in views:
        times: dict[str, Any] = {"start_ms": view.start_ms, "end_ms": view.end_ms, "span_id": view.span_id}
        if view.role == "tool":
            error = failed.get(view.tool_call_id or "")
            steps.append(ToolResult(call_id=view.tool_call_id or "", name=view.name or "", status="error" if error else "ok",
                                    result=view.content, error=error, **times))
            continue
        if view.content or view.interrupted is not None or view.heard_content is not None:
            steps.append(Turn(role=view.role, content=view.content, interrupted=view.interrupted,
                              heard_content=view.heard_content, **times))
        for call in view.tool_calls:
            failed.update({call.call_id: call.error} if call.call_id and call.error else {})
            steps.append(ToolCall(call_id=call.call_id, name=call.name, arguments=call.arguments, **times))
    return steps


def infer_capabilities(conv: Conversation, *, declared_caps: frozenset[Capability] = frozenset()) -> frozenset[Capability]:
    """What a metric can rely on. A capability that is a value (text, times, a prompt, ...) counts only when the
    conversation carries it. An event (a tool call, a tool result) may simply not have happened, so a source that declares
    it records them counts too."""
    spoken = [t for t in conv.turns if t.role in ("user", "assistant", "human_agent")]
    kinds = {s.span_kind.upper() for s in conv.spans}
    calls = [c for t in conv.turns for c in t.tool_calls]
    observed: dict[Capability, bool] = {
        "turn_text": any(t.content.strip() for t in spoken),
        # all zeros is the filler an untimed transcript carries, not a time
        "turn_timestamps": any((t.start_ms or 0) > 0 or (t.end_ms or 0) > 0 for t in conv.turns),
        "tool_calls": bool(calls) or "TOOL" in kinds,
        "tool_results": any(t.role == "tool" for t in conv.turns) or any(c.result is not None or c.error for c in calls)
        or any(s.span_kind.upper() == "TOOL" and s.output for s in conv.spans),
        "system_prompt": any(t.role == "system" and t.content.strip() for t in conv.turns),
        "llm_spans": "LLM" in kinds,
        "retrieval_spans": bool(kinds & {"RETRIEVER", "RETRIEVAL"}),
        "audio": bool(conv.recording_url) or any(conv.metadata.get(k) for k in ("recording_url", "recording_path", "audio_url")),
        "end_reason": bool((conv.end_reason or "").strip()),
        "agent_version": bool((conv.agent_version or "").strip()),
    }
    return frozenset(c for c, seen in observed.items() if seen or (c in _EVENT_CAPS and c in declared_caps))
