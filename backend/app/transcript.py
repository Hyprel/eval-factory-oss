# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The one transcript shape every intake path produces: [{role, content, start_time, end_time, data?}].

Roles are `agent`, `caller`, `tool_call`, `tool_result` and `system`. Platform readers (Vapi, ElevenLabs, Retell, OTel) build
their tool turns with `tool_call` and `tool_result`; anything role-labelled goes through `normalize`.
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Optional

from .evalcore.normalize import clock_times, iso_seconds, timestamp_seconds

if TYPE_CHECKING:
    from .models import TranscriptTurn

AGENT_ROLES = {"agent", "assistant", "bot", "ai", "main agent"}
CALLER_ROLES = {"caller", "user", "customer", "human", "testing agent"}
HUMAN_AGENT_ROLES = {"human_agent", "human agent"}
SYSTEM_ROLES = {"system", "developer"}
_LINE = re.compile(r"\s*(?:\[(\d+):(\d+)\]\s*)?([A-Za-z ]+?)\s*:\s*(.+)")


def _parse(args: Any) -> Any:
    """Tool arguments sent as a JSON string become the object they encode; anything else is kept."""
    if not isinstance(args, str):
        return args
    try:
        return json.loads(args)
    except ValueError:
        return args


def tool_call(name: Any, args: Any, call_id: Any, t: float) -> TranscriptTurn:
    """A tool call turn: `name(args)` as content, the parsed arguments in data."""
    args = _parse(args)
    shown = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return {"role": "tool_call", "content": f"{name}({shown})", "start_time": float(t), "end_time": float(t),
            "data": {"id": call_id, "name": name, "arguments": args}}


def tool_result(result: Any, call_id: Any, t: float, name: Any = None, is_error: Optional[bool] = None) -> TranscriptTurn:
    """A tool result turn: the result as text, the raw value in data."""
    shown = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False) if result is not None else ""
    data = {"id": call_id, "name": name, "result": result}
    if is_error is not None:
        data["is_error"] = is_error
    return {"role": "tool_result", "content": shown, "start_time": float(t), "end_time": float(t), "data": data}


def _role(who: str) -> Optional[str]:
    if who in HUMAN_AGENT_ROLES:
        return "human_agent"
    return "agent" if who in AGENT_ROLES else "caller" if who in CALLER_ROLES else None


def has_speech(transcript: Any) -> bool:
    """Whether anyone spoke. System and tool turns alone are not a conversation: nothing to score."""
    return any(isinstance(t, dict) and t.get("role") in ("agent", "caller", "human_agent") for t in transcript or [])


def _from_text(raw: str) -> list[dict[str, Any]]:
    """Plain `Speaker: text` lines, optionally `[mm:ss]`-stamped. A line with no known speaker continues the turn above."""
    out: list[dict[str, Any]] = []
    for line in raw.splitlines():
        m = _LINE.match(line)
        role = _role(m.group(3).strip().lower()) if m else None
        if role is None:
            if out and line.strip():
                out[-1]["content"] += " " + line.strip()
            continue
        t = float(int(m.group(1)) * 60 + int(m.group(2))) if m.group(1) else 0.0
        out.append({"role": role, "content": m.group(4).strip(), "start_time": t, "end_time": t})
    return out


def _seconds(value: Any, base: float) -> float:
    """A time field as seconds from the start of the call; an ISO-8601 time counts from `base`."""
    if not value:
        return 0.0
    try:
        return float(value)
    except ValueError:
        at = iso_seconds(value)
        if at is None:
            raise
        return round(at - base, 3)


def _start(item: dict[str, Any], base: float) -> float:
    for key in ("start_time", "secondsFromStart", "start"):
        if key in item:
            return _seconds(item[key], base)
    at = timestamp_seconds(item.get("timestamp"))
    return 0.0 if at is None else round(at - base, 3)


def normalize(raw: Any) -> list[dict[str, Any]]:
    """Our format, OpenAI-style messages, observability-platform or Vapi/Retell-style turns, or plain `Speaker: text` lines."""
    if isinstance(raw, str):
        return _from_text(raw)
    if not isinstance(raw, list):
        raise ValueError("transcript must be a list of turns or a string")
    out = []
    items = [m for m in raw if isinstance(m, dict)]
    base = min((t for m in items for t in clock_times(m)), default=0.0)
    called: dict[str, Any] = {}  # OpenAI call id -> the function's name, which its result message leaves out
    for item in items:
        who = str(item.get("role") or item.get("speaker") or "").lower()
        text = item.get("content") or item.get("message") or item.get("text") or ""
        start = _start(item, base)
        end = _seconds(item.get("end_time", item.get("end")), base) or start
        data = item.get("data") or {}
        if who in ("tool_call", "function call"):
            # some platforms send only data; build the `name(args)` text from it
            turn = tool_call(data.get("name"), data.get("arguments"), data.get("id"), start) if not text and data.get("name") else None
            out.append(turn or {"role": "tool_call", "content": str(text or data), "start_time": start, "end_time": start, "data": data})
        elif who in ("tool_result", "function call result") or (who == "tool" and data):
            if not text and "result" in data:
                text = data["result"] if isinstance(data["result"], str) else json.dumps(data["result"], ensure_ascii=False)
            out.append({"role": "tool_result", "content": str(text or data), "start_time": start, "end_time": start, "data": data})
        elif who == "tool":
            call_id = item.get("tool_call_id") or item.get("toolCallId")
            result = item["result"] if item.get("result") is not None else item.get("content")
            out.append(tool_result(result, call_id, start, called.get(str(call_id)) or item.get("name")))
        elif who in SYSTEM_ROLES and text:
            out.append({"role": "system", "content": str(text), "start_time": start, "end_time": end})
        elif role := _role(who):
            if text:
                out.append({"role": role, "content": str(text), "start_time": start, "end_time": end})
            calls = item.get("tool_calls") or item.get("toolCalls")
            for call in calls if isinstance(calls, list) else []:
                if not isinstance(call, dict):
                    continue
                fn = call["function"] if isinstance(call.get("function"), dict) else call
                called[str(call.get("id"))] = fn.get("name")
                out.append(tool_call(fn.get("name"), fn.get("arguments"), call.get("id"), start))
    return out
