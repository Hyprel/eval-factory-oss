# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Builds the `data` object every metric sees."""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import timezone
from typing import Any, Optional

ROLE_LABELS = {"agent": "Agent", "caller": "Caller", "tool_call": "Tool Call", "tool_result": "Tool Result", "system": "System", "human_agent": "Human agent"}


def mmss(seconds: Optional[float]) -> str:
    s = int(seconds or 0)
    return f"{s // 60:02d}:{s % 60:02d}"


def format_transcript(transcript: Sequence[Any]) -> str:
    lines = []
    for e in transcript or []:
        label = ROLE_LABELS.get(e.get("role"), e.get("role", "?"))
        lines.append(f"[{mmss(e.get('start_time'))}] {label}: {e.get('content', '')}")
    return "\n".join(lines)


def tool_calls(transcript: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Pair tool calls with their results."""
    calls, by_id = [], {}
    answered: set[int] = set()  # not `result is None`: a call may be answered with no value to record
    for e in transcript or []:
        d = e.get("data") or {}
        if e.get("role") == "tool_call":
            item = {"id": d.get("id"), "name": d.get("name"), "arguments": d.get("arguments"), "result": None, "time": e.get("start_time")}
            calls.append(item)
            if d.get("id"):
                by_id[d["id"]] = item
        elif e.get("role") == "tool_result":
            target = by_id.get(d.get("id")) or next((c for c in reversed(calls) if id(c) not in answered and c["name"] == d.get("name")), None)
            if target is None:
                target = next((c for c in reversed(calls) if id(c) not in answered), None)
            if target is not None:
                answered.add(id(target))
                target["result"] = d.get("result") if d.get("result") is not None else e.get("content") or None  # "" is a tool's answer only as `result`
                if d.get("is_error"):
                    target["is_error"] = True
    return calls


def talk_stats(transcript: Sequence[Mapping[str, Any]], duration: float) -> dict[str, Optional[float]]:
    agent = sum(max(0.0, (e.get("end_time") or 0) - (e.get("start_time") or 0)) for e in transcript if e.get("role") == "agent")
    caller = sum(max(0.0, (e.get("end_time") or 0) - (e.get("start_time") or 0)) for e in transcript if e.get("role") == "caller")
    return {
        "agent_talk_s": round(agent, 2),
        "caller_talk_s": round(caller, 2),
        "agent_turns": sum(1 for e in transcript if e.get("role") == "agent"),
        "caller_turns": sum(1 for e in transcript if e.get("role") == "caller"),
        "agent_words": sum(len((e.get("content") or "").split()) for e in transcript if e.get("role") == "agent"),
        "caller_words": sum(len((e.get("content") or "").split()) for e in transcript if e.get("role") == "caller"),
        "talk_ratio": round(agent / (agent + caller), 3) if (agent + caller) > 0 else None,
    }


def _utc_stamp(value: Any) -> str:
    """A datetime as "YYYY-MM-DDTHH:MM:SS" in UTC; a stored time without a zone is already UTC."""
    if value is None or value == "":
        return ""
    if hasattr(value, "isoformat"):
        if getattr(value, "tzinfo", None) is not None:
            value = value.astimezone(timezone.utc)
        return value.isoformat()[:19]
    return str(value)[:19]


def build_data(
    *,
    source: str,
    mode: str,  # voice | text
    transcript: Sequence[Mapping[str, Any]],
    duration_s: float,
    ended_reason: str,
    agent: Optional[Mapping[str, Any]] = None,
    latency: Optional[dict[str, Any]] = None,
    metadata: Optional[dict[str, Any]] = None,
    dynamic_variables: Optional[dict[str, Any]] = None,
    started_at: Any = None,
) -> dict[str, Any]:
    agent = agent or {}
    transcript = transcript or []
    return {
        "source": source,
        "mode": mode,
        "transcript": format_transcript(transcript),
        "transcript_json": transcript,
        "call_duration": round(float(duration_s or 0), 2),
        "call_end_reason": ended_reason or "",
        # when the call started, in UTC ("2026-12-09T05:51:04"); empty when it was not recorded
        "call_started_at": _utc_stamp(started_at),
        "agent_name": agent.get("name", ""),
        "agent_description": agent.get("description", ""),
        "agent_prompt": agent.get("description", "") or "",  # what code reads as call.agent_prompt (contract §3.3)
        "dynamic_variables": dynamic_variables or {},
        "metadata": metadata or {},
        "latency": latency or {},
        "tool_calls": tool_calls(transcript),
        "stats": talk_stats(transcript, duration_s),
        "metrics": {},  # filled with earlier metric results for metrics that depend on others
    }


_VAR = re.compile(r"\{\{\s*([\w.\-]+)\s*\}\}")


def referenced_vars(template: str) -> set[str]:
    return {m.group(1) for m in _VAR.finditer(template or "")}


def render_template(template: str, data: dict[str, Any], keep_missing: bool = False, shown: Optional[Callable[[str, Any], str]] = None) -> str:
    """Fill {{transcript}}, {{metadata.key}}, {{metrics.slug.value}} and friends.

    A placeholder with no value becomes empty, or stays as written when `keep_missing` is set. `shown(path, value)`
    writes a value some other way (the judge's prompt keeps every value on one line).
    """

    def lookup(path: str) -> Any:
        cur: Any = data
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return None
        return cur

    def sub(m: re.Match[str]) -> str:
        val = lookup(m.group(1))
        if val is None:
            return m.group(0) if keep_missing else ""
        if shown is not None:
            return shown(m.group(1), val)
        if isinstance(val, (dict, list)):
            return json.dumps(val, ensure_ascii=False, indent=1, default=str)
        return str(val)

    return _VAR.sub(sub, template or "")
