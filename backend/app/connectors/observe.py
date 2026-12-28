# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The observability-style endpoint (/observability/v1/observe): a transcript in one of four shapes."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from ..integrations.elevenlabs import conversation_to_record
from ..integrations.vapi import messages_to_transcript
from ..transcript import has_speech, normalize, tool_call, tool_result
from . import records, speakers
from .base import ConnectorPlugin, ParseResult, SourceConfig

OBSERVE_SOURCES = ("vapi", "retell", "elevenlabs")
_ROLES = {"vapi": {"bot", "assistant", "user", "system", "tool", "tool_calls", "tool-calls", "tool_call_result", "tool-call-result"},
          "retell": {"agent", "user", "tool_call_invocation", "tool_call_result"},
          "elevenlabs": {"agent", "user"}}
NO_TURNS = "The transcript has no agent or caller turns. Check transcript_type and the role names."


def retell_to_transcript(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in items or []:
        role = m.get("role")
        words = m.get("words") or []
        start = float(words[0].get("start", 0)) if words else 0.0
        end = float(words[-1].get("end", start)) if words else start
        t = out[-1]["end_time"] if out else 0.0
        if role in ("agent", "user") and m.get("content"):
            out.append({"role": "agent" if role == "agent" else "caller", "content": m["content"], "start_time": start, "end_time": end})
        elif role == "tool_call_invocation":
            out.append(tool_call(m.get("name"), m.get("arguments"), m.get("tool_call_id"), t))
        elif role == "tool_call_result":
            out.append(tool_result(m.get("content", ""), m.get("tool_call_id"), t))
    return out


def observe_source(body: dict[str, Any]) -> str:
    kind = str(body.get("transcript_type") or "generic").lower()
    return kind if kind in OBSERVE_SOURCES else "api"


def _ts(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _transcript(kind: str, raw: Any) -> list[dict[str, Any]]:
    if kind == "vapi":
        return messages_to_transcript(raw or [])
    if kind == "retell":
        return retell_to_transcript(raw or [])
    if kind == "elevenlabs":
        return conversation_to_record({"transcript": raw or []})["transcript"]
    return normalize(raw or [])


def observe_record(body: dict[str, Any], transcript: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "external_id": str(body.get("call_id") or ""),
        "transcript": transcript,
        "duration_s": max((t.get("end_time") or t.get("start_time") or 0.0) for t in transcript),
        "ended_reason": body.get("call_ended_reason") or "",
        "recording_url": body.get("voice_recording_url") or "",
        "customer_number": body.get("customer_number") or "",
        "call_started_at": _ts(body.get("timestamp")),
        "latency": {},
        "metadata": body.get("metadata") if isinstance(body.get("metadata"), dict) else {},
        "dynamic_variables": body.get("dynamic_variables") if isinstance(body.get("dynamic_variables"), dict) else {},
        "environment": str(body.get("environment") or ""),
    }


class Observe(ConnectorPlugin):
    """The conversation's source_type is the body's `transcript_type` when it names a platform, else "api"."""

    name = "observe"
    source = "api"
    declares = frozenset({"turn_text"})

    def refs(self, raw: bytes) -> list[str]:
        return records.ids(self.decode_json(raw).get("call_id"))

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        body = self.decode_json(raw)
        source = observe_source(body)
        kind = source if source != "api" else "generic"  # any other name is the generic transcript
        said = body.get("transcript_json") or body.get("transcript")
        if problem := speakers.problem(said, _ROLES.get(kind)):
            return records.rejected("unknown_role", problem)
        try:
            transcript = _transcript(kind, said)
        except records.UNREADABLE as exc:
            return records.rejected("invalid_conversation", f"Could not read the transcript as '{kind}' ({type(exc).__name__})")
        if not has_speech(transcript):
            return records.rejected("invalid_conversation", NO_TURNS)
        return records.one(lambda: observe_record(body, transcript), source=source, config=config, what="a conversation",
                           sent_environment=True)

    def inspect(self, data: dict[str, Any]) -> Any:
        source = observe_source(data)
        said = data.get("transcript_json") or data.get("transcript")
        transcript = _transcript(source if source != "api" else "generic", said)
        return observe_record(data, transcript) if has_speech(transcript) else None
