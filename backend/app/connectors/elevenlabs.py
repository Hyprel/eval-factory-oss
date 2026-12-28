# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ElevenLabs: the post-call webhook event, and one conversation of the list API."""
from __future__ import annotations

from typing import Any

from ..integrations.elevenlabs import conversation_to_record
from . import records
from .base import ConnectorPlugin, ParseResult, SourceConfig


class ElevenLabsEvent(ConnectorPlugin):
    name = "elevenlabs_event"
    source = "elevenlabs"
    declares = frozenset({"turn_text", "turn_timestamps", "tool_calls", "tool_results", "audio", "end_reason"})

    def refs(self, raw: bytes) -> list[str]:
        return records.ids((self.decode_json(raw).get("data") or {}).get("conversation_id"))

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        event = self.decode_json(raw)
        if event.get("type") != "post_call_transcription":
            return records.skipped(f"ignored: {event.get('type')}")
        data = event.get("data")
        if not isinstance(data, dict) or not data.get("conversation_id"):
            return records.rejected("missing_external_id", "data.conversation_id: the event has none")
        return records.one(lambda: conversation_to_record(data), source=self.source, config=config, what="an ElevenLabs conversation",
                           agent_ref=str(data.get("agent_id") or ""))

    def inspect(self, data: dict[str, Any]) -> Any:
        return data.get("type"), conversation_to_record(data.get("data") or {})


class ElevenLabsConversation(ConnectorPlugin):
    name = "elevenlabs_conversation"
    source = "elevenlabs"
    declares = ElevenLabsEvent.declares

    def refs(self, raw: bytes) -> list[str]:
        return records.ids(self.decode_json(raw).get("conversation_id"))

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        data = self.decode_json(raw)
        return records.one(lambda: conversation_to_record(data), source=self.source, config=config, what="an ElevenLabs conversation")

    def inspect(self, data: dict[str, Any]) -> Any:
        return conversation_to_record(data)
