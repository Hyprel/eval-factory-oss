# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Sarvam: the post-call webhook delivery, and an interaction with its transcript as Sync reads it."""
from __future__ import annotations

from typing import Any

from ..integrations import sarvam
from . import records
from .base import ConnectorPlugin, ParseResult, SourceConfig


def _interaction(d: dict[str, Any]) -> dict[str, Any]:
    return sarvam.interaction_to_record(d["interaction"], d["messages"], d.get("recording_url") or "")


class SarvamEvent(ConnectorPlugin):
    """The delivery names no recording: the server builds the link from the agent's settings (connectors/registry.py)."""

    name = "sarvam_event"
    source = "sarvam"
    declares = frozenset({"turn_text", "end_reason", "audio"})

    def refs(self, raw: bytes) -> list[str]:
        return records.ids(sarvam.bare_id(self.decode_json(raw).get("interaction_id")))

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        data = self.decode_json(raw)
        if not data.get("interaction_id"):
            return records.rejected("missing_external_id", "interaction_id: the delivery has none")
        if not data.get("app_id"):
            return records.rejected("invalid_conversation", "app_id: the delivery has none")
        return records.one(lambda: sarvam.webhook_to_record(data, str(config.options.get("recording_url") or "")), source=self.source,
                           config=config, what="a Sarvam interaction", agent_ref=str(data["app_id"]))

    def inspect(self, data: dict[str, Any]) -> Any:
        return data.get("app_id"), sarvam.webhook_to_record(data)


class SarvamInteraction(ConnectorPlugin):
    name = "sarvam_interaction"
    source = "sarvam"
    declares = SarvamEvent.declares

    def refs(self, raw: bytes) -> list[str]:
        return records.ids(sarvam.bare_id((self.decode_json(raw).get("interaction") or {}).get("interaction_id")))

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        data = self.decode_json(raw)
        return records.one(lambda: _interaction(data), source=self.source, config=config, what="a Sarvam interaction")

    def inspect(self, data: dict[str, Any]) -> Any:
        return sarvam.is_final(data.get("interaction") or {}), _interaction(data)
