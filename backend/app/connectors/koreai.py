# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Kore.ai: a session with its messages, as Sync reads them."""
from __future__ import annotations

from typing import Any

from ..integrations import koreai
from . import records
from .base import ConnectorPlugin, ParseResult, SourceConfig


class KoreAiSession(ConnectorPlugin):
    name = "koreai_session"
    source = "koreai"
    declares = frozenset({"turn_text", "end_reason"})

    def refs(self, raw: bytes) -> list[str]:
        return records.ids((self.decode_json(raw).get("session") or {}).get("id"))

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        data = self.decode_json(raw)
        return records.one(lambda: koreai.session_to_record(data["session"], data["messages"]), source=self.source, config=config,
                           what="a Kore.ai session")

    def inspect(self, data: dict[str, Any]) -> Any:
        session = data.get("session") or {}
        return koreai.is_final(session), koreai.session_to_record(session, data.get("messages") or [])
