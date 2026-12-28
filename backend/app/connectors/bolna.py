# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Bolna: one execution, as its webhook posts it and its API lists it."""
from __future__ import annotations

from typing import Any

from ..integrations import bolna
from . import records, speakers
from .base import ConnectorPlugin, ParseResult, SourceConfig


class BolnaExecution(ConnectorPlugin):
    name = "bolna_execution"
    source = "bolna"
    declares = frozenset({"turn_text", "audio", "end_reason"})

    def refs(self, raw: bytes) -> list[str]:
        return records.ids(self.decode_json(raw).get("id"))

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        data = self.decode_json(raw)
        if not data.get("id"):
            return records.rejected("missing_external_id", "id: the execution has none")
        if not bolna.is_final(data):
            return records.skipped("call still in progress")
        if detail := speakers.problem(data.get("transcript")):
            return records.rejected("unknown_role", detail)
        return records.one(lambda: bolna.execution_to_record(data), source=self.source, config=config, what="a Bolna execution")

    def inspect(self, data: dict[str, Any]) -> Any:
        return bolna.is_final(data), bolna.execution_to_record(data)
