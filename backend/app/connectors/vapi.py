# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Vapi: the end-of-call report its server URL gets, and one call of the list API."""
from __future__ import annotations

from collections import ChainMap
from collections.abc import Mapping
from typing import Any

from ..integrations.vapi import call_to_record
from . import records
from .base import ConnectorPlugin, ParseResult, SourceConfig


def vapi_message(d: dict[str, Any]) -> dict[str, Any]:
    return d.get("message") or d


def vapi_report_record(message: Mapping[str, Any]) -> dict[str, Any]:
    """The conversation record of a Vapi end-of-call report: its `call`, with the report's own fields as defaults."""
    extra = {"artifact": message.get("artifact") or {}}
    extra |= {key: message[key] for key in ("endedReason", "startedAt", "endedAt", "cost", "analysis") if message.get(key) is not None}
    return call_to_record(ChainMap(message.get("call") or {}, extra))


class VapiReport(ConnectorPlugin):
    name = "vapi_report"
    source = "vapi"
    declares = frozenset({"turn_text", "turn_timestamps", "tool_calls", "tool_results", "system_prompt", "audio", "end_reason"})

    def refs(self, raw: bytes) -> list[str]:
        return records.ids((vapi_message(self.decode_json(raw)).get("call") or {}).get("id"))

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        message = vapi_message(self.decode_json(raw))
        if not isinstance(message, dict):
            return records.rejected("invalid_conversation", "message: not an object")
        if message.get("type") != "end-of-call-report":
            return records.skipped("not an end-of-call report")
        return records.one(lambda: vapi_report_record(message), source=self.source, config=config, what="a Vapi end-of-call report")

    def inspect(self, data: dict[str, Any]) -> Any:
        return vapi_message(data).get("type"), vapi_report_record(vapi_message(data))


class VapiCall(ConnectorPlugin):
    name = "vapi_call"
    source = "vapi"
    declares = VapiReport.declares

    def refs(self, raw: bytes) -> list[str]:
        return records.ids(self.decode_json(raw).get("id"))

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        data = self.decode_json(raw)
        return records.one(lambda: call_to_record(data), source=self.source, config=config, what="a Vapi call")

    def inspect(self, data: dict[str, Any]) -> Any:
        return data.get("status"), call_to_record(data)
