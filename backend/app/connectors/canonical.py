# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The `canonical` format: one `Conversation` as JSON, which is how a pulled conversation is masked, archived and parsed
(contract §7.7). Pure, as every plugin is."""
from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from ..evalcore.schema import Capability, Conversation
from .base import IntakeReport, ParseResult, PayloadUnreadable, Rejection, SourceConfig


def _object(raw: bytes) -> dict[str, Any]:
    try:
        data = json.loads(raw)
    except ValueError:
        raise PayloadUnreadable("not JSON") from None
    if not isinstance(data, dict):
        raise PayloadUnreadable("not a JSON object")
    return data


class Canonical:
    name = "canonical"
    source = "canonical"  # the conversation itself names its source
    declares: frozenset[Capability] = frozenset()

    def refs(self, raw: bytes) -> list[str]:
        try:
            external_id = _object(raw).get("external_id")
        except PayloadUnreadable:
            return []
        return [external_id] if isinstance(external_id, str) and external_id else []

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        data = _object(raw)
        try:
            conv = Conversation.model_validate_json(json.dumps(data), strict=True)
        except ValidationError as exc:
            where = ".".join(str(p) for p in exc.errors(include_input=False)[0]["loc"][:1]) or "conversation"
            rejection = Rejection(ref=(self.refs(raw) or ["conversation 1"])[0], reason_code="invalid_conversation", detail=f"{where}: is not valid")
            return ParseResult(conversations=[], report=IntakeReport(rejected=[rejection]))
        if config.agent_id is not None:
            conv = conv.model_copy(update={"agent_id": config.agent_id})
        return ParseResult(conversations=[conv], report=IntakeReport(accepted=1))


CANONICAL = Canonical()
