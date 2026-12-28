# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""POST /api/v1/calls/add: the form fields, as one JSON object."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from ..transcript import has_speech, normalize
from . import records, speakers
from .base import ConnectorPlugin, ParseResult, SourceConfig

NO_TURNS = "The transcript has no agent or caller turns"
_OPTIONAL = ("ended_reason", "customer_number", "metadata", "dynamic_variables")


def calls_add_record(body: dict[str, Any], transcript: list[dict[str, Any]]) -> dict[str, Any]:
    rec: dict[str, Any] = {"external_id": str(body.get("external_id") or "").strip(), "transcript": transcript, "latency": {}}
    if body.get("duration_s") is not None:
        rec["duration_s"] = body["duration_s"]
    elif transcript and (transcript[-1].get("end_time") or 0) > 0:
        rec["duration_s"] = transcript[-1]["end_time"]
    # turns with no times (plain `Speaker: text` lines, or JSON without them) say nothing about the length: the
    # conversation keeps the duration it has (e.g. from its recording), and a new one has none
    if body.get("environment"):
        rec["environment"] = body["environment"]
    for key in _OPTIONAL:
        if body.get(key) is not None:
            rec[key] = body[key]
    if body.get("started_at") is not None:
        rec["call_started_at"] = datetime.fromisoformat(str(body["started_at"]))
    return rec


class CallsAdd(ConnectorPlugin):
    """The only format that gives a conversation without an id one: the route passes it as `options["generated_id"]`."""

    name = "calls_add"
    source = "api"
    declares = frozenset({"turn_text"})

    def refs(self, raw: bytes) -> list[str]:
        return records.ids(self.decode_json(raw).get("external_id"))

    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult:
        body = self.decode_json(raw)
        said = body.get("transcript")
        if problem := speakers.problem(said):
            return records.rejected("unknown_role", problem)
        try:
            transcript = normalize(said) if said else []
        except records.UNREADABLE as exc:
            return records.rejected("invalid_conversation", f"transcript: could not be read ({type(exc).__name__})")
        if said and not has_speech(transcript):
            return records.rejected("invalid_conversation", NO_TURNS)
        generated = str(config.options.get("generated_id") or "") or f"call-{uuid.uuid5(uuid.NAMESPACE_OID, raw.hex())}"
        return records.one(lambda: calls_add_record(body, transcript), source=self.source, config=config, what="a conversation",
                           sent_environment=True, generated_id=generated)
