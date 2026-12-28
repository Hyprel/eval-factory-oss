# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""From a platform reader's record to a parsed conversation, and the rejections a record can have."""
from __future__ import annotations

from typing import Any, Callable, Optional, cast

from fastapi import HTTPException

from ..enums import CallEnvironment
from ..evalcore.schema import Environment
from ..intake_body import storable_record
from ..services.conversations import steps_of_transcript
from .base import IntakeReport, ParsedConversation, ParseResult, Rejection, RejectionReason, SourceConfig

UNREADABLE = (AttributeError, TypeError, ValueError, KeyError, IndexError, OverflowError, OSError, RecursionError)


def rejected(reason: RejectionReason, detail: str, ref: str = "conversation 1") -> ParseResult:
    return ParseResult(conversations=[], report=IntakeReport(rejected=[Rejection(ref=ref, reason_code=reason, detail=detail)]))


def skipped(reason: str) -> ParseResult:
    """Nothing to keep, and nothing wrong: `reason` says why."""
    return ParseResult(conversations=[], report=IntakeReport(skipped=1, warnings=[reason]))


def environment(value: Any, default: Environment) -> Environment:
    said = str(value or "").strip().lower()
    if not said:
        return default
    return cast(Environment, said) if said in set(CallEnvironment) - {CallEnvironment.TEST} else "unknown"


def one(read: Callable[[], dict[str, Any]], *, source: str, config: SourceConfig, what: str, agent_ref: str = "",
        sent_environment: bool = False, generated_id: str = "") -> ParseResult:
    """The result for one record. `read` makes it; `sent_environment`: the payload may say where the conversation ran;
    `generated_id`: the id to give a record that has none (only /calls/add has one to give)."""
    try:
        record = dict(read())
    except UNREADABLE as exc:
        return rejected("invalid_conversation", f"the payload could not be read as {what} ({type(exc).__name__})")
    given = str(record.get("external_id") or "")
    if not given and not generated_id:
        return rejected("missing_external_id", "external_id: the payload has none")
    record["external_id"] = given or generated_id
    try:
        record = storable_record(record)
    except HTTPException as exc:
        return rejected("invalid_conversation", str(exc.detail))
    external_id = record["external_id"]
    where = environment(record.get("environment"), config.environment) if sent_environment else config.environment
    try:
        conv = ParsedConversation(
            source_type=source, external_id=external_id, external_id_source="provided" if given else "generated",
            agent_id=config.agent_id, channel=config.channel, environment=where, started_at=record.get("call_started_at"),
            end_reason=record.get("ended_reason"), recording_url=str(record.get("recording_url") or ""),
            customer_number=record.get("customer_number") or "", metadata=record.get("metadata") or {},
            dynamic_variables=record.get("dynamic_variables") or {}, latency=record.get("latency") or {},
            steps=steps_of_transcript(record.get("transcript") or []), record=record, agent_ref=agent_ref)
    except UNREADABLE as exc:  # pydantic's ValidationError is a ValueError; its message would quote the values
        return rejected("invalid_conversation", f"a field of the conversation has the wrong type ({type(exc).__name__})", external_id[:200])
    return ParseResult(conversations=[conv], report=IntakeReport(accepted=1))


def ids(*values: Optional[Any]) -> list[str]:
    return [str(v) for v in values if isinstance(v, (str, int)) and not isinstance(v, bool)]
