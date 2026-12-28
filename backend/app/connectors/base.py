# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What a connector is given and what it hands back. `parse` is pure: same input, same output, with no database,
network, clock, environment variable or web app. A bad record becomes a Rejection; `parse` raises PayloadUnreadable only
when the body as a whole cannot be read."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal, Optional

from google.protobuf.message import Message
from pydantic import BaseModel, Field

from ..evalcore.rejection import Rejection, RejectionReason
from ..evalcore.schema import Capability, Conversation, Environment

__all__ = ["Capability", "ConnectorPlugin", "IntakeReport", "ParsedConversation", "ParseResult", "PayloadUnreadable", "Rejection",
           "RejectionReason", "SourceConfig"]


class PayloadUnreadable(ValueError):
    """The body as a whole cannot be read."""


class IntakeReport(BaseModel):
    accepted: int = 0
    updated: int = 0
    skipped: int = 0  # identical to what is stored
    rejected: list[Rejection] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)  # stored, but something is missing, such as turn times
    unread_fields: list[str] = Field(default_factory=list)
    missing_capabilities: list[Capability] = Field(default_factory=list)


class ParseResult(BaseModel):
    conversations: list[Conversation]
    report: IntakeReport


class SourceConfig(BaseModel):
    agent_id: Optional[int] = None
    environment: Environment = "unknown"
    channel: Literal["voice", "chat"] = "voice"
    options: dict[str, Any] = Field(default_factory=dict)


class ParsedConversation(Conversation):
    """A conversation with the record its platform reader made. The legacy mirror (call_logs.transcript and its columns) is
    written from the record, which keeps what the steps cannot say, such as a turn with no end time."""

    record: dict[str, Any] = Field(default_factory=dict)
    agent_ref: str = ""  # the platform's own id of the agent the payload names; "" when it names none


class ConnectorPlugin(ABC):
    """Parses what is pushed to us; a pull connector fetches."""

    name: ClassVar[str]  # the raw_payloads.format key
    source: ClassVar[str]  # the call_logs.source value
    declares: ClassVar[frozenset[Capability]]
    enriches_existing: ClassVar[bool] = False  # adds to a conversation another source wrote, and never replaces its source
    message: ClassVar[Optional[type[Message]]] = None  # a binary format: the protobuf message that decodes it

    @abstractmethod
    def refs(self, raw: bytes) -> list[str]:
        """The ids the payload is about. Raises what reading it raises."""

    @abstractmethod
    def parse(self, raw: bytes, config: SourceConfig) -> ParseResult: ...

    def inspect(self, data: dict[str, Any]) -> Any:
        """Read a payload the way `parse` does, for the unread-field check. None: there is nothing to check."""
        return None

    @staticmethod
    def decode_json(raw: bytes) -> dict[str, Any]:
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise PayloadUnreadable("the body is not JSON") from exc
        if not isinstance(data, dict):
            raise PayloadUnreadable("the body is not a JSON object")
        return data
