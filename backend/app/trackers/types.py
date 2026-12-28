# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The types of the ticket core, and the protocol that a connection to a ticket system will follow."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from ..enums import Cause


class TicketState(StrEnum):
    """Where a ticket is. The moves between the states are in states.py."""

    DRAFT = "draft"
    FILED = "filed"
    IN_PROGRESS = "in_progress"
    READY_FOR_TEST = "ready_for_test"
    RETESTING = "retesting"
    VERIFIED_UAT = "verified_uat"
    WATCHING = "watching"
    CLOSED = "closed"
    SUPPRESSED = "suppressed"


@dataclass(frozen=True)
class Evidence:
    conversation_id: int
    quote: str


@dataclass(frozen=True)
class CodeRef:
    commit: str  # 7 to 64 hex characters
    path: str
    lines: str  # `12` or `12-40`


@dataclass(frozen=True)
class TicketFacts:
    """What ticket.build makes a ticket from. Its texts are not masked yet."""

    agent_id: int
    agent_name: str
    metric_id: int
    metric_name: str
    cause: Cause
    claim: str
    failed: int  # conversations, out of `total`
    total: int
    evidence: tuple[Evidence, ...]
    code_refs: tuple[CodeRef, ...]


@dataclass(frozen=True)
class Ticket:
    """What a ticket says. Every text in it is masked."""

    title: str
    claim: str
    facts_line: str
    evidence: tuple[Evidence, ...]
    code_refs: tuple[CodeRef, ...]
    not_shown: int  # quotes left out because of the limit
    marker: str
    fingerprint: str


@dataclass(frozen=True)
class TrackerCapabilities:
    find: bool
    comment: bool
    webhooks: bool


@dataclass(frozen=True)
class RemoteTicket:
    """A ticket as the ticket system has it now."""

    key: str
    status: str
    updated_at: datetime


class Tracker(Protocol):
    """A connection to a ticket system. Nothing implements it yet."""

    capabilities: TrackerCapabilities

    async def create(self, ticket: Ticket) -> str:
        """Files the ticket and returns its key."""
        ...

    async def find(self, marker: str) -> str | None:
        """The key of the ticket that contains the marker, or None."""
        ...

    async def comment(self, key: str, text: str) -> None: ...

    async def fetch(self, key: str) -> RemoteTicket: ...

    async def parse_webhook(self, headers: Mapping[str, str], body: bytes) -> str:
        """Returns only the key of the ticket the message is about. What the message says about the ticket is never
        trusted: the caller fetches the ticket."""
        ...
