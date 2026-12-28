# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The ticket core: which states a ticket goes through, how the same problem is recognised twice, what a ticket says,
and a file for customers without a tracker. Pure logic that nothing uses yet; docs/backend/app/trackers.md has the rules.

`app.trackers.fingerprint` is the function, not the module of that name."""
from .file_export import ExportedFile, export
from .fingerprint import fingerprint, marker
from .states import IllegalMove, NeedsPerson, allowed, move
from .ticket import build
from .types import CodeRef, Evidence, RemoteTicket, Ticket, TicketFacts, TicketState, Tracker, TrackerCapabilities

__all__ = [
    "CodeRef",
    "Evidence",
    "ExportedFile",
    "IllegalMove",
    "NeedsPerson",
    "RemoteTicket",
    "Ticket",
    "TicketFacts",
    "TicketState",
    "Tracker",
    "TrackerCapabilities",
    "allowed",
    "build",
    "export",
    "fingerprint",
    "marker",
    "move",
]
