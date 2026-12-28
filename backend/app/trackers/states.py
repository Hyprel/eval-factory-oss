# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The moves of a ticket between its states, and the two that a person decides."""
from __future__ import annotations

from .types import TicketState

_MOVES: dict[TicketState, frozenset[TicketState]] = {
    TicketState.DRAFT: frozenset({TicketState.FILED, TicketState.SUPPRESSED}),
    TicketState.FILED: frozenset({TicketState.IN_PROGRESS}),
    TicketState.IN_PROGRESS: frozenset({TicketState.READY_FOR_TEST}),
    TicketState.READY_FOR_TEST: frozenset({TicketState.RETESTING}),
    TicketState.RETESTING: frozenset({TicketState.VERIFIED_UAT, TicketState.IN_PROGRESS}),
    TicketState.VERIFIED_UAT: frozenset({TicketState.WATCHING}),
    TicketState.WATCHING: frozenset({TicketState.CLOSED}),
    TicketState.CLOSED: frozenset(),
    TicketState.SUPPRESSED: frozenset(),
}


class IllegalMove(ValueError):
    """The move is not in the table."""


class NeedsPerson(ValueError):
    """The move is in the table, but a named person has to decide it."""


def allowed(state: TicketState) -> frozenset[TicketState]:
    """The states a ticket can move to from this one."""
    return _MOVES[state]


def move(state: TicketState, to: TicketState, *, by: str | None = None, auto_file: bool = False) -> TicketState:
    """Returns `to`, or raises. `by` is the name of the person who decided; `auto_file` lets a ticket be filed, but
    never closed, without one."""
    if to not in allowed(state):
        raise IllegalMove(f"a ticket cannot move from {state} to {to}")
    files = (state, to) == (TicketState.DRAFT, TicketState.FILED)
    closes = (state, to) == (TicketState.WATCHING, TicketState.CLOSED)
    if (closes or (files and not auto_file)) and not (by and by.strip()):
        raise NeedsPerson(f"moving a ticket from {state} to {to} needs the name of the person who decided it")
    return to
