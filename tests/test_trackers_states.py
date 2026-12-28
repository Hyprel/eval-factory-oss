# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The states of a ticket, the only moves between them, and the two moves that a person decides."""
from enum import StrEnum

import pytest
from app.trackers import IllegalMove, NeedsPerson, TicketState, allowed, move

TABLE = {
    "draft": {"filed", "suppressed"},
    "filed": {"in_progress"},
    "in_progress": {"ready_for_test"},
    "ready_for_test": {"retesting"},
    "retesting": {"verified_uat", "in_progress"},
    "verified_uat": {"watching"},
    "watching": {"closed"},
    "closed": set(),
    "suppressed": set(),
}
PERSON_DECIDES = {("draft", "filed"), ("watching", "closed")}
PAIRS = [(a, b) for a in TABLE for b in TABLE]
LEGAL = [(a, b) for a, b in PAIRS if b in TABLE[a]]
ILLEGAL = [(a, b) for a, b in PAIRS if b not in TABLE[a]]


def test_the_states_are_the_nine_documented_ones():
    assert issubclass(TicketState, StrEnum)
    assert {s.name: s.value for s in TicketState} == {value.upper(): value for value in TABLE}


@pytest.mark.parametrize("state", TABLE)
def test_allowed_is_the_row_of_the_table(state):
    result = allowed(TicketState(state))
    assert isinstance(result, frozenset)
    assert result == TABLE[state]


@pytest.mark.parametrize(("state", "to"), LEGAL)
def test_a_move_in_the_table_returns_the_new_state(state, to):
    assert move(TicketState(state), TicketState(to), by="Asha") is TicketState(to)


@pytest.mark.parametrize(("state", "to"), ILLEGAL)
def test_a_move_outside_the_table_is_refused_and_names_both_states(state, to):
    with pytest.raises(IllegalMove) as error:
        move(TicketState(state), TicketState(to), by="Asha")
    assert state in str(error.value) and to in str(error.value)


@pytest.mark.parametrize(("state", "to"), [pair for pair in LEGAL if pair not in PERSON_DECIDES])
def test_the_other_moves_need_no_person(state, to):
    assert move(TicketState(state), TicketState(to)) is TicketState(to)


@pytest.mark.parametrize("by", [None, "", "  ", "\t\n"])
@pytest.mark.parametrize(("state", "to"), sorted(PERSON_DECIDES))
def test_filing_and_closing_need_a_named_person(state, to, by):
    with pytest.raises(NeedsPerson):
        move(TicketState(state), TicketState(to), by=by)


def test_auto_file_lets_nobody_file():
    assert move(TicketState.DRAFT, TicketState.FILED, auto_file=True) is TicketState.FILED


@pytest.mark.parametrize("by", [None, "", "  "])
def test_auto_file_never_closes(by):
    with pytest.raises(NeedsPerson):
        move(TicketState.WATCHING, TicketState.CLOSED, by=by, auto_file=True)


@pytest.mark.parametrize("auto_file", [False, True])
def test_an_illegal_move_is_illegal_even_when_the_person_is_missing_too(auto_file):
    with pytest.raises(IllegalMove):
        move(TicketState.DRAFT, TicketState.CLOSED, auto_file=auto_file)


def test_the_two_errors_are_value_errors_that_a_caller_can_tell_apart():
    assert issubclass(IllegalMove, ValueError) and issubclass(NeedsPerson, ValueError)
    assert not issubclass(IllegalMove, NeedsPerson) and not issubclass(NeedsPerson, IllegalMove)
