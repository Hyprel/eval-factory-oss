# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Small cases of the ticket core that the other test_trackers files leave out."""
import pytest
from app.trackers import Ticket, export, fingerprint


def content(claim: str = "The agent skips it", facts_line: str = "Eight of ten failed") -> str:
    ticket = Ticket(title="Asha skips it", claim=claim, facts_line=facts_line, evidence=(), code_refs=(), not_shown=0,
                    marker="vb" + "a" * 24, fingerprint="a" * 64)
    return export(ticket).content


def test_the_text_of_a_cause_is_not_a_cause():
    with pytest.raises(ValueError, match="cause"):
        fingerprint(7, 42, "not_followed")


def test_spaces_at_the_end_of_a_line_do_not_become_a_line_break_element():
    assert "\n\nfirst\nsecond\n\nEight" in content(claim="first  \nsecond\n\n")


def test_a_claim_of_control_characters_leaves_no_empty_part():
    assert content(claim="\x00\x1b").startswith("# Asha skips it\n\nEight of ten failed\n\nvb")


def test_the_facts_line_stays_one_line():
    assert "\n\nEight of ten failed\n\nvb" in content(facts_line="Eight of ten\n\n    failed")
