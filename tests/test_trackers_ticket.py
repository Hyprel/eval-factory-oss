# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""build(): masking before everything else, the checks on what is not masked, and the limits of a ticket."""
import dataclasses

import pytest
from app.enums import Cause
from app.trackers import CodeRef, Evidence, TicketFacts, build, export

FACTS = TicketFacts(
    agent_id=7,
    agent_name="Asha",
    metric_id=42,
    metric_name="Confirms address",
    cause=Cause.NOT_FOLLOWED,
    claim="The agent skips the address.",
    failed=8,
    total=10,
    evidence=(Evidence(101, "you never asked where I live"), Evidence(102, "wrong house again")),
    code_refs=(CodeRef("abc1234", "prompts/agent.md", "12-40"), CodeRef("DEF56789", "flows/address.py", "7")),
)
# The five kinds of text that are masked, by what FACTS holds.
MASKED_TEXTS = {
    "agent name": "Asha",
    "metric name": "Confirms address",
    "claim": "The agent skips the address.",
    "quote": "wrong house again",
    "path": "flows/address.py",
}


def same(text: str) -> str:
    return text


def facts(**changes) -> TicketFacts:
    return dataclasses.replace(FACTS, **changes)


def quotes(*texts: str) -> tuple[Evidence, ...]:
    return tuple(Evidence(101 + i, text) for i, text in enumerate(texts))


def test_a_ticket_says_what_the_facts_say():
    ticket = build(FACTS, same)
    assert ticket.title == "Asha: The agent skips the address."
    assert ticket.claim == "The agent skips the address."
    assert ticket.facts_line == '8 of 10 conversations failed "Confirms address". Cause: not followed.'
    assert ticket.evidence == FACTS.evidence
    assert ticket.code_refs == FACTS.code_refs
    assert ticket.not_shown == 0
    assert ticket.fingerprint == "f3dfe2dfb24023427f58329864b26365d11cf02f375c0f2fe086a341dc699b9e"
    assert ticket.marker == "vbf3dfe2dfb24023427f583298"


# Masking


def test_the_masker_is_given_every_text_whole_and_nothing_else():
    asked = []

    def mask(text: str) -> str:
        asked.append(text)
        return text

    long_quotes = [f"quote {i}  \n" + "x" * 1200 for i in range(13)]
    build(facts(agent_name=" Asha \n bot", metric_name="Confirms\taddress", claim="Skips  it.\n" + "y" * 400,
                evidence=quotes(*long_quotes)), mask)
    assert set(asked) == {" Asha \n bot", "Confirms\taddress", "Skips  it.\n" + "y" * 400, *long_quotes,
                          "prompts/agent.md", "flows/address.py"}


def test_what_the_masker_returns_is_what_the_ticket_says():
    answers = {
        "Asha": "[agent]",
        "Confirms address": "[metric]",
        "The agent skips the address.": "  The [claim]\n stays as returned. ",
        "you never asked where I live": "[quote 1]",
        "wrong house again": "[quote 2]",
        "prompts/agent.md": "[path 1]",
        "flows/address.py": "[path 2]",
    }
    ticket = build(FACTS, answers.__getitem__)
    assert ticket.title == "[agent]: The [claim] stays as returned."
    assert ticket.claim == "  The [claim]\n stays as returned. "
    assert ticket.facts_line == '8 of 10 conversations failed "[metric]". Cause: not followed.'
    assert ticket.evidence == (Evidence(101, "[quote 1]"), Evidence(102, "[quote 2]"))
    assert ticket.code_refs == (CodeRef("abc1234", "[path 1]", "12-40"), CodeRef("DEF56789", "[path 2]", "7"))


def test_a_secret_is_nowhere_in_the_ticket_or_its_file_even_across_a_limit():
    secret = "SECRET WORD"

    def mask(text: str) -> str:
        return text.replace(secret, "[masked]")

    ticket = build(facts(
        agent_name=f"Asha {secret}",
        metric_name=f"Confirms {secret}",
        claim="x" * 230 + secret + "y" * 50,  # the title is cut inside the secret: "Asha [masked]: " is 15 characters
        evidence=quotes("z" * 994 + secret, "z" * 984 + secret + "z" * 50, *["fine"] * 9, secret),
        code_refs=(CodeRef("abc1234", f"prompts/{secret}.md", "12"),),
    ), mask)
    for text in (repr(ticket), export(ticket).content):
        assert "SECR" not in text
        assert "WORD" not in text


@pytest.mark.parametrize("original", MASKED_TEXTS.values(), ids=MASKED_TEXTS)
def test_an_error_of_the_masker_comes_out_unchanged(original):
    broken = RuntimeError("the masker is down")

    def mask(text: str) -> str:
        if text == original:
            raise broken
        return text

    with pytest.raises(RuntimeError) as error:
        build(FACTS, mask)
    assert error.value is broken


def test_an_error_about_a_quote_beyond_the_limit_comes_out_too():
    def mask(text: str) -> str:
        if text == "the last one":
            raise RuntimeError("the masker is down")
        return text

    with pytest.raises(RuntimeError):
        build(facts(evidence=quotes(*["fine"] * 10, "the last one")), mask)


@pytest.mark.parametrize("result", [None, b"", b"bytes"])
@pytest.mark.parametrize(("field", "original"), MASKED_TEXTS.items(), ids=MASKED_TEXTS)
def test_a_masker_that_does_not_return_text_is_refused_without_repeating_the_text(field, original, result):
    with pytest.raises(TypeError) as error:
        build(FACTS, lambda text: result if text == original else text)
    message = str(error.value)
    assert original not in message
    assert field in message.lower().replace("_", " ")


# What is checked because it is not masked


@pytest.mark.parametrize(("failed", "total"), [(-1, 10), (11, 10), (0, 0), (1, 0)])
def test_impossible_counts_are_refused(failed, total):
    with pytest.raises(ValueError):
        build(facts(failed=failed, total=total), same)


@pytest.mark.parametrize(("failed", "total"), [(0, 1), (1, 1)])
def test_none_or_all_of_the_conversations_may_have_failed(failed, total):
    line = build(facts(failed=failed, total=total), same).facts_line
    assert line.startswith(f"{failed} of {total} conversations failed ")


@pytest.mark.parametrize("commit", [
    "", "abc123", "a" * 65, "abc123g", "abc1234\n", " abc1234", "0xabc1234", "abc_1234", "\uff11" * 7, "abc1234 call me",
])
def test_a_commit_that_is_not_7_to_64_hex_characters_is_refused(commit):
    with pytest.raises(ValueError, match="(?i)commit"):
        build(facts(code_refs=(CodeRef(commit, "prompts/agent.md", "12"),)), same)


@pytest.mark.parametrize("commit", ["abc1234", "ABC1234", "0" * 64])
def test_a_commit_is_kept_as_given(commit):
    assert build(facts(code_refs=(CodeRef(commit, "prompts/agent.md", "12"),)), same).code_refs[0].commit == commit


@pytest.mark.parametrize("lines", [
    "", "a", "40-12", "10-9", "12-", "-12", "12-40-50", "12\n", "12-40\n", " 12", "12 - 40", "+12", "1_2", "\u0661\u0662", "12-\u0664\u0660",
])
def test_lines_that_are_not_a_line_or_a_range_are_refused(lines):
    with pytest.raises(ValueError, match="(?i)lines"):
        build(facts(code_refs=(CodeRef("abc1234", "prompts/agent.md", lines),)), same)


@pytest.mark.parametrize("lines", ["12", "12-12", "9-10", "12-40"])
def test_a_line_or_a_range_is_kept_as_given(lines):
    assert build(facts(code_refs=(CodeRef("abc1234", "prompts/agent.md", lines),)), same).code_refs[0].lines == lines


def test_every_code_reference_is_checked_not_only_the_first():
    with pytest.raises(ValueError):
        build(facts(code_refs=(*FACTS.code_refs, CodeRef("nothex!", "a.py", "1"))), same)


@pytest.mark.parametrize("claim", ["", "  \n\t"])
def test_an_empty_claim_is_refused_whatever_the_masker_makes_of_it(claim):
    with pytest.raises(ValueError, match="(?i)claim"):
        build(facts(claim=claim), same)
    with pytest.raises(ValueError, match="(?i)claim"):
        build(facts(claim=claim), lambda text: text if text.strip() else "[masked]")


@pytest.mark.parametrize("masked", ["", " \n"])
def test_a_claim_that_masking_empties_is_refused(masked):
    with pytest.raises(ValueError, match="(?i)claim"):
        build(FACTS, lambda text: masked if text == FACTS.claim else text)


@pytest.mark.parametrize("bad", [{"agent_id": 0}, {"agent_id": None}, {"metric_id": True}, {"metric_id": -1}, {"cause": None}], ids=str)
def test_what_a_fingerprint_refuses_a_ticket_refuses(bad):
    with pytest.raises(ValueError):
        build(facts(**bad), same)


@pytest.mark.parametrize("bad", [
    {"failed": 11},
    {"agent_id": 0},
    {"code_refs": (CodeRef("nothex!", "flows/address.py", "7"),)},
    {"code_refs": (CodeRef("abc1234", "flows/address.py", "40-12"),)},
], ids=["failed", "agent_id", "commit", "lines"])
def test_an_error_never_repeats_customer_text(bad):
    with pytest.raises(ValueError) as error:
        build(facts(**bad), same)
    for original in MASKED_TEXTS.values():
        assert original not in str(error.value)


# The limits


def test_a_title_of_255_characters_is_whole_and_a_longer_one_is_cut_at_254():
    assert build(facts(claim="x" * 249), same).title == "Asha: " + "x" * 249
    assert build(facts(claim="x" * 250), same).title == "Asha: " + "x" * 248 + "…"


def test_a_title_is_one_line_before_it_is_measured():
    ticket = build(facts(agent_name=" Asha \n bot", claim="The\t\tagent" + " " * 300 + "failed \n"), same)
    assert ticket.title == "Asha bot: The agent failed"


@pytest.mark.parametrize(("metric_name", "cause", "line"), [
    ("Confirms \n\taddress ", Cause.TURN_TAKING, '8 of 10 conversations failed "Confirms address". Cause: turn taking.'),
    ("Pays", Cause.TOOL, '8 of 10 conversations failed "Pays". Cause: tool.'),
])
def test_the_facts_line_is_one_line_with_the_cause_in_words(metric_name, cause, line):
    assert build(facts(metric_name=metric_name, cause=cause), same).facts_line == line


def test_ten_quotes_are_kept_in_order_and_empty_ones_do_not_count():
    texts = ["quote 0", "quote 1", "only a name", *[f"quote {i}" for i in range(3, 13)]]
    ticket = build(facts(evidence=quotes(*texts)), lambda text: " \n" if text == "only a name" else text)
    kept = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10]
    assert ticket.evidence == tuple(Evidence(101 + i, f"quote {i}") for i in kept)
    assert ticket.not_shown == 2


def test_exactly_ten_quotes_hide_nothing():
    ticket = build(facts(evidence=quotes(*[f"quote {i}" for i in range(10)], "")), same)
    assert (len(ticket.evidence), ticket.not_shown) == (10, 0)


@pytest.mark.parametrize(("masked", "kept"), [
    ("x" * 1000, "x" * 1000),
    ("x" * 1001, "x" * 999 + "…"),
], ids=["1000", "1001"])
def test_a_quote_is_measured_after_masking(masked, kept):
    ticket = build(facts(evidence=quotes("short")), lambda text: masked if text == "short" else text)
    assert ticket.evidence == (Evidence(101, kept),)


def test_a_ticket_needs_no_quotes_or_code():
    ticket = build(facts(evidence=(), code_refs=()), same)
    assert (ticket.evidence, ticket.code_refs, ticket.not_shown) == ((), (), 0)
