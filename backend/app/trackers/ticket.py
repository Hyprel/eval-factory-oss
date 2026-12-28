# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Builds what a ticket says from the facts of a problem. Every text is masked first, and only what the masker returns
is used. Ids, numbers, the cause, commits and lines are not masked, because a masker may take a long number for a card;
they are checked instead. The errors raised here name the field and never repeat its text."""
from __future__ import annotations

import re
from collections.abc import Callable

from .fingerprint import fingerprint, marker
from .types import CodeRef, Evidence, Ticket, TicketFacts

_TITLE_LIMIT = 255
_QUOTE_LIMIT = 1000
_QUOTES_SHOWN = 10


def build(facts: TicketFacts, mask: Callable[[str], str]) -> Ticket:
    if not (0 <= facts.failed <= facts.total and facts.total >= 1):
        raise ValueError("failed and total must satisfy 0 <= failed <= total and total >= 1")
    for ref in facts.code_refs:
        _check_code_ref(ref)
    if not facts.claim.strip():
        raise ValueError("claim is empty")
    problem = fingerprint(facts.agent_id, facts.metric_id, facts.cause)

    agent_name = _masked(mask, "agent name", facts.agent_name)
    metric_name = _masked(mask, "metric name", facts.metric_name)
    claim = _masked(mask, "claim", facts.claim)
    quotes = [Evidence(e.conversation_id, _masked(mask, "quote", e.quote)) for e in facts.evidence]
    code_refs = tuple(CodeRef(ref.commit, _masked(mask, "path", ref.path), ref.lines) for ref in facts.code_refs)

    if not claim.strip():
        raise ValueError("claim is empty after masking")
    quotes = [e for e in quotes if e.quote.strip()]
    shown = quotes[:_QUOTES_SHOWN]
    return Ticket(
        title=_cut(_one_line(f"{agent_name}: {claim}"), _TITLE_LIMIT),
        claim=claim,
        facts_line=f'{facts.failed} of {facts.total} conversations failed "{_one_line(metric_name)}". '
                   f"Cause: {facts.cause.value.replace('_', ' ')}.",
        evidence=tuple(Evidence(e.conversation_id, _cut(e.quote, _QUOTE_LIMIT)) for e in shown),
        code_refs=code_refs,
        not_shown=len(quotes) - len(shown),
        marker=marker(problem),
        fingerprint=problem,
    )


def _check_code_ref(ref: CodeRef) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{7,64}", ref.commit):
        raise ValueError("commit must be 7 to 64 hex characters")
    lines = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", ref.lines)
    if not lines or (lines[2] and int(lines[1]) > int(lines[2])):
        raise ValueError("lines must be like 12, or like 12-40 with the first not greater than the second")


def _masked(mask: Callable[[str], str], field: str, text: str) -> str:
    result = mask(text)
    if not isinstance(result, str):
        raise TypeError(f"mask returned {type(result).__name__} instead of str for the {field}")
    return result


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"
