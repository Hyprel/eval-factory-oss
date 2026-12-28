# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A ticket as a Markdown file, for customers without a tracker. No text of a ticket can become Markdown or HTML: quotes
are in code blocks they cannot end, and everything else is escaped."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .types import Evidence, Ticket

# Markdown shows any ASCII punctuation after a backslash as itself. Escaping all of it leaves no list to keep complete,
# and breaks the `://` and `www.` that viewers turn into links.
_PUNCTUATION = re.compile(r"[!-/:-@\[-`{-~]")


@dataclass(frozen=True)
class ExportedFile:
    name: str
    content: str


def export(ticket: Ticket) -> ExportedFile:
    """Returns the file; writing or sending it is the caller's work."""
    parts = [f"# {_line(ticket.title)}", _paragraphs(ticket.claim), _line(ticket.facts_line)]
    if ticket.evidence:
        parts += ["## Quotes", *(_quote(e) for e in ticket.evidence)]
    if ticket.code_refs:
        parts += ["## Code", "\n".join(f"- {_line(ref.path)}:{ref.lines} ({ref.commit})" for ref in ticket.code_refs)]
    if ticket.not_shown > 0:
        parts.append(f"{ticket.not_shown} more quotes are not shown.")
    parts.append(ticket.marker)
    return ExportedFile(name=f"{ticket.marker}.md", content="\n\n".join(part for part in parts if part) + "\n")


def _quote(evidence: Evidence) -> str:
    quote = _without_controls(evidence.quote)
    longest_run = max(map(len, re.findall("`+", quote)), default=0)
    fence = "`" * max(3, longest_run + 1)
    return f"Conversation {evidence.conversation_id}:\n\n{fence}\n{quote}\n{fence}"


def _line(text: str) -> str:
    return _escaped(" ".join(_without_controls(text).split()))


def _paragraphs(text: str) -> str:
    """Keeps the line breaks. White space around a line would make a code block or a <br> of it."""
    return _escaped("\n".join(line.strip() for line in _without_controls(text).split("\n")).strip())


def _escaped(text: str) -> str:
    return _PUNCTUATION.sub(r"\\\g<0>", text)


def _without_controls(text: str) -> str:
    return "".join(c for c in text if c in "\n\t" or unicodedata.category(c) != "Cc")
