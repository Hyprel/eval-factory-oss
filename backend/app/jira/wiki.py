# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A ticket as Jira wiki markup, which REST v2 takes (Markdown would show as typed). No text of a ticket becomes markup: a
quote is in a noformat block it cannot end, and everything else is escaped."""
from __future__ import annotations

import re
import unicodedata

from ..trackers import Ticket

# what starts markup or an emoticon; a backslash in front shows the character itself
_MARKUP = re.compile(r"[{}\[\]*_\-+^~|!#?]|[:;](?=[()DPp])|\((?=[^()\s]{1,3}\))")


def _without_controls(text: str) -> str:
    return "".join(c for c in text if c in "\n\t" or unicodedata.category(c) != "Cc")


def escape(text: str) -> str:
    # two backslashes are a line break in wiki markup, so a backslash of the text is written as an entity
    return "&#92;".join(_MARKUP.sub(r"\\\g<0>", part) for part in _without_controls(text).split("\\"))


def _quote(text: str) -> str:
    inside = re.sub(r"\{(?=\s*noformat)", "(", _without_controls(text), flags=re.I)
    return f"{{noformat}}\n{inside}\n{{noformat}}"


def description(ticket: Ticket, *, markup: bool = True) -> str:
    """Wiki markup for Jira, or with `markup` off the same words for a person to read before filing."""
    plain = escape if markup else _without_controls
    heading, bullet = ("h3. ", "* ") if markup else ("", "- ")
    parts = ["\n".join(plain(line.strip()) for line in ticket.claim.split("\n")), plain(" ".join(ticket.facts_line.split()))]
    if ticket.evidence:
        quote = _quote if markup else _without_controls
        parts += [f"{heading}Quotes", *(f"Conversation {e.conversation_id}:\n{quote(e.quote)}" for e in ticket.evidence)]
    if ticket.code_refs:
        parts += [f"{heading}Code", "\n".join(f"{bullet}{plain(ref.path)}:{ref.lines} ({ref.commit})" for ref in ticket.code_refs)]
    if ticket.not_shown > 0:
        parts.append(f"{ticket.not_shown} more quotes are not shown.")
    parts.append(ticket.marker)
    return "\n\n".join(part for part in parts if part)
