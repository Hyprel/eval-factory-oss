# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Refusing a speaker we cannot place, before the transcript readers drop it or join its words to the turn above."""
from __future__ import annotations

import json
import re
from typing import Any

from ..transcript import AGENT_ROLES, CALLER_ROLES, HUMAN_AGENT_ROLES, SYSTEM_ROLES

SPEAKERS = AGENT_ROLES | CALLER_ROLES | HUMAN_AGENT_ROLES | SYSTEM_ROLES
GENERIC = SPEAKERS | {"tool", "tool_call", "function call", "tool_result", "function call result"}
_LABEL = re.compile(r"\s*(\[\d+:\d+\]\s*)?([A-Za-z][A-Za-z0-9 ]*?)\s*:\s*\S")

# labels that name a person or a role: a line starting with one is somebody speaking
_PEOPLE = frozenset((
    "client advisor adviser customer patient doctor nurse representative rep operator supervisor manager executive receptionist "
    "specialist consultant interviewer interviewee narrator speaker host guest member subscriber participant prospect lead buyer "
    "seller student teacher passenger driver lawyer concierge moderator staff employee visitor support sales helpdesk").split()
) | {"live agent", "support agent", "human rep", "sales rep", "customer support", "tech support"}
_NUMBERED = re.compile(r"(speaker|person) ?([a-z]|\d+)")
# names of fields, which a reply may hold on a line of their own
_FIELDS = frozenset("date time note status subject order total price amount address email phone location reference summary reason "
                    "url link code id item step plan option".split())


def _words(item: dict[str, Any]) -> bool:
    return any(item.get(k) not in (None, "") for k in ("content", "message", "text", "tool_calls", "toolCalls"))


def _line_problem(text: str) -> str:
    """A line that starts as a speaker we do not know: stamped with a time, or labelled with a person or a role. When no
    line names a speaker we know, any capitalised label that is not the name of a field counts as one."""
    labels = [(n, match.group(1), match.group(2).strip()) for n, line in enumerate(text.splitlines(), 1) if (match := _LABEL.match(line))]
    none_known = not any(label.lower() in SPEAKERS for _, _, label in labels)
    for n, stamp, label in labels:
        name = label.lower()
        if name in SPEAKERS:
            continue
        words = label.split()
        unplaced = none_known and len(words) <= 2 and all(w[0].isupper() for w in words if not w.isdigit()) and words[0].lower() not in _FIELDS
        if stamp or name in _PEOPLE or _NUMBERED.fullmatch(name) or unplaced:
            return f"transcript line {n}: unknown speaker role"
    return ""


def problem(raw: Any, known: set[str] | None = None) -> str:
    """"" when every turn that says something has a speaker we know; else where the first that does not is. Never holds text."""
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except ValueError:
                return _line_problem(text)
            if isinstance(parsed, list):
                return problem(parsed, known)
        return _line_problem(text)
    if not isinstance(raw, list):
        return ""
    for n, item in enumerate(raw):
        if isinstance(item, dict) and _words(item) and str(item.get("role") or item.get("speaker") or "").strip().lower() not in (known or GENERIC):
            return f"transcript.{n}.role: unknown speaker role"
    return ""
