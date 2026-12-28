# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A conversation's title: what the list and the conversation page call it. Worked out when read, from what is already
stored; no model call and nothing saved. A masked transcript gives a masked title, as it is the transcript's own text."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal, TypedDict

TitleSource = Literal["summary", "intent", "first_message", "time"]
MAX_LEN = 80
MASKED = re.compile(r"\[([A-Z][A-Z0-9_]*)_(?:[0-9a-f]{6,}|\d{1,3})\]")  # what masking leaves: [PERSON_ff69b1dd93], [PERSON_2]; not a customer's own [ORDER_12345]


class Title(TypedDict):
    title: str
    title_source: TitleSource


def _text(value: Any) -> str:
    """The value as one line of text, or "" when it is not text or shows nothing (spaces and zero-width characters only).
    A masked word keeps its kind and loses its code: [PERSON]."""
    if not isinstance(value, str) or all(ch.isspace() or unicodedata.category(ch) == "Cf" for ch in value):
        return ""
    return MASKED.sub(r"[\1]", " ".join(value.split()))


def _shorten(text: str) -> str:
    """At most 80 characters; longer text is cut at a word and ends with an ellipsis (after the 80)."""
    if len(text) <= MAX_LEN:
        return text
    head = text[:MAX_LEN]
    if text[MAX_LEN] != " " and " " in head:
        head = head.rsplit(" ", 1)[0]
    return head.rstrip() + "…"


def _first_customer_turn(transcript: Sequence[Any]) -> str:
    """What the customer said first: the first turn with the role `caller`, "" when it is blank (not the next one)."""
    for turn in transcript:
        if isinstance(turn, dict) and turn.get("role") == "caller":
            return _text(turn.get("content"))
    return ""


def title_of(metadata: dict[str, Any] | None, transcript: Sequence[Any] | None, started: datetime, zone: Any) -> Title:
    """`title_from` with the customer's first turn found in the transcript."""
    return title_from(metadata, _first_customer_turn(transcript or []), started, zone)


def title_from(metadata: dict[str, Any] | None, first_turn: str, started: datetime, zone: Any) -> Title:
    """The first of: `metadata.summary`, `metadata.intent`, the customer's first turn (`first_turn`), "Conversation at
    <start time>" (YYYY-MM-DD HH:MM in the project's time zone `zone`) that is not blank."""
    meta = metadata or {}
    for key in ("summary", "intent"):
        if text := _text(meta.get(key)):
            return {"title": _shorten(text), "title_source": key}  # pyright: ignore[reportReturnType]
    if text := _text(first_turn):
        return {"title": _shorten(text), "title_source": "first_message"}
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    return {"title": "Conversation at " + started.astimezone(zone).strftime("%Y-%m-%d %H:%M"), "title_source": "time"}
