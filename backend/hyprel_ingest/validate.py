# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The gate every conversation a connector yields goes through: the CLI, Dry Run and real runs use this one function
(contract §7.3). A rejection names a field and a rule, never a value."""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ValidationError
from pydantic_core import to_json

from app.connectors.base import Rejection, RejectionReason
from app.evalcore.schema import Conversation, Span, Turn

from .sdk import Cursor

MAX_BYTES = 5 * 1024 * 1024
MAX_OFFSET_MS = 366 * 24 * 60 * 60 * 1000  # a turn is at most a year after its conversation started
_FIELD = re.compile(r"[A-Za-z_]{1,40}")
_TAGS = {"turn", "tool_call", "tool_result", "retrieval", "note", "span"}  # the step union's own name in an error path
_ROLES = "must be system, user, assistant or human_agent"
_RULES = {
    "missing": "is required",
    "extra_forbidden": "is not a field",
    "literal_error": "is not one of the allowed values",
    "string_type": "must be text",
    "string_too_long": "is too long",
    "int_type": "must be a whole number",
    "float_type": "must be a number",
    "datetime_type": "must be a time",
    "datetime_parsing": "must be a time",
    "list_type": "must be a list",
    "dict_type": "must be an object",
    "union_tag_invalid": "is not a kind of step",
    "union_tag_not_found": "needs a kind",
}


def _path(loc: tuple[Any, ...]) -> str:
    out = ""
    previous: Any = None
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        elif not (isinstance(previous, int) and part in _TAGS):
            name = part if _FIELD.fullmatch(str(part)) else "<field>"  # a key may be a customer's text
            out += f".{name}" if out else str(name)
        previous = part
    return out or "conversation"


def rejection_of(error: ValidationError, position: int) -> Rejection:
    """The first rule `error` broke, without anything the input held."""
    first = error.errors(include_url=False, include_input=False, include_context=False)[0]
    loc, kind = first["loc"], first["type"]
    name = loc[-1] if loc else ""
    reason: RejectionReason = "invalid_conversation"
    rule = _RULES.get(kind, "is not valid")
    if name == "role" and kind == "literal_error":
        reason, rule = "unknown_role", _ROLES
    elif tuple(loc) == ("external_id",) and kind in ("missing", "string_too_short"):
        reason, rule = "missing_external_id", "must not be empty"
    return _reject(position, reason, f"{_path(loc)}: {rule}")


def _reject(position: int, reason: RejectionReason, detail: str) -> Rejection:
    return Rejection(ref=f"conversation {position}", reason_code=reason, detail=detail)


def _unstorable(value: Any, loc: tuple[Any, ...] = ()) -> tuple[tuple[Any, ...], str] | None:
    """Where `value` holds something no database keeps as it is: writing it as JSON would change NaN into null."""
    if isinstance(value, str):
        return (loc, "must not contain a NUL character") if "\x00" in value else None
    if isinstance(value, float | Decimal):
        return None if math.isfinite(value) else (loc, "must be a finite number")
    if isinstance(value, Mapping):
        items = [(k, v) for k, v in value.items()]
        if any(isinstance(k, str) and "\x00" in k for k, _ in items):
            return loc, "must not contain a NUL character"
    elif isinstance(value, list | tuple | set | frozenset):
        items = list(enumerate(value))
    elif isinstance(value, BaseModel):
        return _unstorable(value.model_dump(warnings=False), loc)
    else:
        return None
    return next((found for k, v in items if (found := _unstorable(v, (*loc, k)))), None)


def _no_json(error: Exception, position: int) -> Rejection:
    """For something that has no JSON form; its message may quote it."""
    if isinstance(error, ValidationError):
        return rejection_of(error, position)
    return _reject(position, "invalid_conversation", "conversation: cannot be written as JSON")


def as_json(conv: Conversation | Mapping[str, Any], position: int = 1) -> str | Rejection:
    """`conv` as the JSON it is read again from, or why it has none."""
    try:
        if found := _unstorable(conv):
            return _reject(position, "invalid_conversation", f"{_path(found[0])}: {found[1]}")
        data = conv.model_dump_json(warnings=False) if isinstance(conv, BaseModel) else to_json(conv).decode()
        if len(data.encode()) > MAX_BYTES:
            return _reject(position, "too_large", "conversation: must be at most 5 MB as JSON")
        return data
    except Exception as exc:  # noqa: BLE001
        return _no_json(exc, position)


def rebuild(conv: Conversation | Mapping[str, Any], position: int = 1) -> Conversation | Rejection:
    """`conv` read again from its JSON in strict mode, so a value set without validation cannot get through."""
    data = as_json(conv, position)
    if isinstance(data, Rejection):
        return data
    try:
        return Conversation.model_validate_json(data, strict=True)
    except Exception as exc:  # noqa: BLE001
        return _no_json(exc, position)


def _problems(conv: Conversation, cursor: Cursor | None, cutoff: datetime | None) -> list[tuple[RejectionReason, str]]:
    found: list[tuple[RejectionReason, str]] = []
    if not conv.external_id.strip():
        found.append(("missing_external_id", "external_id: must not be empty"))
    # a recording with no transcript yet is a conversation: the server transcribes it
    only_audio = not conv.steps and conv.recording_url.lower().startswith(("https://", "http://"))
    if not only_audio and not any(isinstance(s, Turn) for s in conv.steps):
        found.append(("invalid_conversation", "steps: needs at least one turn"))
    for i, step in enumerate(conv.steps):
        if isinstance(step, Turn) and not step.content.strip():
            found.append(("invalid_conversation", f"steps[{i}].content: must not be empty"))
        for name in ("start_ms", "end_ms"):
            if (offset := getattr(step, name)) is not None and not 0 <= offset <= MAX_OFFSET_MS:
                rule = "must not be negative" if offset < 0 else "must be at most a year"
                found.append(("invalid_conversation", f"steps[{i}].{name}: {rule}"))
        if isinstance(step, Span):
            for name in ("started_at", "ended_at"):
                if (at := getattr(step, name)) is not None and at.tzinfo is None:
                    found.append(("invalid_conversation", f"steps[{i}].{name}: must name a time zone"))
    naive = [name for name in ("started_at", "ended_at") if (at := getattr(conv, name)) is not None and at.tzinfo is None]
    for name in naive:
        found.append(("invalid_conversation", f"{name}: must name a time zone"))
    if conv.ended_at is None:
        found.append(("outside_window", "ended_at: is required"))
    elif not naive:
        if conv.started_at is not None and conv.ended_at < conv.started_at:
            found.append(("invalid_conversation", "ended_at: must not be before started_at"))
        if (cursor is not None and conv.ended_at <= cursor.last_cutoff) or (cutoff is not None and conv.ended_at > cutoff):
            found.append(("outside_window", "ended_at: must be after last_cutoff and not after cutoff"))
    return found


def validate(conv: Conversation | Mapping[str, Any], cursor: Cursor | None, cutoff: datetime | None, *, position: int = 1) -> list[Rejection]:
    """What is wrong with `conv`; empty when it may be stored. `position` is its place in the run, which is all the
    rejection says about it: nothing is masked yet."""
    made = rebuild(conv, position)
    if isinstance(made, Rejection):
        return [made]
    return [_reject(position, reason, detail) for reason, detail in _problems(made, cursor, cutoff)]
