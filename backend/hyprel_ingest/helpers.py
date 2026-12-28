# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Small pure functions most connectors need (contract §7.2)."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from app.evalcore.schema import Turn

from .sdk import Cursor, PairColumns


def parse_timestamp(value: datetime | str | int | float, *, tz: str = "UTC") -> datetime:
    """`value` as aware UTC. `tz` is used only for a time that names no offset. A number is Unix seconds. An error never
    quotes the value: it may be a row's text."""
    if isinstance(value, bool) or not isinstance(value, (datetime, str, int, float)):
        raise TypeError(f"not a time: {type(value).__name__}")
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, timezone.utc)
        at = value if isinstance(value, datetime) else datetime.fromisoformat(value.strip())
    except (ValueError, OverflowError, OSError):
        raise ValueError("not a time") from None
    return (at if at.tzinfo else at.replace(tzinfo=ZoneInfo(tz))).astimezone(timezone.utc)


def group_rows(rows: Iterable[Mapping[str, Any]], key: str) -> Iterator[tuple[str, list[Mapping[str, Any]]]]:
    """Rows that arrive ordered by `key`, one group per value. ValueError when a value comes back after another one:
    the conversation would be built twice, each time from part of its rows."""
    seen: set[str] = set()
    current: str | None = None
    group: list[Mapping[str, Any]] = []
    for row in rows:
        if row[key] is None:
            raise ValueError(f"group_rows: a row has no {key}")
        value = str(row[key])
        if value != current:
            if value in seen:
                raise ValueError(f"group_rows: rows of one {key} are not next to each other; order by it")
            if current is not None:
                yield current, group
            seen.add(value)
            current, group = value, []
        group.append(row)
    if current is not None:
        yield current, group


def window_params(cursor: Cursor, cutoff: datetime) -> dict[str, datetime]:
    return {"last_cutoff": cursor.last_cutoff, "cutoff": cutoff}


def turns_from_pairs(rows: Sequence[Mapping[str, Any]], *, started_at: datetime, columns: PairColumns = PairColumns(),
                     bot_initiated: str = "(bot-initiated)", live_agent: str = "(live agent)") -> list[Turn]:
    """The turns of one conversation's rows, given in time order, one row per user message and bot reply."""
    turns: list[Turn] = []
    opened, handed = bot_initiated.strip().casefold(), live_agent.strip().casefold()
    for row in rows:
        start_ms = (parse_timestamp(row[columns.time]) - started_at).total_seconds() * 1000

        def add(role: Any, content: str) -> None:
            turns.append(Turn(idx=len(turns) + 1, role=role, content=content, start_ms=start_ms))

        user = str(row.get(columns.user) or "").strip()
        human = user.casefold() == handed
        if user and not human and user.casefold() != opened:
            add("user", user)
        for part in str(row.get(columns.bot) or "").replace("\r\n", "\n").split("\n\n"):
            part = part.strip()
            if part.casefold().startswith(handed):
                human, part = True, part[len(live_agent.strip()):].strip()
            if part:
                add("human_agent" if human else "assistant", part)
    return turns
