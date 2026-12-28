# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What outside systems send us (platform webhooks, forwarders): read with a limit and a deadline, and made fit to store.

Give the database connection back (`db.commit()`) before `read_body`: it waits for the sender, and a few dozen senders
that never finish would otherwise hold every connection of the server."""
from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Optional

from fastapi import HTTPException, Request
from starlette.requests import ClientDisconnect

READ_SECONDS = 30.0
_COLUMNS = {"ended_reason": 80, "customer_number": 60}  # call_logs columns that a sender's text may overflow
MAX_EXTERNAL_ID = 200


class BodyTooLarge(HTTPException):
    def __init__(self, head: bytes) -> None:
        super().__init__(413, "Payload too large")
        self.head = head  # the first KiB, enough to see what it was


async def read_body(request: Request, limit: int) -> bytes:
    """The raw body. Reading stops with 413 past `limit` bytes, and with 408 when it takes longer than READ_SECONDS."""
    body = bytearray()
    try:
        async with asyncio.timeout(READ_SECONDS):
            async for chunk in request.stream():
                body += chunk
                if len(body) > limit:
                    raise BodyTooLarge(bytes(body[:1024]))
    except TimeoutError as exc:
        raise HTTPException(408, "The body did not arrive in time") from exc
    except ClientDisconnect as exc:  # nobody reads this answer: it keeps a stack trace per hang-up out of the log
        raise HTTPException(400, "The sender hung up") from exc
    return bytes(body)


def json_object(raw: bytes, what: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "The body is not JSON") from exc
    if not isinstance(value, dict):
        raise HTTPException(422, f"Not {what}")
    return value


@contextmanager
def readable(what: str) -> Iterator[None]:
    """Around the code that maps a sender's JSON to a record: a field of another type than documented is the sender's
    mistake (422), not a crash of ours."""
    try:
        yield
    except (AttributeError, TypeError, ValueError, KeyError, IndexError, OverflowError, OSError, RecursionError) as exc:
        raise HTTPException(422, f"Could not read this as {what}") from exc


def unix_seconds(text: str) -> Optional[int]:
    """A signature's timestamp; None when it is not plain digits. (`str.isdigit` also takes ones that `int` refuses.)"""
    return int(text) if re.fullmatch(r"[0-9]{1,12}", text) else None


def _storable(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "").encode("utf-8", "replace").decode() if "\x00" in value or not value.isascii() else value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {_storable(k): _storable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_storable(v) for v in value]
    return value


def storable_record(rec: dict[str, Any]) -> dict[str, Any]:
    """A conversation's record without what Postgres cannot hold or a JSON answer cannot carry (NaN and infinity, NUL,
    unpaired surrogates): one such stored value made every page that lists the conversation fail. Texts are cut to
    their columns; an id that does not fit is refused, since a cut one could be another conversation's."""
    external_id = str(rec.get("external_id") or "")
    if len(external_id) > MAX_EXTERNAL_ID or "\x00" in external_id:
        raise HTTPException(422, f"The conversation's id is longer than {MAX_EXTERNAL_ID} characters or has a NUL character")
    with readable("a conversation"):
        out = {**_storable(rec), "external_id": _storable(external_id)}
        if "duration_s" in out:
            out["duration_s"] = float(out["duration_s"] or 0.0)
        for turn in out.get("transcript") or []:
            if turn.get("role") in ("agent", "caller", "human_agent") and not isinstance(turn.get("content"), str):
                turn["content"] = str(turn.get("content") or "")  # metrics and the page read it as text
        for column, size in _COLUMNS.items():
            if column in out:
                out[column] = str(out[column] or "")[:size]
    return out
