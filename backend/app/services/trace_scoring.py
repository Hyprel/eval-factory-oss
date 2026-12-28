# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Score a traced conversation once its spans have been quiet for a moment."""
from __future__ import annotations

import asyncio


from ..config import settings
from . import scoring


_pending: dict[int, asyncio.Task] = {}  # conversation id -> the task still waiting out the delay


_scoring: dict[int, asyncio.Task] = {}  # conversation id -> the latest task that got past the delay


_bg: set[asyncio.Task] = set()  # keeps every task referenced until it is done


def _cancel(call_id: int) -> None:
    task = _pending.pop(call_id, None)
    if task:
        task.cancel()


async def _score_later(call_id: int, delay: float) -> None:
    await asyncio.sleep(delay)  # a newer batch cancels the task here, and only here
    me = asyncio.current_task()
    if _pending.get(call_id) is me:
        del _pending[call_id]
    earlier, _scoring[call_id] = _scoring.get(call_id), me  # pyright: ignore[reportArgumentType]
    try:
        if earlier is not None and not earlier.done():
            await asyncio.wait([earlier])  # two scorings of one conversation never overlap; the later one wins
        await scoring._score_and_alert(call_id)
    finally:
        if _scoring.get(call_id) is me:
            del _scoring[call_id]


def _schedule(call_id: int) -> None:
    """Score the conversation once it has been quiet for OTEL_SCORE_DELAY_S; each new batch restarts the wait."""
    _cancel(call_id)
    scoring._resuming.discard(call_id)
    task = asyncio.create_task(_score_later(call_id, max(0.0, float(settings.otel_score_delay_s))))
    _pending[call_id] = task
    _bg.add(task)
    task.add_done_callback(_bg.discard)
