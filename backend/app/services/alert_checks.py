# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What a check of an alert rule tells its webhook (Bucket 3 contract, §12): the notices an alert's health calls for,
their messages, and one attempt at sending one. Nothing here reads or writes the database."""
from __future__ import annotations

from typing import Any, Literal, NamedTuple, Optional

import httpx

from .. import netguard
from .health import Health, State

Event = Literal["breached", "recovered", "cannot_measure", "no_data", "test"]


class Check(NamedTuple):
    events: list[Event]      # to tell the hook, in this order
    breached: bool           # until a later check is passing
    noticed: Optional[Event]  # the "cannot_measure" or "no_data" notice already given for the present stretch of it
    last_state: Optional[State]  # what the last check of the 5-minute task saw


def check(state: State, *, breached: bool, last_state: Optional[State], noticed: Optional[Event], had: bool, has: bool,
          periodic: bool) -> Check:
    """One check of an enabled rule; the caller stores what it answers. `had` and `has`: were there conversations in the
    window before this one, and in this one. `periodic`: this is the 5-minute task's check. Only its checks count towards
    "cannot_measure twice in a row", so that one rescore, which checks after every result, cannot send it."""
    if state == "off":
        return Check([], breached, noticed, last_state)
    events: list[Event] = []
    if state == "failing" and not breached:
        events.append("breached")
        breached = True
    elif state == "passing" and breached:  # too few results, or unknown ones, are no recovery
        events.append("recovered")
        breached = False
    if not periodic:
        return Check(events, breached, noticed, last_state)
    if had and not has:
        if noticed != "no_data":
            events.append("no_data")
            noticed = "no_data"
    elif state == "cannot_measure":
        if last_state == "cannot_measure" and noticed != "cannot_measure":
            events.append("cannot_measure")
            noticed = "cannot_measure"
    elif has:
        noticed = None
    return Check(events, breached, noticed, state)


def message(event: Event, metric: str, now: Health) -> str:
    """The notice in words."""
    decided = now["passed"] + now["failed"]
    rate = f"{now['rate']:.0%} of {decided:,} passed" if now["rate"] is not None else "no results"
    target = f"target {now['target']:.0%}"
    if event == "breached":
        return f"{metric} is below its target: {rate} ({target})"
    if event == "recovered":
        return f"{metric} is back at its target: {rate} ({target})"
    if event == "cannot_measure":
        return f"Judge errors: {now['unknown']:,} of {now['applicable']:,} could not be judged"
    if event == "no_data":
        return f"{metric}: no conversations in this window, though the one before had some"
    return f"Test message for {metric}"


def payload(event: Event, *, alert: str, metric: str, window_hours: int, now: Health) -> dict[str, Any]:
    """What is posted to the hook. The keys an `alert.breached` message has always had keep their meaning."""
    body = {
        "type": f"alert.{event}", "alert": alert, "metric": metric, "message": message(event, metric, now),
        "threshold": now["target"], "pass_rate": None if now["rate"] is None else round(now["rate"], 4),
        "evaluations": now["passed"] + now["failed"], "errors": now["unknown"], "window_hours": window_hours, "health": now,
    }
    return {**body, "test": True} if event == "test" else body


class Sent(NamedTuple):
    error: str      # "" when the hook took it
    retry: bool     # whether another attempt could go better


async def send(url: str, body: dict[str, Any]) -> Sent:
    """One attempt. The error never quotes the hook's address or what was sent: both can hold secrets."""
    try:  # checked again and pinned to the checked address: the name may resolve elsewhere by now
        response = await netguard.request("POST", url, json=body, timeout=8.0)
    except netguard.UnsafeURL:
        return Sent("Webhook refused: this address may not be called from the server", False)
    except httpx.HTTPError as exc:
        return Sent(f"Webhook failed: {type(exc).__name__}", True)
    return Sent(f"Webhook answered {response.status_code}", True) if response.status_code >= 400 else Sent("", False)
