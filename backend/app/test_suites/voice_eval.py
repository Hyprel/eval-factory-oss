# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The deterministic checks of one voice test conversation: its tool ledger, end state, and turn timings.

Pure, and never raises on JSON-like input: what cannot be read is inconclusive, never a pass.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple, Optional, TypedDict, TypeGuard, cast

from ..enums import TestResultStatus

Status = Literal["pass", "fail", "inconclusive"]
# yes, no, or unknown (None): a ledger entry that could match but cannot be read
Match = Optional[bool]


class VoiceCheck(TypedDict):
    check: str
    name: str
    layer: int
    verdict_role: Literal["deciding"]
    status: Status
    passed: Optional[bool]
    detail: str
    measured: object
    threshold: object


class _Turn(NamedTuple):
    caller: bool
    start: float
    end: float
    answers: bool  # False for a turn of which nobody heard a word


THRESHOLDS = {
    "max_latency_ms": "Response latency",
    "max_dead_air_ms": "Dead air",
    "max_overlaps": "Talk-over",
    "max_unanswered_turns": "Unanswered turns",
}
_UNREADABLE = "The turn timings are missing or unreadable."


def _mapping(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, Mapping)


def _list(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, (list, tuple))


def _number(value: object) -> TypeGuard[float]:
    """A finite number that is not negative; True is not 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _text(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _ms(value: float) -> str:
    return f"{int(value) if value == int(value) else round(value, 1)} ms"


def _check(check: str, name: str, layer: int, status: Status, detail: str, measured: object = None, threshold: object = None) -> VoiceCheck:
    return {"check": check, "name": name, "layer": layer, "verdict_role": "deciding", "status": status,
            "passed": None if status == "inconclusive" else status == "pass", "detail": detail, "measured": measured, "threshold": threshold}


def _same(found: object, wanted: object) -> bool:
    """Strict JSON equality: "1" is not 1 and True is not 1, but 1 is 1.0. A stack, so depth cannot overflow."""
    stack = [(found, wanted)]
    while stack:
        a, b = stack.pop()
        if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
            if a is not b:
                return False
        elif isinstance(a, (int, float)) or isinstance(a, str):
            if isinstance(a, str) != isinstance(b, str) or a != b:
                return False
        elif _list(a) and _list(b) and len(a) == len(b):
            stack.extend(zip(a, b))
        elif _mapping(a) and _mapping(b) and a.keys() == b.keys():
            stack.extend((a[key], b[key]) for key in a)
        else:
            return False
    return True


def _matcher(value: object, extra: tuple[str, ...] = ()) -> Optional[Mapping[object, object]]:
    """The matcher, or None when it is malformed. An unknown key is: a misspelt filter must not widen the match."""
    if not _mapping(value) or not _text(value.get("name")) or set(value) - {"name", "arguments", "outcome", *extra}:
        return None
    if "arguments" in value and not _mapping(value["arguments"]):
        return None
    if "outcome" in value and value["outcome"] not in ("ok", "error"):
        return None
    return value


def _match(call: object, matcher: Mapping[object, object]) -> Match:
    if not _mapping(call) or not _text(call.get("name")):
        return None
    if call["name"] != matcher["name"]:
        return False
    unknown = False
    wanted = matcher.get("arguments")
    if _mapping(wanted):
        given = call.get("arguments")
        if not _mapping(given):
            unknown = True
        elif any(key not in given or not _same(given[key], value) for key, value in wanted.items()):
            return False
    if "outcome" in matcher:
        outcome = call.get("outcome")
        if outcome not in ("ok", "error"):
            unknown = True
        elif outcome != matcher["outcome"]:
            return False
    return None if unknown else True


def _called(kind: str, assertion: Mapping[object, object], calls: Optional[Sequence[object]]) -> VoiceCheck:
    wanted = _matcher(assertion, ("kind",))
    tool = assertion.get("name")
    tool = tool if _text(tool) else "a tool"
    filtered = " with matching details" if "arguments" in assertion or "outcome" in assertion else ""
    name = f"{'Calls' if kind == 'tool_called' else 'Never calls'} {tool}{filtered}"
    if wanted is None:
        return _check(kind, name, 1, "inconclusive", "This assertion is malformed.")
    if calls is None:
        return _check(kind, name, 1, "inconclusive", "The tool calls were not recorded.")
    matches = [_match(call, wanted) for call in calls]
    count = matches.count(True)
    times = f"{count} matching {'call' if count == 1 else 'calls'}"
    if count:
        status: Status = "pass" if kind == "tool_called" else "fail"
        detail = f"{tool} was called: {times}."
    elif None in matches:
        status, detail = "inconclusive", f"A recorded call that could be {tool} is missing what is needed to tell."
    else:
        status = "fail" if kind == "tool_called" else "pass"
        detail = f"No matching call to {tool} was recorded."
    return _check(kind, name, 1, status, detail, count)


def _order(assertion: Mapping[object, object], calls: Optional[Sequence[object]]) -> VoiceCheck:
    before, after = _matcher(assertion.get("before")), _matcher(assertion.get("after"))
    title = assertion.get("name")
    if before is None or after is None:
        return _check("tool_order", title if _text(title) else "Tool order", 1, "inconclusive", "This assertion is malformed.")
    first, then = str(before["name"]), str(after["name"])
    name = title if _text(title) else f"{first} before {then}"
    if calls is None:
        return _check("tool_order", name, 1, "inconclusive", "The tool calls were not recorded.")
    seen: Match = False  # has `before` happened yet: yes, no, unknown
    later: list[Match] = []
    early = unsure = False
    for call in calls:
        is_after = _match(call, after)
        if is_after is not False:
            later.append(is_after)
            if seen is not True:
                if is_after and seen is False:
                    early = True
                else:
                    unsure = True
        is_before = _match(call, before)
        if is_before or (is_before is None and seen is False):
            seen = is_before
    count = later.count(True)
    if early:
        return _check("tool_order", name, 1, "fail", f"{then} was called without an earlier matching {first}.", count)
    if unsure:
        return _check("tool_order", name, 1, "inconclusive", f"The recorded calls cannot show whether {first} came before {then}.", count)
    matching = "matching call" if "arguments" in after or "outcome" in after else "call"
    detail = f"Every {matching} to {then} came after {first}." if later else f"A {matching} to {then} was never made."
    return _check("tool_order", name, 1, "pass", detail, count)


def _state(assertion: Mapping[object, object], state: object) -> VoiceCheck:
    path, title = assertion.get("path"), assertion.get("name")
    steps = path if _list(path) and path else None
    if steps is None or "equals" not in assertion or not all(isinstance(s, str) or (type(s) is int and 0 <= s) for s in steps):
        return _check("state_equals", title if _text(title) else "End state", 1, "inconclusive", "This assertion is malformed.")
    # a path holds keys and positions, never values
    dotted = ".".join(s if isinstance(s, str) else str(min(cast(int, s), 10**12)) for s in steps)
    name, expected = title if _text(title) else f"End state of {dotted}", assertion["equals"]
    found = state
    for step in steps:
        if isinstance(step, str) and _mapping(found) and step in found:
            found = found[step]
        elif type(step) is int and _list(found) and step < len(found):
            found = found[step]
        else:
            return _check("state_equals", name, 1, "inconclusive", f"The end state has no value at {dotted}.", threshold=expected)
    same = _same(found, expected)
    detail = f"{dotted} {'holds' if same else 'does not hold'} the expected value."
    return _check("state_equals", name, 1, "pass" if same else "fail", detail, found, expected)


def _assertion(assertion: object, calls: Optional[Sequence[object]], state: object) -> VoiceCheck:
    if not _mapping(assertion):
        return _check("assertion", "Assertion", 1, "inconclusive", "This assertion is not an object.")
    kind = assertion.get("kind")
    kind = kind if _text(kind) else "assertion"
    if kind == "tool_called" or kind == "tool_not_called":
        return _called(kind, assertion, calls)
    if kind == "tool_order":
        return _order(assertion, calls)
    if kind == "state_equals":
        return _state(assertion, state)
    title = assertion.get("name")
    return _check(kind, title if _text(title) else "Unknown assertion", 1,
                  "inconclusive", "This kind of assertion is not known.")


def _turns(timeline: object) -> Optional[list[_Turn]]:
    """The turns by start time, or None when there are none or any one cannot be read."""
    turns = timeline.get("turns") if _mapping(timeline) else None
    if not _list(turns) or not turns:
        return None
    out: list[_Turn] = []
    for turn in turns:
        if not _mapping(turn) or turn.get("speaker") not in ("caller", "agent"):
            return None
        start, end = turn.get("start_ms"), turn.get("end_ms")
        if not _number(start) or not _number(end) or end < start:
            return None
        out.append(_Turn(turn["speaker"] == "caller", start, end, "content" not in turn or _text(turn["content"])))
    return sorted(out, key=lambda t: t.start)


def _answers(turns: Sequence[_Turn]) -> list[tuple[_Turn, Optional[_Turn]]]:
    """Each caller turn with the first agent turn that starts from its start up to the next caller turn's. An agent turn
    whose `content` is blank is not an answer."""
    callers = [t for t in turns if t.caller]
    agents = [t for t in turns if not t.caller and t.answers]
    ends = [t.start for t in callers[1:]] + [math.inf]
    return [(c, next((a for a in agents if c.start <= a.start < end), None)) for c, end in zip(callers, ends)]


def _within(key: str, measured: float, limit: float, detail: str) -> VoiceCheck:
    return _check(key, THRESHOLDS[key], 2, "pass" if measured <= limit else "fail", detail, measured, limit)


def _unmeasured(key: str, detail: str, limit: float, measured: object = None) -> VoiceCheck:
    return _check(key, THRESHOLDS[key], 2, "inconclusive", detail, measured, limit)


def _waits(turns: Sequence[_Turn]) -> list[tuple[float, float]]:
    """(when the caller stopped, how long until the answer) for each caller turn that was answered."""
    return [(caller.end, max(0, agent.start - caller.end)) for caller, agent in _answers(turns) if agent]


def waits(timeline: object) -> list[tuple[float, float]]:
    """The response times the latency check reads; none when the timeline cannot be read."""
    return _waits(_turns(timeline) or [])


def _latency(turns: Sequence[_Turn], limit: float) -> VoiceCheck:
    found = [wait for _, wait in _waits(turns)]
    if not found:
        return _unmeasured("max_latency_ms", "No caller turn was answered, so there is no response time.", limit)
    longest, left_out = max(found), len(_answers(turns)) - len(found)
    note = f" {left_out} unanswered caller {'turn was' if left_out == 1 else 'turns were'} left out." if left_out else ""
    return _within("max_latency_ms", longest, limit, f"The slowest response took {_ms(longest)}; the limit is {_ms(limit)}.{note}")


def _dead_air(turns: Sequence[_Turn], duration: object, limit: float) -> VoiceCheck:
    longest = heard_until = 0
    for turn in turns:
        if turn.end > turn.start:  # a turn of no length does not break a silence
            longest, heard_until = max(longest, turn.start - heard_until), max(heard_until, turn.end)
    if _number(duration):
        longest = max(longest, duration - heard_until)
    elif longest <= limit:
        return _unmeasured("max_dead_air_ms", "The call length is missing, so the silence at the end was not measured.", limit, longest)
    return _within("max_dead_air_ms", longest, limit, f"The longest silence was {_ms(longest)}; the limit is {_ms(limit)}.")


def _overlaps(turns: Sequence[_Turn], limit: float) -> VoiceCheck:
    callers = [t for t in turns if t.caller]
    agents = [t for t in turns if not t.caller]
    if not callers or not agents:
        return _unmeasured("max_overlaps", "Talk-over needs a turn from both the caller and the agent.", limit)
    count = sum(min(c.end, a.end) > max(c.start, a.start) for c in callers for a in agents)
    return _within("max_overlaps", count, limit, f"Caller and agent spoke at once {count} {'time' if count == 1 else 'times'}.")


def _unanswered(turns: Sequence[_Turn], limit: float) -> VoiceCheck:
    pairs = _answers(turns)
    if not pairs:
        return _unmeasured("max_unanswered_turns", "There is no caller turn to answer.", limit)
    count = sum(agent is None for _, agent in pairs)
    return _within("max_unanswered_turns", count, limit, f"{count} of {len(pairs)} caller turns got no answer.")


def _thresholds(timeline: object, thresholds: object) -> list[VoiceCheck]:
    if thresholds is None:
        return []
    if not _mapping(thresholds):
        return [_check("thresholds", "Thresholds", 2, "inconclusive", "The thresholds are not an object.")]
    turns = _turns(timeline)
    out: list[VoiceCheck] = []
    for key, name in THRESHOLDS.items():
        limit = thresholds.get(key)
        if limit is None:
            continue
        if not _number(limit):
            out.append(_check(key, name, 2, "inconclusive", "The limit is not a number of zero or more."))
        elif turns is None:
            out.append(_unmeasured(key, _UNREADABLE, limit))
        elif key == "max_latency_ms":
            out.append(_latency(turns, limit))
        elif key == "max_dead_air_ms":
            out.append(_dead_air(turns, cast(Mapping[object, object], timeline).get("duration_ms"), limit))
        elif key == "max_overlaps":
            out.append(_overlaps(turns, limit))
        else:
            out.append(_unanswered(turns, limit))
    for key, value in thresholds.items():
        if key not in THRESHOLDS and value is not None:
            out.append(_check(str(key), str(key).strip() or "Unknown threshold", 2, "inconclusive", "This threshold is not known, so nothing was checked."))
    return out


def evaluate_voice(
    timeline: Optional[Mapping[str, object]],
    tool_calls: Optional[Sequence[Mapping[str, object]]],
    *,
    assertions: Sequence[Mapping[str, object]] = (),
    thresholds: Optional[Mapping[str, object]] = None,
    state: Optional[Mapping[str, object]] = None,
) -> list[VoiceCheck]:
    """One check per assertion, then one per threshold. `tool_calls` is in time order; None is not recorded."""
    # the callers are typed, the stored JSON they pass is not
    given = cast(object, assertions)
    calls = cast(object, tool_calls)
    ledger = calls if _list(calls) else None
    if _list(given):
        out = [_assertion(a, ledger, state) for a in given]
    else:
        out = [] if given is None else [_check("assertions", "Assertions", 1, "inconclusive", "The assertions are not a list.")]
    return out + _thresholds(timeline, thresholds)


def verdict(checks: Sequence[VoiceCheck]) -> TestResultStatus:
    found = {check["status"] for check in checks}
    if "fail" in found:
        return TestResultStatus.FAIL
    if "inconclusive" in found:
        return TestResultStatus.INCONCLUSIVE
    return TestResultStatus.PASS if "pass" in found else TestResultStatus.NO_VERDICT
