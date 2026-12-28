# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Pass rules and the conversation verdict they add up to.

A metric result whose status is "error" (the judge or the code failed, or could not derive an answer) is never a pass
and never a fail. Only Deciding metrics, and an expert's review, make a conversation's outcome:

- failed: one of them failed;
- incomplete: otherwise, when a Deciding metric has no verdict (CallLog.success None, unscored > 0);
- passed: at least one passed and none is without a verdict;
- not scored: otherwise (CallLog.success None, unscored 0).
"""
from __future__ import annotations

from typing import Any, Collection, Mapping, Optional, Sequence

from ..enums import ScoreStatus

DEFAULT_CONDITIONS = {
    "binary": {"op": "==", "value": True},
    "score": {"op": ">=", "value": 3},
}
OPS = ("==", "!=", ">", ">=", "<", "<=", "in", "not_in")


def effective_condition(eval_type: str, condition: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if condition and condition.get("op") in OPS and "value" in condition:
        return condition
    return DEFAULT_CONDITIONS.get(eval_type)


def passes(eval_type: str, value: Any, condition: Optional[dict[str, Any]]) -> Optional[bool]:
    """None means the metric is informational: it has no pass/fail meaning."""
    cond = effective_condition(eval_type, condition)
    if cond is None or value is None:
        return None
    op, target = cond["op"], cond["value"]
    try:
        if op == "==":
            return value == target
        if op == "!=":
            return value != target
        if op == "in":
            return value in (target if isinstance(target, list) else [target])
        if op == "not_in":
            return value not in (target if isinstance(target, list) else [target])
        a, b = float(value), float(target)
        return {">": a > b, ">=": a >= b, "<": a < b, "<=": a <= b}[op]
    except (TypeError, ValueError):
        return None


def describe_condition(eval_type: str, condition: Optional[dict[str, Any]]) -> str:
    cond = effective_condition(eval_type, condition)
    if cond is None:
        return "informational"
    return f"{cond['op']} {cond['value']}"


def call_outcome(scores: Sequence[Mapping[str, Any]], deciding: Collection[Any]) -> tuple[Optional[bool], int]:
    """(success, unknown) for a conversation's results. `deciding`: the ids of the Deciding metrics that apply to it. A
    result of no metric is an expert's review, which decides too.

    success is True (passed), False (failed) or None (incomplete when unknown > 0, else not scored). unknown is how many
    Deciding metrics errored, could not be derived or have no result: a fail still wins over them.
    """
    if not scores:  # nothing has scored it yet
        return None, 0
    decided = [s for s in scores if s.get("status") == ScoreStatus.OK and s.get("passed") is not None
               and (s.get("metric_id") is None or s["metric_id"] in deciding)]
    known = {s.get("metric_id") for s in scores if s.get("status") in (ScoreStatus.OK, ScoreStatus.NOT_APPLICABLE)}
    unknown = len(set(deciding) - known)
    if any(s["passed"] is False for s in decided):
        return False, unknown
    if unknown:
        return None, unknown
    return (True if decided else None), 0


def outcome_label(success: Optional[bool], unscored: int) -> Optional[str]:
    if success is True:
        return "passed"
    if success is False:
        return "failed"
    return "incomplete" if unscored else None
