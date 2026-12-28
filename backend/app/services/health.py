# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Whether a metric is doing well, when some of its results are not known (Bucket 3 contract, §11).

Pure: counts in, one object out. `/monitor`, `/overview`, `/metrics` and `/alerts` all use it, so they cannot disagree.
An errored, undecidable or overdue result is neither a pass nor a fail: the metric is `passing` only when it meets its
target even if every unknown one failed, `failing` only when it misses the target even if every unknown one passed, and
`cannot_measure` in between.
"""
from __future__ import annotations

from typing import Any, Literal, Mapping, Optional, TypedDict

State = Literal["off", "insufficient_data", "failing", "passing", "cannot_measure"]
MIN_RESULTS = 20
DEFAULT_TARGET = 0.9  # of a metric no alert watches


class UnknownBy(TypedDict):
    error: int
    not_derivable: int
    overdue: int


class Health(TypedDict):
    state: State
    passed: int
    failed: int
    unknown: int
    applicable: int
    rate: Optional[float]       # of the decided ones
    rate_low: Optional[float]   # every unknown one a fail
    rate_high: Optional[float]  # every unknown one a pass
    target: float
    min_results: int
    unknown_by: UnknownBy


def health(on: bool, passed: int, failed: int, unknown: int, target: float, min_results: int = MIN_RESULTS,
           unknown_by: Optional[Mapping[str, int]] = None) -> Health:
    """`target` is a share from 0 to 1. `unknown_by` says what the `unknown` ones are, for the words on a screen."""
    applicable = passed + failed + unknown
    rate = passed / (passed + failed) if passed + failed else None
    low = passed / applicable if applicable else None
    high = (passed + unknown) / applicable if applicable else None
    state: State
    if not on:
        state = "off"
    elif applicable < min_results or low is None or high is None:
        state = "insufficient_data"
    elif high < target:
        state = "failing"
    elif low >= target:
        state = "passing"
    else:
        state = "cannot_measure"
    by = unknown_by or {}
    return {"state": state, "passed": passed, "failed": failed, "unknown": unknown, "applicable": applicable, "rate": rate,
            "rate_low": low, "rate_high": high, "target": target, "min_results": min_results,
            "unknown_by": {"error": by.get("error", 0), "not_derivable": by.get("not_derivable", 0), "overdue": by.get("overdue", 0)}}


def of_counts(on: bool, counts: Any, target: float, min_results: int = MIN_RESULTS) -> Health:
    """health() of one metric's `scores.counts` (anything with passed, failed, error, not_derivable and overdue)."""
    by = {"error": counts.error, "not_derivable": counts.not_derivable, "overdue": counts.overdue}
    return health(on, counts.passed, counts.failed, sum(by.values()), target, min_results, by)
