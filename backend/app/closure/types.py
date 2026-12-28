# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What goes into and comes out of the closure rules."""
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class ChangeSource(StrEnum):
    PROMPT = "prompt"
    CODE = "code"
    KNOWLEDGE = "knowledge"
    TOOL = "tool"


class Strength(StrEnum):
    """How much a matching conversation says about the issue."""

    WEAK = "weak"  # a pass may only mean that the situation did not come up
    STRONG = "strong"


class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    JUDGE_UNCERTAIN = "judge_uncertain"
    BUDGET_EXCEEDED = "budget_exceeded"
    MASKING_BLOCKED = "masking_blocked"
    UNPARSEABLE_VALUE = "unparseable_value"
    ERROR = "error"

    @property
    def judged(self) -> bool:
        return self in (Verdict.PASS, Verdict.FAIL)


@dataclass(frozen=True)
class ChangeLandedEvent:
    agent_id: int
    source: ChangeSource
    ref: str
    commit_sha: str | None  # None for a prompt change, for example
    landed_at: datetime


@dataclass(frozen=True)
class IssueScope:
    agent_id: int
    metric_id: int


@dataclass(frozen=True)
class Observation:
    """One conversation's verdict on one metric. `values` is usually a dict, so an observation may not be hashable."""

    conversation_id: int
    agent_id: int | None
    metric_id: int
    source_type: str
    environment: str | None  # the value of `call_logs.environment`; None: not known
    happened_at: datetime
    verdict: Verdict
    values: Mapping[str, object]  # what a predicate may read


@dataclass(frozen=True)
class Match:
    observations: tuple[Observation, ...]
    matcher: str
    strength: Strength
