# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The rules that pick which conversations test an issue."""
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import Protocol

from ..enums import CallEnvironment
from .types import ChangeLandedEvent, IssueScope, Match, Observation, Strength, Verdict

# An allow-list, so that an environment added later is left out until someone adds it here.
REAL_ENVIRONMENTS = (CallEnvironment.PRODUCTION, CallEnvironment.UNKNOWN, None)


class ClosureMatcher(Protocol):
    name: str
    strength: Strength

    def matches(self, scope: IssueScope, observation: Observation) -> bool: ...


class MetricScopeMatcher:
    """Same agent and same metric."""

    name: str = "metric_scope"
    strength: Strength = Strength.WEAK

    def matches(self, scope: IssueScope, observation: Observation) -> bool:
        return _in_scope(scope, observation)


class PredicateMatcher:
    """Same agent and same metric, and the predicate says True about the observation's values."""

    name: str = "predicate"
    strength: Strength = Strength.STRONG

    def __init__(self, predicate: Callable[[Mapping[str, object]], bool]) -> None:
        self._predicate = predicate

    def matches(self, scope: IssueScope, observation: Observation) -> bool:
        if not _in_scope(scope, observation):
            return False
        result = self._predicate(observation.values)
        if not isinstance(result, bool):
            raise TypeError(f"The predicate must return True or False, not {result!r}.")
        return result


class SemanticMatcher:
    """Will compare by meaning; not built yet."""

    name: str = "semantic"
    strength: Strength = Strength.WEAK

    def matches(self, scope: IssueScope, observation: Observation) -> bool:
        raise NotImplementedError("Matching conversations by meaning is not built yet.")


def select(event: ChangeLandedEvent, scope: IssueScope, observations: Iterable[Observation], matcher: ClosureMatcher) -> Match:
    """The conversations after `event` that test the issue, one observation each, oldest first."""
    observations = list(observations)
    agent_id = _known_agent(event.agent_id, "change")
    if agent_id != _known_agent(scope.agent_id, "issue"):
        raise ValueError(f"The change is for agent {agent_id}, but the issue is for agent {scope.agent_id}.")
    landed_at = _moment(event.landed_at, "The change")
    timed = [(_moment(o.happened_at, f"Conversation {o.conversation_id}"), o) for o in observations]

    eligible = [
        (moment, o) for moment, o in timed
        if _in_scope(scope, o) and moment > landed_at and o.source_type != "replay" and o.environment in REAL_ENVIRONMENTS
    ]
    _refuse_conflicts(o for _, o in eligible)

    accepted = [(moment, o) for moment, o in eligible if matcher.matches(scope, o) is True]
    accepted.sort(key=lambda pair: (pair[0], pair[1].conversation_id))
    earliest: dict[int, Observation] = {}
    for _, o in accepted:
        earliest.setdefault(o.conversation_id, o)
    return Match(observations=tuple(earliest.values()), matcher=matcher.name, strength=matcher.strength)


def _in_scope(scope: IssueScope, observation: Observation) -> bool:
    return observation.agent_id is not None and observation.agent_id == scope.agent_id and observation.metric_id == scope.metric_id


def _known_agent(agent_id: int | None, owner: str) -> int:
    if agent_id is None:
        raise ValueError(f"The {owner} has no agent.")
    return agent_id


def _moment(time: datetime, owner: str) -> datetime:
    """`time` in UTC: Python compares two times of one zone by the clock on the wall, which repeats an hour in autumn."""
    if time.utcoffset() is None:
        raise ValueError(f"{owner} has a time without a time zone: {time.isoformat()}.")
    return time.astimezone(UTC)


def _refuse_conflicts(observations: Iterable[Observation]) -> None:
    verdicts: dict[int, Verdict] = {}
    for o in observations:
        first = verdicts.setdefault(o.conversation_id, o.verdict)
        if first != o.verdict:
            raise ValueError(f"Conversation {o.conversation_id} has different verdicts: {first} and {o.verdict}.")
