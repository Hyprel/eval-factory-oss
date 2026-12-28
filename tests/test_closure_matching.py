# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The closure package: which conversations after a change test an issue. Nothing here uses the database."""
import random
from collections.abc import Mapping
from dataclasses import FrozenInstanceError, fields, replace
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from app.closure import (
    ChangeLandedEvent,
    ChangeSource,
    ClosureMatcher,
    IssueScope,
    Match,
    MetricScopeMatcher,
    Observation,
    PredicateMatcher,
    SemanticMatcher,
    Strength,
    Verdict,
    select,
)

LANDED = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
INDIA = timezone(timedelta(hours=5, minutes=30))
EVENT = ChangeLandedEvent(agent_id=1, source=ChangeSource.PROMPT, ref="v2", commit_sha=None, landed_at=LANDED)
SCOPE = IssueScope(agent_id=1, metric_id=10)
UNJUDGED = [v for v in Verdict if v not in (Verdict.PASS, Verdict.FAIL)]


def obs(conversation_id: int = 100, minutes: int = 5, **changes: Any) -> Observation:
    base = Observation(conversation_id=conversation_id, agent_id=1, metric_id=10, source_type="vapi", environment="production",
                       happened_at=LANDED + timedelta(minutes=minutes), verdict=Verdict.PASS, values={})
    return replace(base, **changes)


class SaysYes:
    """A custom matcher that accepts everything and remembers what it was asked."""

    name = "says_yes"
    strength = Strength.STRONG

    def __init__(self, answer: Any = True) -> None:
        self.answer = answer
        self.asked: list[Observation] = []

    def matches(self, scope: IssueScope, observation: Observation) -> bool:
        self.asked.append(observation)
        return self.answer


def picked(observations: list[Observation], matcher: ClosureMatcher | None = None) -> list[Observation]:
    return list(select(EVENT, SCOPE, observations, matcher or MetricScopeMatcher()).observations)


def test_enum_values():
    assert [s.value for s in ChangeSource] == ["prompt", "code", "knowledge", "tool"]
    assert [s.value for s in Strength] == ["weak", "strong"]
    assert [v.value for v in Verdict] == ["pass", "fail", "judge_uncertain", "budget_exceeded", "masking_blocked",
                                          "unparseable_value", "error"]


def test_only_pass_and_fail_are_judged():
    assert {v.value for v in Verdict if v.judged} == {"pass", "fail"}
    assert all(v.judged is False for v in UNJUDGED) and len(UNJUDGED) == 5


def test_an_unknown_verdict_raises():
    with pytest.raises(ValueError):
        Verdict("nope")


@pytest.mark.parametrize("instance, names", [
    (EVENT, ["agent_id", "source", "ref", "commit_sha", "landed_at"]),
    (SCOPE, ["agent_id", "metric_id"]),
    (obs(), ["conversation_id", "agent_id", "metric_id", "source_type", "environment", "happened_at", "verdict", "values"]),
    (Match(observations=(), matcher="m", strength=Strength.WEAK), ["observations", "matcher", "strength"]),
])
def test_dataclasses_are_frozen_with_these_fields(instance: Any, names: list[str]):
    assert [f.name for f in fields(instance)] == names
    for name in names:
        with pytest.raises(FrozenInstanceError):
            setattr(instance, name, None)


def test_metric_scope_matcher():
    matcher = MetricScopeMatcher()
    assert matcher.strength is Strength.WEAK
    assert matcher.matches(SCOPE, obs()) is True
    assert matcher.matches(SCOPE, obs(agent_id=2)) is False
    assert matcher.matches(SCOPE, obs(agent_id=None)) is False
    assert matcher.matches(SCOPE, obs(metric_id=11)) is False


def test_metric_scope_matcher_never_matches_two_missing_agents():
    no_agent: Any = None
    assert MetricScopeMatcher().matches(IssueScope(agent_id=no_agent, metric_id=10), obs(agent_id=None)) is False


def test_predicate_matcher():
    matcher = PredicateMatcher(lambda values: values["refund"] == "asked")
    asked = {"refund": "asked"}
    assert matcher.strength is Strength.STRONG
    assert matcher.matches(SCOPE, obs(values=asked)) is True
    assert matcher.matches(SCOPE, obs(values={"refund": "no"})) is False
    assert matcher.matches(SCOPE, obs(values=asked, agent_id=2)) is False
    assert matcher.matches(SCOPE, obs(values=asked, agent_id=None)) is False
    assert matcher.matches(SCOPE, obs(values=asked, metric_id=11)) is False


def test_the_predicates_own_exception_reaches_the_caller():
    mistake = KeyError("refund")

    def predicate(values: Mapping[str, object]) -> bool:
        raise mistake

    with pytest.raises(KeyError) as caught:
        picked([obs()], PredicateMatcher(predicate))
    assert caught.value is mistake


@pytest.mark.parametrize("result", [1, None])
def test_a_predicate_must_return_a_bool(result: Any):
    with pytest.raises(TypeError):
        picked([obs()], PredicateMatcher(lambda values: result))


def test_semantic_matcher_is_not_built():
    with pytest.raises(NotImplementedError) as caught:
        SemanticMatcher().matches(SCOPE, obs())
    assert str(caught.value)


@pytest.mark.parametrize("event_agent, scope_agent", [(None, 1), (1, None), (None, None), (1, 2)])
def test_missing_or_different_agents_are_refused(event_agent: Any, scope_agent: Any):
    with pytest.raises(ValueError):
        select(replace(EVENT, agent_id=event_agent), replace(SCOPE, agent_id=scope_agent), [], MetricScopeMatcher())


class NoOffset(tzinfo):
    def utcoffset(self, dt: datetime | None) -> None:
        return None


@pytest.mark.parametrize("zone", [None, NoOffset()])
def test_a_change_time_without_a_zone_is_refused(zone: tzinfo | None):
    with pytest.raises(ValueError):
        select(replace(EVENT, landed_at=LANDED.replace(tzinfo=zone)), SCOPE, [], MetricScopeMatcher())


@pytest.mark.parametrize("changes", [
    {}, {"source_type": "replay"}, {"agent_id": 2}, {"agent_id": None}, {"metric_id": 11}, {"environment": "simulation"},
])
@pytest.mark.parametrize("zone", [None, NoOffset()])
def test_an_observation_time_without_a_zone_is_refused(changes: dict[str, Any], zone: tzinfo | None):
    without_zone = obs(101, happened_at=LANDED.replace(tzinfo=zone), **changes)
    with pytest.raises(ValueError):
        picked([obs(), without_zone])


@pytest.mark.parametrize("changes", [
    {"agent_id": 2},
    {"agent_id": None},
    {"metric_id": 11},
    {"happened_at": LANDED - timedelta(seconds=1)},
    {"happened_at": LANDED},
    {"happened_at": LANDED.astimezone(INDIA)},
    {"source_type": "replay"},
    {"environment": "uat"},
    {"environment": "simulation"},
    {"environment": "added_later"},
], ids=str)
def test_no_matcher_can_bring_back_what_is_left_out(changes: dict[str, Any]):
    kept, left_out, matcher = obs(1), obs(2, **changes), SaysYes()
    assert picked([left_out, kept], matcher) == [kept]
    assert matcher.asked == [kept]


def test_times_compare_as_moments():
    later = obs(happened_at=(LANDED + timedelta(seconds=1)).astimezone(timezone(timedelta(hours=-8))))
    assert picked([later]) == [later]


def test_the_repeated_hour_of_autumn_compares_as_moments():
    # 01:30 happens twice in New York on this night; fold=1 is the second one, an hour later.
    first = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/New_York"))
    after = obs(happened_at=first.replace(fold=1, minute=10))
    assert select(replace(EVENT, landed_at=first), SCOPE, [after], MetricScopeMatcher()).observations == (after,)


@pytest.mark.parametrize("environment", ["production", "unknown", None])
def test_real_environments_count(environment: str | None):
    observation = obs(environment=environment)
    assert picked([observation]) == [observation]


def test_a_simulated_call_on_a_real_platform_does_not_count():
    assert picked([obs(source_type="elevenlabs", environment="simulation")]) == []


@pytest.mark.parametrize("other", [Verdict.FAIL, Verdict.ERROR])
def test_different_verdicts_for_one_conversation_are_refused(other: Verdict):
    matcher = SaysYes()
    with pytest.raises(ValueError, match="4321"):
        picked([obs(1), obs(4321), obs(4321, 6, verdict=other)], matcher)
    assert matcher.asked == []


def test_a_predicate_cannot_hide_a_conflict():
    observations = [obs(4321, values={"asked": True}), obs(4321, 6, verdict=Verdict.FAIL, values={"asked": False})]
    with pytest.raises(ValueError, match="4321"):
        picked(observations, PredicateMatcher(lambda values: values["asked"] is True))


@pytest.mark.parametrize("changes", [{"minutes": -5}, {"metric_id": 11}, {"source_type": "replay"}, {"environment": "uat"}], ids=str)
def test_a_left_out_observation_makes_no_conflict(changes: dict[str, Any]):
    kept = obs()
    assert picked([obs(verdict=Verdict.FAIL, **changes), kept]) == [kept]


def test_a_repeated_conversation_counts_once_as_the_earliest():
    early, late = obs(minutes=5), obs(minutes=9)
    assert picked([late, early]) == [early]


def test_a_repeated_conversation_keeps_the_earliest_accepted():
    early, late, latest = (obs(minutes=m, values={"asked": asked}) for m, asked in [(5, False), (9, True), (12, True)])
    assert picked([latest, early, late], PredicateMatcher(lambda values: values["asked"] is True)) == [late]


def test_a_repeat_at_the_same_moment_keeps_the_first_given():
    first, second = obs(values={"n": 1}), obs(values={"n": 2})
    assert picked([first, second]) == [first]
    assert picked([second, first]) == [second]


@pytest.mark.parametrize("verdict", UNJUDGED)
def test_unjudged_matches_stay(verdict: Verdict):
    observation = obs(verdict=verdict)
    assert picked([observation]) == [observation]


def test_the_result_is_ordered_and_the_input_unchanged():
    ordered = [obs(9, 1), obs(3, 2, happened_at=(LANDED + timedelta(minutes=2)).astimezone(INDIA)), obs(7, 2), obs(1, 3)]
    for seed in range(10):
        shuffled = random.Random(seed).sample(ordered, len(ordered))
        before = list(shuffled)
        assert picked(shuffled) == ordered
        assert shuffled == before


@pytest.mark.parametrize("matcher", [MetricScopeMatcher(), PredicateMatcher(lambda values: True), SaysYes()])
def test_the_result_names_the_matcher(matcher: ClosureMatcher):
    match = select(EVENT, SCOPE, [obs()], matcher)
    assert (match.matcher, match.strength) == (matcher.name, matcher.strength)


@pytest.mark.parametrize("answer", [1, "yes", None, False])
def test_only_true_from_a_matcher_counts(answer: Any):
    assert picked([obs()], SaysYes(answer)) == []


def test_observations_may_come_from_a_generator():
    assert select(EVENT, SCOPE, (obs(i) for i in (2, 1)), MetricScopeMatcher()).observations == (obs(1), obs(2))
