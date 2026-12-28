# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The deterministic voice checks: pure, so no database."""
import copy
import json

import pytest

from app import enums
from app.test_suites.voice_eval import evaluate_voice, verdict


def turn(speaker, start, end):
    return {"speaker": speaker, "start_ms": start, "end_ms": end, "text": "x"}


def call(name, outcome="ok", **arguments):
    return {"name": name, "arguments": arguments, "outcome": outcome}


def statuses(timeline=None, calls=None, **kwargs):
    return [c["status"] for c in evaluate_voice(timeline, calls, **kwargs)]


TIMELINE = {"duration_ms": 10000, "turns": [turn("agent", 0, 2000), turn("caller", 2500, 4000), turn("agent", 5000, 8000)]}


@pytest.mark.parametrize("assertion, calls, expected", [
    ({"kind": "tool_called", "name": "a", "arguments": {"n": "1"}}, [call("a", n="1", extra=2)], "pass"),
    ({"kind": "tool_called", "name": "a", "arguments": {"n": "1"}}, [call("a", n=1)], "fail"),
    ({"kind": "tool_called", "name": "a", "arguments": {"n": [1]}}, [call("a", n=[True])], "fail"),
    ({"kind": "tool_called", "name": "a", "arguments": {"n": 1}}, [call("a", n=1.0)], "pass"),
    ({"kind": "tool_called", "name": "a", "outcome": "ok"}, [{"name": "a"}], "inconclusive"),
    ({"kind": "tool_called", "name": "a", "outcom": "ok"}, [call("a", "error")], "inconclusive"),
    ({"kind": "tool_not_called", "name": "a"}, [], "pass"),
    ({"kind": "tool_not_called", "name": "a"}, None, "inconclusive"),
    ({"kind": "tool_not_called", "name": "a"}, ["junk"], "inconclusive"),
    ({"kind": "tool_not_called", "name": "a", "arguments": {"n": 1}}, [call("b")], "pass"),
    ({"kind": "tool_not_called", "name": "a"}, [call("a"), "junk"], "fail"),
])
def test_tool_assertions(assertion, calls, expected):
    assert statuses(calls=calls, assertions=[assertion]) == [expected]


@pytest.mark.parametrize("calls, expected", [
    ([call("otp"), call("move")], "pass"),
    ([call("move"), call("otp")], "fail"),
    ([call("move")], "fail"),
    ([call("otp", "error"), call("move")], "fail"),
    ([{"name": "otp"}, call("move")], "inconclusive"),
    ([call("move"), {"name": "otp"}], "fail"),
    (["junk", call("move")], "inconclusive"),
    ([call("otp"), "junk"], "pass"),
    ([call("other")], "pass"),
    (None, "inconclusive"),
])
def test_tool_order(calls, expected):
    order = {"kind": "tool_order", "before": {"name": "otp", "outcome": "ok"}, "after": {"name": "move"}}
    assert statuses(calls=calls, assertions=[order]) == [expected]


def test_tool_order_needs_a_strictly_earlier_call():
    order = {"kind": "tool_order", "before": {"name": "a"}, "after": {"name": "a"}}
    assert statuses(calls=[call("a")], assertions=[order]) == ["fail"]


@pytest.mark.parametrize("path, equals, expected", [
    (["cards", 0, "status"], "active", "pass"),
    (["cards", 0, "status"], "blocked", "fail"),
    (["cards", 1, "status"], "active", "inconclusive"),
    (["cards", True, "status"], "active", "inconclusive"),
    (["cards", -1, "status"], "active", "inconclusive"),
    ([], "active", "inconclusive"),
])
def test_state_equals(path, equals, expected):
    state = {"cards": [{"status": "active"}]}
    assert statuses(assertions=[{"kind": "state_equals", "path": path, "equals": equals}], state=state) == [expected]


def test_timings():
    checks = evaluate_voice(TIMELINE, None, thresholds={
        "max_latency_ms": 1000, "max_dead_air_ms": 1999, "max_overlaps": 0, "max_unanswered_turns": 0, "max_latncy": 1})
    assert [(c["check"], c["status"], c["measured"]) for c in checks] == [
        ("max_latency_ms", "pass", 1000), ("max_dead_air_ms", "fail", 2000), ("max_overlaps", "pass", 0),
        ("max_unanswered_turns", "pass", 0), ("max_latncy", "inconclusive", None)]


def test_an_agent_that_only_talks_through_the_caller_has_not_answered():
    timeline = {"duration_ms": 6000, "turns": [turn("agent", 0, 6000), turn("caller", 1000, 2000)]}
    assert statuses(timeline, thresholds={"max_latency_ms": 9, "max_unanswered_turns": 0, "max_overlaps": 0}) == [
        "inconclusive", "fail", "fail"]


def test_silence_at_an_unmeasured_end():
    timeline = {"turns": [turn("agent", 3000, 4000), turn("caller", 1000, 1000)]}
    assert statuses(timeline, thresholds={"max_dead_air_ms": 3000}) == ["inconclusive"]
    assert statuses(timeline, thresholds={"max_dead_air_ms": 2999}) == ["fail"]


@pytest.mark.parametrize("bad", [
    None, {}, {"turns": []}, {"turns": "x"}, {"turns": [None]}, {"turns": [turn("bot", 0, 1)]}, {"turns": [turn("agent", 5, 1)]},
    {"turns": [turn("agent", True, 1)]}, {"turns": [turn("agent", 0, float("nan"))]}, {"turns": [turn("agent", 0, 10**400)]},
])
def test_unreadable_turns_never_pass(bad):
    limits = dict.fromkeys(["max_latency_ms", "max_dead_air_ms", "max_overlaps", "max_unanswered_turns"], 10**6)
    assert statuses(bad, thresholds=limits) == ["inconclusive"] * 4


def test_bad_input_is_inconclusive_and_never_raises():
    deep: list = []
    for _ in range(100_000):
        deep = [deep]
    checks = evaluate_voice(
        TIMELINE, [{"name": ["a"], "arguments": 3}],
        assertions=[None, {}, {"kind": ["x"]}, {"kind": "tool_called"}, {"kind": "tool_called", "name": "a", "outcome": []},
                    {"kind": "state_equals", "path": ["d"], "equals": deep}, {"kind": "state_equals", "path": [10**5000], "equals": 1}],
        thresholds={"max_overlaps": 10**5000, "max_latency_ms": float("inf"), "max_dead_air_ms": True},
        state={"d": copy.copy(deep)})
    assert [c["status"] for c in checks] == ["inconclusive"] * 5 + ["pass"] + ["inconclusive"] * 4
    assert statuses(TIMELINE, thresholds=[1]) == ["inconclusive"]
    assert statuses(TIMELINE, "not a list", assertions=[{"kind": "tool_not_called", "name": "a"}]) == ["inconclusive"]
    assert statuses(TIMELINE, assertions="x") == ["inconclusive"]


def test_no_detail_quotes_an_argument_value_and_inputs_are_untouched():
    calls = [call("otp", otp="481201")]
    assertions = [{"kind": "tool_called", "name": "otp", "arguments": {"otp": "481201"}},
                  {"kind": "tool_order", "before": {"name": "otp", "arguments": {"otp": "481201"}}, "after": {"name": "otp"}}]
    before = copy.deepcopy((calls, assertions))
    checks = evaluate_voice(TIMELINE, calls, assertions=assertions)
    assert (calls, assertions) == before
    assert "481201" not in "".join(c["detail"] + c["name"] for c in checks)
    json.dumps(checks)
    for c in checks:
        assert c["passed"] is {"pass": True, "fail": False, "inconclusive": None}[c["status"]]


def test_verdict():
    one = evaluate_voice(None, [], assertions=[{"kind": "tool_not_called", "name": "a"}])
    unsure = evaluate_voice(None, None, assertions=[{"kind": "tool_not_called", "name": "a"}])
    failed = evaluate_voice(None, [], assertions=[{"kind": "tool_called", "name": "a"}])
    assert verdict([]) is enums.TestResultStatus.NO_VERDICT and evaluate_voice(None, None) == []
    assert verdict(one) is enums.TestResultStatus.PASS
    assert verdict(one + unsure) is enums.TestResultStatus.INCONCLUSIVE
    assert verdict(one + unsure + failed) is enums.TestResultStatus.FAIL


def test_a_tool_check_says_in_its_title_what_it_wants():
    kinds = [{"kind": "tool_called", "name": "refund"}, {"kind": "tool_not_called", "name": "refund"}]
    assert [c["name"] for c in evaluate_voice(None, [], assertions=kinds)] == ["Calls refund", "Never calls refund"]


def test_a_filtered_tool_check_only_speaks_of_matching_calls():
    order = {"kind": "tool_order", "before": {"name": "verify", "outcome": "ok"}, "after": {"name": "update", "outcome": "ok"}}
    never = {"kind": "tool_not_called", "name": "update", "outcome": "ok"}
    for ledger in ([call("update", "error")], [call("update", "error"), call("verify"), call("update")]):
        got = evaluate_voice(None, ledger, assertions=[order, never])
        assert got[0]["status"] == "pass" and "matching call" in got[0]["detail"]
        assert "matching" in got[1]["name"]
