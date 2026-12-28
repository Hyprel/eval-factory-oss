# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for voice test suites, Phase A, section 1: the pure voice checks. Numbers are worked by hand."""
import copy
import json
import math

import pytest
from app.enums import TestResultStatus as Status
from app.test_suites.voice_eval import evaluate_voice, verdict

KEYS = {"check", "name", "layer", "verdict_role", "status", "passed", "detail", "measured", "threshold"}
PASSED = {"pass": True, "fail": False, "inconclusive": None}
LIMITS = ("max_latency_ms", "max_dead_air_ms", "max_overlaps", "max_unanswered_turns")
TITLES = ("Response latency", "Dead air", "Talk-over", "Unanswered turns")
NAN, INF, HUGE = float("nan"), float("inf"), 10**400


def turn(speaker, start, end, **more):
    return {"speaker": speaker, "start_ms": start, "end_ms": end, "text": "words", **more}


def C(start, end):
    return turn("caller", start, end)


def A(start, end):
    return turn("agent", start, end)


def timeline(*turns, duration=...):
    return {"turns": list(turns)} if duration is ... else {"turns": list(turns), "duration_ms": duration}


# Latencies 500 and 900. Silences 1000 (lead), 500, 1000, 900, and 2000 up to duration 10000.
CALL = (C(1000, 2000), A(2500, 4000), C(5000, 6000), A(6900, 8000))


def run(tl=None, tools=None, **kw):
    checks = evaluate_voice(tl, tools, **kw)
    for c in checks:
        assert set(c) == KEYS, c
        assert c["status"] in PASSED and c["passed"] is PASSED[c["status"]], c
        assert c["verdict_role"] == "deciding" and c["layer"] in (1, 2), c
        assert isinstance(c["detail"], str) and c["detail"].strip(), c
        assert isinstance(c["name"], str) and c["name"].strip(), c
    json.dumps(checks)
    return checks


def limit(key, value, tl):
    (check,) = run(tl, thresholds={key: value})
    assert (check["check"], check["layer"]) == (key, 2)
    return check


def assertion(a, tools=None, **kw):
    (check,) = run(tools=tools, assertions=[a], **kw)
    assert check["layer"] == 1
    return check


def call(name="block_card", **fields):
    return {"name": name, **fields}


def test_exact_keys_and_order_of_checks():
    assertions = [{"kind": "tool_not_called", "name": "x"}, {"kind": "tool_called", "name": "x"},
                  {"kind": "state_equals", "path": ["a"], "equals": 1}]
    thresholds = {"typo_ms": 5, **{k: 5000 for k in reversed(LIMITS)}}
    checks = run(timeline(*CALL, duration=10000), [], assertions=assertions, thresholds=thresholds, state={"a": 1})
    assert [c["check"] for c in checks] == ["tool_not_called", "tool_called", "state_equals", *LIMITS, "typo_ms"]
    assert [c["layer"] for c in checks] == [1, 1, 1, 2, 2, 2, 2, 2]
    assert [c["name"] for c in checks[3:7]] == list(TITLES)
    assert checks[-1]["status"] == "inconclusive"


def test_nothing_asked_means_no_checks_and_no_verdict():
    for kw in ({}, {"thresholds": {}}, {"thresholds": {k: None for k in LIMITS}}):
        assert run(timeline(*CALL), [], **kw) == []
    assert verdict([]) == Status.NO_VERDICT


@pytest.mark.parametrize("given", ["Card was blocked", "", None, 7, ...])
def test_an_assertion_keeps_its_own_name_only_when_it_is_a_non_empty_string(given):
    # A tool matcher's `name` is the tool's name, so only state_equals shows an assertion's own title unambiguously.
    a = {"kind": "state_equals", "path": ["a"], "equals": 1, **({} if given is ... else {"name": given})}
    check = assertion(a, state={"a": 1})
    assert check["name"] == given if given == "Card was blocked" else isinstance(check["name"], str) and check["name"]


@pytest.mark.parametrize("statuses,want", [
    ((), Status.NO_VERDICT), (("pass",), Status.PASS), (("pass", "pass"), Status.PASS),
    (("pass", "inconclusive"), Status.INCONCLUSIVE), (("inconclusive",), Status.INCONCLUSIVE),
    (("inconclusive", "fail", "pass"), Status.FAIL), (("fail",), Status.FAIL),
])
def test_verdict(statuses, want):
    assert verdict([{"status": s, "passed": PASSED[s]} for s in statuses]) == want


WANT = {"name": "block_card", "arguments": {"last4": "4101"}, "outcome": "ok"}
YES = call(arguments={"last4": "4101", "extra": 1}, outcome="ok")
NO = [call("list_cards"), {"name": "list_cards"}, call(arguments={"last4": "9999"}, outcome="ok"), call(arguments={}, outcome="ok"),
      call(arguments={"last4": 4101}, outcome="ok"), call(arguments={"last4": "4101"}, outcome="error"),
      call(outcome="error"), call(arguments={"last4": "9999"})]
UNKNOWN = [call(arguments={"last4": "4101"}), call(outcome="ok"), call(arguments="4101", outcome="ok"),
           call(arguments=None, outcome="ok"), call(arguments=["4101"], outcome="ok"),
           call(arguments={"last4": "4101"}, outcome="maybe"), call(arguments={"last4": "4101"}, outcome=None),
           None, "block_card", 5, [], {}, {"name": None}, {"name": 5, "outcome": "ok"}]


@pytest.mark.parametrize("ledger,called,not_called,count", [
    ([], "fail", "pass", 0), (NO, "fail", "pass", 0), ([YES], "pass", "fail", 1), ([YES, *NO, YES], "pass", "fail", 2),
    *[([u], "inconclusive", "inconclusive", 0) for u in UNKNOWN],
    ([*NO, UNKNOWN[0]], "inconclusive", "inconclusive", 0), ([UNKNOWN[0], YES, None], "pass", "fail", 1),
])
def test_tool_called_and_not_called_answer_yes_no_or_unknown(ledger, called, not_called, count):
    for kind, status in (("tool_called", called), ("tool_not_called", not_called)):
        check = assertion({"kind": kind, **WANT}, ledger)
        assert (check["check"], check["status"], check["measured"]) == (kind, status, count), check


@pytest.mark.parametrize("want,got,same", [
    ("4101", 4101, False), (1, True, False), (True, 1, False), (0, False, False), (1, 1.0, True), (1.0, 1, True),
    (None, None, True), (None, False, False), ([1, True], [1, 1], False), ([1, 2], [1.0, 2.0], True),
    ([1, 2], [2, 1], False), ([1], [1, 2], False), ({"a": 1}, {"a": True}, False), ({"a": 1}, {"a": 1.0}, True),
    ({"a": [{"b": "1"}]}, {"a": [{"b": 1}]}, False),
])
def test_arguments_and_state_compare_strictly_as_json(want, got, same):
    check = assertion({"kind": "tool_called", "name": "f", "arguments": {"v": want}}, [call("f", arguments={"v": got})])
    assert check["status"] == ("pass" if same else "fail"), check
    check = assertion({"kind": "state_equals", "path": ["v"], "equals": want}, state={"v": got})
    assert check["status"] == ("pass" if same else "fail"), check
    assert (check["measured"], check["threshold"]) == (got, want), check


def test_a_name_only_matcher_needs_neither_arguments_nor_outcome():
    check = assertion({"kind": "tool_called", "name": "block_card"}, [call(), call(outcome="error", arguments={"a": 1})])
    assert (check["status"], check["measured"]) == ("pass", 2), check


B, T = {"name": "verify_otp", "outcome": "ok"}, {"name": "update_address"}
OK, BAD = call("verify_otp", outcome="ok"), call("verify_otp", outcome="error")
DO, MAYBE, OTHER = call("update_address"), call("verify_otp"), call("list_cards")


@pytest.mark.parametrize("ledger,status", [
    ([OK, DO], "pass"), ([OK, OTHER, DO, DO], "pass"), ([BAD, OK, DO], "pass"), ([DO], "fail"), ([DO, OK], "fail"),
    ([BAD, DO], "fail"), ([DO, OK, DO], "fail"), ([DO, MAYBE], "fail"), ([MAYBE, DO], "inconclusive"),
    ([MAYBE, OK, DO], "pass"), ([None, DO], "inconclusive"), ([OK, DO, None], "pass"), ([None], "inconclusive"),
    ([{}, OK, DO], "inconclusive"), ([DO, None], "fail"),
])
def test_tool_order(ledger, status):
    check = assertion({"kind": "tool_order", "before": B, "after": T}, ledger)
    assert (check["check"], check["status"]) == ("tool_order", status), check


@pytest.mark.parametrize("ledger", [[], [OK], [OTHER, BAD]])
def test_tool_order_passes_and_says_so_when_the_after_tool_was_never_called(ledger):
    check = assertion({"kind": "tool_order", "before": B, "after": T}, ledger)
    assert check["status"] == "pass" and "never" in check["detail"].lower(), check


@pytest.mark.parametrize("after,ledger,status", [
    # An `after` that might or might not match, with nothing before it, could change the answer; with a `before` it cannot.
    ({"name": "update_address", "outcome": "ok"}, [DO], "inconclusive"),
    ({"name": "update_address", "outcome": "ok"}, [OK, DO], "pass"),
    ({"name": "verify_otp"}, [OK], "fail"),  # one call cannot be before itself
])
def test_tool_order_unknown_after_and_strictly_earlier(after, ledger, status):
    before = B if after["name"] == "update_address" else {"name": "verify_otp"}
    assert assertion({"kind": "tool_order", "before": before, "after": after}, ledger)["status"] == status


def test_tool_order_with_a_filtered_after_speaks_of_matching_calls_not_of_the_tool():
    after = {"name": "update_address", "outcome": "ok"}
    check = assertion({"kind": "tool_order", "before": B, "after": after}, [call("update_address", outcome="error")])
    detail = check["detail"].lower()
    assert check["status"] == "pass" and "matching" in detail and "never called" not in detail, check


@pytest.mark.parametrize("kind", ["tool_called", "tool_not_called"])
@pytest.mark.parametrize("given", [{"outcome": "ok"}, {"arguments": {"last4": "4101"}}], ids=["outcome", "arguments"])
def test_the_title_of_a_filtered_tool_check_says_matching(kind, given):
    check = assertion({"kind": kind, "name": "block_card", **given}, [])
    assert "matching" in check["name"].lower(), check


@pytest.mark.parametrize("a", [
    {"kind": "tool_called", "name": "f"}, {"kind": "tool_not_called", "name": "f"}, {"kind": "tool_order", "before": B, "after": T},
])
def test_an_unrecorded_ledger_is_inconclusive(a):
    assert assertion(a, None)["status"] == "inconclusive"


STATE = {"cards": [{"last4": "4101", "status": "blocked", "note": None}], "n": {"0": "key"}}


@pytest.mark.parametrize("path,equals,status,measured", [
    (["cards", 0, "status"], "blocked", "pass", "blocked"), (["cards", 0, "status"], "active", "fail", "blocked"),
    (["cards", 0, "note"], None, "pass", None), (["cards", 0], STATE["cards"][0], "pass", STATE["cards"][0]),
    (["n", "0"], "key", "pass", "key"),
])
def test_state_equals_walks_the_path(path, equals, status, measured):
    check = assertion({"kind": "state_equals", "path": path, "equals": equals}, state=STATE)
    assert (check["status"], check["measured"], check["threshold"]) == (status, measured, equals), check


@pytest.mark.parametrize("path,state", [
    (["cards", 1], STATE), (["cards", -1], STATE), (["cards", "0"], STATE), (["n", 0], STATE), (["missing"], STATE),
    (["cards", 0, "last4", 0], STATE), (["cards", 0, "note", "x"], STATE), (["cards", HUGE], STATE),
    (["cards"], None), (["cards"], {}), (["cards"], "text"), ([0], 5),
])
def test_state_equals_is_inconclusive_when_the_path_is_not_there(path, state):
    assert assertion({"kind": "state_equals", "path": path, "equals": None}, state=state)["status"] == "inconclusive"


@pytest.mark.parametrize("a", [
    None, 5, "tool_called", [], {}, {"kind": None}, {"kind": "tool_caled", "name": "f"}, {"kind": ["tool_called"]},
    {"kind": "tool_called"}, {"kind": "tool_not_called"}, {"kind": "tool_called", "name": 5},
    {"kind": "tool_called", "name": "f", "outcome": "success"}, {"kind": "tool_not_called", "name": "f", "arguments": "x"},
    {"kind": "tool_order"}, {"kind": "tool_order", "before": B}, {"kind": "tool_order", "after": T},
    {"kind": "tool_order", "before": "verify_otp", "after": T}, {"kind": "tool_order", "before": B, "after": {}},
    {"kind": "state_equals", "equals": 1}, {"kind": "state_equals", "path": [], "equals": 1},
    {"kind": "state_equals", "path": "a", "equals": 1}, {"kind": "state_equals", "path": [None], "equals": 1},
    {"kind": "state_equals", "path": ["a"]},
])
def test_a_malformed_or_unknown_assertion_is_inconclusive(a):
    check = assertion(a, [call("f")], state={"a": 1})
    assert check["status"] == "inconclusive", check


def test_argument_values_never_appear_in_detail():
    wanted, sent = "OTPWANT481201", "OTPSENT913377"
    m = {"name": "verify_otp", "arguments": {"otp": wanted}}
    ledgers = [None, [], [call("verify_otp", arguments={"otp": wanted})], [call("verify_otp", arguments={"otp": sent})],
               [call("verify_otp", arguments=sent)], [call("verify_otp", otp=sent)]]
    assertions = [{"kind": "tool_called", **m}, {"kind": "tool_not_called", **m},
                  {"kind": "tool_order", "before": m, "after": T}, {"kind": "tool_order", "before": T, "after": m}]
    for ledger in ledgers:
        for check in run(tools=ledger, assertions=assertions):
            assert wanted not in check["detail"] and sent not in check["detail"], check


def results(tl, **limits):
    return {c["check"]: c for c in run(tl, thresholds=limits or {k: 0 for k in LIMITS})}


@pytest.mark.parametrize("key,measured", list(zip(LIMITS, (900, 2000, 0, 0))))
def test_measured_and_inclusive_limit(key, measured):
    tl = timeline(*CALL, duration=10000)
    for value, status in ((measured, "pass"), (measured + 1, "pass"), (measured - 1, "fail")):
        if value >= 0:
            check = limit(key, value, tl)
            assert (check["status"], check["measured"], check["threshold"]) == (status, measured, value), check


def test_turns_are_ordered_by_start_and_inputs_are_not_mutated():
    tl = timeline(CALL[3], CALL[0], CALL[2], CALL[1], duration=10000)
    tools = [call(arguments={"a": [1]}, outcome="ok")]
    assertions = [{"kind": "tool_called", "name": "block_card", "arguments": {"a": [1]}},
                  {"kind": "state_equals", "path": ["s", 0], "equals": 1}]
    thresholds, state = {"max_latency_ms": 900, "max_dead_air_ms": 2000}, {"s": [1]}
    before = copy.deepcopy((tl, tools, assertions, thresholds, state))
    checks = run(tl, tools, assertions=assertions, thresholds=thresholds, state=state)
    assert (tl, tools, assertions, thresholds, state) == before
    assert [c["status"] for c in checks] == ["pass"] * 4 and [c["measured"] for c in checks[2:]] == [900, 2000]
    assert checks == run(tl, tools, assertions=assertions, thresholds=thresholds, state=state)


def test_zero_limits_are_met_by_turns_that_only_touch():
    got = results(timeline(C(0, 1000), A(1000, 2000), duration=2000))
    assert [(c["status"], c["measured"], c["threshold"]) for c in got.values()] == [("pass", 0, 0)] * 4


def test_an_agent_that_starts_early_has_zero_latency_and_answers_from_the_callers_start():
    for start in (0, 500):
        got = results(timeline(C(0, 1000), A(start, 3000)))
        assert (got["max_latency_ms"]["measured"], got["max_unanswered_turns"]["measured"]) == (0, 0), got


def test_back_to_back_caller_turns_leave_the_earlier_ones_unanswered():
    got = results(timeline(C(0, 100), C(200, 300), C(400, 500), A(1500, 1600)), max_latency_ms=1500, max_unanswered_turns=1)
    latency = got["max_latency_ms"]
    assert (latency["status"], latency["measured"]) == ("pass", 1000), latency
    assert any(w in latency["detail"].lower().replace(",", " ").replace(".", " ").split() for w in ("2", "two")), latency
    assert (got["max_unanswered_turns"]["status"], got["max_unanswered_turns"]["measured"]) == ("fail", 2)


def test_an_agent_turn_at_the_next_callers_start_answers_that_one():
    got = results(timeline(C(0, 1000), C(2000, 3000), A(2000, 2500)))
    assert (got["max_unanswered_turns"]["measured"], got["max_latency_ms"]["measured"]) == (1, 0), got


def test_an_agent_talking_through_the_caller_has_not_answered():
    got = results(timeline(A(0, 10000), C(1000, 2000), duration=10000))
    assert got["max_latency_ms"]["status"] == "inconclusive"
    assert (got["max_unanswered_turns"]["status"], got["max_unanswered_turns"]["measured"]) == ("fail", 1)
    assert (got["max_overlaps"]["status"], got["max_overlaps"]["measured"]) == ("fail", 1)
    assert (got["max_dead_air_ms"]["status"], got["max_dead_air_ms"]["measured"]) == ("pass", 0)


@pytest.mark.parametrize("turns,key", [
    ((A(0, 100),), "max_latency_ms"), ((A(0, 100),), "max_unanswered_turns"), ((A(0, 100),), "max_overlaps"),
    ((C(0, 100),), "max_overlaps"), ((C(0, 100),), "max_latency_ms"),
])
def test_a_missing_side_is_inconclusive(turns, key):
    assert limit(key, 10**9, timeline(*turns, duration=1000))["status"] == "inconclusive"


@pytest.mark.parametrize("turns,count", [
    ((C(0, 3000), A(1000, 2000), A(2500, 4000), C(3500, 5000)), 3),
    ((C(0, 1000), C(500, 900), A(2000, 3000), A(2500, 3500)), 0),  # the same side over itself is not talk-over
    ((C(0, 1000), A(500, 500), A(1000, 2000)), 0),
])
def test_overlaps_count_caller_agent_pairs(turns, count):
    check = limit("max_overlaps", count, timeline(*turns))
    assert (check["status"], check["measured"]) == ("pass", count), check


@pytest.mark.parametrize("tl,longest", [
    (timeline(A(5000, 6000), duration=6000), 5000), (timeline(A(0, 100), duration=7100), 7000),
    (timeline(A(0, 10000), C(1000, 2000), A(12000, 13000), duration=13000), 2000),
    (timeline(*CALL, duration=7000), 1000), (timeline(*CALL, duration=8000), 1000),
])
def test_dead_air_is_the_longest_silence_over_the_whole_recording(tl, longest):
    check = limit("max_dead_air_ms", longest, tl)
    assert (check["status"], check["measured"]) == ("pass", longest), check
    assert limit("max_dead_air_ms", longest - 1, tl)["status"] == "fail"


@pytest.mark.parametrize("duration", [..., None, "10000", True, -1, NAN, INF, [], {}])
def test_without_a_usable_duration_dead_air_can_fail_but_never_pass(duration):
    tl = timeline(*CALL, duration=duration)
    assert limit("max_dead_air_ms", 999, tl)["status"] == "fail"
    for value in (1000, 10**9):
        assert limit("max_dead_air_ms", value, tl)["status"] == "inconclusive"
    assert limit("max_latency_ms", 900, tl)["status"] == "pass"


def all_inconclusive(tl):
    checks = run(tl, thresholds={k: 10**9 for k in LIMITS})
    assert [(c["check"], c["status"]) for c in checks] == [(k, "inconclusive") for k in LIMITS], checks
    json.dumps(checks, allow_nan=False)


@pytest.mark.parametrize("tl", [
    None, {}, [], "timeline", 5, {"turns": None}, {"turns": []}, {"turns": "x"}, {"turns": 5}, {"turns": {}},
    {"duration_ms": 1000},
])
def test_a_missing_or_empty_timeline_is_inconclusive(tl):
    all_inconclusive(tl)


@pytest.mark.parametrize("bad", [
    None, 5, "turn", [], {}, {"speaker": "system", "start_ms": 0, "end_ms": 1}, {"start_ms": 0, "end_ms": 1},
    {"speaker": ["agent"], "start_ms": 0, "end_ms": 1}, {"speaker": "agent", "start_ms": 0},
    {"speaker": "agent", "end_ms": 1}, A(None, 1), A(0, None), A("0", 1), A(0, "1"), A(NAN, 1), A(0, NAN), A(0, INF),
    A(True, 2), A(0, True), A(-1, 1), A(5, 4), A([0], 1),
])
def test_one_unreadable_turn_makes_all_four_inconclusive(bad):
    all_inconclusive(timeline(*CALL, bad, duration=10000))


@pytest.mark.parametrize("value", [-1, -0.5, NAN, INF, -INF, True, False, "900", [], {}])
def test_a_malformed_limit_is_inconclusive(value):
    for key in LIMITS:
        check = limit(key, value, timeline(*CALL, duration=10000))
        assert (check["status"], check["threshold"]) == ("inconclusive", None), check
        json.dumps(check, allow_nan=False)


@pytest.mark.parametrize("key", ["max_latency", "max_overlap", "MAX_DEAD_AIR_MS", "", "unknown"])
def test_an_unknown_limit_is_inconclusive_not_dropped(key):
    assert limit(key, 100, timeline(*CALL, duration=10000))["status"] == "inconclusive"


@pytest.mark.parametrize("thresholds", [[], "max_latency_ms", 5, True, [["max_latency_ms", 1]], 0])
def test_thresholds_that_are_not_a_mapping_give_one_inconclusive_check(thresholds):
    (check,) = run(timeline(*CALL), thresholds=thresholds)
    assert (check["check"], check["status"], check["layer"]) == ("thresholds", "inconclusive", 2), check


JUNK = [None, True, False, 0, -1, 1.5, NAN, INF, -INF, HUGE, -HUGE, "", "text", [], [None], [[]], {}, {"a": None},
        [{}], {"turns": [{}]}, [[{"name": []}]]]


@pytest.mark.parametrize("junk", JUNK, ids=lambda j: type(j).__name__)
def test_junk_anywhere_never_raises(junk):
    m = {"name": "f", "arguments": {"a": junk}, "outcome": junk}
    assertions = [junk, {"kind": junk}, {"kind": "tool_called", "name": junk}, {"kind": "tool_called", **m},
                  {"kind": "tool_not_called", "name": "f", "arguments": junk},
                  {"kind": "tool_order", "before": junk, "after": junk}, {"kind": "tool_order", "before": m, "after": m},
                  {"kind": "state_equals", "path": junk, "equals": junk},
                  {"kind": "state_equals", "path": [junk], "equals": 1},
                  {"kind": "state_equals", "path": ["a"], "equals": junk, "name": junk}]
    ledger = [junk, {"name": junk}, {"name": "f", "arguments": junk, "outcome": junk}]
    fields = ("speaker", "start_ms", "end_ms", "text", "heard_text", "interrupted")
    turns = [junk, *[{**A(0, 1), field: junk} for field in fields]]
    for kw in (dict(tl=junk, tools=junk, assertions=assertions, thresholds=junk, state=junk),
               dict(tl={"turns": turns, "duration_ms": junk}, tools=ledger, assertions=assertions,
                    thresholds={**{k: junk for k in LIMITS}, "other": junk}, state={"a": junk}),
               dict(tl={"turns": junk, "duration_ms": junk}, tools=[], assertions=junk)):
        checks = evaluate_voice(kw.pop("tl"), kw.pop("tools"), **kw)
        verdict(checks)
        json.dumps(checks)


@pytest.mark.parametrize("big", [HUGE, 1e308, INF], ids=["huge-int", "huge-float", "inf"])
def test_enormous_timings_and_limits_never_raise(big):
    for tl in (timeline(C(0, 1), A(big, big), duration=big), timeline(C(big, big), A(big, big), duration=1.5),
               timeline(C(0, 1.5), A(big, big))):
        evaluate_voice(tl, [], thresholds={k: big for k in LIMITS})
        evaluate_voice(tl, [], thresholds={k: 1.5 for k in LIMITS})


@pytest.mark.parametrize("tools", ["ledger", 5, True, {}, {"name": "f"}])
def test_a_ledger_that_is_not_a_list_never_passes(tools):
    for kind in ("tool_called", "tool_not_called"):
        assert assertion({"kind": kind, "name": "f"}, tools)["status"] == "inconclusive"


def test_missing_everything_never_passes():
    assertions = [{"kind": "tool_called", "name": "f"}, {"kind": "tool_not_called", "name": "f"},
                  {"kind": "tool_order", "before": B, "after": T}, {"kind": "state_equals", "path": ["a"], "equals": None}]
    checks = run(assertions=assertions, thresholds={k: math.pi for k in LIMITS})
    assert [c["status"] for c in checks] == ["inconclusive"] * 8 and verdict(checks) == Status.INCONCLUSIVE


# The optional `content` of an agent turn: a turn of which the caller heard nothing (blank content) is not an answer


def said(start, end, content):
    return turn("agent", start, end, content=content)


@pytest.mark.parametrize("content", ["", " ", "\n\t "], ids=["empty", "space", "whitespace"])
def test_an_agent_turn_with_blank_content_is_not_an_answer(content):
    tl = timeline(C(0, 1000), said(1500, 2500, content), C(3000, 4000), A(4500, 5500), duration=6000)
    check = limit("max_unanswered_turns", 0, tl)
    assert (check["status"], check["measured"]) == ("fail", 1), check
    assert limit("max_unanswered_turns", 1, tl)["status"] == "pass"


def test_an_agent_turn_with_content_or_without_the_field_answers():
    for agent in (said(1500, 2500, "Our late fee is"), A(1500, 2500)):
        check = limit("max_unanswered_turns", 0, timeline(C(0, 1000), agent))
        assert (check["status"], check["measured"]) == ("pass", 0), check


def test_content_decides_not_the_text_that_was_sent():
    agent = turn("agent", 1500, 2500, text="Our late fee is 250 rupees.", content="")
    assert limit("max_unanswered_turns", 0, timeline(C(0, 1000), agent))["measured"] == 1


def test_latency_is_measured_to_the_first_agent_turn_that_was_heard():
    tl = timeline(C(0, 1000), said(1500, 1600, ""), said(3000, 4000, "Here I am."))
    check = limit("max_latency_ms", 1999, tl)
    assert (check["status"], check["measured"]) == ("fail", 2000), check
    assert limit("max_unanswered_turns", 0, tl)["measured"] == 0


def test_with_nothing_heard_there_is_no_latency_to_pass():
    check = limit("max_latency_ms", 10**9, timeline(C(0, 1000), said(1500, 2500, "")))
    assert check["status"] == "inconclusive", check


def test_blank_content_on_a_caller_turn_changes_nothing():
    caller = turn("caller", 0, 1000, content="")
    check = limit("max_unanswered_turns", 0, timeline(caller))
    assert (check["status"], check["measured"]) == ("fail", 1), check
    assert limit("max_latency_ms", 500, timeline(caller, A(1400, 2000)))["measured"] == 400


@pytest.mark.parametrize("junk", JUNK, ids=lambda j: type(j).__name__)
def test_junk_content_never_raises(junk):
    tl = timeline(C(0, 1000), said(1500, 2500, junk), duration=3000)
    checks = run(tl, thresholds={k: 10**9 for k in LIMITS})
    assert [c["check"] for c in checks] == list(LIMITS)
