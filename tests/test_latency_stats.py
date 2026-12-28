# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Talk-overs and unanswered caller turns in the response-time figures."""
from app.latency import latency_stats


def said(role, start, end):
    return {"role": role, "start_time": start, "end_time": end}


def test_talk_overs_are_counted_even_when_no_reply_waited_for_the_caller():
    stats = latency_stats([said("caller", 0.0, 3.0), said("agent", 2.6, 4.0), said("caller", 4.0, 6.0), said("agent", 4.8, 7.0)])
    assert stats == {"source": "caller_observed", "unanswered_turns": 0, "overlap_count": 2, "overlap_ms": [400, 1200],
                     "max_overlap_ms": 1200}


def test_a_caller_turn_followed_by_another_or_by_nothing_is_unanswered():
    stats = latency_stats([said("caller", 0.0, 1.0), said("caller", 2.0, 3.0), said("agent", 3.5, 4.0), said("caller", 5.0, 6.0)])
    assert (stats["turn_ms"], stats["unanswered_turns"]) == ([500], 2)
    assert "overlap_count" not in stats
    assert latency_stats([said("caller", 0.0, 1.0)]) == {"source": "caller_observed", "unanswered_turns": 1}


def test_a_turn_a_person_answers_is_not_unanswered():
    assert latency_stats([said("caller", 0.0, 1.0), said("human_agent", 2.0, 3.0)]) == {}
    handed = [said("caller", 0.0, 1.0), said("human_agent", 2.0, 3.0), said("caller", 4.0, 5.0), said("agent", 5.5, 6.0)]
    stats = latency_stats(handed)
    assert (stats["turn_ms"], stats["unanswered_turns"]) == ([500], 0)


def test_an_untimed_reply_is_not_an_unanswered_turn():
    assert latency_stats([said("caller", 0.0, 1.0), said("agent", None, None)]) == {}
    assert latency_stats([said("caller", 0.0, None)]) == {}


def test_float_noise_at_the_boundary_is_not_a_talk_over():
    stats = latency_stats([said("caller", 0.0, 0.1 + 0.2), said("agent", 0.3, 1.0)])
    assert stats["turn_ms"] == [0] and "overlap_count" not in stats
