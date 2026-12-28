# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The step list every conversation is stored as: unknown speakers, human agents, unrecorded tool results, merging two
deliveries, and no AI turns to judge."""
import pytest
from app.evalcore import (
    Conversation,
    ToolCall,
    ToolResult,
    Turn,
    UnknownRole,
    merge,
    normalize_steps,
    normalize_turns,
)
from app.evalcore.normalize import steps_from_turns
from pydantic import ValidationError


def conv(*steps, **extra):
    return Conversation(source_type="api", external_id="x", steps=list(steps), **extra)


def turn(role, content, start_ms=None):
    return Turn(role=role, content=content, start_ms=start_ms, end_ms=start_ms)


def test_a_speaker_we_cannot_place_is_an_error_and_not_dropped():
    with pytest.raises(UnknownRole) as error:
        normalize_turns([{"role": "user", "content": "hi"}, {"role": "narrator", "content": "x"}])
    assert (error.value.role, error.value.idx) == ("narrator", 2)


def test_a_human_agent_and_consecutive_turns_of_one_speaker_are_kept():
    said = [("assistant", "one"), ("assistant", "two"), ("human_agent", "I am a person"), ("human_agent", "still me")]
    assert [(t.role, t.content) for t in conv(*(turn(*s) for s in said)).turns] == said


def test_a_step_with_a_field_it_does_not_have_is_refused():
    with pytest.raises(ValidationError):
        Turn(role="user", content="hi", speaker="x")


def test_a_call_without_a_result_gets_a_not_recorded_one_which_is_not_a_tool_turn():
    done = normalize_steps(conv(turn("assistant", "checking"), ToolCall(call_id="c1", name="look"), turn("user", "ok")))
    assert [(s.idx, s.kind) for s in done.steps] == [(1, "turn"), (2, "tool_call"), (3, "tool_result"), (4, "turn")]
    assert done.steps[2].status == "not_recorded"
    assert [t.role for t in done.turns] == ["assistant", "user"]
    assert normalize_steps(done) == done


def test_a_recorded_result_replaces_the_not_recorded_one_from_another_delivery():
    call = ToolCall(call_id="c1", name="look")
    stored = normalize_steps(conv(turn("user", "hi"), call))
    incoming = normalize_steps(conv(turn("user", "hi"), call, ToolResult(call_id="c1", name="look", status="ok", result="42")))
    merged, rejected = merge(stored, incoming, same_source=True)
    assert rejected == []
    assert [s.status for s in merged.steps if isinstance(s, ToolResult)] == ["ok"]


def test_a_thinner_second_delivery_never_erases_turns():
    full = conv(turn("user", "hi", 100), turn("assistant", "hello", 900))
    merged, _ = merge(full, conv(end_reason="hangup"), same_source=True)
    assert [s.content for s in merged.steps] == ["hi", "hello"] and merged.end_reason == "hangup"


def test_two_sources_without_times_are_not_interleaved_by_guess():
    stored = conv(turn("user", "hi"), turn("assistant", "hello"))
    incoming = conv(ToolCall(call_id="c1", name="look"), ToolResult(call_id="c1", name="look", status="ok", result="y"))
    merged, rejected = merge(stored, incoming, same_source=False)
    assert [r.reason_code for r in rejected] == ["unmergeable_steps"]
    assert [s.kind for s in merged.steps] == ["turn", "turn"]


def test_a_conversation_with_only_human_agent_replies_is_not_judged():
    from app.eval import engine

    assert engine.no_ai_turns([{"role": "caller", "content": "hi"}, {"role": "human_agent", "content": "hello"}])
    assert not engine.no_ai_turns([{"role": "caller", "content": "hi"}, {"role": "agent", "content": "hello"}])


def test_a_turn_view_carries_what_was_interrupted():
    cut = Turn(role="assistant", content="Your balance is ten rupees.", interrupted=True, heard_content="Your balance")
    whole, plain = conv(cut, turn("user", "stop")).turns
    assert (whole.interrupted, whole.heard_content) == (True, "Your balance")
    assert (plain.interrupted, plain.heard_content) == (None, None)


@pytest.mark.parametrize("content", ["Your balance is ten rupees.", ""])
def test_interrupted_speech_survives_the_round_trip_through_turn_views(content):
    views = conv(Turn(role="assistant", content=content, interrupted=True, heard_content="Your bal")).turns
    assert conv(*steps_from_turns(views)).turns == views
