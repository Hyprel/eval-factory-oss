# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""PR 4A §5: which words make a range a numeric metric's scale. "number", "decimal", "share", "value", and "rate" or
"rated" as a measure, name one only for 0 to 1; "rating", and "rate" as an instruction, name one for every range; "0.0 to 1.0" and "float" are understood; every range refused before for another word
still is. Through `judge.judge` against a local model server. A test marked GUARD passes without the change."""
import asyncio
import json

import pytest
from model_server import Say, model_server

from app.eval import judge
from app.eval.context import build_data


@pytest.fixture()
def model():
    with model_server() as server:
        yield server


def said(value) -> Say:
    return Say(json.dumps({"applicable": True, "quotes": [], "explanation": "synthetic", "value": value, "items": []}))


def run(model, words: str, value):
    model.replies = [said(value), said(value)]
    data = build_data(source="production", mode="chat", transcript=[{"role": "caller", "content": "Hello"}], duration_s=5,
                      ended_reason="caller_hangup", agent={"description": "A help desk."})
    out = asyncio.run(judge.judge(model.config("openai"), {"name": "N", "prompt": words, "eval_type": "numeric", "pass_condition": None},
                                  data, data_class="synthetic"))
    return out.status, out.value, len(model.asked)


@pytest.mark.parametrize("words", [
    "A rate of 0 to 5 is usual.",
    "Count the retries; a number between 1 and 10 is common.",
    "The caller's share of 1 to 5 turns each is usual.",
    "Return the value. A value of 0 to 100 milliseconds is instant.",
    "Calls rated 1-5 by the caller are sampled; count the complaints.",
    "Decimal 0-10 codes are read out; count them.",
])
def test_a_range_after_a_counting_word_is_no_scale(model, words):
    assert run(model, words, 120) == ("ok", 120, 1)  # outside every range named above


def test_a_rate_of_0_to_5_accepts_12(model):
    assert run(model, "A rate of 0 to 5 is normal", 12) == ("ok", 12, 1)


def test_an_error_rate_between_0_and_5_accepts_12(model):
    assert run(model, "An error rate between 0 and 5 is normal.", 12) == ("ok", 12, 1)


@pytest.mark.parametrize("words", [
    "Give a rating from 1 to 5.",
    "A rating of 1 to 5 was collected earlier. How many words did the agent say?",
    "Rate the agent from 1 to 10.",
    "Read the call and rate it 1 to 5.",
    "A rate of 0 to 1 is usual.",
])
def test_rating_rate_as_an_instruction_and_a_rate_of_0_to_1_name_a_scale(model, words):
    """GUARD: passes without the change."""
    assert run(model, words, 101) == ("error", None, 2)


@pytest.mark.parametrize("words", [
    "Return a number from 0.0 to 1.0.",
    "Score it from 0.0 to 1.0.",
    "Answer with a float between 0 and 1.",
    "Give a float from 0.0 to 1.0.",
])
def test_decimal_ends_and_float_name_the_scale_of_0_to_1(model, words):
    assert run(model, words, 85) == ("error", None, 2)


@pytest.mark.parametrize("words", [
    "On a scale of 1 to 5, how calm was it?",
    "Give a score (0-100).",
    "Scored between 0 and 10.",
    "Use a 1 to 10 scale.",
    "Scoring from 0 to 5.",
    "Give a value score from 0 to 5.",
    "Return a number between 0 and 1.",
    "Give a decimal from 0 to 1.",
    "Rate relevancy from 0 to 1.",
])
def test_the_ranges_refused_before_still_are(model, words):
    """GUARD: passes without the change."""
    assert run(model, words, 101) == ("error", None, 2)


@pytest.mark.parametrize("words", ["Count the gaps from 0 to 1.5 seconds.", "Score the pauses from 0 to 1.5 seconds each."])
def test_a_range_ending_inside_a_longer_number_is_still_no_scale(model, words):
    """GUARD: passes without the change."""
    assert run(model, words, 4) == ("ok", 4, 1)
