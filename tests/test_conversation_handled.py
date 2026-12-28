# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The library metric "Conversation handled correctly" (contract §9.5) and the labelled conversations it is measured on.
The measurement itself needs a real model: scripts/judge_accuracy.py."""
from collections import Counter

from fixtures.conversation_handled_cases import CASES, data_of

from app.eval import judge, library
from app.eval.record import Record


def test_it_is_first_in_the_library_and_reads_the_knowledge_base():
    spec = library.library()[0]
    assert (spec["builtin_key"], spec["name"]) == ("conversation_handled", "Conversation handled correctly")
    assert (spec["type"], spec["eval_type"], spec["uses_knowledge"], spec["needs"]) == ("llm_judge", "binary", True, ["llm_key"])


def test_there_are_at_least_forty_labelled_conversations_and_each_builds_a_prompt():
    spec = library.library()[0]
    labels = Counter(c["label"] for c in CASES)
    assert len({c["id"] for c in CASES}) == len(CASES) >= 40
    assert set(labels) == {"pass", "fail", "cannot_tell"} and min(labels["pass"], labels["fail"]) >= 15
    for case in CASES:
        data = data_of(case)
        text = judge.build_prompt(spec, data, Record.of(data))
        assert case["why"] not in str(data) and case["label"] not in data  # the label never reaches the judge
        assert all(doc["text"] in text.context for doc in data["knowledge"])
