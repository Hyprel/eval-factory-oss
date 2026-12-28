# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ElevenLabs Scribe words -> agent/caller turns."""
from app.integrations.elevenlabs import scribe_turns


def word(text, start, end, speaker, kind="word"):
    return {"text": text, "start": start, "end": end, "speaker_id": speaker, "type": kind}


def test_words_group_into_turns_by_speaker_role():
    result = {"words": [
        word("Hello,", 0.0, 0.4, "agent"), word(" ", 0.4, 0.5, "agent", "spacing"), word("Acme.", 0.5, 1.0, "agent"),
        word(" ", 1.0, 1.3, "customer", "spacing"),
        word("(laughs)", 1.3, 1.5, "customer", "audio_event"),
        word("Hi", 1.5, 1.8, "customer"), word(" ", 1.8, 1.9, "customer", "spacing"), word("there.", 1.9, 2.4, "customer"),
    ]}
    assert scribe_turns(result) == [
        {"role": "agent", "content": "Hello, Acme.", "start_time": 0.0, "end_time": 1.0},
        {"role": "caller", "content": "Hi there.", "start_time": 1.5, "end_time": 2.4},
    ]


def test_without_roles_the_first_speaker_is_the_agent():
    result = {"words": [word("Hi", 0.0, 0.3, "speaker_1"), word("Hello", 1.5, 1.9, "speaker_0"), word("Bye", 3.0, 3.2, "speaker_1")]}
    assert [t["role"] for t in scribe_turns(result)] == ["agent", "caller", "agent"]


def test_no_words_means_no_turns():
    assert scribe_turns({"words": []}) == []
