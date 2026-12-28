# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""PR B: a pulled chat is judged as a chat. The call's `channel` column decides the mode the judge is told; the
metadata's channel also counts, for older chats that only carry it there."""
import pytest
from app.enums import Channel
from app.eval import engine
from app.eval.judge import build_judge_messages
from app.models import CallLog


def call(channel, metadata=None):
    return CallLog(project_id=1, external_id="x", channel=channel, call_metadata=metadata or {})


@pytest.mark.parametrize("channel,metadata,mode", [
    (Channel.CHAT, {}, "text"),
    (Channel.CHAT, {"channel": "voice"}, "text"),
    (Channel.VOICE, {"channel": "chat"}, "text"),
    (Channel.VOICE, {"channel": "whatsapp"}, "text"),
    (Channel.VOICE, {"channel": "voice"}, "voice"),
    (Channel.VOICE, {}, "voice"),
    (None, {"channel": "chat"}, "text"),
    (None, {}, "voice"),
])
def test_the_channel_column_decides_the_mode(channel, metadata, mode):
    assert engine.data_for_call(call(channel, metadata), None)["mode"] == mode


def test_the_judge_prompt_for_a_pulled_chat_says_text():
    data = engine.data_for_call(call(Channel.CHAT), None)
    prompt = build_judge_messages({"name": "m", "prompt": "Was it polite?", "type": "binary"}, data)[-1]["content"]
    assert "production call (text)" in prompt and "(voice)" not in prompt
