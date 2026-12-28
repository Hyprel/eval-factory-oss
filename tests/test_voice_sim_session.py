# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A whole simulated call, offline: one clock, interruption, keypad, noise, the two kinds of target and the LLM caller."""
import base64
import json
import traceback

import httpx
import numpy as np
import pytest

from app import netguard
from app.providers import llm
from app.test_suites import target as chat
from app.voice_sim import audio
from app.voice_sim.session import (
    Answer,
    AudioVoiceTarget,
    CallerMove,
    ChatVoiceTarget,
    Conditions,
    Heard,
    LLMCaller,
    ScriptedCaller,
    VoiceTurn,
    run_session,
)
from app.voice_sim.speech import DeepgramSTT, LocalSTT, LocalTTS, SpeechError

KEY = "test-key-123456"
TTS = LocalTTS(engine="stub")
REPLY = "Your order has shipped and arrives on Tuesday morning"
CALLS = [{"name": "lookup", "arguments": {"id": "4821"}, "output": None}]


@pytest.fixture
def bot(monkeypatch):
    seen: list[dict] = []

    async def request(method, url, **kwargs):
        seen.append(kwargs["json"])
        return httpx.Response(200, json={"content": REPLY, "tool_calls": CALLS})

    monkeypatch.setattr(netguard, "request", request)
    return seen


def chat_target() -> ChatVoiceTarget:
    return ChatVoiceTarget({"url": "https://bot.example.com/chat"}, KEY, stt=LocalSTT(), tts=TTS)


def ticking(step: float):
    now = iter(range(1000))
    return lambda: next(now) * step


async def test_a_call_is_on_one_clock(bot):
    result = await run_session(ScriptedCaller([CallerMove("Where is my order?"), CallerMove(dtmf="42#"), CallerMove("thanks", "1")]),
                               chat_target(), TTS, conditions=Conditions(noise="cafe", phone_line=True), clock=ticking(0.7))
    assert (result.ended, result.error, result.mode) == ("caller_done", None, "local_simulated_voice")
    caller, agent = result.turns[0], result.turns[1]
    assert caller.start_ms == 400 and caller.heard_content == "Where is my order?"
    assert agent.start_ms - caller.end_ms in (699, 700, 701) and agent.heard_content == REPLY
    assert result.turns[2].start_ms - agent.end_ms in (399, 400, 401)
    assert [m["message"] for m in bot] == ["Where is my order?", "42#", "thanks 1"]
    assert len({m["session_id"] for m in bot}) == 1
    assert [e.digit for e in result.turns[2].dtmf_events] == ["4", "2", "#"]
    assert result.turns[2].dtmf_events[0].start_ms == result.turns[2].start_ms
    assert result.tool_calls[0] == {"turn": 1, **CALLS[0]}
    left, right = audio.split_stereo(result.wav)
    assert result.turns[-1].end_ms <= len(left) // 16
    assert not left[agent.start_ms * 16:agent.end_ms * 16].any() and right[agent.start_ms * 16:agent.end_ms * 16].any()
    assert result.timing == audio.measure([audio.Span(t.role, t.start_ms, t.end_ms) for t in result.turns], len(left) // 16)
    assert result.providers["stt"]["provider"] == "local-stub" and result.providers["caller_tts"]["voice"] == "stub"
    assert set(agent.timings_ms) == {"stt", "target", "tts"}


async def test_what_the_target_gets_is_the_left_channel(bot):
    heard: list[Heard] = []
    target = chat_target()
    reply = target.reply

    async def keep(h):
        heard.append(h)
        return await reply(h)

    target.reply = keep
    result = await run_session(ScriptedCaller([CallerMove("hello", "5")]), target, TTS, conditions=Conditions(noise="traffic"))
    said = audio.read_wav(heard[0].wav)
    left, _ = audio.split_stereo(result.wav)
    start = result.turns[0].start_ms * 16
    assert np.array_equal(left[start:start + len(said)], said) and heard[0].dtmf_digits == "5"


async def test_interruption_overlaps_by_exactly_the_fade(bot):
    seen = []

    class Caller(ScriptedCaller):
        async def next(self, turns):
            seen.append(list(turns))
            return await super().next(turns)

    result = await run_session(Caller([CallerMove("hi"), CallerMove("stop")]), chat_target(), TTS,
                               conditions=Conditions(interrupt_ms={2: 1003}, silence_ms={2: 500}), clock=ticking(0.1234))
    agent, caller = result.turns[1], result.turns[2]
    assert seen[1][1].interrupted and seen[1][1].heard_content == agent.heard_content != REPLY
    assert REPLY.startswith(agent.heard_content) and agent.content == REPLY
    assert caller.start_ms == agent.start_ms + 1003 and result.timing.talk_over_ms == (-15,)


@pytest.mark.parametrize("moves,max_turns,point", [(2, 1, 500), (2, 10, 10 ** 6)])
async def test_nobody_cut_in_so_nothing_is_cut(bot, moves, max_turns, point):
    result = await run_session(ScriptedCaller([CallerMove("hi")] * moves), chat_target(), TTS,
                               conditions=Conditions(interrupt_ms={2: point}), max_turns=max_turns)
    agent = result.turns[1]
    assert not agent.interrupted and agent.heard_content == REPLY
    assert not result.timing.talk_over_ms
    assert np.count_nonzero(audio.split_stereo(result.wav)[1]) > 0.9 * (agent.end_ms - agent.start_ms) * 16


async def test_a_caller_who_hangs_up_mid_reply_leaves_it_cut(bot):
    result = await run_session(ScriptedCaller([CallerMove("hi")]), chat_target(), TTS, conditions=Conditions(interrupt_ms={2: 500}))
    agent = result.turns[1]
    assert result.ended == "caller_done" and agent.interrupted and agent.end_ms - agent.start_ms == 515
    assert REPLY.startswith(agent.heard_content) and agent.heard_content != REPLY


class Says:
    """A target that always gives the same answer."""

    mode = "native_audio"

    def __init__(self, answer: Answer) -> None:
        self._answer = answer

    async def reply(self, heard):
        return self._answer

    def providers(self):
        return {}


class Failing:
    """Answers once, then fails."""

    mode = "native_audio"

    def __init__(self, target) -> None:
        self._target, self._asked = target, 0

    async def reply(self, heard):
        self._asked += 1
        if self._asked > 1:
            raise chat.TargetError("gone")
        return await self._target.reply(heard)

    def providers(self):
        return {}


async def test_silence_before_the_agent_speaks_is_part_of_the_wait():
    spoken = audio.read_wav((await TTS.synthesize("one two")).wav)
    words = (audio.Word("one", 1000, 1700), audio.Word("two", 1700, 2400))
    wav = audio.write_wav(np.concatenate([np.zeros(16000, np.int16), spoken, np.zeros(16000, np.int16)]))
    result = await run_session(ScriptedCaller([CallerMove("hi"), CallerMove("stop")]), Says(Answer(wav, "one two", [], None, {}, words)), TTS,
                               conditions=Conditions(interrupt_ms={2: 750}), clock=ticking(0.5))
    assert result.timing.response_ms[0] == 1500
    assert result.turns[1].heard_content == "one" and result.timing.talk_over_ms == (-15,)


async def test_an_answer_of_only_tool_calls_is_not_heard():
    silent = Answer(audio.write_wav(np.zeros(0, np.int16)), "", CALLS, None, {})
    result = await run_session(ScriptedCaller([CallerMove("hi")]), Says(silent), TTS)
    assert result.timing.response_ms == () and result.tool_calls[0]["name"] == "lookup"
    assert result.timing.unanswered_turns == 1


async def test_words_that_were_never_sounded_were_not_heard():
    mute = Answer(audio.write_wav(np.zeros(16000, np.int16)), "Your balance is 500 rupees", [], None, {})
    result = await run_session(ScriptedCaller([CallerMove("hi")]), Says(mute), TTS)
    assert result.turns[1].content == mute.content and result.turns[1].heard_content == ""
    assert result.timing.unanswered_turns == 1


async def test_writing_down_a_native_answer_is_not_its_response_time():
    spoken = Answer((await TTS.synthesize("one two")).wav, "one two", [], None, {}, extra_ms=1500)
    result = await run_session(ScriptedCaller([CallerMove("hi")]), Says(spoken), TTS, clock=ticking(1.6))
    assert result.timing.response_ms in ((99,), (100,), (101,))


@pytest.mark.parametrize("point", [0, -5])
async def test_an_interruption_at_the_first_word_keeps_both_answers(bot, point):
    result = await run_session(ScriptedCaller([CallerMove("hi"), CallerMove("stop")]), chat_target(), TTS,
                               conditions=Conditions(interrupt_ms={2: point}), clock=ticking(0.5))
    assert result.timing.response_ms == (500, 500) and result.turns[1].heard_content == ""


async def test_a_silent_interruption_before_a_failure_keeps_the_call(monkeypatch):
    answers = iter([httpx.Response(200, json={"content": REPLY}), httpx.Response(500)])

    async def request(*args, **kwargs):
        return next(answers)

    monkeypatch.setattr(netguard, "request", request)
    result = await run_session(ScriptedCaller([CallerMove("hi"), CallerMove(dtmf="")]), Failing(chat_target()), TTS,
                               conditions=Conditions(interrupt_ms={2: 500}))
    assert (result.ended, result.error) == ("error", "gone") and result.turns[1].interrupted


async def test_what_the_bot_did_is_kept_when_its_voice_fails(bot):
    class Broken:
        async def synthesize(self, text, language="en-IN"):
            raise SpeechError("the voice answered 500")

    target = ChatVoiceTarget({"url": "https://bot.example.com/chat"}, None, stt=LocalSTT(), tts=Broken())
    result = await run_session(ScriptedCaller([CallerMove("hi"), CallerMove("more")]), target, TTS)
    assert (result.ended, result.error) == ("error", "the voice answered 500") and len(bot) == 1
    assert result.tool_calls == ({"turn": 1, **CALLS[0]},)
    assert result.turns[1].content == REPLY and result.turns[1].heard_content == ""


async def test_a_negative_silence_is_none(bot):
    result = await run_session(ScriptedCaller([CallerMove("hi")]), chat_target(), TTS, conditions=Conditions(silence_ms={1: -1000}))
    assert result.turns[0].start_ms == 400


@pytest.mark.parametrize("dtmf,keys", [("n/a", None), ("none needed", None), ("1x#", "1#")])
async def test_only_keys_a_phone_has_are_pressed(monkeypatch, dtmf, keys):
    async def chat_json(*args, **kwargs):
        return {"say": "", "dtmf": dtmf}

    monkeypatch.setattr(llm, "chat_json", chat_json)
    said = VoiceTurn("caller", "hi", 0, 1, None)
    move = await LLMCaller(llm.LLMConfig("mock", "mock"), persona="calm", goal="refund").next([said])
    assert (move.dtmf if move else None) == keys


async def test_a_runaway_answer_is_not_spoken(monkeypatch):
    async def request(*args, **kwargs):
        return httpx.Response(200, json={"content": "word " * 1001})

    class Unused:
        async def synthesize(self, text, language="en-IN"):
            raise AssertionError("spoken")

    monkeypatch.setattr(netguard, "request", request)
    target = ChatVoiceTarget({"url": "https://bot.example.com/chat"}, None, stt=LocalSTT(), tts=Unused())
    result = await run_session(ScriptedCaller([CallerMove("hi")]), target, TTS)
    assert result.ended == "error" and "too long to speak" in result.error


async def test_nothing_understood_is_an_unanswered_turn(bot):
    result = await run_session(ScriptedCaller([CallerMove(), CallerMove("hello")]), chat_target(), TTS, clock=ticking(0))
    assert [t.role for t in result.turns] == ["caller", "caller", "agent"]
    assert result.turns[1].start_ms == 400 + 4000
    assert result.timing.unanswered_turns == 1 and len(bot) == 1
    last = await run_session(ScriptedCaller([CallerMove()]), chat_target(), TTS)
    assert len(audio.split_stereo(last.wav)[0]) == 4400 * 16 and last.timing.unanswered_turns == 1
    assert last.ended == "caller_done"


async def test_a_failure_ends_the_call_and_keeps_what_was_said(monkeypatch):
    answers = iter([httpx.Response(200, json={"content": "hi"}), httpx.Response(500)])

    async def request(*args, **kwargs):
        return next(answers)

    monkeypatch.setattr(netguard, "request", request)
    result = await run_session(ScriptedCaller([CallerMove("one"), CallerMove("two"), CallerMove("three")]), chat_target(), TTS)
    assert (result.ended, result.error) == ("error", "The bot answered 500")
    assert [t.content for t in result.turns] == ["one", "hi", "two"]
    assert audio.split_stereo(result.wav)[0][result.turns[2].start_ms * 16:].any()


async def test_max_turns(bot):
    result = await run_session(ScriptedCaller([CallerMove("a")] * 5), chat_target(), TTS, max_turns=2)
    assert result.ended == "max_turns" and len(result.turns) == 4


async def test_native_audio_target_redacts_and_transcribes(monkeypatch):
    sent = {}
    spoken = audio.read_wav((await TTS.synthesize("native hello")).wav)

    async def request(method, url, **kwargs):
        sent.update(kwargs)
        return httpx.Response(200, json={"audio": base64.b64encode(audio.write_wav(spoken)).decode(),
                                         "transcript": f"echo {KEY}", "tool_calls": [{"name": "t", "arguments": {"k": KEY}}]})

    monkeypatch.setattr(netguard, "request", request)
    target = AudioVoiceTarget("https://agent.example.com/voice", KEY, stt=LocalSTT(), variables={"a": "b"})
    result = await run_session(ScriptedCaller([CallerMove("hi", "9")]), target, TTS)
    assert result.mode == "native_audio" and result.turns[1].content == "native hello"
    assert sent["headers"] == {"Authorization": f"Bearer {KEY}"} and sent["https_unless_private"] is True
    assert sent["json"]["dtmf"] == "9" and sent["json"]["variables"] == {"a": "b"}
    assert audio.read_wav(base64.b64decode(sent["json"]["audio"])).any()
    assert KEY not in repr(result.turns) + repr(result.tool_calls) + repr(result.providers)
    assert result.turns[0].heard_content == "echo [key]"
    alone = await target.reply(Heard(audio.write_wav(spoken), "", "en-IN"))
    assert alone.extra_ms == alone.timings_ms["stt"] and alone.error is None
    mute = await AudioVoiceTarget("https://agent.example.com/voice", KEY, stt=DeepgramSTT("")).reply(Heard(audio.write_wav(spoken), "", "en-IN"))
    assert mute.error == "deepgram has no API key" and mute.tool_calls[0]["name"] == "t"


@pytest.mark.parametrize("answer", [httpx.Response(403, text=KEY), httpx.Response(200, text="no"),
                                    httpx.Response(200, json={"audio": "!!"}), httpx.Response(200, json={"error": f"bad {KEY}"})])
async def test_native_audio_failures(monkeypatch, answer):
    async def request(*args, **kwargs):
        return answer

    monkeypatch.setattr(netguard, "request", request)
    with pytest.raises(chat.TargetError) as caught:
        await AudioVoiceTarget("https://agent.example.com/voice", KEY).reply(Heard(audio.write_wav(np.zeros(160, np.int16)), "", "en-IN"))
    assert KEY not in str(caught.value)


async def test_a_library_error_never_shows_the_key(monkeypatch):
    async def request(*args, **kwargs):
        raise httpx.LocalProtocolError(f"Illegal header value Bearer {KEY}")

    monkeypatch.setattr(netguard, "request", request)
    with pytest.raises(chat.TargetError) as caught:
        await AudioVoiceTarget("https://agent.example.com/voice", KEY).reply(Heard(audio.write_wav(np.zeros(160, np.int16)), "", "en-IN"))
    assert KEY not in "".join(traceback.format_exception(caught.value))


async def test_llm_caller(monkeypatch):
    replies = iter([{"say": "I want my order", "dtmf": "1x#"}, {"say": "", "dtmf": ""}])
    asked = []

    async def chat_json(cfg, messages, **kwargs):
        asked.append((messages, kwargs))
        return next(replies)

    monkeypatch.setattr(llm, "chat_json", chat_json)

    async def answer(heard):
        return Answer(audio.write_wav(audio.read_wav((await TTS.synthesize("one two")).wav)), "one two", CALLS, None, {})

    target = chat_target()
    target.reply = answer
    caller = LLMCaller(llm.LLMConfig("openai", "m", KEY), persona="patient", goal="track", variables={"order": "4821"})
    result = await run_session(caller, target, TTS)
    assert result.ended == "caller_done" and result.turns[0].dtmf_digits == "1#"
    assert result.turns[0].heard_content is None
    assert asked[0][1]["data_class"] == "test_conversation"
    prompt = json.dumps(asked[1][0])
    assert "4821" in prompt and "agent: one two" in prompt and "lookup" not in prompt
    assert KEY not in repr(caller.__dict__["_cfg"])
