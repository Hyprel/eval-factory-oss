"""Replay offers the agent the tools its conversation used and answers them from the recording."""
import asyncio
from types import SimpleNamespace

from app import fixer, replay_tools
from app.providers.llm import LLMConfig
from app.transcript import tool_call, tool_result

MOCK = LLMConfig("mock", "mock")
TRANSCRIPT = [
    {"role": "caller", "content": "What do I owe?", "start_time": 0},
    tool_call("get_balance", {"account_id": "AC-1", "full": True}, "c1", 1),
    tool_result({"balance": 4500}, "c1", 1.5, "get_balance"),
    {"role": "agent", "content": "You owe Rs 4,500.", "start_time": 2},
]


def test_tools_are_the_recorded_ones_with_typed_parameters():
    tools = replay_tools.schemas(replay_tools.recorded(TRANSCRIPT))
    assert tools == [{"name": "get_balance", "description": "The agent's get_balance tool.",
                      "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}, "full": {"type": "boolean"}}}}]


async def test_a_matching_call_gets_the_recorded_result_and_others_ask_the_stand_in(monkeypatch):
    known = replay_tools.recorded(TRANSCRIPT)
    asked = []

    async def stand_in(llm, messages, max_tokens, **kw):
        asked.append(messages[1]["content"])
        return {"result": replay_tools.NOT_AVAILABLE}

    monkeypatch.setattr(replay_tools, "chat_json", stand_in)
    assert await replay_tools.answer(MOCK, known, "get_balance", {"account_id": " ac-1 ", "full": True}) == {"balance": 4500}
    assert asked == []  # case and spacing aside, the same call: no model
    assert await replay_tools.answer(MOCK, known, "get_balance", {"account_id": "AC-2", "full": True}) == replay_tools.NOT_AVAILABLE
    assert '"AC-2"' in asked[0] and '"balance": 4500' in asked[0]


def test_replay_runs_the_agents_tool_calls_and_keeps_them_in_the_transcript(monkeypatch):
    turns = iter([
        {"text": "", "tool_calls": [{"id": "x1", "name": "get_balance", "arguments": {"account_id": "AC-1", "full": True}}], "raw": None},
        {"text": "You owe Rs 4,500.", "tool_calls": [], "raw": None},
    ])
    seen = []

    async def chat_turn(llm, messages, tools=None, max_tokens=400, **kw):
        seen.append((tools, [dict(m) for m in messages]))
        return next(turns)

    async def chat(llm, messages, max_tokens=120, **kw):
        assert all(m["role"] in ("system", "user", "assistant") and m["content"] for m in messages)  # the caller hears only words
        return fixer.REPLAY_END

    monkeypatch.setattr(fixer, "chat_turn", chat_turn)
    monkeypatch.setattr(fixer, "chat", chat)
    out = asyncio.run(fixer._replay(MOCK, "You are a collections agent.", SimpleNamespace(id=None, agent_id=None, transcript=TRANSCRIPT, call_metadata={})))
    assert [t["role"] for t in out] == ["caller", "tool_call", "tool_result", "agent"]
    assert out[2]["data"]["result"] == {"balance": 4500} and out[2]["data"]["is_error"] is False
    assert seen[0][0][0]["name"] == "get_balance"
    assert seen[1][1][-1] == {"role": "tool", "tool_call_id": "x1", "content": '{"balance": 4500}'}
