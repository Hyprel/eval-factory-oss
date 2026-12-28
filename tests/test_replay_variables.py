# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Replay runs the agent the way production did: its prompt and opening line carry the call's {{variables}}."""
import asyncio
from types import SimpleNamespace

from app import fixer
from app.eval.context import render_template
from app.providers.llm import LLMConfig

MOCK = LLMConfig("mock", "mock")
# shaped like Meera's collections prompt in production
MEERA = (
    "You are Meera, a collections agent for Shubh Finance. You are calling {{customer_name}}.\n"
    "Their outstanding amount is Rs {{outstanding}} and the EMI is due on {{ emi_due_date }}.\n"
    "Never state an amount that conflicts with the account."
)
TRANSCRIPT = [
    {"role": "caller", "content": "Hello, who is this?", "start_time": 0},
    {"role": "agent", "content": "This is Meera from Shubh Finance.", "start_time": 2},
]
VARIABLES = {"customer_name": "Ravi Kumar", "outstanding": 12500, "emi_due_date": "5 January", "system__call_sid": "CA1"}


def _replay(monkeypatch, prompt, call, first_message=""):
    agent_saw = []

    async def chat_turn(llm, messages, tools=None, max_tokens=400, **kw):  # the agent under test
        agent_saw.append([dict(m) for m in messages])
        return {"text": "Namaste.", "tool_calls": [], "raw": None}

    async def chat(llm, messages, max_tokens=120, **kw):  # the caller hangs up after one exchange
        return fixer.REPLAY_END

    monkeypatch.setattr(fixer, "chat_turn", chat_turn)
    monkeypatch.setattr(fixer, "chat", chat)
    out = asyncio.run(fixer._replay(MOCK, prompt, call, first_message) if first_message else fixer._replay(MOCK, prompt, call))
    return out, agent_saw


def test_render_template_can_keep_unknown_placeholders():
    assert render_template("Hi {{name}}, {{other}}", {"name": "Ravi"}) == "Hi Ravi, "  # the judge's behaviour is unchanged
    assert render_template("Hi {{name}}, {{ other }}", {"name": "Ravi"}, keep_missing=True) == "Hi Ravi, {{ other }}"
    assert render_template("{{a.b}} {{n}}", {"a": {"b": 1}, "n": None}, keep_missing=True) == "1 {{n}}"


def test_the_replayed_agent_sees_its_prompt_with_the_calls_variables_filled_in(monkeypatch):
    call = SimpleNamespace(id=None, agent_id=None, transcript=TRANSCRIPT, call_metadata={}, dynamic_variables=VARIABLES)
    _, agent_saw = _replay(monkeypatch, MEERA, call)
    system = agent_saw[0][0]
    assert system["role"] == "system"
    assert "{{" not in system["content"]
    assert "calling Ravi Kumar." in system["content"]
    assert "Rs 12500" in system["content"] and "due on 5 January." in system["content"]


def test_the_opening_line_is_filled_in_too(monkeypatch):
    call = SimpleNamespace(id=None, agent_id=None, transcript=TRANSCRIPT, call_metadata={}, dynamic_variables=VARIABLES)
    out, agent_saw = _replay(monkeypatch, MEERA, call, "Hello {{customer_name}}, this is Meera.")
    assert out[0]["content"] == "Hello Ravi Kumar, this is Meera."
    assert agent_saw[0][1] == {"role": "assistant", "content": "Hello Ravi Kumar, this is Meera."}


def test_a_variable_the_call_did_not_carry_is_left_as_written(monkeypatch):
    call = SimpleNamespace(id=None, agent_id=None, transcript=TRANSCRIPT, call_metadata={}, dynamic_variables={"customer_name": "Ravi Kumar"})
    _, agent_saw = _replay(monkeypatch, MEERA, call)
    content = agent_saw[0][0]["content"]
    assert "calling Ravi Kumar." in content and "Rs {{outstanding}}" in content and "{{ emi_due_date }}" in content


def test_a_call_without_variables_replays_the_prompt_unchanged(monkeypatch):
    for call in (
        SimpleNamespace(id=None, agent_id=None, transcript=TRANSCRIPT, call_metadata={}, dynamic_variables=None),
        SimpleNamespace(id=None, agent_id=None, transcript=TRANSCRIPT, call_metadata={}),  # an object with no such field
    ):
        _, agent_saw = _replay(monkeypatch, MEERA, call)
        assert agent_saw[0][0]["content"] == MEERA


def test_the_simulated_caller_is_played_by_the_projects_own_model(monkeypatch):
    """No model is picked for the caller behind the project's back (it was a hard-coded Claude one for Anthropic)."""
    llm = LLMConfig("anthropic", "the-projects-model", api_key="k", base_url="http://llm.test")
    asked = []

    async def chat_turn(used, messages, tools=None, max_tokens=400, **kw):
        asked.append(used)
        return {"text": "Namaste.", "tool_calls": [], "raw": None}

    async def chat(used, messages, max_tokens=120, **kw):
        asked.append(used)
        return fixer.REPLAY_END

    monkeypatch.setattr(fixer, "chat_turn", chat_turn)
    monkeypatch.setattr(fixer, "chat", chat)
    call = SimpleNamespace(id=None, agent_id=None, transcript=TRANSCRIPT, call_metadata={}, dynamic_variables=VARIABLES)
    asyncio.run(fixer._replay(llm, MEERA, call))
    assert asked == [llm, llm]  # the agent's turn, then the caller's
