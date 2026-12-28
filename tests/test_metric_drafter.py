# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Draft metric: the drafter picks code for mechanical checks, always proposes a pass rule,
dry-runs drafted code in the sandbox, respects the code policy, and the Draft box's agent sets "Applies to".

The model is mocked; the sandbox is the real local one."""
import asyncio
import json
import secrets
import time
from types import SimpleNamespace

import pytest
import virtual_clock
from app import generation
from app.config import settings
from app.db import session_scope
from app.eval.context import build_data
from app.main import app
from app.models import Agent, CallLog
from app.providers.llm import LLMConfig
from app.transcript import tool_call, tool_result
from fastapi.testclient import TestClient
from conftest import sign_in

LLM = LLMConfig(provider="mock", model="claude-sonnet-4-5")

TOOL_MS_CODE = (
    "results = {t['data'].get('id'): t['start_time'] for t in data['transcript_json'] if t['role'] == 'tool_result'}\n"
    "times = [(results[c['id']] - c['time']) * 1000 for c in data['tool_calls'] if c['name'] == 'get_customer' and c['id'] in results]\n"
    "if not times:\n"
    "    _result = None\n"
    "    _explanation = 'No get_customer call.'\n"
    "else:\n"
    "    _result = round(max(times))\n"
    "    _explanation = f'Slowest get_customer call took {_result} ms.'\n"
)


def _transcript(gap_s: float) -> list:
    return [
        {"role": "caller", "content": "Hi, what's my balance?", "start_time": 0.0, "end_time": 2.0},
        tool_call("get_customer", {"phone": "x"}, "t1", 3.0),
        tool_result("{\"name\": \"Asha\"}", "t1", 3.0 + gap_s, "get_customer"),
        {"role": "agent", "content": "Thanks Asha.", "start_time": 4.0, "end_time": 5.0},
    ]


def _samples() -> list[dict]:
    return [
        build_data(source="production", mode="voice", transcript=_transcript(0.12), duration_s=5, ended_reason="caller_hangup"),
        build_data(source="production", mode="voice", transcript=_transcript(0.4), duration_s=5, ended_reason="caller_hangup"),
    ]


class FakeModel:
    """Stands in for chat_json: hands out queued replies and records what it was sent."""

    def __init__(self, *replies, delay: float = 0):
        self.replies = list(replies)
        self.sent: list[list[dict]] = []
        self.delay = delay

    async def __call__(self, cfg, messages, **kw):
        self.sent.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.replies.pop(0)


@pytest.fixture
def code_on(monkeypatch):
    monkeypatch.setattr(settings, "allow_custom_code", True)


def _draft(monkeypatch, model, description="check the get_customer tool call returned in <250ms", agent=None, samples=None, **kw):
    monkeypatch.setattr(generation, "chat_json", model)
    return asyncio.run(generation.draft_metric(LLM, description, agent, samples=_samples() if samples is None else samples, **kw))


def test_mechanical_check_comes_back_as_code_with_a_number_and_a_pass_rule(monkeypatch, code_on):
    model = FakeModel({
        "type": "custom_code", "reason": "Timing in milliseconds is in the data; code measures it exactly.",
        "name": "get_customer under 250 ms", "description": "How long the get_customer tool took.",
        "eval_type": "numeric", "code": TOOL_MS_CODE, "trigger": "code",
        "trigger_code": "_result = any(c['name'] == 'get_customer' for c in data['tool_calls'])\n",
        "pass_condition": {"op": "<=", "value": 250},
    })
    out = _draft(monkeypatch, model)
    assert out["type"] == "custom_code" and out["eval_type"] == "numeric"
    assert out["pass_condition"] == {"op": "<=", "value": 250}
    assert out["trigger"] == "code" and "get_customer" in out["trigger_code"]
    assert out["prompt"] == ""
    assert "milliseconds" in out["draft_reason"]
    assert out["dry_run"]["calls"] == 2 and out["dry_run"]["errors"] == 0
    assert [r["value"] for r in out["dry_run"]["results"]] == [120, 400]
    # the drafter was told what metric code can read and how it reports back
    system = model.sent[0][0]["content"]
    for needle in ("tool_calls", "transcript_json", "latency", "_result", "_explanation", "5 s", "network", "statistics"):
        assert needle in system, needle
    assert len(model.sent) == 1


def test_judgement_call_stays_an_llm_judge_with_an_explicit_pass_rule(monkeypatch, code_on):
    model = FakeModel({
        "type": "llm_judge", "reason": "Politeness needs reading the conversation.", "name": "Caller treated politely",
        "description": "d", "eval_type": "binary", "prompt": "Was the agent polite? Pass when ...", "trigger": "always",
    })
    out = _draft(monkeypatch, model, "was the agent polite to the caller?")
    assert out["type"] == "llm_judge" and out["eval_type"] == "binary"
    assert out["pass_condition"] == {"op": "==", "value": True}
    assert out["code"] == "" and out["trigger_code"] == ""
    assert out["dry_run"] is None


@pytest.mark.parametrize(
    "eval_type,given,expected",
    [
        ("score", None, {"op": ">=", "value": 3}),
        ("score", {"op": ">=", "value": "4"}, {"op": ">=", "value": 4}),
        ("binary", {"op": "==", "value": "false"}, {"op": "==", "value": False}),
        ("enum", {"op": "in", "value": ["resolved", "nonsense"]}, {"op": "in", "value": ["resolved"]}),
        ("enum", {"op": "==", "value": "escalated"}, {"op": "==", "value": "escalated"}),
        ("binary", {"op": "==", "value": None}, {"op": "==", "value": True}),
        ("score", {"op": ">=", "value": float("nan")}, {"op": ">=", "value": 3}),
        ("score", {"op": ">=", "value": "inf"}, {"op": ">=", "value": 3}),
    ],
)
def test_pass_rule_always_matches_the_value_type(monkeypatch, code_on, eval_type, given, expected):
    reply = {"type": "llm_judge", "name": "m", "eval_type": eval_type, "prompt": "p", "enum_values": ["resolved", "escalated"]}
    if given is not None:
        reply["pass_condition"] = given
    out = _draft(monkeypatch, FakeModel(reply), "how did the call end for the caller")
    assert out["pass_condition"] == expected


def test_number_without_a_usable_pass_rule_is_flagged(monkeypatch, code_on):
    out = _draft(monkeypatch, FakeModel({"type": "llm_judge", "name": "m", "eval_type": "numeric", "prompt": "count", "pass_condition": {"op": "~", "value": "x"}}), "count the times the caller repeated themselves")
    assert out["pass_condition"] == {}
    assert any("pass rule" in n.lower() for n in out["draft_notes"])


def test_code_that_fails_is_retried_once_with_the_error(monkeypatch, code_on):
    broken = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": "_result = data['tool_call'][0]\n", "pass_condition": {"op": "<=", "value": 250}}
    fixed = {**broken, "code": TOOL_MS_CODE}
    model = FakeModel(broken, fixed)
    out = _draft(monkeypatch, model)
    assert out["type"] == "custom_code" and out["code"] == TOOL_MS_CODE
    assert len(model.sent) == 2
    retry = "\n".join(m["content"] for m in model.sent[1])
    assert "KeyError" in retry and "tool_call" in retry


def test_code_that_still_fails_falls_back_to_an_llm_judge_with_a_note(monkeypatch, code_on):
    broken = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": "_result = 1/0\n", "pass_condition": {"op": "<=", "value": 250}}
    judge = {"type": "llm_judge", "name": "Fast lookup", "eval_type": "binary", "prompt": "Did the lookup answer quickly?"}
    model = FakeModel(broken, broken, judge)
    out = _draft(monkeypatch, model)
    assert len(model.sent) == 3
    assert out["type"] == "llm_judge" and out["code"] == "" and out["prompt"]
    assert out["pass_condition"] == {"op": "==", "value": True}
    assert any("ZeroDivisionError" in n for n in out["draft_notes"])
    # the fallback request did not offer code again
    assert "_result" not in model.sent[2][0]["content"]


def test_wrong_value_type_from_code_counts_as_a_failure(monkeypatch, code_on):
    bad = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": "_result = 'fast'\n", "pass_condition": {"op": "<=", "value": 250}}
    model = FakeModel(bad, {**bad, "code": TOOL_MS_CODE})
    out = _draft(monkeypatch, model)
    assert len(model.sent) == 2 and out["code"] == TOOL_MS_CODE


def test_broken_trigger_code_is_retried_too(monkeypatch, code_on):
    judge = {"type": "llm_judge", "name": "m", "eval_type": "binary", "prompt": "p", "trigger": "code", "trigger_code": "_result = data['nope']\n"}
    model = FakeModel(judge, {**judge, "trigger_code": "_result = len(data['tool_calls']) > 0\n"})
    out = _draft(monkeypatch, model)
    assert len(model.sent) == 2 and out["trigger"] == "code" and "tool_calls" in out["trigger_code"]


def test_no_calls_yet_still_runs_drafted_code_once(monkeypatch, code_on):
    reply = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": TOOL_MS_CODE, "pass_condition": {"op": "<=", "value": 250}}
    out = _draft(monkeypatch, FakeModel(reply), samples=[])
    assert out["type"] == "custom_code"
    assert out["dry_run"]["calls"] == 1 and out["dry_run"]["synthetic"] is True


def test_code_turned_off_drafts_judges_only(monkeypatch):
    monkeypatch.setattr(settings, "allow_custom_code", False)
    sneaky = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": TOOL_MS_CODE, "trigger": "code", "trigger_code": "_result = True\n"}
    judge = {"type": "llm_judge", "name": "m", "eval_type": "binary", "prompt": "p", "better_as_code": True}
    model = FakeModel(sneaky, judge)
    out = _draft(monkeypatch, model)
    assert "_result" not in model.sent[0][0]["content"]
    assert out["type"] == "llm_judge" and out["code"] == "" and out["trigger_code"] == "" and out["trigger"] == "always"
    assert any("turned off" in n for n in out["draft_notes"])


def test_chosen_agent_sets_applies_to(monkeypatch, code_on):
    reply = {"type": "llm_judge", "name": "m", "eval_type": "binary", "prompt": "p"}
    out = _draft(monkeypatch, FakeModel(reply), "was the agent polite to the caller?", agent={"id": 42, "name": "Asha", "description": "d"})
    assert out["agent_id"] == 42
    out = _draft(monkeypatch, FakeModel(reply), "was the agent polite to the caller?")
    assert "agent_id" in out and out["agent_id"] is None  # no agent: All agents, even after a draft for one agent


def test_numeric_rule_with_infinity_is_dropped_not_a_500(monkeypatch, code_on):
    out = _draft(monkeypatch, FakeModel({"type": "llm_judge", "name": "m", "eval_type": "numeric", "prompt": "p", "pass_condition": {"op": "<=", "value": float("inf")}}), "count the repeats")
    assert out["pass_condition"] == {}
    json.dumps(out, allow_nan=False)


def test_labels_given_as_one_string_are_split_on_commas(monkeypatch, code_on):
    out = _draft(monkeypatch, FakeModel({"type": "llm_judge", "name": "m", "eval_type": "enum", "prompt": "p", "enum_values": "resolved, escalated", "pass_condition": {"op": "==", "value": "resolved"}}), "how did the call end")
    assert out["enum_values"] == ["resolved", "escalated"]
    assert out["pass_condition"] == {"op": "==", "value": "resolved"}


def test_judge_fallback_without_a_prompt_is_a_clear_error(monkeypatch, code_on):
    broken = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": "_result = 1/0\n"}
    with pytest.raises(generation.DraftError, match="no usable metric"):
        _draft(monkeypatch, FakeModel(broken, broken, {"type": "llm_judge", "name": "m", "prompt": ""}))


def test_test_runs_stop_at_three_samples_and_the_first_failure(monkeypatch, code_on):
    reply = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": TOOL_MS_CODE, "pass_condition": {"op": "<=", "value": 250}}
    out = _draft(monkeypatch, FakeModel(reply), samples=_samples() * 3)
    assert out["dry_run"]["calls"] == 3
    runs = []
    from app.eval import sandbox

    real = sandbox.run_code

    async def counting(code, data):
        runs.append(1)
        return await real(code, data)

    monkeypatch.setattr(sandbox, "run_code", counting)
    broken = {**reply, "code": "_result = 1/0\n"}
    _draft(monkeypatch, FakeModel(broken, reply), samples=_samples() * 3)
    assert len(runs) == 1 + 3  # the broken code stops at its first sample; the fix runs on three


def test_sandbox_outage_keeps_the_code_without_a_retry(monkeypatch, code_on):
    monkeypatch.setattr(settings, "sandbox_url", "http://127.0.0.1:9")  # nothing listens there
    reply = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": TOOL_MS_CODE, "pass_condition": {"op": "<=", "value": 250}}
    model = FakeModel(reply)
    out = _draft(monkeypatch, model)
    assert len(model.sent) == 1
    assert out["type"] == "custom_code" and out["code"] == TOOL_MS_CODE and out["dry_run"] is None
    assert any("could not be test-run" in n for n in out["draft_notes"])


@pytest.mark.parametrize("answer", [
    {"error": "Not run: the batch ran out of time", "unavailable": True},
    {"error": "Not run: the batch ran out of time"},  # the service's answers carry no `unavailable`
    {"error": "The metric sandbox could not start the run"},
    {"error": "the server's own words for it", "unavailable": True},
], ids=["flagged", "service-batch", "service-start", "flag-alone"])
def test_a_run_the_sandbox_could_not_make_is_not_the_codes_fault(monkeypatch, code_on, answer):
    from app.eval import sandbox

    async def down(code, data):
        return {**answer, "logs": "", "logs_truncated": False, "traceback": ""}

    monkeypatch.setattr(sandbox, "run_code", down)
    reply = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": TOOL_MS_CODE, "pass_condition": {"op": "<=", "value": 250}}
    model = FakeModel(reply)
    out = _draft(monkeypatch, model)
    assert len(model.sent) == 1 and out["code"] == TOOL_MS_CODE  # the model was not asked to "fix" working code
    assert any("could not be test-run" in n for n in out["draft_notes"])


def test_sample_too_big_for_the_sandbox_is_not_the_models_fault(monkeypatch, code_on):
    from app.eval import sandbox

    monkeypatch.setattr(settings, "sandbox_url", "http://127.0.0.1:9")
    monkeypatch.setattr(sandbox, "MAX_PAYLOAD", 10)
    reply = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": TOOL_MS_CODE, "pass_condition": {"op": "<=", "value": 250}}
    model = FakeModel(reply)
    out = _draft(monkeypatch, model)
    assert len(model.sent) == 1 and out["type"] == "custom_code"
    assert any("could not be test-run" in n for n in out["draft_notes"])


def test_no_retry_when_the_deadline_is_near(monkeypatch, code_on):
    broken = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": "_result = 1/0\n", "pass_condition": {"op": "<=", "value": 250}}
    model = FakeModel(broken, broken, broken)
    out = _draft(monkeypatch, model, budget_s=5)
    assert len(model.sent) == 1
    assert out["type"] == "custom_code" and out["dry_run"] is None
    assert any("ZeroDivisionError" in n and "time" in n for n in out["draft_notes"])


def test_slow_model_hits_the_deadline_with_a_clear_error(monkeypatch, code_on):
    with pytest.raises(generation.DraftError, match="too long"):
        _draft(monkeypatch, FakeModel({"type": "llm_judge", "name": "m", "prompt": "p"}, delay=1), budget_s=0.2)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Drafter {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def test_route_dry_runs_on_the_agents_real_calls_and_sets_applies_to(client, monkeypatch, code_on):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        asha = Agent(project_id=pid, name="Asha", description="Banking agent")
        other = Agent(project_id=pid, name="Ravi", description="Other")
        db.add_all([asha, other])
        db.flush()
        db.add_all([
            CallLog(project_id=pid, agent_id=asha.id, external_id="d1", transcript=_transcript(0.2), duration_s=5),
            CallLog(project_id=pid, agent_id=asha.id, external_id="d2", transcript=_transcript(0.3), duration_s=5),
            CallLog(project_id=pid, agent_id=other.id, external_id="d3", transcript=_transcript(0.9), duration_s=5),
        ])
        asha_id = asha.id
    reply = {"type": "custom_code", "reason": "timing", "name": "get_customer under 250 ms", "eval_type": "numeric", "code": TOOL_MS_CODE, "pass_condition": {"op": "<=", "value": 250}}
    monkeypatch.setattr(generation, "chat_json", FakeModel(reply))
    r = client.post("/api/v1/metrics/draft", json={"description": "check get_customer returned in <250ms", "agent_id": asha_id})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["agent_id"] == asha_id and out["type"] == "custom_code" and out["pass_condition"] == {"op": "<=", "value": 250}
    assert out["dry_run"]["synthetic"] is False and out["dry_run"]["calls"] == 2
    assert sorted(x["value"] for x in out["dry_run"]["results"]) == [200, 300]  # Asha's calls only

    monkeypatch.setattr(generation, "chat_json", FakeModel(reply))
    r = client.post("/api/v1/metrics/draft", json={"description": "check get_customer returned in <250ms"})
    assert r.status_code == 200, r.text
    assert r.json()["agent_id"] is None  # All agents: the form drops an earlier draft's scope


@pytest.mark.parametrize("budget,replies", [(0.2, [{"type": "llm_judge", "name": "m", "prompt": "p"}]), (60, [{"type": "custom_code", "code": "_result = 1/0\n"}] * 2 + [{"type": "llm_judge", "prompt": ""}])])
def test_route_reports_a_draft_that_cannot_finish_as_424_with_its_message(client, monkeypatch, code_on, budget, replies):
    # 424, not 502: Cloudflare replaces a 502's body with its own page, hiding the message
    real = generation.draft_metric

    async def with_budget(*a, **kw):
        return await real(*a, **kw, budget_s=budget)

    monkeypatch.setattr(generation, "draft_metric", with_budget)
    monkeypatch.setattr(generation, "chat_json", FakeModel(*replies, delay=1 if budget < 1 else 0))
    r = client.post("/api/v1/metrics/draft", json={"description": "was the agent polite?"})
    assert r.status_code == 424, r.text
    assert ("too long" in r.json()["detail"]) or ("no usable metric" in r.json()["detail"])


def test_route_reports_a_model_failure_as_424_with_its_message(client, monkeypatch, code_on):
    async def broken(*a, **kw):
        raise ValueError("invalid JSON in model output: Expecting value")

    monkeypatch.setattr(generation, "chat_json", broken)
    r = client.post("/api/v1/metrics/draft", json={"description": "was the agent polite?"})
    assert r.status_code == 424, r.text
    assert r.json()["detail"].startswith("Drafting failed: invalid JSON")


def _slow_sandbox(monkeypatch, delay, out=None):
    from app.eval import sandbox

    async def slow(code, data):
        await asyncio.sleep(delay)
        return out or {"result": 100, "applicable": True, "logs": ""}

    monkeypatch.setattr(sandbox, "run_code", slow)


def _route_with_budget(client, monkeypatch, budget, body):
    real = generation.draft_metric

    async def with_budget(*a, **kw):
        return await real(*a, **kw, budget_s=budget)

    monkeypatch.setattr(generation, "draft_metric", with_budget)
    started = time.monotonic()
    r = client.post("/api/v1/metrics/draft", json=body)
    return r, time.monotonic() - started


SLOW_REPLY = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": TOOL_MS_CODE, "trigger": "code",
              "trigger_code": "_result = True\n", "pass_condition": {"op": "<=", "value": 250}}


def test_slow_sandbox_after_a_slow_model_stays_in_budget(client, monkeypatch, code_on):
    """The model uses most of a 3 s budget; each sandbox run then takes 2 s (a remote queue wait)."""
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        a = Agent(project_id=pid, name="Slow", description="x")
        db.add(a)
        db.flush()
        for i in range(3):
            db.add(CallLog(project_id=pid, agent_id=a.id, external_id=f"slow{i}", transcript=_transcript(0.1), duration_s=5))
        aid = a.id
    model = FakeModel(SLOW_REPLY, delay=2.5)
    monkeypatch.setattr(generation, "chat_json", model)
    _slow_sandbox(monkeypatch, 2.0)
    r, took = _route_with_budget(client, monkeypatch, 3.0, {"description": "tool answered under 250 ms", "agent_id": aid})
    assert took <= 3.5, f"route took {took:.1f}s for a 3 s budget"
    assert r.status_code == 200, r.text
    out = r.json()
    assert len(model.sent) == 1  # out of time is not the code's fault: no retry
    assert out["type"] == "custom_code" and out["code"] == TOOL_MS_CODE
    assert any("out of time" in n for n in out["draft_notes"])


def test_hanging_model_is_a_424_within_budget(client, monkeypatch, code_on):
    monkeypatch.setattr(generation, "chat_json", FakeModel({"type": "llm_judge", "name": "m", "prompt": "p"}, delay=30))
    r, took = _route_with_budget(client, monkeypatch, 2.0, {"description": "was the agent polite"})
    assert r.status_code == 424 and took < 3.0


def test_hanging_sandbox_is_cut_at_the_deadline(client, monkeypatch, code_on):
    reply = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": TOOL_MS_CODE, "pass_condition": {"op": "<=", "value": 250}}
    model = FakeModel(reply)
    monkeypatch.setattr(generation, "chat_json", model)
    _slow_sandbox(monkeypatch, 8.0)
    r, took = _route_with_budget(client, monkeypatch, 2.0, {"description": "tool answered under 250 ms"})
    assert took < 3.0, f"route took {took:.1f}s for a 2 s budget"
    assert r.status_code == 200 and len(model.sent) == 1
    assert r.json()["code"] == TOOL_MS_CODE and any("out of time" in n for n in r.json()["draft_notes"])


def test_fixed_code_that_runs_slowly_is_cut_at_the_deadline(client, monkeypatch, code_on):
    """Failing code -> a fix (enough time left) -> the fixed code then runs slowly in the sandbox."""
    from app.eval import sandbox

    monkeypatch.setattr(generation, "MODEL_RESERVE_S", 1.0)
    broken = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": "_result = 1/0\n"}
    good = {**broken, "code": "_result = 1\n"}
    model = FakeModel(broken, good, delay=1.5)
    monkeypatch.setattr(generation, "chat_json", model)

    async def sb(code, data):
        if "1/0" in code:
            return {"error": "ZeroDivisionError", "logs": ""}
        await asyncio.sleep(3.0)
        return {"result": 1, "applicable": True, "logs": ""}

    monkeypatch.setattr(sandbox, "run_code", sb)
    r, took = _route_with_budget(client, monkeypatch, 4.0, {"description": "tool answered under 250 ms"})
    assert took < 4.5, f"route took {took:.1f}s for a 4 s budget"
    assert r.status_code == 200 and len(model.sent) == 2
    assert r.json()["code"] == "_result = 1\n" and any("out of time" in n for n in r.json()["draft_notes"])


def test_real_scale_default_budget_finishes_in_about_60_s(monkeypatch, code_on):
    """Default 60 s budget: the model answers in 50 s and each sandbox run takes 30 s (a remote queue wait).
    On a virtual clock, so the 60 s cost no time; the route takes the default budget (test_route_*)."""
    monkeypatch.setattr(generation, "chat_json", FakeModel(SLOW_REPLY, delay=50))
    _slow_sandbox(monkeypatch, 30.0)
    monkeypatch.setattr(generation, "time", SimpleNamespace(monotonic=lambda: asyncio.get_running_loop().time()))
    out, took = virtual_clock.run(lambda: generation.draft_metric(LLM, "tool answered under 250 ms", None, samples=_samples()))
    assert 59 <= took < 65, f"draft took {took:.1f}s"
    assert any("out of time" in n for n in out["draft_notes"])


def test_the_route_drafts_with_the_default_budget(client, monkeypatch, code_on):
    """The route passes no budget of its own, so the 60 s that the real-scale test above runs is what a request gets."""
    seen = {}
    real = generation.draft_metric

    async def spy(*a, **kw):
        seen.update(kw)
        return await real(*a, **kw)

    monkeypatch.setattr(generation, "chat_json", FakeModel({"type": "llm_judge", "name": "m", "prompt": "p"}))
    monkeypatch.setattr(generation, "draft_metric", spy)
    assert client.post("/api/v1/metrics/draft", json={"description": "was the agent polite"}).status_code == 200
    assert "budget_s" not in seen and generation.BUDGET_S == 60.0


def test_a_judge_with_a_code_trigger_says_only_the_trigger_was_tested(monkeypatch, code_on):
    """the dry run of an LLM judge runs only its trigger code (no model call); the summary says so."""
    reply = {"type": "llm_judge", "name": "m", "eval_type": "binary", "prompt": "Was the fee exact?\n\n{{transcript}}",
             "trigger": "code", "trigger_code": "_result = True\n", "pass_condition": {"op": "==", "value": True}}
    model = FakeModel(reply)
    out = _draft(monkeypatch, model, "was the fee quoted exactly?")
    assert len(model.sent) == 1  # the judge itself is not asked
    assert out["type"] == "llm_judge" and out["dry_run"]["calls"] == 2
    assert out["dry_run"]["tested"] == "trigger"
    assert [r["value"] for r in out["dry_run"]["results"]] == [None, None]


def test_code_metric_dry_run_says_the_code_was_tested(monkeypatch, code_on):
    reply = {"type": "custom_code", "name": "m", "eval_type": "numeric", "code": TOOL_MS_CODE, "pass_condition": {"op": "<=", "value": 250}}
    out = _draft(monkeypatch, FakeModel(reply))
    assert out["dry_run"]["tested"] == "code"


def test_route_refuses_a_description_of_only_spaces(client, monkeypatch):
    """the description is stripped before its minimum length is checked, so spaces alone are refused."""
    model = FakeModel()
    monkeypatch.setattr(generation, "chat_json", model)
    for text in ("      ", " \n\t  ab   "):
        r = client.post("/api/v1/metrics/draft", json={"description": text})
        assert r.status_code == 422, r.text
    assert model.sent == []  # no model call was made


def test_drafter_guidance_reads_indian_amounts_whole():
    """the drafter's guidance carries an amount reader that keeps comma groups (12,500 and 1,25,000) and
    lakh/crore, and its example code really reads them; the guide shows it to the model."""
    system = generation._draft_system(True)
    assert generation.INDIAN_AMOUNT_CODE in system and "lakh" in system and "1,25,000" in system
    env: dict = {}
    exec(generation.INDIAN_AMOUNT_CODE, env)  # noqa: S102 - our own example code
    amounts = env["amounts"]
    assert amounts("Your EMI is ₹12,500 per month") == [12500]
    assert amounts("Rs. 1,25,000.50 is due, and INR 3,000") == [125000.5, 3000]
    assert amounts("a loan of ₹2.5 lakh, or 1 crore over ten years") == [250000, 10000000]
    assert amounts("₹ 99") == [99] and amounts("call me at 98765 43210") == []
    # the judge is told how to read them too
    assert "12,500" in generation._draft_system(False)
