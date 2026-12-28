# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""score_all (contract §10, §9.2): a wave's code metrics go to the sandbox in one request, extract_code's code decides on
what the model read, and one request about a conversation goes ahead of the rest so they can read its cache."""
import asyncio
import json
import threading

import pytest
from model_server import Say, model_server

from app.eval import code_policy, engine, extraction
from app.eval.builtin import STARTER_METRICS
from app.eval.context import build_data
from app.eval.judge import Verdict
from app.eval.record import Record
from app.providers.llm import LLMConfig

TALK = [{"role": "agent", "content": "How can I help?", "start_time": 0},
        {"role": "caller", "content": "I was charged 1500 rupees twice.", "start_time": 4}]


@pytest.fixture(autouse=True)
def runs_code(monkeypatch):
    """A developer machine: metric code runs in a local child process."""
    monkeypatch.setattr(code_policy, "sandbox_missing", lambda: False)
    monkeypatch.setattr(code_policy, "may_run", lambda code: True)


def data():
    return build_data(source="production", mode="voice", transcript=TALK, duration_s=30, ended_reason="caller_hangup", agent=None)


def code(metric_id, body, **more):
    return {"id": metric_id, "slug": f"m{metric_id}", "name": f"M{metric_id}", "type": "custom_code", "eval_type": "binary", "code": body, **more}


def judged(metric_id, **more):
    return {"id": metric_id, "slug": f"m{metric_id}", "name": f"M{metric_id}", "type": "llm_judge", "eval_type": "binary", "prompt": "Polite?", **more}


def test_the_code_metrics_of_a_wave_are_one_batch(monkeypatch):
    batches, real = [], engine.run_batch

    async def counting(rules, given):
        batches.append((sorted(rules.values()), "steps" in given, sorted(given.get("metrics") or {})))
        return await real(rules, given)

    monkeypatch.setattr(engine, "run_batch", counting)
    early = [code(1, "_result = True"), code(2, "_result = False"), code(3, "raise ValueError('no')")]
    late = code(4, "_result = data['metrics']['m1']['passed']")
    arrived = []
    results = asyncio.run(engine.score_all([*early, late], {**data(), "steps": []}, lambda m: (None, ""), arrived.append))
    assert [b[0] for b in batches] == [sorted(m["code"] for m in early), [late["code"]]]
    assert [b[1] for b in batches] == [False, False] and batches[1][2] == ["m1", "m2", "m3"]
    assert [(r["metric_id"], r["status"], r["passed"]) for r in results] == [(1, "ok", True), (2, "ok", False), (3, "error", None), (4, "ok", True)]
    assert sorted(r["metric_id"] for r in arrived) == [1, 2, 3, 4]


def test_a_code_metric_its_trigger_rules_out_is_not_sent(monkeypatch):
    async def none(rules, given):
        raise AssertionError(rules)

    monkeypatch.setattr(engine, "run_batch", none)
    [result] = asyncio.run(engine.score_all([code(1, "_result = True", trigger="code", trigger_code="_result = False")], data(), lambda m: (None, "")))
    assert result["status"] == "not_applicable"


@pytest.mark.parametrize("amount, passed", [(1500, False), (100, True)])
def test_extract_code_lets_the_code_alone_decide_on_what_the_model_read(amount, passed):
    metric = {"id": 1, "slug": "big-charge", "name": "Big charge", "type": "extract_code", "eval_type": "binary",
              "extraction": [{"name": "amount", "type": "number", "description": "What was charged."}],
              "code": "_result = call.extracted.amount < 1000\n_explanation = f'charged {int(data[\"extracted\"][\"amount\"])}'"}
    quote = f"charged {amount} rupees"
    talk = [TALK[0], {"role": "caller", "content": f"I was {quote} twice.", "start_time": 4}]
    reply = {"fields": [{"name": "amount", "not_shown": False, "value": str(amount), "items": [], "step_idx": 2, "quote": quote}]}
    with model_server() as model:
        model.replies = [Say(json.dumps(reply))]
        llm = model.config("openai")
        result = asyncio.run(engine.score_one(metric, {**data(), "transcript_json": talk}, llm))
        assert len(model.asked) == 1
    assert (result["status"], result["passed"], result["explanation"]) == ("ok", passed, f"charged {amount}")
    assert result["details"]["extracted"] == {"amount": amount} and result["evidence"][0]["quote"] == quote


def test_one_request_about_a_conversation_goes_ahead_of_the_rest(monkeypatch):
    log = []

    async def judge(llm, metric, given, *, data_class):
        log.append(f"start {metric['id']}")
        await asyncio.sleep(0.02)
        log.append(f"end {metric['id']}")
        return Verdict(value=True)

    monkeypatch.setattr(engine, "judge", judge)
    with model_server() as model:
        llm = model.config("openai")
    # 1-3 share a prompt up to the metric; 4 reads the knowledge base, so its prompt is another one
    metrics = [judged(1), judged(2), judged(3), judged(4, uses_knowledge=True)]
    asyncio.run(engine.score_all(metrics, data(), lambda m: (llm, "")))
    assert log.index("end 1") < min(log.index("start 2"), log.index("start 3"))
    assert log.index("start 4") < log.index("end 1")
    assert log.index("start 3") < log.index("end 2")  # the rest run together


def test_a_lead_request_that_hangs_does_not_hold_the_rest_back(monkeypatch):
    started = []

    async def judge(llm, metric, given, *, data_class):
        started.append(metric["id"])
        if metric["id"] == 1:
            await asyncio.sleep(3600)
        return Verdict(value=True)

    monkeypatch.setattr(engine, "judge", judge)
    monkeypatch.setattr(engine, "LEAD_WAIT_S", 0.05)
    with model_server() as model:
        llm = model.config("openai")

    async def scored() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(engine.score_all([judged(1), judged(2), judged(3)], data(), lambda m: (llm, "")), 1)

    asyncio.run(scored())
    assert sorted(started) == [1, 2, 3]


@pytest.mark.parametrize("kind, value", [("boolean", "false"), ("number", "0"), ("date", "2026-12-30"), ("enum", "calm"),
                                         ("string", "not mentioned"), ("list", ["not mentioned"])])
def test_a_field_the_model_says_is_not_shown_stays_empty_even_beside_a_real_quote(kind, value):
    """A real but unrelated quote proves nothing."""
    asked = "Where is my parcel?"
    heard = build_data(source="production", mode="voice", transcript=[{"role": "caller", "content": asked, "start_time": 0}],
                       duration_s=30, ended_reason="caller_hangup", agent=None)
    entry = {"name": "f", "not_shown": True, "value": "" if kind == "list" else value, "items": value if kind == "list" else [], "step_idx": 1,
             "quote": asked}
    field = {"name": "f", "type": kind, "enum_values": ["calm", "angry"]}
    values, proof, why, _ = extraction.read({"fields": [entry]}, {"extraction": [field]}, heard, Record.of(heard), asked)
    assert (values, proof, why) == ({"f": None}, [], {"f": "not in the conversation"})
    values, proof, _, _ = extraction.read({"fields": [{**entry, "not_shown": False}]}, {"extraction": [field]}, heard, Record.of(heard), asked)
    assert values["f"] is not None and len(proof) == 1
    asks = extraction.schema([field])["properties"]["fields"]["items"]
    assert "not_shown" in asks["required"] and "found" not in asks["properties"]


def test_an_extraction_reply_held_to_no_schema_is_still_read():
    said = "I can refund 700 rupees for the router and the cable."
    heard = build_data(source="production", mode="voice", transcript=[{"role": "agent", "content": said, "start_time": 0}],
                       duration_s=30, ended_reason="caller_hangup", agent=None)
    fields = [{"name": "amount", "type": "number"}, {"name": "items", "type": "list"}, {"name": "tier", "type": "string"},
              {"name": "due", "type": "string"}]
    # no "not_shown", numbers and lists as they are: what a server without structured outputs sends back
    reply = {"fields": [{"name": "amount", "value": 700, "step_idx": 1, "quote": said},
                        {"name": "items", "value": ["router", "cable"], "step_idx": 1, "quote": said},
                        {"name": "due", "value": "friday", "step_idx": 1, "quote": "", "not_shown": True},
                        {"name": "tier", "value": None, "step_idx": None, "quote": None}]}
    values, _, why, _ = extraction.read(reply, {"extraction": fields}, heard, Record.of(heard), said)
    assert values == {"amount": 700, "items": ["router", "cable"], "tier": None, "due": None}
    assert why == {"tier": "not in the conversation", "due": "not in the conversation"}


@pytest.mark.parametrize("code, eval_type, status", [
    ("call.extracted.amount is not None", "binary", "error"),
    ("call.extracted.amount is None", "binary", "error"),  # a pass for want of the field is no verdict either
    ("7", "numeric", "ok"),                                # nothing passes or fails: the number is only reported
    # "does not apply" for want of the field would drop the conversation from the numbers without a word
    ("None if call.extracted.amount is None else call.extracted.amount <= 500", "binary", "error"),
    ("True\nif call.extracted.amount is None:\n    _applicable = False", "binary", "error"),
    ("None if call.extracted.amount is None else 7", "numeric", "error"),
])
def test_a_field_missing_beside_a_shortened_result_is_no_verdict(code, eval_type, status):
    talk = [{"role": "tool_call", "content": "history()", "data": {"id": "c1", "name": "history", "arguments": {}}},
            {"role": "tool_result", "content": "", "data": {"id": "c1", "result": "lorem " * 800 + "balance 1500"}}]
    metric = {"id": 1, "slug": "bal", "name": "Balance", "type": "extract_code", "eval_type": eval_type,
              "extraction": [{"name": "amount", "type": "number", "description": "The balance."}], "code": f"_result = {code}"}
    with model_server() as model:
        model.replies = [Say(json.dumps({"fields": [{"name": "amount", "not_shown": True, "value": "", "items": [], "step_idx": 0, "quote": ""}]}))]
        result = asyncio.run(engine.score_one(metric, {**data(), "transcript_json": talk}, model.config("openai")))
        sent = model.asked[0].text()
    assert "read_tool_call" not in sent and "the rest is not shown to you" in sent and "balance 1500" not in sent
    assert (result["status"], result["passed"]) == (status, None)
    if status == "error":
        assert result["details"]["reason_code"] == "judge_uncertain" and "amount" in result["explanation"]


@pytest.mark.parametrize("described", [False, True])
def test_following_instructions_does_not_apply_when_none_are_recorded(monkeypatch, described):
    async def judge(llm, metric, given, *, data_class):
        return Verdict(value=5)

    monkeypatch.setattr(engine, "judge", judge)
    [spec] = [s for s in STARTER_METRICS if s["builtin_key"] == "instruction_adherence"]
    with model_server() as model:
        llm = model.config("openai")
    result = asyncio.run(engine.score_one({**spec, "id": 1, "slug": "follows"}, {**data(), "agent_description": "Be kind." if described else ""}, llm))
    assert result["status"] == ("ok" if described else "not_applicable")
    assert described or "No instructions are recorded" in result["explanation"]


def returns(go, within_s=30):
    """asyncio.run(go()) with a time limit of its own: a run that never comes back fails here instead of hanging the suite."""
    raised: list[BaseException] = []

    def run():
        try:
            asyncio.run(go())
        except BaseException as exc:  # noqa: BLE001 - handed to the test
            raised.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(within_s)
    assert not thread.is_alive(), "it never returned"
    if raised:
        raise raised[0]


@pytest.mark.parametrize("breaks", ["the lead call", "a later call", "a code metric"])
def test_one_unexpected_error_stops_the_other_calls_and_reaches_the_caller(monkeypatch, breaks):
    """Or one error holds a worker until the job's time limit: the other calls ran on, and a code metric cancelled while its
    process started never returned."""
    running: set[str] = set()

    async def judge(llm, metric, data, *, data_class):
        running.add(metric["slug"])
        try:
            if metric["slug"] == {"the lead call": "m1", "a later call": "m2"}.get(breaks):
                raise RuntimeError("broke")
            if metric["slug"] == "m3" or breaks == "a code metric":
                await asyncio.sleep(3600)
            return Verdict(status="ok", value=True)
        finally:
            running.discard(metric["slug"])

    async def broken_sandbox(rules, data):
        raise RuntimeError("broke")

    monkeypatch.setattr(engine, "judge", judge)
    if breaks == "a code metric":
        monkeypatch.setattr(engine, "run_batch", broken_sandbox)
    metrics = [judged(1), judged(2), judged(3), code(4, "_result = True")]

    async def go():
        with pytest.raises(RuntimeError, match="broke"):
            await engine.score_all(metrics, data(), lambda metric: (LLMConfig("mock", "mock"), ""))
        assert not running, f"still running after the error arrived: {sorted(running)}"

    returns(go)

