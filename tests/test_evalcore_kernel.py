# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The evaluation kernel (app.evalcore), what intake used to lose without saying so (system, tool and ISO-timed turns,
all but one exchange of a trace, the newest items of a long list), and the append-only history of eval runs."""
import itertools
import asyncio
import json
import secrets
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
from background import Asked, taken
from app.evalcore.normalize import steps_from_turns
from app.evalcore import (
    Conversation,
    MetricSpec,
    Span,
    Verdict,
    conversation_outcome,
    infer_capabilities,
    normalize_turns,
    parse_tristate_answer,
    score_conversation,
)
from app.db import session_scope
from app.main import app
from app.models import CallLog, RawPayload, Span as SpanRow
from app.connectors import records
from app.connectors.base import SourceConfig
from app import reparse
from app.connectors import registry
from app.services import ingest as ingestion
from app.services import recording as recording_service
from app.routers import otel
from app.transcript import normalize
from conftest import sign_in
from fastapi.testclient import TestClient
from real_audio import mp3
from sqlalchemy import select

BACKEND = Path(__file__).resolve().parent.parent / "backend"


def test_evalcore_imports_without_the_database_the_web_app_or_the_scorer():
    code = f"""
import sys
sys.path.insert(0, {str(BACKEND)!r})
for name in ("sqlalchemy", "fastapi", "app.db", "app.models", "app.config", "app.eval"):
    sys.modules[name] = None  # importing it now raises
import app.evalcore
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


OPENAI = [
    {"role": "system", "content": "You book tables."},
    {"role": "user", "content": "A table for two"},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "book", "arguments": '{"n": 2}'}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "booked"},
    {"role": "assistant", "content": "Done."},
]


def test_openai_messages_keep_their_system_and_tool_turns():
    turns = normalize_turns(OPENAI)
    assert [(t.idx, t.role) for t in turns] == [(1, "system"), (2, "user"), (3, "assistant"), (4, "tool"), (5, "assistant")]
    (call,) = turns[2].tool_calls
    assert (call.call_id, call.name, call.arguments, call.result) == ("c1", "book", {"n": 2}, "booked")
    assert turns[3].tool_call_id == "c1" and turns[3].content == "booked"

    stored = normalize(OPENAI)
    assert [t["role"] for t in stored] == ["system", "caller", "tool_call", "tool_result", "agent"]
    assert stored[2]["data"] == {"id": "c1", "name": "book", "arguments": {"n": 2}}
    assert stored[3]["data"] == {"id": "c1", "name": "book", "result": "booked"}


def test_iso_times_count_from_the_start_of_the_call():
    raw = [{"role": "user", "content": "hi", "start_time": "2026-12-23T10:00:00Z", "end_time": "2026-12-23T10:00:01.5Z"},
           {"role": "assistant", "content": "hello", "timestamp": "2026-12-23T10:00:03+00:00"}]
    assert [(t["start_time"], t["end_time"]) for t in normalize(raw)] == [(0.0, 1.5), (3.0, 3.0)]
    assert [(t.start_ms, t.end_ms) for t in normalize_turns(raw)] == [(0, 1500), (3000, None)]


def test_platform_roles_map_to_the_four_roles():
    raw = [
        {"role": "Testing Agent", "content": "hi"},
        {"role": "Main Agent", "content": "hello"},
        {"role": "Function Call", "data": {"id": "f", "name": "look", "arguments": {}}},
        {"role": "Function Call Result", "data": {"id": "f", "result": {"ok": True}}},
        {"role": "bot", "message": "from vapi", "secondsFromStart": 2, "duration": 500},
        {"role": "tool_calls", "toolCalls": [{"id": "v", "function": {"name": "look", "arguments": "{}"}}]},
        {"role": "tool_call_result", "toolCallId": "v", "result": "found"},
        {"role": "tool_call_invocation", "tool_call_id": "r", "name": "look", "arguments": "{}"},
        {"role": "tool_call_result", "tool_call_id": "r", "content": "nope", "successful": False},
    ]
    turns = normalize_turns(raw)
    assert [t.role for t in turns] == ["user", "assistant", "assistant", "tool", "assistant", "assistant", "tool", "assistant", "tool"]
    assert (turns[4].start_ms, turns[4].end_ms) == (2000, 2500)
    assert turns[7].tool_calls[0].error == "nope"


def test_a_value_capability_needs_the_value_and_an_event_one_may_be_declared():
    empty = Conversation(id=1, source_type="api", external_id="x")
    assert infer_capabilities(empty, declared_caps=frozenset({"tool_calls", "tool_results", "audio", "turn_text"})) == {"tool_calls", "tool_results"}
    full = Conversation(id=1, source_type="api", external_id="x", end_reason="done", agent_version="v1",
                        steps=[*steps_from_turns(normalize_turns(OPENAI)),
                               Span(trace_id="t", span_id="s", span_kind="LLM", started_at=datetime(2026, 12, 23))])
    assert infer_capabilities(full) == {"turn_text", "tool_calls", "tool_results", "system_prompt", "llm_spans", "end_reason", "agent_version"}
    untimed = Conversation(id=1, source_type="api", external_id="x",
                           steps=steps_from_turns(normalize_turns(normalize("Agent: hi\nCaller: yo"))))
    assert "turn_timestamps" not in infer_capabilities(untimed)


@pytest.mark.parametrize("raw, pass_on, expected", [
    ("yes", "yes", ("pass", None, "yes")),
    ("No", "yes", ("fail", None, "no")),
    ("no", "no", ("pass", None, "no")),
    ("maybe", "yes", ("not_derivable", "judge_uncertain", "maybe")),
    ("probably", "yes", ("error", "runner_error", None)),
    (None, "yes", ("error", "runner_error", None)),
])
def test_tristate_answers(raw, pass_on, expected):
    assert parse_tristate_answer(raw, pass_on) == expected


def test_a_missing_capability_never_reaches_the_runner_and_a_raising_runner_is_an_error():
    conv = Conversation(id=1, source_type="api", external_id="x", capabilities=frozenset({"turn_text"}))
    ran = []
    needs_audio = MetricSpec(id=7, kind="llm_judge", requires=frozenset({"audio"}))
    verdict = score_conversation(conv, needs_audio, lambda *a: ran.append(a) or "yes")
    assert (verdict.state, verdict.reason_code, ran) == ("not_derivable", "missing_capability", [])

    def boom(*_):
        raise TimeoutError("judge")

    verdict = score_conversation(conv, MetricSpec(id=8, kind="llm_judge"), boom)
    assert (verdict.state, verdict.reason_code) == ("error", "runner_error")
    assert score_conversation(conv, MetricSpec(id=9, kind="llm_judge", pass_on="no"), lambda *_: "no").state == "pass"


def test_the_outcome_counts_ruled_verdicts_only():
    ok, bad = Verdict(metric_id=1, state="pass"), Verdict(metric_id=2, state="fail")
    unsure = Verdict(metric_id=3, state="not_derivable", reason_code="judge_uncertain")
    missing = Verdict(metric_id=4, state="not_derivable", reason_code="missing_capability")
    assert conversation_outcome([ok, missing]) == "pass"
    assert conversation_outcome([ok, bad]) == "fail"
    assert conversation_outcome([bad, unsure]) == "incomplete"
    assert conversation_outcome([ok, bad, unsure], ruled_ids={1}) == "pass"


@pytest.mark.parametrize("reason", ["budget_exceeded", "masking_blocked", "unparseable_value"])
def test_a_ruled_metric_that_could_not_be_judged_leaves_the_outcome_incomplete(reason):
    ok = Verdict(metric_id=1, state="pass")
    unjudged = Verdict(metric_id=2, state="not_derivable", reason_code=reason)
    assert conversation_outcome([ok, unjudged]) == "incomplete"
    assert conversation_outcome([Verdict(metric_id=3, state="fail"), unjudged]) == "incomplete"
    assert conversation_outcome([ok, unjudged], ruled_ids={1}) == "pass"


class Rows:
    def __init__(self, rows):
        self.rows = rows

    def scalars(self, _query):
        return self

    def all(self):
        return self.rows


ids = itertools.count(1)


def make_span(span_id, parent, start_ms, end_ms, attrs, name="span"):
    ns = 1_700_000_000 * 10**9
    raw = otel.RawSpan("t" * 32, span_id, parent, name, ns + start_ms * 10**6, ns + end_ms * 10**6, "unset", "", attrs, {})
    return SpanRow(id=next(ids), project_id=1, trace_id=raw.trace_id, span_id=span_id, **otel._span_fields(raw))


def transcript(*spans):
    call = CallLog(id=1, project_id=1, call_metadata={})
    assert otel._rebuild(Rows(list(spans)), call)
    return [(t["role"], t["content"]) for t in call.transcript]


def chat(*messages, reply):
    attrs = {"gen_ai.operation.name": "chat"}
    for i, (role, content) in enumerate(messages):
        attrs.update({f"gen_ai.prompt.{i}.role": role, f"gen_ai.prompt.{i}.content": content})
    return {**attrs, "gen_ai.completion.0.role": "assistant", "gen_ai.completion.0.content": reply}


THREE = [("caller", "q1"), ("agent", "a1"), ("caller", "q2"), ("agent", "a2"), ("caller", "q3"), ("agent", "a3")]


AGENT_ROOT = {"openinference.span.kind": "AGENT", "input.value": "q1", "output.value": "a3"}


def three_calls(history, root):
    spans, said = [], []
    for i in (1, 2, 3):
        said = [*(said if history else []), ("user", f"q{i}")]
        spans.append(make_span(f"llm{i}", "" if root is None else "root", i * 1000, i * 1000 + 500, chat(*said, reply=f"a{i}")))
        said.append(("assistant", f"a{i}"))
    if root is not None:
        spans.append(make_span("root", "", 0, 5000, root))
    return spans


@pytest.mark.parametrize("root", [None, {}, AGENT_ROOT])
def test_a_trace_of_three_exchanges_gives_six_turns(root):
    assert transcript(*three_calls(True, root)) == THREE


# Calls with no history cannot be told from a router, a title writer or a loop that adds context, so they stay one
# exchange. With no parent span the first call stands for the trace; under an empty one its last reply does.
@pytest.mark.parametrize("root, reply", [(None, "a1"), ({}, "a3")])
def test_calls_without_history_are_one_exchange(root, reply):
    assert transcript(*three_calls(False, root)) == [("caller", "q1"), ("agent", reply)]


HOURS, NINE = "What are your hours?", "9 to 5."
HOURS_ROOT = {"openinference.span.kind": "AGENT", "input.value": HOURS, "output.value": NINE}


def asked(text, reply):
    return chat(("user", text), reply=reply)


INTERNAL_CALLS = {
    "router": [asked(f"Classify the intent of: {HOURS}", "opening_hours"), asked(HOURS, NINE)],
    "title-writer": [asked(HOURS, NINE), asked("Write a title for this conversation", "Opening hours")],
    "context-appended": [asked(HOURS, "Looking it up."), asked(f"{HOURS}\nContext: 9-5", NINE)],
    "context-as-a-message": [asked(HOURS, "Looking it up."), chat(("user", HOURS), ("user", "Context: 9-5"), reply=NINE)],
    "planner-worker": [asked(HOURS, "1. look up the hours"), asked("Look up the hours", "9-5"), asked(HOURS, NINE)],
}


@pytest.mark.parametrize("inner", INTERNAL_CALLS.values(), ids=INTERNAL_CALLS)
def test_internal_model_calls_invent_no_caller_turns(inner):
    spans = [make_span(f"llm{i}", "root", 100 + i * 500, 400 + i * 500, attrs) for i, attrs in enumerate(inner)]
    assert transcript(make_span("root", "", 0, 3000, HOURS_ROOT), *spans) == [("caller", HOURS), ("agent", NINE)]


@pytest.mark.parametrize("root", [{}, AGENT_ROOT])
def test_internal_model_calls_between_real_turns_add_nothing(root):
    calls = [asked("Classify: q1", "intent one"),
             asked("q1", "a1"),
             asked("Write a title for this conversation", "A title"),
             asked("Classify: q2", "intent two"),
             chat(("user", "q1"), ("assistant", "a1"), ("user", "q2"), reply="Looking it up."),
             chat(("user", "q1"), ("assistant", "a1"), ("user", "q2\nContext: 9-5"), reply="a2"),
             asked("Write a title for this conversation", "Another title")]
    spans = [make_span(f"llm{i}", "root", 100 + i * 500, 400 + i * 500, attrs) for i, attrs in enumerate(calls)]
    assert transcript(make_span("root", "", 0, 5000, root), *spans) == [
        ("caller", "q1"), ("agent", "a1"), ("caller", "q2"), ("agent", "Looking it up."), ("agent", "a2")]


def test_turns_wrapped_one_by_one_are_split_when_the_history_shows_them():
    spans = [make_span("root", "", 0, 5000, {})]
    for i, history in ((1, []), (2, [("user", "q1"), ("assistant", "a1")])):
        spans += [make_span(f"turn{i}", "root", i * 1000, i * 1000 + 900, {"openinference.span.kind": "AGENT", "input.value": f"q{i}"}),
                  make_span(f"route{i}", f"turn{i}", i * 1000 + 100, i * 1000 + 200, asked(f"Classify: q{i}", "intent")),
                  make_span(f"llm{i}", f"turn{i}", i * 1000 + 300, i * 1000 + 800, chat(*history, ("user", f"q{i}"), reply=f"a{i}"))]
    assert transcript(*spans) == [("caller", "q1"), ("agent", "a1"), ("caller", "q2"), ("agent", "a2")]


def test_the_same_words_said_twice_are_two_turns():
    one = chat(("user", "yes"), reply="Booked.")
    two = chat(("user", "yes"), ("assistant", "Booked."), ("user", "yes"), reply="Cancelled.")
    assert transcript(make_span("a", "", 0, 500, one), make_span("b", "", 1000, 1500, two)) == [
        ("caller", "yes"), ("agent", "Booked."), ("caller", "yes"), ("agent", "Cancelled.")]


def test_internal_prompts_under_a_root_that_has_the_words_stay_one_exchange():
    root = {"openinference.span.kind": "AGENT", "input.value": "hours?", "output.value": "9 to 5."}
    assert transcript(
        make_span("root", "", 0, 3000, root),
        make_span("a", "root", 100, 500, chat(("user", "Rewrite: hours?"), reply="opening hours")),
        make_span("b", "root", 600, 900, chat(("user", "Answer: opening hours"), reply="9 to 5.")),
    ) == [("caller", "hours?"), ("agent", "9 to 5.")]


ASK, SECOND_ASK = "Thought: I need the hours.\nAction: hours", "Thought: now the holidays.\nAction: holidays"


def tool(span_id, start_ms, end_ms, output):
    return make_span(span_id, "root", start_ms, end_ms,
                     {"openinference.span.kind": "TOOL", "tool.name": span_id, "input.value": "{}", "output.value": output})


def llm(span_id, start_ms, *history, reply):
    return make_span(span_id, "root", start_ms, start_ms + 300, chat(*history, reply=reply))


def looked_up(name, result):
    return [("tool_call", f"{name}({{}})"), ("tool_result", result)]


# the tool's result goes back to the model as a user message: the tool loop, not the caller speaking again
@pytest.mark.parametrize("root", [HOURS_ROOT, {}], ids=["agent-root", "empty-root"])
def test_a_react_observation_is_not_the_caller_speaking(root):
    observed = [("user", HOURS), ("assistant", ASK), ("user", "Observation: 9-5")]
    assert transcript(make_span("root", "", 0, 2000, root), llm("a", 100, ("user", HOURS), reply=ASK),
                      tool("hours", 400, 600, "9-5"), llm("b", 600, *observed, reply=NINE)) == [
        ("caller", HOURS), *looked_up("hours", "9-5"), ("agent", NINE)]


@pytest.mark.parametrize("wrapped", [False, True], ids=["flat", "a-span-per-turn"])
def test_a_react_loop_of_two_tools_then_a_second_turn_gives_two_exchanges(wrapped):
    first = [("user", "q1")]
    second = [*first, ("assistant", ASK), ("user", "Observation: 9-5")]
    third = [*second, ("assistant", SECOND_ASK), ("user", "  observation: none")]
    one = [llm("a", 100, *first, reply=ASK), tool("hours", 500, 600, "9-5"),
           llm("b", 700, *second, reply=SECOND_ASK), tool("holidays", 1100, 1200, "none"),
           llm("c", 1300, *third, reply="a1")]
    two = [llm("d", 2000, *third, ("assistant", "a1"), ("user", "q2"), reply="a2")]
    wrappers = []
    if wrapped:
        for name, words, start_ms, inside in (("one", "q1", 50, one), ("two", "q2", 1900, two)):
            wrappers.append(make_span(name, "root", start_ms, start_ms + 1700, {"openinference.span.kind": "AGENT", "input.value": words}))
            for span in inside:
                span.parent_span_id = name
    assert transcript(make_span("root", "", 0, 5000, {}), *wrappers, *one, *two) == [
        ("caller", "q1"), *looked_up("hours", "9-5"), *looked_up("holidays", "none"), ("agent", "a1"), ("caller", "q2"), ("agent", "a2")]


@pytest.mark.parametrize("sent_back", ["The hours tool returned 9-5", "Observation: open every day"], ids=["value", "prefix"])
def test_a_json_tool_result_sent_back_in_other_words_is_not_the_caller_speaking(sent_back):
    output = '{"hours": "9-5", "note": "open daily"}'
    observed = [("user", HOURS), ("assistant", ASK), ("user", sent_back)]
    assert transcript(make_span("root", "", 0, 2000, {}), llm("a", 100, ("user", HOURS), reply=ASK),
                      tool("hours", 500, 600, output), llm("b", 700, *observed, reply=NINE),
                      llm("c", 1200, *observed, ("assistant", NINE), ("user", "Thanks"), reply="Bye.")) == [
        ("caller", HOURS), *([("agent", ASK)] if sent_back.startswith("The") else []), *looked_up("hours", output),
        ("agent", NINE), ("caller", "Thanks"), ("agent", "Bye.")]


def test_langfuse_observations():
    attrs = {"langfuse.observation.type": "generation",
             "langfuse.observation.input": '[{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]',
             "langfuse.observation.output": '{"role": "assistant", "content": "hello"}'}
    assert transcript(make_span("a", "", 0, 500, attrs)) == [("caller", "hi"), ("agent", "hello")]


@pytest.mark.parametrize("prefix", ["lk.", "lk.pii."])
def test_livekit_turns_and_tools(prefix):
    assert transcript(
        make_span("root", "", 0, 9000, {}, "agent_session"),
        make_span("g", "root", 100, 600, {f"{prefix}response.text": "Welcome."}, "agent_turn"),
        make_span("u1", "root", 1000, 2000, {f"{prefix}user_transcript": "Weather?"}, "user_turn"),
        make_span("a1", "root", 2000, 4000, {f"{prefix}response.text": "Sunny."}, "agent_turn"),
        make_span("llm", "a1", 2100, 2500, {f"{prefix}chat_ctx": '{"items": [{"type": "message", "role": "user", "content": ["Weather?"]}]}',
                                            f"{prefix}response.text": "Sunny."}, "llm_node"),
        make_span("f", "a1", 2600, 2900, {"lk.function_tool.name": "weather", "lk.function_tool.id": "c1",
                                          f"{prefix}function_tool.arguments": "{}", f"{prefix}function_tool.output": "sun"}, "function_tool"),
        make_span("tts", "a1", 2400, 3900, {f"{prefix}input_text": "Sunny."}, "tts_node"),
        make_span("u2", "root", 5000, 5500, {f"{prefix}user_transcript": "Thanks"}, "user_turn"),
        make_span("a2", "root", 5600, 6000, {f"{prefix}response.text": "Bye."}, "agent_turn"),
    ) == [("agent", "Welcome."), ("caller", "Weather?"), ("tool_call", "weather({})"), ("tool_result", "sun"), ("agent", "Sunny."),
          ("caller", "Thanks"), ("agent", "Bye.")]


def test_elevenlabs_transcript_spans():
    assert transcript(
        make_span("root", "", 0, 9000, {"elevenlabs.conversation_id": "conv_1"}, "elevenlabs.conversation"),
        make_span("u1", "root", 0, 1000, {"elevenlabs.user.text": "Where is it?"}),
        make_span("a1", "root", 1000, 3000, {"elevenlabs.agent.text": "Shipped."}),
        make_span("t", "a1", 1000, 1500, {"elevenlabs.tool.name": "track", "elevenlabs.tool.params": '{"id": 1}',
                                          "elevenlabs.tool.result": '{"s": "shipped"}'}),
        make_span("a2", "root", 3000, 4000, {"elevenlabs.agent.text": "Anything else?"}),
        make_span("u2", "root", 4000, 5000, {"elevenlabs.user.text": "No."}),
    ) == [("caller", "Where is it?"), ("tool_call", 'track({"id": 1})'), ("tool_result", '{"s": "shipped"}'), ("agent", "Shipped."),
          ("agent", "Anything else?"), ("caller", "No.")]


def test_genai_system_instructions_reach_the_span_input():
    span = make_span("a", "", 0, 500, {**chat(("user", "hi"), reply="hello"), "gen_ai.system_instructions": '[{"type": "text", "content": "Be brief."}]'})
    assert span.input.startswith('[{"role": "system", "content": "Be brief."}')


def test_a_list_or_map_over_the_cap_keeps_the_newest_entries():
    items = list(range(otel.MAX_ITEMS + 5))
    assert otel.bounded(items) == items[5:]
    assert list(otel.bounded({str(i): i for i in items})) == [str(i) for i in items[5:]]
    value = {"arrayValue": {"values": [{"intValue": i} for i in items]}}
    assert otel._json_value(value) == items[5:]


SLOTS, OFFER = "What slots are there?", "We have Tuesday or Wednesday."
TWO_TURNS = [("caller", SLOTS), ("agent", OFFER), ("caller", "Tuesday please"), ("agent", "Booked.")]
SLOTS_ROOT = {"openinference.span.kind": "AGENT", "input.value": SLOTS, "output.value": "Booked."}


def spoken(*spans):
    return [t for t in transcript(*spans) if t[0] in ("caller", "agent")]


def slots(parent, start_ms):
    span = tool("slots", start_ms, start_ms + 200, '["Tuesday", "Wednesday"]')
    span.parent_span_id = parent
    return span


def second_turn(span_id, parent):
    history = [("user", SLOTS), ("assistant", OFFER), ("user", "Tuesday please")]
    return make_span(span_id, parent, 2000, 2300, chat(*history, reply="Booked."))


# the tool ran while the reply was being made, so words that repeat its result afterwards are the caller's
@pytest.mark.parametrize("root", [None, {}, SLOTS_ROOT], ids=["no-root", "empty-root", "filled-root"])
def test_a_caller_picking_from_a_tool_result_after_the_reply_is_a_new_turn(root):
    parent = "" if root is None else "root"
    wrappers = [make_span(f"turn{i}", parent, i * 1000, i * 1000 + 900,
                          {"openinference.span.kind": "AGENT", "input.value": said, "output.value": reply})
                for i, (said, reply) in enumerate([(SLOTS, OFFER), ("Tuesday please", "Booked.")], 1)]
    roots = [] if root is None else [make_span("root", "", 0, 5000, root)]
    inside = [make_span("a", "turn1", 1100, 1800, asked(SLOTS, OFFER)), slots("turn1", 1300), second_turn("b", "turn2")]
    assert spoken(*roots, *wrappers, *inside) == TWO_TURNS


def test_a_tool_inside_the_llm_span_does_not_swallow_the_next_turn():
    first = make_span("a", "", 100, 900, asked(SLOTS, OFFER))
    assert spoken(first, slots("a", 300), second_turn("b", "")) == TWO_TURNS


def test_tool_calls_that_are_not_a_list_are_ignored():
    (turn,) = normalize_turns([{"role": "assistant", "content": "Hi", "tool_calls": 5}])
    assert (turn.content, turn.tool_calls) == ("Hi", [])


SYSTEM_ONLY = [{"role": "system", "content": "You book tables."}]
TOOL_ONLY = [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "book", "arguments": "{}"}}]},
             {"role": "tool", "tool_call_id": "c1", "content": "booked"}]
SPEECH = [{"role": "agent", "content": "Hello", "start_time": 0.0, "end_time": 1.0},
          {"role": "caller", "content": "A table", "start_time": 2.0, "end_time": 3.0}]


@pytest.fixture()
def client(monkeypatch):
    """Scoring is recorded, not run; recordings are not fetched."""
    with TestClient(app) as c:
        sign_in(c, f"Kernel {secrets.token_hex(3)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        c.key = c.post("/api/v1/api-keys", json={"name": "forwarder"}).json()["key"]
        c.scored = Asked()
        yield c


def calls_of(pid):
    with session_scope() as db:
        return [c.external_id for c in db.scalars(select(CallLog).where(CallLog.project_id == pid))]


@pytest.mark.parametrize("turns", [SYSTEM_ONLY, TOOL_ONLY], ids=["system-only", "tool-only"])
def test_a_transcript_without_speech_is_refused_and_not_scored(client, turns):
    added = client.post("/api/v1/calls/add", data={"external_id": "quiet", "transcript": json.dumps(turns)})
    observed = client.post("/observability/v1/observe/", json={"call_id": "quiet", "transcript_type": "generic", "transcript_json": turns},
                           headers={"X-API-Key": client.key, "Authorization": ""})
    assert (added.status_code, observed.status_code) == (422, 422), (added.text, observed.text)
    assert client.scored == [] and calls_of(client.pid) == []


def ingest(db, project_id, source, rec, evaluate=True):
    """What a platform's record does when it arrives: parsed, written, committed."""
    conv = records.one(lambda: rec, source=source, config=SourceConfig(environment="production"), what="a conversation").conversations[0]
    call = ingestion.ingest_canonical(db, project_id, conv, via="sync", by=None, policy_version=None, evaluate=evaluate).call
    db.commit()
    ingestion.fetch_recording(call)
    return call


@pytest.mark.parametrize("turns", [SYSTEM_ONLY, TOOL_ONLY], ids=["system-only", "tool-only"])
def test_a_platform_record_without_speech_is_not_scored_or_re_read_as_a_conversation(client, turns):
    with session_scope() as db:
        call = ingest(db, client.pid, "vapi", {"external_id": "quiet", "transcript": normalize(turns)})
        assert call.status == "stored"
        row = RawPayload(project_id=client.pid, refs=[], agent_id=None, sent_with=None)
        report = json.dumps({"id": "quiet", "transcript": normalize(turns)}).encode()
        assert reparse.read_saved(db, row, registry.PLUGINS["vapi_call"], report).note == "no transcript"
    assert client.scored == []


@pytest.mark.parametrize("turns", [SYSTEM_ONLY, TOOL_ONLY], ids=["system-only", "tool-only"])
def test_audio_for_a_conversation_without_speech_is_transcribed_beside_its_turns(client, monkeypatch, turns):
    async def scribe(*args, **kwargs):
        return SPEECH

    monkeypatch.setattr(recording_service, "speech_to_text", scribe)
    monkeypatch.setattr(recording_service, "_can_transcribe", lambda db, pid: True)
    monkeypatch.setattr(recording_service.stack, "get_secret", lambda *a, **k: type("S", (), {"value": "sk_test"})())
    with session_scope() as db:
        call = CallLog(project_id=client.pid, source="api", external_id="quiet", status="stored", transcript=normalize(turns))
        db.add(call)
        db.flush()
        cid = call.id

    made = client.post("/api/v1/calls/add", data={"external_id": "quiet"}, files={"file": ("call.mp3", mp3(frames=40), "audio/mpeg")})
    assert made.status_code == 200 and made.json()["status"] == "transcribing", made.text
    asyncio.run(recording_service.transcribe(**taken("transcribe")))
    assert client.scored == [cid]
    with session_scope() as db:
        kept = db.get(CallLog, cid).transcript
    assert sorted(t["content"] for t in kept) == sorted(t["content"] for t in [*normalize(turns), *SPEECH])


@pytest.mark.parametrize("calls", [["a"], 5], ids=["entry", "list"])
def test_a_tool_call_that_is_not_an_object_is_skipped(client, calls):
    turns = [{"role": "assistant", "content": "Hi", "tool_calls": calls}]
    assert [t["role"] for t in normalize(turns)] == ["agent"]
    assert client.post("/api/v1/calls/add", data={"transcript": json.dumps(turns)}).status_code == 200


def test_camel_case_tool_calls_are_read():
    turns = [{"role": "bot", "message": "Booking", "toolCalls": [{"id": "c1", "function": {"name": "book", "arguments": '{"n": 2}'}}]},
             {"role": "tool", "toolCallId": "c1", "content": "booked"}]
    out = normalize(turns)
    assert [t["role"] for t in out] == ["agent", "tool_call", "tool_result"]
    assert out[1]["data"] == {"id": "c1", "name": "book", "arguments": {"n": 2}}
    assert out[2]["data"]["name"] == "book"
