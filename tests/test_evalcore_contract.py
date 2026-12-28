# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for Slice 2: `app.evalcore`, the silent-loss fixes in transcript and OTLP intake, the
append-only eval tables and the dual write onto legacy scores.

Nothing here needs Postgres: run `pytest --noconftest tests/test_evalcore_contract.py`. OTLP intake runs on an
in-memory SQLite database, the dual write on a session that records what it is given, and the migration is rendered
to Postgres SQL offline.
"""
import dataclasses
import importlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime

import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"

if "conftest" not in sys.modules:
    # Without conftest nothing shields the run from a developer's .env: no real database, keys or buckets.
    os.environ["DATABASE_URL"] = "postgresql+psycopg://nobody:nobody@127.0.0.1:1/evalcore_contract_test"
    os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="evalcore-contract-")
    for _name in ("ELEVENLABS_API_KEY", "ELEVENLABS_AGENT_ID", "RECORDINGS_BUCKET", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        os.environ[_name] = ""
    os.environ["LOOP_AUTO"] = "0"

ALL_CAPS = frozenset({"turn_text", "turn_timestamps", "tool_calls", "tool_results", "system_prompt", "llm_spans",
                      "retrieval_spans", "audio", "end_reason", "agent_version"})
EXPORTS = ("Capability", "VerdictState", "ReasonCode", "TriLabel", "ToolCall", "Turn", "Span", "Conversation",
           "MetricSpec", "Verdict", "infer_capabilities", "normalize_turns", "parse_tristate_answer",
           "score_conversation", "conversation_outcome")


@pytest.fixture
def ev():
    return importlib.import_module("app.evalcore")


def dump(obj) -> str:
    """Any evalcore object (pydantic model or dataclass) as one JSON string, to look for what it kept."""
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()
    elif dataclasses.is_dataclass(obj):
        obj = dataclasses.asdict(obj)
    return json.dumps(obj, default=str)


def test_evalcore_imports_without_database_web_or_app_layers():
    code = textwrap.dedent(f"""
        import sys

        BLOCKED = ("sqlalchemy", "fastapi", "app.db", "app.models", "app.config", "app.eval")

        class Blocker:
            def find_spec(self, name, path=None, target=None):
                if any(name == b or name.startswith(b + ".") for b in BLOCKED):
                    raise ImportError("blocked: " + name)

        sys.meta_path.insert(0, Blocker())
        import app.evalcore as ev

        missing = [n for n in {EXPORTS!r} if not hasattr(ev, n)]
        assert not missing, "not re-exported: " + ", ".join(missing)
        ev.normalize_turns([{{"role": "user", "content": "hi", "start_time": "2026-12-23T10:00:00Z"}}])
        ev.parse_tristate_answer("yes", pass_on="yes")
        loaded = [m for m in sys.modules if any(m == b or m.startswith(b + ".") for b in BLOCKED)]
        assert not loaded, loaded
    """)
    env = {**os.environ, "PYTHONPATH": str(BACKEND)}
    done = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


OPENAI_MESSAGES = [
    {"role": "system", "content": "SYSTEM-RULES: verify identity first."},
    {"role": "user", "content": "Where is order A-17?"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_77", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "A-17"}'}}]},
    {"role": "tool", "tool_call_id": "call_77", "name": "lookup_order", "content": "shipped-XYZ"},
    {"role": "assistant", "content": "It shipped yesterday."},
]


def test_normalize_turns_keeps_openai_system_tool_calls_and_tool_results(ev):
    turns = ev.normalize_turns(OPENAI_MESSAGES)
    assert [t.role for t in turns] == ["system", "user", "assistant", "tool", "assistant"]
    assert [t.idx for t in turns] == [1, 2, 3, 4, 5]
    assert "SYSTEM-RULES" in turns[0].content
    (call,) = turns[2].tool_calls
    assert (call.call_id, call.name) == ("call_77", "lookup_order")
    assert "A-17" in json.dumps(call.arguments)
    assert turns[3].tool_call_id == "call_77"
    assert turns[3].content == "shipped-XYZ"


def test_normalize_turns_keeps_the_name_of_a_tool_message(ev):
    (turn,) = ev.normalize_turns([{"role": "tool", "tool_call_id": "call_9", "name": "refund_status", "content": "ok"}])
    assert turn.role == "tool" and turn.tool_call_id == "call_9"
    assert "refund_status" in dump(turn)


def test_normalize_turns_parses_iso_8601_times(ev):
    turns = ev.normalize_turns([
        {"role": "user", "content": "a", "start_time": "2026-12-23T10:00:00Z", "end_time": "2026-12-23T10:00:02Z"},
        {"role": "assistant", "content": "b", "start_time": "2026-12-23T15:30:05.250+05:30", "end_time": "2026-12-23T10:00:06Z"},
        {"role": "user", "content": "c", "timestamp": "2026-12-23T10:00:09Z"},
    ])
    assert turns[0].end_ms - turns[0].start_ms == 2000
    assert turns[1].start_ms - turns[0].start_ms == 5250
    assert turns[2].start_ms - turns[0].start_ms == 9000


def test_normalize_turns_maps_legacy_platform_roles(ev):
    turns = ev.normalize_turns([
        {"role": "caller", "content": "hi"},
        {"role": "agent", "content": "hello"},
        {"role": "bot", "message": "still there?"},
        {"role": "tool_call", "content": 'lookup({"a": 1})', "data": {"id": "t1", "name": "lookup", "arguments": {"a": 1}}},
        {"role": "function_call", "data": {"id": "t2", "name": "cancel_order", "arguments": {}}},
        {"role": "tool_result", "content": "done-42", "data": {"id": "t1", "name": "lookup", "result": "done-42"}},
        {"role": "system", "content": "be kind"},
    ])
    assert len(turns) == 7
    assert [t.idx for t in turns] == list(range(1, 8))
    assert [turns[i].role for i in (0, 1, 2, 5, 6)] == ["user", "assistant", "assistant", "tool", "system"]
    assert turns[2].content == "still there?"
    for turn, name in ((turns[3], "lookup"), (turns[4], "cancel_order")):
        assert turn.role in ("assistant", "tool")
        assert name in dump(turn)
    assert turns[5].content == "done-42"


def conversation(ev, turns=(), spans=(), capabilities=frozenset(), **extra):
    from app.evalcore.normalize import steps_from_turns

    return ev.Conversation(id=1, source_type="test", external_id="x-1", steps=[*steps_from_turns(turns), *spans],
                           capabilities=frozenset(capabilities), **extra)


def test_declaring_a_capability_never_creates_a_value_capability(ev):
    caps = ev.infer_capabilities(conversation(ev), declared_caps=ALL_CAPS)
    assert set(caps) == {"tool_calls", "tool_results"}


def test_nothing_observed_and_nothing_declared_gives_no_capabilities(ev):
    assert set(ev.infer_capabilities(conversation(ev), declared_caps=frozenset())) == set()


def test_observed_capabilities_are_inferred_without_being_declared(ev):
    turns = [
        ev.TurnView(idx=1, role="system", content="rules"),
        ev.TurnView(idx=2, role="user", content="hi", start_ms=0, end_ms=900),
        ev.TurnView(idx=3, role="assistant", tool_calls=[ev.ToolCallView(call_id="t1", name="lookup")]),
        ev.TurnView(idx=4, role="tool", tool_call_id="t1", content="ok"),
    ]
    spans = [ev.Span(trace_id="t", span_id=kind, name=kind, span_kind=kind, started_at=datetime(2026, 12, 23)) for kind in ("llm", "retriever")]
    caps = ev.infer_capabilities(conversation(ev, turns, spans, end_reason="caller_hangup", agent_version="abc123"),
                                 declared_caps=frozenset())
    assert set(caps) == ALL_CAPS - {"audio"}


def test_openai_transcript_without_tools_has_no_tool_capabilities(ev):
    turns = ev.normalize_turns([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    caps = set(ev.infer_capabilities(conversation(ev, turns), declared_caps=frozenset()))
    assert "turn_text" in caps
    assert not caps & {"tool_calls", "tool_results", "turn_timestamps", "system_prompt", "llm_spans"}


def score(ev, conv, metric, runner):
    """`score_conversation` for one metric, whether it takes a metric or a list of them."""
    kwargs, plural = {}, False
    for name in inspect.signature(ev.score_conversation).parameters:
        if name in ("conv", "conversation"):
            kwargs[name] = conv
        elif name in ("metric", "spec", "metric_spec"):
            kwargs[name] = metric
        elif name in ("metrics", "specs", "metric_specs"):
            kwargs[name], plural = [metric], True
        elif name in ("runner", "run"):
            kwargs[name] = runner
    assert len(kwargs) == 3, f"unrecognised signature: score_conversation{inspect.signature(ev.score_conversation)}"
    result = ev.score_conversation(**kwargs)
    if plural or isinstance(result, list):
        (result,) = result
    return result


def passing_runner(ev, calls):
    def runner(*args, **kwargs):
        calls.append(args)
        return ev.Verdict(metric_id="m-1", state="pass")

    return runner


def test_missing_capability_is_not_derivable_and_never_reaches_the_runner(ev):
    turns = ev.normalize_turns([{"role": "user", "content": "cancel it"}, {"role": "assistant", "content": "Done."}])
    conv = conversation(ev, turns)
    conv = conversation(ev, turns, capabilities=ev.infer_capabilities(conv, declared_caps=frozenset()))
    calls = []
    verdict = score(ev, conv, ev.MetricSpec(id="m-1", kind="code", requires=frozenset({"tool_results"})), passing_runner(ev, calls))
    assert (verdict.metric_id, verdict.state, verdict.reason_code) == ("m-1", "not_derivable", "missing_capability")
    assert calls == []


def test_runner_runs_once_when_the_capabilities_are_there(ev):
    calls = []
    conv = conversation(ev, capabilities={"turn_text", "tool_calls"})
    verdict = score(ev, conv, ev.MetricSpec(id="m-1", kind="code", requires=frozenset({"turn_text"})), passing_runner(ev, calls))
    assert verdict.state == "pass" and len(calls) == 1


def test_a_runner_that_raises_is_an_error_not_a_verdict(ev):
    def runner(*args, **kwargs):
        raise RuntimeError("judge unreachable")

    verdict = score(ev, conversation(ev), ev.MetricSpec(id="m-1", kind="code"), runner)
    assert (verdict.state, verdict.reason_code) == ("error", "runner_error")


def test_trivial_code_metric_scores_at_least_a_thousand_times_a_second(ev):
    calls, count = [], 2000
    conv = conversation(ev, capabilities={"turn_text"})
    metric = ev.MetricSpec(id="m-1", kind="code", requires=frozenset({"turn_text"}))
    runner = passing_runner(ev, calls)
    score(ev, conv, metric, runner)
    calls.clear()
    started = time.perf_counter()
    states = [score(ev, conv, metric, runner).state for _ in range(count)]
    rate = count / (time.perf_counter() - started)
    assert states == ["pass"] * count and len(calls) == count
    assert rate >= 1000, f"{rate:.0f} evals/s"


@pytest.mark.parametrize("raw, pass_on, expected", [
    ("yes", "yes", ("pass", None, "yes")),
    ("no", "yes", ("fail", None, "no")),
    ("yes", "no", ("fail", None, "yes")),
    ("no", "no", ("pass", None, "no")),
    ("  YES \n", "yes", ("pass", None, "yes")),
    ("No", "no", ("pass", None, "no")),
    ("maybe", "yes", ("not_derivable", "judge_uncertain", "maybe")),
    (" MayBe ", "no", ("not_derivable", "judge_uncertain", "maybe")),
    ("probably", "yes", ("error", "runner_error", None)),
    ("yes and no", "yes", ("error", "runner_error", None)),
    ("", "yes", ("error", "runner_error", None)),
    (None, "no", ("error", "runner_error", None)),
    (123, "yes", ("error", "runner_error", None)),
])
def test_parse_tristate_answer(ev, raw, pass_on, expected):
    assert tuple(ev.parse_tristate_answer(raw, pass_on=pass_on)) == expected


@pytest.mark.parametrize("verdicts, ruled, expected", [
    ([("a", "pass", None), ("b", "pass", None)], {"a", "b"}, "pass"),
    ([("a", "pass", None), ("b", "fail", None)], {"a", "b"}, "fail"),
    ([("a", "pass", None), ("b", "error", "runner_error")], {"a", "b"}, "incomplete"),
    ([("a", "pass", None), ("b", "not_derivable", "judge_uncertain")], {"a", "b"}, "incomplete"),
    ([("a", "fail", None), ("b", "error", "runner_error")], {"a", "b"}, "incomplete"),
    ([("a", "fail", None), ("b", "not_derivable", "judge_uncertain")], {"a", "b"}, "incomplete"),
    ([("a", "pass", None), ("b", "not_derivable", "missing_capability")], {"a", "b"}, "pass"),
    ([("a", "pass", None), ("b", "error", "runner_error")], {"a"}, "pass"),
    ([("a", "pass", None), ("b", "not_derivable", "judge_uncertain")], {"a"}, "pass"),
    ([("a", "pass", None), ("b", "fail", None)], {"a"}, "pass"),
])
def test_conversation_outcome(ev, verdicts, ruled, expected):
    made = [ev.Verdict(metric_id=m, state=state, reason_code=reason) for m, state, reason in verdicts]
    assert ev.conversation_outcome(made, ruled) == expected


def test_transcript_normalize_keeps_openai_system_tool_calls_and_tool_results():
    from app.transcript import normalize

    out = normalize(OPENAI_MESSAGES)
    text = [json.dumps(t, ensure_ascii=False) for t in out]

    def position(needle):
        found = [i for i, t in enumerate(text) if needle in t]
        assert found, f"{needle!r} was dropped: {out}"
        return found[0]

    order = [position(n) for n in ("SYSTEM-RULES", "Where is order", "lookup_order", "shipped-XYZ", "shipped yesterday")]
    assert order == sorted(order) and len(set(order)) == len(order)
    assert out[position("SYSTEM-RULES")]["role"] not in ("agent", "caller")
    for needle in ("lookup_order", "shipped-XYZ"):
        turn = text[position(needle)]
        assert "call_77" in turn
        assert out[position(needle)]["role"] not in ("agent", "caller") or "tool_calls" in turn
    assert "A-17" in text[position("lookup_order")]


def test_transcript_normalize_reads_iso_8601_times():
    from app.transcript import normalize

    out = normalize([
        {"role": "user", "content": "a", "start_time": "2026-12-23T10:00:00Z", "end_time": "2026-12-23T10:00:02Z"},
        {"role": "assistant", "content": "b", "start_time": "2026-12-23T10:00:05Z"},
        {"role": "user", "content": "c", "timestamp": "2026-12-23T10:00:09Z"},
    ])
    assert [t["content"] for t in out] == ["a", "b", "c"]
    assert out[0]["end_time"] - out[0]["start_time"] == 2
    assert out[1]["start_time"] - out[0]["start_time"] == 5
    assert out[2]["start_time"] - out[0]["start_time"] == 9


T0 = 1_766_000_000_000_000_000
MS = 1_000_000


def otlp_value(v):
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}
    if isinstance(v, list):
        return {"arrayValue": {"values": [otlp_value(x) for x in v]}}
    if isinstance(v, dict):
        return {"kvlistValue": {"values": [{"key": k, "value": otlp_value(x)} for k, x in v.items()]}}
    return {"stringValue": v}


def otlp_attrs(attrs):
    return [{"key": k, "value": otlp_value(v)} for k, v in attrs.items()]


def span(number, name, start_ms, attrs, parent=0, duration_ms=100):
    return {"traceId": "a" * 32, "spanId": f"{number:016x}", "parentSpanId": f"{parent:016x}" if parent else "", "name": name,
            "startTimeUnixNano": str(T0 + start_ms * MS), "endTimeUnixNano": str(T0 + (start_ms + duration_ms) * MS),
            "attributes": otlp_attrs(attrs), "status": {"code": 1}}


def export_body(spans, resource=None) -> bytes:
    resource = resource or {"service.name": "contract-agent"}
    return json.dumps({"resourceSpans": [{"resource": {"attributes": otlp_attrs(resource)},
                                          "scopeSpans": [{"spans": spans}]}]}).encode()


def intake(spans, resource=None):
    """Store one OTLP export through the router's own parse and store steps and return the conversation it built."""
    from sqlalchemy import select

    from app.db import session_scope
    from app.models import CallLog, Project, Span
    from app.routers import otel
    from app.seed import init_db

    init_db()
    with session_scope() as db:
        project = Project(name="Synthetic intake", settings={})
        db.add(project)
        db.flush()
        otel._store(db, SimpleNamespace(project_id=project.id, intake_only=False), otel._from_json(export_body(spans, resource)), None)
        (call,) = db.scalars(select(CallLog).where(CallLog.project_id == project.id)).all()
        stored = db.scalars(select(Span).where(Span.project_id == project.id)).all()
        derived = [{k: v for k, v in (s.attributes or {}).items() if k.startswith("hyprel.")} for s in stored]
        return SimpleNamespace(
            turns=[(t["role"], t["content"]) for t in call.transcript],
            kept=json.dumps([call.transcript, call.call_metadata, call.agent_snapshot, derived], default=str))


def chat_span(number, start_ms, history, question, answer, parent=1):
    messages = [*history, {"role": "user", "content": question}]
    return span(number, "chat", start_ms, {
        "gen_ai.operation.name": "chat", "gen_ai.input.messages": json.dumps(messages),
        "gen_ai.output.messages": json.dumps([{"role": "assistant", "content": answer}])}, parent=parent, duration_ms=500)


@pytest.mark.parametrize("questions, root_io", [
    (["Where is my order?", "Can I change the address?", "Thanks, is that all?"], False),
    (["Where is my order?", "Can I change the address?", "Thanks, is that all?"], True),
    (["Yes", "Yes", "Yes"], False),
], ids=["llm-spans", "root-has-first-input-and-last-output", "caller-repeats-themself"])
def test_three_exchanges_in_one_trace_are_six_turns(questions, root_io):
    answers = ["It left the depot.", "Yes, I changed it.", "That is all."]
    history, chats = [], []
    for i, (q, a) in enumerate(zip(questions, answers)):
        chats.append(chat_span(i + 2, 100 + i * 1000, list(history), q, a))
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    root = {"gen_ai.operation.name": "invoke_agent", "gen_ai.conversation.id": "three-turns"}
    if root_io:
        root |= {"input.value": questions[0], "output.value": answers[-1]}
    got = intake([*reversed(chats), span(1, "invoke_agent", 0, root, duration_ms=3200)])
    assert got.turns == [turn for q, a in zip(questions, answers) for turn in (("caller", q), ("agent", a))]


def test_a_tool_loop_stays_one_exchange():
    asked = [{"role": "user", "content": "Weather in Oslo?"}]
    got = intake([
        span(1, "invoke_agent", 0, {"gen_ai.operation.name": "invoke_agent"}, duration_ms=2000),
        span(2, "chat", 100, {"gen_ai.operation.name": "chat", "gen_ai.input.messages": json.dumps(asked),
                              "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts": [{"type": "tool_call", "name": "weather"}]}])},
             parent=1),
        span(3, "execute_tool weather", 300, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "weather",
                                              "gen_ai.tool.call.result": "rain"}, parent=1),
        span(4, "chat", 600, {"gen_ai.operation.name": "chat", "gen_ai.input.messages": json.dumps(asked),
                              "gen_ai.output.messages": json.dumps([{"role": "assistant", "content": "Rain."}])}, parent=1),
    ])
    assert [role for role, _ in got.turns] == ["caller", "tool_call", "tool_result", "agent"]


def test_gen_ai_system_instructions_are_read():
    got = intake([span(1, "chat", 0, {
        "gen_ai.operation.name": "chat", "gen_ai.system_instructions": "SENTINEL-SYSTEM-PROMPT verify the caller",
        "gen_ai.input.messages": json.dumps([{"role": "user", "content": "hi"}]),
        "gen_ai.output.messages": json.dumps([{"role": "assistant", "content": "hello"}])})])
    assert "SENTINEL-SYSTEM-PROMPT" in got.kept


QA_PAIR = [("caller", "What is my balance?"), ("agent", "It is 40 rupees.")]


@pytest.mark.parametrize("attrs", [
    {"langfuse.observation.input": "What is my balance?", "langfuse.observation.output": "It is 40 rupees."},
    {"langfuse.observation.type": "generation",
     "langfuse.observation.input": json.dumps([{"role": "user", "content": "What is my balance?"}]),
     "langfuse.observation.output": json.dumps({"role": "assistant", "content": "It is 40 rupees."})},
    {"lk.user_input": "What is my balance?", "lk.response.text": "It is 40 rupees."},
    {"lk.pii.user_input": "What is my balance?", "lk.pii.response.text": "It is 40 rupees."},
], ids=["langfuse-text", "langfuse-messages", "livekit-before-1.7", "livekit-1.7"])
def test_mapper_reads_vendor_input_and_output(attrs):
    assert intake([span(1, "agent_turn", 0, attrs)]).turns == QA_PAIR


def test_mapper_reads_the_livekit_user_transcript():
    got = intake([
        span(1, "agent_session", 0, {}, duration_ms=2000),
        span(2, "user_turn", 100, {"lk.pii.user_transcript": "What is my balance?"}, parent=1),
        span(3, "agent_turn", 500, {"lk.pii.response.text": "It is 40 rupees."}, parent=1),
    ])
    assert got.turns == QA_PAIR


def test_mapper_reads_an_elevenlabs_export_as_alternating_turns():
    said = [("user", "Hi, I lost my card."), ("agent", "I will block it."), ("user", "Please do."),
            ("agent", "Blocked."), ("user", "Send a new one."), ("agent", "Sent.")]
    spans = [span(1, "elevenlabs.conversation", 0, {"elevenlabs.conversation_id": "conv_1"}, duration_ms=9000)]
    for i, (who, text) in enumerate(said):
        name = "elevenlabs.recv.user_transcript" if who == "user" else "elevenlabs.recv.agent_response"
        spans.append(span(i + 2, name, 100 + i * 1000, {
            "elevenlabs.event.type": who, f"elevenlabs.{who}.text": text, "elevenlabs.turn.index": i}, parent=1))
    got = intake(spans, resource={"service.name": "elevenlabs-convai", "elevenlabs.conversation_id": "conv_1"})
    assert got.turns == [("caller" if who == "user" else "agent", text) for who, text in said]


def io_attrs(convention, asked, replied):
    keys = {"openinference": ("input.value", "output.value"),
            "langfuse": ("langfuse.observation.input", "langfuse.observation.output"),
            "livekit": ("lk.pii.user_input", "lk.pii.response.text"),
            "elevenlabs": ("elevenlabs.user.text", "elevenlabs.agent.text")}[convention]
    return dict(zip(keys, (asked, replied)))


@pytest.mark.parametrize("higher, lower", [("openinference", "langfuse"), ("langfuse", "livekit"), ("livekit", "elevenlabs")])
def test_mapper_follows_the_priority_order(higher, lower):
    attrs = {**io_attrs(lower, "low question", "low answer"), **io_attrs(higher, "high question", "high answer")}
    assert intake([span(1, "turn", 0, attrs)]).turns == [("caller", "high question"), ("agent", "high answer")]


def test_capped_lists_and_maps_keep_the_newest_items_in_json():
    from app.routers import otel

    attrs = {"items": [f"v{i}" for i in range(250)], "map": {f"k{i}": i for i in range(250)}}
    (raw,) = otel._from_json(export_body([span(1, "s", 0, attrs)]))
    assert raw.attrs["items"] == [f"v{i}" for i in range(50, 250)]
    assert list(raw.attrs["map"]) == [f"k{i}" for i in range(50, 250)]


def test_capped_lists_and_maps_keep_the_newest_items_in_protobuf():
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    from app.routers import otel

    request = ExportTraceServiceRequest()
    made = request.resource_spans.add().scope_spans.add().spans.add(trace_id=b"\1" * 16, span_id=b"\2" * 8, name="s")
    items = made.attributes.add(key="items").value.array_value
    pairs = made.attributes.add(key="map").value.kvlist_value
    for i in range(250):
        items.values.add(string_value=f"v{i}")
        pairs.values.add(key=f"k{i}").value.int_value = i
    (raw,) = otel._from_protobuf(request.SerializeToString())
    assert raw.attrs["items"] == [f"v{i}" for i in range(50, 250)]
    assert list(raw.attrs["map"]) == [f"k{i}" for i in range(50, 250)]


def test_stored_attributes_are_capped_from_the_oldest_end():
    from app.routers import otel

    assert otel.bounded(list(range(250))) == list(range(50, 250))
    assert list(otel.bounded({f"k{i}": i for i in range(250)})) == [f"k{i}" for i in range(50, 250)]


def test_a_long_history_still_yields_the_newest_caller_message():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"message {i}"} for i in range(260)]
    history.append({"role": "user", "content": "THE NEWEST QUESTION"})
    got = intake([span(1, "chat", 0, {"gen_ai.operation.name": "chat", "gen_ai.input.messages": history,
                                      "gen_ai.output.messages": [{"role": "assistant", "content": "the newest answer"}]})])
    assert got.turns == [("caller", "THE NEWEST QUESTION"), ("agent", "the newest answer")]


MIGRATIONS = BACKEND / "app" / "migrations"
