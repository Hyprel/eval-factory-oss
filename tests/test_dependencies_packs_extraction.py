# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The pure parts of contract §10: which metrics read which, what a metric pack may hold, and the fields a metric's one
model call fills, each proven by a quote."""
import asyncio
import json

import pytest
from model_server import Say, model_server

from app.enums import EvalType, MetricType, Trigger
from app.eval import dependencies, extraction, packs
from app.eval.context import build_data


def m(slug, prompt="", code=""):
    return {"slug": slug, "name": slug.upper(), "prompt": prompt, "code": code}


def test_reads_names_placeholders_and_code():
    slugs = ["a", "b", "c"]
    assert dependencies.reads(m("x", "{{metrics.a.value}} and {{ metrics.b }}"), slugs) == {"a", "b"}
    assert dependencies.reads(m("x", code='_result = data["metrics"]["a"]["value"] and data["metrics"].get("c")'), slugs) == {"a", "c"}
    assert dependencies.reads(m("x", code='_result = "a"'), slugs) == set()  # no metric is read
    assert dependencies.reads(m("x", code="_result = call.metric('a').passed and call.metric ( \"b\" )"), slugs) == {"a", "b"}
    assert dependencies.depends_on_metrics(m("x", code="name = 'a'\n_result = call.metric(name)"))


def test_a_third_wave_and_a_circle_are_refused_with_the_chain():
    a, b = m("a"), m("b", "{{metrics.a.value}}")
    assert dependencies.third_wave(m("c", "{{metrics.a.value}}"), [a, b]) == ""
    assert dependencies.third_wave(m("c", "{{metrics.b.value}}"), [a, b]) == 'A metric cannot read one that itself reads metrics: "C" reads "B" reads "A".'
    # the metric being saved is in the middle: making `a` read something would stretch b's chain
    assert '"B" reads "A" reads "D"' in dependencies.third_wave(m("a", "{{metrics.d.value}}"), [b, m("d")])
    assert "circle" in dependencies.third_wave(m("a", "{{metrics.b.value}}"), [b])
    assert "circle" in dependencies.third_wave(m("a", "{{metrics.a.value}}"), [])
    assert dependencies.readers("a", [a, b]) == ["B"]


METRIC = {"id": 4, "agent_id": 2, "role": "deciding", "model": {"provider": "openai"}, "name": "Greets", "type": "llm_judge", "eval_type": "binary",
          "prompt": "Did the agent greet?\nफ़ोन पर।", "pass_condition": {"op": "==", "value": True}, "uses_knowledge": True, "code": "", "extraction": []}


def test_a_pack_carries_the_definition_and_nothing_else():
    text = packs.dump([METRIC])
    assert text.startswith("format: hyprel.metric-pack/1\n") and "फ़ोन" in text
    (one,) = packs.load(text.encode())
    assert one == {k: METRIC[k] for k in ("name", "type", "eval_type", "prompt", "pass_condition", "uses_knowledge")}
    assert not {"id", "agent_id", "role", "model"} & set(one)


def test_a_pack_is_written_from_stored_metrics_whose_choices_are_enum_members():
    """Metric.as_dict() hands out StrEnum members, which YAML has no representer for: export answered 500."""
    stored = {**METRIC, "type": MetricType.LLM_JUDGE, "eval_type": EvalType.BINARY, "trigger": Trigger.ALWAYS}
    (one,) = packs.load(packs.dump([stored]).encode())
    assert (one["type"], one["eval_type"], one["trigger"]) == ("llm_judge", "binary", "always")


HEAD = "format: hyprel.metric-pack/1\n"


@pytest.mark.parametrize("content,said", [
    (b"metrics: []", "first line"),
    (HEAD + "metrics:\n- name: x\n  role: deciding\n", 'Unknown fields in "x": role'),
    (HEAD + "owner: me\nmetrics:\n- name: x\n", "Unknown fields in the pack: owner"),
    (HEAD + "metrics:\n- name: x\n  prompt: !!python/object/apply:os.system ['true']\n", "not readable YAML"),
    (HEAD + "metrics:\n- &a {name: x}\n- *a\n", "aliases"),
    (HEAD + "metrics:\n" + "- name: x\n" * 201, "at most 200"),
    (HEAD + "metrics: []\n", "no metrics"),
    (HEAD + "metrics:\n- prompt: p\n", "has no name"),
    (HEAD + "# " + "x" * 1_000_000, "at most 1 MB"),
    (b"\xff\xfe", "UTF-8"),
])
def test_anything_else_is_refused_by_name(content, said):
    with pytest.raises(packs.PackError, match=said):
        packs.load(content.encode() if isinstance(content, str) else content)


FIELDS = [
    {"name": "amount", "type": "number", "description": "What the caller was quoted"},
    {"name": "paid", "type": "boolean", "description": "Whether they paid"},
    {"name": "due", "type": "date", "description": "When it is due"},
    {"name": "mood", "type": "enum", "description": "How they sounded", "enum_values": ["calm", "angry"]},
    {"name": "asked", "type": "list", "description": "What they asked for"},
    {"name": "plan", "type": "string", "description": "The plan named"},
]


def entry(name, value="", items=(), step=0, quote="", not_shown=False):
    return {"name": name, "not_shown": not_shown, "value": value, "items": list(items), "step_idx": step, "quote": quote}


def test_each_field_is_typed_and_kept_only_with_a_quote_that_is_there():
    talk = [{"role": "agent", "content": "Your bill is 1,500 rupees, due 2026-12-30."}, {"role": "caller", "content": "I paid it already. Send a receipt."}]
    data = build_data(source="production", mode="voice", transcript=talk, duration_s=9, ended_reason="")
    metric = {"name": "Facts", "type": "extract_code", "extraction": FIELDS}
    reply = {"fields": [entry("amount", "1,500", step=2, quote="Your bill is 1500 rupees"), entry("paid", "true", step=2, quote="I paid it already"),
                        entry("due", "next week", step=1, quote="due 2026-12-30"), entry("mood", "Calm", step=2, quote="I am so calm"),
                        entry("asked", items=["a receipt"], step=2, quote="Send a receipt"), entry("plan", not_shown=True)]}
    with model_server() as server:
        server.replies = [Say(json.dumps(reply))]
        values, proof, details = asyncio.run(extraction.extract(server.config("anthropic"), metric, data, data_class="synthetic"))
        sent = server.asked[0]
    assert values == {"amount": 1500, "paid": True, "due": None, "mood": None, "asked": ["a receipt"], "plan": None}
    assert [(q["field"], q["step_idx"], q["match"]) for q in proof] == [("amount", 1, "normalized"), ("paid", 2, "exact"), ("asked", 2, "exact")]
    assert details["not_extracted"] == {"due": "what the model gave is not a date", "mood": "the quote given for it is not in the conversation",
                                        "plan": "not in the conversation"}
    assert "- mood, enum (one of: calm, angry): How they sounded" in sent.text()
    assert sent.body["output_config"]["format"]["schema"]["properties"]["fields"]["items"]["properties"]["name"]["enum"][0] == "amount"


def test_a_field_quoted_from_a_part_the_model_was_not_shown_is_null():
    talk = [{"role": "tool_call", "content": "history()", "data": {"id": "c1", "name": "history", "arguments": {}}},
            {"role": "tool_result", "content": "", "data": {"id": "c1", "result": "lorem " * 800 + "balance 1500"}}]
    data = build_data(source="production", mode="voice", transcript=talk, duration_s=9, ended_reason="")
    with model_server() as server:
        server.replies = [Say(json.dumps({"fields": [entry("amount", "1500", step=2, quote="balance 1500")]}))]
        values, proof, _ = asyncio.run(extraction.extract(server.config("anthropic"), {"name": "F", "extraction": FIELDS[:1]}, data, data_class="synthetic"))
    assert values == {"amount": None} and proof == []


@pytest.mark.parametrize("fields,said", [
    ([], "1 to 30"), ([FIELDS[0]] * 31, "1 to 30"), ([FIELDS[0]] * 2, "Two fields"), ([{**FIELDS[0], "name": "a b"}], "letter"),
    ([{**FIELDS[0], "type": "money"}], "type must be"), ([{**FIELDS[0], "description": " "}], "say what it is"),
    ([{**FIELDS[3], "enum_values": []}], "needs its values"), ([{**FIELDS[0], "id": 1}], "Unknown keys"),
])
def test_a_list_of_fields_is_checked(fields, said):
    assert said in extraction.check_fields(fields)


def test_thirty_fields_are_fine():
    assert extraction.check_fields([{**FIELDS[0], "name": f"f{n}"} for n in range(30)]) == ""


def test_a_renamed_reader_follows_call_metric_and_two_names_can_swap():
    code = "_result = call.metric('a').passed and call.metric(slug=\"a_2\").passed"
    out = packs.renamed({"name": "R", "type": "custom_code", "code": code}, {"a": "a_2", "a_2": "a_3"})
    assert out["code"] == "_result = call.metric('a_2').passed and call.metric(slug=\"a_3\").passed"


@pytest.mark.parametrize("value", ["2026-12-01", "!!int x", "!!bool x", "!!timestamp x", ".nan", ".inf", "99999999999999999999",
                                   '"a\\0b"', '"\\ud800"', "{1: 2}"])
def test_a_value_a_database_cannot_hold_is_refused_as_a_pack(value):
    text = f"format: {packs.FORMAT}\nmetrics:\n- name: x\n  prompt: p\n  pass_condition:\n    op: '=='\n    value: {value}\n"
    with pytest.raises(packs.PackError):
        packs.load(text.encode())


@pytest.mark.parametrize("slug", ["A", "a__b", "_a", "a b", "1" * 91, "[1]"])
def test_a_packs_slug_has_the_form_slugs_have(slug):
    with pytest.raises(packs.PackError, match="slug"):
        packs.load(f"format: {packs.FORMAT}\nmetrics:\n- name: x\n  slug: {slug}\n".encode())
