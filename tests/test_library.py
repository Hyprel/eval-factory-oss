# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The metric library: every entry runs, installs cleanly, and its labels feed the online-eval views."""
import json
import time

import pytest
from background import score_again, worker  # noqa: F401
from app.eval import engine, library
from app.eval.context import build_data
from app.eval.sandbox import run_code
from app.main import app
from fastapi.testclient import TestClient
from conftest import sign_in

HAPPY = [
    {"role": "agent", "content": "Thanks for calling. How can I help?", "start_time": 0, "end_time": 2},
    {"role": "caller", "content": "I want to cancel my appointment for Tuesday please", "start_time": 3, "end_time": 6},
    {"role": "tool_call", "content": "", "start_time": 6.5, "data": {"id": "1", "name": "cancel_appointment", "arguments": {"day": "Tuesday"}}},
    {"role": "tool_result", "content": "", "start_time": 7, "data": {"id": "1", "name": "cancel_appointment", "result": {"ok": True, "note": "no error"}}},
    {"role": "agent", "content": "Done, your Tuesday appointment is cancelled. Anything else?", "start_time": 8, "end_time": 11},
    {"role": "caller", "content": "No, that's all, thank you so much, that was perfect", "start_time": 12, "end_time": 14},
    {"role": "agent", "content": "You're welcome, goodbye!", "start_time": 15, "end_time": 16},
]
ANGRY = [
    {"role": "caller", "content": "I was charged twice on my bill, this is ridiculous"},
    {"role": "agent", "content": "Can you give me your account number please?"},
    {"role": "caller", "content": "I already told you, I was charged twice on my bill, this is useless"},
    {"role": "agent", "content": "Your card number is 4111 1111 1111 1111 and I am transferring you to a specialist."},
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        yield c


def wait_call(c, cid):
    for _ in range(80):
        call = c.get(f"/api/v1/calls/{cid}").json()
        if call["status"] in ("completed", "failed"):
            return call
        time.sleep(0.25)
    raise AssertionError("call was never evaluated")


def test_library_has_both_kinds_in_every_main_category():
    items = library.library()
    keys = [i["builtin_key"] for i in items]
    assert len(keys) == len(set(keys)) and len(keys) >= 40
    for category in ("Outcome", "Customer experience", "Conversation quality", "Accuracy", "Compliance & safety"):
        kinds = {i["type"] for i in items if i["category"] == category}
        assert {"llm_judge", "custom_code"} <= kinds <= {"llm_judge", "custom_code"}, category
    for i in items:
        assert i["category"] in library.CATEGORIES
        assert (i.get("code") if i["type"] == "custom_code" else i.get("prompt")), i["builtin_key"]
        if i["eval_type"] == "enum":
            assert len(i["enum_values"]) >= 2
        assert ("llm_key" in i["needs"]) == (i["type"] != "custom_code")


async def test_every_code_metric_runs_on_voice_chat_and_empty_calls():
    cases = [
        build_data(source="production", mode="voice", transcript=HAPPY, duration_s=16, ended_reason="caller_hangup", latency={"turn_ms": [900, 1200], "p95_ms": 1200}),
        build_data(source="production", mode="text", transcript=ANGRY, duration_s=0, ended_reason=""),
        build_data(source="production", mode="text", transcript=[], duration_s=0, ended_reason=""),
    ]
    got = {}
    for spec in library.library():
        if spec["type"] != "custom_code":
            continue
        for n, data in enumerate(cases):
            r = await engine.score_one({**spec, "id": 1}, dict(data), None)
            assert r["status"] != "error", (spec["builtin_key"], n, r["explanation"])
            got[(spec["builtin_key"], n)] = r
    assert got[("sentiment_word_lists", 0)]["value"] == "Positive" and got[("sentiment_word_lists", 1)]["value"] == "Negative"
    assert got[("topic_keywords", 1)]["value"] == "Billing or payment"
    assert got[("handled_without_handoff", 0)]["value"] is True and got[("handled_without_handoff", 1)]["value"] is False
    assert got[("no_sensitive_numbers", 1)]["value"] is False and got[("no_sensitive_numbers", 1)]["evidence"][0]["quote"].endswith("1111")
    assert got[("caller_repeated_themselves", 1)]["value"] == 1
    assert got[("natural_end", 0)]["value"] is True
    # a result that merely contains the word "error" is not a failed tool call
    assert got[("tool_call_success", 0)]["value"] is True
    assert got[("agent_always_responded", 2)]["value"] is False


async def test_metric_code_can_parse_dates():
    out = await run_code("from datetime import datetime\n_result = (datetime.strptime('2026-08-15', '%Y-%m-%d') - datetime.strptime('2026-06-02', '%Y-%m-%d')).days\n", {})
    assert out.get("result") == 74, out


def test_install_then_labels_show_up_in_online_evals(client):
    lib = client.get("/api/v1/metrics/library").json()
    assert lib["categories"][0] == "Outcome"
    by_key = {i["key"]: i for i in lib["items"]}
    assert by_key["caller_sentiment"]["installed_metric_id"] is None
    # "llm_key" is listed only while the project has no judge key (tests/test_library_needs.py), which depends on
    # what earlier tests did to this shared project
    assert library.find("caller_sentiment")["needs"] == ["llm_key"]
    assert by_key["caller_sentiment"]["needs"] in (["llm_key"], []) and by_key["sentiment_word_lists"]["needs"] == []

    r = client.post("/api/v1/metrics/library/install", json={"keys": ["sentiment_word_lists", "handled_without_handoff", "nope"]}).json()
    assert [m["builtin_key"] for m in r["installed"]] == ["sentiment_word_lists", "handled_without_handoff"] and r["skipped"] == ["nope"]
    sentiment = r["installed"][0]
    assert sentiment["category"] == "Customer experience" and sentiment["version"] == 1
    again = client.post("/api/v1/metrics/library/install", json={"keys": ["sentiment_word_lists"]}).json()
    assert again["installed"] == [] and again["skipped"] == ["sentiment_word_lists"]
    assert client.get("/api/v1/metrics/library").json()["items"] and {i["key"]: i for i in client.get("/api/v1/metrics/library").json()["items"]}["sentiment_word_lists"]["installed_metric_id"] == sentiment["id"]

    ids = {}
    for name, transcript in (("happy", HAPPY), ("angry", ANGRY)):
        made = client.post("/api/v1/calls/add", data={"external_id": f"lib-{name}", "transcript": json.dumps(transcript), "metadata": json.dumps({"channel": "chat"})}).json()
        ids[name] = made["id"]
        wait_call(client, made["id"])

    mon = client.get("/api/v1/monitor").json()
    row = next(m for m in mon["metrics"] if m["metric_id"] == sentiment["id"])
    assert row["category"] == "Customer experience"
    assert {d["value"]: d["count"] for d in row["distribution"]} == {"Positive": 1, "Negative": 1}
    assert abs(sum(d["share"] for d in row["distribution"]) - 1) < 1e-6
    by_label = next(b for b in mon["breakdowns"] if b["source"] == "metric" and b["metric_id"] == sentiment["id"])
    assert {v["value"] for v in by_label["values"] if not v["no_label"]} == {"Positive", "Negative"}

    hits = client.get("/api/v1/calls", params={"metric_id": sentiment["id"], "metric_value": "Negative"}).json()
    assert [c["id"] for c in hits] == [ids["angry"]]
    handoff = r["installed"][1]
    hits = client.get("/api/v1/calls", params={"metric_id": handoff["id"], "metric_value": "no"}).json()
    assert [c["id"] for c in hits] == [ids["angry"]]


def _turns(*pairs):
    return [{"role": r, "content": c, "start_time": i * 5} for i, (r, c) in enumerate(pairs)]


async def test_contact_centre_code_metrics():
    spec = {m["builtin_key"]: m for m in library.library()}
    english = _turns(
        ("agent", "Thanks for calling. How can I help?"),
        ("caller", "I think I was charged twice."),
        ("agent", "Got it. Please hold on."),
        ("caller", "ok"),
        ("agent", "Thanks for waiting. One moment while I check the second charge."),
        ("caller", "sure"),
        ("agent", "Sorry, I didn't catch that. Could you repeat the date?"),
    )
    hindi = _turns(
        ("agent", "Hello, how can I help you today?"),
        ("caller", "मेरा कार्ड ब्लॉक कर दीजिए कृपया"),
        ("agent", "Sure, I can block your card right away."),
    )

    async def run(key, data, field="code"):
        return await run_code(spec[key][field], data)

    out = await run("holds_announced", {"transcript_json": english})
    assert out["result"] is False and "1 of 2" in out["explanation"], out
    assert (await run("holds_announced", {"transcript_json": hindi}))["applicable"] is False
    assert (await run("hold_etiquette", {"transcript_json": english}, "trigger_code"))["result"] is True
    assert (await run("hold_etiquette", {"transcript_json": hindi}, "trigger_code"))["result"] is False
    assert (await run("clarifying_questions", {"transcript_json": english}))["result"] == 1
    assert (await run("replied_in_same_script", {"transcript_json": hindi}))["result"] is False
    assert (await run("replied_in_same_script", {"transcript_json": english}))["result"] is True
    assert (await run("replied_in_same_script", {"transcript_json": []}))["applicable"] is False
    assert (await run("longest_wait", {"latency": {"turn_ms": [900, 7400]}}))["result"] == 7400


async def test_qa_score_reads_other_metrics_and_reweights():
    spec = library.find("qa_weighted_score")
    assert engine.depends_on_metrics(spec)
    results = {
        "acknowledged_the_caller": {"status": "ok", "passed": True},
        "hold_handled_properly": {"status": "ok", "passed": False},
        "escalation_decision": {"status": "error", "passed": None},
        "agent_always_responded": {"status": "ok", "passed": True},
    }
    out = await run_code(spec["code"], {"metrics": results})
    assert out["result"] == 71.4, out
    assert (await run_code(spec["code"], {"metrics": {}}))["applicable"] is False


def test_qa_score_weights_name_real_library_slugs():
    import re

    from app.seed import slugify

    slugs = {slugify(m["name"]) for m in library.builtin_library()}
    weights = re.findall(r"^\s+'([a-z0-9_]+)': \d+,$", library.find("qa_weighted_score")["code"], re.M)
    assert len(weights) >= 8 and not [w for w in weights if w not in slugs]


async def test_wait_rules_ignore_transfer_notices():
    spec = {m["builtin_key"]: m for m in library.library()}
    turns = _turns(("caller", "I want a person"), ("agent", "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."))
    assert (await run_code(spec["holds_announced"]["code"], {"transcript_json": turns}))["applicable"] is False
    assert (await run_code(spec["hold_etiquette"]["trigger_code"], {"transcript_json": turns}))["result"] is False


def test_rescoring_one_dependent_metric_sees_stored_results(client):
    """Re-scoring only the composite score must read the results already saved for the call."""
    client.post("/api/v1/metrics/library/install", json={"keys": ["agent_always_responded", "natural_end", "no_profanity", "qa_weighted_score"]})
    call = client.post("/api/v1/calls/add", data={"transcript": json.dumps([
        {"role": "agent", "content": "Hello, how can I help?"},
        {"role": "caller", "content": "What are your opening hours?"},
        {"role": "agent", "content": "We are open nine to five. Anything else I can help with?"},
        {"role": "caller", "content": "No, thank you, goodbye."},
        {"role": "agent", "content": "Thanks for calling, goodbye."},
    ])}).json()
    detail = wait_call(client, call["id"])
    listed = client.get("/api/v1/metrics").json()
    qa = next(m for m in (listed if isinstance(listed, list) else listed["items"]) if m.get("builtin_key") == "qa_weighted_score")
    def score(d):
        return next(s for s in d["scores"] if s["metric_id"] == qa["id"])
    assert score(detail)["status"] == "ok" and score(detail)["value"] == 100, score(detail)
    again = score(score_again(client, call["id"], metric_ids=[qa["id"]]))
    assert again["status"] == "ok" and again["value"] == 100, again
