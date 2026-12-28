# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Track 6a, the server half: the metric API refuses a metric that cannot be scored, and keeps working for the
metrics that were already saved that way. Black box: HTTP only, plus rows inserted straight into the table to stand
for metrics saved before the check existed. All data is synthetic.

The contract (research/ui-audit/build/tracks/6-metrics.md, 6a):
- an unfinished pass rule cannot be saved: 422, naming the field. Ruling, 26 Dec: having no pass rule (`{}`, null or no
  `pass_condition` at all) is allowed for every value type: yes/no and score metrics then use their default rule, number
  and label metrics are Informational and never pass or fail a conversation;
- fewer than two different labels cannot be saved on a label (enum) metric: 422, naming the field;
- metrics already stored that way still load, run and can be renamed.

Readings taken where the contract prints no field name or status (see the QA report):
- "a 422 naming the field" means the answer text mentions `pass_condition` / the pass rule / the pass score, or
  `enum_values` / the labels;
- a body that carries the field is what is checked: a PATCH that leaves pass_condition and enum_values out (a rename)
  is never refused for what is stored;
- an unfinished rule is one with a comparison and a blank value ("", only spaces, null or an empty list), or a value
  with no comparison, or a comparison with no value; 0 and false are real values and stay accepted."""
import json
import secrets
import time
from pathlib import Path

import pytest
from background import worker  # noqa: F401
from app.db import session_scope
from app.main import app
from app.models import Metric
from conftest import sign_in
from fastapi.testclient import TestClient

FIXTURE = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "observe_call_log.json").read_text())
PASS_WORDS = ("pass_condition", "pass condition", "pass rule", "pass_rule", "pass score", "pass_score", "pass value", "pass_value")
LABEL_WORDS = ("enum_values", "label")
GOOD_RULE = {"score": {"op": ">=", "value": 3}, "numeric": {"op": "<=", "value": 100}, "enum": {"op": "in", "value": ["a"]}, "binary": {"op": "==", "value": True}}

# What was saved before the checks existed: (fields as stored, the value its code returns when it runs)
STORED_BAD = {
    "one_nonsense_label": ({"eval_type": "enum", "enum_values": ["resolved, escalated, abandoned"], "pass_condition": {}}, "resolved, escalated, abandoned"),
    "blank_pass_score": ({"eval_type": "score", "enum_values": [], "pass_condition": {"op": ">=", "value": ""}}, 4),
    "empty_pass_rule": ({"eval_type": "numeric", "enum_values": [], "pass_condition": {}}, 7),
    "blank_label_rule": ({"eval_type": "enum", "enum_values": ["a", "b"], "pass_condition": {"op": "==", "value": ""}}, "a"),
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"QA6a {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def body(**over) -> dict:
    """A metric that saves today, a judge with a category given so that nothing asks a model to sort it."""
    return {"name": f"qa6a {secrets.token_hex(4)}", "type": "llm_judge", "eval_type": "binary", "prompt": "Pass if the agent is kind.",
            "category": "QA 6a", "pass_condition": {"op": "==", "value": True}, **over}


def make(client, **over) -> dict:
    r = client.post("/api/v1/metrics", json=body(**over))
    assert r.status_code == 200, r.text
    return r.json()


def names(client) -> set[str]:
    return {m["name"] for m in client.get("/api/v1/metrics").json()}


def refused(r, *words: str) -> None:
    assert r.status_code == 422, f"expected 422, got {r.status_code}: {r.text}"
    assert any(w in r.text.lower() for w in words), f"the 422 should name the field (one of {words}): {r.text}"


def store(client, tag: str, fields: dict, result) -> dict:
    """A metric row as an older version of the app saved it: written to the table, past the API's checks."""
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    slug = f"qa6a_{tag}_{secrets.token_hex(3)}"
    with session_scope() as db:
        m = Metric(project_id=pid, name=f"qa6a stored {tag} {secrets.token_hex(2)}", slug=slug, type="custom_code", code=f"_result = {result!r}\n",
                   category="QA 6a", enabled=True, **fields)
        db.add(m)
        db.flush()
        mid = m.id
    r = client.get(f"/api/v1/metrics/{mid}")
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="module")
def bad(client) -> dict[str, dict]:
    return {tag: store(client, tag, fields, result) for tag, (fields, result) in STORED_BAD.items()}


def test_comma_separated_labels_are_saved_as_separate_labels(client):
    made = make(client, eval_type="enum", enum_values=["resolved", "escalated", "abandoned"], pass_condition={"op": "in", "value": ["resolved"]})
    assert made["enum_values"] == ["resolved", "escalated", "abandoned"]
    assert client.get(f"/api/v1/metrics/{made['id']}").json()["enum_values"] == ["resolved", "escalated", "abandoned"]
    edited = client.patch(f"/api/v1/metrics/{made['id']}", json={"enum_values": ["resolved", "escalated"], "pass_condition": {"op": "in", "value": ["resolved"]}})
    assert edited.status_code == 200, edited.text
    assert edited.json()["enum_values"] == ["resolved", "escalated"]


@pytest.mark.parametrize("labels", [[], ["resolved"], ["resolved", "resolved"], ["resolved, escalated, abandoned"]], ids=["none", "one", "twice_the_same", "one_comma_string"])
def test_create_refuses_fewer_than_two_different_labels(client, labels):
    name = f"qa6a labels {secrets.token_hex(4)}"
    r = client.post("/api/v1/metrics", json=body(name=name, eval_type="enum", enum_values=labels, pass_condition={"op": "in", "value": ["resolved"]}))
    refused(r, *LABEL_WORDS)
    assert name not in names(client)


@pytest.mark.parametrize("labels", [[], ["resolved"], ["resolved", "resolved"]], ids=["none", "one", "twice_the_same"])
def test_update_refuses_fewer_than_two_different_labels_and_changes_nothing(client, labels):
    made = make(client, eval_type="enum", enum_values=["resolved", "escalated"], pass_condition={"op": "in", "value": ["resolved"]})
    r = client.patch(f"/api/v1/metrics/{made['id']}", json={"enum_values": labels})  # eval_type is not in the body: the stored one decides
    refused(r, *LABEL_WORDS)
    after = client.get(f"/api/v1/metrics/{made['id']}").json()
    assert after["enum_values"] == ["resolved", "escalated"] and after["version"] == made["version"]


def test_switching_a_metric_to_labels_with_one_label_is_refused(client):
    made = make(client)
    refused(client.patch(f"/api/v1/metrics/{made['id']}", json={"eval_type": "enum", "enum_values": ["only"], "pass_condition": {"op": "in", "value": ["only"]}}), *LABEL_WORDS)
    assert client.get(f"/api/v1/metrics/{made['id']}").json()["eval_type"] == "binary"


@pytest.mark.parametrize("eval_type", ["binary", "score", "numeric"])
def test_metrics_without_labels_are_not_asked_for_labels(client, eval_type):
    made = make(client, eval_type=eval_type, enum_values=[], pass_condition=GOOD_RULE[eval_type])
    assert made["enum_values"] == []


@pytest.mark.parametrize("eval_type", ["score", "numeric"])
@pytest.mark.parametrize("value", ["", "   ", None], ids=["empty_string", "spaces", "null"])
def test_create_refuses_a_blank_pass_score(client, eval_type, value):
    name = f"qa6a blank {secrets.token_hex(4)}"
    refused(client.post("/api/v1/metrics", json=body(name=name, eval_type=eval_type, pass_condition={"op": ">=", "value": value})), *PASS_WORDS)
    assert name not in names(client)


@pytest.mark.parametrize("rule", [{"op": "==", "value": ""}, {"op": "in", "value": []}], ids=["empty_label", "no_labels_listed"])
def test_create_refuses_a_blank_pass_label_on_a_label_metric(client, rule):
    refused(client.post("/api/v1/metrics", json=body(eval_type="enum", enum_values=["a", "b"], pass_condition=rule)), *PASS_WORDS)


MEANING = {"binary": "== True", "score": ">= 3", "numeric": "informational", "enum": "informational"}


@pytest.fixture()
def alone():
    """A project of its own, for a request whose answer is not what the declared routes describe on main (a null rule)
    and would then break every list of the shared project."""
    with TestClient(app) as c:
        sign_in(c, f"QA6a alone {secrets.token_hex(3)}")
        yield c


def without_rule(**over) -> dict:
    b = body(**over)
    del b["pass_condition"]
    return b


@pytest.mark.parametrize("eval_type", ["binary", "score", "numeric", "enum"])
@pytest.mark.parametrize("how", ["empty_object", "omitted"])
def test_create_accepts_no_pass_rule_and_it_means_the_default_or_informational(client, eval_type, how):
    labels = ["a", "b"] if eval_type == "enum" else []
    send = body(eval_type=eval_type, enum_values=labels, pass_condition={}) if how == "empty_object" else without_rule(eval_type=eval_type, enum_values=labels)
    r = client.post("/api/v1/metrics", json=send)
    assert r.status_code == 200, r.text
    assert r.json()["pass_rule"] == MEANING[eval_type]
    assert client.get(f"/api/v1/metrics/{r.json()['id']}").json()["pass_rule"] == MEANING[eval_type]


@pytest.mark.parametrize("eval_type", ["binary", "score", "numeric", "enum"])
def test_create_accepts_a_null_pass_rule_as_no_rule(alone, eval_type):
    r = alone.post("/api/v1/metrics", json=body(eval_type=eval_type, enum_values=["a", "b"] if eval_type == "enum" else [], pass_condition=None))
    assert r.status_code == 200, r.text
    assert r.json()["pass_rule"] == MEANING[eval_type]


@pytest.mark.parametrize("eval_type, rule", [("score", {"op": ">=", "value": 4}), ("numeric", {"op": "<=", "value": 9}), ("enum", {"op": "in", "value": ["a"]}), ("binary", {"op": "==", "value": False})])
def test_update_to_no_rule_is_accepted_and_goes_back_to_the_default_or_informational(client, eval_type, rule):
    made = make(client, eval_type=eval_type, enum_values=["a", "b"] if eval_type == "enum" else [], pass_condition=rule)
    r = client.patch(f"/api/v1/metrics/{made['id']}", json={"pass_condition": {}})  # eval_type is not in the body
    assert r.status_code == 200, r.text
    assert r.json()["pass_rule"] == MEANING[eval_type]
    assert client.get(f"/api/v1/metrics/{made['id']}").json()["pass_rule"] == MEANING[eval_type]


def test_update_to_a_null_rule_is_accepted_as_no_rule(alone):
    made = make(alone, eval_type="numeric", pass_condition={"op": "<=", "value": 9})
    r = alone.patch(f"/api/v1/metrics/{made['id']}", json={"pass_condition": None})
    assert r.status_code == 200, r.text
    assert r.json()["pass_rule"] == "informational"


@pytest.mark.parametrize("eval_type", ["numeric", "enum"])
def test_a_metric_with_no_rule_is_informational_and_never_fails_a_conversation(client, eval_type):
    labels = ["a", "b"] if eval_type == "enum" else []
    result = "b" if eval_type == "enum" else -1000
    agent = client.post("/api/v1/agents", json={"name": f"qa6a informational {secrets.token_hex(3)}"}).json()
    made = make(client, type="custom_code", code=f"_result = {result!r}\n", eval_type=eval_type, enum_values=labels,
                pass_condition={}, agent_id=agent["id"])
    assert made["pass_rule"] == "informational"
    assert client.put(f"/api/v1/agents/{agent['id']}/metrics-scope", json={"own_only": True}).status_code == 200
    key = client.post("/api/v1/api-keys", json={"name": "qa6a informational"}).json()["key"]
    call = finished(client, observe(client, key, f"qa6a-info-{secrets.token_hex(4)}", agent=agent["id"]))
    scores = [x for x in call["scores"] if x["metric_name"] == made["name"]]
    assert len(scores) == 1 and scores[0]["status"] == "ok" and scores[0]["passed"] is None, scores
    assert call["success"] is not False


@pytest.mark.parametrize("rule", [{"value": 3}, {"op": ">="}, {"op": "", "value": 3}], ids=["value_without_comparison", "comparison_without_value", "blank_comparison"])
def test_create_refuses_a_value_with_no_comparison_or_a_comparison_with_no_value(client, rule):
    refused(client.post("/api/v1/metrics", json=body(eval_type="score", pass_condition=rule)), *PASS_WORDS)


@pytest.mark.parametrize("rule", [{"op": ">=", "value": ""}, {"op": ">=", "value": None}, {"value": 3}], ids=["empty_score", "null_score", "value_without_comparison"])
def test_update_refuses_an_unfinished_rule_and_changes_nothing(client, rule):
    made = make(client, eval_type="score", pass_condition={"op": ">=", "value": 4})
    refused(client.patch(f"/api/v1/metrics/{made['id']}", json={"pass_condition": rule}), *PASS_WORDS)  # eval_type is not in the body
    after = client.get(f"/api/v1/metrics/{made['id']}").json()
    assert after["pass_condition"] == {"op": ">=", "value": 4} and after["version"] == made["version"]


@pytest.mark.parametrize("eval_type, rule", [
    ("score", {"op": ">=", "value": 0}),
    ("numeric", {"op": "<=", "value": 0}),
    ("numeric", {"op": ">", "value": -1.5}),
    ("binary", {"op": "==", "value": False}),
    ("enum", {"op": "in", "value": ["a", "b"]}),
])
def test_zero_false_and_real_values_are_accepted_as_they_are(client, eval_type, rule):
    made = make(client, eval_type=eval_type, enum_values=["a", "b"] if eval_type == "enum" else [], pass_condition=rule)
    assert made["pass_condition"] == rule
    assert client.get(f"/api/v1/metrics/{made['id']}").json()["pass_condition"] == rule


def test_a_valid_edit_still_saves_and_a_rename_leaves_the_rest_alone(client):
    made = make(client, eval_type="score", pass_condition={"op": ">=", "value": 4})
    edited = client.patch(f"/api/v1/metrics/{made['id']}", json={"pass_condition": {"op": ">=", "value": 2}})
    assert edited.status_code == 200 and edited.json()["pass_condition"] == {"op": ">=", "value": 2}
    renamed = client.patch(f"/api/v1/metrics/{made['id']}", json={"name": "qa6a renamed"})
    assert renamed.status_code == 200 and renamed.json()["name"] == "qa6a renamed" and renamed.json()["pass_condition"] == {"op": ">=", "value": 2}


@pytest.mark.parametrize("tag", list(STORED_BAD))
def test_a_metric_saved_in_a_bad_state_still_loads_and_is_listed(client, bad, tag):
    stored = bad[tag]
    fields = STORED_BAD[tag][0]
    for key, value in fields.items():
        assert stored[key] == value, key
    assert "pass_rule" in stored
    listed = {m["id"]: m for m in client.get("/api/v1/metrics").json()}
    assert stored["id"] in listed and listed[stored["id"]]["pass_condition"] == fields["pass_condition"]


@pytest.mark.parametrize("tag", list(STORED_BAD))
def test_a_metric_saved_in_a_bad_state_can_be_renamed_and_nothing_else_changes(client, bad, tag):
    stored = bad[tag]
    r = client.patch(f"/api/v1/metrics/{stored['id']}", json={"name": f"{stored['name']} renamed"})
    assert r.status_code == 200, r.text
    after = client.get(f"/api/v1/metrics/{stored['id']}").json()
    assert after["name"] == f"{stored['name']} renamed"
    for key in ("eval_type", "enum_values", "pass_condition", "prompt", "code"):
        assert after[key] == stored[key], key
    # the way the editor sends a rename: with the time it loaded the metric, and a note
    again = client.patch(f"/api/v1/metrics/{stored['id']}", json={"name": stored["name"], "note": "renamed back", "base_updated_at": after["updated_at"]})
    assert again.status_code == 200, again.text
    assert again.json()["name"] == stored["name"]


@pytest.mark.parametrize("tag", list(STORED_BAD))
def test_a_metric_saved_in_a_bad_state_can_be_switched_off_and_on(client, bad, tag):
    mid = bad[tag]["id"]
    assert client.patch(f"/api/v1/metrics/{mid}", json={"enabled": False}).status_code == 200
    assert client.patch(f"/api/v1/metrics/{mid}", json={"enabled": True}).status_code == 200


def test_a_metric_saved_in_a_bad_state_can_be_repaired(client):
    stored = store(client, "repair_labels", *STORED_BAD["one_nonsense_label"])
    fixed = client.patch(f"/api/v1/metrics/{stored['id']}", json={"enum_values": ["resolved", "escalated", "abandoned"], "pass_condition": {"op": "in", "value": ["resolved"]}})
    assert fixed.status_code == 200, fixed.text
    assert fixed.json()["enum_values"] == ["resolved", "escalated", "abandoned"]
    blank = store(client, "repair_score", *STORED_BAD["blank_pass_score"])
    fixed = client.patch(f"/api/v1/metrics/{blank['id']}", json={"pass_condition": {"op": ">=", "value": 3}})
    assert fixed.status_code == 200 and fixed.json()["pass_condition"] == {"op": ">=", "value": 3}


def observe(client, key: str, call_id: str, **extra) -> int:
    payload = {"transcript_type": "generic", **{k: FIXTURE[k] for k in ("call_ended_reason", "customer_number", "timestamp", "metadata", "transcript_json")}, "call_id": call_id, **extra}
    r = client.post("/observability/v1/observe/", json=payload, headers={"X-API-Key": key, "Authorization": ""})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def finished(client, cid: int) -> dict:
    for _ in range(80):
        call = client.get(f"/api/v1/calls/{cid}").json()
        if call["status"] in ("completed", "failed"):
            return call
        time.sleep(0.25)
    raise AssertionError("the conversation was never scored")


def test_metrics_saved_in_a_bad_state_still_run_on_a_conversation(client):
    fresh = {tag: store(client, f"run_{tag}", fields, result) for tag, (fields, result) in STORED_BAD.items()}
    key = client.post("/api/v1/api-keys", json={"name": "qa6a"}).json()["key"]
    cid = observe(client, key, f"qa6a-{secrets.token_hex(4)}")
    call = finished(client, cid)
    scored = {s["metric_name"]: s for s in call["scores"]}
    for tag, stored in fresh.items():
        assert stored["name"] in scored, f"{tag} did not run"
        assert scored[stored["name"]]["status"] == "ok", (tag, scored[stored["name"]])
        assert scored[stored["name"]]["value"] == STORED_BAD[tag][1], tag


@pytest.mark.parametrize("tag", list(STORED_BAD))
def test_metrics_saved_in_a_bad_state_still_run_in_try_it(client, bad, tag):
    key = client.post("/api/v1/api-keys", json={"name": "qa6a preview"}).json()["key"]
    cid = observe(client, key, f"qa6a-preview-{secrets.token_hex(4)}")
    finished(client, cid)
    r = client.post("/api/v1/metrics/preview", json={"metric_id": bad[tag]["id"], "call_ids": [cid]})
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert len(results) == 1 and results[0]["status"] == "ok", results
    assert results[0]["value"] == STORED_BAD[tag][1]
    assert client.get(f"/api/v1/metrics/{bad[tag]['id']}").json()["pass_condition"] == STORED_BAD[tag][0]["pass_condition"]  # running repaired nothing


def test_switching_off_a_metric_stored_with_a_null_rule_makes_no_new_version(alone):
    pid = alone.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        m = Metric(project_id=pid, name=f"qa6a null rule {secrets.token_hex(2)}", slug=f"qa6a_null_{secrets.token_hex(3)}", type="custom_code", code="_result = 4\n",
                   eval_type="score", enum_values=[], pass_condition=None, category="QA 6a", enabled=True)
        db.add(m)
        db.flush()
        mid, before = m.id, m.version
    for change in ({"enabled": False}, {"enabled": True}):
        r = alone.patch(f"/api/v1/metrics/{mid}", json=change)
        assert r.status_code == 200, r.text
        assert r.json()["version"] == before, "a save that changes nothing about what the metric measures is not a new version"
    assert all(v["version"] <= before for v in alone.get(f"/api/v1/metrics/{mid}/versions").json())
