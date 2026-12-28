# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A pass rule with an operator needs its value, and a label metric needs two different labels, on create and on save.
A metric stored before that still loads, runs, and can be renamed; library entries, copies and restores are unaffected."""
import secrets

import pytest
from app.db import session_scope
from app.eval import library as metric_library
from app.main import app
from app.models import Metric
from app.routers.metrics import _rule_and_labels_complete
from fastapi.testclient import TestClient
from sqlalchemy import JSON
from conftest import sign_in

BASE = {"type": "custom_code", "code": "_result = 1", "category": "Outcome"}


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Rule {secrets.token_hex(3)}")
        yield c


def make(client, **kw):
    return client.post("/api/v1/metrics", json={"name": f"M {secrets.token_hex(3)}", **BASE, **kw})


@pytest.mark.parametrize("rule", [
    {"op": ">=", "value": ""},
    {"op": ">=", "value": "  "},
    {"op": ">=", "value": None},
    {"op": "<", "value": ""},
    {"op": "in", "value": []},
    {"op": "not_in", "value": [""]},
    {"op": "==", "value": ""},
])
def test_a_rule_without_its_value_is_refused_naming_the_field(client, rule):
    r = make(client, eval_type="score", pass_condition=rule)
    assert r.status_code == 422, r.text
    assert "pass_condition" in r.json()["detail"]


@pytest.mark.parametrize("rule", [{"op": ">=", "value": 0}, {"op": "==", "value": False}, {"op": "in", "value": ["a", "b"]}, {}, None])
def test_zero_false_and_no_rule_are_values_and_choices(client, rule):
    assert make(client, eval_type="numeric", pass_condition=rule).status_code == 200


@pytest.mark.parametrize("eval_type", ["binary", "score", "numeric", "enum"])
def test_no_rule_is_valid_for_every_value_type_on_create_and_update(client, eval_type):
    labels = {"enum_values": ["a", "b"]} if eval_type == "enum" else {}
    for gone in ({"pass_condition": {}}, {"pass_condition": None}, {}):
        made = make(client, eval_type=eval_type, **labels, **gone)
        assert made.status_code == 200, (gone, made.text)
        assert made.json()["pass_condition"] == {}
        mid = made.json()["id"]
        for update in ({"pass_condition": {}}, {"pass_condition": None}, {"name": "Renamed"}):
            assert client.patch(f"/api/v1/metrics/{mid}", json=update).status_code == 200, update
        assert client.get(f"/api/v1/metrics/{mid}").json()["pass_condition"] == {}


@pytest.mark.parametrize("rule", [{"value": 3}, {"value": "a"}, {"op": "", "value": 3}, {"op": "is at least", "value": 3}])
def test_a_value_with_no_comparison_is_refused_naming_the_field(client, rule):
    r = make(client, eval_type="score", pass_condition=rule)
    assert r.status_code == 422, r.text
    assert "pass_condition" in r.json()["detail"]
    mid = make(client, eval_type="score").json()["id"]
    assert client.patch(f"/api/v1/metrics/{mid}", json={"pass_condition": rule}).status_code == 422


@pytest.mark.parametrize("labels", [[], ["resolved"], ["a", "a"], ["a", " a "], ["a", ""], [" "]])
def test_fewer_than_two_different_labels_is_refused_naming_the_field(client, labels):
    r = make(client, eval_type="enum", enum_values=labels)
    assert r.status_code == 422, r.text
    assert "enum_values" in r.json()["detail"]


def test_three_labels_save(client):
    r = make(client, eval_type="enum", enum_values=["resolved", "escalated", "abandoned"], pass_condition={"op": "==", "value": "resolved"})
    assert r.status_code == 200, r.text
    assert r.json()["enum_values"] == ["resolved", "escalated", "abandoned"]


def test_a_save_that_empties_the_rule_value_or_the_labels_is_refused(client):
    mid = make(client, eval_type="enum", enum_values=["a", "b"], pass_condition={"op": "==", "value": "a"}).json()["id"]
    assert client.patch(f"/api/v1/metrics/{mid}", json={"pass_condition": {"op": "==", "value": ""}}).status_code == 422
    assert client.patch(f"/api/v1/metrics/{mid}", json={"enum_values": ["a"]}).status_code == 422
    assert client.patch(f"/api/v1/metrics/{mid}", json={"eval_type": "binary", "pass_condition": {}}).status_code == 200
    assert client.patch(f"/api/v1/metrics/{mid}", json={"eval_type": "enum", "enum_values": ["a"]}).status_code == 422


def test_a_metric_stored_that_way_still_loads_runs_and_is_renamed(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    tag = secrets.token_hex(3)
    with session_scope() as db:
        old = Metric(project_id=pid, name=f"Old {tag}", slug=f"old_{tag}", type="custom_code", code="_result = 'a'", eval_type="enum",
                     enum_values=["only"], pass_condition={"op": "==", "value": ""})
        db.add(old)
        db.flush()
        mid = old.id
    got = client.get(f"/api/v1/metrics/{mid}")
    assert got.status_code == 200 and got.json()["enum_values"] == ["only"]
    # the editor sends the whole definition back, unchanged but for the name
    whole = {k: got.json()[k] for k in ("description", "type", "eval_type", "enum_values", "code", "trigger", "pass_condition", "category", "enabled")}
    r = client.patch(f"/api/v1/metrics/{mid}", json={**whole, "name": "Renamed", "base_updated_at": got.json()["updated_at"]})
    assert r.status_code == 200, r.text
    assert r.json()["name"] == "Renamed" and r.json()["pass_condition"] == {"op": "==", "value": ""}
    assert client.patch(f"/api/v1/metrics/{mid}", json={"enabled": False}).status_code == 200
    assert client.post(f"/api/v1/metrics/{mid}/duplicate").status_code == 200  # a copy of one stored that way is not checked either
    assert client.patch(f"/api/v1/metrics/{mid}", json={"enum_values": ["only", "only"]}).status_code == 422  # changing the labels is


def test_every_library_entry_passes_the_checks_and_installs_copies_and_restores(client):
    for spec in metric_library.library():
        _rule_and_labels_complete(Metric(**metric_library.metric_fields(spec)))
    keys = [s["builtin_key"] for s in metric_library.library()]
    got = client.post("/api/v1/metrics/library/install", json={"keys": keys})
    assert got.status_code == 200, got.text
    assert got.json()["installed"]  # the starters a new project has are skipped; the rest of the library is installed
    for m in got.json()["installed"]:
        assert client.post(f"/api/v1/metrics/{m['id']}/versions/1/restore").status_code == 200
    for m in client.get("/api/v1/metrics").json():  # the starters, the installed ones, all of them
        copy = client.post(f"/api/v1/metrics/{m['id']}/duplicate")
        assert copy.status_code == 200, copy.text
        assert client.patch(f"/api/v1/metrics/{m['id']}", json={"name": m["name"] + " 2"}).status_code == 200


def test_a_metric_stored_with_a_null_rule_answers_as_no_rule(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    tag = secrets.token_hex(3)
    with session_scope() as db:
        old = Metric(project_id=pid, name=f"Null {tag}", slug=f"null_{tag}", type="custom_code", code="_result = True", eval_type="binary", pass_condition=JSON.NULL)
        db.add(old)
        db.flush()
        mid = old.id
    got = client.get(f"/api/v1/metrics/{mid}")
    assert got.status_code == 200, got.text
    assert got.json()["pass_condition"] == {}
    listed = client.get("/api/v1/metrics")
    assert listed.status_code == 200, listed.text
    assert next(m for m in listed.json() if m["id"] == mid)["pass_condition"] == {}
    assert client.patch(f"/api/v1/metrics/{mid}", json={"name": "Renamed"}).status_code == 200


def test_switching_off_a_metric_stored_with_a_null_rule_makes_no_version(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    tag = secrets.token_hex(3)
    with session_scope() as db:
        old = Metric(project_id=pid, name=f"Off {tag}", slug=f"off_{tag}", type="custom_code", code="_result = True", eval_type="binary", pass_condition=JSON.NULL)
        db.add(old)
        db.flush()
        mid = old.id
    off = client.patch(f"/api/v1/metrics/{mid}", json={"enabled": False})
    assert off.status_code == 200, off.text
    assert off.json()["version"] == 1  # the on/off switch is not a new version of what the metric measures
    assert len(client.get(f"/api/v1/metrics/{mid}/versions").json()) <= 1
