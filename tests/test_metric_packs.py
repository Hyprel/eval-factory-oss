# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Metric packs (contract §10): carried to another project, all or nothing, and never over a metric it has."""
import pytest
from conftest import sign_in
from fastapi.testclient import TestClient

from app.eval import packs
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        yield c


def project(client, name):
    sign_in(client, name)
    return client


def make(c, **body):
    r = c.post("/api/v1/metrics", json={"category": "Outcome", **body})
    assert r.status_code == 200, r.text
    return r.json()


def upload(c, text):
    return c.post("/api/v1/metrics/import", files={"file": ("pack.yaml", text.encode(), "application/yaml")})


def pack(*entries):
    return packs.dump(list(entries))


def test_a_pack_carries_metrics_to_another_project_switched_off(client):
    c = project(client, "Pack source")
    a = make(c, name="Greets first", type="llm_judge", eval_type="binary", prompt="Did the agent greet?\nPass only if it did.", model={"provider": "openai", "model": "x"})
    b = make(c, name="Greeted and short", type="custom_code", eval_type="binary",
             code="_result = bool(data['metrics']['greets_first']['value'])", pass_condition={"op": "==", "value": True})
    out = c.get(f"/api/v1/metrics/export?ids={a['id']},{b['id']}")
    assert out.status_code == 200 and out.text.split("\n")[0] == "format: hyprel.metric-pack/1"
    assert "openai" not in out.text and "\nrole" not in out.text and " id:" not in out.text
    assert c.get("/api/v1/metrics/export").text.count("- name:") >= 2

    other = project(client, "Pack target")
    r = upload(other, out.text)
    assert r.status_code == 200, r.text
    made = r.json()["installed"]
    assert [(m["name"], m["enabled"], m["agent_id"], m["model"]) for m in made] == [("Greets first", False, None, {}), ("Greeted and short", False, None, {})]
    assert made[0]["prompt"] == a["prompt"] and made[1]["code"] == b["code"] and made[1]["pass_condition"] == b["pass_condition"]
    assert other.get(f"/api/v1/metrics/export?ids={a['id']}").status_code == 404  # another project's id


def test_a_taken_slug_gets_a_suffix_and_the_packs_own_readers_follow_it(client):
    c = project(client, "Pack suffix")
    mine = make(c, name="Base", type="llm_judge", prompt="Mine.")
    r = upload(c, pack({"name": "Base", "type": "llm_judge", "prompt": "Theirs."},
                       {"name": "Reader", "type": "llm_judge", "prompt": "Given {{metrics.base.value}}, was it right?"}))
    assert r.status_code == 200, r.text
    base, reader = r.json()["installed"]
    assert base["slug"] == "base_2" and "{{metrics.base_2.value}}" in reader["prompt"]
    assert c.get(f"/api/v1/metrics/{mine['id']}").json()["prompt"] == "Mine."


@pytest.mark.parametrize("text,says", [
    (pack(*[{"name": f"m{i}", "type": "llm_judge", "prompt": "p"} for i in range(201)]), "at most 200"),
    (pack({"name": "ok", "type": "llm_judge", "prompt": "p"}) + "- name: bad\n  type: llm_judge\n  prompt: p\n  agent_id: 3\n", "agent_id"),
    ("format: hyprel.metric-pack/1\nmetrics:\n- name: x\n  prompt: !!python/object/apply:os.system [id]\n", "not readable YAML"),
    ("metrics: []\n", "first line"),
    (pack({"name": "ok", "type": "llm_judge", "prompt": "p"}, {"name": "No prompt", "type": "llm_judge"}), "judge prompt"),
    (pack({"name": "ok", "type": "llm_judge", "prompt": "p"}, {"name": "Broken", "type": "custom_code", "code": "def ("}), "Broken"),
    (pack({"name": "A", "type": "llm_judge", "prompt": "p"}, {"name": "B", "type": "llm_judge", "prompt": "{{metrics.a.value}}"},
          {"name": "C", "type": "llm_judge", "prompt": "{{metrics.b.value}}"}), "reads"),
])
def test_one_bad_entry_means_nothing_is_made(client, text, says):
    c = project(client, "Pack refusals")
    before = c.get("/api/v1/metrics").json()
    r = upload(c, text)
    assert r.status_code == 422 and says in r.json()["detail"], r.text
    assert c.get("/api/v1/metrics").json() == before


def test_a_viewer_may_export_and_may_not_import(client):
    c = project(client, "Pack viewer")
    make(c, name="One", type="llm_judge", prompt="p")
    sign_in(c, "Pack viewer", role="viewer")
    assert c.get("/api/v1/metrics/export").status_code == 200
    assert upload(c, pack({"name": "Two", "type": "llm_judge", "prompt": "p"})).status_code == 403
    sign_in(c)


def test_a_third_wave_is_refused_and_a_metric_that_is_read_cannot_be_deleted(client):
    c = project(client, "Waves")
    a = make(c, name="First", type="llm_judge", prompt="p")
    b = make(c, name="Second", type="llm_judge", prompt="{{metrics.first.value}}")
    third = c.post("/api/v1/metrics", json={"name": "Third", "type": "llm_judge", "prompt": "{{metrics.second.value}}"})
    assert third.status_code == 422 and '"Third" reads "Second" reads "First"' in third.json()["detail"]
    circle = c.patch(f"/api/v1/metrics/{a['id']}", json={"prompt": "{{metrics.second.value}}"})
    assert circle.status_code == 422 and "circle" in circle.json()["detail"]
    assert c.get(f"/api/v1/metrics/{a['id']}").json()["prompt"] == "p"
    held = c.delete(f"/api/v1/metrics/{a['id']}")
    assert held.status_code == 409 and "Second" in held.json()["detail"]
    assert c.delete(f"/api/v1/metrics/{b['id']}").status_code == 200 and c.delete(f"/api/v1/metrics/{a['id']}").status_code == 200


@pytest.mark.parametrize("field,says", [
    ({"name": "1st amount", "type": "number", "description": "The amount."}, "starts with a letter"),
    ({"name": "amount", "type": "number"}, "say what it is"),
    ({"name": "channel", "type": "enum", "description": "How."}, "needs its values"),
], ids=["name", "description", "enum"])
def test_the_editors_save_refuses_a_field_the_judge_cannot_be_asked_for(client, field, says):
    c = project(client, f"Pack fields {field['name']}")
    metric = {"name": "Amount agreed", "type": "extract_code", "eval_type": "binary", "category": "Outcome", "code": "_result = True"}
    refused = c.post("/api/v1/metrics", json={**metric, "extraction": [field]})
    assert refused.status_code == 422 and says in refused.text, refused.text
    saved = make(c, **metric, extraction=[{"name": "amount", "type": "number", "description": "The amount."}])
    changed = c.patch(f"/api/v1/metrics/{saved['id']}", json={"extraction": [field]})
    assert changed.status_code == 422 and says in changed.text, changed.text


def test_a_renamed_metric_keeps_the_metrics_that_read_it(client):
    c = project(client, "Pack renamed")
    base = make(c, name="Greets", type="llm_judge", prompt="Did the agent greet?")
    assert c.patch(f"/api/v1/metrics/{base['id']}", json={"name": "Says hello"}).json()["slug"] == "greets"
    reader = make(c, name="Reader", type="custom_code", eval_type="binary", code="_result = call.metric('greets').passed")
    exported = c.get(f"/api/v1/metrics/export?ids={base['id']},{reader['id']}").text

    other = project(client, "Pack renamed target")
    r = upload(other, exported)
    assert r.status_code == 200, r.text
    assert [m["slug"] for m in r.json()["installed"]] == ["greets", "reader"]
    again = upload(other, exported)  # both names are taken now
    assert again.status_code == 200, again.text
    taken, follows = again.json()["installed"]
    assert taken["slug"] == "greets_2" and "call.metric('greets_2')" in follows["code"]


@pytest.mark.parametrize("entry", [
    {"name": "x", "prompt": "p", "pass_condition": {"op": "==", "value": float("nan")}},
    {"name": "x", "prompt": "p", "pass_condition": {"op": ">=", "value": ""}},
    {"name": "x", "prompt": "p", "description": "a\x00b"},
    {"name": "x", "prompt": "p", "eval_type": "enum", "enum_values": ["one"]},
    {"name": "x", "type": "custom_code", "code": "_result = " + "(" * 500 + "1" + ")" * 500},
], ids=["not a number", "no pass score", "a zero byte", "one label", "code too deep"])
def test_a_bad_value_in_a_pack_is_a_422(client, entry):
    c = project(client, "Pack bad values")
    r = upload(c, pack(entry))
    assert r.status_code == 422, f"{r.status_code}: {r.text[:300]}"
