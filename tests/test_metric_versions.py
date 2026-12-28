# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The metric routes no other test called: duplicate, the version list, restoring a version, and deleting a label.
Each answer is also checked against its declaration (tests/response_check.py)."""
import secrets

import pytest
from app.db import session_scope
from app.main import app
from app.models import CallLog, Score
from conftest import sign_in
from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Versions {secrets.token_hex(3)}")
        yield c


def _metric(client, **fields) -> dict:
    body = {"name": "Greets", "type": "custom_code", "code": "_result = True", "category": "Outcome", **fields}
    r = client.post("/api/v1/metrics", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_duplicate_is_a_new_metric_with_its_own_first_version(client):
    src = _metric(client, description="Says hello", eval_type="numeric", pass_condition={"op": ">=", "value": 3})
    client.patch(f"/api/v1/metrics/{src['id']}", json={"description": "Says hello first"})  # version 2 of the source
    copy = client.post(f"/api/v1/metrics/{src['id']}/duplicate")
    assert copy.status_code == 200, copy.text
    copy = copy.json()
    assert copy["id"] != src["id"] and copy["name"] == "Greets (copy)" and copy["slug"] != src["slug"]
    assert copy["version"] == 1 and copy["builtin_key"] is None
    assert copy["description"] == "Says hello first" and copy["pass_condition"] == {"op": ">=", "value": 3} and copy["pass_rule"]
    [only] = client.get(f"/api/v1/metrics/{copy['id']}/versions").json()
    assert only["version"] == 1 and only["note"] == "Copied from Greets" and only["snapshot"]["description"] == "Says hello first"
    assert client.post("/api/v1/metrics/999999/duplicate").status_code == 404


def test_duplicate_of_another_projects_metric_is_not_found(client):
    src = _metric(client)
    sign_in(client, f"Other {secrets.token_hex(3)}")
    assert client.post(f"/api/v1/metrics/{src['id']}/duplicate").status_code == 404
    assert client.get(f"/api/v1/metrics/{src['id']}/versions").status_code == 404
    assert client.post(f"/api/v1/metrics/{src['id']}/versions/1/restore").status_code == 404


def test_versions_list_newest_first_and_only_real_changes_make_one(client):
    m = _metric(client, note="First draft")
    client.patch(f"/api/v1/metrics/{m['id']}", json={"enabled": False})  # not part of what the metric measures: no version
    client.patch(f"/api/v1/metrics/{m['id']}", json={"description": "Two", "note": "Reworded"})
    client.patch(f"/api/v1/metrics/{m['id']}", json={"code": "_result = False"})
    versions = client.get(f"/api/v1/metrics/{m['id']}/versions").json()
    assert [(v["version"], v["note"]) for v in versions] == [(3, ""), (2, "Reworded"), (1, "First draft")]
    assert all(v["metric_id"] == m["id"] for v in versions)
    assert versions[0]["snapshot"]["code"] == "_result = False" and versions[2]["snapshot"]["description"] == ""


def test_restore_brings_an_old_version_back_as_a_new_one(client):
    m = _metric(client, description="One")
    client.patch(f"/api/v1/metrics/{m['id']}", json={"description": "Two", "code": "_result = False"})
    restored = client.post(f"/api/v1/metrics/{m['id']}/versions/1/restore")
    assert restored.status_code == 200, restored.text
    restored = restored.json()
    assert restored["description"] == "One" and restored["code"] == "_result = True" and restored["version"] == 3
    versions = client.get(f"/api/v1/metrics/{m['id']}/versions").json()
    assert [(v["version"], v["note"]) for v in versions] == [(3, "Restored version 1"), (2, ""), (1, "Created")]
    assert client.post(f"/api/v1/metrics/{m['id']}/versions/9/restore").status_code == 404


def test_restoring_an_old_pass_rule_recomputes_the_stored_verdicts(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    m = _metric(client, eval_type="numeric", pass_condition={"op": ">=", "value": 3})
    with session_scope() as db:
        call = CallLog(project_id=pid, external_id=f"v-{secrets.token_hex(3)}", status="completed", transcript=[])
        db.add(call)
        db.flush()
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m["id"], metric_name=m["name"], eval_type="numeric", status="ok", value=4, passed=True))
        call_id = call.id

    def passed() -> bool:
        with session_scope() as db:
            return db.query(Score).filter(Score.call_log_id == call_id).one().passed

    assert client.patch(f"/api/v1/metrics/{m['id']}", json={"pass_condition": {"op": ">=", "value": 5}}).status_code == 200
    assert passed() is False
    assert client.post(f"/api/v1/metrics/{m['id']}/versions/1/restore").status_code == 200
    assert passed() is True


def test_a_label_can_be_deleted_once(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    m = _metric(client)
    with session_scope() as db:
        call = CallLog(project_id=pid, external_id=f"fb-{secrets.token_hex(3)}", status="completed", transcript=[])
        db.add(call)
        db.flush()
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m["id"], metric_name=m["name"], eval_type="binary", status="ok", value=True, passed=True))
        call_id = call.id
    label = client.post("/api/v1/feedback", json={"metric_id": m["id"], "call_log_id": call_id, "agrees": False}).json()
    assert client.get(f"/api/v1/metrics/{m['id']}/feedback").json()["total"] == 1
    gone = client.delete(f"/api/v1/feedback/{label['id']}")
    assert gone.status_code == 200 and gone.json() == {"ok": True}
    assert client.get(f"/api/v1/metrics/{m['id']}/feedback").json()["total"] == 0
    assert client.delete(f"/api/v1/feedback/{label['id']}").status_code == 404


def test_another_projects_label_is_not_deletable(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    m = _metric(client)
    with session_scope() as db:
        call = CallLog(project_id=pid, external_id=f"fb-{secrets.token_hex(3)}", status="completed", transcript=[])
        db.add(call)
        db.flush()
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m["id"], metric_name=m["name"], eval_type="binary", status="ok", value=True, passed=True))
        call_id = call.id
    label = client.post("/api/v1/feedback", json={"metric_id": m["id"], "call_log_id": call_id, "agrees": True}).json()
    sign_in(client, f"Other {secrets.token_hex(3)}")
    assert client.delete(f"/api/v1/feedback/{label['id']}").status_code == 404
