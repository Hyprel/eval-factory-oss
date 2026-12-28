# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""a label keeps who gave it and when; a new label by the same person keeps the replaced one in its history."""
import secrets

import pytest
from app.db import session_scope
from app.main import app
from app.models import CallLog, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _scored(client) -> tuple[int, int]:
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    tag = secrets.token_hex(3)
    with session_scope() as db:
        m = Metric(project_id=pid, name=f"Rev {tag}", slug=f"rev_{tag}", type="llm_judge", eval_type="binary", prompt="Helpful?")
        db.add(m)
        db.flush()
        call = CallLog(project_id=pid, external_id=f"rev-{tag}", status="completed", transcript=[])
        db.add(call)
        db.flush()
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m.id, metric_name=m.name, eval_type="binary", status="ok", value=True, passed=True))
        return m.id, call.id


def test_label_keeps_reviewer_time_and_history(client):
    org = f"Reviewers {secrets.token_hex(3)}"
    sign_in(client, org, email="asha@example.test", name="Asha Rao")
    mid, cid = _scored(client)
    first = client.post("/api/v1/feedback", json={"metric_id": mid, "call_log_id": cid, "agrees": True, "comment": "fine"}).json()
    assert first["reviewer"] == "Asha Rao" and first["reviewer_email"] == "asha@example.test"
    assert first["updated_at"] and first["history"] == []

    sign_in(client, org, email="ravi@example.test", name="")  # no display name: the email stands in
    second = client.post("/api/v1/feedback", json={"metric_id": mid, "call_log_id": cid, "agrees": False, "comment": "it did not help"}).json()
    assert second["reviewer"] == "ravi@example.test" and second["agrees"] is False
    assert second["id"] != first["id"] and second["history"] == []  # a label of his own (contract B2-5)

    sign_in(client, org, email="asha@example.test", name="Asha Rao")
    third = client.post("/api/v1/feedback", json={"metric_id": mid, "call_log_id": cid, "agrees": False}).json()
    assert third["updated_at"] > second["updated_at"] > first["updated_at"]
    [old] = third["history"]
    assert old["agrees"] is True and old["comment"] == "fine" and old["reviewer"] == "Asha Rao" and old["at"] == first["updated_at"]

    labels = client.get(f"/api/v1/metrics/{mid}/feedback").json()["labels"]
    assert [(x["reviewer"], len(x["history"])) for x in labels] == [("Asha Rao", 1), ("ravi@example.test", 0)]


def test_api_key_label_names_the_key(client):
    sign_in(client, f"Keys {secrets.token_hex(3)}")
    mid, cid = _scored(client)
    key = client.post("/api/v1/api-keys", json={"name": "CI bot", "scope": "admin"}).json()
    raw = key["key"]
    client.headers.pop("cookie")
    fb = client.post("/api/v1/feedback", json={"metric_id": mid, "call_log_id": cid, "agrees": True}, headers={"X-API-Key": raw}).json()
    assert fb["reviewer"] == "API key: CI bot" and fb["reviewer_email"] is None
