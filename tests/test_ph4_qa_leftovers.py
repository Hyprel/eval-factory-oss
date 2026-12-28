# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Production QA leftovers (Phase 4): scoring a conversation that has no transcript is refused (QA-CALL-1)."""
import secrets

import pytest
from app.db import session_scope
from app.main import app
from app.models import CallLog, Score
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, name="Qa")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def test_score_again_refuses_a_conversation_without_transcript(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        call = CallLog(project_id=project_id, source="upload", external_id=f"qa-{secrets.token_hex(4)}", status="failed",
                       error="Transcription failed: the audio had no speech.", transcript=[])
        db.add(call)
        db.flush()
        call_id = call.id

    bodies = ({}, {"metric_ids": []})
    for body in bodies:
        r = client.post(f"/api/v1/calls/{call_id}/evaluate", json=body)
        assert r.status_code == 422, r.text
        assert "transcript" in r.json()["detail"].lower()
    with session_scope() as db:
        assert db.get(CallLog, call_id).status == "failed"
        assert db.query(Score).filter(Score.call_log_id == call_id).count() == 0  # no judge (or code metric) was run

    # a transcript with only non-spoken rows (no agent or caller turn) has nothing to score either
    with session_scope() as db:
        db.get(CallLog, call_id).transcript = [{"role": "system", "content": "call started"}]
    assert client.post(f"/api/v1/calls/{call_id}/evaluate", json={}).status_code == 422
