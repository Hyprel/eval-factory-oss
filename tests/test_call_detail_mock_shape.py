# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""e2e/fixtures/api/call-detail-results.json is one real answer of GET /calls/{id}: a conversation with a failed result that quotes
an agent turn, a customer turn and a line that is in no turn, an errored result, a passed one and one that did not apply.
e2e/lib/mock-app.ts builds the conversation page's mocks from it. This fails when the route's keys change, so the browser
mocks cannot drift from the server. To refresh the file after a deliberate change:
VB_WRITE_FIXTURE=1 pytest tests/test_call_detail_mock_shape.py"""
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

import pytest
from app.db import session_scope
from app.main import app
from app.models import CallLog, Metric, Score
from conftest import sign_in
from fastapi.testclient import TestClient

FIXTURE = Path(__file__).resolve().parents[1] / "e2e" / "fixtures" / "api" / "call-detail-results.json"

TURNS = [
    {"role": "agent", "content": "Hello, this is the collections desk at Acme Collections.", "start_time": 0.0, "end_time": 4.0},
    {"role": "caller", "content": "I cannot pay that today. Money is tight this month.", "start_time": 7.0, "end_time": 10.0},
    {"role": "agent", "content": "I can note that, but the balance is due on the fourteenth.", "start_time": 12.0, "end_time": 17.0},
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Detail shape")
        yield c


def _metric(db, project_id: int, name: str) -> Metric:
    m = Metric(project_id=project_id, name=name, slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary", prompt="Fine?",
               pass_condition={"op": "==", "value": True}, role="deciding")
    db.add(m)
    db.flush()
    return m


def test_the_mock_conversation_has_the_keys_of_a_real_one(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        call = CallLog(project_id=project_id, source="api", external_id=f"shape-{secrets.token_hex(4)}", status="completed", success=False,
                       call_started_at=datetime(2026, 12, 9, 6, 40, tzinfo=timezone.utc), duration_s=36, transcript=TURNS,
                       call_metadata={"summary": "Contacted Acme Collections about an overdue payment"})
        db.add(call)
        db.flush()
        rows = [
            ("Payment terms were never agreed", "ok", False, False, "The agent never confirmed the date.",
             [{"timestamp": "00:12", "quote": "I can note that, but the balance is due on the fourteenth."},
              {"timestamp": "00:07", "quote": "I cannot pay that today."}, {"timestamp": "00:30", "quote": "A line nobody said."}]),
            ("Address never confirmed", "error", None, None, "Judge error: 429 Too Many Requests", []),
            ("Greeting used", "ok", True, True, "The agent greeted the customer.", [{"timestamp": "00:00", "quote": "this is the collections desk"}]),
            ("Handed off when policy requires", "not_applicable", None, None, "No hand-off was needed.", []),
        ]
        for name, status, value, passed, why, evidence in rows:
            m = _metric(db, project_id, name)
            db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_slug=m.slug, metric_type="llm_judge",
                         eval_type="binary", status=status, value=value, passed=passed, explanation=why, evidence=evidence))
        call_id = call.id
    detail = client.get(f"/api/v1/calls/{call_id}").json()
    assert [s["status"] for s in detail["scores"]].count("error") == 1
    errored, = [s for s in detail["scores"] if s["status"] == "error"]
    assert errored["error_kind"] == "rate_limit"
    if os.environ.get("VB_WRITE_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(detail, indent=2, sort_keys=True) + "\n")
    saved = json.loads(FIXTURE.read_text())
    assert set(saved) == set(detail), "refresh e2e/fixtures/api/call-detail-results.json (see this file's docstring)"
    assert {frozenset(s) for s in saved["scores"]} == {frozenset(s) for s in detail["scores"]}, "refresh e2e/fixtures/api/call-detail-results.json"
