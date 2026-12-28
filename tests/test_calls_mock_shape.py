# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""e2e/fixtures/api/call-brief.json is one real item of GET /calls, which e2e/lib/mock-app.ts builds every mocked row from.
This fails when the route's keys change, so the browser mocks cannot drift from the server. To refresh the file after
a deliberate change: VB_WRITE_FIXTURE=1 pytest tests/test_calls_mock_shape.py"""
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

import pytest
from app.db import session_scope
from app.main import app
from app.models import CallLog
from conftest import sign_in
from fastapi.testclient import TestClient

FIXTURE = Path(__file__).resolve().parents[1] / "e2e" / "fixtures" / "api" / "call-brief.json"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Mock shape")
        yield c


def test_the_mock_rows_have_the_keys_of_a_real_list_item(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": "Meridian Bank Assist", "provider": "vapi", "description": "x"}).json()["id"]
    with session_scope() as db:
        db.add(CallLog(project_id=project_id, agent_id=agent, source="api", external_id=f"shape-{secrets.token_hex(4)}", status="completed",
                       success=True, call_started_at=datetime(2026, 12, 9, 6, 40, tzinfo=timezone.utc), duration_s=36,
                       transcript=[{"role": "caller", "content": "Where is my card?"}], call_metadata={"summary": "Card status"}))
    page = client.get("/api/v1/calls", params={"paged": "true", "limit": 1, "agent_id": agent}).json()
    assert set(page) == {"items", "total"}
    item = page["items"][0]
    if os.environ.get("VB_WRITE_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")
    assert set(json.loads(FIXTURE.read_text())) == set(item), "refresh e2e/fixtures/api/call-brief.json (see this file's docstring)"
