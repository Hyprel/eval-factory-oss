# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""the Conversations list filters by agent_id, and the paged total counts only that agent's calls.

The agent Setup tab links to /calls?agent_id=N; the page passes agent_id to GET /calls, combined with its other filters."""
import secrets
from datetime import datetime, timedelta, timezone

import pytest
from app.db import session_scope
from app.main import app
from app.models import CallLog
from fastapi.testclient import TestClient
from conftest import sign_in

TRANSCRIPT = [{"role": "agent", "content": "Hello, how can I help?"}, {"role": "caller", "content": "Checking my balance."}]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Calls agent filter")
        yield c


def _calls(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    a, b = (client.post("/api/v1/agents", json={"name": f"Filter {n} {secrets.token_hex(3)}", "provider": "vapi", "description": "x"}).json()["id"]
            for n in ("A", "B"))
    now = datetime.now(timezone.utc)
    rows = [(a, True, "billing", 1), (a, False, "billing", 2), (a, True, "cards", 40), (b, True, "billing", 1), (b, False, "billing", 2)]
    with session_scope() as db:
        for agent_id, ok, intent, days_ago in rows:
            db.add(CallLog(project_id=project_id, agent_id=agent_id, source="api", external_id=f"af-{secrets.token_hex(4)}", status="completed",
                           success=ok, transcript=TRANSCRIPT, call_metadata={"intent": intent}, call_started_at=now - timedelta(days=days_ago)))
    return a, b, now


def test_agent_filter_scopes_list_and_paged_total(client):
    a, b, now = _calls(client)
    page = lambda **kw: client.get("/api/v1/calls", params={"paged": "true", "limit": 2, **kw}).json()  # noqa: E731

    everyone = page()
    assert everyone["total"] == 5

    only_a = page(agent_id=a)
    assert only_a["total"] == 3 and len(only_a["items"]) == 2
    assert {c["agent_id"] for c in only_a["items"]} == {a}
    rest = client.get("/api/v1/calls", params={"paged": "true", "limit": 2, "offset": 2, "agent_id": a}).json()
    assert rest["total"] == 3 and [c["agent_id"] for c in rest["items"]] == [a]

    assert page(agent_id=b)["total"] == 2
    assert {c["agent_id"] for c in client.get("/api/v1/calls", params={"agent_id": b}).json()} == {b}  # unpaged list too

    # combines with the other filters
    assert page(agent_id=a, success="false")["total"] == 1
    assert page(agent_id=a, meta_key="intent", meta_value="billing")["total"] == 2
    assert page(agent_id=a, **{"from": (now - timedelta(days=7)).isoformat()})["total"] == 2
    assert page(agent_id=b, meta_key="intent", meta_value="cards")["total"] == 0

    # an agent id that does not exist in this project shows nothing, not everything
    assert page(agent_id=999_999)["total"] == 0


def test_setup_count_matches_the_production_list_it_links_to(client):
    """QA-CALL-2: the Setup card counts production conversations and "View them" opens
    /calls?agent_id=N&environment=production: simulated checks and UAT calls are in neither."""
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Setup count {secrets.token_hex(3)}", "provider": "vapi", "description": "x"}).json()["id"]
    with session_scope() as db:
        for env in (None, None, "production", "simulation", "simulation", "uat"):
            db.add(CallLog(project_id=project_id, agent_id=agent, source="api", external_id=f"sc-{secrets.token_hex(4)}", status="completed",
                           success=True, transcript=TRANSCRIPT, environment=env))
    count = client.get(f"/api/v1/agents/{agent}").json()["conversation_count"]
    listed = client.get("/api/v1/calls", params={"paged": "true", "agent_id": agent, "environment": "production"}).json()["total"]
    assert count == listed == 3
    assert client.get("/api/v1/calls", params={"paged": "true", "agent_id": agent}).json()["total"] == 6  # without it: everything
