# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""a metric save carries the updated_at it was loaded with; a save over someone else's newer one is refused."""
import secrets

import pytest
from app.main import app
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Conflict {secrets.token_hex(3)}")
        yield c


def test_a_stale_save_is_refused_with_409(client):
    m = client.post("/api/v1/metrics", json={"name": "Greets", "type": "custom_code", "code": "_result = True", "category": "Outcome"}).json()
    loaded = m["updated_at"]
    first = client.patch(f"/api/v1/metrics/{m['id']}", json={"description": "Mine", "base_updated_at": loaded})
    assert first.status_code == 200, first.text
    stale = client.patch(f"/api/v1/metrics/{m['id']}", json={"description": "Theirs", "base_updated_at": loaded})
    assert stale.status_code == 409
    assert "changed by someone else" in stale.json()["detail"] and "reload" in stale.json()["detail"].lower()
    assert client.get(f"/api/v1/metrics/{m['id']}").json()["description"] == "Mine"
    # with the fresh time it saves; without one (API callers, the list's on/off switch) nothing is checked
    fresh = client.patch(f"/api/v1/metrics/{m['id']}", json={"description": "Theirs", "base_updated_at": first.json()["updated_at"]})
    assert fresh.status_code == 200
    assert client.patch(f"/api/v1/metrics/{m['id']}", json={"enabled": False}).status_code == 200
