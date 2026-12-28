# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""the open project lives on the login session, so a write from a tab that still shows another project must
be refused (409) instead of landing in the project the session now has open."""
import pytest
from app.main import app
from conftest import SESSIONS, sign_in
from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, "Tab guard project")
        yield c


def _switch(headers: dict, org: str) -> None:
    """What `organization.setActive` does in another tab: the session now has `org` open."""
    token = headers["cookie"].partition("=")[2]
    SESSIONS[token]["organization"] = {"id": org, "name": org}
    SESSIONS[token]["session"]["activeOrganizationId"] = org


def test_write_from_a_stale_tab_is_refused(client):
    me = client.get("/api/v1/auth/me").json()
    org = me["project"]["name"]
    token = client.headers["cookie"].partition("=")[2]
    mine = len(client.get("/api/v1/agents").json())
    original = dict(SESSIONS[token]["organization"])
    _switch(client.headers, "Other project")
    try:
        stale = {"X-Project-Id": original["id"]}
        resp = client.post("/api/v1/api-keys", json={"name": "stale"}, headers=stale)
        assert resp.status_code == 409 and "another tab" in resp.json()["detail"]
        # reads are not guarded: they cannot change anything
        assert client.get("/api/v1/agents", headers=stale).status_code == 200
        # a tab that shows the open project, or an old client that sends no header, writes as before
        assert client.post("/api/v1/api-keys", json={"name": "ok"}, headers={"X-Project-Id": "Other project"}).status_code in (200, 201)
        assert client.post("/api/v1/api-keys", json={"name": "old"}).status_code in (200, 201)
    finally:
        _switch(client.headers, original["id"])
    assert client.get("/api/v1/auth/me").json()["project"]["name"] == org
    assert len(client.get("/api/v1/agents").json()) == mine


def test_api_keys_ignore_the_tab_header(client):
    key = client.post("/api/v1/api-keys", json={"name": "ci"}).json()["key"]
    resp = client.post("/api/v1/api-keys", json={"name": "k2"}, headers={"X-API-Key": key, "cookie": "", "X-Project-Id": "nope"})
    assert resp.status_code in (200, 201, 403)  # never 409
