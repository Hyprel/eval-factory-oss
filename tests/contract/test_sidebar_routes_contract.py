# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Track 2, the 10-item sidebar: what the server must keep doing when the pages move (contract 2-sidebar.md).

Black box over HTTP. `/observability` becomes a page redirect inside the app, but `/observability/v1/observe` is an intake
address on the server and keeps working: with and without the trailing slash, and the Vapi address beside it. The sidebar's
Conversations count reads `total` of `GET /api/v1/calls?paged=true&limit=1`, so that number must equal the project's
conversations, whatever the page size. All data is synthetic."""
import secrets

from app.main import app
from conftest import sign_in
from fastapi.testclient import TestClient

TURNS = [
    {"role": "agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 1.5},
    {"role": "customer", "content": "My balance please.", "start_time": 2.0, "end_time": 3.0},
]


def _key(c: TestClient) -> str:
    return c.post("/api/v1/api-keys", json={"name": "forwarder", "scope": "admin"}).json()["key"]


def _observe(c: TestClient, key: str, path: str = "/observability/v1/observe/") -> int:
    body = {"call_id": f"side-{secrets.token_hex(4)}", "transcript_type": "generic", "transcript_json": TURNS}
    return c.post(path, json=body, headers={"X-API-Key": key, "Authorization": ""}).status_code


def test_intake_address_accepts_a_call_with_and_without_the_trailing_slash():
    with TestClient(app) as c:
        sign_in(c, f"sidebar intake {secrets.token_hex(3)}")
        key = _key(c)
        c.cookies.clear()
        assert _observe(c, key, "/observability/v1/observe/") == 201
        assert _observe(c, key, "/observability/v1/observe") == 201


def test_intake_address_still_refuses_a_wrong_key_and_the_vapi_address_still_answers():
    with TestClient(app) as c:
        sign_in(c, f"sidebar vapi {secrets.token_hex(3)}")
        key = _key(c)
        c.cookies.clear()
        assert _observe(c, "vb_wrong") == 401
        hook = {"message": {"type": "status-update"}}
        assert c.post("/observability/v1/vapi/observe/", json=hook, headers={"X-API-Key": key}).status_code == 200


def test_intake_address_is_not_taken_over_by_a_page():
    """A GET there is the server's: never the app's index page (which the page redirect for /observability may use)."""
    with TestClient(app) as c:
        sign_in(c, f"sidebar get {secrets.token_hex(3)}")
        r = c.get("/observability/v1/observe/")
        assert r.status_code in (404, 405), r.status_code
        assert "text/html" not in r.headers.get("content-type", "")


def test_conversations_count_equals_the_projects_conversations_at_any_page_size():
    with TestClient(app) as c:
        sign_in(c, f"sidebar count {secrets.token_hex(3)}")
        key = _key(c)
        before = c.get("/api/v1/calls", params={"paged": "true", "limit": 1}).json()
        assert before == {"items": [], "total": 0}
        for _ in range(3):
            assert _observe(c, key) == 201
        one = c.get("/api/v1/calls", params={"paged": "true", "limit": 1}).json()
        assert one["total"] == 3 and len(one["items"]) == 1
        everyone = c.get("/api/v1/calls", params={"paged": "true", "limit": 1, "agent_id": "all"}).json()
        assert everyone["total"] == 3
        big = c.get("/api/v1/calls", params={"paged": "true", "limit": 100}).json()
        assert big["total"] == 3 and len(big["items"]) == 3


def test_conversations_count_does_not_include_another_projects_conversations():
    with TestClient(app) as c:
        sign_in(c, f"sidebar mine {secrets.token_hex(3)}")
        mine = _key(c)
        for _ in range(2):
            assert _observe(c, mine) == 201
    with TestClient(app) as other:
        sign_in(other, f"sidebar other {secrets.token_hex(3)}")
        assert other.get("/api/v1/calls", params={"paged": "true", "limit": 1}).json()["total"] == 0
