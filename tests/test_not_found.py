# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""a missing or malformed id in a URL is a plain "not found", in words a user knows.

A row that does not exist (or belongs to another project) answers 404 with the entity's everyday name, never the
internal model name ("CallLog 99 not found"). A path id that is not a number answers 404 too, not a raw 422 with the
validator's detail. Query and body validation errors keep their 422."""
import pytest
from app.main import app
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Not found pages")
        yield c


@pytest.mark.parametrize(
    "path, text",
    [
        ("/api/v1/calls/999999999", "Conversation 999999999 not found"),
        ("/api/v1/agents/999999999", "Agent 999999999 not found"),
        ("/api/v1/metrics/999999999", "Metric 999999999 not found"),
        ("/api/v1/alerts/999999999", "Alert 999999999 not found"),
    ],
)
def test_missing_row_uses_friendly_name(client, path, text):
    r = client.get(path) if not path.startswith("/api/v1/alerts") else client.delete(path)
    assert r.status_code == 404
    assert r.json()["detail"] == text


@pytest.mark.parametrize("path, entity", [("/api/v1/calls/abc", "Conversation"), ("/api/v1/agents/abc", "Agent"), ("/api/v1/metrics/1.5", "Metric")])
def test_malformed_path_id_is_not_found(client, path, entity):
    r = client.get(path)
    assert r.status_code == 404
    detail = r.json()["detail"]
    assert isinstance(detail, str) and "not found" in detail
    assert "int_parsing" not in detail and "valid integer" not in detail


def test_query_validation_keeps_422(client):
    r = client.get("/api/v1/calls", params={"paged": "true", "limit": "many"})
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], list)
