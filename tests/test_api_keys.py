# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The API keys of a project: the list shows each key without its secret, a delete ends it, and only a
signed-in admin can do either: no API key can (the two routes had no test before their answers were declared)."""
import pytest
from app.main import app
from conftest import sign_in
from fastapi.testclient import TestClient

ORG = "API keys project"


@pytest.fixture()
def owner():
    with TestClient(app) as c:
        sign_in(c, ORG)
        yield c


def test_the_list_shows_each_key_of_the_project_without_its_secret(owner):
    first = owner.post("/api/v1/api-keys", json={"name": "ci bot"}).json()
    second = owner.post("/api/v1/api-keys", json={"name": "forwarder"}).json()
    shown = [k for k in owner.get("/api/v1/api-keys").json() if k["id"] in (first["id"], second["id"])]
    assert [k["name"] for k in shown] == ["ci bot", "forwarder"]  # oldest first
    for key, made in zip(shown, (first, second)):
        assert key["prefix"] == made["key"][:7] and key["last_used_at"] is None
        assert "key" not in key and "key_hash" not in key
        assert made["key"] not in str(key)


def test_a_viewer_neither_reads_the_list_nor_deletes(owner):
    made = owner.post("/api/v1/api-keys", json={"name": "kept"}).json()
    with TestClient(app) as member:
        sign_in(member, ORG, role="viewer")
        assert member.get("/api/v1/api-keys").status_code == 403
        assert member.delete(f"/api/v1/api-keys/{made['id']}").status_code == 403
    assert made["id"] in [k["id"] for k in owner.get("/api/v1/api-keys").json()]


def test_deleting_a_key_removes_it_from_the_list_and_ends_its_access(owner):
    made = owner.post("/api/v1/api-keys", json={"name": "to delete"}).json()
    as_key = {"X-API-Key": made["key"], "cookie": ""}
    assert owner.get("/api/v1/auth/me", headers=as_key).status_code == 200
    assert owner.delete(f"/api/v1/api-keys/{made['id']}").json() == {"ok": True}
    assert made["id"] not in [k["id"] for k in owner.get("/api/v1/api-keys").json()]
    assert owner.get("/api/v1/auth/me", headers=as_key).status_code == 401
    assert owner.delete(f"/api/v1/api-keys/{made['id']}").status_code == 404


def test_a_key_of_another_project_is_not_listed_and_cannot_be_deleted(owner):
    with TestClient(app) as other:
        sign_in(other, "Another keys project")
        theirs = other.post("/api/v1/api-keys", json={"name": "theirs"}).json()
        assert theirs["id"] not in [k["id"] for k in owner.get("/api/v1/api-keys").json()]
        assert owner.delete(f"/api/v1/api-keys/{theirs['id']}").status_code == 404
        assert theirs["id"] in [k["id"] for k in other.get("/api/v1/api-keys").json()]
