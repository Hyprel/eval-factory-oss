# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Connect data (track 4a): an agent's sources, and a key saved together with its source."""
from __future__ import annotations

import json
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from app.config import settings
from app.db import session_scope
from app.main import app
from app.models import Credential
from app.security import decrypt_secret
from app.routers import sources as sources_router
from conftest import sign_in
from fastapi.testclient import TestClient
from test_pull_sdk import LISTED

TOKEN = "synthetic-secret-Q4x"
SECOND = "synthetic-second-W7m"


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    (tmp_path / "listed.py").write_text(LISTED.replace('name = "listed"', 'name = "listed"\n    secret_names = ("token",)'))
    monkeypatch.setattr(settings, "connectors_path", tmp_path)
    return tmp_path


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Connect {secrets.token_hex(4)}")
        yield c


def agent(client) -> int:
    made = client.post("/api/v1/agents", json={"name": f"Helpline {secrets.token_hex(3)}", "provider": "elevenlabs", "description": "Answer questions."})
    assert made.status_code in (200, 201), made.text
    return made.json()["id"]


def create(client, key=None, **body):
    key = {"name": secrets.token_hex(4), "secret": {"token": TOKEN}} if key is None else key
    return client.post("/api/v1/sources", json={"name": secrets.token_hex(4), "connector": "listed", "new_credential": key, **body})


def connector_keys(client) -> list[dict]:
    return [c for c in client.get("/api/v1/credentials").json() if c["provider"] == "connector"]


def stored_secret(key_id: int) -> str:
    with session_scope() as db:
        return decrypt_secret(db.get(Credential, key_id).secret_enc)


def test_sources_of_one_agent(client, folder):
    mine, other = agent(client), agent(client)
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "held", "secret": {"token": TOKEN}}).json()["id"]
    for name, owner in (("Mine one", mine), ("Mine two", mine), ("Other", other), ("Nobody's", None)):
        made = client.post("/api/v1/sources", json={"name": name, "connector": "listed", "credential_id": held, "agent_id": owner})
        assert made.status_code == 201, made.text
    assert [s["name"] for s in client.get(f"/api/v1/sources?agent_id={mine}").json()] == ["Mine one", "Mine two"]
    assert [s["name"] for s in client.get(f"/api/v1/sources?agent_id={other}").json()] == ["Other"]
    assert [s["name"] for s in client.get("/api/v1/sources").json()] == ["Mine one", "Mine two", "Other", "Nobody's"]

    with TestClient(app) as stranger:
        sign_in(stranger, f"Stranger {secrets.token_hex(4)}")
        assert stranger.get(f"/api/v1/sources?agent_id={mine}").status_code == 404
        assert stranger.get("/api/v1/sources").json() == []


def test_a_new_key_is_saved_with_its_source(client, folder):
    mine = agent(client)
    made = create(client, {"name": "Cedar key", "secret": {"token": TOKEN}}, name="Cedar", agent_id=mine)
    assert made.status_code == 201, made.text
    source = made.json()
    assert source["agent_id"] == mine and source["enabled"] is False
    assert TOKEN not in made.text
    [key] = connector_keys(client)
    assert (key["id"], key["name"], key["hint"]) == (source["credential_id"], "Cedar key", "token")
    assert TOKEN not in json.dumps(client.get("/api/v1/credentials").json()) + client.get("/api/v1/sources").text
    assert stored_secret(key["id"]) == json.dumps({"token": TOKEN})
    dry = client.post(f"/api/v1/sources/{source['id']}/dry-run")
    assert dry.status_code == 200 and TOKEN not in dry.text


def test_both_ways_to_give_a_key_is_refused(client, folder):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "held", "secret": {"token": TOKEN}}).json()["id"]
    refused = create(client, credential_id=held, name="Both")
    assert refused.status_code == 422 and TOKEN not in refused.text
    assert client.get("/api/v1/sources").json() == [] and len(connector_keys(client)) == 1


def test_a_taken_key_name_is_the_same_409_and_replaces_nothing(client, folder):
    client.post("/api/v1/credentials", json={"provider": "connector", "name": "Cedar key", "secret": {"token": TOKEN}})
    [before] = connector_keys(client)
    direct = client.post("/api/v1/credentials", json={"provider": "connector", "name": "Cedar key", "secret": {"token": SECOND}})
    refused = create(client, {"name": "Cedar key", "secret": {"token": SECOND}}, name="Cedar")
    assert refused.status_code == 409 and refused.json() == direct.json()
    assert SECOND not in refused.text
    assert client.get("/api/v1/sources").json() == [] and connector_keys(client) == [before]
    assert stored_secret(before["id"]) == json.dumps({"token": TOKEN})


def test_a_taken_source_name_leaves_no_key_behind(client, folder):
    assert create(client, name="Cedar").status_code == 201
    keys = connector_keys(client)
    refused = create(client, {"name": "Second key", "secret": {"token": SECOND}}, name="Cedar")
    assert refused.status_code == 409 and SECOND not in refused.text
    assert connector_keys(client) == keys and len(client.get("/api/v1/sources").json()) == 1


def test_a_bad_config_leaves_no_key_behind(client, folder):
    for body in ({"config": {"surprise": 1}}, {"connector": "nothing"}):
        refused = create(client, {"name": "Fresh key", "secret": {"token": TOKEN}}, name="Cedar", **body)
        assert refused.status_code == 422 and TOKEN not in refused.text, body
    assert connector_keys(client) == [] and client.get("/api/v1/sources").json() == []


def test_secret_names_must_match_the_connector(client, folder):
    missing = create(client, {"name": "Fresh key", "secret": {"other": SECOND}}, name="Cedar")
    assert missing.status_code == 422 and "missing token" in missing.json()["detail"] and "1 other name was sent" in missing.json()["detail"]
    extra = create(client, {"name": "Fresh key", "secret": {"token": TOKEN, "dsn": SECOND}}, name="Cedar")
    assert extra.status_code == 422 and "uses only token, and 1 other name was sent" in extra.json()["detail"]
    empty = create(client, {"name": "Fresh key", "secret": {}}, name="Cedar")
    assert empty.status_code == 422
    for answer in (missing, extra, empty):
        assert TOKEN not in answer.text and SECOND not in answer.text
    assert connector_keys(client) == [] and client.get("/api/v1/sources").json() == []


def test_a_mistyped_secret_is_never_echoed(client, folder):
    for key in ({"name": "Fresh key", "secret": {"token": TOKEN, "n": 5}}, {"name": "Fresh key", "secret": [TOKEN]}, {"name": "  ", "secret": {"token": TOKEN}}, {"name": "Fresh key", "secret": f"{TOKEN}"}):
        refused = create(client, key, name="Cedar")
        assert refused.status_code == 422 and TOKEN not in refused.text, key
    assert connector_keys(client) == [] and client.get("/api/v1/sources").json() == []


def test_a_key_deleted_as_the_source_is_saved_says_it_is_gone(client, folder, monkeypatch):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "held", "secret": {"token": TOKEN}}).json()["id"]
    check = sources_router._check

    def check_then_delete(*args, **kwargs):
        check(*args, **kwargs)
        assert client.delete(f"/api/v1/credentials/{held}").status_code == 200

    monkeypatch.setattr(sources_router, "_check", check_then_delete)
    refused = client.post("/api/v1/sources", json={"name": "Cedar", "connector": "listed", "credential_id": held})
    assert refused.status_code == 422 and "deleted" in refused.json()["detail"] and "exists already" not in refused.text


def test_an_unknown_or_foreign_agent_is_404_and_leaves_no_key(client, folder):
    with TestClient(app) as stranger:
        sign_in(stranger, f"Stranger {secrets.token_hex(4)}")
        foreign = agent(stranger)
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "held", "secret": {"token": TOKEN}}).json()["id"]
    keys = connector_keys(client)
    for asked in (10**8, foreign):
        assert client.get(f"/api/v1/sources?agent_id={asked}").status_code == 404
        assert create(client, agent_id=asked, name="Cedar").status_code == 404
        refused = client.post("/api/v1/sources", json={"name": "Cedar", "connector": "listed", "credential_id": held, "agent_id": asked})
        assert refused.status_code == 404
    assert connector_keys(client) == keys and client.get("/api/v1/sources").json() == []


def test_a_key_deleted_as_a_source_is_changed_says_it_is_gone(client, folder, monkeypatch):
    held, other = (client.post("/api/v1/credentials", json={"provider": "connector", "name": n, "secret": {"token": TOKEN}}).json()["id"] for n in ("held", "other"))
    made = client.post("/api/v1/sources", json={"name": "Cedar", "connector": "listed", "credential_id": held}).json()
    check = sources_router._check

    def check_then_delete(*args, **kwargs):
        check(*args, **kwargs)
        assert client.delete(f"/api/v1/credentials/{other}").status_code == 200

    monkeypatch.setattr(sources_router, "_check", check_then_delete)
    refused = client.patch(f"/api/v1/sources/{made['id']}", json={"name": "Cedar", "credential_id": other})
    assert refused.status_code == 422 and "deleted" in refused.json()["detail"] and "exists already" not in refused.text


def test_an_agent_deleted_as_the_source_is_saved_is_404_not_500(client, folder, monkeypatch):
    mine = agent(client)
    check = sources_router._wrong_secret_names

    def check_then_delete(*args, **kwargs):
        check(*args, **kwargs)
        assert client.delete(f"/api/v1/agents/{mine}").status_code == 200

    monkeypatch.setattr(sources_router, "_wrong_secret_names", check_then_delete)
    refused = create(client, agent_id=mine, name="Cedar")
    assert refused.status_code == 404 and "Agent" in refused.json()["detail"]
    assert connector_keys(client) == [] and client.get("/api/v1/sources").json() == []


def at_once(client, monkeypatch, bodies):
    """Send these bodies together: each waits, past its own checks, for the other, so both meet at the save."""
    client.get("/api/v1/auth/me")  # the project is made on the first request, which is not what is raced here
    gate = threading.Barrier(len(bodies))
    check = sources_router._wrong_secret_names

    def meet(*args, **kwargs):
        check(*args, **kwargs)
        gate.wait(15)

    monkeypatch.setattr(sources_router, "_wrong_secret_names", meet)
    headers = dict(client.headers)

    def send(body):
        other = TestClient(app)
        other.headers.update(headers)
        return other.post("/api/v1/sources", json=body)

    with ThreadPoolExecutor(len(bodies)) as pool:
        return list(pool.map(send, bodies))


def test_two_requests_for_one_key_name_make_one_key_and_one_source(client, folder, monkeypatch):
    bodies = [{"name": f"Cedar {n}", "connector": "listed", "new_credential": {"name": "Cedar key", "secret": {"token": secret}}} for n, secret in (("a", TOKEN), ("b", SECOND))]
    answers = at_once(client, monkeypatch, bodies)
    assert sorted(a.status_code for a in answers) == [201, 409], [a.text for a in answers]
    [lost] = [a for a in answers if a.status_code == 409]
    assert "Cedar key" in lost.json()["detail"] and TOKEN not in lost.text and SECOND not in lost.text
    [won] = [a for a in answers if a.status_code == 201]
    [key] = connector_keys(client)
    assert [s["name"] for s in client.get("/api/v1/sources").json()] == [won.json()["name"]]
    assert key["id"] == won.json()["credential_id"]
    assert stored_secret(key["id"]) == json.dumps({"token": TOKEN if won.json()["name"] == "Cedar a" else SECOND})


def test_two_requests_for_one_source_name_make_one_source_and_one_key(client, folder, monkeypatch):
    bodies = [{"name": "Cedar", "connector": "listed", "new_credential": {"name": f"Key {n}", "secret": {"token": secret}}} for n, secret in (("a", TOKEN), ("b", SECOND))]
    answers = at_once(client, monkeypatch, bodies)
    assert sorted(a.status_code for a in answers) == [201, 409], [a.text for a in answers]
    [lost] = [a for a in answers if a.status_code == 409]
    assert "source" in lost.json()["detail"] and TOKEN not in lost.text and SECOND not in lost.text
    [won] = [a for a in answers if a.status_code == 201]
    assert [k["id"] for k in connector_keys(client)] == [won.json()["credential_id"]]
    assert len(client.get("/api/v1/sources").json()) == 1


def test_a_secret_sent_as_a_name_is_counted_never_named(client, folder):
    swapped = create(client, {"name": "Fresh key", "secret": {TOKEN: "token"}}, name="Cedar")
    assert swapped.status_code == 422 and TOKEN not in swapped.text
    assert "missing token" in swapped.json()["detail"] and "1 other name was sent" in swapped.json()["detail"]
    for other in ("token", "x"):
        mixed = create(client, {"name": "Fresh key", "secret": {"token": TOKEN, TOKEN + "2": other}}, name="Cedar")
        assert mixed.status_code == 422 and TOKEN not in mixed.text
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "held", "secret": {"token": TOKEN}}).json()["id"]
    source = client.post("/api/v1/sources", json={"name": "Cedar", "connector": "listed", "credential_id": held}).json()["id"]
    as_field = client.patch(f"/api/v1/sources/{source}", json={SECOND: 1})
    assert as_field.status_code == 422 and SECOND not in as_field.text


def test_an_api_key_cannot_make_a_key_through_a_source(client, folder):
    made = client.post("/api/v1/api-keys", json={"name": "ci", "scope": "admin"}).json()
    as_key = {"X-API-Key": made["key"], "cookie": ""}
    direct = client.post("/api/v1/credentials", headers=as_key, json={"provider": "connector", "name": "k", "secret": {"token": TOKEN}})
    assert direct.status_code == 403
    refused = client.post("/api/v1/sources", headers=as_key, json={"name": "Cedar", "connector": "listed", "new_credential": {"name": "k", "secret": {"token": TOKEN}}})
    assert refused.status_code == 403 and refused.json() == direct.json() and TOKEN not in refused.text
    assert connector_keys(client) == [] and client.get("/api/v1/sources").json() == []
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "held", "secret": {"token": TOKEN}}).json()["id"]
    allowed = client.post("/api/v1/sources", headers=as_key, json={"name": "Cedar", "connector": "listed", "credential_id": held})
    assert allowed.status_code == 201, allowed.text


def test_no_422_under_sources_echoes_an_input_for_any_method(client, folder):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "held", "secret": {"token": TOKEN}}).json()["id"]
    made = client.post("/api/v1/sources", json={"name": "Cedar", "connector": "listed", "credential_id": held}).json()["id"]
    sneaky = {"new_credential": {"name": "k2", "secret": {"token": TOKEN}}, "credential_id": TOKEN, "config": {"token": TOKEN}, "poll_interval_minutes": TOKEN}
    for method, path in (("PATCH", f"/api/v1/sources/{made}"), ("POST", "/api/v1/sources")):
        answer = client.request(method, path, json={"name": "x", "connector": "listed", **sneaky})
        assert answer.status_code == 422 and TOKEN not in answer.text, (method, path, answer.text)
    assert TOKEN not in client.get(f"/api/v1/sources?agent_id={TOKEN}").text
    assert TOKEN not in client.get(f"/api/v1/sources/{made}/runs?limit={TOKEN}").text
    assert client.patch("/api/v1/sources/abc", json={"name": "x"}).status_code == 404
    assert client.delete("/api/v1/sources/abc").status_code == 404


def test_a_null_character_in_a_key_or_source_name_is_422(client, folder):
    for body in ({"name": "a\u0000b"}, {"name": "ok", "new_credential": {"name": "k\u0000", "secret": {"token": TOKEN}}}):
        refused = create(client, **body) if "new_credential" not in body else client.post("/api/v1/sources", json={"connector": "listed", **body})
        assert refused.status_code == 422 and TOKEN not in refused.text, body
    assert connector_keys(client) == [] and client.get("/api/v1/sources").json() == []
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "held", "secret": {"token": TOKEN}}).json()["id"]
    made = client.post("/api/v1/sources", json={"name": "Cedar", "connector": "listed", "credential_id": held}).json()["id"]
    assert client.patch(f"/api/v1/sources/{made}", json={"name": "a\u0000b"}).status_code == 422
    assert client.post("/api/v1/credentials", json={"provider": "connector", "name": "k\u0000", "secret": {"token": TOKEN}}).status_code == 422
