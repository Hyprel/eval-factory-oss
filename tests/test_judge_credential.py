# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""with several keys for one provider the judge used the oldest one, and nothing showed which. The judge
settings can now name a credential (judge_llm.credential_id); without one, or when it was deleted, the oldest key of
the provider is used as before. Settings shows the credential in use by name, never its secret."""
import json

import pytest
from app import stack
from app.db import session_scope
from app.main import app
from app.models import Credential, Project
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, "Judge credential picker")
        for cred in c.get("/api/v1/credentials").json():  # module-shared project: start from no LLM keys
            if cred["provider"] in ("anthropic", "custom_openai", "openai"):
                with session_scope() as db:
                    db.delete(db.get(Credential, cred["id"]))
        yield c


def _add(c, provider, secret, name, meta=None):
    resp = c.post("/api/v1/credentials", json={"provider": provider, "secret": secret, "name": name, "meta": meta or {}})
    assert resp.status_code == 200, resp.text
    return resp.json()["id"]


def _judge(c):
    project_id = c.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        return stack.judge_llm(db, db.get(Project, project_id))


def _set(c, judge):
    return c.patch("/api/v1/settings", json={"settings": {"judge_llm": judge}})


def test_without_a_choice_the_oldest_key_is_used(client):
    old = _add(client, "anthropic", "sk-old-no-credit", "old")
    _add(client, "anthropic", "sk-new-with-credit", "new")
    assert _set(client, {"provider": "anthropic"}).status_code == 200
    assert _judge(client).api_key == "sk-old-no-credit"
    using = client.get("/api/v1/settings").json()["stack"]["judge_llm"]
    assert using["ok"] is True and using["credential"] == {"id": old, "name": "old", "provider": "anthropic"}


def test_the_chosen_key_is_used_and_shown_by_name(client):
    _add(client, "anthropic", "sk-old-no-credit", "old")
    new = _add(client, "anthropic", "sk-new-with-credit", "new")
    resp = _set(client, {"provider": "anthropic", "model": "claude-sonnet-5-5", "credential_id": new})
    assert resp.status_code == 200, resp.text
    assert resp.json()["stack"]["judge_llm"]["credential"] == {"id": new, "name": "new", "provider": "anthropic"}
    assert resp.json()["project"]["settings"]["judge_llm"]["credential_id"] == new
    assert _judge(client).api_key == "sk-new-with-credit"
    body = client.get("/api/v1/settings").json()
    assert body["stack"]["judge_llm"]["credential"]["id"] == new
    assert "sk-new-with-credit" not in json.dumps(body) and "sk-old-no-credit" not in json.dumps(body)


def test_a_deleted_choice_falls_back_to_the_oldest_key(client):
    old = _add(client, "anthropic", "sk-old", "old")
    new = _add(client, "anthropic", "sk-new", "new")
    assert _set(client, {"provider": "anthropic", "credential_id": new}).status_code == 200
    assert client.delete(f"/api/v1/credentials/{new}").status_code == 200
    assert _judge(client).api_key == "sk-old"
    assert client.get("/api/v1/settings").json()["stack"]["judge_llm"]["credential"]["id"] == old


def test_a_choice_of_another_provider_is_refused_or_ignored(client):
    anthropic = _add(client, "anthropic", "sk-ant", "a")
    openai = _add(client, "openai", "sk-oai", "o")
    resp = _set(client, {"provider": "anthropic", "credential_id": openai})
    assert resp.status_code == 422 and "Anthropic" in resp.json()["detail"]
    assert _set(client, {"provider": "anthropic", "credential_id": 999999}).status_code == 200  # gone: dropped, oldest key
    assert _set(client, {"provider": "anthropic", "credential_id": "x"}).status_code == 422
    # stored before the provider changed (or written directly): the provider's own oldest key is used
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        p = db.get(Project, project_id)
        p.settings = {**(p.settings or {}), "judge_llm": {"provider": "anthropic", "credential_id": openai}}
    assert _judge(client).api_key == "sk-ant"
    assert client.get("/api/v1/settings").json()["stack"]["judge_llm"]["credential"]["id"] == anthropic


def test_a_key_of_another_project_is_refused(client):
    mine = _add(client, "anthropic", "sk-mine", "mine")
    with TestClient(app) as other:
        sign_in(other, "Judge credential other project")
        theirs = _add(other, "anthropic", "sk-theirs", "theirs")
    assert _set(client, {"provider": "anthropic", "credential_id": theirs}).status_code == 422
    assert _set(client, {"provider": "anthropic", "credential_id": mine}).status_code == 200


def test_old_settings_without_a_credential_still_save(client):
    _add(client, "anthropic", "sk-a", "a")
    assert _set(client, {"provider": "anthropic", "model": "claude-sonnet-5-5"}).status_code == 200
    assert _set(client, {}).status_code == 200  # Automatic
    assert _set(client, {"provider": "anthropic", "credential_id": None}).status_code == 200


def test_the_chosen_keys_base_url_and_model_are_used(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:  # endpoints saved directly: the API would check their URLs
        db.add(Credential(project_id=project_id, provider="custom_openai", name="first", secret_enc=_enc("k1"), meta={"base_url": "https://one.example.com/v1"}))
        db.flush()
        second = Credential(project_id=project_id, provider="custom_openai", name="second", secret_enc=_enc("k2"),
                            meta={"base_url": "https://two.example.com/v1", "model": "m2"})
        db.add(second)
        db.flush()
        second_id = second.id
    # the oldest has no model: the judge has none to use
    assert _set(client, {"provider": "custom_openai"}).status_code == 200
    with session_scope() as db:
        assert stack.has_judge_key(db, db.get(Project, project_id)) is False
    assert _set(client, {"provider": "custom_openai", "credential_id": second_id}).status_code == 200
    with session_scope() as db:
        assert stack.has_judge_key(db, db.get(Project, project_id)) is True
    cfg = _judge(client)
    assert (cfg.api_key, cfg.model, cfg.base_url) == ("k2", "m2", "https://two.example.com/v1")


def _enc(value):
    from app.security import encrypt_secret

    return encrypt_secret(value)


def test_deleting_the_chosen_key_clears_it_and_settings_save_again(client):
    _add(client, "anthropic", "sk-old", "old")
    new = _add(client, "anthropic", "sk-new", "new")
    assert _set(client, {"provider": "anthropic", "credential_id": new}).status_code == 200
    assert client.delete(f"/api/v1/credentials/{new}").status_code == 200
    judge = client.get("/api/v1/settings").json()["project"]["settings"]["judge_llm"]
    assert "credential_id" not in judge
    assert _set(client, {**judge, "credential_id": new}).status_code == 200  # a stale id (e.g. an older page) is dropped
    assert "credential_id" not in client.get("/api/v1/settings").json()["project"]["settings"]["judge_llm"]
