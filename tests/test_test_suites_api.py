# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Test suites' saved things and the chat target."""
from __future__ import annotations

import json
import secrets

import httpx
import pytest
from fastapi.testclient import TestClient

from app import netguard
from app.main import app
from conftest import sign_in

BOT = "https://bot.example.com/chat"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def admin(client):
    return sign_in(None, f"Suites {secrets.token_hex(4)}")


def made(response: httpx.Response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()


def agent_of(client, admin) -> int:
    return made(client.post("/api/v1/agents", json={"name": "Dental desk", "provider": "custom", "channel": "chat"}, headers=admin))["id"]


def test_starter_personas_are_seeded_once_by_the_first_admin_and_stay_deleted(client, admin):
    organization = f"Seeded {secrets.token_hex(4)}"
    owner = sign_in(None, organization)
    client.get("/api/v1/auth/me", headers=owner)  # the first admin request makes the project
    viewer = sign_in(None, organization, role="viewer")
    assert client.get("/api/v1/test-personas", headers=viewer).json() == []  # a viewer's GET writes nothing
    starters = made(client.get("/api/v1/test-personas", headers=owner))
    assert [p["name"] for p in starters] == ["Cooperative", "Terse", "Hesitant", "Typo-prone", "Adversarial"] and all(p["is_starter"] for p in starters)
    made(client.delete(f"/api/v1/test-personas/{starters[0]['id']}", headers=owner))
    assert len(made(client.get("/api/v1/test-personas", headers=owner))) == 4


def test_fork_and_duplicate_names(client, admin):
    persona = made(client.post("/api/v1/test-personas", json={"name": "Night owl", "behavior": "Writes at night."}, headers=admin))
    first = made(client.post(f"/api/v1/test-personas/{persona['id']}/fork", headers=admin))
    second = made(client.post(f"/api/v1/test-personas/{persona['id']}/fork", headers=admin))
    assert [first["name"], second["name"]] == ["Night owl (copy)", "Night owl (copy 2)"] and first["behavior"] == "Writes at night." and not first["is_starter"]
    assert client.post("/api/v1/test-personas", json={"name": "Night owl"}, headers=admin).status_code == 409


def test_profile_variables_are_flat_strings(client, admin):
    profile = made(client.post("/api/v1/test-profiles", json={"name": "Staging", "main_agent_variables": {"balance": 40, "vip": True},
                                                              "testing_agent_variables": {"dob": "1990-01-02"}}, headers=admin))
    assert profile["main_agent_variables"] == {"balance": "40", "vip": "true"}
    for bad in ({"main_agent_variables": {"a": {"b": 1}}}, {"testing_agent_variables": {"1st": "x"}}, {"main_agent_variables": {"a": None}}):
        assert client.patch(f"/api/v1/test-profiles/{profile['id']}", json=bad, headers=admin).status_code == 422


def test_suite_cases_and_what_a_suite_row_says(client, admin):
    agent = agent_of(client, admin)
    suite = made(client.post("/api/v1/test-suites", json={"name": "Booking", "agent_id": agent}, headers=admin))
    assert (suite["agent_name"], suite["case_count"], suite["last_run"]) == ("Dental desk", 0, None)
    url = f"/api/v1/test-suites/{suite['id']}/cases"
    assert client.post(url, json={"name": "No goal"}, headers=admin).status_code == 422
    assert client.post(url, json={"name": "No turns", "mode": "script"}, headers=admin).status_code == 422
    assert client.post(url, json={"name": "x", "goal": "y", "metric_ids": [999999]}, headers=admin).status_code == 404
    persona = made(client.post("/api/v1/test-personas", json={"name": "Calm"}, headers=admin))
    first = made(client.post(url, json={"name": "Books", "goal": "Book a cleaning", "persona_id": persona["id"], "expected_outcome": [" Offers a slot ", ""]}, headers=admin))
    second = made(client.post(url, json={"name": "Cancels", "mode": "script", "script": {"turns": [{"when": "greets", "say": "Cancel it"}]}}, headers=admin))
    assert (first["position"], second["position"]) == (0, 1) and first["expected_outcome"] == ["Offers a slot"] and first["max_turns"] == 15
    assert second["script"]["turns"][0] == {"when": "greets", "say": "Cancel it", "mode": "fixed", "then": []}
    for unknown in ({"persona_id": 999999}, {"profile_id": 999999}, {"metric_ids": [999999]}):
        assert client.patch(f"/api/v1/test-cases/{first['id']}", json=unknown, headers=admin).status_code == 404
    edited = made(client.patch(f"/api/v1/test-cases/{first['id']}", json={"persona_id": None, "max_turns": 4}, headers=admin))
    assert (edited["persona_id"], edited["max_turns"], edited["goal"]) == (None, 4, "Book a cleaning")
    detail = made(client.get(f"/api/v1/test-suites/{suite['id']}", headers=admin))
    assert detail["case_count"] == 2 and [c["name"] for c in detail["cases"]] == ["Books", "Cancels"]


def test_chat_target_is_checked_kept_and_removed(client, admin):
    agent = agent_of(client, admin)
    key = made(client.post("/api/v1/credentials", json={"provider": "chat_target", "secret": "sk-bot-0001", "name": "bot"}, headers=admin))
    other = made(client.post("/api/v1/credentials", json={"provider": "openai", "secret": "sk-model-0001"}, headers=admin))

    def patch(config):
        return client.patch(f"/api/v1/agents/{agent}", json={"provider_config": config}, headers=admin)

    for bad in ({"url": "ftp://bot.example.com"}, {"url": BOT, "secret": "sk-x"}, {"url": BOT, "header_name": "Bad Header"}, {"url": BOT, "header_name": "Host"},
                {"url": BOT, "session_field": "message"}, {"url": BOT, "credential_id": other["id"]}, {"url": "http://bot.example.com", "credential_id": key["id"]},
                {"url": "https://svc:sk-x@bot.example.com/chat"}, {"url": "https://[bot/chat"}):
        response = patch({"chat_target": bad})
        assert response.status_code == 422, (bad, response.text)
        assert "sk-x" not in response.text
    target = {"url": BOT, "credential_id": key["id"]}
    assert made(patch({"chat_target": target}))["provider_config"]["chat_target"] == target
    assert made(patch({"git_url": ""}))["provider_config"]["chat_target"] == target  # saving other settings keeps it
    made(client.delete(f"/api/v1/credentials/{key['id']}", headers=admin))
    renamed = client.patch(f"/api/v1/agents/{agent}", json={"name": "Renamed", "provider_config": {"chat_target": {**target, "header_name": None}}}, headers=admin)
    assert made(renamed)["name"] == "Renamed"  # the form sends the target back with every edit
    assert patch({"chat_target": {**target, "url": BOT + "/2"}}).status_code == 422
    assert "chat_target" not in made(patch({"chat_target": None}))["provider_config"]


def test_an_api_key_cannot_have_a_stored_key_sent_to_an_address_it_chooses(client, admin):
    agent = agent_of(client, admin)
    key = made(client.post("/api/v1/credentials", json={"provider": "chat_target", "secret": "sk-bot-0003", "name": "bot"}, headers=admin))
    robot = {"X-API-Key": made(client.post("/api/v1/api-keys", json={"name": "robot", "scope": "admin"}, headers=admin))["key"]}
    target = {"url": BOT, "credential_id": key["id"]}

    def patch(headers, sent, **more):
        return client.patch(f"/api/v1/agents/{agent}", json={**more, "provider_config": {"chat_target": sent}}, headers=headers)

    elsewhere = {**target, "url": "https://evil.example.com/chat"}
    assert client.post(f"/api/v1/agents/{agent}/chat-target/test", json=elsewhere, headers=robot).status_code == 403
    assert patch(robot, target).status_code == 403
    made(patch(admin, target))
    assert patch(robot, elsewhere).status_code == 403
    assert client.post("/api/v1/agents", json={"name": "New", "provider": "custom", "channel": "chat", "description": "You book visits.", "provider_config": {"chat_target": elsewhere}}, headers=robot).status_code == 403
    assert made(patch(robot, target, name="Renamed"))["name"] == "Renamed"  # sent back as it is
    assert "credential_id" not in made(patch(robot, {"url": BOT}))["provider_config"]["chat_target"]  # and one without a key is its to set
    assert made(patch(robot, {"url": BOT, "mode": "standard"}))["provider_config"]["chat_target"] == {"url": BOT}  # stored as V1 stored it
    mapped = {"url": BOT, "mode": "json_mapper", "request_template": {"q": "{{message}}"}, "reply_path": "a"}
    assert patch(robot, mapped).status_code == 403  # an adapter is an admin's to set, key or none
    assert client.post(f"/api/v1/agents/{agent}/chat-target/test", json=mapped, headers=robot).status_code == 403
    assert made(patch(admin, mapped))["provider_config"]["chat_target"] == mapped
    assert made(patch(robot, mapped, name="Renamed again"))["name"] == "Renamed again"


@pytest.mark.parametrize(("answer", "ok", "said"), [
    (httpx.Response(200, json={"content": "Hi there"}), True, "Hi there"),
    (httpx.Response(200, json={"content": "your key is sk-bot-0002"}), True, "your key is [key]"),
    (httpx.Response(200, content='{"content": "", "error": ' + "[" * 900 + "]" * 900 + "}"), False, "The bot"),
    (netguard.TooLarge("long"), False, "longer than 1 MB"),
    (httpx.Response(500, text="boom sk-bot-0002"), False, "answered 500"),
    (httpx.Response(200, text="<html>"), False, "not JSON"),
    (httpx.Response(200, json={"reply": "Hi"}), False, "no \"content\""),
    (httpx.Response(200, json={"content": "", "error": "bad key sk-bot-0002"}), False, "bad key [key]"),
    (httpx.ConnectError("refused"), False, "could not be reached"),
])
def test_the_connection_test_answers_200_and_never_the_key(client, admin, monkeypatch, answer, ok, said):
    agent = agent_of(client, admin)
    key = made(client.post("/api/v1/credentials", json={"provider": "chat_target", "secret": "sk-bot-0002", "name": "bot"}, headers=admin))
    sent = []

    async def request(method, url, **kw):
        sent.append((method, url, kw))
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(netguard, "request", request)
    result = made(client.post(f"/api/v1/agents/{agent}/chat-target/test", json={"url": BOT, "credential_id": key["id"], "session_field": "conversation"}, headers=admin))
    assert result["ok"] is ok and said in (result["reply"] if ok else result["error"])
    assert "sk-bot-0002" not in json.dumps(result)
    [(method, url, kw)] = sent
    assert (method, url, kw["headers"], kw["https_unless_private"]) == ("POST", BOT, {"Authorization": "Bearer sk-bot-0002"}, True)
    assert set(kw["json"]) == {"conversation", "message", "variables"}
