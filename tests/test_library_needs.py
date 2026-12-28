# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""a library card says "needs a judge model key" only while the project has no key the judge can use."""
import secrets

import pytest
from app.main import app
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Needs {secrets.token_hex(3)}")  # a project of its own: no credentials yet
        yield c


def _needs(c) -> dict[str, list[str]]:
    return {i["key"]: i["needs"] for i in c.get("/api/v1/metrics/library").json()["items"]}


def test_llm_cards_need_a_key_only_until_one_is_added(client):
    before = _needs(client)
    assert before["caller_sentiment"] == ["llm_key"]
    assert before["instruction_adherence"] == ["llm_key"]  # a starter entry
    assert before["sentiment_word_lists"] == []  # code: never needs a key

    assert client.post("/api/v1/credentials", json={"provider": "anthropic", "secret": "sk-ant-test"}).status_code == 200
    after = _needs(client)
    assert after["caller_sentiment"] == [] and after["instruction_adherence"] == []
    # requirements that are not about keys stay
    assert after["tool_call_success"] == ["tools"]
    assert all("llm_key" not in needs for needs in after.values())


def test_a_key_for_another_service_does_not_count(client):
    assert client.post("/api/v1/credentials", json={"provider": "elevenlabs", "secret": "sk_test"}).status_code == 200
    assert _needs(client)["caller_sentiment"] == ["llm_key"]


def test_chosen_judge_provider_without_a_key_still_needs_one(client):
    client.post("/api/v1/credentials", json={"provider": "anthropic", "secret": "sk-ant-test"})
    assert client.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "openai", "model": "gpt-4o-mini"}}}).status_code == 200
    assert _needs(client)["caller_sentiment"] == ["llm_key"]  # judge_llm would refuse: no OpenAI credential


def test_mock_judge_needs_no_key(client):
    assert client.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
    assert _needs(client)["caller_sentiment"] == []



def test_custom_endpoint_without_a_model_still_needs_one(client):
    # judge_llm refuses with "Choose the judge model": no model on the credential and none chosen
    meta = {"base_url": "https://llm.example.com/v1"}
    assert client.post("/api/v1/credentials", json={"provider": "custom_openai", "secret": "k", "meta": meta}).status_code == 200
    assert _needs(client)["caller_sentiment"] == ["llm_key"]
    assert client.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "custom_openai", "model": "m"}}}).status_code == 200
    assert _needs(client)["caller_sentiment"] == []


def test_custom_endpoint_with_a_model_needs_nothing(client):
    meta = {"base_url": "https://llm.example.com/v1", "model": "m"}
    assert client.post("/api/v1/credentials", json={"provider": "custom_openai", "secret": "k", "meta": meta}).status_code == 200
    assert _needs(client)["caller_sentiment"] == []
