# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Test on an LLM key only listed models, so a key with no credit said "Key accepted". It now sends one
1-token request to the project's judge model (or a cheap model of that provider) so billing and model-access errors
show. Anthropic is only ever asked with a Sonnet or Haiku model. The provider is mocked: no real calls."""
import httpx
import pytest
from app import netguard, stack
from app.main import app
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture()
def api():
    with TestClient(app) as c:
        sign_in(c, "Credential test call")
        for cred in c.get("/api/v1/credentials").json():
            if cred["provider"] in ("anthropic", "openai", "openrouter", "groq", "custom_openai"):
                c.delete(f"/api/v1/credentials/{cred['id']}")
        yield c


@pytest.fixture()
def provider(monkeypatch):
    """netguard.request stand-in: records each request and answers with `provider.reply`."""
    class Fake:
        reply = httpx.Response(200, json={"content": [{"type": "text", "text": "o"}]})
        sent: list[dict] = []

    async def fake(method, url, **kw):
        Fake.sent.append({"method": method, "url": url, **kw})
        return Fake.reply

    Fake.sent = []
    monkeypatch.setattr(netguard, "request", fake)
    return Fake


def _cred(api, provider_name, judge=None, meta=None):
    cid = api.post("/api/v1/credentials", json={"provider": provider_name, "secret": "sk-test", "name": "k", "meta": meta or {}}).json()["id"]
    assert api.patch("/api/v1/settings", json={"settings": {"judge_llm": judge or {}}}).status_code == 200
    return cid


def _test(api, cid):
    return api.post(f"/api/v1/credentials/{cid}/test").json()


def test_anthropic_key_is_tried_on_the_judge_model_with_one_token(api, provider):
    cid = _cred(api, "anthropic", {"provider": "anthropic", "model": "claude-sonnet-5-5"})
    out = _test(api, cid)
    assert out["ok"] is True and "claude-sonnet-5-5" in out["detail"]
    [req] = provider.sent
    assert req["method"] == "POST" and req["url"] == "https://api.anthropic.com/v1/messages"
    assert req["json"]["model"] == "claude-sonnet-5-5" and req["json"]["max_tokens"] == 1
    assert req["headers"]["x-api-key"] == "sk-test" and req["timeout"] <= 10


def test_a_key_without_credit_says_so(api, provider):
    cid = _cred(api, "anthropic", {"provider": "anthropic"})
    provider.reply = httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error",
                                    "message": "Your credit balance is too low to access the Anthropic API."}})
    out = _test(api, cid)
    assert out["ok"] is False
    assert "no credit" in out["detail"] and "credit balance is too low" in out["detail"]


def test_openai_quota_error_is_billing_not_a_rate_limit(api, provider):
    cid = _cred(api, "openai", {"provider": "openai", "model": "gpt-4.1"})
    provider.reply = httpx.Response(429, json={"error": {"message": "You exceeded your current quota.", "code": "insufficient_quota"}})
    out = _test(api, cid)
    assert out["ok"] is False and "no credit" in out["detail"]
    [req] = provider.sent
    assert req["url"] == "https://api.openai.com/v1/chat/completions" and req["json"]["model"] == "gpt-4.1"
    assert req["json"]["max_completion_tokens"] == 1 and req["headers"]["Authorization"] == "Bearer sk-test"


def test_a_model_the_key_cannot_use_is_named(api, provider):
    cid = _cred(api, "openai", {"provider": "openai", "model": "gpt-9"})
    provider.reply = httpx.Response(404, json={"error": {"message": "The model `gpt-9` does not exist or you do not have access to it.",
                                                         "code": "model_not_found"}})
    out = _test(api, cid)
    assert out["ok"] is False and "gpt-9" in out["detail"] and "Settings → Models" in out["detail"]


def test_a_rate_limit_is_not_a_bad_key(api, provider):
    cid = _cred(api, "groq", {"provider": "groq"})
    provider.reply = httpx.Response(429, json={"error": {"message": "Rate limit reached for requests"}})
    out = _test(api, cid)
    assert out["ok"] is False and "rate-limit" in out["detail"]


@pytest.mark.parametrize("judge", [{"provider": "anthropic", "model": "claude-opus-5-5"}, {"provider": "openai", "model": "gpt-4.1"}, {}])
def test_anthropic_is_only_asked_with_sonnet_or_haiku(api, provider, judge):
    cid = _cred(api, "anthropic", judge)
    assert _test(api, cid)["ok"] is True
    [req] = provider.sent
    model = req["json"]["model"]
    assert ("haiku" in model or "sonnet" in model) and "opus" not in model


def test_a_claude_model_through_openrouter_is_not_opus(api, provider):
    cid = _cred(api, "openrouter", {"provider": "openrouter", "model": "anthropic/claude-opus-5-5"})
    provider.reply = httpx.Response(200, json={"choices": [{"message": {"content": "o"}}]})
    assert _test(api, cid)["ok"] is True
    [req] = provider.sent
    assert "opus" not in req["json"]["model"]


def test_an_endpoint_without_a_model_still_lists_models(api, provider, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "allow_private_provider_urls", True)
    cid = _cred(api, "custom_openai", {}, meta={"base_url": "http://127.0.0.1:3456/v1"})
    out = _test(api, cid)
    assert out == {"ok": True, "detail": "Key accepted"}
    [req] = provider.sent
    assert req["method"] == "GET" and req["url"] == "http://127.0.0.1:3456/v1/models"


@pytest.mark.parametrize("reply", [
    httpx.Response(404, json={"error": {"message": "Not Found"}}),
    httpx.Response(404, text="<html>404 page not found</html>"),
    httpx.Response(405, json={"detail": "Method Not Allowed"}),
])
def test_a_wrong_address_is_not_a_working_key(api, provider, reply):
    """A 404 that does not say the model is missing is the address, not the model: the key was never checked."""
    cid = _cred(api, "anthropic", {"provider": "anthropic", "model": "claude-sonnet-5-5"}, meta={"base_url": "https://llm.example.com"})
    provider.reply = reply
    out = _test(api, cid)
    assert out["ok"] is False
    assert not out["detail"].startswith("The key works") and "base URL" in out["detail"]
    assert out["detail"].startswith(f"Provider answered {reply.status_code}")


def test_a_rate_limit_does_not_claim_the_key_works(api, provider):
    cid = _cred(api, "openai", {"provider": "openai"})
    provider.reply = httpx.Response(429, json={"error": {"message": "Rate limit reached for requests"}})
    assert not _test(api, cid)["detail"].startswith("The key works")


def test_a_key_deleted_while_it_is_tested_is_not_found(api, provider, monkeypatch):
    cid = _cred(api, "openai")
    monkeypatch.setattr(stack, "get_secret", lambda *_a, **_k: None)  # the key goes between the two reads
    r = api.post(f"/api/v1/credentials/{cid}/test")
    assert r.status_code == 404 and str(cid) in r.json()["detail"]
    assert provider.sent == []
