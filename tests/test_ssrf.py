# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The outbound URL guard (backend/app/netguard.py) for provider base URLs and alert webhooks, through the API too,
and the agent webhook token mask. Split from test_access_and_ssrf.py so it does not depend on Cloudflare Access."""
import socket

import httpx
import pytest
from app import netguard
from app.config import settings
from app.main import app
from app.providers import llm
from conftest import sign_in
from fastapi.testclient import TestClient

# outbound URL guard


@pytest.fixture()
def strict(monkeypatch):
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)


@pytest.fixture()
def dns(monkeypatch):
    """Names resolve to whatever the test says."""
    table: dict[str, list[str]] = {}
    real = socket.getaddrinfo

    def fake(host, port, *a, **kw):
        if host in table:
            return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in table[host]]
        return real(host, port, *a, **kw)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    return table


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:3456/v1", "http://[::1]/", "http://localhost:8765", "http://app:8765", "http://auth:3001/api/auth",
    "http://sandbox:8780/run", "http://cloud-sql-proxy:9090", "http://metadata.google.internal/computeMetadata/v1",
    "http://169.254.169.254/", "http://10.1.2.3/", "http://172.16.0.1/", "http://192.168.1.1/", "http://100.64.0.1/",
    "http://[fd12::1]/", "http://[fe80::1]/", "http://224.0.0.1/", "http://0.0.0.0/", "http://[::ffff:10.0.0.1]/",
    "ftp://example.com/", "file:///etc/passwd", "gopher://x/", "http:///nohost",
])
def test_blocked_addresses(strict, url):
    with pytest.raises(netguard.UnsafeURL):
        netguard.check(url)


def test_names_resolving_to_private_addresses_are_blocked(strict, dns):
    dns["rebind.example.com"] = ["10.0.0.7"]
    dns["mixed.example.com"] = ["93.184.216.34", "127.0.0.1"]
    for url in ("https://rebind.example.com/v1", "https://mixed.example.com/v1"):
        with pytest.raises(netguard.UnsafeURL, match="private or reserved"):
            netguard.check(url)


def test_public_addresses_are_allowed(strict, dns):
    dns["api.provider.example"] = ["2606:4700::1", "93.184.216.34"]
    target = netguard.check("https://api.provider.example/v1")
    assert target.ips == ["93.184.216.34", "2606:4700::1"]  # IPv4 first
    assert netguard.check("https://8.8.8.8/").ips == ["8.8.8.8"]


def test_dev_override(monkeypatch):
    monkeypatch.setattr(settings, "allow_private_provider_urls", None)
    monkeypatch.setattr(settings, "env", "")
    assert settings.private_urls_allowed
    netguard.check("http://127.0.0.1:3456/v1")  # the local Meridian proxy
    monkeypatch.setattr(settings, "env", "production")
    assert not settings.private_urls_allowed
    with pytest.raises(netguard.UnsafeURL):
        netguard.check("http://127.0.0.1:3456/v1")
    monkeypatch.setattr(settings, "allow_private_provider_urls", True)  # ALLOW_PRIVATE_PROVIDER_URLS=true
    netguard.check("http://127.0.0.1:3456/v1")
    with pytest.raises(netguard.UnsafeURL):  # still only http(s)
        netguard.check("file:///etc/passwd")


async def test_request_is_pinned_to_the_checked_address(strict, dns, monkeypatch):
    dns["api.provider.example"] = ["93.184.216.34"]
    sent = []

    async def send(self, request, **kw):
        sent.append(request)
        return httpx.Response(200, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    await netguard.request("GET", "https://api.provider.example:8443/v1/models?x=1", headers={"authorization": "Bearer k"})
    req = sent[0]
    assert str(req.url) == "https://93.184.216.34:8443/v1/models?x=1"
    assert req.headers["host"] == "api.provider.example:8443" and req.headers["authorization"] == "Bearer k"
    assert req.extensions["sni_hostname"] == "api.provider.example"


async def test_request_refuses_before_connecting(strict, dns, monkeypatch):
    dns["rebind.example.com"] = ["127.0.0.1"]
    monkeypatch.setattr(httpx.AsyncClient, "send", lambda *a, **k: pytest.fail("must not connect"))
    with pytest.raises(netguard.UnsafeURL):
        await netguard.request("GET", "https://rebind.example.com/")


async def test_llm_calls_check_the_base_url(strict):
    cfg = llm.LLMConfig("custom_openai", "m", "k", base_url="http://auth:3001/api")
    with pytest.raises(llm.LLMError, match="base_url is refused"):
        await llm.chat(cfg, [{"role": "user", "content": "hi"}], data_class="synthetic")
    with pytest.raises(llm.LLMError, match="base_url is refused"):
        await llm.chat_json(cfg, [{"role": "user", "content": "hi"}], data_class="synthetic")


# credentials and webhooks through the API


@pytest.fixture()
def api(monkeypatch):
    monkeypatch.setattr(settings, "cf_access_team_domain", "")
    monkeypatch.setattr(settings, "cf_access_aud", "")
    with TestClient(app) as c:
        sign_in(c, "SSRF project")
        yield c


def test_save_credential_refuses_internal_base_url(api, strict):
    for url in ("http://auth:3001", "http://169.254.169.254/latest", "http://10.0.0.1/v1", "file:///etc/passwd"):
        resp = api.post("/api/v1/credentials", json={"provider": "custom_openai", "secret": "k", "name": "x", "meta": {"base_url": url, "model": "m"}})
        assert resp.status_code == 422, url
        assert "base_url" in resp.json()["detail"]
    resp = api.post("/api/v1/credentials", json={"provider": "anthropic", "secret": "k", "name": "x", "meta": {"base_url": "http://app:8765"}})
    assert resp.status_code == 422


def test_save_credential_allows_local_proxy_in_dev(api, monkeypatch):
    monkeypatch.setattr(settings, "allow_private_provider_urls", True)
    resp = api.post("/api/v1/credentials", json={"provider": "custom_openai", "secret": "k", "name": "local",
                                                 "meta": {"base_url": "http://127.0.0.1:3456/v1", "model": "m"}})
    assert resp.status_code == 200


def _local_cred(api, monkeypatch, url="http://127.0.0.1:3456/v1") -> int:
    monkeypatch.setattr(settings, "allow_private_provider_urls", True)
    resp = api.post("/api/v1/credentials", json={"provider": "custom_openai", "secret": "k", "name": "t", "meta": {"base_url": url, "model": "m"}})
    return resp.json()["id"]


def test_test_button_refuses_a_stored_internal_url(api, monkeypatch):
    """A base_url saved while private addresses were allowed (or written to the database directly) is checked again."""
    cred_id = _local_cred(api, monkeypatch, "http://127.0.0.1:3001")
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)
    monkeypatch.setattr(httpx.AsyncClient, "send", lambda *a, **k: pytest.fail("must not connect"))
    out = api.post(f"/api/v1/credentials/{cred_id}/test").json()
    assert out["ok"] is False and out["detail"].startswith("Not tested:")


@pytest.mark.parametrize(("response", "want"), [
    (httpx.Response(500, text="<html>internal admin page: SECRET-BODY</html>"), "Provider answered 500"),
    (httpx.Response(404, text="SECRET-BODY " * 50), "Provider answered 404. Check the key's base URL: that address did not answer like the provider's API, so the key was not checked."),
    (httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}, "debug": "SECRET-BODY"}), "Provider answered 401: Incorrect API key provided"),
    (httpx.Response(403, json={"message": "Forbidden"}), "Provider answered 403: Forbidden"),
])
def test_test_button_does_not_echo_the_body(api, monkeypatch, response, want):
    cred_id = _local_cred(api, monkeypatch)

    async def fake(method, url, **kw):
        return response

    monkeypatch.setattr(netguard, "request", fake)
    out = api.post(f"/api/v1/credentials/{cred_id}/test").json()
    assert out == {"ok": False, "detail": want}
    assert "SECRET-BODY" not in out["detail"]


def test_test_button_does_not_echo_connection_errors(api, monkeypatch):
    cred_id = _local_cred(api, monkeypatch)

    async def fake(method, url, **kw):
        raise httpx.ConnectError("connect to 10.0.0.1:22 said SSH-2.0-OpenSSH_9.6")

    monkeypatch.setattr(netguard, "request", fake)
    out = api.post(f"/api/v1/credentials/{cred_id}/test").json()
    assert out == {"ok": False, "detail": "Could not reach the provider (ConnectError)"}


def _metric_id(api) -> int:
    return api.get("/api/v1/metrics").json()[0]["id"]


def test_alert_webhook_refuses_internal_urls(api, strict):
    mid = _metric_id(api)
    for url in ("http://sandbox:8780/run", "http://169.254.169.254/", "http://127.0.0.1:8765/api"):
        resp = api.post("/api/v1/alerts", json={"metric_id": mid, "webhook_url": url})
        assert resp.status_code == 422, url
    assert api.post("/api/v1/alerts", json={"metric_id": mid, "webhook_url": "https://8.8.8.8/hook"}).status_code == 200


# the Bolna webhook token is not shown to members


def test_webhook_token_is_masked_for_members(api):
    agent = api.post("/api/v1/agents", json={"name": "Bolna bot", "provider": "bolna", "provider_config": {"agent_id": "b1"}}).json()
    # the owner reads it on request, to set it up in Bolna; the agent itself carries only the hint, for everyone
    assert "webhook_token" not in agent["provider_config"]
    full = api.get(f"/api/v1/agents/{agent['id']}/webhook").json()["token"]
    assert len(full) > 20 and agent["provider_config"]["webhook_token_hint"] == "…" + full[-4:]
    member = sign_in(None, "SSRF project", role="viewer")
    seen = api.get(f"/api/v1/agents/{agent['id']}", headers=member).json()["provider_config"]
    assert "webhook_token" not in seen and seen["webhook_token_hint"] == "…" + full[-4:]
    listed = next(a for a in api.get("/api/v1/agents", headers=member).json() if a["id"] == agent["id"])
    assert "webhook_token" not in listed["provider_config"]
    # Saving the form (which sends back what it was shown) keeps the stored token
    assert api.patch(f"/api/v1/agents/{agent['id']}", headers=member, json={"provider_config": seen}).status_code == 403
    saved = api.patch(f"/api/v1/agents/{agent['id']}", json={"name": "Bolna bot 2", "provider_config": seen}).json()
    assert "webhook_token" not in saved["provider_config"]
    assert api.get(f"/api/v1/agents/{agent['id']}/webhook").json()["token"] == full
    assert api.get(f"/api/v1/agents/{agent['id']}/webhook", headers=member).status_code == 403
