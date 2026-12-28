# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A public model address must be https:// (backend/app/netguard.py, https_unless_private): the key and the conversations
go there. Plain http is for private addresses the server permits. Alert webhooks and recording links keep their rules."""
import logging
import secrets
import socket

import anthropic
import httpx
import httpx2
import pytest
from app import netguard, outbound, seed
from app.config import ROOT, settings
from app.db import session_scope
from app.main import app
from app.models import Credential, Project
from app.providers import llm
from conftest import sign_in
from fastapi.testclient import TestClient
from outbound_servers import Authority, proxy, web

PACKAGE_DIR = ROOT / "harvester"

PUBLIC, PRIVATE = "93.184.216.34", "10.20.0.5"
ASK = [{"role": "user", "content": "hi"}]
CHAT = {"id": "x", "object": "chat.completion", "created": 1, "model": "m", "type": "message", "role": "assistant", "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "hello"}], "usage": {"input_tokens": 1, "output_tokens": 1, "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}]}


@pytest.fixture(autouse=True)
def names(monkeypatch):
    """A strict server on a pretend network. A name with several answers gives the next one at each lookup."""
    table: dict[str, list[str]] = {"localhost": ["127.0.0.1"]}

    def fake(host, port, *a, **kw):
        if netguard.literal(host) is not None:
            ips = host
        elif host in table:
            ips = table[host].pop(0) if len(table[host]) > 1 else table[host][0]
        else:
            raise socket.gaierror(8, "not known")
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips.split()]

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    for name in ("http_proxy", "https_proxy", "no_proxy", "allowed_private_hosts"):
        monkeypatch.setattr(settings, name, "")
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)
    netguard._own_cache.clear()
    yield table
    netguard._own_cache.clear()


@pytest.fixture()
def here_is_public(monkeypatch):
    """127.0.0.1 counts as a public address, so that a call that is let out reaches a real local server."""
    real = netguard._blocked_ip
    monkeypatch.setattr(netguard, "_blocked_ip", lambda ip: str(ip) != "127.0.0.1" and real(ip))


def check(url):
    return netguard.check(url, https_unless_private=True)


def refused(url) -> str:
    with pytest.raises(netguard.UnsafeURL) as exc:
        check(url)
    assert "https://" in str(exc.value)
    return str(exc.value)


# the rule


@pytest.mark.parametrize("open_mode", [False, True])
def test_plain_http_only_to_private_addresses(names, monkeypatch, open_mode):
    monkeypatch.setattr(settings, "allow_private_provider_urls", open_mode)
    monkeypatch.setattr(settings, "allowed_private_hosts", f"llm.corp.example, {PUBLIC}, pub.example, mixed.example, 127.0.0.1:11434")
    names.update({"llm.corp.example": [PRIVATE], "pub.example": [PUBLIC], "mixed.example": [f"{PRIVATE} {PUBLIC}"]})
    for url in ("http://llm.corp.example:8000/v1", "http://127.0.0.1:11434/v1", "https://pub.example/v1", f"https://{PUBLIC}/v1"):
        check(url)
    for url in ("http://pub.example/v1", "HTTP://pub.example:8000/v1", f"http://{PUBLIC}/v1", "http://[2606:4700::1]/v1", "http://mixed.example/v1"):
        assert "unencrypted" in refused(url)
    netguard.check("http://pub.example/hook")  # an alert webhook or a recording link


def test_the_broad_switch_pins_plain_http_to_the_private_answer(names, monkeypatch):
    monkeypatch.setattr(settings, "allow_private_provider_urls", True)
    names["llm.corp.example"] = [PRIVATE]
    assert check("http://llm.corp.example/v1").ips == [PRIVATE]
    assert check("http://localhost:3456/v1").ips == []  # always this machine, on IPv4 or IPv6
    assert netguard.check("http://llm.corp.example/").ips == []


@pytest.mark.parametrize("open_mode", [False, True])
def test_a_name_only_the_proxy_can_look_up_needs_https(names, monkeypatch, open_mode):
    """The proxy decides where the name leads, so nothing here can say that it is private."""
    monkeypatch.setattr(settings, "allow_private_provider_urls", open_mode)
    with proxy({}) as p:
        monkeypatch.setattr(settings, "https_proxy", p.url)
        monkeypatch.setattr(settings, "http_proxy", p.url)
        monkeypatch.setattr(settings, "allowed_private_hosts", "llm.corp.example, pub.example")
        names["pub.example"] = [PUBLIC]
        assert "does not resolve from this server" in refused("http://llm.corp.example/v1")
        assert "unencrypted" in refused("http://pub.example/v1")
        assert check("https://llm.corp.example/v1").by_name
        assert netguard.check("http://llm.corp.example/hook").by_name
        assert p.seen == []


def test_through_a_proxy_the_reason_is_the_missing_https(names, monkeypatch):
    monkeypatch.setattr(settings, "http_proxy", "http://127.0.0.1:9")
    names["pub.example"] = [PUBLIC]
    assert "unencrypted" in refused("http://pub.example/v1")  # not "add the host to ALLOWED_PRIVATE_HOSTS", which would not help


# in use


@pytest.mark.parametrize("open_mode", [False, True])
@pytest.mark.parametrize("provider", ["custom_openai", "openrouter", "anthropic"])
async def test_a_stored_public_http_address_gets_nothing(names, here_is_public, monkeypatch, provider, open_mode):
    monkeypatch.setattr(settings, "allow_private_provider_urls", open_mode)
    with web(lambda path: (200, {}, CHAT)) as server:
        names["llm.example"] = ["127.0.0.1"]
        cfg = llm.LLMConfig(provider, "claude-haiku-5-5", "key-1", base_url=f"http://llm.example:{server.port}/v1")
        with pytest.raises(llm.LLMError, match="base_url is refused.*unencrypted"):
            await llm.chat(cfg, ASK, data_class="synthetic")
        names["llm.example"] = [PRIVATE, "127.0.0.1"]  # private when asked first, public for the SDK's own request
        monkeypatch.setattr(settings, "allowed_private_hosts", "llm.example")
        with pytest.raises(llm.LLMError):
            await llm.chat(cfg, ASK, data_class="synthetic")
        assert server.seen == []


@pytest.mark.parametrize("open_mode", [False, True])
async def test_a_permitted_private_model_server_answers_over_http(names, monkeypatch, open_mode):
    monkeypatch.setattr(settings, "allow_private_provider_urls", open_mode)
    with web(lambda path: (200, {}, CHAT)) as server:
        monkeypatch.setattr(settings, "allowed_private_hosts", f"127.0.0.1:{server.port}")
        assert await llm.chat(llm.LLMConfig("custom_openai", "m", "k", base_url=f"http://127.0.0.1:{server.port}/v1"), ASK, data_class="synthetic") == "hello"


@pytest.mark.parametrize("follow", [False, True])
async def test_a_redirect_from_https_to_http_carries_nothing(names, here_is_public, tmp_path, monkeypatch, follow):
    ca = Authority(tmp_path)
    monkeypatch.setattr(outbound, "_bundle", str(outbound.write_bundle(str(ca.pem), tmp_path)))
    names.update({"llm.example": ["127.0.0.1"], "other.example": ["127.0.0.1"]})
    with web() as plain, web(lambda path: (307, {"location": f"http://other.example:{plain.port}/v1"}, {}), tls=ca.server_context("llm.example")) as first:
        url = f"https://llm.example:{first.port}/v1"
        with pytest.raises(llm.LLMError):
            await llm.chat(llm.LLMConfig("custom_openai", "m", "k", base_url=url), ASK, data_class="synthetic")
        async with netguard.client(lib=httpx2, https_unless_private=True) as client:  # even an SDK that asked to follow it
            if follow:
                with pytest.raises(netguard.UnsafeURL):
                    await client.post(url, follow_redirects=True)
            else:
                assert (await client.post(url)).status_code == 307
        assert first.seen and plain.seen == []


@pytest.mark.skipif(not (PACKAGE_DIR / "harvester").is_dir(), reason="the harvester is not in this build")
def test_the_harvester_follows_no_redirect(monkeypatch):
    """Its own process has only the SDK's client, which follows them by default and would repeat the key."""
    monkeypatch.syspath_prepend(str(PACKAGE_DIR))
    from harvester.llm import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "key-1")
    monkeypatch.setenv("NO_PROXY", "*")
    with web() as other, web(lambda path: (307, {"location": f"http://127.0.0.1:{other.port}/x"}, {})) as first:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{first.port}")
        with pytest.raises(anthropic.APIStatusError) as exc:
            AnthropicProvider("claude-haiku-5-5").complete("s", "p", temperature=None, max_tokens=5, prompt_name="t")
        assert exc.value.status_code == 307 and first.seen and other.seen == []


# saved, tested, from the environment


@pytest.fixture()
def api():
    with TestClient(app) as c:
        sign_in(c, f"Model address {secrets.token_hex(3)}")
        yield c


def save(api, url, provider="custom_openai", model="m"):
    return api.post("/api/v1/credentials", json={"provider": provider, "secret": "k", "name": secrets.token_hex(3), "meta": {"base_url": url, "model": model}})


@pytest.mark.parametrize("open_mode", [False, True])
def test_saving_refuses_a_public_http_address(api, names, monkeypatch, open_mode):
    monkeypatch.setattr(settings, "allow_private_provider_urls", open_mode)
    monkeypatch.setattr(settings, "allowed_private_hosts", "llm.corp.example")
    names.update({"pub.example": [PUBLIC], "llm.corp.example": [PRIVATE]})
    for provider in ("custom_openai", "openai", "anthropic"):
        got = save(api, "http://pub.example/v1", provider)
        assert got.status_code == 422 and got.json()["detail"].startswith("base_url: ") and "https://" in got.json()["detail"]
        assert save(api, "https://pub.example/v1", provider).status_code == 200
        assert save(api, "http://llm.corp.example/v1", provider).status_code == 200


@pytest.mark.parametrize(("provider", "model"), [("custom_openai", "m"), ("custom_openai", ""), ("anthropic", "m")])
def test_the_test_button_refuses_a_stored_public_http_address(api, names, monkeypatch, provider, model):
    monkeypatch.setattr(settings, "allowed_private_hosts", "llm.corp.example")
    names["llm.corp.example"] = [PRIVATE]
    cred = save(api, "http://llm.corp.example/v1", provider, model).json()["id"]
    names["llm.corp.example"] = [PUBLIC]
    monkeypatch.setattr(httpx.AsyncClient, "send", lambda *a, **k: pytest.fail("must not connect"))
    got = api.post(f"/api/v1/credentials/{cred}/test").json()
    assert got["ok"] is False and got["detail"].startswith("Not tested: ") and "https://" in got["detail"]


def test_the_environments_address_is_not_taken_when_public_and_http(api, names, monkeypatch, caplog):
    names.update({"pub.example": [PUBLIC], "llm.corp.example": [PRIVATE]})
    monkeypatch.setattr(settings, "allowed_private_hosts", "llm.corp.example")
    monkeypatch.setattr(settings, "custom_openai_api_key", "hunter2")
    monkeypatch.setattr(settings, "custom_openai_model", "m")
    stored = []
    with session_scope() as db:
        for url in ("http://pub.example/v1", "http://llm.corp.example/v1", "https://pub.example/v1", "http://not-up-yet.example/v1"):
            monkeypatch.setattr(settings, "custom_openai_base_url", url)
            project = Project(name=url)
            db.add(project)
            db.flush()
            with caplog.at_level(logging.WARNING, logger="app"):
                caplog.clear()
                taken = "custom_openai" in seed.import_env_credentials(db, project)
                db.flush()
            stored.append((taken, db.query(Credential).filter_by(project_id=project.id, provider="custom_openai").count(), "CUSTOM_OPENAI_BASE_URL" in caplog.text))
            assert "hunter2" not in caplog.text
    # the last cannot be looked up yet (a model server still starting): kept, and checked again at every call
    assert stored == [(False, 0, True), (True, 1, False), (True, 1, False), (True, 1, False)]
