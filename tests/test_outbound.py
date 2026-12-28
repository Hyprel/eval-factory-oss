# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The company proxy and the company certificates (backend/app/outbound.py), against a real local proxy and real TLS
servers. The proxy looks names up by itself, so hosts such as api.vapi.ai lead to local servers here."""
import json
import os
import ssl
import subprocess
import sys
from pathlib import Path

import certifi
import fake_s3
import httpx
import httpx2
import pytest
import websockets
from app import netguard, outbound, recordings, voicesim
from app.config import settings
from app.providers import llm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from outbound_servers import Authority, inspecting_proxy, proxy, web

ROOT = Path(__file__).resolve().parents[1]
CHAT = {"id": "x", "object": "chat.completion", "created": 1, "model": "m", "type": "message", "role": "assistant", "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "hello"}], "usage": {"input_tokens": 1, "output_tokens": 1, "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}]}
ASK = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ("http_proxy", "https_proxy", "no_proxy", "allowed_private_hosts"):
        monkeypatch.setattr(settings, name, "")
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)
    monkeypatch.setattr(llm, "_http", None)
    monkeypatch.setattr(recordings, "_http", None)


@pytest.fixture()
def dns(monkeypatch):
    table: dict[str, str] = {}

    def resolve(host, port):
        if netguard.literal(host) is not None:
            return [host]
        if host not in table:
            raise netguard.Unresolved(f"{host} does not resolve")
        return [table[host]]

    monkeypatch.setattr(netguard, "_resolve", resolve)
    return table


@pytest.fixture()
def corp(tmp_path, monkeypatch):
    """The company's authority, trusted as EXTRA_CA_FILE makes it."""
    ca = Authority(tmp_path)
    monkeypatch.setattr(outbound, "_bundle", str(outbound.write_bundle(str(ca.pem), tmp_path)))
    return ca


# certificates


async def test_a_company_certificate_is_refused_without_the_file_and_accepted_with_it(tmp_path, monkeypatch):
    ca = Authority(tmp_path)
    monkeypatch.setattr(settings, "allow_private_provider_urls", True)
    with web(lambda path: (200, {}, CHAT), tls=ca.server_context("127.0.0.1")) as server:
        url = f"https://127.0.0.1:{server.port}/v1"
        cfg = llm.LLMConfig("custom_openai", "m", "k", base_url=url)

        async def every_client():
            async with outbound.client() as c, outbound.internal_client() as i, outbound.client(lib=httpx2) as sdk:
                for one in (c, i, sdk):
                    yield one.get(url)
            yield netguard.request("GET", url)
            yield llm.chat(cfg, ASK, data_class="synthetic")
            yield llm.chat(llm.LLMConfig("anthropic", "claude-haiku-5-5", "k", base_url=url), ASK, data_class="synthetic")

        async for call in every_client():
            with pytest.raises((httpx.ConnectError, httpx2.ConnectError, llm.LLMError)):
                await call
        assert server.seen == []
        monkeypatch.setattr(outbound, "_bundle", str(outbound.write_bundle(str(ca.pem), tmp_path)))
        calls = 0
        async for call in every_client():
            await call
            calls += 1
        assert calls == 6 and len(server.seen) >= 6


def test_the_public_authorities_stay_trusted(corp):
    public = ssl.create_default_context(cafile=certifi.where()).get_ca_certs(binary_form=True)
    both = outbound.ssl_context().get_ca_certs(binary_form=True)
    assert len(public) > 50 and set(public) < set(both) and len(both) == len(public) + 1
    assert outbound.ssl_context().verify_mode == ssl.CERT_REQUIRED and outbound.ssl_context().check_hostname


def test_only_certificates_are_copied_from_the_file(tmp_path):
    ca = Authority(tmp_path)
    ca.server_context("x.example")
    server = next(tmp_path.glob("server-*.pem"))  # holds a private key as well
    text = outbound.write_bundle(str(server), tmp_path).read_text()
    assert "PRIVATE KEY" in server.read_text() and "PRIVATE KEY" not in text


# the proxy, client by client


async def test_provider_calls_go_through_the_proxy(corp, monkeypatch):
    with web(tls=corp.server_context("api.vapi.ai")) as vapi, proxy({"api.vapi.ai": vapi.port}, auth="Basic dTpwQHNz") as p:
        monkeypatch.setattr(settings, "https_proxy", f"http://u:p%40ss@127.0.0.1:{p.port}")
        assert (await llm.http().get("https://api.vapi.ai/assistant", headers={"authorization": "Bearer key-1"})).status_code == 200
        assert p.seen == ["CONNECT api.vapi.ai:443 HTTP/1.1"] and "key-1" not in str(p.headers)  # the key stays inside the TLS tunnel
        assert vapi.seen[0][2]["authorization"] == "Bearer key-1"


async def test_netguard_and_the_model_sdks_go_through_the_proxy_by_name(corp, dns, monkeypatch):
    hosts = ("api.openai.com", "api.anthropic.com", "openrouter.ai", "llm.example")
    with web(lambda path: (200, {}, CHAT), tls=corp.server_context(*hosts)) as server, proxy(dict.fromkeys(hosts, server.port)) as p:
        monkeypatch.setattr(settings, "https_proxy", p.url)
        dns["llm.example"] = "93.184.216.34"
        monkeypatch.setattr(settings, "allowed_private_hosts", "llm.example")
        assert (await netguard.request("GET", "https://llm.example/x")).status_code == 200
        for provider, model, base in (("openai", "gpt-4.1", ""), ("anthropic", "claude-haiku-5-5", ""), ("openrouter", "m", ""), ("custom_openai", "m", "https://llm.example/v1")):
            assert await llm.chat(llm.LLMConfig(provider, model, "k", base_url=base), ASK, data_class="synthetic") == "hello", provider
        assert {line.split()[1] for line in p.seen} == {h + ":443" for h in hosts}
        assert all(line.startswith("CONNECT ") for line in p.seen)


async def test_recording_links_go_through_the_proxy(corp, dns, monkeypatch):
    dns["cdn.example"] = "93.184.216.34"
    with web(lambda path: (200, {}, b"RIFFaudio"), tls=corp.server_context("cdn.example")) as server, proxy({"93.184.216.34": server.port}) as p:
        monkeypatch.setattr(settings, "https_proxy", p.url)
        assert await recordings.download("https://cdn.example/a.wav") == b"RIFFaudio"
        assert p.seen == ["CONNECT 93.184.216.34:443 HTTP/1.1"] and server.seen[0][2]["host"] == "cdn.example"


async def test_the_voice_socket_goes_through_the_proxy_with_the_company_certificate(corp, monkeypatch):
    async def echo(ws):
        await ws.send("ready")

    async with websockets.serve(echo, "127.0.0.1", 0, ssl=corp.server_context("api.elevenlabs.io")) as server:
        with proxy({"api.elevenlabs.io": server.sockets[0].getsockname()[1]}) as p:
            monkeypatch.setattr(settings, "https_proxy", p.url)
            url = "wss://api.elevenlabs.io/v1/convai/conversation"
            async with voicesim.websockets.connect(url, **outbound.websocket_options(url)) as ws:
                assert await ws.recv() == "ready"
            assert p.seen == ["CONNECT api.elevenlabs.io:443 HTTP/1.1"]
    monkeypatch.setattr(settings, "no_proxy", "elevenlabs.io")
    assert outbound.websocket_options(url)["proxy"] is None
    assert outbound.websocket_options("ws://stub:9100/x") == {"proxy": None}  # no TLS, no HTTP_PROXY


async def test_a_proxy_that_refuses_us_does_not_show_its_password(dns, monkeypatch):
    dns["llm.example"] = "93.184.216.34"
    with proxy({}, auth="Basic nope") as p:
        monkeypatch.setattr(settings, "https_proxy", f"http://user:hunter2@127.0.0.1:{p.port}")
        monkeypatch.setattr(settings, "http_proxy", settings.https_proxy)
        with pytest.raises(httpx.ProxyError) as exc:
            await netguard.request("GET", "https://llm.example/")
        assert "hunter2" not in repr(exc.value) + repr(netguard.check("https://llm.example/")) + repr(settings)


# netguard with a proxy


async def test_private_addresses_never_reach_the_proxy(dns, monkeypatch):
    """A listed private host is called directly, on the checked address; an unlisted one is refused, not handed on."""
    with web() as inside, proxy({}) as p:
        monkeypatch.setattr(settings, "http_proxy", p.url)
        monkeypatch.setattr(settings, "https_proxy", p.url)
        dns["llm.corp.example"] = "10.0.0.5"
        for url in ("https://llm.corp.example/", "https://10.0.0.5/", "http://169.254.169.254/", "https://127.0.0.1/", "http://2852039166/", "https://auth/"):
            with pytest.raises(netguard.UnsafeURL):
                await netguard.request("GET", url)
        monkeypatch.setattr(settings, "allowed_private_hosts", f"llm.corp.example, 127.0.0.1:{inside.port}")
        target = netguard.check("https://llm.corp.example/")
        assert target.proxy is None and target.ips == ["10.0.0.5"]
        assert (await netguard.request("GET", f"http://127.0.0.1:{inside.port}/")).status_code == 200
        monkeypatch.setattr(settings, "allow_private_provider_urls", True)
        assert netguard.check("https://llm.corp.example/").proxy is None
        assert p.seen == []


def test_names_only_the_proxy_can_look_up(dns, monkeypatch):
    monkeypatch.setattr(settings, "https_proxy", "http://proxy.example:3128")
    with pytest.raises(netguard.UnsafeURL, match="ALLOWED_PRIVATE_HOSTS"):
        netguard.check("https://jenkins.corp.example/")  # the proxy may well reach it: not without the operator's word
    for host in netguard.PROVIDER_HOSTS:
        assert netguard.check(f"https://{host}/").proxy
        with pytest.raises(netguard.UnsafeURL):
            netguard.check(f"http://{host}/")
    monkeypatch.setattr(settings, "allowed_private_hosts", "hooks.slack.com:443")
    assert netguard.check("https://hooks.slack.com/services/x").proxy
    with pytest.raises(netguard.UnsafeURL):
        netguard.check("https://hooks.slack.com:8443/")
    monkeypatch.setattr(settings, "https_proxy", "")
    with pytest.raises(netguard.UnsafeURL):
        netguard.check("https://hooks.slack.com/services/x")


def test_an_unlisted_host_gets_https_on_443_and_nothing_else(dns, monkeypatch):
    monkeypatch.setattr(settings, "http_proxy", "http://proxy.example:3128")
    monkeypatch.setattr(settings, "https_proxy", "http://proxy.example:3128")
    dns.update({"rebind.example": "93.184.216.34", "six.example": "2606:4700::1", "api.openai.com": "93.184.216.35"})
    for url in ("http://rebind.example/", "https://rebind.example:22/", "https://rebind.example:8443/", "http://rebind.example:443/", "http://93.184.216.34/", "https://93.184.216.34:22/",
                "http://0x08080808/", "https://api.openai.com:22/", "http://api.openai.com/", "https://six.example/"):
        with pytest.raises(netguard.ProxyRefused, match="ALLOWED_PRIVATE_HOSTS"):
            netguard.check(url)
    assert netguard.check("https://rebind.example/").proxy and not netguard.check("https://rebind.example/").by_name
    assert netguard.check("https://api.openai.com/").by_name
    monkeypatch.setattr(settings, "no_proxy", "rebind.example")
    assert netguard.check("http://rebind.example/").proxy is None
    monkeypatch.setattr(settings, "no_proxy", "")
    monkeypatch.setattr(settings, "allowed_private_hosts", "rebind.example:8080, six.example")
    assert netguard.check("http://rebind.example:8080/").by_name and netguard.check("https://six.example/").by_name
    with pytest.raises(netguard.ProxyRefused):
        netguard.check("http://rebind.example/")


async def test_an_inspecting_proxy_cannot_be_led_inside(corp, dns, monkeypatch):
    """The review's attack. The proxy opens TLS itself and checks no certificate, so ours looks fine whoever answered;
    and it finds the hostile name at an internal server. Every client asks it for the address we checked instead."""
    secret = b'{"internal": "SECRET"}'
    with web(lambda path: (200, {}, secret), tls=corp.server_context("vault.corp.example")) as inside, web(lambda path: (200, {}, b"RIFFpublic"), tls=corp.server_context("x")) as outside:
        with inspecting_proxy({"evil.example": inside.port, "93.184.216.34": outside.port, "api.openai.com": outside.port}, corp) as p:
            monkeypatch.setattr(settings, "https_proxy", p.url)
            dns["evil.example"] = "93.184.216.34"
            assert (await netguard.request("GET", "https://evil.example/")).content == b"RIFFpublic"
            assert await recordings.download("https://evil.example/a.wav") == b"RIFFpublic"
            for provider in ("custom_openai", "openrouter", "anthropic"):
                with pytest.raises(llm.LLMError) as exc:  # the public server speaks no model API
                    await llm.chat(llm.LLMConfig(provider, "claude-haiku-5-5", "k", base_url="https://evil.example/v1"), ASK, data_class="synthetic")
                assert "SECRET" not in str(exc.value)
            assert inside.seen == [] and len(outside.seen) >= 5 and set(p.seen) == {"93.184.216.34:443"}
            assert {h["host"] for _, _, h in outside.seen} == {"evil.example"} and set(p.names) == {"evil.example"}  # Host and TLS name kept
            # the control: a listed host goes by name, so this proxy does lead it inside, as the operator asked
            monkeypatch.setattr(settings, "allowed_private_hosts", "evil.example")
            assert (await netguard.request("GET", "https://evil.example/")).content == secret
            assert p.seen[-1] == "evil.example:443" and len(inside.seen) == 1


async def test_a_recording_redirect_is_pinned_again_through_the_proxy(corp, dns, monkeypatch):
    dns.update({"cdn.example": "93.184.216.34", "evil.example": "93.184.216.35"})
    with web(lambda path: (302, {"location": "https://evil.example/b"}, b""), tls=corp.server_context("cdn.example")) as first, \
            web(lambda path: (200, {}, b"RIFFaudio"), tls=corp.server_context("evil.example")) as second, proxy({"93.184.216.34": first.port, "93.184.216.35": second.port}) as p:
        monkeypatch.setattr(settings, "https_proxy", p.url)
        assert await recordings.download("https://cdn.example/a") == b"RIFFaudio"
        assert p.seen == ["CONNECT 93.184.216.34:443 HTTP/1.1", "CONNECT 93.184.216.35:443 HTTP/1.1"]


async def test_the_certificate_must_be_the_names_own_through_the_proxy(corp, dns, monkeypatch):
    dns["llm.example"] = "93.184.216.34"
    with web(tls=corp.server_context("other.example", "93.184.216.34")) as server, proxy({"93.184.216.34": server.port}) as p:
        monkeypatch.setattr(settings, "https_proxy", p.url)
        with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
            await netguard.request("GET", "https://llm.example/")
        assert server.seen == []


async def test_the_proxy_gets_a_listed_host_in_the_spelling_that_was_checked(corp, dns, monkeypatch):
    dns["llm.example"] = "93.184.216.34"
    with web(tls=corp.server_context("llm.example")) as server, proxy({"llm.example": server.port, "8.8.8.8": server.port}) as p:
        monkeypatch.setattr(settings, "https_proxy", p.url)
        monkeypatch.setattr(settings, "allowed_private_hosts", "llm.example")
        assert (await netguard.request("GET", "https://LLM.example./a")).status_code == 200
        with pytest.raises(httpx.HTTPError):
            await netguard.request("GET", "https://0x08080808/b")
        assert p.seen == ["CONNECT llm.example:443 HTTP/1.1", "CONNECT 8.8.8.8:443 HTTP/1.1"]


# the voice socket


async def test_the_voice_socket_dials_elevenlabs_only(monkeypatch):
    dialled = []

    async def connect(url, **kw):
        dialled.append(url)
        raise OSError("no line")

    monkeypatch.setattr(voicesim.websockets, "connect", connect)
    for url, ok in (("wss://api.elevenlabs.io/v1/convai/conversation?x=1", True), ("wss://api.eu.elevenlabs.io/v1/x", True), ("wss://evil.example/x", False), ("wss://elevenlabs.io.evil.example/", False),
                    ("wss://api.elevenlabs.io:22/", False), ("ws://api.elevenlabs.io/", False), ("wss://api.elevenlabs.io@evil.example/", False), ("wss://169.254.169.254/", False)):
        async def signed(self, agent_id, url=url):
            return url

        monkeypatch.setattr(voicesim.ElevenLabsClient, "signed_url", signed)
        dialled.clear()
        with pytest.raises(voicesim.VoiceSimError, match="Could not reach" if ok else "not its own"):
            await voicesim._place_once("k", "a", None, {}, 1, 1.0, "v", lambda msg: None)
        assert dialled == ([url] if ok else []), url


async def test_the_voice_socket_follows_no_redirect():
    with web() as inside, web(lambda path: (302, {"location": f"ws://127.0.0.1:{inside.port}/x"}, b"")) as first:
        with pytest.raises(Exception, match="redirects"):
            await websockets.connect(f"ws://127.0.0.1:{first.port}/", proxy=None)
        assert len(first.seen) == 1 and inside.seen == []


# which calls skip the proxy


@pytest.mark.parametrize(("no_proxy", "host", "port", "direct"), [
    ("", "api.example.com", 443, False), ("*", "api.example.com", 443, True), ("example.com", "api.example.com", 443, True), (".example.com", "api.example.com", 443, True),
    ("*.example.com", "api.example.com", 443, True), ("example.com", "badexample.com", 443, False), ("example.com", "example.com", 443, True), ("EXAMPLE.com.", "api.example.com.", 443, True),
    ("example.com:8443", "example.com", 443, False), ("example.com:443", "example.com", 443, True), ("10.0.0.0/8", "10.2.3.4", 443, True), ("10.0.0.0/8", "11.2.3.4", 443, False),
    ("10.0.0.5", "10.0.0.5", 443, True), ("fd00::/8", "fd12::1", 443, True), ("[fd12::1]:443", "fd12::1", 443, True), ("", "localhost", 80, True), ("", "127.0.0.9", 80, True), ("", "::1", 80, True),
    ("", "169.254.169.254", 80, True), ("", "metadata.google.internal", 80, True),
])
def test_no_proxy(monkeypatch, no_proxy, host, port, direct):
    monkeypatch.setattr(settings, "http_proxy", "http://p.example:1")
    monkeypatch.setattr(settings, "https_proxy", "http://p.example:1")
    monkeypatch.setattr(settings, "no_proxy", no_proxy)
    assert (outbound.proxy_for("https", host, port) is None) is direct


# a whole server process


def run(code: str, tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """`code` in a fresh process that starts as the server does, with these settings and none of the caller's."""
    drop = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "EXTRA_CA_FILE", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "AWS_CA_BUNDLE")
    base = {k: v for k, v in os.environ.items() if k.upper() not in drop}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT / "backend", capture_output=True, text=True, timeout=120,
                          env=base | {"DATA_DIR": str(tmp_path / "data")} | env)


OWN_SERVICES = """
import asyncio, json, socket
real = socket.getaddrinfo
socket.getaddrinfo = lambda host, *a, **k: real("127.0.0.1" if host in ("sign-in.example", "box.example", b"sign-in.example", b"box.example") else host, *a, **k)
import httpx, os
from app import deps
from app.eval import sandbox
from app.main import app

async def main():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://bench.example") as c:
        return {"proxied": (await c.get("/api/auth/get-session", headers={"cookie": "session=secret-1"})).status_code,
                "looked_up": await deps.auth_get("get-session", "session=secret-2"),
                "health": (await c.get("/api/health")).json()["auth"],
                "sandbox": (await sandbox._run_remote("http://box.example:%s", "token-3", b"{}"))["result"]}

out = asyncio.run(main())
try:  # the same address from a client that follows the environment: this is what must not happen
    httpx.get(os.environ["AUTH_URL"] + "/control")
except httpx.HTTPError:
    pass
print(json.dumps(out))
"""


def test_our_own_services_are_never_called_through_the_proxy(tmp_path):
    """They carry session cookies and tokens. The proxy is set in the settings and the environment, NO_PROXY is not, and
    neither service has a name that looks local."""
    with web(lambda path: (200, {}, {"user": 1})) as auth, web(lambda path: (200, {}, {"result": True})) as box, proxy({}) as p:
        out = run(OWN_SERVICES.replace("%s", str(box.port)), tmp_path, HTTP_PROXY=p.url, HTTPS_PROXY=p.url, http_proxy=p.url,
                  AUTH_URL=f"http://sign-in.example:{auth.port}")
        assert out.returncode == 0, out.stderr[-2000:]
        assert json.loads(out.stdout.splitlines()[-1]) == {"proxied": 200, "looked_up": {"user": 1}, "health": "ok", "sandbox": True}
        assert [s[1] for s in auth.seen] == ["/api/auth/get-session", "/api/auth/get-session", "/healthz", "/control"]
        assert box.seen[0][2]["X-Sandbox-Token"] == "token-3"
        assert p.seen == []


def test_a_client_that_follows_the_environment_would_use_the_proxy(tmp_path):
    """The control for the test above: it can fail."""
    with proxy({}) as p:
        out = run("import app.config, httpx; print(httpx.get('http://elsewhere.example/x').status_code)", tmp_path, HTTP_PROXY=p.url)
        assert out.stdout.strip() == "502" and p.seen == ["GET http://elsewhere.example/x HTTP/1.1"], out.stderr[-1000:]


TRACING = """
import app.config, json, os
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
span = TracerProvider().get_tracer("t").start_span("one")
span.end()
# SSL_CERT_FILE would reach libpq too: the database trusts DATABASE_CA_FILE only
print(OTLPSpanExporter(endpoint="https://langfuse.example/v1/traces", timeout=1).export([span]).name, os.environ.get("SSL_CERT_FILE"))
"""


def test_langfuse_tracing_uses_the_proxy_and_the_company_certificate(tmp_path):
    ca = Authority(tmp_path)
    with web(tls=ca.server_context("langfuse.example")) as server, proxy({"langfuse.example": server.port}) as p:
        assert run(TRACING, tmp_path, HTTPS_PROXY=p.url).stdout.split() == ["FAILURE", "None"]
        assert server.seen == []
        assert run(TRACING, tmp_path, HTTPS_PROXY=p.url, EXTRA_CA_FILE=str(ca.pem)).stdout.split() == ["SUCCESS", "None"]
        assert server.seen and {line.split()[1] for line in p.seen} == {"langfuse.example:443"}


S3 = """
from app import recording_store
recording_store.check_startup()
store = recording_store.get_store()
wav = b"RIFF" + (60000).to_bytes(4, "little") + b"WAVE" + bytes(59992)
uri = store.put(1, 2, wav)
assert store.get(uri) == wav and store.read_range(uri, 0, 4) == b"RIFF" and b"".join(store.open(uri)) == wav
store.delete(uri)
print("exists" if store.exists(uri) else "gone")
"""


def test_s3_recordings_use_the_proxy_and_the_company_certificate(tmp_path):
    ca = Authority(tmp_path)
    with fake_s3.running() as s3:
        s3.socket = ca.server_context("minio.example").wrap_socket(s3.socket, server_side=True, do_handshake_on_connect=False)
        with proxy({"minio.example": s3.server_address[1]}) as p:
            env = {"HTTPS_PROXY": p.url, "RECORDINGS_BUCKET": f"s3://{s3.bucket}", "S3_ENDPOINT_URL": "https://minio.example", "RECORDINGS_CACHE_MAX_MB": "0",
                   "S3_ACCESS_KEY_ID": fake_s3.KEY_ID, "S3_SECRET_ACCESS_KEY": fake_s3.SECRET}
            out = run(S3, tmp_path, EXTRA_CA_FILE=str(ca.pem), **env)
            assert out.stdout.strip() == "gone", out.stderr[-2000:]
            assert {m for m, _, _ in s3.requests} >= {"PUT", "GET", "DELETE"} and {line.split()[1] for line in p.seen} == {"minio.example:443"}
            before = len(s3.requests)
            untrusted = run("from app import recording_store; recording_store.get_store().ping()", tmp_path, **env)
            assert "CERTIFICATE_VERIFY_FAILED" in untrusted.stderr and len(s3.requests) == before


GCS = """
from app import recording_store
store = recording_store.get_store()
store.ping()
print(store.read_range("gs://corp-bucket/recordings/p1/call-1.wav", 0, 3))
"""


def test_gcs_recordings_use_the_proxy_and_the_company_certificate(tmp_path):
    """The token request of a mounted key file and the storage calls."""
    ca = Authority(tmp_path)
    key = rsa.generate_private_key(65537, 2048).private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    key_file = tmp_path / "gcs.json"
    key_file.write_text(json.dumps({"type": "service_account", "project_id": "p", "private_key_id": "k", "private_key": key, "client_id": "1",
                                    "client_email": "sa@p.example", "token_uri": "https://oauth2.googleapis.com/token"}))
    hosts = ("oauth2.googleapis.com", "storage.googleapis.com")

    def answer(path):
        if path == "/token":
            return 200, {}, {"access_token": "t-1", "expires_in": 3600, "token_type": "Bearer"}
        if "alt=media" in path:
            return 206, {"content-type": "audio/wav", "content-range": "bytes 0-2/9"}, b"RIF"
        return 200, {}, {"kind": "storage#objects", "items": []}

    with web(answer, tls=ca.server_context(*hosts)) as server, proxy(dict.fromkeys(hosts, server.port)) as p:
        out = run(GCS, tmp_path, HTTPS_PROXY=p.url, EXTRA_CA_FILE=str(ca.pem), RECORDINGS_BUCKET="gs://corp-bucket", RECORDINGS_CACHE_MAX_MB="0",
                  GOOGLE_APPLICATION_CREDENTIALS=str(key_file))
        assert out.stdout.strip() == "b'RIF'", out.stderr[-2000:]
        assert {line.split()[1] for line in p.seen} == {h + ":443" for h in hosts}
        assert any(headers.get("authorization") == "Bearer t-1" for _, _, headers in server.seen)


@pytest.mark.parametrize("entry", ["app.main", "app.migrate", "app.db", "app.netguard", "app.providers.llm", "app.recording_store", "app.deps", "app.seed"])
def test_every_way_into_the_app_applies_the_settings(tmp_path, entry):
    """Whatever a script or a command imports first; and no import order is a cycle."""
    ca = Authority(tmp_path)
    out = run(f"import {entry}, os; from app import outbound; print(bool(outbound._bundle), outbound.proxy_for('https', 'x.example', 443), os.environ['REQUESTS_CA_BUNDLE'] == outbound._bundle)",
              tmp_path, HTTPS_PROXY="http://proxy.example:3128", EXTRA_CA_FILE=str(ca.pem))
    assert out.stdout.split() == ["True", "http://proxy.example:3128", "True"], out.stderr[-1500:]


def test_what_other_libraries_read(tmp_path):
    code = "import app.config, os, json, httpx; httpx.Client(); print(json.dumps({k: os.environ.get(k) for k in ('http_proxy', 'HTTPS_PROXY', 'no_proxy')}))"
    out = json.loads(run(code, tmp_path, HTTP_PROXY="http://proxy.example:3128", NO_PROXY=".corp.example, fd00::/8,10.0.0.0/8", AUTH_URL="http://auth:3001").stdout)
    skip = out["no_proxy"].split(",")
    assert out["http_proxy"] == "http://proxy.example:3128" and out["HTTPS_PROXY"] is None
    assert {"127.0.0.1", "auth", "169.254.169.254", ".corp.example", "10.0.0.0/8"} <= set(skip) and "fd00::/8" not in skip
    assert json.loads(run(code, tmp_path, HTTPS_PROXY="http://p:1", NO_PROXY="a.example,*").stdout)["no_proxy"] == "*"
    # nothing set, or set to nothing: the environment is left alone
    assert json.loads(run(code, tmp_path, HTTP_PROXY="", HTTPS_PROXY=" ", NO_PROXY="", EXTRA_CA_FILE="", ALLOWED_PRIVATE_HOSTS="").stdout) == {"http_proxy": None, "HTTPS_PROXY": " ", "no_proxy": None}


@pytest.mark.parametrize(("name", "value", "word"), [
    ("HTTPS_PROXY", "socks5://user:hunter2@p.example:1080", "SOCKS is not supported"), ("HTTP_PROXY", "http://user:hunter2@", "write it like"), ("HTTP_PROXY", "http://user:hunter2@p.example:x", "write it like"),
    ("HTTPS_PROXY", "http://user:hunt/er2@p.example:3128", "percent-encode"), ("HTTPS_PROXY", "proxy.example:3128", "write it like http://"), ("HTTPS_PROXY", "user:hunter2@p.example:3128", "write it like http://"),
    ("NO_PROXY", "10.0.0.0/99", "not a host name"), ("NO_PROXY", "a.example,http://user:hunter2@p.example", "entry 2"), ("NO_PROXY", "http://user:hunter2,x@p.example", "entry 1"),
    ("ALLOWED_PRIVATE_HOSTS", "https://user:hunter2@llm.example/", "entry 1"), ("ALLOWED_PRIVATE_HOSTS", "llm.example,user:hunter2@llm.example", "entry 2"), ("NO_PROXY", "http://a.example", "without http://"),
    ("EXTRA_CA_FILE", "/nonexistent/ca.pem", "cannot be read"), ("EXTRA_CA_FILE", str(ROOT / "pyproject.toml"), "-----BEGIN CERTIFICATE-----"),
    ("ALLOWED_PRIVATE_HOSTS", "10.0.0.5,169.254.169.254", "metadata"),
])
def test_a_bad_value_stops_the_start_with_one_line(tmp_path, name, value, word):
    out = run("import app.main", tmp_path, **{name: value})
    assert out.returncode == 1 and out.stdout == ""
    lines = [line for line in out.stderr.splitlines() if line.strip()]
    assert len(lines) == 1 and lines[0].startswith(f"voice-bench: refusing to start: {name}") and word in lines[0], out.stderr
    assert "hunter2" not in out.stderr and "er2@" not in out.stderr


# no way around


def test_no_module_builds_a_client_of_its_own():
    """A new httpx, requests or websocket call must go through outbound or netguard, or it skips the proxy, the company
    certificates and the address check."""
    import re

    allowed = {"outbound.py", "netguard.py"}
    found = []
    for path in sorted((ROOT / "backend" / "app").rglob("*.py")):
        if path.name in allowed:
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"httpx2?\.(Async)?(Client|HTTPTransport)\(|httpx2?\.(get|post|put|request|stream)\(|\brequests\.(get|post|put|request|Session)\(|urlopen\(|verify\s*=\s*False|CERT_NONE", line) and "transport=_NoSyncCalls()" not in line:
                found.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
            if "websockets.connect(" in line and "outbound.websocket_options(" not in line:
                found.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert found == []
