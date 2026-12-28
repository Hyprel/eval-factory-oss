# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ALLOWED_PRIVATE_HOSTS (backend/app/netguard.py): what it opens, and the attacks it must not open anything to."""
import asyncio
import socket

import httpx
import httpx2
import pytest
from app import netguard, outbound, private_hosts, recordings
from app.config import settings
from app.providers import llm
from outbound_servers import Authority, web

METADATA = "169.254.169.254"


@pytest.fixture(autouse=True)
def net(monkeypatch):
    """A strict server on a pretend network: names resolve to what the test says, each lookup taking the next answer."""
    table: dict[str, list[list[str]]] = {}

    def fake(host, port, *a, **kw):
        answers = table.get(host)
        if answers is None:
            try:
                socket.inet_pton(socket.AF_INET6 if ":" in host else socket.AF_INET, host)
            except OSError:
                raise socket.gaierror(8, "not known") from None
            ips = [host]
        else:
            ips = answers.pop(0) if len(answers) > 1 else answers[0]
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    for name in ("http_proxy", "https_proxy", "no_proxy", "allowed_private_hosts"):
        monkeypatch.setattr(settings, name, "")
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)
    monkeypatch.setattr(settings, "auth_url", "http://auth:3001")
    monkeypatch.setattr(settings, "sandbox_url", "http://sandbox:8780")
    netguard._own_cache.clear()

    class Net:
        def names(self, **hosts):
            for host, ips in hosts.items():
                table[host.replace("__", "-").replace("_", ".")] = [ips.split()]

        def answers(self, host, *each):
            table[host] = [ips.split() for ips in each]

        def allow(self, value):
            monkeypatch.setattr(settings, "allowed_private_hosts", value)
            netguard._own_cache.clear()

    yield Net()
    netguard._own_cache.clear()


def refused(url):
    with pytest.raises(netguard.UnsafeURL) as exc:
        netguard.check(url)
    return str(exc.value)


# what an entry opens


def test_a_listed_name_opens_that_name_and_port_only(net):
    net.names(llm_corp_example="10.20.0.5", other_corp_example="10.20.0.5")
    refused("http://llm.corp.example:8000/v1")
    net.allow("llm.corp.example:8000")
    assert netguard.check("http://llm.corp.example:8000/v1").ips == ["10.20.0.5"]
    for url in ("http://llm.corp.example:22/", "http://llm.corp.example/", "https://llm.corp.example/", "http://other.corp.example:8000/",
                "http://10.20.0.5:8000/", "http://x.llm.corp.example:8000/", "http://llm.corp.example.evil.example:8000/"):
        refused(url)
    net.allow("llm.corp.example")
    assert netguard.check("https://llm.corp.example/").ips and netguard.check("http://llm.corp.example:9000/").ips


def test_a_listed_ip_and_range(net):
    net.names(a_example="10.20.3.4", b_example="10.21.0.1")
    net.allow("10.20.0.0/16:8000, 192.168.7.7, [fd12::5]:443, fd34::/64")
    for url in ("http://10.20.9.9:8000", "http://a.example:8000", "http://192.168.7.7:1234", "https://[fd12::5]/", "http://[fd34::9]:1"):
        assert netguard.check(url).ips, url
    for url in ("http://10.20.9.9:8001", "http://10.21.0.1:8000", "http://b.example:8000", "http://192.168.7.8", "https://[fd12::6]/", "http://[fd12::5]/", "http://[fd35::9]:1"):
        refused(url)


def test_ipv4_behind_nat64_is_judged_as_that_ipv4(net):
    """On an IPv6-only network DNS answers 64:ff9b::/96 addresses for every IPv4 host."""
    net.names(pub_example="64:ff9b::808:808", llm_example="64:ff9b::a14:5")
    assert netguard.check("https://pub.example/").ips == ["64:ff9b::808:808"]
    refused("http://llm.example/")
    net.allow("10.20.0.0/16")
    assert netguard.check("http://llm.example/").ips


@pytest.mark.parametrize("provider", ["anthropic", "custom_openai"])
def test_a_model_sdk_sends_through_our_client(monkeypatch, provider):
    """After an upgrade, say: an SDK that built a client of its own would call around netguard and the proxy."""
    seen: list[str] = []

    def answer(request):
        seen.append(request.url.host)
        return httpx2.Response(418, json={"error": {"message": "seen"}})

    async def allowed(cfg):
        return None

    monkeypatch.setattr(llm, "guard", allowed)  # the address is not the point here
    monkeypatch.setattr(llm.netguard, "client", lambda **kwargs: httpx2.AsyncClient(transport=httpx2.MockTransport(answer)))
    with pytest.raises(llm.LLMError, match="seen"):
        asyncio.run(llm.chat_turn(llm.LLMConfig(provider, "m", "k", "http://127.0.0.1:9/v1"), [{"role": "user", "content": "hi"}], data_class="synthetic"))
    assert seen == ["127.0.0.1"]


def test_a_name_with_one_address_outside_the_list_is_refused(net):
    net.names(mixed_example="10.20.0.5 10.99.0.1")
    net.allow("10.20.0.0/16")
    refused("http://mixed.example/")


def test_internal_suffixes_need_the_list(net):
    net.names(host_docker_internal="192.168.65.254", llm_corp_internal="10.0.0.9", pub_internal="93.184.216.34", nas_local="192.168.1.5")
    for host in ("host.docker.internal", "llm.corp.internal", "pub.internal", "nas.local"):
        refused(f"http://{host}/")
    net.allow("host.docker.internal:11434, 10.0.0.0/24, pub.internal, nas.local")
    assert netguard.check("http://host.docker.internal:11434/v1").ips == ["192.168.65.254"]
    for host in ("llm.corp.internal", "pub.internal", "nas.local"):
        assert netguard.check(f"http://{host}/").ips
    refused("http://host.docker.internal:5432/")


def test_spelling_of_the_host_does_not_matter(net):
    """Trailing dots, capitals, full-width letters and odd IP forms are one host, for the list as for the address."""
    net.names(llm_corp_example="10.20.0.5")
    net.allow("LLM.Corp.Example., 10.0.0.5:80")
    for url in ("http://llm.corp.example./", "http://LLM.CORP.EXAMPLE/", "http://ｌｌｍ.corp.example/", "http://167772165/", "http://0x0a.5/",
                "http://012.0.0.5/", "http://10.5/", "http://[::ffff:10.0.0.5]/", "http://[::ffff:a00:5]/", "http://10.0.0.5./"):
        target = netguard.check(url)
        assert target.ips in (["10.20.0.5"], ["10.0.0.5"]), url


# what no entry opens


EVERYTHING = "10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, 100.64.0.0/10, fc00::/7, listed.example"


@pytest.mark.parametrize("url", [
    "http://169.254.169.254/latest/meta-data", "http://[fd00:ec2::254]/", "http://[fd00:ec2::23]/", "http://100.100.100.200/", "http://168.63.129.16/",
    "http://2852039166/", "http://0xa9.0xfe.0xa9.0xfe/", "http://0251.0376.0251.0376/", "http://169.254.43518/", "http://169.254.169.254./",
    "http://[::ffff:169.254.169.254]/", "http://[::ffff:a9fe:a9fe]/", "http://[64:ff9b::a9fe:a9fe]/", "http://[fe80::1]/", "http://[fe80::1%25eth0]/",
    "http://１６９.254.169.254/", "http://metadata/", "http://metadata.google.internal./", "http://METADATA.goog/",
    "http://127.0.0.1/", "http://127.1:8765/", "http://2130706433/", "http://0x7f.1/", "http://0177.0.0.1/", "http://127.0.0.1./", "http://[::1]/",
    "http://[::ffff:127.0.0.1]/", "http://[::ffff:7f00:1]/", "http://[64:ff9b::7f00:1]/", "http://[::127.0.0.1]/", "http://localhost/", "http://localhost./",
    "http://x.localhost/", "http://ｌocalhost/", "http://0/", "http://0.0.0.0/", "http://[::]/", "http://224.0.0.1/", "http://255.255.255.255/", "http://240.0.0.1/",
    "http://[2002:7f00:1::]/", "http://[fec0::1]/", "http://1.2.3.4.5/", "http://0x/", "http://999.1.1.1/", "http://auth/", "http://AUTH.:3001/", "http://backend:8765/",
    "http://postgres:5432/", "http://sandbox:8780/run", "http://web:8080/", "http://a@auth:3001/", "http://10.0.0.1@127.0.0.1/", "http://listed.example\\@127.0.0.1/",
])
def test_never_open_even_with_every_private_range_listed(net, url):
    net.names(auth="172.18.0.3", listed_example="10.0.0.1")
    net.allow(EVERYTHING)
    assert netguard.check("http://listed.example/").ips  # the list does work
    refused(url)


@pytest.mark.parametrize("ip", [METADATA, "fd00:ec2::254", "100.100.100.200", "168.63.129.16", "127.0.0.1", "::1", "::ffff:127.0.0.1", "0.0.0.0", "fe80::1", "fec0::1", "64:ff9b::a9fe:a9fe"])
def test_a_listed_name_that_resolves_there_is_refused(net, ip):
    net.allow(EVERYTHING)
    net.names(listed_example=ip)
    refused("http://listed.example/")
    net.names(listed_example=f"10.0.0.1 {ip}")
    refused("http://listed.example/")


def test_our_own_services_are_closed_by_address_too(net):
    """A range that covers the compose network must not open the sign-in service or the sandbox by IP or another name."""
    net.names(auth="172.18.0.3", sandbox="172.19.0.2", postgres="172.18.0.2", backend="172.18.0.4", web="172.18.0.5",
              voice__bench__auth__1="172.18.0.3", evil_example="172.19.0.2", llm_example="172.18.0.9")
    net.allow("172.16.0.0/12, voice-bench-auth-1, evil.example")
    for url in ("http://172.18.0.3:3001/", "http://172.18.0.3/", "http://172.19.0.2:8780/run", "http://172.18.0.2:5432/", "http://172.18.0.4:8765/", "http://172.18.0.5:8080/",
                "http://voice-bench-auth-1:3001/", "http://evil.example:8780/", "http://[::ffff:172.18.0.3]:3001/", "http://2886860803:3001/"):
        refused(url)
    assert netguard.check("http://llm.example/").ips  # a neighbour that is not ours


def test_services_under_the_operators_own_names_are_closed_on_their_port(net, monkeypatch):
    monkeypatch.setattr(settings, "auth_url", "http://sso.corp.example:3001")
    monkeypatch.setattr(settings, "sandbox_url", "http://10.0.0.8:8780")
    monkeypatch.setattr(settings, "database_url", "postgresql://u:p@db.corp.example:5433/x")
    net.names(sso_corp_example="10.0.0.7", db_corp_example="10.0.0.6")
    net.allow("10.0.0.0/8, sso.corp.example")
    for url in ("http://10.0.0.7:3001/", "http://sso.corp.example:3001/", "http://10.0.0.8:8780/", "http://10.0.0.6:5433/"):
        refused(url)
    assert netguard.check("http://10.0.0.6:8000/").ips  # a model on the database's machine


def test_this_machines_own_address_keeps_our_ports_closed(net, monkeypatch):
    monkeypatch.setattr(socket, "gethostname", lambda: "pod-1")
    net.answers("pod-1", "10.0.0.4")
    net.allow("10.0.0.0/8")
    for port in (8765, 3001, 8780):
        refused(f"http://10.0.0.4:{port}/")
    assert netguard.check("http://10.0.0.4:11434/").ips


def test_a_service_of_ours_on_loopback_stays_closed_when_listed(net, monkeypatch):
    """The sign-in service in the same pod, on a port of the operator's choice."""
    monkeypatch.setattr(settings, "auth_url", "http://127.0.0.1:4001")
    net.allow("127.0.0.1:4001, 127.0.0.1:4002")
    refused("http://127.0.0.1:4001/")
    assert netguard.check("http://127.0.0.1:4002/").ips


def test_loopback_only_as_one_ip_with_its_port(net):
    net.names(sidecar_example="127.0.0.1")
    net.allow("127.0.0.1:11434, sidecar.example:11434")
    assert netguard.check("http://127.0.0.1:11434/v1").ips == ["127.0.0.1"]
    for url in ("http://127.0.0.1:8765/", "http://127.0.0.1/", "http://127.0.0.2:11434/", "http://localhost:11434/", "http://sidecar.example:11434/", "http://[::1]:11434/"):
        refused(url)


# the setting's own mistakes


@pytest.mark.parametrize(("value", "word"), [
    ("http://llm.corp", "leave out http://"), ("*.corp.example", "wildcards"), ("10.0.0.5/8", "CIDR"), ("10.0.0.0/33", "CIDR"), ("llm:0", "port"), ("llm:99999", "port"), ("llm:x", "port"),
    ("llm.corp/v1", "CIDR"), ("0.0.0.0/0", "a range must lie inside"), ("::/0", "a range must lie inside"), ("10.0.0.0/7", "a range must lie inside"), ("0.0.0.0/1", "a range must lie inside"),
    ("169.254.169.254", "metadata"), ("169.254.0.0/16", "metadata"), ("fe80::/10", "metadata"), ("[fd00:ec2::254]:80", "metadata"), ("100.100.100.200", "metadata"), ("metadata.google.internal", "never allowed"),
    ("127.0.0.1", "with its port"), ("127.0.0.0/8:11434", "with its port"), ("::1", "with its port"), ("127.0.0.1:8765", "own services"), ("127.0.0.1:3001", "own services"),
    ("localhost:11434", "never allowed"), ("auth", "never allowed"), ("sandbox:8780", "never allowed"), ("web.", "never allowed"), ("224.0.0.1", "a range must lie inside"), ("999.1.1.1", "not a host name"), ("ok.example, a b", "not a host name"),
])
def test_a_bad_entry_is_named_with_the_reason(value, word):
    with pytest.raises(private_hosts.BadSetting) as exc:
        private_hosts.allowed_hosts(value)
    assert str(exc.value).startswith("ALLOWED_PRIVATE_HOSTS: ") and word in str(exc.value) and "\n" not in str(exc.value)


def test_empty_is_unset():
    assert private_hosts.allowed_hosts("") == private_hosts.allowed_hosts(" , ") == ()


def test_the_broad_switch_still_opens_everything(net, monkeypatch):
    monkeypatch.setattr(settings, "allow_private_provider_urls", True)
    for url in ("http://127.0.0.1:3456/v1", "http://10.1.2.3/", "http://localhost:1/", "http://host.docker.internal:11434/v1"):
        assert netguard.check(url).ips == []


# the connection holds to the answer


@pytest.fixture()
def here_is_public(monkeypatch):
    """127.0.0.1 counts as a public address, so that a checked connection can reach a real local server. Everything else
    is judged as always."""
    real = netguard._blocked_ip
    monkeypatch.setattr(netguard, "_blocked_ip", lambda ip: str(ip) != "127.0.0.1" and real(ip))


async def test_rebinding_after_the_check_changes_nothing(net, here_is_public):
    """The first lookup is allowed, every later one names the metadata server: the request goes to the first."""
    with web() as server:
        net.answers("rebind.example", "127.0.0.1", METADATA)
        assert (await netguard.request("GET", f"http://rebind.example:{server.port}/one")).status_code == 200
        assert server.seen[0][:2] == ("GET", "/one") and server.seen[0][2]["host"] == f"rebind.example:{server.port}"
        with pytest.raises(netguard.UnsafeURL):
            await netguard.request("GET", f"http://rebind.example:{server.port}/two")
        assert len(server.seen) == 1


@pytest.mark.parametrize("provider", ["custom_openai", "openrouter", "anthropic"])
async def test_rebinding_between_the_check_and_the_model_sdk(net, here_is_public, provider, tmp_path, monkeypatch):
    """`guard` sees a good address and the SDK's own request would see another: that request is checked too."""
    ca = Authority(tmp_path)
    monkeypatch.setattr(outbound, "_bundle", str(outbound.write_bundle(str(ca.pem), tmp_path)))
    good = {"id": "x", "object": "chat.completion", "created": 1, "model": "m", "type": "message", "role": "assistant", "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "hello"}], "usage": {"input_tokens": 1, "output_tokens": 1, "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}]}
    ask = [{"role": "user", "content": "hi"}]
    with web(lambda path: (200, {}, good), tls=ca.server_context("llm.example")) as server:
        cfg = llm.LLMConfig(provider, "claude-haiku-5-5" if provider == "anthropic" else "m", "key-1", base_url=f"https://llm.example:{server.port}/v1")
        net.names(llm_example="127.0.0.1")
        assert await llm.chat(cfg, ask, data_class="synthetic") == "hello"  # name kept for TLS and Host, address pinned
        assert server.seen[0][2]["host"] == f"llm.example:{server.port}"
        before = len(server.seen)
        net.answers("llm.example", "127.0.0.1", METADATA)
        with pytest.raises(llm.LLMError):
            await llm.chat(cfg, ask, data_class="synthetic")
        assert len(server.seen) == before


async def test_the_model_sdk_follows_no_redirect(net, here_is_public, tmp_path, monkeypatch):
    ca = Authority(tmp_path)
    monkeypatch.setattr(outbound, "_bundle", str(outbound.write_bundle(str(ca.pem), tmp_path)))
    with web() as inner, web(lambda path: (307, {"location": f"http://127.0.0.1:{inner.port}/secret"}, {}), tls=ca.server_context("llm.example")) as outer:
        net.names(llm_example="127.0.0.1")
        with pytest.raises(llm.LLMError):
            await llm.chat(llm.LLMConfig("custom_openai", "m", "k", base_url=f"https://llm.example:{outer.port}/v1"), [{"role": "user", "content": "hi"}], data_class="synthetic")
        assert outer.seen and inner.seen == []


async def test_a_redirect_to_a_private_address_is_not_followed(net, here_is_public):
    with web(lambda path: (302, {"location": "http://169.254.169.254/"}, {})) as server:
        net.names(hook_example="127.0.0.1")
        assert (await netguard.request("GET", f"http://hook.example:{server.port}/")).status_code == 302


async def test_recording_links_are_checked_and_pinned_on_every_hop(net, here_is_public):
    wav = b"RIFF" + b"\0" * 40

    def answer(path):
        return {"/ok": (200, {}, wav), "/meta": (302, {"location": "http://169.254.169.254/x"}, b""), "/listed": (302, {"location": "http://10.0.0.9:1/x"}, b""),
                "/again": (302, {"location": "/ok"}, b"")}[path]

    with web(answer) as server:
        base = f"http://cdn.example:{server.port}"
        net.names(cdn_example="127.0.0.1")
        assert await recordings.download(base + "/ok") == wav
        assert await recordings.download(base + "/again") == wav
        for path in ("/meta", "/listed"):
            with pytest.raises(recordings.RecordingError, match="private address"):
                await recordings.download(base + path)
        seen = len(server.seen)
        net.answers("cdn.example", "127.0.0.1", "10.0.0.1")  # changes between the check and the request
        with pytest.raises(recordings.RecordingError, match="private address"):
            await recordings.download(base + "/ok")
        assert len(server.seen) == seen


async def test_recording_links_ignore_the_broad_switch_but_not_the_list(net, monkeypatch):
    monkeypatch.setattr(settings, "allow_private_provider_urls", True)
    with web(lambda path: (200, {}, b"RIFFaudio")) as server:
        url = f"http://127.0.0.1:{server.port}/a.wav"
        with pytest.raises(recordings.RecordingError, match="private address"):
            await recordings.download(url)
        assert server.seen == []
        net.names(cdn_example="93.184.216.34")  # nor on the request itself, when the check before it was fine
        net.answers("cdn.example", "93.184.216.34", "127.0.0.1")
        with pytest.raises(recordings.RecordingError, match="private address"):
            await recordings.download(f"http://cdn.example:{server.port}/a.wav")
        assert server.seen == []
        net.allow(f"127.0.0.1:{server.port}")
        assert await recordings.download(url) == b"RIFFaudio"


async def test_a_certificate_for_another_name_is_refused_on_a_pinned_connection(net, here_is_public, tmp_path, monkeypatch):
    ca = Authority(tmp_path)
    monkeypatch.setattr(outbound, "_bundle", str(outbound.write_bundle(str(ca.pem), tmp_path)))
    with web(tls=ca.server_context("other.example", "127.0.0.1")) as server:
        net.names(llm_example="127.0.0.1", other_example="127.0.0.1")
        assert (await netguard.request("GET", f"https://other.example:{server.port}/")).status_code == 200
        with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
            await netguard.request("GET", f"https://llm.example:{server.port}/")
