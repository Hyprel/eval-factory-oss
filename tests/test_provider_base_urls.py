# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""VAPI_API_BASE, ELEVENLABS_API_BASE and BOLNA_API_BASE aim the voice-platform integrations at a local stub for the
end-to-end stack. Outside production an override replaces the real API address; with ENV=production it is ignored.
No real provider is called: the HTTP client is replaced."""
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from app.services import recording as recording_service
from app import stack
from app import recordings, voicesim
from app.config import Settings, provider_base_problem, settings
from app.db import session_scope
from app.integrations import bolna, elevenlabs, vapi
from app.main import app
from app.models import CallLog
from app.routers import auth as auth_router
from conftest import sign_in
from fastapi.testclient import TestClient

STUB = "http://provider-stub:9100"
NAMES = ("vapi", "elevenlabs", "bolna")
MODULES = {"vapi": vapi, "elevenlabs": elevenlabs, "bolna": bolna}
DEFAULTS = {"vapi": "https://api.vapi.ai", "elevenlabs": "https://api.elevenlabs.io", "bolna": "https://api.bolna.ai"}


@pytest.fixture()
def overrides(monkeypatch):
    """Set every override to the stub (with a trailing slash, which is dropped) outside production."""
    monkeypatch.setattr(settings, "env", "")
    for name in NAMES:
        monkeypatch.setattr(settings, f"{name}_api_base", f"{STUB}/{name}/")
    return monkeypatch


@pytest.fixture()
def no_overrides(monkeypatch):
    monkeypatch.setattr(settings, "env", "")
    for name in NAMES:
        monkeypatch.setattr(settings, f"{name}_api_base", "")
    return monkeypatch


class FakeHTTP:
    """http() stand-in: records each request, answers 200 with `body`."""

    def __init__(self, body=None):
        self.sent: list[tuple[str, str, dict]] = []
        self.body = body if body is not None else {}

    async def request(self, method, url, **kw):
        self.sent.append((method, url, kw))
        return httpx.Response(200, json=self.body)

    async def get(self, url, **kw):
        return await self.request("GET", url, **kw)

    async def post(self, url, **kw):
        return await self.request("POST", url, **kw)


def test_settings_read_the_three_variables_and_default_to_empty(monkeypatch):
    for name in NAMES:
        monkeypatch.delenv(f"{name.upper()}_API_BASE", raising=False)
    s = Settings(_env_file=None)
    assert (s.vapi_api_base, s.elevenlabs_api_base, s.bolna_api_base) == ("", "", "")
    monkeypatch.setenv("VAPI_API_BASE", f"{STUB}/vapi")
    monkeypatch.setenv("ELEVENLABS_API_BASE", f"{STUB}/elevenlabs")
    monkeypatch.setenv("BOLNA_API_BASE", f"{STUB}/bolna")
    s = Settings(_env_file=None)
    assert s.vapi_api_base == f"{STUB}/vapi"
    assert s.elevenlabs_api_base == f"{STUB}/elevenlabs"
    assert s.bolna_api_base == f"{STUB}/bolna"


@pytest.mark.parametrize("name", NAMES)
def test_override_is_used_when_set(overrides, name):
    assert MODULES[name].base() == f"{STUB}/{name}"


@pytest.mark.parametrize("name", NAMES)
def test_default_is_used_when_unset(no_overrides, name):
    assert MODULES[name].base() == DEFAULTS[name] == MODULES[name].BASE


@pytest.mark.parametrize("name", NAMES)
def test_override_is_ignored_in_production(overrides, name):
    overrides.setattr(settings, "env", "production")
    assert MODULES[name].base() == DEFAULTS[name]


def test_production_names_the_ignored_variables_for_the_startup_warning(overrides):
    assert settings.ignored_provider_bases() == []  # not production: nothing ignored
    overrides.setattr(settings, "env", "production")
    assert settings.ignored_provider_bases() == ["VAPI_API_BASE", "ELEVENLABS_API_BASE", "BOLNA_API_BASE"]
    assert not settings.is_provider_stub_url(f"{STUB}/elevenlabs/v1/convai/conversations/c1/audio")
    overrides.setattr(settings, "elevenlabs_api_base", "")
    assert settings.ignored_provider_bases() == ["VAPI_API_BASE", "BOLNA_API_BASE"]


async def test_clients_send_requests_to_the_override(overrides):
    fake = FakeHTTP(body=[])
    for mod in MODULES.values():
        overrides.setattr(mod, "http", lambda: fake)
    await vapi.VapiClient("k").list_assistants()
    await elevenlabs.ElevenLabsClient("k")._req("GET", "/v1/convai/agents")
    await bolna.BolnaClient("k")._get("/v2/agent/all")
    await elevenlabs._scribe("k", b"audio", "a.mp3", {"model_id": elevenlabs.STT_MODEL})
    assert [url for _, url, _ in fake.sent] == [
        f"{STUB}/vapi/assistant",
        f"{STUB}/elevenlabs/v1/convai/agents",
        f"{STUB}/bolna/v2/agent/all",
        f"{STUB}/elevenlabs/v1/speech-to-text",  # transcription (Scribe) shares the ElevenLabs base
    ]


async def test_clients_send_requests_to_the_real_api_in_production(overrides):
    overrides.setattr(settings, "env", "production")
    fake = FakeHTTP(body=[])
    for mod in MODULES.values():
        overrides.setattr(mod, "http", lambda: fake)
    await vapi.VapiClient("k").list_assistants()
    await elevenlabs._scribe("k", b"audio", "a.mp3", {})
    await bolna.BolnaClient("k")._get("/v2/agent/all")
    assert [url for _, url, _ in fake.sent] == [
        "https://api.vapi.ai/assistant", "https://api.elevenlabs.io/v1/speech-to-text", "https://api.bolna.ai/v2/agent/all"]


def test_websocket_and_recording_hosts_follow_the_override(overrides):
    assert elevenlabs.ws_base() == "ws://provider-stub:9100/elevenlabs"
    assert bolna.sends_key(f"{STUB}/bolna/recordings/r1.mp3")
    assert all(bolna.sends_key(f"https://{h}/r1.mp3") for h in bolna.HOSTS)
    overrides.setattr(settings, "env", "production")
    assert elevenlabs.ws_base() == "wss://api.elevenlabs.io"
    assert not bolna.sends_key(f"{STUB}/bolna/recordings/r1.mp3")
    assert all(bolna.sends_key(f"https://{h}/r1.mp3") for h in bolna.HOSTS)


def test_bolna_real_hosts_match_by_host_without_overrides(no_overrides):
    """Unchanged default: any link on a real Bolna host is offered the key (download() sends it only over https)."""
    assert bolna.sends_key("https://api.bolna.ai/recordings/r1.mp3")
    assert bolna.sends_key("https://API.BOLNA.DEV:8443/x")
    assert bolna.sends_key("http://api.bolna.ai/r1.mp3")
    assert not bolna.sends_key("https://evil.example/api.bolna.ai/r1.mp3")
    assert not bolna.sends_key("http://localhost:9100/bolna/r1.mp3")


@pytest.mark.parametrize(("url", "ok"), [
    (f"{STUB}/elevenlabs/v1/convai/conversations/c1/audio", True),
    (f"{STUB}/elevenlabs", True),
    ("HTTP://Provider-Stub:9100/elevenlabs/audio", True),  # scheme and host are case-insensitive
    ("http://provider-stub:9200/elevenlabs/audio", False),  # same host, another port
    ("http://provider-stub/elevenlabs/audio", False),  # same host, default port
    ("https://provider-stub:9100/elevenlabs/audio", False),  # another scheme
    (f"{STUB}/admin/secret", False),  # same origin, outside every override's path
    (f"{STUB}/elevenlabs-evil/audio", False),  # shares the prefix as text, not as a path
    (f"{STUB}/", False),
    (f"{STUB}/elevenlabs/../admin", False),  # dot segments never match
    (f"{STUB}/elevenlabs/%2e%2e/admin", False),
    ("http://provider-stub:9100@evil.example/elevenlabs/audio", False),  # the host is evil.example
    ("http://provider-stub:notaport/elevenlabs/audio", False),
    ("not a url", False),
])
def test_stub_urls_match_the_whole_origin_and_the_path_prefix(overrides, url, ok):
    assert settings.is_provider_stub_url(url) is ok


def test_stub_url_default_ports_are_normalised(overrides):
    overrides.setattr(settings, "elevenlabs_api_base", "http://localhost/elevenlabs")
    assert settings.is_provider_stub_url("http://localhost:80/elevenlabs/a.mp3")
    overrides.setattr(settings, "elevenlabs_api_base", "https://localhost:443/elevenlabs")
    assert settings.is_provider_stub_url("https://localhost/elevenlabs/a.mp3")
    assert not settings.is_provider_stub_url("http://localhost/elevenlabs/a.mp3")


def test_stub_url_can_be_limited_to_one_provider(overrides):
    url = f"{STUB}/elevenlabs/audio"
    assert settings.is_provider_stub_url(url, "elevenlabs")
    assert not settings.is_provider_stub_url(url, "bolna")
    assert not bolna.sends_key(url)


def test_an_override_with_no_path_covers_the_whole_origin(overrides):
    overrides.setattr(settings, "bolna_api_base", "http://localhost:9100")
    assert settings.is_provider_stub_url("http://localhost:9100/anything/r.mp3", "bolna")
    assert not settings.is_provider_stub_url("http://localhost:9101/anything/r.mp3", "bolna")


def test_no_stub_urls_without_overrides(no_overrides):
    assert not settings.is_provider_stub_url("http://localhost:9100/elevenlabs/audio")
    assert not settings.is_provider_stub_url("https://api.elevenlabs.io/v1/convai/conversations/c1/audio")


@pytest.mark.parametrize("value", [
    "http://provider-stub:9100/vapi",  # a compose service (single label)
    "http://localhost:9100/vapi",
    "http://127.0.0.1:9100/vapi",
    "http://10.1.2.3/vapi",
    "http://192.168.0.7:8080",
    "http://[::1]:9100/vapi",
    "https://stub.example.com/vapi",
    "https://api.vapi.ai",
])
def test_usable_overrides(value):
    assert provider_base_problem(value) == ""


@pytest.mark.parametrize("value", [
    "http://api.vapi.ai",  # real keys in cleartext
    "http://stub.example.com/vapi",
    "http://8.8.8.8/vapi",
    "ftp://provider-stub/vapi",
    "ws://provider-stub:9100/vapi",
    "provider-stub:9100/vapi",
    "/vapi",
    "http://",
    "http://provider-stub:9100/vapi?x=1",
    "http://user:pw@provider-stub:9100/vapi",
    "http://provider-stub:port/vapi",
])
def test_refused_overrides(value):
    assert provider_base_problem(value)


def test_a_refused_override_is_ignored_and_warned_about(overrides):
    overrides.setattr(settings, "vapi_api_base", "http://api.vapi.ai")
    overrides.setattr(settings, "bolna_api_base", "ftp://provider-stub/bolna")
    assert vapi.base() == vapi.BASE and bolna.base() == bolna.BASE
    assert elevenlabs.base() == f"{STUB}/elevenlabs"  # the good one still applies
    assert not settings.is_provider_stub_url("http://api.vapi.ai/recording.mp3")
    warnings = settings.rejected_provider_bases()
    assert len(warnings) == 2
    assert warnings[0].startswith("VAPI_API_BASE='http://api.vapi.ai' is ignored: plain http")
    assert warnings[1].startswith("BOLNA_API_BASE='ftp://provider-stub/bolna' is ignored")
    overrides.setattr(settings, "env", "production")
    assert settings.rejected_provider_bases() == []  # production ignores every override (ignored_provider_bases)


def test_no_warnings_for_usable_overrides(overrides):
    assert settings.rejected_provider_bases() == []


class FakeStream:
    """http() stand-in for download(): records each request; `redirects` maps a URL to the Location it answers."""

    def __init__(self, redirects=None):
        self.sent: list[tuple[str, dict | None]] = []
        self.redirects = redirects or {}

    @asynccontextmanager
    async def stream(self, method, url, headers=None, follow_redirects=False):
        self.sent.append((url, headers))
        if url in self.redirects:
            yield httpx.Response(302, headers={"location": self.redirects[url]})
        else:
            yield httpx.Response(200, content=b"RIFFaudio")


@pytest.fixture()
def checked(overrides):
    """Hosts that went through the private-address check (which passes)."""
    seen = []

    async def public_host(host, port):
        seen.append((host, port))

    overrides.setattr(recordings, "_public_host", public_host)
    return seen


async def test_recordings_on_the_stub_host_are_fetched_with_their_key(overrides, checked):
    """The ElevenLabs audio endpoint on the stub is http and private: allowed, and the key goes with it."""
    fake = FakeStream()
    overrides.setattr(recordings, "http", lambda: fake)
    url = f"{elevenlabs.base()}/v1/convai/conversations/c1/audio"
    assert await recordings.download(url, {"xi-api-key": "k"}) == b"RIFFaudio"
    assert checked == [] and fake.sent == [(url, {"xi-api-key": "k"})]
    # any other host is still checked, and gets no key over plain http
    await recordings.download("http://elsewhere.example/a.mp3", {"xi-api-key": "k"})
    assert checked == [("elsewhere.example", 80)] and fake.sent[-1] == ("http://elsewhere.example/a.mp3", None)


async def test_the_stub_host_on_another_port_is_checked_and_gets_no_key(overrides):
    """With an override on localhost, a link on localhost at another port is not the stub: the private-address check
    refuses it and the key is never sent."""
    overrides.setattr(settings, "bolna_api_base", "http://localhost:9100/bolna")
    fake = FakeStream()
    overrides.setattr(recordings, "http", lambda: fake)
    with pytest.raises(recordings.RecordingError, match="private address"):
        await recordings.download("http://localhost:9200/bolna/r1.mp3", {"Authorization": "Bearer k"})
    assert fake.sent == []
    assert not bolna.sends_key("http://localhost:9200/bolna/r1.mp3")
    # the override's own origin and path: allowed, with the key
    assert await recordings.download("http://localhost:9100/bolna/r1.mp3", {"Authorization": "Bearer k"}) == b"RIFFaudio"
    assert fake.sent == [("http://localhost:9100/bolna/r1.mp3", {"Authorization": "Bearer k"})]


async def test_the_stub_origin_outside_the_path_prefix_is_checked(overrides):
    overrides.setattr(settings, "elevenlabs_api_base", "http://127.0.0.1:9100/elevenlabs")
    for name in ("vapi", "bolna"):
        overrides.setattr(settings, f"{name}_api_base", "")
    fake = FakeStream()
    overrides.setattr(recordings, "http", lambda: fake)
    with pytest.raises(recordings.RecordingError, match="private address"):
        await recordings.download("http://127.0.0.1:9100/admin/dump", {"xi-api-key": "k"})
    assert fake.sent == []


async def test_every_redirect_hop_is_checked_with_the_origin_rule(overrides, checked):
    """A stub link that redirects to the same host on another port is checked again and loses the key; one that
    redirects within the stub keeps it."""
    start = f"{STUB}/elevenlabs/v1/convai/conversations/c1/audio"
    inside = f"{STUB}/elevenlabs/files/c1.wav"
    other_port = "http://provider-stub:9200/elevenlabs/files/c1.wav"
    fake = FakeStream({start: inside, inside: other_port})
    overrides.setattr(recordings, "http", lambda: fake)
    assert await recordings.download(start, {"xi-api-key": "k"}) == b"RIFFaudio"
    assert fake.sent == [(start, {"xi-api-key": "k"}), (inside, {"xi-api-key": "k"}), (other_port, None)]
    assert checked == [("provider-stub", 9200)]


async def test_a_redirect_off_the_path_prefix_loses_the_key(overrides, checked):
    start = f"{STUB}/bolna/r1.mp3"
    fake = FakeStream({start: f"{STUB}/admin/r1.mp3"})
    overrides.setattr(recordings, "http", lambda: fake)
    await recordings.download(start, {"Authorization": "Bearer k"})
    assert fake.sent == [(start, {"Authorization": "Bearer k"}), (f"{STUB}/admin/r1.mp3", None)]
    assert checked == [("provider-stub", 9100)]


async def test_real_provider_links_keep_the_default_rule(no_overrides, monkeypatch):
    """Without overrides: https on the first host gets the key (any port, as before); http or another host does not."""
    seen = []

    async def public_host(host, port):
        seen.append((host, port))

    monkeypatch.setattr(recordings, "_public_host", public_host)
    start = "https://api.bolna.ai/r1.mp3"
    fake = FakeStream({start: "https://api.bolna.ai:8443/r1.mp3", "https://api.bolna.ai:8443/r1.mp3": "http://api.bolna.ai/r1.mp3",
                       "http://api.bolna.ai/r1.mp3": "https://cdn.example/r1.mp3"})
    monkeypatch.setattr(recordings, "http", lambda: fake)
    await recordings.download(start, {"Authorization": "Bearer k"})
    key = {"Authorization": "Bearer k"}
    assert fake.sent == [(start, key), ("https://api.bolna.ai:8443/r1.mp3", key), ("http://api.bolna.ai/r1.mp3", None), ("https://cdn.example/r1.mp3", None)]
    assert seen == [("api.bolna.ai", 443), ("api.bolna.ai", 8443), ("api.bolna.ai", 80), ("cdn.example", 443)]


async def test_recordings_on_the_stub_are_allowed_only_outside_production(overrides):
    """The override points at exactly the link downloaded: allowed with ENV unset, refused with ENV=production (the
    private-address check is the real one)."""
    url = "http://127.0.0.1:9100/elevenlabs/v1/convai/conversations/c1/audio"
    overrides.setattr(settings, "elevenlabs_api_base", "http://127.0.0.1:9100/elevenlabs")
    fake = FakeStream()
    overrides.setattr(recordings, "http", lambda: fake)
    assert await recordings.download(url, {"xi-api-key": "k"}) == b"RIFFaudio"
    assert fake.sent == [(url, {"xi-api-key": "k"})]
    overrides.setattr(settings, "env", "production")
    with pytest.raises(recordings.RecordingError, match="private address"):
        await recordings.download(url, {"xi-api-key": "k"})
    assert len(fake.sent) == 1


async def test_voice_sim_speaks_through_the_override(overrides):
    fake = FakeHTTP()
    overrides.setattr(voicesim, "http", lambda: fake)
    await voicesim.speak("k", "Hello there", voice="v1")
    method, url, kw = fake.sent[-1]
    assert (method, url) == ("POST", f"{STUB}/elevenlabs/v1/text-to-speech/v1") and kw["headers"]["xi-api-key"] == "k"


async def test_voice_sim_public_socket_is_derived_from_the_override(overrides):
    """No signed address: the public socket is ws:// on the stub (from its http:// base)."""
    dialled = []

    async def no_signed_url(self, agent_id):
        raise RuntimeError("private agents only")

    async def connect(url, **kw):
        dialled.append(url)
        raise OSError("stub not running")

    overrides.setattr(voicesim.ElevenLabsClient, "signed_url", no_signed_url)
    overrides.setattr(voicesim.websockets, "connect", connect)
    with pytest.raises(voicesim.VoiceSimError, match="Could not reach"):
        await voicesim._place_once("k", "agent_1", None, {}, 1, 1.0, "v1", lambda msg: None)
    assert dialled == ["ws://provider-stub:9100/elevenlabs/v1/convai/conversation?agent_id=agent_1"]


@pytest.fixture()
def platform_call(overrides):
    """A conversation row with no stored recording, its secrets stubbed and download() recorded (then stopped)."""
    fetched = []

    async def download(url, headers=None):
        fetched.append((url, headers))
        raise recordings.RecordingError("stop here")

    overrides.setattr(stack, "get_secret", lambda db, project_id, provider, credential_id=None: SimpleNamespace(value=f"{provider}-key"))
    overrides.setattr(recordings, "download", download)
    with TestClient(app) as c:
        sign_in(c, "Provider base recordings")
        cid = c.post("/api/v1/calls/add", data={"external_id": "pb-1", "transcript": "Agent: Hi", "evaluate": "false"}).json()["id"]

        def make(source, recording_url=""):
            with session_scope() as db:
                call = db.get(CallLog, cid)
                call.source, call.recording_url, call.recording_path = source, recording_url, ""
            return cid

        yield make, fetched
        c.delete(f"/api/v1/calls/{cid}")


async def _fetch(cid):
    with pytest.raises(recordings.RecordingError, match="stop here"):
        await recording_service._fetch_recording(cid)


async def test_fetch_recording_uses_the_elevenlabs_override(platform_call):
    make, fetched = platform_call
    cid = make("elevenlabs")
    await _fetch(cid)
    assert fetched == [(f"{STUB}/elevenlabs/v1/convai/conversations/pb-1/audio", {"xi-api-key": "elevenlabs-key"})]


async def test_fetch_recording_gives_the_bolna_key_only_to_the_bolna_origin(platform_call):
    make, fetched = platform_call
    key = {"Authorization": "Bearer bolna-key"}
    for url, headers in (
        (f"{STUB}/bolna/recordings/r1.mp3", key),  # the override: origin and path
        ("https://api.bolna.ai/recordings/r1.mp3", key),  # a real Bolna host
        ("http://provider-stub:9200/bolna/recordings/r1.mp3", None),  # same host, another port
        (f"{STUB}/elevenlabs/recordings/r1.mp3", None),  # another provider's override
        ("https://storage.example.com/r1.mp3", None),
    ):
        await _fetch(make("bolna", url))
        assert fetched[-1] == (url, headers), url


def test_credential_test_uses_the_override(overrides):
    fake = FakeHTTP()
    overrides.setattr(auth_router, "http", lambda: fake)
    with TestClient(app) as c:
        sign_in(c, "Provider base URLs")
        for provider, path in (("vapi", "/vapi/assistant?limit=1"), ("elevenlabs", "/elevenlabs/v1/models"), ("bolna", "/bolna/v2/agent/all")):
            cid = c.post("/api/v1/credentials", json={"provider": provider, "secret": "sk-test", "name": f"{provider} stub", "meta": {}}).json()["id"]
            assert c.post(f"/api/v1/credentials/{cid}/test").json()["ok"] is True
            assert fake.sent[-1][1] == STUB + path
