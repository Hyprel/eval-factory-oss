# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The Genesys Cloud CX connector, against a stand-in for Genesys on this machine: what it asks, what it yields, what it
refuses, and that a pulled call is stored with its recording, transcribed when Genesys has no words for it."""
from __future__ import annotations

import functools
import json
import secrets
import socket
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from app import recording_store
from app.config import settings
from app.db import session_scope
from app.enums import CallStatus
from app.main import app
from app.models import Agent, CallLog, Credential, Source, SourceRun
from app.security import encrypt_secret
from app.services import pull
from app.services import recording as recording_service
from background import idle, worker  # noqa: F401
from conftest import sign_in
from fastapi.testclient import TestClient
from hyprel_ingest import Cursor, discover, validate
from outbound_servers import web
from pydantic import SecretStr, ValidationError
from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[1]
CONNECTORS = ROOT / "selfhost" / "connectors"
NOW = datetime.now(timezone.utc).replace(microsecond=0)
START = NOW - timedelta(hours=2)
ENDED = NOW - timedelta(hours=1)
SECRETS = {"client_id": "stub-client", "client_secret": "stub-very-secret"}
WAV = b"RIFF" + (2036).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + bytes.fromhex("01000100401f0000803e000002001000") \
    + b"data" + (2000).to_bytes(4, "little") + bytes(2000)


def connector():
    [entry] = [d for d in discover(CONNECTORS) if d.name == "genesys_cloud"]
    assert entry.connector is not None, entry.error
    return entry


def at(seconds: float) -> str:
    return (ENDED - timedelta(seconds=60 - seconds)).isoformat().replace("+00:00", "Z")


def participant(purpose: str, session: str, name: str = "", user: str = "", queue: str = "q-1"):
    return {"purpose": purpose, "participantName": name, "userId": user,
            "sessions": [{"mediaType": "voice", "sessionId": session, "segments": [{"queueId": queue}]}]}


def conversation(cid: str, **extra):
    return {"conversationId": cid, "conversationStart": at(0), "conversationEnd": at(60),
            "participants": [participant("customer", f"{cid}-cust"), participant("agent", f"{cid}-rep", "Priya Nair", "u-1")], **extra}


class Genesys:
    """`conversations` is what the analytics query answers; `words` names the conversations that have a transcript."""

    def __init__(self, conversations: list[dict], words: set[str] = frozenset()):
        self.conversations, self.words, self.port = conversations, words, 0

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __call__(self, path: str):
        route = path.partition("?")[0]
        if route == "/oauth/token":
            return 200, {}, {"access_token": "stub-token"}
        if route == "/api/v2/analytics/conversations/details/query":
            return 200, {}, {"conversations": self.conversations}
        if route == "/api/v2/routing/queues/q-1":
            return 200, {}, {"name": "Meridian Support"}
        if route.endswith("/transcripturl"):
            cid = route.split("/")[5]
            return (200, {}, {"url": f"{self.base}/transcript/{cid}"}) if cid in self.words else (404, {}, {})
        if route.startswith("/transcript/"):
            start = datetime.fromisoformat(at(0).replace("Z", "+00:00")).timestamp() * 1000
            return 200, {}, {"transcripts": [{"phrases": [
                {"participantPurpose": "external", "text": "My card has not arrived.", "startTimeMs": start + 4000, "duration": {"milliseconds": 1500}},
                {"participantPurpose": "internal", "text": "Thank you for calling Banyan Bank.", "startTimeMs": start + 1000, "duration": {"milliseconds": 2000}}]}]}
        if route.endswith("/recordings"):
            return 200, {}, [{"media": "audio", "mediaUris": {"S": {"mediaUri": f"{self.base}/audio.wav?X-Amz-Signature=stub-signature"}}}]
        if route == "/audio.wav":
            return 200, {"content-type": "audio/wav"}, WAV
        return 404, {}, {}


@pytest.fixture()
def genesys():
    stub = Genesys([])
    with web(lambda path: stub(path)) as server:
        stub.port, stub.server = server.port, server
        yield stub


def fetched(stub: Genesys, **config):
    cls = connector().connector
    cfg = cls.Config(api_base_url=stub.base, auth_base_url=stub.base, **config)
    return list(cls().fetch(cfg, {k: SecretStr(v) for k, v in SECRETS.items()}, Cursor(last_cutoff=START), NOW))


def test_it_is_listed_as_shipped():
    entry = connector()
    assert entry.custom is False and entry.display_name == "Genesys Cloud CX"
    assert entry.secret_labels == {"client_id": "OAuth Client ID", "client_secret": "OAuth Client Secret"}


def test_the_connectors_route_lists_it(monkeypatch):
    monkeypatch.setattr(settings, "connectors_path", CONNECTORS)
    with TestClient(app) as client:
        sign_in(client, f"Genesys {secrets.token_hex(4)}")
        listed = {c["name"]: c for c in client.get("/api/v1/connectors").json()}
    assert listed["genesys_cloud"]["secret_names"] == ["client_id", "client_secret"] and not listed["genesys_cloud"]["error"]


def test_the_app_image_carries_the_shipped_connectors():
    assert "COPY selfhost/connectors/ connectors/" in (ROOT / "Dockerfile").read_text()


@pytest.mark.parametrize("given", [{"region": "evil.example.com"}, {"agent_channel": "both"}, {"unknown": 1},
                                   {"api_base_url": "http://api.example.com"}, {"auth_base_url": "ftp://127.0.0.1"}])
def test_a_bad_config_is_refused(given):
    with pytest.raises(ValidationError):
        connector().connector.Config(**given)


@pytest.mark.parametrize(("name", "value"), [("ENV", "production"), ("ENV", "selfhost"), ("HARDENED", "true")])
def test_a_hardened_server_takes_no_custom_address(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    config = connector().connector.Config
    assert config(region="mypurecloud.com").region == "mypurecloud.com"
    with pytest.raises(ValidationError):
        config(api_base_url="https://stub.example.com")


def test_a_call_with_words_and_one_with_audio_only(genesys):
    genesys.conversations = [conversation("c-1"), conversation("c-2"), conversation("c-ivr", participants=[participant("customer", "x")])]
    genesys.words = {"c-1"}
    first, second = fetched(genesys, queue_ids=["q-1"], agent_channel="right")
    assert [(s.role, s.content, s.start_ms, s.end_ms) for s in first.steps] == [
        ("assistant", "Thank you for calling Banyan Bank.", 1000.0, 3000.0), ("user", "My card has not arrived.", 4000.0, 5500.0)]
    assert first.metadata == {"genesys_conversation_id": "c-1", "queue_id": "q-1", "queue_name": "Meridian Support",
                              "human_rep_name": "Priya Nair", "human_rep_id": "u-1", "agent_channel": "right"}
    assert second.external_id == "c-2" and second.steps == [] and "/audio.wav" in second.recording_url
    assert validate(second, Cursor(last_cutoff=START), NOW) == []
    assert validate(second.model_copy(update={"recording_url": ""}), Cursor(last_cutoff=START), NOW) != []
    said = json.dumps([first.model_dump(mode="json"), second.model_dump(mode="json")])
    assert "stub-very-secret" not in said and "stub-token" not in said
    signed_link = [h for _, path, h in genesys.server.seen if path.startswith("/transcript/")]
    assert signed_link and not any("authorization" in {k.lower() for k in h} for h in signed_link)


def test_a_call_outside_the_window_is_left(genesys):
    genesys.conversations = [conversation("c-old", conversationEnd=(START - timedelta(minutes=1)).isoformat())]
    assert fetched(genesys) == []


def test_a_refused_sign_in_tells_only_the_status():
    with web(lambda path: (401, {}, {"error": "bad client stub-very-secret"})) as server:
        stub = Genesys([])
        stub.port = server.port
        with pytest.raises(Exception, match="^sign in: HTTP 401$"):
            fetched(stub)


def make_source(pid: int) -> tuple[int, int]:
    with session_scope() as db:
        queue = Agent(project_id=pid, name="Meridian Support", provider="contact_center", provider_config={"default_agent_channel": "left"})
        credential = Credential(project_id=pid, provider="connector", name=secrets.token_hex(4), secret_enc=encrypt_secret(json.dumps(SECRETS)), hint="x")
        db.add_all([queue, credential])
        db.flush()
        return queue.id, credential.id


@pytest.mark.parametrize("can_transcribe", [True, False])
def test_a_pull_stores_the_calls_and_brings_their_audio(genesys, monkeypatch, can_transcribe):
    genesys.conversations = [conversation("c-1"), conversation("c-2")]
    genesys.words = {"c-1"}
    heard = []

    async def transcribed(key, audio, agent_channel):
        heard.append((audio, agent_channel))
        return [{"role": "agent", "content": "Hello.", "start_time": 0.0, "end_time": 1.0}], None, ""

    monkeypatch.setattr(recording_service, "_transcribe_deepgram", transcribed)
    monkeypatch.setattr(settings, "vapi_api_base", genesys.base)  # recording links may not be private, except a test stub's
    monkeypatch.setattr(recording_service, "_can_transcribe", lambda db, pid: can_transcribe)
    monkeypatch.setattr(recording_service.stack, "get_secret", lambda db, pid, provider, *a: type("S", (), {"value": "k"})() if provider == "deepgram" else None)
    with TestClient(app) as client:
        sign_in(client, f"Genesys pull {secrets.token_hex(4)}")
        pid = client.get("/api/v1/auth/me").json()["project"]["id"]
        queue_id, credential_id = make_source(pid)
        with session_scope() as db:
            source = Source(project_id=pid, name="Genesys", connector="genesys_cloud", agent_id=queue_id, credential_id=credential_id,
                            config={"api_base_url": genesys.base, "auth_base_url": genesys.base}, cursor={"last_cutoff": START.isoformat()},
                            enabled=True, evaluate=False)
            db.add(source)
            db.flush()
            source_id = source.id
        pull.pull_source(source_id, now=NOW, connectors_path=CONNECTORS)
        idle()
    with session_scope() as db:
        [done] = db.scalars(select(SourceRun).where(SourceRun.source_id == source_id))
        assert (done.status, done.accepted, done.rejected) == ("done", 2, 0), (done.error, done.rejections)
        stored = {c.external_id: c for c in db.scalars(select(CallLog).where(CallLog.project_id == pid))}
        assert {c.agent_id for c in stored.values()} == {queue_id}
        # masking would cut a signed link's signature out; the recording is fetched and kept
        assert all(c.recording_url.endswith("X-Amz-Signature=stub-signature") and c.recording_path for c in stored.values())
        assert recording_store.exists(stored["c-2"].recording_path)
        assert [t["role"] for t in stored["c-1"].transcript] == ["agent", "caller"]
        assert stored["c-2"].status == CallStatus.STORED
        assert [t["content"] for t in stored["c-2"].transcript] == (["Hello."] if can_transcribe else [])
    assert [channel for _, channel in heard] == ([0] if can_transcribe else [])  # the queue's default side


# recordings: both sides or nothing

def side(name: str) -> dict:
    return {"mediaUri": f"https://media.example.com/{name}.wav"}


SPLIT = {"0": side("caller"), "1": side("rep")}


def recordings(listed: dict, *downloads: tuple[int, object], recording_id: str = "rec-dual"):
    """What `recording_url` answers, and what it asked: the listing, then one answer per download request."""
    asked, waiting = [], list(downloads)

    def call(method, path, step, **kwargs):
        asked.append((path, kwargs["params"]))
        if path.endswith("/recordings"):
            return httpx.Response(200, json=[{"id": recording_id, "media": "audio", "mediaUris": listed}])
        status, body = waiting.pop(0) if len(waiting) > 1 else waiting[0]
        return httpx.Response(status, json=body)

    api = object.__new__(module()._Api)
    api.call = call
    return api.recording_url("c-1"), asked


@functools.cache  # each discover() loads the file again, with classes of its own
def module():
    return sys.modules[connector().connector.__module__]


def test_the_stereo_file_is_taken_over_either_side():
    url, asked = recordings({**SPLIT, "S": side("stereo")})
    assert url == side("stereo")["mediaUri"] and len(asked) == 1


def test_a_split_recording_is_asked_for_as_one_file(monkeypatch):
    monkeypatch.setattr(module().time, "sleep", lambda s: None)
    url, asked = recordings(SPLIT, (202, {}), (200, {"mediaUris": {"S": side("stereo")}}))
    assert url == side("stereo")["mediaUri"]
    wanted = ("/api/v2/conversations/c-1/recordings/rec-dual", {"formatId": "WAV", "download": "true"})
    assert asked[1:] == [wanted, wanted]


@pytest.mark.parametrize(("answer", "expected"), [
    ((404, {}), ""),
    ((200, {"mediaUris": SPLIT}), ""),
    ((200, {"mediaUris": {"0": side("caller"), "1": {}}}), ""),
    ((202, {}), None),
])
def test_one_side_of_a_split_recording_is_never_taken(monkeypatch, answer, expected):
    monkeypatch.setattr(module().time, "sleep", lambda s: None)
    url, _ = recordings(SPLIT, answer)
    assert url == expected


def test_a_split_recording_with_no_id_is_left():
    assert recordings(SPLIT, recording_id="")[0] == ""


def test_a_single_stream_is_taken_as_it_is():
    assert recordings({"0": side("mono")})[0] == side("mono")["mediaUri"]


# a hardened server calls public addresses only

STRICT = [("ENV", "production"), ("ALLOW_PRIVATE_PROVIDER_URLS", "false")]


@pytest.fixture()
def listener():
    """A live loopback socket: its port, and a count of who reached it."""
    server = socket.create_server(("127.0.0.1", 0))
    server.setblocking(False)

    def connections() -> int:
        count = 0
        while True:
            try:
                server.accept()[0].close()
            except BlockingIOError:
                return count
            count += 1

    with server:
        yield server.getsockname()[1], connections


def read_transcript(http: httpx.Client, url: str):
    api = object.__new__(module()._Api)
    api.http = http
    api.call = lambda *a, **kw: httpx.Response(200, json={"url": url})
    return api.transcript("c-1", ["leg"])


@pytest.mark.parametrize(("name", "value"), STRICT)
@pytest.mark.parametrize("url", ["https://127.0.0.1:{port}/admin", "https://169.254.169.254/latest/meta-data", "https://10.0.0.5/x",
                                 "https://100.64.0.1/x", "https://[::1]/x", "https://[::ffff:127.0.0.1]/x", "https://localhost:{port}/x",
                                 "https://localhost/x", "http://127.0.0.1:{port}/x"])
def test_a_private_transcript_link_is_refused_before_connecting(monkeypatch, listener, name, value, url):
    monkeypatch.setenv(name, value)
    port, connections = listener
    with httpx.Client(timeout=1.0, trust_env=False, verify=False) as http, pytest.raises(module().GenesysError):
        read_transcript(http, url.format(port=port))
    assert connections() == 0


def resolves_to(monkeypatch, *addresses: str) -> None:
    monkeypatch.setattr(module().socket, "getaddrinfo",
                        lambda host, port, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in addresses])


@pytest.mark.parametrize(("name", "value"), STRICT)
@pytest.mark.parametrize("addresses", [("10.0.0.5",), ("93.184.215.14", "127.0.0.1"), ()])
def test_a_name_with_any_private_address_is_refused(monkeypatch, name, value, addresses):
    monkeypatch.setenv(name, value)
    resolves_to(monkeypatch, *addresses)
    sent = []
    with httpx.Client(transport=httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200, json={}))) as http:
        with pytest.raises(module().GenesysError):
            read_transcript(http, "https://storage.example.com/t")
    assert sent == []


def test_a_public_name_is_called_at_the_address_that_was_checked(monkeypatch):
    monkeypatch.setenv("ENV", "production")
    resolves_to(monkeypatch, "93.184.215.14")
    sent = []
    with httpx.Client(transport=httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200, json={}))) as http:
        read_transcript(http, "https://storage.example.com:8443/t?sig=abc")
    [request] = sent
    assert str(request.url) == "https://93.184.215.14:8443/t?sig=abc"
    assert request.headers["host"] == "storage.example.com:8443" and request.extensions["sni_hostname"] == "storage.example.com"


@pytest.mark.parametrize("url", ["https://127.0.0.1", "https://localhost", "https://[::1]", "https://10.0.0.5"])
def test_no_private_base_url_where_private_addresses_are_not_allowed(monkeypatch, url):
    monkeypatch.setenv("ALLOW_PRIVATE_PROVIDER_URLS", "false")
    with pytest.raises(ValidationError):
        connector().connector.Config(api_base_url=url)


def test_the_connector_process_is_told_that_private_addresses_are_refused(monkeypatch):
    """Also when the server read it from a .env file, which the child does not see."""
    monkeypatch.delenv("ALLOW_PRIVATE_PROVIDER_URLS", raising=False)
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)
    assert pull._child_environment()["ALLOW_PRIVATE_PROVIDER_URLS"] == "false"
