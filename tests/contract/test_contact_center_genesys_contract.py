# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# ruff: noqa: E402  (the environment is set before the app is imported: these run without conftest)
"""Contract: human contact center queues, the Genesys Cloud pull connector, and Deepgram transcription.

No database and no outside network: the API is called with a stand-in session, Genesys and Deepgram are HTTP servers on
loopback, and any other name lookup is refused. Every name here is made up.

    pytest --noconftest tests/contract/test_contact_center_genesys_contract.py
"""
import asyncio
import base64
import contextlib
import inspect
import io
import json
import logging
import math
import os
import re
import socket
import struct
import tempfile
import threading
import traceback
import wave
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from pydantic import SecretStr

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="cc-contract-"))
for _name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ELEVENLABS_API_KEY", "DEEPGRAM_API_KEY"):
    os.environ[_name] = ""

from app import deps, stack
from app.config import settings
from app.db import get_db
from app.deps import current
from app.main import app
from app.models import Agent, CallLog, Project, utcnow
from app.principal import Principal
from app.routers import calls_intake, catalog
from app.services import recording as recording_service
from fastapi.testclient import TestClient
from hyprel_ingest.discover import discover
from hyprel_ingest.sdk import Cursor, PullConnector

ROOT = Path(__file__).resolve().parents[2]
REGIONS = ("mypurecloud.com", "mypurecloud.ie", "mypurecloud.de", "mypurecloud.jp", "mypurecloud.com.au", "aps1.pure.cloud",
           "apne2.pure.cloud", "cac1.pure.cloud", "euw2.pure.cloud", "mec1.pure.cloud", "sae1.pure.cloud", "usw2.pure.cloud",
           "use2.us-gov-pure.cloud")
CLIENT_ID = "fictional-client-id"
CLIENT_SECRET = "fictional-client-secret-7Qx"
ACCESS_TOKEN = "fictional-access-token-9Zk"
QUEUE_ID = "11111111-aaaa-4bbb-8ccc-000000000001"
QUEUE_NAME = "Meridian Cards Support"
REP_ID = "22222222-aaaa-4bbb-8ccc-000000000002"
REP_NAME = "Priya Nair"
STARTED = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
CUTOFF = datetime(2026, 12, 2, tzinfo=timezone.utc)
CURSOR = Cursor(last_cutoff=datetime(2026, 12, 1, tzinfo=timezone.utc))


# network

@pytest.fixture(autouse=True)
def looked_up(monkeypatch):
    """Every host name asked for. Only this machine resolves."""
    names: list[str] = []
    real = socket.getaddrinfo

    def only_local(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else str(host)
        names.append(name)
        if name not in ("127.0.0.1", "localhost", "::1"):
            raise socket.gaierror(f"contract tests reach no outside host: {name}")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", only_local)
    return names


@contextlib.contextmanager
def serve(handle):
    """An HTTP server on loopback. `handle(method, path, query, headers, body)` gives (status, JSON)."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _answer(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            parts = urlsplit(self.path)
            status, answer = handle(self.command, parts.path, parse_qs(parts.query), {k.lower(): v for k, v in self.headers.items()}, body)
            data = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = _answer

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def private_ok(monkeypatch):
    """A developer machine: a loopback base URL is allowed."""
    monkeypatch.setenv("ALLOW_PRIVATE_PROVIDER_URLS", "true")
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.delenv("HARDENED", raising=False)
    monkeypatch.setattr(settings, "allow_private_provider_urls", True)
    monkeypatch.setattr(settings, "env", "")


# human queues, through the API with a stand-in session

class FakeDB:
    def __init__(self, rows=()):
        self.rows = {(type(r), r.id): r for r in rows}
        self.added: list = []

    def get(self, model, ident, **kwargs):
        return self.rows.get((model, ident))

    def add(self, row):
        for column in row.__table__.columns:
            if getattr(row, column.key, None) is None and column.default is not None:
                value = column.default.arg
                setattr(row, column.key, value(None) if callable(value) else value)
        row.id = row.id or 41
        row.created_at = row.created_at or utcnow()
        self.added.append(row)

    def commit(self):
        pass

    flush = rollback = close = commit

    def refresh(self, row):
        pass

    def scalars(self, *args, **kwargs):
        return iter(())

    def scalar(self, *args, **kwargs):
        return None


@contextlib.contextmanager
def api(db):
    who = Principal(project=Project(id=1, name="Banyan Bank"), user={"id": "u1", "email": "asha@banyan.example", "name": "Asha Rao"}, role="admin")

    async def signed_in(request):  # the permission check asks for the session before any route runs
        return {"user": who.user, "organization": {"id": "org-1", "name": "Banyan Bank"}, "role": "admin"}

    real_lookup = deps.session_lookup
    deps.session_lookup = signed_in
    app.dependency_overrides[current] = lambda: who
    app.dependency_overrides[get_db] = lambda: db
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.dependency_overrides.pop(current, None)
        app.dependency_overrides.pop(get_db, None)
        deps.session_lookup = real_lookup


def test_contact_center_is_an_agent_provider():
    assert "contact_center" in catalog.AGENT_PROVIDERS


@pytest.mark.parametrize("side", ["auto", "left", "right"])
def test_a_human_queue_is_created_as_voice_with_its_details(side, monkeypatch):
    monkeypatch.setattr(catalog.sor_ledger, "record", lambda *args, **kwargs: None)  # the audit ledger needs a database
    config = {"default_agent_channel": side, "queue_name": QUEUE_NAME, "department": "Cards", "genesys_queue_id": QUEUE_ID}
    db = FakeDB()
    with api(db) as client:
        r = client.post("/api/v1/agents", json={"name": QUEUE_NAME, "provider": "contact_center", "provider_config": config})
    assert r.status_code in (200, 201), r.text
    assert (r.json()["provider"], r.json()["channel"]) == ("contact_center", "voice")
    assert db.added[0].provider_config == config


@pytest.mark.parametrize("side", ["middle", "LEFT", 0])
def test_a_wrong_default_agent_channel_is_refused(side):
    db = FakeDB()
    with api(db) as client:
        r = client.post("/api/v1/agents", json={"name": "Q", "provider": "contact_center", "provider_config": {"default_agent_channel": side}})
    assert r.status_code == 422, r.text
    assert "default_agent_channel" in r.text
    assert db.added == []


def test_no_prompt_fix_is_drafted_for_a_human_queue():
    queue = Agent(id=7, project_id=1, name=QUEUE_NAME, provider="contact_center", channel="voice", description="Coach the rep.", provider_config={})
    with api(FakeDB([queue])) as client:
        r = client.post("/api/v1/agents/7/loop/fix", json={"issue_ids": [1]})
    assert r.status_code == 422, r.text
    assert "Prompt fixes are not available for human contact center queues" in r.text


def test_the_agent_list_can_be_asked_for_one_kind():
    parameters = app.openapi()["paths"]["/api/v1/agents"]["get"].get("parameters", [])
    kind = next((p for p in parameters if p["name"] == "kind"), None)
    assert kind is not None and kind["in"] == "query" and not kind.get("required")
    assert '"ai"' in json.dumps(kind["schema"]) and '"contact_center"' in json.dumps(kind["schema"])


# the Genesys Cloud connector

def _found():
    return next((d for d in discover(ROOT / "selfhost" / "connectors") if d.name == "genesys_cloud"), None)


@pytest.fixture()
def genesys():
    found = _found()
    assert found is not None, "selfhost/connectors has no genesys_cloud connector"
    assert found.error == "" and found.connector is not None, found.error
    return found.connector


def test_the_connector_is_listed_with_its_two_secrets(genesys):
    found = _found()
    assert issubclass(genesys, PullConnector)
    assert found.display_name == "Genesys Cloud CX"
    assert found.secret_names == ["client_id", "client_secret"]
    assert found.secret_labels == {"client_id": "OAuth Client ID", "client_secret": "OAuth Client Secret"}
    assert found.config_schema.get("additionalProperties") is False


def test_the_config_defaults(genesys):
    config = genesys.Config()
    assert (config.region, config.queue_ids, config.agent_channel, config.include_recordings, config.api_base_url, config.auth_base_url) == (
        "aps1.pure.cloud", [], "auto", True, "", "")


@pytest.mark.parametrize("region", REGIONS)
def test_every_genesys_region_is_accepted(genesys, region):
    assert genesys.Config(region=region).region == region


@pytest.mark.parametrize("region", ["", "localhost", "example.com", "api.mypurecloud.com", "mypurecloud.com.evil.example",
                                    "evil.example/mypurecloud.com", "aps1.pure.cloud@evil.example", "pure.cloud"])
def test_any_other_host_is_refused_as_a_region(genesys, region):
    with pytest.raises(ValueError):
        genesys.Config(region=region)


@pytest.mark.parametrize("bad", [{"agent_channel": "middle"}, {"client_secret": "x"}])
def test_a_wrong_or_unknown_setting_is_refused(genesys, bad):
    with pytest.raises(ValueError):
        genesys.Config(**bad)


class Genesys:
    """The parts of Genesys Cloud's API the connector reads. `audio_only` conversations have no transcript."""

    def __init__(self, count=1, audio_only=(), token_status=200, query_status=200):
        self.ids = [f"c0000000-0000-4000-8000-{n:012d}" for n in range(1, count + 1)]
        self.count = count
        self.audio_only = set(audio_only)
        self.token_status, self.query_status = token_status, query_status
        self.url = ""
        self.tokens: list[tuple[dict, bytes]] = []
        self.queries: list[dict] = []
        self.api_auth: set[str] = set()

    def conversation(self, cid):
        def session(n):
            return {"mediaType": "voice", "sessionId": f"{cid}-{n}", "communicationId": f"{cid}-{n}",
                    "segments": [{"segmentType": "interact", "queueId": QUEUE_ID, "segmentStart": STARTED.isoformat()}]}

        return {"conversationId": cid, "conversationStart": "2026-12-01T10:00:00.000Z", "conversationEnd": "2026-12-01T10:05:00.000Z",
                "originatingDirection": "inbound", "participants": [
                    {"participantId": "p-customer", "purpose": "customer", "participantName": "Caller", "sessions": [session("customer")]},
                    {"participantId": "p-acd", "purpose": "acd", "participantName": QUEUE_NAME, "sessions": [session("acd")]},
                    {"participantId": "p-agent", "purpose": "agent", "userId": REP_ID, "participantName": REP_NAME, "sessions": [session("agent")]}]}

    def handle(self, method, path, query, headers, body):
        if path.endswith("/oauth/token"):
            self.tokens.append((headers, body))
            if self.token_status != 200:
                return self.token_status, {"error": "invalid_client", "description": f"bad secret {CLIENT_SECRET}"}
            return 200, {"access_token": ACCESS_TOKEN, "token_type": "bearer", "expires_in": 3600}
        if path.startswith("/download/"):
            start = int(STARTED.timestamp() * 1000)

            def phrase(who, text, at, millis):
                return {"participantPurpose": who, "text": text, "decoratedText": text, "startTimeMs": start + at, "duration": {"milliseconds": millis}}

            return 200, {"conversationId": path.split("/")[-1], "conversationStartTime": start, "startTime": start, "transcripts": [{"phrases": [
                phrase("internal", "Thank you for calling Banyan Bank, this is Priya.", 1000, 2500),
                phrase("external", "My card was declined this morning.", 4000, 2000)]}]}
        self.api_auth.add(headers.get("authorization", ""))
        if path == "/api/v2/analytics/conversations/details/query" and method == "POST":
            asked = json.loads(body)
            self.queries.append(asked)
            if self.query_status != 200:
                return self.query_status, {"message": f"failed for token {ACCESS_TOKEN}"}
            paging = asked.get("paging") or {}
            size, page = int(paging.get("pageSize", 25)), int(paging.get("pageNumber", 1))
            return 200, {"conversations": [self.conversation(c) for c in self.ids[(page - 1) * size:page * size]], "totalHits": self.count}
        if m := re.fullmatch(r"/api/v2/speechandtextanalytics/conversations/([^/]+)/communications/([^/]+)/transcripturls?", path):
            cid = m.group(1)
            if cid in self.audio_only or not m.group(2).startswith(cid):
                return 404, {"message": "no transcript", "code": "not.found"}
            return 200, {"url": f"{self.url}/download/{cid}"}
        if m := re.fullmatch(r"/api/v2/conversations/([^/]+)/recordings", path):
            media = f"{self.url}/media/{m.group(1)}.wav"
            return 200, [{"id": "rec-1", "conversationId": m.group(1), "media": "audio", "fileState": "AVAILABLE", "mediaUris": {"S": {"mediaUri": media}}}]
        if path == f"/api/v2/users/{REP_ID}":
            return 200, {"id": REP_ID, "name": REP_NAME}
        if path == f"/api/v2/routing/queues/{QUEUE_ID}":
            return 200, {"id": QUEUE_ID, "name": QUEUE_NAME}
        return 404, {"message": "unknown"}


@contextlib.contextmanager
def stubbed(**kwargs):
    stub = Genesys(**kwargs)
    with serve(stub.handle) as url:
        stub.url = url
        yield stub


def pull(genesys, stub, **config):
    made = genesys.Config(api_base_url=stub.url, auth_base_url=stub.url, **config)
    secrets = {"client_id": SecretStr(CLIENT_ID), "client_secret": SecretStr(CLIENT_SECRET)}
    return list(genesys().fetch(made, secrets, CURSOR, CUTOFF))


def test_it_signs_in_with_client_credentials_and_uses_the_token(genesys, private_ok):
    with stubbed() as stub:
        assert len(pull(genesys, stub)) == 1
    headers, body = stub.tokens[0]
    form = parse_qs(body.decode())
    assert form["grant_type"] == ["client_credentials"]
    basic = "Basic " + base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
    assert headers.get("authorization") == basic or (form.get("client_id"), form.get("client_secret")) == ([CLIENT_ID], [CLIENT_SECRET])
    assert stub.api_auth and all(a.lower() == f"bearer {ACCESS_TOKEN}".lower() for a in stub.api_auth)


def test_a_conversation_has_its_turns_recording_and_metadata(genesys, private_ok):
    with stubbed() as stub:
        (got,) = pull(genesys, stub)
    cid = stub.ids[0]
    assert (got.source_type, got.channel) == ("genesys_cloud", "voice")
    assert cid in got.external_id
    turns = [s for s in got.steps if s.kind == "turn"]
    # internal is the company's person: "human_agent" or "assistant" in the canonical record, both read as the agent
    assert turns[0].role in ("human_agent", "assistant") and turns[1].role == "user"
    assert [v.role for v in got.turns][0] != [v.role for v in got.turns][1]
    assert [t.content for t in turns] == ["Thank you for calling Banyan Bank, this is Priya.", "My card was declined this morning."]
    assert got.started_at == STARTED
    assert [(t.start_ms, t.end_ms) for t in turns] == [(1000, 3500), (4000, 6000)]
    assert got.recording_url == f"{stub.url}/media/{cid}.wav"
    meta = got.metadata
    assert (meta["genesys_conversation_id"], meta["queue_id"], meta["queue_name"], meta["human_rep_name"], meta["human_rep_id"]) == (
        cid, QUEUE_ID, QUEUE_NAME, REP_NAME, REP_ID)
    assert "agent_channel" not in meta


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_chosen_agent_channel_travels_in_the_metadata(genesys, private_ok, side):
    with stubbed() as stub:
        (got,) = pull(genesys, stub, agent_channel=side)
    assert got.metadata["agent_channel"] == side


def test_recordings_can_be_left_out(genesys, private_ok):
    with stubbed() as stub:
        (got,) = pull(genesys, stub, include_recordings=False)
    assert got.recording_url == "" and got.steps


def test_a_call_with_audio_and_no_transcript_still_arrives(genesys, private_ok):
    with stubbed(count=2, audio_only=["c0000000-0000-4000-8000-000000000001"]) as stub:
        got = {c.metadata["genesys_conversation_id"]: c for c in pull(genesys, stub)}
    quiet, spoken = got[stub.ids[0]], got[stub.ids[1]]
    assert quiet.steps == [] and quiet.recording_url == f"{stub.url}/media/{stub.ids[0]}.wav"
    assert quiet.metadata["human_rep_name"] == REP_NAME
    assert len(spoken.steps) == 2


def test_every_page_of_the_analytics_query_is_read(genesys, private_ok):
    with stubbed(count=101) as stub:  # one more than the largest page Genesys gives
        got = pull(genesys, stub, include_recordings=False)
    assert sorted(c.metadata["genesys_conversation_id"] for c in got) == stub.ids
    assert len(stub.queries) >= 2
    assert all(re.fullmatch(r"20\d\d-\d\d-\d\dT[^/]+/20\d\d-\d\d-\d\dT[^/]+", q["interval"]) for q in stub.queries)


def test_queue_ids_filter_the_query(genesys, private_ok):
    other = "33333333-aaaa-4bbb-8ccc-000000000003"
    with stubbed() as stub:
        pull(genesys, stub, queue_ids=[QUEUE_ID, other])
    filters = json.dumps(stub.queries[0]["segmentFilters"])
    assert "queueId" in filters and QUEUE_ID in filters and other in filters


def test_without_queue_ids_no_queue_is_asked_for(genesys, private_ok):
    with stubbed() as stub:
        pull(genesys, stub)
    assert "queueId" not in json.dumps(stub.queries[0])


@pytest.mark.parametrize("failing", [{"token_status": 401}, {"query_status": 500}])
def test_a_failure_raises_and_shows_no_secret_or_token(genesys, private_ok, caplog, failing):
    caplog.set_level(logging.DEBUG)
    with stubbed(**failing) as stub, pytest.raises(Exception) as raised:
        pull(genesys, stub)
    assert stub.tokens
    said = "".join(traceback.format_exception(raised.value)) + repr(raised.value) + caplog.text
    assert CLIENT_SECRET not in said and ACCESS_TOKEN not in said


def test_a_pull_that_works_logs_no_secret_or_token(genesys, private_ok, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    with stubbed() as stub:
        got = pull(genesys, stub)
    out = capsys.readouterr()
    said = caplog.text + out.out + out.err + "".join(c.model_dump_json() for c in got)
    assert CLIENT_SECRET not in said and ACCESS_TOKEN not in said


@pytest.mark.parametrize("region", ["euw2.pure.cloud", "mypurecloud.com.au"])
def test_without_a_base_url_it_signs_in_at_the_region(genesys, looked_up, region):
    secrets = {"client_id": SecretStr(CLIENT_ID), "client_secret": SecretStr(CLIENT_SECRET)}
    with pytest.raises(Exception):
        list(genesys().fetch(genesys.Config(region=region), secrets, CURSOR, CUTOFF))
    assert f"login.{region}" in looked_up, looked_up


@pytest.mark.parametrize("name", ["api_base_url", "auth_base_url"])
@pytest.mark.parametrize("hardened", [("ENV", "production"), ("ENV", "selfhost"), ("HARDENED", "true")])
def test_a_hardened_server_refuses_a_custom_base_url(genesys, monkeypatch, looked_up, name, hardened):
    monkeypatch.setenv(*hardened)
    monkeypatch.delenv("ALLOW_PRIVATE_PROVIDER_URLS", raising=False)
    monkeypatch.setattr(settings, "allow_private_provider_urls", None)
    monkeypatch.setattr(settings, "env", os.environ.get("ENV", "selfhost"))
    secrets = {"client_id": SecretStr(CLIENT_ID), "client_secret": SecretStr(CLIENT_SECRET)}
    with pytest.raises(ValueError):
        list(genesys().fetch(genesys.Config(**{name: "https://collector.example"}), secrets, CURSOR, CUTOFF))
    assert "collector.example" not in looked_up


def test_plain_http_is_refused_where_private_addresses_are_not_allowed(genesys, monkeypatch, looked_up):
    monkeypatch.setenv("ALLOW_PRIVATE_PROVIDER_URLS", "false")
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)
    with stubbed() as stub, pytest.raises(ValueError):
        pull(genesys, stub)
    assert stub.tokens == []


# Deepgram

DEEPGRAM_KEY = "fictional-deepgram-key"
ELEVEN_KEY = "fictional-elevenlabs-key"
RATE = 8000
LOUD, SOFT = 12000, 3000  # how the stub tells the left channel (loud) from the right (soft)


def make_wav(*channels):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"".join(struct.pack("<" + "h" * len(channels), *s) for s in zip(*channels)))
    return buf.getvalue()


def tone(peak, seconds=1.0):
    return [int(peak * math.sin(2 * math.pi * 440 * i / RATE)) for i in range(int(seconds * RATE))]


STEREO = make_wav(tone(LOUD, 2.0), tone(SOFT, 2.0))
MONO = make_wav(tone(LOUD, 2.0))


def heard(*utterances):
    """A Deepgram pre-recorded answer for (speaker, start, end, text) utterances."""
    made, words = [], []
    for speaker, start, end, text in utterances:
        said = text.split()
        step = (end - start) / len(said)
        own = [{"word": w.strip(".,?!").lower(), "punctuated_word": w, "start": start + i * step, "end": start + (i + 1) * step,
                "speaker": speaker, "confidence": 0.99} for i, w in enumerate(said)]
        words += own
        made.append({"speaker": speaker, "start": start, "end": end, "transcript": text, "channel": 0, "words": own, "confidence": 0.99})
    return {"metadata": {"duration": max(u[2] for u in utterances), "channels": 1}, "results": {
        "channels": [{"alternatives": [{"transcript": " ".join(u[3] for u in utterances), "words": words, "confidence": 0.99}]}],
        "utterances": made}}


GREETING = [(0, 0.2, 0.7, "Hello?"), (0, 4.0, 5.5, "My card was declined this morning.")]
OPENING = [(0, 1.0, 3.0, "Thank you for calling Banyan Bank support, how can I help you today?"), (0, 6.0, 7.0, "Let me check that for you.")]


class Speech:
    """Deepgram and ElevenLabs. `left` and `right` are what each channel says."""

    def __init__(self, left=(), right=(), mono=()):
        self.says = {"left": left, "right": right, "mono": mono}
        self.deepgram: list[tuple[dict, dict, int]] = []  # query, headers, channels of the audio sent
        self.elevenlabs = 0

    def handle(self, method, path, query, headers, body):
        if path == "/v1/speech-to-text":
            self.elevenlabs += 1
            return 200, {"words": [{"type": "word", "text": "Hi", "start": 0.0, "end": 0.5, "speaker_id": "speaker_0", "channel_index": 0}]}
        if path != "/v1/listen":
            return 404, {}
        audio = body[body.find(b"RIFF"):]
        with wave.open(io.BytesIO(audio)) as w:
            channels, frames = w.getnchannels(), w.readframes(w.getnframes())
        self.deepgram.append(({k: v[0] for k, v in query.items()}, headers, channels))
        if query.get("diarize") == ["true"]:
            return 200, heard(*self.says["mono"])
        peak = max(abs(s) for s in struct.unpack(f"<{len(frames) // 2}h", frames))
        return 200, heard(*self.says["left" if peak > (LOUD + SOFT) / 2 else "right"])


@pytest.fixture()
def speech(monkeypatch):
    """Send every call to api.deepgram.com and api.elevenlabs.io to the stub, whichever httpx client makes it."""
    stub = Speech()
    with serve(stub.handle) as url:
        local = httpx.URL(url)
        real_async, real_sync = httpx.AsyncClient.send, httpx.Client.send

        def reroute(request):
            if request.url.host in ("api.deepgram.com", "api.elevenlabs.io"):
                request.url = request.url.copy_with(scheme="http", host=local.host, port=local.port)

        async def send_async(client, request, *args, **kwargs):
            if request.url.host in ("api.deepgram.com", "api.elevenlabs.io"):
                reroute(request)
                async with httpx.AsyncClient(trust_env=False) as plain:
                    answer = await real_async(plain, request)
                return answer
            return await real_async(client, request, *args, **kwargs)

        def send_sync(client, request, *args, **kwargs):
            if request.url.host in ("api.deepgram.com", "api.elevenlabs.io"):
                reroute(request)
                with httpx.Client(trust_env=False) as plain:
                    return real_sync(plain, request)
            return real_sync(client, request, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "send", send_async)
        monkeypatch.setattr(httpx.Client, "send", send_sync)
        yield stub


def keys(monkeypatch, *providers):
    secrets = {"deepgram": DEEPGRAM_KEY, "elevenlabs": ELEVEN_KEY}
    monkeypatch.setattr(stack, "available_providers", lambda db, project_id: set(providers))
    monkeypatch.setattr(stack, "get_secret", lambda db, project_id, provider, credential_id=None:
                        stack.Secret(secrets[provider], {}, 1) if provider in providers else None)


def transcribed(monkeypatch, audio, choice=None):
    """Run the transcribe job over one stored recording and give back the call it wrote."""
    call = CallLog(id=5, project_id=1, transcript=[], call_metadata={}, recording_path="rec.wav", duration_s=0, status="transcribing", error="")

    @contextlib.contextmanager
    def session():
        yield FakeDB([call])

    async def read(uri):
        return audio

    async def unmasked(project_id, turns):
        return turns

    monkeypatch.setattr(recording_service, "session_scope", session)
    monkeypatch.setattr(recording_service.recording_store, "read", read)
    monkeypatch.setattr(recording_service.intake_mask, "mask_turns_async", unmasked)
    monkeypatch.setattr(recording_service.conversations, "set_transcript", lambda db, c, turns: setattr(c, "transcript", turns))
    monkeypatch.setattr(recording_service.scoring, "ask", lambda db, call_id: None)
    asyncio.run(recording_service.transcribe(5, False, choice))
    assert not call.error, call.error
    return call


def test_a_deepgram_key_is_enough_to_transcribe(monkeypatch):
    keys(monkeypatch, "deepgram")
    assert recording_service._can_transcribe(FakeDB(), 1) is True


def test_with_neither_key_nothing_is_transcribed(monkeypatch):
    keys(monkeypatch)
    assert recording_service._can_transcribe(FakeDB(), 1) is False


def test_elevenlabs_is_used_when_both_keys_exist(monkeypatch, speech):
    keys(monkeypatch, "deepgram", "elevenlabs")
    transcribed(monkeypatch, MONO)
    assert speech.elevenlabs >= 1 and speech.deepgram == []


def test_each_stereo_channel_is_sent_to_nova_3_on_its_own(monkeypatch, speech):
    keys(monkeypatch, "deepgram")
    speech.says.update(left=OPENING, right=GREETING)
    transcribed(monkeypatch, STEREO)
    assert [channels for _, _, channels in speech.deepgram] == [1, 1]
    for query, headers, _ in speech.deepgram:
        assert (query["model"], query["language"], query["smart_format"], query["utterances"]) == ("nova-3", "multi", "true", "true")
        assert query.get("diarize", "false") == "false"
        assert headers["authorization"] == f"Token {DEEPGRAM_KEY}"


def spoken_by(call, role):
    return " ".join(t["content"] for t in call.transcript if t["role"] == role)


@pytest.mark.parametrize("agent_side", ["left", "right"])
def test_auto_takes_the_side_that_says_more_than_a_bare_greeting_as_the_agent(monkeypatch, speech, agent_side):
    keys(monkeypatch, "deepgram")
    speech.says.update({agent_side: OPENING, "right" if agent_side == "left" else "left": GREETING})
    call = transcribed(monkeypatch, STEREO)
    assert "Banyan Bank" in spoken_by(call, "agent") and "declined" in spoken_by(call, "caller")
    assert call.call_metadata["agent_channel"] == agent_side
    assert call.call_metadata["agent_channel_source"].startswith("auto:")
    starts = [t["start_time"] for t in call.transcript]
    assert starts == sorted(starts) and call.transcript[0]["content"].startswith("Hello")


@pytest.mark.parametrize(("choice", "side"), [(0, "left"), (1, "right")])
def test_the_uploaders_side_wins_over_the_guess(monkeypatch, speech, choice, side):
    keys(monkeypatch, "deepgram")
    # the chosen side is the one auto would not pick
    speech.says.update({side: GREETING, "right" if side == "left" else "left": OPENING})
    call = transcribed(monkeypatch, STEREO, choice)
    assert "declined" in spoken_by(call, "agent") and "Banyan Bank" in spoken_by(call, "caller")
    assert (call.call_metadata["agent_channel"], call.call_metadata["agent_channel_source"]) == (side, "user")


def test_mono_audio_is_diarized_and_its_speakers_mapped(monkeypatch, speech):
    keys(monkeypatch, "deepgram")
    speech.says["mono"] = [(1, 0.2, 0.7, "Hello?"), (0, 1.0, 3.0, "Thank you for calling Banyan Bank support, how can I help you today?"),
                           (1, 4.0, 5.5, "My card was declined this morning.")]
    call = transcribed(monkeypatch, MONO)
    ((query, _, _),) = speech.deepgram
    assert (query["model"], query["diarize"], query["utterances"]) == ("nova-3", "true", "true")
    assert "Banyan Bank" in spoken_by(call, "agent")
    assert "declined" in spoken_by(call, "caller") and "Hello" in spoken_by(call, "caller")
    assert "agent_channel" not in call.call_metadata


def test_the_upload_warning_names_both_providers():
    source = inspect.getsource(calls_intake)
    assert re.search(r"transcription is not set up \(add an? (Deepgram or ElevenLabs|ElevenLabs or Deepgram) key", source)
