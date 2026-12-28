# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract for Google Vertex AI service-account keys (provider `vertex_ai`), written from the frozen
contract without reading the implementation.

It drives only surfaces that existed before the feature: POST/GET /api/v1/credentials, /credentials/{id}/test,
/api/v1/settings, stack.judge_llm, llm.chat_json / chat_turn, seed.import_env_credentials and `python -m app.doctor`.
Google is two stand-ins: a local HTTP server (OAuth2 token and OpenAI-compatible Chat Completions), and, for requests
that would leave the machine (the default token and Vertex addresses), a patched transport that records and answers
them. Nothing here reaches the network. Every key is made up for the test run."""
import asyncio
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import httpx2
import jwt
import pytest
from app import seed, stack
from app.config import Settings, settings
from app.db import session_scope
from app.main import app
from app.models import Credential, Project
from app.providers import llm
from conftest import sign_in
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fastapi.testclient import TestClient
from pydantic import BaseModel

BACKEND = Path(__file__).resolve().parents[2] / "backend"
MODEL = "google/gemini-3.8-flash"
GOOGLE_TOKEN_URI = "https://oauth2.googleapis.com/token"
SCOPE = "https://www.googleapis.com/auth/cloud-platform"
GRANT = "urn:ietf:params:oauth:grant-type:jwt-bearer"
PROJECT = "acme-evals-123"
MESSAGES = [{"role": "user", "content": "Reply with a JSON object."}]
_PUBLIC_IP = "142.250.0.1"
GLOBAL_HOST = "aiplatform.googleapis.com"  # where a key with no location goes
MULTI_REGION_HOSTS = {"us": "aiplatform.us.rep.googleapis.com", "eu": "aiplatform.eu.rep.googleapis.com"}
# PEM-shaped but not a key; put together so the export's scan for real keys needs no exemption
UNLOADABLE_KEY = "\nSECRETMARKERSECRETMARKER\n".join(f"{'-' * 5}{end} PRIVATE KEY{'-' * 5}" for end in ("BEGIN", "END")) + "\n"


def _pem(key) -> str:
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()


@pytest.fixture(scope="module")
def rsa_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="module")
def private_key(rsa_key):
    return _pem(rsa_key)


def service_account(private_key: str, /, **changes) -> dict:
    """A made-up service account. The email is new every time, so no two tests share a cached token. A change to None
    removes the field."""
    made = {"type": "service_account", "project_id": PROJECT, "private_key_id": uuid.uuid4().hex, "private_key": private_key,
            "client_email": f"judge-{uuid.uuid4().hex[:12]}@{PROJECT}.iam.example", "client_id": "1234567890"}
    made |= changes
    return {k: v for k, v in made.items() if v is not None}


def vertex_host(location: str) -> str:
    if location == "global":
        return GLOBAL_HOST
    return MULTI_REGION_HOSTS.get(location) or f"{location}-aiplatform.googleapis.com"


def assert_no_secrets(text: str, private_key: str = "", tokens=()) -> None:
    """No line of the private key, no raw service-account JSON and no access token in `text`."""
    for line in private_key.splitlines():
        if line and "-----" not in line:
            assert line[:32] not in text, "part of the private key is shown"
    assert "BEGIN PRIVATE KEY" not in text
    for marker in ('"private_key":', "'private_key':", '\\"private_key\\":', '"client_email":'):
        assert marker not in text, "raw service-account JSON is shown"
    for token in tokens:
        assert token not in text, "an access token is shown"


# the local stand-in for Google


class Google:
    def __init__(self) -> None:
        self.token_requests: list[dict] = []
        self.chat_requests: list[dict] = []
        self.issued: list[str] = []
        self.expires_in = 3600
        self.token_status = 200
        self.token_delay = 0.0
        self.chat_statuses: list[int] = []  # answered in order, then 200
        self.chat_status = 200
        self.echo_bearer = False  # an error body that repeats the Authorization header, as some gateways do
        self.message: dict = {"role": "assistant", "content": '{"ok": true}'}
        self.lock = threading.Lock()
        self.url = ""

    @property
    def token_uri(self) -> str:
        return f"{self.url}/token"

    @property
    def endpoint_base(self) -> str:
        return f"{self.url}/vertex"

    def bearers(self) -> list[str]:
        return [r["headers"].get("authorization", "") for r in self.chat_requests]

    def mint(self, content_type: str, body: str) -> tuple[int, dict]:
        time.sleep(self.token_delay)
        with self.lock:
            form = {k: v[0] for k, v in parse_qs(body).items()}
            self.token_requests.append({"content_type": content_type, "form": form})
            if self.token_status != 200:
                return self.token_status, {"error": "invalid_grant", "error_description": "Invalid JWT Signature."}
            token = f"ya29.stub-{uuid.uuid4().hex}"
            self.issued.append(token)
            return 200, {"access_token": token, "expires_in": self.expires_in, "token_type": "Bearer"}

    def chat(self, path: str, headers: dict, body: dict) -> tuple[int, dict]:
        with self.lock:
            self.chat_requests.append({"path": path, "headers": headers, "json": body})
            status = self.chat_statuses.pop(0) if self.chat_statuses else self.chat_status
        if status != 200:
            said = f"refused: {headers.get('authorization', '')}" if self.echo_bearer else "refused by the stub"
            return status, {"error": {"code": status, "message": said, "status": "UNAUTHENTICATED"}}
        finish = "tool_calls" if self.message.get("tool_calls") else "stop"
        return 200, {"id": "c1", "object": "chat.completion", "created": 0, "model": body.get("model", ""),
                     "choices": [{"index": 0, "message": self.message, "finish_reason": finish}],
                     "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}


@contextmanager
def google_server():
    google = Google()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("content-length") or 0)).decode()
            headers = {k.lower(): v for k, v in self.headers.items()}
            if self.path == "/token":
                status, answer = google.mint(headers.get("content-type", ""), body)
            elif self.path.endswith("/chat/completions"):
                status, answer = google.chat(self.path, headers, json.loads(body))
            else:
                status, answer = 404, {"error": {"message": f"no route {self.path}"}}
            sent = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(sent)))
            self.end_headers()
            self.wfile.write(sent)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    google.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield google
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.fixture()
def google():
    with google_server() as g:
        yield g


@pytest.fixture(autouse=True)
def outside(monkeypatch):
    """Every request for a host that is not this machine, recorded and answered here: (host, path, headers, body)."""
    sent: list[dict] = []

    def patch(lib):
        real = lib.AsyncHTTPTransport.handle_async_request

        async def fake(self, request):
            host = request.headers.get("host", request.url.host)
            if host.split(":")[0] in ("127.0.0.1", "localhost"):
                return await real(self, request)
            body = (await request.aread()).decode(errors="replace")
            sent.append({"host": host, "path": request.url.path, "scheme": request.url.scheme,
                         "headers": {k.lower(): v for k, v in request.headers.items()}, "body": body})
            if request.url.path.endswith("/token"):
                answer = {"access_token": f"ya29.outside-{uuid.uuid4().hex}", "expires_in": 3600, "token_type": "Bearer"}
            else:
                answer = {"id": "c1", "object": "chat.completion", "created": 0, "model": MODEL,
                          "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"ok": true}'}, "finish_reason": "stop"}]}
            return lib.Response(200, json=answer, request=request)

        monkeypatch.setattr(lib.AsyncHTTPTransport, "handle_async_request", fake)

    patch(httpx)
    patch(httpx2)
    real_lookup = socket.getaddrinfo
    fixed = {"oauth2.googleapis.com": _PUBLIC_IP, GLOBAL_HOST: _PUBLIC_IP, **dict.fromkeys(MULTI_REGION_HOSTS.values(), _PUBLIC_IP), "token.private.example": "10.1.2.3",
             "token.metadata.example": "169.254.169.254"}

    def lookup(host, port, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        address = fixed.get(name) or (_PUBLIC_IP if str(name).endswith("-aiplatform.googleapis.com") else None)
        if address:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 0))]
        return real_lookup(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    return sent


LLM_KEYS = ("openai", "anthropic", "openrouter", "groq", "custom_openai", "vertex_ai")


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, "Vertex contract")
        project_id = c.get("/api/v1/auth/me").json()["project"]["id"]
        with session_scope() as db:
            db.query(Credential).filter(Credential.project_id == project_id, Credential.provider.in_(LLM_KEYS)).delete()
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {}}}).status_code == 200
        yield c


def project_id(c) -> int:
    return c.get("/api/v1/auth/me").json()["project"]["id"]


def post(c, secret, meta: dict | None = None, name: str = "vertex"):
    if isinstance(secret, dict):
        secret = json.dumps(secret)
    return c.post("/api/v1/credentials", json={"provider": "vertex_ai", "secret": secret, "name": name, "meta": meta or {}})


def assert_refused(resp) -> None:
    """422 for what is wrong with the key, not because the server does not know the provider."""
    assert resp.status_code == 422, resp.text
    assert "Unknown provider" not in resp.text


def add(c, google: Google, private_key: str, meta: dict | None = None, name: str = "vertex", **changes) -> int:
    """A saved key whose token and Chat Completions addresses are the local stand-in."""
    account = service_account(private_key, **({"token_uri": google.token_uri} | changes))
    resp = post(c, account, {"endpoint_base": google.endpoint_base} | (meta or {}), name)
    assert resp.status_code == 200, resp.text
    return resp.json()["id"]


def judge(c) -> llm.LLMConfig:
    pid = project_id(c)
    with session_scope() as db:
        return stack.judge_llm(db, db.get(Project, pid))


def ask_json(cfg, **kw):
    return asyncio.run(llm.chat_json(cfg, MESSAGES, data_class="masked", **kw))


def ask_turn(cfg, tools=None, **kw):
    return asyncio.run(llm.chat_turn(cfg, MESSAGES, tools, data_class="masked", **kw))


def key_test(c, cred_id: int) -> dict:
    resp = c.post(f"/api/v1/credentials/{cred_id}/test")
    assert resp.status_code == 200, resp.text
    return resp.json()


def stored(c) -> list[dict]:
    return [x for x in c.get("/api/v1/credentials").json() if x["provider"] == "vertex_ai"]


def assertion_of(google: Google, index: int = 0) -> str:
    return google.token_requests[index]["form"]["assertion"]


def claims(assertion: str) -> dict:
    return jwt.decode(assertion, options={"verify_signature": False})


# provider, defaults and settings


def test_vertex_ai_is_an_llm_provider_with_a_default_judge_model(client):
    assert "vertex_ai" in llm.LLM_PROVIDERS
    assert llm.DEFAULT_MODELS["judge"]["vertex_ai"] == MODEL
    options = client.get("/api/v1/settings").json()["options"]
    assert "vertex_ai" in options["llm_providers"]
    assert "vertex_ai" in options["credential_providers"]
    assert options["default_models"]["judge"]["vertex_ai"] == MODEL


def test_a_saved_key_is_the_judge_with_the_default_model(client, google, private_key):
    cred_id = add(client, google, private_key)
    cfg = judge(client)
    assert (cfg.provider, cfg.model) == ("vertex_ai", MODEL)
    body = client.get("/api/v1/settings").json()
    using = body["stack"]["judge_llm"]
    assert using["ok"] is True and using["using"] == f"vertex_ai/{MODEL}" and using["credential"]["id"] == cred_id
    assert google.token_requests == [], "saving a key or reading settings mints no token"


def test_the_chosen_model_and_key_are_used(client, google, private_key):
    add(client, google, private_key, name="first")
    second_email = "second-judge@acme-evals-123.iam.example"
    second = add(client, google, private_key, name="second", client_email=second_email)
    choice = {"provider": "vertex_ai", "model": "google/gemini-2.5-pro", "credential_id": second}
    assert client.patch("/api/v1/settings", json={"settings": {"judge_llm": choice}}).status_code == 200
    assert ask_json(judge(client)) == {"ok": True}
    assert claims(assertion_of(google))["iss"] == second_email
    assert google.chat_requests[0]["json"]["model"] == "google/gemini-2.5-pro"


# validation of the key


def test_a_good_key_is_saved_and_never_shown_again(client, private_key, caplog):
    caplog.set_level(logging.DEBUG)
    resp = post(client, service_account(private_key))
    assert resp.status_code == 200, resp.text
    assert resp.json()["provider"] == "vertex_ai"
    for text in (resp.text, client.get("/api/v1/credentials").text, client.get("/api/v1/settings").text,
                 client.get("/api/v1/auth/me").text, caplog.text):
        assert_no_secrets(text, private_key)


@pytest.mark.parametrize("secret", [
    "not json at all SECRETMARKER",
    '{"type": "service_account", "private_key": "SECRETMARKER"',
    '["SECRETMARKER"]',
    '"SECRETMARKER"',
    "null",
], ids=["text", "cut-off", "list", "string", "null"])
def test_a_secret_that_is_not_a_json_object_is_refused(client, secret):
    resp = post(client, secret)
    assert_refused(resp)
    assert "SECRETMARKER" not in resp.text
    assert stored(client) == []


@pytest.mark.parametrize("changes", [
    {"type": "authorized_user"},
    {"type": None},
    {"client_email": None},
    {"client_email": ""},
    {"client_email": "no-at-sign.iam.example"},
    {"client_email": 5},
    {"private_key": None},
    {"private_key": ""},
    {"private_key": UNLOADABLE_KEY},
    {"project_id": None},
    {"project_id": ""},
], ids=["wrong-type", "no-type", "no-email", "empty-email", "email-without-at", "email-not-text", "no-key", "empty-key",
        "unloadable-key", "no-project", "empty-project"])
def test_a_key_with_a_missing_or_wrong_field_is_refused(client, private_key, caplog, changes):
    caplog.set_level(logging.DEBUG)
    resp = post(client, service_account(private_key, **changes))
    assert_refused(resp)
    for text in (resp.text, caplog.text):
        assert "SECRETMARKER" not in text
        assert_no_secrets(text, private_key)
    assert stored(client) == []


def test_a_private_key_that_is_not_rsa_is_refused(client):
    other = _pem(ec.generate_private_key(ec.SECP256R1()))
    resp = post(client, service_account(other))
    assert_refused(resp)
    assert_no_secrets(resp.text, other)
    assert stored(client) == []


BAD_PROJECTS = ["Acme-Evals-123", "abcde", "a" * 31, "1acme-evals", "-acme-evals", "acme-evals-", "acme_evals",
                "acme evals", "acme-evals/locations/x", "acme-evals?x=1", "acme.evals"]
GOOD_PROJECTS = ["abcdef", "a" * 30, "acme-evals-123"]


@pytest.mark.parametrize("bad", BAD_PROJECTS)
def test_a_project_id_google_would_not_give_is_refused(client, private_key, bad):
    for account, meta in ((service_account(private_key, project_id=bad), {}),
                          (service_account(private_key), {"project_id": bad})):  # the one in meta is the one used
        resp = post(client, account, meta)
        assert_refused(resp)
        assert_no_secrets(resp.text, private_key)
    assert stored(client) == []


@pytest.mark.parametrize("good", GOOD_PROJECTS)
def test_a_well_formed_project_id_is_taken(client, private_key, good):
    assert post(client, service_account(private_key, project_id=good)).status_code == 200


@pytest.mark.parametrize("in_json", [None, "Not A Project"], ids=["none-in-json", "bad-in-json"])
def test_the_project_in_meta_stands_in_for_the_one_in_the_json(client, private_key, in_json):
    resp = post(client, service_account(private_key, project_id=in_json), {"project_id": "other-project-9"})
    assert resp.status_code == 200, resp.text


@pytest.mark.parametrize("location", ["US-Central1", "us-central", "uscentral1", "us_central1", "evil.example",
                                      "us-central1.evil.example", "evil.example/us-central1", "us-central1/..",
                                      "us-central1@evil.example", "us central1", "globalx",
                                      "usa", "US", "EU", "apac", "us.rep", "eu.evil.example", "us/.."])
def test_a_location_that_is_not_a_region_or_global_is_refused(client, private_key, location):
    resp = post(client, service_account(private_key), {"location": location})
    assert_refused(resp)
    assert_no_secrets(resp.text, private_key)
    assert stored(client) == []


@pytest.mark.parametrize("location", ["global", "us", "eu", "us-central1", "europe-west4"])
def test_a_region_multi_region_or_global_is_taken(client, private_key, location):
    assert post(client, service_account(private_key), {"location": location}).status_code == 200


# SSRF: the token address and the test override


UNSAFE_TOKEN_URIS = [
    "http://oauth2.googleapis.com/token",
    "https://127.0.0.1/token",
    "https://localhost/token",
    "https://[::1]/token",
    "https://10.0.0.5/token",
    "https://192.168.1.1/token",
    "https://169.254.169.254/token",
    "http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token",
    "https://token.private.example/token",
    "https://token.metadata.example/token",
    "file:///etc/passwd",
]


@pytest.mark.parametrize("token_uri", UNSAFE_TOKEN_URIS)
def test_a_hardened_server_refuses_an_unsafe_token_address(client, private_key, monkeypatch, outside, token_uri):
    monkeypatch.setattr(settings, "env", "selfhost")
    resp = post(client, service_account(private_key, token_uri=token_uri))
    assert_refused(resp)
    assert_no_secrets(resp.text, private_key)
    assert stored(client) == [] and outside == []


@pytest.mark.parametrize("token_uri", [None, GOOGLE_TOKEN_URI], ids=["default", "google"])
def test_a_hardened_server_takes_googles_token_address(client, private_key, monkeypatch, token_uri):
    monkeypatch.setattr(settings, "env", "selfhost")
    resp = post(client, service_account(private_key, token_uri=token_uri))
    assert resp.status_code == 200, resp.text


def test_a_token_address_saved_earlier_is_checked_again_when_used(client, google, private_key, monkeypatch):
    cred_id = add(client, google, private_key)
    monkeypatch.setattr(settings, "env", "selfhost")
    out = key_test(client, cred_id)
    assert out["ok"] is False
    with pytest.raises(llm.LLMError):
        ask_json(judge(client))
    assert google.token_requests == [] and google.chat_requests == []
    assert_no_secrets(out["detail"], private_key)


def test_a_hardened_server_ignores_a_saved_endpoint_override(client, google, private_key, monkeypatch, outside):
    """Saved on a developer machine with the override, then run hardened: the call goes to Vertex, never the override."""
    resp = post(client, service_account(private_key), {"endpoint_base": google.endpoint_base})
    assert resp.status_code == 200, resp.text
    monkeypatch.setattr(settings, "env", "selfhost")
    assert ask_json(judge(client)) == {"ok": True}
    assert key_test(client, resp.json()["id"])["ok"] is True
    assert google.chat_requests == [] and google.token_requests == []
    chats = [r for r in outside if r["path"].endswith("/chat/completions")]
    assert len(chats) == 2 and all(r["host"] == GLOBAL_HOST for r in chats)


def test_a_hardened_server_never_calls_an_endpoint_override_it_is_given(client, google, private_key, monkeypatch, outside):
    monkeypatch.setattr(settings, "env", "selfhost")
    resp = post(client, service_account(private_key), {"endpoint_base": google.endpoint_base})
    assert resp.status_code in (200, 422), resp.text  # ignored or refused
    assert "Unknown provider" not in resp.text
    if resp.status_code == 200:
        assert ask_json(judge(client)) == {"ok": True}
        assert any(r["host"] == GLOBAL_HOST for r in outside)
    assert google.chat_requests == []


# the default addresses


@pytest.mark.parametrize(("location", "host"), [
    (None, GLOBAL_HOST),
    ("global", GLOBAL_HOST),
    ("us", "aiplatform.us.rep.googleapis.com"),
    ("eu", "aiplatform.eu.rep.googleapis.com"),
    ("us-central1", "us-central1-aiplatform.googleapis.com"),
    ("europe-west4", "europe-west4-aiplatform.googleapis.com"),
], ids=["default", "global", "us", "eu", "us-central1", "europe-west4"])
def test_without_an_override_the_call_goes_to_vertex(client, private_key, outside, location, host):
    account = service_account(private_key)  # no token_uri: Google's
    meta = {"location": location} if location else {}
    assert post(client, account, meta).status_code == 200
    assert ask_json(judge(client)) == {"ok": True}
    token, chat = outside
    assert (token["scheme"], token["host"], token["path"]) == ("https", "oauth2.googleapis.com", "/token")
    assert claims(parse_qs(token["body"])["assertion"][0])["aud"] == GOOGLE_TOKEN_URI
    assert (chat["scheme"], chat["host"]) == ("https", host)
    assert chat["path"] == f"/v1beta1/projects/{PROJECT}/locations/{location or 'global'}/endpoints/openapi/chat/completions"
    assert chat["headers"]["authorization"].startswith("Bearer ya29.outside-")
    assert json.loads(chat["body"])["model"] == MODEL


def test_the_project_in_meta_is_the_one_in_the_address(client, private_key, outside):
    assert post(client, service_account(private_key), {"project_id": "other-project-9"}).status_code == 200
    ask_json(judge(client))
    assert "/projects/other-project-9/locations/global/" in outside[-1]["path"]


# the token exchange


def test_the_token_is_asked_for_with_a_signed_jwt(client, google, private_key, rsa_key):
    email = "claims@acme-evals-123.iam.example"
    add(client, google, private_key, client_email=email)
    before = int(time.time())
    assert ask_json(judge(client)) == {"ok": True}
    [asked] = google.token_requests
    assert asked["content_type"].startswith("application/x-www-form-urlencoded")
    assert set(asked["form"]) == {"grant_type", "assertion"} and asked["form"]["grant_type"] == GRANT
    assertion = asked["form"]["assertion"]
    assert jwt.get_unverified_header(assertion)["alg"] == "RS256"
    got = jwt.decode(assertion, rsa_key.public_key(), algorithms=["RS256"], audience=google.token_uri)  # the signature
    assert got["iss"] == email and got["scope"] == SCOPE and got["aud"] == google.token_uri
    assert before - 60 <= got["iat"] <= int(time.time()) + 5
    assert got["exp"] == got["iat"] + 3600
    [chat] = google.chat_requests
    assert chat["path"] == "/vertex/chat/completions"
    assert chat["headers"]["authorization"] == f"Bearer {google.issued[0]}"


@pytest.mark.parametrize(("expires_in", "mints"), [(3600, 1), (600, 1), (290, 3), (10, 3)])
def test_a_token_is_kept_until_less_than_five_minutes_remain(client, google, private_key, expires_in, mints):
    google.expires_in = expires_in
    add(client, google, private_key)
    cfg = judge(client)
    ask_json(cfg)
    ask_turn(cfg)
    ask_json(cfg)
    assert len(google.token_requests) == mints
    assert google.bearers()[-1] == f"Bearer {google.issued[-1]}"


def test_requests_at_once_mint_one_token(client, google, private_key):
    google.token_delay = 0.3
    add(client, google, private_key)
    cfg = judge(client)

    async def many():
        return await asyncio.gather(*(llm.chat_json(cfg, MESSAGES, data_class="masked") for _ in range(8)))

    assert asyncio.run(many()) == [{"ok": True}] * 8
    assert len(google.token_requests) == 1
    assert set(google.bearers()) == {f"Bearer {google.issued[0]}"}


def test_another_private_key_does_not_get_the_cached_token(client, google, private_key):
    email = "rotated@acme-evals-123.iam.example"
    add(client, google, private_key, client_email=email)
    ask_json(judge(client))
    rotated = _pem(rsa.generate_private_key(public_exponent=65537, key_size=2048))
    add(client, google, rotated, client_email=email)  # the same name: replaces the key
    ask_json(judge(client))
    assert len(google.token_requests) == 2
    assert google.bearers() == [f"Bearer {t}" for t in google.issued]


def test_another_token_address_does_not_get_the_cached_token(client, google, private_key):
    email = "moved@acme-evals-123.iam.example"
    add(client, google, private_key, client_email=email)
    ask_json(judge(client))
    with google_server() as other:
        add(client, other, private_key, client_email=email)
        ask_json(judge(client))
        assert len(other.token_requests) == 1 and other.bearers() == [f"Bearer {other.issued[0]}"]
    assert len(google.token_requests) == 1


@pytest.mark.parametrize("call", [ask_json, ask_turn], ids=["chat_json", "chat_turn"])
def test_a_401_gets_a_new_token_and_one_more_try(client, google, private_key, call):
    add(client, google, private_key)
    cfg = judge(client)
    google.chat_statuses = [401]
    call(cfg)
    assert len(google.token_requests) == 2 and len(google.issued) == 2
    assert google.bearers() == [f"Bearer {t}" for t in google.issued]
    call(cfg)  # the new token is the cached one now
    assert len(google.token_requests) == 2 and google.bearers()[-1] == f"Bearer {google.issued[1]}"


@pytest.mark.parametrize("call", [ask_json, ask_turn], ids=["chat_json", "chat_turn"])
def test_a_second_401_fails_without_showing_the_token(client, google, private_key, caplog, call):
    caplog.set_level(logging.DEBUG)
    add(client, google, private_key)
    google.chat_status, google.echo_bearer = 401, True
    with pytest.raises(llm.LLMError) as failed:
        call(judge(client))
    assert len(google.chat_requests) == 2 and len(google.token_requests) == 2
    for text in (str(failed.value), repr(failed.value), caplog.text):
        assert_no_secrets(text, private_key, google.issued)


def test_another_error_is_not_tried_with_a_new_token(client, google, private_key, caplog):
    caplog.set_level(logging.DEBUG)
    add(client, google, private_key)
    google.chat_status, google.echo_bearer = 403, True
    with pytest.raises(llm.LLMError) as failed:
        ask_turn(judge(client))
    assert len(google.chat_requests) == 1 and len(google.token_requests) == 1
    for text in (str(failed.value), repr(failed.value), caplog.text):
        assert_no_secrets(text, private_key, google.issued)


def test_a_refused_token_exchange_fails_without_secrets(client, google, private_key, caplog):
    caplog.set_level(logging.DEBUG)
    cred_id = add(client, google, private_key)
    google.token_status = 400
    with pytest.raises(llm.LLMError) as failed:
        ask_json(judge(client))
    out = key_test(client, cred_id)
    assert out["ok"] is False
    assert google.chat_requests == [], "no call without a token"
    for text in (str(failed.value), repr(failed.value), out["detail"], caplog.text):
        assert_no_secrets(text, private_key)


# Test on the key


def test_test_mints_a_token_and_sends_one_chat_request(client, google, private_key):
    cred_id = add(client, google, private_key)
    out = key_test(client, cred_id)
    assert out["ok"] is True and MODEL in out["detail"], out
    assert len(google.token_requests) == 1
    [chat] = google.chat_requests
    assert chat["path"] == "/vertex/chat/completions"
    assert chat["headers"]["authorization"] == f"Bearer {google.issued[0]}"
    assert chat["json"]["model"] == MODEL and chat["json"]["messages"]
    assert_no_secrets(json.dumps(out), private_key, google.issued)


def test_test_gets_a_new_token_after_a_401_once(client, google, private_key):
    cred_id = add(client, google, private_key)
    google.chat_statuses = [401]
    out = key_test(client, cred_id)
    assert out["ok"] is True, out
    assert len(google.chat_requests) == 2
    assert google.bearers() == [f"Bearer {t}" for t in google.issued] and len(google.issued) == 2


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_failed_test_says_so_without_the_token(client, google, private_key, caplog, status):
    caplog.set_level(logging.DEBUG)
    cred_id = add(client, google, private_key)
    google.chat_status, google.echo_bearer = status, True
    resp = client.post(f"/api/v1/credentials/{cred_id}/test")
    assert resp.status_code == 200 and resp.json()["ok"] is False, resp.text
    assert len(google.chat_requests) == (2 if status == 401 else 1)
    for text in (resp.text, caplog.text):
        assert_no_secrets(text, private_key, google.issued)


# the Chat Completions path


class Verdict(BaseModel):
    value: bool
    explanation: str


def test_structured_output_and_token_usage(client, google, private_key, monkeypatch):
    used = []
    monkeypatch.setattr(llm.telemetry, "usage", lambda *args, **kw: used.append(args))
    add(client, google, private_key)
    google.message = {"role": "assistant", "content": '{"value": true, "explanation": "fine"}'}
    assert ask_json(judge(client), schema=Verdict) == {"value": True, "explanation": "fine"}
    [chat] = google.chat_requests
    assert chat["json"]["response_format"]["type"] == "json_schema"
    assert set(chat["json"]["response_format"]["json_schema"]["schema"]["properties"]) == {"value", "explanation"}
    assert [a[:2] for a in used] == [(11, 7)]


def test_tools_are_sent_and_tool_calls_read(client, google, private_key):
    add(client, google, private_key)
    google.message = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": '{"order": "A1"}'}}]}
    tool = {"name": "lookup", "description": "Find an order", "parameters": {"type": "object", "properties": {"order": {"type": "string"}}}}
    turn = ask_turn(judge(client), [tool])
    assert turn["tool_calls"] == [{"id": "call-1", "name": "lookup", "arguments": {"order": "A1"}}]
    assert turn["stop"] == "tool"
    assert google.chat_requests[0]["json"]["tools"] == [{"type": "function", "function": tool}]


@pytest.fixture()
def traced(monkeypatch):
    """What the platform's own traces are handed."""
    held: list[str] = []
    real = llm.telemetry.generation

    def generation(purpose, model, provider, messages, *args, **kw):
        held.append(json.dumps(messages))
        return real(purpose, model, provider, messages, *args, **kw)

    monkeypatch.setattr(llm.telemetry, "generation", generation)
    monkeypatch.setattr(llm.telemetry, "generation_output", lambda span, text: held.append(str(text)))
    return held


@pytest.mark.parametrize("call", [llm.chat_json, llm.chat_turn], ids=["chat_json", "chat_turn"])
def test_source_code_needs_consent_and_is_never_traced(client, google, private_key, traced, call):
    add(client, google, private_key)
    cfg = judge(client)
    code = [{"role": "user", "content": "def SOURCEMARKER(): pass"}]
    with pytest.raises(llm.MaskingBlockedError):
        asyncio.run(call(cfg, code, data_class="source_code"))
    assert google.token_requests == [] and google.chat_requests == []
    google.message = {"role": "assistant", "content": '{"quote": "REPLYMARKER"}'}
    asyncio.run(call(cfg, code, data_class="source_code", allow_source_code=True))
    assert "SOURCEMARKER" in json.dumps(google.chat_requests[0]["json"])
    assert traced and "SOURCEMARKER" not in "".join(traced) and "REPLYMARKER" not in "".join(traced)
    assert any("not recorded" in t for t in traced)


def test_the_token_and_key_are_not_traced(client, google, private_key, traced):
    add(client, google, private_key)
    ask_json(judge(client))
    assert_no_secrets("".join(traced), private_key, google.issued)


# .env: settings and seed


def test_the_settings_read_the_environment(monkeypatch):
    for name in ("SERVICE_ACCOUNT_JSON", "PROJECT_ID", "LOCATION", "MODEL"):
        monkeypatch.delenv(f"VERTEX_AI_{name}", raising=False)
    plain = Settings(_env_file=None)
    assert plain.vertex_ai_service_account_json == "" and plain.vertex_ai_project_id == ""
    assert plain.vertex_ai_location == "global" and plain.vertex_ai_model == MODEL
    monkeypatch.setenv("VERTEX_AI_SERVICE_ACCOUNT_JSON", '{"x": 1}')
    monkeypatch.setenv("VERTEX_AI_PROJECT_ID", "other-project-9")
    monkeypatch.setenv("VERTEX_AI_LOCATION", "europe-west4")
    monkeypatch.setenv("VERTEX_AI_MODEL", "google/gemini-2.5-pro")
    given = Settings(_env_file=None)
    assert (given.vertex_ai_service_account_json, given.vertex_ai_project_id, given.vertex_ai_location, given.vertex_ai_model) == \
        ('{"x": 1}', "other-project-9", "europe-west4", "google/gemini-2.5-pro")


@pytest.mark.parametrize("overrides", [False, True], ids=["from-the-json", "from-env"])
def test_a_key_in_env_is_imported_and_used(client, private_key, monkeypatch, outside, overrides):
    monkeypatch.setattr(settings, "vertex_ai_service_account_json", json.dumps(service_account(private_key)))
    project, location, model = PROJECT, "global", MODEL
    if overrides:
        project, location, model = "other-project-9", "europe-west4", "google/gemini-2.5-pro"
        monkeypatch.setattr(settings, "vertex_ai_project_id", project)
        monkeypatch.setattr(settings, "vertex_ai_location", location)
        monkeypatch.setattr(settings, "vertex_ai_model", model)
    pid = project_id(client)
    with session_scope() as db:
        assert "vertex_ai" in seed.import_env_credentials(db, db.get(Project, pid))
    [cred] = stored(client)
    assert cred["source"] == "env"
    assert_no_secrets(json.dumps(cred), private_key)
    assert ask_json(judge(client)) == {"ok": True}
    chat = outside[-1]
    assert chat["host"] == vertex_host(location)
    assert f"/projects/{project}/locations/{location}/" in chat["path"]
    assert json.loads(chat["body"])["model"] == model


# doctor

VAULT = Fernet.generate_key().decode()


def doctor(tmp_path, *args: str, **env: str) -> tuple[list[dict], str]:
    """(the "llm key" results, everything printed)"""
    child = dict(os.environ) | {"DATA_DIR": str(tmp_path / "data"), "VAULT_KEY": VAULT, "ENV": "", "AUTH_URL": "http://127.0.0.1:1",
                                "AWS_EC2_METADATA_DISABLED": "true"}
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "CUSTOM_OPENAI_API_KEY",
                 "VERTEX_AI_SERVICE_ACCOUNT_JSON", "VERTEX_AI_PROJECT_ID"):
        child[name] = ""
    ran = subprocess.run([sys.executable, "-m", "app.doctor", "--json", *args], cwd=BACKEND, env=child | env, capture_output=True,
                         text=True, timeout=60)
    printed = ran.stdout + ran.stderr
    assert "Traceback" not in printed, printed[-2000:]
    return [r for r in json.loads(ran.stdout)["checks"] if r["check"] == "llm key"], printed


@pytest.fixture()
def no_stored_keys():
    with TestClient(app):  # the tables
        pass

    def clear():
        with session_scope() as db:
            db.query(Credential).delete()

    clear()
    yield
    clear()


def test_doctor_sees_a_key_in_env_without_printing_it(no_stored_keys, private_key, tmp_path):
    results, printed = doctor(tmp_path, VERTEX_AI_SERVICE_ACCOUNT_JSON=json.dumps(service_account(private_key)))
    assert [r["status"] for r in results] == ["OK"], results
    assert "Vertex" in results[0]["found"]
    assert_no_secrets(printed, private_key)


@pytest.mark.parametrize("token_status", [200, 400], ids=["works", "refused"])
def test_doctor_tries_a_stored_key(no_stored_keys, google, private_key, tmp_path, token_status):
    google.token_status = token_status
    account = json.dumps(service_account(private_key, token_uri=google.token_uri))
    with session_scope() as db:
        project = Project(name=f"doctor vertex {uuid.uuid4().hex[:6]}")
        db.add(project)
        db.flush()
        pid = project.id
        db.add(Credential(project_id=pid, provider="vertex_ai", name="v", secret_enc=Fernet(VAULT).encrypt(account.encode()).decode(),
                          hint="", meta={"endpoint_base": google.endpoint_base}))
    try:
        results, printed = doctor(tmp_path, "--llm")
        assert [r["status"] for r in results] == ["OK" if token_status == 200 else "FAIL"], results
        assert "Vertex" in results[0]["found"]
        assert len(google.token_requests) >= 1
        assert len(google.chat_requests) == (1 if token_status == 200 else 0)
        assert_no_secrets(printed, private_key, google.issued)
    finally:
        with suppress(Exception), session_scope() as db:
            db.query(Credential).filter_by(project_id=pid).delete()
            db.query(Project).filter_by(id=pid).delete()
