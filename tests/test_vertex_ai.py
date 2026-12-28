# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Google Vertex AI with a service-account key: what is accepted, how the token is minted and kept, and that neither the
key nor a token reaches an answer or an error. A local server stands in for Google's two endpoints."""
import asyncio
import gc
import json
import threading
import weakref
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs

import httpx
import jwt
import openai
import pytest
from app import netguard
from app.config import Settings, settings
from app.main import app
from app.providers import llm, vertex_auth
from app.routers.auth import TEST_MODELS, _provider_message
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from conftest import sign_in

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PEM = KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
ASK = [{"role": "user", "content": "hi"}]


class Google(ThreadingHTTPServer):
    """The token endpoint and the chat endpoint. `refuse`: how many chat requests answer 401, echoing the token."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.minted: list[str] = []
        self.assertions: list[str] = []
        self.chats: list[tuple[str, str, dict]] = []
        self.refuse = 0
        self.token_status = 200
        self.url = f"http://127.0.0.1:{self.server_address[1]}"

    def key(self, **changes) -> str:
        return json.dumps({"type": "service_account", "project_id": "acme-evals", "client_email": "judge@acme-evals.example",
                           "private_key": PEM, "token_uri": f"{self.url}/token", **changes})


class Handler(BaseHTTPRequestHandler):
    server: Google

    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers["content-length"])).decode()
        if self.path == "/token":
            form = parse_qs(raw)
            assert form["grant_type"] == ["urn:ietf:params:oauth:grant-type:jwt-bearer"]
            self.server.assertions.append(form["assertion"][0])
            if self.server.token_status != 200:
                return self.answer(self.server.token_status, {"error": "invalid_grant", "error_description": form["assertion"][0]})
            self.server.minted.append(f"ya29.token-number-{len(self.server.minted) + 1}")
            return self.answer(200, {"access_token": self.server.minted[-1], "expires_in": 3600})
        auth = self.headers["authorization"]
        self.server.chats.append((self.path, auth, json.loads(raw)))
        if self.server.refuse:
            self.server.refuse -= 1
            return self.answer(401, {"error": {"message": f"Request had invalid credentials: {auth}"}})
        self.answer(200, {"id": "c", "object": "chat.completion", "created": 1, "model": "google/gemini-3.8-flash",
                          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"value": true}'}}],
                          "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})

    def answer(self, status: int, body) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def google():
    server = Google()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    vertex_auth._tokens.clear()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture()
def api():
    with TestClient(app) as c:
        sign_in(c, "Vertex AI")
        for cred in c.get("/api/v1/credentials").json():
            if cred["provider"] in llm.LLM_PROVIDERS:
                c.delete(f"/api/v1/credentials/{cred['id']}")
        yield c


def config(google, **meta) -> llm.LLMConfig:
    return llm.LLMConfig("vertex_ai", "google/gemini-3.8-flash", google.key(), meta={"endpoint_base": f"{google.url}/openapi", **meta})


def save(api, secret: str, **meta):
    return api.post("/api/v1/credentials", json={"provider": "vertex_ai", "secret": secret, "name": "gcp", "meta": meta})


def no_secrets(text: str, google=None) -> None:
    assert PEM.splitlines()[1] not in text and "PRIVATE KEY" not in text
    for token in google.minted if google else []:
        assert token not in text


def test_the_token_is_signed_for_the_key_and_kept(google):
    async def twice():
        return await asyncio.gather(*(llm.chat_json(config(google), ASK, data_class="synthetic") for _ in range(2)))

    assert asyncio.run(twice()) == [{"value": True}, {"value": True}]
    [assertion] = google.assertions  # two calls at once, one token
    claims = jwt.decode(assertion, KEY.public_key(), algorithms=["RS256"], audience=f"{google.url}/token")
    assert claims["iss"] == "judge@acme-evals.example" and claims["exp"] - claims["iat"] == 3600
    assert claims["scope"] == "https://www.googleapis.com/auth/cloud-platform"
    assert {(path, auth) for path, auth, _ in google.chats} == {("/openapi/chat/completions", f"Bearer {google.minted[0]}")}


def test_a_token_near_its_end_is_replaced(google, monkeypatch):
    account = vertex_auth.service_account(google.key())
    first = asyncio.run(vertex_auth.access_token(account))
    now = vertex_auth.time.monotonic()
    monkeypatch.setattr(vertex_auth.time, "monotonic", lambda: now + 3600 - 299)
    assert asyncio.run(vertex_auth.access_token(account)) != first


def test_a_refused_token_is_replaced_once(google):
    google.refuse = 1
    assert asyncio.run(llm.chat(config(google), ASK, data_class="synthetic"))
    assert [auth for _, auth, _ in google.chats] == [f"Bearer {t}" for t in google.minted] and len(google.minted) == 2


def test_a_second_refusal_is_an_error_without_the_token(google):
    google.refuse = 2
    with pytest.raises(llm.LLMError) as failed:
        asyncio.run(llm.chat(config(google), ASK, data_class="synthetic"))
    assert len(google.chats) == 2 and "invalid credentials" in str(failed.value)
    chain: BaseException | None = failed.value
    while chain is not None:  # what a logged traceback prints
        no_secrets(str(chain), google)
        chain = chain.__cause__ or (None if chain.__suppress_context__ else chain.__context__)


def test_source_code_still_needs_consent(google):
    with pytest.raises(llm.MaskingBlockedError):
        asyncio.run(llm.chat_json(config(google), ASK, data_class="source_code"))
    assert google.assertions == []


@pytest.mark.parametrize(("location", "host", "path"), [
    ("global", "aiplatform.googleapis.com", "locations/global"),
    ("europe-west4", "europe-west4-aiplatform.googleapis.com", "locations/europe-west4"),
    ("", "aiplatform.googleapis.com", "locations/global"),
    ("us", "aiplatform.us.rep.googleapis.com", "locations/us"),
    ("eu", "aiplatform.eu.rep.googleapis.com", "locations/eu"),
])
def test_the_address_follows_from_project_and_location(google, location, host, path):
    account = vertex_auth.service_account(google.key(), {"location": location, "project_id": "other-project"})
    assert account.base_url == f"https://{host}/v1beta1/projects/other-project/{path}/endpoints/openapi"


def test_a_hardened_server_takes_no_stub_and_no_private_token_address(google, monkeypatch):
    monkeypatch.setattr(settings, "env", "selfhost")
    monkeypatch.setattr(settings, "allow_private_provider_urls", True)
    account = vertex_auth.service_account(google.key(token_uri="https://oauth2.googleapis.com/token"), {"endpoint_base": google.url})
    assert account.base_url.startswith("https://aiplatform.googleapis.com/")
    with pytest.raises(vertex_auth.VertexAuthError, match="https"):
        vertex_auth.service_account(google.key())
    with pytest.raises(vertex_auth.VertexAuthError, match="refused"):
        vertex_auth.check_urls(replace(account, token_uri="https://169.254.169.254/token"))


@pytest.mark.parametrize(("changes", "meta", "says"), [
    ({"type": "authorized_user"}, {}, "service_account"),
    ({"client_email": "nobody"}, {}, "client_email"),
    ({"private_key": PEM[:200]}, {}, "private_key"),
    ({"private_key": None}, {}, "private_key"),
    ({"private_key": ""}, {}, "private_key"),
    ({"project_id": ""}, {}, "project_id"),
    ({}, {"project_id": "Bad_Project"}, "project_id"),
    ({}, {"location": "us-central1.evil.example"}, "location"),
])
def test_a_bad_key_file_is_refused_without_being_quoted(api, google, changes, meta, says):
    resp = save(api, google.key(**changes), **meta)
    assert resp.status_code == 422 and says in resp.json()["detail"]
    no_secrets(resp.text)


@pytest.mark.parametrize("secret", ["not json " + PEM, "[1]"])
def test_a_secret_that_is_no_key_file_is_refused(api, secret):
    resp = save(api, secret)
    assert resp.status_code == 422
    no_secrets(resp.text)


def test_save_test_and_judge(api, google):
    saved = save(api, google.key(), endpoint_base=f"{google.url}/openapi", base_url="https://elsewhere.example/v1")
    assert saved.status_code == 200
    no_secrets(saved.text + api.get("/api/v1/credentials").text)
    assert saved.json()["hint"] == "judge@acme-evals.example"
    assert saved.json()["meta"] == {"project_id": "acme-evals", "location": "global", "endpoint_base": f"{google.url}/openapi"}
    google.refuse = 1
    out = api.post(f"/api/v1/credentials/{saved.json()['id']}/test").json()
    assert out["ok"] is True and "google/gemini-3.8-flash" in out["detail"] and len(google.minted) == 2
    assert google.chats[-1][0] == "/openapi/chat/completions" and google.chats[-1][2]["max_tokens"] == 1
    stack = api.get("/api/v1/settings").json()["stack"]["judge_llm"]
    assert stack["using"] == "vertex_ai/google/gemini-3.8-flash"


def test_the_test_call_names_a_failure_without_secrets(api, google):
    cid = save(api, google.key(), endpoint_base=f"{google.url}/openapi").json()["id"]
    google.refuse = 2
    out = api.post(f"/api/v1/credentials/{cid}/test")
    assert out.json()["ok"] is False and "invalid credentials" in out.json()["detail"]
    no_secrets(out.text, google)
    vertex_auth._tokens.clear()
    google.token_status = 400
    out = api.post(f"/api/v1/credentials/{cid}/test")
    assert out.json()["ok"] is False and "invalid_grant" in out.json()["detail"]
    assert google.assertions[-1] not in out.text


def test_a_token_address_that_does_not_answer(google, monkeypatch):
    async def down(*args, **kwargs):
        raise OSError(f"boom {kwargs['data']['assertion']}")

    monkeypatch.setattr(netguard, "request", down)
    with pytest.raises(llm.LLMError, match="token endpoint") as failed:
        asyncio.run(llm.chat(config(google), ASK, data_class="synthetic"))
    assert "eyJ" not in str(failed.value)


def test_an_error_wrapped_in_a_list_is_read_without_the_token():
    resp = httpx.Response(403, json=[{"error": {"message": "Permission denied for ya29.secret-token"}}])
    assert _provider_message(resp, "ya29.secret-token") == "Permission denied for ***"


def test_the_environment_key_is_imported(google, monkeypatch):
    from app import seed
    from app.db import session_scope
    from app.models import Credential, Project

    monkeypatch.setattr(settings, "vertex_ai_service_account_json", google.key())
    monkeypatch.setattr(settings, "vertex_ai_project_id", "")
    monkeypatch.setattr(settings, "vertex_ai_location", "global")
    monkeypatch.setattr(settings, "vertex_ai_model", "google/gemini-3.8-flash")
    with session_scope() as db:
        project = Project(name="Vertex env", settings={})
        db.add(project)
        db.flush()
        assert "vertex_ai" in seed.import_env_credentials(db, project)
        db.flush()
        cred = db.query(Credential).filter_by(project_id=project.id, provider="vertex_ai").one()
        assert cred.meta == {"location": "global", "model": "google/gemini-3.8-flash"}
        assert cred.hint.startswith("judge@")
        db.delete(cred)
        db.delete(project)


def test_the_defaults(google, monkeypatch):
    for name in ("VERTEX_AI_LOCATION", "VERTEX_AI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    plain = Settings(_env_file=None)
    assert (plain.vertex_ai_location, plain.vertex_ai_model) == ("global", "google/gemini-3.8-flash")
    assert llm.DEFAULT_MODELS["judge"]["vertex_ai"] == TEST_MODELS["vertex_ai"] == "google/gemini-3.8-flash"
    assert vertex_auth.service_account(google.key()).location == "global"


def test_a_key_is_parsed_once(google, monkeypatch):
    parsed: list[bytes] = []
    load = vertex_auth.load_pem_private_key
    monkeypatch.setattr(vertex_auth, "load_pem_private_key", lambda data, password: parsed.append(data) or load(data, password=password))
    vertex_auth._keys.clear()
    first, second = (vertex_auth.service_account(google.key()) for _ in range(2))
    assert len(parsed) == 1 and first.signing_key is second.signing_key
    assert all("PRIVATE KEY" not in digest and len(digest) == 64 for digest in vertex_auth._keys)


def test_the_parsed_keys_are_bounded(google, monkeypatch):
    monkeypatch.setattr(vertex_auth, "MAX_KEYS", 2)
    vertex_auth._keys.clear()
    for blank_lines in range(4):
        vertex_auth.service_account(google.key(private_key=PEM + "\n" * blank_lines))
    assert len(vertex_auth._keys) == 2


def test_a_closed_loop_is_let_go_after_a_contended_lock(google):
    account = vertex_auth.service_account(google.key())
    loops: list[weakref.ref] = []

    async def contend():
        loops.append(weakref.ref(asyncio.get_running_loop()))
        await asyncio.gather(*(vertex_auth.access_token(account) for _ in range(3)))

    vertex_auth._locks.clear()
    for _ in range(3):
        vertex_auth._tokens.clear()  # so that the calls queue on the lock again
        asyncio.run(contend())
    asyncio.run(vertex_auth.access_token(account))  # a cached token: the sweep still runs
    gc.collect()
    assert not any(loop.is_closed() for loop in vertex_auth._locks)
    assert [loop() for loop in loops] == [None, None, None]


def test_the_proxy_is_asked_for_googles_hosts_by_name():
    assert {"oauth2.googleapis.com", "aiplatform.googleapis.com", "aiplatform.us.rep.googleapis.com",
            "aiplatform.eu.rep.googleapis.com"} <= netguard.PROVIDER_HOSTS


@pytest.mark.parametrize("error,said", [(429, "LLMError (429)"), ("auth", "the key was revoked")])
def test_an_untraced_failure_still_says_what_kind_it_was(monkeypatch, error, said):
    async def token(account):
        if error == "auth":
            raise vertex_auth.VertexAuthError("the key was revoked")
        return "tok"

    async def fails(*a, **kw):
        raise openai.RateLimitError("quoted request", response=httpx.Response(429, request=httpx.Request("POST", "https://x.example")), body=None)

    monkeypatch.setattr(vertex_auth, "service_account", lambda *a: SimpleNamespace(endpoint_base="https://x.example", base_url=None))
    monkeypatch.setattr(vertex_auth, "access_token", token)
    monkeypatch.setattr(llm, "_openai_turn", fails)
    with pytest.raises(llm.LLMError) as caught:
        asyncio.run(llm.chat_turn(llm.LLMConfig("vertex_ai", "google/m", "k"), [{"role": "user", "content": "x"}], data_class="test_conversation"))
    assert said in str(caught.value) and "quoted request" not in str(caught.value)
