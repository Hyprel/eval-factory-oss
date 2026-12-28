# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The audio judge on Vertex AI, and when a voice call is listened to there. A local server stands in for Google's two
endpoints; no database is used."""
import json
import logging
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from app import netguard
from app.eval import audio_judge as judge
from app.providers import llm, vertex_auth
from app.test_suites import voice_runner
from app.voice_sim import audio
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PEM = KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
MODEL = "google/gemini-3.8-flash"
LOUD = (8000 * np.sin(np.arange(16000) / 3)).astype(np.int16)
STEREO = audio.write_stereo(LOUD, np.concatenate([np.zeros(16000, np.int16), LOUD // 2]))


def scores(reason: str) -> str:
    return json.dumps({**{d: {"score": 2, "reason": reason} for d in judge.DIMENSIONS}, "reason": reason})


class Google(ThreadingHTTPServer):
    """The token endpoint and the chat endpoint. `refuse`: how many chat requests answer 401, echoing the token."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.minted: list[str] = []
        self.chats: list[tuple[str, str, dict]] = []
        self.refuse = 0
        self.says = lambda token: scores("cheerful about a fee")
        self.url = f"http://127.0.0.1:{self.server_address[1]}"

    def key(self, **changes) -> str:
        return json.dumps({"type": "service_account", "project_id": "acme-evals", "client_email": "judge@acme-evals.example",
                           "private_key": PEM, "token_uri": f"{self.url}/token", **changes})

    def config(self) -> llm.LLMConfig:
        return llm.LLMConfig("vertex_ai", MODEL, self.key(), meta={"endpoint_base": f"{self.url}/openapi"})


class Handler(BaseHTTPRequestHandler):
    server: Google

    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers["content-length"])).decode()
        if self.path == "/token":
            self.server.minted.append(f"ya29.audio-token-{len(self.server.minted) + 1}")
            return self.answer(200, {"access_token": self.server.minted[-1], "expires_in": 3600})
        auth = self.headers["authorization"]
        self.server.chats.append((self.path, auth, json.loads(raw)))
        if self.server.refuse:
            self.server.refuse -= 1
            return self.answer(401, {"error": {"message": f"invalid credentials: {auth}"}})
        said = self.server.says(auth.removeprefix("Bearer "))
        self.answer(200, {"choices": [{"message": {"role": "assistant", "content": said}}]})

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


async def listen(cfg: llm.LLMConfig) -> judge.AudioVerdict:
    return await judge.judge_audio(STEREO, model=judge.OpenAIAudioModel(cfg), data_class="test_conversation")


def no_secrets(text: str, google: Google) -> None:
    assert "PRIVATE KEY" not in text
    for secret in [*(line for line in PEM.splitlines()[1:-1] if len(line) >= 8), *google.minted]:
        assert secret not in text


async def test_both_clips_go_to_vertex_with_a_token(google):
    verdict = await listen(google.config())
    assert (verdict.status, verdict.model, verdict.verdict_role) == ("scored", f"vertex_ai/{MODEL}", "observational")
    [(path, auth, body)] = google.chats
    assert (path, auth, body["model"]) == ("/openapi/chat/completions", f"Bearer {google.minted[0]}", MODEL)
    parts = body["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["text", "text", "input_audio", "text", "input_audio"]
    assert [parts[1]["text"], parts[3]["text"]] == ["Speaker: agent", "Speaker: caller"]
    assert {parts[i]["input_audio"]["format"] for i in (2, 4)} == {"wav"}


async def test_googles_own_address_needs_https(monkeypatch, google):
    sent = []

    async def token(account):
        return "ya29.google-token"

    async def request(method, url, **kwargs):
        sent.append((url, kwargs))
        return httpx.Response(200, json={"choices": [{"message": {"content": scores("ok")}}]})

    monkeypatch.setattr(vertex_auth, "access_token", token)
    monkeypatch.setattr(netguard, "request", request)
    assert (await listen(llm.LLMConfig("vertex_ai", MODEL, google.key()))).status == "scored"
    [(url, kwargs)] = sent
    assert url == "https://aiplatform.googleapis.com/v1beta1/projects/acme-evals/locations/global/endpoints/openapi/chat/completions"
    assert kwargs["https_unless_private"] is True and kwargs["headers"] == {"Authorization": "Bearer ya29.google-token"}


async def test_a_refused_token_is_replaced_once(google):
    google.refuse = 1
    assert (await listen(google.config())).status == "scored"
    assert [auth for _, auth, _ in google.chats] == [f"Bearer {t}" for t in google.minted] and len(google.minted) == 2


async def test_a_second_refusal_is_no_judgement(google):
    google.refuse = 2
    verdict = await listen(google.config())
    assert verdict.status == "could_not_judge" and "401" in verdict.reason and len(google.chats) == 2
    no_secrets(repr(verdict), google)


@pytest.mark.parametrize("echo", [
    lambda token: f"{token} {PEM}",
    lambda token: f"{token} " + PEM.replace("\n", "\\n"),
    lambda token: f"{token} " + PEM.replace("\n", ""),
])
async def test_a_server_that_repeats_the_key_and_token_is_not_quoted(google, caplog, echo):
    google.says = lambda token: scores(echo(token))
    with caplog.at_level(logging.DEBUG):
        said = await judge.OpenAIAudioModel(google.config()).ask("system", "times", [])
        verdict = await listen(google.config())
    assert verdict.status == "scored"
    no_secrets(said + repr(verdict) + caplog.text, google)


async def test_a_bad_key_is_said_without_quoting_it(google):
    verdict = await listen(llm.LLMConfig("vertex_ai", MODEL, google.key(type="authorized_user")))
    assert verdict.status == "could_not_judge" and "service_account" in verdict.reason and not google.chats
    no_secrets(repr(verdict), google)


def test_the_rubric_asks_about_delivery():
    for asked in ("tone-deaf", "bad news", "empathy", "amounts", "Hinglish", "barge-in"):
        assert asked in judge._SYSTEM


# who listens

TEXT_JUDGE = llm.LLMConfig("openai", "gpt-4.1", "sk-test")


@pytest.fixture()
def vault(monkeypatch):
    """The project's saved credentials, by provider, in place of the database."""
    saved: dict[tuple[int, str], SimpleNamespace] = {}

    @contextmanager
    def scope():
        yield None

    monkeypatch.setattr(voice_runner, "session_scope", scope)
    monkeypatch.setattr(voice_runner.stack, "get_secret", lambda db, project_id, provider: saved.get((project_id, provider)))
    return saved


@pytest.mark.parametrize(("meta", "model"), [
    ({"audio_model": "google/listener", "model": "google/reader"}, "google/listener"),
    ({"model": "google/reader"}, "google/reader"),
    ({}, MODEL),
])
def test_a_project_with_a_vertex_key_is_listened_to_there(vault, meta, model):
    vault[7, "vertex_ai"] = SimpleNamespace(value="key-file", meta=meta)
    assert voice_runner._audio_cfg(7, TEXT_JUDGE) == llm.LLMConfig("vertex_ai", model, "key-file", meta=meta)


@pytest.mark.parametrize("project_id", [None, 8])
def test_without_a_vertex_key_the_judge_listens(vault, project_id):
    vault[7, "vertex_ai"] = SimpleNamespace(value="key-file", meta={})
    assert voice_runner._audio_cfg(project_id, TEXT_JUDGE) is TEXT_JUDGE


def test_a_vertex_judge_is_used_as_it_is(vault):
    vault[7, "vertex_ai"] = SimpleNamespace(value="another-key", meta={"audio_model": "google/other"})
    chosen = llm.LLMConfig("vertex_ai", "google/chosen", "key-file")
    assert voice_runner._audio_cfg(7, chosen) is chosen


def test_a_key_that_cannot_be_read_falls_back_to_the_judge(vault, monkeypatch, caplog):
    def broken(*args):
        raise RuntimeError("cannot decrypt secret-bytes")

    monkeypatch.setattr(voice_runner.stack, "get_secret", broken)
    assert voice_runner._audio_cfg(7, TEXT_JUDGE) is TEXT_JUDGE
    assert "RuntimeError" in caplog.text and "secret-bytes" not in caplog.text


async def test_only_the_listening_moves_to_vertex(vault, monkeypatch):
    vault[7, "vertex_ai"] = SimpleNamespace(value="key-file", meta={})
    heard = []

    async def listened(cfg, wav):
        heard.append(cfg.describe())
        return []

    async def masked(*args):
        pass

    monkeypatch.setattr(voice_runner, "_listened", listened)
    monkeypatch.setattr(voice_runner, "_measured", lambda call, case: [])
    monkeypatch.setattr(voice_runner, "_mask_values", masked)
    call = SimpleNamespace(result=SimpleNamespace(wav=STEREO))
    await voice_runner.checks(TEXT_JUDGE, call, {}, [], project_id=7, talk=None)  # type: ignore[arg-type]
    assert heard == [f"vertex_ai/{MODEL}"] and TEXT_JUDGE.provider == "openai"
