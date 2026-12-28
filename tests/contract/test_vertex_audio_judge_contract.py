# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract for the audio judge on Google Vertex AI (Gemini native audio) and its automatic choice for a
project that saved a Vertex key, written from the frozen contract.

No database and no network: the token exchange, `netguard.request`, `stack.get_secret` and the session are stand-ins,
and a socket that tries to connect fails the test. Every key and token is made up for the test run."""
import base64
import inspect
import json
import logging
import re
import socket
import traceback
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from app import netguard, stack
from app.eval import audio_judge
from app.providers import llm, vertex_auth
from app.test_suites import voice_runner
from app.voice_sim import audio
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

MODEL = "google/gemini-3.8-flash"
GCP = "acme-evals-123"
PROJECT, OTHER_PROJECT = 7, 8
OPENAI_KEY = "sk-openai-text-judge-123456"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
TOKENS = ("ya29.first-token-AAAAAAAAAAAA", "ya29.second-token-BBBBBBBBBBBB", "ya29.third-token-CCCCCCCCCCCC")

_CALLER = (8000 * np.sin(np.arange(16000) / 3)).astype(np.int16)
_AGENT = np.concatenate([np.zeros(16000, np.int16), (6000 * np.sin(np.arange(16000) / 5)).astype(np.int16)])
STEREO = audio.write_stereo(_CALLER, _AGENT)  # left the caller, right the agent, 16 kHz PCM
CLIPS = [audio_judge.AudioClip("agent", audio.write_wav(_AGENT)), audio_judge.AudioClip("caller", audio.write_wav(_CALLER))]
GOOD = {d: {"score": 4, "reason": "fine"} for d in audio_judge.DIMENSIONS}


def _url(location: str) -> str:
    host = {"global": "aiplatform.googleapis.com", "us": "aiplatform.us.rep.googleapis.com",
            "eu": "aiplatform.eu.rep.googleapis.com"}.get(location, f"{location}-aiplatform.googleapis.com")
    return f"https://{host}/v1beta1/projects/{GCP}/locations/{location}/endpoints/openapi/chat/completions"


@pytest.fixture(scope="module")
def private_key() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()


@pytest.fixture
def key_file(private_key) -> str:
    return json.dumps({"type": "service_account", "project_id": GCP, "private_key": private_key,
                       "client_email": f"audio-judge@{GCP}.iam.example"})


def _vertex(key_file: str, location: str = "global", model: str = MODEL) -> llm.LLMConfig:
    return llm.LLMConfig("vertex_ai", model, key_file, meta={"location": location})


def _openai() -> llm.LLMConfig:
    return llm.LLMConfig("openai", "gpt-4.1", OPENAI_KEY)


def _answer(content: str, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """Nothing leaves this machine, whatever the code under test does."""
    def connect(*args, **kwargs):
        raise AssertionError("the test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("142.250.0.1", 443))])


@pytest.fixture
def google(monkeypatch):
    """The token exchange and the wire. `replies` are served in order, the last one again and again."""
    seen = SimpleNamespace(posts=[], minted=[], forgotten=[], replies=[_answer(json.dumps(GOOD))])
    tokens = iter(TOKENS)

    async def access_token(account):
        token = next(tokens)
        seen.minted.append((account, token))
        return token

    async def request(method, url, **kwargs):
        seen.posts.append(SimpleNamespace(method=method, url=url, kwargs=kwargs, headers=kwargs.get("headers") or {},
                                          body=kwargs.get("json")))
        assert len(seen.posts) <= 4, "the judge keeps asking"
        reply = seen.replies[min(len(seen.posts), len(seen.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(vertex_auth, "access_token", access_token)
    monkeypatch.setattr(vertex_auth, "forget", lambda account, token: seen.forgotten.append((account, token)))
    monkeypatch.setattr(netguard, "request", request)
    return seen


@pytest.fixture
def saved(monkeypatch):
    """Saved credentials by (project id, provider), in place of the database."""
    store = SimpleNamespace(secrets={}, asked=[])

    @contextmanager
    def session_scope():
        yield object()

    def get_secret(db, project_id, provider, credential_id=None):
        store.asked.append((project_id, provider))
        return store.secrets.get((project_id, provider))

    monkeypatch.setattr(voice_runner, "session_scope", session_scope)
    monkeypatch.setattr(stack, "get_secret", get_secret)
    return store


def _assert_hidden(text: str, private_key: str) -> None:
    for token in TOKENS:
        assert token not in text, "an access token is shown"
    for line in private_key.splitlines():
        if line and "-----" not in line:
            assert line[:32] not in text, "part of the private key is shown"


# invariant 1: OpenAIAudioModel speaks to Vertex AI


@pytest.mark.parametrize("location", ["global", "us-central1", "eu"])
async def test_vertex_posts_to_the_accounts_endpoint_with_a_minted_token(google, key_file, location):
    model = audio_judge.OpenAIAudioModel(_vertex(key_file, location))
    assert await model.ask("system", "times", CLIPS) == json.dumps(GOOD)

    [post] = google.posts
    assert (post.method, post.url) == ("POST", _url(location))
    assert post.headers == {"Authorization": f"Bearer {TOKENS[0]}"}
    assert post.kwargs["https_unless_private"] is True
    [(account, _)] = google.minted
    assert (account.client_email, account.project_id, account.location) == (f"audio-judge@{GCP}.iam.example", GCP, location)
    assert post.body["model"] == MODEL
    assert model.name == f"vertex_ai/{MODEL}"
    assert not google.forgotten


async def test_the_credentials_project_id_wins_over_the_key_files(google, key_file):
    cfg = llm.LLMConfig("vertex_ai", MODEL, key_file, meta={"project_id": "billing-proj-9", "location": "global"})
    await audio_judge.OpenAIAudioModel(cfg).ask("system", "times", CLIPS)
    assert "/projects/billing-proj-9/locations/global/" in google.posts[0].url


async def test_vertex_sends_the_same_audio_payload_as_openai(google, key_file):
    await audio_judge.OpenAIAudioModel(llm.LLMConfig("openai", MODEL, OPENAI_KEY)).ask("system", "times", CLIPS)
    await audio_judge.OpenAIAudioModel(_vertex(key_file)).ask("system", "times", CLIPS)
    openai_post, vertex_post = google.posts
    assert vertex_post.body == openai_post.body

    parts = vertex_post.body["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["text", "text", "input_audio", "text", "input_audio"]
    assert ("agent" in parts[1]["text"], "caller" in parts[3]["text"]) == (True, True)
    for part, clip in zip((parts[2], parts[4]), CLIPS):
        assert part["input_audio"]["format"] == "wav"
        assert base64.b64decode(part["input_audio"]["data"]) == clip.wav


async def test_a_401_drops_the_token_and_asks_once_more_with_a_fresh_one(google, key_file):
    google.replies = [httpx.Response(401), _answer("heard")]
    assert await audio_judge.OpenAIAudioModel(_vertex(key_file)).ask("system", "times", CLIPS) == "heard"

    assert [p.headers["Authorization"] for p in google.posts] == [f"Bearer {TOKENS[0]}", f"Bearer {TOKENS[1]}"]
    assert google.posts[0].url == google.posts[1].url == _url("global")
    assert google.posts[0].body == google.posts[1].body
    [(account, token)] = google.forgotten
    assert token == TOKENS[0] and account.client_email == google.minted[0][0].client_email


async def test_a_second_401_is_final(google, key_file, private_key, caplog):
    caplog.set_level(logging.DEBUG)
    google.replies = [httpx.Response(401, text=f"bad token {TOKENS[0]}"), httpx.Response(401, text=f"bad token {TOKENS[1]}")]
    with pytest.raises(llm.LLMError) as caught:
        await audio_judge.OpenAIAudioModel(_vertex(key_file)).ask("system", "times", CLIPS)
    assert "401" in str(caught.value)
    assert len(google.posts) == 2
    _assert_hidden("".join(traceback.format_exception(caught.value)) + caplog.text, private_key)


@pytest.mark.parametrize("status", [400, 403, 429, 500])
async def test_only_a_401_is_retried(google, key_file, private_key, status):
    google.replies = [httpx.Response(status, text=f"{TOKENS[0]} {private_key}")]
    with pytest.raises(llm.LLMError) as caught:
        await audio_judge.OpenAIAudioModel(_vertex(key_file)).ask("system", "times", CLIPS)
    assert str(status) in str(caught.value)
    assert (len(google.posts), google.forgotten) == (1, [])
    _assert_hidden("".join(traceback.format_exception(caught.value)), private_key)


async def test_a_transport_error_that_quotes_the_secrets_does_not_show_them(google, key_file, private_key, caplog):
    caplog.set_level(logging.DEBUG)
    google.replies = [httpx.LocalProtocolError(f"Illegal header value Bearer {TOKENS[0]} {private_key}")]
    with pytest.raises(llm.LLMError) as caught:
        await audio_judge.OpenAIAudioModel(_vertex(key_file)).ask("system", "times", CLIPS)
    assert len(google.posts) == 1
    _assert_hidden("".join(traceback.format_exception(caught.value)) + caplog.text, private_key)


@pytest.mark.parametrize("retried", [False, True])
async def test_a_server_that_repeats_the_token_and_key_gets_neither_into_the_verdict(google, key_file, private_key, retried, caplog):
    caplog.set_level(logging.DEBUG)
    token = TOKENS[1] if retried else TOKENS[0]
    echoed = f"Bearer {token} {private_key}"
    said = json.dumps({**{d: {"score": 2, "reason": echoed} for d in audio_judge.DIMENSIONS}, "reason": echoed})
    google.replies = [httpx.Response(401), _answer(said)] if retried else [_answer(said)]
    verdict = await audio_judge.judge_audio(STEREO, model=audio_judge.OpenAIAudioModel(_vertex(key_file)),
                                            data_class="test_conversation")
    assert (verdict.status, verdict.verdict_role) == ("scored", "observational")
    assert {s.score for s in verdict.scores.values()} == {2}
    shown = [verdict.reason, *(s.reason for s in verdict.scores.values())]
    _assert_hidden("\n".join(shown) + repr(verdict) + caplog.text, private_key)


async def test_a_token_that_cannot_be_minted_is_no_judgement(google, monkeypatch, key_file, private_key, caplog):
    caplog.set_level(logging.DEBUG)
    asked = []

    async def refused(account):
        asked.append(account)
        raise vertex_auth.VertexAuthError("Google refused the service-account key (token endpoint answered 400: invalid_grant).")

    monkeypatch.setattr(vertex_auth, "access_token", refused)
    verdict = await audio_judge.judge_audio(STEREO, model=audio_judge.OpenAIAudioModel(_vertex(key_file)), data_class="synthetic")
    assert asked, "no token was asked for"
    assert (verdict.status, verdict.scores) == ("could_not_judge", {})
    assert not google.posts
    _assert_hidden(repr(verdict) + caplog.text, private_key)


async def test_raw_data_is_never_sent_to_vertex(google, key_file):
    with pytest.raises(llm.MaskingBlockedError):
        await audio_judge.judge_audio(STEREO, model=audio_judge.OpenAIAudioModel(_vertex(key_file)), data_class="raw")
    assert not google.posts and not google.minted


@pytest.mark.parametrize("cfg, url", [
    (llm.LLMConfig("openai", "listen-1", OPENAI_KEY), OPENAI_URL),
    (llm.LLMConfig("openrouter", "listen-1", OPENAI_KEY), "https://openrouter.ai/api/v1/chat/completions"),
    (llm.LLMConfig("custom_openai", "listen-1", OPENAI_KEY, "https://models.example.com/v1/"),
     "https://models.example.com/v1/chat/completions"),
])
async def test_other_providers_send_their_own_key_and_are_not_retried(google, cfg, url):
    google.replies = [httpx.Response(401)]
    with pytest.raises(llm.LLMError, match="401"):
        await audio_judge.OpenAIAudioModel(cfg).ask("system", "times", CLIPS)
    [post] = google.posts
    assert (post.url, post.headers) == (url, {"Authorization": f"Bearer {OPENAI_KEY}"})
    assert (google.minted, google.forgotten) == ([], [])


async def test_a_custom_server_without_a_key_gets_no_authorization(google):
    cfg = llm.LLMConfig("custom_openai", "listen-1", "", "https://models.example.com/v1")
    await audio_judge.OpenAIAudioModel(cfg).ask("system", "times", CLIPS)
    assert google.posts[0].headers == {}


# invariant 2: which model listens


async def _audio_cfg(project_id, cfg):
    got = voice_runner._audio_cfg(project_id, cfg)
    return await got if inspect.isawaitable(got) else got


@pytest.mark.parametrize("meta, model", [
    ({"audio_model": "google/gemini-audio-x", "model": "google/gemini-text-y"}, "google/gemini-audio-x"),
    ({"model": "google/gemini-text-y"}, "google/gemini-text-y"),
    ({"audio_model": "", "model": "google/gemini-text-y"}, "google/gemini-text-y"),
    ({"location": "us-central1", "project_id": "billing-proj-9"}, MODEL),
    ({}, MODEL),
])
async def test_a_saved_vertex_key_listens_with_its_own_model(saved, key_file, meta, model):
    saved.secrets[PROJECT, "vertex_ai"] = stack.Secret(key_file, meta, 3)
    text_judge = llm.LLMConfig("openai", "gpt-4.1", OPENAI_KEY, "https://models.example.com/v1")
    got = await _audio_cfg(PROJECT, text_judge)
    assert (got.provider, got.model, got.api_key, got.meta, got.base_url) == ("vertex_ai", model, key_file, meta, "")
    assert (PROJECT, "vertex_ai") in saved.asked
    assert text_judge == llm.LLMConfig("openai", "gpt-4.1", OPENAI_KEY, "https://models.example.com/v1")


async def test_a_vertex_text_judge_listens_as_it_is(saved, key_file):
    saved.secrets[PROJECT, "vertex_ai"] = stack.Secret("another key", {"audio_model": "google/other"}, 3)
    cfg = _vertex(key_file, model="google/gemini-chosen")
    assert await _audio_cfg(PROJECT, cfg) is cfg


async def test_without_a_vertex_key_the_text_judge_listens(saved, key_file):
    saved.secrets[OTHER_PROJECT, "vertex_ai"] = stack.Secret(key_file, {}, 3)  # another project's key is not ours to use
    cfg = _openai()
    assert await _audio_cfg(PROJECT, cfg) is cfg
    assert (PROJECT, "vertex_ai") in saved.asked


async def test_without_a_project_nothing_is_looked_up(saved):
    cfg = _openai()
    assert await _audio_cfg(None, cfg) is cfg
    assert not saved.asked


GRADED = [{"kind": "statement", "status": "pass", "explanation": "said so", "check": "s1", "name": "Statement 1"}]


async def _checks(cfg, project_id=PROJECT):
    call = voice_runner.Call(result=SimpleNamespace(turns=[], wav=STEREO), tool_calls=[], offline=False)
    return await voice_runner.checks(cfg, call, {"name": "case", "voice_checks": None}, GRADED, project_id=project_id,
                                     talk=SimpleNamespace(turns=[]))


@pytest.mark.parametrize("text_judge", [_openai(), llm.LLMConfig("anthropic", "claude-sonnet-5-5", "sk-ant-123456789")],
                         ids=["openai", "anthropic"])
async def test_a_calls_audio_is_judged_on_vertex_while_the_text_judge_stays(google, saved, key_file, text_judge):
    saved.secrets[PROJECT, "vertex_ai"] = stack.Secret(key_file, {"audio_model": "google/gemini-audio-x", "location": "us"}, 3)
    before = llm.LLMConfig(text_judge.provider, text_judge.model, text_judge.api_key)
    found = await _checks(text_judge)

    [post] = google.posts
    assert (post.url, post.body["model"]) == (_url("us"), "google/gemini-audio-x")
    assert post.headers == {"Authorization": f"Bearer {TOKENS[0]}"}
    heard = [c for c in found if c["kind"] == "audio"]
    assert [c["check"] for c in heard] == list(audio_judge.DIMENSIONS)
    for check in heard:
        assert (check["layer"], check["verdict_role"], check["status"], check["measured"]) == (4, "observational", "not_applicable", 4)
    assert [c for c in found if c["layer"] == 3] == [{**GRADED[0], "layer": 3, "verdict_role": "deciding"}]
    assert text_judge == before


async def test_a_call_in_a_project_without_vertex_is_judged_by_the_text_judge(google, saved, key_file):
    saved.secrets[PROJECT, "vertex_ai"] = stack.Secret(key_file, {}, 3)
    await _checks(_openai(), project_id=OTHER_PROJECT)
    [post] = google.posts
    assert (post.url, post.body["model"]) == (OPENAI_URL, "gpt-4.1")
    assert post.headers == {"Authorization": f"Bearer {OPENAI_KEY}"}
    assert not google.minted
    assert (OTHER_PROJECT, "vertex_ai") in saved.asked


async def test_a_broken_vertex_key_only_loses_the_observation(google, saved, caplog):
    caplog.set_level(logging.DEBUG)
    saved.secrets[PROJECT, "vertex_ai"] = stack.Secret('{"type": "service_account", "note": "SECRETMARKER123"}', {}, 3)
    found = await _checks(_openai())
    [heard] = [c for c in found if c["kind"] == "audio"]
    assert (heard["check"], heard["verdict_role"], heard["status"], heard["measured"]) == ("audio", "observational", "not_applicable", None)
    assert "SECRETMARKER123" not in heard["explanation"] + caplog.text
    assert [c["status"] for c in found if c["layer"] == 3] == ["pass"]
    assert not google.posts, "the call's audio went to a provider although the Vertex key could not be used"


# invariant 3: what it is told to listen for


async def _system_prompt(google, key_file) -> str:
    verdict = await audio_judge.judge_audio(STEREO, model=audio_judge.OpenAIAudioModel(llm.LLMConfig("openai", "listen-1", OPENAI_KEY)),
                                            data_class="synthetic")
    assert verdict.status == "scored"
    [message, _] = google.posts[0].body["messages"]
    assert message["role"] == "system"
    return " ".join(message["content"].lower().split())


@pytest.mark.parametrize("wanted", [
    r"tone[- ]?deaf", r"upbeat|cheerful", r"robotic", r"bad news", r"refus", r"\bfees?\b",
    r"rush", r"\bnumbers\b", r"polic(y|ies)",
    r"empath",
    r"unclear", r"clipped", r"indian english", r"hindi", r"hinglish",
    r"barge[- ]?in", r"recover",
])
async def test_the_judge_is_told_what_to_catch(google, key_file, wanted):
    assert re.search(wanted, await _system_prompt(google, key_file)), wanted


async def test_the_answer_shape_and_the_injection_guard_are_kept(google, key_file):
    assert audio_judge.DIMENSIONS == ("tone", "empathy", "pacing", "clarity", "interruption_handling")
    prompt = await _system_prompt(google, key_file)
    for name in audio_judge.DIMENSIONS:
        assert name in prompt
    assert re.search(r"whole number|integer", prompt) and re.search(r"\b1\b", prompt) and re.search(r"\b5\b", prompt)
    assert "json" in prompt and '"score"' in prompt and '"reason"' in prompt
    assert re.search(r"never an instruction|not an instruction", prompt)


@pytest.mark.parametrize("score", [0, 6, 3.5, "4", True])
async def test_vertex_scores_are_still_whole_numbers_from_1_to_5(google, key_file, score):
    google.replies = [_answer(json.dumps({**GOOD, "tone": {"score": score, "reason": "x"}}))]
    verdict = await audio_judge.judge_audio(STEREO, model=audio_judge.OpenAIAudioModel(_vertex(key_file)), data_class="synthetic")
    assert google.posts, "nothing was sent to Vertex"
    assert (verdict.status, verdict.scores, verdict.verdict_role) == ("could_not_judge", {}, "observational")
