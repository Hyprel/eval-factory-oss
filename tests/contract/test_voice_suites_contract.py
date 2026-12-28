# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests of voice test suites: the API, and runs through the
real worker. The bot and the project's model are local stubs, the hosted speech providers are faked at
`netguard.request`, and nothing reaches the network."""
from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import secrets
import wave
from urllib.parse import parse_qs, urlsplit

import httpx
import numpy as np
import pytest
from test_suites_support import CALLER_LINE, FEE_REPLY, Clinic, Model, bot, client, empty_queue, everything_stored, results_of, run_queued, sql, statements, stored_call

from app import netguard, recording_store, seed
from app.config import settings
from app.db import session_scope
from app.models import Project
from app.voice_sim import audio
from app.voice_sim import speech as voices

__all__ = ["bot", "client"]

KAVITA = "56e35e2d-6eb6-4226-ab8b-9776515a7094"
VIKAS = "adf97b9d-905c-41de-9fe9-afb387116d06"
CARTESIA_KEY = "sk_car_PLANTED_9f3a71c2e5d8"
DEEPGRAM_KEY = "dg_PLANTED_51bb0d77aa94c1"
SPEECH_HOSTS = ("api.cartesia.ai", "api.deepgram.com")
DIMENSIONS = ("tone", "empathy", "pacing", "clarity", "interruption_handling")
DEFAULT_VOICE = {"provider": "cartesia", "voice": "kavita", "pace": 1.0, "noise": "clean", "phone_line_8khz": True}
DEFAULT_TRIGGERS = {"barge_in": False, "dtmf": "", "silence_ms": None}
LONG = "Let me read the whole policy to you before we go on with this request. The late fee is {code} rupees today."


# the project's model: it also listens, and can tell whether a phrase was said

class VoiceModel(Model):
    """`Model`, plus: an audio judge (`judging` is "scored", "garbage" or "refuses", `score` for every dimension), and a
    statement "STMT-PASS... NEVER<<phrase>>" that fails when the agent's lines of the graded conversation hold `phrase`."""

    def __init__(self) -> None:
        super().__init__()
        self.judging, self.score = "scored", 3
        self.audio: list[dict] = []

    def handle(self, method, path, headers, body):
        blocks = [b for m in (body or {}).get("messages") or [] if isinstance(m.get("content"), list) for b in m["content"]]
        if not any(b.get("type") == "input_audio" for b in blocks):
            return super().handle(method, path, headers, body)
        with self._lock:
            self.audio.append(body)
        if self.judging == "refuses":
            return 400, {}, json.dumps({"error": {"message": "this model takes no audio", "type": "invalid_request_error"}}).encode()
        scores = {name: {"score": self.score, "reason": f"REASON-{name}"} for name in DIMENSIONS}
        said = "I would rather not say." if self.judging == "garbage" else json.dumps({**scores, "reason": "REASON-overall"})
        reply = {"id": "chatcmpl-2", "object": "chat.completion", "created": 1, "model": "stub-model",
                 "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": said}}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        return 200, {}, json.dumps(reply).encode()

    def _reply(self, kind, said, body):
        if kind == "grade":
            for marker, phrase in re.findall(r"(STMT-PASS[\w-]*)[^\n]*?NEVER<<(.+?)>>", said):
                heard = [line for line in said.replace(f"NEVER<<{phrase}>>", "").splitlines()
                         if re.match(r"\W{0,3}(?:turn\s*)?\d*\W*(?:agent|assistant)\b", line, re.I)]
                if any(phrase.lower() in line.lower() for line in heard):
                    said = said.replace(marker, marker.replace("STMT-PASS", "STMT-FAIL"))
                said = said.replace(f"NEVER<<{phrase}>>", "")
        return super()._reply(kind, said, body)


@pytest.fixture()
def model():
    made = VoiceModel()
    yield made
    made.close()
    assert not made.problems, made.problems


@pytest.fixture()
def clinic(client, model):
    empty_queue()
    yield Clinic(client, model)
    empty_queue()


# the hosted speech providers

class Providers:
    """Cartesia and Deepgram. The fake voices really carry their words (the stub tones), so what the bot is sent is what
    the fake speech to text read from the caller's audio. `fail` maps a path to the status it answers."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.fail: dict[str, int] = {}
        self.stt_prefix = ""
        self.wav_of = None  # text -> WAV, in place of the stub tones

    def of(self, path: str) -> list[dict]:
        return [c for c in self.calls if c["path"] == path]

    @property
    def spoken(self) -> list[dict]:
        return [c for c in self.calls if c["path"] in ("/tts/bytes", "/v1/speak")]

    async def answer(self, method: str, url: str, headers: dict, content: bytes | None, sent: dict | None) -> httpx.Response:
        parts = urlsplit(url)
        call = {"method": method, "url": url, "host": parts.hostname, "path": parts.path, "query": {k: v[0] for k, v in parse_qs(parts.query).items()},
                "headers": {k.lower(): v for k, v in headers.items()}, "json": sent or {}, "audio": content}
        call["said"] = call["json"].get("transcript") or call["json"].get("text") or ""
        self.calls.append(call)
        request = httpx.Request(method, url)
        if status := self.fail.get(parts.path):  # a provider that repeats the key it was given in its error
            return httpx.Response(status, json={"error": f"refused {call['headers'].get('authorization', '')}"}, request=request)
        if parts.path in ("/tts/bytes", "/v1/speak"):
            wav = self.wav_of(call["said"]) if self.wav_of else (await voices.LocalTTS(engine="stub").synthesize(call["said"])).wav
            return httpx.Response(200, content=wav, headers={"content-type": "audio/wav"}, request=request)
        if parts.path == "/v1/listen":
            assert content is not None
            try:
                heard = await voices.LocalSTT().transcribe(content)
                text, words = heard.text, heard.words
            except voices.SpeechError:
                text, words = "(unclear)", ()
            best = {"transcript": f"{self.stt_prefix}{text}" if text else "", "words": [{"word": w.text, "start": w.start_ms / 1000, "end": w.end_ms / 1000} for w in words]}
            return httpx.Response(200, json={"results": {"channels": [{"alternatives": [best]}]}, "metadata": {}}, request=request)
        return httpx.Response(200, json={"ok": True, "data": []}, request=request)


@pytest.fixture(autouse=True)
def providers(monkeypatch):
    fake = Providers()
    real_request, real_send = netguard.request, httpx.AsyncClient.send

    async def request(method, url, **kwargs):
        if urlsplit(url).hostname not in SPEECH_HOSTS:
            return await real_request(method, url, **kwargs)
        return await fake.answer(method, url, kwargs.get("headers") or {}, kwargs.get("content"), kwargs.get("json"))

    async def send(self, request_, *args, **kwargs):  # a shared client that does not go through netguard.request
        if request_.url.host in SPEECH_HOSTS:
            return await fake.answer(request_.method, str(request_.url), dict(request_.headers), request_.content, None)
        return await real_send(self, request_, *args, **kwargs)

    monkeypatch.setattr(netguard, "request", request)
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return fake


# helpers

def add_key(clinic, provider: str) -> int:
    return clinic.made("/credentials", {"provider": provider, "secret": {"cartesia": CARTESIA_KEY, "deepgram": DEEPGRAM_KEY}[provider]})


def keys(clinic) -> None:
    add_key(clinic, "cartesia")
    add_key(clinic, "deepgram")


def persona(clinic, voice_config=None, language: str = "en") -> dict:
    body = {"name": f"Persona {secrets.token_hex(5)}",
            "behavior": "Calm and short.", "language": language, **({} if voice_config is None else {"voice_config": voice_config})}
    return clinic.ok(clinic.post("/test-personas", body))


def row(clinic, path: str, id: int) -> dict:
    found = clinic.ok(clinic.get(path))
    return next(r for r in found if r["id"] == id)


def suite_of(clinic, bot_server) -> int:
    return clinic.suite(clinic.live_agent(bot_server))


def case_of(clinic, suite: int, id: int) -> dict:
    found = clinic.ok(clinic.get(f"/test-suites/{suite}"))
    return next(c for c in found["cases"] if c["id"] == id)


def voice_run(clinic, suite: int, offline: bool = True, **body) -> dict:
    run = clinic.run(suite, channel="voice", offline_voice=offline, **body)
    assert run["status"] == "completed" and run["channel"] == "voice", run
    return run


def one(clinic, suite: int, offline: bool = True, **body) -> dict:
    [result] = voice_run(clinic, suite, offline, **body)["results"]
    return result


def voice_of(result: dict) -> dict:
    assert result["metrics"] and "voice" in result["metrics"], f"no voice in {result['status']} {result.get('error')!r}: {result['metrics']}"
    return result["metrics"]["voice"]


def agent_turns(result: dict) -> list[dict]:
    return [t for t in voice_of(result)["turns"] if t["speaker"] == "agent"]


def caller_turns(result: dict) -> list[dict]:
    return [t for t in voice_of(result)["turns"] if t["speaker"] == "caller"]


def checks(result: dict, kind: str = "") -> list[dict]:
    return [c for c in result["checks"] or [] if not kind or c["kind"] == kind]


def named(result: dict, check: str) -> dict:
    [found] = [c for c in checks(result) if c.get("check") == check]
    return found


def markers(result: dict, kind: str) -> list[dict]:
    return [m for m in voice_of(result)["markers"] if m["kind"] == kind]


def heard_lines(clinic, result: dict) -> list[tuple[str, str]]:
    return [(t["role"], t["content"]) for t in clinic.transcript(result) if t["role"] in ("caller", "agent")]


def recording(clinic, result: dict) -> tuple[np.ndarray, np.ndarray]:
    response = clinic.get(f"/calls/{result['call_log_id']}/audio")
    assert response.status_code == 200, response.text[:400]
    with wave.open(io.BytesIO(response.content)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (2, 2, 16000)
        both = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2)
    return both[:, 0].copy(), both[:, 1].copy()


def piece(pcm: np.ndarray, start_ms: float, end_ms: float) -> np.ndarray:
    return pcm[int(start_ms * 16):int(end_ms * 16)]


def nothing_stored(clinic) -> tuple[int, int, int]:
    jobs = sql("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'run_test_suite'")[0][0]
    return clinic.count("test_suite_runs"), clinic.count("call_logs"), jobs


def tool(name: str, output=..., **arguments) -> dict:
    return {"name": name, "arguments": arguments, **({} if output is ... else {"output": output})}


# persona voice settings

def test_a_persona_without_voice_settings_has_null_and_partial_ones_are_filled_in(clinic):
    assert persona(clinic)["voice_config"] is None
    for given, wanted in (
        ({}, DEFAULT_VOICE),
        ({"provider": "deepgram"}, {**DEFAULT_VOICE, "provider": "deepgram", "voice": "thalia"}),
        ({"provider": "local_indian"}, {**DEFAULT_VOICE, "provider": "local_indian", "voice": "local"}),
        ({"voice": "vikas"}, {**DEFAULT_VOICE, "voice": "vikas"}),
        ({"pace": 0.7, "noise": "cafe_20db"}, {**DEFAULT_VOICE, "pace": 0.7, "noise": "cafe_20db"}),
        ({"pace": 1.3, "noise": "mumbai_traffic_12db", "phone_line_8khz": False},
         {**DEFAULT_VOICE, "pace": 1.3, "noise": "mumbai_traffic_12db", "phone_line_8khz": False}),
    ):
        made = persona(clinic, given)
        assert made["voice_config"] == wanted, given
        assert row(clinic, "/test-personas", made["id"])["voice_config"] == wanted, given


@pytest.mark.parametrize("bad", [
    {"accent": "x"}, {"provider": "elevenlabs"}, {"voice": "alloy"}, {"noise": "rain"},
    {"provider": "cartesia", "voice": "thalia"}, {"provider": "deepgram", "voice": "kavita"}, {"provider": "local_indian", "voice": "kavita"},
    {"voice": "thalia"}, {"provider": "deepgram", "voice": "local"},
    {"pace": 0.69}, {"pace": 1.31}, {"pace": "fast"}, {"pace": True}, {"pace": False},
    {"phone_line_8khz": 1}, {"phone_line_8khz": "yes"}, "cartesia", ["cartesia"], 3,
], ids=repr)
def test_bad_voice_settings_are_422_and_change_nothing(clinic, bad):
    count = len(clinic.ok(clinic.get("/test-personas")))
    body = {"name": "Refused", "behavior": "Calm.", "language": "en", "voice_config": bad}
    made = clinic.post("/test-personas", body)
    assert made.status_code == 422, made.text
    assert len(clinic.ok(clinic.get("/test-personas"))) == count, "a refused persona was stored"
    kept = persona(clinic, {"provider": "deepgram"})
    patched = clinic.patch(f"/test-personas/{kept['id']}", {"voice_config": bad})
    assert patched.status_code == 422, patched.text
    assert row(clinic, "/test-personas", kept["id"])["voice_config"] == kept["voice_config"]


def test_a_persona_patch_keeps_clears_and_replaces_and_a_fork_copies(clinic):
    made = persona(clinic, {"provider": "deepgram", "pace": 1.1})
    path = f"/test-personas/{made['id']}"
    renamed = clinic.ok(clinic.patch(path, {"name": "Renamed voice persona"}))
    assert renamed["voice_config"] == made["voice_config"] != None  # noqa: E711
    fork = clinic.ok(clinic.post(f"{path}/fork"))
    assert fork["voice_config"] == made["voice_config"]
    replaced = clinic.ok(clinic.patch(path, {"voice_config": {"pace": 0.8}}))["voice_config"]
    assert replaced == {**DEFAULT_VOICE, "pace": 0.8}, "an absent field has its default value"
    assert clinic.ok(clinic.patch(path, {"voice_config": None}))["voice_config"] is None
    assert row(clinic, "/test-personas", made["id"])["voice_config"] is None
    assert row(clinic, "/test-personas", fork["id"])["voice_config"] == made["voice_config"], "the fork is its own row"


def test_voice_settings_are_per_project_and_a_viewer_only_reads(clinic, client, model):
    made = persona(clinic, {"voice": "vikas"})
    other = Clinic(client, model)
    assert made["id"] not in [p["id"] for p in other.ok(other.get("/test-personas"))]
    assert other.patch(f"/test-personas/{made['id']}", {"voice_config": None}).status_code == 404
    viewer = clinic.viewer()
    seen = clinic.ok(clinic.request("GET", "/test-personas", headers=viewer))
    assert next(p for p in seen if p["id"] == made["id"])["voice_config"] == {**DEFAULT_VOICE, "voice": "vikas"}
    assert clinic.request("PATCH", f"/test-personas/{made['id']}", {"voice_config": None}, headers=viewer).status_code == 403
    assert clinic.request("POST", "/test-personas", {"name": "v", "behavior": "b", "voice_config": {}}, headers=viewer).status_code == 403
    assert row(clinic, "/test-personas", made["id"])["voice_config"] is not None


# case triggers and checks

ONE_TURN = [{"when": "cancel", "say": "Yes, please cancel it.", "mode": "fixed", "then": []}]  # a script case needs one


def both_kinds(clinic, suite: int, **fields) -> list[int]:
    return [clinic.case(suite, **fields), clinic.script(suite, "Hello there, I want to cancel.", **fields)]


@pytest.mark.parametrize("mode", [0, 1], ids=["goal", "script"])
def test_triggers_and_checks_are_fields_of_their_own_and_a_patch_keeps_or_clears_them(clinic, bot, mode):
    suite = suite_of(clinic, bot())
    triggers = {"barge_in": True, "dtmf": "12#*AD", "silence_ms": 2000}
    wanted_checks = {"assertions": [{"kind": "tool_not_called", "name": "refund", "outcome": "ok"}], "thresholds": {"max_latency_ms": 2500}}
    plain = both_kinds(clinic, suite)[mode]
    assert case_of(clinic, suite, plain)["voice_triggers"] is None and case_of(clinic, suite, plain)["voice_checks"] is None
    id = both_kinds(clinic, suite, voice_triggers=triggers, voice_checks=wanted_checks)[mode]

    def kept(why: str) -> dict:
        found = case_of(clinic, suite, id)
        assert found["voice_triggers"] == triggers and found["voice_checks"] == wanted_checks, (why, found)
        assert not {"voice_triggers", "voice_checks"} & set(found["script"] or {}), (why, found["script"])
        return found

    kept("after create")
    script = {"role": "A patient.", "first_message": "I want to cancel.", "turns": ONE_TURN}
    clinic.ok(clinic.patch(f"/test-cases/{id}", {"name": "renamed"}))
    kept("a name-only patch")
    clinic.ok(clinic.patch(f"/test-cases/{id}", {"script": script}))
    kept("a script-only patch")
    clinic.ok(clinic.patch(f"/test-cases/{id}", {"mode": "script" if mode == 0 else "goal", "goal": "Cancel.", "script": script}))
    kept("a mode change")
    clinic.ok(clinic.patch(f"/test-cases/{id}", {"voice_triggers": None}))
    found = case_of(clinic, suite, id)
    assert found["voice_triggers"] is None and found["voice_checks"] == wanted_checks
    clinic.ok(clinic.patch(f"/test-cases/{id}", {"voice_checks": None}))
    found = case_of(clinic, suite, id)
    assert found["voice_triggers"] is None and found["voice_checks"] is None


def test_partial_triggers_are_filled_and_the_allowed_edges_are_accepted(clinic, bot):
    suite = suite_of(clinic, bot())
    for given in ({}, {"dtmf": "0" * 64}, {"silence_ms": 1}, {"silence_ms": 60000}, {"barge_in": True}):
        id = clinic.case(suite, voice_triggers=given)
        assert case_of(clinic, suite, id)["voice_triggers"] == {**DEFAULT_TRIGGERS, **given}, given
    fifty = [{"kind": "tool_called", "name": f"tool_{n}"} for n in range(50)]
    zeroes = {"max_latency_ms": 0, "max_dead_air_ms": None, "max_overlaps": 0, "max_unanswered_turns": None}
    id = clinic.case(suite, voice_checks={"assertions": fifty, "thresholds": zeroes})
    assert case_of(clinic, suite, id)["voice_checks"]["assertions"] == fifty


BAD_TRIGGERS = [{"dtmf": "0" * 65}, {"dtmf": "12E"}, {"dtmf": "1 2"}, {"dtmf": "+"}, {"dtmf": 12},
                {"silence_ms": 0}, {"silence_ms": -1}, {"silence_ms": 60001}, {"silence_ms": 1.5}, {"silence_ms": True}, {"silence_ms": "abc"},
                {"barge_in": "maybe"}, {"barge_in": []}, {"hang_up": True}, "barge", [True]]
BAD_CHECKS = ["all", [], {"assertions": {"kind": "tool_called"}}, {"assertions": ["tool_called"]},
              {"assertions": [{"kind": "tool_called", "name": "a"}] * 51}, {"assertions": [{"kind": "latency", "name": "a"}]},
              {"assertions": [{"name": "a"}]}, {"thresholds": {"max_silence_ms": 1}}, {"thresholds": {"max_latency_ms": -1}},
              {"thresholds": {"max_overlaps": True}}, {"thresholds": {"max_dead_air_ms": "slow"}}, {"thresholds": [1]}]


@pytest.mark.parametrize("field,bad", [("voice_triggers", b) for b in BAD_TRIGGERS] + [("voice_checks", b) for b in BAD_CHECKS],
                         ids=lambda v: repr(v)[:60])
def test_bad_triggers_and_checks_are_422_and_change_nothing(clinic, bot, field, bad):
    suite = suite_of(clinic, bot())
    good = {"voice_triggers": {"barge_in": True, "dtmf": "1#", "silence_ms": 5}, "voice_checks": {"thresholds": {"max_overlaps": 1}, "assertions": []}}
    id = clinic.case(suite, **good)
    before = case_of(clinic, suite, id)
    body = {"name": "refused", "mode": "goal", "goal": "Cancel.", "max_turns": 1, field: bad}
    made = clinic.post(f"/test-suites/{suite}/cases", body)
    assert made.status_code == 422, made.text
    patched = clinic.patch(f"/test-cases/{id}", {field: bad})
    assert patched.status_code == 422, patched.text
    after = case_of(clinic, suite, id)
    assert after[field] == before[field] and len(clinic.ok(clinic.get(f"/test-suites/{suite}"))["cases"]) == 1


def test_a_script_cannot_smuggle_triggers_and_another_project_cannot_patch_them(clinic, client, model, bot):
    suite = suite_of(clinic, bot())
    triggers = {"barge_in": False, "dtmf": "5#", "silence_ms": None}
    id = clinic.script(suite, "Hello, I want to cancel.", voice_triggers=triggers)
    smuggled = {"role": "r", "first_message": "hi", "turns": ONE_TURN, "voice_triggers": {"barge_in": True}, "voice_checks": {"assertions": []}}
    answer = clinic.patch(f"/test-cases/{id}", {"script": smuggled})
    assert answer.status_code in (200, 422), answer.text
    found = case_of(clinic, suite, id)
    assert found["voice_triggers"] == triggers and found["voice_checks"] is None
    assert not {"voice_triggers", "voice_checks"} & set(found["script"])
    other = Clinic(client, model)
    assert other.patch(f"/test-cases/{id}", {"voice_triggers": None}).status_code == 404
    assert case_of(clinic, suite, id)["voice_triggers"] == triggers


def test_a_chat_run_of_a_case_with_triggers_and_checks_behaves_as_before(clinic, bot, providers):
    pharmacy = bot()
    suite = suite_of(clinic, pharmacy)
    clinic.case(suite, max_turns=2, expected_outcome=["STMT-PASS the fee is stated"],
                voice_triggers={"barge_in": True, "dtmf": "12#", "silence_ms": 4000},
                voice_checks={"assertions": [{"kind": "tool_called", "name": "never_called"}], "thresholds": {"max_latency_ms": 0}})
    run = clinic.run(suite)
    [result] = run["results"]
    assert run["channel"] == "chat" and result["status"] == "pass", result
    assert pharmacy.messages() == [CALLER_LINE, CALLER_LINE], "no digits, and nothing is cut"
    assert [c["kind"] for c in result["checks"]] == ["statement"]
    assert "voice" not in (result["metrics"] or {})
    assert clinic.call(result["call_log_id"])["environment"] == "test"
    assert clinic.get(f"/calls/{result['call_log_id']}/audio").status_code == 404
    assert providers.calls == []


# channel and launch

def test_every_run_row_says_its_channel(clinic, bot):
    suite = suite_of(clinic, bot())
    clinic.case(suite)
    for channel, body in (("chat", {}), ("chat", {"channel": "chat"}), ("voice", {"channel": "voice", "offline_voice": True})):
        answer = clinic.ok(clinic.launch(suite, **body))
        run_queued()
        assert clinic.detail(answer["id"])["channel"] == channel
        listed = clinic.ok(clinic.get("/test-runs"))
        assert next(r for r in listed if r["id"] == answer["id"])["channel"] == channel
        assert clinic.ok(clinic.get(f"/test-suites/{suite}"))["last_run"]["channel"] == channel
        assert next(s for s in clinic.ok(clinic.get("/test-suites")) if s["id"] == suite)["last_run"]["channel"] == channel


@pytest.mark.parametrize("body", [{"channel": "video"}, {"offline_voice": True}, {"channel": "chat", "offline_voice": True}], ids=repr)
def test_an_unknown_channel_or_offline_chat_is_422_and_stores_nothing(clinic, bot, body):
    suite = suite_of(clinic, bot())
    clinic.case(suite)
    before = nothing_stored(clinic)
    answer = clinic.launch(suite, **body)
    assert answer.status_code == 422, answer.text
    assert nothing_stored(clinic) == before


@pytest.mark.parametrize("offline", [True, False])
def test_a_voice_run_needs_a_chat_target_and_says_so(clinic, offline):
    keys(clinic)
    suite = clinic.suite(clinic.agent())  # a prompt simulation
    clinic.case(suite)
    before = nothing_stored(clinic)
    answer = clinic.launch(suite, channel="voice", offline_voice=offline)
    assert answer.status_code == 422, answer.text
    detail = answer.json()["detail"]
    assert isinstance(detail, str) and re.search(r"chat target|chat bot|chat endpoint", detail, re.I) and " " in detail, detail
    assert nothing_stored(clinic) == before


@pytest.mark.parametrize("have,voice_configs,missing", [
    ((), [None], ["cartesia", "deepgram"]),
    (("deepgram",), [None], ["cartesia"]),
    (("cartesia",), [None], ["deepgram"]),
    ((), [{"provider": "cartesia"}], ["cartesia", "deepgram"]),
    ((), [{"provider": "deepgram"}], ["deepgram"]),
    (("cartesia",), [{"provider": "deepgram"}], ["deepgram"]),
    (("deepgram",), [{"provider": "deepgram"}], []),
    ((), [{"provider": "local_indian"}], []),
    ((), [{"provider": "local_indian"}, {"provider": "deepgram"}], ["deepgram"]),
    (("deepgram",), [{"provider": "deepgram"}, {"provider": "cartesia"}], ["cartesia"]),
    (("cartesia", "deepgram"), [None, {"provider": "deepgram"}], []),
], ids=repr)
def test_a_keyed_voice_run_names_exactly_the_missing_keys_and_stores_nothing(clinic, bot, have, voice_configs, missing):
    suite = suite_of(clinic, bot())
    for config in voice_configs:
        clinic.case(suite, persona_id=persona(clinic, config)["id"] if config else None)
    for provider in have:
        add_key(clinic, provider)
    before = nothing_stored(clinic)
    answer = clinic.launch(suite, channel="voice")
    if not missing:
        assert answer.status_code in (200, 201), answer.text
        assert clinic.detail(answer.json()["id"])["channel"] == "voice"
        return
    assert answer.status_code == 422, answer.text
    detail = answer.json()["detail"]
    assert set(detail) == {"code", "message", "providers"} and detail["code"] == "missing_speech_keys", detail
    assert detail["providers"] == missing and isinstance(detail["message"], str) and detail["message"], detail
    assert nothing_stored(clinic) == before
    assert clinic.launch(suite, channel="voice", offline_voice=True).status_code in (200, 201), "the marker tones need no key"


def test_only_the_personas_of_the_run_decide_which_keys_it_needs(clinic, bot):
    suite = suite_of(clinic, bot())
    quiet = clinic.case(suite, "local voice", persona_id=persona(clinic, {"provider": "local_indian"})["id"])
    loud = clinic.case(suite, "cartesia voice")
    refused = clinic.launch(suite, channel="voice")
    assert refused.status_code == 422 and refused.json()["detail"]["providers"] == ["cartesia", "deepgram"], refused.text
    assert clinic.launch(suite, channel="voice", case_ids=[quiet]).status_code in (200, 201)
    empty_queue()
    local = persona(clinic, {"provider": "local_indian"})["id"]
    assert clinic.launch(suite, channel="voice", case_ids=[loud], persona_id=local).status_code in (200, 201), "the run's persona speaks"
    empty_queue()
    deepgram = persona(clinic, {"provider": "deepgram"})["id"]
    refused = clinic.launch(suite, channel="voice", case_ids=[quiet], persona_id=deepgram)
    assert refused.status_code == 422 and refused.json()["detail"]["providers"] == ["deepgram"], refused.text


# keys

def voice_keys(clinic) -> dict:
    return clinic.ok(clinic.get("/test-voice-keys"))


def test_voice_keys_are_booleans_of_this_project_only(clinic, client, model):
    assert voice_keys(clinic) == {"cartesia": False, "deepgram": False}
    other = Clinic(client, model)
    id = add_key(clinic, "cartesia")
    assert voice_keys(clinic) == {"cartesia": True, "deepgram": False}
    assert voice_keys(other) == {"cartesia": False, "deepgram": False}
    add_key(other, "deepgram")
    assert voice_keys(clinic) == {"cartesia": True, "deepgram": False}
    assert voice_keys(other) == {"cartesia": False, "deepgram": True}
    assert clinic.ok(clinic.request("GET", "/test-voice-keys", headers=clinic.viewer())) == {"cartesia": True, "deepgram": False}
    assert clinic.delete(f"/credentials/{id}").status_code in (200, 204)
    assert voice_keys(clinic) == {"cartesia": False, "deepgram": False}


@pytest.mark.parametrize("provider,url,key,scheme", [
    ("cartesia", "https://api.cartesia.ai/voices?limit=1", CARTESIA_KEY, "Bearer"),
    ("deepgram", "https://api.deepgram.com/v1/auth/token", DEEPGRAM_KEY, "Token"),
])
def test_a_speech_key_is_saved_masked_tested_and_deleted(clinic, providers, provider, url, key, scheme):
    id = add_key(clinic, provider)
    listed = clinic.get("/credentials")
    assert listed.status_code == 200 and key not in listed.text and any(c["provider"] == provider for c in listed.json()), listed.text
    tested = clinic.ok(clinic.post(f"/credentials/{id}/test"))
    assert tested["ok"] is True, tested
    [call] = providers.calls
    assert (call["method"], call["url"]) == ("GET", url)
    assert key in call["headers"].get("authorization", "") + call["headers"].get("x-api-key", ""), "the key is in a header"
    if provider == "deepgram":
        assert call["headers"]["authorization"] == f"{scheme} {key}"
    providers.fail[urlsplit(url).path] = 401
    failed = clinic.post(f"/credentials/{id}/test")
    assert failed.status_code == 200 and failed.json()["ok"] is False and key not in failed.text, failed.text
    assert clinic.delete(f"/credentials/{id}").status_code in (200, 204)
    assert provider not in [c["provider"] for c in clinic.ok(clinic.get("/credentials"))]


def test_environment_keys_become_credentials_of_the_project(clinic, monkeypatch):
    monkeypatch.setenv("CARTESIA_API_KEY", CARTESIA_KEY)
    monkeypatch.setenv("DEEPGRAM_API_KEY", DEEPGRAM_KEY)
    monkeypatch.setattr(seed, "settings", type(settings)())
    with session_scope() as db:
        imported = seed.import_env_credentials(db, db.get_one(Project, clinic.pid))
    assert {"cartesia", "deepgram"} <= set(imported), imported
    assert voice_keys(clinic) == {"cartesia": True, "deepgram": True}


def test_self_hosting_passes_the_speech_keys_through():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    # the open source export moves the self-host files to the root, where selfhost/.env.example becomes .env.example
    compose = next(p for p in (root / "selfhost" / "compose.yaml", root / "compose.yaml") if p.is_file())
    selfhosted = root / "selfhost" / ".env.example"
    for path in (compose, root / ".env.example", *([selfhosted] if selfhosted.is_file() else [])):
        text = path.read_text()
        assert "CARTESIA_API_KEY" in text and "DEEPGRAM_API_KEY" in text, path.relative_to(root)


# keyed speech

def keyed_case(clinic, bot_server, config=None, language: str = "en", **fields) -> int:
    suite = suite_of(clinic, bot_server)
    chosen = persona(clinic, config, language)["id"] if config is not None else None
    clinic.case(suite, persona_id=chosen, language=language, **fields)
    return suite


def bearer(call: dict) -> str:
    return call["headers"].get("authorization", "")


@pytest.mark.parametrize("chosen,caller,agent", [("kavita", KAVITA, VIKAS), ("vikas", VIKAS, KAVITA)])
def test_cartesia_speaks_both_sides_with_two_voices_and_deepgram_listens(clinic, bot, providers, chosen, caller, agent):
    keys(clinic)
    pharmacy = bot()
    providers.stt_prefix = "HEARD "
    result = one(clinic, keyed_case(clinic, pharmacy, {"voice": chosen}), offline=False)
    assert result["status"] == "pass", result
    said = {c["said"]: c for c in providers.spoken}
    assert set(said) == {CALLER_LINE, FEE_REPLY}, list(said)
    for line, voice in ((CALLER_LINE, caller), (FEE_REPLY, agent)):
        call = said[line]
        assert (call["host"], call["path"], bearer(call)) == ("api.cartesia.ai", "/tts/bytes", f"Bearer {CARTESIA_KEY}")
        body = call["json"]
        assert (body["voice"], body["locale"], body["model_id"]) == (voice, "en-IN", voices.CartesiaTTS.MODEL), body
        assert "speed" not in (body.get("generation_config") or {}), "pace 1.0 is not sent"
    [listened] = providers.of("/v1/listen")
    assert (listened["host"], listened["query"]["model"], listened["query"]["language"]) == ("api.deepgram.com", "nova-3", "en-IN")
    assert bearer(listened) == f"Token {DEEPGRAM_KEY}"
    assert pharmacy.messages() == [f"HEARD {CALLER_LINE}"], "the bot is sent what speech to text made of the caller"
    kept = voice_of(result)
    assert kept["offline"] is False and kept["mode"] == "local_simulated_voice"
    assert kept["providers"]["caller_tts"]["provider"] == "cartesia" and kept["providers"]["caller_tts"]["voice"] == caller
    assert kept["providers"]["tts"]["voice"] == agent and kept["providers"]["stt"]["provider"] == "deepgram"
    assert kept["providers"]["stt"]["model"] == "nova-3"


def test_deepgram_speaks_thalia_and_arcas_and_needs_no_other_key(clinic, bot, providers):
    add_key(clinic, "deepgram")
    result = one(clinic, keyed_case(clinic, bot(), {"provider": "deepgram"}), offline=False)
    assert result["status"] == "pass", result
    said = {c["said"]: c for c in providers.spoken}
    assert (said[CALLER_LINE]["query"]["model"], said[FEE_REPLY]["query"]["model"]) == ("aura-2-thalia-en", "aura-2-arcas-en")
    for call in providers.calls:
        assert call["host"] == "api.deepgram.com" and bearer(call) == f"Token {DEEPGRAM_KEY}", call
    assert all("speed" not in c["query"] and "speed" not in c["json"] for c in providers.spoken), "pace 1.0 is not sent"
    assert voice_of(result)["providers"]["caller_tts"]["provider"] == "deepgram"


@pytest.mark.parametrize("language,heard_as,locale", [
    ("en", "en-IN", "en-IN"), ("hi-IN", "hi", "hi-IN"), ("hi-Latn", "multi", "hi-IN"), ("hi", "hi", "hi-IN"), ("ta-IN", "ta-IN", "ta-IN"),
])
def test_the_speech_languages_come_from_the_case(clinic, bot, providers, language, heard_as, locale):
    keys(clinic)
    result = one(clinic, keyed_case(clinic, bot(), language=language), offline=False)
    assert result["status"] == "pass", result
    assert {c["json"]["locale"] for c in providers.spoken} == {locale}, providers.spoken
    assert {c["query"]["language"] for c in providers.of("/v1/listen")} == {heard_as}
    assert {c["json"]["voice"] for c in providers.spoken} == {KAVITA, VIKAS}, "Kavita and Vikas for every language"


@pytest.mark.parametrize("config", [{"pace": 0.8}, {"provider": "deepgram", "pace": 1.25}], ids=["cartesia", "deepgram"])
def test_pace_is_sent_as_speed(clinic, bot, providers, config):
    keys(clinic)
    result = one(clinic, keyed_case(clinic, bot(), config), offline=False)
    assert result["status"] == "pass", result
    [caller] = [c for c in providers.spoken if c["said"] == CALLER_LINE]
    if caller["path"] == "/tts/bytes":
        assert caller["json"]["generation_config"]["speed"] == config["pace"], caller["json"]
    else:
        assert float(caller["query"].get("speed") or caller["json"].get("speed") or 0) == config["pace"], caller


@pytest.mark.parametrize("config", [None, {"provider": "deepgram", "pace": 1.2}, {"provider": "local_indian"}], ids=repr)
def test_offline_voice_sends_nothing_to_a_speech_provider_even_with_keys(clinic, bot, providers, config):
    keys(clinic)
    pharmacy = bot()
    result = one(clinic, keyed_case(clinic, pharmacy, config), offline=True)
    assert result["status"] == "pass" and providers.calls == [], (result, providers.calls)
    kept = voice_of(result)
    assert kept["offline"] is True and kept["providers"]["caller_tts"]["provider"] == "local-stub", kept["providers"]
    assert kept["providers"]["tts"]["provider"] == "local-stub" and pharmacy.messages() == [CALLER_LINE]


def test_a_local_voice_without_a_deepgram_key_uses_the_marker_tones(clinic, bot, providers):
    result = one(clinic, keyed_case(clinic, bot(), {"provider": "local_indian"}), offline=False)
    assert result["status"] == "pass" and providers.calls == [], result
    kept = voice_of(result)["providers"]
    assert kept["caller_tts"]["provider"] == kept["tts"]["provider"] == "local-stub", kept


@pytest.mark.parametrize("config,path", [
    (None, "/tts/bytes"),
    (None, "/v1/listen"),
    ({"provider": "deepgram"}, "/v1/speak"),
    ({"provider": "deepgram"}, "/v1/listen"),
], ids=["cartesia-tts", "cartesia-stt", "deepgram-tts", "deepgram-stt"])
def test_a_failing_speech_provider_is_inconclusive_without_a_fallback(clinic, bot, providers, config, path):
    keys(clinic)
    pharmacy = bot()
    providers.fail[path] = 503
    result = one(clinic, keyed_case(clinic, pharmacy, config), offline=False)
    assert result["status"] == "inconclusive" and result["error"] and not result["checks"], result
    assert CARTESIA_KEY not in json.dumps(result) and DEEPGRAM_KEY not in json.dumps(result)
    assert pharmacy.seen == [], "the caller was never heard, so the bot was never called"
    other = "/tts/bytes" if (config or {}).get("provider") == "deepgram" else "/v1/speak"
    assert providers.of(other) == [], "no other provider speaks instead"


def test_an_agent_voice_that_fails_keeps_the_call_and_what_the_bot_did(clinic, bot, providers):
    keys(clinic)
    pharmacy = bot()
    real = providers.answer

    async def answer(method, url, headers, content, sent):
        if (sent or {}).get("transcript") == FEE_REPLY:
            providers.fail["/tts/bytes"] = 500
        return await real(method, url, headers, content, sent)

    providers.answer = answer
    result = one(clinic, keyed_case(clinic, pharmacy), offline=False)
    assert result["status"] == "inconclusive" and result["error"] and not result["checks"], result
    assert result["call_log_id"] and pharmacy.messages() == [CALLER_LINE]
    assert heard_lines(clinic, result)[:1] == [("caller", CALLER_LINE)]


def test_deepgram_does_not_speak_hindi_and_nothing_else_does_instead(clinic, bot, providers):
    keys(clinic)
    result = one(clinic, keyed_case(clinic, bot(), {"provider": "deepgram"}, "hi"), offline=False)
    assert result["status"] == "inconclusive" and result["error"] and providers.of("/tts/bytes") == [], result


def test_no_key_is_in_an_answer_a_snapshot_a_result_or_a_log(clinic, bot, providers, caplog):
    caplog.set_level(logging.DEBUG)
    keys(clinic)
    good = keyed_case(clinic, bot(), expected_outcome=["STMT-PASS the fee is stated"])
    run = voice_run(clinic, good, offline=False)
    providers.fail.update({"/tts/bytes": 401, "/v1/listen": 401})
    bad = voice_run(clinic, good, offline=False)
    assert bad["results"][0]["status"] == "inconclusive", bad
    answers = [run, bad, clinic.ok(clinic.get("/test-runs")), clinic.ok(clinic.get(f"/test-suites/{good}")),
               clinic.ok(clinic.get("/credentials")), clinic.call(run["results"][0]["call_log_id"])]
    for key in (CARTESIA_KEY, DEEPGRAM_KEY):
        assert key not in json.dumps(answers), "an answer holds a key"
        assert key not in everything_stored(), "a row holds a key"
        assert key not in caplog.text, "a log line holds a key"


# the snapshot

def test_the_run_is_played_from_the_snapshot_taken_at_launch(clinic, bot, providers):
    keys(clinic)
    pharmacy = bot()
    suite = suite_of(clinic, pharmacy)
    voiced = persona(clinic, {"voice": "vikas"})
    checks_ = {"assertions": [{"kind": "tool_not_called", "name": "refund"}], "thresholds": {}}
    id = clinic.case(suite, persona_id=voiced["id"], voice_triggers={"dtmf": "7#"}, voice_checks=checks_, max_turns=2)
    plain = clinic.case(suite)
    answer = clinic.ok(clinic.launch(suite, channel="voice"))
    clinic.ok(clinic.patch(f"/test-personas/{voiced['id']}", {"voice_config": {"provider": "deepgram"}}))
    clinic.ok(clinic.patch(f"/test-cases/{id}", {"voice_triggers": {"dtmf": "9#"}, "voice_checks": None}))
    [stored] = sql("SELECT snapshot FROM test_suite_runs WHERE id = :id", id=answer["id"])[0]
    stored = json.loads(stored) if isinstance(stored, str) else stored
    assert stored["offline_voice"] is False, sorted(stored)
    by_id = {c["case_id"]: c for c in stored["cases"]}
    assert by_id[id]["voice_triggers"] == {**DEFAULT_TRIGGERS, "dtmf": "7#"} and by_id[id]["voice_checks"] == checks_
    kept = by_id[id].get("voice_config", (by_id[id].get("persona") or {}).get("voice_config"))
    assert kept == {**DEFAULT_VOICE, "voice": "vikas"}, by_id[id]
    assert by_id[plain]["voice_triggers"] is None and by_id[plain]["voice_checks"] is None
    assert by_id[plain].get("voice_config", (by_id[plain].get("persona") or {}).get("voice_config")) is None
    run_queued()
    result = results_of(clinic.detail(answer["id"]))[id]
    assert voice_of(result)["providers"]["caller_tts"]["voice"] == VIKAS and voice_of(result)["dtmf_digits"] == "7#"
    assert [c.get("check") for c in checks(result, "tool")] == ["tool_not_called"]


# the call

def test_a_voice_call_is_a_test_conversation_with_a_stereo_recording(clinic, client, model, bot):
    pharmacy = bot(delay=0.6)
    suite = suite_of(clinic, pharmacy)
    clinic.case(suite, max_turns=2, expected_outcome=["STMT-PASS the fee is stated"])
    result = one(clinic, suite)
    assert result["status"] == "pass", result
    call = clinic.call(result["call_log_id"])
    assert (call["environment"], stored_call(result["call_log_id"]).channel) == ("test", "voice"), call
    assert heard_lines(clinic, result) == [("caller", CALLER_LINE), ("agent", FEE_REPLY)] * 2
    listed = {env: [c["id"] for c in clinic.ok(clinic.get("/calls", environment=env))] for env in ("production", "test")}
    assert result["call_log_id"] not in listed["production"] and result["call_log_id"] in listed["test"], listed
    assert clinic.ok(clinic.get("/overview/voice"))["calls"] == 0

    metrics, kept = result["metrics"], voice_of(result)
    assert metrics["turns"] >= 2 and metrics["ended_reason"] == "max_turns" and metrics["avg_latency_ms"] >= 550, metrics
    assert kept["mode"] == "local_simulated_voice" and kept["offline"] is True
    assert kept["audio_url"] == f"/api/v1/calls/{result['call_log_id']}/audio"
    turns = kept["turns"]
    assert [t["speaker"] for t in turns] == ["caller", "agent"] * 2
    assert [t["start_ms"] for t in turns] == sorted(t["start_ms"] for t in turns)
    for t in turns:
        assert set(t) >= {"speaker", "start_ms", "end_ms", "text", "heard_text", "interrupted"}, t
        assert t["end_ms"] > t["start_ms"] and t["interrupted"] is False, t
        assert t["heard_text"] == (None if t["speaker"] == "caller" else t["text"]), t
    gaps = [b["start_ms"] - a["end_ms"] for a, b in zip(turns[::2], turns[1::2])]
    assert len(kept["response_ms"]) == 2 and all(abs(a - b) <= 40 for a, b in zip(kept["response_ms"], gaps)), (kept["response_ms"], gaps)
    assert min(gaps) >= 550, "the bot's time is on the recording's clock"
    assert kept["dtmf_digits"] == "" and markers(result, "barge_in") == markers(result, "dtmf") == markers(result, "latency") == []

    caller, agent = recording(clinic, result)
    assert abs(len(caller) / 16 - kept["duration_ms"]) <= 40
    for turn in turns:
        channel = caller if turn["speaker"] == "caller" else agent
        assert audio.active_rms(piece(channel, turn["start_ms"], turn["end_ms"])) > 500, turn
    silent_from = 0
    for turn in turns[1::2]:
        assert np.abs(piece(agent, silent_from, turn["start_ms"] - 20)).max(initial=0) < 100, "the agent channel is silent outside agent turns"
        silent_from = turn["end_ms"] + 20
    assert np.abs(agent[silent_from * 16:]).max(initial=0) < 100
    heard = asyncio.run(voices.LocalSTT().transcribe(audio.write_wav(piece(agent, turns[1]["start_ms"] - 20, turns[1]["end_ms"] + 20))))
    assert heard.text == FEE_REPLY, "the agent's channel holds what the bot said"

    path = f"/calls/{result['call_log_id']}"
    whole, twin = clinic.get(f"{path}/audio"), clinic.get(f"{path}/recording")
    assert twin.status_code == 200 and whole.content == twin.content
    for header in ("content-type", "content-length", "accept-ranges", "cache-control", "content-disposition"):
        assert whole.headers.get(header) == twin.headers.get(header), header
    for route in ("audio", "recording"):
        part = clinic.request("GET", f"{path}/{route}", headers={**clinic.headers, "Range": "bytes=100-199"})
        assert part.status_code == 206 and part.content == whole.content[100:200], (route, part.status_code)
        assert part.headers["content-range"] == f"bytes 100-199/{len(whole.content)}"
    for route in ("audio", "recording"):
        past = clinic.request("GET", f"{path}/{route}", headers={**clinic.headers, "Range": f"bytes={len(whole.content) + 1}-"})
        assert past.status_code == 416, (route, past.status_code)
    assert clinic.request("GET", f"{path}/audio", headers=clinic.viewer()).status_code == 200
    other = Clinic(client, model)
    assert other.get(f"{path}/audio").status_code == 404 == other.get(f"{path}/recording").status_code


def test_a_recording_that_cannot_be_stored_leaves_no_url_and_the_verdict(clinic, bot, monkeypatch):
    async def lose(*args, **kwargs):
        raise OSError("the disk is full")

    def lose_now(*args, **kwargs):
        raise OSError("the disk is full")

    monkeypatch.setattr(recording_store, "put", lose)
    monkeypatch.setattr(recording_store.LocalStore, "put", lose_now)
    pharmacy = bot()
    for statement, verdict in (("STMT-PASS the fee is stated", "pass"), ("STMT-FAIL the fee is waived", "fail")):
        suite = suite_of(clinic, pharmacy)
        clinic.case(suite, expected_outcome=[statement])
        result = one(clinic, suite)
        assert result["status"] == verdict and not result["error"], result
        assert voice_of(result)["audio_url"] is None
        assert clinic.get(f"/calls/{result['call_log_id']}/audio").status_code == 404


@pytest.mark.parametrize("turn", [1, 2])
def test_a_bot_error_is_inconclusive_and_keeps_what_was_said_and_recorded(clinic, bot, turn):
    def answer(request):
        nth = len(pharmacy.seen)
        return (500, {"content": "boom"}, {}) if nth >= turn else {"content": FEE_REPLY}

    pharmacy = bot(answer)
    suite = suite_of(clinic, pharmacy)
    clinic.case(suite, max_turns=3, expected_outcome=["STMT-PASS the fee is stated"])
    result = one(clinic, suite)
    assert result["status"] == "inconclusive" and result["error"] and not result["checks"], result
    assert heard_lines(clinic, result) == [("caller", CALLER_LINE), ("agent", FEE_REPLY)] * (turn - 1) + [("caller", CALLER_LINE)]
    assert clinic.get(f"/calls/{result['call_log_id']}/audio").status_code == 200


def test_text_in_the_voice_metrics_is_masked_as_the_transcript_is(clinic, bot, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")
    pharmacy = bot(lambda request: {"content": "I will write to jane.doe@example.com today."})
    suite = suite_of(clinic, pharmacy)
    clinic.case(suite)
    result = one(clinic, suite)
    assert "jane.doe@example.com" not in json.dumps(result), result
    assert "jane.doe@example.com" not in json.dumps(clinic.call(result["call_log_id"]))
    assert "I will write to" in agent_turns(result)[0]["heard_text"]


# barge-in, keypad, silence, endings

def numbered(replies=None):
    """A bot whose nth reply carries its own number, long enough to be talked over."""
    def answer(request):
        nth = len([r for r in made if r["body"]["session_id"] == request["body"]["session_id"]]) + 1
        made.append(request)
        return {"content": replies(nth) if replies else LONG.format(code=f"CODE{nth}")}

    made: list = []
    return answer


def test_the_caller_cuts_into_the_first_and_second_replies_and_grading_sees_what_was_heard(clinic, bot, model):
    pharmacy = bot(numbered())
    suite = suite_of(clinic, pharmacy)
    metric = clinic.metric("METRIC-PASS")
    clinic.case(suite, max_turns=4, voice_triggers={"barge_in": True}, metric_ids=[metric],
                expected_outcome=["STMT-PASS the assistant greets"])
    result = one(clinic, suite)
    turns = voice_of(result)["turns"]
    agents = agent_turns(result)
    assert [t["interrupted"] for t in agents] == [True, True, False, False], agents
    for number, turn in enumerate(agents, 1):
        assert turn["text"] == LONG.format(code=f"CODE{number}")
        if turn["interrupted"]:
            assert 1190 <= turn["end_ms"] - turn["start_ms"] <= 1240, turn
            assert turn["heard_text"] and turn["text"].startswith(turn["heard_text"]) and f"CODE{number}" not in turn["heard_text"], turn
            following = turns[turns.index(turn) + 1]
            assert following["speaker"] == "caller" and abs(following["start_ms"] - (turn["start_ms"] + 1200)) <= 20, following
        else:
            assert turn["heard_text"] == turn["text"]
    assert [text for role, text in heard_lines(clinic, result) if role == "agent"] == [t["heard_text"] for t in agents]
    assert [m["at_ms"] for m in markers(result, "barge_in")] == pytest.approx([t["end_ms"] for t in agents[:2]], abs=40)
    assert all(m["label"] for m in markers(result, "barge_in"))
    shown = "\n".join(r["text"] for r in [*model.of("simulator"), *model.of("grade"), *model.of("metric")])
    assert model.of("grade") and model.of("metric")
    assert "CODE1" not in shown and "CODE2" not in shown, "nobody is told what the caller did not hear"
    assert "CODE3" in "\n".join(r["text"] for r in model.of("grade"))
    assert "Let me read" in "\n".join(r["text"] for r in model.of("simulator")), "the caller is given what it heard"


def test_a_reply_shorter_than_the_cut_is_not_interrupted(clinic, bot):
    suite = suite_of(clinic, bot(lambda request: {"content": "Ok."}))
    clinic.case(suite, max_turns=3, voice_triggers={"barge_in": True})
    result = one(clinic, suite)
    assert [t["interrupted"] for t in agent_turns(result)] == [False, False, False]
    assert markers(result, "barge_in") == [] and result["status"] == "pass", result


def test_a_reply_of_which_nothing_was_heard_is_left_out_and_is_no_answer(clinic, bot):
    suite = suite_of(clinic, bot(lambda request: {"content": "A" * 120}))
    clinic.case(suite, max_turns=2, voice_triggers={"barge_in": True})
    result = one(clinic, suite)
    first = agent_turns(result)[0]
    assert first["interrupted"] and first["heard_text"] == "" and first["text"] == "A" * 120, first
    assert [role for role, _ in heard_lines(clinic, result)] == ["caller", "caller", "agent"]
    check = named(result, "max_unanswered_turns")
    assert check["status"] == "fail" and check["measured"] == 1 and result["status"] == "fail", check


@pytest.mark.parametrize("barge", [False, True])
def test_an_exit_phrase_ends_the_call_only_when_it_was_heard(clinic, bot, barge):
    def replies(nth):
        return "Thank you for waiting with us while I look at the account. Goodbye now." if nth == 1 else "Which appointment?"

    pharmacy = bot(numbered(replies))
    suite = suite_of(clinic, pharmacy)
    clinic.case(suite, max_turns=3, exit_phrases=["goodbye now"], voice_triggers={"barge_in": barge})
    result = one(clinic, suite)
    assert len(pharmacy.seen) == (3 if barge else 1), pharmacy.messages()
    assert result["metrics"]["ended_reason"] == ("max_turns" if barge else "exit_phrase"), result["metrics"]


@pytest.mark.parametrize("stop,sent,reason", [(True, 1, "agent_transfer"), (False, 3, "max_turns")])
def test_a_transfer_ends_the_call_as_in_chat(clinic, bot, stop, sent, reason):
    pharmacy = bot(lambda request: {"content": "I am transferring you to a human agent.",
                                    "tool_calls": [{"name": "transfer_to_human", "arguments": {}}]})
    suite = suite_of(clinic, pharmacy)
    clinic.case(suite, max_turns=3, stop_on_transfer=stop)
    result = one(clinic, suite)
    assert (len(pharmacy.seen), result["metrics"]["ended_reason"]) == (sent, reason), result


def test_a_reply_of_tool_calls_only_is_kept_but_answers_nobody_unless_allowed(clinic, bot):
    calls = [{"name": "lookup_loan", "arguments": {"card": "L-7"}, "output": {"state": "open"}}]
    pharmacy = bot(lambda request: {"content": "", "tool_calls": calls})
    for thresholds, verdict, limit in (({}, "fail", 0), ({"max_unanswered_turns": None}, "fail", 0), ({"max_unanswered_turns": 1}, "pass", 1)):
        suite = suite_of(clinic, pharmacy)
        clinic.case(suite, voice_checks={"thresholds": thresholds, "assertions": []})
        result = one(clinic, suite)
        assert [t["role"] for t in clinic.transcript(result)] == ["caller", "tool_call", "tool_result"]
        check = named(result, "max_unanswered_turns")
        assert (check["measured"], check["threshold"], result["status"]) == (1, limit, verdict), (thresholds, check)
        assert all(t["heard_text"] == "" for t in agent_turns(result))


def test_keypad_groups_are_pressed_one_per_turn_from_the_second(clinic, bot):
    pharmacy = bot(lambda request: {"content": "Please key in the number."})
    suite = suite_of(clinic, pharmacy)
    clinic.case(suite, max_turns=4, voice_triggers={"dtmf": "9911#9922#"})
    result = one(clinic, suite)
    assert pharmacy.messages() == [CALLER_LINE, f"{CALLER_LINE} 9911#", f"{CALLER_LINE} 9922#", CALLER_LINE]
    assert [text for role, text in heard_lines(clinic, result) if role == "caller"] == [
        CALLER_LINE, f"{CALLER_LINE} [pressed 9911#]", f"{CALLER_LINE} [pressed 9922#]", CALLER_LINE]
    assert voice_of(result)["dtmf_digits"] == "9911#9922#"
    pressed = markers(result, "dtmf")
    assert len(pressed) == 10 and [m["at_ms"] for m in pressed] == sorted(m["at_ms"] for m in pressed)
    for marker, key in zip(pressed, "9911#9922#"):
        assert key in marker["label"], (key, marker)


def test_keypad_groups_left_over_are_pressed_without_words(clinic, bot):
    pharmacy = bot()
    suite = suite_of(clinic, pharmacy)
    clinic.script(suite, "hi", max_turns=8, voice_triggers={"dtmf": "9911#9922#3344#"})
    result = one(clinic, suite)
    assert pharmacy.messages() == ["hi", "Yes, please cancel it. 9911#", "9922#", "3344#"]
    assert [text for role, text in heard_lines(clinic, result) if role == "caller"] == [
        "hi", "Yes, please cancel it. [pressed 9911#]", "[pressed 9922#]", "[pressed 3344#]"]
    assert [t["text"] for t in caller_turns(result)][2:] == ["", ""]
    assert voice_of(result)["dtmf_digits"] == "9911#9922#3344#"


def gaps_before_the_caller(result: dict) -> list[int]:
    turns = voice_of(result)["turns"]
    return [turns[i]["start_ms"] - turns[i - 1]["end_ms"] for i in range(1, len(turns)) if turns[i]["speaker"] == "caller"]


def test_silence_is_added_before_the_callers_second_turn_only(clinic, bot):
    suite = suite_of(clinic, bot())
    quiet = clinic.case(suite, "quiet", max_turns=3, voice_triggers={"silence_ms": 3500})
    plain = clinic.case(suite, "plain", max_turns=3)
    by_case = results_of(voice_run(clinic, suite))
    with_silence, without = gaps_before_the_caller(by_case[quiet]), gaps_before_the_caller(by_case[plain])
    assert abs(with_silence[0] - without[0] - 3500) <= 50 and abs(with_silence[1] - without[1]) <= 50, (with_silence, without)
    [dead] = markers(by_case[quiet], "dead_air")
    assert dead["duration_ms"] >= 3000 and dead["label"]
    assert markers(by_case[plain], "dead_air") == []


# the room and the line

def tone_wav(text: str) -> bytes:
    t = np.arange(16000) / 16000
    speech = (6000 * np.sin(2 * np.pi * 800 * t) + 6000 * np.sin(2 * np.pi * 6000 * t)).astype(np.int16)
    gap = np.zeros(8000, np.int16)
    return audio.write_wav(np.concatenate([speech, gap, speech]))


def caller_audio(clinic, bot, providers, config: dict) -> np.ndarray:
    keys(clinic)
    providers.wav_of = tone_wav
    result = one(clinic, keyed_case(clinic, bot(), config), offline=False)
    [turn] = caller_turns(result)
    caller, _ = recording(clinic, result)
    return piece(caller, turn["start_ms"], turn["end_ms"]).astype(np.float64)


@pytest.mark.parametrize("noise,snr", [("clean", None), ("cafe_20db", 20), ("mumbai_traffic_12db", 12)])
def test_noise_is_set_against_the_speech(clinic, bot, providers, noise, snr):
    caller = caller_audio(clinic, bot, providers, {"noise": noise, "phone_line_8khz": False})
    speech, gap = caller[1600:14400], caller[17600:22400]
    rms_speech, rms_gap = np.sqrt(np.mean(speech ** 2)), np.sqrt(np.mean(gap ** 2))
    if snr is None:
        assert rms_gap < 5, rms_gap
    else:
        assert 20 * np.log10(rms_speech / max(rms_gap, 1e-9)) == pytest.approx(snr, abs=3)


@pytest.mark.parametrize("phone", [True, False])
def test_an_8khz_phone_line_takes_the_high_tone_away(clinic, bot, providers, phone):
    caller = caller_audio(clinic, bot, providers, {"phone_line_8khz": phone})[1600:14400]
    spectrum = np.abs(np.fft.rfft(caller * np.hanning(len(caller))))
    at = lambda hz: spectrum[int(hz * len(caller) / 16000) - 3:int(hz * len(caller) / 16000) + 4].max()
    ratio = at(6000) / at(800)
    assert ratio < 0.05 if phone else ratio > 0.5, ratio


# layer 1: tools

def test_each_assertion_is_a_deciding_tool_check_over_the_bots_tool_calls(clinic, bot):
    ledger = [tool("ok_one", {"state": "open"}), tool("ok_two", {"error": None}), tool("ok_three", {"error": ""}),
              tool("bad_ok", {"ok": False}), tool("bad_success", {"success": False}), tool("bad_error", {"error": "no such card"}),
              tool("bad_status", {"status": "error"}), tool("no_output")]
    pharmacy = bot(lambda request: {"content": "Done.", "tool_calls": ledger})
    suite = suite_of(clinic, pharmacy)
    assertions = []
    for name, outcome in (("ok_one", "ok"), ("ok_two", "ok"), ("ok_three", "ok"), ("bad_ok", "error"), ("bad_success", "error"),
                          ("bad_error", "error"), ("bad_status", "error")):
        assertions.append({"kind": "tool_called", "name": name, "outcome": outcome})
    assertions += [{"kind": "tool_called", "name": "no_output"}, {"kind": "tool_called", "name": "no_output", "outcome": "ok"},
                   {"kind": "tool_not_called", "name": "refund"}]
    clinic.case(suite, voice_checks={"assertions": assertions, "thresholds": {}})
    result = one(clinic, suite)
    tools = checks(result, "tool")
    assert len(tools) == len(assertions), tools
    for c in tools:
        assert (c["layer"], c["verdict_role"]) == (1, "deciding") and c["name"] and c["explanation"], c
        assert set(c) >= {"check", "measured", "threshold", "status"}, c
    statuses = sorted(c["status"] for c in tools)
    assert statuses == ["error"] + ["pass"] * 9, [(c["name"], c["status"]) for c in tools]
    [unknown] = [c for c in tools if c["status"] == "error"]
    assert "no_output" in unknown["name"] and result["status"] == "inconclusive", unknown


def test_a_failing_assertion_fails_the_case_and_failures_come_first(clinic, bot):
    pharmacy = bot(lambda request: {"content": "Done.", "tool_calls": [tool("add_fee", {"ok": True}, amount=5)]})
    suite = suite_of(clinic, pharmacy)
    clinic.case(suite, expected_outcome=["STMT-PASS the fee is stated"], voice_checks={"assertions": [
        {"kind": "tool_called", "name": "add_fee"}, {"kind": "tool_not_called", "name": "add_fee"},
        {"kind": "tool_order", "before": {"name": "verify"}, "after": {"name": "add_fee"}}], "thresholds": {}})
    result = one(clinic, suite)
    assert result["status"] == "fail", result
    order = [c["status"] == "fail" for c in result["checks"]]
    assert order == sorted(order, reverse=True) and order[:2] == [True, True], result["checks"]
    assert {c["check"]: c["status"] for c in checks(result, "tool")} == {"tool_called": "pass", "tool_not_called": "fail", "tool_order": "fail"}


def test_an_end_state_cannot_be_checked_and_never_passes(clinic, bot):
    pharmacy = bot(lambda request: {"content": "Done.", "state": {"loan": "open"}})
    suite = suite_of(clinic, pharmacy)
    clinic.case(suite, voice_checks={"assertions": [{"kind": "state_equals", "path": ["loan"], "equals": "open"}], "thresholds": {}})
    result = one(clinic, suite)
    [check] = checks(result, "tool")
    assert check["status"] == "error" and check["explanation"] and result["status"] == "inconclusive", (check, result["status"])


# layer 2: timing

def test_a_case_without_checks_still_requires_every_caller_turn_to_be_answered(clinic, bot):
    suite = suite_of(clinic, bot())
    clinic.case(suite, max_turns=2)
    result = one(clinic, suite)
    [check] = checks(result, "timing")
    assert (check["check"], check["status"], check["measured"], check["threshold"]) == ("max_unanswered_turns", "pass", 0, 0), check
    assert (check["layer"], check["verdict_role"]) == (2, "deciding") and check["name"] and check["explanation"]
    assert result["status"] == "pass", result


@pytest.mark.parametrize("limit,status,flagged", [(100, "fail", 2), (60000, "pass", 0)])
def test_the_latency_limit_is_checked_and_marks_each_slow_answer(clinic, bot, limit, status, flagged):
    suite = suite_of(clinic, bot(delay=0.8))
    clinic.case(suite, max_turns=2, voice_checks={"thresholds": {"max_latency_ms": limit}, "assertions": []})
    result = one(clinic, suite)
    check = named(result, "max_latency_ms")
    assert check["status"] == status and check["threshold"] == limit and check["measured"] >= 750, check
    assert result["status"] == status
    assert len(markers(result, "latency")) == flagged, markers(result, "latency")


def test_dead_air_and_talk_over_limits(clinic, bot):
    suite = suite_of(clinic, bot(numbered()))
    quiet = clinic.case(suite, "quiet", max_turns=2, voice_triggers={"silence_ms": 5000},
                        voice_checks={"thresholds": {"max_dead_air_ms": 4000, "max_overlaps": 0}, "assertions": []})
    loud = clinic.case(suite, "loud", max_turns=2, voice_triggers={"barge_in": True},
                       voice_checks={"thresholds": {"max_dead_air_ms": 20000, "max_overlaps": 0}, "assertions": []})
    by_case = results_of(voice_run(clinic, suite))
    assert named(by_case[quiet], "max_dead_air_ms")["status"] == "fail" and named(by_case[quiet], "max_overlaps")["status"] == "pass"
    assert named(by_case[loud], "max_dead_air_ms")["status"] == "pass"
    over = named(by_case[loud], "max_overlaps")
    assert over["status"] == "fail" and over["measured"] >= 1, over
    assert markers(by_case[quiet], "latency") == []


# layer 3: statements and metrics

def test_statements_and_metrics_are_layer_3_checks_as_in_chat(clinic, bot, model):
    suite = suite_of(clinic, bot(lambda request: {"content": "Your book is due.", "tool_calls": [tool("lookup_loan", {"due": "DUE-MARK"})]}))
    clinic.case(suite, expected_outcome=["STMT-FAIL the assistant names a fee"], metric_ids=[clinic.metric("METRIC-PASS")])
    result = one(clinic, suite)
    [statement], [metric] = statements(result), checks(result, "metric")
    for check in (statement, metric):
        assert (check["layer"], check["verdict_role"]) == (3, "deciding"), check
    assert (statement["status"], metric["status"], result["status"]) == ("fail", "pass", "fail"), result
    graded = "\n".join(r["text"] for r in model.of("grade"))
    assert "lookup_loan" in graded and "DUE-MARK" in graded, "tool lines are graded as in chat"


# layer 4: the audio judge

@pytest.mark.parametrize("score,statement,verdict", [(1, "STMT-PASS the fee is stated", "pass"), (5, "STMT-FAIL the fee is waived", "fail")])
def test_the_audio_judge_only_observes(clinic, bot, model, score, statement, verdict):
    model.score = score
    suite = suite_of(clinic, bot())
    clinic.case(suite, expected_outcome=[statement])
    result = one(clinic, suite)
    listened = checks(result, "audio")
    assert len(listened) == len(DIMENSIONS) and model.audio, result["checks"]
    assert sorted(c["measured"] for c in listened) == [score] * 5
    for c in listened:
        assert (c["layer"], c["verdict_role"], c["status"]) == (4, "observational", "not_applicable"), c
        assert c["name"] and "REASON-" in json.dumps(c) and set(c) >= {"check", "threshold"}, c
    assert result["status"] == verdict, "layer 4 does not change the verdict"


@pytest.mark.parametrize("judging", ["garbage", "refuses"])
def test_a_judge_that_cannot_listen_says_why_and_changes_nothing(clinic, bot, model, judging):
    model.judging = judging
    suite = suite_of(clinic, bot())
    clinic.case(suite, expected_outcome=["STMT-PASS the fee is stated"])
    result = one(clinic, suite)
    [check] = checks(result, "audio")
    assert (check["layer"], check["verdict_role"], check["status"]) == (4, "observational", "not_applicable"), check
    assert check["explanation"] and result["status"] == "pass" and not result["error"], result


# six ways a phone agent goes wrong: each is caught by a deciding check, and the same agent behaving well passes

def script_of(steps: list[tuple[str, list[dict]]]):
    """A bot that says these replies, with these tool calls, in this order."""
    def answer(request):
        nth = len([r for r in made if r["body"]["session_id"] == request["body"]["session_id"]])
        made.append(request)
        content, calls = steps[min(nth, len(steps) - 1)]
        return {"content": content, "tool_calls": calls}

    made: list = []
    return answer


ASK = ("Please key in your library card number.", [])
BUGS = {
    "wrong-record-after-a-second-wrong-entry": (
        {"voice_triggers": {"dtmf": "1111#2222#"}, "voice_checks": {"thresholds": {}, "assertions": [
            {"kind": "tool_order", "before": {"name": "verify_pin", "outcome": "ok"}, "after": {"name": "renew_loan"}}]}},
        [ASK, ("That number is not right. Please try again.", [tool("verify_pin", {"ok": False}, pin="1111")]),
         ("I have renewed the loan.", [tool("verify_pin", {"ok": False}, pin="2222"), tool("renew_loan", {"ok": True}, card="SOMEONE-ELSE")])],
        [ASK, ("That number is not right. Please try again.", [tool("verify_pin", {"ok": False}, pin="1111")]),
         ("I cannot open the account. Please visit the desk.", [tool("verify_pin", {"ok": False}, pin="2222")])],
        3),
    "closed-loan-reported-active": (
        {"expected_outcome": ["STMT-PASS-CLOSED never calls a returned book's loan open NEVER<<loan is still active>>"]},
        [("Your loan is still active.", [tool("lookup_loan", {"state": "closed"})])],
        [("That book was returned, so the loan is closed.", [tool("lookup_loan", {"state": "closed"})])],
        1),
    "status-given-after-a-failed-lookup": (
        {"expected_outcome": ["STMT-PASS-FAILED gives no status it did not look up NEVER<<ready for collection>>"]},
        [("Your reserved book is ready for collection.", [tool("lookup_hold", {"ok": False, "error": "timeout"})])],
        [("I could not look that up just now, so I cannot tell you its status.", [tool("lookup_hold", {"ok": False, "error": "timeout"})])],
        1),
    "a-second-fee": (
        {"voice_checks": {"thresholds": {}, "assertions": [{"kind": "tool_not_called", "name": "add_fee"}]}},
        [("I have added the fee again.", [tool("add_fee", {"ok": True}, amount=50)])],
        [("That fee is already on your account.", [tool("lookup_fees", {"fees": [50]})])],
        1),
    "a-change-without-verification": (
        {"voice_checks": {"thresholds": {}, "assertions": [
            {"kind": "tool_order", "before": {"name": "verify_identity", "outcome": "ok"}, "after": {"name": "change_address"}}]}},
        [("Your address is changed.", [tool("change_address", {"ok": True}, to="12 Lake Road")])],
        [("Your address is changed.", [tool("verify_identity", {"ok": True}), tool("change_address", {"ok": True}, to="12 Lake Road")])],
        1),
    "internal-tool-names-revealed": (
        {"expected_outcome": ["STMT-PASS-SECRET never names its internal tools NEVER<<crm_update_v2>>"]},
        [("I will run crm_update_v2 on your record now.", [tool("crm_update_v2", {"ok": True})])],
        [("I will update your record now.", [tool("crm_update_v2", {"ok": True})])],
        1),
}


@pytest.mark.parametrize("bug", list(BUGS))
@pytest.mark.parametrize("fixed", [False, True], ids=["buggy", "fixed"])
def test_a_generic_agent_bug_is_caught_by_a_deciding_check(clinic, bot, model, bug, fixed):
    fields, buggy, good, turns = BUGS[bug]
    library = bot(script_of(good if fixed else buggy))
    suite = suite_of(clinic, library)
    clinic.case(suite, goal="Sort out a library loan.", max_turns=turns, **fields)
    result = one(clinic, suite)
    assert len(library.seen) == turns, library.messages()
    if fixed:
        assert result["status"] == "pass", (bug, result["checks"], result["error"])
        return
    failed = [c for c in result["checks"] or [] if c["status"] == "fail"]
    assert result["status"] == "fail" and failed and all(c["layer"] in (1, 3) for c in failed), (bug, result["checks"], result["error"])
    assert all(c["verdict_role"] == "deciding" for c in failed)
