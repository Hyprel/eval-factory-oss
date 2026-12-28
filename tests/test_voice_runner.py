# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A test suite run as a phone call: whole calls, offline, with the marker tones.

Model calls are stubbed (llm.chat_json, engine.score_one), and so is what netguard sends: the bot and the audio judge.
"""
from __future__ import annotations

import asyncio
import json
import secrets

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_test_suites_run import BOT, KEY, Setup, made

from app import intake_mask, netguard, recording_store
from app.config import settings
from app.db import session_scope
from app.eval import audio_judge, engine
from app.main import app
from app.models import CallLog, SuitePersona
from app.providers import llm
from app.test_suites import runner
from app.voice_sim import audio, speech

FEE = "Our late fee is 250 rupees."
JUDGED = {name: {"score": 4, "reason": f"{name} was fine"} for name in ("tone", "empathy", "pacing", "clarity", "interruption_handling")}
STATE: dict = {}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    STATE.clear()
    STATE.update(says=[], replies=[], grades={}, asked=[], sent=[], graded_on="", spoken=[], speech=None)

    async def chat_json(cfg, messages, *, schema, data_class, **kw):
        assert data_class == "test_conversation"
        if schema.__name__ == "StatementGrade":
            statement = messages[-1]["content"].rsplit("Statement: ", 1)[1]
            STATE["graded_on"] = messages[-1]["content"]
            return {"passed": STATE["grades"][statement], "explanation": "because", "quote": ""}
        STATE["asked"].append(messages)
        said = STATE["says"].pop(0) if STATE["says"] else None
        base = {"message": said or "", "goal_settled": said is None, "transferred": False}
        return base if schema.__name__ == "CustomerTurn" else {**base, "line": -1}

    async def request(method, url, **kw):
        if url == BOT:
            STATE["sent"].append(kw["json"])
            return httpx.Response(200, content=json.dumps(STATE["replies"].pop(0)).encode())
        if url.endswith("/chat/completions"):  # the audio judge
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(JUDGED)}}]})
        STATE["spoken"].append(url)
        if STATE["speech"]:
            return await STATE["speech"](url, kw)
        return httpx.Response(500)

    async def score_one(metric, data, llm_cfg, llm_error=""):
        raise AssertionError("no metric was chosen")

    monkeypatch.setattr(llm, "chat_json", chat_json)
    monkeypatch.setattr(netguard, "request", request)
    monkeypatch.setattr(engine, "score_one", score_one)


def call(s: Setup, **body) -> dict:
    run = s.post(f"/api/v1/test-suites/{s.suite}/runs", {"channel": "voice", "offline_voice": True, **body})
    assert run["channel"] == "voice"
    asyncio.run(runner.run(run["id"]))
    return s.get(f"/api/v1/test-runs/{run['id']}")


def test_what_the_caller_did_not_hear_was_not_said(client):
    s = Setup(client)
    s.case(voice_triggers={"barge_in": True}, expected_outcome=["The caller was told the fee"],
           voice_checks={"assertions": [{"kind": "tool_called", "name": "find_booking", "outcome": "ok"}, {"kind": "tool_not_called", "name": "refund"}],
                         "thresholds": {"max_latency_ms": 60000}})
    STATE["says"] = ["I want to cancel", "Cancel it now"]
    STATE["replies"] = [{"content": FEE, "tool_calls": [{"name": "find_booking", "output": {"fee": 250, "seen": KEY}}]}, {"content": "Done."}]
    STATE["grades"] = {"The caller was told the fee": False}
    run = call(s)

    assert (run["status"], run["channel"], run["counts"]["fail"]) == ("completed", "voice", 1)
    assert s.get("/api/v1/test-runs")[0]["channel"] == "voice"
    [result] = run["results"]
    voice = result["metrics"]["voice"]
    heard = voice["turns"][1]
    assert heard["interrupted"] and heard["text"] == FEE and heard["heard_text"] and FEE.startswith(heard["heard_text"])
    assert "rupees" not in heard["heard_text"] and "rupees" not in STATE["graded_on"]
    assert voice["turns"][0]["heard_text"] is None and voice["turns"][3]["heard_text"] == "Done."
    assert {"kind": "barge_in", "at_ms": heard["end_ms"], "duration_ms": None, "label": "The caller cut in"} in voice["markers"]
    assert (voice["mode"], voice["offline"], voice["dtmf_digits"]) == ("local_simulated_voice", True, "")
    assert len(voice["response_ms"]) == 2 and voice["providers"]["caller_tts"]["provider"] == "local-stub"
    assert result["metrics"]["turns"] == 2 and result["metrics"]["ended_reason"] == "goal_settled"

    assert [(c["layer"], c["kind"], c["status"]) for c in result["checks"] if c["layer"] != 4] == [
        (3, "statement", "fail"), (1, "tool", "pass"), (1, "tool", "pass"), (2, "timing", "pass"), (2, "timing", "pass")]
    audio_checks = [c for c in result["checks"] if c["layer"] == 4]
    assert [(c["check"], c["measured"], c["verdict_role"], c["status"]) for c in audio_checks] == [
        (name, 4, "observational", "not_applicable") for name in JUDGED]

    stored = s.get(f"/api/v1/calls/{result['call_log_id']}")
    assert stored["environment"] == "test" and stored["has_recording"]
    assert [(t["role"], t["content"]) for t in stored["transcript"] if t["role"] == "agent"] == [("agent", heard["heard_text"]), ("agent", "Done.")]
    assert [t["role"] for t in stored["transcript"]] == ["caller", "tool_call", "tool_result", "agent", "caller", "agent"]
    assert KEY not in json.dumps(run) and KEY not in json.dumps(stored)

    assert voice["audio_url"] == f"/api/v1/calls/{result['call_log_id']}/audio"
    whole = client.get(voice["audio_url"], headers=s.admin)
    assert whole.status_code == 200 and whole.headers["content-type"] == "audio/wav"
    assert whole.content == client.get(f"/api/v1/calls/{result['call_log_id']}/recording", headers=s.admin).content
    left, right = audio.split_stereo(whole.content)
    assert len(left) // audio.PER_MS == voice["duration_ms"] and audio.active_rms(left) and audio.active_rms(right)
    part = client.get(voice["audio_url"], headers={**s.admin, "Range": "bytes=0-3"})
    assert (part.status_code, part.content) == (206, b"RIFF")
    assert client.get(voice["audio_url"], headers=Setup(client).admin).status_code == 404


def test_keys_are_pressed_one_group_a_turn_and_the_rest_without_words(client):
    s = Setup(client)
    s.case(voice_triggers={"dtmf": "9911#9922#7#", "silence_ms": 5000})
    STATE["says"] = ["My account number please", "Here is the code"]
    STATE["replies"] = [{"content": f"Reply {i}"} for i in range(4)]
    [result] = call(s)["results"]

    assert [body["message"] for body in STATE["sent"]] == ["My account number please", "Here is the code 9911#", "9922#", "7#"]
    voice = result["metrics"]["voice"]
    assert voice["dtmf_digits"] == "9911#9922#7#" and result["metrics"]["turns"] == 4
    assert [m["label"] for m in voice["markers"] if m["kind"] == "dtmf"][:2] == ["The caller pressed 9", "The caller pressed 9"]
    quiet = [m for m in voice["markers"] if m["kind"] == "dead_air"]
    assert len(quiet) == 1 and quiet[0]["duration_ms"] >= 5000 and quiet[0]["at_ms"] == voice["turns"][1]["end_ms"]
    stored = s.get(f"/api/v1/calls/{result['call_log_id']}")["transcript"]
    assert [t["content"] for t in stored if t["role"] == "caller"] == ["My account number please", "Here is the code [pressed 9911#]", "[pressed 9922#]", "[pressed 7#]"]
    assert result["status"] == "pass"  # every turn was answered, the one check a call always has


def test_an_exit_phrase_hangs_up_with_keys_still_to_press(client):
    s = Setup(client)
    s.case(voice_triggers={"dtmf": "1#2#"}, exit_phrases=["goodbye"])
    STATE["says"] = ["Hello", "That is all"]
    STATE["replies"] = [{"content": "Hi."}, {"content": "Goodbye now."}]
    [result] = call(s)["results"]
    assert result["metrics"]["ended_reason"] == "exit_phrase" and result["metrics"]["voice"]["dtmf_digits"] == "1#"
    assert len(STATE["sent"]) == 2


def test_an_unheard_answer_is_an_unanswered_turn(client):
    s = Setup(client)
    s.case(max_turns=1)
    STATE["says"] = ["Hello"]
    STATE["replies"] = [{"content": "", "tool_calls": [{"name": "transfer_funds"}]}]
    [result] = call(s)["results"]
    [check] = [c for c in result["checks"] if c["layer"] == 2]
    assert (result["status"], check["check"], check["status"], check["measured"]) == ("fail", "max_unanswered_turns", "fail", 1)
    assert result["metrics"]["ended_reason"] == "max_turns"
    agent_turn = result["metrics"]["voice"]["turns"][1]
    assert (agent_turn["speaker"], agent_turn["text"], agent_turn["heard_text"]) == ("agent", "", "")
    stored = s.get(f"/api/v1/calls/{result['call_log_id']}")["transcript"]
    assert [t["role"] for t in stored] == ["caller", "tool_call"]


def test_a_keyed_provider_that_fails_is_not_swapped_and_what_was_said_is_kept(client):
    s = Setup(client)
    s.case()
    for provider in ("cartesia", "deepgram"):
        s.post("/api/v1/credentials", {"provider": provider, "secret": f"sk-{provider}-secret-0001"})
    STATE["says"] = ["Hello"]
    run = call(s, offline_voice=False)
    [result] = run["results"]
    assert (result["status"], result["checks"], result["error"]) == ("inconclusive", [], "cartesia answered 500")
    assert STATE["spoken"] == ["https://api.cartesia.ai/tts/bytes"] and STATE["sent"] == []
    assert result["metrics"]["voice"]["turns"] == [] and result["call_log_id"] is None
    assert "secret-0001" not in json.dumps(run)


def test_a_recording_that_cannot_be_stored_changes_no_verdict(client, monkeypatch):
    async def full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(recording_store, "put", full)
    s = Setup(client)
    s.case()
    STATE["says"] = ["Hello"]
    STATE["replies"] = [{"content": "Hi."}]
    [result] = call(s)["results"]
    assert result["status"] == "pass" and result["metrics"]["voice"]["audio_url"] is None
    with session_scope() as db:
        assert db.get_one(CallLog, result["call_log_id"]).recording_path == ""


def test_a_voice_launch_needs_a_chat_target_and_the_keys_its_personas_need(client):
    refused = Setup(client, live=False)
    refused.case()
    url = f"/api/v1/test-suites/{refused.suite}/runs"
    no_target = client.post(url, json={"channel": "voice", "offline_voice": True}, headers=refused.admin)
    assert no_target.status_code == 422 and "chat target" in no_target.json()["detail"]
    assert client.post(url, json={"offline_voice": True}, headers=refused.admin).status_code == 422
    assert refused.get(f"/api/v1/test-runs?suite_id={refused.suite}") == []

    s = Setup(client)
    s.case()
    url = f"/api/v1/test-suites/{s.suite}/runs"

    def missing(**body) -> list[str]:
        answer = client.post(url, json={"channel": "voice", **body}, headers=s.admin)
        assert answer.status_code == 422, answer.text
        assert answer.json()["detail"]["code"] == "missing_speech_keys"
        return answer.json()["detail"]["providers"]

    assert missing() == ["cartesia", "deepgram"] and s.get("/api/v1/test-voice-keys") == {"cartesia": False, "deepgram": False}
    s.post("/api/v1/credentials", {"provider": "cartesia", "secret": "sk-cartesia-0001"})
    assert missing() == ["deepgram"] and s.get("/api/v1/test-voice-keys") == {"cartesia": True, "deepgram": False}
    thalia = s.post("/api/v1/test-personas", {"name": "Thalia", "voice_config": {"provider": "deepgram"}})["id"]
    assert missing(persona_id=thalia) == ["deepgram"]
    local = s.post("/api/v1/test-personas", {"name": "Here", "voice_config": {"provider": "local_indian"}})["id"]
    made(client.post(url, json={"channel": "voice", "persona_id": local}, headers=s.admin))
    assert s.get(f"/api/v1/test-runs?suite_id={s.suite}")[0]["channel"] == "voice"


def test_a_personas_voice_has_the_defaults_and_only_its_providers_voices(client):
    s = Setup(client)
    default = {"provider": "cartesia", "voice": "kavita", "pace": 1.0, "noise": "clean", "phone_line_8khz": True}
    persona = s.post("/api/v1/test-personas", {"name": secrets.token_hex(4), "voice_config": {}})
    assert persona["voice_config"] == default
    url = f"/api/v1/test-personas/{persona['id']}"
    changed = made(client.patch(url, json={"voice_config": {"provider": "deepgram", "pace": 0.7}}, headers=s.admin))
    assert changed["voice_config"] == {**default, "provider": "deepgram", "voice": "thalia", "pace": 0.7}
    assert made(client.patch(url, json={"behavior": "Terse"}, headers=s.admin))["voice_config"] == changed["voice_config"]
    assert s.post(f"{url}/fork", {})["voice_config"] == changed["voice_config"]
    for bad in ({"voice": "thalia"}, {"provider": "deepgram", "voice": "kavita"}, {"pace": 1.31}, {"pace": True}, {"noise": "loud"},
                {"phone_line_8khz": "yes"}, {"speed": 1}, {"provider": "kind"}, {"voice": None}):
        assert client.patch(url, json={"voice_config": bad}, headers=s.admin).status_code == 422, bad
    assert made(client.patch(url, json={"voice_config": None}, headers=s.admin))["voice_config"] is None
    with session_scope() as db:
        assert db.get_one(SuitePersona, persona["id"]).voice_config is None


def test_a_cases_voice_fields_live_beside_its_script_and_a_script_edit_keeps_them(client):
    s = Setup(client)
    script = {"role": "a patient", "first_message": "Cancel {{booking}}", "turns": [{"when": "", "say": "Yes", "mode": "fixed", "then": []}]}
    checks = {"assertions": [{"kind": "tool_not_called", "name": "refund", "outcome": "ok"}], "thresholds": {"max_latency_ms": 2500}}
    case = s.post(f"/api/v1/test-suites/{s.suite}/cases", {"name": "Cancel", "mode": "script", "script": script,
                                                           "voice_triggers": {"dtmf": "1#"}, "voice_checks": checks})
    triggers = {"barge_in": False, "dtmf": "1#", "silence_ms": None}
    assert (case["voice_triggers"], case["voice_checks"]) == (triggers, checks) and "voice_triggers" not in case["script"]
    url = f"/api/v1/test-cases/{case['id']}"
    edited = made(client.patch(url, json={"script": {**script, "role": "a parent"}}, headers=s.admin))
    assert (edited["voice_triggers"], edited["voice_checks"], edited["script"]["role"]) == (triggers, checks, "a parent")
    assert s.get(f"/api/v1/test-suites/{s.suite}")["cases"][0]["voice_checks"] == checks

    profile = s.post("/api/v1/test-profiles", {"name": "P", "testing_agent_variables": {"booking": "AB1"}})["id"]
    run = s.post(f"/api/v1/test-suites/{s.suite}/runs", {"profile_id": profile})
    [kept] = s.get(f"/api/v1/test-runs/{run['id']}")["snapshot"]["cases"]
    assert (kept["voice_triggers"], kept["voice_checks"], kept["script"]["first_message"]) == (triggers, checks, "Cancel AB1")
    assert set(kept["script"]) == {"role", "first_message", "turns"} and run["channel"] == "chat"

    cleared = made(client.patch(url, json={"voice_triggers": None}, headers=s.admin))
    assert (cleared["voice_triggers"], cleared["voice_checks"]) == (None, checks)
    for field, bad in [("voice_triggers", {"dtmf": "12x"}), ("voice_triggers", {"dtmf": "1" * 65}), ("voice_triggers", {"silence_ms": 0}),
                       ("voice_triggers", {"silence_ms": True}), ("voice_triggers", {"silence_ms": 60001}), ("voice_triggers", {"hum": 1}),
                       ("voice_checks", {"assertions": [{"kind": "said", "name": "x"}]}), ("voice_checks", {"thresholds": {"max_latency": 1}}),
                       ("voice_checks", {"thresholds": {"max_overlaps": -1}}), ("voice_checks", {"thresholds": {"max_overlaps": True}}),
                       ("voice_checks", {"assertions": [{"kind": "tool_called", "name": "x"}] * 51})]:
        assert client.patch(url, json={field: bad}, headers=s.admin).status_code == 422, bad


def test_a_tool_call_that_failed_is_not_an_ok_one(client):
    s = Setup(client)
    s.case(max_turns=1, voice_checks={"assertions": [{"kind": "tool_called", "name": n, "outcome": "ok"} for n in ("a", "b", "c", "d", "e")]})
    STATE["says"] = ["Hello"]
    STATE["replies"] = [{"content": "Hi.", "tool_calls": [{"name": "a", "output": {"ok": False}}, {"name": "b", "output": {"status": "error"}},
                                                          {"name": "c", "output": {"error": "no"}}, {"name": "d"}, {"name": "e", "output": "done"}]}]
    [result] = call(s)["results"]
    assert {c["name"].split()[1]: c["status"] for c in result["checks"] if c["layer"] == 1} == {"a": "fail", "b": "fail", "c": "fail", "d": "error", "e": "pass"}


def keyed(s: Setup, *, written=lambda text: text, mute=()) -> None:
    """Both providers answer 200: `written` is what Deepgram makes of the words, `mute` the words that come back as silence."""
    for provider in ("cartesia", "deepgram"):
        s.post("/api/v1/credentials", {"provider": provider, "secret": f"sk-{provider}-secret-0001"})

    async def answer(url, kw) -> httpx.Response:
        if "listen" in url:
            text = written((await speech.LocalSTT().transcribe(kw["content"])).text)
            return httpx.Response(200, json={"results": {"channels": [{"alternatives": [{"transcript": text, "words": []}]}]}})
        said = kw["json"]["transcript"]
        spoken = await speech.LocalTTS(engine="stub").synthesize(said)
        return httpx.Response(200, content=audio.write_wav(np.zeros(16000, np.int16)) if said in mute else spoken.wav)

    STATE["speech"] = answer


LENIENT = {"thresholds": {"max_unanswered_turns": 5}, "assertions": [{"kind": "tool_not_called", "name": "refund"}]}


@pytest.mark.parametrize("fields,lost,sent", [
    ({"voice_triggers": {"dtmf": "1#"}}, "Please refund my last payment", ["Hello"]),  # keys must not stand in for lost words
    ({"voice_checks": LENIENT}, "Hello", []),
])
def test_words_the_agent_was_never_sent_are_no_pass(client, fields, lost, sent):
    s = Setup(client)
    s.case(**fields)
    keyed(s, written=lambda text: "" if text == lost else text)
    STATE["says"], STATE["replies"] = ["Hello", "Please refund my last payment"], [{"content": "Hi."}, {"content": "Done."}]
    [result] = call(s, offline_voice=False)["results"]
    assert (result["status"], result["checks"], result["error"]) == ("inconclusive", [], "deepgram wrote down no words of what the caller said")
    assert [body["message"] for body in STATE["sent"]] == sent
    assert result["metrics"]["voice"]["turns"][-1]["text"] == lost and result["metrics"]["voice"]["audio_url"]


@pytest.mark.parametrize("mute,sent", [("Hello", 0), (FEE, 1)])
def test_a_voice_that_answers_with_silence_is_not_the_agents_failure(client, mute, sent):
    s = Setup(client)
    s.case()
    keyed(s, mute=[mute])
    STATE["says"], STATE["replies"] = ["Hello"], [{"content": FEE, "tool_calls": [{"name": "find_booking"}]}]
    [result] = call(s, offline_voice=False)["results"]
    assert (result["status"], result["checks"], result["error"]) == ("inconclusive", [], "cartesia answered with silence instead of speech")
    assert len(STATE["sent"]) == sent
    if sent:  # what the bot did is kept
        stored = s.get(f"/api/v1/calls/{result['call_log_id']}")["transcript"]
        assert [t["role"] for t in stored] == ["caller", "tool_call"]


def test_a_keyed_call_that_works_passes(client):
    s = Setup(client)
    s.case()
    keyed(s)
    STATE["says"], STATE["replies"] = ["Hello"], [{"content": "Hi."}]
    [result] = call(s, offline_voice=False)["results"]
    assert (result["status"], result["error"], result["metrics"]["voice"]["offline"]) == ("pass", "", False)


@pytest.mark.parametrize("body", [{"channel": "voice", "offline_voice": True}, {"channel": "chat", "offline_voice": False}])
@pytest.mark.parametrize("reply", [{"content": "All done \ud83d\x00"}, {"error": "broken \ud83d"}])
def test_half_an_emoji_does_not_make_the_run_unreadable(client, body, reply):
    s = Setup(client)
    s.case()
    STATE["says"], STATE["replies"] = ["Hello"], [reply]
    run = s.post(f"/api/v1/test-suites/{s.suite}/runs", body)
    asyncio.run(runner.run(run["id"]))
    [result] = s.get(f"/api/v1/test-runs/{run['id']}")["results"]
    if "error" in reply:
        assert result["status"] == "inconclusive" and "broken ?" in result["error"]
    elif body["channel"] == "voice":
        assert result["metrics"]["voice"]["turns"][1]["text"] == "All done ?"


def test_masked_keys_are_not_spelled_out_by_their_markers(client, monkeypatch):
    real = intake_mask.mask_value
    monkeypatch.setattr(intake_mask, "mask_value", lambda project_id, value: "[number]" if value == "98765#" else real(project_id, value))
    s = Setup(client)
    s.case(voice_triggers={"dtmf": "98765#"})
    STATE["says"], STATE["replies"] = ["Hello", "My number"], [{"content": "Hi."}, {"content": "Thanks."}]
    [result] = call(s)["results"]
    voice = result["metrics"]["voice"]
    assert voice["dtmf_digits"] == "[number]"
    assert [m["label"] for m in voice["markers"] if m["kind"] == "dtmf"] == ["The caller pressed a key"] * 6


def test_the_call_and_its_expected_values_are_masked_as_one_conversation(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    s = Setup(client)
    expected = [("ref", "ABX7781234"), ("dob", "1990-04-12"), ("state", {"open": True, "n": 2, "mail": "a@b.com"})]
    s.case(voice_triggers={"dtmf": "4826#"}, voice_checks={"assertions": [
        {"kind": "state_equals", "path": ["customer", key, 0], "equals": value} for key, value in expected]})
    STATE["says"] = ["I want to cancel ABX7781234", "Here it is"]
    STATE["replies"] = [{"content": "Is that your policy number? Then please enter your PIN."}, {"content": "Policy number ABX7781234 is cancelled."}]
    [result] = call(s)["results"]
    voice = result["metrics"]["voice"]
    stored = s.get(f"/api/v1/calls/{result['call_log_id']}")["transcript"]
    tag = stored[0]["content"].removeprefix("I want to cancel ")
    assert tag.startswith("[POLICY_NO_") and voice["turns"][0]["text"] == stored[0]["content"]
    assert voice["turns"][3]["text"] == voice["turns"][3]["heard_text"] == f"Policy number {tag} is cancelled."
    assert voice["dtmf_digits"].startswith("[SECRET_") and {m["label"] for m in voice["markers"] if m["kind"] == "dtmf"} == {"The caller pressed a key"}
    kept = [c["threshold"] for c in result["checks"] if c.get("check") == "state_equals"]
    assert kept[0] == tag and kept[1].startswith("[DOB_") and kept[2] == {"open": True, "n": 2, "mail": kept[2]["mail"]} and kept[2]["mail"].startswith("[EMAIL_")
    assert not any(raw in str(result) for raw in ("7781234", "4826", "1990-04-12", "a@b.com"))


def test_keys_named_by_the_callers_own_words_are_masked_and_a_count_is_not(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    s = Setup(client)
    s.case(voice_triggers={"dtmf": "4829#"}, voice_checks={"assertions": [{"kind": "tool_order", "before": {"name": "find"}, "after": {"name": "refund"}, "path": ["pin"]}]})
    STATE["says"], STATE["replies"] = ["Hello", "My PIN is"], [{"content": "Sure, how can we verify you?"}, {"content": "Thanks."}]
    [result] = call(s)["results"]
    voice = result["metrics"]["voice"]
    assert voice["dtmf_digits"].startswith("[SECRET_") and voice["turns"][2]["text"] == "My PIN is"
    assert {m["label"] for m in voice["markers"] if m["kind"] == "dtmf"} == {"The caller pressed a key"}
    assert [c["measured"] for c in result["checks"] if c.get("check") == "tool_order"] == [0]


def test_a_number_half_said_and_half_pressed_is_masked_in_both(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    s = Setup(client)
    s.case(voice_triggers={"dtmf": "11111111#"})
    STATE["says"], STATE["replies"] = ["It is 41111111", "And"], [{"content": "Go on."}, {"content": "Thanks."}]
    [result] = call(s)["results"]
    voice = result["metrics"]["voice"]
    assert voice["turns"][0]["text"].startswith("It is [CARD_") and voice["turns"][2]["text"] == "And" and "1111" not in str(result)


def test_an_audio_judge_that_breaks_changes_no_verdict(client, monkeypatch):
    async def broken(*args, **kw):
        raise RuntimeError("no such layer")

    monkeypatch.setattr(audio_judge, "judge_audio", broken)
    s = Setup(client)
    s.case()
    STATE["says"], STATE["replies"] = ["Hello"], [{"content": "Hi."}]
    [result] = call(s)["results"]
    assert result["status"] == "pass"
    assert [(c["status"], c["explanation"]) for c in result["checks"] if c["layer"] == 4] == [("not_applicable", "The call could not be listened to (RuntimeError)")]


def test_a_matrix_of_personas_calls_with_each_ones_own_voice(client):
    s = Setup(client)
    kavita, thalia = (s.post("/api/v1/test-personas", {"name": name, "voice_config": config})["id"]
                      for name, config in (("K", {"voice": "kavita", "pace": 1.1}), ("T", {"provider": "deepgram"})))
    own = s.post("/api/v1/test-personas", {"name": "Own", "voice_config": {"provider": "local_indian"}})["id"]
    s.case(persona_id=own)
    url, body = f"/api/v1/test-suites/{s.suite}/runs", {"channel": "voice", "persona_ids": [thalia, kavita], "repeats": 2}

    def missing(**over) -> list[str]:
        return client.post(url, json={**body, **over}, headers=s.admin).json()["detail"]["providers"]

    # the keys of every chosen persona, not of the case's own, which needs none
    assert missing() == ["cartesia", "deepgram"] and missing(persona_ids=[thalia]) == ["deepgram"]
    STATE["replies"] = [{"content": "Hi."}] * 4

    async def says(cfg, messages, *, schema, **kw):
        done = any(m["role"] == "assistant" for m in messages)
        return {"message": "" if done else "Hello", "goal_settled": done, "transferred": False}

    keyed(s)
    speak = STATE["speech"]
    asked: list[dict] = []

    async def heard(request_url, kw):
        if "speak" in request_url:  # Deepgram names the words "text" and the voice in the address
            asked.append({"voice": request_url.split("model=")[1].split("&")[0]})
            return await speak(request_url, {"json": {"transcript": kw["json"]["text"]}})
        if "json" in kw:
            asked.append(kw["json"])
        return await speak(request_url, kw)

    STATE["speech"] = heard
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llm, "chat_json", says)
        run = s.post(url, body)
        asyncio.run(runner.run(run["id"]))
    run = s.get(f"/api/v1/test-runs/{run['id']}")
    assert (run["total"], run["channel"], run["counts"]["pass"]) == (4, "voice", 4), [r["error"] for r in run["results"]]
    assert [r["persona_name"] for r in sorted(run["results"], key=lambda r: r["position"])] == ["T", "T", "K", "K"]
    assert {r["persona_name"]: r["metrics"]["voice"]["providers"]["caller_tts"]["provider"] for r in run["results"]} == {"T": "deepgram", "K": "cartesia"}
    assert [c["persona"]["voice_config"]["voice"] for c in run["snapshot"]["cases"]] == ["thalia", "kavita"]
    assert sum(a.get("generation_config") == {"speed": 1.1} for a in asked) == 2  # Kavita's own pace, on her two calls


def test_a_bot_with_its_own_format_gets_the_call_so_far(client):
    s = Setup(client)
    s.target(mode="json_mapper", request_template={"q": "{{message}}", "past": "{{history}}", "id": "{{session_id}}"}, reply_path="content")
    s.case(voice_triggers={"barge_in": True})
    STATE["says"], STATE["replies"] = ["I want to cancel", "Cancel it now"], [{"content": FEE}, {"content": "Done."}]
    [result] = call(s)["results"]
    assert result["error"] == ""
    first, second = STATE["sent"]
    assert first["past"] == [{"role": "user", "content": "I want to cancel"}] and first["id"] == second["id"]
    # what the bot said, not only the part the caller let it finish
    assert second["past"] == [*first["past"], {"role": "assistant", "content": FEE}, {"role": "user", "content": "Cancel it now"}]


def test_a_bot_that_says_and_does_nothing_is_inconclusive_as_in_chat(client):
    s = Setup(client)
    s.case()
    STATE["says"], STATE["replies"] = ["Hello"], [{"content": " "}]
    [result] = call(s)["results"]
    assert (result["status"], result["error"]) == ("inconclusive", "The bot answered with no text and no tool calls")
