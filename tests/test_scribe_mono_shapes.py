# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""one real call's two channels mixed to mono gave 3 turns and 80 words (agent 15, one
"caller" turn from 8.4 to 78.8 s with exactly the caller's 52 words, agent 13); the agent's 134 middle words were
missing. Stereo gives 13 alternating turns and 214 words (agent 162, caller 52).

(a) Can our own code drop the agent's words? Each response shape Scribe could plausibly give for that call is turned
into turns here, and every word must come out, on the right side. (c) The observed shape (one sparse turn covering most
of the call) now runs the plain-diarization fallback even though the role shares look fine. ElevenLabs is never called.
"""
import random

import httpx
import pytest
from background import worker  # noqa: F401
from app.integrations import elevenlabs
from conftest import needs_script

AGENT_RUNS = [15, 27, 27, 27, 27, 26, 13]  # 162 words: the 134 between the first and the last turn went missing
CALLER_RUNS = [9, 9, 9, 9, 8, 8]  # 52 words
WORD_S, GAP_S, PAUSE_S = 0.33, 0.05, 0.9


def call_1109(agent="agent", caller="customer", spacing=True) -> list[dict]:
    """Scribe's words for a call shaped like 1109 (85 s), in time order: agent first, 13 alternating turns. Words are
    named a3 (the agent's third word) and c7, so a test can tell whose words came out where."""
    words, t, counts = [], 0.4, {"a": 0, "c": 0}
    runs = [("a", n) for n in AGENT_RUNS]
    for i, n in enumerate(CALLER_RUNS):
        runs.insert(2 * i + 1, ("c", n))
    for k, (side, n) in enumerate(runs):
        speaker = agent if side == "a" else caller
        for j in range(n):
            if j and spacing:
                words.append({"text": " ", "start": round(t, 3), "end": round(t + GAP_S, 3), "type": "spacing", "speaker_id": speaker})
            t += GAP_S if j else 0
            words.append({"text": f"{side}{counts[side]}", "start": round(t, 3), "end": round(t + WORD_S, 3), "type": "word", "speaker_id": speaker})
            counts[side] += 1
            t += WORD_S
        if k + 1 < len(runs):
            if spacing:  # the pause before the other side, labelled with the side that stopped
                words.append({"text": " ", "start": round(t, 3), "end": round(t + PAUSE_S, 3), "type": "spacing", "speaker_id": speaker})
            t += PAUSE_S
    return words


def kept(turns) -> dict:
    """Words out, per role, in order."""
    out = {"agent": [], "caller": []}
    for t in turns:
        out[t["role"]] += t["content"].split()
    return out


ALL_AGENT = [f"a{i}" for i in range(162)]
ALL_CALLER = [f"c{i}" for i in range(52)]


def assert_every_word_kept(turns, sides_right=True):
    out = kept(turns)
    assert len(out["agent"]) + len(out["caller"]) == 214
    if sides_right:
        assert out == {"agent": ALL_AGENT, "caller": ALL_CALLER}
    starts = [t["start_time"] for t in turns]
    assert starts == sorted(starts)  # in time order


def test_the_clean_response_keeps_every_word():
    turns = elevenlabs.scribe_turns({"words": call_1109()})
    assert len(turns) == 13
    assert_every_word_kept(turns)


def test_a_response_listed_by_speaker_comes_out_in_time_order():
    words = call_1109()
    by_speaker = [w for w in words if w["speaker_id"] == "agent"] + [w for w in words if w["speaker_id"] == "customer"]
    turns = elevenlabs.scribe_turns({"words": by_speaker})
    assert len(turns) == 13
    assert_every_word_kept(turns)


def test_a_shuffled_response_comes_out_in_time_order():
    words = call_1109()
    random.Random(1109).shuffle(words)
    turns = elevenlabs.scribe_turns({"words": words})
    assert_every_word_kept(turns)


def test_overlapping_timestamps_keep_every_word():
    words = call_1109()
    for w in words:  # every caller word starts 0.6 s early, over the end of the agent's turn
        if w["speaker_id"] == "customer":
            w["start"], w["end"] = round(w["start"] - 0.6, 3), round(w["end"] - 0.6, 3)
    turns = elevenlabs.scribe_turns({"words": words})
    out = kept(turns)
    assert sorted(out["agent"]) == sorted(ALL_AGENT) and sorted(out["caller"]) == sorted(ALL_CALLER)


def test_words_with_no_speaker_stay_with_the_speaker_around_them():
    words = call_1109()
    for i, w in enumerate(words):
        if w["type"] == "word" and i % 7 == 0:
            w.pop("speaker_id")
        elif i % 11 == 0:
            w["speaker_id"] = None
    turns = elevenlabs.scribe_turns({"words": words})
    assert len(turns) == 13
    assert_every_word_kept(turns)


def test_audio_events_and_spacing_with_speaker_ids_drop_no_word():
    words = call_1109()
    events = [{"text": "(laughs)", "start": w["start"], "end": w["end"], "type": "audio_event", "speaker_id": "customer"}
              for w in words[::9]]
    turns = elevenlabs.scribe_turns({"words": sorted(words + events, key=lambda w: w["start"])})
    assert_every_word_kept(turns)


def test_diarization_labels_instead_of_roles_keep_every_word():
    turns = elevenlabs.scribe_turns({"words": call_1109(agent="speaker_0", caller="speaker_1")})
    assert len(turns) == 13
    assert_every_word_kept(turns)


def test_a_mix_of_role_and_diarization_labels_keeps_every_word():
    words = call_1109()
    for w in words:  # some of the agent's turns labelled speaker_0, as a partial role detection could
        if w["speaker_id"] == "agent" and 20 <= w["start"] < 50:
            w["speaker_id"] = "speaker_0"
    turns = elevenlabs.scribe_turns({"words": words})
    assert sum(len(t["content"].split()) for t in turns) == 214


def test_no_spacing_tokens_keep_every_word():
    turns = elevenlabs.scribe_turns({"words": call_1109(spacing=False)})
    assert len(turns) == 13
    assert_every_word_kept(turns)


def test_short_agent_backchannels_are_the_only_words_folding_drops():
    """Folding drops a turn of at most 2 words inside the other side's turn: it can never remove a 27-word turn."""
    words = call_1109()
    turns = elevenlabs._group(words, lambda w: w.get("speaker_id") or "")
    assert elevenlabs._fold_interjections([dict(t) for t in turns]) == turns


# the observed shape

def observed() -> dict:
    """What production showed: the agent's first and last turns, and the caller's 52 words at their real times with
    the agent's 134 middle words missing (one sparse "caller" turn from 8.4 to 78.8 s)."""
    words = call_1109()
    middle = {f"a{i}" for i in range(15, 149)}
    return {"words": [w for w in words if w["text"] not in middle and not (w["type"] == "spacing" and 8.0 < w["start"] < 79.0
                                                                            and w["speaker_id"] == "agent")]}


def test_the_observed_shape_is_what_production_showed():
    turns = elevenlabs.scribe_turns(observed())
    assert [(t["role"], len(t["content"].split())) for t in turns] == [("agent", 15), ("caller", 52), ("agent", 13)]
    assert not elevenlabs.roles_collapsed(observed())  # the role shares look fine: 28 of 80 words are the agent's


def test_the_observed_shape_counts_as_a_collapse():
    assert elevenlabs.collapse_reason(observed()) == "sparse_turn"
    assert elevenlabs.collapse_reason({"words": call_1109()}) == ""


def _monologue(seconds=60.0, replies=4) -> dict:
    """An agent reading a disclosure at normal speed (150 words a minute) with a short reply or two."""
    words, t = [], 0.0
    for i in range(int(seconds / 0.4)):
        words.append({"text": f"a{i}", "start": round(t, 2), "end": round(t + 0.35, 2), "type": "word", "speaker_id": "agent"})
        t += 0.4
    for r in range(replies):
        t += 1.0
        words.append({"text": "okay", "start": round(t, 2), "end": round(t + 0.3, 2), "type": "word", "speaker_id": "customer"})
        t += 1.0
    return {"words": words}


def test_an_agent_monologue_at_normal_speed_is_not_a_collapse():
    assert elevenlabs.collapse_reason(_monologue()) == ""


def test_a_short_call_is_never_judged_by_its_shape():
    short = {"words": [w for w in observed()["words"] if w["start"] < 30]}
    assert elevenlabs.collapse_reason(short) in ("", "roles")


class FakeScribe:
    def __init__(self, roles: dict, plain: dict):
        self.roles, self.plain, self.forms = roles, plain, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = request.content.decode("latin-1")
        self.forms.append("detect_speaker_roles" in body)
        return httpx.Response(200, json=self.roles if "detect_speaker_roles" in body else self.plain)


@pytest.fixture()
def scribe(monkeypatch):
    def install(fake):
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
        monkeypatch.setattr(elevenlabs, "http", lambda: client)
        return fake
    return install


async def test_the_observed_shape_is_replaced_when_plain_diarization_hears_the_agent(scribe):
    fake = scribe(FakeScribe(observed(), {"words": call_1109(agent="speaker_0", caller="speaker_1")}))
    debug: dict = {}
    turns = await elevenlabs.speech_to_text("sk_test", b"audio", "call.wav", debug=debug)
    assert fake.forms == [True, False]
    assert len(turns) == 13
    assert_every_word_kept(turns)
    assert debug["fallback"] == {"reason": "sparse_turn", "used": True}


async def test_the_observed_shape_stands_when_plain_diarization_hears_no_more(scribe):
    plain = {"words": [{**w, "speaker_id": "speaker_1" if w["speaker_id"] == "customer" else "speaker_0"} for w in observed()["words"]]}
    scribe(FakeScribe(observed(), plain))
    debug: dict = {}
    turns = await elevenlabs.speech_to_text("sk_test", b"audio", "call.wav", debug=debug)
    assert [(t["role"], len(t["content"].split())) for t in turns] == [("agent", 15), ("caller", 52), ("agent", 13)]
    assert debug["fallback"] == {"reason": "sparse_turn", "used": False}


async def test_a_monologue_makes_no_second_request(scribe):
    fake = scribe(FakeScribe(_monologue(), {}))
    await elevenlabs.speech_to_text("sk_test", b"audio", "call.wav")
    assert fake.forms == [True]


# the stored summary

async def test_the_debug_summary_counts_words_and_holds_no_text(scribe):
    scribe(FakeScribe(observed(), {"words": call_1109(agent="speaker_0", caller="speaker_1")}))
    debug: dict = {}
    await elevenlabs.speech_to_text("sk_test", b"audio", "call.wav", debug=debug)
    first, second = debug["requests"]
    assert first["settings"]["detect_speaker_roles"] == "true" and "detect_speaker_roles" not in second["settings"]
    assert first["words"] == 80 and first["by_speaker"] == {"agent": 28, "customer": 52} and first["no_speaker"] == 0
    caller = [w for w in observed()["words"] if w["type"] == "word" and w["speaker_id"] == "customer"]
    assert first["span"]["customer"] == [caller[0]["start"], caller[-1]["end"]]
    assert second["words"] == 214 and second["by_speaker"] == {"speaker_0": 162, "speaker_1": 52}
    assert debug["out"] == {"turns": 13, "agent_words": 162, "caller_words": 52}
    text = repr(debug)
    assert "a17" not in text and "c3" not in text  # counts and timings only, no transcript


def test_a_mono_upload_keeps_the_summary_in_its_metadata(scribe, monkeypatch):
    import secrets
    import time

    from app.main import app
    from app.services import recording as recording_service
    from app import stack
    from conftest import sign_in
    from fastapi.testclient import TestClient
    from real_audio import wav

    scribe(FakeScribe(observed(), {"words": call_1109(agent="speaker_0", caller="speaker_1")}))
    monkeypatch.setattr(recording_service, "_can_transcribe", lambda db, pid: True)
    monkeypatch.setattr(stack, "get_secret", lambda *a, **k: type("S", (), {"value": "sk_test"})())
    with TestClient(app) as client:
        sign_in(client, f"stt debug {secrets.token_hex(3)}")
        made = client.post("/api/v1/calls/add", data={"evaluate": "false"}, files={"file": ("call.wav", wav(), "audio/wav")}).json()
        for _ in range(100):
            call = client.get(f"/api/v1/calls/{made['id']}").json()
            if call["status"] != "transcribing":
                break
            time.sleep(0.05)
    assert call["status"] == "stored", call["error"]
    debug = call["metadata"]["stt_debug"]
    assert debug["fallback"] == {"reason": "sparse_turn", "used": True}
    assert [r["words"] for r in debug["requests"]] == [80, 214] and debug["out"]["turns"] == 13
    assert "a17" not in repr(debug)


@needs_script("scribe_mono_probe.py")
def test_the_probe_dry_run_makes_no_request(monkeypatch):
    import asyncio
    import importlib.util
    from pathlib import Path

    from app import recording_store
    from app.db import session_scope
    from app.models import CallLog, Project
    from real_audio import wav

    def no_network():
        raise AssertionError("the dry run must not call ElevenLabs")

    monkeypatch.setattr(elevenlabs, "http", no_network)
    spec = importlib.util.spec_from_file_location("scribe_mono_probe", Path(__file__).resolve().parents[1] / "scripts" / "scribe_mono_probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    with session_scope() as db:
        project = Project(name="probe")
        db.add(project)
        db.flush()
        call = CallLog(project_id=project.id, source="api", external_id="probe-1", transcript=[])
        db.add(call)
        db.flush()
        call.recording_path = recording_store.get_store().put(project.id, call.id, wav())
        cid = call.id
    plan = asyncio.run(probe.plan(cid))
    assert plan["audio_problem"] == "" and plan["elevenlabs_key"] is False
    assert set(plan["requests"]) == {"current", "no_roles", "no_diarize"}
    assert plan["requests"]["current"]["detect_speaker_roles"] == "true" and "diarize" not in plan["requests"]["no_diarize"]


# review: normal calls that
# have long silences must not pay for a second request; only the reported "missing middle" shape does

def _say(words, speaker, text_or_n, start, rate=0.38):
    """Append a run of words (n words, or the words of a text) from `start`; returns where it ends."""
    tokens = text_or_n.split() if isinstance(text_or_n, str) else [f"{speaker[0]}{len(words)}_{i}" for i in range(text_or_n)]
    t = start
    for token in tokens:
        words.append({"text": token, "start": round(t, 2), "end": round(t + rate - 0.05, 2), "type": "word", "speaker_id": speaker})
        t += rate
    return t


def shape(*parts) -> dict:
    """parts: (speaker, words or text, seconds of silence before it)."""
    words, t = [], 0.5
    for speaker, what, before in parts:
        t = _say(words, speaker, what, t + before)
    return {"words": words}


A, C = "agent", "customer"
NOT_A_COLLAPSE = {
    "three_minute_hold": shape((A, 20, 0), (C, 12, 0.8), (A, "Please hold while I check that for you.", 0.8),
                               (A, "Thank you for holding, I have your details now.", 180), (A, 15, 0.3), (C, 8, 0.8), (A, 10, 0.8)),
    "transfer_hold": shape((A, 18, 0), (C, 10, 0.8), (A, "Let me transfer you to the cards team.", 0.8),
                           (A, "Hello, this is the cards team, how can I help?", 60), (C, 14, 0.8), (A, 20, 0.8)),
    # (under 40 words: a longer one-sided call is the older "roles" collapse, one side essentially absent)
    "silent_caller": shape((A, 8, 0), *[(A, "Hello, are you there?", 6) for _ in range(6)], (A, "I will end the call now.", 4)),
    "silent_caller_after_hello": shape((C, "Hello?", 0), (A, 8, 1), *[(A, "Are you there?", 6) for _ in range(6)],
                                       (A, "I will end the call now.", 4)),
    "two_tool_waits": shape((A, 15, 0), (C, 12, 0.8), (A, "Let me look that up.", 0.8), (A, "Still checking, one moment.", 20),
                            (A, "I found your order, it ships tomorrow.", 20), (C, 8, 0.8), (A, 10, 0.8)),
    "voicemail_pause": shape((A, 25, 0), (A, "Please call us back at your convenience, thank you.", 30), (C, 4, 0.8), (A, 6, 0.8)),
}


@pytest.mark.parametrize("name", sorted(NOT_A_COLLAPSE))
def test_long_silences_in_normal_calls_are_not_a_collapse(name):
    assert elevenlabs.collapse_reason(NOT_A_COLLAPSE[name]) == "", name


def reported_1109(stray_at=()) -> dict:
    """Agent 15 words, one caller turn of 52 words over 8.4-78.8 s with 5 silences where the agent spoke, agent 13;
    plus a stray agent word at each of `stray_at` seconds (inside those silences)."""
    words, t = [], 0.5
    t = _say(words, A, 15, t)
    t = 8.4
    for i, n in enumerate([9, 9, 9, 9, 8, 8]):
        t = _say(words, C, n, t) + (9.5 if i < 5 else 0)
    words[-1]["end"] = 78.8
    _say(words, A, 13, 80.0)
    for at in stray_at:
        _say(words, A, "right", at)
    return {"words": sorted(words, key=lambda w: w["start"])}


@pytest.mark.parametrize("stray_at", [(20.0,), (20.0, 60.0), (20.0, 20.5)])
def test_the_1109_shape_with_stray_agent_words_is_still_a_collapse(stray_at):
    result = reported_1109(stray_at)
    assert any(16 < w["start"] < 70 and w["speaker_id"] == A for w in result["words"])
    assert elevenlabs.collapse_reason(result) == "sparse_turn"


# the re-verifier's normal shapes with short, regular silences: a second request is not wanted on these
def _repeat(speaker, text, times, every):
    return [(speaker, text, every if i else 0.8) for i in range(times)]


SHORT_SILENCES = {
    "card_digits": shape((A, 20, 0), (C, 6, 0.8), (A, "Please read me the card number.", 0.8),
                         *[(C, d, 2.2) for d in "four one seven two nine nine three one four four zero two six one five eight".split()],
                         (A, 15, 0.8), (C, 5, 0.8)),
    "hello_six_times": shape((A, 20, 0), *_repeat(C, "hello?", 6, 5.0), (A, 15, 0.8), (C, 4, 0.8), (A, 10, 0.8)),
    "are_you_there": shape((C, 10, 0), *_repeat(A, "are you there?", 5, 5.0), (C, "yes sorry I am here", 0.8), (A, 20, 0.8)),
}


@pytest.mark.parametrize("name", sorted(SHORT_SILENCES))
def test_short_regular_silences_are_not_a_collapse(name):
    assert elevenlabs.collapse_reason(SHORT_SILENCES[name]) == "", name


def test_the_reported_1109_shape_is_a_collapse():
    """Agent 15 words, one caller turn of 52 words over 8.4-78.8 s with 5 silences where the agent spoke, agent 13."""
    words, t = [], 0.5
    t = _say(words, A, 15, t)
    t = 8.4
    for i, n in enumerate([9, 9, 9, 9, 8, 8]):
        t = _say(words, C, n, t) + (9.5 if i < 5 else 0)
    words[-1]["end"] = 78.8
    _say(words, A, 13, 80.0)
    result = {"words": words}
    caller = [w for w in words if w["speaker_id"] == C]
    assert caller[0]["start"] == 8.4 and caller[-1]["end"] == 78.8 and len(caller) == 52
    turns = elevenlabs.scribe_turns(result)
    assert [(t["role"], len(t["content"].split())) for t in turns] == [("agent", 15), ("caller", 52), ("agent", 13)]
    assert elevenlabs.collapse_reason(result) == "sparse_turn"
