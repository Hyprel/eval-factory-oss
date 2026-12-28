# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Stereo recordings: agent on one channel, caller on the other.

Each channel is transcribed on its own (Scribe's multichannel mode), labelled by channel and merged by time. Mono
recordings keep the diarized single request. ElevenLabs is never called: its HTTP client is a MockTransport.
"""
import io
import json
import math
import struct
import time
import wave

import httpx
import pytest
from background import worker  # noqa: F401
from app.services import recording as recording_service
from app import stack
from app import audio_channels
from app.integrations import elevenlabs
from app.latency import latency_stats
from app.main import app
from conftest import sign_in
from fastapi.testclient import TestClient


def tone(freq: float, seconds: float, rate: int = 8000) -> list[int]:
    return [int(8000 * math.sin(2 * math.pi * freq * i / rate)) for i in range(int(seconds * rate))]


def make_wav(channels: list[list[int]], rate: int = 8000) -> bytes:
    """A 16-bit PCM WAV with one list of samples per channel (stdlib wave)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(struct.pack("<" + "h" * len(channels), *s) for s in zip(*channels))
        w.writeframes(frames)
    return buf.getvalue()


SILENCE = [0] * 8000
AGENT_LEFT = make_wav([tone(440, 1.0) + SILENCE, SILENCE + tone(660, 1.0)])  # left speaks first, then right
MONO = make_wav([tone(440, 2.0)])
SAME_BOTH = make_wav([tone(440, 2.0), tone(440, 2.0)])  # "stereo" file whose channels carry the same mix


def extensible_wav(channels: int) -> bytes:
    """WAVE_FORMAT_EXTENSIBLE header (as many telephony exports use) with a little silent data."""
    fmt = struct.pack("<HHIIHH", 0xFFFE, channels, 8000, 8000 * 2 * channels, 2 * channels, 16)
    fmt += struct.pack("<HHI", 22, 16, 0) + b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    data = bytes(2 * channels * 100)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def mp3(mode: int) -> bytes:
    """An ID3 tag and one MPEG-1 Layer III frame header; mode 3 is mono, 0-2 are two-channel."""
    header = bytes([0xFF, 0xFB, 0x90, (mode << 6) | 0x04])
    return b"ID3\x04\x00\x00\x00\x00\x00\x00" + header + bytes(413)


def flac(channels: int) -> bytes:
    info = bytearray(34)
    # bits 80-99 sample rate (8000), 100-102 channels-1, 103-107 bits-1
    packed = (8000 << 12) | ((channels - 1) << 9) | (15 << 4)
    info[10:14] = packed.to_bytes(4, "big")
    return b"fLaC" + bytes([0x80, 0, 0, 34]) + bytes(info)


def ogg(codec: bytes, channels: int) -> bytes:
    page = b"OggS" + bytes(23) + b"\x01" + b"\x1e"
    if codec == b"opus":
        return page + b"OpusHead" + bytes([1, channels]) + bytes(20)
    return page + b"\x01vorbis" + bytes(4) + bytes([channels]) + bytes(20)


@pytest.mark.parametrize("data,expected", [
    (MONO, 1),
    (AGENT_LEFT, 2),
    (SAME_BOTH, 1),  # both channels identical: really mono, so it keeps the diarized path
    (extensible_wav(2), 1),  # two silent channels are identical too
    (mp3(3), 1), (mp3(0), 2), (mp3(1), 2), (mp3(2), 2),
    (flac(1), 1), (flac(2), 2),
    (ogg(b"opus", 2), 2), (ogg(b"opus", 1), 1), (ogg(b"vorbis", 2), 2),
    (b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(64), 0),  # a broken header: unknown
    (b"\x00\x00\x00\x20ftypM4A " + bytes(64), 0),  # M4A: not read, unknown
    (b"", 0),
])
def test_distinct_channels(data, expected):
    assert audio_channels.distinct_channels(data) == expected


def test_extensible_wav_with_different_channels_is_stereo():
    data = bytearray(extensible_wav(2))
    data[-4:] = b"\x10\x00\x00\x00"  # last frame: left 16, right 0
    assert audio_channels.distinct_channels(bytes(data)) == 2


def test_the_identical_channel_check_reads_a_bounded_sample():
    """An 80 MB upload must not be copied whole to compare its channels: a few windows across the file are enough."""
    import tracemalloc

    frames = 10_000_000  # 40 MB of 16-bit stereo
    header = make_wav([[0], [0]])[:-4]
    header = header[:4] + struct.pack("<I", 36 + frames * 4) + header[8:40] + struct.pack("<I", frames * 4)
    same = header + bytes(frames * 4)
    differ = bytearray(same)
    for at in range(len(header), len(differ), 4 * 4099):  # every 4099th frame: left 1, right 0
        differ[at] = 1
    tracemalloc.start()
    try:
        assert audio_channels.distinct_channels(same) == 1
        assert audio_channels.distinct_channels(bytes(differ)) == 2
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak - len(differ) < 8 * 1024 * 1024  # the bytes(differ) copy aside, only small windows


def w(text, start, end, ch, kind="word"):
    return {"text": text, "start": start, "end": end, "type": kind, "speaker_id": "speaker_0", "channel_index": ch}


SEPARATE = {"transcripts": [
    {"channel_index": 0, "words": [
        w("Hello,", 0.1, 0.5, 0), w(" ", 0.5, 0.6, 0, "spacing"), w("Acme.", 0.6, 1.0, 0),
        w(" ", 1.0, 3.0, 0, "spacing"), w("Sure.", 3.0, 3.4, 0),
    ]},
    {"channel_index": 1, "words": [
        w("Hi,", 1.5, 1.8, 1), w(" ", 1.8, 1.9, 1, "spacing"), w("help?", 1.9, 2.6, 1),
        w("(cough)", 2.7, 2.8, 1, "audio_event"),
    ]},
]}


def test_channels_become_agent_and_caller_turns_merged_by_time():
    turns, agent, source = elevenlabs.channel_turns(SEPARATE, agent_channel=0)
    assert agent == 0 and source == "user"
    assert turns == [
        {"role": "agent", "content": "Hello, Acme.", "start_time": 0.1, "end_time": 1.0},
        {"role": "caller", "content": "Hi, help?", "start_time": 1.5, "end_time": 2.6},
        {"role": "agent", "content": "Sure.", "start_time": 3.0, "end_time": 3.4},
    ]


def test_the_upload_can_say_the_agent_is_on_the_right():
    turns, agent, _ = elevenlabs.channel_turns(SEPARATE, agent_channel=1)
    assert agent == 1 and [t["role"] for t in turns] == ["caller", "agent", "caller"]


def test_auto_takes_the_side_that_speaks_first_as_the_agent():
    late_left = {"transcripts": [
        {"channel_index": 0, "words": [w("Hi.", 2.0, 2.4, 0)]},
        {"channel_index": 1, "words": [w("Thanks", 0.2, 0.6, 1), w(" ", 0.6, 0.7, 1, "spacing"), w("for calling.", 0.7, 1.5, 1)]},
    ]}
    turns, agent, source = elevenlabs.channel_turns(late_left, agent_channel=None)
    assert agent == 1 and source == "auto:speaks_first"
    assert turns == [
        {"role": "agent", "content": "Thanks for calling.", "start_time": 0.2, "end_time": 1.5},
        {"role": "caller", "content": "Hi.", "start_time": 2.0, "end_time": 2.4},
    ]


def test_combined_style_words_carry_their_channel():
    combined = {"words": [w("Hello.", 0.0, 0.5, 0), w("Hi.", 1.2, 1.5, 1), w("Bye.", 2.2, 2.5, 0)]}
    turns, _, _ = elevenlabs.channel_turns(combined, agent_channel=0)
    assert [(t["role"], t["content"]) for t in turns] == [("agent", "Hello."), ("caller", "Hi."), ("agent", "Bye.")]


def said(text: str, start: float, ch: int, step: float = 0.3) -> list[dict]:
    """Words of one stretch of speech on channel `ch`, `step` seconds each, with spacing between them."""
    out, t = [], start
    for i, token in enumerate(text.split()):
        if i:
            out.append(w(" ", t, t, ch, "spacing"))
        out.append(w(token, t, t + step - 0.05, ch))
        t += step
    return out


def channels(*words: list[dict]) -> dict:
    flat = [x for chunk in words for x in chunk]
    return {"transcripts": [{"channel_index": c, "words": [x for x in flat if x["channel_index"] == c]} for c in (0, 1)]}


OUTBOUND = channels(  # the callee (left) answers "Hello?" first; the agent (right) does the talking
    said("Hello?", 0.0, 0),
    said("Hi, this is Sam from Acme calling about the parcel you ordered last week.", 1.0, 1),
    said("Oh, okay.", 5.0, 0),
    said("It is arriving tomorrow between nine and twelve, will someone be home to sign for it?", 6.2, 1),
    said("Yes, I will.", 11.0, 0),
    said("Great, thank you, have a good day.", 12.5, 1),
)


def test_auto_does_not_take_an_outbound_callee_saying_hello_for_the_agent():
    turns, agent, source = elevenlabs.channel_turns(OUTBOUND, agent_channel=None)
    assert (agent, source) == (1, "auto:bare_greeting")
    assert [t["role"] for t in turns] == ["caller", "agent", "caller", "agent", "caller", "agent"]


@pytest.mark.parametrize("first,reply,expected", [
    # inbound: the agent greets first at length
    ("Thank you for calling Acme, how can I help?", "Hi, my parcel has not arrived yet.", (0, "auto:speaks_first")),
    # outbound: the callee answers with a bare greeting, the agent then speaks at length
    ("Hello?", "Hi, this is Sam calling from Acme.", (1, "auto:bare_greeting")),
    ("Haan ji.", "Namaste, main Acme se Priya bol rahi hoon.", (1, "auto:bare_greeting")),
    ("Yes, speaking.", "Hi, this is Sam calling from Acme.", (1, "auto:bare_greeting")),
    # a terse agent against a verbose caller: still the first speaker
    ("Acme support.", "Hi, I have been waiting three weeks for a refund and nobody has called me back about it.", (0, "auto:speaks_first")),
    # both short: nothing to go on beyond who spoke first
    ("Hello?", "Hi there.", (0, "auto:speaks_first")),
])
def test_auto_agent_rule(first, reply, expected):
    call = channels(said(first, 0.0, 0), said(reply, 3.0, 1), said("Okay, let me check that for you now.", 9.0, 0))
    _, agent, source = elevenlabs.channel_turns(call, agent_channel=None)
    assert (agent, source) == expected


# a backchannel ("mm-hm") from the caller while the agent is still talking, then a real exchange
BACKCHANNEL = channels(
    said("Your order shipped on Monday and", 0.0, 0),  # agent 0.0-1.75
    said("mm-hm", 1.9, 1),                              # caller 1.9-2.15, while the agent pauses for breath
    said("should arrive by Thursday.", 2.3, 0),         # agent goes on 0.15 s later: 2.3-3.45
    said("Can I change the address?", 3.95, 1),         # caller's real turn: 3.95-5.4
    said("Yes, I can update it now.", 5.9, 0),          # agent answers 0.5 s later
)


def test_a_backchannel_does_not_split_the_other_sides_turn():
    turns, _, _ = elevenlabs.channel_turns(BACKCHANNEL, agent_channel=0)
    assert [(t["role"], t["content"]) for t in turns] == [
        ("agent", "Your order shipped on Monday and should arrive by Thursday."),
        ("caller", "Can I change the address?"),
        ("agent", "Yes, I can update it now."),
    ]
    assert turns[0]["start_time"] == 0.0 and turns[0]["end_time"] == pytest.approx(3.45)
    assert all("interjection" not in t for t in turns)
    starts = [t["start_time"] for t in turns]
    assert starts == sorted(starts)


def test_latency_counts_only_real_turn_changes():
    turns, _, _ = elevenlabs.channel_turns(BACKCHANNEL, agent_channel=0)
    assert latency_stats(turns)["turn_ms"] == [500]


def test_a_short_answer_followed_by_a_pause_is_a_real_turn():
    answer = channels(said("Shall I book it for Friday?", 0.0, 0), said("Yes please.", 2.0, 1), said("Done, it is booked.", 3.2, 0))
    turns, _, _ = elevenlabs.channel_turns(answer, agent_channel=0)
    assert [t["role"] for t in turns] == ["agent", "caller", "agent"]
    assert latency_stats(turns)["turn_ms"] == [650]


def test_comparing_long_channels_stays_fast():
    many = [w("yes", i * 0.1, i * 0.1 + 0.05, c) for c in (0, 1) for i in range(8000)]
    started = time.perf_counter()
    assert elevenlabs._same_words(sorted(many, key=lambda x: x["start"])) is True
    assert time.perf_counter() - started < 0.5


class FakeScribe:
    """Answers /v1/speech-to-text: multichannel requests with `stereo`, others with `mono`; records each form."""

    def __init__(self, stereo: dict, mono: dict | None = None):
        self.stereo, self.mono, self.forms = stereo, mono or {"words": []}, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/speech-to-text"
        boundary = request.headers["content-type"].split("boundary=", 1)[1]
        body = request.content.decode("latin-1")
        form = {}
        for part in body.split("--" + boundary)[1:]:
            if 'name="' in part and "filename=" not in part:
                name = part.split('name="', 1)[1].split('"', 1)[0]
                form[name] = part.split("\r\n\r\n", 1)[1].removesuffix("\r\n")
        self.forms.append(form)
        return httpx.Response(200, json=self.stereo if form.get("use_multi_channel") == "true" else self.mono)


@pytest.fixture()
def scribe(monkeypatch):
    def install(fake: FakeScribe) -> FakeScribe:
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
        monkeypatch.setattr(elevenlabs, "http", lambda: client)
        return fake
    return install


async def test_stereo_request_uses_multichannel_without_diarization(scribe):
    fake = scribe(FakeScribe(SEPARATE))
    turns, agent, source = await elevenlabs.speech_to_text_stereo("sk_test", AGENT_LEFT, "call.wav", agent_channel=None)
    assert agent == 0 and source == "auto:speaks_first" and [t["role"] for t in turns] == ["agent", "caller", "agent"]
    (form,) = fake.forms
    assert form["use_multi_channel"] == "true" and "diarize" not in form and "detect_speaker_roles" not in form


async def test_mono_request_is_diarized_for_two_speakers(scribe):
    fake = scribe(FakeScribe({}, {"words": [{"text": "Hi", "start": 0.0, "end": 0.4, "speaker_id": "agent", "type": "word"}]}))
    turns = await elevenlabs.speech_to_text("sk_test", MONO, "call.wav")
    assert turns == [{"role": "agent", "content": "Hi", "start_time": 0.0, "end_time": 0.4}]
    assert fake.forms == [{"model_id": "scribe_v3", "diarize": "true", "num_speakers": "2",
                           "timestamps_granularity": "word", "detect_speaker_roles": "true"}]


async def test_two_channels_saying_the_same_thing_fall_back_to_mono(scribe):
    same = [w("Hello,", 0.1, 0.5, 0), w(" ", 0.5, 0.6, 0, "spacing"), w("Acme.", 0.6, 1.0, 0), w("Hi", 1.5, 1.8, 0)]
    dup = {"transcripts": [{"channel_index": 0, "words": same}, {"channel_index": 1, "words": [{**x, "channel_index": 1} for x in same]}]}
    scribe(FakeScribe(dup))
    assert await elevenlabs.speech_to_text_stereo("sk_test", AGENT_LEFT, "call.mp3", agent_channel=None) is None


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(recording_service, "_can_transcribe", lambda db, pid: True)
    monkeypatch.setattr(stack, "get_secret", lambda *a, **k: type("S", (), {"value": "sk_test"})())
    with TestClient(app) as c:
        sign_in(c, "Stereo uploads")
        yield c


def wait(client, cid: int) -> dict:
    for _ in range(100):
        call = client.get(f"/api/v1/calls/{cid}").json()
        if call["status"] != "transcribing":
            return call
        time.sleep(0.05)
    raise AssertionError("still transcribing")


MONO_REPLY = {"words": [
    {"text": "Hello.", "start": 0.0, "end": 0.5, "speaker_id": "agent", "type": "word"},
    {"text": "Hi.", "start": 0.8, "end": 1.1, "speaker_id": "customer", "type": "word"},
]}


def test_stereo_upload_is_transcribed_per_channel(client, scribe):
    fake = scribe(FakeScribe(SEPARATE, MONO_REPLY))
    made = client.post("/api/v1/calls/add", data={"evaluate": "false"}, files={"file": ("call.wav", AGENT_LEFT, "audio/wav")}).json()
    call = wait(client, made["id"])
    assert call["status"] == "stored", call["error"]
    assert [(t["role"], t["content"]) for t in call["transcript"]] == [("agent", "Hello, Acme."), ("caller", "Hi, help?"), ("agent", "Sure.")]
    assert all(t["end_time"] > t["start_time"] for t in call["transcript"])
    assert call["metadata"]["agent_channel"] == "left" and call["metadata"]["agent_channel_source"] == "auto:speaks_first"
    assert [f.get("use_multi_channel") for f in fake.forms] == ["true"]


def test_stereo_upload_with_the_agent_on_the_right(client, scribe):
    scribe(FakeScribe(SEPARATE, MONO_REPLY))
    made = client.post("/api/v1/calls/add", data={"evaluate": "false", "agent_channel": "right", "metadata": json.dumps({"intent": "billing"})},
                       files={"file": ("call.wav", AGENT_LEFT, "audio/wav")}).json()
    call = wait(client, made["id"])
    assert [t["role"] for t in call["transcript"]] == ["caller", "agent", "caller"]
    assert call["metadata"] == {"intent": "billing", "agent_channel": "right", "agent_channel_source": "user", "recording_source": "upload"}


def test_mono_upload_behaves_as_before(client, scribe):
    fake = scribe(FakeScribe(SEPARATE, MONO_REPLY))
    made = client.post("/api/v1/calls/add", data={"evaluate": "false"}, files={"file": ("call.wav", MONO, "audio/wav")}).json()
    call = wait(client, made["id"])
    assert [(t["role"], t["content"]) for t in call["transcript"]] == [("agent", "Hello."), ("caller", "Hi.")]
    assert "agent_channel" not in call["metadata"]
    assert [f.get("diarize") for f in fake.forms] == ["true"] and "use_multi_channel" not in fake.forms[0]


def test_stereo_file_with_one_mix_on_both_channels_is_treated_as_mono(client, scribe):
    fake = scribe(FakeScribe(SEPARATE, MONO_REPLY))
    made = client.post("/api/v1/calls/add", data={"evaluate": "false"}, files={"file": ("call.wav", SAME_BOTH, "audio/wav")}).json()
    call = wait(client, made["id"])
    assert [t["content"] for t in call["transcript"]] == ["Hello.", "Hi."] and len(fake.forms) == 1


def test_agent_channel_must_be_left_right_or_auto(client):
    got = client.post("/api/v1/calls/add", data={"agent_channel": "middle"}, files={"file": ("call.wav", AGENT_LEFT, "audio/wav")})
    assert got.status_code == 422 and "agent_channel" in got.json()["detail"]


def test_a_left_right_choice_is_not_kept_for_a_mono_file(client, scribe):
    scribe(FakeScribe(SEPARATE, MONO_REPLY))
    made = client.post("/api/v1/calls/add", data={"evaluate": "false", "agent_channel": "right"}, files={"file": ("call.wav", MONO, "audio/wav")}).json()
    call = wait(client, made["id"])
    assert "agent_channel" not in call["metadata"] and "agent_channel_source" not in call["metadata"]


def test_a_left_right_choice_is_not_kept_after_the_identical_channel_fallback(client, scribe):
    scribe(FakeScribe(SEPARATE, MONO_REPLY))
    made = client.post("/api/v1/calls/add", data={"evaluate": "false", "agent_channel": "right"}, files={"file": ("call.wav", SAME_BOTH, "audio/wav")}).json()
    assert "agent_channel" not in wait(client, made["id"])["metadata"]


def test_a_left_right_choice_is_not_kept_when_transcription_fails(client, monkeypatch):
    def broken(request):
        return httpx.Response(500, text="boom")
    failing = httpx.AsyncClient(transport=httpx.MockTransport(broken))
    monkeypatch.setattr(elevenlabs, "http", lambda: failing)
    made = client.post("/api/v1/calls/add", data={"evaluate": "false", "agent_channel": "right"}, files={"file": ("call.wav", AGENT_LEFT, "audio/wav")}).json()
    call = wait(client, made["id"])
    assert call["status"] == "failed" and "agent_channel" not in call["metadata"]


def test_a_stereo_file_sent_with_its_transcript_keeps_the_choice_for_the_player(client):
    made = client.post("/api/v1/calls/add", data={"evaluate": "false", "agent_channel": "right", "transcript": "Agent: Hi.\nCaller: Hello."},
                       files={"file": ("call.wav", AGENT_LEFT, "audio/wav")}).json()
    assert made["metadata"] == {"agent_channel": "right", "agent_channel_source": "user", "recording_source": "upload"}


def transcript_only(client, external_id: str) -> int:
    return client.post("/api/v1/calls/add", data={"evaluate": "false", "external_id": external_id, "transcript": "Agent: Hi.\nCaller: Hello."}).json()["id"]


def test_attach_recording_takes_the_agent_channel(client):
    cid = transcript_only(client, "attach-stereo")
    got = client.post(f"/api/v1/calls/{cid}/recording", data={"agent_channel": "right"}, files={"file": ("call.wav", AGENT_LEFT, "audio/wav")})
    assert got.status_code == 200 and got.json()["metadata"] == {"agent_channel": "right", "agent_channel_source": "user", "recording_source": "upload"}
    # attaching another recording drops the old recording's channel
    again = client.post(f"/api/v1/calls/{cid}/recording", files={"file": ("call.wav", MONO, "audio/wav")})
    assert again.status_code == 200 and again.json()["metadata"] == {"recording_source": "upload"}


def test_attach_recording_ignores_the_choice_for_a_mono_file(client):
    cid = transcript_only(client, "attach-mono")
    got = client.post(f"/api/v1/calls/{cid}/recording", data={"agent_channel": "left"}, files={"file": ("call.wav", MONO, "audio/wav")})
    assert got.status_code == 200 and "agent_channel" not in got.json()["metadata"]


def test_attach_recording_rejects_an_unknown_agent_channel(client):
    cid = transcript_only(client, "attach-bad")
    got = client.post(f"/api/v1/calls/{cid}/recording", data={"agent_channel": "centre"}, files={"file": ("call.wav", AGENT_LEFT, "audio/wav")})
    assert got.status_code == 422 and "agent_channel" in got.json()["detail"]


# backchannels through the real library metric code


def library_code(name: str) -> str:
    from app.eval.library import EXTRA_METRICS
    return next(m["code"] for m in EXTRA_METRICS if m["name"] == name)


async def run_metric(name: str, turns: list[dict]) -> object:
    from app.eval.sandbox import run_code
    out = await run_code(library_code(name), {"transcript_json": turns, "latency": latency_stats(turns), "call_end_reason": ""})
    assert "error" not in out, out
    return out["result"]


async def test_an_agent_mm_hm_inside_the_callers_last_turn_is_not_a_reply():
    call = channels(
        said("Thank you for calling Acme, how can I help?", 0.0, 0),
        said("I need to move my delivery", 3.0, 1),           # caller 3.0-4.75
        said("mm-hm", 4.9, 0),                                # agent backchannel 4.9-5.15
        said("to my office address on Friday", 5.3, 1),       # caller goes on; nobody answers
    )
    turns, _, _ = elevenlabs.channel_turns(call, agent_channel=0)
    assert [t["role"] for t in turns] == ["agent", "caller"]
    assert await run_metric("Agent Always Responded", turns) is False


async def test_a_caller_yeah_inside_the_agents_final_question_is_not_the_callers_last_turn():
    call = channels(
        said("Hi, I wanted to check my order.", 0.0, 1),
        said("It arrives tomorrow. Is there anything else", 3.0, 0),  # agent 3.0-4.75
        said("yeah", 4.9, 1),                                          # caller backchannel
        said("I can help you with today?", 5.3, 0),
    )
    turns, _, _ = elevenlabs.channel_turns(call, agent_channel=0)
    assert turns[-1]["role"] == "agent" and turns[-1]["content"].endswith("with today?")
    assert await run_metric("Reached a Natural End", turns) is True
    assert await run_metric("Agent Always Responded", turns) is True


async def test_an_early_backchannel_in_a_long_turn_opens_no_silence():
    long_rest = " ".join(["and then the courier said it would come back"] * 4)  # 36 words, 1.4-12.15
    call = channels(
        said("So what happened", 0.0, 1),                  # caller 0.0-0.85
        said("mm-hm", 1.0, 0),                             # agent backchannel 1.0-1.25
        said(long_rest, 1.4, 1),
        said("I am sorry about that, let me rebook it.", 12.6, 0),
    )
    turns, _, _ = elevenlabs.channel_turns(call, agent_channel=0)
    assert [t["role"] for t in turns] == ["caller", "agent"]
    assert await run_metric("No Long Silences", turns) is True
    assert latency_stats(turns)["turn_ms"] == [450]


def test_reattaching_without_a_channel_keeps_the_recorded_one(client):
    cid = transcript_only(client, "attach-keep")
    client.post(f"/api/v1/calls/{cid}/recording", data={"agent_channel": "right"}, files={"file": ("call.wav", AGENT_LEFT, "audio/wav")})
    again = client.post(f"/api/v1/calls/{cid}/recording", files={"file": ("call.wav", AGENT_LEFT, "audio/wav")})
    assert again.status_code == 200 and again.json()["metadata"] == {"agent_channel": "right", "agent_channel_source": "user", "recording_source": "upload"}
    left = client.post(f"/api/v1/calls/{cid}/recording", data={"agent_channel": "left"}, files={"file": ("call.wav", AGENT_LEFT, "audio/wav")})
    assert left.json()["metadata"]["agent_channel"] == "left"
