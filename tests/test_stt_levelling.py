# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""in a mono mix of a two-speaker call Scribe skips the quieter speaker
(one real call: agent RMS ~0.03 under the caller's ~0.054, 80 of 214 words). The same mix levelled with 50 ms windows
pushed toward RMS 0.1 (one real call) gave all 214 words and 13 correct turns. So the copy of a mono recording sent to
Scribe is decoded with PyAV and levelled that way first; the stored recording stays the original, and a recording that
cannot be decoded never fails the upload. ElevenLabs is never called; audio for the decode tests is made with PyAV."""
import asyncio
import io
import time
import wave

import httpx
import numpy as np
import pytest
from background import worker  # noqa: F401
from app import audio_level
from app.integrations import elevenlabs
from test_scribe_mono import ROLES

av = pytest.importorskip("av")

ORIGINAL = b"ID3\x04" + bytes(range(256)) * 8  # stands in for an uploaded recording; not a decodable file
RATE = audio_level.RATE


class Scribe:
    """Answers /v1/speech-to-text with a healthy role-labelled result and keeps every uploaded file's name and bytes."""

    def __init__(self):
        self.files: list[tuple[str, bytes]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        head = request.content.split(b'name="file"; filename="', 1)[1]
        name = head.split(b'"', 1)[0].decode()
        data = head.split(b"\r\n\r\n", 1)[1]
        self.files.append((name, data[: data.rindex(b"\r\n--")]))
        return httpx.Response(200, json=ROLES)


@pytest.fixture()
def scribe(monkeypatch):
    fake = Scribe()
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    monkeypatch.setattr(elevenlabs, "http", lambda: client)
    return fake


TONE = (0.05 * np.sin(2 * np.pi * 300 * np.arange(RATE) / RATE)).astype(np.float32)  # 1 s at RMS ~0.035


def fake_decode(monkeypatch, samples=TONE, raises: Exception | None = None):
    """Replace the decoder (ORIGINAL is not real audio): record each call and return `samples` or raise."""
    calls = []

    def decode(audio, *a, **k):
        calls.append(audio)
        if raises is not None:
            raise raises
        return samples

    monkeypatch.setattr(audio_level, "decode", decode)
    return calls


def read_wav(data: bytes) -> tuple[tuple[int, int, int], np.ndarray]:
    with wave.open(io.BytesIO(data)) as w:
        shape = (w.getnchannels(), w.getframerate(), w.getsampwidth())
        return shape, np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64) / 32767


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def encode(samples: np.ndarray, rate: int, fmt: str, codec: str, channels: int = 1) -> bytes:
    """Audio made with PyAV's own encoders, so no file is downloaded."""
    buf = io.BytesIO()
    layout = "mono" if channels == 1 else "stereo"
    with av.open(buf, "w", format=fmt) as out:
        stream = out.add_stream(codec, rate=rate, layout=layout)
        planar = np.ascontiguousarray(np.tile(samples.astype(np.float32), (channels, 1)))
        frame = av.AudioFrame.from_ndarray(planar, format="fltp", layout=layout)
        frame.sample_rate = rate
        if stream.codec_context.format.name != "fltp":
            frame = av.AudioResampler(format=stream.codec_context.format.name, layout=layout, rate=rate).resample(frame)
        else:
            frame = [frame]
        for f in frame:
            out.mux(stream.encode(f))
        out.mux(stream.encode(None))
    return buf.getvalue()


def bursts(rng, seconds: float, rate: int, level: float) -> np.ndarray:
    """Phone-band tones (300, 800 and 1700 Hz, random phases) in 300 ms bursts with 100 ms pauses, like syllables and
    the gaps between words, at this RMS while sounding. Band-limited, so resampling to 16 kHz keeps their level."""
    t = np.arange(int(seconds * rate)) / rate
    tones = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in (300, 800, 1700)) / np.sqrt(1.5)
    on = (np.arange(len(t)) % int(0.4 * rate)) < int(0.3 * rate)
    return level * tones * on

def reference(samples: np.ndarray) -> np.ndarray:
    """agc-50ms written out window by window, as in the in-browser test that fixed one real call."""
    w = audio_level.WINDOW
    wins = [samples[i:i + w] for i in range(0, len(samples), w)]
    gains = []
    for win in wins:
        r = float(np.sqrt(np.mean(np.square(win.astype(np.float64)))))
        gains.append(min(8.0, 0.1 / r) if r > 0.005 else 1.0)
    out = []
    for i, win in enumerate(wins):
        near = gains[max(0, i - 4):i + 5]
        out.append(np.clip(win * (sum(near) / len(near)), -1, 1))
    return np.rint(np.concatenate(out) * 32767).astype("<i2")


def test_the_settings_are_those_proven_on_production():
    assert audio_level.METHOD == "agc-50ms" and audio_level.WINDOW == 800 and audio_level.RATE == 16000
    assert audio_level.SETTINGS == {"window_ms": 50, "target_rms": 0.1, "gate_rms": 0.005, "max_gain": 8.0, "smooth_windows": 4}


def test_levelling_matches_the_window_by_window_method():
    rng = np.random.default_rng(1)
    parts = [0.3 * rng.uniform(-1, 1, 4000), 0.002 * rng.uniform(-1, 1, 6000), 0.03 * rng.uniform(-1, 1, 9000),
             np.zeros(1600), 0.9 * rng.uniform(-1, 1, 3000), 0.01 * rng.uniform(-1, 1, 1234)]  # last window partial
    samples = np.concatenate(parts).astype(np.float32)
    got = audio_level.level(samples)
    assert got.dtype == np.dtype("<i2") and len(got) == len(samples)
    assert np.abs(got.astype(int) - reference(samples).astype(int)).max() <= 1  # float32 rounding only


def test_quiet_windows_are_gated_loud_ones_turned_down_and_spikes_clipped():
    w = audio_level.WINDOW
    hiss = np.full(40 * w, 0.004, np.float32) * np.sign(np.sin(np.arange(40 * w)))  # RMS 0.004 < gate
    assert np.allclose(audio_level.level(hiss) / 32767, hiss, atol=1e-4)  # gain 1: not pumped up
    loud = np.full(40 * w, 0.4, np.float32)
    assert np.allclose(audio_level.level(loud) / 32767, 0.1, atol=1e-4)  # gain 0.25: toward RMS 0.1
    spiky = np.full(40 * w, 0.01, np.float32)
    spiky[::w] = 0.9  # each window: RMS ~0.033, so gain ~3, and a 0.9 peak that would reach 2.7
    out = audio_level.level(spiky)
    assert out.max() == 32767 and out.min() > 0  # clipped, never wrapped around


def test_ten_minutes_level_in_well_under_two_seconds():
    rng = np.random.default_rng(10)
    samples = (0.05 * rng.standard_normal(10 * 60 * RATE)).astype(np.float32)
    started = time.perf_counter()
    data = audio_level.wav_bytes(audio_level.level(samples))
    took = time.perf_counter() - started
    assert took < 2, took
    shape, out = read_wav(data)
    assert shape == (1, RATE, 2) and len(out) == len(samples)

def test_a_stereo_44k_wav_decodes_to_mono_16k():
    t = np.arange(44100 * 2) / 44100
    left, right = 0.2 * np.sin(2 * np.pi * 440 * t), np.zeros_like(t)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes((np.stack([left, right], 1) * 32767).astype("<i2").tobytes())
    samples = audio_level.decode(buf.getvalue())
    assert samples.dtype == np.float32 and abs(len(samples) - 2 * RATE) < 200
    assert 0.05 < rms(samples[1000:-1000]) < 0.15  # the two channels mixed down


@pytest.mark.parametrize("fmt, codec", [("mp3", "libmp3lame"), ("ogg", "libopus"), ("flac", "flac"), ("mp4", "aac")])
def test_compressed_formats_decode(fmt, codec):
    rate = 48000 if codec == "libopus" else 44100
    t = np.arange(rate * 3) / rate
    data = encode(0.2 * np.sin(2 * np.pi * 300 * t), rate, fmt, codec, channels=2)
    samples = audio_level.decode(data)
    assert abs(len(samples) / RATE - 3) < 0.2, len(samples)
    assert 0.08 < rms(samples[RATE // 2:-RATE // 2]) < 0.25  # sine at 0.2 peak (RMS 0.14), downmixed at -3 dB or averaged


async def test_the_quiet_speaker_is_lifted_to_within_2x_of_the_loud_one_and_silence_stays_quiet():
    rate = 44100  # not 16 kHz: the copy is resampled
    rng = np.random.default_rng(128)
    loud, quiet = bursts(rng, 6, rate, 0.05), bursts(rng, 6, rate, 0.01)  # the caller's level and a quieter agent
    gap = rng.normal(0, 0.0003, 2 * rate)  # line noise between the turns
    source = np.concatenate([loud, gap, quiet, gap, loud, gap, quiet])
    data = encode(source, rate, "mp3", "libmp3lame")
    levelled, info = await audio_level.level_for_stt(data)
    assert info["applied"] is True, info
    shape, out = read_wav(levelled)
    assert shape == (1, RATE, 2)
    sec = RATE  # loud 0-6 s, gap 6-8, quiet 8-14, ... (the middle of each, away from the smoothing at the edges)
    loud_rms, quiet_rms = rms(out[2 * sec:4 * sec]), rms(out[10 * sec:12 * sec])
    gap_rms = rms(out[int(6.8 * sec):int(7.2 * sec)])
    assert rms(loud[2 * rate:4 * rate]) / rms(quiet[2 * rate:4 * rate]) > 4  # 5x apart before
    assert loud_rms / quiet_rms < 2, (loud_rms, quiet_rms)  # within 2x after
    assert gap_rms < 0.005, gap_rms  # line noise between turns is not pumped up

async def test_it_runs_off_the_event_loop(monkeypatch):
    fake_decode(monkeypatch)
    threaded = []
    real = asyncio.to_thread

    async def to_thread(fn, *a, **k):
        threaded.append(fn)
        return await real(fn, *a, **k)

    monkeypatch.setattr(audio_level.asyncio, "to_thread", to_thread)
    levelled, info = await audio_level.level_for_stt(ORIGINAL)
    assert threaded == [audio_level._run] and levelled is not None
    assert info["applied"] is True and info["method"] == "agc-50ms" and info["settings"] == audio_level.SETTINGS
    assert info["rate"] == 16000 and info["channels"] == 1 and info["duration_s"] == 1.0
    assert info["in_bytes"] == len(ORIGINAL) and info["out_bytes"] == len(levelled)
    assert isinstance(info["decode_ms"], int) and isinstance(info["level_ms"], int)


async def test_without_pyav_the_original_is_sent(monkeypatch, scribe):
    monkeypatch.setattr(audio_level, "av", None)
    debug: dict = {}
    turns = await elevenlabs.speech_to_text("sk_test", ORIGINAL, "call.mp3", debug=debug)
    assert len(turns) == 13
    assert scribe.files == [("call.mp3", ORIGINAL)]
    assert debug["levelling"] == {"applied": False, "skipped": "PyAV is not installed"}


async def test_an_undecodable_recording_is_sent_as_it_is(scribe):
    debug: dict = {}
    turns = await elevenlabs.speech_to_text("sk_test", ORIGINAL, "call.mp3", debug=debug)  # real decoder, junk bytes
    assert len(turns) == 13 and scribe.files == [("call.mp3", ORIGINAL)]
    assert debug["levelling"]["applied"] is False
    assert debug["levelling"]["skipped"].startswith("the recording could not be decoded")


async def test_a_recording_over_the_duration_cap_is_sent_as_it_is(monkeypatch, scribe):
    monkeypatch.setattr(audio_level, "MAX_SECONDS", 60)
    data = encode(np.zeros(61 * RATE), RATE, "wav", "pcm_s16le")
    debug: dict = {}
    await elevenlabs.speech_to_text("sk_test", data, "call.wav", debug=debug)
    assert scribe.files == [("call.wav", data)]
    assert debug["levelling"] == {"applied": False, "skipped": "the recording is longer than 1 min"}


def test_decoding_past_its_deadline_stops():
    data = encode(np.zeros(3 * RATE), RATE, "wav", "pcm_s16le")
    with pytest.raises(audio_level.Skip, match="decoding took over"):
        audio_level.decode(data, deadline=-1)


async def test_an_input_over_the_size_cap_is_not_decoded(monkeypatch, scribe):
    calls = fake_decode(monkeypatch)
    monkeypatch.setattr(audio_level, "MAX_INPUT_BYTES", 16)
    debug: dict = {}
    await elevenlabs.speech_to_text("sk_test", ORIGINAL, "call.mp3", debug=debug)
    assert calls == [] and scribe.files == [("call.mp3", ORIGINAL)]
    assert debug["levelling"]["skipped"].startswith("the recording is over")


@pytest.mark.parametrize("raises, why", [
    (audio_level.Skip("the recording decodes to no audio"), "the recording decodes to no audio"),
    (MemoryError(), "levelling failed: MemoryError"),
])
async def test_any_other_failure_sends_the_original_and_says_why(monkeypatch, scribe, raises, why):
    fake_decode(monkeypatch, raises=raises)
    debug: dict = {}
    turns = await elevenlabs.speech_to_text("sk_test", ORIGINAL, "call.mp3", debug=debug)
    assert len(turns) == 13 and scribe.files == [("call.mp3", ORIGINAL)]
    assert debug["levelling"] == {"applied": False, "skipped": why}

async def test_the_mono_request_sends_the_levelled_copy_and_records_it(monkeypatch, scribe):
    fake_decode(monkeypatch)
    debug: dict = {}
    await elevenlabs.speech_to_text("sk_test", ORIGINAL, "rec-1.mp3", debug=debug)
    ((name, sent),) = scribe.files
    assert name == "rec-1.wav" and sent == audio_level.wav_bytes(audio_level.level(TONE))
    level = debug["levelling"]
    assert level["applied"] is True and level["method"] == "agc-50ms" and level["settings"] == audio_level.SETTINGS
    assert set(level) == {"applied", "method", "settings", "rate", "channels", "in_bytes", "out_bytes", "duration_s",
                          "decode_ms", "level_ms"}  # sizes, settings and timings; no audio content


async def test_the_collapse_fallback_sends_the_same_levelled_copy(monkeypatch):
    from test_scribe_mono import COLLAPSED, DIARIZED, FakeScribe

    fake_decode(monkeypatch)
    sent = []
    fake = FakeScribe(COLLAPSED, DIARIZED)
    levelled = audio_level.wav_bytes(audio_level.level(TONE))

    def answer(request):
        sent.append(levelled in request.content and ORIGINAL not in request.content)
        return fake(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    monkeypatch.setattr(elevenlabs, "http", lambda: client)
    debug: dict = {}
    turns = await elevenlabs.speech_to_text("sk_test", ORIGINAL, "call.mp3", debug=debug)
    assert sent == [True, True] and debug["fallback"] == {"reason": "roles", "used": True}
    assert len(turns) == 13 and debug["levelling"]["applied"] is True


async def test_the_stereo_path_is_not_levelled(monkeypatch):
    calls = fake_decode(monkeypatch)
    stereo = {"transcripts": [
        {"channel_index": 0, "words": [{"text": "Hello,", "start": 0.0, "end": 0.4, "type": "word"},
                                       {"text": "Kaveri", "start": 0.5, "end": 0.9, "type": "word"}]},
        {"channel_index": 1, "words": [{"text": "Hi", "start": 1.2, "end": 1.5, "type": "word"},
                                       {"text": "there", "start": 1.6, "end": 1.9, "type": "word"}]}]}
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=stereo)))
    monkeypatch.setattr(elevenlabs, "http", lambda: client)
    out = await elevenlabs.speech_to_text_stereo("sk_test", ORIGINAL, "call.wav", 0)
    assert out is not None and calls == []


def test_an_upload_stores_the_original_and_sends_scribe_the_levelled_copy(monkeypatch, scribe):
    import secrets

    from app.main import app
    from app.services import recording as recording_service
    from app import stack
    from conftest import sign_in
    from fastapi.testclient import TestClient

    monkeypatch.setattr(recording_service, "_can_transcribe", lambda db, pid: True)
    monkeypatch.setattr(stack, "get_secret", lambda *a, **k: type("S", (), {"value": "sk_test"})())
    t = np.arange(8000 * 2) / 8000
    original = encode(0.02 * np.sin(2 * np.pi * 300 * t), 8000, "wav", "pcm_s16le")  # quiet 8 kHz mono WAV
    with TestClient(app) as client:
        sign_in(client, f"levelling {secrets.token_hex(3)}")
        made = client.post("/api/v1/calls/add", data={"evaluate": "false"}, files={"file": ("call.wav", original, "audio/wav")}).json()
        for _ in range(100):
            call = client.get(f"/api/v1/calls/{made['id']}").json()
            if call["status"] != "transcribing":
                break
            time.sleep(0.05)
        assert call["status"] == "stored", call["error"]
        stored = client.get(f"/api/v1/calls/{made['id']}/recording").content
    assert stored == original  # playback gets the recording as uploaded
    ((_, sent),) = scribe.files
    shape, out = read_wav(sent)  # only Scribe's copy is levelled: resampled to 16 kHz and lifted toward RMS 0.1
    assert shape == (1, RATE, 2) and rms(out[RATE // 2:-RATE // 2]) > 0.08
    assert call["metadata"]["stt_debug"]["levelling"]["applied"] is True
