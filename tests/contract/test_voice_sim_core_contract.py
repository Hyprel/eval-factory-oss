# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for the voice simulation core: the audio helpers, the speech adapters, one simulated call
and the observational audio judge. Offline: every outbound request is answered by a recorder in place of
`app.netguard.request`, and every number is measured from the audio the code made."""
import base64
import dataclasses
import io
import json
import logging
import math
import os
import re
import struct
import subprocess
import sys
import traceback
import wave
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import numpy as np
import pytest

from app import latency, netguard
from app.eval import audio_judge
from app.providers import llm
from app.test_suites.target import TargetError
from app.voice_sim import audio, session, speech

RATE = 16000
KEY = "zq-fake-key-DO-NOT-LEAK-91b7"
BODY_MARK = "PROVIDER-BODY-MARKER-55"
PIN = "2026-01-27.9107"
EN_VOICE = HI_VOICE = "56e35e2d-6eb6-4226-ab8b-9776515a7094"  # Kavita speaks both
SONIC = "sonic-3.6-2026-08-27"
BOT = "https://bot.example.test/turn"


# Helpers: audio built and measured without the code under test


def n_samples(ms):
    return int(round(ms * RATE / 1000))


def tone(freq, ms, amp=8000, rate=RATE):
    t = np.arange(int(round(ms * rate / 1000))) / rate
    return np.round(amp * np.sin(2 * np.pi * freq * t)).astype(np.int16)


def silence(ms):
    return np.zeros(n_samples(ms), dtype=np.int16)


def join(*parts):
    return np.concatenate(parts).astype(np.int16)


def wav_bytes(samples, *, rate=RATE, channels=1, width=2, tag=1, data_size=None, extra=b""):
    data = np.asarray(samples).astype("<i2").tobytes() if width == 2 else bytes(samples)
    fmt = struct.pack("<HHIIHH", tag, channels, rate, rate * channels * width, channels * width, width * 8)
    size = len(data) if data_size is None else data_size
    body = b"WAVEfmt " + struct.pack("<I", 16) + fmt + extra + b"data" + struct.pack("<I", size) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def stereo(caller, agent):
    n = max(len(caller), len(agent))
    both = np.zeros((n, 2), dtype=np.int16)
    both[: len(caller), 0] = caller
    both[: len(agent), 1] = agent
    return wav_bytes(both, channels=2)


def parse_wav(data):
    """(channels, rate, width, samples shaped (frames, channels)) of a well-formed WAV, by the standard library."""
    with wave.open(io.BytesIO(data)) as w:
        frames = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        return w.getnchannels(), w.getframerate(), w.getsampwidth(), frames.reshape(-1, w.getnchannels())


def channels_of(data):
    channels, rate, width, frames = parse_wav(data)
    assert (channels, rate, width) == (2, RATE, 2)
    return frames[:, 0].copy(), frames[:, 1].copy()


def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def db(a, b):
    return 20 * math.log10(a / b)


def peak_hz(x, lo, hi):
    spectrum = np.abs(np.fft.rfft(np.asarray(x, dtype=np.float64), RATE))  # 1 Hz bins
    return lo + int(np.argmax(spectrum[lo:hi]))


def noise_and_snr(clean, mixed, speech_level):
    """The noise in `mixed` and the SNR, allowing for speech and noise scaled down together."""
    c, m = clean.astype(np.float64), mixed.astype(np.float64)
    scale = float(np.dot(m, c) / np.dot(c, c))
    noise = m - scale * c
    return scale, noise, db(scale * speech_level, rms(noise))


def test_the_helpers_measure_audio_built_here():
    clean = join(tone(440, 1000), silence(9000))
    level = 8000 / math.sqrt(2)
    white = np.random.default_rng(1).standard_normal(len(clean))
    white *= level / 10 ** (10 / 20) / rms(white)
    scale, _, snr = noise_and_snr(clean, np.round(clean + white).astype(np.int16), level)
    assert abs(snr - 10) < 0.1 and abs(scale - 1) < 0.02
    scale, _, snr = noise_and_snr(clean, np.round(0.5 * (clean + white)).astype(np.int16), level)
    assert abs(snr - 10) < 0.1 and abs(scale - 0.5) < 0.02
    assert abs(peak_hz(tone(1209, 100) // 2 + tone(697, 100) // 2, 1000, 2000) - 1209) <= 2
    assert abs(db(rms(tone(1000, 500, 4000)), rms(tone(1000, 500, 8000))) + 6.02) < 0.05
    left, right = channels_of(stereo(tone(300, 100), tone(500, 200)))
    assert len(left) == len(right) == n_samples(200) and not left[n_samples(100):].any()


def test_importing_needs_no_database():
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(root / "backend"),
           "DATABASE_URL": "postgresql+psycopg://x@127.0.0.1:1/none_test",
           "CLICKHOUSE_URL": "http://voicebench@127.0.0.1:1/none_test"}
    code = "import app.voice_sim.audio, app.voice_sim.speech, app.voice_sim.session, app.eval.audio_judge"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]


# app.voice_sim.audio: WAV


def test_write_wav_is_16k_16_bit_mono_and_reads_back():
    pcm = tone(440, 250)
    channels, rate, width, frames = parse_wav(audio.write_wav(pcm))
    assert (channels, rate, width) == (1, RATE, 2) and np.array_equal(frames[:, 0], pcm)
    back = audio.read_wav(audio.write_wav(pcm))
    assert back.dtype == np.int16 and back.ndim == 1 and np.array_equal(back, pcm)
    assert audio.RATE == RATE and issubclass(audio.AudioError, ValueError)


@pytest.mark.parametrize("size", [0, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF])
def test_streaming_headers_are_read_to_the_end_of_the_file(size):
    pcm = tone(440, 130)
    assert np.array_equal(audio.read_wav(wav_bytes(pcm, data_size=size)), pcm)
    caller, agent = audio.split_stereo(wav_bytes(np.stack([pcm, -pcm], axis=1), channels=2, data_size=size))
    assert np.array_equal(caller, pcm) and np.array_equal(agent, -pcm)


def test_extra_chunks_before_data_are_accepted():
    pcm = tone(440, 130)
    extra = b"LIST" + struct.pack("<I", 5) + b"abcde\x00"  # an odd size is padded
    assert np.array_equal(audio.read_wav(wav_bytes(pcm, extra=extra)), pcm)


@pytest.mark.parametrize("bad", [
    wav_bytes(np.zeros((100, 2), np.int16), channels=2),
    wav_bytes(tone(440, 50), rate=8000),
    wav_bytes(tone(440, 50), rate=44100),
    wav_bytes(b"\x80" * 800, width=1),
    wav_bytes(b"\x00" * 1200, width=3),
    wav_bytes(b"\xff" * 800, width=1, tag=7),
    b"",
    b"this is not audio at all, only a sentence that is long enough",
    wav_bytes(tone(440, 50))[:20],
    wav_bytes(tone(440, 50))[:40],
], ids=["stereo", "8k", "44k1", "8-bit", "24-bit", "mu-law", "empty", "text", "cut-in-fmt", "cut-before-size"])
def test_read_wav_refuses_anything_else(bad):
    with pytest.raises(audio.AudioError):
        audio.read_wav(bad)


@pytest.mark.parametrize("bad", [
    wav_bytes(tone(440, 50)),
    wav_bytes(np.zeros((100, 2), np.int16), channels=2, rate=8000),
    b"nothing like a wav file, only words",
    stereo(tone(440, 50), tone(440, 50))[:30],
], ids=["mono", "8k", "text", "truncated"])
def test_split_stereo_refuses_anything_else(bad):
    with pytest.raises(audio.AudioError):
        audio.split_stereo(bad)


@pytest.mark.parametrize("caller_ms,agent_ms", [(300, 120), (80, 400)])
def test_write_stereo_keeps_both_sides_and_pads_the_shorter(caller_ms, agent_ms):
    a, b = tone(300, caller_ms), tone(700, agent_ms)
    data = audio.write_stereo(a, b)
    left, right = channels_of(data)
    n = max(len(a), len(b))
    assert len(left) == n
    assert np.array_equal(left, np.pad(a, (0, n - len(a)))) and np.array_equal(right, np.pad(b, (0, n - len(b))))
    caller, agent = audio.split_stereo(data)
    assert np.array_equal(caller, left) and np.array_equal(agent, right)


# Level, silence, noise, phone line


def test_trim_silence_drops_the_ends_and_keeps_the_pause():
    pcm = join(silence(500), tone(440, 300), silence(400), tone(440, 300), silence(700))
    out = audio.trim_silence(pcm)
    assert abs(len(out) - n_samples(1000)) <= n_samples(40)
    loud = np.flatnonzero(np.abs(out.astype(int)) > 500)
    assert loud[0] <= n_samples(20) and len(out) - loud[-1] <= n_samples(20) + 2
    assert np.max(np.diff(loud)) >= n_samples(390), "the pause inside stays"


def test_trim_silence_of_silence_is_empty():
    assert len(audio.trim_silence(silence(2000))) == 0


def test_active_rms_ignores_the_pauses():
    level = 8000 / math.sqrt(2)
    assert abs(db(audio.active_rms(join(tone(440, 1000), silence(9000))), level)) < 0.5
    assert abs(db(audio.active_rms(join(silence(3000), tone(440, 1000), silence(3000))), level)) < 0.5
    assert audio.active_rms(silence(1000)) == 0.0


KINDS = ["ambient", "cafe", "traffic"]
CLIPS = {"mostly-pause": join(silence(500), tone(440, 1000), silence(8500)), "no-pause": tone(440, 4000)}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("snr", [10, 15, 20])
@pytest.mark.parametrize("clip", list(CLIPS))
def test_mix_noise_hits_the_asked_snr(clip, snr, kind):
    clean = CLIPS[clip]
    mixed = audio.mix_noise(clean, snr, kind)
    assert mixed.dtype == np.int16 and len(mixed) == len(clean)
    _, noise, measured = noise_and_snr(clean, mixed, 8000 / math.sqrt(2))
    assert abs(measured - snr) <= 0.5, measured
    for start in range(0, len(clean), RATE):  # the noise runs through the whole clip, pauses too
        assert rms(noise[start:start + RATE]) > 0.2 * rms(noise), start


@pytest.mark.parametrize("kind", KINDS)
def test_mix_noise_scales_down_rather_than_wrapping_or_clipping(kind):
    clean = join(tone(440, 2000, 32500), silence(1000))
    mixed = audio.mix_noise(clean, 10, kind)
    scale, _, measured = noise_and_snr(clean, mixed, 32500 / math.sqrt(2))
    assert 0 < scale < 1 and abs(measured - 10) <= 0.5, (scale, measured)
    assert np.sum(np.abs(mixed.astype(int)) >= 32767) <= 4, "clipped"


def test_mix_noise_is_seeded_and_the_kinds_differ():
    clean = CLIPS["mostly-pause"]
    assert audio.mix_noise(clean, 15, "cafe", 3).tobytes() == audio.mix_noise(clean, 15, "cafe", 3).tobytes()
    assert not np.array_equal(audio.mix_noise(clean, 15, "cafe", 3), audio.mix_noise(clean, 15, "cafe", 4))
    assert np.array_equal(audio.mix_noise(clean, 15), audio.mix_noise(clean, 15, "cafe", 0))
    shapes = []
    for kind in KINDS:
        _, noise, _ = noise_and_snr(clean, audio.mix_noise(clean, 10, kind), 8000 / math.sqrt(2))
        power = np.abs(np.fft.rfft(noise)) ** 2
        bands = np.array([b.sum() for b in np.array_split(power, 32)])
        shapes.append(bands / bands.sum())
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert 0.5 * np.abs(shapes[i] - shapes[j]).sum() > 0.05, (KINDS[i], KINDS[j])


def test_mix_noise_without_speech_and_with_a_bad_snr():
    assert np.array_equal(audio.mix_noise(silence(1000), 15), silence(1000))
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(audio.AudioError):
            audio.mix_noise(tone(440, 200), bad)


def test_phone_line_keeps_length_level_and_time():
    pcm = tone(1000, 1000)
    out = audio.phone_line(pcm)
    assert out.dtype == np.int16 and len(out) == len(pcm)
    assert abs(db(rms(out[800:-800]), rms(pcm[800:-800]))) <= 1
    spectrum = np.fft.rfft(np.random.default_rng(5).standard_normal(RATE))
    freqs = np.fft.rfftfreq(RATE, 1 / RATE)
    spectrum[(freqs < 300) | (freqs > 3000)] = 0
    band = np.fft.irfft(spectrum, RATE)
    band = np.round(band / np.abs(band).max() * 16000).astype(np.int16)
    got = audio.phone_line(band).astype(np.float64)
    assert len(got) == len(band)
    lags = range(-400, 401)
    corr = [np.dot(band[400:-400].astype(np.float64), got[400 + lag:len(got) - 400 + lag]) for lag in lags]
    assert abs(lags[int(np.argmax(corr))]) <= n_samples(1)


def test_phone_line_does_not_alias_high_tones_into_the_band():
    pcm = tone(6000, 1000)
    out = audio.phone_line(pcm)
    assert len(out) == len(pcm)
    assert rms(out[800:-800]) <= rms(pcm[800:-800]) * 10 ** (-30 / 20)


# Keypad tones


KEYS = {key: (low, high) for low, row in zip((697, 770, 852, 941), ("123A", "456B", "789C", "*0#D"))
        for high, key in zip((1209, 1336, 1477, 1633), row)}


def assert_pair(segment, low, high):
    """The two strongest tones of the segment are exactly this pair."""
    assert abs(peak_hz(segment, 600, 1075) - low) <= 8, (low, peak_hz(segment, 600, 1075))
    assert abs(peak_hz(segment, 1075, 1800) - high) <= 8, (high, peak_hz(segment, 1075, 1800))
    spectrum = np.abs(np.fft.rfft(np.asarray(segment, dtype=np.float64), RATE))
    weakest = min(spectrum[low - 8:low + 9].max(), spectrum[high - 8:high + 9].max())
    for freq in (low, high):
        spectrum[freq - 40:freq + 41] = 0
    assert spectrum.max() < 0.3 * weakest, "a third tone"


@pytest.mark.parametrize("key", list(KEYS))
def test_each_key_has_its_frequency_pair(key):
    pcm, events = audio.dtmf(key)
    low, high = KEYS[key]
    assert pcm.dtype == np.int16 and len(pcm) == n_samples(150)
    assert events == (audio.DtmfEvent(key, 0, 100, low, high),)
    assert_pair(pcm[:n_samples(100)], low, high)
    assert rms(pcm[n_samples(2):n_samples(98)]) > 1000
    assert rms(pcm[n_samples(101):]) < 50, "silence after the tone"


def test_dtmf_timing_case_and_refusals():
    pcm, events = audio.dtmf("42#", start_ms=500)
    assert len(pcm) == n_samples(450)
    assert [(e.digit, e.start_ms, e.end_ms) for e in events] == [("4", 500, 600), ("2", 650, 750), ("#", 800, 900)]
    lower, upper = audio.dtmf("abcd"), audio.dtmf("ABCD")
    assert np.array_equal(lower[0], upper[0]) and [e.digit for e in lower[1]] == list("ABCD")
    empty, none = audio.dtmf("")
    assert len(empty) == 0 and empty.dtype == np.int16 and none == ()
    for bad in ("E", "4 2", "12x", "+"):
        with pytest.raises(audio.AudioError):
            audio.dtmf(bad)


# Cutting the agent


TEXT = "one two three four five six seven eight"


def level(ms, value=10000):
    return np.full(n_samples(ms), value, dtype=np.int16)


@pytest.mark.parametrize("value", [10000, -10000])
def test_cut_agent_is_unchanged_to_the_cut_then_fades_for_15_ms(value):
    pcm = level(2000, value)
    cut = audio.cut_agent(pcm, TEXT, 1000)
    at = n_samples(1000)
    assert audio.FADE_MS == 15 and cut.interrupted is True
    assert cut.agent.dtype == np.int16 and len(cut.agent) == n_samples(1015)
    assert np.array_equal(cut.agent[:at], pcm[:at])
    fade = np.abs(cut.agent[at:].astype(int))
    assert fade[0] >= 9000 and fade[-1] <= 500 and np.all(np.diff(fade) <= 0)
    assert 2000 < fade[len(fade) // 2] < 8000
    assert np.array_equal(pcm, level(2000, value)), "the caller's array is left alone"


def test_cut_agent_is_never_longer_than_the_audio_was():
    cut = audio.cut_agent(level(2000), TEXT, 1995)
    assert len(cut.agent) == n_samples(2000) and cut.interrupted is True
    assert np.array_equal(cut.agent[:n_samples(1995)], level(1995))


@pytest.mark.parametrize("cut_ms", [2000, 2001, 9000])
def test_a_cut_after_the_end_cuts_nothing(cut_ms):
    cut = audio.cut_agent(level(2000), TEXT, cut_ms)
    assert cut.interrupted is False and cut.heard_content == TEXT
    assert np.array_equal(cut.agent, level(2000))


@pytest.mark.parametrize("cut_ms", [0, -100])
def test_a_cut_at_zero_hears_nothing(cut_ms):
    assert audio.cut_agent(level(2000), TEXT, cut_ms).heard_content == ""


@pytest.mark.parametrize("cut_ms,heard", [(1000, "one two three four"), (999, "one two three"), (249, ""),
                                          (250, "one"), (1999, "one two three four five six seven")])
def test_heard_content_without_word_times_is_the_share_of_the_duration(cut_ms, heard):
    assert audio.cut_agent(level(2000), TEXT, cut_ms).heard_content == heard


def test_heard_content_with_word_times_counts_words_that_ended():
    ends = [100, 200, 300, 400, 500, 600, 700, 1900]
    words = [audio.Word(w, end - 90, end) for w, end in zip(TEXT.split(), ends)]
    assert audio.cut_agent(level(2000), TEXT, 700, words).heard_content == "one two three four five six seven"
    assert audio.cut_agent(level(2000), TEXT, 699, words).heard_content == "one two three four five six"
    assert audio.cut_agent(level(2000), TEXT, 99, words).heard_content == ""
    coarse = [audio.Word("a", 0, 100), audio.Word("b", 100, 200), audio.Word("c", 200, 1500), audio.Word("d", 1500, 1900)]
    assert audio.cut_agent(level(2000), TEXT, 300, coarse).heard_content == "one two three four", "half of the words"


def test_heard_content_keeps_the_spacing_of_the_text():
    text = "one  two\nthree four"
    assert audio.cut_agent(level(2000), text, 1000).heard_content == "one  two"
    assert audio.cut_agent(level(2000), text, 1500).heard_content == "one  two\nthree"


# Spans and timing


def assert_spans(got, want):
    assert [s.speaker for s in got] == [w[0] for w in want], got
    for span, (_, start, end) in zip(got, want):
        assert abs(span.start_ms - start) <= 20 and abs(span.end_ms - end) <= 20, (span, start, end)


def test_spans_find_speech_on_each_channel():
    caller = join(silence(500), tone(300, 1000), silence(200), tone(300, 500), silence(500), tone(300, 500),
                  silence(2300), tone(300, 600))
    agent = join(silence(4000), tone(500, 1200), silence(800))
    assert_spans(audio.spans(stereo(caller, agent)),
                 [("caller", 500, 2200), ("caller", 2700, 3200), ("agent", 4000, 5200), ("caller", 5500, 6100)])
    assert audio.spans(stereo(silence(1000), silence(1000))) == []
    over = audio.spans(stereo(join(silence(1500), tone(300, 1000)), join(silence(500), tone(500, 1500))))
    assert_spans(over, [("agent", 500, 2000), ("caller", 1500, 2500)])


def timed(*rows):
    return [audio.Span(who, start, end) for who, start, end in rows]


def test_measure_of_an_orderly_call():
    got = audio.measure(timed(("caller", 400, 1400), ("agent", 2000, 3000), ("caller", 3400, 4400), ("agent", 5200, 6000)), 6500)
    assert got.response_ms == (600, 800) and got.talk_over_ms == () and got.dead_air == () and got.unanswered_turns == 0
    assert got.avg_ms == 700 and got.max_ms == 800


@pytest.mark.parametrize("responses", [[1000, 100, 300, 200, 400], [400, 100, 300, 200], [700], [100, 101]])
def test_measure_percentiles_follow_latency_stats(responses):
    rows, transcript, at = [], [], 0
    for wait in responses:
        rows += [("caller", at, at + 500), ("agent", at + 500 + wait, at + 1000 + wait)]
        transcript += [{"role": "caller", "start_time": at / 1000, "end_time": (at + 500) / 1000},
                       {"role": "agent", "start_time": (at + 500 + wait) / 1000, "end_time": (at + 1000 + wait) / 1000}]
        at += 1400 + wait
    got = audio.measure(timed(*rows), at)
    want = latency.latency_stats(transcript)
    assert got.response_ms == tuple(responses)
    assert (got.avg_ms, got.p50_ms, got.p95_ms, got.max_ms) == tuple(want[k] for k in ("avg_ms", "p50_ms", "p95_ms", "max_ms"))


def test_measure_talk_over_and_negative_response():
    got = audio.measure(timed(("caller", 0, 800), ("agent", 1000, 3000), ("caller", 2985, 4000), ("agent", 5000, 6000)), 6000)
    assert got.talk_over_ms == (-15,) and got.response_ms == (200, 1000) and got.unanswered_turns == 0
    early = audio.measure(timed(("caller", 0, 2000), ("agent", 1500, 3000)), 3000)
    assert early.response_ms == (-500,) and early.talk_over_ms == ()


def test_measure_joins_one_caller_turn():
    got = audio.measure(timed(("caller", 0, 500), ("caller", 900, 1200), ("agent", 1700, 2000)), 2000)
    assert got.response_ms == (500,) and got.unanswered_turns == 0


def test_measure_dead_air():
    got = audio.measure(timed(("caller", 0, 1000), ("agent", 1500, 2000)), 6000)
    assert got.dead_air == ((2000, 6000),)
    assert audio.measure(timed(("caller", 5000, 6000), ("agent", 6200, 7000)), 7000).dead_air == (), "before the first span"
    assert audio.measure(timed(("caller", 0, 1000), ("agent", 4000, 5000)), 5000).dead_air == ((1000, 4000),)
    assert audio.measure(timed(("caller", 0, 1000), ("agent", 3999, 5000)), 5000).dead_air == ()
    covered = audio.measure(timed(("agent", 0, 9000), ("caller", 500, 900), ("caller", 8000, 9000)), 9000)
    assert covered.dead_air == ()


def test_measure_unanswered_turns_and_a_goodbye():
    got = audio.measure(timed(("caller", 0, 1000), ("caller", 5000, 6000), ("agent", 6500, 7000)), 7000)
    assert got.unanswered_turns == 1 and got.response_ms == (500,)
    bye = audio.measure(timed(("caller", 0, 1000), ("agent", 1500, 2500), ("caller", 3000, 3500)), 3800)
    assert bye.unanswered_turns == 0 and bye.response_ms == (500,)
    alone = audio.measure(timed(("caller", 0, 1000)), 5000)
    assert alone.unanswered_turns == 1 and alone.response_ms == ()
    assert (alone.avg_ms, alone.p50_ms, alone.p95_ms, alone.max_ms) == (None, None, None, None)


# Speech providers, with a recorder in place of the network


@pytest.fixture
def net(monkeypatch):
    """Replaces `app.netguard.request`. Set `net.answer` to a function (call) -> httpx.Response or an exception."""
    class Net:
        def __init__(self):
            self.calls = []
            self.answer = lambda call: httpx.Response(200, json={})

        async def request(self, method, url, **kwargs):
            call = {"method": method, "url": url, **kwargs, "headers": {k.lower(): v for k, v in (kwargs.get("headers") or {}).items()}}
            self.calls.append(call)
            got = self.answer(call)
            if isinstance(got, Exception):
                raise got
            got.request = httpx.Request(method, url)
            return got

    recorder = Net()
    monkeypatch.setattr(netguard, "request", recorder.request)
    return recorder


def sent_json(call):
    return call["json"] if call.get("json") is not None else json.loads(call["content"])


def query(call):
    return {k: v[0] for k, v in parse_qs(urlsplit(call["url"]).query).items()}


def assert_bounded(call):
    assert call.get("timeout") and call.get("max_bytes")


def listen_answer(words=(), transcript="", model_info=None):
    body = {"results": {"channels": [{"alternatives": [{"transcript": transcript, "words": list(words)}]}]}, "metadata": {}}
    if model_info:
        body["metadata"]["model_info"] = model_info
    return lambda call: httpx.Response(200, json=body)


async def test_deepgram_stt_request_and_transcript(net):
    wav = wav_bytes(tone(440, 300))
    net.answer = listen_answer(
        [{"word": "hello", "punctuated_word": "Hello,", "start": 0.1, "end": 0.45},
         {"word": "there", "start": 0.5, "end": 1.25}],
        "Hello, there", {"abc": {"name": "nova-3", "version": "2030-02-03.1"}})
    got = await speech.DeepgramSTT(KEY).transcribe(wav)
    (call,) = net.calls
    url = urlsplit(call["url"])
    assert (call["method"], url.scheme, url.netloc, url.path) == ("POST", "https", "api.deepgram.com", "/v1/listen")
    assert query(call) == {"model": "nova-3", "language": "en-IN", "smart_format": "true"}
    assert call["headers"]["authorization"] == f"Token {KEY}" and call["headers"]["content-type"] == "audio/wav"
    assert call["content"] == wav
    assert_bounded(call)
    assert got.text == "Hello, there" and got.provider == "deepgram" and got.model == "nova-3" and got.model_version == "2030-02-03.1"
    assert [(w.text, w.start_ms, w.end_ms) for w in got.words] == [("Hello,", 100, 450), ("there", 500, 1250)]


@pytest.mark.parametrize("language,version,sent", [
    ("multi", None, PIN), ("multi", "2031-01-01.5", "2031-01-01.5"),
    ("hi", None, None), ("hi", "2031-01-01.5", "2031-01-01.5"), ("en-IN", None, None)])
async def test_deepgram_stt_version_pin(net, language, version, sent):
    net.answer = listen_answer()
    got = await speech.DeepgramSTT(KEY, version=version).transcribe(wav_bytes(tone(440, 100)), language)
    assert query(net.calls[0]).get("version") == sent and query(net.calls[0])["language"] == language
    assert got.model_version == (sent or ""), "no served version: the one asked for, else empty"
    assert got.text == "" and got.words == ()


async def test_deepgram_stt_reports_the_served_version_over_the_asked_one(net):
    net.answer = listen_answer(model_info={"abc": {"version": "served-7"}})
    got = await speech.DeepgramSTT(KEY).transcribe(wav_bytes(tone(440, 100)), "multi")
    assert got.model_version == "served-7"


async def test_deepgram_tts_request(net):
    pcm = tone(440, 200)
    net.answer = lambda call: httpx.Response(200, content=wav_bytes(pcm, data_size=0xFFFFFFFF))
    got = await speech.DeepgramTTS(KEY).synthesize("Good morning.")
    (call,) = net.calls
    url = urlsplit(call["url"])
    assert (call["method"], url.netloc, url.path) == ("POST", "api.deepgram.com", "/v1/speak")
    assert query(call) == {"model": "aura-2-thalia-en", "encoding": "linear16", "container": "wav", "sample_rate": "16000"}
    assert call["headers"]["authorization"] == f"Token {KEY}" and sent_json(call) == {"text": "Good morning."}
    assert_bounded(call)
    assert np.array_equal(audio.read_wav(got.wav), pcm)
    assert got.voice == "aura-2-thalia-en" and "deepgram" in got.provider.lower()
    other = await speech.DeepgramTTS(KEY, voice="aura-2-other-en").synthesize("Hi", "en")
    assert other.voice == "aura-2-other-en" and query(net.calls[-1])["model"] == "aura-2-other-en"


@pytest.mark.parametrize("sentences", [True, False], ids=["at-sentence-ends", "at-spaces"])
async def test_deepgram_tts_splits_long_text_and_joins_the_audio(net, sentences):
    if sentences:
        text = " ".join(f"This is sentence number {i} of the long reply." for i in range(120))
    else:
        text = " ".join(f"word{i}" for i in range(700))
    pieces = []

    def answer(call):
        pieces.append(level(100, 1000 * len(net.calls)))
        return httpx.Response(200, content=wav_bytes(pieces[-1]))

    net.answer = answer
    got = await speech.DeepgramTTS(KEY).synthesize(text)
    chunks = [sent_json(c)["text"] for c in net.calls]
    assert len(chunks) >= 3 and all(0 < len(c) <= 2000 for c in chunks)
    assert " ".join(chunks).split() == text.split()
    if sentences:
        assert all(c.rstrip().endswith(".") for c in chunks)
    assert np.array_equal(audio.read_wav(got.wav), np.concatenate(pieces))


@pytest.mark.parametrize("text,language", [("Good morning", "hi-IN"), ("Good morning", "hi"), ("Vanakkam", "ta-IN"),
                                           ("Bonjour", "fr"), ("आपका स्वागत है", "en-IN"), ("Hello आपका", "en")])
async def test_deepgram_tts_speaks_no_indian_language(net, text, language):
    with pytest.raises(speech.SpeechError):
        await speech.DeepgramTTS(KEY).synthesize(text, language)
    assert net.calls == []


@pytest.mark.parametrize("language,text,voice,normalization", [
    ("en-IN", "Your parcel is on the way", EN_VOICE, "en-IN"),
    ("en-IN", "aapka parcel aa raha hai", EN_VOICE, "en-IN"),
    ("hi-IN", "आपका स्वागत है", HI_VOICE, "hi-IN"),
    ("hi", "आपका order confirm हो गया है", HI_VOICE, "hi-IN"),
    ("hi-IN", "aapka parcel aa raha hai", HI_VOICE, "en-IN"),
])
async def test_cartesia_request(net, language, text, voice, normalization):
    pcm = tone(440, 200)
    net.answer = lambda call: httpx.Response(200, content=wav_bytes(pcm, data_size=0))
    got = await speech.CartesiaTTS(KEY).synthesize(text, language)
    (call,) = net.calls
    assert call["method"] == "POST" and call["url"] == "https://api.cartesia.ai/tts/bytes"
    assert call["headers"]["authorization"] == f"Bearer {KEY}" and call["headers"]["cartesia-version"] == "2026-08-14"
    body = sent_json(call)
    assert body["model_id"] == SONIC and body["transcript"] == text
    assert body["locale"] in ({"hi", "hi-IN"} if language == "hi" else {language}), body  # "hi" may be sent as hi-IN
    assert body["normalization"] == normalization and body["voice"] == voice, body
    assert body["output_format"] == {"container": "wav", "encoding": "pcm_s16le", "sample_rate": 16000}
    assert_bounded(call)
    assert np.array_equal(audio.read_wav(got.wav), pcm)
    assert got.voice == voice and got.model == SONIC and "cartesia" in got.provider.lower()


async def test_cartesia_keeps_the_voice_it_was_given(net):
    net.answer = lambda call: httpx.Response(200, content=wav_bytes(tone(440, 100)))
    for language, text in (("en-IN", "Hello"), ("hi-IN", "आपका स्वागत है")):
        got = await speech.CartesiaTTS(KEY, voice="my-own-voice").synthesize(text, language)
        assert got.voice == "my-own-voice" and sent_json(net.calls[-1])["voice"] == "my-own-voice"


async def test_cartesia_refuses_mixed_scripts_of_hindi(net):
    with pytest.raises(speech.SpeechError):
        await speech.CartesiaTTS(KEY).synthesize("आपका order aa gaya hai", "hi-IN")
    assert net.calls == []


def adapters(key):
    return {"deepgram-stt": speech.DeepgramSTT(key), "deepgram-tts": speech.DeepgramTTS(key), "cartesia": speech.CartesiaTTS(key)}


async def use(name, adapter):
    if name == "deepgram-stt":
        return await adapter.transcribe(wav_bytes(tone(440, 100)))
    return await adapter.synthesize("Hello there")


NAMES = ["deepgram-stt", "deepgram-tts", "cartesia"]


@pytest.mark.parametrize("name", NAMES)
async def test_an_empty_key_fails_before_any_request(net, name):
    with pytest.raises(speech.SpeechError):
        await use(name, adapters("")[name])
    assert net.calls == []


@pytest.mark.parametrize("name", ["deepgram-tts", "cartesia", "stub", "endpoint"])
@pytest.mark.parametrize("text", ["", "   \n\t "])
async def test_blank_text_fails_before_any_request(net, name, text):
    tts = {**adapters(KEY), "stub": speech.LocalTTS(engine="stub"),
           "endpoint": speech.LocalTTS(endpoint="http://tts.example.test")}[name]
    with pytest.raises(speech.SpeechError):
        await tts.synthesize(text)
    assert net.calls == []


@pytest.mark.parametrize("name", ["deepgram", "local"])
async def test_transcribe_refuses_other_bytes_before_any_request(net, name):
    stt = speech.DeepgramSTT(KEY) if name == "deepgram" else speech.LocalSTT()
    for bad in (b"not audio", wav_bytes(tone(440, 100), rate=8000), stereo(tone(440, 100), tone(440, 100))):
        with pytest.raises(speech.SpeechError):
            await stt.transcribe(bad)
    assert net.calls == []


def assert_no_key(exc, caplog, *, key=KEY):
    shown = [str(exc), repr(exc), repr(exc.args), "".join(traceback.format_exception(exc))]
    for text in shown + [caplog.text] + [r.getMessage() for r in caplog.records]:
        assert key not in text and BODY_MARK not in text, text[:600]


FAILURES = {
    "status": (lambda call: httpx.Response(503, json={"error": f"{BODY_MARK} bad key {KEY} {call['headers']}"}), "503"),
    "connect": (lambda call: httpx.ConnectError(f"{BODY_MARK} could not send {KEY} {call['headers']}"), "ConnectError"),
    "timeout": (lambda call: httpx.ReadTimeout(f"{BODY_MARK} {KEY}"), "ReadTimeout"),
    "garbage": (lambda call: httpx.Response(200, content=f"{BODY_MARK} <{KEY}>".encode()), ""),
}


@pytest.mark.parametrize("failure", list(FAILURES))
@pytest.mark.parametrize("name", NAMES)
async def test_a_provider_failure_names_it_and_leaks_nothing(net, caplog, name, failure):
    caplog.set_level(logging.DEBUG)
    net.answer, said = FAILURES[failure]
    adapter = adapters(KEY)[name]
    assert KEY not in repr(adapter) and KEY not in str(adapter)
    with pytest.raises(speech.SpeechError) as got:
        await use(name, adapter)
    assert name.split("-")[0] in str(got.value).lower() and said in str(got.value), str(got.value)
    assert_no_key(got.value, caplog)


# The local engines


async def test_local_endpoint_request_and_conversion(net):
    net.answer = lambda call: httpx.Response(200, content=wav_bytes(tone(440, 500, rate=24000), rate=24000))
    tts = speech.LocalTTS(endpoint="http://tts.example.test", voice="soft")
    got = await tts.synthesize("Hello there")
    (call,) = net.calls
    assert call["method"] == "POST" and call["url"] == "http://tts.example.test/v1/audio/speech"
    body = sent_json(call)
    assert body["input"] == "Hello there" and body["voice"] == "soft" and body["response_format"] == "wav" and "model" in body
    assert_bounded(call)
    pcm = audio.read_wav(got.wav)
    assert abs(len(pcm) - n_samples(500)) <= n_samples(10) and abs(peak_hz(pcm, 100, 4000) - 440) <= 5
    assert got.provider == "local-endpoint" and got.voice == "soft"


@pytest.mark.parametrize("failure", list(FAILURES))
async def test_a_failing_endpoint_is_never_replaced_by_another_engine(net, caplog, failure):
    caplog.set_level(logging.DEBUG)
    net.answer, said = FAILURES[failure]
    with pytest.raises(speech.SpeechError) as got:
        await speech.LocalTTS(endpoint="http://tts.example.test", engine="endpoint").synthesize("Hello there")
    assert said in str(got.value)
    assert_no_key(got.value, caplog)


@pytest.mark.parametrize("engine,language", [("endpoint", "en-IN"), ("macos", "ta-IN")])
async def test_a_named_engine_that_cannot_run_is_an_error(net, engine, language):
    with pytest.raises(speech.SpeechError):
        await speech.LocalTTS(engine=engine).synthesize("Hello there", language)
    assert net.calls == []


async def test_without_an_endpoint_or_a_voice_for_the_language_the_stub_speaks(net):
    got = await speech.LocalTTS().synthesize("vanakkam", "ta-IN")
    assert got.provider == "local-stub" and net.calls == []
    assert (await speech.LocalSTT().transcribe(got.wav, "ta-IN")).text.split() == ["vanakkam"]


SAID = ["please tell me when the parcel will arrive", "my order number is 4 8 2 0 1 9 7", "आपका पार्सल कल सुबह आएगा"]


async def stub(text, language="en-IN"):
    got = await speech.LocalTTS(engine="stub").synthesize(text, language)
    assert got.provider == "local-stub"
    return audio.read_wav(got.wav)


DAMAGE = {
    "as-made": lambda pcm: pcm,
    "trimmed": lambda pcm: audio.trim_silence(pcm),
    "phone": lambda pcm: audio.phone_line(pcm),
    "ambient": lambda pcm: audio.mix_noise(pcm, 10, "ambient", 1),
    "cafe": lambda pcm: audio.mix_noise(pcm, 10, "cafe", 2),
    "traffic": lambda pcm: audio.mix_noise(pcm, 10, "traffic", 3),
    "all": lambda pcm: audio.phone_line(audio.mix_noise(audio.trim_silence(pcm), 10, "cafe", 4)),
}


@pytest.mark.parametrize("damage", list(DAMAGE))
@pytest.mark.parametrize("text", SAID, ids=["english", "digits", "devanagari"])
async def test_the_stub_speech_really_carries_the_text(net, text, damage):
    pcm = DAMAGE[damage](await stub(text))
    got = await speech.LocalSTT().transcribe(audio.write_wav(pcm))
    assert got.text.split() == text.split() and got.provider == "local-stub"
    assert [w.text for w in got.words] == text.split()
    duration = len(pcm) * 1000 / RATE
    previous = 0
    for w in got.words:
        assert previous <= w.start_ms < w.end_ms <= duration + 20, got.words
        assert rms(pcm[n_samples(w.start_ms):n_samples(w.end_ms)]) > 100, "a word time with no sound"
        previous = w.start_ms
    assert net.calls == []


async def test_the_stub_is_deterministic_and_shares_no_state():
    first = await speech.LocalTTS(engine="stub").synthesize("good evening 42")
    again = await speech.LocalTTS(engine="stub").synthesize("good evening 42")
    assert first.wav == again.wav
    root = Path(__file__).resolve().parents[2]
    code = ("import asyncio, sys\nfrom app.voice_sim import speech\n"
            "got = asyncio.run(speech.LocalTTS(engine='stub').synthesize('spoken in another process 7'))\n"
            "sys.stdout.buffer.write(got.wav)")
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(root / "backend")},
                          capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    pcm = audio.read_wav(done.stdout)
    got = await speech.LocalSTT().transcribe(audio.write_wav(pcm.copy()))  # only the samples cross over
    assert got.text == "spoken in another process 7"


async def test_local_stt_never_invents_words():
    stt = speech.LocalSTT()
    for quiet in (silence(1000), silence(0)):
        got = await stt.transcribe(audio.write_wav(quiet))
        assert got.text == "" and got.words == ()
    noise = np.round(np.random.default_rng(9).standard_normal(RATE) * 4000).astype(np.int16)
    for not_speech in (tone(1000, 1000), noise):  # not clearly speech: an error or nothing, never words
        try:
            got = await stt.transcribe(audio.write_wav(not_speech))
        except speech.SpeechError:
            continue
        assert got.text == "" and got.words == ()
    t = np.arange(2 * RATE) / RATE  # speech-like, and not the stub's: a gliding voice with harmonics, in syllables
    phase = 2 * np.pi * np.cumsum(120 + 40 * np.sin(2 * np.pi * 1.3 * t)) / RATE
    voiced = sum(np.sin(k * phase) / k for k in range(1, 25)) * np.clip(np.sin(2 * np.pi * 3.5 * t), 0, None)
    with pytest.raises(speech.SpeechError):
        await stt.transcribe(audio.write_wav(np.round(voiced / np.abs(voiced).max() * 12000).astype(np.int16)))


# A simulated call


class Target:
    """A bot that takes `takes` seconds of the injected clock and answers from `answers` in turn."""

    mode = "local_simulated_voice"

    def __init__(self, *answers, takes=1.25, clock=None):
        self.answers, self.takes, self.clock, self.heard = list(answers), takes, clock, []

    async def reply(self, heard):
        self.heard.append(heard)
        if self.clock:
            self.clock.now += self.takes
        got = self.answers.pop(0) if self.answers else answer()
        if isinstance(got, Exception):
            raise got
        return got

    def providers(self):
        return {"agent": {"provider": "test-bot", "model": "m1", "model_version": "v1"}}


class Clock:
    def __init__(self):
        self.now, self.reads = 100.0, 0

    def __call__(self):
        self.reads += 1
        return self.now


def answer(content="all done", ms=2000, *, transcript=None, tool_calls=(), freq=500):
    return session.Answer(wav_bytes(tone(freq, ms)), content, list(tool_calls), transcript, {})


def moves(*said):
    return session.ScriptedCaller([session.CallerMove(say=s) if isinstance(s, str) else s for s in said])


async def call(caller, target, **more):
    clock = more.pop("clock", None) or getattr(target, "clock", None) or Clock()
    if isinstance(target, Target):
        target.clock = clock
    tts = more.pop("tts", None) or speech.LocalTTS(engine="stub")
    return await session.run_session(caller, target, tts, clock=clock, **more)


def total_ms(result):
    return len(channels_of(result.wav)[0]) * 1000 / RATE


def cut_of(samples, turn):
    return samples[n_samples(turn.start_ms):n_samples(turn.end_ms)]


def assert_timing_is_measured(result):
    rows = [audio.Span(t.role, t.start_ms, t.end_ms) for t in result.turns]
    total = total_ms(result)
    assert result.timing in (audio.measure(rows, math.floor(total)), audio.measure(rows, math.ceil(total)))
    assert all(0 <= t.start_ms <= t.end_ms <= math.ceil(total) for t in result.turns)


async def test_a_two_turn_call_on_one_clock():
    clock = Clock()
    target = Target(answer("first reply", transcript="what the bot got"), answer("second reply", 1000), takes=1.234, clock=clock)
    result = await call(moves("good morning", "thank you"), target)
    assert result.ended == "caller_done" and result.error is None and result.mode == "local_simulated_voice"
    assert [t.role for t in result.turns] == ["caller", "agent", "caller", "agent"]
    c1, a1, c2, a2 = result.turns
    assert session.CALLER_PAUSE_MS == 400 and session.NO_REPLY_MS == 4000
    assert c1.start_ms == 400
    assert clock.reads == 4, "read once before and once after each reply"
    for caller, agent in ((c1, a1), (c2, a2)):
        assert abs((agent.start_ms - caller.end_ms) - 1234) <= 1
    assert abs(c2.start_ms - (a1.end_ms + 400)) <= 1
    assert abs((a1.end_ms - a1.start_ms) - 2000) <= 1
    assert (c1.content, c2.content, a1.content, a2.content) == ("good morning", "thank you", "first reply", "second reply")
    assert c1.heard_content == "what the bot got" and c2.heard_content is None
    assert a1.heard_content == "first reply" and not a1.interrupted
    left, right = channels_of(result.wav)
    assert np.array_equal(cut_of(right, a1), tone(500, 2000)[:len(cut_of(right, a1))])
    assert not right[:n_samples(a1.start_ms)].any() and not left[:n_samples(c1.start_ms)].any()
    assert result.timing.response_ms in ((1234, 1234), (1234, 1233), (1233, 1234), (1235, 1234), (1234, 1235))
    assert_timing_is_measured(result)
    assert [s.speaker for s in audio.spans(result.wav)][0] == "caller"


@pytest.mark.parametrize("conditions", [{}, {"noise": "cafe", "snr_db": 10.0, "phone_line": True, "seed": 3}], ids=["clean", "noisy"])
async def test_what_reached_the_target_is_the_left_channel_sample_for_sample(conditions):
    target = Target(answer())
    result = await call(moves("where is my parcel"), target, conditions=session.Conditions(**conditions))
    heard = audio.read_wav(target.heard[0].wav)
    left, _ = channels_of(result.wav)
    start = n_samples(result.turns[0].start_ms)
    assert len(heard) > n_samples(100) and np.array_equal(left[start:start + len(heard)], heard)
    assert target.heard[0].language == "en-IN" and target.heard[0].dtmf_digits == ""
    clean = audio.trim_silence(await stub("where is my parcel"))
    assert len(heard) == len(clean)
    assert np.array_equal(heard, clean) is (not conditions)
    assert (await speech.LocalSTT().transcribe(target.heard[0].wav)).text == "where is my parcel"


@pytest.mark.parametrize("say", ["my code is", ""], ids=["with-speech", "digits-only"])
async def test_keypad_digits_travel_beside_the_audio(say):
    target = Target(answer())
    result = await call(moves(session.CallerMove(say=say, dtmf="42#")), target,
                        conditions=session.Conditions(phone_line=True))
    heard, turn = target.heard[0], result.turns[0]
    assert heard.dtmf_digits == "42#" and turn.dtmf_digits == "42#"
    assert [e.digit for e in turn.dtmf_events] == ["4", "2", "#"]
    left, _ = channels_of(result.wav)
    for event in turn.dtmf_events:
        assert event.end_ms - event.start_ms == 100 and turn.start_ms <= event.start_ms and event.end_ms <= turn.end_ms
        assert_pair(left[n_samples(event.start_ms):n_samples(event.end_ms)], *KEYS[event.digit])
    spoken = audio.read_wav(heard.wav)
    assert len(spoken) <= n_samples(turn.dtmf_events[0].start_ms - turn.start_ms + 1), "tones are not in what was heard"
    got = await speech.LocalSTT().transcribe(heard.wav)
    assert got.text.split() == say.split()


async def test_tool_calls_are_kept_in_order_with_their_values():
    one = {"name": "lookup", "arguments": {"ids": [1, 2], "note": None, "rate": 1.5}, "output": "found"}
    two = {"name": "book", "arguments": "{\"slot\": 3}", "output": {"ok": True, "नाम": "क"}}
    three = {"name": "close", "arguments": {}, "output": None}
    target = Target(answer(tool_calls=[one, two]), answer(tool_calls=[three]))
    result = await call(moves("one", "two"), target)
    assert [t.role for t in result.turns] == ["caller", "agent", "caller", "agent"]
    assert list(result.tool_calls) == [{"turn": 1, **one}, {"turn": 1, **two}, {"turn": 3, **three}]


async def test_providers_and_mode_are_what_served():
    result = await call(moves("hello"), Target(answer()))
    assert result.providers["agent"] == {"provider": "test-bot", "model": "m1", "model_version": "v1"}
    tts = result.providers["caller_tts"]
    served = await speech.LocalTTS(engine="stub").synthesize("hello")
    assert (tts["provider"], tts["model"], tts["voice"]) == ("local-stub", served.model, served.voice)


async def test_no_reply_leaves_silence_and_an_unanswered_turn():
    target = Target(None, answer())
    result = await call(moves("are you there", "hello again"), target)
    assert [t.role for t in result.turns] == ["caller", "caller", "agent"]
    first, second, _ = result.turns
    assert second.start_ms - first.end_ms >= 4000 - 1
    left, right = channels_of(result.wav)
    gap = slice(n_samples(first.end_ms + 1), n_samples(second.start_ms - 1))
    assert not left[gap].any() and not right[gap].any()
    assert result.timing.unanswered_turns == 1
    assert_timing_is_measured(result)
    last = await call(moves("anybody"), Target(None))
    assert [t.role for t in last.turns] == ["caller"] and total_ms(last) >= last.turns[0].end_ms + 4000 - 1
    assert last.timing.unanswered_turns == 1


class Watching:
    """Says the next line, keeping a copy of the turns it was shown."""

    def __init__(self, *lines):
        self.lines, self.seen = list(lines), []

    async def next(self, turns):
        self.seen.append(list(turns))
        return session.CallerMove(say=self.lines.pop(0)) if self.lines else None


async def test_an_interruption_cuts_the_agent_before_the_caller_decides():
    caller = Watching("tell me the plan", "stop there")
    target = Target(answer(TEXT, 4000, transcript="tell me the plan"), answer("fine", 1000))
    result = await call(caller, target, conditions=session.Conditions(interrupt_ms={2: 2100}))
    shown = caller.seen[1][-1]
    assert shown.role == "agent" and shown.interrupted is True and shown.heard_content == "one two three four"
    _, agent, second, _ = result.turns
    assert agent.interrupted and agent.heard_content == "one two three four" and agent.content == TEXT
    assert abs(second.start_ms - (agent.start_ms + 2100)) <= 0
    assert agent.end_ms - agent.start_ms == 2115
    assert result.timing.talk_over_ms == (-15,)
    _, right = channels_of(result.wav)
    original = tone(500, 4000)
    start = n_samples(agent.start_ms)
    assert np.array_equal(right[start:start + n_samples(2100)], original[:n_samples(2100)])
    assert not right[start + n_samples(2115):start + n_samples(2600)].any(), "the agent goes on after the cut"
    assert_timing_is_measured(result)


async def test_an_interruption_point_after_the_reply_interrupts_nothing():
    result = await call(moves("first", "second"), Target(answer(TEXT, 2000), answer()),
                        conditions=session.Conditions(interrupt_ms={2: 5000}))
    _, agent, second, _ = result.turns
    assert not agent.interrupted and agent.heard_content == TEXT
    assert abs(second.start_ms - (agent.end_ms + 400)) <= 1 and result.timing.talk_over_ms == ()


async def test_extra_silence_before_a_turn():
    result = await call(moves("first", "second"), Target(answer(), answer()),
                        conditions=session.Conditions(silence_ms={2: 3500}))
    _, agent, second, _ = result.turns
    assert abs(second.start_ms - (agent.end_ms + 3900)) <= 1
    assert len(result.timing.dead_air) == 1
    assert_timing_is_measured(result)


async def test_max_turns_counts_caller_turns():
    result = await call(moves("a", "b", "c", "d"), Target(), max_turns=2)
    assert result.ended == "max_turns" and [t.role for t in result.turns] == ["caller", "agent", "caller", "agent"]


@pytest.mark.parametrize("error", [TargetError("The bot answered 500"), speech.SpeechError("deepgram answered 500"),
                                   audio.AudioError("Not a 16 kHz WAV"), llm.LLMError("The model did not answer")],
                         ids=["target", "speech", "audio", "llm"])
async def test_an_error_ends_the_call_and_keeps_what_was_said(error):
    tool = {"name": "lookup", "arguments": {}, "output": "x"}
    target = Target(answer("first reply", tool_calls=[tool]), error)
    result = await call(moves("good morning", "one more thing"), target)
    assert result.ended == "error" and result.error == str(error)
    assert [t.role for t in result.turns] == ["caller", "agent", "caller"]
    assert list(result.tool_calls) == [{"turn": 1, **tool}]
    left, _ = channels_of(result.wav)
    heard = audio.read_wav(target.heard[1].wav)
    start = n_samples(result.turns[2].start_ms)
    assert np.array_equal(left[start:start + len(heard)], heard)
    assert_timing_is_measured(result)


async def test_a_failing_caller_voice_is_an_error_result_and_other_exceptions_propagate():
    class Broken:
        async def synthesize(self, text, language="en-IN"):
            raise speech.SpeechError("cartesia answered 500")

    result = await call(moves("hello"), Target(), tts=Broken())
    assert result.ended == "error" and result.error == "cartesia answered 500" and result.turns == ()
    with pytest.raises(ZeroDivisionError):
        await call(moves("hello"), Target(ZeroDivisionError("a bug")))


# The chat target and the audio endpoint


async def heard_of(text, digits=""):
    pcm = audio.trim_silence(await stub(text)) if text else silence(0)
    return session.Heard(audio.write_wav(pcm), digits, "en-IN")


def chat(net, secret=KEY, *, stt=None, tts=None, **target):
    return session.ChatVoiceTarget({"url": BOT, **target}, secret, stt=stt or speech.LocalSTT(),
                                   tts=tts or speech.LocalTTS(engine="stub"), variables={"name": "Test Person"})


async def test_the_chat_target_hears_speaks_and_keeps_one_session(net):
    tool = {"name": "lookup", "arguments": {"n": 1}, "output": {"eta": "friday"}}
    net.answer = lambda call: httpx.Response(200, json={"content": "it arrives friday", "tool_calls": [tool]})
    bot = chat(net)
    assert bot.mode == "local_simulated_voice"
    got = await bot.reply(await heard_of("where is my parcel"))
    await bot.reply(await heard_of("my number is", "42#"))
    await bot.reply(await heard_of("", "7*"))
    bodies = [sent_json(c) for c in net.calls]
    assert [b["message"] for b in bodies] == ["where is my parcel", "my number is 42#", "7*"]
    assert len({b["session_id"] for b in bodies}) == 1 and bodies[0]["session_id"]
    assert all(b["variables"] == {"name": "Test Person"} for b in bodies)
    assert all(c["url"] == BOT and c["headers"]["authorization"] == f"Bearer {KEY}" for c in net.calls)
    assert got.content == "it arrives friday" and got.transcript == "where is my parcel" and got.tool_calls == [tool]
    assert {"stt", "target", "tts"} <= set(got.timings_ms) and all(isinstance(v, int) and v >= 0 for v in got.timings_ms.values())
    assert (await speech.LocalSTT().transcribe(got.wav)).text == "it arrives friday"
    providers = bot.providers()
    assert providers["stt"]["provider"] == "local-stub" and providers["tts"]["provider"] == "local-stub"
    other = chat(net, session_field="conversation_ref", header_name="X-Bot-Key")
    await other.reply(await heard_of("hello"))
    assert net.calls[-1]["headers"]["x-bot-key"] == KEY
    assert sent_json(net.calls[-1])["conversation_ref"] != bodies[0]["session_id"]


async def test_the_chat_target_does_not_call_the_bot_with_nothing(net):
    assert await chat(net).reply(session.Heard(audio.write_wav(silence(800)), "", "en-IN")) is None
    assert net.calls == []


class OtherSTT:
    async def transcribe(self, wav, language="en-IN"):
        return speech.Transcript("hello", (), "other-stt", "ear-2", "served-9", language)


class OtherTTS:
    async def synthesize(self, text, language="en-IN"):
        return speech.Speech(wav_bytes(tone(440, 100)), "other-tts", "mouth-3", "voice-that-served")


async def test_the_chat_target_names_the_providers_that_served(net):
    net.answer = lambda call: httpx.Response(200, json={"content": "hi"})
    bot = chat(net, stt=OtherSTT(), tts=OtherTTS())
    await bot.reply(await heard_of("hello"))
    providers = bot.providers()
    assert providers["stt"] == {"provider": "other-stt", "model": "ear-2", "model_version": "served-9"}
    assert providers["tts"] == {"provider": "other-tts", "model": "mouth-3", "voice": "voice-that-served"}


def audio_bot_answer(**extra):
    body = {"audio": base64.b64encode(wav_bytes(tone(500, 400))).decode(), **extra}
    return lambda call: httpx.Response(200, json=body)


async def test_the_audio_endpoint_gets_the_audio_and_the_digits(net):
    tool = {"name": "lookup", "arguments": {"n": 1}, "output": "friday"}
    net.answer = audio_bot_answer(content="it arrives friday", transcript="where is it", tool_calls=[tool])
    bot = session.AudioVoiceTarget(BOT, KEY, variables={"name": "Test Person"})
    assert bot.mode == "native_audio"
    heard = await heard_of("where is my parcel", "9#")
    got = await bot.reply(heard)
    await bot.reply(heard)
    first, second = (sent_json(c) for c in net.calls)
    assert net.calls[0]["method"] == "POST" and net.calls[0]["url"] == BOT
    assert net.calls[0]["headers"]["authorization"] == f"Bearer {KEY}"
    assert set(first) == {"session_id", "audio", "dtmf", "language", "variables"}
    assert base64.b64decode(first["audio"]) == heard.wav
    assert first["dtmf"] == "9#" and first["language"] == "en-IN" and first["variables"] == {"name": "Test Person"}
    assert first["session_id"] and first["session_id"] == second["session_id"]
    assert got.content == "it arrives friday" and got.transcript == "where is it" and got.tool_calls == [tool]
    assert np.array_equal(audio.read_wav(got.wav), tone(500, 400))


async def test_the_audio_endpoint_without_text_is_transcribed(net):
    reply = await speech.LocalTTS(engine="stub").synthesize("see you on friday")
    net.answer = lambda call: httpx.Response(200, json={"audio": base64.b64encode(reply.wav).decode()})
    got = await session.AudioVoiceTarget(BOT, None, stt=speech.LocalSTT()).reply(await heard_of("bye"))
    assert got.content == "see you on friday" and got.transcript is None
    assert "authorization" not in net.calls[0]["headers"]


@pytest.mark.parametrize("kind", ["chat", "audio"])
async def test_a_target_that_echoes_the_key_leaks_it_nowhere(net, caplog, kind):
    caplog.set_level(logging.DEBUG)
    tool = {"name": f"used {KEY}", "arguments": {KEY: [f"Bearer {KEY}"]}, "output": f"key={KEY}"}
    if kind == "chat":
        net.answer = lambda call: httpx.Response(200, json={"content": f"your key is {KEY}", "tool_calls": [tool]})
        bot = chat(net)
    else:
        net.answer = audio_bot_answer(content=f"your key is {KEY}", transcript=f"I got {KEY}", tool_calls=[tool])
        bot = session.AudioVoiceTarget(BOT, KEY)
    assert KEY not in repr(bot) and KEY not in str(bot)
    result = await call(moves("hello"), bot)
    assert result.ended == "caller_done" and [t.role for t in result.turns] == ["caller", "agent"]
    assert KEY not in repr(result) and KEY not in str(result) and KEY not in caplog.text
    assert KEY.encode() not in result.wav


@pytest.mark.parametrize("failure", list(FAILURES))
@pytest.mark.parametrize("kind", ["chat", "audio"])
async def test_a_failing_target_leaks_nothing(net, caplog, kind, failure):
    caplog.set_level(logging.DEBUG)
    net.answer = FAILURES[failure][0]
    bot = chat(net) if kind == "chat" else session.AudioVoiceTarget(BOT, KEY)
    with pytest.raises(Exception) as got:
        await bot.reply(await heard_of("hello"))
    assert_no_key(got.value, caplog)
    result = await call(moves("hello"), bot)
    assert result.ended == "error" and [t.role for t in result.turns] == ["caller"]
    assert result.error and KEY not in repr(result) and BODY_MARK not in repr(result)


# The model-driven caller


class Asked(Exception):
    pass


@pytest.fixture
def model_calls(monkeypatch):
    calls = []

    async def chat_json(cfg, messages, **kwargs):
        calls.append({"cfg": cfg, "messages": messages, **kwargs})
        raise Asked()

    monkeypatch.setattr(llm, "chat_json", chat_json)
    if hasattr(session, "chat_json"):
        monkeypatch.setattr(session, "chat_json", chat_json)
    return calls


def llm_caller():
    return session.LLMCaller(llm.LLMConfig("openai", "test-model", api_key=KEY), persona="a patient retired librarian",
                             goal="move the delivery to thursday", variables={"parcel_id": "PX-40913"})


async def test_the_llm_caller_sees_only_what_it_heard(model_calls):
    turns = [session.VoiceTurn("caller", "I want to change my delivery", 400, 2000, "I want to change my delivery"),
             session.VoiceTurn("agent", "certainly albatross but mongoose tariff applies", 3000, 4015, "certainly albatross",
                               interrupted=True)]
    with pytest.raises(Asked):
        await llm_caller().next(turns)
    (asked,) = model_calls
    assert asked["data_class"] == "test_conversation"
    prompt = json.dumps(asked["messages"], ensure_ascii=False, default=str)
    for part in ("a patient retired librarian", "move the delivery to thursday", "PX-40913", "certainly albatross"):
        assert part in prompt, part
    assert "mongoose" not in prompt and "tariff" not in prompt and KEY not in prompt


async def test_the_llm_caller_in_a_call_never_sees_tool_calls_or_unheard_words(monkeypatch):
    prompts = []
    caller = llm_caller()

    async def chat_json(cfg, messages, **kwargs):
        prompts.append(json.dumps(messages, ensure_ascii=False, default=str))
        raise llm.LLMError("The model did not answer")

    monkeypatch.setattr(llm, "chat_json", chat_json)
    if hasattr(session, "chat_json"):
        monkeypatch.setattr(session, "chat_json", chat_json)

    class Opening:
        def __init__(self):
            self.first = True

        async def next(self, turns):
            if self.first:
                self.first = False
                return session.CallerMove(say="hello")
            return await caller.next(turns)

    tool = {"name": "secretledger", "arguments": {"a": "walrusvalue"}, "output": "pelicanoutput"}
    target = Target(answer("certainly albatross but mongoose tariff applies today okay", 4000, tool_calls=[tool]))
    result = await call(Opening(), target, conditions=session.Conditions(interrupt_ms={2: 1100}))
    assert result.ended == "error" and result.error == "The model did not answer"
    assert [t.role for t in result.turns] == ["caller", "agent"] and result.turns[1].interrupted
    (prompt,) = prompts
    assert "certainly albatross" in prompt
    for hidden in ("mongoose", "tariff", "secretledger", "walrusvalue", "pelicanoutput"):
        assert hidden not in prompt, hidden


# The audio judge


class Ear:
    name = "test-ear"

    def __init__(self, reply="{}"):
        self.reply, self.asked = reply, []

    async def ask(self, system, text, clips):
        self.asked.append((system, text, list(clips)))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


# Caller 400-1400, agent 2000-4000 (600 ms later), caller again from 3500: talking over the agent's last 500 ms.
TALK = stereo(join(silence(400), tone(300, 1000), silence(2100), tone(300, 1000), silence(500)),
              join(silence(2000), tone(500, 2000), silence(1000)))
SCORES = dict(zip(audio_judge.DIMENSIONS, (5, 4, 3, 2, 1)))


def nested(scores):
    return {"scores": {d: {"score": s, "reason": f"why {d}"} for d, s in scores.items()}}


def flat(scores):
    return {d: {"score": s, "reason": f"why {d}"} for d, s in scores.items()}


async def reply_shape():
    """The contract does not freeze the JSON the model answers with: take whichever of the two plain shapes is read."""
    for shape in (flat, nested):
        got = await audio_judge.judge_audio(TALK, model=Ear(json.dumps(shape(SCORES))), data_class="synthetic")
        if got.status == "scored":
            return shape
    pytest.skip("the judge's reply shape is not one of the two this file can write")


def assert_not_judged(got):
    assert got.status == "could_not_judge" and got.scores == {} and got.reason and got.verdict_role == "observational"


async def test_the_judge_gets_two_mono_clips_on_one_clock_and_never_the_stereo_file():
    ear = Ear()
    await audio_judge.judge_audio(TALK, model=ear, data_class="synthetic")
    ((_, text, clips),) = ear.asked
    assert audio_judge.DIMENSIONS == ("tone", "empathy", "pacing", "clarity", "interruption_handling")
    assert sorted(c.speaker for c in clips) == ["agent", "caller"]
    left, right = channels_of(TALK)
    for clip in clips:
        channels, rate, width, frames = parse_wav(clip.wav)
        assert (channels, rate, width) == (1, RATE, 2) and clip.wav != TALK
        assert np.array_equal(frames[:, 0], right if clip.speaker == "agent" else left)
    numbers = [abs(float(n)) for n in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", " "))]
    for want in (600, 500):  # the response time and the talk-over, in ms or in seconds
        assert any(abs(n - want) <= 40 or abs(n - want / 1000) <= 0.04 for n in numbers), (want, text)


async def test_the_judge_scores():
    shape = await reply_shape()
    got = await audio_judge.judge_audio(TALK, model=Ear(json.dumps(shape(SCORES))), data_class="masked")
    assert got.status == "scored" and got.verdict_role == "observational" and got.model == "test-ear"
    assert {d: s.score for d, s in got.scores.items()} == SCORES
    assert got.scores["tone"].reason == "why tone"


@pytest.mark.parametrize("bad", [0, 6, -1, 3.5, None, "good", "missing"])
async def test_a_bad_or_missing_score_is_not_judged(bad):
    shape = await reply_shape()
    scores = {**SCORES, "pacing": bad}
    if bad == "missing":
        del scores["pacing"]
    assert_not_judged(await audio_judge.judge_audio(TALK, model=Ear(json.dumps(shape(scores))), data_class="synthetic"))


@pytest.mark.parametrize("reply", ["", "the agent sounded fine", "{", "[]", "{}", "null", RuntimeError("boom"),
                                   llm.LLMError("no"), httpx.ConnectError("down")],
                         ids=["empty", "prose", "cut", "list", "object", "null", "runtime", "llm", "network"])
async def test_an_unreadable_reply_or_a_model_failure_is_not_judged(reply):
    assert_not_judged(await audio_judge.judge_audio(TALK, model=Ear(reply), data_class="synthetic"))


@pytest.mark.parametrize("recording", [
    stereo(tone(300, 1000), tone(300, 1000)),
    wav_bytes(tone(300, 1000)),
    b"not a recording",
    b"",
], ids=["one-mix-twice", "mono", "text", "empty"])
async def test_without_two_distinct_channels_nothing_is_asked(recording):
    ear = Ear()
    assert_not_judged(await audio_judge.judge_audio(recording, model=ear, data_class="synthetic"))
    assert ear.asked == []


async def test_without_a_model_the_judge_says_so(net):
    got = await audio_judge.judge_audio(TALK, model=None, data_class="synthetic")
    assert_not_judged(got)
    assert "model" in got.reason.lower() and "configur" in got.reason.lower()
    assert net.calls == []


@pytest.mark.parametrize("data_class", ["raw", "source_code", "something_else"])
async def test_a_real_recording_never_reaches_a_model(data_class):
    ear = Ear()
    for model in (ear, None):
        with pytest.raises(llm.MaskingBlockedError):
            await audio_judge.judge_audio(TALK, model=model, data_class=data_class)
    assert ear.asked == []


def test_a_verdict_is_only_ever_observational():
    assert {f.name for f in dataclasses.fields(audio_judge.AudioVerdict)} == {"status", "scores", "reason", "model", "verdict_role"}
    try:
        got = audio_judge.AudioVerdict(status="scored", scores={}, reason="", model="m", verdict_role="pass_fail")
    except (TypeError, ValueError):
        got = audio_judge.AudioVerdict(status="scored", scores={}, reason="", model="m")
    assert got.verdict_role == "observational"
    with pytest.raises((AttributeError, TypeError)):
        got.verdict_role = "pass_fail"


@pytest.mark.parametrize("base_url,url", [("", "https://api.openai.com/v1/chat/completions"),
                                          ("https://models.example.test/v1", "https://models.example.test/v1/chat/completions")])
async def test_the_openai_audio_model_request(net, base_url, url):
    net.answer = lambda call: httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "the raw text"}}]})
    model = audio_judge.OpenAIAudioModel(llm.LLMConfig("openai", "ear-model", api_key=KEY, base_url=base_url))
    clips = [audio_judge.AudioClip("agent", wav_bytes(tone(500, 100))), audio_judge.AudioClip("caller", wav_bytes(tone(300, 100)))]
    assert await model.ask("the system words", "the measured numbers", clips) == "the raw text"
    (sent,) = net.calls
    assert sent["method"] == "POST" and sent["url"] == url and sent["https_unless_private"] is True
    assert sent["headers"]["authorization"] == f"Bearer {KEY}"
    body = sent_json(sent)
    assert body["model"] == "ear-model"
    everything = json.dumps(body["messages"])
    assert "the system words" in everything and "the measured numbers" in everything
    parts = [p for m in body["messages"] if isinstance(m["content"], list) for p in m["content"]]
    at = [i for i, p in enumerate(parts) if p["type"] == "input_audio"]
    assert len(at) == 2
    for i, clip in zip(at, clips):
        assert parts[i] == {"type": "input_audio", "input_audio": {"data": base64.b64encode(clip.wav).decode(), "format": "wav"}}
        assert parts[i - 1]["type"] == "text" and clip.speaker in parts[i - 1]["text"].lower()
    assert KEY not in repr(model) and KEY not in str(model)


@pytest.mark.parametrize("failure", list(FAILURES))
async def test_the_openai_audio_model_failure_leaks_nothing(net, caplog, failure):
    caplog.set_level(logging.DEBUG)
    net.answer, said = FAILURES[failure]
    model = audio_judge.OpenAIAudioModel(llm.LLMConfig("openai", "ear-model", api_key=KEY))
    with pytest.raises(Exception) as got:
        await model.ask("s", "t", [audio_judge.AudioClip("agent", wav_bytes(tone(500, 100)))])
    assert said in str(got.value), str(got.value)
    assert_no_key(got.value, caplog)
    verdict = await audio_judge.judge_audio(TALK, model=model, data_class="synthetic")
    assert_not_judged(verdict)
    assert KEY not in repr(verdict) and BODY_MARK not in repr(verdict) and KEY not in caplog.text
