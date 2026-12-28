# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The sound of a simulated call: WAV handling, the line and the room, keypad tones, interruption and timing."""
import struct
import time

import numpy as np
import pytest

from app.voice_sim import audio
from app.voice_sim.audio import RATE, Span, Word


def tone(hz: float, ms: int, amplitude: int = 8000) -> np.ndarray:
    return (amplitude * np.sin(2 * np.pi * hz * np.arange(ms * 16) / RATE)).astype(np.int16)


def silence(ms: int) -> np.ndarray:
    return np.zeros(ms * 16, np.int16)


def wav_with(data: bytes, size: int, channels: int = 1, rate: int = RATE, extra: bytes = b"") -> bytes:
    fmt = struct.pack("<HHIIHH", 1, channels, rate, rate * 2 * channels, 2 * channels, 16)
    return b"RIFF\0\0\0\0WAVEfmt " + struct.pack("<I", 16) + fmt + extra + b"data" + struct.pack("<I", size) + data


def test_wav_round_trip_streaming_headers_and_extra_chunks():
    pcm = tone(440, 100)
    assert np.array_equal(audio.read_wav(audio.write_wav(pcm)), pcm)
    for size in (0, 0x7FFFFFFF, 0xFFFFFFFF):
        assert np.array_equal(audio.read_wav(wav_with(pcm.tobytes(), size)), pcm)
    listed = wav_with(pcm.tobytes(), len(pcm) * 2, extra=b"LIST" + struct.pack("<I", 3) + b"abc\0")
    assert np.array_equal(audio.read_wav(listed), pcm)


@pytest.mark.parametrize("data", [b"", b"nonsense", wav_with(b"", 0)[:30], wav_with(b"\0\0", 100),
                                  wav_with(b"\0\0", 2, channels=2), wav_with(b"\0\0", 2, rate=8000)])
def test_wav_refuses_what_it_does_not_take(data):
    with pytest.raises(audio.AudioError):
        audio.read_wav(data)


def test_stereo_pads_the_shorter_side():
    a, b = tone(440, 100), tone(600, 40)
    left, right = audio.split_stereo(audio.write_stereo(a, b))
    assert np.array_equal(left, a)
    assert np.array_equal(right[:len(b)], b) and not right[len(b):].any()


def test_trim_and_active_rms_ignore_silence():
    clip = np.concatenate([silence(500), tone(440, 1000), silence(9000)])
    assert abs(len(audio.trim_silence(clip)) - 16000) <= 320
    assert audio.active_rms(clip) == pytest.approx(8000 / 2 ** 0.5, rel=0.05)
    assert audio.active_rms(silence(100)) == 0.0
    assert len(audio.trim_silence(silence(100))) == 0


@pytest.mark.parametrize("snr", [10, 15, 20])
def test_noise_is_the_asked_ratio_below_the_speech_not_the_pauses(snr):
    clip = np.concatenate([tone(440, 1000), silence(4000)])
    noise = audio.mix_noise(clip, snr, seed=1).astype(float) - clip
    assert 20 * np.log10(audio.active_rms(clip) / np.sqrt(np.mean(noise ** 2))) == pytest.approx(snr, abs=0.5)
    assert np.sqrt(np.mean(noise[20000:] ** 2)) > 0


def test_noise_is_repeatable_never_clips_and_needs_a_number():
    clip = tone(440, 500, 32767)
    mixed = audio.mix_noise(clip, 10, "traffic", seed=3)
    assert mixed.tobytes() == audio.mix_noise(clip, 10, "traffic", seed=3).tobytes()
    assert mixed.tobytes() != audio.mix_noise(clip, 10, "traffic", seed=4).tobytes()
    assert np.abs(mixed.astype(int)).max() <= 32767
    assert np.array_equal(audio.mix_noise(silence(100), 10), silence(100))
    with pytest.raises(audio.AudioError):
        audio.mix_noise(clip, float("nan"))


def test_phone_line_keeps_the_band_without_delay_or_aliases():
    def rms(x):
        return np.sqrt(np.mean(x[1000:-1000].astype(float) ** 2))

    low, high = tone(1000, 500), tone(6000, 500)
    out = audio.phone_line(low)
    assert len(out) == len(low)
    assert abs(20 * np.log10(rms(out) / rms(low))) < 1
    assert 20 * np.log10(rms(audio.phone_line(high)) / rms(high)) < -30
    assert np.abs(out.astype(float) - low)[1000:-1000].max() < 800  # a delayed copy would be far off
    assert len(audio.phone_line(silence(0))) == 0


def test_dtmf():
    pcm, events = audio.dtmf("4#a", start_ms=100)
    assert len(pcm) == 450 * 16
    assert [(e.digit, e.start_ms, e.end_ms, e.low_hz, e.high_hz) for e in events] == [
        ("4", 100, 200, 770, 1209), ("#", 250, 350, 941, 1477), ("A", 400, 500, 697, 1633)]
    assert audio.dtmf("")[1] == ()
    with pytest.raises(audio.AudioError):
        audio.dtmf("4x")


def test_cut_agent_fades_and_keeps_whole_words():
    agent, text = tone(440, 1000), "one  two three four"
    cut = audio.cut_agent(agent, text, 500)
    assert (len(cut.agent), cut.heard_content, cut.interrupted) == (515 * 16, "one  two", True)
    assert np.array_equal(cut.agent[:8000], agent[:8000]) and abs(int(cut.agent[-1])) < 50
    words = [Word(w, i * 100, i * 100 + 90) for i, w in enumerate(text.split())]
    assert audio.cut_agent(agent, text, 195, words).heard_content == "one  two"
    assert audio.cut_agent(agent, text, 1000).interrupted is False
    assert audio.cut_agent(agent, text, 0).heard_content == ""


def test_spans_join_short_pauses_only():
    caller = np.concatenate([tone(440, 500), silence(200), tone(440, 500), silence(600), tone(440, 200)])
    found = audio.spans(audio.write_stereo(caller, np.concatenate([silence(2500), tone(440, 300)])))
    assert [(s.speaker, s.start_ms, s.end_ms) for s in found] == [("caller", 0, 1200), ("caller", 1800, 2000), ("agent", 2500, 2800)]


def test_measure():
    timing = audio.measure([
        Span("caller", 400, 1000), Span("agent", 1500, 3000), Span("caller", 2985, 4000),  # talks over by 15
        Span("agent", 3800, 4500), Span("caller", 4900, 5500),  # never answered, then dead air
        Span("caller", 10000, 11000),  # goodbye
    ], 11000)
    assert timing.response_ms == (500, -200)
    assert (timing.avg_ms, timing.p50_ms, timing.p95_ms, timing.max_ms) == (150, -200, 500, 500)
    assert timing.talk_over_ms == (-15,)
    assert timing.dead_air == ((5500, 10000),)
    assert timing.unanswered_turns == 1
    assert audio.measure([], 100).avg_ms is None


def test_a_ten_minute_call_measures_quickly():
    side = np.tile(np.concatenate([tone(440, 2000), silence(1000)]), 200)
    data = audio.write_stereo(side, side)
    began = time.perf_counter()
    audio.measure(audio.spans(data), 600_000)
    assert time.perf_counter() - began < 2


def test_two_who_start_together_are_two_turns():
    timing = audio.measure([Span("caller", 0, 1000), Span("agent", 1500, 1515), Span("caller", 1500, 2000), Span("agent", 2500, 3000)], 3000)
    assert timing.response_ms == (500, 500) and timing.talk_over_ms == (-15,)


def test_an_impossible_noise_level_is_refused():
    for snr in (7000, -7000, float("nan"), float("inf")):
        with pytest.raises(audio.AudioError):
            audio.mix_noise(tone(500, 100), snr)


def test_a_streaming_header_with_an_unusual_size_is_read():
    wav = bytearray(audio.write_wav(tone(500, 100)))
    for size in (0x7FFFF000, 0x7FFFFFDB):
        wav[40:44] = struct.pack("<I", size)
        assert len(audio.read_wav(bytes(wav))) == 1600


def test_a_caller_who_makes_no_sound_talks_over_nobody():
    assert audio.measure([Span("caller", 400, 400), Span("agent", 400, 2680)], 2680).talk_over_ms == ()
