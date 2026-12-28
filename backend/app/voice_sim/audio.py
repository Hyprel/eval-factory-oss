# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The sound of a simulated call: WAV in and out, what a phone line and a noisy room do to speech, keypad tones, an
interrupted agent, and the timing that can be measured from the result. All of it 16 kHz 16-bit PCM and numpy, so a call
sounds and measures the same on every machine."""
from __future__ import annotations

import audioop
import io
import math
import re
import struct
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

RATE = 16000
PER_MS = RATE // 1000
FRAME = 20 * PER_MS
PAUSE_MS = 300  # a shorter pause is inside one stretch of speech
DEAD_AIR_MS = 3000
FADE_MS = 15
Pcm = npt.NDArray[np.int16]
Speaker = Literal["caller", "agent"]
NoiseKind = Literal["ambient", "cafe", "traffic"]


class AudioError(ValueError):
    pass


def _clip(samples: np.ndarray) -> Pcm:
    return np.clip(np.rint(samples), -32768, 32767).astype(np.int16)


# WAV

def _read(data: bytes, channels: int) -> Pcm:
    """Read by hand: `wave` cannot take the streaming headers speech services send, which do not know their length."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioError("not a WAV file")
    pos, fmt = 12, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "little")
        body = pos + 8
        if cid == b"data":
            if size == 0 or size >= 0x7FFFF000:  # not known when the header was sent
                size = len(data) - body
            if fmt is None or size > len(data) - body:
                raise AudioError("the WAV header is incomplete or the file is cut short")
            samples = np.frombuffer(data, "<i2", count=size // (2 * channels) * channels, offset=body)
            return samples.astype(np.int16)
        if cid == b"fmt ":
            if size < 16 or body + size > len(data):
                raise AudioError("the WAV header is cut short")
            tag, found, rate, _, _, bits = struct.unpack_from("<HHIIHH", data, body)
            if tag == 0xFFFE and size >= 40:  # WAVE_FORMAT_EXTENSIBLE: the real format leads the GUID
                tag = int.from_bytes(data[body + 24:body + 26], "little")
            fmt = (tag, found, rate, bits)
            if fmt != (1, channels, RATE, 16):
                raise AudioError(f"the WAV must be 16 kHz 16-bit PCM with {channels} channel(s)")
        pos = body + size + (size & 1)
    raise AudioError("the WAV has no audio data")


def _write(samples: np.ndarray, channels: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.astype("<i2").tobytes())
    return out.getvalue()


def read_wav(data: bytes) -> Pcm:
    return _read(data, 1)


def write_wav(pcm: Pcm) -> bytes:
    return _write(pcm, 1)


def write_stereo(caller: Pcm, agent: Pcm) -> bytes:
    both = np.zeros((max(len(caller), len(agent)), 2), np.int16)
    both[:len(caller), 0] = caller
    both[:len(agent), 1] = agent
    return _write(both, 2)


def split_stereo(data: bytes) -> tuple[Pcm, Pcm]:
    """(caller, agent): left and right."""
    both = _read(data, 2).reshape(-1, 2)
    return both[:, 0].copy(), both[:, 1].copy()


# where the speech is

def _active(pcm: Pcm) -> np.ndarray:
    """One flag per 20 ms frame: within 35 dB of the loudest frame and above a floor no speech is under."""
    if not len(pcm):
        return np.zeros(0, bool)
    padded = np.zeros(-(-len(pcm) // FRAME) * FRAME, np.float32)
    padded[:len(pcm)] = pcm
    frames = padded.reshape(-1, FRAME)
    rms = np.sqrt(np.einsum("ij,ij->i", frames, frames) / FRAME)
    return rms > max(30.0, float(rms.max()) * 10 ** (-35 / 20))


def speech_in(pcm: Pcm) -> tuple[Pcm, int]:
    """The audio without the silence around it, and how many samples were dropped before it."""
    at = np.flatnonzero(_active(pcm))
    if not len(at):
        return pcm[:0], 0
    first = int(at[0]) * FRAME
    return pcm[first:(int(at[-1]) + 1) * FRAME], first


def trim_silence(pcm: Pcm) -> Pcm:
    return speech_in(pcm)[0]


def active_rms(pcm: Pcm) -> float:
    samples = pcm[np.repeat(_active(pcm), FRAME)[:len(pcm)]].astype(np.float64)
    return float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0


# the room and the line

def _noise(n: int, kind: NoiseKind, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed & 0xFFFFFFFF, ("ambient", "cafe", "traffic").index(kind)])
    spectrum = np.fft.rfft(rng.standard_normal(n))
    hz = np.fft.rfftfreq(n, 1 / RATE)
    if kind == "ambient":  # hum and air: falls away with frequency
        shape = 1 / np.sqrt(np.maximum(hz, 50))
    elif kind == "cafe":  # voices: the speech band
        shape = ((hz > 250) & (hz < 3000)) + 0.02
    else:  # engines and tyres: rumble
        shape = 1 / (1 + (hz / 200) ** 2)
    shape[0] = 0
    return np.fft.irfft(spectrum * shape, n)


def mix_noise(pcm: Pcm, snr_db: float, kind: NoiseKind = "cafe", seed: int = 0) -> Pcm:
    """Noise under the whole clip, `snr_db` below the speech (not below the average, which pauses would pull down)."""
    if not abs(snr_db) <= 100:  # nor NaN
        raise AudioError("the signal to noise ratio must be between -100 and 100 dB")
    speech = active_rms(pcm)
    if not speech:
        return pcm.copy()
    noise = _noise(len(pcm), kind, seed)
    noise *= speech / 10 ** (snr_db / 20) / max(float(np.sqrt(np.mean(noise ** 2))), 1e-12)
    mixed = pcm + noise
    return _clip(mixed * min(1.0, 32767 / max(float(np.abs(mixed).max()), 1.0)))  # both down together: the ratio holds


# windowed sinc, cut at 3.7 kHz: under the 4 kHz that 8 kHz sampling can carry
_TAPS = 127
_LOWPASS = np.sinc(2 * 3700 / RATE * (np.arange(_TAPS) - _TAPS // 2)) * np.hamming(_TAPS)
_LOWPASS /= _LOWPASS.sum()


def _lowpass(samples: np.ndarray) -> np.ndarray:
    return np.convolve(samples, _LOWPASS)[_TAPS // 2:_TAPS // 2 + len(samples)]  # without the filter's delay


def phone_line(pcm: Pcm) -> Pcm:
    """8 kHz G.711 mu-law and back."""
    if not len(pcm):
        return pcm.copy()
    narrow = _clip(_lowpass(pcm)[::2])
    decoded = audioop.ulaw2lin(audioop.lin2ulaw(narrow.tobytes(), 2), 2)
    wide = np.zeros(len(pcm))
    wide[::2] = np.frombuffer(decoded, np.int16)
    return _clip(_lowpass(wide) * 2)


# keypad

@dataclass(frozen=True)
class DtmfEvent:
    digit: str
    start_ms: int
    end_ms: int
    low_hz: int
    high_hz: int


DTMF_KEYS = ("123A", "456B", "789C", "*0#D")
_ROWS, _COLUMNS = (697, 770, 852, 941), (1209, 1336, 1477, 1633)
_TONE_MS, _GAP_MS = 100, 50


def dtmf(digits: str, *, start_ms: int = 0) -> tuple[Pcm, tuple[DtmfEvent, ...]]:
    t = np.arange(_TONE_MS * PER_MS) / RATE
    silence = np.zeros(_GAP_MS * PER_MS, np.int16)
    parts, events = [np.zeros(0, np.int16)], []
    for i, key in enumerate(digits):
        digit = key.upper() if key in "abcd" else key
        row = next((r for r, keys in enumerate(DTMF_KEYS) if digit in keys), None)
        if row is None:
            raise AudioError("a keypad digit must be one of 0-9, *, # or A-D")
        low, high = _ROWS[row], _COLUMNS[DTMF_KEYS[row].index(digit)]
        parts += [_clip(8000 * (np.sin(2 * np.pi * low * t) + np.sin(2 * np.pi * high * t))), silence]
        at = start_ms + i * (_TONE_MS + _GAP_MS)
        events.append(DtmfEvent(digit, at, at + _TONE_MS, low, high))
    return np.concatenate(parts), tuple(events)


# interruption

@dataclass(frozen=True)
class Word:
    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class Cut:
    agent: Pcm
    heard_content: str
    interrupted: bool


def cut_agent(agent: Pcm, text: str, cut_ms: int, words: Sequence[Word] = ()) -> Cut:
    """What the agent got out when the caller started talking over it at `cut_ms`."""
    at = max(cut_ms, 0) * PER_MS
    if at >= len(agent):
        return Cut(agent, text, False)
    kept = agent[:at + FADE_MS * PER_MS].copy()
    fade = len(kept) - at
    kept[at:] = _clip(kept[at:] * np.linspace(1, 0, fade))
    ends = [m.end() for m in re.finditer(r"\S+", text)]
    if cut_ms <= 0:
        said = 0
    elif words:
        said = sum(w.end_ms <= cut_ms for w in words) * len(ends) // len(words)
    else:
        said = at * len(ends) // len(agent)
    return Cut(kept, text[:ends[said - 1]] if said else "", True)


# timing

@dataclass(frozen=True)
class Span:
    speaker: Speaker
    start_ms: int
    end_ms: int


def spans(stereo_wav: bytes) -> list[Span]:
    found = []
    channels: tuple[tuple[Speaker, Pcm], ...] = tuple(zip(("caller", "agent"), split_stereo(stereo_wav)))
    for speaker, pcm in channels:
        at = np.flatnonzero(_active(pcm))
        if not len(at):
            continue
        breaks = np.flatnonzero((np.diff(at) - 1) * FRAME >= PAUSE_MS * PER_MS)
        for first, last in zip(at[np.r_[0, breaks + 1]], at[np.r_[breaks, len(at) - 1]]):
            found.append(Span(speaker, int(first) * 20, min(int(last + 1) * FRAME, len(pcm)) // PER_MS))
    return sorted(found, key=lambda s: s.start_ms)


@dataclass(frozen=True)
class Timing:
    response_ms: tuple[int, ...]
    avg_ms: int | None
    p50_ms: int | None
    p95_ms: int | None
    max_ms: int | None
    talk_over_ms: tuple[int, ...]
    dead_air: tuple[tuple[int, int], ...]
    unanswered_turns: int


def measure(spans: Sequence[Span], total_ms: int) -> Timing:
    # an agent turn with no sound (only tool calls) answers nobody
    ordered = sorted((s for s in spans if s.speaker == "caller" or s.end_ms > s.start_ms), key=lambda s: s.start_ms)
    agent = [s for s in ordered if s.speaker == "agent"]
    turns: list[list[int]] = []  # caller turns as [start, end]
    for s in ordered:
        if s.speaker != "caller":
            continue
        if turns and s.start_ms - turns[-1][1] < DEAD_AIR_MS and not any(a.start_ms <= s.start_ms and a.end_ms > turns[-1][1] for a in agent):
            turns[-1][1] = max(turns[-1][1], s.end_ms)
        else:
            turns.append([s.start_ms, s.end_ms])

    quiet: list[tuple[int, int]] = []
    if ordered:
        spoken_to = ordered[0].start_ms
        for start, end in [(s.start_ms, s.end_ms) for s in ordered] + [(total_ms, total_ms)]:
            if start - spoken_to >= DEAD_AIR_MS:
                quiet.append((spoken_to, start))
            spoken_to = max(spoken_to, end)

    responses, unanswered = [], 0
    for i, (start, end) in enumerate(turns):
        following = turns[i + 1][0] if i + 1 < len(turns) else math.inf
        answer = next((a for a in agent if start < a.start_ms <= following), None)
        if answer:
            responses.append(answer.start_ms - end)
        elif any(end <= dead < following for dead, _ in quiet):
            unanswered += 1

    talk_over = []
    for s in ordered:
        if s.speaker == "caller" and s.end_ms > s.start_ms:
            running = [a.end_ms for a in agent if a.start_ms <= s.start_ms < a.end_ms]
            if running:
                talk_over.append(s.start_ms - max(running))

    ranked = sorted(responses)

    def pct(p: float) -> int | None:  # the rule of latency.latency_stats, which drops the negative gaps kept here
        return ranked[min(len(ranked) - 1, int(round(p * (len(ranked) - 1))))] if ranked else None

    return Timing(tuple(responses), round(sum(responses) / len(responses)) if responses else None, pct(0.5), pct(0.95),
                  ranked[-1] if ranked else None, tuple(talk_over), tuple(quiet), unanswered)
