# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Loudness levelling of a mono recording before Scribe transcribes it.

In a mono mix of a phone call, Scribe skips the quieter speaker: a real call (its two channels mixed
down; the agent at RMS ~0.03 under the caller's ~0.054) gave 80 of 214 words with every setting, diarization or none.
The same mix levelled by the method below (one real call) gave all 214 words in 13 correct agent/caller turns, as stereo
does.

`level_for_stt` decodes any format PyAV's bundled ffmpeg reads (WAV, MP3, M4A, Ogg, WebM, FLAC, ...) to mono float32
at 16 kHz, then levels it with numpy ("agc-50ms"): 50 ms windows, each pushed toward RMS 0.1 with a gain of at most 8x,
windows quieter than RMS 0.005 left at gain 1 (silence, line noise), the gains averaged over +-4 windows, clipped to
[-1, 1] and written as PCM16 mono WAV. Only the copy sent to Scribe is levelled; the stored recording stays as uploaded.
It runs in a worker thread, with input-size, duration and time caps. Anything that goes wrong returns None and the
reason, and the caller sends the original as before.
"""
from __future__ import annotations

import asyncio
import io
import itertools
import time
import wave
from typing import Optional, TypedDict

import numpy as np

from .recordings import MAX_BYTES

try:  # PyAV: ffmpeg's decoders in a wheel (no system ffmpeg in the image)
    import av
except ImportError:  # pragma: no cover - a dependency; levelling is skipped without it
    av = None

METHOD = "agc-50ms"
RATE, CHANNELS = 16000, 1
WINDOW = 800  # samples: 50 ms at 16 kHz
TARGET_RMS, GATE_RMS, MAX_GAIN, SMOOTH = 0.1, 0.005, 8.0, 4  # SMOOTH: windows each side in the moving average
SETTINGS = {"window_ms": 50, "target_rms": TARGET_RMS, "gate_rms": GATE_RMS, "max_gain": MAX_GAIN,
            "smooth_windows": SMOOTH}

MAX_INPUT_BYTES = MAX_BYTES  # the upload cap: anything larger is not decoded here
MAX_SECONDS = 2 * 3600  # longer recordings are sent as they are (2 h: ~230 MB levelled WAV, under 1 GB of memory)
MAX_DECODE_S = 300  # decoding that takes longer stops and the original is sent


class Levelling(TypedDict, total=False):
    """What was done to a recording (no audio): `applied` and, when it was not, `skipped`; the rest only when applied."""

    applied: bool
    skipped: str
    method: str
    settings: dict[str, float]
    rate: int
    channels: int
    in_bytes: int
    out_bytes: int
    duration_s: float
    decode_ms: int
    level_ms: int


class Skip(Exception):
    """Levelling does not apply to this recording; the message says why."""


def decode(audio: bytes, deadline: float = MAX_DECODE_S) -> np.ndarray:
    """The first audio stream of `audio`, mixed to mono and resampled to 16 kHz, as float32 in [-1, 1]."""
    if av is None:
        raise Skip("PyAV is not installed")
    started, limit = time.monotonic(), MAX_SECONDS * RATE
    chunks, total = [], 0
    try:
        with av.open(io.BytesIO(audio), mode="r") as container:
            if not container.streams.audio:
                raise Skip("the recording has no audio stream")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
            for frame in itertools.chain(container.decode(stream), [None]):  # None flushes the resampler
                for out in resampler.resample(frame):
                    chunk = out.to_ndarray().reshape(-1)
                    chunks.append(chunk)
                    total += len(chunk)
                if total > limit:
                    raise Skip(f"the recording is longer than {MAX_SECONDS // 60} min")
                if time.monotonic() - started > deadline:
                    raise Skip(f"decoding took over {deadline} s")
    except Skip:
        raise
    except Exception as exc:  # noqa: BLE001 - any format PyAV cannot read is sent to Scribe as it is
        raise Skip(f"the recording could not be decoded: {type(exc).__name__}") from None
    if not total:
        raise Skip("the recording decodes to no audio")
    return np.concatenate(chunks).astype(np.float32, copy=False)


def level(samples: np.ndarray) -> np.ndarray:
    """agc-50ms on mono float samples at 16 kHz: per 50 ms window, gain = min(8, 0.1 / rms) when rms > 0.005, else 1;
    gains averaged over +-4 windows (fewer at the ends); applied per window; clipped. Returns PCM16 samples.
    Vectorised: the samples are reshaped into windows, never looped over."""
    n = len(samples)
    if not n:
        return np.zeros(0, "<i2")
    windows = -(-n // WINDOW)
    padded = np.zeros(windows * WINDOW, np.float32)
    padded[:n] = samples
    grid = padded.reshape(windows, WINDOW)
    counts = np.full(windows, WINDOW, np.float64)
    counts[-1] = n - (windows - 1) * WINDOW
    rms = np.sqrt(np.einsum("ij,ij->i", grid, grid, dtype=np.float64) / counts)
    gain = np.where(rms > GATE_RMS, np.minimum(MAX_GAIN, TARGET_RMS / np.maximum(rms, 1e-12)), 1.0)
    kernel = np.ones(2 * SMOOTH + 1)
    smoothed = np.convolve(gain, kernel, "same") / np.convolve(np.ones(windows), kernel, "same")
    grid *= smoothed.astype(np.float32)[:, None]
    np.clip(padded, -1.0, 1.0, out=padded)
    return np.rint(padded[:n] * 32767).astype("<i2")


def wav_bytes(pcm: np.ndarray) -> bytes:
    """PCM16 mono 16 kHz samples as a WAV file (stdlib `wave`)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(CHANNELS)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _run(audio: bytes) -> tuple[Optional[bytes], Levelling]:
    if len(audio) > MAX_INPUT_BYTES:
        return None, {"applied": False, "skipped": f"the recording is over {MAX_INPUT_BYTES // (1024 * 1024)} MB"}
    started = time.monotonic()
    try:
        samples = decode(audio)
    except Skip as why:
        return None, {"applied": False, "skipped": str(why)}
    decoded = time.monotonic()
    levelled = wav_bytes(level(samples))
    done = time.monotonic()
    return levelled, {"applied": True, "method": METHOD, "settings": dict(SETTINGS), "rate": RATE, "channels": CHANNELS,
                      "in_bytes": len(audio), "out_bytes": len(levelled), "duration_s": round(len(samples) / RATE, 2),
                      "decode_ms": int((decoded - started) * 1000), "level_ms": int((done - decoded) * 1000)}


async def level_for_stt(audio: bytes) -> tuple[Optional[bytes], Levelling]:
    """The recording as levelled mono 16 kHz PCM16 WAV, and what was done (`applied`, the method and its settings,
    sizes, duration and timings; no audio). (None, {"applied": False, "skipped": why}) when PyAV is missing, the
    recording cannot be decoded, or it is over a cap: the caller then sends the original. Never raises."""
    try:
        return await asyncio.to_thread(_run, audio)
    except Exception as exc:  # noqa: BLE001 - levelling is an improvement, never a reason to fail a transcription
        return None, {"applied": False, "skipped": f"levelling failed: {type(exc).__name__}"}
