# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Peaks of a recording for the call page's waveform, computed once on the server.

The player used to download the whole file a second time, beside its own range requests, to draw the waveform in the
browser. Now the server decodes the recording once with PyAV (any format its bundled ffmpeg reads), resampled to
8 kHz and at most two channels (more are mixed to two), and reduces each channel to BUCKETS peaks of |sample|,
scaled so the loudest is 1: a few KB of JSON. The decode is streamed (10 ms block maxima, never the whole signal in
memory) and capped by input size, duration and time. Results, and the reason a recording could not be drawn, are kept
in memory per recording URI (a replaced recording gets a new URI); a restart computes them again.
"""
from __future__ import annotations

import io
import itertools
import time
from collections import OrderedDict
from typing import Optional, TypedDict, Union

import numpy as np

from .recordings import MAX_BYTES

try:  # PyAV: ffmpeg's decoders in a wheel
    import av
except ImportError:  # pragma: no cover - a dependency; without it there is no server-side waveform
    av = None

BUCKETS = 420  # bars across the track, as the browser drew before
RATE = 8000
BLOCK = RATE // 100  # 10 ms
MAX_INPUT_BYTES = MAX_BYTES  # the upload cap
MAX_SECONDS = 2 * 3600
MAX_DECODE_S = 120
CACHE_SIZE = 512  # recordings; each entry is about 10 KB

CACHE: "OrderedDict[str, Union[Peaks, str]]" = OrderedDict()  # uri -> peaks, or why they could not be computed


class Peaks(TypedDict):
    duration: float
    channels: list[list[float]]


class Skip(Exception):
    """No waveform for this recording; the message says why."""


def peaks(audio: bytes, deadline: float = MAX_DECODE_S) -> Peaks:
    """{"duration": seconds, "channels": [[peak 0..1] * BUCKETS] per channel (one or two)}. Raises Skip."""
    if av is None:
        raise Skip("PyAV is not installed")
    if len(audio) > MAX_INPUT_BYTES:
        raise Skip(f"the recording is over {MAX_INPUT_BYTES // (1024 * 1024)} MB")
    started, limit = time.monotonic(), MAX_SECONDS * RATE
    blocks: list[np.ndarray] = []  # (channels, n) maxima of each full 10 ms block
    rest: Optional[np.ndarray] = None  # samples not yet in a full block
    total = 0
    try:
        with av.open(io.BytesIO(audio), mode="r") as container:
            if not container.streams.audio:
                raise Skip("the recording has no audio stream")
            stream = container.streams.audio[0]
            layout = "mono" if (stream.codec_context.channels or 1) < 2 else "stereo"
            resampler = av.AudioResampler(format="fltp", layout=layout, rate=RATE)
            for frame in itertools.chain(container.decode(stream), [None]):  # None flushes the resampler
                for out in resampler.resample(frame):
                    chunk = np.abs(out.to_ndarray().astype(np.float32, copy=False))
                    total += chunk.shape[1]
                    chunk = chunk if rest is None else np.concatenate([rest, chunk], axis=1)
                    full = chunk.shape[1] // BLOCK * BLOCK
                    if full:
                        blocks.append(chunk[:, :full].reshape(chunk.shape[0], -1, BLOCK).max(axis=2))
                    rest = chunk[:, full:]
                if total > limit:
                    raise Skip(f"the recording is longer than {MAX_SECONDS // 60} min")
                if time.monotonic() - started > deadline:
                    raise Skip(f"decoding took over {deadline} s")
    except Skip:
        raise
    except Exception as exc:  # noqa: BLE001 - a format PyAV cannot read
        raise Skip(f"the recording could not be decoded: {type(exc).__name__}") from None
    if rest is not None and rest.shape[1]:
        blocks.append(rest.max(axis=1, keepdims=True))
    if not total or not blocks:
        raise Skip("the recording decodes to no audio")
    maxima = np.concatenate(blocks, axis=1)
    n = maxima.shape[1]
    edges = np.linspace(0, n, BUCKETS + 1)
    starts = np.minimum(np.floor(edges[:-1]).astype(int), n - 1)
    ends = np.maximum(np.ceil(edges[1:]).astype(int), starts + 1)
    bars = np.stack([maxima[:, s:e].max(axis=1) for s, e in zip(starts, ends)], axis=1)
    top = float(bars.max())
    scaled = bars / top if top > 0 else bars
    return {"duration": round(total / RATE, 3), "channels": np.round(scaled, 3).tolist()}


def cached(uri: str) -> Union[Peaks, str, None]:
    hit = CACHE.get(uri)
    if hit is not None:
        CACHE.move_to_end(uri)
    return hit


def remember(uri: str, value: Union[Peaks, str]) -> None:
    CACHE[uri] = value
    CACHE.move_to_end(uri)
    while len(CACHE) > CACHE_SIZE:
        CACHE.popitem(last=False)
