# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""How many distinct audio channels a recording has, read from its header in pure Python (no decoding).

A stereo call recording usually carries the agent on one channel and the caller on the other; transcription then
handles each channel on its own (`integrations/elevenlabs.speech_to_text_stereo`). Only the channel count is read here:
ElevenLabs Scribe splits and decodes the channels itself, so every format it accepts works without local decoding.

WAV, MP3, FLAC and Ogg (Vorbis, Opus) are read. M4A and WebM are not, and count as unknown (0), which keeps the mono
path. A PCM WAV whose channels hold the same samples is one mix copied to both sides, so it counts as 1; only up to
32 windows of 8192 frames spread across the file are compared, never a copy of the whole file.
"""
from __future__ import annotations

import struct

import numpy as np

_SCAN = 64 * 1024  # how far into an MP3 to look for the first frame header
_WINDOWS, _WINDOW_FRAMES = 32, 8192  # WAV frames compared for identical channels: windows spread across the file


def distinct_channels(data: bytes) -> int:
    """The number of distinct channels; 0 when the format or header cannot be read."""
    try:
        if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            return _wav(data)
        if data[:4] == b"fLaC":
            return _flac(data)
        if data[:4] == b"OggS":
            return _ogg(data)
        if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
            return _mp3(data)
    except (struct.error, ValueError, IndexError):
        return 0
    return 0


def _wav(data: bytes) -> int:
    pos, channels, block_align, frames = 12, 0, 0, None
    view = memoryview(data)  # slices of a view copy nothing
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt ":
            if size < 16:
                return 0
            _tag, channels, _rate, _byte_rate, block_align, _bits = struct.unpack("<HHIIHH", data[body:body + 16])
        elif cid == b"data":
            end = min(body + size, len(data))
            frames = view[body:end]
            break
        pos = body + size + (size & 1)
    if channels < 1 or block_align < channels or block_align % channels:
        return 0
    if channels == 1 or frames is None:
        return channels
    width, total = block_align // channels, len(frames) // block_align
    starts = sorted({min(total - _WINDOW_FRAMES, i * total // _WINDOWS) for i in range(_WINDOWS)}) if total > _WINDOW_FRAMES else [0]
    for start in starts:
        window = frames[start * block_align:(start + _WINDOW_FRAMES) * block_align]
        window = window[:len(window) - len(window) % block_align]
        samples = np.frombuffer(window, dtype=np.uint8).reshape(-1, channels, width)
        if not all(np.array_equal(samples[:, 0], samples[:, c]) for c in range(1, channels)):
            return channels
    return 1  # one mix copied to every channel (in every window compared)


def _flac(data: bytes) -> int:
    # fLaC, then the STREAMINFO block header (4 bytes); sample rate (20 bits), channels - 1 (3 bits) at byte 10 of it
    if data[4] & 0x7F != 0:
        return 0
    packed = struct.unpack(">I", data[18:22])[0]
    return ((packed >> 9) & 0x7) + 1


def _ogg(data: bytes) -> int:
    head = data[:4096]
    at = head.find(b"OpusHead")
    if at >= 0:
        return head[at + 9]
    at = head.find(b"\x01vorbis")
    if at >= 0:
        return head[at + 11]
    return 0


def _mp3(data: bytes) -> int:
    pos = 0
    if data[:3] == b"ID3":
        size = (data[6] & 0x7F) << 21 | (data[7] & 0x7F) << 14 | (data[8] & 0x7F) << 7 | (data[9] & 0x7F)
        pos = 10 + size + (10 if data[5] & 0x10 else 0)
    end = min(len(data) - 3, pos + _SCAN)
    while pos < end:
        b1, b2, b3 = data[pos + 1], data[pos + 2], data[pos + 3]
        if (data[pos] == 0xFF and b1 & 0xE0 == 0xE0 and (b1 >> 3) & 3 != 1 and (b1 >> 1) & 3 != 0
                and b2 >> 4 != 0xF and (b2 >> 2) & 3 != 3):
            return 1 if b3 >> 6 == 3 else 2
        pos += 1
    return 0
