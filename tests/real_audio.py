# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Small audio files for tests: ones that hold sound (MPEG frames, WAV samples) and the empty "recording" ElevenLabs
gave for one real call (an ID3 tag and padding, no audio frames)."""
import struct

FRAME = bytes([0xFF, 0xFB, 0x90, 0xC4]) + bytes(range(256)) + bytes(range(157))  # MPEG-1 Layer III, 128 kbit/s, mono: 417 bytes


def id3(*frames: bytes, padding: int = 0) -> bytes:
    """An ID3v2.4 tag holding these frames and `padding` zero bytes."""
    body = b"".join(frames) + bytes(padding)
    n = len(body)
    return b"ID3\x04\x00\x00" + bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F]) + body


def text_frame(frame_id: bytes, text: str) -> bytes:
    payload = b"\x03" + text.encode()
    n = len(payload)
    return frame_id + bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F]) + b"\x00\x00" + payload


# What GET /v1/convai/conversations/{id}/audio returned for one real call: 45 bytes, the encoder's name and padding
ID3_ONLY = id3(text_frame(b"TSSE", "Lavf60.16.101"), padding=11)
assert len(ID3_ONLY) == 45


def mp3(frames: int = 6, tag: bytes = b"") -> bytes:
    """An MP3 with sound: an optional tag, then `frames` MPEG frames (6 frames: about 0.16 s, 2.5 KB)."""
    return (tag or id3(text_frame(b"TSSE", "Lavf60.16.101"))) + FRAME * frames


def wav(samples: int = 8000, rate: int = 16000) -> bytes:
    """A mono 16-bit WAV with `samples` samples of silence (0 for a header with no audio)."""
    fmt = struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)
    data = bytes(2 * samples)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body
