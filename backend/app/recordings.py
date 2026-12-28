# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Call recordings kept by us, so the player and the waveform never depend on a provider link that
expires or needs a key.

A recording reaches us three ways: uploaded with the conversation, downloaded from the link
the platform gave, or fetched from the platform's API with the project's key. This module checks
the bytes and downloads links; `recording_store.py` keeps them (a bucket or data/recordings/).
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Callable, Optional
from urllib.parse import urljoin, urlsplit  # noqa: F401 - urlsplit is used by callers too

import httpx

from . import netguard
from .config import settings, url_origin

MAX_BYTES = 80 * 1024 * 1024
MEDIA_TYPES = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".flac": "audio/flac", ".m4a": "audio/mp4", ".webm": "audio/webm"}


class RecordingError(RuntimeError):
    pass


def sniff(data: bytes) -> str:
    """File extension from the first bytes; empty when this is not audio we can play."""
    head = data[:16]
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return ".wav"
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return ".mp3"
    if head[:4] == b"OggS":
        return ".ogg"
    if head[:4] == b"fLaC":
        return ".flac"
    if head[4:8] == b"ftyp":
        return ".m4a"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    return ""


# A provider can answer with a file that sniffs as audio but holds none: ElevenLabs once gave a 45-byte MP3 that
# is only an ID3 tag (encoder name, padding) for a 72 s call. Such a body is "no audio yet".
# The checks read through `read(offset, n) -> bytes` (shorter at the end of the file), so a stored recording is
# checked with a few ranged reads (recording_store.stored_problem) and bytes in memory the same way (audio_problem).
MIN_AUDIO_BYTES = 1024  # less audio than this, after any tag, is no call: a 32 kbit/s MP3 plays a quarter second
SCAN_BYTES = 64 * 1024  # where the first audio frame must be found after an MP3's tag
WAV_MAX_CHUNKS = 16  # chunks walked looking for a WAV's `data`; past that the file is "can't tell" (accepted)
MAX_ID3_TAGS = 8  # chained ID3 tags followed at the start of an MP3; past that the file is "can't tell" (accepted)

Reader = Callable[[int, int], bytes]


def _reader(data: bytes) -> Reader:
    return lambda offset, n: data[offset:offset + n]


def id3_end(data: bytes) -> int:
    """Where the audio starts after the ID3v2 tag(s) at the start of an MP3 (0 without one), from the bytes given;
    -1 when more than MAX_ID3_TAGS tags are chained (can't tell)."""
    return _id3_end(_reader(data))


def _id3_end(read: Reader) -> int:
    end = 0
    for _ in range(MAX_ID3_TAGS + 1):
        head = read(end, 10)
        if head[:3] != b"ID3" or len(head) < 10:
            return end
        raw = head[6:10]
        if any(b & 0x80 for b in raw):  # not a synchsafe size: not a tag we can skip
            return end
        size = (raw[0] << 21) | (raw[1] << 14) | (raw[2] << 7) | raw[3]
        end += 10 + size + (10 if head[5] & 0x10 else 0)  # flag 0x10: a footer follows
    return -1  # a crafted chain of tags: not followed further


def _mpeg_header(h: bytes) -> bool:
    """Four bytes that make a plausible MPEG audio frame header (or an AAC ADTS one)."""
    if len(h) < 4 or h[0] != 0xFF or h[1] & 0xE0 != 0xE0:
        return False
    if h[1] & 0xF6 == 0xF0:  # ADTS (AAC): sync, MPEG id, layer 00
        return (h[2] >> 2) & 0xF < 13
    version, layer = (h[1] >> 3) & 3, (h[1] >> 1) & 3
    bitrate, rate = h[2] >> 4, (h[2] >> 2) & 3
    return version != 1 and layer != 0 and bitrate not in (0, 15) and rate != 3


def has_mpeg_frame(window: bytes) -> bool:
    """A frame header anywhere in `window` (the bytes right after the tag)."""
    i = window.find(b"\xff")
    while 0 <= i <= len(window) - 4:
        if _mpeg_header(window[i:i + 4]):
            return True
        i = window.find(b"\xff", i + 1)
    return False


def _chunk_id(b: bytes) -> bool:
    return len(b) == 4 and all(0x20 <= c <= 0x7E for c in b)


def _wav_samples(read: Reader, size: int) -> Optional[int]:
    """Bytes of sample data a WAV file holds (its `data` chunk, as far as the file goes); -1 without one; None when
    `data` is not among the first WAV_MAX_CHUNKS chunks (can't tell).

    Chunks are walked by their offsets and the file's size, so a large LIST or bext chunk before `data` is skipped
    whatever its length. A `data` size of 0 or 0xFFFFFFFF (written while streaming, never filled in) means the rest of
    the file. An odd-sized chunk should be followed by a pad byte; a writer that left it out is tolerated."""
    off = 12
    for _ in range(WAV_MAX_CHUNKS):
        head = read(off, 8)
        if len(head) < 8 or not _chunk_id(head[:4]):
            return -1
        n = int.from_bytes(head[4:8], "little")
        rest = max(size - off - 8, 0)
        if head[:4] == b"data":
            return rest if n in (0, 0xFFFFFFFF) else min(n, rest)
        nxt = off + 8 + n
        if n & 1 and not _chunk_id(read(nxt + 1, 4)) and _chunk_id(read(nxt, 4)):
            off = nxt  # no pad byte after an odd-sized chunk
        else:
            off = nxt + (n & 1)
        if off >= size:
            return -1
    return None


def problem_at(read: Reader, size: int) -> str:
    """Why the file `read` gives (`size` bytes) is not a recording with sound in it ("" when it is): not audio, too
    short, an MP3 that is only a tag (no frame after it), a WAV with no sample data. OGG, FLAC, M4A and WebM are only
    held to the minimum size. Reads the first bytes, the bytes after an MP3's tag, and a WAV's chunk headers."""
    head = read(0, 16)
    ext = sniff(head)
    if not ext:
        return "it is not audio"
    if ext == ".mp3":
        start = _id3_end(read)
        if start < 0:
            return ""  # can't tell: accepted (an upload is kept; a platform's copy is not deleted)
        if size - start < MIN_AUDIO_BYTES:
            return f"the MP3 file holds no audio: {size} bytes, of which {max(size - start, 0)} after its tag"
        if not has_mpeg_frame(read(start, SCAN_BYTES)):
            return f"the MP3 file holds no audio frames ({size} bytes)"
        return ""
    if ext == ".wav":
        samples = _wav_samples(read, size)
        if samples is not None and samples < MIN_AUDIO_BYTES:
            return f"the WAV file holds no audio ({size} bytes, {max(samples, 0)} of samples)"
        return ""
    if size < MIN_AUDIO_BYTES:
        return f"the {ext[1:].upper()} file is too short to hold a call ({size} bytes)"
    return ""


def audio_problem(data: bytes, size: Optional[int] = None) -> str:
    """`problem_at` for bytes in memory: the strict check for audio fetched from a platform."""
    return problem_at(_reader(data), len(data) if size is None else size)


def empty_problem(data: bytes) -> str:
    """The lenient check for a user's upload: only a file with almost nothing after any tag (under MIN_AUDIO_BYTES)
    is refused; anything else goes to transcription as it is, whatever the heuristics above would say."""
    tag = id3_end(data) if data[:3] == b"ID3" else 0
    if tag < 0:
        return ""  # can't tell: accepted
    payload = len(data) - tag
    return f"the file holds no audio ({len(data)} bytes, {max(payload, 0)} after any tag)" if payload < MIN_AUDIO_BYTES else ""


_http: Optional[httpx.AsyncClient] = None


def http() -> httpx.AsyncClient:
    """The client recording links are fetched with. Every request, so every redirect hop, is checked by netguard and
    goes to the address that was checked. ALLOW_PRIVATE_PROVIDER_URLS does not count here (links come from whoever
    sends conversations, not from an admin); ALLOWED_PRIVATE_HOSTS does."""
    global _http
    if _http is None or _http.is_closed:
        made: httpx.AsyncClient = netguard.client(allow_private=settings.is_provider_stub_url, timeout=httpx.Timeout(90.0, connect=10.0))
        _http = made
    return _http


def _refused(exc: netguard.UnsafeURL, host: str) -> RecordingError:
    if isinstance(exc, netguard.Unresolved):
        return RecordingError(f"Could not resolve {host}")
    if isinstance(exc, netguard.ProxyRefused):
        return RecordingError(f"The recording link was not fetched: {exc}")
    return RecordingError("The recording link points at a private address")  # which one is not the sender's business


async def _public_host(host: str, port: int) -> None:
    """Recording links come from outside, so refuse any that point back into this network. Asked before the request for
    a clear message; `http()` checks again and holds the connection to the answer."""
    try:
        await netguard.check_async(f"https://[{host}]:{port}" if ":" in host else f"https://{host}:{port}", allow_private=False)
    except netguard.UnsafeURL as exc:
        raise _refused(exc, host) from exc


@asynccontextmanager
async def _checked(host: str, stream: AbstractAsyncContextManager[httpx.Response]) -> AsyncIterator[httpx.Response]:
    try:
        async with stream as resp:
            yield resp
    except netguard.UnsafeURL as exc:  # the address changed since `_public_host`, or the proxy may not have it
        raise _refused(exc, host) from exc


async def download(url: str, headers: Optional[dict[str, str]] = None) -> bytes:
    """Fetch a recording link. Credentials are only ever sent to the host they were given for (to the exact origin,
    under the override's path, when that is a *_API_BASE test stub)."""
    first = urlsplit(url)
    first_host, first_origin = first.hostname, url_origin(first)
    first_stub = settings.is_provider_stub_url(url)
    for _hop in range(4):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise RecordingError("The recording link is not a web address")
        # A link under a *_API_BASE override (outside production only: a local test stub; whole origin and path
        # prefix, rechecked on every redirect) may be private and http
        stub = settings.is_provider_stub_url(url)
        if not stub:
            await _public_host(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
        if first_stub:
            keep = stub and url_origin(parts) == first_origin
        else:
            keep = parts.hostname == first_host and parts.scheme == "https"
        send = headers if headers and keep else None
        async with _checked(parts.hostname, http().stream("GET", url, headers=send, follow_redirects=False)) as resp:
            if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                url = urljoin(url, resp.headers["location"])
                continue
            if resp.status_code >= 400:
                raise RecordingError(f"The recording link answered {resp.status_code}")
            size = 0
            chunks = []
            async for chunk in resp.aiter_bytes():
                size += len(chunk)
                if size > MAX_BYTES:
                    raise RecordingError(f"The recording is larger than {MAX_BYTES // (1024 * 1024)} MB")
                chunks.append(chunk)
            return b"".join(chunks)
    raise RecordingError("The recording link redirected too many times")
