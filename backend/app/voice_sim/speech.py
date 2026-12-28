# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Speech to text and text to speech for simulated calls: hosted providers on the user's own key, and local voices that
need no key. The local stub's audio really carries its text, so a whole call runs offline and is still heard, not
assumed."""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
import zlib
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from urllib.parse import urlencode

import httpx
import numpy as np

from .. import audio_level, netguard
from . import audio
from .audio import RATE, AudioError, Pcm, Word

TIMEOUT_S = 60.0
MAX_AUDIO_BYTES = 32 * 1024 * 1024
MAX_JSON_BYTES = 8 * 1024 * 1024
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")


class SpeechError(RuntimeError):
    pass


@dataclass(frozen=True)
class Transcript:
    text: str
    words: tuple[Word, ...]
    provider: str
    model: str
    model_version: str
    language: str


@dataclass(frozen=True)
class Speech:
    wav: bytes
    provider: str
    model: str
    voice: str


class STTProvider(Protocol):
    async def transcribe(self, wav: bytes, language: str = "en-IN") -> Transcript: ...


class TTSProvider(Protocol):
    async def synthesize(self, text: str, language: str = "en-IN") -> Speech: ...


def _samples(wav: bytes, source: str) -> Pcm:
    try:
        return audio.read_wav(wav)
    except AudioError as exc:
        raise SpeechError(f"{source}: {exc}") from None


def _said(text: str) -> None:
    if not text.strip():
        raise SpeechError("there is no text to speak")


def _keyed(name: str, key: str) -> None:
    if not key:
        raise SpeechError(f"{name} has no API key")


async def _post(name: str, url: str, *, max_bytes: int, **kwargs: Any) -> httpx.Response:
    try:
        response = await netguard.request("POST", url, timeout=TIMEOUT_S, max_bytes=max_bytes, **kwargs)
    except Exception as exc:  # the message of a library error can quote a header: the type only
        raise SpeechError(f"{name} could not be reached ({type(exc).__name__})") from None
    if not 200 <= response.status_code < 300:
        raise SpeechError(f"{name} answered {response.status_code}")
    return response


class DeepgramSTT:
    LANGUAGES = {"en": "en-IN", "hi-IN": "hi", "hi-Latn": "multi"}  # Deepgram's own codes; any other as it is
    MULTI_VERSION = "2026-01-27.9107"  # Deepgram's documented batch pin; without it `multi` is served by a newer model

    def __init__(self, api_key: str, *, version: str | None = None) -> None:
        self._key, self._version = api_key, version

    async def transcribe(self, wav: bytes, language: str = "en-IN") -> Transcript:
        _keyed("deepgram", self._key)
        _samples(wav, "deepgram")
        language = self.LANGUAGES.get(language, language)
        version = self._version or (self.MULTI_VERSION if language == "multi" else None)
        query = {"model": "nova-3", "language": language, "smart_format": "true", **({"version": version} if version else {})}
        response = await _post("deepgram", f"https://api.deepgram.com/v1/listen?{urlencode(query)}", max_bytes=MAX_JSON_BYTES,
                               headers={"Authorization": f"Token {self._key}", "Content-Type": "audio/wav"}, content=wav)
        try:
            data = response.json()
            best = data["results"]["channels"][0]["alternatives"][0]
            text = str(best["transcript"])
            words = tuple(Word(str(w.get("punctuated_word") or w["word"]), round(w["start"] * 1000), round(w["end"] * 1000))
                          for w in best.get("words") or [])
            info = list(((data.get("metadata") or {}).get("model_info") or {}).values())
            served = info[0].get("version") if info else None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError) as exc:
            raise SpeechError(f"deepgram sent an unreadable answer ({type(exc).__name__})") from None
        return Transcript(text, words, "deepgram", "nova-3", str(served or version or ""), language)


def _pieces(text: str, limit: int) -> list[str]:
    """Cut at the last sentence end that fits, else the last space."""
    pieces, rest = [], text.strip()
    while len(rest) > limit:
        head = rest[:limit + 1]
        ends = [m.end() for m in re.finditer(r"[.!?…।](?=\s)", head) if m.end() <= limit]
        at = ends[-1] if ends else head.rfind(" ")
        if at <= 0:
            at = limit
        pieces.append(rest[:at].strip())
        rest = rest[at:].strip()
    return pieces + [rest]


class DeepgramTTS:
    LIMIT = 2000

    def __init__(self, api_key: str, *, voice: str = "aura-2-thalia-en", speed: float = 1.0) -> None:
        self._key, self._voice, self._speed = api_key, voice, speed

    async def synthesize(self, text: str, language: str = "en-IN") -> Speech:
        _keyed("deepgram", self._key)
        _said(text)
        if not (language == "en" or language.startswith("en-")) or _DEVANAGARI.search(text):
            raise SpeechError("deepgram speaks English only, no Indian language")
        query = urlencode({"model": self._voice, "encoding": "linear16", "container": "wav", "sample_rate": RATE,
                           **({"speed": self._speed} if self._speed != 1 else {})})
        parts = []
        for piece in _pieces(text, self.LIMIT):
            response = await _post("deepgram", f"https://api.deepgram.com/v1/speak?{query}", max_bytes=MAX_AUDIO_BYTES,
                                   headers={"Authorization": f"Token {self._key}"}, json={"text": piece})
            parts.append(_samples(response.content, "deepgram sent unreadable audio"))
        return Speech(audio.write_wav(np.concatenate(parts)), "deepgram", self._voice, self._voice)


# Common romanised Hindi words that are not also English ones ("to", "me", "hum", "jab" are left out).
_ROMAN_HINDI = frozenset("""
aa aaj aap aapka aapke aapki aaya aayi accha acha aur bhej bheja bhi chahiye dhanyavaad diya gaya gaye gayi haan hai hain
hoga hogi hua hui ji ka kab kahan kaise kal kar karna karo ke ki kiya ko kripya kya kyun lekin liya mein mera mere meri
mila milega nahi nahin namaste paisa raha rahe rahi sakta sakti se shukriya tha theek thi toh tumhara wala woh yeh
""".split())


class CartesiaTTS:
    MODEL = "sonic-3.6-2026-08-27"
    KAVITA = "56e35e2d-6eb6-4226-ab8b-9776515a7094"  # Indian English and Hindi, female
    VIKAS = "adf97b9d-905c-41de-9fe9-afb387116d06"  # Indian English and Hindi, male
    LOCALES = {"en": "en-IN", "hi": "hi-IN", "hi-Latn": "hi-IN"}  # any other as it is
    VERSION = "2026-08-14"

    def __init__(self, api_key: str, *, voice: str = KAVITA, speed: float = 1.0) -> None:
        self._key, self._voice, self._speed = api_key, voice, speed

    async def synthesize(self, text: str, language: str = "en-IN") -> Speech:
        _keyed("cartesia", self._key)
        _said(text)
        devanagari = bool(_DEVANAGARI.search(text))
        if devanagari and _ROMAN_HINDI & set(re.findall(r"\b[a-z]+\b", text)):  # capitals are names: "Kal Airways"
            raise SpeechError("cartesia cannot speak Devanagari mixed with romanised Hindi: write the Hindi in one script")
        body = {"model_id": self.MODEL, "transcript": text, "voice": self._voice, "locale": self.LOCALES.get(language, language),
                "normalization": "hi-IN" if devanagari else "en-IN",
                "output_format": {"container": "wav", "encoding": "pcm_s16le", "sample_rate": RATE},
                **({"generation_config": {"speed": self._speed}} if self._speed != 1 else {})}
        response = await _post("cartesia", "https://api.cartesia.ai/tts/bytes", max_bytes=MAX_AUDIO_BYTES,
                               headers={"Authorization": f"Bearer {self._key}", "Cartesia-Version": self.VERSION}, json=body)
        pcm = _samples(response.content, "cartesia sent unreadable audio")
        return Speech(audio.write_wav(pcm), "cartesia", self.MODEL, self._voice)


# The stub: each UTF-8 byte as two 30 ms tones out of 16, after a fixed preamble, with its length and a checksum. The
# tones are a whole number of cycles apart, so one is never taken for its neighbour.
_BLOCK = 32  # samples: the step the decoder searches in, 2 ms
_BLOCKS = 15
_SYMBOL = _BLOCK * _BLOCKS
_TONES = (12 + 5 * np.arange(16)) * RATE / _SYMBOL  # 400 to 2900 Hz
_PREAMBLE = (15, 0, 10, 5, 12, 3)


def _frame(payload: bytes) -> bytes:
    body = len(payload).to_bytes(2, "big") + payload
    return body + (zlib.crc32(body) & 0xFFFF).to_bytes(2, "big")


def _encode(text: str) -> Pcm:
    payload = text.encode("utf-8", "replace")
    if len(payload) > 0xFFFF:
        raise SpeechError("the text is too long for the stub voice")
    symbols = [*_PREAMBLE, *(n for byte in _frame(payload) for n in (byte >> 4, byte & 15))]
    t = np.arange(_SYMBOL) / RATE
    tones = np.rint(8000 * np.sin(2 * np.pi * _TONES[:, None] * t)).astype(np.int16)
    return tones[symbols].reshape(-1)


def _tone_shares(pcm: Pcm) -> np.ndarray:
    """For every 2 ms step, the share of the next 30 ms's energy that is in each of the 16 tones."""
    x = np.zeros((len(pcm) // _BLOCK + 1 + _BLOCKS) * _BLOCK)
    x[:len(pcm)] = pcm
    blocks = x.reshape(-1, _BLOCK)
    turn = -2j * np.pi * _TONES / RATE
    products = blocks @ np.exp(np.outer(np.arange(_BLOCK), turn)) * np.exp(np.outer(np.arange(len(blocks)) * _BLOCK, turn))

    def window(values: np.ndarray) -> np.ndarray:
        total = np.concatenate([np.zeros((1, *values.shape[1:]), values.dtype), values.cumsum(axis=0)])
        return total[_BLOCKS:] - total[:-_BLOCKS]

    energy = window((blocks ** 2).sum(axis=1))
    return np.abs(window(products)) ** 2 / (np.maximum(energy, 1.0) * _SYMBOL / 2)[:, None]


def _decode(pcm: Pcm) -> tuple[str, tuple[Word, ...]]:
    unreadable = SpeechError("the local stub can only read speech it made itself")
    shares = _tone_shares(pcm)
    count = len(shares) - _BLOCKS * (len(_PREAMBLE) - 1)
    if count <= 0:
        raise unreadable
    score = np.mean([shares[i * _BLOCKS:i * _BLOCKS + count, tone] for i, tone in enumerate(_PREAMBLE)], axis=0)
    found = np.flatnonzero(score > 0.5)
    if not len(found):
        raise unreadable
    start = int(found[0] + np.argmax(score[found[0]:found[0] + _BLOCKS]))
    at = shares[start + len(_PREAMBLE) * _BLOCKS::_BLOCKS].argmax(axis=1)
    data = bytes((at[:len(at) // 2 * 2:2] << 4 | at[1:len(at) // 2 * 2:2]).astype(np.uint8))
    size = int.from_bytes(data[:2], "big")
    payload = data[2:2 + size]
    if len(payload) != size or data[:size + 4] != _frame(payload):
        raise unreadable
    first = start * _BLOCK + (len(_PREAMBLE) + 4) * _SYMBOL  # where the payload's tones begin

    def ms(byte: int) -> int:
        return (first + byte * 2 * _SYMBOL) * 1000 // RATE

    words = tuple(Word(m.group().decode("utf-8", "replace"), ms(m.start()), ms(m.end())) for m in re.finditer(rb"\S+", payload))
    return payload.decode("utf-8", "replace"), words


_SAY_VOICES = {"en": ("Rishi", "Isha", "Veena", "Tara"), "hi": ("Lekha",)}


async def _run(command: list[str], stdin: bytes | None = None) -> bytes:
    process = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                   stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(process.communicate(stdin), TIMEOUT_S)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode:
        raise SpeechError(f"say ended with status {process.returncode}")
    return out


class LocalTTS:
    def __init__(self, *, endpoint: str | None = None, voice: str | None = None,
                 engine: Literal["endpoint", "macos", "stub"] | None = None) -> None:
        self._endpoint, self._voice, self._engine = (endpoint or "").rstrip("/"), voice, engine

    async def synthesize(self, text: str, language: str = "en-IN") -> Speech:
        _said(text)
        engine = self._engine or ("endpoint" if self._endpoint else None)
        if engine == "endpoint":
            return await self._from_endpoint(text)
        if engine != "stub":
            voice = await self._macos_voice(language)
            if voice:
                return await self._say(text, voice)
            if engine == "macos":
                raise SpeechError("macOS say, with a voice for this language, is not available here")
        return Speech(audio.write_wav(_encode(text)), "local-stub", "stub-tones", "stub")

    async def _from_endpoint(self, text: str) -> Speech:
        if not self._endpoint:
            raise SpeechError("the local voice endpoint is not set")
        voice = self._voice or "alloy"
        response = await _post("the local voice endpoint", f"{self._endpoint}/v1/audio/speech", max_bytes=MAX_AUDIO_BYTES,
                               json={"model": "tts-1", "input": text, "voice": voice, "response_format": "wav"})
        # ffmpeg guesses the format from the bytes, and some formats are lists of other files, which it would open here
        if response.content[:4] != b"RIFF" or response.content[8:12] != b"WAVE":
            raise SpeechError("the local voice endpoint did not send a WAV")
        try:
            samples = await asyncio.to_thread(audio_level.decode, response.content)
        except audio_level.Skip as why:
            raise SpeechError(f"the local voice endpoint sent unreadable audio: {why}") from None
        pcm = np.clip(np.rint(np.nan_to_num(samples) * 32768), -32768, 32767).astype(np.int16)
        return Speech(audio.write_wav(pcm), "local-endpoint", "tts-1", voice)

    async def has_voice(self, language: str) -> bool:
        """Whether this machine's `say` has a voice for the language."""
        return await self._macos_voice(language) is not None

    async def _macos_voice(self, language: str) -> str | None:
        say = shutil.which("say")
        if not say:
            return None
        try:
            listed = (await _run([say, "-v", "?"])).decode("utf-8", "replace")
        except (OSError, TimeoutError, SpeechError):
            return None
        # newer voices are listed as "Tara (English (India))" and chosen as "Tara"
        installed = [name.partition(" (")[0] for name in re.findall(r"^(.+?)\s+[a-z]{2,3}[_-]\w+\s+#", listed, re.M)]
        wanted = (self._voice,) if self._voice else _SAY_VOICES.get(language.split("-")[0], ())
        return next((v for v in wanted if v in installed), None)

    async def _say(self, text: str, voice: str) -> Speech:
        quoted = re.sub(r"\[(?=\[)", "[ ", text)  # "[[...]]" is a command to say
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "speech.wav")
            try:
                await _run(["say", "-v", voice, "-o", path, f"--data-format=LEI16@{RATE}", "-f", "-"], quoted.encode("utf-8", "replace"))
                with open(path, "rb") as f:
                    wav = f.read()
            except (OSError, TimeoutError) as exc:
                raise SpeechError(f"say failed ({type(exc).__name__})") from None
        return Speech(audio.write_wav(_samples(wav, "say wrote unreadable audio")), "local-macos", "say", voice)


class LocalSTT:
    """Reads the stub voice back from its samples alone."""

    async def transcribe(self, wav: bytes, language: str = "en-IN") -> Transcript:
        pcm = _samples(wav, "local-stub")
        text, words = _decode(pcm) if audio.active_rms(pcm) else ("", ())
        return Transcript(text, words, "local-stub", "stub-tones", "1", language)
