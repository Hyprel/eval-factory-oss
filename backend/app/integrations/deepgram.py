# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Deepgram Nova-3 transcription of a recording, for a project that has a Deepgram key and no ElevenLabs key.

A stereo PCM, mu-law or A-law WAV is split here and each side is sent on its own. Any other two-channel format is sent
whole with `multichannel=true`, and Deepgram splits it. A mono recording is diarized. The turns are `{role, content,
start_time, end_time}` with roles `agent` and `caller`; which side is the agent is decided as for Scribe
(`elevenlabs._pick_agent`).
"""
from __future__ import annotations

import asyncio
import struct
from typing import Any, Optional

import numpy as np

from ..providers.llm import http
from .elevenlabs import GroupTurn, _pick_agent

URL = "https://api.deepgram.com/v1/listen?model=nova-3&language=multi&smart_format=true&utterances=true"
TIMEOUT_S = 600
# WAV formats with a fixed width per sample, whose channels can be separated byte for byte
_SPLITTABLE = {1, 3, 6, 7}  # PCM, float, A-law, mu-law
_EXTENSIBLE = 0xFFFE


class DeepgramError(RuntimeError):
    pass


def split_wav(data: bytes) -> Optional[list[bytes]]:
    """The first two channels of a WAV as two mono WAVs; None when the file is not one that can be split here."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    pos, fmt, frames = 12, b"", None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt ":
            fmt = data[body:body + size]
        elif cid == b"data":
            frames = data[body:body + size]
            break
        pos = body + size + (size & 1)
    if len(fmt) < 16 or frames is None:
        return None
    tag, channels, rate, _, align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == _EXTENSIBLE and len(fmt) >= 26:
        tag = struct.unpack("<H", fmt[24:26])[0]
    width = bits // 8
    if tag not in _SPLITTABLE or channels < 2 or width < 1 or align != channels * width:
        return None
    usable = len(frames) - len(frames) % align
    samples = np.frombuffer(frames[:usable], dtype=np.uint8).reshape(-1, channels, width)
    header = struct.pack("<HHIIHH", tag, 1, rate, rate * width, width, bits)
    out = []
    for channel in (0, 1):
        side = samples[:, channel].tobytes()
        chunks = b"WAVE" + b"fmt " + struct.pack("<I", len(header)) + header + b"data" + struct.pack("<I", len(side)) + side + bytes(len(side) & 1)
        out.append(b"RIFF" + struct.pack("<I", len(chunks)) + chunks)
    return out


async def _listen(api_key: str, audio: bytes, extra: str) -> dict[str, Any]:
    response = await http().post(URL + extra, content=audio, timeout=TIMEOUT_S,
                                 headers={"Authorization": f"Token {api_key}", "Content-Type": "application/octet-stream"})
    if response.status_code >= 400:  # the body may quote what was said, so only the status is told
        raise DeepgramError(f"Deepgram answered {response.status_code}")
    results = response.json().get("results")
    if not isinstance(results, dict):
        raise DeepgramError("Deepgram sent an unreadable answer")
    return results


def _utterances(results: dict[str, Any], speaker: Optional[int] = None, key: str = "speaker") -> list[GroupTurn]:
    """Deepgram's utterances as turns; `speaker` names them all, else each utterance's `key` does."""
    turns: list[GroupTurn] = []
    for u in results.get("utterances") or []:
        text = str(u.get("transcript") or "").strip()
        if not text:
            continue
        start = float(u.get("start") or 0.0)
        turns.append({"speaker": speaker if speaker is not None else int(u.get(key) or 0), "content": text, "start_time": start,
                      "end_time": float(u.get("end") or start), "words": len(text.split())})
    return turns


def _merged(turns: list[GroupTurn]) -> list[GroupTurn]:
    """By start time, with what one side said without a break as one turn."""
    out: list[GroupTurn] = []
    for turn in sorted(turns, key=lambda t: (t["start_time"], t["speaker"])):
        if out and out[-1]["speaker"] == turn["speaker"]:
            last = out[-1]
            last["content"] = f"{last['content']} {turn['content']}"
            last["words"] += turn["words"]
            last["end_time"] = max(last["end_time"], turn["end_time"])
        else:
            out.append(turn)
    return out


def _labelled(turns: list[GroupTurn], agent: int) -> list[dict[str, Any]]:
    return [{"role": "agent" if t["speaker"] == agent else "caller", "content": t["content"], "start_time": t["start_time"],
             "end_time": t["end_time"]} for t in turns]


async def transcribe_stereo(api_key: str, audio: bytes, agent_channel: Optional[int]) -> tuple[list[dict[str, Any]], int, str]:
    """Turns of a recording with a speaker per channel, the agent's channel and how it was chosen."""
    sides = split_wav(audio)
    if sides is not None:
        heard = await asyncio.gather(*(_listen(api_key, side, "") for side in sides))
        turns = _merged([t for channel, results in enumerate(heard) for t in _utterances(results, speaker=channel)])
    else:
        turns = _merged(_utterances(await _listen(api_key, audio, "&multichannel=true"), key="channel"))
    if agent_channel is None:
        agent_channel, source = _pick_agent(turns)
    else:
        source = "user"
    return _labelled(turns, agent_channel), agent_channel, source


async def transcribe_mono(api_key: str, audio: bytes) -> list[dict[str, Any]]:
    turns = _merged(_utterances(await _listen(api_key, audio, "&diarize=true")))
    return _labelled(turns, _pick_agent(turns)[0])
