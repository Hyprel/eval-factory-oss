# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ElevenLabs Agents (Conversational AI) API client and normalisation."""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from difflib import SequenceMatcher
from datetime import datetime, timezone
from typing import Any, Optional, TypedDict, Unpack

from .. import audio_level
from ..config import settings
from ..models import TranscriptTurn
from ..providers.llm import http
from . import platform_errors
from ..transcript import tool_call, tool_result

BASE = "https://api.elevenlabs.io"


def base() -> str:
    """The API base address for every ElevenLabs call (Agents, Scribe speech-to-text, text-to-speech): BASE, or
    ELEVENLABS_API_BASE outside production (a test stub)."""
    return settings.provider_base("elevenlabs", BASE)


def ws_base() -> str:
    """base() as a WebSocket address (https -> wss, http -> ws), for the public convai conversation socket."""
    b = base()
    return "wss://" + b[len("https://"):] if b.startswith("https://") else "ws://" + b[len("http://"):] if b.startswith("http://") else b


STT_MODEL = "scribe_v3"
STT_TIMEOUT_S = 600


class ElevenLabsError(RuntimeError):
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


NO_AGENT = "ElevenLabs has no agent with this ID. Check the agent ID on the agent's page."
NO_CONVERSATION = "ElevenLabs has no conversation with this ID."


# a mono recording of a phone call has two parties. Scribe's role detection can file every word under one
# role (or label none), which hides the agent's speech inside one long "caller" turn; plain diarization of the same
# audio is then asked for, and the side that speaks first (`_pick_agent`) taken for the agent. A call where one side
# only says a few short words ("yes") is not a collapse: an agent monologue with short answers is normal.
MONO_SPEAKERS = 2
COLLAPSE_MIN_WORDS = 40  # a recording with at least this many words ...
MINORITY_MIN_WORDS = 3  # ... where the other side has fewer words than this, or no role labels, has collapsed
RECOVERED_SHARE = 0.05  # the fallback must give its second speaker at least this share of the words
AGENT_MIN_SHARE = 0.15  # role labels that give the agent less than this share of the words have filed its speech under the caller


class Run(TypedDict):
    """Consecutive words of one speaker (`_runs`)."""

    speaker: str
    start: float
    end: float
    words: int
    gaps: list[float]
    segments: list[int]


class GroupTurn(TypedDict):
    """Consecutive words of one speaker or channel (`_group`)."""

    speaker: Any  # Scribe's speaker_id (mono) or channel_index (stereo)
    content: str
    start_time: float
    end_time: float
    words: int


class RequestOptions(TypedDict, total=False):
    """The httpx request options `ElevenLabsClient._req` passes on."""

    params: dict[str, Any]
    json: dict[str, Any]


async def _scribe(api_key: str, audio: bytes, filename: str, form: dict[str, str]) -> dict[str, Any]:
    resp = await http().post(base() + "/v1/speech-to-text", headers={"xi-api-key": api_key}, data=form,
                             files={"file": (filename, audio)}, timeout=STT_TIMEOUT_S)
    if resp.status_code == 401:
        raise ElevenLabsError("ElevenLabs rejected the API key")
    if resp.status_code >= 400:
        raise ElevenLabsError(f"ElevenLabs speech-to-text returned {resp.status_code}: {resp.text[:400]}")
    return resp.json()


MONO_SETTINGS = {"model_id": STT_MODEL, "diarize": "true", "num_speakers": str(MONO_SPEAKERS),
                 "timestamps_granularity": "word"}


def _language(language_code: Optional[str]) -> dict[str, str]:
    """The Scribe form field for a language. None, "", "auto" and "multi" send none, so Scribe detects it."""
    code = (language_code or "").strip()
    return {} if code.lower() in ("", "auto", "multi") else {"language_code": code}


async def speech_to_text(api_key: str, audio: bytes, filename: str, debug: Optional[dict[str, Any]] = None,
                         language_code: Optional[str] = None) -> list[dict[str, Any]]:
    """Transcribe one two-party recording (its bytes, read from the recording store) with Scribe into
    agent/caller turns.

    Scribe diarizes the audio into at most two speakers and labels each as agent or customer. When that puts nearly
    every word on one side or labels none (`roles_collapsed`), or the turns have the shape of speech gone missing (one
    turn broken by many long silences where the other side spoke: `collapse_reason`), the audio is diarized again
    without role labels and that result is used if it clearly does better (`_better_split`).

    Scribe skips the quieter speaker of a mono mix (the original bug's root cause, a real call), so what is
    sent is a copy levelled by `audio_level.level_for_stt` (PyAV decode, agc-50ms, mono 16 kHz WAV); when that fails, the
    original bytes as before. The caller keeps the original for playback.

    `debug`, when given, is filled with a summary of each request and its response (`stt_summary`: counts and timings,
    no transcript text), the levelling (applied with its filter, or skipped and why), which fallback ran and why, and
    the turns that came out.
    """
    levelled, levelling = await audio_level.level_for_stt(audio)
    if levelled is not None:
        audio, filename = levelled, filename.rsplit(".", 1)[0] + ".wav"
    base_form = {**MONO_SETTINGS, **_language(language_code)}
    form = {**base_form, "detect_speaker_roles": "true"}
    result = await _scribe(api_key, audio, filename, form)
    requests = [stt_summary(form, result)]
    reason, used, chosen = collapse_reason(result), False, result
    if reason:
        plain = await _scribe(api_key, audio, filename, base_form)
        requests.append(stt_summary(base_form, plain))
        if _better_split(plain, result, reason):
            chosen, used = plain, True
    turns = scribe_turns(chosen)
    if debug is not None:
        debug.update(levelling=levelling, requests=requests, fallback={"reason": reason, "used": used}, out={
            "turns": len(turns),
            "agent_words": sum(len(t["content"].split()) for t in turns if t["role"] == "agent"),
            "caller_words": sum(len(t["content"].split()) for t in turns if t["role"] == "caller"),
        })
    return turns


def stt_summary(settings: dict[str, str], result: dict[str, Any]) -> dict[str, Any]:
    """What one Scribe request asked for and what came back, without any transcript text: words
    per speaker id and per any role field, words with no speaker, the kinds of entries, each speaker's first and last
    time, and the field names of the response and of its words."""
    words = [w for w in result.get("words") or [] if isinstance(w, dict)]
    spoken = [w for w in words if w.get("type", "word") == "word"]
    by_speaker: Counter = Counter()
    by_role: Counter = Counter()
    span: dict[str, list] = {}
    for w in spoken:
        speaker = w.get("speaker_id")
        if speaker:
            by_speaker[str(speaker)] += 1
            start, end = w.get("start"), w.get("end")
            first, last = span.setdefault(str(speaker), [start, end])
            span[str(speaker)] = [first if first is not None and (start is None or first <= start) else start,
                                  last if last is not None and (end is None or last >= end) else end]
        for field in ("role", "speaker_role", "speaker_label"):
            if w.get(field):
                by_role[f"{field}:{w[field]}"] += 1
    ends = [w.get("end") for w in spoken if isinstance(w.get("end"), (int, float))]
    return {
        "settings": dict(settings), "words": len(spoken), "by_speaker": dict(by_speaker), "by_role": dict(by_role),
        "no_speaker": sum(1 for w in spoken if not w.get("speaker_id")),
        "types": dict(Counter(str(w.get("type", "word")) for w in words)), "span": span,
        "last_end": max(ends) if ends else None,
        "keys": sorted(str(k) for k in result if k != "words"),
        "word_keys": sorted({str(k) for w in words for k in w}),
    }


def _speaker_words(result: dict[str, Any]) -> Counter[str]:
    return Counter(w.get("speaker_id") or "" for w in result.get("words") or [] if w.get("type", "word") == "word")


def _minority(counts: Counter[str]) -> int:
    """Words of everyone but the speaker with the most."""
    return sum(counts.values()) - max(counts.values()) if counts else 0


def roles_collapsed(result: dict[str, Any]) -> bool:
    """A recording long enough to tell where one side is essentially absent (fewer than MINORITY_MIN_WORDS words),
    whose words carry no role labels at all, or whose labels leave the agent only a sliver of the words.

    The failure seen in production files the agent's speech under the caller with a few agent words left at the ends,
    so a small *agent* share is a collapse. A small *caller* share is not: a scripted agent with short "yes" replies
    is a normal call, and treating it as collapsed would pay for a second transcription and could split the agent."""
    counts = _speaker_words(result)
    total = sum(counts.values())
    if total < COLLAPSE_MIN_WORDS:
        return False
    labelled = sum(n for speaker, n in counts.items() if speaker in ("agent", "customer"))
    if not labelled or _minority(counts) < MINORITY_MIN_WORDS:
        return True
    return counts.get("agent", 0) < AGENT_MIN_SHARE * total


# the role shares looked fine (agent 35% of the words) but the agent's middle
# turns were missing, leaving one "caller" turn from 8.4 to 78.8 s whose words came in runs with long silences between
# them, where the agent had spoken. That signature asks for plain diarization too, which replaces the result only when
# it hears clearly more speech. One long hold, a transfer, a couple of tool waits, a voicemail pause or a silent
# caller is not it: a hold is one gap, and a silent caller's "are you there?" turn has no other speaker after it.
SHAPE_MIN_S = 40.0  # calls shorter than this are not judged by their shape
GAP_S = 4.0  # a silence between two consecutive words of one turn at least this long (where a missing turn was) ...
MIN_GAPS = 4  # ... at least this many times in one turn ...
GAPS_SHARE = 0.4  # ... together more than this share of the call, in a turn with the other side before and after it,
SEGMENT_WORDS = 4  # whose stretches of speech between those silences have at least this many words (median): answers
#                    a few words long ("hello?", "are you there?", digits read out) with pauses between are normal
STRAY_WORDS = 2  # a run of at most this many words of the other side inside such a turn is folded into it
MORE_WORDS = 1.25  # plain diarization replaces a result judged by its shape only with this many times its words


def _runs(result: dict[str, Any]) -> list[Run]:
    """Consecutive spoken words of one speaker, in time order: their span, word count, the silences of GAP_S or more
    between their words, and the word counts of the stretches between those silences. A stray word or two of the other
    side inside a run is folded away and the two halves joined (as `_fold_interjections` does for turns), so one word
    misheard as the other speaker never hides the shape."""
    raw: list[Run] = []
    for w in _in_order(result.get("words") or []):
        if w.get("type", "word") != "word" or not isinstance(w.get("start"), (int, float)):
            continue
        speaker, start = w.get("speaker_id") or "", float(w["start"])
        end = float(w["end"]) if isinstance(w.get("end"), (int, float)) else start
        if raw and raw[-1]["speaker"] == speaker:
            run = raw[-1]
            if start - run["end"] >= GAP_S:
                run["gaps"].append(start - run["end"])
                run["segments"].append(0)
            run["end"], run["words"] = max(run["end"], end), run["words"] + 1
            run["segments"][-1] += 1
        else:
            raw.append({"speaker": speaker, "start": start, "end": end, "words": 1, "gaps": [], "segments": [1]})
    runs: list[Run] = []
    i = 0
    while i < len(raw):
        run, after = raw[i], raw[i + 1] if i + 1 < len(raw) else None
        held = runs[-1] if runs else None
        if (held is not None and after is not None and run["words"] <= STRAY_WORDS
                and held["speaker"] == after["speaker"] != run["speaker"]):
            gap = after["start"] - held["end"]
            if gap >= GAP_S:
                held["gaps"] += [gap, *after["gaps"]]
                held["segments"] += after["segments"]
            else:
                held["segments"][-1] += after["segments"][0]
                held["segments"] += after["segments"][1:]
                held["gaps"] += after["gaps"]
            held["end"], held["words"] = max(held["end"], after["end"]), held["words"] + after["words"]
            i += 2
            continue
        runs.append(run)
        i += 1
    return runs


def collapse_reason(result: dict[str, Any]) -> str:
    """Why this role-labelled result needs the plain-diarization fallback: "roles" (`roles_collapsed`), "sparse_turn"
    (in a call of SHAPE_MIN_S or more, one turn with the other speaker before and after it holds MIN_GAPS or more
    silences of GAP_S or longer, together over GAPS_SHARE of the call, between stretches of SEGMENT_WORDS or more words:
    the other side's turns are missing from it), or "" when it looks right."""
    if roles_collapsed(result):
        return "roles"
    runs = _runs(result)
    if len(runs) < 3:
        return ""
    span = max(r["end"] for r in runs) - min(r["start"] for r in runs)
    if span < SHAPE_MIN_S:
        return ""
    for i in range(1, len(runs) - 1):
        run = runs[i]
        segments = sorted(run["segments"])
        if (len(run["gaps"]) >= MIN_GAPS and sum(run["gaps"]) > GAPS_SHARE * span
                and segments[len(segments) // 2] >= SEGMENT_WORDS):
            return "sparse_turn"
    return ""


def _better_split(plain: dict[str, Any], labelled: dict[str, Any], reason: Optional[str] = None) -> bool:
    """Plain diarization replaces the role-labelled result only when that one needed the fallback and the fallback
    clearly recovers a second speaker (at least MINORITY_MIN_WORDS words and RECOVERED_SHARE of them). For a result
    judged by its shape (`collapse_reason` other than "roles"), it must also hear MORE_WORDS times the words: speech
    the labelled result lost, not the same words split another way."""
    reason = collapse_reason(labelled) if reason is None else reason
    if not reason:
        return False
    p = _speaker_words(plain)
    second = _minority(p)
    if second < MINORITY_MIN_WORDS or second < RECOVERED_SHARE * sum(p.values()):
        return False
    return reason == "roles" or sum(p.values()) >= MORE_WORDS * sum(_speaker_words(labelled).values())


def scribe_turns(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Scribe words -> turns: consecutive words of one speaker form a turn.

    `agent` becomes the agent and `customer` the caller. Without role labels the agent is the side `_pick_agent`
    chooses (the first speaker, unless that is a bare "Hello?" answering the phone). Audio events such as (laughter)
    are dropped, the pause before the other side speaks does not stretch the turn before it, and a short
    backchannel inside the other side's turn is folded away (as for stereo, `_fold_interjections`).
    """
    words = [{**w, "end": w.get("start")} if w.get("type") == "spacing" else w for w in _in_order(result.get("words") or [])]
    turns = _fold_interjections([t for t in _group(words, lambda word: word.get("speaker_id") or "") if t["content"].strip()])
    roles = {"agent": "agent", "customer": "caller"}
    agent = _pick_agent(turns)[0] if turns else ""
    return [
        {"role": roles.get(t["speaker"]) or ("agent" if t["speaker"] == agent else "caller"),
         "content": t["content"].strip(), "start_time": t["start_time"], "end_time": float(t["end_time"])}
        for t in turns
    ]


def _in_order(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Scribe's words in time order (a list grouped by speaker, or shuffled, still reads as the call went), and an
    entry with no speaker id given the speaker of the labelled word nearest to it in time (the one before it on a tie),
    so a missing label never splits a turn or moves a word to the other side."""
    keyed, at = [], 0.0
    for i, w in enumerate(w for w in words if isinstance(w, dict)):
        if isinstance(w.get("start"), (int, float)):
            at = float(w["start"])
        keyed.append((at, i, w))  # a word with no time keeps its place after the word before it
    ordered = [w for _at, _i, w in sorted(keyed, key=lambda x: (x[0], x[1]))]
    labelled = [i for i, w in enumerate(ordered) if w.get("speaker_id") and w.get("type", "word") == "word"]
    if not labelled or len(labelled) == len(ordered):
        return ordered
    out, k = [], 0  # labelled[k] is the first labelled word at or after i
    for i, w in enumerate(ordered):
        while k < len(labelled) and labelled[k] < i:
            k += 1
        if w.get("speaker_id"):
            out.append(w)
            continue
        before = ordered[labelled[k - 1]] if k > 0 else None
        after = ordered[labelled[k]] if k < len(labelled) else None
        start = float(w.get("start") or 0.0)
        if before is None or (after is not None and float(after.get("start") or 0.0) - float(w.get("end") or start)
                              < start - float(before.get("end") or before.get("start") or 0.0)):
            out.append({**w, "speaker_id": after["speaker_id"]})
        else:
            out.append({**w, "speaker_id": before["speaker_id"]})
    return out


def _group(words: list[dict[str, Any]], speaker_of: Callable[[dict[str, Any]], Any]) -> list[GroupTurn]:
    """Consecutive words of one speaker (as `speaker_of` names it) form a turn; audio events are dropped."""
    turns: list[GroupTurn] = []
    for word in words:
        kind, speaker = word.get("type"), speaker_of(word)
        if kind == "audio_event":
            continue
        if turns and turns[-1]["speaker"] == speaker:
            text = word.get("text") or ""
            if kind != "spacing" and turns[-1]["content"] and not turns[-1]["content"][-1].isspace() and not text[:1].isspace():
                text = " " + text  # no spacing entry between two words: keep them two words
            turns[-1]["content"] += text
            turns[-1]["end_time"] = word.get("end") or turns[-1]["end_time"]
            turns[-1]["words"] += kind != "spacing"
            continue
        if kind == "spacing":
            continue
        start = float(word.get("start") or 0.0)
        turns.append({"speaker": speaker, "content": word.get("text") or "", "start_time": start,
                      "end_time": float(word.get("end") or start), "words": 1})
    return turns


async def speech_to_text_stereo(api_key: str, audio: bytes, filename: str, agent_channel: Optional[int],
                                language_code: Optional[str] = None) -> Optional[tuple[list[dict[str, Any]], int, str]]:
    """Transcribe a recording with the agent on one channel and the caller on another.

    Scribe's multichannel mode transcribes each channel on its own (one speaker per channel, so no diarization; each
    channel is billed at the full duration). `agent_channel` is 0 (left) or 1 (right); None lets `channel_turns` decide.
    Returns the merged turns, the agent's channel and how it was chosen, or None when the channels say the same thing
    (one mix copied to both sides): the caller then transcribes it as mono.
    """
    form = {"model_id": STT_MODEL, **_language(language_code), "use_multi_channel": "true", "timestamps_granularity": "word"}
    result = await _scribe(api_key, audio, filename, form)
    if _same_words(_channel_words(result)):
        return None
    return channel_turns(result, agent_channel)


def _channel_words(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Every word with its channel, from either output style: one transcript per channel, or one combined list."""
    words = []
    if result.get("transcripts"):
        for index, transcript in enumerate(result["transcripts"]):
            channel = transcript.get("channel_index")
            for word in transcript.get("words") or []:
                ch = word.get("channel_index")
                words.append({**word, "channel_index": ch if ch is not None else (channel if channel is not None else index)})
    else:
        words = [{**word, "channel_index": word.get("channel_index") or 0} for word in result.get("words") or []]
    # a gap between one side's words often spans the other side's turn: it must not stretch the turn it ends
    words = [{**word, "end": word.get("start")} if word.get("type") == "spacing" else word for word in words]
    return sorted(words, key=lambda word: float(word.get("start") or 0.0))


SAME_WORDS_CAP = 5000  # words per channel compared; enough to tell one mix from two speakers


def _same_words(words: list[dict[str, Any]]) -> bool:
    """Two channels that mostly say the same words carry one mix, not one speaker each.

    Compares the channels' word pairs (bigrams) as multisets: linear in the words, so a long call never blocks the
    event loop. Two real speakers share common words but few word pairs; one mix on both sides shares nearly all.
    """
    by_channel: dict[int, list[str]] = {}
    for word in words:
        if word.get("type") == "word":
            text = re.sub(r"[^\w']", "", (word.get("text") or "").lower())
            if text:
                by_channel.setdefault(word["channel_index"], []).append(text)
    if len(by_channel) < 2:
        return False
    pairs = [Counter(zip(ws[:SAME_WORDS_CAP], ws[1:SAME_WORDS_CAP])) for ws in by_channel.values()]
    first, *others = pairs
    for other in others:
        total = sum(first.values()) + sum(other.values())
        if not total or 2 * sum((first & other).values()) / total < 0.6:
            return False
    return True


# A short interjection ("mm-hm", "yeah") while the other side is talking is not a turn of its own.
INTERJECTION_WORDS = 2
INTERJECTION_S = 1.0
INTERJECTION_GAP_S = 0.5  # the other side was talking up to this long before it, and goes on within this long after


def _is_interjection(turn: GroupTurn, before: Optional[GroupTurn], after: Optional[GroupTurn]) -> bool:
    return (before is not None and after is not None
            and before["speaker"] == after["speaker"] != turn["speaker"]
            and turn["words"] <= INTERJECTION_WORDS and turn["end_time"] - turn["start_time"] < INTERJECTION_S
            and turn["start_time"] <= before["end_time"] + INTERJECTION_GAP_S
            and after["start_time"] <= turn["end_time"] + INTERJECTION_GAP_S)


def _fold_interjections(turns: list[GroupTurn]) -> list[GroupTurn]:
    """Drop short interjections inside the other side's turn and join that turn's two halves, so a backchannel never
    splits a turn, ends the call, opens a silence or adds a response time. The transcript stays in time order."""
    out: list[GroupTurn] = []
    i = 0
    while i < len(turns):
        turn, after = turns[i], turns[i + 1] if i + 1 < len(turns) else None
        if _is_interjection(turn, out[-1] if out else None, after):
            held = out[-1]
            held["content"] = held["content"].rstrip() + " " + after["content"].lstrip()
            held["end_time"], held["words"] = after["end_time"], held["words"] + after["words"]
            i += 2
            continue
        out.append(turn)
        i += 1
    return out


# What someone answering the phone says before anything else; normalised (lower case, no punctuation).
BARE_GREETINGS = frozenset({
    "hello", "hello hello", "hi", "hey", "yes", "yeah", "yes speaking", "speaking", "haan", "haan ji", "ji", "ji haan",
    "hello ji", "namaste", "hallo", "allo", "hola", "bonjour",
})


def _bare(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _pick_agent(turns: list[GroupTurn]) -> tuple[int, str]:
    """The agent's channel when the upload did not say, and why.

    The side that speaks first is the agent ("auto:speaks_first"), as on the mono path, unless its first turn is only a
    bare answer-the-phone word or two ("Hello?", "Yes, speaking", "Haan ji") and the other side's first turn has 4 or
    more words: then the call is outbound and the other side is the agent ("auto:bare_greeting").
    """
    if not turns:
        return 0, "auto:speaks_first"
    first = turns[0]
    reply = next((t for t in turns if t["speaker"] != first["speaker"]), None)
    if reply is not None and first["words"] <= 2 and _bare(first["content"]) in BARE_GREETINGS and reply["words"] >= 4:
        return reply["speaker"], "auto:bare_greeting"
    return first["speaker"], "auto:speaks_first"


def channel_turns(result: dict[str, Any], agent_channel: Optional[int]) -> tuple[list[dict[str, Any]], int, str]:
    """Scribe multichannel words -> agent/caller turns merged by time, the agent's channel and how it was chosen.

    The agent's channel is `agent_channel` ("user"), or `_pick_agent`'s guess ("auto:speaks_first" or
    "auto:bare_greeting"); every other channel is the caller. Consecutive words on one channel form a turn, so turns interleave as the two sides take turns and
    keep the real start and end times of their words. A short interjection inside the other side's turn is dropped and
    that turn kept whole (`_fold_interjections`).
    """
    turns = _fold_interjections([t for t in _group(_channel_words(result), lambda word: word["channel_index"])
                                 if t["content"].strip()])
    if agent_channel is None:
        agent_channel, source = _pick_agent(turns)
    else:
        source = "user"
    return [
        {"role": "agent" if t["speaker"] == agent_channel else "caller",
         "content": t["content"].strip(), "start_time": t["start_time"], "end_time": float(t["end_time"])}
        for t in turns
    ], agent_channel, source


# turn timings from the call audio

ALIGN_MIN_SHARE = 0.4  # a turn is timed when at least this share of its words is found in the audio, in order
ALIGN_MAX_TOKENS = 40000  # about four hours of speech; longer calls are left untimed rather than block a worker


async def speech_to_words(api_key: str, audio: bytes, filename: str) -> dict[str, Any]:
    """Scribe's word list with start and end times for a conversation's audio. No diarization or role detection: the
    ElevenLabs transcript already says who spoke, the audio only adds when. The language is detected."""
    return await _scribe(api_key, audio, filename, {"model_id": STT_MODEL, "timestamps_granularity": "word", "tag_audio_events": "false"})


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower().replace("'", "").replace("\u2019", ""))


def align_turns(transcript: list[dict[str, Any]], result: dict[str, Any]) -> tuple[list[dict[str, Any]], int, int]:
    """Give the spoken turns of an ElevenLabs transcript the times of their words in the call audio.

    The turns' words and Scribe's words are matched in order (difflib), so a word Scribe heard differently, a filler
    or a number spelt out only leaves a gap. A turn with at least ALIGN_MIN_SHARE of its words matched starts at its
    first matched word and ends at its last; any other spoken turn keeps its ElevenLabs start and no end time.
    Tool turns keep their ElevenLabs instant. Returns (new transcript, turns timed, spoken turns).
    """
    spoken = [i for i, t in enumerate(transcript) if t.get("role") in ("agent", "caller")]
    words = [w for w in result.get("words") or [] if w.get("type", "word") == "word" and w.get("start") is not None]
    ours: list[str] = []
    owner: list[int] = []  # turn index of each of our tokens
    for i in spoken:
        toks = _tokens(transcript[i].get("content") or "")
        ours += toks
        owner += [i] * len(toks)
    theirs: list[str] = []
    word_of: list[int] = []  # Scribe word index of each of their tokens
    for j, w in enumerate(words):
        toks = _tokens(w.get("text") or "")
        theirs += toks
        word_of += [j] * len(toks)
    if not ours or not theirs or len(ours) + len(theirs) > ALIGN_MAX_TOKENS:
        return transcript, 0, len(spoken)
    matched: dict[int, list[int]] = {}
    for block in SequenceMatcher(None, ours, theirs, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            matched.setdefault(owner[block.a + k], []).append(word_of[block.b + k])
    out, timed = list(transcript), 0
    for i in spoken:
        need = max(1, math.ceil(ALIGN_MIN_SHARE * len(_tokens(transcript[i].get("content") or ""))))
        hits = matched.get(i) or []
        if len(hits) >= need:
            first, last = words[min(hits)], words[max(hits)]
            start = float(first["start"])
            out[i] = {**transcript[i], "start_time": round(start, 3), "end_time": round(max(float(last.get("end") or start), start), 3)}
            timed += 1
        else:
            out[i] = {**transcript[i], "end_time": None}
    return out, timed, len(spoken)


class ElevenLabsClient:
    def __init__(self, api_key: str):
        self._headers = {"xi-api-key": api_key}

    async def _req(self, method: str, path: str, missing: Optional[str] = None, **kw: Unpack[RequestOptions]) -> Any:
        """`missing` is what a 404 means here. The raw error body goes to the server log only."""
        resp = await http().request(method, base() + path, headers=self._headers, **kw)
        if resp.status_code >= 400:
            platform_errors.logged("ElevenLabs", method, path, resp.status_code, resp.text)
            raise ElevenLabsError(platform_errors.message("ElevenLabs", resp.status_code, missing=missing), resp.status_code)
        return resp.json() if resp.content else None

    async def list_agents(self) -> list[dict[str, Any]]:
        data = await self._req("GET", "/v1/convai/agents", params={"page_size": 100})
        return data.get("agents") or []

    async def get_agent(self, agent_id: str) -> dict[str, Any]:
        return await self._req("GET", f"/v1/convai/agents/{agent_id}", missing=NO_AGENT)

    async def set_system_prompt(self, agent_id: str, prompt: str) -> dict[str, Any]:
        """Replace the agent's system prompt; ElevenLabs merges the partial config."""
        body = {"conversation_config": {"agent": {"prompt": {"prompt": prompt}}}}
        return await self._req("PATCH", f"/v1/convai/agents/{agent_id}", missing=NO_AGENT, json=body)

    async def set_first_message(self, agent_id: str, text: str) -> dict[str, Any]:
        """Replace the line the agent speaks first, before its prompt has any say."""
        body = {"conversation_config": {"agent": {"first_message": text}}}
        return await self._req("PATCH", f"/v1/convai/agents/{agent_id}", missing=NO_AGENT, json=body)

    async def signed_url(self, agent_id: str) -> str:
        """A short-lived address for one realtime conversation with the agent."""
        data = await self._req("GET", "/v1/convai/conversation/get-signed-url", missing=NO_AGENT, params={"agent_id": agent_id})
        return data["signed_url"]

    async def create_agent(self, name: str, prompt: str, first_message: str = "", language: str = "en") -> str:
        """A new agent with the platform's default voice and model. Returns its id."""
        body = {"name": name, "conversation_config": {"agent": {"first_message": first_message, "language": language, "prompt": {"prompt": prompt}}}}
        data = await self._req("POST", "/v1/convai/agents/create", json=body)
        return data["agent_id"]

    async def duplicate_agent(self, agent_id: str, name: str) -> str:
        """Copy an agent with everything it has (voice, tools, settings). Returns the new agent's id."""
        data = await self._req("POST", f"/v1/convai/agents/{agent_id}/duplicate", missing=NO_AGENT, json={"name": name})
        return data["agent_id"]

    async def list_conversations(self, agent_id: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"page_size": min(limit, 100)}
        if agent_id:
            params["agent_id"] = agent_id
        data = await self._req("GET", "/v1/convai/conversations", missing=NO_AGENT if agent_id else None, params=params)
        return data.get("conversations") or []

    async def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        return await self._req("GET", f"/v1/convai/conversations/{conversation_id}", missing=NO_CONVERSATION)


def first_message_of(a: dict[str, Any]) -> str:
    """The opening line in a get_agent reply ("" when it has none)."""
    agent = ((a or {}).get("conversation_config") or {}).get("agent") or {}
    return str(agent.get("first_message") or "")


def agent_tools(prompt: dict[str, Any]) -> list[dict[str, str]]:
    """The tools an ElevenLabs agent's prompt config names: inline `tools` (older agents), the system tools set in
    `built_in_tools`, and workspace tools by id from `tool_ids` (current agents). Ids are shown as they are: reading each
    tool's name would be one more platform call per tool. An id an inline tool already names is not listed twice."""
    out: list[dict[str, str]] = []
    seen_ids: set = set()
    for t in prompt.get("tools") or []:
        if not isinstance(t, dict):
            continue
        out.append({"name": t.get("name") or t.get("id") or "tool", "description": t.get("description", "")})
        if t.get("id"):
            seen_ids.add(t["id"])
    names = {t["name"] for t in out}
    for key, t in (prompt.get("built_in_tools") or {}).items():
        if not t:
            continue  # a system tool that is not turned on
        name = (t.get("name") if isinstance(t, dict) else None) or key
        if name not in names:
            out.append({"name": name, "description": (t.get("description") if isinstance(t, dict) else "") or ""})
            names.add(name)
    for tid in prompt.get("tool_ids") or []:
        if tid and tid not in seen_ids:
            out.append({"name": str(tid), "id": str(tid), "description": ""})
            seen_ids.add(tid)
    return out


def agent_summary(a: dict[str, Any]) -> dict[str, Any]:
    conv = a.get("conversation_config") or {}
    agent = conv.get("agent") or {}
    prompt = agent.get("prompt") or {}
    tools = agent_tools(prompt)
    return {
        "id": a.get("agent_id"),
        "name": a.get("name") or "Untitled agent",
        "first_message": agent.get("first_message") or "",
        "system_prompt": prompt.get("prompt") or "",
        "model": prompt.get("llm") or "",
        "language": agent.get("language") or "en",
        "tools": tools,
    }


def conversation_to_record(conv: dict[str, Any]) -> dict[str, Any]:
    transcript: list[TranscriptTurn] = []
    for m in conv.get("transcript") or []:
        start = float(m.get("time_in_call_secs") or 0.0)
        for tc in m.get("tool_calls") or []:
            transcript.append(tool_call(tc.get("tool_name"), tc.get("params_as_json"), tc.get("request_id"), start))
        for tr in m.get("tool_results") or []:
            transcript.append(tool_result(tr.get("result_value", ""), tr.get("request_id"), start, tr.get("tool_name"), tr.get("is_error")))
        if m.get("message"):
            role = "agent" if m.get("role") == "agent" else "caller"
            # ElevenLabs gives when a turn started, not when it ended: end_time stays unknown so no response
            # latency is computed from start-to-start gaps, which count the caller's speaking time. A synced
            # call gets real times from its audio afterwards (elevenlabs_import.add_timings)
            transcript.append({"role": role, "content": m["message"], "start_time": start, "end_time": None})
    meta = conv.get("metadata") or {}
    started = meta.get("start_time_unix_secs")
    return {
        "external_id": conv.get("conversation_id") or "",
        "transcript": transcript,
        "duration_s": float(meta.get("call_duration_secs") or 0.0),
        "ended_reason": meta.get("termination_reason") or conv.get("status") or "",
        "recording_url": "",
        "customer_number": ((meta.get("phone_call") or {}).get("external_number")) or "",
        "call_started_at": datetime.fromtimestamp(started, tz=timezone.utc) if started else None,
        "latency": {},
        "metadata": {"status": conv.get("status"), "cost": meta.get("cost"), "agent_id": conv.get("agent_id"), "has_audio": bool(conv.get("has_audio")),
                     "summary": (conv.get("analysis") or {}).get("transcript_summary")},
        "dynamic_variables": ((conv.get("conversation_initiation_client_data") or {}).get("dynamic_variables")) or {},
    }
