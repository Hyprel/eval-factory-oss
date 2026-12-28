# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Insights: what conversations are about, grouped by meaning.

A facet is one question asked of every conversation. Each conversation's answer is a short text; the text is
turned into a vector by an embedding model that runs on this machine, and the vectors are clustered into a
map of groups and sub-groups (see insights_cluster).

  - The built-in facet, "What callers ask for", takes the caller's own first substantial turns. No model reads
    the conversation, so it costs nothing and is filled in as conversations arrive.
  - A custom facet has a name and an instruction. The project's judge model answers it per conversation in a
    short phrase. That costs one request per conversation, so it only runs when asked to, for a stated number
    of conversations (or, per facet, for each new conversation when the user switches that on).

A conversation that arrives after a map was built is placed on it straight away: it joins the nearest
sub-group, or is marked "fits no group" when nothing is close. Rebuilding re-clusters everything.

Nothing here sends conversation text anywhere except to the project's own judge model, and only for custom
facets and for naming groups. Test calls (environment "uat") never get on a map.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import CoroutineType
from typing import Any, Callable, Literal, Optional, Protocol, TypedDict

import numpy as np
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import case, delete, exists, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .services import conversations as conversation_store
from .services.evidence import still_there
from .services import scores as score_store
from . import features
from . import insights_cluster as cluster
from . import stack, telemetry
from .config import ROOT, settings
from .db import session_scope
from .insights_models import InsightFacet, InsightFacetRow, InsightItem, InsightMap
from .models import Agent, CallLog, Project
from .providers.llm import LLMConfig, chat_json
from .simulation import NOT_PRODUCTION, production
from .enums import FacetKind, Fit

log = logging.getLogger("app.insights")

BUILTIN_KEY = "request"
BUILTIN_NAME = "What callers ask for"
BUILTIN_NOTE = "The caller's request in their own words, taken from their first turns. No model reads the conversation."
MAX_FACETS = 12
MAX_READ = 500            # custom facet: most conversations one "read" may send to the judge model
MAX_POINTS = 6000         # most points one map response carries
EMBED_BATCH = 64
LLM_PARALLEL = 4
CATCH_UP = 25             # conversations the arrival hook also picks up when earlier ones were missed


class InsightsSettings(BaseSettings):
    """Read from the same .env as the rest of the app, with an INSIGHTS_ prefix."""

    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="INSIGHTS_", extra="ignore")

    # Any text model fastembed lists, e.g. sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 for
    # Hindi and other languages. "hash" needs no download at all (word hashing; rough, for tests and air gaps).
    embed_model: str = "BAAI/bge-small-en-v1.5"
    model_dir: str = ""    # where the model files are kept; defaults to <data dir>/models
    live: bool = True      # place each conversation on the map as it arrives


cfg = InsightsSettings()


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Word and word-pair hashing into 256 dimensions. No model file, no download; similar wording lands close."""

    name = "hash"
    dim = 256

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = re.findall(r"[^\W_]+", text.lower())
            for token in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
                digest = hashlib.blake2b(token.encode(), digest_size=5).digest()
                out[row, int.from_bytes(digest[:4], "big") % self.dim] += 1.0 if digest[4] & 1 else -1.0
        return cluster.normalize(out)


class FastEmbedder:
    """A small ONNX sentence model run by fastembed on the CPU. Loaded on first use, never at start-up."""

    def __init__(self, name: str, cache_dir: str):
        self.name = name
        self._cache_dir = cache_dir
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
                from fastembed import TextEmbedding

                os.makedirs(self._cache_dir, exist_ok=True)
                try:   # already on disk: start without touching the network
                    self._model = TextEmbedding(self.name, cache_dir=self._cache_dir, local_files_only=True)
                except Exception:   # noqa: BLE001 - first run: fetch the model files once
                    self._model = TextEmbedding(self.name, cache_dir=self._cache_dir)
            return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        model = self._load()
        return cluster.normalize(np.array(list(model.embed(texts, batch_size=EMBED_BATCH)), dtype=np.float32))


_embedder: Optional[Embedder] = None
_embed_error = ""
# One worker: embedding and clustering are CPU work, kept off the event loop and never run side by side.
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="insights")


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        if cfg.embed_model.strip().lower() == "hash":
            _embedder = HashEmbedder()
        else:
            _embedder = FastEmbedder(cfg.embed_model.strip(), cfg.model_dir or str(settings.data_dir / "models"))
    return _embedder


def set_embedder(embedder: Optional[Embedder]) -> None:
    """Swap the embedding model (tests use a stub). None goes back to the configured one."""
    global _embedder, _embed_error
    _embedder, _embed_error = embedder, ""


def embed(texts: list[str]) -> np.ndarray:
    """Vectors for `texts`, unit length. Blocking: call it from the worker thread, not the event loop."""
    global _embed_error
    try:
        vectors = get_embedder().embed(texts)
        _embed_error = ""
        return vectors
    except Exception as exc:
        log.warning("insights: the embedding model %s could not be loaded: %s", get_embedder().name, exc)
        _embed_error = "Conversations cannot be grouped by meaning right now: the part that does it could not start. Try again, or ask an admin to check the server log."
        raise


class EmbedderStatus(TypedDict):
    model: str
    loaded: bool
    error: str


def embedder_status() -> EmbedderStatus:
    model = get_embedder()
    return {"model": model.name, "loaded": getattr(model, "_model", True) is not None, "error": _embed_error}


async def _in_worker[T](fn: Callable[..., T], *args: object) -> T:
    return await asyncio.get_running_loop().run_in_executor(_pool, fn, *args)


def _pack(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def _unpack(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)

_GREETING = re.compile(r"^\s*(?:(?:hi|hello|hey|hiya|good (?:morning|afternoon|evening)|namaste)(?: there)?[\s,.!-]*)+", re.I)
_FILLER = re.compile(
    r"^(?:yes|yeah|yep|no|nope|ok|okay|sure|fine|right|hello|hi|hey|thanks|thank you|speaking|this is \w+|who is this|"
    r"haan|ji|hmm+|uh+|um+|go ahead|please|alright)[\s,.!?]*$",
    re.I,
)


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text)


def caller_request(transcript: list[dict[str, Any]] | None, limit: int = 360) -> str:
    """The caller's request in their own words: their first one or two turns that say something.

    Greetings and one-word replies are skipped, so a voice call that opens with "Hello?" still yields the
    request that follows. Returns "" when the caller never spoke.
    """
    turns = [" ".join(str(t.get("content") or "").split()) for t in transcript or [] if isinstance(t, dict) and t.get("role") == "caller"]
    picked: list[str] = []
    said = 0
    for turn in turns:
        body = _GREETING.sub("", turn).strip()
        if not body or _FILLER.match(body) or len(_words(body)) < 3:
            continue
        picked.append(body[0].upper() + body[1:])
        said += len(_words(body))
        if said >= 8 or len(picked) >= 2:
            break
    text = " ".join(picked) if picked else " ".join(t for t in turns if t)
    return text[:limit].strip()


def _excerpt(transcript: list[dict[str, Any]] | None, limit: int = 4000) -> str:
    """The conversation as "Caller: … / Agent: …" lines; a long one keeps its start and its end."""
    lines = [
        f"{'Agent' if t.get('role') == 'agent' else 'Caller'}: {' '.join(str(t.get('content') or '').split())}"
        for t in transcript or []
        if isinstance(t, dict) and t.get("role") in ("agent", "caller") and str(t.get("content") or "").strip()
    ]
    text = "\n".join(lines)
    if len(text) <= limit:
        return text
    head, tail = text[: int(limit * 0.7)].rsplit("\n", 1)[0], text[-int(limit * 0.3) :].split("\n", 1)[-1]
    return f"{head}\n[…]\n{tail}"


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def ensure_builtin(db: Session, project_id: int) -> InsightFacet:
    facet = db.scalars(select(InsightFacet).where(InsightFacet.project_id == project_id, InsightFacet.key == BUILTIN_KEY)).first()
    if facet is None:
        try:
            with db.begin_nested():
                facet = InsightFacet(project_id=project_id, key=BUILTIN_KEY, name=BUILTIN_NAME, instruction=BUILTIN_NOTE, kind=FacetKind.BUILTIN)
                db.add(facet)
                db.flush()
        except IntegrityError:   # another request created it a moment ago
            facet = db.scalars(select(InsightFacet).where(InsightFacet.project_id == project_id, InsightFacet.key == BUILTIN_KEY)).one()
    return facet


def create_facet(db: Session, project_id: int, name: str, instruction: str) -> InsightFacet:
    name, instruction = " ".join(name.split())[:120], instruction.strip()[:1200]
    if not name or not instruction:
        raise ValueError("Give the question a name and say what to look for in each conversation.")
    taken = set(db.scalars(select(InsightFacet.key).where(InsightFacet.project_id == project_id)))
    if len(taken) >= MAX_FACETS:
        raise ValueError(f"A project can have {MAX_FACETS} questions. Delete one first.")
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60] or "facet"
    key, n = base, 2
    while key in taken:
        key, n = f"{base}_{n}", n + 1
    facet = InsightFacet(project_id=project_id, key=key, name=name, instruction=instruction, kind=FacetKind.CUSTOM)
    db.add(facet)
    db.flush()
    return facet


def _eligible(project_id: int):
    """Production conversations of a project; test calls stay out of every map."""
    return (CallLog.project_id == project_id) & production()


def _stamp():
    return func.coalesce(CallLog.call_started_at, CallLog.created_at)


def _pending_ids(db: Session, facet: InsightFacet, limit: Optional[int] = None, agent_id: Optional[int] = None) -> list[int]:
    """Conversations this facet has not read yet, newest first."""
    read = exists().where(InsightItem.facet_id == facet.id, InsightItem.call_log_id == CallLog.id)
    q = select(CallLog.id).where(_eligible(facet.project_id), ~read)
    if agent_id:
        q = q.where(CallLog.agent_id == agent_id)
    q = q.order_by(_stamp().desc(), CallLog.id.desc())
    return list(db.scalars(q.limit(limit) if limit else q))


def _leaves_to_blob(leaves: list[cluster.Leaf]) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        group=np.array([leaf.group for leaf in leaves], dtype=np.int32),
        sub=np.array([leaf.sub for leaf in leaves], dtype=np.int32),
        size=np.array([leaf.size for leaf in leaves], dtype=np.int32),
        centroid=np.stack([leaf.centroid for leaf in leaves]).astype(np.float32),
        anchor=np.stack([leaf.anchor for leaf in leaves]).astype(np.float32),
        radius=np.array([leaf.radius for leaf in leaves], dtype=np.float32),
        basis=np.stack([leaf.basis for leaf in leaves]).astype(np.float32),
        scale=np.array([leaf.scale for leaf in leaves], dtype=np.float32),
    )
    return buffer.getvalue()


def _leaves_from_blob(blob: bytes) -> list[cluster.Leaf]:
    if not blob:
        return []
    with np.load(io.BytesIO(blob)) as data:
        return [
            cluster.Leaf(
                group=int(data["group"][i]), sub=int(data["sub"][i]), size=int(data["size"][i]), centroid=data["centroid"][i],
                anchor=data["anchor"][i], radius=float(data["radius"][i]), basis=data["basis"][i], scale=float(data["scale"][i]),
            )
            for i in range(len(data["group"]))
        ]


def _current_map(db: Session, facet_id: int) -> Optional[InsightMap]:
    return db.scalars(select(InsightMap).where(InsightMap.facet_id == facet_id)).first()


def _place(db: Session, facet: InsightFacet, items: list[InsightItem]) -> int:
    """Put items on the facet's current map without re-clustering. Returns how many were placed."""
    current = _current_map(db, facet.id)
    if current is None or current.model != get_embedder().name:
        return 0   # no map yet, or one drawn with another model: these wait for the next build
    leaves = _leaves_from_blob(current.arrays)
    placed = 0
    for item in items:
        if not item.vector or item.model != current.model or not leaves:
            continue
        vector = _unpack(item.vector)
        index, sim = cluster.nearest_leaf(leaves, vector)
        leaf = leaves[index]
        item.x, item.y = cluster.place(leaf, vector, item.call_log_id)
        item.group_no, item.sub_no, item.sim = leaf.group, leaf.sub, sim
        item.fit = cluster.fit_label(sim, current.loose_below, current.none_below)
        item.map_id, item.live = current.id, True
        placed += 1
    return placed


def _store(db: Session, facet: InsightFacet, values: list[tuple[int, str, str]]) -> list[InsightItem]:
    """Save one facet's values for some conversations: [(conversation id, value, hash of its source)].

    Embeds the values that are new or changed and places them on the current map. A value of "" records that
    the conversation was read and the facet does not apply.
    """
    if not values:
        return []
    model = get_embedder().name
    known = {i.call_log_id: i for i in db.scalars(select(InsightItem).where(InsightItem.facet_id == facet.id, InsightItem.call_log_id.in_([v[0] for v in values])))}
    changed: list[InsightItem] = []
    for call_id, text, source in values:
        item = known.get(call_id)
        if item is not None and item.text == text and item.model == model and (item.vector or not text):
            item.source_hash = source
            continue
        if item is None:
            item = InsightItem(project_id=facet.project_id, facet_id=facet.id, call_log_id=call_id)
            db.add(item)
        item.text, item.source_hash, item.model = text, source, model
        item.vector = None
        item.map_id = item.group_no = item.sub_no = item.x = item.y = item.sim = item.fit = item.live = None
        changed.append(item)
    with_text = [i for i in changed if i.text]
    for start in range(0, len(with_text), EMBED_BATCH):
        chunk = with_text[start : start + EMBED_BATCH]
        for item, vector in zip(chunk, embed([i.text for i in chunk])):
            item.vector = _pack(vector)
    there = still_there(db, [v[0] for v in values])  # only now: embedding may take long
    for item in {*changed, *known.values()}:
        if item.call_log_id not in there:  # deleted while it was read: the others keep their answers
            db.expunge(item)
    changed, with_text = [i for i in changed if i.call_log_id in there], [i for i in with_text if i.call_log_id in there]
    db.flush()
    _place(db, facet, with_text)
    return changed


def _read_builtin(project_id: int, call_ids: list[int]) -> int:
    """Take the caller's request from each conversation, embed it and store it. Blocking; runs in the worker."""
    done = 0
    for start in range(0, len(call_ids), 200):
        with session_scope() as db:
            facet = ensure_builtin(db, project_id)
            calls = db.scalars(select(CallLog).where(CallLog.id.in_(call_ids[start : start + 200]), _eligible(project_id))).all()
            values = []
            for call in calls:
                text = caller_request(conversation_store.mirrored(call))
                values.append((call.id, text, _hash(text)))
            _store(db, facet, values)
            done += len(values)
    return done


FACET_SYSTEM = (
    "You read one conversation between a caller and an AI agent and answer one question about it. Thousands of "
    "answers will be grouped by meaning, so the same thing must always be worded the same way.\n"
    "Rules:\n"
    "- Answer in one short phrase of at most 12 words, in plain English, lower case, with no full stop.\n"
    "- Describe the kind of thing, not this caller: no names, numbers, dates, ids or amounts.\n"
    "- Answer only what the question asks. Do not summarise the conversation.\n"
    "- If the question does not apply to this conversation, or the conversation does not say, answer with an empty string.\n"
    'Reply with JSON: {"answer": "..."}'
)


class FacetBrief(TypedDict):
    id: int
    name: str
    instruction: str


def _facet_prompt(facet: FacetBrief, excerpt: str, failed: list[str]) -> str:
    parts = [f"Question name: {facet['name']}\nQuestion: {facet['instruction']}"]
    if failed:
        parts.append("Checks this conversation failed:\n" + "\n".join(f"- {line}" for line in failed))
    parts.append("Conversation:\n" + excerpt)
    return "\n\n".join(parts)


def _clean_answer(raw: Any) -> str:
    text = " ".join(str(raw or "").split()).strip(" .\"'")
    if text.lower() in ("", "n/a", "na", "none", "not applicable", "unknown", "null"):
        return ""
    return text[:160]


async def _answer(facet: FacetBrief, excerpt: str, failed: list[str], llm: LLMConfig) -> str:
    """One custom facet's value for one conversation."""
    if llm.provider == "mock":   # keyless stand-in: the caller's opening words
        first = next((line[8:] for line in excerpt.splitlines() if line.startswith("Caller: ")), "")
        return _clean_answer(" ".join(first.lower().split()[:12]))
    out = await chat_json(llm, [{"role": "system", "content": FACET_SYSTEM}, {"role": "user", "content": _facet_prompt(facet, excerpt, failed)}], max_tokens=200, name="insights: answer facet", data_class="masked")
    return _clean_answer(out.get("answer"))


def _load_for_llm(project_id: int, facet_id: int, call_ids: list[int]) -> tuple[Optional[FacetBrief], list[tuple[int, str, list[str], str]]]:
    """What the judge model needs for each conversation: (id, excerpt, failed checks, hash). No handle is kept."""
    with session_scope() as db:
        facet = db.get(InsightFacet, facet_id)
        if facet is None or facet.project_id != project_id:
            return None, []
        calls = db.scalars(select(CallLog).where(CallLog.id.in_(call_ids), _eligible(project_id))).all()
        failed: dict[int, list[str]] = {}
        if calls:
            rows = [(cid, name, why) for cid, found in score_store.failures(db, [c.id for c in calls]).items() for name, why in found]
            for call_id, metric, why in rows:
                if len(failed.setdefault(call_id, [])) < 5:
                    failed[call_id].append(f"{metric}: {' '.join((why or '').split())[:240]}".rstrip(": "))
        order = {cid: n for n, cid in enumerate(call_ids)}
        out = []
        for call in sorted(calls, key=lambda c: order.get(c.id, 0)):
            excerpt = _excerpt(conversation_store.mirrored(call))
            out.append((call.id, excerpt, failed.get(call.id, []), _hash(excerpt)))
        return {"id": facet.id, "name": facet.name, "instruction": facet.instruction}, out


def _save_answers(facet_id: int, values: list[tuple[int, str, str]]) -> None:
    with session_scope() as db:
        facet = db.get(InsightFacet, facet_id)
        if facet is not None:
            _store(db, facet, values)


async def _read_custom(project_id: int, facet_id: int, call_ids: list[int], llm: LLMConfig, job: Optional["Job"] = None) -> int:
    """Ask the judge model the facet's question about each conversation, a few at a time, then embed the answers."""
    facet, rows = await asyncio.to_thread(_load_for_llm, project_id, facet_id, call_ids)
    if facet is None:
        return 0
    gate = asyncio.Semaphore(LLM_PARALLEL)
    values: list[tuple[int, str, str]] = []
    failures: list[str] = []

    async def one(call_id: int, excerpt: str, failed: list[str], source: str) -> None:
        async with gate:
            try:
                answer = await _answer(facet, excerpt, failed, llm) if excerpt else ""
                values.append((call_id, answer, source))
            except Exception as exc:  # noqa: BLE001 - one bad reply must not lose the rest; the conversation stays unread
                failures.append(str(exc))
            if job is not None:
                job.done += 1
                job.requests += 1 if excerpt and llm.provider != "mock" else 0

    for start in range(0, len(rows), 40):   # save as we go, so a stopped run keeps what it paid for
        chunk = rows[start : start + 40]
        before = len(values)
        await asyncio.gather(*(one(*row) for row in chunk))
        await _in_worker(_save_answers, facet_id, values[before:])
    if failures and not values:
        raise RuntimeError(f"The judge model answered none of the conversations: {failures[0]}")
    if failures and job is not None:
        job.note = f"{len(failures)} conversation{'s' if len(failures) != 1 else ''} could not be read and stay unread: {failures[0]}"[:400]
    return len(values)

NAME_SYSTEM = (
    "You name groups on a map of conversations between callers and an AI agent. Each group lists its most typical "
    "texts; all of them answer the question given at the top.\n"
    "For every group give:\n"
    '- "name": 2 to 5 words in plain English, sentence case, specific enough to tell it from the other groups. '
    "Name what the texts have in common, not one example.\n"
    '- "description": one sentence of at most 25 words saying what these texts have in common.\n'
    'For every sub-group give a "name" of 2 to 5 words that tells it from the other sub-groups of the same group.\n'
    "Never put a person's name, a number, a date, an amount or any other personal detail in a name or description.\n"
    'Reply with JSON: {"groups": [{"id": 1, "name": "...", "description": "...", "subs": [{"id": 1, "name": "..."}]}]}'
)


def _samples(texts: list[str], sims: list[float], count: int) -> list[str]:
    """The most typical distinct texts of a group: closest to its centre first."""
    seen, out = set(), []
    for _, text in sorted(zip(sims, texts), key=lambda pair: -pair[0]):
        key = text.lower()
        if key not in seen:
            seen.add(key)
            out.append(text[:220])
            if len(out) >= count:
                break
    return out


class RebuildSub(TypedDict):
    no: int
    keywords: list[str]
    name: str
    samples: list[str]


class RebuildGroup(TypedDict):
    no: int
    keywords: list[str]
    name: str
    description: str
    colour: int
    samples: list[str]
    subs: list[RebuildSub]


class RebuildPayload(TypedDict):
    """What naming needs from `_rebuild`."""

    map_id: int
    question: str
    groups: list[RebuildGroup]
    sizes: dict[int, int]


class GroupName(TypedDict):
    name: str
    description: str
    subs: dict[int, str]


def _rebuild(project_id: int, facet_id: int) -> RebuildPayload:
    """Re-cluster a facet's items and store the new map. Blocking; runs in the worker.

    Returns what naming needs: the question and each group's keywords and typical texts.
    """
    model = get_embedder().name
    with session_scope() as db:
        facet = db.get(InsightFacet, facet_id)
        if facet is None or facet.project_id != project_id:
            raise LookupError("This question no longer exists.")
        items = db.scalars(
            select(InsightItem).join(CallLog, CallLog.id == InsightItem.call_log_id)
            .where(InsightItem.facet_id == facet.id, InsightItem.text != "", _eligible(project_id)).order_by(InsightItem.call_log_id)
        ).all()
        if not items:
            raise ValueError("There is nothing to map yet.")
        stale = [i for i in items if i.model != model or not i.vector]   # the embedding model was changed
        for start in range(0, len(stale), EMBED_BATCH):
            chunk = stale[start : start + EMBED_BATCH]
            for item, vector in zip(chunk, embed([i.text for i in chunk])):
                item.vector, item.model = _pack(vector), model
        built = cluster.build(np.stack([_unpack(i.vector) for i in items]), [i.call_log_id for i in items])

        db.execute(delete(InsightMap).where(InsightMap.facet_id == facet.id))
        db.execute(update(InsightItem).where(InsightItem.facet_id == facet.id).values(map_id=None, group_no=None, sub_no=None, x=None, y=None, sim=None, fit=None, live=None))
        db.flush()
        row = InsightMap(project_id=project_id, facet_id=facet.id, model=model, item_count=len(items), loose_below=built.loose_below, none_below=built.none_below,
                         arrays=_leaves_to_blob(built.leaves), groups=[], named_by="")
        db.add(row)
        db.flush()
        for n, item in enumerate(items):
            leaf = built.leaves[int(built.leaf_of[n])]
            item.map_id, item.group_no, item.sub_no, item.live = row.id, leaf.group, leaf.sub, False
            item.x, item.y, item.sim, item.fit = float(built.xy[n, 0]), float(built.xy[n, 1]), float(built.sim[n]), built.fit[n]

        # keyword labels: groups against each other, sub-groups against their siblings
        numbers = sorted({leaf.group for leaf in built.leaves})
        members: dict[int, list[int]] = {g: [] for g in numbers}
        for n in range(len(items)):
            members[built.leaves[int(built.leaf_of[n])].group].append(n)
        group_words = cluster.keywords([[items[n].text for n in members[g]] for g in numbers])
        groups = []
        slots = cluster.colour_slots(built)
        for g, words in zip(numbers, group_words):
            leaf_ids = [i for i, leaf in enumerate(built.leaves) if leaf.group == g and leaf.sub]
            inside = {i: [n for n in members[g] if int(built.leaf_of[n]) == i] for i in leaf_ids}
            sub_words = cluster.keywords([[items[n].text for n in inside[i]] for i in leaf_ids]) if leaf_ids else []
            groups.append({
                "no": g, "keywords": words, "name": "", "description": "", "colour": slots[g],
                "samples": _samples([items[n].text for n in members[g]], [float(built.sim[n]) for n in members[g]], 6),
                "subs": [
                    {"no": built.leaves[i].sub, "keywords": kw, "name": "",
                     "samples": _samples([items[n].text for n in inside[i]], [float(built.sim[n]) for n in inside[i]], 3)}
                    for i, kw in zip(leaf_ids, sub_words)
                ],
            })
        row.groups = [{**g, "samples": g["samples"][:3], "subs": [{k: v for k, v in s.items() if k != "samples"} for s in g["subs"]]} for g in groups]
        return {"map_id": row.id, "question": f"{facet.name}: {facet.instruction}" if facet.kind == FacetKind.CUSTOM else "What did the caller ask for?",
                "groups": groups, "sizes": {g: len(members[g]) for g in numbers}}


async def _name_groups(payload: RebuildPayload, llm: LLMConfig) -> dict[int, GroupName]:
    """A short name and one sentence per group, and a name per sub-group, from the judge model. One request."""
    blocks = [f"The texts answer this question: {payload['question']}"]
    for g in payload["groups"]:
        lines = [f"Group {g['no']} ({payload['sizes'][g['no']]} texts; keywords: {', '.join(g['keywords']) or 'none'})"]
        lines += [f"- {t}" for t in g["samples"]]
        for s in g["subs"]:
            lines.append(f"  Sub-group {s['no']} (keywords: {', '.join(s['keywords']) or 'none'})")
            lines += [f"  - {t}" for t in s["samples"]]
        blocks.append("\n".join(lines))
    out = await chat_json(llm, [{"role": "system", "content": NAME_SYSTEM}, {"role": "user", "content": "\n\n".join(blocks)}], max_tokens=4000, name="insights: name groups", data_class="masked")
    names: dict[int, GroupName] = {}
    for g in out.get("groups") or []:
        if not isinstance(g, dict):
            continue
        try:
            number = int(g.get("id"))
        except (TypeError, ValueError):
            continue
        subs = {}
        for s in g.get("subs") or []:
            try:
                subs[int(s.get("id"))] = " ".join(str(s.get("name") or "").split())[:60]
            except (TypeError, ValueError, AttributeError):
                continue
        names[number] = {"name": " ".join(str(g.get("name") or "").split())[:60], "description": " ".join(str(g.get("description") or "").split())[:240], "subs": subs}
    return names


def _save_names(map_id: int, names: dict[int, GroupName], named_by: str) -> None:
    with session_scope() as db:
        row = db.get(InsightMap, map_id)
        if row is None:
            return
        groups = []
        for g in row.groups or []:
            given = names.get(g["no"]) or {}
            groups.append({**g, "name": given.get("name") or g.get("name", ""), "description": given.get("description") or g.get("description", ""),
                           "subs": [{**s, "name": (given.get("subs") or {}).get(s["no"]) or s.get("name", "")} for s in g.get("subs") or []]})
        row.groups = groups
        row.named_by = named_by if any(g["name"] for g in groups) else ""


def judge(db: Session, project_id: int) -> Optional[LLMConfig]:
    """The project's judge model, or None when no key is set up."""
    try:
        return stack.judge_llm(db, db.get(Project, project_id))
    except Exception:  # noqa: BLE001 - MissingCredential or a vault error: the page works without names
        return None


# jobs: read, build


class InsightJob(TypedDict):
    kind: Literal["read", "build"]
    stage: str
    total: int
    done: int
    requests: int   # judge-model requests made so far
    status: Literal["running", "done", "failed"]
    error: str
    note: str
    started_at: str
    finished_at: str


@dataclass
class Job:
    kind: Literal["read", "build"]
    stage: str = ""
    total: int = 0
    done: int = 0
    requests: int = 0         # judge-model requests made so far
    status: Literal["running", "done", "failed"] = "running"
    error: str = ""
    note: str = ""
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: str = ""

    def as_dict(self) -> InsightJob:
        return {"kind": self.kind, "stage": self.stage, "total": self.total, "done": self.done, "requests": self.requests,
                "status": self.status, "error": self.error, "note": self.note, "started_at": self.started_at, "finished_at": self.finished_at}


_jobs: dict[int, Job] = {}            # facet id -> its latest job; lost on restart, the stored items are not
_tasks: set[asyncio.Task] = set()


class Busy(RuntimeError):
    pass


def job_for(facet_id: int) -> Optional[Job]:
    return _jobs.get(facet_id)


def _spawn(coro: CoroutineType[Any, Any, None]) -> asyncio.Task[None]:
    task = asyncio.get_running_loop().create_task(telemetry.traced("insights", coro))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return task


async def _build(project_id: int, facet_id: int, job: Job, llm: Optional[LLMConfig]) -> None:
    job.stage = "Grouping by meaning"
    payload = await _in_worker(_rebuild, project_id, facet_id)
    if llm is not None and llm.provider != "mock":
        job.stage = "Naming the groups"
        try:
            names = await _name_groups(payload, llm)
            job.requests += 1
            await asyncio.to_thread(_save_names, payload["map_id"], names, llm.describe())
        except Exception as exc:  # noqa: BLE001 - the map stands with keyword labels
            job.note = f"The judge model could not name the groups, so they keep their keywords: {exc}"[:400]


async def _run(project_id: int, facet_id: int, job: Job, *, call_ids: list[int], custom: bool, build: bool, llm: Optional[LLMConfig], name: bool) -> None:
    try:
        if call_ids:
            job.stage = "Reading conversations"
            if custom:
                assert llm is not None
                await _read_custom(project_id, facet_id, call_ids, llm, job)
            else:
                for start in range(0, len(call_ids), 200):
                    job.done += await _in_worker(_read_builtin, project_id, call_ids[start : start + 200])
        if build:
            await _build(project_id, facet_id, job, llm if name else None)
        job.status = "done"
    except Exception as exc:  # noqa: BLE001 - shown on the page
        log.warning("insights job failed for facet %s: %s", facet_id, exc)
        job.status, job.error = "failed", str(exc)[:500]
    finally:
        job.stage = ""
        job.finished_at = datetime.now(timezone.utc).isoformat()


def start_read(db: Session, facet: InsightFacet, *, limit: Optional[int], agent_id: Optional[int] = None, rebuild: Optional[bool] = None, name: bool = True) -> Job:
    """Read conversations this facet has not seen (newest first), then build the map when there is none.

    The built-in facet reads without a model, so `limit` may be None for "all". A custom facet sends one request
    per conversation to the judge model: `limit` is required and capped.
    """
    running = _jobs.get(facet.id)
    if running is not None and running.status == "running":
        raise Busy("This question is already being worked on.")
    custom = facet.kind == FacetKind.CUSTOM
    llm = judge(db, facet.project_id)
    if custom:
        if llm is None:
            raise stack.MissingCredential("A custom question is read by the judge model. Add an LLM key under Settings → Credentials.")
        if not limit or limit < 1:
            raise ValueError("Say how many conversations to read.")
        limit = min(limit, MAX_READ)
    call_ids = _pending_ids(db, facet, limit, agent_id)
    has_map = _current_map(db, facet.id) is not None
    build = (not has_map) if rebuild is None else rebuild
    if not call_ids and not build:
        raise ValueError("Every conversation has been read already.")
    job = Job(kind="read", total=len(call_ids))
    _jobs[facet.id] = job
    _spawn(_run(facet.project_id, facet.id, job, call_ids=call_ids, custom=custom, build=build, llm=llm, name=name))
    return job


def start_rebuild(db: Session, facet: InsightFacet, *, name: bool = True) -> Job:
    running = _jobs.get(facet.id)
    if running is not None and running.status == "running":
        raise Busy("This question is already being worked on.")
    job = Job(kind="build")
    _jobs[facet.id] = job
    _spawn(_run(facet.project_id, facet.id, job, call_ids=[], custom=facet.kind == FacetKind.CUSTOM, build=True, llm=judge(db, facet.project_id), name=name))
    return job


def _ingest(call_id: int) -> tuple[Optional[int], list[int]]:
    """Embed one conversation's request and place it on the map. Returns (project id, custom facets set to auto)."""
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None or call.environment in NOT_PRODUCTION:
            return None, []
        project_id = call.project_id
        facet = ensure_builtin(db, project_id)
        text = caller_request(conversation_store.mirrored(call))
        _store(db, facet, [(call.id, text, _hash(text))])
        missed = _pending_ids(db, facet, CATCH_UP) if _current_map(db, facet.id) is not None else []
        auto = list(db.scalars(select(InsightFacet.id).where(InsightFacet.project_id == project_id, InsightFacet.kind == FacetKind.CUSTOM, InsightFacet.auto.is_(True))))
    if missed:   # conversations that came in while scoring was failing or the server was down
        _read_builtin(project_id, missed)
    return project_id, auto


async def _on_conversation(call_id: int) -> None:
    try:
        project_id, auto = await _in_worker(_ingest, call_id)
        if project_id is None or not auto:
            return
        with session_scope() as db:
            llm = judge(db, project_id)
        if llm is None:
            return
        for facet_id in auto:
            await _read_custom(project_id, facet_id, [call_id], llm)
    except Exception as exc:  # noqa: BLE001 - Insights must never get in the way of taking conversations in
        log.warning("insights: conversation %s was not placed on the map: %s", call_id, exc)


def on_conversation(call_id: int) -> None:
    """Called when a conversation has been stored and scored. Returns at once; the work runs in the background."""
    try:
        if cfg.live and features.enabled("insights"):  # off in FEATURES: no page to show it on, so no work either
            _spawn(_on_conversation(call_id))
    except Exception as exc:  # noqa: BLE001 - e.g. no running event loop
        log.warning("insights: could not schedule conversation %s: %s", call_id, exc)


async def drain() -> None:
    """Wait for background work to finish (tests and scripts)."""
    while _tasks:
        await asyncio.gather(*list(_tasks), return_exceptions=True)


# reading it back


class MapInfo(TypedDict):
    built_at: str
    model: str
    named_by: str  # "" when the groups carry keyword labels only, else the judge model that named them
    items: int
    groups: int


class FacetSummary(InsightFacetRow):
    read: int  # conversations this facet has read, and how many of those gave an answer
    answered: int
    pending: int
    map: Optional[MapInfo]
    job: Optional[InsightJob]


class JudgeStatus(TypedDict):
    ok: bool
    using: str


class InsightsOverview(TypedDict):
    facets: list[FacetSummary]
    conversations: int
    embedder: EmbedderStatus
    max_read: int
    judge: JudgeStatus


def summary(db: Session, project_id: int) -> InsightsOverview:
    """Every facet of the project with how much of it is read and mapped."""
    ensure_builtin(db, project_id)
    db.commit()
    # Take each job's state before counting: a job is marked done only after its items are committed, so counts
    # read after this cannot be older than the status shown. Read the other way round, a job finishing between the
    # two could show "done" next to counts from before it.
    jobs = {fid: job.as_dict() for fid, job in list(_jobs.items())}
    facets = db.scalars(select(InsightFacet).where(InsightFacet.project_id == project_id).order_by(InsightFacet.kind, InsightFacet.id)).all()
    conversations = db.scalar(select(func.count()).select_from(CallLog).where(_eligible(project_id))) or 0
    counts = {
        fid: (read, answered or 0)
        for fid, read, answered in db.execute(
            select(InsightItem.facet_id, func.count(), func.sum(case((InsightItem.text != "", 1), else_=0)))
            .join(CallLog, CallLog.id == InsightItem.call_log_id).where(InsightItem.project_id == project_id, _eligible(project_id)).group_by(InsightItem.facet_id)
        )
    }
    maps = {m.facet_id: m for m in db.scalars(select(InsightMap).where(InsightMap.project_id == project_id))}
    llm = judge(db, project_id)
    out: list[FacetSummary] = []
    for f in facets:
        read, answered = counts.get(f.id, (0, 0))
        m = maps.get(f.id)
        job = jobs.get(f.id)
        out.append({
            **f.as_dict(), "read": read, "answered": answered, "pending": max(conversations - read, 0),
            "map": {"built_at": m.as_dict()["built_at"], "model": m.model, "named_by": m.named_by, "items": m.item_count, "groups": len(m.groups or [])} if m else None,
            "job": job,
        })
    return {
        "facets": out, "conversations": conversations, "embedder": embedder_status(), "max_read": MAX_READ,
        "judge": {"ok": llm is not None, "using": llm.describe() if llm is not None else ""},
    }


def _label(entry: dict[str, Any]) -> str:
    return entry.get("name") or " / ".join(entry.get("keywords") or []) or "Unnamed"


class GroupCounts(TypedDict):
    count: int
    loose: int
    failed: int
    scored: int
    new: int  # placed since the map was built


class MapSub(GroupCounts):
    no: int
    label: str
    name: str
    keywords: list[str]


class MapGroup(GroupCounts):
    no: int
    label: str
    name: str
    description: str
    keywords: list[str]
    colour: int  # index into the page's eight group colours
    samples: list[str]
    subs: list[MapSub]


class MapPoint(TypedDict):
    id: int  # the conversation
    x: float
    y: float
    g: int
    s: int  # sub-group number, 0 when the group has none
    fit: Fit
    text: str
    agent_id: Optional[int]
    ok: Optional[bool]
    new: bool
    ext: str
    at: Optional[str]


class MapBuilt(TypedDict):
    built_at: str
    model: str
    named_by: str
    items_at_build: int
    stale_model: bool


class MapTotals(TypedDict):
    items: int
    groups: int
    subs: int
    loose: int
    none: int
    new: int
    unplaced: int
    shown: int
    unanswered: int  # read for this question in the same agent and period, but gave no answer
    unclear_judged: int  # passed plus failed, over every conversation of the "Not clear" row: placed ones that fit no group, and the ones that gave no answer
    unclear_failed: int  # failed, over the same conversations


class MapAgent(TypedDict):
    id: int
    name: str


class FacetMap(TypedDict):
    facet: InsightFacetRow
    map: Optional[MapBuilt]
    groups: list[MapGroup]
    points: list[MapPoint]
    totals: MapTotals
    agents: list[MapAgent]
    deciding_metrics: int  # 0: no group counts a conversation as scored, so the page gives no share of failures


def map_payload(db: Session, facet: InsightFacet, *, agent_id: Optional[int] = None, start: Optional[datetime] = None, end: Optional[datetime] = None) -> FacetMap:
    """The facet's map as the page draws it: groups with live counts, and one point per conversation."""
    current = _current_map(db, facet.id)
    stamp = _stamp()
    q = (
        select(InsightItem.call_log_id, InsightItem.text, InsightItem.x, InsightItem.y, InsightItem.group_no, InsightItem.sub_no, InsightItem.fit, InsightItem.live,
               InsightItem.map_id, CallLog.agent_id, CallLog.success, CallLog.external_id, stamp.label("at"))
        .join(CallLog, CallLog.id == InsightItem.call_log_id)
        .where(InsightItem.facet_id == facet.id, InsightItem.text != "", _eligible(facet.project_id))
    )
    silent = (
        select(func.count(), func.count(CallLog.success), func.count().filter(CallLog.success.is_(False))).select_from(InsightItem).join(CallLog, CallLog.id == InsightItem.call_log_id)
        .where(InsightItem.facet_id == facet.id, InsightItem.text == "", _eligible(facet.project_id))
    )
    if agent_id:
        q, silent = q.where(CallLog.agent_id == agent_id), silent.where(CallLog.agent_id == agent_id)
    if start:
        q, silent = q.where(stamp >= start), silent.where(stamp >= start)
    if end:
        q, silent = q.where(stamp <= end), silent.where(stamp <= end)
    rows = db.execute(q.order_by(stamp.desc(), CallLog.id.desc())).all()
    deciding = score_store.deciding_count(db, facet.project_id, agent_id or None)  # 0: the only verdicts are experts' fails, as on /monitor

    tally: dict[tuple[int, int], GroupCounts] = {}
    points: list[MapPoint] = []
    unplaced, new, loose, none, none_judged, none_failed = 0, 0, 0, 0, 0, 0
    for r in rows:
        if current is None or r.map_id != current.id or r.x is None:
            unplaced += 1
            continue
        new += 1 if r.live else 0
        loose += 1 if r.fit == Fit.LOOSE else 0
        none += 1 if r.fit == Fit.NONE else 0
        if r.fit == Fit.NONE:
            none_judged += 1 if r.success is not None else 0
            none_failed += 1 if r.success is False else 0
        else:
            for key in ((r.group_no, -1), (r.group_no, r.sub_no or 0)):
                t = tally.setdefault(key, {"count": 0, "loose": 0, "failed": 0, "scored": 0, "new": 0})
                t["count"] += 1
                t["loose"] += 1 if r.fit == Fit.LOOSE else 0
                t["new"] += 1 if r.live else 0
                t["scored"] += 1 if deciding and r.success is not None else 0
                t["failed"] += 1 if r.success is False else 0
        if len(points) < MAX_POINTS:
            at = r.at
            points.append({
                "id": r.call_log_id, "x": round(r.x, 4), "y": round(r.y, 4), "g": r.group_no, "s": r.sub_no or 0, "fit": r.fit, "text": r.text,
                "agent_id": r.agent_id, "ok": r.success, "new": bool(r.live), "ext": r.external_id, "at": at.isoformat() if isinstance(at, datetime) else None,
            })

    empty: GroupCounts = {"count": 0, "loose": 0, "failed": 0, "scored": 0, "new": 0}
    groups: list[MapGroup] = []
    for g in (current.groups if current else []) or []:
        subs: list[MapSub] = [{"no": s["no"], "label": _label(s), "name": s.get("name", ""), "keywords": s.get("keywords") or [], **tally.get((g["no"], s["no"]), empty)} for s in g.get("subs") or []]
        groups.append({"no": g["no"], "label": _label(g), "name": g.get("name", ""), "description": g.get("description", ""), "keywords": g.get("keywords") or [],
                       "colour": g.get("colour", (g["no"] - 1) % 8), "samples": g.get("samples") or [],
                       **tally.get((g["no"], -1), empty), "subs": subs})
    placed = len(rows) - unplaced
    unanswered, silent_judged, silent_failed = db.execute(silent).one()
    return {
        "facet": facet.as_dict(),
        "map": {"built_at": current.as_dict()["built_at"], "model": current.model, "named_by": current.named_by, "items_at_build": current.item_count,
                "stale_model": current.model != get_embedder().name} if current else None,
        "groups": groups,
        "points": points,
        "totals": {"items": placed, "groups": len(groups), "subs": sum(len(g["subs"]) for g in groups), "loose": loose, "none": none, "new": new,
                   "unplaced": unplaced, "shown": len(points), "unanswered": unanswered,
                   "unclear_judged": none_judged + silent_judged if deciding else 0, "unclear_failed": none_failed + silent_failed},
        "agents": [{"id": a.id, "name": a.name} for a in db.scalars(select(Agent).where(Agent.project_id == facet.project_id).order_by(Agent.name))],
        "deciding_metrics": deciding,
    }
