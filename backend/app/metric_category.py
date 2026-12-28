# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Which category a metric belongs to, worked out from its wording.

A metric saved without a category is sorted into one the project already has. The project's judge model picks
the category from the list (it is right far more often); when no model key is set or the call fails, the metric
is compared with the existing ones on this machine using the Insights embedding model, and joins the category
whose description and nearest metrics read most like it.
"""
from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import insights
from .models import Metric
from .providers.llm import LLMConfig, chat_json

# The library's categories and what belongs in each. They let a project with few metrics still sort a new one,
# and give every category one sentence that does not depend on which metrics happen to be installed.
PILLARS: dict[str, str] = {
    "Outcome": "Whether the conversation achieved what the caller came for: the request was resolved, completed or handed off, the intent was understood, the call reached a natural end.",
    "Customer experience": "How the caller felt during the conversation: sentiment, frustration, effort, empathy, having to repeat themselves, satisfaction.",
    "Conversation quality": "How the agent talks: response latency, answer length, repetition, interruptions, share of talking, clean ending, staying on topic.",
    "Accuracy": "Whether what the agent said and did was correct: facts, amounts, dates, tool calls that succeeded, no made-up information.",
    "Compliance & safety": "Rules the agent must never break: verifying identity first, required disclosures, limits, not reading out card or account numbers, advice it must not give, profanity.",
    "Contact-centre QA": "The scorecard a contact-centre quality team uses: greeting, announcing waits and holds, listening cues, closing, following the script.",
    "Indian languages": "Hindi, Hinglish and other Indian languages: replying in the caller's language and script, code-switching, Aadhaar and PAN wording.",
    "Speech": "How the call sounded: speech recognition errors, pronunciation, speaking rate, silences, talking over the caller, audio quality.",
}

TOP = 2                              # a category is judged by its closest metrics, not by all of them
EXPERT_PREFIX = "expert_check_"      # evals written from an expert's note are not a place to sort new metrics into

_vectors: dict[str, np.ndarray] = {}


def metric_text(name: str, description: str = "", prompt: str = "") -> str:
    return " ".join(part.strip() for part in (name or "", description or "", (prompt or "")[:400]) if part and part.strip())


def _embed(texts: list[str]) -> np.ndarray:
    """Unit vectors for `texts`, remembered between calls so a category's metrics are embedded once."""
    try:
        name, run = insights.get_embedder().name, insights.embed
        keys = [f"{name}:{hashlib.sha1(t.encode()).hexdigest()}" for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in _vectors]
        if missing:
            for i, vector in zip(missing, run([texts[i] for i in missing])):
                _vectors[keys[i]] = vector
        if len(_vectors) > 4000:
            for k in list(_vectors)[:1000]:
                _vectors.pop(k, None)
        return np.stack([_vectors[k] for k in keys])
    except Exception:   # noqa: BLE001 - the model is missing or could not start: rough word matching still sorts
        return insights.HashEmbedder().embed(texts)


def categories(db: Session, project_id: int) -> list[str]:
    """The categories this project's metrics use, most used first."""
    rows = db.execute(select(Metric.category, Metric.slug).where(Metric.project_id == project_id)).all()
    counts: dict[str, int] = {}
    for category, slug in rows:
        name = (category or "").strip()
        if name and not (slug or "").startswith(EXPERT_PREFIX):
            counts[name] = counts.get(name, 0) + 1
    return sorted(counts, key=lambda c: (-counts[c], c))


def _members(db: Session, project_id: int, exclude_id: Optional[int] = None) -> dict[str, list[tuple[str, str]]]:
    """{category: [(metric name, description)]} for the project; the library's categories when it has none yet."""
    members: dict[str, list[tuple[str, str]]] = {}
    rows = db.execute(select(Metric.id, Metric.category, Metric.slug, Metric.name, Metric.description).where(Metric.project_id == project_id)).all()
    for mid, category, slug, m_name, m_description in rows:
        label = (category or "").strip()
        if not label or mid == exclude_id or (slug or "").startswith(EXPERT_PREFIX):
            continue
        members.setdefault(label, []).append((m_name, m_description or ""))
    return members or {label: [] for label in PILLARS}


def suggest(db: Session, project_id: int, name: str, description: str = "", prompt: str = "", exclude_id: Optional[int] = None) -> Optional[str]:
    """The existing category that reads most like this metric, compared on this machine. None with nothing to go on."""
    text = metric_text(name, description, prompt)
    if not text:
        return None
    members = {label: [metric_text(n, d) for n, d in group] for label, group in _members(db, project_id, exclude_id).items()}
    labels = list(members)
    about = [f"{label}. {PILLARS[label]}" if label in PILLARS else label for label in labels]
    flat = [t for label in labels for t in members[label]]
    vectors = _embed([text] + about + flat)
    query, about_v, flat_v = vectors[0], vectors[1 : 1 + len(labels)], vectors[1 + len(labels) :]
    best, best_score, start = None, -2.0, 0
    for i, label in enumerate(labels):
        count = len(members[label])
        nearest = np.sort(flat_v[start : start + count] @ query)[::-1][:TOP]
        start += count
        described = float(about_v[i] @ query)
        # half what the category is about, half how close its nearest metrics are
        score = (described + float(nearest.mean())) / 2 if count else described
        if score > best_score:
            best, best_score = label, score
    return best


async def sort(llm: Optional[LLMConfig], db: Session, project_id: int, name: str, description: str = "", prompt: str = "", exclude_id: Optional[int] = None) -> Optional[str]:
    """The category for a metric: the judge model's pick from the project's categories, else the local comparison."""
    if not metric_text(name, description, prompt):
        return None
    members = _members(db, project_id, exclude_id)
    if llm is not None and llm.provider != "mock":
        lines = []
        for label, group in members.items():
            about = PILLARS.get(label, "")
            examples = "; ".join(n for n, _ in group[:6])
            lines.append(f"- {label}" + (f": {about}" if about else "") + (f" Metrics already in it: {examples}." if examples else ""))
        system = (
            "You file an evaluation metric for AI voice and chat agents under one of a project's existing categories. "
            "Pick the single category that fits best; never invent a new one. File it by what the metric measures, not by the "
            "language its name or description is written in: a check of rupee amounts written in Hindi belongs with accuracy, "
            "not with Indian languages, which is for checks of the language itself.\n\nCategories:\n" + "\n".join(lines) + '\n\nReply with JSON: {"category": "<one category name exactly as written>"}'
        )
        user = f"Metric name: {name}\nWhat it measures: {description or '(not given)'}" + (f"\nJudge instructions (start): {prompt[:600]}" if prompt else "")
        try:
            out = await chat_json(llm, [{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=60, name="metric: sort into category", data_class="masked")
            picked = str((out or {}).get("category") or "").strip()
            match = next((label for label in members if label.lower() == picked.lower()), None)
            if match:
                return match
        except Exception:   # noqa: BLE001 - no answer from the model: sort locally instead
            pass
    return suggest(db, project_id, name, description, prompt, exclude_id)
