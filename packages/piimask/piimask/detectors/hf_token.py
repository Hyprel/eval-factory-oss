"""Hugging Face token-classification detector (the main learned detector).

Works with any ``transformers`` token-classification checkpoint. Label names are
mapped to our taxonomy through a registry (``models.py``) or the ``label_map``
in the client config. Heavy imports are lazy so the core engine stays light.

Offline use: point ``model`` at a local directory (see ``piimask fetch-models``)
and ``local_files_only`` is applied automatically.
"""
from __future__ import annotations

import os
import re

from ..types import PRIORITY_MODEL, Span


def _norm_label(lbl: str) -> str:
    return re.sub(r"^(?:[BIES]-)", "", lbl.strip()).upper().replace(" ", "_")


class HFTokenDetector:
    name = "hf"

    def __init__(self, model: str, label_map: dict[str, str], threshold: float = 0.5,
                 max_chars: int = 1200, overlap: int = 120, device: int = -1,
                 pipeline_factory=None, merge_types: tuple[str, ...] = ("PERSON", "ADDRESS"),
                 batch_size: int = 16, thresholds: dict[str, float] | None = None, drop_unmapped: bool = True):
        self.model_id = model
        self.label_map = {_norm_label(k): v for k, v in label_map.items()}
        self.threshold = threshold
        self.thresholds = {k.upper(): v for k, v in (thresholds or {}).items()}
        self.max_chars, self.overlap = max_chars, overlap
        self.merge_types = set(merge_types)
        self.batch_size = batch_size
        self.unmapped: set[str] = set()
        self.name = f"hf:{os.path.basename(model.rstrip('/'))}"
        factory = pipeline_factory or self._default_factory
        self.pipe = factory(model, device)

    @staticmethod
    def _default_factory(model: str, device: int):
        try:
            from transformers import pipeline
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("HF detector needs `pip install transformers torch` (or `piimask[hf]`)") from e
        # A local folder is read from disk without network access, and recent transformers versions
        # already set local_files_only themselves: passing it again raises "multiple values for keyword".
        if os.path.isdir(model):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        return pipeline("token-classification", model=model, aggregation_strategy="first", device=device)

    # -- chunking so long transcripts fit the model window ------------------
    def _chunks(self, text: str):
        if len(text) <= self.max_chars:
            yield 0, text
            return
        pos = 0
        while pos < len(text):
            end = min(len(text), pos + self.max_chars)
            if end < len(text):  # cut on a line or sentence boundary if possible
                cut = max(text.rfind("\n", pos, end), text.rfind(". ", pos, end))
                if cut > pos + self.max_chars // 2:
                    end = cut + 1
            yield pos, text[pos:end]
            if end >= len(text):
                break
            pos = max(end - self.overlap, pos + 1)

    def detect(self, text: str) -> list[Span]:
        spans: list[Span] = []
        for off, chunk in self._chunks(text):
            for ent in self.pipe(chunk):
                lab = _norm_label(ent.get("entity_group") or ent.get("entity", ""))
                t = self.label_map.get(lab)
                if t is None:
                    self.unmapped.add(lab)
                    continue
                score = float(ent.get("score", 0.0))
                if score < self.thresholds.get(t, self.threshold):
                    continue
                s, e = off + int(ent["start"]), off + int(ent["end"])
                while s < e and text[s].isspace():
                    s += 1
                spans.append(Span(s, e, t, score, self.name, PRIORITY_MODEL))
        return self._merge_adjacent(text, self._dedupe(spans))

    def _dedupe(self, spans):
        spans.sort(key=lambda s: (s.start, -s.end))
        out = []
        for s in spans:
            if out and out[-1].type == s.type and s.start < out[-1].end:
                out[-1].end = max(out[-1].end, s.end)
                out[-1].score = max(out[-1].score, s.score)
            else:
                out.append(s)
        return out

    def _merge_adjacent(self, text, spans):
        out = []
        for s in spans:
            if (out and s.type in self.merge_types and out[-1].type == s.type
                    and re.fullmatch(r"[ \t,.\-]{0,2}", text[out[-1].end:s.start] or "")):
                out[-1].end = s.end
                out[-1].score = min(out[-1].score, s.score)
            else:
                out.append(s)
        return out
