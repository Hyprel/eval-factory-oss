"""spaCy NER detector (baseline). Optional dependency: ``pip install spacy`` plus a model."""
from __future__ import annotations

from ..types import PRIORITY_NER, Span

DEFAULT_MAP = {"PERSON": "PERSON", "GPE": "LOCATION", "LOC": "LOCATION"}


class SpacyDetector:
    name = "spacy"

    def __init__(self, model: str = "en_core_web_sm", label_map: dict | None = None, score: float = 0.6):
        try:
            import spacy
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("spaCy detector needs `pip install spacy` and a model, e.g. `python -m spacy download en_core_web_sm`") from e
        self.nlp = spacy.load(model, disable=["lemmatizer"])
        self.label_map = label_map or DEFAULT_MAP
        self.score = score
        self.model = model

    def detect(self, text: str) -> list[Span]:
        out = []
        doc = self.nlp(text)
        for ent in doc.ents:
            t = self.label_map.get(ent.label_)
            if t:
                out.append(Span(ent.start_char, ent.end_char, t, self.score, f"{self.name}:{self.model}", PRIORITY_NER))
        return out
