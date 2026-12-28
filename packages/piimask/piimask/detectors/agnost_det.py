"""Agnost PII detector (optional). ``pip install agnost-pii`` (https://huggingface.co/AgnostAI/agnost-pii)."""
from __future__ import annotations

import os

from .. import validators as v
from ..types import PRIORITY_MODEL, TYPES, Span

DEFAULT_MODEL = "AgnostAI/agnost-pii"
# the model's eight categories; ID_NUMBER and ONLINE_ID are broad and get narrowed by the value's format
LABEL_MAP = {"NAME": "PERSON", "EMAIL": "EMAIL", "PHONE": "PHONE", "ADDRESS": "ADDRESS", "SECRET": "SECRET", "DOB": "DOB",
             "ID_NUMBER": "CUSTOMER_ID", "ONLINE_ID": "CUSTOMER_ID"}


def _refine(label: str, value: str) -> str | None:
    label = label.upper()
    if label == "ID_NUMBER":
        compact = value.replace(" ", "").replace("-", "")
        if compact.isdigit() and len(compact) == 12 and v.verhoeff_valid(compact):
            return "AADHAAR"
        if compact.isdigit() and 13 <= len(compact) <= 19 and v.luhn_valid(compact):
            return "CARD"
        if v.PAN_RE.fullmatch(compact.upper()):
            return "PAN"
        if v.IBAN_RE.fullmatch(value) and v.iban_valid(value):
            return "BANK_ACCOUNT"
    if label == "ONLINE_ID" and (v.IPV4_RE.fullmatch(value) or v.ipv6_valid(value)):
        return "IP_ADDRESS"
    return LABEL_MAP.get(label) or (label if label in TYPES else None)


class AgnostPiiDetector:
    name = "agnost"

    def __init__(self, model: str = DEFAULT_MODEL, threshold: float = 0.5, model_factory=None):
        self.threshold = threshold
        if model_factory is None:
            try:
                from agnost_pii import Redactor
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("Agnost detector needs `pip install agnost-pii`") from e
            # the package downloads and pins its own weights; a local directory is used offline
            model_factory = lambda m: Redactor(model_dir=m) if os.path.isdir(m) else Redactor()
        self.model = model_factory(model)

    def detect(self, text: str) -> list[Span]:
        res = self.model.redact(text, return_scores=True)
        if isinstance(res, tuple):          # (masked text, spans)
            res = res[1]
        out = []
        for e in res:
            if isinstance(e, dict):
                start, end = e["start"], e["end"]
                label, score = e.get("label") or e.get("type") or e.get("category"), e.get("score", 1.0)
            else:
                start, end, label, score = (*e, 1.0)[:4]
            t = _refine(str(label), text[start:end])
            if t and score >= self.threshold:
                out.append(Span(start, end, t, float(score), self.name, PRIORITY_MODEL))
        return out
