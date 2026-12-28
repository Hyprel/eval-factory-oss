"""GLiNER zero-shot detector (optional). ``pip install gliner``."""
from __future__ import annotations

import os

from ..types import PRIORITY_MODEL, Span

DEFAULT_LABELS = {
    "person": "PERSON", "date of birth": "DOB", "phone number": "PHONE", "email address": "EMAIL",
    "street address": "ADDRESS", "postal code": "PINCODE", "city": "LOCATION", "bank account number": "BANK_ACCOUNT",
    "credit card number": "CARD", "aadhaar number": "AADHAAR", "pan number": "PAN", "passport number": "PASSPORT",
    "policy number": "POLICY_NO", "claim number": "CLAIM_NO", "vehicle registration number": "VEHICLE_REG",
    "medical condition": "HEALTH", "hospital name": "PROVIDER", "upi id": "UPI", "one time password": "SECRET",
}


class GlinerDetector:
    name = "gliner"

    def __init__(self, model: str, labels: dict[str, str] | None = None, threshold: float = 0.5, model_factory=None):
        self.labels = labels or DEFAULT_LABELS
        self.threshold = threshold
        self.name = f"gliner:{os.path.basename(model.rstrip('/'))}"
        if model_factory is None:
            try:
                from gliner import GLiNER
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("GLiNER detector needs `pip install gliner`") from e
            model_factory = lambda m: GLiNER.from_pretrained(m, local_files_only=os.path.isdir(m))
        self.model = model_factory(model)

    def detect(self, text: str) -> list[Span]:
        out = []
        for e in self.model.predict_entities(text, list(self.labels), threshold=self.threshold):
            t = self.labels.get(e["label"])
            if t:
                out.append(Span(e["start"], e["end"], t, float(e.get("score", 0.5)), self.name, PRIORITY_MODEL))
        return out
