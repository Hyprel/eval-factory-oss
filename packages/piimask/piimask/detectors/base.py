from __future__ import annotations

from typing import Protocol

from ..types import Span


class Detector(Protocol):
    name: str

    def detect(self, text: str) -> list[Span]:
        ...


def detect_many(detector, texts: list[str]) -> list[list[Span]]:
    """Batch hook. Model detectors override ``detect_batch`` for throughput."""
    fn = getattr(detector, "detect_batch", None)
    if fn is not None:
        return fn(texts)
    return [detector.detect(t) for t in texts]
