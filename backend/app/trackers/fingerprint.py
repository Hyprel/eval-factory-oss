# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Recognises the same problem twice: one agent, metric and cause always give the same fingerprint."""
from __future__ import annotations

import hashlib
import re

from ..enums import Cause

_VERSION = 1  # another version, or another text below, makes every ticket already filed look new


def fingerprint(agent_id: int, metric_id: int, cause: Cause) -> str:
    """64 lowercase hex characters, the same in every process and release."""
    for name, value in (("agent_id", agent_id), ("metric_id", metric_id)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(cause, Cause):
        raise ValueError("cause must be a Cause")
    return hashlib.sha256(f"{_VERSION}:{agent_id}:{metric_id}:{cause.value}".encode()).hexdigest()


def marker(fingerprint: str) -> str:
    """The one word written into every ticket, by which a text search finds it again."""
    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("a marker is made from a fingerprint: 64 lowercase hex characters")
    return f"vb{fingerprint[:24]}"
