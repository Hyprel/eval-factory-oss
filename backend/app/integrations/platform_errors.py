# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Short, readable messages for errors from voice platforms' APIs.

The platform's raw answer (JSON with request ids and error codes) goes to the server log only; the user sees a
sentence that says what to do."""
from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger(__name__)


def message(platform: str, status: int, *, missing: Optional[str] = None, key_hint: str = "") -> str:
    """What to tell the user about an HTTP `status` from `platform`. `missing` is the sentence for a 404 (what has
    no such id and where to check it); `key_hint` follows the rejected-key sentence."""
    if status in (401, 403):
        return f"{platform} rejected the API key{key_hint or ', or the key may not have access to this'}. Check the {platform} key saved for this project."
    if status == 404:
        return missing or f"{platform} could not find what was asked for (HTTP 404)."
    if status == 429:
        return f"{platform} is rate limiting requests. Try again in a few minutes."
    if status >= 500:
        return f"{platform} could not complete the request (HTTP {status}). Try again later."
    return f"{platform} could not complete the request (HTTP {status})."


def logged(platform: str, method: str, path: str, status: int, body: str) -> None:
    log.warning("%s %s %s returned %s: %s", platform, method, path, status, (body or "")[:2000])
