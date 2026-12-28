# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Extra names a server may accept for an API key header or the imported-metrics folder, besides the neutral ones.

A deployment can ship backend/app/compat_legacy.py (KEY_HEADERS, LIBRARY_DIRS) with older names its clients still
send; without that file (the open-source build) only X-API-Key and data/imported/ are used.
"""
from __future__ import annotations

from collections.abc import Mapping

try:
    from . import compat_legacy as _extra
except ImportError:
    _extra = None

KEY_HEADERS: tuple[str, ...] = tuple(getattr(_extra, "KEY_HEADERS", ()))
LIBRARY_DIRS: tuple[str, ...] = tuple(getattr(_extra, "LIBRARY_DIRS", ()))


def api_key_from(headers: Mapping[str, str]) -> str | None:
    """The API key sent under one of KEY_HEADERS, if any (X-API-Key itself is read by the caller)."""
    for name in KEY_HEADERS:
        if value := headers.get(name):
            return value
    return None
