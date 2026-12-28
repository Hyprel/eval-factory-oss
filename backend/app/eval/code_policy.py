# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Which metric code this server will run.

A server that holds keys (ENV=production or selfhost) runs metric code in the `sandbox` service or not at all: without
SANDBOX_URL it runs none, the metric library's included (`sandbox_missing`). The local subprocess (sandbox.py) is
for developer machines and tests; on Linux it could reach the app's environment, the network and the cloud metadata
server.

With the service, custom code is allowed unless ALLOW_CUSTOM_CODE=false; with it false, only code that ships with the
product runs: the metric library's `code` and `trigger_code` (and starter code earlier releases seeded,
eval/builtin.py RETIRED_STARTER_CODE), compared after trimming whitespace. Anything a user wrote is then refused
before it is stored and again before it runs. On a developer machine custom code is on by default.
"""
from __future__ import annotations

from ..config import settings

REFUSED = (
    "Custom code metrics are turned off on this server. Use a metric from the library, "
    "or an LLM judge metric instead."
)
NEEDS_SANDBOX = (
    "Code metrics need the metric sandbox service, and this server has none (SANDBOX_URL is not set): no metric code "
    "runs here. Use an LLM judge metric instead."
)


def sandbox_missing() -> bool:
    """A server with keys to lose and no sandbox service: it runs no metric code at all."""
    return settings.hardened and not settings.sandbox_url.strip()


def refused_message() -> str:
    """Why metric code is refused here, as the API and the metric result say it."""
    return NEEDS_SANDBOX if sandbox_missing() else REFUSED


def custom_code_allowed() -> bool:
    if sandbox_missing():  # ALLOW_CUSTOM_CODE=true cannot bring the subprocess back
        return False
    return settings.allow_custom_code is not False


def _trusted() -> set[str]:
    from . import (
        library,  # late: the library imports the starter metrics, which import this package
    )
    from .builtin import RETIRED_STARTER_CODE

    out: set[str] = {src.strip() for codes in RETIRED_STARTER_CODE.values() for src in codes}
    for spec in library.library():
        for field in ("code", "trigger_code"):
            src = (spec.get(field) or "").strip()
            if src:
                out.add(src)
    return out


def may_run(code: str) -> bool:
    """True if this server may execute `code`. Empty code never runs anything, so it is always fine."""
    src = (code or "").strip()
    if not src:
        return True
    if sandbox_missing():
        return False
    return custom_code_allowed() or src in _trusted()
