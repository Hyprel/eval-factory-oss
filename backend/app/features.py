# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Feature flags: which pages and API routes this server offers, from one setting, ``FEATURES``.

``FEATURES`` is a comma-separated list of the keys below, or ``all``. Unset or blank means ``all``, so the hosted
product is unchanged. The self-host build turns one feature on each Friday by adding its key.

A feature that is off has no routes (its paths answer 404), no background jobs, no nav entry and no page; a direct
link to one of its pages shows the app's normal "not found" page. Sign-in, health, settings, credentials, API keys
and members are core plumbing and are never gated.

Keys, what each one owns (routers in ``backend/app/routers``, pages in ``frontend/src/App.tsx``) and [what it needs];
a key turned on without everything it needs stops the server at start-up:

- agents: catalog.py (/agents...); pages /agents, /agents/:id.
- conversations [agents]: calls.py, compat.py (/observability/v1/observe); pages /calls, /calls/:id.
- metrics [conversations]: metrics.py (also /feedback), demo.py (the demo project, offered only with ENV=selfhost); pages /metrics, /metrics/library, /metrics/new, /metrics/:id.
- online_evals [conversations, metrics]: monitor.py /monitor; page /monitor (Online evals).
- test_suites [agents, conversations, metrics]: test_suites.py (personas, profiles, suites, cases, runs, the chat
  target's test); page /test-suites.
- overview [conversations, metrics, online_evals]: overview.py; page / (Overview).
- alerts [conversations, metrics]: monitor.py /alerts...; page /alerts.
- sync [agents, conversations]: /calls/sync, /agents/{id}/sync, /agents/import, /integrations/{provider}/agents
  (the Sync and Import buttons).
- webhooks [agents, conversations]: el_webhook.py, sarvam_webhook.py, /hooks/bolna/{token}, /agents/{id}/webhook
  (the webhook panels on Conversations and an agent's Setup).
- sources [agents, conversations]: sources.py (pull connectors: /connectors, /sources...); Settings → Ingestion.
- traces [conversations]: otel.py (OTLP intake at /v1/traces, /api/v1/traces, /api/v1/calls/{id}/spans); page
  /traces, a conversation's Trace tab, an agent's Traces tab.
- logs: observability.py (the server's own logs); page /observability (Logs).
- review [conversations, metrics]: sme.py (SME notes, memories for the judge); page /sme, the SME panel on a
  conversation.
- insights [conversations]: insights.py; page /insights.
- simulations [agents]: simulate.py (simulated calls, voice UAT, confirm); an agent's Test calls tab.
- loop [agents, conversations, metrics, simulations]: loop.py, ledger.py, /agents/{id}/loop/recheck; page /loop, an
  agent's Issues & fixes tab and Versions, the Overview's loop band.

``harvester`` is retired: the page and its routes are gone, so ``RETIRED`` keys in FEATURES are ignored with one log line
(an existing server's setting must not stop it) and ``enabled`` answers False for them. Other unknown keys still stop the server.

Background work is done by the workers (``worker.py``). Their ``sweep`` (``tasks.py``) looks for lost work of a feature only when it
is on: ``conversations``, ``metrics`` (re-scores), ``simulations``, ``loop`` (and releases). The nightly clean-up is core.

Releases:

- First release: ``RELEASED`` below, the default of selfhost/compose.yaml: Overview, Agents, Metrics, Conversations,
  Online evals, Test suites and Data Sources (``sources``; Settings is core). The rest of v0.1 is in the code, off until it has been tested on a self-hosted server.
- v0.1, 29 Jan, the full bench: ``V0_1`` below, i.e.
  ``FEATURES=agents,conversations,metrics,overview,online_evals,alerts,sync,webhooks,traces,logs``
  (logs is the Logs page that ships with Traces; demo data is written to the database by a script, so it needs no key of its own).
- v0.2 adds ``review``; v0.3 ``insights``; v0.4 ``simulations``; then ``loop`` when decided.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable

from fastapi import APIRouter

log = logging.getLogger(__name__)

# Every key, in nav order, with the keys it needs.
FEATURES: dict[str, tuple[str, ...]] = {
    "overview": ("conversations", "metrics", "online_evals"),
    "agents": (),
    "metrics": ("conversations",),
    "conversations": ("agents",),
    "online_evals": ("conversations", "metrics"),
    "test_suites": ("agents", "conversations", "metrics"),
    "review": ("conversations", "metrics"),
    "loop": ("agents", "conversations", "metrics", "simulations"),
    "insights": ("conversations",),
    "alerts": ("conversations", "metrics"),
    "logs": (),
    "traces": ("conversations",),
    "sync": ("agents", "conversations"),
    "webhooks": ("agents", "conversations"),
    "sources": ("agents", "conversations"),
    "simulations": ("agents",),
}

# Keys that used to exist: a FEATURES value naming one still starts the server, and the key is ignored.
RETIRED = frozenset({"harvester"})

# What a self-hosted server offers when FEATURES is not set (selfhost/compose.yaml; tests/test_features.py compares them).
RELEASED = frozenset({"agents", "conversations", "metrics", "overview", "online_evals", "test_suites", "sources"})
V0_1 = frozenset({"agents", "conversations", "metrics", "overview", "online_evals", "alerts", "sync", "webhooks", "traces", "logs"})

# Routes that belong to another feature than the rest of their router, by path as written in the router.
ROUTE_FEATURES: dict[str, str] = {
    "/calls/sync": "sync",
    "/agents/{agent_id}/sync": "sync",
    "/agents/import": "sync",
    "/integrations/{provider}/agents": "sync",
    "/hooks/bolna/{token}": "webhooks",
    "/agents/{agent_id}/webhook": "webhooks",
    "/alerts": "alerts",
    "/alerts/{alert_id}": "alerts",
    "/alerts/preview": "alerts",
    "/alerts/{alert_id}/test": "alerts",
    "/alerts/{alert_id}/deliveries/{delivery_id}/retry": "alerts",
    "/agents/{agent_id}/loop/recheck": "loop",
}


class FeatureError(ValueError):
    """FEATURES names an unknown key, or turns a feature on without one it needs."""


def parse(raw: str | None) -> frozenset[str]:
    """The keys turned on by a FEATURES value. Unset, blank or ``all``: every key. A RETIRED key is ignored with one log
    line. Raises FeatureError, naming the fix, for an unknown key or a missing dependency."""
    words = [w.strip().lower() for w in (raw or "").split(",") if w.strip()]
    if not words or words == ["all"]:
        return frozenset(FEATURES)
    if retired := sorted(set(words) & RETIRED):
        log.warning("FEATURES: %s is retired and ignored. Remove it from FEATURES.", ", ".join(retired))
        words = [w for w in words if w not in RETIRED]
        if words == ["all"]:
            return frozenset(FEATURES)
    unknown = [w for w in words if w not in FEATURES]
    if unknown:
        raise FeatureError(f"FEATURES: unknown {', '.join(unknown)}. Use 'all' or a comma-separated list of: {', '.join(FEATURES)}.")
    on = frozenset(words)
    problems = [f"{key} needs {', '.join(m)}" for key in FEATURES if key in on and (m := [d for d in FEATURES[key] if d not in on])]
    if problems:
        raise FeatureError(f"FEATURES: {'; '.join(problems)}. Add them to FEATURES or leave that feature out.")
    return on


ENABLED: frozenset[str] = parse(os.environ.get("FEATURES"))


def enabled(key: str, on: Iterable[str] = ENABLED) -> bool:
    if key in RETIRED:
        return False
    if key not in FEATURES:
        raise KeyError(key)
    return key in on


def routes_on(router: APIRouter, feature: str | None, on: Iterable[str] = ENABLED) -> APIRouter | None:
    """``router`` with only the routes whose feature is on (a route's feature is its ROUTE_FEATURES entry, else the
    router's ``feature``; None is core and always on). None when nothing is left."""
    on = frozenset(on)
    keep = [r for r in router.routes if (f := ROUTE_FEATURES.get(getattr(r, "path", ""), feature)) is None or f in on]
    if len(keep) == len(router.routes):
        return router
    if not keep:
        return None
    sub = APIRouter()
    sub.routes.extend(keep)
    return sub


def listed(on: Iterable[str] = ENABLED) -> list[str]:
    """The keys turned on, in FEATURES order (for GET /api/v1/features)."""
    return [k for k in FEATURES if k in on]
