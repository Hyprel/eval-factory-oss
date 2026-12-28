# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Who may call which route: one table and one middleware (docs/backend/app/permissions.md).

Every route the app serves is in ROUTES under exactly one Kind. `check` runs when the app is built and stops it when a
route is missing, so a new route cannot go out without a decision. The middleware asks the app's own routes which one
answers the request (never a path prefix of its own), finds out who is calling, and refuses before the body is read.
`deps.current` then takes the caller from the decision, and refuses a request that has none for the route it is in.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute, RouteContext, iter_route_contexts
from starlette.routing import Match, Mount, Route
from starlette.types import ASGIApp, Receive, Scope, Send

from . import deps
from .enums import ApiKeyScope, Role

log = logging.getLogger("app.permissions")


class Kind(StrEnum):
    PUBLIC = "public"  # anyone
    AUTH = "auth"  # passed to the sign-in service, which decides
    HOOK = "hook"  # a platform's webhook: the route checks its own token, signature or key
    WHOAMI = "whoami"  # any API key; a signed-in admin or viewer
    INGEST = "ingest"  # an ingest or admin key; a signed-in admin
    READ = "read"  # an admin key; a signed-in admin or viewer. GET only
    ADMIN = "admin"  # an admin key; a signed-in admin
    HUMAN_ADMIN = "human_admin"  # a signed-in admin. No API key: these hand out or hold secrets, or delete a project


ROUTES: dict[Kind, str] = {
    Kind.PUBLIC: """
        GET /api/health
        GET /api/v1/features
        GET /{path:path}
        * /assets
        GET /openapi.json
        GET /docs
        GET /docs/oauth2-redirect
        GET /redoc
    """,  # the last four are FastAPI's own pages, served on a developer machine only (settings.api_docs)
    Kind.AUTH: """
        GET /api/auth/{path:path}
        POST /api/auth/{path:path}
    """,
    Kind.HOOK: """
        POST /api/v1/hooks/bolna/{token}
        POST /api/v1/hooks/elevenlabs/{token}
        POST /api/v1/hooks/sarvam/{token}
        POST /observability/v1/vapi/observe
        POST /observability/v1/vapi/observe/
    """,
    Kind.WHOAMI: """
        GET /api/v1/auth/me
    """,
    Kind.INGEST: """
        POST /api/v1/calls/add
        POST /observability/v1/observe
        POST /observability/v1/observe/
        POST /v1/traces
        POST /api/public/otel/v1/traces
    """,
    Kind.READ: """
        GET /api/v1/projects
        GET /api/v1/settings
        GET /api/v1/agents
        GET /api/v1/agents/{agent_id}
        GET /api/v1/agents/{agent_id}/metrics
        GET /api/v1/agents/{agent_id}/knowledge
        GET /api/v1/agents/{agent_id}/simulations
        GET /api/v1/agents/{agent_id}/loop
        GET /api/v1/agents/{agent_id}/loop/diagnose/estimate
        GET /api/v1/metrics
        GET /api/v1/metrics/reference
        GET /api/v1/metrics/library
        GET /api/v1/metrics/{mid}
        GET /api/v1/metrics/compare/{run_id}
        GET /api/v1/metrics/export
        GET /api/v1/metrics/{mid}/versions
        GET /api/v1/metrics/{mid}/backfill
        GET /api/v1/metrics/{mid}/feedback
        GET /api/v1/monitor
        GET /api/v1/scores/slice
        GET /api/v1/alerts
        GET /api/v1/calls
        GET /api/v1/calls/{call_id}
        GET /api/v1/calls/{call_id}/audio
        GET /api/v1/calls/{call_id}/recording
        GET /api/v1/calls/{call_id}/recording/peaks
        GET /api/v1/calls/{call_id}/sme
        GET /api/v1/calls/{call_id}/spans
        GET /api/v1/traces
        GET /api/v1/traces/{trace_id}
        GET /api/v1/overview/voice
        GET /api/v1/pii-policy
        GET /api/v1/loop/summary
        GET /api/v1/loop/issues
        GET /api/v1/loop/issues/{issue_id}
        GET /api/v1/loop/items
        GET /api/v1/loop/items/{call_id}
        GET /api/v1/loop/settings
        GET /api/v1/simulations/{sim_id}
        GET /api/v1/sme/notes
        GET /api/v1/memories
        GET /api/v1/insights
        GET /api/v1/insights/facets/{facet_id}/map
        GET /api/v1/integrations
        GET /api/v1/agents/{agent_id}/repository
        GET /api/v1/agents/{agent_id}/issues/{issue_id}/ticket
        GET /api/v1/agents/{agent_id}/issues/{issue_id}/ticket/export
        GET /api/v1/test-personas
        GET /api/v1/test-profiles
        GET /api/v1/test-suites
        GET /api/v1/test-suites/{suite_id}
        GET /api/v1/test-runs
        GET /api/v1/test-runs/{run_id}
        GET /api/v1/test-voice-keys
        GET /api/v1/sor/events
        GET /api/v1/sor/summary
    """,
    Kind.ADMIN: """
        GET /api/v1/observability/logs
        GET /api/v1/observability/summary
        GET /api/v1/connectors
        GET /api/v1/sources
        POST /api/v1/sources
        PATCH /api/v1/sources/{source_id}
        DELETE /api/v1/sources/{source_id}
        POST /api/v1/sources/{source_id}/dry-run
        POST /api/v1/sources/{source_id}/run
        GET /api/v1/sources/{source_id}/runs
        GET /api/v1/integrations/{provider}/agents
        GET /api/v1/integrations/github/repos
        GET /api/v1/integrations/github/repos/{owner}/{repo}/branches
        GET /api/v1/integrations/github/repos/{owner}/{repo}/folders
        GET /api/v1/integrations/local/repos
        GET /api/v1/integrations/local/repos/{name}/folders
        GET /api/v1/integrations/jira/projects
        GET /api/v1/integrations/jira/projects/{key}/issue-types
        GET /api/v1/integrations/jira/projects/{key}/boards
        PUT /api/v1/agents/{agent_id}/repository
        DELETE /api/v1/agents/{agent_id}/repository
        POST /api/v1/agents/{agent_id}/issues/{issue_id}/ticket
        PATCH /api/v1/settings
        POST /api/v1/agents
        POST /api/v1/agents/import
        PATCH /api/v1/agents/{agent_id}
        DELETE /api/v1/agents/{agent_id}
        POST /api/v1/agents/{agent_id}/sync
        PUT /api/v1/agents/{agent_id}/metrics-scope
        PUT /api/v1/agents/{agent_id}/metrics/{mid}
        POST /api/v1/metrics
        POST /api/v1/metrics/library/install
        POST /api/v1/metrics/import
        POST /api/v1/metrics/categorize
        POST /api/v1/metrics/preview
        POST /api/v1/metrics/compare
        POST /api/v1/metrics/compare/estimate
        POST /api/v1/metrics/render-prompt
        POST /api/v1/metrics/draft
        PATCH /api/v1/metrics/{mid}
        DELETE /api/v1/metrics/{mid}
        POST /api/v1/metrics/{mid}/duplicate
        POST /api/v1/metrics/{mid}/versions/{version}/restore
        POST /api/v1/metrics/{mid}/backfill
        POST /api/v1/metrics/{mid}/improve
        POST /api/v1/feedback
        DELETE /api/v1/feedback/{fid}
        POST /api/v1/alerts
        PATCH /api/v1/alerts/{alert_id}
        DELETE /api/v1/alerts/{alert_id}
        POST /api/v1/alerts/preview
        POST /api/v1/alerts/{alert_id}/test
        POST /api/v1/alerts/{alert_id}/deliveries/{delivery_id}/retry
        POST /api/v1/calls/sync
        POST /api/v1/calls/{call_id}/recording
        PATCH /api/v1/calls/{call_id}
        POST /api/v1/calls/{call_id}/evaluate
        DELETE /api/v1/calls/{call_id}
        PATCH /api/v1/loop/settings
        PUT /api/v1/pii-policy
        POST /api/v1/pii-policy/preview
        POST /api/v1/agents/{agent_id}/knowledge
        DELETE /api/v1/agents/{agent_id}/knowledge/{doc_id}
        POST /api/v1/agents/{agent_id}/loop/diagnose
        POST /api/v1/agents/{agent_id}/loop/auto
        POST /api/v1/agents/{agent_id}/loop/consolidate
        POST /api/v1/agents/{agent_id}/loop/fix
        POST /api/v1/agents/{agent_id}/loop/recheck
        POST /api/v1/agents/{agent_id}/issues/{issue_id}/escalate
        POST /api/v1/agents/{agent_id}/issues/{issue_id}/reopen
        POST /api/v1/agents/{agent_id}/issues/{issue_id}/resolve
        POST /api/v1/agents/{agent_id}/issues/{issue_id}/root-cause
        POST /api/v1/agents/{agent_id}/issues/{issue_id}/root-cause/review
        POST /api/v1/agents/{agent_id}/versions/{number}/test
        POST /api/v1/agents/{agent_id}/versions/{number}/deploy
        POST /api/v1/agents/{agent_id}/versions/{number}/uat
        POST /api/v1/agents/{agent_id}/versions/{number}/confirm
        POST /api/v1/agents/{agent_id}/simulate
        POST /api/v1/calls/{call_id}/sme
        DELETE /api/v1/sme/{note_id}
        POST /api/v1/memories/optimize
        PATCH /api/v1/memories/{memory_id}
        DELETE /api/v1/memories/{memory_id}
        POST /api/v1/insights/facets
        PATCH /api/v1/insights/facets/{facet_id}
        DELETE /api/v1/insights/facets/{facet_id}
        POST /api/v1/insights/facets/{facet_id}/read
        POST /api/v1/insights/facets/{facet_id}/rebuild
        POST /api/v1/test-personas
        PATCH /api/v1/test-personas/{persona_id}
        DELETE /api/v1/test-personas/{persona_id}
        POST /api/v1/test-personas/{persona_id}/fork
        POST /api/v1/test-profiles
        PATCH /api/v1/test-profiles/{profile_id}
        DELETE /api/v1/test-profiles/{profile_id}
        POST /api/v1/test-suites
        POST /api/v1/test-suites/builder/chat
        PATCH /api/v1/test-suites/{suite_id}
        DELETE /api/v1/test-suites/{suite_id}
        POST /api/v1/test-suites/{suite_id}/cases
        PATCH /api/v1/test-cases/{case_id}
        DELETE /api/v1/test-cases/{case_id}
        POST /api/v1/test-suites/{suite_id}/runs
        POST /api/v1/sor/verify
    """,
    Kind.HUMAN_ADMIN: """
        POST /api/v1/agents/{agent_id}/chat-target/test
        GET /api/v1/api-keys
        POST /api/v1/api-keys
        DELETE /api/v1/api-keys/{key_id}
        GET /api/v1/credentials
        POST /api/v1/credentials
        DELETE /api/v1/credentials/{cred_id}
        POST /api/v1/credentials/{cred_id}/test
        GET /api/v1/agents/{agent_id}/webhook
        GET /api/v1/integrations/elevenlabs-webhook
        PUT /api/v1/integrations/elevenlabs-webhook/secret
        POST /api/v1/integrations/elevenlabs-webhook/token
        GET /api/v1/integrations/sarvam-webhook
        PUT /api/v1/integrations/sarvam-webhook/secret
        POST /api/v1/integrations/sarvam-webhook/token
        POST /api/v1/demo
        DELETE /api/v1/demo
        GET /api/v1/projects/{project_id}/retention
        PATCH /api/v1/projects/{project_id}/retention
        POST /api/v1/integrations/github/test
        PUT /api/v1/integrations/github
        DELETE /api/v1/integrations/github
        POST /api/v1/integrations/jira/test
        PUT /api/v1/integrations/jira
        DELETE /api/v1/integrations/jira
    """,
}

# Trace exporters cannot set X-API-Key everywhere: here the key may also come in Authorization (deps.exporter_key).
BEARER = ("POST /v1/traces", "POST /api/public/otel/v1/traces")

VIEWER_REFUSED = "Viewers can only look. Ask an admin to make this change."
ROLE_REFUSED = "Your role in this project is not one this server knows. Ask an admin to make you an admin or a viewer."
INGEST_KEY_REFUSED = "This is an Ingest key, which can only send conversations and traces. Use an Admin key."
KEY_REFUSED = "No API key can do this. Sign in as an admin."

_KEYS: dict[Kind, tuple[ApiKeyScope, ...]] = {
    Kind.WHOAMI: (ApiKeyScope.INGEST, ApiKeyScope.ADMIN),
    Kind.INGEST: (ApiKeyScope.INGEST, ApiKeyScope.ADMIN),
    Kind.READ: (ApiKeyScope.ADMIN,),
    Kind.ADMIN: (ApiKeyScope.ADMIN,),
}
_VIEWER_MAY = (Kind.WHOAMI, Kind.READ)
_OPEN = (Kind.PUBLIC, Kind.AUTH, Kind.HOOK)  # nothing is decided here


class UndeclaredRoute(RuntimeError):
    """The app serves a route that has no kind, or one its method does not allow."""


def _table(routes: Mapping[Kind, str]) -> dict[str, Kind]:
    out: dict[str, Kind] = {}
    for kind, lines in routes.items():
        for line in filter(None, (raw.strip() for raw in lines.splitlines())):
            if line in out:
                raise UndeclaredRoute(f"{line} has two kinds: {out[line]} and {kind}")
            out[line] = kind
    return out


KINDS: dict[str, Kind] = _table(ROUTES)


def names(route: RouteContext) -> list[str]:
    """The route's names in KINDS, one per method: "GET /api/v1/agents/{agent_id}"; "* /assets" for a mounted app. HEAD
    goes by its GET."""
    if isinstance(route.original_route, (APIRoute, Route)) and route.methods:
        return sorted({f"{'GET' if m == 'HEAD' else m} {route.path}" for m in route.methods})
    if isinstance(route.original_route, Mount):
        return [f"* {route.path}"]
    return [f"{type(route.original_route).__name__} {route.path}"]  # a websocket, a host: no kind covers one


def problems(app: FastAPI, kinds: Mapping[str, Kind] = KINDS) -> list[str]:
    found = []
    for route in iter_route_contexts(app.routes):
        for name in names(route):
            kind = kinds.get(name)
            if kind is None:
                found.append(f"{name} has no kind")
            elif kind == Kind.READ and not name.startswith("GET "):
                found.append(f"{name} is not a GET, so it cannot be {kind}")
    if getattr(app.router, "_low_priority_routes", None):  # FastAPI.frontend(): tried after every route, so not matched below
        found.append("app.frontend() routes are not covered by the permission check")
    return found


def check(app: FastAPI, kinds: Mapping[str, Kind] = KINDS) -> None:
    """Stop the app when it serves a route nobody decided about."""
    if found := problems(app, kinds):
        raise UndeclaredRoute(f"{'; '.join(found)}. Put each route under one Kind in backend/app/permissions.py (docs/backend/app/permissions.md).")


def answering(routes: Iterable[Any], scope: Scope) -> tuple[RouteContext, Scope] | None:
    """The route that will answer this request: the first whose path and method both match, in the router's own order and
    with its own matching. None when there is none: the router then answers 404, 405 or a redirect to the path with or
    without its final slash, and no route function runs."""
    for route in iter_route_contexts(list(routes)):
        match, child = route.matches(scope)
        if match == Match.FULL:
            return route, child
    return None


async def _decide(request: Request, name: str, kind: Kind) -> deps.Caller:
    """The caller, when this kind lets them in; HTTPException otherwise."""
    key = deps.sent_key(request) or (deps.exporter_key(request) if name in BEARER else None)
    if key:
        found = await run_in_threadpool(deps.use_key, key, _KEYS.get(kind, ()))
        if found is not None:
            if not found.allowed:
                raise HTTPException(403, INGEST_KEY_REFUSED if kind in _KEYS else KEY_REFUSED)
            return deps.Caller(key_id=found.id)
        if deps.sent_key(request):
            raise HTTPException(401, "Invalid API key")
        # an Authorization header that is not a key of ours: a proxy's, say. The cookie decides, as without it
    session = await deps.session_lookup(request)
    if not session:
        raise HTTPException(401, "Not signed in")
    if not session.get("organization") or not session.get("role"):
        raise HTTPException(403, "Open or create a project first")
    role = session["role"]
    if role not in (Role.ADMIN, Role.VIEWER):
        raise HTTPException(403, ROLE_REFUSED)
    deps.same_project(request, session)
    if role != Role.ADMIN and kind not in _VIEWER_MAY:
        raise HTTPException(403, VIEWER_REFUSED)
    return deps.Caller(session=session)


class PermissionMiddleware:
    """Pure ASGI, so a request body passes through unread. `kinds` is for tests that build an app of their own."""

    def __init__(self, app: ASGIApp, kinds: Mapping[str, Kind] = KINDS) -> None:
        self.app = app
        self.kinds = kinds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (found := answering(scope["app"].routes, scope)) is None:
            return await self.app(scope, receive, send)
        route, child = found
        name = names(route)[0] if isinstance(route.original_route, Mount) else f"{'GET' if scope['method'] == 'HEAD' else scope['method']} {route.path}"
        kind = self.kinds.get(name)
        if kind in _OPEN:
            return await self.app(scope, receive, send)
        request = Request(scope)
        try:
            if kind is None:  # added to a running app, after `check`
                log.error("refused %s: the route has no kind (backend/app/permissions.py)", name)
                raise HTTPException(403, "This server has no permission rule for this address")
            caller = await _decide(request, name, kind)
        except HTTPException as exc:
            # the system log and traces name the refused action by its route, as for one that ran
            scope["route"], scope["path_params"] = route, child.get("path_params", {})
            return await JSONResponse({"detail": exc.detail}, exc.status_code, headers=exc.headers)(scope, receive, send)
        caller.endpoint = route.endpoint
        request.state.caller = caller
        await self.app(scope, receive, send)


def install(app: FastAPI, kinds: Mapping[str, Kind] = KINDS) -> None:
    """Put the check in front of the app's routes. Added first, it runs last: inside CORS, telemetry and Cloudflare Access."""
    app.add_middleware(PermissionMiddleware, kinds=kinds)
