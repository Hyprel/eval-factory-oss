# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import asyncio
import logging
from collections.abc import Iterable
from contextlib import asynccontextmanager

from typing import Any, Literal, TypedDict

from fastapi import APIRouter, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from starlette.datastructures import MutableHeaders
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import activity, compat_names, database_check, demo_project, features, intake_mask, permissions, recording_store, telemetry
from .config import ROOT, settings
from .db import engine, short_waits_on_the_event_loop
from .declared import DeclaredRoute
from .deps import close_auth_client
from .piigate import MaskingQuarantinedError
from .providers.llm import LLMError, ModelOutputError
from .routers import (
    auth,
    alerts,
    calls_intake,
    calls_media,
    calls_read,
    catalog,
    compat,
    demo,
    el_webhook,
    integrations,
    knowledge,
    labels,
    ledger,
    loop,
    metric_compare,
    metric_packs,
    metrics,
    monitor,
    observability,
    otel,
    overview,
    pii_policy,
    rescore,
    retention,
    sarvam_webhook,
    simulate,
    sme,
    sor,
    sources,
    test_suites,
    traces,
)
from .routers import insights as insights_router
from .seed import init_db
from .services.errors import DomainError

AccessMiddleware: Any
try:  # Cloudflare Access (Hyprel's deployment only): a copy of the app without cf_access.py runs without it
    from .cf_access import AccessMiddleware
except ImportError:
    if settings.cf_access_enforced:
        raise SystemExit("voice-bench: Cloudflare Access is required (ENV=production or CF_ACCESS_* set) but cf_access.py is missing") from None

    class _NoAccess:
        """Stands in for cf_access.AccessMiddleware: passes every request on (the app's sign-in still guards it)."""

        def __init__(self, app: ASGIApp) -> None:
            self.app = app

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            await self.app(scope, receive, send)

    AccessMiddleware = _NoAccess

DIST = ROOT / "frontend" / "dist"


class NoStore:
    """`Cache-Control: no-store` on every API and sign-in answer that sets none itself: a proxy or browser on the way must
    not keep one person's answer for the next. The page and its assets are not touched."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(("/api/", "/v1/", "/observability/")):
            return await self.app(scope, receive, send)

        async def with_header(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).setdefault("cache-control", "no-store")
            await send(message)

        await self.app(scope, receive, with_header)


LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(otel_trace_id)s] %(message)s"


async def shutdown() -> None:
    """On SIGTERM (docker stop, a redeploy). Work in progress is the workers' (app.worker), not this process's."""
    await close_auth_client()


@asynccontextmanager
async def lifespan(_: FastAPI):
    intake_mask.check_startup()
    init_db()  # before the limit: a migration may wait for another server's
    with short_waits_on_the_event_loop():
        yield
        await shutdown()


telemetry.setup()
logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
logging.getLogger("app").setLevel(logging.INFO)
if ignored := settings.ignored_provider_bases():
    logging.getLogger("app").warning("ENV=%s: ignoring %s; the real provider APIs are used", settings.env.strip().lower(), ", ".join(ignored))
for rejected in settings.rejected_provider_bases():
    logging.getLogger("app").warning("%s", rejected)
# Before anything is made in it: a database the app cannot use stops a server with one line. On a laptop the start itself
# fails, and importing the app (scripts/dump_openapi.py) needs no database.
if settings.hardened:
    database_check.check_startup()
# RECORDINGS_BUCKET set but credentials missing or refused: one line and exit, not a failed upload later. A bucket
# that is only unreachable right now is a logged warning.
recording_store.check_startup()
activity.install()
_docs: dict[str, Any] = {} if settings.api_docs else {"docs_url": None, "redoc_url": None, "openapi_url": None}
app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan, description="Score every production conversation, on your own keys.",
              **_docs)
permissions.install(app)  # first, so innermost: who may call which route (permissions.py)
app.middleware("http")(telemetry.middleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", *compat_names.KEY_HEADERS],
)
app.add_middleware(NoStore)
# Added last, so it runs first: nothing (CORS preflights, telemetry, any route, the SPA) answers a request that did
# not come through Cloudflare Access, in production (backend/app/cf_access.py).
app.add_middleware(AccessMiddleware)
# Every router, the feature that owns it (None: core, always on) and its prefix. A feature that is off is not mounted,
# so its paths answer 404; routes of one feature inside another's router are listed in features.ROUTE_FEATURES.
ROUTERS = (
    (auth.router, None, "/api/v1"),
    (sor.router, None, "/api/v1"),
    (catalog.router, "agents", "/api/v1"),
    (metric_compare.router, "metrics", "/api/v1"),
    (metric_packs.router, "metrics", "/api/v1"),  # before metrics: /metrics/export is not a metric's id
    (knowledge.router, "agents", "/api/v1"),
    (metrics.router, "metrics", "/api/v1"),
    (rescore.router, "metrics", "/api/v1"),
    (labels.router, "metrics", "/api/v1"),
    (monitor.router, "online_evals", "/api/v1"),
    (alerts.router, "online_evals", "/api/v1"),
    (demo.router, "metrics", "/api/v1"),  # answers only where demo_project.offered()
    (calls_intake.router, "conversations", "/api/v1"),
    (calls_read.router, "conversations", "/api/v1"),
    (calls_media.router, "conversations", "/api/v1"),
    (retention.router, "conversations", "/api/v1"),
    (ledger.router, "loop", "/api/v1"),
    (loop.router, "loop", "/api/v1"),
    (integrations.router, "loop", "/api/v1"),
    (simulate.router, "simulations", "/api/v1"),
    (test_suites.router, "test_suites", "/api/v1"),
    (observability.router, "logs", "/api/v1"),
    (sme.router, "review", "/api/v1"),
    (pii_policy.router, None, "/api/v1"),
    (el_webhook.router, "webhooks", "/api/v1"),
    (sarvam_webhook.router, "webhooks", "/api/v1"),
    (overview.router, "overview", "/api/v1"),
    (sources.router, "sources", "/api/v1"),
    (insights_router.router, "insights", "/api/v1"),
    (auth.proxy, None, ""),  # /api/auth/* to the Better Auth server
    (compat.router, "conversations", ""),
    (otel.router, "traces", ""),  # OTLP trace intake at /v1/traces
    (traces.router, "traces", ""),  # /api/v1/calls/{id}/spans and /api/v1/traces
)


def mount(target: FastAPI, on: Iterable[str] = features.ENABLED) -> None:
    for router, feature, prefix in ROUTERS:
        if (kept := features.routes_on(router, feature, on)) is not None:
            target.include_router(kept, prefix=prefix)


mount(app)


core = APIRouter(route_class=DeclaredRoute)


class EnabledFeatures(TypedDict):
    enabled: list[str]
    all: list[str]
    app_name: str
    default_timezone: str
    api_docs: bool  # is /docs served here? The app links to it only then
    demo: bool  # can a demo project be loaded here (POST /api/v1/demo)?
    insecure_http: bool  # people open the app over plain http from other machines: admins see a warning


@core.get("/api/v1/features")
def enabled_features() -> EnabledFeatures:
    """The features this server offers (FEATURES, backend/app/features.py), for the app to hide the rest, with the
    name it shows (APP_NAME) and the time zone of a project that has none (DEFAULT_TIMEZONE). Open without sign-in,
    like /api/health: the sign-in page shows the name, and nothing here is private."""
    return {"enabled": features.listed(), "all": list(features.FEATURES), "app_name": settings.app_name,
            "default_timezone": settings.timezone_default, "api_docs": settings.api_docs,
            "demo": demo_project.offered(), "insecure_http": settings.insecure_http}


# The URL segment before an id, as a user names that thing, for "not found" on a malformed id.
_PATH_ENTITY = {"agents": "Agent", "calls": "Conversation", "metrics": "Metric", "alerts": "Alert"}


@app.exception_handler(RequestValidationError)
async def bad_path_id(request: Request, exc: RequestValidationError):
    """An id in the URL that is not a number (/calls/abc) names nothing: answer 404 "not found" like a missing row,
    not the validator's raw 422 detail. Query and body errors keep FastAPI's 422."""
    errors = exc.errors()
    if request.url.path.startswith("/api/v1/pii-policy"):  # never echo sample text or patterns
        safe = [{"type": e["type"], "msg": e["msg"], "loc": pii_policy.safe_loc(e["loc"])} for e in errors]
        return JSONResponse(status_code=422, content={"detail": safe})
    path = request.url.path.rstrip("/")
    under_sources = path == "/api/v1/sources" or path.startswith("/api/v1/sources/")
    under_secrets = under_sources or path == "/api/v1/integrations" or path.startswith("/api/v1/integrations/")
    only_path = bool(errors) and all(e.get("loc") and e["loc"][0] == "path" for e in errors)  # a malformed id: the 404 below
    if path == "/api/v1/credentials" or (under_secrets and not only_path):  # a mistyped body may hold the secret; `loc` may quote its keys
        safe = [{"type": e["type"], "msg": e["msg"], "loc": e["loc"][:1 if e["type"] == "extra_forbidden" else 2]} for e in errors]
        return JSONResponse(status_code=422, content={"detail": safe})
    if not errors or any(not e.get("loc") or e["loc"][0] != "path" for e in errors):
        return await request_validation_exception_handler(request, exc)
    raw = str(errors[0].get("input", ""))
    parts = request.url.path.rstrip("/").split("/")
    entity = next((_PATH_ENTITY[parts[i - 1]] for i in range(len(parts) - 1, 0, -1) if parts[i] == raw and parts[i - 1] in _PATH_ENTITY), None)
    detail = f"{entity} {raw[:40]} not found" if entity else "Not found"
    return JSONResponse(status_code=404, content={"detail": detail})


@app.exception_handler(DomainError)
async def domain_error(_: Request, exc: DomainError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"detail": exc.detail}, headers=exc.headers)


@app.exception_handler(OperationalError)
async def row_is_locked(_: Request, exc: OperationalError) -> JSONResponse:
    """The wait for a row that something else is changing was given up (db.short_waits_on_the_event_loop)."""
    if getattr(exc.orig, "sqlstate", "") != "55P03":
        raise exc
    return JSONResponse(status_code=503, content={"detail": "This is being changed by another request right now. Try again in a moment."})


@app.exception_handler(MaskingQuarantinedError)
async def masking_failed(_: Request, exc: MaskingQuarantinedError) -> JSONResponse:
    """Fixed text and a leak category at most, never a value (piigate.py)."""
    return JSONResponse(status_code=422, content={"detail": f"Nothing was stored: {exc}"})


@app.exception_handler(LLMError)
async def model_failed(_: Request, exc: LLMError) -> JSONResponse:
    """A failed model call reaches the user as a sentence they can act on instead of a bare 500. 424, not 502:
    Cloudflare replaces a 502's body with its own page, hiding the message."""
    text = str(exc)
    if isinstance(exc, ModelOutputError):
        detail = f"{text} Nothing was changed. Try again; if it keeps happening, pick fewer issues or another model under Settings → Models."
    elif "credit balance" in text.lower() or "insufficient_quota" in text.lower():
        detail = "The model provider turned the request down: the account behind this project's key is out of credit. Add credit there, or pick another model under Settings → Models, then try again."
    else:
        detail = f"The model call failed, so nothing was changed. {text[:300]}"
    return JSONResponse(status_code=424, content={"detail": detail})


def _db_ok() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - any failure means "not ready"
        return False


async def _auth_ok() -> bool:
    try:
        return (await auth._AUTH.get("/healthz", timeout=3)).status_code == 200
    except Exception:  # noqa: BLE001
        return False


class Readiness(TypedDict):
    ok: bool
    db: Literal["ok", "down"]
    auth: Literal["ok", "down"]


@core.get("/api/health", responses={503: {"model": Readiness}})
async def health() -> Readiness | JSONResponse:
    """Readiness, unauthenticated and cheap: the database answers SELECT 1 and the sign-in service answers /healthz.
    200 when both do, else 503 naming the one that did not (used by docker healthchecks and the release script)."""
    db_ok, auth_ok = await asyncio.gather(asyncio.to_thread(_db_ok), _auth_ok())
    body: Readiness = {"ok": db_ok and auth_ok, "db": "ok" if db_ok else "down", "auth": "ok" if auth_ok else "down"}
    return JSONResponse(body, status_code=200 if body["ok"] else 503)


class PageRoute(APIRoute):
    """The web app's catch-all. It never matches an API path: one that no route serves is 404 whatever the method."""

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        if scope["type"] == "http" and scope["path"].startswith(("/api/", "/observability/")):
            return Match.NONE, {}
        return super().matches(scope)


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    def spa(path: str) -> FileResponse:
        target = (DIST / path).resolve()
        if path and target.is_file() and DIST.resolve() in target.parents:
            return FileResponse(target)
        # The page itself is always re-checked, so a new build shows up at once; its hashed assets may be cached.
        return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})

    core.add_api_route("/{path:path}", spa, include_in_schema=False, route_class_override=PageRoute)


app.include_router(core)
permissions.check(app)  # last: a route without a declared kind stops the server here
