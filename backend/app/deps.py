# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Request authentication: a Better Auth session cookie (web app) or an API key (CI, scripts).

permissions.PermissionMiddleware asks who is calling (`use_key`, `session_lookup`) and whether they may; `current` hands
the route the caller it let in. No route decides about roles."""
from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime, timezone
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any, Optional, TypeVar
from urllib.parse import urlparse
from weakref import WeakKeyDictionary

import httpx
from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import set_committed_value

from . import compat_names, outbound, telemetry
from .config import settings
from .db import Base, SessionLocal, get_db
from .enums import ApiKeyScope, Role
from .models import ApiKey, Project
from .principal import Principal
from .security import hash_token
from .seed import seed_project

AUTH_TIMEOUT = 10  # seconds
_auth_clients: WeakKeyDictionary = WeakKeyDictionary()  # event loop -> its client: a pooled connection only works in the loop that made it
UNSAFE_METHODS = ("POST", "PUT", "PATCH", "DELETE")


@dataclass
class Caller:
    """Who the permission check let in, for the route it let them into: an API key, or a session."""

    key_id: Optional[int] = None
    session: Optional[dict[str, Any]] = None
    endpoint: Optional[Callable[..., Any]] = None


@dataclass
class UsedKey:
    id: int
    allowed: bool


def no_cookies() -> CookieJar:
    """A jar that keeps nothing, for a client that carries many people's requests to the sign-in service. httpx
    otherwise remembers each Set-Cookie and adds it to the next request that has no cookie of its own, so over plain
    http a signed-out visitor was answered as whoever signed in last."""
    return CookieJar(DefaultCookiePolicy(allowed_domains=[]))


async def auth_get(path: str, cookie: str, ip: str = "") -> Any:
    """GET a Better Auth route as the caller (their cookie); the parsed JSON, or None on a non-200 answer. Awaited, so a
    slow sign-in service holds no thread and no database connection while it answers.

    `ip` is the caller's address (routers.auth.client_ip). Better Auth keys its rate limits on x-forwarded-for; without
    it every user shares one bucket per path, and a few busy tabs turn into 429s that read as "Not signed in"."""
    loop = asyncio.get_running_loop()
    if loop not in _auth_clients:
        _auth_clients[loop] = outbound.internal_client(base_url=settings.auth_url, timeout=AUTH_TIMEOUT, cookies=no_cookies())
    headers = {"cookie": cookie}
    if ip:
        headers["x-forwarded-for"] = ip
    try:
        resp = await _auth_clients[loop].get(f"/api/auth/{path}", headers=headers)
    except httpx.HTTPError as exc:
        raise HTTPException(503, "The sign-in service is not reachable. Start it with `pnpm --dir auth start`.") from exc
    return resp.json() if resp.status_code == 200 else None


async def close_auth_client() -> None:
    client = _auth_clients.pop(asyncio.get_running_loop(), None)
    if client:
        await client.aclose()


def _is_demo_org(org: dict[str, Any]) -> bool:
    """Was this organization made for the demo project (auth/demo-organization.js)? get-session says so in `demo`; the
    list of organizations has the metadata itself, as JSON text."""
    metadata = org.get("metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            metadata = None
    return org.get("demo") is True or (isinstance(metadata, dict) and metadata.get("demo") is True)


def project_for(db: Session, org: dict[str, Any]) -> Project:
    """The project behind a Better Auth organization, made on first use. The very first organization adopts the
    oldest project, so an existing install keeps its data; later ones start a fresh project. A demo is not that first
    one: it always starts fresh, and the oldest project, with the keys from .env, waits for the user's own."""
    project = db.scalars(select(Project).where(Project.org_id == org["id"])).first()
    if project is None:
        demo = _is_demo_org(org)
        linked = db.scalars(select(Project.settings).where(Project.org_id.is_not(None))).all()
        if not demo and all((s or {}).get("demo_org") for s in linked):
            project = db.scalars(select(Project).where(Project.org_id.is_(None)).order_by(Project.id)).first()
        if project is None:
            project = Project(name=org["name"], settings={"demo_org": True} if demo else {})
            db.add(project)
            db.flush()
            seed_project(db, project)
        project.org_id = org["id"]
        try:
            db.commit()
        except IntegrityError:  # another request linked it first
            db.rollback()
            return db.scalars(select(Project).where(Project.org_id == org["id"])).one()
    if project.name != org["name"]:
        project.name = org["name"]
        db.commit()
    return project


def known_project(db: Session, org: dict[str, Any]) -> Optional[Project]:
    """The project behind an organization as it is, or None: nothing is made, linked or renamed. For requests that must
    not write (a viewer's, a list). It shows the organization's present name, without saving it."""
    project = db.scalars(select(Project).where(Project.org_id == org["id"])).first()
    if project is not None:
        set_committed_value(project, "name", org["name"])
    return project


def _same_origin(request: Request) -> None:
    """Cookies ride along on cross-site form posts; refuse a write whose Origin is neither this host nor a CORS origin."""
    origin = request.headers.get("origin")
    if request.method not in UNSAFE_METHODS or not origin:
        return
    allowed = {request.headers.get("host", "")} | {urlparse(o.strip()).netloc for o in settings.cors_origins.split(",")}
    if urlparse(origin).netloc not in allowed:
        raise HTTPException(403, "Cross-site request refused")


def same_project(request: Request, session: dict[str, Any]) -> None:
    """the open project is on the session, shared by every tab. A tab that sends the project it shows must not
    write into another one because someone switched in a second tab."""
    shown = request.headers.get("x-project-id")
    if shown and request.method in UNSAFE_METHODS and shown != session["organization"].get("id"):
        raise HTTPException(409, "Project changed in another tab. Reload this tab or switch back before saving.")


def sent_key(request: Request) -> Optional[str]:
    """The API key in X-API-Key, or in a header compat_names.KEY_HEADERS adds on this deployment."""
    return request.headers.get("x-api-key") or compat_names.api_key_from(request.headers)


def exporter_key(request: Request) -> Optional[str]:
    """The API key a stock telemetry exporter sends: `Authorization: Bearer <key>`, or the password of HTTP Basic
    (Langfuse exporters send Basic public:secret)."""
    scheme, _, value = request.headers.get("authorization", "").strip().partition(" ")
    raw = ""
    if scheme.lower() == "bearer":
        raw = value.strip()
    elif scheme.lower() == "basic":
        try:
            raw = base64.b64decode(value.strip(), validate=True).decode("utf-8").partition(":")[2]
        except ValueError:  # bad base64 or not UTF-8
            raw = ""
    return raw if raw and len(raw) <= 512 else None


def use_key(raw: str, scopes: Collection[ApiKeyScope]) -> Optional[UsedKey]:
    """The key this secret belongs to and whether its scope is one of `scopes`; None for an unknown secret. Only a key
    that is let in counts as used."""
    with SessionLocal() as db:  # closed before the route runs: a connection held across that hop can leave every thread waiting for one
        key = db.scalars(select(ApiKey).where(ApiKey.key_hash == hash_token(raw))).first()
        if key is None:
            return None
        allowed = key.scope in scopes
        if allowed:
            key.last_used_at = datetime.now(timezone.utc)
            db.commit()
        return UsedKey(key.id, allowed)


def key_principal(db: Session, key_id: int) -> Optional[Principal]:
    """The project an API key opens; None when the key was deleted meanwhile."""
    key = db.get(ApiKey, key_id)
    if key is None:
        return None
    principal = Principal(project=db.get_one(Project, key.project_id), api_key=key)
    db.commit()  # nothing is pending: it gives the connection back. Held while the endpoint waits for a thread, it can leave every thread waiting for a connection
    telemetry.identify(key.project_id, f"api-key:{key.id}")
    return principal


async def session_lookup(
    request: Request,
    x_api_key: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """get-session for the request's cookie: {user, session, role, organization}, or None when not signed in. An API key
    or no cookie never asks: also None."""
    cookie = request.headers.get("cookie")
    if x_api_key or sent_key(request) or not cookie:
        return None
    _same_origin(request)
    from .routers.auth import client_ip  # late: that router depends on this module

    return await auth_get("get-session", cookie, client_ip(request))


def _from_request(principal: Principal, request: Request) -> Principal:
    from .routers.auth import client_ip  # late: that router depends on this module

    principal.client_ip, principal.request_id = client_ip(request), request.headers.get("x-request-id", "")[:128]
    return principal


def current(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),  # read by the permission check; named here for the API docs
    db: Session = Depends(get_db),
) -> Principal:
    """The caller the permission check (permissions.py) let into this route: an API key's project, or a signed-in person
    and the project open in their session. A route reached without that check, or by another match than the one it
    checked, answers nobody."""
    caller: Optional[Caller] = getattr(request.state, "caller", None)
    if caller is None or caller.endpoint is not request.scope.get("endpoint"):
        raise RuntimeError(f"no permission check ran for {request.method} {request.url.path}")
    if caller.key_id is not None:
        principal = key_principal(db, caller.key_id)
        if principal is None:
            raise HTTPException(401, "Invalid API key")
        return _from_request(principal, request)
    data = caller.session
    if not data:
        raise HTTPException(401, "Not signed in")
    user = {k: data["user"].get(k) for k in ("id", "email", "name")}
    if data["role"] == Role.ADMIN:
        project = project_for(db, data["organization"])
    else:
        project = known_project(db, data["organization"])
        if project is None:
            raise HTTPException(403, "This project is not set up yet. Ask an admin to open it once.")
    telemetry.identify(project.id, user["id"], user["email"] or user["id"])
    db.commit()  # nothing is pending: it gives the connection back, as in key_principal. A rollback would forget the project just read
    return _from_request(Principal(project=project, user=user, role=data["role"]), request)


def current_exporter(
    request: Request,
    authorization: Optional[str] = Header(default=None),  # as x_api_key in `current`
    x_api_key: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> Principal:
    """`current`, for the endpoints that stock telemetry exporters post to, where the key may also come in Authorization
    (permissions.BEARER, exporter_key)."""
    return current(request, x_api_key, db)


# What a user calls each row in a "not found" message: never the internal model name ("CallLog 9 not found").
ENTITY_NAMES = {
    "Agent": "Agent",
    "AlertRule": "Alert",
    "ApiKey": "API key",
    "CallLog": "Conversation",
    "Credential": "Credential",
    "Feedback": "Feedback",
    "HarvesterRun": "Harvest run",
    "KnowledgeDocument": "Knowledge document",
    "InsightFacet": "Insight question",
    "Memory": "Memory",
    "Metric": "Metric",
    "SimRun": "Simulation run",
    "SmeNote": "SME note",
    "Source": "Source",
    "Suite": "Test suite",
    "SuiteCase": "Test case",
    "SuitePersona": "Persona",
    "SuiteProfile": "Test profile",
    "SuiteRun": "Test run",
}


_Row = TypeVar("_Row", bound=Base)


def entity_name(model: type[Base]) -> str:
    return ENTITY_NAMES.get(model.__name__, "Item")


def owned(db: Session, model: type[_Row], obj_id: int, p: Principal) -> _Row:
    """Fetch a row and make sure it belongs to the caller's project."""
    obj = db.get(model, obj_id)
    if obj is None or getattr(obj, "project_id", None) != p.project_id:
        raise HTTPException(404, f"{entity_name(model)} {obj_id} not found")
    return obj
