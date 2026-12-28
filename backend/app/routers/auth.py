# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The auth server proxy, who am I, the open project's settings, the key vault and API keys."""
from __future__ import annotations

import ipaddress
import json
import logging
import re
from typing import Annotated, Any, Optional, TypedDict

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from .. import model_errors, netguard, outbound, stack, windows
from ..config import settings
from ..db import SessionLocal, get_db
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, auth_get, current, known_project, no_cookies, owned
from ..enums import ApiKeyScope, SorActorType, SorCategory
from ..integrations import bolna as bolna_api
from ..integrations import elevenlabs as elevenlabs_api
from ..integrations import koreai as koreai_api
from ..integrations import sarvam as sarvam_api
from ..integrations import vapi as vapi_api
from ..intake_body import read_body
from ..models import Agent, ApiKey, ApiKeyRow, CallLog, Credential, CredentialRow, Project, ProjectRow, Source
from ..providers import vertex_auth
from ..providers.llm import DEFAULT_MODELS, LLM_PROVIDERS, OPENAI_COMPAT_BASE, LLMError, http, refuse_mock
from ..security import hash_token, new_token
from ..seed import CredentialTaken, upsert_credential
from ..services import scores as score_store
from ..services import sor_ledger
from ..voice_sim.speech import CartesiaTTS

log = logging.getLogger(__name__)
router = APIRouter(route_class=DeclaredRoute)
proxy = APIRouter(route_class=DeclaredRoute)

_SARVAM_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
CREDENTIAL_PROVIDERS = {
    "openai": "OpenAI (judge)",
    "anthropic": "Anthropic (judge)",
    "openrouter": "OpenRouter (judge)",
    "groq": "Groq (judge)",
    "custom_openai": "OpenAI-compatible endpoint (needs base_url)",
    "vertex_ai": "Google Vertex AI (judge; service-account JSON key)",
    "elevenlabs": "ElevenLabs (transcription, agents and call history)" if settings.selfhost else "ElevenLabs (required: transcription, agents and call history)",
    "bolna": "Bolna (agents and their call history)",
    "vapi": "Vapi (agents and call history)",
    "koreai": "Kore.ai Agent Platform (call history; needs a project-bound key and its host)",
    "sarvam_agents": "Sarvam Voice Agents (call history; needs a workspace API key, org id and workspace id)",
    "cartesia": "Cartesia (voices for voice test suites)",
    "deepgram": "Deepgram (speech to text and voices for voice test suites)",
    # a pull connector's secrets, a JSON object of text values; Dry Run on the source is its test
    "connector": "Connector (secrets for a pull source)",
    "chat_target": "Chat target (your bot's API key, for test suites)",
}
# Every project must hold these: uploaded recordings are transcribed with ElevenLabs Scribe. Self-hosted, transcripts
# alone are a normal way to use the app, so no key is demanded; uploading audio without one says what is missing.
REQUIRED_CREDENTIALS: tuple[str, ...] = () if settings.selfhost else ("elevenlabs",)


def missing_credentials(db: Session, project_id: int) -> list[str]:
    """Required providers this project has no key for yet."""
    have = stack.available_providers(db, project_id)
    return [p for p in REQUIRED_CREDENTIALS if p not in have]

_AUTH = outbound.internal_client(base_url=settings.auth_url, timeout=30, cookies=no_cookies())
_HOP = {"host", "content-length", "connection", "transfer-encoding", "content-encoding", "keep-alive", "x-forwarded-for"}


def _private_peer(host: str) -> bool:
    """A socket peer that can be the operator's own reverse proxy: loopback or a private address (a compose network)."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private


def client_ip(request: Request) -> str:
    """The caller's address. The proxy's header (settings.ip_header, Cloudflare's cf-connecting-ip in production) only
    on a request that carried a valid Cloudflare Access JWT (request.state.cf_access, set by cf_access.AccessMiddleware):
    only then did Cloudflare set it. Anything else (a container on the compose network, a laptop) gets its socket peer,
    whatever headers it sent; uvicorn runs with --no-proxy-headers in the image, so that peer is the real one."""
    candidates = []
    peer = request.client.host if request.client else ""
    if settings.ip_header and getattr(request.state, "cf_access", None):
        candidates.append(request.headers.get(settings.ip_header, ""))
    elif settings.proxy_headers_trusted and _private_peer(peer):
        # TRUST_PROXY_HEADERS (on with ENV=selfhost): the reverse proxy in front (nginx) names the caller
        candidates.append(request.headers.get("x-real-ip", ""))
        candidates.append(request.headers.get("x-forwarded-for", "").split(",")[-1])
    candidates.append(peer)
    for value in candidates:
        try:
            return str(ipaddress.ip_address(value.strip()))
        except ValueError:
            continue
    return ""


MAX_AUTH_BODY = 1024 * 1024  # anyone may call it, signed in or not; the largest real one is a short form


@proxy.api_route("/api/auth/{path:path}", methods=["GET", "POST"], include_in_schema=False)
async def auth_proxy(path: str, request: Request) -> Response:
    """Forward Better Auth's routes to the auth server, so its cookies belong to this origin."""
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP}
    # Better Auth rate-limits per x-forwarded-for (auth/server.js ipAddressHeaders): one address, the real caller's,
    # never whatever the caller put in its own x-forwarded-for.
    headers["x-forwarded-for"] = client_ip(request)
    content = await read_body(request, MAX_AUTH_BODY)
    signing_out = None  # who is about to sign out: read before the session is gone
    if request.method == "POST" and path == "sign-out":
        signing_out = await _session_of(request.headers.get("cookie", ""), headers["x-forwarded-for"])
    try:
        resp = await _AUTH.request(request.method, f"/api/auth/{path}", params=request.query_params, content=content, headers=headers)
    except httpx.HTTPError as exc:
        raise HTTPException(503, "The sign-in service is not reachable. Start it with `pnpm --dir auth start`.") from exc
    out = Response(resp.content, resp.status_code)
    for k, v in resp.headers.multi_items():
        if k.lower() not in _HOP:
            out.headers.append(k, v)
    await _audit_session(path, request, resp, signing_out, headers["x-forwarded-for"])
    return out


_SIGNS_IN = ("sign-in/", "sign-up/", "callback/", "oauth2/callback/", "magic-link/verify", "two-factor/verify")


async def _session_of(cookie: str, ip: str) -> Optional[dict[str, Any]]:
    """get-session for a cookie, or None; a failure here never fails the sign-in or sign-out being audited."""
    if not cookie:
        return None
    try:
        return await auth_get("get-session", cookie, ip)
    except Exception:  # noqa: BLE001
        return None


async def _audit_session(path: str, request: Request, resp: httpx.Response, signing_out: Optional[dict[str, Any]], ip: str) -> None:
    """A successful sign-in or sign-out goes into the ledger of the project the session has open."""
    if resp.status_code >= 400:
        return
    if signing_out is not None:
        session, action = signing_out, "auth.sign_out"
    elif path.startswith(_SIGNS_IN):
        made = [c.split(";", 1)[0].strip() for c in resp.headers.get_list("set-cookie")]
        session, action = await _session_of("; ".join(c for c in made if c.partition("=")[2]), ip), "auth.sign_in"
    else:
        return
    if not session or not session.get("organization"):
        return
    await run_in_threadpool(_write_session_event, session, action, ip, request.headers.get("x-request-id", ""))


def _write_session_event(session: dict[str, Any], action: str, ip: str, request_id: str) -> None:
    try:
        user = session["user"]
        with SessionLocal() as db:
            project_id = db.scalar(select(Project.id).where(Project.org_id == session["organization"]["id"]))
        if project_id is None:  # nobody has opened this organization's project yet
            return
        who = user.get("email") or user["id"]
        sor_ledger.record_detached(
            project_id=project_id, actor=sor_ledger.Actor(SorActorType.USER, user["id"], user.get("email"), session.get("role")),
            action=action, category=SorCategory.AUTH, entity_type="session", entity_name=who,
            summary=f"{who} signed {'in' if action == 'auth.sign_in' else 'out'}", client_ip=ip, request_id=request_id)
    except Exception:  # noqa: BLE001
        log.error("audit entry %s was not written", action, exc_info=True)


def _credential_state(cred: Credential) -> dict[str, Any]:
    """What the ledger keeps of a key: never the key, nor its hint."""
    return {"provider": cred.provider, "name": cred.name, "meta": dict(cred.meta or {})}


def _record_credential(db: Session, p: Principal, cred: Credential, before: Optional[dict[str, Any]]) -> None:
    sor_ledger.record(db, p, action="credential.save", category=SorCategory.CONFIGURATION, entity_type="credential",
                      entity_id=cred.id, entity_name=cred.name, summary=f"{'Replaced' if before else 'Added'} the {cred.provider} key '{cred.name}'",
                      before=before, after=_credential_state(cred))


def _existing_credential(db: Session, project_id: int, provider: str, name: str) -> Optional[dict[str, Any]]:
    found = db.scalars(select(Credential).where(Credential.project_id == project_id, Credential.provider == provider, Credential.name == name)).first()
    return _credential_state(found) if found else None


# who am I


class Me(TypedDict):
    user: Optional[dict[str, str]]  # id, email and name; Principal.user is a plain dict (a loop job's has only an email)
    role: str
    project: ProjectRow


@router.get("/auth/me")
def me(p: Principal = Depends(current)) -> Me:
    return {"user": p.user, "role": p.role, "project": p.project.as_dict()}


# A project is a Better Auth organization: members, roles and invitations live there. Creating, opening and
# leaving a project go through the auth server; this list adds what each project holds.


class ProjectSummary(TypedDict):
    """A project's row without its settings (the list does not carry them), with the size of what it holds."""

    id: int
    name: str
    org_id: Optional[str]
    settings: None
    timezone: str
    created_at: str
    agents: int
    conversations: int


class ProjectListed(ProjectSummary):
    current: bool


def _project_row(db: Session, project: Project) -> ProjectSummary:
    def count(model: type[Agent] | type[CallLog]) -> int:
        return db.scalar(select(func.count(model.id)).where(model.project_id == project.id)) or 0
    return {**project.as_dict(), "settings": None, "agents": count(Agent), "conversations": count(CallLog)}


async def my_organizations(request: Request, p: Principal = Depends(current)) -> list[dict[str, Any]]:
    if not p.user:
        return []
    return await auth_get("organization/list", request.headers.get("cookie", ""), client_ip(request)) or []


@router.get("/projects")
def list_projects(p: Principal = Depends(current), orgs: list[dict[str, Any]] = Depends(my_organizations), db: Session = Depends(get_db)) -> list[ProjectListed]:
    """The caller's projects with their sizes; an API key sees only its own. A list makes nothing: an organization nobody
    has opened yet has no project, and appears once an admin opens it (deps.project_for)."""
    if not p.user:
        return [{**_project_row(db, p.project), "current": True}]
    return [{**_project_row(db, pr), "current": pr.id == p.project_id} for org in orgs if (pr := known_project(db, org))]


class SettingsIn(BaseModel):
    name: Optional[str] = None
    settings: Optional[dict] = None
    # IANA name ("Asia/Kolkata", "Europe/London"): where a day starts on Overview, Online evals and Conversations
    timezone: Optional[str] = None


class SettingsOptions(TypedDict):
    llm_providers: list[str]
    default_models: dict[str, dict[str, str]]
    credential_providers: dict[str, str]
    required_credentials: list[str]


class ProjectAndStack(TypedDict):
    project: ProjectRow
    stack: stack.Stack


class SettingsResponse(ProjectAndStack):
    missing_credentials: list[str]
    options: SettingsOptions


@router.get("/settings")
def get_settings(p: Principal = Depends(current), db: Session = Depends(get_db)) -> SettingsResponse:
    return {
        "project": p.project.as_dict(),
        "stack": stack.describe_stack(db, p.project),
        "missing_credentials": missing_credentials(db, p.project_id),
        "options": {
            "llm_providers": LLM_PROVIDERS,
            "default_models": DEFAULT_MODELS,
            "credential_providers": CREDENTIAL_PROVIDERS,
            "required_credentials": list(REQUIRED_CREDENTIALS),
        },
    }


def _judge_settings(db: Session, project_id: int, judge: dict[str, Any]) -> dict[str, Any]:
    """The judge settings as given; an optional credential_id must be one of this project's keys for the
    chosen provider. None, absent or deleted: the provider's oldest key."""
    if not isinstance(judge, dict):
        raise HTTPException(422, "judge_llm must be an object")
    judge = dict(judge)
    try:
        refuse_mock(str(judge.get("provider") or ""))
    except LLMError as exc:
        raise HTTPException(422, str(exc)) from None
    cid = judge.pop("credential_id", None)
    if cid is None:
        return judge
    if not isinstance(cid, int) or isinstance(cid, bool):
        raise HTTPException(422, "credential_id must be a credential's id")
    cred = db.get(Credential, cid)
    if cred is None:  # deleted since the page loaded: the oldest key, as when none is chosen
        return judge
    if cred.project_id != project_id:
        raise HTTPException(422, "That credential is not one of this project's keys.")
    provider = judge.get("provider") or ""
    if cred.provider != provider:
        label = stack.provider_label(provider) if provider else "the chosen provider"
        raise HTTPException(422, f"The judge's key must be one of the {label} keys.")
    return {**judge, "credential_id": cid}


@router.patch("/settings")
def patch_settings(body: SettingsIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> ProjectAndStack:
    # read again under a lock: the settings are written back whole, and must not drop what another request just added
    # key_share: a judge change goes on to take metrics, whose holder may be adding a row that names the project
    project = db.get(Project, p.project_id, with_for_update={"key_share": True}, populate_existing=True)
    if "timezone" in body.model_fields_set:
        if not windows.valid_tz(body.timezone):
            raise HTTPException(422, "timezone must be an IANA time zone name, such as Asia/Kolkata or Europe/London")
        project.timezone = body.timezone
    if body.name:
        project.name = body.name.strip()
    if body.settings is not None:
        merged = dict(project.settings or {})  # every other key stays as it is; `demo` is only set by routers/demo.py
        following = None
        if "judge_llm" in body.settings:
            following = score_store.following_the_default(db, p.project_id)
            merged["judge_llm"] = _judge_settings(db, p.project_id, body.settings["judge_llm"] or {})
        project.settings = merged
        flag_modified(project, "settings")
        if following is not None:
            score_store.judge_changed(db, following)
    db.commit()
    return {"project": project.as_dict(), "stack": stack.describe_stack(db, project)}


class CredentialIn(BaseModel):
    provider: str
    secret: Annotated[str, Field(min_length=1)] | dict[str, Any]  # an object only for "connector"
    name: str = "default"
    meta: dict = {}
    replace: bool = False  # a connector credential: replace the one of this name instead of refusing


@router.get("/credentials")
def list_credentials(p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[CredentialRow]:
    rows = db.scalars(select(Credential).where(Credential.project_id == p.project_id, Credential.provider.in_(tuple(CREDENTIAL_PROVIDERS))).order_by(Credential.provider)).all()
    return [c.as_dict() for c in rows]


def connector_key_taken(name: str) -> HTTPException:
    return HTTPException(409, f"A connector credential named '{name}' already exists. Pick another name, or replace it.")


def add_connector_credential(db: Session, project_id: int, name: str, secret: str | dict[str, Any], replace: bool = False) -> Credential:
    """A JSON object of text values, added to the session and not committed. The hint and every refusal name keys at
    most, never a value."""
    try:  # the key's own name is stored as text too
        name.encode()
    except UnicodeEncodeError:
        raise HTTPException(422, "name: not valid text") from None
    if "\x00" in name:
        raise HTTPException(422, "name: not valid text")
    try:
        values = json.loads(secret) if isinstance(secret, str) else secret
    except (ValueError, RecursionError):
        values = None
    if not isinstance(values, dict) or not values or not all(k and isinstance(v, str) for k, v in values.items()):
        raise HTTPException(422, 'secret: a connector credential is a JSON object of text values, for example {"dsn": "..."}')
    try:  # the key names are stored as text: Postgres takes no NUL, and a lone surrogate is not UTF-8
        "".join(values).encode()
    except UnicodeEncodeError:
        raise HTTPException(422, "secret: a key name is not valid text") from None
    if any("\x00" in k for k in values):
        raise HTTPException(422, "secret: a key name is not valid text")
    try:
        cred = upsert_credential(db, project_id, "connector", json.dumps(values), name=name, create_only=not replace)
    except CredentialTaken:
        raise connector_key_taken(name) from None
    hint = ", ".join(sorted(values))
    cred.hint = hint if len(hint) <= 40 else f"{hint[:39]}…"
    return cred


def _save_connector_credential(db: Session, p: Principal, name: str, secret: str | dict[str, Any], replace: bool = False) -> CredentialRow:
    before = _existing_credential(db, p.project_id, "connector", name) if "\x00" not in name else None
    cred = add_connector_credential(db, p.project_id, name, secret, replace)
    try:
        db.flush()
        _record_credential(db, p, cred, before)
        db.commit()  # two creates of one name at once: the unique constraint lets one in
    except IntegrityError:
        db.rollback()
        raise connector_key_taken(name) from None
    return cred.as_dict()


@router.post("/credentials")
def save_credential(body: CredentialIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> CredentialRow:
    if body.provider not in CREDENTIAL_PROVIDERS:
        raise HTTPException(422, f"Unknown provider '{body.provider}'")
    if body.provider == "connector":
        return _save_connector_credential(db, p, body.name or "default", body.secret, body.replace)
    if not isinstance(body.secret, str):
        raise HTTPException(422, "secret must be text")
    if body.provider == "custom_openai" and not body.meta.get("base_url"):
        raise HTTPException(422, "An OpenAI-compatible endpoint needs a base_url")
    meta = dict(body.meta)
    if body.provider == "koreai":
        # the host is typed by a person and called from the server: https only, public addresses only
        try:
            meta["host"] = koreai_api.normalize_host(str(meta.get("host") or ""))
            netguard.check(meta["host"])
        except (ValueError, netguard.UnsafeURL) as exc:
            raise HTTPException(422, f"host: {exc}") from exc
        meta["project_id"] = str(meta.get("project_id") or "").strip()
    if body.provider == "sarvam_agents":
        for key, label in (("org_id", "organization id"), ("workspace_id", "workspace id")):
            value = str(meta.get(key) or "").strip()
            if not _SARVAM_ID.match(value):
                raise HTTPException(422, f"{key}: the Sarvam {label} is required (letters, digits, '-', '_' or '.', as the dashboard shows it)")
            meta[key] = value
        app_id = str(meta.get("app_id") or "").strip()
        if app_id and not _SARVAM_ID.match(app_id):
            raise HTTPException(422, "app_id: the Sarvam agent id may only contain letters, digits, '-', '_' or '.'")
        meta["app_id"] = app_id
    if body.provider == "vertex_ai":
        try:
            account = vertex_auth.service_account(body.secret, meta)
            vertex_auth.check_urls(account)
        except vertex_auth.VertexAuthError as exc:
            raise HTTPException(422, str(exc)) from None
        meta = {"project_id": account.project_id, "location": account.location, "endpoint_base": account.endpoint_base,
                "model": str(meta.get("model") or "").strip()}
        meta = {k: v for k, v in meta.items() if v}
    if meta.get("base_url"):
        try:
            netguard.check(str(meta["base_url"]), https_unless_private=True)  # a model address: the key goes there
        except netguard.UnsafeURL as exc:
            raise HTTPException(422, f"base_url: {exc}") from exc
    judged_by = None
    if body.provider in LLM_PROVIDERS:  # a model key can change which model judges
        db.get(Project, p.project_id, with_for_update={"key_share": True}, populate_existing=True)  # one change at a time
        judged_by = score_store.judges(db, p.project_id)
    before = _existing_credential(db, p.project_id, body.provider, body.name or "default")
    cred = upsert_credential(db, p.project_id, body.provider, body.secret.strip(), name=body.name or "default", meta=meta)
    if judged_by is not None:
        score_store.key_changed(db, judged_by)
    db.flush()
    _record_credential(db, p, cred, before)
    db.commit()
    return cred.as_dict()


@router.delete("/credentials/{cred_id}")
def delete_credential(cred_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    owned(db, Credential, cred_id, p)
    # the project first, as whoever adds a row that names both, or deletes the demo. key_share: those who only add rows need not wait
    project = db.get(Project, p.project_id, with_for_update={"key_share": True}, populate_existing=True)  # its settings are written back whole
    cred = db.scalars(select(Credential).where(Credential.id == cred_id).with_for_update()).one_or_none()  # a source made meanwhile waits
    if cred is None or project is None:  # deleted by another request while this one waited for the lock
        raise HTTPException(404, f"Credential {cred_id} not found")
    using = db.scalars(select(Source.name).where(Source.project_id == p.project_id, Source.credential_id == cred.id).order_by(Source.name)).all()
    if using:
        named = ", ".join(f"'{n}'" for n in using[:3]) + (f" and {len(using) - 3} more" if len(using) > 3 else "")
        raise HTTPException(409, f"'{cred.name}' is used by data sources {named}. Remove it there first.")
    others = db.scalar(select(func.count()).select_from(Credential).where(
        Credential.project_id == p.project_id, Credential.provider == cred.provider, Credential.id != cred.id))
    if cred.provider in REQUIRED_CREDENTIALS and not others:
        raise HTTPException(409, f"Every project needs a {CREDENTIAL_PROVIDERS[cred.provider].split(' (')[0]} key. Edit it to replace the key instead.")
    judged_by = score_store.judges(db, p.project_id) if cred.provider in LLM_PROVIDERS else None
    judge = (project.settings or {}).get("judge_llm") or {}
    if judge.get("credential_id") == cred.id:  # the judge's chosen key: back to the provider's oldest
        project.settings = {**project.settings, "judge_llm": {k: v for k, v in judge.items() if k != "credential_id"}}
        flag_modified(project, "settings")
    gone = _credential_state(cred)
    db.delete(cred)
    if judged_by is not None:
        score_store.key_changed(db, judged_by)
    sor_ledger.record(db, p, action="credential.delete", category=SorCategory.CONFIGURATION, entity_type="credential",
                      entity_id=cred_id, entity_name=gone["name"], summary=f"Deleted the {gone['provider']} key '{gone['name']}'", before=gone)
    db.commit()
    return {"ok": True}


def _provider_message(resp: httpx.Response, hide: str = "") -> str:
    """The provider's own error sentence, from a JSON error body only (never the raw body: whatever answered is echoed
    to the caller), shortened."""
    try:
        body = resp.json()
    except ValueError:
        return ""
    msg = ""
    if isinstance(body, list) and body:  # Vertex AI wraps some errors in a list
        body = body[0]
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or ""
        elif isinstance(err, str):
            msg = err
        msg = msg or body.get("message") or body.get("detail") or ""
    return vertex_auth.redact(msg.strip(), hide)[:200] if isinstance(msg, str) else ""


# A cheap model per LLM provider for Test when the judge does not use that provider.
TEST_MODELS = {
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-haiku-5-5",
    "openrouter": "openai/gpt-4.1-mini",
    "groq": "llama-3.1-8b-instant",
    "vertex_ai": "google/gemini-3.8-flash",
}
TEST_TIMEOUT = 10.0


def _test_model(db: Session, project: Project, cred: Credential, meta: dict[str, Any]) -> str:
    """The model Test asks: the judge's model when the judge uses this provider, else the key's own model, else a cheap
    one of the provider. Claude models only ever Sonnet or Haiku."""
    chosen, provider = stack._judge_provider(project, stack.available_providers(db, project.id))
    model = ""
    if provider == cred.provider:
        model = chosen.get("model") or meta.get("model") or DEFAULT_MODELS["judge"].get(cred.provider, "")
    model = model or meta.get("model") or TEST_MODELS.get(cred.provider, "")
    lowered = model.lower()
    if (cred.provider == "anthropic" or "claude" in lowered) and not ("sonnet" in lowered or "haiku" in lowered):
        model = TEST_MODELS.get(cred.provider, "") if cred.provider != "custom_openai" else ""
    return model


def _test_failed(resp: httpx.Response, model: str, provider: str, hide: str = "") -> str:
    """A failed test request as a sentence that names the cause. "The key works" only where the provider's answer
    shows it took the key (no credit, a model the key may not use); a 404/405 that does not name the model is a wrong
    address; otherwise what the provider answered."""
    message = _provider_message(resp, hide)
    status = resp.status_code
    answered = f"Provider answered {status}" + (f": {message}" if message else "")
    kind = model_errors.classify(message) if message else "other"
    if kind == "billing" or (kind == "other" and status == 402):
        return f"The key works but the account has no credit. Add credit with {stack.provider_label(provider)}, then test again. ({answered})"
    if kind == "model" and model:
        return f"The key works, but it cannot use the model {model}. Check the model under Settings → Models. ({answered})"
    if provider == "vertex_ai" and status in (403, 404):
        return (f"{answered}. Check the project ID, location and model, that the Vertex AI API is enabled, and that the "
                "service account has the Vertex AI User role.")
    if status in (404, 405):
        return f"{answered}. Check the key's base URL: that address did not answer like the provider's API, so the key was not checked."
    if kind == "rate_limit" or status == 429:
        return f"The provider is rate-limiting or busy right now, so the key could not be checked. Try again in a minute. ({answered})"
    return answered


class CredentialTest(TypedDict):
    ok: bool
    detail: str


async def try_key(provider: str, key: str, meta: dict[str, Any], model: str) -> CredentialTest:
    """One cheap request with this key, and what came of it."""
    token = ""  # vertex_ai, cartesia, deepgram: kept out of the answer
    try:
        # Every URL goes through netguard: a user-set base_url must not reach the server's own neighbours, nor
        # get the key over plain http unless it is private.
        # An LLM key is tried with one real 1-token request, so a key without credit or model access fails here and
        # not at scoring time; an endpoint with no model to ask only lists its models.
        if provider in ("openai", "openrouter", "groq", "custom_openai"):
            base = (meta.get("base_url") or OPENAI_COMPAT_BASE.get(provider, "")).rstrip("/")
            headers = {"Authorization": f"Bearer {key}"}
            if model:
                limit = "max_completion_tokens" if provider == "openai" else "max_tokens"
                resp = await netguard.request("POST", f"{base}/chat/completions", headers=headers, timeout=TEST_TIMEOUT, https_unless_private=True,
                                              json={"model": model, "messages": [{"role": "user", "content": "Hi"}], limit: 1})
            else:
                resp = await netguard.request("GET", f"{base}/models", headers=headers, timeout=TEST_TIMEOUT, https_unless_private=True)
        elif provider == "vertex_ai":
            account = vertex_auth.service_account(key, meta)
            retried = False
            while True:
                token = await vertex_auth.access_token(account)
                resp = await netguard.request("POST", f"{account.base_url}/chat/completions", headers={"Authorization": f"Bearer {token}"},
                                              timeout=TEST_TIMEOUT, https_unless_private=True,
                                              json={"model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1})
                if resp.status_code != 401:
                    break
                vertex_auth.forget(account, token)
                if retried:  # a refused token is replaced once
                    break
                retried = True
        elif provider == "anthropic":
            base = (meta.get("base_url") or "https://api.anthropic.com").rstrip("/")
            resp = await netguard.request("POST", f"{base}/v1/messages", headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                                          timeout=TEST_TIMEOUT, https_unless_private=True, json={"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "Hi"}]})
        elif provider == "elevenlabs":
            resp = await http().get(f"{elevenlabs_api.base()}/v1/models", headers={"xi-api-key": key})
        elif provider == "bolna":
            resp = await http().get(f"{bolna_api.base()}/v2/agent/all", headers={"Authorization": f"Bearer {key}"})
        elif provider == "vapi":
            resp = await http().get(f"{vapi_api.base()}/assistant?limit=1", headers={"Authorization": f"Bearer {key}"})
        elif provider == "cartesia":
            token = key  # kept out of the answer
            resp = await http().get("https://api.cartesia.ai/voices?limit=1", headers={"Authorization": f"Bearer {key}", "Cartesia-Version": CartesiaTTS.VERSION})
        elif provider == "deepgram":
            token = key
            resp = await http().get("https://api.deepgram.com/v1/auth/token", headers={"Authorization": f"Token {key}"})
        elif provider == "koreai":
            project = str(meta.get("project_id") or "").strip()
            if not project:
                return {"ok": False, "detail": "Not tested: add the Kore.ai project id to this key's details to test it (it is checked at the first sync otherwise)"}
            try:
                await koreai_api.KoreAIClient(key, meta.get("host")).ping(project)
            except koreai_api.KoreAIError as exc:
                return {"ok": False, "detail": str(exc)}
            return {"ok": True, "detail": "Key accepted: the project's sessions can be read"}
        elif provider == "sarvam_agents":
            app_id = str(meta.get("app_id") or "").strip()
            if not app_id:
                return {"ok": False, "detail": "Not tested: add a Sarvam agent id (app id) to this key's details to test it (it is checked at the first sync otherwise)"}
            try:
                await sarvam_api.SarvamClient(key, meta.get("org_id"), meta.get("workspace_id")).ping(app_id)
            except sarvam_api.SarvamError as exc:
                return {"ok": False, "detail": str(exc)}
            return {"ok": True, "detail": "Key accepted: the agent's conversations can be read"}
        else:
            return {"ok": False, "detail": "No test available for this provider"}
    except netguard.UnsafeURL as exc:
        return {"ok": False, "detail": f"Not tested: {exc}"}
    except vertex_auth.VertexAuthError as exc:
        return {"ok": False, "detail": str(exc)}
    except Exception as exc:
        return {"ok": False, "detail": f"Could not reach the provider ({type(exc).__name__})"}
    if resp.status_code < 300:
        return {"ok": True, "detail": f"Key accepted: {model} answered a 1-token test request" if model else "Key accepted"}
    return {"ok": False, "detail": _test_failed(resp, model, provider, token)}


@router.post("/credentials/{cred_id}/test")
async def test_credential(cred_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> CredentialTest:
    cred = owned(db, Credential, cred_id, p)
    if cred.provider == "connector":
        raise HTTPException(409, "Use Dry Run on the source.")
    secret = stack.get_secret(db, p.project_id, cred.provider, cred.id)
    if secret is None:  # deleted since the line above
        raise HTTPException(404, f"Credential {cred_id} not found")
    model = _test_model(db, p.project, cred, secret.meta) if cred.provider in LLM_PROVIDERS else ""
    return await try_key(cred.provider, secret.value, secret.meta, model)


class ApiKeyIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    scope: ApiKeyScope = ApiKeyScope.INGEST  # admin only when asked for


@router.get("/api-keys")
def list_api_keys(p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[ApiKeyRow]:
    return [k.as_dict() for k in db.scalars(select(ApiKey).where(ApiKey.project_id == p.project_id).order_by(ApiKey.id))]


class ApiKeyCreated(ApiKeyRow):
    key: str  # the secret, shown once


@router.post("/api-keys")
def create_api_key(body: ApiKeyIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> ApiKeyCreated:
    raw = new_token("cb_")
    key = ApiKey(project_id=p.project_id, name=body.name.strip(), prefix=raw[:7], key_hash=hash_token(raw), scope=body.scope)
    db.add(key)
    db.flush()
    sor_ledger.record(db, p, action="api_key.create", category=SorCategory.AUTH, entity_type="api_key", entity_id=key.id,
                      entity_name=key.name, summary=f"Created the {key.scope} API key '{key.name}'", after=key.as_dict())
    db.commit()
    return {**key.as_dict(), "key": raw}  # shown once


@router.delete("/api-keys/{key_id}")
def delete_api_key(key_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    key = owned(db, ApiKey, key_id, p)
    gone, name = key.as_dict(), key.name
    db.delete(key)
    sor_ledger.record(db, p, action="api_key.revoke", category=SorCategory.AUTH, entity_type="api_key", entity_id=key_id,
                      entity_name=name, summary=f"Revoked the API key '{name}'", before=gone)
    db.commit()
    return {"ok": True}
