# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Sarvam Voice Agents webhook: a finished inbound call arrives by itself, no Sync needed.

A Sarvam webhook config belongs to a workspace, so the address belongs to a project: `POST /api/v1/hooks/sarvam/<token>`.
The token is random and made here. Sarvam makes the signing secret (`signing_secret`, shown once when the webhook config
is created) and the owner pastes it into Eval Factory. Both live in one `credentials` row (provider `sarvam_webhook`):
the secret encrypted like every key, the token in `meta`. That row is kept out of the credentials list and of
POST /credentials, so the token is only ever read through the admin-only GET below.

Only deliveries of a *stored* webhook config (`webhook_id` on the deployment) are signed; an inline `url` is not, and is
refused here with a message saying so. Headers (docs: voice-agents/api/deployments/webhooks/webhook-payload):
`Sarvam-Timestamp: <unix seconds>` and `Sarvam-Signature: sha256=<hex>`, hex = HMAC-SHA256(secret, f"{timestamp}.{raw body}").
A wrong, missing or older than 5 minutes signature is refused with 401. Conversations are stored through the same path
as Sync (`ingestion.ingest_canonical`, keyed on the interaction id), so a call that arrives both ways is one conversation.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Literal, NotRequired, Optional, TypedDict

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from .. import stack
from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current
from ..enums import CredentialSource
from ..connectors import registry
from ..connectors.base import SourceConfig
from ..intake_body import json_object, read_body, unix_seconds
from ..integrations import sarvam
from ..models import IS_SARVAM_HOOK, Agent, Credential
from ..piigate import MaskingQuarantinedError
from ..raw_payloads import Original, keep
from ..security import decrypt_secret, encrypt_secret
from ..services import ingest as ingestion
from ..transcript import has_speech
from . import intake_common
from .el_webhook import ElevenLabsHook as HookSettings
from .el_webhook import SecretIn, row_for_token

router = APIRouter(route_class=DeclaredRoute)

PROVIDER = "sarvam_webhook"  # the credentials row; not one of auth.CREDENTIAL_PROVIDERS, so never listed or posted
MAX_BODY = 2 * 1024 * 1024
TOLERANCE_S = 5 * 60
UNSIGNED = ("The delivery is not signed. Sarvam only signs deliveries of a stored webhook config: create one "
            "(Sarvam webhook configs API) and set its webhook_id on the deployment instead of an inline url.")


def sign(secret: str, body: bytes, at: Optional[int] = None) -> dict[str, str]:
    """The two headers Sarvam sends for `body` (tests and the owner's curl use it)."""
    t = int(time.time()) if at is None else at
    digest = hmac.new(secret.encode(), f"{t}.".encode() + body, hashlib.sha256).hexdigest()
    return {"Sarvam-Timestamp": str(t), "Sarvam-Signature": f"sha256={digest}"}


def signature_problem(secret: str, signature: Optional[str], timestamp: Optional[str], body: bytes, now: Optional[float] = None) -> str:
    """"" when the headers are a valid, fresh signature of `body` under `secret`; else what is wrong."""
    if not signature and not timestamp:
        return UNSIGNED
    if not signature or not timestamp:
        return "Missing Sarvam-Signature or Sarvam-Timestamp header"
    stamp = timestamp.strip()
    given = signature.strip()
    at = unix_seconds(stamp)
    if at is None or not given.lower().startswith("sha256=") or not given[7:]:
        return "Malformed Sarvam-Signature or Sarvam-Timestamp header"
    if abs((time.time() if now is None else now) - at) > TOLERANCE_S:
        return "The signature is older than 5 minutes"
    want = hmac.new(secret.encode(), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(want.encode(), given[7:].lower().encode()):
        return "Signature does not match"
    return ""


# the project's row


def _row(db: Session, project_id: int) -> Optional[Credential]:
    return db.scalars(select(Credential).where(Credential.project_id == project_id, Credential.provider == PROVIDER).order_by(Credential.id)).first()


def _ensure_row(db: Session, project_id: int) -> Credential:
    cred = _row(db, project_id)
    if cred is None:
        cred = Credential(project_id=project_id, provider=PROVIDER, name="default", secret_enc="", hint="", meta={}, source=CredentialSource.UI)
        db.add(cred)
    if not (cred.meta or {}).get("token"):
        cred.meta = {**(cred.meta or {}), "token": secrets.token_urlsafe(24)}
        flag_modified(cred, "meta")
    db.flush()
    return cred


def _view(cred: Credential) -> HookSettings:
    meta = cred.meta or {}
    token = str(meta.get("token") or "")
    out: HookSettings = {
        "secret_saved": bool(cred.secret_enc),
        "secret_hint": cred.hint if cred.secret_enc else "",
        "secret_saved_at": meta.get("secret_saved_at") if cred.secret_enc else None,
        "token_hint": ("…" + token[-4:]) if token else "",
    }
    if token:
        out["token"] = token
        out["path"] = f"/api/v1/hooks/sarvam/{token}"
    return out


@router.get("/integrations/sarvam-webhook")
def webhook_settings(p: Principal = Depends(current), db: Session = Depends(get_db)) -> HookSettings:
    """The project's Sarvam webhook: the address (made on first request), for a signed-in admin only (permissions.py). The
    signing secret is never returned, only whether and when it was saved."""
    cred = _ensure_row(db, p.project_id)
    db.commit()
    return _view(cred)


@router.put("/integrations/sarvam-webhook/secret")
def save_webhook_secret(body: SecretIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> HookSettings:
    value = body.secret.strip()
    if not value:
        raise HTTPException(422, "Paste the signing_secret Sarvam showed you")
    cred = _ensure_row(db, p.project_id)
    cred.secret_enc = encrypt_secret(value)
    cred.hint = "…" + value[-4:]
    cred.meta = {**(cred.meta or {}), "secret_saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    flag_modified(cred, "meta")
    db.commit()
    return _view(cred)


@router.post("/integrations/sarvam-webhook/token")
def regenerate_webhook_token(p: Principal = Depends(current), db: Session = Depends(get_db)) -> HookSettings:
    """A new address; the old one stops working at once. The secret is kept."""
    cred = _ensure_row(db, p.project_id)
    cred.meta = {**(cred.meta or {}), "token": secrets.token_urlsafe(24)}
    flag_modified(cred, "meta")
    db.commit()
    return _view(cred)


# the webhook


def _agent_for(db: Session, project_id: int, app_id: str) -> Optional[Agent]:
    for a in db.scalars(select(Agent).where(Agent.project_id == project_id, Agent.provider == "sarvam").order_by(Agent.id)):
        if str((a.provider_config or {}).get("app_id") or "") == app_id:
            return a
    return None


def _full_interaction_id(payload: dict[str, Any]) -> str:
    """The id the recordings endpoint wants (`<YYYYMMDD>/<id>`). A delivery that gives the bare id gets the date of its
    start (UTC) put in front: an assumption, because the docs do not say which time zone the prefix is in."""
    raw = str(payload.get("interaction_id") or "").strip()
    if "/" in raw:
        return raw
    start = sarvam._ts(payload.get("start_datetime"))
    return f"{start:%Y%m%d}/{raw}" if start and raw else ""


def _recording_link(db: Session, agent: Agent, payload: dict[str, Any]) -> str:
    secret = stack.get_secret(db, agent.project_id, "sarvam_agents", agent.credential_id)
    full = _full_interaction_id(payload)
    org, workspace = (secret.meta.get("org_id"), secret.meta.get("workspace_id")) if secret else (None, None)
    if not (full and org and workspace):
        return ""
    return sarvam.recording_url(str(org), str(workspace), str((agent.provider_config or {}).get("app_id")), full)


class SarvamStored(TypedDict):
    stored: Literal[True]
    id: int
    call_id: str
    duplicate: NotRequired[bool]  # it was already here: a retry, or Sync got there first


class SarvamNotStored(TypedDict):
    stored: Literal[False]
    reason: str


def _ok(body: SarvamStored | SarvamNotStored) -> JSONResponse:
    return JSONResponse(body, status_code=200)


@router.post("/hooks/sarvam/{token}")
async def sarvam_webhook(token: str, request: Request, db: Session = Depends(get_db)) -> SarvamStored | SarvamNotStored | JSONResponse:
    """Sarvam posts each finished inbound call here. The token in the address picks the project; the HMAC signature
    proves the sender. Answers 200 for everything that is not an error of ours, since a failing webhook is retried."""
    cred = row_for_token(db, token, IS_SARVAM_HOOK)
    if cred is None:
        raise HTTPException(404, "Unknown webhook address")
    db.commit()  # nothing is pending: it gives the connection back while the body arrives (intake_body.py)
    raw = await read_body(request, MAX_BODY)
    if not cred.secret_enc:
        raise HTTPException(401, "No Sarvam signing secret is saved for this project yet. Paste it under Conversations → Add conversations → Send by API → Sarvam webhook.")
    problem = signature_problem(decrypt_secret(cred.secret_enc), request.headers.get("sarvam-signature"), request.headers.get("sarvam-timestamp"), raw)
    if problem:
        raise HTTPException(401, problem)
    try:
        async with keep(cred.project_id, "sarvam", "sarvam_event", raw, db=db) as original:
            return _store_event(db, cred, original.body, original)
    except MaskingQuarantinedError:  # answered 200: a failing webhook is retried
        return _ok({"stored": False, "reason": "masking failed"})


def _store_event(db: Session, cred: Credential, raw: bytes, original: Original) -> JSONResponse:
    payload = json_object(raw, "a Sarvam interaction")
    if not payload.get("interaction_id") or not payload.get("app_id"):
        _, rejection, _ = intake_common.parse("sarvam_event", original, SourceConfig(environment="production"))
        assert rejection is not None
        return _ok({"stored": False, "reason": rejection.reason_code})
    app_id = str(payload["app_id"])
    agent = _agent_for(db, cred.project_id, app_id)
    if agent is None:
        original.not_stored(f"no agent linked to {app_id}")
        return _ok({"stored": False, "reason": f"no agent linked to {app_id}"})
    original.agent_id = agent.id
    config = SourceConfig(agent_id=agent.id, environment="production", options=registry.options(db, "sarvam_event", agent, payload))
    conv, rejection, _ = intake_common.parse("sarvam_event", original, config)
    if conv is None:
        assert rejection is not None
        db.rollback()
        return _ok({"stored": False, "reason": rejection.reason_code})
    external_id = conv.external_id
    if not has_speech(conv.record["transcript"]):
        original.not_stored("no conversation took place")
        return _ok({"stored": False, "reason": "no conversation took place"})
    known = ingestion._existing(db, cred.project_id, "sarvam", external_id, agent_id=agent.id)
    if known is not None and ingestion._scored_already(known):
        original.stored()
        return _ok({"stored": True, "id": known.id, "call_id": external_id, "duplicate": True})  # a retry, or Sync got there first
    # keyed on the interaction id, as Sync is
    result = ingestion.ingest_canonical(db, cred.project_id, conv, via="webhook", by=None, policy_version=original.policy_version)
    if result.rejection is not None:
        original.rejected(result.rejection)
    if (call := result.call) is None:
        assert result.rejection is not None
        db.rollback()
        return _ok({"stored": False, "reason": result.rejection.reason_code})
    db.commit()
    ingestion.fetch_recording(call)
    if result.rejection is None:
        original.stored()
    return _ok({"stored": True, "id": call.id, "call_id": external_id})
