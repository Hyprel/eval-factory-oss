# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ElevenLabs post-call webhook: finished conversations arrive by themselves, no Sync needed.

ElevenLabs sets one webhook per workspace (not per agent), so the address belongs to a project:
`POST /api/v1/hooks/elevenlabs/<token>`. The token is random and made here; ElevenLabs makes an HMAC secret and shows it
once, and the owner pastes it into Eval Factory. Both live in one `credentials` row (provider `elevenlabs_webhook`):
the secret encrypted like every key, the token in `meta`. That row is kept out of the credentials list and of
POST /credentials, so the token is only ever read through the admin-only GET below.

Every delivery carries `ElevenLabs-Signature: t=<unix seconds>,v0=<hex>`, hex = HMAC-SHA256(secret, f"{t}.{raw body}")
(the same check as ElevenLabs' own SDK: elevenlabs-python webhooks_custom.py). A wrong, missing or older than 30
minutes signature is refused with 401.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from datetime import datetime, timezone
from typing import NotRequired, Optional, TypedDict

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import ColumnElement, select
from sqlalchemy.orm import Session, load_only
from sqlalchemy.orm.attributes import flag_modified

from .. import elevenlabs_import
from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current
from ..connectors.base import SourceConfig
from ..intake_body import BodyTooLarge, json_object, read_body, unix_seconds
from ..models import CREDENTIAL_HOOK_TOKEN, IS_ELEVENLABS_HOOK, Agent, Credential
from ..piigate import MaskingQuarantinedError
from ..raw_payloads import Original, keep
from ..security import decrypt_secret, encrypt_secret
from ..services import ingest as ingestion
from ..transcript import has_speech
from ..enums import CredentialSource
from . import intake_common

router = APIRouter(route_class=DeclaredRoute)

PROVIDER = "elevenlabs_webhook"  # the credentials row; not one of auth.CREDENTIAL_PROVIDERS, so never listed or posted
MAX_BODY = 2 * 1024 * 1024
TOLERANCE_S = 30 * 60
_AUDIO_TYPE = re.compile(rb'"type"\s*:\s*"post_call_audio"')


def sign(secret: str, body: bytes, at: Optional[int] = None) -> str:
    """The header value ElevenLabs sends for `body` (tests and the owner's curl use it)."""
    t = int(time.time()) if at is None else at
    digest = hmac.new(secret.encode(), f"{t}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={t},v0={digest}"


def signature_problem(secret: str, header: Optional[str], body: bytes, now: Optional[float] = None) -> str:
    """"" when the header is a valid, fresh signature of `body` under `secret`; else what is wrong."""
    if not header:
        return "Missing ElevenLabs-Signature header"
    parts = dict(p.strip().split("=", 1) for p in header.split(",") if "=" in p)
    stamp, given = parts.get("t", ""), parts.get("v0", "")
    at = unix_seconds(stamp)
    if at is None or not given:
        return "Malformed ElevenLabs-Signature header"
    if abs((time.time() if now is None else now) - at) > TOLERANCE_S:
        return "The signature is older than 30 minutes"
    want = hmac.new(secret.encode(), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(want.encode(), given.encode()):
        return "Signature does not match"
    return ""


# the project's row


def _row(db: Session, project_id: int) -> Optional[Credential]:
    return db.scalars(select(Credential).where(Credential.project_id == project_id, Credential.provider == PROVIDER).order_by(Credential.id)).first()


def row_for_token(db: Session, token: str, is_hook: ColumnElement[bool]) -> Optional[Credential]:
    """The project's row for this token, among the rows `is_hook` picks (models.IS_ELEVENLABS_HOOK or IS_SARVAM_HOOK):
    found through that hook's token index (the lowest id when two rows share one), and only the columns the routes read
    are loaded."""
    if "\x00" in token:  # Postgres text cannot hold it, so no stored token has one
        return None
    found = select(Credential).options(load_only(Credential.id, Credential.project_id, Credential.secret_enc, Credential.meta)).where(is_hook, CREDENTIAL_HOOK_TOKEN == token).order_by(Credential.id)
    for cred in db.scalars(found):
        if secrets.compare_digest(str(cred.meta["token"]).encode(), token.encode()):
            return cred
    return None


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


class ElevenLabsHook(TypedDict):
    secret_saved: bool
    secret_hint: str
    secret_saved_at: Optional[str]
    token_hint: str
    token: NotRequired[str]  # once the project has a token
    path: NotRequired[str]


class HookStored(TypedDict):
    id: int
    call_id: str


class HookNotStored(TypedDict):
    """What the hook answers 200 when it keeps nothing: an event it ignores, a conversation with no agent or no turns."""

    ignored: NotRequired[str]
    stored: NotRequired[bool]
    reason: NotRequired[str]


def _view(cred: Credential) -> ElevenLabsHook:
    meta = cred.meta or {}
    token = str(meta.get("token") or "")
    out: ElevenLabsHook = {
        "secret_saved": bool(cred.secret_enc),
        "secret_hint": cred.hint if cred.secret_enc else "",
        "secret_saved_at": meta.get("secret_saved_at") if cred.secret_enc else None,
        "token_hint": ("…" + token[-4:]) if token else "",
    }
    if token:
        out["token"] = token
        out["path"] = f"/api/v1/hooks/elevenlabs/{token}"
    return out


@router.get("/integrations/elevenlabs-webhook")
def webhook_settings(p: Principal = Depends(current), db: Session = Depends(get_db)) -> ElevenLabsHook:
    """The project's ElevenLabs webhook: the address (made on first request), for a signed-in admin only (permissions.py).
    The HMAC secret is never returned, only whether and when it was saved."""
    cred = _ensure_row(db, p.project_id)
    db.commit()
    return _view(cred)


class SecretIn(BaseModel):
    secret: str = Field(min_length=1, max_length=500)


@router.put("/integrations/elevenlabs-webhook/secret")
def save_webhook_secret(body: SecretIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> ElevenLabsHook:
    value = body.secret.strip()
    if not value:
        raise HTTPException(422, "Paste the secret ElevenLabs showed you")
    cred = _ensure_row(db, p.project_id)
    cred.secret_enc = encrypt_secret(value)
    cred.hint = "…" + value[-4:]
    cred.meta = {**(cred.meta or {}), "secret_saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    flag_modified(cred, "meta")
    db.commit()
    return _view(cred)


@router.post("/integrations/elevenlabs-webhook/token")
def regenerate_webhook_token(p: Principal = Depends(current), db: Session = Depends(get_db)) -> ElevenLabsHook:
    """A new address; the old one stops working at once. The secret is kept."""
    cred = _ensure_row(db, p.project_id)
    cred.meta = {**(cred.meta or {}), "token": secrets.token_urlsafe(24)}
    flag_modified(cred, "meta")
    db.commit()
    return _view(cred)


# the webhook


def _is_audio(raw: bytes) -> bool:
    """A post_call_audio event: its audio is fetched separately, so it is not saved."""
    if _AUDIO_TYPE.search(raw[:1024]):
        return True
    try:
        event = json.loads(raw)
    except (ValueError, RecursionError):
        return False
    return isinstance(event, dict) and event.get("type") == "post_call_audio"


def _agent_for(db: Session, project_id: int, el_agent_id: str, preferred: Optional[int]) -> Optional[Agent]:
    rows = [a for a in db.scalars(select(Agent).where(Agent.project_id == project_id, Agent.provider == "elevenlabs").order_by(Agent.id))
            if str((a.provider_config or {}).get("agent_id") or "") == el_agent_id]
    for a in rows:
        if preferred is not None and a.id == preferred:
            return a
    return rows[0] if rows else None


@router.post("/hooks/elevenlabs/{token}", status_code=201, responses={200: {"model": HookNotStored}})
async def elevenlabs_webhook(token: str, request: Request, agent_id: Optional[int] = None, db: Session = Depends(get_db)) -> HookStored | JSONResponse:
    """ElevenLabs posts each finished conversation here (post-call webhook). The token in the address picks the
    project; the HMAC signature proves the sender. Answers 200 for everything that is not an error of ours, since
    ElevenLabs retries on errors and turns a webhook off after repeated failures."""
    cred = row_for_token(db, token, IS_ELEVENLABS_HOOK)
    if cred is None:
        raise HTTPException(404, "Unknown webhook address")
    db.commit()  # nothing is pending: it gives the connection back while the body arrives (intake_body.py)
    try:
        raw = await read_body(request, MAX_BODY)
    except BodyTooLarge as exc:
        if _AUDIO_TYPE.search(exc.head):  # a long audio event: nothing in it is kept, so it needs no signature
            return _ok({"ignored": "post_call_audio"})
        raise
    if not cred.secret_enc:
        raise HTTPException(401, "No ElevenLabs webhook secret is saved for this project yet. Paste it under Conversations → Add conversations → Send by API → ElevenLabs webhook.")
    problem = signature_problem(decrypt_secret(cred.secret_enc), request.headers.get("elevenlabs-signature"), raw)
    if problem:
        raise HTTPException(401, problem)
    try:
        async with keep(cred.project_id, "elevenlabs", "elevenlabs_event", raw, enabled=not _is_audio(raw), db=db) as original:
            return _store_event(db, cred, original.body, agent_id, original)
    except MaskingQuarantinedError:  # answered 200: ElevenLabs turns off a webhook that keeps failing
        return _ok({"stored": False, "reason": "masking failed"})


def _store_event(db: Session, cred: Credential, raw: bytes, agent_id: Optional[int], original: Original) -> HookStored | JSONResponse:
    event = json_object(raw, "an ElevenLabs event")
    kind = event.get("type")
    if kind != "post_call_transcription":
        original.not_stored(f"ignored: {kind}")
        return _ok({"ignored": str(kind)})
    data = event.get("data")
    if not isinstance(data, dict) or not data.get("conversation_id"):
        conv, rejection, _ = intake_common.parse("elevenlabs_event", original, SourceConfig(environment="production"))
        assert rejection is not None
        return _ok({"stored": False, "reason": rejection.reason_code})
    el_agent = str(data.get("agent_id") or "")
    agent = _agent_for(db, cred.project_id, el_agent, agent_id) if el_agent else None
    if agent is None:
        original.not_stored(f"no agent linked to {el_agent or 'an unknown agent'}")
        return _ok({"stored": False, "reason": f"no agent linked to {el_agent or 'an unknown agent'}"})
    original.agent_id = agent.id
    conv, rejection, _ = intake_common.parse("elevenlabs_event", original, SourceConfig(agent_id=agent.id, environment="production"))
    if conv is None:
        assert rejection is not None
        db.rollback()
        return _ok({"stored": False, "reason": rejection.reason_code})
    external_id = conv.external_id
    if not has_speech(conv.record["transcript"]):
        original.not_stored("no conversation took place")
        return _ok({"ignored": "post_call_transcription", "reason": "no conversation took place"})
    known = ingestion._existing(db, cred.project_id, "elevenlabs", external_id, agent_id=agent.id)
    if known is not None and (known.id in elevenlabs_import._in_flight or ingestion._scored_already(known)):
        original.stored()
        return {"id": known.id, "call_id": external_id}  # a retry, or Sync got there first: nothing to redo
    # the same path as Sync (audio, turn timings, scoring), keyed on the conversation id, so it never duplicates
    result = elevenlabs_import.store_synced(db, cred.project_id, agent.id, conv, True, via="webhook", policy_version=original.policy_version)
    if result.rejection is not None:
        original.rejected(result.rejection)
    if result.call is None:
        assert result.rejection is not None
        return _ok({"stored": False, "reason": result.rejection.reason_code})
    if result.rejection is None:
        original.stored()
    return {"id": result.call.id, "call_id": external_id}


def _ok(body: HookNotStored) -> JSONResponse:
    return JSONResponse(body, status_code=200)
