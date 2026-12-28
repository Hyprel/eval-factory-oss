# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Drop-in ingestion endpoints.

Teams that already forward production calls to an observability endpoint of this shape can point the same request at
this server: same path, same body. Provider post-call webhooks are accepted too.

    POST /observability/v1/observe/            transcript_type: generic (the default) | vapi | retell | elevenlabs
    POST /observability/v1/vapi/observe/       Vapi server URL (end-of-call-report), ?agent_id=
"""
from __future__ import annotations

import json
from typing import Any, NotRequired, Optional, TypedDict

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import JsonValue
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.types import Message

from ..connectors.base import SourceConfig
from ..connectors.observe import observe_source
from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current, key_principal, sent_key, use_key
from ..enums import ApiKeyScope, CallStatus
from ..intake_body import json_object, read_body
from ..models import Agent
from ..raw_payloads import Original, keep
from ..services.ingest import AGENT_KEPT, fetch_recording, ingest_canonical
from ..transcript import has_speech
from . import intake_common

router = APIRouter(route_class=DeclaredRoute)
MAX_BODY = 5 * 1024 * 1024  # a recording is a link in it, and masking reads the whole body (intake_mask.py)


def _agent(db: Session, p: Principal, ref: Any) -> Optional[Agent]:
    """`agent` may be our agent id or the platform's own id (Vapi assistant id, ElevenLabs agent id)."""
    if ref in (None, ""):
        return None
    agents = db.scalars(select(Agent).where(Agent.project_id == p.project_id)).all()
    for a in agents:
        cfg = a.provider_config or {}
        if str(a.id) == str(ref) or str(ref) in {str(cfg.get(k)) for k in ("assistant_id", "agent_id", "external_id") if cfg.get(k)}:
            return a
    # An unknown reference (for example another tool's agent id) must not make a forwarder drop calls.
    return None


async def _body(request: Request) -> dict[str, Any]:
    raw = await read_body(request, MAX_BODY)
    if "application/json" in request.headers.get("content-type", ""):
        return json_object(raw, "a conversation")

    async def received() -> Message:
        return {"type": "http.request", "body": raw, "more_body": False}

    async with Request(request.scope, received).form() as form:  # request.form() itself would read without a limit or a deadline
        body: dict[str, Any] = {k: v for k, v in form.items() if isinstance(v, str)}
    for key in ("transcript_json", "metadata", "dynamic_variables"):
        if isinstance(body.get(key), str):
            try:
                body[key] = json.loads(body[key])
            except ValueError:
                pass
    return body


class Observed(TypedDict):
    id: int
    call_id: str
    status: CallStatus
    agent: Optional[int]
    warning: NotRequired[str]  # the call named an agent this project does not have, or one an Ingest key may not move it to


class VapiStored(TypedDict):
    id: int
    call_id: str


class VapiIgnored(TypedDict):
    ignored: JsonValue  # the message type that is not an end-of-call report, "empty call" or "deleted"


@router.post("/observability/v1/observe/", status_code=201)
@router.post("/observability/v1/observe", status_code=201, include_in_schema=False)
async def observe(request: Request, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Observed | JSONResponse:
    body = await _body(request)
    ref = body.get("agent") or body.get("agent_id")
    agent = _agent(db, p, ref)
    async with keep(p.project_id, observe_source(body), "observe", body, agent_id=agent.id if agent else None, db=db, by=p) as original:
        return _store_observed(db, p, original.body, agent, original)


def _store_observed(db: Session, p: Principal, body: dict[str, Any], agent: Optional[Agent], original: Original) -> Observed | JSONResponse:
    ref = body.get("agent") or body.get("agent_id")
    conv, rejection, _ = intake_common.parse("observe", original, SourceConfig(agent_id=agent.id if agent else None))
    if conv is None:
        assert rejection is not None
        return intake_common.refusal(db, rejection)
    result = ingest_canonical(db, p.project_id, conv, via="api", by=p, policy_version=original.policy_version)
    if (call := result.call) is None:
        assert result.rejection is not None
        original.rejected(result.rejection)
        return intake_common.refusal(db, result.rejection)
    db.commit()
    fetch_recording(call)
    original.add_ref(call.external_id)
    if result.rejection is None:
        original.stored()
    else:
        original.rejected(result.rejection)
    moved = agent is None or call.agent_id == agent.id  # an Ingest key does not move a conversation to another agent
    out: Observed = {"id": call.id, "call_id": call.external_id, "status": call.status, "agent": agent.id if agent and moved else None}
    if not moved:
        out["warning"] = AGENT_KEPT
    if ref not in (None, "") and agent is None:
        out["warning"] = f"No agent here matches '{ref}'; the call was stored without one. Use an agent id from this server, or the platform's assistant id."
    return out


def api_key_only(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),  # read by sent_key; named here for the API docs
    db: Session = Depends(get_db),
) -> Principal:
    """A project API key of either type, and nothing else. Cloudflare Access bypasses the Vapi webhook (cf_access.WEBHOOKS), so this key
    is the only thing standing between the internet and the route; a browser session cookie is not accepted here."""
    raw = sent_key(request)
    key = use_key(raw, tuple(ApiKeyScope)) if raw else None
    principal = key_principal(db, key.id) if key else None
    if principal is None:
        raise HTTPException(401, "Invalid API key" if raw else "Send a project API key in X-API-Key")
    return principal


@router.post("/observability/v1/vapi/observe/", status_code=201, responses={200: {"model": VapiIgnored}})
@router.post("/observability/v1/vapi/observe", status_code=201, responses={200: {"model": VapiIgnored}}, include_in_schema=False)
async def vapi_webhook(request: Request, response: Response, agent_id: Optional[str] = None, p: Principal = Depends(api_key_only),
                       db: Session = Depends(get_db)) -> VapiStored | JSONResponse:
    """Set this as the assistant's Server URL in Vapi, with X-API-Key: <project API key> as a header; only
    end-of-call reports are stored (201). Anything else is answered 200 with what was ignored."""
    raw = await read_body(request, MAX_BODY)
    body = json_object(raw, "a Vapi message")
    message = body.get("message") or body
    if not isinstance(message, dict):
        raise HTTPException(422, "Not a Vapi message")
    if message.get("type") != "end-of-call-report":
        response.status_code = 200
        return {"ignored": message.get("type")}  # pyright: ignore[reportReturnType]  # the 200 has its own declaration
    async with keep(p.project_id, "vapi", "vapi_report", raw, db=db, by=p) as original:
        return _store_report(db, p, agent_id, response, original)


def _store_report(db: Session, p: Principal, agent_id: Optional[str], response: Response, original: Original) -> VapiStored | JSONResponse:
    conv, rejection, _ = intake_common.parse("vapi_report", original, SourceConfig(environment="production"))
    if conv is None:
        assert rejection is not None
        return intake_common.refusal(db, rejection)
    if not has_speech(conv.record["transcript"]):
        response.status_code = 200
        original.not_stored("empty call")
        return {"ignored": "empty call"}  # pyright: ignore[reportReturnType]  # as above
    agent = _agent(db, p, agent_id or conv.record["metadata"]["assistant_id"])
    original.agent_id = agent.id if agent else None
    result = ingest_canonical(db, p.project_id, conv.model_copy(update={"agent_id": original.agent_id}), via="webhook", by=p,
                              policy_version=original.policy_version)
    if (row := result.call) is None:
        assert result.rejection is not None
        original.rejected(result.rejection)
        if result.rejection.reason_code == "deleted":  # a platform resends what it gets no 200 for
            db.rollback()
            response.status_code = 200
            return {"ignored": "deleted"}  # pyright: ignore[reportReturnType]  # as above
        return intake_common.refusal(db, result.rejection)
    db.commit()
    fetch_recording(row)
    if result.rejection is None:
        original.stored()
    else:
        original.rejected(result.rejection)
    return {"id": row.id, "call_id": row.external_id}
