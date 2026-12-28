# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Production calls: send them in, or pull them from the agent platform."""
from __future__ import annotations

import json
import secrets
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from typing import Any, Literal, NamedTuple, NotRequired, Optional, TypedDict

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, load_only

from ..services import conversations as conversation_store
from .. import (
    call_link,
    elevenlabs_import,
    platform_ids,
    recording_store,
    recordings,
    stack,
)
from ..connectors import registry
from ..connectors.base import ParsedConversation, SourceConfig
from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current, owned
from ..integrations import bolna, koreai, sarvam
from ..integrations.elevenlabs import (
    ElevenLabsClient,
)
from ..integrations.vapi import VapiClient
from ..intake_body import json_object, read_body
from ..models import BOLNA_HOOK_TOKEN, IS_BOLNA, Agent, CallLog, CallLogRow
from ..raw_payloads import Original, audio_stored, keep
from ..transcript import has_speech
from ..enums import CallStatus, ExternalIdSource, PayloadStatus
from . import calls_media, intake_common
from ..services import ingest as ingestion
from ..services import recording as recording_service
from ..services import scoring

router = APIRouter(route_class=DeclaredRoute)


class CallAdded(CallLogRow):
    has_recording: bool
    warning: NotRequired[str]


class CallSent(TypedDict):
    """What an Ingest key gets back: nothing that was stored before."""

    id: int
    external_id: str
    status: CallStatus
    has_recording: bool
    warning: NotRequired[str]


class SyncResult(TypedDict):
    imported: int
    ids: list[int]
    skipped_other_agent: int
    refreshed: NotRequired[int]  # ElevenLabs only: known conversations whose audio was fetched again


class BolnaHookAnswer(TypedDict):
    ok: Literal[True]
    stored: bool
    reason: NotRequired[str]
    id: NotRequired[int]


def _json_object(raw: str, field: str) -> dict[str, Any]:
    """A JSON object sent as a form field: empty when omitted, 422 when it is not an object."""
    if not (raw or "").strip():
        return {}
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(422, f"{field} must be a JSON object") from exc
    if not isinstance(value, dict):
        raise HTTPException(422, f"{field} must be a JSON object")
    return value


def _sent_transcript(raw: Optional[str]) -> Any:
    """The transcript form field as the connector reads it: a JSON array of turns, or plain `Speaker: text` lines."""
    text = (raw or "").strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except ValueError:
            return text
        if isinstance(parsed, list):
            return parsed
    return text


def _find_sent(db: Session, project_id: int, external_id: str, source: str = "") -> Optional[CallLog]:
    """`_find_call` for an Ingest key: only conversations sent through the intake API, and one answer for every other
    case, so that it says nothing about what is stored."""
    if not external_id:
        return None
    stmt = select(CallLog).where(CallLog.project_id == project_id, CallLog.external_id == external_id)
    if source:
        stmt = stmt.where(CallLog.source == source)
    rows = db.scalars(stmt.order_by(CallLog.id)).all()
    if not rows and not source:
        return None
    sent = [r for r in rows if ingestion.from_intake(db, r)]
    found = next((r for r in sent if r.source == "api"), sent[0] if len(sent) == 1 else None)
    if found is None:
        raise HTTPException(409, ingestion.INGEST_REFUSED)
    return found


def _find_call(db: Session, project_id: int, external_id: str, source: str = "") -> Optional[CallLog]:
    """The conversation an audio-only upload belongs to: the one with this external id, whatever its source (a Vapi,
    ElevenLabs, Bolna or OpenTelemetry call gets its recording attached instead of a second conversation).
    An uploaded ("api") one wins, as before; several from other sources need `source` to pick one (409). None when
    there is none (a new conversation is made), except that a `source` matching nothing is a 404."""
    if not external_id:
        return None
    stmt = select(CallLog).where(CallLog.project_id == project_id, CallLog.external_id == external_id)
    if source:
        stmt = stmt.where(CallLog.source == source)
    rows = db.scalars(stmt.order_by(CallLog.id)).all()
    if not rows:
        if source:
            raise HTTPException(404, f"No {source} conversation has the external id {external_id}")
        return None
    uploaded = [r for r in rows if r.source == "api"]
    if source or len(rows) == 1 or uploaded:
        return (uploaded or rows)[0]
    sources = ", ".join(sorted({r.source for r in rows}))
    raise HTTPException(409, f"Several conversations have the external id {external_id} ({sources}): send source to say which one gets the audio")


@router.post("/calls/add")
async def add_call(
    file: Optional[UploadFile] = File(None),
    transcript: Optional[str] = Form(None),
    agent_id: Optional[int] = Form(None),
    external_id: str = Form(""),
    duration_s: Optional[float] = Form(None),
    ended_reason: Optional[str] = Form(None),
    customer_number: Optional[str] = Form(None),
    metadata: Optional[str] = Form(None),
    dynamic_variables: Optional[str] = Form(None),
    started_at: Optional[datetime] = Form(None),
    evaluate: bool = Form(True),
    agent_channel: str = Form("auto"),
    source: str = Form(""),
    environment: str = Form(""),
    p: Principal = Depends(current),
    db: Session = Depends(get_db),
) -> CallAdded | CallSent | JSONResponse:
    """Add one conversation: a transcript, an audio file, or both.

    Turns and transcript text are what metrics read. An audio file on its own is stored and
    playable, but stays unscored until a transcript arrives with the same external_id.
    An audio file on its own with the external_id of a conversation from any source (Vapi, ElevenLabs, Bolna,
    OpenTelemetry ...) is attached to it, without scoring it again; `source` picks one when several share the id.
    For a stereo recording, `agent_channel` (auto, left or right) says which channel is the agent.

    With an Ingest key the answer holds only the id, external_id, status and has_recording. Such a key may send again
    what came through the intake API: a new transcript replaces the old one, but the agent and a recording already there
    stay (a warning says so), and any other conversation answers 409.
    """
    channel_choice = calls_media._agent_channel_choice(agent_channel)
    if agent_id:
        owned(db, Agent, agent_id, p)
    said = _sent_transcript(transcript)
    if not said and file is None:
        raise HTTPException(422, "Send a transcript, an audio file, or both")
    external_id = external_id.strip()
    if len(external_id) > 200:
        raise HTTPException(422, "external_id is longer than 200 characters")
    if "\x00" in external_id:
        raise HTTPException(422, "external_id has a NUL character")
    sent_fields: dict[str, Any] = {
        "external_id": external_id, "transcript": said, "duration_s": duration_s, "environment": environment, "ended_reason": ended_reason,
        "customer_number": customer_number, "started_at": started_at.isoformat() if started_at else None,
        "metadata": None if metadata is None else _json_object(metadata, "metadata"),
        "dynamic_variables": None if dynamic_variables is None else _json_object(dynamic_variables, "dynamic_variables"),
    }
    # masked and saved before anything is looked up or stored; the upload's file name is never kept
    form = {k: v for k, v in sent_fields.items() if v not in (None, "")}
    async with keep(p.project_id, "api", "calls_add", form, agent_id=agent_id or None, db=db, by=p) as original:
        conv, rejection, _ = intake_common.parse("calls_add", original, SourceConfig(agent_id=agent_id or None,
                                                                                    options={"generated_id": f"call-{uuid.uuid4()}"}))
        if conv is None:
            assert rejection is not None
            return intake_common.refusal(db, rejection)
        return await _add(db, p, conv, original, file, agent_id, evaluate, channel_choice, source.strip().lower())


def _write_added(db: Session, p: Principal, conv: ParsedConversation, original: Original, evaluate: bool) -> CallLog | JSONResponse:
    result = ingestion.ingest_canonical(db, p.project_id, conv, via="api", by=p, policy_version=original.policy_version,
                                        evaluate=evaluate and has_speech(conv.record["transcript"]))
    if result.rejection is not None:
        original.rejected(result.rejection)
    if result.call is None:
        assert result.rejection is not None
        return intake_common.refusal(db, result.rejection)
    return result.call


async def _add(db: Session, p: Principal, conv: ParsedConversation, original: Original, file: Optional[UploadFile], agent_id: Optional[int],
               evaluate: bool, channel_choice: str, source: str) -> CallAdded | CallSent | JSONResponse:
    turns = conv.record["transcript"]
    external_id = conv.external_id if conv.external_id_source == ExternalIdSource.PROVIDED else ""

    if p.intake_only and turns and external_id:
        ingestion.refuse_ingest_key(db, p.project_id, external_id)
    # read before the conversation is written: nothing waits while its advisory lock is held
    data = await file.read(recordings.MAX_BYTES + 1) if file is not None else b""
    new_uri = old_uri = extra_uri = ""
    chosen = None
    kept = []  # what an Ingest key asked for and does not get
    if file is not None:
        # stored before the conversation is written: its advisory lock must not be held across an await
        there = (ingestion._existing(db, p.project_id, "api", external_id, agent_id=agent_id) if turns
                 else (_find_sent if p.intake_only else _find_call)(db, p.project_id, external_id, source))
        if p.intake_only and there is not None and recording_service._has_recording(there):
            file = None
            kept.append(ingestion.RECORDING_KEPT)
        else:
            chosen = recording_service._stereo_choice(data, channel_choice)
            try:
                new_uri = await recording_store.put(p.project_id, there.id if there is not None else 0, data)
            except recordings.RecordingError as exc:
                raise HTTPException(422, str(exc)) from exc
            await audio_stored(original, new_uri)
    try:
        if turns:
            call = _write_added(db, p, conv, original, evaluate)
        else:
            found = (_find_sent if p.intake_only else _find_call)(db, p.project_id, external_id, source)
            call = _write_added(db, p, conv, original, evaluate) if found is None else found
            if found is not None and agent_id and agent_id != found.agent_id and not (p.intake_only and found.agent_id):
                before, found.agent_id = found.agent_id, agent_id
                call_link.agent_changed(db, found, before)
        if isinstance(call, JSONResponse):
            await recording_store.aremove(new_uri)
            return call
        if p.intake_only and agent_id and call.agent_id != agent_id:
            kept.append(ingestion.AGENT_KEPT)
        if p.intake_only and new_uri and recording_service._has_recording(call):  # one arrived while this was stored
            file, extra_uri, new_uri = None, new_uri, ""
            kept.append(ingestion.RECORDING_KEPT)
    except BaseException:
        db.rollback()  # the lock is let go before anything is awaited
        await recording_store.aremove(new_uri)
        raise
    try:  # from the new object to the commit: any failure removes the object
        if new_uri:
            old_uri = recording_service._lock_recording(db, call.id)
            if old_uri and p.intake_only:  # another upload or the platform's copy landed while this one was stored
                call.recording_path, extra_uri, new_uri, old_uri, file = old_uri, new_uri, "", "", None
                kept.append(ingestion.RECORDING_KEPT)
            else:
                call.recording_path = new_uri
        transcribing = file is not None and not has_speech(conversation_store.mirrored(call)) and recording_service._can_transcribe(db, p.project_id)
        if file is not None:  # a new recording: the old one's channel no longer applies; transcription sets it later
            recording_service._set_agent_channel(call, None if transcribing else chosen, "user")
            recording_service._set_recording_source(call, "upload")
        if transcribing:
            call.status, call.error = CallStatus.TRANSCRIBING, ""
        elif not turns and not has_speech(conversation_store.mirrored(call)):  # only a recording: a conversation waiting to be scored still is
            ingestion._settle(call, False)
    except BaseException:
        await recording_store.aremove(new_uri)
        raise
    await recording_service._commit_recording(db, call, new_uri, old_uri, extra_uri)
    if extra_uri:  # not removed above: until this request ends, its payload names it
        await recording_store.aremove(extra_uri)
    original.add_ref(call.external_id)
    if original.status != PayloadStatus.FAILED:  # part of it may have been refused
        original.stored()
    if transcribing:
        scoring._spawn(recording_service._transcribe_and_score(call.id, evaluate, recording_service.AGENT_CHANNELS[channel_choice]))
    warning = " ".join(kept)
    if not has_speech(conversation_store.mirrored(call)) and not transcribing and not kept:
        warning = "The audio was stored, but transcription is not set up (add a Deepgram or ElevenLabs key under Settings → Credentials) and there is no transcript to score. Send a transcript with the same external_id to score this conversation."
    if p.intake_only:
        sent: CallSent = {"id": call.id, "external_id": call.external_id, "status": call.status, "has_recording": recording_service._has_recording(call)}
        if warning:
            sent["warning"] = warning
        return sent
    added: CallAdded = {**call.as_dict(), "has_recording": recording_service._has_recording(call)}
    if warning:
        added["warning"] = warning
    return added


class SyncIn(BaseModel):
    agent_id: int
    limit: int = 25
    evaluate: bool = True


@router.post("/calls/sync")
async def sync(body: SyncIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SyncResult:
    """Pull recent finished calls for an agent from its platform."""
    agent = owned(db, Agent, body.agent_id, p)
    platform_ids.require_hosted(agent, "sync")
    cfg = agent.provider_config or {}
    # one platform call is imported once per project, whichever agent asks; the ones another agent has are counted (R2)
    known = dict(db.execute(select(CallLog.external_id, CallLog.agent_id).where(CallLog.project_id == p.project_id, CallLog.source == agent.provider)).all())
    # Without the platform id the list endpoints return every call on the account
    problem = platform_ids.sync_error(agent.provider, cfg)
    if problem:
        raise HTTPException(422, problem)
    pull = _PULLS.get(agent.provider)
    if pull is None:
        raise HTTPException(422, "Call sync is available for Vapi, ElevenLabs, Bolna, Kore.ai and Sarvam agents. Other platforms can POST a transcript or an audio file to /api/v1/calls/add.")
    try:
        pulled = await pull(db, agent, cfg, known, min(body.limit, 100))
    except stack.MissingCredential as exc:
        raise HTTPException(422, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        # 424, not 502: Cloudflare replaces a 502's body with its own page, hiding the platform's message
        raise HTTPException(424, str(exc)) from exc
    created = await _store_records(db, p.project_id, agent, pulled.records, body.evaluate)
    synced: SyncResult = {"imported": len(created), "ids": [c.id for c in created], "skipped_other_agent": pulled.other_agent}
    # ElevenLabs only: audio is fetched whatever has_audio said, and again for known calls without it
    if pulled.stale and (refreshed := await elevenlabs_import.refresh_known(db, p.project_id, pulled.stale)):
        synced["refreshed"] = len(refreshed)
    return synced


async def _store_records(db: Session, project_id: int, agent: Agent, records: list[Any], evaluate: bool) -> list[CallLog]:
    """Save each platform object, then parse it and store the conversations that have a transcript; those without one are saved too."""
    stored = []
    name = registry.SYNC.get(agent.provider, "")
    config = SourceConfig(agent_id=agent.id, environment="production")
    for raw in records:
        async with keep(project_id, agent.provider, name, raw, agent_id=agent.id, db=db) as original:
            try:
                conv, rejection, why = intake_common.parse(name, original, config)
            except Exception as exc:
                # 424, not 502: Cloudflare replaces a 502's body with its own page, hiding the platform's message
                raise HTTPException(424, str(exc)) from exc
            if rejection is not None:  # kept failed with its reason (parse noted it); the others still come in
                continue
            if conv is None or not has_speech(conv.record["transcript"]):
                original.not_stored(why or "no transcript")
                continue
            store = _STORES.get(agent.provider, _store_pulled)
            result = store(db, project_id, agent.id, conv, evaluate, original)
            if result.rejection is not None:
                original.rejected(result.rejection)
            if result.call is None:
                continue
            if result.rejection is None:
                original.stored()
            stored.append(result.call)
    return stored


def _store_pulled(db: Session, project_id: int, agent_id: int, conv: ParsedConversation, evaluate: bool, original: Original) -> ingestion.IngestResult:
    result = ingestion.ingest_canonical(db, project_id, conv.model_copy(update={"agent_id": agent_id}), via="sync", by=None,
                                        policy_version=original.policy_version, evaluate=evaluate)
    if result.call is None:
        db.rollback()
        return result
    db.commit()
    ingestion.fetch_recording(result.call)
    return result


def _store_elevenlabs(db: Session, project_id: int, agent_id: int, conv: ParsedConversation, evaluate: bool, original: Original) -> ingestion.IngestResult:
    return elevenlabs_import.store_synced(db, project_id, agent_id, conv, evaluate, via="sync", policy_version=original.policy_version)


_STORES = {"elevenlabs": _store_elevenlabs}


class _Pulled(NamedTuple):
    records: list[Any]  # the platform's own objects, parsed after each is saved
    other_agent: int = 0
    stale: Sequence[str] = ()  # known conversations to look at again


Pull = Callable[[Session, Agent, dict[str, Any], dict[str, Optional[int]], int], Awaitable[_Pulled]]


async def _pull_vapi(db: Session, agent: Agent, cfg: dict[str, Any], known: dict[str, Optional[int]], limit: int) -> _Pulled:
    client = VapiClient(stack.require_secret(db, agent.project_id, "vapi", agent.credential_id).value)
    records, other = [], 0
    for c in await client.list_calls(cfg.get("assistant_id"), limit=limit):
        if c.get("status") == "ended" and c.get("id") in known:
            other += known[c.get("id")] not in (None, agent.id)  # pyright: ignore[reportArgumentType]
        elif c.get("status") == "ended":
            records.append(c)
    return _Pulled(records, other)


async def _pull_elevenlabs(db: Session, agent: Agent, cfg: dict[str, Any], known: dict[str, Optional[int]], limit: int) -> _Pulled:
    client = ElevenLabsClient(stack.require_secret(db, agent.project_id, "elevenlabs", agent.credential_id).value)
    records, other, stale = [], 0, []
    for c in await client.list_conversations(cfg.get("agent_id"), limit=limit):
        cid = c.get("conversation_id")
        if c.get("status") != "done":
            continue
        if cid in known:
            other += known[cid] not in (None, agent.id)
            stale.append(cid)  # known: its audio may have been missing when it was synced
            continue
        records.append(await client.get_conversation(cid))  # pyright: ignore[reportArgumentType]
    return _Pulled(records, other, stale)


async def _pull_bolna(db: Session, agent: Agent, cfg: dict[str, Any], known: dict[str, Optional[int]], limit: int) -> _Pulled:
    client = bolna.BolnaClient(stack.require_secret(db, agent.project_id, "bolna", agent.credential_id).value)
    executions = await client.list_executions(cfg["agent_id"], limit=limit)
    return _Pulled([e for e in executions if bolna.is_final(e) and str(e.get("id")) not in known])


async def _pull_koreai(db: Session, agent: Agent, cfg: dict[str, Any], known: dict[str, Optional[int]], limit: int) -> _Pulled:
    secret = stack.require_secret(db, agent.project_id, "koreai", agent.credential_id)
    return _Pulled(*await _koreai_records(koreai.KoreAIClient(secret.value, secret.meta.get("host")), cfg, agent, known, limit))


async def _pull_sarvam(db: Session, agent: Agent, cfg: dict[str, Any], known: dict[str, Optional[int]], limit: int) -> _Pulled:
    secret = stack.require_secret(db, agent.project_id, "sarvam_agents", agent.credential_id)
    client = sarvam.SarvamClient(secret.value, secret.meta.get("org_id"), secret.meta.get("workspace_id"))  # pyright: ignore[reportArgumentType]
    return _Pulled(*await _sarvam_records(client, cfg, agent, known, limit))


_PULLS: dict[str, Pull] = {"vapi": _pull_vapi, "elevenlabs": _pull_elevenlabs, "bolna": _pull_bolna, "koreai": _pull_koreai,
                           "sarvam": _pull_sarvam}


async def _koreai_records(client: koreai.KoreAIClient, cfg: dict[str, Any], agent: Agent, known: dict[str, Optional[int]], limit: int) -> tuple[list[Any], int]:
    """The newest `limit` finished voice sessions of the agent's Kore.ai project that are not stored yet, as the platform's objects.
    A session another agent here already holds is counted, not imported. With `agent_name` set on the agent, only
    sessions where an agent of that name spoke are kept (the sessions list carries no agent name; messages do)."""
    project_id = str(cfg["project_id"])
    fresh: list[dict] = []
    other = 0
    for s in await client.list_sessions(project_id, environment=cfg.get("environment") or None):
        sid = str(s.get("id") or "")
        if not sid or not koreai.is_final(s):
            continue
        if sid in known:
            other += known[sid] not in (None, agent.id)
        else:
            fresh.append(s)
    fresh = fresh[:limit]
    by_session: dict[str, list[dict]] = {}
    for m in await client.list_messages(project_id, [str(s["id"]) for s in fresh]):
        by_session.setdefault(str(m.get("sessionId")), []).append(m)
    want = str(cfg.get("agent_name") or "").strip().lower()
    out = []
    for s in fresh:
        msgs = by_session.get(str(s["id"]), [])
        if want and want not in koreai.agent_names(msgs):
            continue
        out.append({"session": s, "messages": msgs})
    return out, other


async def _sarvam_records(client: sarvam.SarvamClient, cfg: dict[str, Any], agent: Agent, known: dict[str, Optional[int]], limit: int) -> tuple[list[Any], int]:
    """The newest `limit` finished interactions of the agent's Sarvam app that are not stored yet, as the platform's objects. One
    transcript request each. An interaction another agent here already holds is counted, not imported. Test calls
    (is_debug_call) are imported too, with the flag in their metadata."""
    app_id = str(cfg["app_id"])
    fresh: list[dict] = []
    other = 0
    for item in await client.list_interactions(app_id):
        if not sarvam.is_final(item):
            continue
        eid = sarvam.bare_id(item["interaction_id"])
        if eid in known:
            other += known[eid] not in (None, agent.id)
        else:
            fresh.append(item)
    out = []
    for item in fresh[:limit]:
        messages = await client.get_transcript(app_id, str(item["interaction_id"]))
        link = sarvam.recording_url(client.org_id, client.workspace_id, app_id, str(item["interaction_id"]))
        out.append({"interaction": item, "messages": messages, "recording_url": link})
    return out, other


# Bolna webhook


def _agent_for_hook(db: Session, token: str) -> Optional[Agent]:
    """The Bolna agent whose address this token is: found through ix_agents_bolna_webhook_token (the lowest id when
    copies share one), and only the columns the route reads are loaded."""
    if "\x00" in token:  # Postgres text cannot hold it, so no stored token has one
        return None
    found = select(Agent).options(load_only(Agent.id, Agent.project_id, Agent.provider_config)).where(IS_BOLNA, BOLNA_HOOK_TOKEN == token).order_by(Agent.id)
    for agent in db.scalars(found):
        if secrets.compare_digest(str(agent.provider_config["webhook_token"]).encode(), token.encode()):
            return agent
    return None


@router.post("/hooks/bolna/{token}")
async def bolna_webhook(token: str, request: Request, db: Session = Depends(get_db)) -> BolnaHookAnswer | JSONResponse:
    """Bolna posts the call here every time its status changes. The token in the address is the
    credential: it is random, belongs to one agent, and is shown only on that agent's page."""
    agent = _agent_for_hook(db, token)
    if agent is None:
        raise HTTPException(404, "Unknown webhook address")
    db.commit()  # nothing is pending: it gives the connection back while the body arrives (intake_body.py)
    raw = await read_body(request, 2 * 1024 * 1024)
    async with keep(agent.project_id, "bolna", "bolna_execution", raw, agent_id=agent.id, db=db) as original:
        return _store_execution(db, agent, original.body, original)


def _store_execution(db: Session, agent: Agent, raw: bytes, original: Original) -> BolnaHookAnswer | JSONResponse:
    execution = json_object(raw, "a Bolna execution")
    want = str((agent.provider_config or {}).get("agent_id") or "")
    if want and execution.get("agent_id") and str(execution["agent_id"]) != want:
        raise HTTPException(422, "This call belongs to a different Bolna agent")
    conv, rejection, why = intake_common.parse("bolna_execution", original, SourceConfig(agent_id=agent.id, environment="production"))
    if rejection is not None:  # a hook is answered 200 (contract §6.4), with why: Bolna shows the sender's log the answer
        db.rollback()
        return {"ok": True, "stored": False, "reason": rejection.reason_code}
    if conv is None:
        original.not_stored(why)
        return {"ok": True, "stored": False, "reason": why}  # "call still in progress": the final delivery follows
    if not has_speech(conv.record["transcript"]):
        original.not_stored("no conversation took place")
        return {"ok": True, "stored": False, "reason": "no conversation took place"}
    known = ingestion._existing(db, agent.project_id, "bolna", conv.external_id, agent_id=agent.id)
    if known is not None and known.agent_id not in (None, agent.id):
        # the token stands for one agent: it must not rewrite another one's conversation, or take it over
        return {"ok": True, "stored": False, "reason": "another agent here has this conversation"}
    # keyed on the execution id, so repeats overwrite
    result = ingestion.ingest_canonical(db, agent.project_id, conv, via="webhook", by=None, policy_version=original.policy_version)
    if result.rejection is not None:
        original.rejected(result.rejection)
    if (call := result.call) is None:
        assert result.rejection is not None
        db.rollback()
        return {"ok": True, "stored": False, "reason": result.rejection.reason_code}
    db.commit()
    ingestion.fetch_recording(call)
    if result.rejection is None:
        original.stored()
    return {"ok": True, "stored": True, "id": call.id}
