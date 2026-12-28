# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Raw provider payloads, from the frozen contract only: every delivery is saved before it is parsed, kept 30 days, never
holds a secret or a deleted conversation, and can be parsed again after a parser fix. Nothing reaches a provider, a bucket
or a model: platform clients are patched, scoring is recorded, and a folder under DATA_DIR stands in for the bucket."""
import ast
import asyncio
import gzip
import hashlib
import importlib
import inspect
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
from urllib.parse import quote

import pytest
from app.services import recording as recording_service
from app.services import scoring
from app import recordings
from app import elevenlabs_import, raw_payloads, recording_store, reparse
from app.config import settings
from app.db import engine, session_scope
from app.enums import ActivityKind, ActivityLevel, PayloadStatus
from app.integrations import bolna, koreai, sarvam
from app.integrations.elevenlabs import ElevenLabsClient
from app.integrations.vapi import VapiClient
from app.main import app
from app.models import Activity, CallLog, RawPayload
from app.connectors.registry import PLUGINS as FORMATS
from app.recordings import RecordingError
from app.routers import el_webhook, sarvam_webhook
from conftest import sign_in
from fastapi import HTTPException
from fastapi.testclient import TestClient
from google.api_core.exceptions import NotFound
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.resource.v1.resource_pb2 import Resource
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status
from sqlalchemy import func, inspect as sa_inspect, select, text, update

REMOVED = "[removed]"
EL_ID = "agent_01jxyz8k2m3n4p5q6r7s8t9v0w"
BOLNA_ID = "5a1f8a3e-1d0b-4c7e-9a43-0f6f3c1b2d4e"
VAPI_ID = "3f1c2a9e-1b2c-4d5e-8f90-123456789abc"
APP_ID = "agent-abc"
ORG, WORKSPACE, KORE_PROJECT = "org_1", "ws_1", "proj_abc123"
HMAC_SECRET = "wsec_" + "ab12" * 8 + "WXYZ"
SIGNING_SECRET = "whsec_" + "cd34" * 8 + "WXYZ"
BOOM = "the parser exploded, marker 0451"
BOLNA_TEXT = "assistant: Hello, how can I help?\nuser: My balance please."
T0 = (int(time.time()) - 3600) * 10**9
MS = 1_000_000
PROTO = "application/x-protobuf"
JSON = {"content-type": "application/json"}


def run(value):
    """The result of a contract function that may be a plain call or a coroutine."""
    if not inspect.isawaitable(value):
        return value

    async def wait():
        return await value

    return asyncio.run(wait())


def dumps(obj) -> bytes:
    return json.dumps(obj).encode()


def new_tag() -> str:
    return secrets.token_hex(4)


def until(check, what, seconds=8.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if got := check():
            return got
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def view(r) -> SimpleNamespace:
    return SimpleNamespace(
        id=r.id, project_id=r.project_id, agent_id=r.agent_id, source=r.source, format=str(r.format), refs=list(r.refs or []),
        status=str(r.status), note=r.note or "", sha256=r.sha256, size=r.size, uri=r.uri, received_at=r.received_at)


def originals(project_id=None, **where) -> list[SimpleNamespace]:
    with session_scope() as db:
        q = select(RawPayload).order_by(RawPayload.id)
        if project_id is not None:
            q = q.where(RawPayload.project_id == project_id)
        for column, value in where.items():
            q = q.where(getattr(RawPayload, column) == value)
        return [view(r) for r in db.scalars(q)]


def total_originals() -> int:
    with session_scope() as db:
        return db.scalar(select(func.count()).select_from(RawPayload))


def stored_bytes(row_id: int) -> bytes:
    with session_scope() as db:
        return run(raw_payloads.load(db.get(RawPayload, row_id)))


def object_path(uri: str) -> Path:
    path = Path(uri.removeprefix("file://"))
    return path if path.is_absolute() else settings.data_dir / path


def has_object(row) -> bool:
    return bool(row.uri) and object_path(row.uri).exists()


def conversations(project_id, source=None, external_id=None) -> list[SimpleNamespace]:
    with session_scope() as db:
        q = select(CallLog).where(CallLog.project_id == project_id).order_by(CallLog.id)
        if source:
            q = q.where(CallLog.source == source)
        if external_id:
            q = q.where(CallLog.external_id == external_id)
        return [SimpleNamespace(id=c.id, source=c.source, external_id=c.external_id, agent_id=c.agent_id, transcript=c.transcript, latency=c.latency,
                                meta=c.call_metadata, status=str(c.status), duration_s=c.duration_s) for c in db.scalars(q)]


def words(call) -> list[tuple[str, str]]:
    return [(t["role"], t["content"]) for t in call.transcript if t["role"] in ("agent", "caller")]


def error_rows(project_id) -> int:
    with session_scope() as db:
        return db.scalar(select(func.count()).select_from(Activity).where(
            Activity.project_id == project_id, Activity.kind == ActivityKind.LOG, Activity.level == ActivityLevel.ERROR))


def exactly_one_error_row(project_id) -> bool:
    until(lambda: error_rows(project_id), "the error row in the system log")
    time.sleep(0.6)
    return error_rows(project_id) == 1


def age(row_id: int, days: float) -> None:
    with session_scope() as db:
        db.execute(update(RawPayload).where(RawPayload.id == row_id).values(received_at=datetime.now(timezone.utc) - timedelta(days=days)))


def set_columns(row_id: int, **values) -> None:
    with session_scope() as db:
        db.execute(update(RawPayload).where(RawPayload.id == row_id).values(**values))


@contextmanager
def without_storage():
    """DATA_DIR/raw is a file, so no local write under it can succeed."""
    raw = settings.data_dir / settings.raw_payloads_prefix
    parked = None
    if raw.exists():
        parked = raw.with_name(f"{raw.name}.parked-{secrets.token_hex(3)}")
        raw.rename(parked)
    raw.write_text("this is a file, not a folder")
    try:
        yield
    finally:
        raw.unlink()
        if parked is not None:
            parked.rename(raw)


@contextmanager
def undeletable(row):
    folder = object_path(row.uri).parent
    folder.chmod(0o500)
    try:
        yield
    finally:
        folder.chmod(0o700)


needs_non_root = pytest.mark.skipif(os.geteuid() == 0, reason="root can delete from a read-only folder")


class Breaker:
    """Makes a parser raise (for the calls `when` accepts) in every module that holds a reference to it."""

    def __init__(self, module: str, name: str, error: Exception = RuntimeError(BOOM), when: Optional[Callable[..., bool]] = None):
        original = getattr(importlib.import_module(module), name)

        def broken(*args, **kwargs):
            if when is None or when(*args, **kwargs):
                raise error
            return original(*args, **kwargs)

        self.patch = pytest.MonkeyPatch()
        for mod in list(sys.modules.values()):
            if (getattr(mod, "__name__", "") or "").split(".")[0] == "app":
                for attr, value in list(vars(mod).items()):
                    if value is original:
                        self.patch.setattr(mod, attr, broken)

    def mend(self):
        self.patch.undo()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.mend()


class Rig:
    """A signed-in project with a webhook address and an agent for each platform. Every platform is stubbed."""

    def __init__(self, patch: pytest.MonkeyPatch, scored: list):
        self.patch, self.scored, self.agents = patch, scored, {}
        self.client = TestClient(app, raise_server_exceptions=False)
        self.client.__enter__()
        sign_in(self.client, f"Raw originals {secrets.token_hex(4)}")
        self.pid = self.client.get("/api/v1/auth/me").json()["project"]["id"]
        self.key = self.client.post("/api/v1/api-keys", json={"name": "raw"}).json()["key"]

    def close(self):
        self.client.__exit__(None, None, None)

    def agent_for(self, provider: str, config: dict) -> int:
        if provider not in self.agents:
            self.agents[provider] = self.agent(provider, config)
        return self.agents[provider]

    def agent(self, provider: str, config: dict) -> int:
        made = self.client.post("/api/v1/agents", json={"name": f"{provider} {secrets.token_hex(2)}", "provider": provider, "provider_config": config})
        assert made.status_code == 200, made.text
        return made.json()["id"]

    @cached_property
    def credentials(self) -> bool:
        for provider, meta in (("vapi", {}), ("bolna", {}), ("elevenlabs", {}), ("koreai", {}), ("sarvam_agents", {"org_id": ORG, "workspace_id": WORKSPACE})):
            assert self.client.post("/api/v1/credentials", json={"provider": provider, "secret": "sk_test", "meta": meta}).status_code == 200
        return True

    @cached_property
    def bolna_agent(self) -> int:
        return self.agent("bolna", {"agent_id": BOLNA_ID})

    @cached_property
    def bolna_path(self) -> str:
        return self.client.get(f"/api/v1/agents/{self.bolna_agent}/webhook").json()["path"]

    @cached_property
    def el_agent(self) -> int:
        return self.agent("elevenlabs", {"agent_id": EL_ID})

    @cached_property
    def el_path(self) -> str:
        self.el_agent
        path = self.client.get("/api/v1/integrations/elevenlabs-webhook").json()["path"]
        assert self.client.put("/api/v1/integrations/elevenlabs-webhook/secret", json={"secret": HMAC_SECRET}).status_code == 200
        return path

    @cached_property
    def sarvam_agent(self) -> int:
        return self.agent("sarvam", {"app_id": APP_ID})

    @cached_property
    def sarvam_path(self) -> str:
        self.sarvam_agent
        path = self.client.get("/api/v1/integrations/sarvam-webhook").json()["path"]
        assert self.client.put("/api/v1/integrations/sarvam-webhook/secret", json={"secret": SIGNING_SECRET}).status_code == 200
        return path

    def hook(self, kind: str, body: bytes, *, path: Optional[str] = None, secret: Optional[str] = None, headers="auto"):
        sent = dict(JSON)
        if kind == "bolna":
            url = path or self.bolna_path
        elif kind == "el":
            url = path or self.el_path
            signature = el_webhook.sign(secret or HMAC_SECRET, body) if headers == "auto" else headers
            if signature:
                sent["ElevenLabs-Signature"] = signature
        else:
            url = path or self.sarvam_path
            sent.update(sarvam_webhook.sign(secret or SIGNING_SECRET, body) if headers == "auto" else headers or {})
        return self.client.post(url, content=body, headers=sent)

    def sync(self, agent_id: int):
        self.credentials
        return self.client.post("/api/v1/calls/sync", json={"agent_id": agent_id, "evaluate": False})

    def settle(self):
        until(lambda: not elevenlabs_import._in_flight, "the background work")

    def rows(self, **where):
        return originals(self.pid, **where)

    def calls(self, source=None, external_id=None):
        return conversations(self.pid, source, external_id)


@dataclass
class Sent:
    resp: Any
    body: Any


def core(r):
    """The answer without the ids of what it stored."""
    if r.headers.get("content-type", "").startswith("application/json"):
        out = r.json()
        return {k: v for k, v in out.items() if k not in ("id", "ids", "call_id", "agent")} if isinstance(out, dict) else out
    return r.content


# what each platform sends


def bolna_body(tag, status="completed", transcript=BOLNA_TEXT, **extra) -> dict:
    return {"id": f"exec-{tag}", "agent_id": BOLNA_ID, "status": status, "transcript": transcript, **extra}


def el_conversation(tag, agent=EL_ID, turns=True, **turn_extra) -> dict:
    return {
        "conversation_id": f"conv_{tag}", "agent_id": agent, "status": "done", "has_audio": False,
        "metadata": {"call_duration_secs": 12, "start_time_unix_secs": 1765000000},
        "transcript": [
            {"role": "agent", "message": "Hello, this is Asha. How can I help?", "time_in_call_secs": 0, **turn_extra},
            {"role": "user", "message": "I lost my card.", "time_in_call_secs": 4},
        ] if turns else [],
    }


def el_event(conv, kind="post_call_transcription") -> bytes:
    return dumps({"type": kind, "event_timestamp": 1765000100, "data": conv})


def sarvam_payload(tag, app_id=APP_ID, turns=True, **extra) -> dict:
    return {"app_id": app_id, "app_version": 3, "deployment_id": "dep-9", "interaction_id": f"20261201/s{tag}", "user_phone_number": "+15550100",
            "agent_phone_number": "+15550199", "duration": 42.5, "final_agent_variables": {"city": "Pune"}, "output_agent_variables": {"intent": "card"},
            "start_datetime": "2026-12-01T10:00:00Z", "end_datetime": "2026-12-01T10:00:43Z",
            "interaction_transcript": [
                {"role": "agent", "en_text": "Hello, how can I help?", "indic_text": None},
                {"role": "user", "en_text": "I lost my card.", "indic_text": None},
            ] if turns else [], "metadata": {"ref": "x"}, **extra}


def vapi_messages() -> list[dict]:
    t0 = 1796700000000
    return [
        {"role": "system", "message": "You are a receptionist.", "time": t0, "secondsFromStart": 0},
        {"role": "bot", "message": "Hi, this is Ava.", "time": t0 + 500, "endTime": t0 + 2000, "secondsFromStart": 0.5, "duration": 1500},
        {"role": "user", "message": "I want to book a visit.", "time": t0 + 3000, "endTime": t0 + 5000, "secondsFromStart": 3.0, "duration": 2000},
        {"role": "bot", "message": "Sure, what day?", "time": t0 + 6200, "endTime": t0 + 7400, "secondsFromStart": 6.2, "duration": 1200},
    ]


def vapi_report(tag, messages=None, **message_extra) -> dict:
    return {"message": {
        "type": "end-of-call-report", "endedReason": "customer-ended-call", "startedAt": "2026-12-07T10:00:00.000Z", "endedAt": "2026-12-07T10:00:12.000Z",
        "call": {"id": f"vapi-{tag}", "assistantId": "asst_unknown", "type": "webCall"},
        "artifact": {"recordingUrl": "https://example.test/rec.wav", "messages": vapi_messages() if messages is None else messages}, **message_extra}}


def vapi_call(tag) -> dict:
    return {"id": f"vapi-{tag}", "status": "ended", "assistantId": VAPI_ID, "messages": [
        {"role": "bot", "message": "Hello, how can I help?", "secondsFromStart": 0.5}, {"role": "user", "message": "My balance please.", "secondsFromStart": 2.0}]}


def kore_session(tag) -> dict:
    return {"id": f"k{tag}", "channel": "voice", "channelType": "voice", "status": "completed", "containmentType": "contained", "channelUId": "+15550001111",
            "createdAt": "2026-12-01T10:00:00Z", "endedAt": "2026-12-01T10:02:05Z", "durationMs": 125000, "environment": "production"}


def kore_messages(tag) -> list[dict]:
    sid = f"k{tag}"
    return [
        {"id": f"{sid}-1", "sessionId": sid, "type": "outgoing", "role": "assistant", "content": "Thanks for calling.", "timestamp": "2026-12-01T10:00:02Z", "sequence": 1, "agentName": "Front desk"},
        {"id": f"{sid}-2", "sessionId": sid, "type": "incoming", "role": "user", "content": "I lost my card.", "timestamp": "2026-12-01T10:00:07Z", "sequence": 2, "agentName": None},
    ]


def sarvam_item(tag) -> dict:
    return {"interaction_id": f"20261201/s{tag}", "user_contact": "+15550001111", "duration_in_seconds": 125.5, "start_datetime": "2026-12-01T10:00:00+00:00",
            "end_datetime": "2026-12-01T10:02:05+00:00", "language_name": "Hindi", "channel_type": "phone", "channel_direction": "inbound", "is_debug_call": 0}


SARVAM_TURNS = [{"turn_id": 1, "role": "assistant", "content": "Namaste, kaise madad karun?", "language_name": "Hindi"},
                {"turn_id": 2, "role": "user", "content": "Mera card kho gaya.", "language_name": "Hindi"}]


def otlp_value(v) -> dict:
    return {"boolValue": v} if isinstance(v, bool) else {"intValue": str(v)} if isinstance(v, int) else {"stringValue": v}


def otlp_attrs(tag, extra=None) -> dict:
    return {"openinference.span.kind": "AGENT", "session.id": f"sess-{tag}", "input.value": "Where is my order A-17?", "output.value": "It shipped yesterday.", **(extra or {})}


def otlp_json_body(tag, extra=None) -> dict:
    span = {"traceId": tag * 4, "spanId": tag * 2, "parentSpanId": "", "name": "support_agent", "kind": 1, "startTimeUnixNano": str(T0),
            "endTimeUnixNano": str(T0 + 1800 * MS), "attributes": [{"key": k, "value": otlp_value(v)} for k, v in otlp_attrs(tag, extra).items()], "status": {"code": 1}}
    return {"resourceSpans": [{"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "raw-test"}}]}, "scopeSpans": [{"scope": {"name": "t"}, "spans": [span]}]}]}


def pb_value(v) -> AnyValue:
    return AnyValue(bool_value=v) if isinstance(v, bool) else AnyValue(int_value=v) if isinstance(v, int) else AnyValue(string_value=v)


def otlp_protobuf_body(tag, extra=None) -> bytes:
    span = Span(trace_id=bytes.fromhex(tag * 4), span_id=bytes.fromhex(tag * 2), name="support_agent", start_time_unix_nano=T0, end_time_unix_nano=T0 + 1800 * MS,
                attributes=[KeyValue(key=k, value=pb_value(v)) for k, v in otlp_attrs(tag, extra).items()], status=Status(code=Status.STATUS_CODE_OK))
    resource = Resource(attributes=[KeyValue(key="service.name", value=AnyValue(string_value="raw-test"))])
    return ExportTraceServiceRequest(resource_spans=[ResourceSpans(resource=resource, scope_spans=[ScopeSpans(spans=[span])])]).SerializeToString()


def send_otlp(rig, body: bytes, media: str, *, encoding="", key=None, client=None):
    headers = {"content-type": media, "X-API-Key": key or rig.key}
    if encoding:
        headers["content-encoding"] = encoding
    return (client or rig.client).post("/v1/traces", content=body, headers=headers)


# the deliveries


def d_bolna(**kw):
    def deliver(rig, tag):
        body = dumps(bolna_body(tag, **kw))
        return Sent(rig.hook("bolna", body), body)
    return deliver


def d_bolna_not_json(rig, tag):
    return Sent(rig.hook("bolna", b"this is not json"), b"this is not json")


def d_el(turns=True, agent=EL_ID, kind="post_call_transcription"):
    def deliver(rig, tag):
        body = el_event(el_conversation(tag, agent=agent, turns=turns), kind)
        return Sent(rig.hook("el", body), body)
    return deliver


def d_el_not_json(rig, tag):
    return Sent(rig.hook("el", b"this is not json"), b"this is not json")


def d_sarvam(**kw):
    def deliver(rig, tag):
        body = dumps(sarvam_payload(tag, **kw))
        return Sent(rig.hook("sarvam", body), body)
    return deliver


def d_sarvam_not_json(rig, tag):
    return Sent(rig.hook("sarvam", b"this is not json"), b"this is not json")


def d_vapi(messages=None):
    def deliver(rig, tag):
        body = dumps(vapi_report(tag, messages))
        return Sent(rig.client.post("/observability/v1/vapi/observe/", content=body, headers={**JSON, "X-API-Key": rig.key}), body)
    return deliver


def d_observe(kind="generic", with_id=True):
    def deliver(rig, tag):
        turns = vapi_messages() if kind == "vapi" else [{"role": "Main Agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 1.5},
                                                         {"role": "Testing Agent", "content": "My balance please.", "start_time": 2.0, "end_time": 3.0}]
        body = {"transcript_type": kind, "transcript_json": turns, "metadata": {"queue": "front-desk"}, **({"call_id": f"obs-{tag}"} if with_id else {})}
        return Sent(rig.client.post("/observability/v1/observe/", json=body), body)
    return deliver


def d_otlp_json(encoding=""):
    def deliver(rig, tag):
        body = dumps(otlp_json_body(tag))
        return Sent(send_otlp(rig, gzip.compress(body) if encoding else body, "application/json", encoding=encoding), body)
    return deliver


def d_otlp_protobuf(rig, tag):
    body = otlp_protobuf_body(tag)
    return Sent(send_otlp(rig, body, PROTO), body)


def sync_vapi(rig, tag):
    call = vapi_call(tag)

    async def list_calls(self, assistant_id=None, created_after=None, limit=50):
        return [call]

    rig.patch.setattr(VapiClient, "list_calls", list_calls)
    return Sent(rig.sync(rig.agent_for("vapi", {"assistant_id": VAPI_ID})), call)


def sync_elevenlabs(rig, tag):
    conv = el_conversation(tag)

    async def list_conversations(self, agent_id=None, limit=50, *args, **kwargs):
        return [{"conversation_id": conv["conversation_id"], "status": "done"}]

    async def get_conversation(self, cid):
        return conv

    rig.patch.setattr(ElevenLabsClient, "list_conversations", list_conversations)
    rig.patch.setattr(ElevenLabsClient, "get_conversation", get_conversation)
    return Sent(rig.sync(rig.el_agent), conv)


def sync_bolna(rig, tag):
    execution = bolna_body(tag)
    execution.pop("agent_id")

    async def list_executions(self, agent_id, limit=50, days=28):
        return [execution]

    rig.patch.setattr(bolna.BolnaClient, "list_executions", list_executions)
    return Sent(rig.sync(rig.bolna_agent), execution)


def sync_koreai(rig, tag):
    session, messages = kore_session(tag), kore_messages(tag)

    async def list_sessions(self, project_id, days=30, environment=None):
        return [session]

    async def list_messages(self, project_id, session_ids):
        return messages

    rig.patch.setattr(koreai.KoreAIClient, "list_sessions", list_sessions)
    rig.patch.setattr(koreai.KoreAIClient, "list_messages", list_messages)
    return Sent(rig.sync(rig.agent_for("koreai", {"project_id": KORE_PROJECT})), {"session": session, "messages": messages})


def sync_sarvam(rig, tag):
    item = sarvam_item(tag)

    async def list_interactions(self, app_id, days=30):
        return [item]

    async def get_transcript(self, app_id, interaction_id):
        return SARVAM_TURNS

    rig.patch.setattr(sarvam.SarvamClient, "list_interactions", list_interactions)
    rig.patch.setattr(sarvam.SarvamClient, "get_transcript", get_transcript)
    url = f"{sarvam.BASE}/{ORG}/{WORKSPACE}/{APP_ID}/recordings/{quote(item['interaction_id'], safe='')}"
    return Sent(rig.sync(rig.sarvam_agent), {"interaction": item, "messages": SARVAM_TURNS, "recording_url": url})


@dataclass(frozen=True)
class Case:
    id: str
    source: str
    format: str
    status: str
    deliver: Callable
    answer: tuple
    refs: Callable
    conv: Optional[tuple] = None
    parser: Optional[tuple] = None
    raised: Optional[tuple] = None


def ext(prefix):
    return lambda tag, r=None: [f"{prefix}{tag}"]


INTERNAL_ERROR = (500, b"Internal Server Error")
SYNC_OK = (200, {"imported": 1, "skipped_other_agent": 0})
SYNC_RAISED = (424, {"detail": BOOM})
NO_CONVERSATION = "no conversation took place"
TRACE = lambda tag, r=None: [tag * 4]  # noqa: E731

STORED = [
    Case("bolna", "bolna", "bolna_execution", "stored", d_bolna(), (200, {"ok": True, "stored": True}), ext("exec-"), ("bolna", lambda t: f"exec-{t}"),
         ("app.integrations.bolna", "execution_to_record"), INTERNAL_ERROR),
    Case("elevenlabs", "elevenlabs", "elevenlabs_event", "stored", d_el(), (201, {}), ext("conv_"), ("elevenlabs", lambda t: f"conv_{t}"),
         ("app.integrations.elevenlabs", "conversation_to_record"), INTERNAL_ERROR),
    Case("sarvam", "sarvam", "sarvam_event", "stored", d_sarvam(), (200, {"stored": True}), ext("s"), ("sarvam", lambda t: f"s{t}"),
         ("app.integrations.sarvam", "webhook_to_record"), INTERNAL_ERROR),
    Case("vapi", "vapi", "vapi_report", "stored", d_vapi(), (201, {}), ext("vapi-"), ("vapi", lambda t: f"vapi-{t}"),
         ("app.integrations.vapi", "call_to_record"), INTERNAL_ERROR),
    Case("observe", "api", "observe", "stored", d_observe(), (201, {"status": "received"}), ext("obs-"), ("api", lambda t: f"obs-{t}")),
    Case("observe vapi", "vapi", "observe", "stored", d_observe("vapi"), (201, {"status": "received"}), ext("obs-"), ("vapi", lambda t: f"obs-{t}"),
         ("app.integrations.vapi", "messages_to_transcript"), INTERNAL_ERROR),
    Case("otlp json", "otel", "otlp_traces_json", "stored", d_otlp_json(), (200, {"partialSuccess": {}}), TRACE, ("otel", lambda t: f"sess-{t}")),
    Case("otlp json gzip", "otel", "otlp_traces_json", "stored", d_otlp_json("gzip"), (200, {"partialSuccess": {}}), TRACE, ("otel", lambda t: f"sess-{t}")),
    Case("otlp protobuf", "otel", "otlp_traces_protobuf", "stored", d_otlp_protobuf, (200, b""), TRACE, ("otel", lambda t: f"sess-{t}")),
    Case("sync vapi", "vapi", "vapi_call", "stored", sync_vapi, SYNC_OK, ext("vapi-"), ("vapi", lambda t: f"vapi-{t}"), ("app.integrations.vapi", "call_to_record"), SYNC_RAISED),
    Case("sync elevenlabs", "elevenlabs", "elevenlabs_conversation", "stored", sync_elevenlabs, SYNC_OK, ext("conv_"), ("elevenlabs", lambda t: f"conv_{t}"),
         ("app.integrations.elevenlabs", "conversation_to_record"), SYNC_RAISED),
    Case("sync bolna", "bolna", "bolna_execution", "stored", sync_bolna, SYNC_OK, ext("exec-"), ("bolna", lambda t: f"exec-{t}"),
         ("app.integrations.bolna", "execution_to_record"), SYNC_RAISED),
    Case("sync koreai", "koreai", "koreai_session", "stored", sync_koreai, SYNC_OK, ext("k"), ("koreai", lambda t: f"k{t}"),
         ("app.integrations.koreai", "session_to_record"), SYNC_RAISED),
    Case("sync sarvam", "sarvam", "sarvam_interaction", "stored", sync_sarvam, SYNC_OK, ext("s"), ("sarvam", lambda t: f"s{t}"),
         ("app.integrations.sarvam", "interaction_to_record"), SYNC_RAISED),
]
BY_ID = {c.id: c for c in STORED}
NOT_JSON = (400, {"detail": "The body is not JSON"})
NOT_STORED = [
    Case("bolna in progress", "bolna", "bolna_execution", "not_stored", d_bolna(status="in-progress"), (200, {"ok": True, "stored": False, "reason": "call still in progress"}), ext("exec-")),
    Case("bolna no transcript", "bolna", "bolna_execution", "not_stored", d_bolna(transcript=""), (200, {"ok": True, "stored": False, "reason": NO_CONVERSATION}), ext("exec-")),
    Case("elevenlabs unknown agent", "elevenlabs", "elevenlabs_event", "not_stored", d_el(agent="agent_other"), (200, {"stored": False, "reason": "no agent linked to agent_other"}), ext("conv_")),
    Case("elevenlabs no transcript", "elevenlabs", "elevenlabs_event", "not_stored", d_el(turns=False), (200, {"ignored": "post_call_transcription", "reason": NO_CONVERSATION}), ext("conv_")),
    Case("elevenlabs other event", "elevenlabs", "elevenlabs_event", "not_stored", d_el(kind="call_initiation_failure"), (200, {"ignored": "call_initiation_failure"}), ext("conv_")),
    Case("sarvam unknown agent", "sarvam", "sarvam_event", "not_stored", d_sarvam(app_id="agent-other"), (200, {"stored": False, "reason": "no agent linked to agent-other"}), ext("s")),
    Case("sarvam no transcript", "sarvam", "sarvam_event", "not_stored", d_sarvam(turns=False), (200, {"stored": False, "reason": NO_CONVERSATION}), ext("s")),
    Case("vapi empty call", "vapi", "vapi_report", "not_stored", d_vapi(messages=[]), (200, {"ignored": "empty call"}), ext("vapi-")),
]
FAILED = [
    Case("bolna not json", "bolna", "bolna_execution", "failed", d_bolna_not_json, NOT_JSON, lambda t, r=None: []),
    Case("elevenlabs not json", "elevenlabs", "elevenlabs_event", "failed", d_el_not_json, NOT_JSON, lambda t, r=None: []),
    Case("sarvam not json", "sarvam", "sarvam_event", "failed", d_sarvam_not_json, NOT_JSON, lambda t, r=None: []),
]
KEPT = STORED + NOT_STORED + FAILED
WEBHOOKS = [c for c in KEPT if not c.id.startswith("sync")]
PARSED = [c for c in STORED if c.parser]
NOTHING_KEPT = [
    ("vapi status update", lambda rig: rig.client.post("/observability/v1/vapi/observe/", json={"message": {"type": "status-update"}}, headers={"X-API-Key": rig.key}), (200, {"ignored": "status-update"})),
    ("elevenlabs audio", lambda rig: rig.hook("el", dumps({"type": "post_call_audio", "event_timestamp": 1765000100, "data": {"conversation_id": "conv_audio", "full_audio": "AAAA"}})), (200, {"ignored": "post_call_audio"})),
    ("elevenlabs audio over the size limit", lambda rig: rig.client.post(rig.el_path, content=b'{"type": "post_call_audio", "data": {"full_audio": "' + b"A" * (3 * 1024 * 1024) + b'"}}', headers=JSON),
     (200, {"ignored": "post_call_audio"})),
]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Scoring and recording fetches are recorded, never run; ElevenLabs has no audio; no platform is called."""
    scored: list = []

    async def score(call_id):
        scored.append(call_id)

    async def evaluated(*args, **kwargs):
        scored.append(("evaluate_call", args))

    async def no_audio(url, headers=None):
        raise RecordingError("no audio in tests")

    replaced = {scoring._spawn_eval: scored.append, scoring._score_and_alert: score, scoring.evaluate_call: evaluated}
    monkeypatch.setattr(recording_service, "_spawn_recording_fetch", lambda call_id: None)
    monkeypatch.setattr(recordings, "download", no_audio)
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    monkeypatch.setattr(elevenlabs_import, "_in_flight", set())
    monkeypatch.setattr(ElevenLabsClient, "get_conversation", lambda self, cid: (_ for _ in ()).throw(AssertionError("network")))
    for module in list(sys.modules.values()):  # whoever imported a scoring entry point by name, scoring is recorded there too
        if (getattr(module, "__name__", "") or "").split(".")[0] == "app":
            for attr, value in list(vars(module).items()):
                if inspect.isfunction(value) and value in replaced:
                    monkeypatch.setattr(module, attr, replaced[value])
    monkeypatch.setattr(scoring, "_score_and_alert", score)
    return scored


@pytest.fixture()
def make_rig(offline, monkeypatch):
    rigs: list[Rig] = []

    def make() -> Rig:
        rigs.append(Rig(monkeypatch, offline))
        return rigs[-1]

    yield make
    for r in rigs:
        r.close()


@pytest.fixture()
def rig(make_rig):
    return make_rig()


def check_body(expected, row):
    got = stored_bytes(row.id)
    if isinstance(expected, bytes):
        assert got == expected
    else:
        assert json.loads(got) == expected


# the model and its settings


def test_the_registry_status_enum_and_settings_are_what_the_contract_names(rig):
    assert (settings.raw_payloads_prefix, settings.raw_payload_days) == ("raw", 30)
    assert {"vapi_report", "vapi_call", "elevenlabs_event", "elevenlabs_conversation", "bolna_execution", "koreai_session", "sarvam_event",
            "sarvam_interaction", "observe", "otlp_traces_json", "otlp_traces_protobuf"} <= set(FORMATS)
    assert {m.value for m in PayloadStatus} == {"received", "stored", "not_stored", "failed", "deleted"}
    columns = {c.name for c in RawPayload.__table__.columns}
    assert columns >= {"id", "project_id", "agent_id", "source", "format", "refs", "status", "note", "sha256", "size", "uri", "received_at"}
    with engine.connect() as conn:
        definitions = " ".join(r[0] for r in conn.execute(text("SELECT indexdef FROM pg_indexes WHERE tablename = 'raw_payloads'")))
    assert "gin" in definitions.lower() and "project_id" in definitions and "received_at" in definitions


# 1. what is kept, by route


@pytest.mark.parametrize("case", KEPT, ids=[c.id for c in KEPT])
def test_every_route_saves_one_original_with_its_source_format_refs_and_status(rig, case):
    tag = new_tag()
    sent = case.deliver(rig, tag)
    assert (sent.resp.status_code, core(sent.resp)) == case.answer, sent.resp.text
    rig.settle()
    (row,) = rig.rows()
    assert (row.source, row.format, row.status) == (case.source, case.format, case.status)
    assert set(case.refs(tag, sent.resp)) <= set(row.refs)
    if case.status != "stored":
        assert row.note
    assert row.uri and has_object(row) and row.size > 0 and len(row.sha256) == 64 and datetime.now(timezone.utc) - row.received_at < timedelta(minutes=5)
    check_body(sent.body, row)
    assert len(rig.calls()) == (1 if case.status == "stored" else 0)
    if case.conv:
        assert [(c.source, c.external_id) for c in rig.calls()] == [(case.conv[0], case.conv[1](tag))]


def test_an_observed_call_without_an_id_is_refused_and_kept_for_review(rig):
    """Only /calls/add gives a conversation an id (contract §6.2)."""
    sent = d_observe(with_id=False)(rig, new_tag())
    assert (sent.resp.status_code, sent.resp.json()["reason_code"]) == (422, "missing_external_id")
    (row,) = rig.rows()
    assert row.status == "failed" and row.note.startswith("missing_external_id: ") and rig.calls() == []


def test_an_observed_call_without_an_id_gets_the_generated_id_as_a_ref(rig):
    """Since contract §6.2 that is one added through /calls/add; observe refuses it (above). The name is the one this test had."""
    r = rig.client.post("/api/v1/calls/add", data={"transcript": "agent: Hi\nuser: Hello", "evaluate": "false"})
    assert r.status_code == 200 and r.json()["external_id"].startswith("call-")
    (row,) = rig.rows()
    assert (row.format, row.status) == ("calls_add", "stored") and r.json()["external_id"] in row.refs


def test_an_otlp_request_with_an_agent_keeps_the_agent_on_the_original(rig):
    agent = rig.agent("vapi", {"assistant_id": VAPI_ID})
    tag = new_tag()
    r = rig.client.post(f"/v1/traces?agent_id={agent}", content=dumps(otlp_json_body(tag)), headers={**JSON, "X-API-Key": rig.key})
    assert r.status_code == 200
    assert [row.agent_id for row in rig.rows()] == [agent]


@pytest.mark.parametrize("name,send,answer", NOTHING_KEPT, ids=[n for n, _, _ in NOTHING_KEPT])
def test_what_the_contract_does_not_keep_saves_nothing(rig, name, send, answer):
    before = total_originals()
    r = send(rig)
    assert (r.status_code, core(r)) == answer
    assert rig.rows() == [] and total_originals() == before


SYNCED = [c for c in STORED if c.id.startswith("sync")]


@pytest.mark.parametrize("case", SYNCED, ids=[c.id for c in SYNCED])
def test_a_synced_call_that_is_already_stored_saves_no_second_original(rig, case):
    tag = new_tag()
    case.deliver(rig, tag)
    rig.settle()
    again = case.deliver(rig, tag)
    rig.settle()
    assert again.resp.json()["imported"] == 0
    assert len(rig.rows()) == 1


# 2. a parser that raises loses nothing


@pytest.mark.parametrize("case", PARSED, ids=[c.id for c in PARSED])
def test_a_parser_that_raises_leaves_a_failed_original_that_reparse_turns_into_the_conversation(rig, case):
    tag = new_tag()
    with Breaker(*case.parser):
        sent = case.deliver(rig, tag)
        assert (sent.resp.status_code, core(sent.resp)) == case.raised, sent.resp.text
        rig.settle()
        (row,) = rig.rows()
        assert (row.source, row.format, row.status) == (case.source, case.format, "failed")
        assert BOOM in row.note
        check_body(sent.body, row)
        assert rig.calls() == []
    out = run(reparse.run(apply=True, project=rig.pid))
    rig.settle()
    assert out["stored"] == 1 and out["failed"] == 0, out
    (call,) = rig.calls()
    assert (call.source, call.external_id) == (case.conv[0], case.conv[1](tag)) and call.transcript
    assert [r.status for r in rig.rows()] == ["stored"]


# 3. a body that cannot be saved


@pytest.mark.parametrize("case", STORED, ids=[c.id for c in STORED])
def test_an_original_that_cannot_be_saved_leaves_intake_as_it_was_and_logs_one_error(rig, case):
    tag = new_tag()
    with without_storage():
        sent = case.deliver(rig, tag)
        assert (sent.resp.status_code, core(sent.resp)) == case.answer, sent.resp.text
        rig.settle()
        assert [(c.source, c.external_id) for c in rig.calls()] == [(case.conv[0], case.conv[1](tag))]
        assert exactly_one_error_row(rig.pid)
    (row,) = rig.rows()
    assert row.uri == ""


def test_a_row_with_no_body_is_reported_unavailable_by_reparse(rig):
    with without_storage():
        d_bolna()(rig, new_tag())
        until(lambda: rig.rows(), "the row")
    out = run(reparse.run(apply=True, project=rig.pid))
    assert out["unavailable"] == 1 and out["failed"] == 0 and out["stored"] == 0
    assert len(rig.calls()) == 1


def test_an_otlp_body_that_does_not_decode_is_refused_as_before_and_its_row_has_no_object(rig):
    r = send_otlp(rig, b"\xff\xff\xff\xff\xff", PROTO)
    assert r.status_code == 400 and r.json()["detail"].startswith("Malformed OTLP request")
    (row,) = rig.rows()
    assert (row.format, row.status, row.uri) == ("otlp_traces_protobuf", "failed", "")


# 4. redaction

HEADER_KEYS = {"Authorization": "Bearer short", "X-API-Key": "k-1", "api_key": "k-2", "apiKey": "k-3", "AUTHORIZATION": "a", "PASSWORD": "p-1", "passwd": "p-2",
               "client_secret": "s-1", "Set-Cookie": "c-1", "private_key": "pk-1", "access_key": "ak-1", "credentials": "cr-1", "x-signature": "sig-1",
               "token": "t-1", "refresh_token": "t-2", "Proxy-Authorization": "pa-1", "Api-Key": "k-4"}
PLAIN = {"message": "My password is hard to remember and the token for the door is lost", "recording_url": "https://storage.example.com/rec.wav?X-Goog-Signature=0a1b2c3d4e5f&Expires=1765000000",
         "stereoRecordingUrl": "https://example.com/a.mp3?token=abc", "author": "Jane", "monkey": "banana", "passport": "X1234567", "secretary": "Ms. Lee", "tokenizer": "bpe",
         "prompt_tokens": 12, "note": "ask-me-anything", "bearer": "Bearer of bad news", "nested": {"list": ["plain", 1, None, True]}}
OTLP_JSON_IN = {"resourceSpans": [{"resource": {"attributes": [{"key": "http.request.header.cookie", "value": {"stringValue": "sid=resource-cookie-1"}}]}, "scopeSpans": [{"spans": [{"attributes": [
    {"key": "http.request.header.authorization", "value": {"stringValue": "Bearer abcdefghijklmnop12345"}},
    {"key": "http.response.header.set-cookie", "value": {"stringValue": "sid=response-cookie-2"}},
    {"key": "http.request.header.x-custom-thing", "value": {"stringValue": "custom-secret-3"}},
    {"key": "http.request.header.x-list", "value": {"arrayValue": {"values": [{"stringValue": "one-secret-4"}, {"stringValue": "two-secret-5"}]}}},
    {"key": "http.request.method", "value": {"stringValue": "POST"}},
    {"key": "llm.token_count.prompt", "value": {"intValue": "120"}},
    {"key": "input.value", "value": {"stringValue": "Where is my order?"}}]}]}]}]}
OTLP_JSON_OUT = json.loads(json.dumps(OTLP_JSON_IN))
_attrs = OTLP_JSON_OUT["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
OTLP_JSON_OUT["resourceSpans"][0]["resource"]["attributes"][0]["value"] = {"stringValue": REMOVED}
for _i in (0, 1, 2):
    _attrs[_i]["value"] = {"stringValue": REMOVED}
_attrs[3]["value"] = {"arrayValue": {"values": [{"stringValue": REMOVED}, {"stringValue": REMOVED}]}}
REDACTION = [
    ("secret keys, any case and punctuation", "observe", HEADER_KEYS, {k: REMOVED for k in HEADER_KEYS}),
    ("numbers, booleans and null under a secret key stay", "observe", {"token": 123, "secret": True, "password": None, "max_tokens": 4096, "prompt_tokens": 120, "total_tokens": 150}, None),
    ("everything under a secret key", "observe", {"credentials": {"user": "u", "nested": ["a", {"b": "c"}], "n": 5, "flag": True}, "secret": ["x", "y"]},
     {"credentials": {"user": REMOVED, "nested": [REMOVED, {"b": REMOVED}], "n": 5, "flag": True}, "secret": [REMOVED, REMOVED]}),
    ("everything under a key ending in headers", "vapi_report", {"server": {"url": "https://hook.example/x", "headers": {"X-Custom-Name": "custom-header-value", "X-Num": 7}, "secret": "srv-secret"},
                                                                 "requestHeaders": {"A": "b"}, "response_headers": [["x", "y"]]},
     {"server": {"url": "https://hook.example/x", "headers": {"X-Custom-Name": REMOVED, "X-Num": 7}, "secret": REMOVED}, "requestHeaders": {"A": REMOVED}, "response_headers": [[REMOVED, REMOVED]]}),
    ("ordinary text, recording links and look-alike keys stay", "observe", PLAIN, None),
    ("OTLP JSON header attributes", "otlp_traces_json", OTLP_JSON_IN, OTLP_JSON_OUT),
]
TEXT_RULES = [
    ("a bearer token", {"note": "call with Bearer abcdefghijklmnop12345 now"}, ["abcdefghijklmnop12345"], ["call with", "now"]),
    ("an sk- key", {"note": "key sk-abcdefghijklmnopqrstuvwx1234 end"}, ["abcdefghijklmnopqrstuvwx1234"], ["key", "end"]),
    ("an sk_ key", {"note": "key sk_abcdefghijklmnopqrstuvwx1234 end"}, ["abcdefghijklmnopqrstuvwx1234"], ["key", "end"]),
    ("our own webhook addresses", {"u": ["https://vb.example.com/api/v1/hooks/elevenlabs/Zq8x1LmN0pRtUvWyAbCdEf-_12", "/api/v1/hooks/bolna/Bq8x1LmN0pRtUvWyAbCdEf-_34",
                                         "/api/v1/hooks/sarvam/Sq8x1LmN0pRtUvWyAbCdEf-_56"]}, ["Zq8x1LmN0pRtUvWyAbCdEf", "Bq8x1LmN0pRtUvWyAbCdEf", "Sq8x1LmN0pRtUvWyAbCdEf"], ["vb.example.com"]),
    ("tool arguments that are JSON in a string", {"arguments": json.dumps({"api_key": "tool-arg-secret-777", "city": "Pune", "auth": {"password": "p@ss-nested-888"}})},
     ["tool-arg-secret-777", "p@ss-nested-888"], ["Pune", "city"]),
]


def redacted(body: bytes, fmt: str) -> bytes:
    out = raw_payloads.redact(body, fmt)
    assert out is not None
    return out


UNREGISTERED = "never_registered_format"
FORMAT_FREE = [r for r in REDACTION if not r[1].startswith("otlp")]


@pytest.mark.parametrize("name,fmt,given,expected", REDACTION + [(f"{n}, unregistered format", UNREGISTERED, g, e) for n, _, g, e in FORMAT_FREE],
                         ids=[r[0] for r in REDACTION] + [f"{r[0]}, unregistered format" for r in FORMAT_FREE])
def test_redact_replaces_only_what_the_contract_names(name, fmt, given, expected):
    body = dumps(given)
    out = redacted(body, fmt)
    if expected is None:
        assert out == body
    else:
        assert json.loads(out) == expected


@pytest.mark.parametrize("fmt", ["observe", UNREGISTERED])
@pytest.mark.parametrize("name,given,gone,kept", TEXT_RULES, ids=[r[0] for r in TEXT_RULES])
def test_redact_removes_secrets_inside_strings(name, given, gone, kept, fmt):
    out = redacted(dumps(given), fmt).decode()
    assert not any(s in out for s in gone) and all(s in out for s in kept)
    if "arguments" in given:
        assert json.loads(json.loads(out)["arguments"])["city"] == "Pune"


@pytest.mark.parametrize("body", [b'{ "a" :  1,\n  "b":"\\u00e9", "c": [1, 2.50, true, null] }', "{\"name\": \"Jos\u00e9\", \"n\": 1.0}".encode(), b"plain text, nothing to hide", b"[1, 2"],
                         ids=["odd spacing", "utf-8", "text", "broken json"])
def test_redact_gives_back_a_body_with_no_secret_byte_for_byte(body):
    assert raw_payloads.redact(body, "observe") == body == raw_payloads.redact(body, UNREGISTERED)


def test_redact_applies_the_text_rules_to_json_that_does_not_parse():
    out = redacted(b"not json at all, Bearer abcdefghijklmnop12345 ok", "observe")
    assert b"abcdefghijklmnop12345" not in out and b"not json at all" in out


def test_redact_decodes_protobuf_and_redacts_its_header_attributes():
    def attrs(*pairs):
        return [KeyValue(key=k, value=v) for k, v in pairs]

    def request(secret_value, size):
        span = Span(trace_id=bytes(16), span_id=bytes(8), name="s", attributes=attrs(
            ("http.request.header.authorization", AnyValue(string_value=secret_value)), ("http.response.header.set-cookie", AnyValue(string_value="sid=cookie-secret-2")),
            ("http.request.header.content-length", AnyValue(int_value=size)), ("http.request.method", AnyValue(string_value="POST")), ("input.value", AnyValue(string_value="hello"))))
        resource = Resource(attributes=attrs(("http.request.header.cookie", AnyValue(string_value="sid=resource-secret-3"))))
        return ExportTraceServiceRequest(resource_spans=[ResourceSpans(resource=resource, scope_spans=[ScopeSpans(spans=[span])])])

    out = redacted(request("Bearer abcdefghijklmnop12345", 5).SerializeToString(), "otlp_traces_protobuf")
    assert not any(s in out for s in (b"abcdefghijklmnop12345", b"cookie-secret-2", b"resource-secret-3"))
    parsed = ExportTraceServiceRequest.FromString(out)
    got = {kv.key: kv.value for kv in parsed.resource_spans[0].scope_spans[0].spans[0].attributes}
    assert got["http.request.header.authorization"].string_value == REMOVED and got["http.response.header.set-cookie"].string_value == REMOVED
    assert (got["http.request.header.content-length"].int_value, got["http.request.method"].string_value, got["input.value"].string_value) == (5, "POST", "hello")
    assert parsed.resource_spans[0].resource.attributes[0].value.string_value == REMOVED
    clean = ExportTraceServiceRequest(resource_spans=[ResourceSpans(scope_spans=[ScopeSpans(spans=[Span(trace_id=bytes(16), span_id=bytes(8), name="s")])])]).SerializeToString()
    assert redacted(clean, "otlp_traces_protobuf") == clean
    assert raw_payloads.redact(b"\xff\xff\xff\xff\xff", "otlp_traces_protobuf") is None


VAPI_SECRETS = ["srv-secret-VAPI-123", "hdr-key-VAPI-456", "hdr-trace-VAPI-789", "tool-arg-secret-777", "abcdefghijklmnopqrstuv", "sk-abcdefghijklmnopqrstuvwx9999", "override-secret-555"]


def test_a_vapi_report_is_saved_without_its_server_headers_secret_tool_arguments_or_keys(rig):
    tag = new_tag()
    messages = vapi_messages() + [
        {"role": "system", "message": "Use Bearer abcdefghijklmnopqrstuv and sk-abcdefghijklmnopqrstuvwx9999 for the API", "secondsFromStart": 7},
        {"role": "tool_calls", "secondsFromStart": 8, "toolCalls": [{"id": "t1", "function": {"name": "lookup", "arguments": json.dumps({"api_key": "tool-arg-secret-777", "city": "Pune"})}}]},
        {"role": "tool_call_result", "toolCallId": "t1", "secondsFromStart": 9, "result": "ok"}]
    report = vapi_report(tag, messages, assistant={"id": "asst_1", "server": {"url": "https://hook.example/vapi", "secret": "srv-secret-VAPI-123",
                                                                              "headers": {"X-Api-Key": "hdr-key-VAPI-456", "x-trace": "hdr-trace-VAPI-789"}}})
    report["message"]["call"]["assistantOverrides"] = {"server": {"secret": "override-secret-555", "headers": {"X-Other": "override-secret-555"}}}
    report["message"]["artifact"]["recordingUrl"] = "https://storage.example.com/rec.wav?X-Goog-Signature=abc123&Expires=1765000000"
    r = rig.client.post("/observability/v1/vapi/observe/", content=dumps(report), headers={**JSON, "X-API-Key": rig.key})
    assert r.status_code == 201, r.text
    (row,) = rig.rows()
    saved = stored_bytes(row.id).decode()
    assert row.status == "stored" and not any(s in saved for s in VAPI_SECRETS)
    assert all(s in saved for s in ("Pune", "lookup", "https://hook.example/vapi", "X-Goog-Signature=abc123", "Hi, this is Ava."))
    assert len(rig.calls()) == 1


@pytest.mark.parametrize("media", ["application/json", PROTO])
def test_an_otlp_request_is_saved_without_its_header_attributes(rig, media):
    tag = new_tag()
    headers = {"http.request.header.authorization": "Bearer abcdefghijklmnop12345", "http.response.header.set-cookie": "sid=cookie-secret-2", "http.request.header.x-custom": "custom-secret-3"}
    body = dumps(otlp_json_body(tag, headers)) if media == "application/json" else otlp_protobuf_body(tag, headers)
    r = send_otlp(rig, body, media)
    assert r.status_code == 200
    (row,) = rig.rows()
    saved = stored_bytes(row.id)
    assert row.status == "stored" and not any(s.encode() in saved for s in ("abcdefghijklmnop12345", "cookie-secret-2", "custom-secret-3"))
    assert b"Where is my order A-17?" in saved and len(rig.calls("otel")) == 1


# 5. refused requests save nothing

OVER = 3 * 1024 * 1024


def refusals():
    def anon():
        return TestClient(app)

    def bolna_unknown(rig):
        return anon().post(f"/api/v1/hooks/bolna/{secrets.token_urlsafe(24)}", content=dumps(bolna_body(new_tag())), headers=JSON)

    def el_stale(rig):
        body = el_event(el_conversation(new_tag()))
        return rig.hook("el", body, headers=el_webhook.sign(HMAC_SECRET, body, at=int(time.time()) - 31 * 60))

    def sarvam_stale(rig):
        body = dumps(sarvam_payload(new_tag()))
        return rig.hook("sarvam", body, headers=sarvam_webhook.sign(SIGNING_SECRET, body, at=int(time.time()) - 301))

    def big(path_of):
        return lambda rig: rig.client.post(path_of(rig), content=b'{"id": "x", "pad": "' + b"A" * OVER + b'"}', headers=JSON)

    def otlp(media="application/json", **kw):
        return lambda rig: send_otlp(rig, dumps(otlp_json_body(new_tag())), media, **kw)

    return [
        ("bolna unknown token", bolna_unknown, 404),
        ("bolna over the size limit", big(lambda rig: rig.bolna_path), 413),
        ("elevenlabs wrong signature", lambda rig: rig.hook("el", el_event(el_conversation(new_tag())), secret="wsec_other"), 401),
        ("elevenlabs no signature", lambda rig: rig.hook("el", el_event(el_conversation(new_tag())), headers=None), 401),
        ("elevenlabs stale signature", el_stale, 401),
        ("elevenlabs unknown token", lambda rig: rig.hook("el", el_event(el_conversation(new_tag())), path=f"/api/v1/hooks/elevenlabs/{secrets.token_urlsafe(24)}"), 404),
        ("elevenlabs over the size limit", big(lambda rig: rig.el_path), 413),
        ("sarvam wrong signature", lambda rig: rig.hook("sarvam", dumps(sarvam_payload(new_tag())), secret="whsec_other"), 401),
        ("sarvam unsigned", lambda rig: rig.hook("sarvam", dumps(sarvam_payload(new_tag())), headers={}), 401),
        ("sarvam stale signature", sarvam_stale, 401),
        ("sarvam unknown token", lambda rig: rig.hook("sarvam", dumps(sarvam_payload(new_tag())), path=f"/api/v1/hooks/sarvam/{secrets.token_urlsafe(24)}"), 404),
        ("sarvam over the size limit", big(lambda rig: rig.sarvam_path), 413),
        ("vapi wrong key", lambda rig: anon().post("/observability/v1/vapi/observe/", content=dumps(vapi_report(new_tag())), headers={**JSON, "X-API-Key": "cb_wrong"}), 401),
        ("vapi no key", lambda rig: anon().post("/observability/v1/vapi/observe/", content=dumps(vapi_report(new_tag())), headers=JSON), 401),
        ("observe wrong key", lambda rig: anon().post("/observability/v1/observe/", json={"transcript_json": [], "call_id": "x"}, headers={"X-API-Key": "cb_wrong"}), 401),
        ("otlp wrong key", lambda rig: send_otlp(rig, dumps(otlp_json_body(new_tag())), "application/json", key="cb_wrong", client=anon()), 401),
        ("otlp wrong content type", otlp(media="text/plain"), 415),
        ("otlp unknown encoding", otlp(encoding="br"), 415),
        ("otlp over the size limit", lambda rig: send_otlp(rig, gzip.compress(b"0" * (21 * 1024 * 1024)), "application/json", encoding="gzip"), 413),
    ]


REFUSED = refusals()


@pytest.mark.parametrize("name,send,status", REFUSED, ids=[r[0] for r in REFUSED])
def test_a_refused_request_saves_nothing(rig, name, send, status):
    before = total_originals()
    r = send(rig)
    assert r.status_code == status, r.text
    assert total_originals() == before and rig.rows() == []


# 6. the same delivery twice

@pytest.mark.parametrize("case", KEPT, ids=[c.id for c in KEPT])
def test_the_same_delivery_twice_gives_one_row(rig, case):
    tag = new_tag()
    first = case.deliver(rig, tag)
    rig.settle()
    second = case.deliver(rig, tag)
    rig.settle()
    assert second.resp.status_code < 500
    (row,) = rig.rows()
    assert row.status == case.status and len(rig.calls()) == (1 if case.status == "stored" else 0)


# keep


def keep_once(pid, source, fmt, body, *, agent_id=None, inside=None):
    async def go():
        async with raw_payloads.keep(pid, source, fmt, body, agent_id=agent_id) as original:
            if inside:
                inside(original)
    run(go())


@pytest.mark.parametrize("inside,status,note", [
    (lambda o: o.stored(), "stored", ""),
    (lambda o: o.not_stored("nothing to keep"), "not_stored", "nothing to keep"),
    (None, "not_stored", ""),
], ids=["stored", "not stored with a reason", "neither"])
def test_keep_writes_the_outcome_on_exit(rig, inside, status, note):
    tag = new_tag()
    keep_once(rig.pid, "bolna", "bolna_execution", dumps(bolna_body(tag)), inside=inside)
    (row,) = rig.rows()
    assert (row.status, row.note) == (status, note) and f"exec-{tag}" in row.refs and row.uri


@pytest.mark.parametrize("error", [ValueError("it broke here"), HTTPException(422, "refused here"), RuntimeError("")], ids=["ValueError", "HTTPException", "empty message"])
def test_keep_marks_a_failure_and_raises_the_same_exception(rig, error):
    def inside(original):
        raise error

    with pytest.raises(type(error)) as caught:
        keep_once(rig.pid, "bolna", "bolna_execution", dumps(bolna_body(new_tag())), inside=inside)
    assert caught.value is error
    (row,) = rig.rows()
    text = error.detail if isinstance(error, HTTPException) else str(error)
    assert row.status == "failed" and text in row.note


def test_keep_saves_an_agent_and_refs_set_inside(rig):
    agent = rig.agent("bolna", {"agent_id": BOLNA_ID})
    tag = new_tag()

    def inside(original):
        original.agent_id = agent
        original.add_ref(f"extra-{tag}")
        original.stored()

    keep_once(rig.pid, "bolna", "bolna_execution", dumps(bolna_body(tag)), inside=inside)
    (row,) = rig.rows()
    assert row.agent_id == agent and {f"exec-{tag}", f"extra-{tag}"} <= set(row.refs) and row.status == "stored"


def test_keep_takes_an_object_and_saves_it_as_json(rig):
    call = vapi_call(new_tag())
    keep_once(rig.pid, "vapi", "vapi_call", call)
    (row,) = rig.rows()
    assert json.loads(stored_bytes(row.id)) == call and call["id"] in row.refs


def test_keep_reuses_a_row_for_the_same_bytes_but_never_a_deleted_one(rig):
    body = dumps(bolna_body(new_tag()))
    keep_once(rig.pid, "bolna", "bolna_execution", body, inside=lambda o: o.not_stored("first"))
    keep_once(rig.pid, "bolna", "bolna_execution", body, inside=lambda o: o.stored())
    (row,) = rig.rows()
    assert row.status == "stored"
    keep_once(rig.pid, "bolna", "bolna_execution", dumps(bolna_body(new_tag())))
    assert len(rig.rows()) == 2
    set_columns(row.id, status="deleted")
    keep_once(rig.pid, "bolna", "bolna_execution", body, inside=lambda o: o.stored())
    by_status = sorted(r.status for r in rig.rows())
    assert by_status == ["deleted", "not_stored", "stored"]


# 7. deleting a conversation


def conversation_id(rig, case, tag):
    (call,) = rig.calls(case.conv[0], case.conv[1](tag))
    return call.id


def original_of(rig, case, tag) -> SimpleNamespace:
    (row,) = [r for r in rig.rows() if set(case.refs(tag, None)) & set(r.refs)]
    return row


@pytest.mark.parametrize("case", STORED, ids=[c.id for c in STORED])
def test_deleting_a_conversation_removes_its_original_and_leaves_the_others(make_rig, case):
    mine, other_project = make_rig(), make_rig()
    gone, kept = new_tag(), new_tag()
    for rig, tag in ((mine, gone), (mine, kept), (other_project, gone)):
        case.deliver(rig, tag)
        rig.settle()
    doomed, same_conversation_elsewhere, next_conversation = original_of(mine, case, gone), original_of(other_project, case, gone), original_of(mine, case, kept)
    assert all(has_object(r) for r in (doomed, same_conversation_elsewhere, next_conversation))
    assert mine.client.delete(f"/api/v1/calls/{conversation_id(mine, case, gone)}").status_code == 200
    assert [r.id for r in mine.rows()] == [next_conversation.id]
    assert not has_object(doomed) and has_object(next_conversation)
    assert [r.id for r in other_project.rows()] == [same_conversation_elsewhere.id] and has_object(same_conversation_elsewhere)
    assert other_project.rows()[0].status == case.status
    out = run(reparse.run(apply=True, project=mine.pid))
    mine.settle()
    assert mine.calls(case.conv[0], case.conv[1](gone)) == [] and len(mine.calls(case.conv[0], case.conv[1](kept))) == 1, out
    assert len(other_project.calls(case.conv[0], case.conv[1](gone))) == 1


@needs_non_root
def test_a_deleted_original_whose_object_cannot_be_removed_stays_unreadable_and_is_removed_later(rig):
    tag = new_tag()
    d_bolna()(rig, tag)
    (row,) = rig.rows()
    with undeletable(row):
        assert rig.client.delete(f"/api/v1/calls/{rig.calls()[0].id}").status_code == 200
        (left,) = rig.rows()
        assert (left.id, left.status) == (row.id, "deleted") and has_object(left)
        run(reparse.run(apply=True, project=rig.pid))
        assert rig.calls() == []
    again = d_bolna()(rig, tag)
    assert again.resp.status_code == 200 and again.resp.json() == {"ok": True, "stored": False, "reason": "deleted"}  # contract §6.3
    assert [(r.id == row.id, r.status) for r in rig.rows()] == [(True, "deleted")]  # the resend keeps nothing
    run(raw_payloads.prune(30))
    assert rig.rows() == [] and not has_object(row) and rig.calls() == []


def test_forget_marks_the_originals_of_one_project_and_source_in_the_callers_transaction(make_rig):
    mine, other = make_rig(), make_rig()
    tag = new_tag()
    d_bolna()(mine, tag)
    d_bolna()(other, tag)
    d_el()(mine, tag)
    mine.settle()
    ref = f"exec-{tag}"
    with session_scope() as db:
        assert run(raw_payloads.forget(db, mine.pid, "vapi", [ref])) == []
        assert len(run(raw_payloads.forget(db, mine.pid, "bolna", [ref]))) == 1
        db.rollback()
    assert {r.status for r in mine.rows()} == {"stored"}
    with session_scope() as db:
        ids = run(raw_payloads.forget(db, mine.pid, "bolna", [ref]))
    assert [(r.id in ids, r.status) for r in mine.rows(source="bolna")] == [(True, "deleted")]
    assert [r.status for r in mine.rows(source="elevenlabs")] == ["stored"] and [r.status for r in other.rows()] == ["stored"]
    run(raw_payloads.purge(ids))
    assert mine.rows(source="bolna") == [] and len(mine.rows()) == 1 and len(other.rows()) == 1


# 8. retention


def test_prune_removes_what_is_older_than_the_days_or_deleted_and_keeps_the_rest(rig):
    made = {}
    for name in ("old", "fresh", "elsewhere", "deleted", "missing"):
        tag = new_tag()
        d_bolna()(rig, tag)
        made[name] = original_of(rig, STORED[0], tag)
    age(made["old"].id, 31)
    age(made["fresh"].id, 29)
    age(made["elsewhere"].id, 40)
    set_columns(made["elsewhere"].id, uri=f"gs://some-other-bucket/raw/p{rig.pid}/bolna/{secrets.token_hex(4)}.gz")
    set_columns(made["deleted"].id, status="deleted")
    age(made["missing"].id, 31)
    object_path(made["missing"].uri).unlink()
    before = total_originals()
    removed = run(raw_payloads.prune(30))
    assert isinstance(removed, int) and removed == before - total_originals() and removed >= 3
    assert {r.id for r in rig.rows()} == {made["fresh"].id, made["elsewhere"].id}
    assert has_object(made["fresh"]) and not has_object(made["old"]) and not has_object(made["deleted"])
    assert isinstance(run(raw_payloads.prune(30)), int)


@needs_non_root
def test_prune_leaves_a_row_whose_object_it_cannot_delete_and_tries_again_next_time(rig):
    tag = new_tag()
    d_bolna()(rig, tag)
    row = original_of(rig, STORED[0], tag)
    age(row.id, 31)
    with undeletable(row):
        assert isinstance(run(raw_payloads.prune(30)), int)
        assert [r.id for r in rig.rows()] == [row.id] and has_object(row)
    run(raw_payloads.prune(30))
    assert rig.rows() == [] and not has_object(row)


# 9. re-parse


def failed_bolna(rig, *tags, **kw):
    with Breaker("app.integrations.bolna", "execution_to_record", **kw):
        for tag in tags:
            assert d_bolna()(rig, tag).resp.status_code == 500
    assert [r.status for r in rig.rows()] == ["failed"] * len(tags)


def test_a_dry_run_writes_nothing(rig):
    failed_bolna(rig, new_tag())
    d_el()(rig, new_tag())
    rig.settle()
    rows, calls = rig.rows(), rig.calls()
    out = run(reparse.run(apply=False, project=rig.pid))
    rig.settle()
    assert out["read"] == 2 and rig.rows() == rows and rig.calls() == calls and len(calls) == 1


def test_reparse_keeps_the_agent_the_conversation_has_now(rig):
    tag = new_tag()
    d_bolna()(rig, tag)
    (call,) = rig.calls()
    current = rig.agent("bolna", {"agent_id": "another-bolna-agent"})
    with session_scope() as db:
        db.get(CallLog, call.id).agent_id = current
    run(reparse.run(apply=True, project=rig.pid))
    assert [c.agent_id for c in rig.calls()] == [current]


def test_a_removed_marker_never_replaces_a_real_value(rig):
    tag = new_tag()
    real = {"password": "hunter2-real-" + tag, "plan": "gold"}
    assert d_bolna(extracted_data=real)(rig, tag).resp.status_code == 200
    (row,) = rig.rows()
    saved = stored_bytes(row.id)
    assert real["password"].encode() not in saved and REMOVED.encode() in saved
    assert rig.calls()[0].meta["extracted_data"] == real
    out = run(reparse.run(apply=True, project=rig.pid))
    (call,) = rig.calls()
    assert out["failed"] == 0 and call.meta["extracted_data"] == real and REMOVED not in json.dumps(call.meta)


@pytest.mark.parametrize("deliver", [d_bolna(), d_el(), d_sarvam(), d_vapi()], ids=["bolna", "elevenlabs", "sarvam", "vapi"])
def test_measured_times_and_latency_survive_a_reparse_when_the_words_are_the_same(rig, deliver):
    assert deliver(rig, new_tag()).resp.status_code in (200, 201)
    rig.settle()
    (call,) = rig.calls()
    measured = [{**t, "start_time": i + 0.3, "end_time": i + 1.1} for i, t in enumerate(call.transcript)]
    latency = {"source": "audio", "turn_ms": [2100], "avg_ms": 2100, "max_ms": 2100}
    with session_scope() as db:
        row = db.get(CallLog, call.id)
        row.transcript, row.latency, row.call_metadata = measured, latency, {**(row.call_metadata or {}), "timings": {"source": "audio", "aligned_turns": 2, "spoken_turns": 2}}
    out = run(reparse.run(apply=True, project=rig.pid))
    rig.settle()
    (after,) = rig.calls()
    assert out["failed"] == 0 and out["read"] == 1, out
    assert after.transcript == measured and after.latency == latency and after.meta["timings"]["source"] == "audio"


@pytest.mark.parametrize("mode", ["stored", "failed"])
def test_the_newest_payload_for_a_conversation_wins(rig, mode):
    tag = new_tag()
    older, newer = dumps(bolna_body(tag, transcript="assistant: Version one.\nuser: First.")), dumps(bolna_body(tag, transcript="assistant: Version two.\nuser: Second."))
    with Breaker("app.integrations.bolna", "execution_to_record") if mode == "failed" else nullcontext():
        rig.hook("bolna", older)
        time.sleep(0.05)
        rig.hook("bolna", newer)
    assert len(rig.rows()) == 2
    out = run(reparse.run(apply=True, project=rig.pid))
    assert out["read"] == 2 and out["failed"] == 0
    assert [words(c) for c in rig.calls()] == [[("agent", "Version two."), ("caller", "Second.")]]


def test_one_payload_that_fails_again_does_not_stop_the_others(rig):
    bad, good_one, good_two = f"bad-{new_tag()}", new_tag(), new_tag()
    failed_bolna(rig, bad, good_one, good_two)
    with Breaker("app.integrations.bolna", "execution_to_record", RuntimeError("still broken"), when=lambda execution: execution["id"] == f"exec-{bad}"):
        out = run(reparse.run(apply=True, project=rig.pid))
    assert (out["read"], out["stored"], out["failed"]) == (3, 2, 1), out
    assert sorted(c.external_id for c in rig.calls()) == sorted([f"exec-{good_one}", f"exec-{good_two}"])
    statuses = {r.refs[0]: (r.status, r.note) for r in rig.rows()}
    assert statuses[f"exec-{bad}"][0] == "failed" and "still broken" in statuses[f"exec-{bad}"][1]
    assert statuses[f"exec-{good_one}"][0] == statuses[f"exec-{good_two}"][0] == "stored"


def test_reparse_scores_nothing_and_calls_no_model_without_score(rig, offline):
    failed_bolna(rig, new_tag())
    offline.clear()
    run(reparse.run(apply=True, project=rig.pid))
    (call,) = rig.calls()
    assert offline == [] and call.status == "stored"


def test_reparse_filters_by_project_source_and_status(make_rig):
    rig, other = make_rig(), make_rig()
    failed_bolna(rig, new_tag())
    d_bolna()(rig, new_tag())
    d_el()(rig, new_tag())
    d_bolna()(other, new_tag())
    rig.settle()
    count = lambda **kw: run(reparse.run(apply=False, project=rig.pid, **kw))["read"]
    assert count() == 3 and count(source="bolna") == 2 and count(source="elevenlabs") == 1 and count(source="vapi") == 0
    assert count(status="failed") == 1 and count(source="bolna", status="stored") == 1
    assert run(reparse.run(apply=False, project=other.pid))["read"] == 1


def test_reparse_brings_a_misread_stored_conversation_up_to_date(rig):
    tag = new_tag()
    d_bolna()(rig, tag)
    (call,) = rig.calls()
    with session_scope() as db:
        db.get(CallLog, call.id).transcript = [{"role": "agent", "content": "garbled", "start_time": 0.0, "end_time": 1.0}]
    run(reparse.run(apply=True, project=rig.pid))
    assert [words(c) for c in rig.calls()] == [[("agent", "Hello, how can I help?"), ("caller", "My balance please.")]]


def test_reparse_reads_a_not_stored_payload_once_its_agent_exists(rig):
    other = "agent_01other0000000000000000"
    tag = new_tag()
    assert d_el(agent=other)(rig, tag).resp.json()["stored"] is False
    assert [r.status for r in rig.rows()] == ["not_stored"] and rig.calls() == []
    rig.agent("elevenlabs", {"agent_id": other})
    out = run(reparse.run(apply=True, project=rig.pid))
    rig.settle()
    assert out["stored"] == 1 and [c.external_id for c in rig.calls()] == [f"conv_{tag}"] and [r.status for r in rig.rows()] == ["stored"]


def test_reparse_reads_a_received_payload(rig):
    tag = new_tag()
    d_bolna()(rig, tag)
    (row,) = rig.rows()
    with session_scope() as db:
        db.execute(text("DELETE FROM call_logs WHERE project_id = :p"), {"p": rig.pid})
    set_columns(row.id, status="received", note="")
    out = run(reparse.run(apply=True, project=rig.pid))
    assert out["stored"] == 1 and [c.external_id for c in rig.calls()] == [f"exec-{tag}"] and [r.status for r in rig.rows()] == ["stored"]


def test_each_project_gets_only_its_own_payloads_back_when_reparse_reads_every_project(make_rig):
    a, b = make_rig(), make_rig()
    tag = new_tag()
    with Breaker("app.integrations.bolna", "execution_to_record"):
        a.hook("bolna", dumps(bolna_body(tag, transcript="assistant: Hello from A.\nuser: A here.")))
        b.hook("bolna", dumps(bolna_body(tag, transcript="assistant: Hello from B.\nuser: B here.")))
    run(reparse.run(apply=True, source="bolna"))
    assert [words(c) for c in a.calls()] == [[("agent", "Hello from A."), ("caller", "A here.")]]
    assert [words(c) for c in b.calls()] == [[("agent", "Hello from B."), ("caller", "B here.")]]


# 10. fields the parser does not read


def field_names():
    n = new_tag()
    return f"zzfield{n}", f"zzother{n}", f"zzinner{n}", f"tangerine-{n}"


def warn_bolna(rig, tag, extra, inner=None):
    execution = bolna_body(tag, **extra, **({"extracted_data": {inner: "x"}} if inner else {}))
    return rig.hook("bolna", dumps(execution))


def warn_sarvam(rig, tag, extra, inner=None):
    payload = sarvam_payload(tag, **extra)
    payload["final_agent_variables"] = {inner: "x"} if inner else payload["final_agent_variables"]
    return rig.hook("sarvam", dumps(payload))


def warn_elevenlabs(rig, tag, extra, inner=None):
    conversation = el_conversation(tag, **extra)
    if inner:
        conversation["conversation_initiation_client_data"] = {"dynamic_variables": {inner: "x"}}
    return rig.hook("el", el_event(conversation))


@pytest.mark.parametrize("deliver,prefix", [(warn_bolna, ""), (warn_sarvam, ""), (warn_elevenlabs, "transcript[].")], ids=["bolna", "sarvam", "elevenlabs"])
def test_a_field_the_parser_does_not_read_is_warned_about_once_by_path_and_never_by_value(rig, caplog, deliver, prefix):
    caplog.set_level(logging.WARNING)
    field, other, inner, value = field_names()

    def naming(*names):
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and any(n in r.getMessage() for n in names)]

    assert deliver(rig, new_tag(), {field: value}).status_code in (200, 201)
    until(lambda: naming(field), "the warning")
    time.sleep(0.3)
    (message,) = naming(field)
    assert prefix + field in message
    assert deliver(rig, new_tag(), {field: value}).status_code in (200, 201)
    time.sleep(0.5)
    assert len(naming(field)) == 1
    assert deliver(rig, new_tag(), {other: value}).status_code in (200, 201)
    until(lambda: naming(other), "the second warning")
    assert [m for m in naming(field, other) if other in m and field in m] == []
    assert deliver(rig, new_tag(), {}, inner=inner).status_code in (200, 201)
    time.sleep(0.5)
    assert naming(inner) == []
    assert not any(value in r.getMessage() for r in caplog.records)
    assert len(rig.rows()) == 4


# 11. tenancy


@pytest.mark.parametrize("case", [BY_ID["bolna"], BY_ID["otlp json"]], ids=["bolna", "otlp json"])
def test_another_project_cannot_affect_or_see_originals(make_rig, case):
    a, b = make_rig(), make_rig()
    tag = new_tag()
    case.deliver(a, tag)
    a.settle()
    mine = a.rows()
    call_id = conversation_id(a, case, tag)
    assert b.client.get(f"/api/v1/calls/{call_id}").status_code == 404
    assert b.client.delete(f"/api/v1/calls/{call_id}").status_code == 404
    with session_scope() as db:
        assert run(raw_payloads.forget(db, b.pid, case.source, case.refs(tag, None))) == []
    assert run(reparse.run(apply=True, project=b.pid))["read"] == 0
    assert a.rows() == mine and has_object(mine[0]) and len(a.calls()) == 1 and b.rows() == [] and b.calls() == []
    case.deliver(b, tag)
    b.settle()
    assert b.client.delete(f"/api/v1/calls/{conversation_id(b, case, tag)}").status_code == 200
    assert a.rows() == mine and has_object(mine[0]) and len(a.calls()) == 1 and b.rows() == []


# a platform nobody registered

MADE_UP, MADE_UP_FORMAT = "madeup", "madeup_event"
MADE_UP_SECRET = "made-up-secret-9917"


def made_up(tag, **extra):
    return dumps({"conversation": f"mu-{tag}", "api_key": MADE_UP_SECRET, "note": "Bearer abcdefghijklmnop12345", "city": "Pune", **extra})


def keep_made_up(rig, tag, **kw):
    def inside(original):
        original.add_ref(f"mu-{tag}")
        original.stored()

    keep_once(rig.pid, MADE_UP, MADE_UP_FORMAT, made_up(tag, **kw), inside=inside)


def test_an_unregistered_format_is_kept_redacted_and_deduplicated(rig):
    tag = new_tag()
    keep_made_up(rig, tag)
    keep_made_up(rig, tag)
    (row,) = rig.rows()
    saved = stored_bytes(row.id).decode()
    assert (row.source, row.format, row.status, row.refs) == (MADE_UP, MADE_UP_FORMAT, "stored", [f"mu-{tag}"]) and has_object(row)
    assert MADE_UP_SECRET not in saved and "abcdefghijklmnop12345" not in saved and "Pune" in saved
    keep_made_up(rig, new_tag())
    assert len(rig.rows()) == 2


def test_an_unregistered_format_is_forgotten_purged_and_pruned_like_any_other(rig):
    forgotten, old, young = new_tag(), new_tag(), new_tag()
    for tag in (forgotten, old, young):
        keep_made_up(rig, tag)
    by_ref = {r.refs[0]: r for r in rig.rows()}
    with session_scope() as db:
        ids = run(raw_payloads.forget(db, rig.pid, MADE_UP, [f"mu-{forgotten}"]))
    assert ids == [by_ref[f"mu-{forgotten}"].id]
    run(raw_payloads.purge(ids))
    assert not has_object(by_ref[f"mu-{forgotten}"]) and sorted(r.refs[0] for r in rig.rows()) == sorted([f"mu-{old}", f"mu-{young}"])
    age(by_ref[f"mu-{old}"].id, 31)
    age(by_ref[f"mu-{young}"].id, 29)
    assert run(raw_payloads.prune(30)) >= 1
    assert [r.refs[0] for r in rig.rows()] == [f"mu-{young}"] and not has_object(by_ref[f"mu-{old}"]) and has_object(by_ref[f"mu-{young}"])


def test_reparse_counts_an_unregistered_format_unavailable_and_changes_nothing(rig):
    keep_made_up(rig, new_tag())
    d_bolna()(rig, new_tag())
    before = rig.rows(source=MADE_UP)
    out = run(reparse.run(apply=True, project=rig.pid, source=MADE_UP))
    assert out["unavailable"] == 1 and out["stored"] == out["failed"] == out["not_stored"] == 0
    assert rig.rows(source=MADE_UP) == before and rig.calls(MADE_UP) == []


def test_bytes_that_are_not_utf8_under_an_unregistered_format_are_not_saved(rig):
    keep_once(rig.pid, MADE_UP, MADE_UP_FORMAT, b"\xff\xfe\x00\x80 binary \xc3\x28 secret")
    (row,) = rig.rows()
    assert (row.format, row.uri) == (MADE_UP_FORMAT, "")
    assert exactly_one_error_row(rig.pid)


def test_a_sync_whose_parser_raises_on_the_second_call_saves_both_and_fails_the_second(rig):
    first, second = vapi_call(new_tag()), vapi_call(new_tag())

    async def list_calls(self, assistant_id=None, created_after=None, limit=50):
        return [first, second]

    rig.patch.setattr(VapiClient, "list_calls", list_calls)
    with Breaker("app.integrations.vapi", "call_to_record", when=lambda call: call["id"] == second["id"]):
        r = rig.sync(rig.agent_for("vapi", {"assistant_id": VAPI_ID}))
    assert (r.status_code, r.json()) == (424, {"detail": BOOM})
    rows = rig.rows()
    assert [(row.status, json.loads(stored_bytes(row.id))["id"]) for row in rows] == [("stored", first["id"]), ("failed", second["id"])]
    assert BOOM in rows[1].note
    assert [c.external_id for c in rig.calls()] == [first["id"]]


# the table: no foreign key on the agent, no CHECK on the open set of formats, and storage that names no platform


def test_the_table_has_a_foreign_key_only_on_the_project_and_checks_only_on_its_own_sets(rig):
    foreign = {tuple(fk["constrained_columns"]) for fk in sa_inspect(engine).get_foreign_keys("raw_payloads")}
    assert foreign == {("project_id",)}
    with engine.connect() as conn:
        checks = dict(conn.execute(text("SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'raw_payloads'::regclass AND contype = 'c'")).all())
    assert set(checks) == {"ck_raw_payloads_status", "ck_raw_payloads_sent_with"}
    assert all(value in checks["ck_raw_payloads_status"] for value in ("received", "stored", "not_stored", "failed", "deleted"))
    d_bolna()(rig, new_tag())
    (row,) = rig.rows()
    with pytest.raises(Exception, match="ck_raw_payloads_status"), session_scope() as db:
        db.execute(text("UPDATE raw_payloads SET status = 'bogus' WHERE id = :id"), {"id": row.id})
    set_columns(row.id, format="a format nobody has heard of", agent_id=2_000_000_000)
    assert (rig.rows()[0].format, rig.rows()[0].agent_id) == ("a format nobody has heard of", 2_000_000_000)


PLATFORM = re.compile(r"(?<![a-z])(vapi|elevenlabs|eleven_labs|bolna|koreai|kore\.ai|sarvam|otel|otlp|opentelemetry|retell)(?![a-z])")


def code_names(path: Path) -> set[str]:
    """Every identifier, import and string literal of a module, but not its comments or docstrings."""
    tree = ast.parse(path.read_text())
    docstrings = {id(node.body[0].value) for node in ast.walk(tree) if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            names.add(node.value)
        elif isinstance(node, (ast.Name, ast.arg, ast.alias, ast.ImportFrom, ast.Attribute, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.update(str(getattr(node, field, "") or "") for field in ("id", "arg", "name", "module", "attr"))
    return {n.lower() for n in names if n}


def test_storage_redaction_deletion_pruning_and_reparse_name_no_platform_and_no_format():
    backend = Path(raw_payloads.__file__).resolve().parent
    versions = backend / "migrations" / "versions"
    migrations = [p for p in versions.glob("*.py") if "raw_payloads" in p.read_text()]
    assert migrations, "no migration creates raw_payloads"
    named = {path.name: sorted(n for n in code_names(path) if PLATFORM.search(n) or n in FORMATS or n.startswith("payloadformat"))
             for path in [Path(raw_payloads.__file__), Path(reparse.__file__), *migrations]}
    assert {name: found for name, found in named.items() if found} == {}


def test_the_platform_scan_sees_code_and_ignores_prose(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text('"""Docstring about vapi."""\n# a comment about bolna\nfrom app.integrations import sarvam\nKEY = "otlp_traces_json"\ndef retell_it(): return "fine"\nHOTEL = "hotel"\n')
    named = {n for n in code_names(sample) if PLATFORM.search(n)}
    assert named == {"sarvam", "otlp_traces_json", "retell_it"}


# saving: when, where and what is written

def test_keep_has_the_original_in_the_table_and_the_store_before_it_knows_the_outcome(rig):
    during: list = []
    keep_once(rig.pid, "bolna", "bolna_execution", dumps(bolna_body(new_tag())), inside=lambda original: during.extend(rig.rows()))
    (seen,) = during
    assert seen.status == "received" and seen.uri and has_object(seen) and seen.size > 0 and len(seen.sha256) == 64


def test_the_object_is_gzip_under_the_raw_folder_and_the_row_describes_it(rig):
    body = dumps(bolna_body(new_tag()))
    assert rig.hook("bolna", body).status_code == 200
    (row,) = rig.rows()
    path = object_path(row.uri).resolve()
    assert (settings.data_dir / settings.raw_payloads_prefix).resolve() in path.parents and path.suffix == ".gz"
    packed = path.read_bytes()
    assert packed[:2] == b"\x1f\x8b" and gzip.decompress(packed) == body
    assert (row.sha256, row.size) in {(hashlib.sha256(body).hexdigest(), len(body)), (hashlib.sha256(packed).hexdigest(), len(packed))}


def test_the_same_bytes_under_another_format_source_or_project_are_another_row(make_rig):
    a, b = make_rig(), make_rig()
    body = dumps(bolna_body(new_tag()))
    keep_once(a.pid, "bolna", "bolna_execution", body)
    keep_once(a.pid, "bolna", "bolna_execution", body)
    assert len(a.rows()) == 1
    keep_once(a.pid, "bolna", "some_other_format", body)
    keep_once(a.pid, "some_other_source", "bolna_execution", body)
    keep_once(b.pid, "bolna", "bolna_execution", body)
    assert len(a.rows()) == 3 and len(b.rows()) == 1


@pytest.mark.parametrize("secret_in,secret_out", [("Bearer abcdefghijklmnop", True), ("Bearer abcdefghijklmno", False), ("sk-abcdefghijklmnop", True), ("sk_abcdefghijklmno", False)],
                         ids=["bearer 16", "bearer 15", "sk- 16", "sk_ 15"])
def test_a_bearer_or_key_pattern_goes_from_sixteen_characters_on(secret_in, secret_out):
    body = dumps({"note": f"see {secret_in} here"})
    out = raw_payloads.redact(body, UNREGISTERED)
    assert (out != body) is secret_out and (secret_in.split()[-1] not in out.decode() if secret_out else out == body)


# saving never breaks intake: a bug in redaction, a database that refuses the row

def test_a_bug_in_redaction_leaves_intake_as_it_was_and_nothing_unredacted_is_written(rig, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("redaction bug 0451")

    monkeypatch.setattr(raw_payloads, "redact", broken)
    secret = "redaction-bug-secret-31337"
    sent = d_bolna(extracted_data={"api_key": secret})(rig, new_tag())
    assert (sent.resp.status_code, core(sent.resp)) == (200, {"ok": True, "stored": True})
    assert len(rig.calls()) == 1 and exactly_one_error_row(rig.pid)
    assert [r.uri for r in rig.rows()] == [""]
    written = [p.read_bytes() for p in (settings.data_dir / settings.raw_payloads_prefix).rglob("*.gz") if secret.encode() in gzip.decompress(p.read_bytes())]
    assert written == []


@pytest.mark.parametrize("event", ["INSERT", "UPDATE"])
def test_a_database_that_refuses_the_row_leaves_intake_as_it_was(rig, event):
    with engine.begin() as conn:
        conn.execute(text("CREATE OR REPLACE FUNCTION raw_payloads_refuse() RETURNS trigger AS $$ BEGIN RAISE EXCEPTION 'refused by the test'; END $$ LANGUAGE plpgsql"))
        conn.execute(text(f"CREATE TRIGGER raw_payloads_refuse BEFORE {event} ON raw_payloads FOR EACH ROW EXECUTE FUNCTION raw_payloads_refuse()"))
    try:
        sent = d_bolna()(rig, new_tag())
        assert (sent.resp.status_code, core(sent.resp)) == (200, {"ok": True, "stored": True})
        assert len(rig.calls()) == 1
        with_vapi = d_vapi()(rig, new_tag())
        assert with_vapi.resp.status_code == 201 and len(rig.calls("vapi")) == 1
    finally:
        with engine.begin() as conn:
            conn.execute(text("DROP TRIGGER raw_payloads_refuse ON raw_payloads"))
            conn.execute(text("DROP FUNCTION raw_payloads_refuse()"))
    if event == "INSERT":
        assert rig.rows() == []


def test_a_body_that_cannot_be_saved_is_logged_as_an_error(rig, caplog):
    caplog.set_level(logging.ERROR)
    with without_storage():
        d_bolna()(rig, new_tag())
        assert exactly_one_error_row(rig.pid)
    assert [r for r in caplog.records if r.levelno >= logging.ERROR]


# the bucket

BUCKET = f"voice-bench-qa-fake-bucket-{secrets.token_hex(6)}"


class FakeBlob:
    def __init__(self, bucket: "FakeBucket", name: str):
        self.bucket, self.name = bucket, name

    def upload_from_string(self, data, content_type=None, **kw):
        client = self.bucket.client
        client.uploads.append({"name": self.name, "kw": kw})
        if client.upload_error:
            raise client.upload_error
        self.bucket.objects[self.name] = bytes(data)

    def upload_from_file(self, file_obj, content_type=None, **kw):
        self.upload_from_string(file_obj.read(), content_type, **kw)

    def download_as_bytes(self, **kw):
        if self.name not in self.bucket.objects:
            raise NotFound("no such object")
        return self.bucket.objects[self.name]

    def download_to_file(self, file_obj, **kw):
        file_obj.write(self.download_as_bytes())

    def exists(self, **kw):
        return self.name in self.bucket.objects

    def delete(self, **kw):
        client = self.bucket.client
        client.deletes.append(self.name)
        if client.delete_error:
            raise client.delete_error
        if self.bucket.objects.pop(self.name, None) is None:
            raise NotFound("no such object")


class FakeBucket:
    def __init__(self, client, name):
        self.client, self.name, self.objects = client, name, {}

    def blob(self, name, **kw):
        return FakeBlob(self, name)

    def get_blob(self, name, **kw):
        return FakeBlob(self, name) if name in self.objects else None


class FakeStorage:
    """Stands in for google.cloud.storage.Client; one instance for the whole run, in case the code under test keeps its client."""

    def __init__(self):
        self.buckets: dict[str, FakeBucket] = {}
        self.reset()

    def reset(self):
        self.buckets.clear()
        self.uploads, self.deletes, self.upload_error, self.delete_error = [], [], None, None

    def bucket(self, name, **kw):
        return self.buckets.setdefault(name, FakeBucket(self, name))

    get_bucket = lookup_bucket = bucket

    def list_blobs(self, bucket, prefix=None, **kw):
        return [FakeBlob(self.bucket(bucket if isinstance(bucket, str) else bucket.name), n) for n in self.bucket(bucket if isinstance(bucket, str) else bucket.name).objects]

    @property
    def objects(self) -> dict[str, bytes]:
        return self.bucket(BUCKET).objects


STORAGE = FakeStorage()


@contextmanager
def clock_ahead(seconds: float):
    real_time, real_monotonic = time.time, time.monotonic
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(time, "time", lambda: real_time() + seconds)
        patch.setattr(time, "monotonic", lambda: real_monotonic() + seconds)
        yield


@pytest.fixture()
def bucket(rig, monkeypatch):
    """RECORDINGS_BUCKET is set and every Google storage client in the process is a stand-in; nothing reaches a bucket."""
    from google.cloud import storage

    STORAGE.reset()
    for module in list(sys.modules.values()):
        if (getattr(module, "__name__", "") or "").startswith("google.cloud.storage") and vars(module).get("Client") is storage.Client:
            monkeypatch.setattr(module, "Client", lambda *a, **k: STORAGE)
    for module in list(sys.modules.values()):
        if (getattr(module, "__name__", "") or "").startswith("app"):
            for attr, value in list(vars(module).items()):
                if value is storage.Client:
                    monkeypatch.setattr(module, attr, lambda *a, **k: STORAGE)
    monkeypatch.setattr(settings, "recordings_bucket", BUCKET)
    monkeypatch.setattr(settings, "recordings_cache_max_mb", 0)
    monkeypatch.setattr(recording_store, "_store", None)
    monkeypatch.setattr(raw_payloads, "_down_until", 0.0)  # the process remembers a failure for 30 s: not beyond this test
    yield STORAGE


def key_of(uri: str) -> str:
    assert uri.startswith(f"gs://{BUCKET}/"), uri
    return uri.removeprefix(f"gs://{BUCKET}/")


def test_with_a_bucket_the_redacted_original_goes_there_under_the_documented_key(rig, bucket):
    tag, secret = new_tag(), "bucket-secret-4242"
    sent = d_bolna(extracted_data={"api_key": secret, "plan": "gold"})(rig, tag)
    assert sent.resp.status_code == 200 and len(rig.calls()) == 1
    (row,) = rig.rows()
    assert re.fullmatch(rf"raw/p{rig.pid}/bolna/[0-9a-fA-F-]{{32,36}}\.gz", key_of(row.uri)), row.uri
    plain = gzip.decompress(bucket.objects[key_of(row.uri)])
    assert secret.encode() not in plain and b"gold" in plain and REMOVED.encode() in plain
    assert stored_bytes(row.id) == plain
    assert len(bucket.uploads) == 1 and bucket.uploads[0]["kw"].get("timeout") == 5 and bucket.uploads[0]["kw"].get("retry", "absent") is None


def test_a_failed_upload_leaves_intake_alone_logs_one_error_and_is_not_tried_again_for_30_seconds(rig, bucket):
    bucket.upload_error = ConnectionError("bucket down")
    first = d_bolna()(rig, new_tag())
    assert (first.resp.status_code, core(first.resp)) == (200, {"ok": True, "stored": True}) and len(rig.calls()) == 1
    assert exactly_one_error_row(rig.pid)
    assert [r.uri for r in rig.rows()] == [""] and len(bucket.uploads) == 1
    second = d_bolna()(rig, new_tag())
    assert (second.resp.status_code, core(second.resp)) == (200, {"ok": True, "stored": True}) and len(rig.calls()) == 2
    assert [r.uri for r in rig.rows()] == ["", ""] and len(bucket.uploads) == 1, "an outage must not cost every request a timeout"
    bucket.upload_error = None
    with clock_ahead(31):
        third = d_bolna()(rig, new_tag())
    assert third.resp.status_code == 200 and len(bucket.uploads) == 2
    assert key_of(rig.rows()[-1].uri) in bucket.objects


def test_an_original_that_the_bucket_has_is_read_back_by_reparse(rig, bucket):
    tag = new_tag()
    with Breaker("app.integrations.bolna", "execution_to_record"):
        d_bolna()(rig, tag)
    (row,) = rig.rows()
    assert row.status == "failed" and key_of(row.uri) in bucket.objects
    out = run(reparse.run(apply=True, project=rig.pid))
    assert out["stored"] == 1 and [c.external_id for c in rig.calls()] == [f"exec-{tag}"]


def test_a_bucket_delete_that_fails_leaves_the_row_deleted_and_unreadable_until_a_later_prune_removes_both(rig, bucket):
    gone, old = new_tag(), new_tag()
    d_bolna()(rig, gone)
    d_bolna()(rig, old)
    doomed, aged = (original_of(rig, STORED[0], t) for t in (gone, old))
    age(aged.id, 31)
    bucket.delete_error = ConnectionError("bucket down")
    assert rig.client.delete(f"/api/v1/calls/{conversation_id(rig, STORED[0], gone)}").status_code == 200
    (left,) = [r for r in rig.rows() if r.id == doomed.id]
    assert left.status == "deleted" and key_of(left.uri) in bucket.objects
    run(reparse.run(apply=True, project=rig.pid))
    assert rig.calls("bolna", f"exec-{gone}") == []
    assert isinstance(run(raw_payloads.prune(30)), int)
    assert {r.id for r in rig.rows()} >= {doomed.id, aged.id} and key_of(doomed.uri) in bucket.objects and key_of(aged.uri) in bucket.objects
    bucket.delete_error = None
    run(raw_payloads.prune(30))
    assert {r.id for r in rig.rows()}.isdisjoint({doomed.id, aged.id})
    assert key_of(doomed.uri) not in bucket.objects and key_of(aged.uri) not in bucket.objects


def test_a_row_whose_object_is_already_gone_from_the_bucket_is_pruned(rig, bucket):
    tag = new_tag()
    d_bolna()(rig, tag)
    row = original_of(rig, STORED[0], tag)
    age(row.id, 31)
    del bucket.objects[key_of(row.uri)]
    run(raw_payloads.prune(30))
    assert rig.rows() == []


# the field check does not run for OpenTelemetry

def test_no_field_warning_is_logged_for_opentelemetry(rig, caplog):
    caplog.set_level(logging.WARNING)
    field = f"zzfield{new_tag()}"
    body = otlp_json_body(new_tag())
    body[field] = "x"
    body["resourceSpans"][0]["scopeSpans"][0]["spans"][0][field] = "y"
    assert send_otlp(rig, dumps(body), "application/json").status_code == 200
    time.sleep(1.0)
    assert len(rig.rows()) == 1 and not [r for r in caplog.records if field in r.getMessage()]


# re-parse: scoring, order, the command line, what it does not read

def flat(items) -> list:
    out: list = []
    for item in items:
        out.extend(flat(item) if isinstance(item, (tuple, list)) else [item])
    return out


def test_reparse_with_score_scores_what_it_stored_and_a_dry_run_scores_nothing(rig, offline):
    tag = new_tag()
    failed_bolna(rig, tag)
    offline.clear()
    run(reparse.run(apply=False, score=True, project=rig.pid))
    assert offline == [] and rig.calls() == []
    out = run(reparse.run(apply=True, score=True, project=rig.pid))
    (call,) = rig.calls()
    assert out["stored"] == 1
    until(lambda: call.id in flat(offline), "the stored conversation to be scored")


def test_reparse_without_score_scores_nothing_even_for_a_conversation_it_stored(rig, offline):
    failed_bolna(rig, new_tag())
    offline.clear()
    assert run(reparse.run(apply=True, project=rig.pid))["stored"] == 1
    time.sleep(0.5)
    assert offline == [] and len(rig.calls()) == 1


def test_reparse_reads_the_oldest_payload_first(rig):
    tags = [new_tag() for _ in range(3)]
    failed_bolna(rig, *tags)
    by_ref = {r.refs[0]: r.id for r in rig.rows()}
    for tag, days in zip(tags, (1, 3, 2)):
        age(by_ref[f"exec-{tag}"], days)
    seen: list[str] = []
    with Breaker("app.integrations.bolna", "execution_to_record", when=lambda execution: seen.append(execution["id"]) and False):
        run(reparse.run(apply=True, project=rig.pid))
    assert list(dict.fromkeys(seen)) == [f"exec-{tags[1]}", f"exec-{tags[2]}", f"exec-{tags[0]}"]


def test_reparse_never_reads_a_deleted_original(rig):
    d_bolna()(rig, new_tag())
    (row,) = rig.rows()
    set_columns(row.id, status="deleted")
    out = run(reparse.run(apply=True, project=rig.pid))
    assert out["read"] == 0 and [r.status for r in rig.rows()] == ["deleted"]


def cli(*args: str) -> subprocess.CompletedProcess:
    backend = Path(reparse.__file__).resolve().parent.parent
    return subprocess.run([sys.executable, "-m", "app.reparse", *args], cwd=backend, env=dict(os.environ), capture_output=True, text=True, timeout=180)


def test_the_command_line_writes_nothing_without_apply_and_takes_project_source_status_and_since(rig):
    failed_bolna(rig, new_tag())
    (row,) = rig.rows()
    age(row.id, 10)
    before = rig.rows()
    project = ["--project", str(rig.pid)]
    day = lambda days: (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%d")  # noqa: E731
    dry = cli(*project, "--source", "bolna", "--status", "failed", "--since", day(-15))
    assert dry.returncode == 0, dry.stderr
    assert dry.stdout.strip() and rig.rows() == before and rig.calls() == []
    for filters in (["--source", "elevenlabs"], ["--status", "stored"], ["--since", day(-5)], ["--since", day(1)], ["--project", str(rig.pid + 100000)]):
        skipped = cli(*(filters if filters[0] == "--project" else project + filters), "--apply")
        assert skipped.returncode == 0, skipped.stderr
        assert rig.calls() == [] and rig.rows() == before, filters
    done = cli(*project, "--source", "bolna", "--status", "failed", "--since", day(-15), "--apply")
    assert done.returncode == 0, done.stderr
    assert len(rig.calls()) == 1 and [r.status for r in rig.rows()] == ["stored"]
