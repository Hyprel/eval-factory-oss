# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Every connector, by the `raw_payloads.format` it reads, and what the server does around one that needs the database.

To add a platform: one plugin class here, and a route that calls `raw_payloads.keep` (docs/backend/app/raw_payloads.md).
`raw_payloads.py`, `unread_fields.py` and `reparse.py` know no platform: they ask here. A format with no plugin is still
saved, redacted, pruned and deleted with its conversation.
"""
from __future__ import annotations

from types import CoroutineType
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Agent, CallLog, Project, RawPayload, Span
from .base import ConnectorPlugin, Rejection
from .bolna import BolnaExecution
from .calls_add import CallsAdd
from .elevenlabs import ElevenLabsConversation, ElevenLabsEvent
from .koreai import KoreAiSession
from .observe import Observe
from .otlp import SOURCE as OTLP_SOURCE  # noqa: F401 - re-exported for the OTLP route
from .otlp import OtlpJson, OtlpProtobuf
from .sarvam import SarvamEvent, SarvamInteraction
from .vapi import VapiCall, VapiReport

PLUGINS: dict[str, ConnectorPlugin] = {p.name: p for p in (
    VapiReport(), VapiCall(), ElevenLabsEvent(), ElevenLabsConversation(), BolnaExecution(), KoreAiSession(), SarvamEvent(),
    SarvamInteraction(), Observe(), CallsAdd(), OtlpJson(), OtlpProtobuf())}

# the format a platform's Sync saves each object as; an agent whose provider is not here cannot be synced
SYNC = {"vapi": "vapi_call", "elevenlabs": "elevenlabs_conversation", "bolna": "bolna_execution", "koreai": "koreai_session",
        "sarvam": "sarvam_interaction"}


TRACE_SOURCE = OTLP_SOURCE  # conversations that only traces describe
INTAKE_ONLY_SOURCES = ("api", "otel", "retell")  # only the intake API makes conversations of these
_AUDIO_BY_ID = frozenset({"elevenlabs"})  # their audio is fetched by conversation id, with the platform's key


def audio_by_id(source: str) -> bool:
    return source in _AUDIO_BY_ID


def audio_request(db: Session, source: str, project_id: int, credential_id: Optional[int], external_id: str) -> Optional[tuple[str, dict[str, str]]]:
    """Where to fetch such a conversation's audio, and with what; None for a source that sends a link."""
    if not audio_by_id(source):
        return None
    from .. import recordings, stack
    from ..integrations import elevenlabs as elevenlabs_api

    secret = stack.get_secret(db, project_id, "elevenlabs", credential_id)
    if not secret:
        raise recordings.RecordingError("Add an ElevenLabs key under Settings → Credentials to fetch this recording")
    return f"{elevenlabs_api.base()}/v1/convai/conversations/{external_id}/audio", {"xi-api-key": secret.value}


def resume(source: str, intake: Optional[bool], call_id: int) -> Optional[CoroutineType[Any, Any, Any]]:
    """How a conversation left half-done by a restart is finished; None: it is just scored."""
    if enriches(source):
        from ..services import trace_scoring

        return trace_scoring._score_later(call_id, 0)  # spans that arrive now wait for it to end
    if audio_by_id(source) and not intake:
        from .. import elevenlabs_import

        return elevenlabs_import.resume(call_id)
    return None


def get(name: str) -> Optional[ConnectorPlugin]:
    return PLUGINS.get(name)


def enriches(source: str) -> bool:
    """Whether conversations of this source are built from what adds to others (traces), so another source may take them over."""
    return any(p.enriches_existing for p in PLUGINS.values() if p.source == source)


# around parse: what needs the database


def _setting(agent: Agent, key: str) -> str:
    return str((agent.provider_config or {}).get(key) or "")


def linked_agent(db: Session, project_id: int, name: str, agent_ref: str) -> Optional[Agent]:
    """The project's agent a platform names by its own id, for the formats whose payload does."""
    plugin = PLUGINS.get(name)
    key = {"elevenlabs": "agent_id", "sarvam": "app_id"}.get(plugin.source if plugin else "")
    if not (plugin and key and agent_ref):
        return None
    rows = db.scalars(select(Agent).where(Agent.project_id == project_id, Agent.provider == plugin.source).order_by(Agent.id))
    return next((a for a in rows if _setting(a, key) == agent_ref), None)


def needs_agent(name: str) -> bool:
    """Formats whose conversations are only kept for an agent of this project."""
    return name in ("elevenlabs_event", "sarvam_event")


def options(db: Session, name: str, agent: Optional[Agent], data: dict[str, Any]) -> dict[str, Any]:
    """What `parse` needs that only the server knows: a Sarvam delivery's recording link, built from the agent's settings."""
    if name != "sarvam_event" or agent is None:
        return {}
    from ..routers import sarvam_webhook

    return {"recording_url": sarvam_webhook._recording_link(db, agent, data)}


def retimes(name: str) -> bool:
    """Whether the platform of this format gives no turn times, so they are taken from the audio."""
    plugin = PLUGINS.get(name)
    return plugin is not None and plugin.source == "elevenlabs"


async def retime(name: str, call_id: int) -> None:
    """Before a conversation of this format is scored again: time its turns from the audio, where the platform gives none."""
    if retimes(name):
        from .. import elevenlabs_import

        await elevenlabs_import.add_timings(call_id)


def scrub_call(project_id: int, call: CallLog) -> None:
    """Mask a stored conversation where it is. Its fields are masked together, so a name known from one is masked in all."""
    from .. import intake_mask
    from ..services import conversations as conversation_store

    masked = intake_mask.mask_record(project_id, {"transcript": conversation_store.mirrored(call), "metadata": call.call_metadata,
                                                  "dynamic_variables": call.dynamic_variables, "customer_number": call.customer_number,
                                                  "ended_reason": call.ended_reason, "agent_snapshot": call.agent_snapshot})
    conversation_store.rewrite_mirror(call, masked["transcript"])
    call.call_metadata = masked["metadata"]
    call.dynamic_variables, call.customer_number = masked["dynamic_variables"], masked["customer_number"]
    call.ended_reason, call.agent_snapshot = masked["ended_reason"], masked["agent_snapshot"]
    if call.recording_url and intake_mask._url_has_pii(call.recording_url):
        call.recording_url = "[URL_REDACTED]"


def store_enrichment(db: Session, row: RawPayload, name: str, saved: bytes, body: bytes, score: bool, policy_version: Optional[int],
                     problems: list[Rejection]) -> Optional[list[int]]:
    """Parse a saved trace export again and store it through the span storing code; None when it holds no spans. `body` is
    `saved` as it is stored now: masked, when masking is on. The agents the conversations have now stay. With masking off a
    "[removed]" value never replaces a real one; with it on, conversations stored before are masked, and what is stored
    under an id that masking replaces goes. Returns the conversations to score."""
    from .. import deps, raw_payloads
    from ..config import settings
    from ..routers import otel
    from ..services import ingest as ingestion

    plugin = PLUGINS[name]
    assert isinstance(plugin, (OtlpJson, OtlpProtobuf))
    try:
        spans = plugin.decode(body)
    except otel.Malformed as exc:
        raise ValueError(f"Malformed OTLP request: {exc}") from exc
    if not spans:
        return None
    keys = {(s.trace_id, s.span_id) for s in spans}
    # masking changes some ids and keeps the order of the spans, so the two decodes pair up
    replaced: dict[tuple[str, str], tuple[str, str]] = {}
    before = spans if saved == body else plugin.decode(saved)
    for a, b in zip(before, spans, strict=True):
        if (a.trace_id, a.span_id) != (b.trace_id, b.span_id):
            replaced[a.trace_id, a.span_id] = b.trace_id, b.span_id
    former, sessions = otel._masked_ids(before, spans)
    traces = {t for t, _ in keys} | {t for t, _ in replaced}
    held = {(s.trace_id, s.span_id): (s.call_log_id, s.attributes, s.input, s.output)
            for s in db.scalars(select(Span).where(Span.project_id == row.project_id, Span.trace_id.in_(traces)))}
    agents = {c.id: c.agent_id for c in db.scalars(select(CallLog).where(CallLog.id.in_({h[0] for h in held.values() if h[0]})))}
    project = db.get(Project, row.project_id)
    if project is None:
        raise ValueError("the project is gone")
    touched = otel._store(db, raw_payloads.sender(db, row) or deps.Principal(project=project), spans, None,
                          policy_version=policy_version, problems=problems, replaced=replaced, former=former, sessions=sessions)
    for call in db.scalars(select(CallLog).where(CallLog.id.in_(agents))):
        call.agent_id = agents[call.id] or call.agent_id
    if not score:
        for call in db.scalars(select(CallLog).where(CallLog.id.in_(touched))):
            ingestion._settle(call, False)
    if settings.pii_masking:  # "[removed]" stands: what was stored before masking was on must not come back
        linked = db.scalars(select(Span.call_log_id).where(Span.project_id == row.project_id, Span.trace_id.in_(traces)))
        for call in db.scalars(select(CallLog).where(CallLog.id.in_({*agents, *linked}))):
            scrub_call(row.project_id, call)
    else:
        for (trace, span_id), (_, attributes, text_in, text_out) in held.items():
            if (span := db.scalar(select(Span).where(Span.project_id == row.project_id, Span.trace_id == trace, Span.span_id == span_id))) is not None:
                span.attributes, span.input, span.output = (raw_payloads.keep_real(attributes, span.attributes),
                                                            raw_payloads.keep_real(text_in, span.input), raw_payloads.keep_real(text_out, span.output))
    return touched if score else []
