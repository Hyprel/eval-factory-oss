# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Agents under test."""
from __future__ import annotations

import secrets
from datetime import datetime
from typing import Any, Literal, Optional, TypedDict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import case, delete, func, select, update
from sqlalchemy.orm import Session

from ..services import context
from ..services import sor_ledger
from ..services import scores as score_store
from .. import platform_ids, prompt_versions, stack, windows
from ..db import get_db
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, current, owned
from ..eval import engine
from ..integrations.elevenlabs import ElevenLabsClient, agent_summary
from ..integrations.vapi import AssistantSummary, VapiClient, assistant_summary
from ..models import Agent, AgentRow, AgentVersion, CallLog, ContextSnapshot, Credential, Issue, Metric, Project, Span, utcnow
from ..security import encrypt_secret
from ..simulation import production
from ..test_suites import target as chat_target
from ..enums import Channel, IssueStatus, SorCategory, VersionStatus

router = APIRouter(route_class=DeclaredRoute)
# a queue of human support reps, whose calls are judged but who have no prompt for us to fix
CONTACT_CENTER = platform_ids.CONTACT_CENTER
AGENT_PROVIDERS = ("vapi", "elevenlabs", "bolna", "koreai", "sarvam", platform_ids.CUSTOM, CONTACT_CENTER)
AGENT_CHANNEL_CHOICES = ("auto", "left", "right")
# what a custom agent is created with besides its name and prompt
_CUSTOM_FIELDS = {"channel", "instructions", "knowledge_base", "git_url"}
# what a Sync copies from the platform agent into provider_config; a different platform agent makes them stale (QA-AGT-3)
SYNCED_KEYS = ("first_message", "model", "tools", "synced_at")
# the name an import gives an agent until its first Sync names it after the platform's agent (QA-AGT-1)
IMPORT_PLACEHOLDER = "Imported agent"


def _apply(obj: Agent, body: BaseModel) -> None:
    for key, value in body.model_dump(exclude_unset=True).items():
        setattr(obj, key, value)


class AgentIn(BaseModel):
    name: Optional[str] = Field(default=None, max_length=200)
    # the prompt; on PATCH, left out or null both mean "no change" (an empty string empties it, as a new version)
    description: Optional[str] = None
    # PATCH only: "recorded" when the prompt is sent as it is to record it as a version (the drift notice's button)
    prompt_note: Optional[Literal["recorded"]] = None
    language: Optional[str] = None
    provider: Optional[str] = None
    provider_config: Optional[dict] = None
    credential_id: Optional[int] = None
    # custom agents: "voice" or "chat" (required); `instructions` is another name for `description`, the one prompt
    channel: Optional[str] = None
    instructions: Optional[str] = None
    # marked in the schema only: `deprecated=True` would also warn each time the server reads it to refuse it
    knowledge_base: Optional[str] = Field(default=None, json_schema_extra={"deprecated": True}, description="No longer accepted: text here "
                                          "answers 422. Add knowledge with POST /api/v1/agents/{id}/knowledge. Empty or null is ignored.")
    git_url: Optional[str] = None


class AgentRowOut(AgentRow):
    channel: str


class IssuesByPlace(TypedDict):
    closed: int
    in_progress: int
    needs_person: int
    open: int
    released: int


class AgentStats(TypedDict):
    """What an agent's conversations, issues and live version add to its row (_agent_stats)."""

    conversation_count: int
    scored_count: int
    conversation_pass_rate: Optional[float]
    failed_count: int
    incomplete_count: int
    last_conversation_at: Optional[str]
    recent_days: int
    recent_count: int
    recent_scored: int
    recent_pass_rate: Optional[float]
    issue_count: int
    open_issues: int
    issues: IssuesByPlace
    live_version: Optional[int]


class AgentWithStats(AgentRowOut, AgentStats):
    voice: bool


class AgentUpdated(AgentRowOut):
    reopened: list[int]  # the issues the new prompt put back to open


class Webhook(TypedDict):
    token: str
    path: str


class RemoteAgent(TypedDict):
    """An ElevenLabs agent in the import picker; Vapi's carry more (AssistantSummary)."""

    id: Optional[str]
    name: Optional[str]


def _agent_out(agent: Agent, p: Principal) -> AgentRowOut:
    """Shared secrets never leave the server: callers only learn whether one is set. A Bolna agent's webhook token
    (the credential in its webhook address) is shown to everyone as its last four characters (webhook_token_hint), like
    a credential's hint; signed-in admins read it whole from GET /agents/{id}/webhook, on request."""
    d = agent.as_dict()
    cfg = dict(d.get("provider_config") or {})
    if "secret_enc" in cfg:
        cfg.pop("secret_enc")
        cfg["secret_set"] = True
    if cfg.get("webhook_token"):
        cfg["webhook_token_hint"] = "…" + str(cfg.pop("webhook_token"))[-4:]
    d["provider_config"] = cfg
    return {**d, "channel": str(agent.channel)}


def _seal_config(body: AgentIn, existing: Optional[dict[str, Any]] = None, provider: Optional[str] = None) -> None:
    """Encrypt a submitted shared secret; keep the stored one when the form sends none."""
    if body.provider_config is None:
        return
    cfg = dict(body.provider_config)
    cfg.pop("secret_set", None)
    cfg.pop("secret_enc", None)
    cfg.pop("webhook_token_hint", None)  # output only
    # the webhook token is never taken from a request, whoever sends it: a caller could otherwise pick a token, learn a
    # working webhook address and break the real Bolna integration. The stored one is kept, or one is made
    cfg.pop("webhook_token", None)
    secret = cfg.pop("secret", None)
    if secret:
        cfg["secret_enc"] = encrypt_secret(str(secret))
    elif secret is None and (existing or {}).get("secret_enc"):
        cfg["secret_enc"] = existing["secret_enc"]
    if (body.provider or provider) == "bolna":
        # Bolna posts finished calls to a URL; this token makes that URL unguessable
        cfg["webhook_token"] = (existing or {}).get("webhook_token") or secrets.token_urlsafe(24)
    body.provider_config = cfg


def _chat_target(db: Session, p: Principal, body: AgentIn, existing: Optional[Agent] = None) -> None:
    """provider_config.chat_target: checked when sent, removed by null, kept when the config is sent without it.
    An API key cannot read a credential, so it cannot have one sent to an address of its choosing either."""
    if body.provider_config is None:
        return
    cfg = dict(body.provider_config)
    kept = ((existing.provider_config if existing else None) or {}).get("chat_target")
    if "chat_target" not in cfg:
        if kept:
            cfg["chat_target"] = kept
    elif cfg["chat_target"] is None:
        del cfg["chat_target"]
    else:
        cfg["chat_target"] = chat_target.check(db, p.project_id, chat_target.parse(cfg["chat_target"]), kept)
        target = cfg["chat_target"]
        if p.api_key is not None and target != kept and (target.get("credential_id") or target.get("mode")):
            raise HTTPException(403, "Only a signed-in admin can choose where a chat target key is sent, or set an adapter.")
    body.provider_config = cfg


def _custom_fields(body: AgentIn, existing: Optional[Agent] = None) -> None:
    """Put a custom agent's fields where they are kept: the prompt in `description`, the Git link in `provider_config`."""
    if (body.knowledge_base or "").strip():  # said aloud: kept nowhere now, it would vanish without a word
        raise HTTPException(422, "knowledge_base is no longer accepted. Add knowledge with POST /api/v1/agents/{id}/knowledge.")
    if body.instructions is not None and body.description is None:
        body.description = body.instructions
    if "git_url" in body.model_fields_set:
        kept = body.provider_config if body.provider_config is not None else dict((existing.provider_config if existing else None) or {})
        body.provider_config = {**kept, "git_url": body.git_url or ""}


def _channel(body: AgentIn, provider: Optional[str]) -> Optional[Channel]:
    """The channel a custom agent's request sets, or None when it sets none."""
    if provider != platform_ids.CUSTOM or body.channel is None:
        return None
    if body.channel not in set(Channel):
        raise HTTPException(422, "channel must be voice or chat")
    return Channel(body.channel)


def _check_agent(body: AgentIn, existing: Optional[Agent] = None) -> None:
    if body.provider is not None and body.provider not in AGENT_PROVIDERS:
        raise HTTPException(422, f"provider must be one of {', '.join(AGENT_PROVIDERS)}")
    provider = body.provider or (existing.provider if existing else None)
    if body.provider_config is not None:
        body.provider_config = dict(body.provider_config)
        problem = platform_ids.clean_config(provider, body.provider_config) or platform_ids.index_error(provider, body.provider_config)
    elif existing is not None and body.provider and body.provider != existing.provider:
        # a platform switch keeps the stored config: it must suit the new platform
        kept = dict(existing.provider_config or {})
        problem = platform_ids.clean_config(provider, kept) or platform_ids.index_error(provider, kept)
    else:
        problem = None
    if problem:
        raise HTTPException(422, problem)
    config = body.provider_config if body.provider_config is not None else (existing.provider_config if existing else None)
    if provider == CONTACT_CENTER and config and "default_agent_channel" in config and config["default_agent_channel"] not in AGENT_CHANNEL_CHOICES:
        raise HTTPException(422, "default_agent_channel must be auto, left or right")


def _drop_stale_sync(body: AgentIn, existing: Agent) -> None:
    """A changed platform id (or platform) points the agent at another platform agent: the greeting, model and tools
    synced from the old one no longer apply, so they go until the next Sync. Everything else in the config stays."""
    provider = body.provider or existing.provider
    old_cfg = dict(existing.provider_config or {})
    new_cfg = body.provider_config if body.provider_config is not None else old_cfg
    old_id = old_cfg.get(platform_ids.ID_KEY.get(existing.provider or "", ""))
    new_id = new_cfg.get(platform_ids.ID_KEY.get(provider or "", ""))
    if provider == existing.provider and old_id == new_id:
        return
    if not any(k in new_cfg for k in SYNCED_KEYS):
        return
    body.provider_config = {k: v for k, v in new_cfg.items() if k not in SYNCED_KEYS}


def _require_platform_id(agent: Agent) -> None:
    """422 before any platform call when the agent's id is missing or malformed."""
    problem = platform_ids.sync_error(agent.provider, agent.provider_config)
    if problem:
        raise HTTPException(422, problem)


RECENT_DAYS = 30
ISSUE_PLACE: dict[IssueStatus, Literal["closed", "needs_person", "open", "released"]] = {
    IssueStatus.VERIFIED: "closed", IssueStatus.RESOLVED: "closed", IssueStatus.ESCALATED: "needs_person", IssueStatus.OPEN: "open", IssueStatus.FIXED: "released",
}


def _blank_stats() -> AgentStats:
    return {
        # all time. A conversation is a production one (UAT never counts); the pass rate is over those with a verdict
        # (scored_count): one not scored yet, or incomplete, counts as a conversation but not in the pass rate
        "conversation_count": 0, "scored_count": 0, "conversation_pass_rate": None, "failed_count": 0, "incomplete_count": 0,
        "last_conversation_at": None,
        # the same, for the last RECENT_DAYS days only: the agent header and the Agents list show these
        "recent_days": RECENT_DAYS, "recent_count": 0, "recent_scored": 0, "recent_pass_rate": None,
        # issues by where they sit: closed (confirmed in production), in_progress (open + released), needs_person
        "issue_count": 0, "open_issues": 0, "issues": {"closed": 0, "in_progress": 0, "needs_person": 0, "open": 0, "released": 0},
        "live_version": None,
    }


def _agent_stats(db: Session, project_id: int, agent_id: Optional[int] = None) -> dict[int, AgentStats]:
    """Traffic, loop and version figures per agent, from a few grouped queries (never one per agent).

    UAT conversations (calls to the agent's test copy) never count."""
    when = windows.stamp()
    # the last RECENT_DAYS days as Overview and Online evals count them: from midnight in the project's time zone
    recent = windows.for_project(db.get(Project, project_id), RECENT_DAYS).current(CallLog.started_at.expression)
    applies = score_store.deciding_by_agent(db, project_id)  # none applies: no rate, as on /monitor (only experts' fails would be in it)
    calls = select(
        CallLog.agent_id,
        func.count(CallLog.id),
        func.count(CallLog.success),
        func.sum(case((CallLog.success.is_(True), 1), else_=0)),
        func.sum(case((CallLog.success.is_(False), 1), else_=0)),
        func.max(when),
        func.sum(case((recent, 1), else_=0)),
        func.sum(case((recent & CallLog.success.is_not(None), 1), else_=0)),
        func.sum(case((recent & CallLog.success.is_(True), 1), else_=0)),
        # a metric with a pass rule errored and none failed: out of the pass rate (success is None), counted here
        func.sum(case((CallLog.success.is_(None) & (CallLog.unscored > 0), 1), else_=0)),
    ).where(CallLog.project_id == project_id, production())
    issues = select(Issue.agent_id, Issue.status, func.count(Issue.id)).where(Issue.project_id == project_id)
    live = select(AgentVersion.agent_id, func.max(AgentVersion.number)).where(AgentVersion.project_id == project_id, AgentVersion.status == VersionStatus.LIVE)
    if agent_id is not None:
        calls = calls.where(CallLog.agent_id == agent_id)
        issues = issues.where(Issue.agent_id == agent_id)
        live = live.where(AgentVersion.agent_id == agent_id)

    out: dict[int, AgentStats] = {}

    def row(aid: int) -> AgentStats:
        return out.setdefault(aid, _blank_stats())

    for aid, total, judged, passed, failed, last, r_total, r_judged, r_passed, incomplete in db.execute(calls.group_by(CallLog.agent_id)).all():
        if aid is None:
            continue
        deciding = bool(applies(aid))
        if isinstance(last, datetime):
            last = last.isoformat()
        row(aid).update({
            "conversation_count": total, "scored_count": judged or 0, "conversation_pass_rate": ((passed or 0) / judged) if judged and deciding else None,
            "failed_count": failed or 0, "incomplete_count": incomplete or 0, "last_conversation_at": last,
            "recent_count": r_total or 0, "recent_scored": r_judged or 0, "recent_pass_rate": ((r_passed or 0) / r_judged) if r_judged and deciding else None,
        })
    for aid, status, n in db.execute(issues.group_by(Issue.agent_id, Issue.status)).all():
        d = row(aid)
        d["issue_count"] += n
        bucket = ISSUE_PLACE.get(status)
        if bucket:
            d["issues"][bucket] += n
        if status in (IssueStatus.OPEN, IssueStatus.FIXED):
            d["issues"]["in_progress"] += n
        if status == IssueStatus.OPEN:
            d["open_issues"] += n
    for aid, number in db.execute(live.group_by(AgentVersion.agent_id)).all():
        row(aid)["live_version"] = number
    return out


def _with_stats(agent: Agent, stats: dict[int, AgentStats], p: Principal) -> AgentWithStats:
    cfg = agent.provider_config or {}
    return {
        **_agent_out(agent, p),
        **(stats.get(agent.id) or _blank_stats()),
        # can be phoned: test calls, voice UAT and production check calls
        "voice": agent.provider == "elevenlabs" and bool(cfg.get("agent_id")),
    }


def _agent_state(agent: Agent) -> dict[str, Any]:
    return agent.as_dict(exclude=("loop_jobs",))


def _record_agent(db: Session, p: Principal, verb: str, agent_id: int, name: str, *, before: Any = None, after: Any = None) -> None:
    sor_ledger.record(db, p, action=f"agent.{verb}", category=SorCategory.CONFIGURATION, entity_type="agent", entity_id=agent_id,
                      entity_name=name, summary=f"{verb.capitalize()}d agent '{name}'", before=before, after=after)


@router.get("/agents")
def list_agents(kind: Optional[Literal["ai", "contact_center"]] = None, p: Principal = Depends(current),
                db: Session = Depends(get_db)) -> list[AgentWithStats]:
    """`kind` leaves only AI agents, or only the queues of human reps; without it, both."""
    query = select(Agent).where(Agent.project_id == p.project_id)
    if kind == "contact_center":
        query = query.where(Agent.provider == CONTACT_CENTER)
    elif kind == "ai":
        query = query.where(Agent.provider.is_distinct_from(CONTACT_CENTER))
    agents = db.scalars(query.order_by(Agent.id)).all()
    stats = _agent_stats(db, p.project_id)
    return [_with_stats(a, stats, p) for a in agents]


@router.post("/agents")
def create_agent(body: AgentIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AgentRowOut:
    _custom_fields(body)
    _check_agent(body)
    if body.credential_id:
        owned(db, Credential, body.credential_id, p)
    if not body.name or not body.name.strip():
        raise HTTPException(422, "name is required")
    channel = _channel(body, body.provider)
    if body.provider == CONTACT_CENTER:
        channel = Channel.VOICE
    if body.provider == platform_ids.CUSTOM and channel is None:
        raise HTTPException(422, "channel is required for a custom agent: voice or chat")
    _seal_config(body)
    _chat_target(db, p, body)
    agent = Agent(project_id=p.project_id, name=body.name)
    _apply(agent, AgentIn(**body.model_dump(exclude_unset=True, exclude={"prompt_note", *_CUSTOM_FIELDS})))
    if channel is not None:
        agent.channel = channel
    db.add(agent)
    db.flush()
    _record_agent(db, p, "create", agent.id, agent.name, after=_agent_state(agent))
    db.commit()
    return _agent_out(agent, p)


@router.get("/agents/{agent_id}")
def get_agent(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AgentWithStats:
    agent = owned(db, Agent, agent_id, p)
    return _with_stats(agent, _agent_stats(db, p.project_id, agent.id), p)


@router.get("/agents/{agent_id}/webhook")
def agent_webhook(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Webhook:
    """A Bolna agent's webhook address with its token, for the admin setting it up in Bolna (Reveal and Copy on Setup).
    Only a signed-in admin gets here (permissions.py); every other view of the agent shows the token's last four
    characters only."""
    agent = owned(db, Agent, agent_id, p)
    token = str((agent.provider_config or {}).get("webhook_token") or "")
    if agent.provider != "bolna" or not token:
        raise HTTPException(404, "This agent has no webhook address")
    return {"token": token, "path": f"/api/v1/hooks/bolna/{token}"}


@router.patch("/agents/{agent_id}")
def update_agent(agent_id: int, body: AgentIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AgentUpdated:
    agent = owned(db, Agent, agent_id, p)
    before = _agent_state(agent)
    _custom_fields(body, agent)
    _check_agent(body, agent)
    channel = _channel(body, body.provider or agent.provider)
    if (body.provider or agent.provider) == CONTACT_CENTER:
        channel = Channel.VOICE
    if body.credential_id:
        owned(db, Credential, body.credential_id, p)
    _seal_config(body, agent.provider_config, agent.provider)
    _chat_target(db, p, body, agent)
    _drop_stale_sync(body, agent)
    prompt = body.description if "description" in body.model_fields_set else None
    _apply(agent, AgentIn(**body.model_dump(exclude_unset=True, exclude={"description", "prompt_note", *_CUSTOM_FIELDS})))
    if channel is not None:
        agent.channel = channel
    made = None
    if prompt is not None:  # a prompt edit is a version, with who and when
        note = "Recorded from the agent's current prompt" if body.prompt_note == "recorded" else "Edited in Setup"
        # the version keeps the greeting in use, so its history and a rollback to it show the right one (QA-AGT-4)
        greeting = prompt_versions.current_greeting(agent, prompt_versions.versions_of(db, agent.id))
        made = prompt_versions.record(db, agent, prompt, note, prompt_versions.who(p), first_message=greeting)
    db.flush()
    _record_agent(db, p, "update", agent.id, agent.name, before=before, after=_agent_state(agent))
    db.commit()
    # issues whose released fix the edit removed are open again: say so
    return {**_agent_out(agent, p), "reopened": getattr(made, "reopened", [])}


@router.delete("/agents/{agent_id}")
def delete_agent(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    """Delete the agent and its platform traces; OTLP spans stay with their conversations, which lose the agent too.

    Its own metrics go with it, results included; its conversations keep their other results and get their verdicts
    recomputed as unlinked conversations (project-wide metrics apply to them)."""
    agent = owned(db, Agent, agent_id, p)
    gone, name = _agent_state(agent), agent.name
    own = list(db.scalars(select(Metric.id).where(Metric.project_id == p.project_id, Metric.agent_id == agent_id)))
    affected = set(engine.calls_scored_by(db, own)) | set(db.scalars(select(CallLog.id).where(CallLog.project_id == p.project_id, CallLog.agent_id == agent_id)))
    if own:
        score_store.delete_results(db, metric_ids=own)
    db.delete(agent)
    mine = (Span.project_id == p.project_id, Span.agent_id == agent_id)
    db.execute(delete(Span).where(*mine, Span.source != "otel"))
    db.execute(update(Span).where(*mine).values(agent_id=None))
    db.flush()
    # its knowledge documents went with it; what it ran on stays only where a conversation still points at it
    context.drop_unused(db, p.project_id, ContextSnapshot.agent_id == agent_id)
    db.expire_all()  # the database cascaded the agent's metrics away and unlinked its conversations
    engine.reconcile_calls(db, affected)
    _record_agent(db, p, "delete", agent_id, name, before=gone)
    db.commit()
    return {"ok": True}


@router.post("/agents/{agent_id}/sync")
async def sync_agent(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AgentUpdated:
    """Pull the agent's current prompt and greeting from its platform."""
    agent = owned(db, Agent, agent_id, p)
    platform_ids.require_hosted(agent, "sync")
    cfg = dict(agent.provider_config or {})
    _require_platform_id(agent)
    try:
        if agent.provider == "vapi":
            secret = stack.require_secret(db, p.project_id, "vapi", agent.credential_id)
            info = assistant_summary(await VapiClient(secret.value).get_assistant(cfg.get("assistant_id", "")))
        elif agent.provider == "elevenlabs":
            secret = stack.require_secret(db, p.project_id, "elevenlabs", agent.credential_id)
            info = agent_summary(await ElevenLabsClient(secret.value).get_agent(cfg.get("agent_id", "")))
            agent.language = info.get("language") or agent.language
        else:
            raise HTTPException(422, "Only Vapi and ElevenLabs agents have a prompt to sync (Kore.ai, Sarvam and Bolna agents sync their conversations)")
    except stack.MissingCredential as exc:
        raise HTTPException(422, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        # 424, not 502: Cloudflare replaces a 502's body with its own page, hiding the platform's message
        raise HTTPException(424, str(exc)) from exc
    # the prompt it replaces stays as a version, so a local edit can be got back
    label = "Vapi" if agent.provider == "vapi" else "ElevenLabs"
    # a new greeting with the same prompt is a version too, so each version shows the greeting it had (QA-AGT-4)
    made = prompt_versions.record(db, agent, info["system_prompt"] or agent.description or "", f"Synced from {label}", prompt_versions.who(p),
                                  first_message=info.get("first_message"), greeting_versions=True)
    agent.platform_prompt = info["system_prompt"] or ""  # what the platform holds now; publishing compares with it
    cfg.update({"first_message": info["first_message"], "model": info["model"], "tools": info["tools"], "synced_at": utcnow().isoformat()})
    agent.provider_config = cfg
    # an agent nobody has named yet takes the platform agent's name; one a person named keeps it (QA-AGT-1)
    if info.get("name") and (agent.name == IMPORT_PLACEHOLDER or agent.name.endswith("(from .env)")):
        agent.name = str(info["name"])[:200]
    db.commit()
    return {**_agent_out(agent, p), "reopened": getattr(made, "reopened", [])}


@router.get("/integrations/{provider}/agents")
async def list_remote_agents(provider: str, p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[AssistantSummary] | list[RemoteAgent]:
    """Agents that exist on the platform, for the import picker."""
    try:
        if provider == "vapi":
            secret = stack.require_secret(db, p.project_id, "vapi")
            return [assistant_summary(a) for a in await VapiClient(secret.value).list_assistants()]
        if provider == "elevenlabs":
            secret = stack.require_secret(db, p.project_id, "elevenlabs")
            return [{"id": a.get("agent_id"), "name": a.get("name")} for a in await ElevenLabsClient(secret.value).list_agents()]
    except stack.MissingCredential as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        # 424, not 502: Cloudflare replaces a 502's body with its own page, hiding the platform's message
        raise HTTPException(424, str(exc)) from exc
    raise HTTPException(404, "Unknown integration")


class ImportIn(BaseModel):
    provider: str
    external_id: str


@router.post("/agents/import")
async def import_agent(body: ImportIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AgentUpdated:
    platform_ids.require_hosted(Agent(provider=body.provider), "import")
    key = "assistant_id" if body.provider == "vapi" else "agent_id"
    if body.provider not in ("vapi", "elevenlabs"):
        raise HTTPException(422, "Import is available for Vapi and ElevenLabs")
    cfg = {key: body.external_id}
    problem = platform_ids.clean_config(body.provider, cfg) or platform_ids.sync_error(body.provider, cfg)
    if problem:
        raise HTTPException(422, problem)
    # named after the platform's agent by the Sync below; the placeholder stays only if that Sync fails (and the next names it)
    agent = Agent(project_id=p.project_id, name=IMPORT_PLACEHOLDER, provider=body.provider, provider_config=cfg)
    db.add(agent)
    db.flush()
    _record_agent(db, p, "create", agent.id, f"{body.provider} {body.external_id}", after=_agent_state(agent))
    db.commit()
    return await sync_agent(agent.id, p, db)
