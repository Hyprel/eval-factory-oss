# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""First-run data: schema, default project, starter content and keys from the environment."""
from __future__ import annotations

import logging
import re
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from . import netguard, vault_check
from .config import refuse_to_start, settings
from .db import engine, session_scope
from .eval.builtin import STARTER_METRICS
from .eval.library import STARTER_CATEGORIES
from .migrate import init_analytics, migrate
from .providers import vertex_auth
from .models import Agent, Credential, Metric, Project
from .enums import CredentialSource
from .security import encrypt_secret, mask_secret
from .services.errors import AnalyticsUnavailable
from .services.scores import recompute_errored_outcomes
from .starter_upgrade import upgrade_deepeval_metrics, upgrade_knowledge_metrics

log = logging.getLogger(__name__)

ENV_KEYS = {
    "openai": "openai_api_key",
    "anthropic": "anthropic_api_key",
    "openrouter": "openrouter_api_key",
    "groq": "groq_api_key",
    "custom_openai": "custom_openai_api_key",
    "vertex_ai": "vertex_ai_service_account_json",
    "elevenlabs": "elevenlabs_api_key",
    "vapi": "vapi_api_key",
    "cartesia": "cartesia_api_key",
    "deepgram": "deepgram_api_key",
}


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:80] or "metric"


def unique_slug(db: Session, project_id: int, name: str) -> str:
    base = slugify(name)
    existing = set(db.scalars(select(Metric.slug).where(Metric.project_id == project_id)))
    slug, n = base, 2
    while slug in existing:
        slug, n = f"{base}_{n}", n + 1
    return slug


class CredentialTaken(Exception):
    """`create_only` found a credential of that provider and name."""


def upsert_credential(db: Session, project_id: int, provider: str, secret: str, *, name: str = "default", meta: dict[str, Any] | None = None, source: CredentialSource = CredentialSource.UI, create_only: bool = False) -> Credential:
    cred = db.scalars(select(Credential).where(Credential.project_id == project_id, Credential.provider == provider, Credential.name == name)).first()
    if cred is not None and create_only:
        raise CredentialTaken
    if cred is None:
        cred = Credential(project_id=project_id, provider=provider, name=name, secret_enc="")
        db.add(cred)
    cred.secret_enc = encrypt_secret(secret)
    # the ends of a key file say nothing; its account name, which is no secret, says which key it is
    cred.hint = vertex_auth.service_account(secret, meta).client_email[:40] if provider == "vertex_ai" else mask_secret(secret)
    cred.meta = meta or cred.meta or {}
    cred.source = source
    return cred


def seed_project(db: Session, project: Project) -> None:
    for spec in STARTER_METRICS:
        exists = db.scalars(select(Metric).where(Metric.project_id == project.id, Metric.builtin_key == spec["builtin_key"])).first()
        if not exists:
            category = STARTER_CATEGORIES.get(spec["builtin_key"], ("", []))[0]
            db.add(Metric(project_id=project.id, slug=unique_slug(db, project.id, spec["name"]), category=category, **spec))
            db.flush()
        elif not exists.category:
            exists.category = STARTER_CATEGORIES.get(spec["builtin_key"], ("", []))[0]


def env_meta(provider: str) -> dict[str, str]:
    """What the settings say besides the key, kept on the credential."""
    if provider == "custom_openai":  # only usable with its base URL and model
        meta = {"base_url": settings.custom_openai_base_url.strip(), "model": settings.custom_openai_model.strip()}
    elif provider == "vertex_ai":
        meta = {"project_id": settings.vertex_ai_project_id.strip(), "location": settings.vertex_ai_location.strip(),
                "model": settings.vertex_ai_model.strip()}
    else:
        return {}
    return {k: v for k, v in meta.items() if v}


def import_env_credentials(db: Session, project: Project) -> list[str]:
    imported = []
    for provider, attr in ENV_KEYS.items():
        value = getattr(settings, attr, "").strip()
        if value:
            meta = env_meta(provider)
            if provider == "vertex_ai":
                try:
                    vertex_auth.service_account(value, meta)
                except vertex_auth.VertexAuthError as exc:
                    log.warning("VERTEX_AI_SERVICE_ACCOUNT_JSON is not used: %s", exc)
                    continue
            if meta.get("base_url"):
                try:
                    netguard.check(meta["base_url"], https_unless_private=True)
                except netguard.NotEncrypted as exc:
                    log.warning("CUSTOM_OPENAI_BASE_URL is refused, so the key is not used: %s", exc)
                    continue
                except netguard.UnsafeURL:
                    pass  # said at every call: it may be a model server that is still starting
            upsert_credential(db, project.id, provider, value, source=CredentialSource.ENV, meta=meta or None)
            imported.append(provider)
    return imported


def adopt_env_judge(project: Project) -> bool:
    """JUDGE_LLM=provider[/model] in .env is the judge for a project that has not chosen one; a choice made in the app wins."""
    text = settings.judge_llm.strip()
    if not text or (project.settings or {}).get("judge_llm"):
        return False
    provider, _, model = text.partition("/")
    chosen = {"provider": provider.strip()}
    if model.strip():
        chosen["model"] = model.strip()
    project.settings = {**(project.settings or {}), "judge_llm": chosen}
    return True


def _backfill_span_agents() -> None:
    """Give OTLP spans their conversation's agent (rows stored before spans had one, or whose call changed agent)."""
    with engine.begin() as conn:
        conn.execute(text("UPDATE spans SET agent_id = call_logs.agent_id FROM call_logs "
                          "WHERE spans.call_log_id = call_logs.id AND spans.agent_id IS DISTINCT FROM call_logs.agent_id"))


def init_db() -> None:
    from .services import backfill  # late: it imports most of the app, and `doctor` imports this module with whatever settings there are

    migrate()
    try:
        init_analytics()
    except AnalyticsUnavailable as exc:
        refuse_to_start(settings, f"ClickHouse (CLICKHOUSE_URL) cannot be used: {exc.detail}")
    _backfill_span_agents()
    with session_scope() as db:
        # errored judge results once counted as passes; re-derive those conversations' outcomes (idempotent)
        recompute_errored_outcomes(db)
    with session_scope() as db:
        upgrade_deepeval_metrics(db)
        upgrade_knowledge_metrics(db)
    with session_scope() as db:
        project = db.scalars(select(Project).order_by(Project.id)).first()
        if project is None:
            project = Project(name="Default project", settings={})
            db.add(project)
            db.flush()
        seed_project(db, project)
        import_env_credentials(db, project)
        adopt_env_judge(project)
        db.flush()
        _seed_env_agents(db, project)
    with session_scope() as db:
        backfill.fix_versions(db, serving=True)
        backfill.queue(db)
    vault_check.check()


def _seed_env_agents(db: Session, project: Project) -> None:
    """Agents named in .env get a ready-to-run entry."""
    if settings.vapi_assistant_id and settings.vapi_api_key:
        aid = settings.vapi_assistant_id.strip()
        if not any((a.provider_config or {}).get("assistant_id") == aid for a in db.scalars(select(Agent).where(Agent.project_id == project.id, Agent.provider == "vapi"))):
            db.add(Agent(project_id=project.id, name="Vapi assistant (from .env)", provider="vapi", provider_config={"assistant_id": aid},
                         description="Imported from VAPI_ASSISTANT_ID. Open the agent and press “Sync from Vapi” to pull its prompt."))
    if settings.elevenlabs_agent_id and settings.elevenlabs_api_key:
        aid = settings.elevenlabs_agent_id.strip()
        if not any((a.provider_config or {}).get("agent_id") == aid for a in db.scalars(select(Agent).where(Agent.project_id == project.id, Agent.provider == "elevenlabs"))):
            db.add(Agent(project_id=project.id, name="ElevenLabs agent (from .env)", provider="elevenlabs", provider_config={"agent_id": aid},
                         description="Imported from ELEVENLABS_AGENT_ID. Open the agent and press “Sync from ElevenLabs” to pull its prompt."))
