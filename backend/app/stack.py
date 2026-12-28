# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Resolve the judge model and keys a project uses."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NotRequired, Optional, TypedDict

from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import settings
from .models import Credential, Project
from .providers.llm import DEFAULT_MODELS, LLM_PROVIDERS, LLMConfig, LLMError, refuse_mock
from .security import decrypt_secret


# Brand names for credential providers, for messages people read.
PROVIDER_LABELS = {
    "vapi": "Vapi",
    "elevenlabs": "ElevenLabs",
    "bolna": "Bolna",
    "koreai": "Kore.ai",
    "sarvam": "Sarvam",
    "sarvam_agents": "Sarvam Voice Agents",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "openrouter": "OpenRouter",
    "groq": "Groq",
    "custom_openai": "OpenAI-compatible",
    "vertex_ai": "Google Vertex AI",
    "deepgram": "Deepgram",
    "cartesia": "Cartesia",
    "twilio": "Twilio",
}


def provider_label(provider: str) -> str:
    return PROVIDER_LABELS.get(provider, provider)


class MissingCredential(RuntimeError):
    pass


@dataclass
class Secret:
    value: str
    meta: dict
    id: int


def get_secret(db: Session, project_id: int, provider: str, credential_id: Optional[int] = None) -> Optional[Secret]:
    q = select(Credential).where(Credential.project_id == project_id)
    q = q.where(Credential.id == credential_id) if credential_id else q.where(Credential.provider == provider)
    cred = db.scalars(q.order_by(Credential.id)).first()
    if not cred:
        return None
    return Secret(decrypt_secret(cred.secret_enc), cred.meta or {}, cred.id)


def require_secret(db: Session, project_id: int, provider: str, credential_id: Optional[int] = None) -> Secret:
    s = get_secret(db, project_id, provider, credential_id)
    if not s:
        raise MissingCredential(f"No {provider_label(provider)} credential. Add one under Settings → Credentials.")
    return s


def available_providers(db: Session, project_id: int) -> set[str]:
    return set(db.scalars(select(Credential.provider).where(Credential.project_id == project_id)))


def _judge_provider(project: Project, have: set[str], override: Optional[dict[str, Any]] = None) -> tuple[dict[str, Any], Optional[str]]:
    """The judge settings and the provider judge_llm would use, given the providers the project has keys for."""
    chosen = dict(override or {}) if override and override.get("provider") else dict((project.settings or {}).get("judge_llm") or {})
    return chosen, chosen.get("provider") or next((p for p in LLM_PROVIDERS if p in have), None)


def _chosen_credential(db: Session, project: Project, provider: str, chosen: dict[str, Any]) -> Optional[Credential]:
    """The credential the judge settings name for `provider`, when it still exists, is this project's and is
    of that provider; None means the provider's oldest key, as before. A per-metric override names no key: it uses the
    project's choice when that is of the same provider."""
    cid = chosen.get("credential_id")
    if not cid:
        cid = ((project.settings or {}).get("judge_llm") or {}).get("credential_id")
    if not isinstance(cid, int) or isinstance(cid, bool):
        return None
    cred = db.get(Credential, cid)
    if cred is None or cred.project_id != project.id or cred.provider != provider:
        return None
    return cred


def judge_credential(db: Session, project: Project, override: Optional[dict[str, Any]] = None) -> Optional[Credential]:
    """The credential judge_llm would take its key from (the chosen one, else the provider's oldest), or None."""
    have = available_providers(db, project.id)
    chosen, provider = _judge_provider(project, have, override)
    if not provider or provider == "mock" or provider not in have:
        return None
    return _chosen_credential(db, project, provider, chosen) or db.scalars(
        select(Credential).where(Credential.project_id == project.id, Credential.provider == provider).order_by(Credential.id)).first()


def has_judge_key(db: Session, project: Project) -> bool:
    """Whether judge_llm can find a key and a model for this project, without decrypting anything: the chosen (or first
    available) LLM provider has a credential and a model to use, or the project's judge is the built-in mock."""
    have = available_providers(db, project.id)
    chosen, provider = _judge_provider(project, have)
    if provider == "mock":
        return not settings.hardened  # refused there (judge_llm)
    cred = judge_credential(db, project)
    if provider is None or cred is None:
        return False
    # the same model fallback as judge_llm: chosen, then the credential's own, then the provider default
    return bool(chosen.get("model") or (cred.meta or {}).get("model") or DEFAULT_MODELS["judge"].get(provider, ""))


def judge_name(db: Session, project: Project, override: Optional[dict[str, Any]] = None) -> tuple[str, str]:
    """The provider and model judge_llm would call, without reading a key; "" for what is not chosen yet, and no default
    model for a provider the project has no key for: nothing would be called."""
    chosen, provider = _judge_provider(project, available_providers(db, project.id), override)
    if not provider or provider == "mock":
        return provider or "", provider or ""
    cred = judge_credential(db, project, override)
    return provider, str(chosen.get("model") or (((cred.meta or {}).get("model") or DEFAULT_MODELS["judge"].get(provider, "")) if cred else ""))


def judge_llm(db: Session, project: Project, override: Optional[dict[str, Any]] = None) -> LLMConfig:
    have = available_providers(db, project.id)
    chosen, provider = _judge_provider(project, have, override)
    if not provider:
        raise MissingCredential(
            "No LLM key found. Add an OpenAI, Anthropic, OpenRouter or Groq key under Settings → Credentials."
        )
    if provider == "mock":
        try:
            refuse_mock(provider)
        except LLMError as exc:
            raise MissingCredential(str(exc)) from None
        return LLMConfig("mock", "mock")
    picked = _chosen_credential(db, project, provider, chosen)
    secret = require_secret(db, project.id, provider, picked.id if picked else None)
    model = chosen.get("model") or secret.meta.get("model") or DEFAULT_MODELS["judge"].get(provider, "")
    if not model:
        raise MissingCredential("Choose the judge model under Settings → Models.")
    return LLMConfig(
        provider=provider,
        model=model,
        api_key=secret.value,
        # Vertex's address follows from its project and location; a base_url would send its token elsewhere
        base_url="" if provider == "vertex_ai" else secret.meta.get("base_url", ""),
        meta=secret.meta,
    )


class JudgeKey(TypedDict):
    id: int
    name: str
    provider: str


class StackItem(TypedDict):
    """One part of the stack: `using` and `credential` when it works, `error` when it does not."""

    ok: bool
    using: NotRequired[str]
    credential: NotRequired[Optional[JudgeKey]]
    error: NotRequired[str]


class Stack(TypedDict):
    judge_llm: StackItem


def describe_stack(db: Session, project: Project) -> Stack:
    """What would be used right now, without exposing any secret."""
    try:
        using = judge_llm(db, project).describe()
        cred = judge_credential(db, project)
        # which stored key the judge uses, by name only
        credential: Optional[JudgeKey] = {"id": cred.id, "name": cred.name, "provider": cred.provider} if cred else None
        return {"judge_llm": {"ok": True, "using": using, "credential": credential}}
    except Exception as exc:  # MissingCredential or vault error
        return {"judge_llm": {"ok": False, "error": str(exc)}}
