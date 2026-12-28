# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The id that ties an agent to its assistant, agent or project on Vapi, ElevenLabs, Bolna, Kore.ai or Sarvam.

Without it the platforms' list endpoints return every call on the account, so call sync must refuse to run. The id
also ends up in request paths (`/assistant/{id}`), so only plain id characters are accepted.
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Optional

from .services.errors import Conflict, Invalid

if TYPE_CHECKING:
    from .models import Agent

ID_KEY = {"vapi": "assistant_id", "elevenlabs": "agent_id", "bolna": "agent_id", "koreai": "project_id", "sarvam": "app_id"}
ID_LABEL = {"vapi": "Vapi assistant ID", "elevenlabs": "ElevenLabs agent ID", "bolna": "Bolna agent ID", "koreai": "Kore.ai project ID", "sarvam": "Sarvam agent ID (app id)"}
PLATFORM = {"vapi": "Vapi", "elevenlabs": "ElevenLabs", "bolna": "Bolna", "koreai": "Kore.ai", "sarvam": "Sarvam"}
UAT_BY_VOICE = ("elevenlabs",)  # platforms where the loop can phone a test copy of the agent (routers/simulate.py)


def no_uat(provider: Optional[str], cfg: Optional[dict[str, Any]]) -> str:
    """The platform's name when the agent runs on one the loop cannot place UAT calls on, else "". A replay never
    touches that platform's agent, so it is not a UAT run of it."""
    if provider not in ID_KEY or provider in UAT_BY_VOICE or not (cfg or {}).get(ID_KEY[provider]):
        return ""
    return PLATFORM[provider]

_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_PLAIN_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_NUL_ESCAPE = re.compile(r"(?<!\\)(?:\\\\)*\\u0000")  # in JSON text, where an escaped backslash before u0000 makes it plain letters
_HALF_PAIR = re.compile("[\ud800-\udfff]")


def format_error(provider: Optional[str], value: Any) -> Optional[str]:
    """Why `value` is not a usable id for `provider`, or None when it is (or the provider has no id)."""
    if provider not in ID_KEY:
        return None
    label = ID_LABEL[provider]
    if not isinstance(value, str) or not _PLAIN_ID.match(value):
        return f"The {label} may only contain letters, digits, '-' and '_' (at most 128 characters)."
    if provider == "vapi" and not _UUID.match(value):
        return f"The {label} must be the assistant's UUID from the Vapi dashboard, like 00000000-0000-0000-0000-000000000000."
    return None


def clean_config(provider: Optional[str], cfg: Optional[dict[str, Any]]) -> Optional[str]:
    """Trim the id in `cfg` in place (a blank one is removed) and return why it is unusable, or None."""
    key = ID_KEY.get(provider or "")
    if key is None or cfg is None or key not in cfg:
        return None
    value = cfg[key]
    if value is None or (isinstance(value, str) and not value.strip()):
        cfg.pop(key)
        return None
    if isinstance(value, str):
        value = cfg[key] = value.strip()
    return format_error(provider, value)


def index_error(provider: Optional[str], cfg: Optional[dict[str, Any]]) -> Optional[str]:
    """Why Postgres could not read this config for the webhook token index, or None. The index covers Bolna agents only."""
    if provider != "bolna" or cfg is None:
        return None
    text = json.dumps(cfg, ensure_ascii=False)
    if _NUL_ESCAPE.search(text) or _HALF_PAIR.search(text):
        return "The agent's settings hold a character that cannot be saved (a NUL, or half of an emoji). Remove it and save again."
    return None


def sync_error(provider: Optional[str], cfg: Optional[dict[str, Any]]) -> Optional[str]:
    """Why calls cannot be pulled for an agent with this config, or None when its id is set and well formed."""
    key = ID_KEY.get(provider or "")
    if key is None:
        return None
    value = (cfg or {}).get(key)
    if not value:
        return (f"This agent has no {ID_LABEL[provider]}. Add it on the agent's page first: without it every call on the "
                f"{PLATFORM[provider]} account would be imported.")
    return format_error(provider, value)


CUSTOM = "custom"  # an agent that runs in the team's own code: no platform holds it


def require_hosted(agent: "Agent", action: str) -> None:
    """409 for what only a platform's agent can do."""
    if agent.provider == CUSTOM:
        raise Conflict(f"This agent runs in your own code, so Eval Factory cannot {action} it.")


# a queue of human support reps (routers/catalog.py)
CONTACT_CENTER = "contact_center"


def require_prompt(agent: "Agent") -> None:
    """422 for a fix of a human queue, which has no prompt. 409 for a fix of a custom agent that has no prompt: there is
    nothing to draft from, and nowhere to fetch one."""
    if agent.provider == CONTACT_CENTER:
        raise Invalid("Prompt fixes are not available for human contact center queues")
    if agent.provider == CUSTOM and not (agent.description or "").strip():
        raise Conflict("Add this agent's prompt under Setup first: the fix is drafted from it, for you to copy into your code.")
