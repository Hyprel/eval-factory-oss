# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""At start: can the vault key in use read what is stored? A wrong one is said in the log. The server still starts, since
conversations and scores need no key, and nothing is deleted: putting the right key back makes everything readable."""
import logging
from typing import NamedTuple

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy import select

from .config import settings
from .db import session_scope
from .models import Agent, Credential
from .security import decrypt_secret

log = logging.getLogger("app.vault")


def _readable(token: str) -> bool:
    try:
        decrypt_secret(token)
    except RuntimeError:
        return False
    return True


def _generated_key_reads(tokens: list[str]) -> bool:
    """Whether data/vault.key, made at the first start and now overruled by a setting, is the right one."""
    try:
        key = Fernet((settings.data_dir / "vault.key").read_bytes().strip())
        for token in tokens:
            key.decrypt(token.encode())
    except (OSError, ValueError, InvalidToken):
        return False
    return True


class Found(NamedTuple):
    stored: int
    unreadable: int
    source: str = ""  # where the key in use came from
    fix: str = ""


def look() -> Found:
    """How many secrets are stored, and how many of them the key in use cannot read."""
    with session_scope() as db:
        tokens = [t for t in db.scalars(select(Credential.secret_enc)) if t]
        tokens += [t for config in db.scalars(select(Agent.provider_config)) if (t := (config or {}).get("secret_enc"))]
    unreadable = [t for t in tokens if not _readable(t)]
    if not unreadable:
        return Found(len(tokens), 0)
    source = settings.vault_key_setting if settings.vault_key else str(settings.data_dir / "vault.key")
    if settings.vault_key and _generated_key_reads(unreadable):
        fix = f"The key in {settings.data_dir / 'vault.key'} reads them: use that one"
    else:
        fix = "Put the key they were saved with back, or enter them again under Settings -> Credentials"
    return Found(len(tokens), len(unreadable), source, fix)


def check() -> int:
    """Logs how many stored secrets cannot be read, and answers that number."""
    found = look()
    if found.unreadable:
        log.error("WRONG VAULT KEY: %d of %d stored credentials cannot be read with the key from %s. %s. Nothing was changed or deleted",
                  found.unreadable, found.stored, found.source, found.fix)
    return found.unreadable
