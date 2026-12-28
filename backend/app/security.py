# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""API key tokens and the encrypted key vault. Passwords and sessions live in the auth server (auth/server.js)."""
import hashlib
import os
import secrets

from cryptography.fernet import Fernet, InvalidToken

from .config import settings


def new_token(prefix: str = "") -> str:
    return prefix + secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _load_vault_key() -> bytes:
    if settings.vault_key.strip():
        return settings.vault_key.strip().encode()
    if settings.production:  # config.check_production stops this earlier; never mint a key that cannot decrypt anything
        raise SystemExit("voice-bench: refusing to start with ENV=production: VAULT_KEY is not set")
    path = settings.data_dir / "vault.key"
    if path.exists():
        return path.read_bytes().strip()
    key = Fernet.generate_key()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    return key


_fernet = Fernet(_load_vault_key())


def encrypt_secret(value: str) -> str:
    return _fernet.encrypt(value.encode()).decode()


def decrypt_secret(token: str) -> str:
    try:
        return _fernet.decrypt(token.encode()).decode()
    except InvalidToken as exc:
        raise RuntimeError("Stored credential cannot be decrypted with the current vault key") from exc


def mask_secret(value: str) -> str:
    if len(value) <= 8:
        return "•" * len(value)
    return value[:3] + "…" + value[-4:]
