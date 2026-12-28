"""Users and login sessions for the web UI. Passwords are stored as salted PBKDF2 hashes; nothing else is stored."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path

ITER = 240_000
SESSION_HOURS = 12


def default_path() -> Path:
    return Path(os.environ.get("PIIMASK_USERS") or "~/.piimask/users.json").expanduser()


def _hash(pw: str, salt: bytes, iters: int = ITER) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, iters).hex()


class Users:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else default_path()

    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def names(self) -> list[str]:
        return sorted(self._load())

    def role(self, name: str) -> str:
        return self._load().get(name, {}).get("role", "user")

    def listing(self) -> list[dict]:
        d = self._load()
        return [{"name": n, "role": d[n].get("role", "user")} for n in sorted(d)]

    def set(self, name: str, password: str, role: str | None = None):
        name = name.strip()
        if not name or len(password) < 8:
            raise ValueError("username required and password must be at least 8 characters")
        if role not in (None, "admin", "user"):
            raise ValueError("role must be admin or user")
        d = self._load()
        salt = secrets.token_bytes(16)
        old = d.get(name, {})
        # the first account ever created is an admin; changing a password keeps the existing role
        d[name] = {"salt": salt.hex(), "hash": _hash(password, salt), "iters": ITER,
                   "role": role or old.get("role") or ("admin" if not d else "user")}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)

    def remove(self, name: str) -> bool:
        d = self._load()
        if name not in d:
            return False
        if d[name].get("role") == "admin" and sum(1 for u in d.values() if u.get("role") == "admin") <= 1:
            raise ValueError("cannot remove the last admin")
        del d[name]
        self.path.write_text(json.dumps(d), encoding="utf-8")
        return True

    def check(self, name: str, password: str) -> bool:
        u = self._load().get(name.strip())
        salt = bytes.fromhex(u["salt"]) if u else b"\0" * 16          # same work whether or not the user exists
        good = _hash(password, salt, u["iters"] if u else ITER)
        return bool(u) and hmac.compare_digest(good, u["hash"])


class Sessions:
    def __init__(self):
        self._s: dict[str, tuple[str, float]] = {}
        self._fail: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def create(self, user: str) -> str:
        t = secrets.token_urlsafe(32)
        with self._lock:
            self._s[t] = (user, time.time() + SESSION_HOURS * 3600)
        return t

    def user(self, token: str | None) -> str | None:
        with self._lock:
            v = self._s.get(token or "")
            if not v:
                return None
            if v[1] < time.time():
                self._s.pop(token, None)
                return None
            return v[0]

    def drop(self, token: str | None):
        with self._lock:
            self._s.pop(token or "", None)

    def locked(self, ip: str) -> bool:
        with self._lock:
            now = time.time()
            self._fail[ip] = [t for t in self._fail.get(ip, []) if now - t < 300]
            return len(self._fail[ip]) >= 5

    def failed(self, ip: str):
        with self._lock:
            self._fail.setdefault(ip, []).append(time.time())
