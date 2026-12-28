# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Create (or reuse) a local dev account with a project of its own, and print an API key for that project.
The account and the key are kept in data/dev-login.json, which is git-ignored. Needs the app and the auth server running.

`open_session` and `new_api_key` are shared with scripts/e2e_seed.py."""
import json
import secrets
import sys
from contextlib import closing
from pathlib import Path

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"
store = Path(__file__).resolve().parents[1] / "data" / "dev-login.json"


def _works(key: str) -> bool:
    """Whether the server still accepts this API key."""
    return httpx.get(f"{BASE}/api/v1/auth/me", headers={"X-API-Key": key}).status_code == 200


def open_session(base: str, creds: dict[str, str], *, name: str = "Dev", project: str = "Dev project", slug_prefix: str = "dev",
                 new_account: bool = False) -> httpx.Client:
    """A client signed in through the app's /api/auth proxy (signing up the first time) with a project open: the
    account's first project, or a new one called `project`. `new_account` signs up without trying to sign in first
    (one request fewer against the sign-in rate limit). The caller closes it."""
    c = httpx.Client(base_url=base, headers={"Origin": base}, timeout=30)
    try:
        if new_account or c.post("/api/auth/sign-in/email", json=creds).status_code != 200:
            c.post("/api/auth/sign-up/email", json={**creds, "name": name}).raise_for_status()
        if not c.get("/api/auth/get-session").json().get("organization"):
            c.post("/api/auth/organization/create", json={"name": project, "slug": f"{slug_prefix}-{secrets.token_hex(3)}"}).raise_for_status()
    except BaseException:
        c.close()
        raise
    return c


def new_api_key(c: httpx.Client, name: str) -> str:
    """An Admin API key for the signed-in client's open project (the scripts read and change things with it)."""
    r = c.post("/api/v1/api-keys", json={"name": name, "scope": "admin"})
    r.raise_for_status()
    return r.json()["key"]


def _new_key(creds: dict[str, str]) -> str:
    """Sign in (signing up the first time), open a project, and make an API key in it."""
    with closing(open_session(BASE, creds)) as c:
        return new_api_key(c, "dev_login.py")


def login() -> str:
    saved = json.loads(store.read_text()) if store.exists() else {}
    if saved.get("api_key") and _works(saved["api_key"]):
        return saved["api_key"]
    creds = {"email": saved.get("email", "dev@callbench.local"), "password": saved.get("password") or secrets.token_urlsafe(18)}
    key = _new_key(creds)
    store.write_text(json.dumps({**creds, "api_key": key}))
    store.chmod(0o600)
    return key


if __name__ == "__main__":
    print(login())
