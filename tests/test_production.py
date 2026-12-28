# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Production behaviour: readiness, the client address passed to the auth server, refusing to start
without secrets or origins, and work in flight marked interrupted when the server stops."""
import os
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from app import main, security
from app.config import Settings, check_production, settings
from app.db import session_scope
from app.main import app
from app.models import Agent, CallLog, Project, SimRun
from app.routers import auth as auth_router
from app.services import scoring, sim_jobs
from app.services.jobs import INTERRUPTED
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parents[1]
GOOD = {"vault_key": Fernet.generate_key().decode(), "app_url": "https://bench.example.test", "cors_origins": "https://bench.example.test",
        "cf_access_team_domain": "team.example.test", "cf_access_aud": "a" * 64}


def fake_auth(handler):
    return httpx.AsyncClient(base_url="http://auth.test", transport=httpx.MockTransport(handler))


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_health_ok_when_db_and_auth_answer(client, monkeypatch):
    seen = []
    monkeypatch.setattr(auth_router, "_AUTH", fake_auth(lambda r: seen.append(r.url.path) or httpx.Response(200, json={"ok": True})))
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "db": "ok", "auth": "ok"}
    assert seen == ["/healthz"]


def test_health_503_when_db_is_down(client, monkeypatch):
    monkeypatch.setattr(auth_router, "_AUTH", fake_auth(lambda r: httpx.Response(200, json={"ok": True})))
    dead = create_engine("postgresql+psycopg://x:x@127.0.0.1:1/x", connect_args={"connect_timeout": 2})
    monkeypatch.setattr(main, "engine", dead)
    resp = client.get("/api/health")
    assert resp.status_code == 503
    assert resp.json() == {"ok": False, "db": "down", "auth": "ok"}


def test_health_503_when_auth_is_down(client, monkeypatch):
    def refuse(_):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(auth_router, "_AUTH", fake_auth(refuse))
    resp = client.get("/api/health")
    assert resp.status_code == 503
    assert resp.json() == {"ok": False, "db": "ok", "auth": "down"}


@pytest.fixture()
def auth_headers(monkeypatch):
    seen: dict = {}

    def handler(request: httpx.Request):
        seen.update(request.headers)
        return httpx.Response(200, json={})

    monkeypatch.setattr(auth_router, "_AUTH", fake_auth(handler))
    return seen


def test_proxy_never_forwards_the_callers_xff(client, auth_headers, monkeypatch):
    """cf-connecting-ip is believed only with a valid Cloudflare Access JWT (tests/test_access_and_ssrf.py)."""
    monkeypatch.setattr(settings, "client_ip_header", "cf-connecting-ip")
    client.get("/api/auth/get-session", headers={"x-forwarded-for": "6.6.6.6", "cf-connecting-ip": "203.0.113.7"})
    assert auth_headers["x-forwarded-for"] not in ("6.6.6.6", "203.0.113.7")


def test_proxy_ignores_a_header_that_is_not_an_ip(client, auth_headers, monkeypatch):
    monkeypatch.setattr(settings, "client_ip_header", "cf-connecting-ip")
    client.get("/api/auth/get-session", headers={"x-forwarded-for": "6.6.6.6", "cf-connecting-ip": "evil, 1.2.3.4"})
    # falls back to the socket peer (TestClient's is the name "testclient", not an address): nothing usable
    assert auth_headers["x-forwarded-for"] == ""


def test_proxy_outside_production_uses_the_peer_not_headers(client, auth_headers, monkeypatch):
    monkeypatch.setattr(settings, "client_ip_header", "")
    assert settings.ip_header == ""
    client.get("/api/auth/get-session", headers={"x-forwarded-for": "6.6.6.6", "cf-connecting-ip": "203.0.113.7"})
    assert auth_headers["x-forwarded-for"] not in ("6.6.6.6", "203.0.113.7")


def test_production_trusts_cf_connecting_ip_by_default():
    assert Settings(_env_file=None, env="production", **GOOD).ip_header == "cf-connecting-ip"
    assert Settings(_env_file=None, env="").ip_header == ""


# production refuses to start half-configured


def test_development_needs_nothing():
    check_production(Settings(_env_file=None, env="", vault_key="", app_url=""))


def test_production_with_everything_starts():
    check_production(Settings(_env_file=None, env="production", **GOOD))


@pytest.mark.parametrize(("change", "word"), [
    ({"vault_key": ""}, "VAULT_KEY is not set"),
    ({"vault_key": "not-a-key"}, "VAULT_KEY is not a valid"),
    ({"app_url": "http://bench.example.test"}, "APP_URL"),
    ({"cors_origins": "http://localhost:5173"}, "CORS_ORIGINS"),
])
def test_production_refuses(change, word):
    with pytest.raises(SystemExit) as exc:
        check_production(Settings(_env_file=None, env="production", **{**GOOD, **change}))
    assert word in str(exc.value)
    assert str(exc.value).startswith("voice-bench: refusing to start with ENV=production")


def test_production_needs_cors_origins_given_not_defaulted():
    s = Settings(_env_file=None, env="production", vault_key=GOOD["vault_key"], app_url=GOOD["app_url"])
    assert any("CORS_ORIGINS" in p for p in s.production_problems())


def test_production_never_generates_a_vault_key(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "env", "production")
    monkeypatch.setattr(settings, "vault_key", "")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    with pytest.raises(SystemExit, match="VAULT_KEY"):
        security._load_vault_key()
    assert not (tmp_path / "vault.key").exists()


def _env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("VAULT_KEY", "BETTER_AUTH_SECRET")}
    return env | {"ENV": "production", "APP_URL": GOOD["app_url"], "CORS_ORIGINS": GOOD["cors_origins"]} | extra


def test_app_exits_with_one_line_without_vault_key(tmp_path):
    out = subprocess.run([sys.executable, "-c", "import app.main"], cwd=ROOT / "backend", capture_output=True, text=True,
                         env=_env(VAULT_KEY="", DATA_DIR=str(tmp_path)), timeout=120)
    assert out.returncode == 1
    assert out.stderr.strip().splitlines()[-1].startswith("voice-bench: refusing to start with ENV=production: VAULT_KEY is not set")
    assert not (tmp_path / "vault.key").exists()


AUTH_READY = shutil.which("node") and (ROOT / "auth" / "node_modules" / "better-auth").exists()


@pytest.mark.skipif(not AUTH_READY, reason="needs node and pnpm --dir auth install")
@pytest.mark.parametrize(("extra", "word"), [
    ({}, "BETTER_AUTH_SECRET is not set"),
    ({"BETTER_AUTH_SECRET": "x" * 40, "APP_URL": "http://127.0.0.1:8765"}, "APP_URL must be"),
    ({"BETTER_AUTH_SECRET": "x" * 40, "CORS_ORIGINS": ""}, "CORS_ORIGINS must"),
])
def test_auth_server_exits_with_one_line(tmp_path, extra, word):
    out = subprocess.run(["node", "server.js"], cwd=ROOT / "auth", capture_output=True, text=True, timeout=60,
                         env=_env(DATA_DIR=str(tmp_path), DATABASE_URL="postgresql://x:x@127.0.0.1:1/x", **extra))
    assert out.returncode == 1
    assert out.stderr.strip().startswith("voice-bench auth: refusing to start with ENV=production")
    assert word in out.stderr
    assert not (tmp_path / "auth.secret").exists()


def _in_flight() -> dict:
    with session_scope() as db:
        project = Project(name="shutdown test")
        db.add(project)
        db.flush()
        agent = Agent(project_id=project.id, name="a", provider="mock")
        db.add(agent)
        db.flush()
        rows = {
            "sim": SimRun(project_id=project.id, agent_id=agent.id, status="calling"),
            "scoring": CallLog(project_id=project.id, external_id="a", status="evaluating"),
            "transcribing": CallLog(project_id=project.id, external_id="b", status="transcribing"),
            "done": CallLog(project_id=project.id, external_id="c", status="completed"),
        }
        db.add_all(rows.values())
        db.flush()
        return {k: (type(v), v.id) for k, v in rows.items()}


def _status(ids: dict) -> dict:
    with session_scope() as db:
        return {k: (db.get(model, i).status, db.get(model, i).error) for k, (model, i) in ids.items()}


async def _look_twice() -> dict:
    """What the slow worker's sweep does some minutes after a server went away for good."""
    ids = _in_flight()
    await main.shutdown()  # the web server itself changes nothing
    assert _status(ids)["scoring"][0] == "evaluating"
    for look in (sim_jobs.reconcile, scoring.reconcile, scoring.reconcile):
        look()
    return ids


async def test_production_shutdown_marks_work_in_flight_interrupted(monkeypatch):
    for module in (sim_jobs, scoring):
        monkeypatch.setattr(module, "RECONCILE_AFTER", timedelta(0))
    monkeypatch.setattr(settings, "env", "production")
    got = _status(await _look_twice())
    assert got["sim"] == ("failed", INTERRUPTED)
    assert got["scoring"][0] == "stored"  # it has no words to score
    assert got["transcribing"] == ("failed", scoring.INTERRUPTED)
    assert got["done"][0] == "completed"


async def test_development_shutdown_leaves_shared_db_rows_alone(monkeypatch):
    """Young work is left alone: its job, or the server that does it, may be about to say so."""
    monkeypatch.setattr(settings, "env", "")
    got = _status(await _look_twice())
    assert got["sim"][0] == "calling" and got["scoring"][0] == "evaluating" and got["transcribing"][0] == "transcribing"
