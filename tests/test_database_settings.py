# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The database and secret-file settings, on real Postgres servers of the test's own: one that speaks TLS only, one that is
SQL_ASCII, without TLS and in another time zone. The cases are shared with auth/database-settings.test.js, so that both
services read the same settings the same way. Needs `initdb` (a Postgres server's programs) and `openssl`."""
import json
import logging
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import psycopg
import pytest
import yaml
from app import database_check, vault_check
from app.config import Settings, check_production, settings
from app.database_url import Database
from app.db import session_scope
from app.migrate import migrate
from app.models import Agent, Credential, Project
from app.security import encrypt_secret
from cryptography.fernet import Fernet
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CASES = json.loads((FIXTURES / "database_settings.json").read_text())
NAMES = ("DATABASE_URL", "DATABASE_URL_FILE", "DATABASE_CA_FILE", "DATABASE_URL_SETTING", "DEFAULT_DATABASE_URL", "DEFAULT_DATABASE_PASSWORD")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def servers(tmp_path_factory):
    """{"dir": the certificates' folder, "tls" / "ascii" / "closed": port}"""
    folder = tmp_path_factory.mktemp("pg")
    ports = {"tls": free_port(), "ascii": free_port(), "closed": free_port()}
    script = str(FIXTURES / "postgres_servers.sh")
    made = subprocess.run([script, "start", str(folder), str(ports["tls"]), str(ports["ascii"])], capture_output=True, text=True, timeout=120)
    try:
        if made.returncode == 3 and not os.environ.get("CI"):  # in CI a skip would look like a pass
            pytest.skip(made.stderr.strip())
        assert made.returncode == 0, made.stderr
        (folder / "broken.pem").write_text("-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n")
        (folder / "url").write_text("postgresql://u:p@from-file/d\n")
        (folder / "empty").write_text("\n")
        yield {"dir": folder, **ports}
    finally:
        subprocess.run([script, "stop", str(folder)], capture_output=True, timeout=60)


def configured(monkeypatch, env: dict) -> Settings:
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return Settings(_env_file=None)


def filled(sentence: str, **known) -> str:
    for name, value in (CASES["says"] | known).items():
        sentence = sentence.replace("{" + name + "}", str(value))
    return sentence if "{at}" not in sentence else sentence.replace("{at}", known["at"])


def address(servers, case) -> tuple[dict, str]:
    """(the settings of a `connect` case, host:port)"""
    server, host = case["at"].split()
    password = case.get("password", CASES["password"])
    url = f"postgresql://app{':' + password if password else ''}@{host}:{servers[server]}/{case.get('db', 'ready')}"
    if case.get("mode"):
        url += f"?sslmode={case['mode']}"
    return {"DATABASE_URL": url, "DATABASE_CA_FILE": str(servers["dir"] / case["ca"]) if case.get("ca") else ""}, f"{host}:{servers[server]}"


@pytest.mark.parametrize("case", CASES["read"], ids=lambda c: json.dumps(c["env"])[:90])
def test_the_settings_are_read_as_the_shared_cases_say(servers, monkeypatch, case):
    folder = str(servers["dir"])
    s = configured(monkeypatch, {k: v.replace("{ca}", folder) for k, v in case["env"].items()})
    if "problem" in case:
        assert s.database_and_file_problems() == [filled(case["problem"], ca=folder)]
        with pytest.raises(SystemExit) as stop:
            check_production(s)
        assert str(stop.value).startswith("voice-bench: refusing to start: ") and "\n" not in str(stop.value)
        assert "hunter2" not in str(stop.value)
        return
    assert s.database_and_file_problems() == []
    db = s.database
    got = {"host": db.host, "port": db.port, "name": db.name, "mode": db.sslmode, "setting": db.setting, "user": db.connect.get("user"), "password": db.connect.get("password")}
    assert got | case["is"] == got
    assert "hunter2" not in repr(db)


@pytest.mark.parametrize("case", CASES["connect"], ids=lambda c: " ".join(str(v) for v in c.values())[:90])
def test_connecting_answers_as_the_shared_cases_say(servers, monkeypatch, case):
    env, at = address(servers, case)
    db = configured(monkeypatch, env).database
    assert database_check.problem(db) == filled(case.get("problem", ""), at=at)
    if "problem" not in case:
        with create_engine(db.url, connect_args=db.tls).connect() as conn:  # as db.py does
            assert conn.scalar(text("SELECT ssl FROM pg_stat_ssl WHERE pid = pg_backend_pid()")) is case["tls"]


def test_an_older_postgres_is_refused(servers, monkeypatch):
    db = configured(monkeypatch, address(servers, {"at": "ascii localhost"})[0]).database
    monkeypatch.setattr(database_check, "MIN_VERSION", 99)  # no old server at hand: the running one is made too old
    assert re.fullmatch(r"the database runs Postgres \d\d: version 99 or newer is needed", database_check.problem(db))


def test_the_bundled_database_with_a_changed_password_names_the_setting(servers, monkeypatch):
    url = f"postgresql://app:changed@localhost:{servers['ascii']}/ready"
    said = database_check.problem(configured(monkeypatch, {"DEFAULT_DATABASE_URL": url}).database)
    assert "password in POSTGRES_PASSWORD" in said and "keeps the password of its first start" in said
    beside = {"DEFAULT_DATABASE_URL": url.replace(":changed", ""), "DEFAULT_DATABASE_PASSWORD": "p@ss/w:rd#?%&+ \"é'"}  # as compose.yaml gives it
    assert database_check.problem(configured(monkeypatch, beside).database) == ""


POOLS = """
import sys
from app.db import engine
from app.migrate import migrate
from sqlalchemy import text
for name, use in (("engine", lambda: engine.connect().execute(text("SELECT ssl FROM pg_stat_ssl WHERE pid = pg_backend_pid()")).scalar()), ("migrate", migrate)):
    try:
        print(name, use())
    except Exception as exc:
        print(name, "refused:", "certificate verify failed" in str(exc) or "does not match host name" in str(exc))
"""


@pytest.mark.parametrize(("case", "engine", "migrated"), [
    ({"at": "tls localhost", "ca": "ca.pem"}, "engine True", "migrate None"),
    ({"at": "tls localhost", "ca": "other-ca.pem"}, "engine refused: True", "migrate refused: True"),
    ({"at": "tls 127.0.0.1", "ca": "ca.pem"}, "engine refused: True", "migrate refused: True"),
    ({"at": "tls localhost", "mode": "verify-full"}, "engine refused: True", "migrate refused: True"),
], ids=["right CA", "wrong CA", "wrong name", "public CAs only"])
def test_the_connections_the_app_uses_check_the_certificate(servers, tmp_path, case, engine, migrated):
    """The app's own engine, past the start check."""
    ran = start(tmp_path, POOLS, address(servers, case)[0] | {"ENV": ""})
    assert ran.stdout.splitlines() == [engine, migrated], ran.stderr[-2000:]


def test_a_secret_pasted_into_a_file_setting_is_not_printed(monkeypatch):
    configured(monkeypatch, {})
    for name in ("vault_key_file", "database_url_file"):
        with pytest.raises(SystemExit) as stop:
            check_production(Settings(_env_file=None, **{name: "hunter2-and-more="}))
        assert f"{name.upper()} must be a path to a file" in str(stop.value) and "hunter2" not in str(stop.value)


def test_a_password_in_a_driver_message_is_masked(servers, monkeypatch):
    db = configured(monkeypatch, address(servers, {"at": "ascii localhost"})[0]).database
    assert db.connect["password"] not in database_check.connect_problem(f"odd: {db.connect['password']}", db)


def test_a_tls_handshake_failure_while_checking_the_certificate_names_the_authority():
    """libpq on some OpenSSL builds reports a rejected certificate as a padding or decrypt error."""
    checked = Database(host="customer-db", port=5432, name="bench", sslmode="verify-full", setting="DATABASE_URL", connect={})
    unchecked = Database(host="customer-db", port=5432, name="bench", sslmode="prefer", setting="DATABASE_URL", connect={})
    said = database_check.connect_problem("connection failed: SSL error: invalid padding", checked)
    assert "not signed by a trusted authority" in said
    assert "invalid padding" in database_check.connect_problem("connection failed: SSL error: invalid padding", unchecked)
    modulus = database_check.connect_problem("connection failed: SSL error: data too large for modulus", checked)
    assert "not signed by a trusted authority" in modulus
    assert "data too large for modulus" in database_check.connect_problem("connection failed: SSL error: data too large for modulus", unchecked)


START = """
import logging
from app.main import app
from fastapi.testclient import TestClient
from app.db import engine, session_scope
from sqlalchemy import text
with TestClient(app) as client:
    assert client.get("/api/v1/features").status_code == 200
    with session_scope() as db:
        print(db.scalar(text("SHOW timezone")), db.scalar(text("SELECT count(*) FROM projects")), db.scalar(text("SELECT now()")).utcoffset())
"""


def child_env(tmp_path, env: dict) -> dict:
    kept = {k: v for k, v in os.environ.items() if k not in (*NAMES, "VAULT_KEY", "VAULT_KEY_FILE")}
    return kept | {"ENV": "selfhost", "APP_URL": "http://localhost:8080", "CORS_ORIGINS": "http://localhost:8080", "ALLOW_CUSTOM_CODE": "false", "DATA_DIR": str(tmp_path)} | env


def start(tmp_path, code: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT / "backend", env=child_env(tmp_path, env), capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("case", [{"at": "tls localhost", "ca": "ca.pem"}, {"at": "ascii localhost"}], ids=["tls", "other time zone"])
def test_the_app_starts_as_an_ordinary_user_in_a_schema_of_its_own(servers, tmp_path, case):
    """`app` is no superuser, may not write to `public`, and another application has a `projects` table there."""
    env, at = address(servers, case)
    url_file = tmp_path / "url"
    url_file.write_text(env.pop("DATABASE_URL") + "\n")
    ran = start(tmp_path, START, env | {"DATABASE_URL_FILE": str(url_file)})
    assert ran.returncode == 0, ran.stderr[-3000:]
    assert ran.stdout.split() == ["UTC", "1", "0:00:00"]
    admin = f"host=127.0.0.1 port={at.split(':')[1]} user=postgres dbname=ready"
    with psycopg.connect(admin) as conn:
        made = conn.execute("SELECT count(*) FROM pg_tables WHERE schemaname = 'app'").fetchone()[0]
        theirs = {r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    assert made > 20 and theirs == {"member", "projects"}


@pytest.mark.parametrize("code", ["import app.main", "import runpy; runpy.run_module('app.migrate', run_name='__main__')"], ids=["app", "migrate"])
def test_a_database_it_cannot_use_stops_the_start_with_one_line(servers, tmp_path, code):
    env, _ = address(servers, {"at": "ascii localhost", "db": "ascii"})
    ran = start(tmp_path, code, env)
    assert ran.returncode == 1
    lines = [line for line in ran.stderr.strip().splitlines() if "voice-bench:" in line or "Traceback" in line]
    assert len(lines) == 1 and lines[0].startswith("voice-bench: refusing to start with ENV=selfhost: the database ascii is encoded as SQL_ASCII")
    assert "p@ss" not in ran.stderr and CASES["password"] not in ran.stderr


# secrets in files, and the vault key


def test_the_vault_key_from_a_file(tmp_path):
    key, path = Fernet.generate_key().decode(), tmp_path / "vault"
    path.write_text(f"{key}\n")

    def read(**given) -> Settings:
        return Settings(_env_file=None, env="selfhost", app_url="https://x.test", cors_origins="https://x.test", allow_custom_code=False, **given)

    assert read(vault_key_file=str(path)).vault_key == key and read(vault_key_file=str(path)).production_problems() == []
    assert read(vault_key="  ", vault_key_file=str(path)).vault_key == key  # blank is unset
    for given, said in (({"vault_key": key, "vault_key_file": str(path)}, "VAULT_KEY and VAULT_KEY_FILE are both set"),
                        ({"vault_key_file": str(tmp_path / "nope")}, "VAULT_KEY_FILE: cannot read")):
        with pytest.raises(SystemExit) as stop:
            check_production(read(**given))
        assert said in str(stop.value) and key not in str(stop.value)
    path.write_text("not-a-key")
    with pytest.raises(SystemExit, match="VAULT_KEY_FILE is not a valid Fernet key") as stop:
        check_production(read(vault_key_file=str(path)))
    assert "not-a-key" not in str(stop.value)


def test_a_wrong_vault_key_is_said_and_nothing_is_deleted(monkeypatch, tmp_path, caplog):
    migrate()
    old = Fernet.generate_key()
    sealed = Fernet(old).encrypt(b"sk-old").decode()
    with session_scope() as db:
        project = Project(name="vault test")
        db.add(project)
        db.flush()
        rows = [Credential(project_id=project.id, provider="openai", name="old", secret_enc=sealed, hint=""),
                Credential(project_id=project.id, provider="openai", name="new", secret_enc=encrypt_secret("sk-new"), hint=""),
                Agent(project_id=project.id, name="a", provider="mock", provider_config={"secret_enc": sealed})]
        db.add_all(rows)
        db.flush()
        ids = [r.id for r in rows]
    caplog.set_level(logging.ERROR, "app.vault")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    try:
        assert vault_check.check() == 2
        assert re.search(r"WRONG VAULT KEY: 2 of \d+ stored credentials", caplog.text) and "Put the key they were saved with back" in caplog.text
        # the usual mistake: VAULT_KEY set to a new key on an install that had made its own
        caplog.clear()
        (tmp_path / "vault.key").write_bytes(old)
        monkeypatch.setattr(settings, "vault_key", Fernet.generate_key().decode())
        assert vault_check.check() == 2
        assert "with the key from VAULT_KEY" in caplog.text and f"{tmp_path / 'vault.key'} reads them: use that one" in caplog.text
        assert "sk-" not in caplog.text and old.decode() not in caplog.text
        with session_scope() as db:
            assert db.get(Credential, ids[0]).secret_enc == sealed
    finally:
        with session_scope() as db:
            for model, i in zip((Credential, Credential, Agent), ids, strict=True):
                db.delete(db.get(model, i))
    caplog.clear()
    assert vault_check.check() == 0 and not caplog.text


def test_the_bundle_passes_the_database_and_secret_settings_on():
    compose, example, readme = (next(p for p in (ROOT / "selfhost" / n, ROOT / n) if p.is_file()).read_text() for n in ("compose.yaml", ".env.example", "README.md"))
    readme += "".join(p.read_text() for p in sorted((ROOT / "docs" / "self-hosting").glob("*.md")))
    common = compose[compose.index("x-common-env"):compose.index("services:")]
    auth = compose[compose.index("\n  auth:\n"):compose.index("\n  sandbox-token:\n")]
    backend = compose[compose.index("\n  backend:\n"):compose.index("\n  web:\n")]
    for block, names in ((common, ("DATABASE_CA_FILE",)), (auth, ("BETTER_AUTH_SECRET", "BETTER_AUTH_SECRET_FILE", "SETUP_CODE_FILE")), (backend, ("VAULT_KEY", "VAULT_KEY_FILE"))):
        for name in names:
            assert f"  {name}: ${{{name}:-}}\n" in block, name
            assert f"\n{name}=\n" in example and name in readme, name
    # a DATABASE_URL exported in the shell for another project must not decide where the tables are made
    assert not re.search(r"\$\{DATABASE_URL", compose) and "\n  DATABASE_URL_SETTING: VOICE_BENCH_DATABASE_URL  #" in common
    for name in ("DATABASE_URL", "DATABASE_URL_FILE"):
        assert f"\n  {name}: ${{VOICE_BENCH_{name}:-}}\n" in common and f"\nVOICE_BENCH_{name}=\n" in example and f"VOICE_BENCH_{name}" in readme
        assert f"\n{name}=" not in example + readme
    # beside the URL, so that a password with % or a space works
    assert "\n  DEFAULT_DATABASE_PASSWORD: ${POSTGRES_PASSWORD:-voicebench}" in common and "voicebench@postgres:5432" in common
    assert "VAULT_KEY" not in auth and "BETTER_AUTH_SECRET" not in backend
    mount = "${SECRETS_DIR:-./selfhost/secrets}:/run/voice-bench:ro"
    assert mount in auth and mount in backend and 'group_add: ["10001"]' in auth
    dockerfile = (ROOT / "auth" / "Dockerfile").read_text()
    for path in (ROOT / "auth").glob("*.js"):  # a module left out of the image would stop it at start
        assert path.name.endswith(".test.js") or path.name == "testing.js" or path.name in dockerfile, path.name


def test_the_secrets_folder_reaches_no_image():
    assert {"selfhost/secrets", "secrets"} <= set((ROOT / ".dockerignore").read_text().split())
    assert (ROOT / "selfhost" / "secrets" / ".gitignore").read_text().split("\n")[-3:] == ["*", "!.gitignore", ""]


def test_the_password_of_the_cases_is_the_servers():
    assert CASES["password"] == quote("p@ss/w:rd#?%&+ \"é'", safe="")


def test_the_override_file_leaves_the_bundled_postgres_out():
    """A profile nobody turns on, and nothing left that waits for the service."""
    folder = ROOT / "selfhost"
    override = yaml.safe_load((folder / "compose.external-db.yaml").read_text())["services"]
    base = yaml.safe_load(next(p for p in (folder / "compose.yaml", ROOT / "compose.yaml") if p.is_file()).read_text())["services"]
    waiting = {name for name, service in base.items() if "postgres" in service.get("depends_on", {})}
    assert override.pop("postgres")["profiles"] and "profiles" not in base["postgres"]
    assert set(override) == waiting and all(s["depends_on"]["postgres"]["required"] is False for s in override.values())


@pytest.mark.parametrize("words", ["certificate verify failed", "invalid padding", "bad signature", "certificate signature failure"])
def test_a_renewed_authority_of_the_same_name_is_named_as_the_problem(words):
    """OpenSSL then stops at the signature, and which words it uses depends on the two keys."""
    db = Database(host="db", port=5432, name="bench", sslmode="verify-ca", setting="DATABASE_URL", connect={})
    said = database_check.connect_problem(f'connection to server at "db", port 5432 failed: SSL error: {words}', db)
    assert "not signed by a trusted authority" in said and "DATABASE_CA_FILE" in said
    assert "not signed" not in database_check.connect_problem("connection failed: SSL error: unexpected eof while reading", db)
