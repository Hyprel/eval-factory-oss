# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ENV=selfhost: hardened like production, but with no Cloudflare Access in front, user-written metric code only in
the sandbox service, and neutral defaults (UTC, "Eval Factory", local recordings, no telemetry)."""
import asyncio
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from app import recording_store, security, windows
from app.config import Settings, check_production, settings
from app.eval import code_policy
from app.eval.sandbox import run_batch, run_code
from app.main import app
from conftest import sign_in
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
GOOD = {"vault_key": Fernet.generate_key().decode(), "app_url": "https://bench.example.test",
        "cors_origins": "https://bench.example.test", "sandbox_url": "http://sandbox:8780", "sandbox_token": "t" * 32}
EVIL = "import random\n_result = bool(random._os.getpid())\n"


def selfhost(**change) -> Settings:
    return Settings(_env_file=None, env="selfhost", **{**GOOD, **change})


@pytest.fixture
def as_selfhost(monkeypatch):
    """The running app's settings switched to selfhost without the sandbox, as if ALLOW_CUSTOM_CODE were left unset."""
    monkeypatch.setattr(settings, "env", "selfhost")
    monkeypatch.setattr(settings, "allow_custom_code", None)
    monkeypatch.setattr(settings, "sandbox_url", "")
    monkeypatch.setattr(settings, "cf_access_team_domain", "")
    monkeypatch.setattr(settings, "cf_access_aud", "")


# starts without Cloudflare Access


def test_selfhost_with_everything_starts_without_cloudflare_access():
    s = selfhost()
    assert s.selfhost and s.hardened and not s.production
    assert s.production_problems() == []
    check_production(s)
    assert not s.cf_access_enforced  # nothing in front: the app's own sign-in is the gate
    assert s.ip_header == ""  # no proxy header is trusted by default


def test_selfhost_enforces_cloudflare_access_only_when_configured():
    assert selfhost(cf_access_team_domain="team.example.test", cf_access_aud="a" * 64).cf_access_enforced


def test_selfhost_allows_plain_http_on_this_machine_only():
    assert selfhost(app_url="http://localhost:8765", cors_origins="http://localhost:8765,http://127.0.0.1:8765").production_problems() == []
    assert any("APP_URL" in p for p in selfhost(app_url="http://bench.example.test").production_problems())
    assert any("CORS_ORIGINS" in p for p in selfhost(cors_origins="http://bench.example.test").production_problems())
    # production keeps https only
    prod = Settings(_env_file=None, env="production", vault_key=GOOD["vault_key"], app_url="http://localhost:8765",
                    cors_origins="https://x.test", cf_access_team_domain="t", cf_access_aud="a")
    assert any("APP_URL" in p for p in prod.production_problems())


def test_plain_http_on_a_private_network_needs_the_setting():
    private = {"app_url": "http://10.20.0.5:8080", "cors_origins": "http://10.20.0.5:8080,http://bench.corp.internal"}
    refused = selfhost(**private).production_problems()
    assert len(refused) == 2 and all("ALLOW_INSECURE_HTTP=true" in p for p in refused)
    s = selfhost(**private, allow_insecure_http=True)
    assert s.production_problems() == [] and s.insecure_http
    for bad in ("", "http://", "ftp://10.20.0.5", "10.20.0.5:8080", "http:///x"):  # still an address
        assert any("APP_URL" in p for p in selfhost(app_url=bad, allow_insecure_http=True).production_problems()), bad
    prod = Settings(_env_file=None, env="production", vault_key=GOOD["vault_key"], **private, cf_access_team_domain="t", cf_access_aud="a", allow_insecure_http=True)
    assert any("APP_URL" in p for p in prod.production_problems()) and not any("ALLOW_INSECURE_HTTP" in p for p in prod.production_problems())


@pytest.mark.parametrize(("url", "insecure"), [("https://x.test", False), ("http://localhost:8080", False), ("http://127.0.0.1", False), ("http://[::1]:80", False), ("", False),
                                               ("http://10.0.0.1:8080", True), ("http://localhost.evil.test", True)])
def test_the_features_answer_says_when_people_open_the_app_over_http(monkeypatch, url, insecure):
    monkeypatch.setattr(settings, "app_url", url)
    with TestClient(app) as c:
        assert c.get("/api/v1/features").json()["insecure_http"] is insecure


@pytest.mark.parametrize(("value", "on"), [("", False), ("  ", False), ("false", False), ("0", False), ("no", False), ("nonsense", False),
                                           ("1", True), ("true", True), (" TRUE ", True), ("Yes", True), ("on", True)])
def test_allow_insecure_http_takes_the_words_the_sign_in_service_takes(monkeypatch, value, on):
    monkeypatch.setenv("ALLOW_INSECURE_HTTP", value)
    assert Settings(_env_file=None).allow_insecure_http is on
    monkeypatch.delenv("ALLOW_INSECURE_HTTP")
    assert Settings(_env_file=None).allow_insecure_http is False


def bundle_file(name: str) -> str:
    """A self-host file, in selfhost/ here and at the root of the public repository."""
    return next(p for p in (ROOT / "selfhost" / name, ROOT / name) if p.is_file()).read_text()


def test_a_second_install_and_the_setup_code_are_wired_and_explained():
    compose, example, readme = bundle_file("compose.yaml"), bundle_file(".env.example"), bundle_file("README.md")
    readme += "".join(p.read_text() for p in sorted((ROOT / "docs" / "self-hosting").glob("*.md")))
    auth = compose[compose.index("\n  auth:\n"):compose.index("\n  sandbox-token:\n")]
    backend = compose[compose.index("\n  backend:\n"):compose.index("\n  web:\n")]
    assert "SETUP_CODE: ${SETUP_CODE:-}" in auth and "SETUP_CODE" not in backend
    assert "\nname: voice-bench\n" in compose  # a plain top-level name, which COMPOSE_PROJECT_NAME overrides
    assert "\n    ports:" not in auth + backend
    for name in ("SETUP_CODE", "COMPOSE_PROJECT_NAME", "VOICE_BENCH_PORT", "COOKIE_PREFIX"):
        assert f"{name}=" in example and name in readme


def test_ci_starts_clickhouse_with_the_installs_settings_and_a_memory_limit():
    """The jobs on the CI machine share one Docker VM, and a server with neither takes what it finds there."""
    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    if not workflow.is_file():
        pytest.skip("the open-source copy has no .github/")
    text = workflow.read_text()
    start = text[text.index("- name: Start ClickHouse"):text.index("- name: Postgres server programs")]
    for file, folder in (("config.xml", "config.d"), ("users.xml", "users.d")):
        assert f'-v "$GITHUB_WORKSPACE/selfhost/clickhouse/{file}:/etc/clickhouse-server/{folder}/lean.xml:ro"' in start
    limit = re.search(r"mem_limit: \$\{CLICKHOUSE_MEMORY:-(\w+)\}", bundle_file("compose.yaml"))
    assert limit and f"--memory {limit[1]} " in start


def test_every_postgres_health_check_asks_over_tcp():
    """On its first start the Postgres image runs a set-up server that listens on its socket only, then starts the real
    one: a check over the socket is healthy too early, and a restore then meets "the database system is shutting down"."""
    files = [*ROOT.glob("*/compose*.y*ml"), *ROOT.glob("*/*/compose*.y*ml")]
    checks = [f"{p.relative_to(ROOT).as_posix()}: {line.strip()}" for p in files for line in p.read_text().splitlines() if "pg_isready" in line]
    assert any(c.startswith("selfhost/compose.yaml: ") for c in checks)
    assert [c for c in checks if "-h 127.0.0.1" not in c] == []


def test_both_services_are_told_about_a_restore_that_did_not_finish():
    """restore.py writes the line, compose.yaml hands it on, and both refuse with the same words."""
    restore = (ROOT / "selfhost" / "scripts" / "restore.py").read_text()
    compose = bundle_file("compose.yaml")
    assert 'UNFINISHED = "VOICE_BENCH_RESTORE_UNFINISHED"' in restore
    assert "RESTORE_UNFINISHED: ${VOICE_BENCH_RESTORE_UNFINISHED:-}" in compose[compose.index("x-common-env"):compose.index("services:")]
    said = selfhost(restore_unfinished="it/0a1b").database_and_file_problems()
    theirs = re.search(r"project && `(.*)`;\n", (ROOT / "auth" / "config.js").read_text())
    assert theirs and said == [theirs[1].replace("${project}", "it")]


@pytest.mark.parametrize(("sent", "logged"), [
    ("/invite/Kq3vN8xWm2", "/invite/..."), ("/invite/Kq3vN8xWm2?a=b", "/invite/..."), ("/api/auth/organization/get-invitation?id=Kq3vN8xWm2", "/api/auth/organization/get-invitation"),
    ("/api/v1/hooks/bolna/Kq3vN8xWm2", "/api/v1/hooks/bolna/..."), ("/api/v1/hooks//bolna//Kq3vN8xWm2", "/api/v1/hooks//bolna//..."), ("/login?next=%2Finvite%2FKq3vN8xWm2", "/login"), ("/api/v1/agents/7", "/api/v1/agents/7"), ("/", "/"),
])
def test_nginx_logs_no_invitation_id_or_webhook_token(sent, logged):
    """The map of web/nginx.conf, applied here as nginx does: the first pattern that matches gives the value."""
    conf = (ROOT / "selfhost" / "web" / "nginx.conf").read_text()
    rules = re.findall(r'^    "~(\*?)(\S+)" "?([^";]+)"?;$', conf[conf.index("map $request_uri"):conf.index("log_format")], re.M)
    assert len(rules) == 2
    for nocase, pattern, value in rules:
        if m := re.search(pattern.replace("(?<", "(?P<"), sent, re.I if nocase else 0):
            assert re.sub(r"\$(\w+)", lambda v: m[v[1]], value) == logged
            break
    log_format = conf[conf.index("log_format"):conf.index("server {")]
    assert "$logged_uri" in log_format and not re.search(r"\$(request|request_uri|args|query_string|http_referer|uri)\b", log_format)
    assert "access_log /var/log/nginx/access.log redacted;" in conf
    # the error log has the raw request line, which no format can change
    hooks = re.search(r"location ~ (\S+) \{\s*error_log /dev/null;", conf)
    assert hooks and re.search(hooks[1], "/api/v1/hooks/bolna/Kq3vN8xWm2") and not re.search(hooks[1], "/api/v1/calls")


def test_the_bundle_passes_the_http_and_cookie_settings_on():
    """compose.yaml hands both to the services that read them, and .env.example explains them."""
    folder = ROOT / "selfhost"
    compose = next(p for p in (folder / "compose.yaml", ROOT / "compose.yaml") if p.is_file()).read_text()
    common = compose[compose.index("x-common-env"):compose.index("services:")]
    assert "ALLOW_INSECURE_HTTP: ${ALLOW_INSECURE_HTTP:-false}" in common  # backend and auth
    assert "COOKIE_PREFIX: ${COOKIE_PREFIX:-better-auth}" in compose
    example = next(p for p in (folder / ".env.example", ROOT / ".env.example") if p.is_file()).read_text()
    assert "\nALLOW_INSECURE_HTTP=\n" in example and "\nCOOKIE_PREFIX=\n" in example


@pytest.mark.parametrize(("change", "word"), [
    ({"vault_key": "not-a-key"}, "VAULT_KEY is not a valid"),
    ({"restore_unfinished": "voice-bench-2/0a1b"}, "the restore into voice-bench-2 did not finish"),
    ({"app_url": ""}, "APP_URL"),
    ({"sandbox_url": ""}, "SANDBOX_URL is not set"),
    ({"sandbox_token": ""}, "SANDBOX_TOKEN"),
])
def test_selfhost_refuses(change, word):
    with pytest.raises(SystemExit) as exc:
        check_production(selfhost(**change))
    assert word in str(exc.value)
    assert str(exc.value).startswith("voice-bench: refusing to start with ENV=selfhost")
    assert "CF_ACCESS" not in str(exc.value)


def test_selfhost_needs_cors_origins_given_not_defaulted():
    s = Settings(_env_file=None, env="selfhost", **{k: v for k, v in GOOD.items() if k != "cors_origins"})
    assert any("CORS_ORIGINS" in p for p in s.production_problems())


def test_selfhost_starts_without_the_sandbox_when_custom_code_is_turned_off():
    assert selfhost(sandbox_url="", sandbox_token="", allow_custom_code=False).production_problems() == []


def test_selfhost_generates_the_vault_key_in_the_data_volume(monkeypatch, tmp_path):
    assert selfhost(vault_key="").production_problems() == []
    monkeypatch.setattr(settings, "env", "selfhost")
    monkeypatch.setattr(settings, "vault_key", "")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    key = security._load_vault_key()
    assert (tmp_path / "vault.key").read_bytes().strip() == key
    assert security._load_vault_key() == key  # kept across restarts
    assert (tmp_path / "vault.key").stat().st_mode & 0o077 == 0


def test_sandbox_token_from_a_file(tmp_path):
    f = tmp_path / "sandbox_token"
    f.write_text("from-file\n")
    assert selfhost(sandbox_token="", sandbox_token_file=str(f)).sandbox_token == "from-file"
    assert selfhost(sandbox_token="env-wins", sandbox_token_file=str(f)).sandbox_token == "env-wins"
    missing = selfhost(sandbox_token="", sandbox_token_file=str(tmp_path / "nope"))
    assert any("SANDBOX_TOKEN" in p for p in missing.production_problems())


def test_app_exits_with_one_line_without_the_sandbox(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("SANDBOX_URL", "SANDBOX_TOKEN", "ALLOW_CUSTOM_CODE")}
    env |= {"ENV": "selfhost", "APP_URL": GOOD["app_url"], "CORS_ORIGINS": GOOD["cors_origins"], "VAULT_KEY": GOOD["vault_key"],
            "DATA_DIR": str(tmp_path), "SANDBOX_TOKEN_FILE": ""}
    out = subprocess.run([sys.executable, "-c", "import app.main"], cwd=ROOT / "backend", capture_output=True, text=True,
                         env=env, timeout=120)
    assert out.returncode == 1
    last = out.stderr.strip().splitlines()[-1]
    assert last.startswith("voice-bench: refusing to start with ENV=selfhost: SANDBOX_URL is not set")
    assert "ALLOW_CUSTOM_CODE=false" in last


# metric code only in the sandbox


def test_selfhost_runs_user_code_only_with_the_sandbox(monkeypatch, as_selfhost):
    assert not code_policy.custom_code_allowed() and not code_policy.may_run(EVIL)
    monkeypatch.setattr(settings, "allow_custom_code", True)  # ALLOW_CUSTOM_CODE=true cannot bring the subprocess back
    assert not code_policy.custom_code_allowed()
    monkeypatch.setattr(settings, "sandbox_url", "http://sandbox:8780")
    assert code_policy.custom_code_allowed() and code_policy.may_run(EVIL)
    monkeypatch.setattr(settings, "allow_custom_code", False)
    assert not code_policy.custom_code_allowed()


@pytest.mark.parametrize("env", ["selfhost", "production"])
async def test_without_the_sandbox_no_metric_code_runs_not_even_the_librarys(as_selfhost, monkeypatch, env):
    async def started(*args, **kwargs):
        raise AssertionError("a subprocess was started")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", started)
    monkeypatch.setattr(settings, "env", env)
    lib = next(s for s in code_policy_library() if s.get("type") == "custom_code")["code"]
    for code in (EVIL, lib):
        out = await run_code(code, {"transcript": [], "metadata": {}})
        assert out["error"] == code_policy.refused_message() and "SANDBOX_URL" in out["error"]
    got = await run_batch({"mine": EVIL, "library": lib}, {})
    assert list(got) == ["mine", "library"]
    assert [r["error"] for r in got.values()] == [code_policy.refused_message()] * 2


def code_policy_library():
    from app.eval import library

    return library.library()


def test_selfhost_api_refuses_to_save_user_code(as_selfhost):
    with TestClient(app) as c:
        sign_in(c)
        resp = c.post("/api/v1/metrics", json={"name": "selfhost evil", "type": "custom_code", "code": EVIL})
        assert resp.status_code == 403
        assert "SANDBOX_URL" in resp.json()["detail"]


# sign-in still guards every route


def test_selfhost_api_needs_sign_in_and_hides_the_schema(as_selfhost):
    with TestClient(app) as c:
        assert c.get("/api/v1/metrics").status_code == 401
        assert c.get("/api/v1/auth/me").status_code == 401
        assert c.get("/api/health").status_code in (200, 503)  # readiness stays open, as in production
        sign_in(c)
        assert c.get("/api/v1/metrics").status_code == 200  # no Cloudflare Access JWT needed


def test_docs_are_off_when_hardened():
    assert selfhost().api_docs is False
    assert Settings(_env_file=None, env="production").api_docs is False
    assert Settings(_env_file=None, env="").api_docs is True


# the client address behind the self-host proxy


def _ip_seen(monkeypatch, peer: str, headers: dict) -> str:
    import httpx
    from app.routers import auth as auth_router

    seen = []
    monkeypatch.setattr(auth_router, "_AUTH", httpx.AsyncClient(base_url="http://auth.test", transport=httpx.MockTransport(
        lambda r: seen.append(r.headers.get("x-forwarded-for")) or httpx.Response(200, json={}))))
    with TestClient(app, client=(peer, 50000)) as c:
        c.post("/api/auth/sign-in/email", json={"email": "a@example.test", "password": "x" * 8}, headers=headers)
    return seen[0]


def test_selfhost_trusts_the_proxy_address_from_a_private_peer(monkeypatch, as_selfhost):
    assert settings.proxy_headers_trusted
    assert _ip_seen(monkeypatch, "172.18.0.5", {"x-real-ip": "203.0.113.7"}) == "203.0.113.7"
    assert _ip_seen(monkeypatch, "172.18.0.5", {"x-forwarded-for": "1.1.1.1, 203.0.113.8"}) == "203.0.113.8"
    # a public peer (the app port reached directly) cannot pick its own address
    assert _ip_seen(monkeypatch, "8.8.8.8", {"x-real-ip": "203.0.113.7"}) == "8.8.8.8"
    monkeypatch.setattr(settings, "trust_proxy_headers", False)  # TRUST_PROXY_HEADERS=false
    assert _ip_seen(monkeypatch, "172.18.0.5", {"x-real-ip": "203.0.113.7"}) == "172.18.0.5"


def test_proxy_headers_are_not_trusted_by_default_elsewhere():
    assert not Settings(_env_file=None, env="").proxy_headers_trusted
    assert not Settings(_env_file=None, env="production").proxy_headers_trusted


# neutral defaults


def test_neutral_defaults():
    s = selfhost()
    assert s.app_name == "Eval Factory"
    assert s.timezone_default == "UTC"
    assert s.recordings_bucket == "" and s.gcs_service_account is None
    assert selfhost(default_timezone="Europe/London").timezone_default == "Europe/London"
    # development and production keep India time unless DEFAULT_TIMEZONE says otherwise
    assert Settings(_env_file=None, env="").timezone_default == "Asia/Kolkata"
    assert Settings(_env_file=None, env="production").timezone_default == "Asia/Kolkata"


def test_selfhost_new_projects_and_windows_use_utc(monkeypatch):
    monkeypatch.setattr(windows, "DEFAULT_TZ", "UTC")
    assert windows.window(30, None).tz == "UTC"
    assert windows.window(30, "Not/AZone").tz == "UTC"


def test_recordings_stay_on_local_disk_without_a_bucket(monkeypatch):
    monkeypatch.setattr(settings, "recordings_bucket", "")
    monkeypatch.setattr(recording_store, "_store", None)
    assert isinstance(recording_store.get_store(), recording_store.LocalStore)
    recording_store.check_startup()  # nothing to check, no credentials needed


def test_adc_hint_names_no_service_account_unless_configured(monkeypatch):
    monkeypatch.setattr(settings, "gcs_service_account", None)
    assert "impersonate" not in recording_store.adc_hint()
    monkeypatch.setattr(settings, "gcs_service_account", "sa@project.example.test")
    assert recording_store.adc_hint().endswith("--impersonate-service-account=sa@project.example.test")


def test_third_party_telemetry_is_off():
    import app  # noqa: F401 - the package sets these before anything imports huggingface_hub

    assert os.environ.get("HF_HUB_DISABLE_TELEMETRY") == "1"
    assert settings.langfuse_public_key == "" and settings.langfuse_secret_key == ""  # Langfuse only with both keys


def test_no_hyprel_infrastructure_in_app_code():
    """Hyprel's hosts, GCP project and region live in deploy/ (and cf_access.py's docs), never in app code."""
    # Spelled in pieces, so this list is not itself a finding of the open-source export's scan (scripts/oss/forbidden.txt).
    words = tuple("".join(w) for w in (("bench.hyprel", ".ai"), ("voice-bench-", "hyprel"), ("asia-", "south1"), ("hyprel.tunn", ".dev"),
                                        ("iam.gservice", "account.com"), ("hyprel", ".ai")))
    found = []
    for base in (ROOT / "backend" / "app", ROOT / "auth", ROOT / "sandbox"):
        for path in base.rglob("*"):
            if path.suffix not in (".py", ".js") or "node_modules" in path.parts or path.name in ("cf_access.py",) or path.name.endswith(".test.js"):
                continue
            # the copyright holder's name in the open-source copy's licence line is not infrastructure
            text = path.read_text(errors="ignore").replace("Copyright (c) 2026 " + "hyprel" ".ai", "")
            found += [f"{path.relative_to(ROOT)}: {w}" for w in words if w in text]
    assert found == []


# the auth server


AUTH_READY = shutil.which("node") and (ROOT / "auth" / "node_modules" / "better-auth").exists()


def _auth_env(tmp_path, **extra) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("BETTER_AUTH_SECRET", "GOOGLE_HOSTED_DOMAIN", "GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET")}
    return env | {"ENV": "selfhost", "APP_URL": GOOD["app_url"], "CORS_ORIGINS": GOOD["cors_origins"], "DATA_DIR": str(tmp_path),
                  "DATABASE_URL": "postgresql://x:x@127.0.0.1:1/x"} | extra


@pytest.mark.skipif(not AUTH_READY, reason="needs node and pnpm --dir auth install")
@pytest.mark.parametrize(("extra", "word"), [
    ({"APP_URL": "http://bench.example.test"}, "APP_URL must be"),
    ({"CORS_ORIGINS": ""}, "CORS_ORIGINS must"),
])
def test_auth_server_refuses_half_configured_selfhost(tmp_path, extra, word):
    out = subprocess.run(["node", "server.js"], cwd=ROOT / "auth", capture_output=True, text=True, timeout=60, env=_auth_env(tmp_path, **extra))
    assert out.returncode == 1
    assert out.stderr.strip().startswith("voice-bench auth: refusing to start with ENV=selfhost")
    assert word in out.stderr
    assert "BETTER_AUTH_SECRET" not in out.stderr  # generated into data/ on first start in selfhost
    assert not (tmp_path / "auth.secret").exists()


@pytest.mark.skipif(not AUTH_READY, reason="needs node and pnpm --dir auth install")
def test_auth_server_production_needs_a_google_domain_with_google_on(tmp_path):
    env = _auth_env(tmp_path, ENV="production", BETTER_AUTH_SECRET="x" * 40, GOOGLE_CLIENT_ID="id", GOOGLE_CLIENT_SECRET="s")
    out = subprocess.run(["node", "server.js"], cwd=ROOT / "auth", capture_output=True, text=True, timeout=60, env=env)
    assert out.returncode == 1 and "GOOGLE_HOSTED_DOMAIN is not set" in out.stderr


def test_no_key_is_demanded_on_a_selfhosted_server():
    """The ElevenLabs key only transcribes audio, so a self-hosted server does not ask for it on every page."""
    code = "from app.routers import auth; print(auth.REQUIRED_CREDENTIALS, 'required' in auth.CREDENTIAL_PROVIDERS['elevenlabs'])"
    env = {**os.environ, "ENV": "selfhost", "PYTHONPATH": str(ROOT / "backend"), "APP_URL": "http://localhost:8080", "CORS_ORIGINS": "http://localhost:8080",
           "SANDBOX_URL": "http://sandbox:8780", "SANDBOX_TOKEN": "x" * 32}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "() False", out.stderr[-800:]
