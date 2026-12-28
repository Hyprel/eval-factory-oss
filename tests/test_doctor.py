# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""app/doctor.py against real local servers: each check when all is well and when it is not, no secret in any output, and
nothing changed. The sandbox service itself needs Linux and root: a stand-in speaks its protocol here, and
tests/test_sandbox_escape.py runs the same network test in the real one."""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import fake_s3
import psycopg
import pytest
from app import analytics_store, doctor, outbound, recording_store
from app.config import settings
from app.db import engine
from app.migrate import migrate
from app.models import Credential, Project
from app.db import session_scope
from cryptography.fernet import Fernet
from outbound_servers import Authority, web
from sqlalchemy import text
from test_database_settings import CASES, address, free_port, servers  # noqa: F401  the fixture

BACKEND = Path(__file__).resolve().parents[1] / "backend"
RUNNER = BACKEND / "app" / "eval" / "sandbox_runner.py"
KEY = Fernet.generate_key().decode()
APP = "http://localhost:8080"


def child_env(tmp_path, env: dict) -> dict:
    kept = {k: os.environ[k] for k in ("PATH", "HOME", "DATABASE_URL", "CLICKHOUSE_URL", "TMPDIR", "LANG") if k in os.environ}
    return kept | {"ENV": "selfhost", "APP_URL": APP, "CORS_ORIGINS": APP, "ALLOW_CUSTOM_CODE": "false", "DATA_DIR": str(tmp_path / "data"), "VAULT_KEY": KEY,
                   "AWS_EC2_METADATA_DISABLED": "true"} | env


def ask(tmp_path, *args: str, **env: str) -> tuple[int, dict[str, list[dict]], str]:
    """(exit status, results by check, everything printed)"""
    ran = subprocess.run([sys.executable, "-m", "app.doctor", "--json", *args], cwd=BACKEND, env=child_env(tmp_path, env), capture_output=True, text=True, timeout=90)
    assert "Traceback" not in ran.stderr + ran.stdout, ran.stderr[-2000:]
    answer = json.loads(ran.stdout)
    by: dict[str, list[dict]] = {}
    for one in answer["checks"]:
        assert one["status"] == "OK" or one["fix"], one
        assert "\n" not in one["found"] + one["fix"]
        by.setdefault(one["check"], []).append(one)
    assert answer["ok"] is (ran.returncode == 0) is all(c["status"] != "FAIL" for c in answer["checks"])
    return ran.returncode, by, ran.stdout + ran.stderr


def one(results) -> tuple[str, str]:
    assert len(results) == 1, results
    r = results[0]
    return (r["status"], r["found"]) if isinstance(r, dict) else (r.status, r.found)


@contextmanager
def sign_in_service(accepts: bool = True):
    def answer(path):
        return (200, {}, {"ok": True}) if path == "/healthz" or accepts else (403, {}, {"code": "INVALID_ORIGIN"})

    with web(answer) as server:
        yield server


@pytest.fixture(scope="module", autouse=True)
def tables():
    migrate()  # what `python -m app.migrate` does, both halves: the ClickHouse database is new, and doctor fails without its tables
    analytics_store.init_schema()


@pytest.fixture
def stored():
    """Adds credentials for one test: stored(provider, secret, key, **meta)"""
    with session_scope() as db:
        project = Project(name="doctor test")
        db.add(project)
        db.flush()
        pid = project.id

    def add(provider: str, secret: str, key: str = KEY, **meta) -> None:
        with session_scope() as db:
            db.add(Credential(project_id=pid, provider=provider, name=f"{provider}-{secret}", secret_enc=Fernet(key).encrypt(secret.encode()).decode(), hint="", meta=meta))

    yield add
    with session_scope() as db:
        db.query(Credential).filter_by(project_id=pid).delete()
        db.query(Project).filter_by(id=pid).delete()


def everything() -> dict[str, list]:
    with engine.connect() as conn:
        names = conn.execute(text("SELECT quote_ident(schemaname) || '.' || quote_ident(relname) FROM pg_stat_user_tables")).scalars().all()
        rows = {n: sorted(map(str, conn.execute(text(f"SELECT t::text FROM {n} t")).scalars())) for n in names}
        rows["sequences"] = sorted(map(str, conn.execute(text("SELECT sequencename, last_value FROM pg_sequences"))))
    return rows


@contextmanager
def all_lanes():
    """What `doctor` sees of three workers: connections with their names."""
    from app.config import settings
    from app.worker import name_of

    with psycopg.connect(**{**settings.database.connect, "application_name": name_of("fast")}), \
            psycopg.connect(**{**settings.database.connect, "application_name": name_of("slow")}), \
            psycopg.connect(**{**settings.database.connect, "application_name": name_of("long")}):
        yield


def test_the_workers(tmp_path, stored):
    def answer() -> tuple[str, str]:
        return one(ask(tmp_path, AUTH_URL="http://127.0.0.1:1")[1]["workers"])

    status, found = answer()
    assert status == "FAIL" and "no fast and no slow and no long worker" in found
    with all_lanes():
        assert answer()[0] == "OK"
        with engine.begin() as conn:
            conn.execute(text("""INSERT INTO procrastinate_jobs (queue_name, task_name, args, scheduled_at)
                                 VALUES ('slow', 'sweep', '{}', now() - interval '20 minutes'), ('slow', 'sweep', '{}', now() + interval '1 hour')"""))
        try:
            assert answer() == ("WARN", "jobs are waiting: 1 slow job, the longest for 20 minutes")
        finally:
            with engine.begin() as conn:
                conn.execute(text("DELETE FROM procrastinate_jobs"))


# the whole command


def test_a_healthy_install_and_nothing_is_changed(tmp_path, stored):
    def answer(path):
        return 200, {}, {"choices": []}

    data = tmp_path / "data"
    (data / "recordings").mkdir(parents=True)
    (data / "recordings" / "call-1-aa.mp3").write_bytes(b"theirs")
    before = everything()
    files = {p: p.stat().st_mtime_ns for p in data.rglob("*") if p.is_file()}
    with sign_in_service() as auth, web(answer) as model, all_lanes():
        stored("custom_openai", "hunter2-stored", base_url=f"http://127.0.0.1:{model.port}/v1", model="m")
        before = everything()
        code, by, out = ask(tmp_path, "--llm", AUTH_URL=f"http://127.0.0.1:{auth.port}", ALLOW_PRIVATE_PROVIDER_URLS="true")
    assert code == 0, out
    assert {c for c, rs in by.items() for r in rs if r["status"] == "OK"} == {
        "settings", "database", "migrations", "clickhouse", "clock", "workers", "vault key", "pii masking", "sign-in", "app address", "storage", "sandbox", "outbound", "llm key"}
    assert one(by["migrations"]) == ("OK", "up to date") and "reads all 1 stored" in one(by["vault key"])[1]
    assert "Key accepted: m answered" in one(by["llm key"])[1]
    assert [(m, p) for m, p, _ in model.seen] == [("POST", "/v1/chat/completions")]
    assert everything() == before
    assert {p: p.stat().st_mtime_ns for p in data.rglob("*") if p.is_file()} == files
    assert "hunter2" not in out


def test_a_public_model_address_without_https_is_said_with_and_without_llm(tmp_path, stored):
    stored("custom_openai", "hunter2-stored", base_url="http://93.184.216.34/v1", model="m")
    for args in ((), ("--llm",)):
        code, by, out = ask(tmp_path, *args, AUTH_URL="http://127.0.0.1:1", ALLOW_PRIVATE_PROVIDER_URLS="true", CUSTOM_OPENAI_API_KEY="hunter2-env",
                            CUSTOM_OPENAI_BASE_URL="http://93.184.216.35/v1", CUSTOM_OPENAI_MODEL="m")
        assert code == 1 and [r["status"] for r in by["llm key"]] == ["FAIL", "FAIL"], out
        assert all("Use https://" in r["found"] for r in by["llm key"]) and "hunter2" not in out


def test_a_first_install_is_left_untouched(tmp_path, servers):
    """Before the first start: no tables, no key, no data folder. None of them is made."""
    env, _ = address(servers, {"at": "tls localhost", "ca": "ca.pem", "db": "ready"})
    with sign_in_service() as auth:
        code, by, out = ask(tmp_path, AUTH_URL=f"http://127.0.0.1:{auth.port}", VAULT_KEY="", **env)
    assert code == 0, out
    assert "this connection is encrypted, the server's certificate checked" in one(by["database"])[1]
    assert "first start makes them" in one(by["migrations"])[1] and "first start makes one" in one(by["vault key"])[1]
    assert one(by["pii masking"]) == ("OK", "masks a made-up email address and phone number; the next start makes the tag key")
    assert one(by["llm key"])[0] == "WARN" and "no model key" in one(by["llm key"])[1]
    assert not (tmp_path / "data").exists()
    with psycopg.connect(f"host=127.0.0.1 port={servers['tls']} user=postgres dbname=ready") as conn:
        assert conn.execute("SELECT count(*) FROM pg_tables WHERE schemaname = 'app'").fetchone() == (0,)


@pytest.mark.parametrize(("env", "status", "said"), [
    ({"PII_MASKING": "false"}, "WARN", "off:"),
    ({"PIIMASK_TAG_KEY": "doctor-test-tag-key"}, "OK", "masks a made-up"),
    ({"PIIMASK_CONFIG": "/nonexistent/piimask.yaml"}, "FAIL", "it cannot mask (FileNotFoundError)"),
])
def test_pii_masking(tmp_path, env, status, said):
    _, by, out = ask(tmp_path, AUTH_URL="http://127.0.0.1:1", **env)
    found = one(by["pii masking"])
    assert found[0] == status and found[1].startswith(said), out
    assert "doctor-test-tag-key" not in out
    assert not (tmp_path / "data" / "piimask.key").exists()


def test_every_wrong_setting_is_said_at_once_and_the_rest_still_runs(tmp_path):
    code, by, out = ask(tmp_path, DATABASE_URL="mysql://u:hunter2-db@x/y", APP_URL="http://u:hunter2-app@bench.example", VAULT_KEY="hunter2-vault", LOOP_AUTO="hunter2-maybe",
                        RECORDINGS_CACHE_MAX_MB="lots", HTTPS_PROXY="socks5://u:hunter2-proxy@p:1", HTTP_PROXY="p:1", NO_PROXY="10.0.0.0/99", ALLOWED_PRIVATE_HOSTS="*",
                        EXTRA_CA_FILE="/nonexistent/ca.pem", FEATURES="nope", RECORDINGS_BUCKET="s3://a-bucket", S3_REGION="e/w", S3_PATH_STYLE="perhaps", S3_SECRET_ACCESS_KEY="hunter2-s3")
    said = " | ".join(r["found"] for r in by["settings"])
    assert code == 1 and all(r["status"] == "FAIL" for r in by["settings"])
    for word in ("DATABASE_URL must be a Postgres URL (postgresql://USER:PASSWORD@HOST", "APP_URL must be", "VAULT_KEY is not a valid", "LOOP_AUTO must be true or false", "RECORDINGS_CACHE_MAX_MB must be",
                 "HTTPS_PROXY is not", "HTTP_PROXY is not", "NO_PROXY has", "ALLOWED_PRIVATE_HOSTS:", "EXTRA_CA_FILE cannot be read", "FEATURES: unknown nope", "S3_REGION is not", "S3_PATH_STYLE must", "S3_SECRET_ACCESS_KEY is set but"):
        assert word in said, word
    for check in ("database", "storage", "outbound"):
        status, found = one(by[check])
        assert status == "WARN" and found.startswith("not checked"), check
    assert {"sign-in", "app address", "sandbox", "vault key", "llm key"} <= set(by)
    assert "hunter2" not in out


def test_the_words_for_people_and_wrong_usage(tmp_path):
    run = lambda *args: subprocess.run([sys.executable, "-m", "app.doctor", *args], cwd=BACKEND, env=child_env(tmp_path, {"AUTH_URL": "http://127.0.0.1:1"}), capture_output=True, text=True, timeout=90)  # noqa: E731
    said = run()
    lines = said.stdout.splitlines()
    assert said.returncode == 1 and said.stderr == ""
    assert lines[0].startswith("OK    settings") and any(line.startswith("FAIL  sign-in") and ". Do: " in line for line in lines)
    assert lines[-1] == "2 problems, 2 warnings."  # sign-in, and no worker runs here
    assert run("--nope").returncode == 2 and run("--help").returncode == 0


def test_no_secret_whatever_the_servers_answer(tmp_path, stored, servers):
    """Services that repeat what they were sent, and refuse it."""
    secret = "hunter2-" + "ab" * 8
    echo = {"error": {"message": f"Incorrect API key provided: {secret}. " + "x" * 120 + f" {secret}{secret}"}}  # the second is cut at 200
    stored("openai", secret, base_url="")
    with web(lambda path: (401, {}, echo)) as model, fake_s3.running() as s3, sign_in_service(accepts=False) as auth, sandbox_service("open", token="other") as box:
        with session_scope() as db:
            db.query(Credential).filter_by(name=f"openai-{secret}").update({"meta": {"base_url": f"http://127.0.0.1:{model.port}"}})
        code, by, out = ask(tmp_path, "--llm", AUTH_URL=f"http://127.0.0.1:{auth.port}", ALLOW_PRIVATE_PROVIDER_URLS="true", ALLOW_CUSTOM_CODE="", SANDBOX_URL=box, SANDBOX_TOKEN="hunter2-box",
                            RECORDINGS_BUCKET="s3://test-bucket", S3_ENDPOINT_URL=s3.url, S3_ACCESS_KEY_ID="hunter2-id", S3_SECRET_ACCESS_KEY="hunter2/secret", CUSTOM_OPENAI_API_KEY=secret + "-env",
                            CUSTOM_OPENAI_BASE_URL=f"http://127.0.0.1:{model.port}", CUSTOM_OPENAI_MODEL="m", HTTP_PROXY="http://u:hunter2-p@127.0.0.1:1")
    assert code == 1 and [r["status"] for r in by["llm key"]] == ["FAIL", "FAIL"]
    assert "Incorrect API key provided: ***" in by["llm key"][0]["found"]
    assert one(by["storage"])[0] == one(by["app address"])[0] == one(by["sandbox"])[0] == one(by["outbound"])[0] == "FAIL"
    assert "hunter2" not in out
    wrong = f"postgresql://app:hunter2%40wrong@localhost:{servers['ascii']}/ready"
    code, by, out = ask(tmp_path, DATABASE_URL=wrong)
    assert "refused the user name or password in DATABASE_URL" in one(by["database"])[1] and "hunter2" not in out
    code, by, out = ask(tmp_path, **address(servers, {"at": "ascii localhost"})[0])
    assert one(by["database"])[0] == "OK" and CASES["password"] not in out and quote(CASES["password"], safe="") not in out


def test_postgres_refuses_any_write_of_a_doctor_session(tmp_path):
    code = ("from pathlib import Path; from app import doctor; doctor._load(Path('.')); doctor._read_only_sessions()\n"
            "from app.db import engine; from sqlalchemy import text\n"
            "try: engine.connect().execute(text('CREATE TABLE doctor_was_here (id int)'))\nexcept Exception as exc: print(type(exc.orig).__name__)")
    ran = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, env=child_env(tmp_path, {}), capture_output=True, text=True, timeout=60)
    assert ran.stdout.strip() == "ReadOnlySqlTransaction", ran.stderr[-1500:]


def test_stopped_half_way_it_removes_its_test_object(tmp_path):
    with fake_s3.running() as s3:
        s3.stall_after = 3
        child = subprocess.Popen([sys.executable, "-m", "app.doctor", "--json"], cwd=BACKEND, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=child_env(tmp_path, {
            "RECORDINGS_BUCKET": "s3://test-bucket", "S3_ENDPOINT_URL": s3.url, "S3_ACCESS_KEY_ID": fake_s3.KEY_ID, "S3_SECRET_ACCESS_KEY": fake_s3.SECRET}))
        until = time.monotonic() + 60
        while not s3.objects and time.monotonic() < until:
            time.sleep(0.01)
        assert list(s3.objects)[0].startswith("recordings/voice-bench-doctor-")
        child.send_signal(signal.SIGTERM)
        out, err = child.communicate(timeout=30)
        assert child.returncode == 1 and "stopped before it was done" in out and "Traceback" not in err
        assert s3.objects == {}


# database, migrations, clock, vault key


@pytest.mark.parametrize(("case", "status", "word"), [
    ({"at": "closed localhost"}, "FAIL", "connection refused"), ({"at": "ascii localhost", "db": "ascii"}, "FAIL", "encoded as SQL_ASCII"),
    ({"at": "ascii localhost", "db": "no_rights"}, "FAIL", "may not create tables"), ({"at": "tls localhost", "ca": "other-ca.pem"}, "FAIL", "not signed by a trusted authority"),
    ({"at": "tls localhost", "mode": "require"}, "OK", "encrypted, the server's certificate not checked"),
], ids=lambda v: v if isinstance(v, str) else None)
def test_the_database(servers, monkeypatch, case, status, word):
    env, _ = address(servers, case)
    monkeypatch.setattr(settings, "database_url", env["DATABASE_URL"])
    monkeypatch.setattr(settings, "database_ca_file", env["DATABASE_CA_FILE"])
    got, found = one(doctor.check_database())
    assert got == status and word in found


@contextmanager
def pooler(to: int, front=None, back: bool = False):
    """Takes connections for Postgres on port `to`, over TLS when `front` is a context, and passes them on, over TLS when
    `back` is set."""
    import socketserver
    import ssl
    import struct

    ask_tls = struct.pack("!II", 8, 80877103)

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            client, server = self.request, socket.create_connection(("127.0.0.1", to), timeout=10)
            if front:
                assert client.recv(8) == ask_tls
                client.sendall(b"S")
                client = front.wrap_socket(client, server_side=True)
            if back:
                server.sendall(ask_tls)
                assert server.recv(1) == b"S"
                unchecked = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                unchecked.check_hostname, unchecked.verify_mode = False, ssl.CERT_NONE
                server = unchecked.wrap_socket(server)

            def pipe(a, b):
                try:
                    while data := a.recv(65536):
                        b.sendall(data)
                except OSError:
                    pass
                for s in (a, b):
                    try:
                        s.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

            back_way = threading.Thread(target=pipe, args=(server, client), daemon=True)
            back_way.start()
            pipe(client, server)
            back_way.join(5)
            server.close()

    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True

    listener = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=listener.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        yield listener.server_address[1]
    finally:
        listener.shutdown()
        listener.server_close()


@pytest.mark.parametrize("near", [True, False])
def test_behind_a_pooler_each_connection_is_named_for_what_it_is(servers, monkeypatch, tmp_path, near):
    """The server sees TLS from the pooler while the app's own connection, password included, is readable."""
    monkeypatch.setattr(settings, "database_ca_file", "")
    monkeypatch.setattr(doctor, "_near", lambda db: near)
    with pooler(servers["tls"], back=True) as port:
        monkeypatch.setattr(settings, "database_url", f"postgresql://postgres@127.0.0.1:{port}/ready?sslmode=disable")
        status, found = one(doctor.check_database())
    assert status == ("OK" if near else "WARN")
    assert "this connection is not encrypted; there is a pooler in between, and its own connection to Postgres is encrypted" in found
    with pooler(servers["ascii"], front=Authority(tmp_path).server_context("127.0.0.1")) as port:
        monkeypatch.setattr(settings, "database_url", f"postgresql://postgres@127.0.0.1:{port}/ready?sslmode=require")
        status, found = one(doctor.check_database())
    assert status == "WARN" and "this connection is encrypted, the server's certificate not checked; there is a pooler" in found and found.endswith("is not encrypted")


def test_a_database_that_never_answers_does_not_hold_the_others(tmp_path):
    with socket.socket() as silent, sign_in_service() as auth:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        started = time.monotonic()
        code, by, out = ask(tmp_path, DATABASE_URL=f"postgresql://u:hunter2@127.0.0.1:{silent.getsockname()[1]}/d", AUTH_URL=f"http://127.0.0.1:{auth.port}")
    assert code == 1 and one(by["database"])[0] == "FAIL" and one(by["sign-in"])[0] == one(by["storage"])[0] == "OK"
    assert one(by["vault key"])[0] == "WARN" and time.monotonic() - started < 45 and "hunter2" not in out


def test_migrations_behind_ahead_and_impossible():
    with engine.begin() as conn:
        head = conn.scalar(text("SELECT version_num FROM alembic_version"))
        ran = conn.execute(text("SELECT revision FROM migrations_run")).scalars().all()
    from app.migrate import SCRIPTS
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config()
    config.set_main_option("script_location", str(SCRIPTS))
    parent = ScriptDirectory.from_config(config).get_revision(head).down_revision

    def at(revision, forget=None):
        with engine.begin() as conn:
            conn.execute(text("UPDATE alembic_version SET version_num = :r"), {"r": revision})
            conn.execute(text("DELETE FROM migrations_run WHERE revision = :r"), {"r": forget})
        return one(doctor.check_migrations())

    try:
        assert at("feedfeedfeed") == ("WARN", "a newer release brought the database to revision feedfeedfeed; this one runs on it as it is")
        if parent:
            assert at(parent) == ("WARN", f"1 pending: {head}")
        status, found = at("feedfeedfeed", forget=head)
        assert status == "FAIL" and f"{head} cannot run" in found
    finally:
        with engine.begin() as conn:
            conn.execute(text("UPDATE alembic_version SET version_num = :r"), {"r": head})
            for r in ran:
                conn.execute(text("INSERT INTO migrations_run VALUES (:r) ON CONFLICT DO NOTHING"), {"r": r})
    assert one(doctor.check_migrations()) == ("OK", "up to date")


def test_the_clock(monkeypatch):
    assert one(doctor.check_clock())[0] == "OK"
    real = time.time
    monkeypatch.setattr(doctor.time, "time", lambda: real() - 90)
    status, found = one(doctor.check_clock())
    assert status == "WARN" and "90 s ahead of" in found


def test_the_vault_key(tmp_path, stored):
    stored("openai", "hunter2-key")
    data = tmp_path / "data"
    other = Fernet.generate_key()
    status, found = one(ask(tmp_path, VAULT_KEY=other.decode())[1]["vault key"])
    assert status == "FAIL" and "1 of 1 stored credentials cannot be read with the key from VAULT_KEY" in found
    status, found = one(ask(tmp_path, VAULT_KEY="")[1]["vault key"])
    assert status == "FAIL" and "no key to read them with" in found and not data.exists()
    data.mkdir()
    (data / "vault.key").write_text("broken")
    status, found = one(ask(tmp_path, VAULT_KEY="")[1]["vault key"])
    assert status == "FAIL" and "vault.key is not a valid key" in found and (data / "vault.key").read_text() == "broken"
    (data / "vault.key").write_text(KEY)
    assert one(ask(tmp_path, VAULT_KEY="")[1]["vault key"])[0] == "OK"
    _, by, _ = ask(tmp_path, VAULT_KEY_FILE=str(tmp_path / "gone"))
    assert "both set" in one(by["vault key"])[1]


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everywhere")
def test_a_data_folder_it_cannot_write_to(tmp_path):
    """The first start would have to make its key there. (Recordings in a bucket: then no other check looks at the folder.)"""
    data = tmp_path / "data"
    data.mkdir()
    with fake_s3.running() as s3:
        env = {"RECORDINGS_BUCKET": "s3://test-bucket", "S3_ENDPOINT_URL": s3.url, "S3_ACCESS_KEY_ID": fake_s3.KEY_ID, "S3_SECRET_ACCESS_KEY": fake_s3.SECRET}
        assert one(ask(tmp_path, VAULT_KEY="", **env)[1]["vault key"])[0] == "OK"
        try:
            for folder in (data, tmp_path):  # the folder itself, and the one it would be made in
                folder.chmod(0o500)
                code, by, _ = ask(tmp_path, VAULT_KEY="", **env)
                status, found = one(by["vault key"])
                assert code == 1 and status == "FAIL" and f"{data} cannot be written to" in found
                assert "let the app's user (10001 in the image) write to that folder" in by["vault key"][0]["fix"]
                folder.chmod(0o700)
                if data.exists():
                    data.rmdir()
        finally:
            tmp_path.chmod(0o700)
        assert one(ask(tmp_path, VAULT_KEY=KEY, **env)[1]["vault key"])[0] == "OK"  # with a key there is nothing to write


# sign-in, storage, sandbox, outbound, model keys


@pytest.mark.parametrize(("url", "accepts", "status", "word"), [
    ("https://bench.example.test/", True, "OK", "https://bench.example.test, the same"), ("https://bench.example.test", False, "FAIL", "another APP_URL"),
    ("http://10.20.0.5:8080", True, "WARN", "plain HTTP"), ("", True, "OK", "not set"),
])
def test_the_apps_address(monkeypatch, url, accepts, status, word):
    monkeypatch.setattr(settings, "app_url", url)
    with sign_in_service(accepts) as auth:
        monkeypatch.setattr(settings, "auth_url", f"http://127.0.0.1:{auth.port}")
        sign_in, address_ = doctor.check_sign_in()
    assert sign_in.status == "OK" and address_.status == status and word in address_.found
    if url:
        assert auth.seen[1][2]["origin"] == url.rstrip("/")


def test_sign_in_that_answers_wrongly_or_not_at_all(monkeypatch):
    monkeypatch.setattr(settings, "app_url", APP)
    with web(lambda path: (500, {}, {})) as auth:
        monkeypatch.setattr(settings, "auth_url", f"http://127.0.0.1:{auth.port}")
        assert "HTTP 500" in doctor.check_sign_in()[0].found
    sign_in, address_ = doctor.check_sign_in()
    assert sign_in.status == "FAIL" and "ConnectError" in sign_in.found and address_.status == "WARN"


@pytest.fixture
def bucket(monkeypatch):
    monkeypatch.setattr(recording_store, "_store", None)
    with fake_s3.running() as s3:
        for name, value in {"recordings_bucket": "s3://test-bucket", "s3_endpoint_url": s3.url, "s3_access_key_id": fake_s3.KEY_ID, "s3_secret_access_key": fake_s3.SECRET}.items():
            monkeypatch.setattr(settings, name, value)
        s3.objects["recordings/p1/call-1-aa.mp3"] = {"data": b"theirs", "content_type": "audio/mpeg"}
        yield s3
        assert s3.objects.pop("recordings/p1/call-1-aa.mp3")["data"] == b"theirs"
        assert all("voice-bench-doctor-" in key for method, key, _ in s3.requests if key)


def test_a_bucket(bucket):
    assert one(doctor.Storage().check()) == ("OK", "s3://test-bucket: wrote, read and deleted a test object")
    assert len(bucket.objects) == 1 and [m for m, *_ in bucket.requests] == ["GET", "PUT", "GET", "GET", "DELETE"]
    assert bucket.requests[3][2] == "bytes=6-10"


@pytest.mark.parametrize(("method", "word"), [("PUT", "cannot write"), ("DELETE", "is still there")])
def test_a_bucket_that_forbids_one_thing(bucket, method, word):
    bucket.fail = [(method, 403, "AccessDenied")]
    status, found = one(doctor.Storage().check())
    assert status == "FAIL" and word in found and "AccessDenied" in found
    left = [k for k in bucket.objects if "doctor" in k]
    assert len(left) == (method == "DELETE") and all(k in found for k in left)
    for k in left:
        del bucket.objects[k]


def test_a_lost_answer_to_the_write_leaves_nothing(bucket):
    bucket.lose_next_put_answer = True
    assert one(doctor.Storage().check())[0] == "FAIL" and len(bucket.objects) == 1


def test_a_bucket_that_cannot_be_reached_or_refuses(bucket, monkeypatch):
    monkeypatch.setattr(settings, "s3_secret_access_key", "wrong")
    status, found = one(doctor.Storage().check())
    assert status == "FAIL" and "refused to list the bucket" in found and "refusing to start" not in found
    monkeypatch.setattr(recording_store, "_store", None)
    monkeypatch.setattr(settings, "s3_endpoint_url", "http://127.0.0.1:1")
    storage = doctor.Storage()
    found = one(storage.check())[1]
    assert "cannot write" in found and "should it have arrived all the same, it is s3://test-bucket/recordings/voice-bench-doctor-" in found
    assert storage.clean_up() == ""  # said once


def test_the_local_disk(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(recording_store, "_store", None)
    assert one(doctor.Storage().check())[0] == "OK" and list(tmp_path.iterdir()) == []
    usage = shutil.disk_usage(tmp_path)
    for free, status in ((1024**3, "WARN"), (1024**2, "FAIL")):
        monkeypatch.setattr(doctor.shutil, "disk_usage", lambda p, free=free: usage._replace(free=free))
        monkeypatch.setattr(recording_store, "_store", None)
        assert one(doctor.Storage().check())[0] == status
    (tmp_path / "recordings").mkdir(mode=0o500)
    monkeypatch.setattr(recording_store, "_store", None)
    if os.getuid():  # root may write anywhere
        status, found = one(doctor.Storage().check())
        assert status == "FAIL" and "cannot write" in found


BLOCK = """
def refuse(*args): raise OSError(101, "Network is unreachable")
socket.socket.connect_ex, socket.socket.sendto, socket.getaddrinfo = (lambda *a: 101), refuse, refuse
"""


NO_SOCKET = """
def refuse(*args, **kwargs): raise PermissionError(1, "Operation not permitted")
socket.socket, socket.getaddrinfo = refuse, refuse
"""


@pytest.fixture
def nothing_outside(monkeypatch):
    """No packet leaves this machine."""
    for name, value in {"OUTSIDE": (), "LOOKUP": "", "NAME_SERVER": None}.items():
        monkeypatch.setattr(doctor, name, value)


@contextmanager
def sandbox_service(network: str, token: str = "right"):
    """sandbox/server.py's protocol around the real runner. network: "open", or "none": no route, as on Docker's internal
    networks, where a connection fails at once, or "no socket": as under the service's filter, whatever the network."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    start = "import runpy, socket, sys\n" + {"none": BLOCK, "no socket": NO_SOCKET}.get(network, "") + f"runpy.run_path({str(RUNNER)!r}, run_name='__main__')"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            status, out = 401, b'{"error": "the metric sandbox refused the request (bad token)"}'
            if network == "busy":
                status, out = 503, b'{"error": "Metric code was not run: the metric sandbox is busy; try again shortly"}'
            elif token in ("", self.headers.get("x-sandbox-token")):
                status, out = 200, subprocess.run([sys.executable, "-I", "-c", start], input=body, capture_output=True, timeout=20).stdout
            self.send_response(status)
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(("network", "token", "status", "word"), [
    ("none", "right", "OK", "runs metric code. That code could reach none of what it tried: the sign-in service"), ("open", "right", "FAIL", "can reach the network: the sign-in service"),
    ("none", "other", "FAIL", "bad token"), ("none", "", "WARN", "any token"), ("busy", "right", "WARN", "busy"), ("down", "right", "FAIL", "did not answer"),
])
def test_the_sandbox(monkeypatch, nothing_outside, network, token, status, word):
    with sign_in_service() as auth, sandbox_service(network, token) as url:
        monkeypatch.setattr(settings, "sandbox_url", "http://127.0.0.1:1" if network == "down" else url)
        monkeypatch.setattr(settings, "sandbox_token", "right")
        # as from another container: loopback would be left out
        monkeypatch.setattr(doctor, "_neighbours", lambda remote: [("the sign-in service", "127.0.0.1", auth.port)])
        got, found = one(doctor.check_sandbox())
    assert got == status and word in found


@pytest.mark.parametrize(("network", "status"), [("none", "OK"), ("open", "FAIL")])
def test_names_udp_ipv6_and_the_proxy_are_tried_too(monkeypatch, network, status):
    with web() as proxy, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as names, socket.socket(socket.AF_INET6) as six, sandbox_service(network) as url:
        names.bind(("127.0.0.1", 0))
        names.settimeout(10)
        six.bind(("::1", 0))
        six.listen()
        asked = []

        def answer():
            try:
                question, who = names.recvfrom(512)
                asked.append(question)
                names.sendto(b"any answer", who)
            except OSError:
                pass

        threading.Thread(target=answer, daemon=True).start()
        for name, value in {"OUTSIDE": (("the internet over IPv6", "::1", six.getsockname()[1]),), "LOOKUP": "localhost", "NAME_SERVER": names.getsockname()}.items():
            monkeypatch.setattr(doctor, name, value)
        for name, value in {"sandbox_url": url, "sandbox_token": "right", "https_proxy": f"http://u:hunter2@127.0.0.1:{proxy.port}", "http_proxy": ""}.items():
            monkeypatch.setattr(settings, name, value)
        beside = doctor._neighbours(False)
        monkeypatch.setattr(doctor, "_neighbours", lambda remote: beside)
        got, found = one(doctor.check_sandbox())
    assert got == status and "hunter2" not in found
    for word in ("the database", "the company proxy", "the internet over IPv6", "a name server", "127.0.0.1"):
        assert word in found, found
    assert [q[12:] for q in asked] == ([b"\x09localhost\0\0\x01\0\x01"] if network == "open" else [])


@pytest.mark.parametrize("neighbours", [True, False])
def test_a_sandbox_whose_code_cannot_open_a_socket_has_an_untested_network(monkeypatch, nothing_outside, neighbours):
    with sign_in_service() as auth, sandbox_service("no socket") as url:
        monkeypatch.setattr(settings, "sandbox_url", url)
        monkeypatch.setattr(settings, "sandbox_token", "right")
        monkeypatch.setattr(doctor, "_neighbours", lambda remote: [("the sign-in service", "127.0.0.1", auth.port)] if neighbours else [])
        status, found = one(doctor.check_sandbox())
    assert status == "OK" and "not tested" in found and "reach" not in found, found


def test_which_neighbours_the_sandbox_is_tried_against(monkeypatch, nothing_outside):
    with sign_in_service() as auth:
        monkeypatch.setattr(settings, "auth_url", f"http://localhost:{auth.port}")
        assert "the sign-in service" in [n for n, *_ in doctor._neighbours(False)]
        assert doctor._neighbours(True) == []  # in another container, loopback is that container
    with sandbox_service("none") as url:
        monkeypatch.setattr(settings, "sandbox_url", url)
        monkeypatch.setattr(settings, "sandbox_token", "right")
        status, found = one(doctor.check_sandbox())
    assert status == "WARN" and "proves little" in found


def test_the_way_out(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "http_proxy", "")
    monkeypatch.setattr(settings, "https_proxy", "")
    assert "no proxy" in one(doctor.check_outbound(False))[1]
    ca = Authority(tmp_path)
    with web() as plain, web(tls=ca.server_context("127.0.0.1")) as secure:
        monkeypatch.setattr(settings, "https_proxy", f"http://u:hunter2@127.0.0.1:{plain.port}")
        assert one(doctor.check_outbound(False)) == ("OK", f"the proxy 127.0.0.1:{plain.port} answers (its password is not tried); with the public certificate authorities")
        monkeypatch.setattr(settings, "https_proxy", f"https://127.0.0.1:{secure.port}")
        monkeypatch.setattr(outbound, "_bundle", "")
        assert one(doctor.check_outbound(False))[0] == "FAIL"  # the company's certificate is not trusted yet
        monkeypatch.setattr(outbound, "_bundle", str(outbound.write_bundle(str(ca.pem), tmp_path)))
        assert one(doctor.check_outbound(False))[0] == "OK"
    monkeypatch.setattr(settings, "https_proxy", f"http://u:hunter2@127.0.0.1:{free_port()}")
    status, found = one(doctor.check_outbound(False))
    assert status == "FAIL" and "cannot be reached" in found and "hunter2" not in found


def test_model_keys_are_only_named_without_the_flag(tmp_path, stored):
    with web() as model:
        stored("custom_openai", "hunter2-key", base_url=f"http://127.0.0.1:{model.port}")
        stored("groq", "hunter2-groq", key=Fernet.generate_key().decode())
        _, by, out = ask(tmp_path, ANTHROPIC_API_KEY="hunter2-ant")
        assert one(by["llm key"]) == ("OK", "configured: OpenAI-compatible, Groq, Anthropic; not tried (--llm sends each key one tiny paid request)")
        assert model.seen == [] and "hunter2" not in out
        _, by, _ = ask(tmp_path, CUSTOM_OPENAI_API_KEY="hunter2-custom")
        assert one(by["llm key"])[0] == "FAIL" and "has no address" in one(by["llm key"])[1]
        _, by, _ = ask(tmp_path, "--llm", ALLOW_PRIVATE_PROVIDER_URLS="true")
    assert [r["status"] for r in by["llm key"]] == ["OK", "FAIL"] and "1 stored model keys cannot be read" in by["llm key"][1]["found"]


# the parts


def test_a_check_that_breaks_or_hangs_is_one_line():
    def breaks():
        raise ValueError("hunter2")

    assert one(doctor.Check("x", 5, breaks).wait()) == ("FAIL", "the check itself broke (ValueError)")
    assert one(doctor.Check("x", 0.1, lambda: time.sleep(5) or []).wait()) == ("FAIL", "no answer within 0.1 s")


def test_secrets_are_found_in_every_spelling(monkeypatch):
    start, rest = "sk-" + "proj-aaaabb", "bb" + "cd" * 4  # joined here: scanners must find no key in this file
    monkeypatch.setenv("SOME_API_KEY", start + rest)
    monkeypatch.setenv("SOME_URL", "scheme://user:p%40ss/w@host/x")
    secrets = doctor.Secrets()
    assert secrets.clean(f"a {start}{rest} b\n\x1b[31mc '{start}'") == "a *** b [31mc '***'"
    assert secrets.clean("p@ss/w p%40ss/w") == "*** ***"
    assert secrets.clean("http://who:ever@x.example/y") == "http://***@x.example/y"
