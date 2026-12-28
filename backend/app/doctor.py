# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Is this install healthy? `doctor`, in the backend image (`python -m app.doctor` from backend/ elsewhere), answers with
one line per check (docs/backend/app/doctor.md).

It works when the app itself cannot start, and beside a running one. Every check asks the code the app uses, so the two
cannot disagree. It changes nothing: its database sessions are read only, no key is made, no file is written outside a
temporary folder, except one small test object in the recordings store, which it removes.

The app's modules are imported inside functions, after `startup.report` is set: config.py otherwise ends the process on
the first wrong setting."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn
from urllib.parse import quote, unquote, urlsplit

from . import startup

if TYPE_CHECKING:
    from .config import Settings
    from .database_url import Database
    from .recording_store import TryOut

Status = Literal["OK", "WARN", "FAIL"]
APPLY = "Correct it in .env, then run `docker compose up -d` (without Compose: in the environment, then restart)"
LOW_DISK, NO_DISK = 2 * 1024**3, 100 * 1024**2
SKEW_S = 5.0
CONTROL_S = 2.0
# Never contacted from here. Metric code in the sandbox tries them and must fail: it opens a TCP connection to each of
# OUTSIDE and sends nothing, looks up LOOKUP, and asks NAME_SERVER for it over UDP.
OUTSIDE = (("the internet (1.1.1.1)", "1.1.1.1", 443), ("the internet over IPv6", "2606:4700:4700::1111", 443), ("the cloud metadata server", "169.254.169.254", 80))
LOOKUP = "example.com"
NAME_SERVER: tuple[str, int] | None = ("8.8.8.8", 53)


@dataclass
class Result:
    check: str
    status: Status
    found: str
    fix: str = ""


# no secret in the output


class Secrets:
    """What must not be printed. `clean` goes over every word of the output, whichever message it came from."""

    NAMES = re.compile(r"(KEY|SECRET|TOKEN|PASSWORD|PASSWD|SETUP_CODE|KEY_ID|ACCOUNT_JSON)$")

    def __init__(self) -> None:
        self.values: set[str] = set()
        for name, value in os.environ.items():
            if self.NAMES.search(name.upper()):
                self.add(value)
            self.add_url(value)

    def add(self, *values: str | None) -> None:
        for value in values:
            value = (value or "").strip()
            if len(value) >= 4 and value.lower() not in ("true", "false", "none", "voicebench"):
                self.values |= {value, quote(value, safe=""), quote(value), unquote(value)}

    def add_url(self, value: str) -> None:
        """The user and password part of an address, however badly it is written."""
        found = re.search(r"://(.*)@", value, re.S)
        if found:
            self.add(found[1], found[1].partition(":")[2])

    def add_settings(self, s: Settings) -> None:
        for name in type(s).model_fields:
            value = getattr(s, name)
            if isinstance(value, str):
                if self.NAMES.search(name.upper()):
                    self.add(value)
                self.add_url(value)

    def clean(self, text: str) -> str:
        for value in sorted(self.values, key=len, reverse=True):
            text = text.replace(value, "***")
            if len(value) >= 16:  # a message that was cut may hold only its start
                text = re.sub(re.escape(value[:8]) + r"[^\s'\")]*", "***", text)
        text = re.sub(r"://(?!USER:PASSWORD@)[^\s/]*@", "://***@", text)
        return " ".join("".join(c if c.isprintable() else " " for c in text).split())


# one check, with its time limit


class Check:
    """A check in a thread of its own, so one that hangs or breaks takes nothing with it."""

    def __init__(self, name: str, limit: float, ask: Callable[[], Iterable[Result]]):
        self.name, self.limit, self.ask = name, limit, ask
        self.results: list[Result] = []
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self._run, name=f"doctor-{name}", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            found = list(self.ask())
        except BaseException as exc:  # noqa: BLE001 - its text may hold anything, so only its kind is said
            found = [Result(self.name, "FAIL", f"the check itself broke ({type(exc).__name__})", "Look at the service's log, and report this if it stays")]
        self.results = found

    def wait(self) -> list[Result]:
        self.thread.join(max(0.0, self.started + self.limit - time.monotonic()))
        return self.results or [Result(self.name, "FAIL", f"no answer within {self.limit:g} s", "Something it asks hangs: check that service and the network to it")]


# settings


def _without_prefix(text: str) -> str:
    return re.sub(r"^voice-bench: refusing to start[^:]*: ", "", text)


def check_settings(problems: list[str]) -> list[Result]:
    from . import recording_store
    from .config import settings

    problems = list(problems)
    try:
        from . import features  # noqa: F401  reads FEATURES as it is imported
    except ValueError as exc:
        problems.append(str(exc))
    try:
        recording_store.check_settings()
    except recording_store.ConfigError as exc:
        problems.append(str(exc))
    if problems:
        unfinished = settings.restore_problem()
        return [Result("settings", "FAIL", p, "Do not just take the line out of .env: a part of the data is missing" if p in unfinished else APPLY) for p in dict.fromkeys(problems)]
    kind = settings.env.strip().lower()
    return [Result("settings", "OK", f"all can be used ({f'ENV={kind}' if kind else 'a development setup, ENV is not set'})")]


# database


def _near(db: Database) -> bool:
    """The bundled Postgres, on the Compose network, or one on this machine: no TLS needed to get there."""
    return db.setting == "POSTGRES_PASSWORD" or db.host in ("localhost", "127.0.0.1", "::1") or db.host.startswith("/")


def check_database() -> list[Result]:
    import psycopg

    from . import database_check
    from .config import settings

    db = settings.database
    if why := database_check.problem(db):
        return [Result("database", "FAIL", why, "Change what it names, then run this again")]
    with psycopg.connect(**{"connect_timeout": database_check.CONNECT_SECONDS, **db.connect, "client_encoding": "utf8"}) as conn:
        encrypted = conn.pgconn.ssl_in_use  # this connection; pg_stat_ssl knows only the one that reached Postgres
        row = conn.execute("SELECT current_setting('server_version_num')::int, pg_backend_pid(), (SELECT ssl FROM pg_stat_ssl WHERE pid = pg_backend_pid())").fetchone()
        assert row is not None
        version, pid, at_postgres = row
        pooler = conn.pgconn.backend_pid != pid or (at_postgres is not None and at_postgres != encrypted)
    about = f"Postgres {version // 10000} at {db.host}:{db.port}, UTF8, may create tables"
    beyond = f"; there is a pooler in between, and its own connection to Postgres {'cannot be seen' if at_postgres is None else 'is encrypted' if at_postgres else 'is not encrypted'}" if pooler else ""
    if not encrypted:
        about += f"; this connection is not encrypted{beyond}"
        if _near(db):
            return [Result("database", "OK", about)]
        return [Result("database", "WARN", about, f"Add sslmode=verify-full to {db.setting} and set DATABASE_CA_FILE")]
    about += f"; this connection is encrypted, the server's certificate {'checked' if db.sslmode in ('verify-ca', 'verify-full') else 'not checked'}{beyond}"
    if pooler and not at_postgres:
        return [Result("database", "WARN", about, "Turn on TLS between the pooler and Postgres, unless both are on one machine")]
    return [Result("database", "OK", about)]


def check_migrations() -> list[Result]:
    from .db import engine
    from .migrate import state

    with engine.connect() as conn:
        try:
            found = state(conn)
        except RuntimeError as exc:
            return [Result("migrations", "FAIL", str(exc), "Use the release that last ran on this database")]
    if found.newer:
        return [Result("migrations", "WARN", f"a newer release brought the database to revision {found.newer}; this one runs on it as it is", "Go back to the newer release when you can")]
    if not found.current:
        return [Result("migrations", "OK", "no tables yet: the first start makes them")]
    if found.pending:
        return [Result("migrations", "WARN", f"{len(found.pending)} pending: {', '.join(found.pending)}", "Back up the database; the next start of the backend runs them")]
    return [Result("migrations", "OK", "up to date")]


def check_clickhouse(database: bool) -> list[Result]:
    from . import analytics_store
    from .config import settings
    from .services.errors import AnalyticsUnavailable

    if urlsplit(settings.clickhouse_url.strip()).scheme not in ("http", "https"):
        return [Result("clickhouse", "FAIL", "CLICKHOUSE_URL is not set to an http(s) address", "Set CLICKHOUSE_URL or CLICKHOUSE_URL_FILE")]
    try:
        version, tables, failing = analytics_store.health()
    except AnalyticsUnavailable as exc:
        return [Result("clickhouse", "FAIL", f"cannot be used: {exc.detail}", "Start ClickHouse, or correct CLICKHOUSE_URL")]
    major, minor = (int(part) for part in version.split(".")[:2])
    if (major, minor) < (26, 3):
        return [Result("clickhouse", "FAIL", f"version {version} is older than 26.3", "Upgrade ClickHouse")]
    if failing:
        return [Result("clickhouse", "FAIL", f"{len(failing)} changes are failing: {failing[0]}", "Look at system.mutations")]
    waiting = 0
    if database:
        from sqlalchemy import inspect, text

        from .db import engine

        with engine.connect() as conn:
            columns = [c["name"] for c in inspect(conn).get_columns("call_logs")] if inspect(conn).has_table("call_logs") else []
            if "content_version" in columns:
                waiting = conn.scalar(text("SELECT count(*) FROM call_logs WHERE content_version = 0")) or 0
            if waiting is not None and inspect(conn).has_table("eval_runs"):
                from .services import backfill  # also those whose results are not copied under the version that counts

                waiting = backfill.remaining()
    missing = sorted(set(analytics_store.TABLES) - set(tables))
    if missing:
        return [Result("clickhouse", "FAIL", f"version {version}; {', '.join(missing)} missing", "Start the backend, or run its migrations: both make them")]
    later = f"; {waiting} older conversations are not copied yet and missing on the pages: the slow worker copies them by itself, except those its log says it gave up on: `python -m app.backfill_analytics` lists those and tries them again" if waiting else ""
    return [Result("clickhouse", "OK", f"version {version}, tables present{later}")]


def check_workers() -> list[Result]:
    """Is there a live worker for each lane, and does no job wait too long? A worker's connections carry its lane's name; behind
    a pooler that drops the name, as many recent signs of life as there are lanes stand for them."""
    from sqlalchemy import inspect, text

    from .db import engine
    from .worker import CONCURRENCY, name_of

    with engine.connect() as conn:
        if not inspect(conn).has_table("procrastinate_jobs"):
            return [Result("workers", "OK", "no queue yet: the first start makes it")]
        names = set(conn.execute(text("SELECT DISTINCT application_name FROM pg_stat_activity WHERE datname = current_database()")).scalars())
        alive = conn.scalar(text("SELECT count(*) FROM procrastinate_workers WHERE last_heartbeat > now() - interval '1 minute'")) or 0
        late = conn.execute(text("""SELECT queue_name, count(*) AS jobs, max(now() - since) AS longest FROM (
                SELECT queue_name, coalesce(scheduled_at, (SELECT max(at) FROM procrastinate_events e WHERE e.job_id = j.id)) AS since
                FROM procrastinate_jobs j WHERE status = 'todo') waiting WHERE since < now() - interval '15 minutes' GROUP BY queue_name ORDER BY 1""")).all()
    missing = [queue for queue in CONCURRENCY if name_of(queue) not in names]
    if missing and not (len(missing) == len(CONCURRENCY) and alive >= len(CONCURRENCY)):
        return [Result("workers", "FAIL", f"no {' and no '.join(missing)} worker is running", "Start worker-fast, worker-slow and worker-long (docker compose up -d) and look at "
                       "their logs: without them nothing is scored")]
    if late:
        found = "; ".join(f"{r.jobs} {r.queue_name} job{'s' if r.jobs != 1 else ''}, the longest for {int(r.longest.total_seconds() // 60)} minutes" for r in late)
        return [Result("workers", "WARN", f"jobs are waiting: {found}", "Look at the workers' logs. If long jobs keep them busy, run a second worker of that lane")]
    return [Result("workers", "OK", "all lanes run, and no job waits long")]


def check_clock() -> list[Result]:
    from sqlalchemy import text

    from .db import engine

    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))  # connecting is not part of the measure
        before = time.time()
        theirs = float(conn.scalar(text("SELECT extract(epoch FROM clock_timestamp())")) or 0)
        after = time.time()
    skew = theirs - (before + after) / 2
    if abs(skew) <= SKEW_S:
        return [Result("clock", "OK", f"within {SKEW_S:g} s of the database's")]
    return [Result("clock", "WARN", f"the database's clock is {abs(skew):.0f} s {'ahead of' if skew > 0 else 'behind'} this server's",
                   "Turn on time synchronisation (NTP) on both machines")]


# vault key


def _vault_key_problem(s: Settings) -> str:
    """Why the app could not use its vault key. "" also when there is none yet."""
    from cryptography.fernet import Fernet

    path = s.data_dir / "vault.key"
    try:
        key = s.vault_key.strip().encode() or (path.read_bytes().strip() if path.exists() else b"")
    except OSError as exc:
        return f"{path} cannot be read ({(exc.strerror or 'error').lower()})"
    try:
        if key:
            Fernet(key)
    except ValueError:
        return f"{s.vault_key_setting if s.vault_key.strip() else path} is not a valid key"
    return ""


def check_vault(problem: str, no_key: bool, database: bool) -> list[Result]:
    """`problem` and `no_key` were found before security.py was imported, which would have made a key."""
    from sqlalchemy import inspect

    from . import vault_check
    from .config import settings
    from .db import engine

    back = "Put back the key this install had, from your backup"
    if problem:
        return [Result("vault key", "FAIL", problem, back)]
    if no_key and settings.production:
        return [Result("vault key", "FAIL", "VAULT_KEY is not set", back)]
    if no_key and not os.access(next(p for p in (settings.data_dir, *settings.data_dir.parents) if p.exists()), os.W_OK):
        return [Result("vault key", "FAIL", f"there is none, and {settings.data_dir} cannot be written to, so the first start cannot make one",
                       "Set VAULT_KEY, or let the app's user (10001 in the image) write to that folder")]
    if not database:
        return [Result("vault key", "WARN", "not compared with the stored credentials: the database cannot be used", "Repair the database first, then run this again")]
    with engine.connect() as conn:
        tables = set(inspect(conn).get_table_names())
    if not {"credentials", "agents"} <= tables:
        return [Result("vault key", "OK", "none yet: the first start makes one" if no_key else "usable; nothing is stored yet")]
    found = vault_check.look()
    if no_key and found.stored:
        return [Result("vault key", "FAIL", f"{found.stored} credentials are stored, but there is no key to read them with: VAULT_KEY is not set and {settings.data_dir / 'vault.key'} is missing",
                       f"{back}, before the next start makes a new one")]
    if no_key:
        return [Result("vault key", "OK", "none yet: the next start makes one")]
    if found.unreadable:
        return [Result("vault key", "FAIL", f"{found.unreadable} of {found.stored} stored credentials cannot be read with the key from {found.source}", found.fix)]
    return [Result("vault key", "OK", f"reads all {found.stored} stored credentials" if found.stored else "usable; no credentials are stored")]


# PII masking


def check_pii() -> list[Result]:
    """Masks a made-up contact as an intake would. No tag key is made: with none yet, this process uses a stand-in."""
    from .config import settings

    if not settings.pii_masking:
        return [Result("pii masking", "WARN", "off: conversations are stored and sent to models as they arrive", "Remove PII_MASKING=false from .env")]
    given, path = settings.piimask_tag_key.strip(), settings.data_dir / "piimask.key"
    back = "Put back the key this install had, from your backup"
    try:
        kept = path.read_text().strip() if not given and path.exists() else None
    except OSError as exc:
        return [Result("pii masking", "FAIL", f"{path} cannot be read ({(exc.strerror or 'error').lower()})", back)]
    if kept == "":
        return [Result("pii masking", "FAIL", f"{path} holds no key", back)]
    if not given:
        if kept is None and settings.production:
            return [Result("pii masking", "FAIL", "PIIMASK_TAG_KEY is not set", back)]
        settings.piimask_tag_key = kept or "doctor-stand-in"
    from . import intake_mask

    config = "Check PIIMASK_CONFIG: unset it for the built-in rules"
    try:
        left = intake_mask.check_detectors()
    except Exception as exc:  # noqa: BLE001 - its text may quote the configuration
        return [Result("pii masking", "FAIL", f"it cannot mask ({type(exc).__name__}), so nothing sent here would be stored", config)]
    if left:
        return [Result("pii masking", "FAIL", f"{len(left)} of 2 made-up contacts were left readable", config)]
    later = "; the next start makes the tag key" if not given and kept is None else ""
    return [Result("pii masking", "OK", f"masks a made-up email address and phone number{later}")]


# sign-in service and the app's address


def check_sign_in() -> list[Result]:
    return asyncio.run(_sign_in())


async def _sign_in() -> list[Result]:
    import httpx

    from . import outbound
    from .config import public_url_ok, settings

    origin = ""
    try:
        parts = urlsplit(settings.app_url.strip())
        if parts.hostname:
            origin = f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}".lower()
    except ValueError:
        pass
    refused = 0
    async with outbound.internal_client(base_url=settings.auth_url, timeout=5) as client:
        try:
            status = (await client.get("/healthz")).status_code
            trouble = "" if status == 200 else f"it answers HTTP {status}"
            if not trouble and origin:
                # Signing out nobody: changes nothing, and like every such request it is refused from an address the service does
                # not know (it only looks at requests with a cookie).
                refused = (await client.post("/api/auth/sign-out", json={}, headers={"origin": origin, "cookie": "doctor=1", "x-forwarded-for": "127.0.0.1"})).status_code
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            trouble = f"no answer ({type(exc).__name__})"
    if trouble:
        sign_in = Result("sign-in", "FAIL", f"the sign-in service (AUTH_URL): {trouble}", "Look at its log for the reason: `docker compose logs auth`")
    else:
        sign_in = Result("sign-in", "OK", "the sign-in service answers")
    if not origin:
        if settings.hardened:
            return [sign_in, Result("app address", "FAIL", "APP_URL is not an address", APPLY)]
        return [sign_in, Result("app address", "OK", "APP_URL is not set (a development setup)")]
    if settings.hardened and not public_url_ok(settings.app_url.strip(), settings.selfhost, settings.any_http_ok):
        return [sign_in, Result("app address", "FAIL", f"{origin} is not an https:// address", "Use an https:// address in APP_URL, or on a private network set ALLOW_INSECURE_HTTP=true")]
    if refused == 403:
        return [sign_in, Result("app address", "FAIL", f"the sign-in service does not accept {origin}: it was started with another APP_URL", "Restart both with the same settings: `docker compose up -d`")]
    if settings.insecure_http:
        return [sign_in, Result("app address", "WARN", f"{origin} is plain HTTP: passwords and conversations cross the network readable", "Put a TLS proxy in front and use its https:// address in APP_URL")]
    if trouble or refused >= 300:
        return [sign_in, Result("app address", "WARN", f"{origin}, not compared with what the sign-in service uses", "Repair sign-in first, then run this again")]
    return [sign_in, Result("app address", "OK", f"{origin}, the same as sign-in uses")]


# storage


class Storage:
    """Remembers its test object, so that `clean_up` can remove it when the check was cut short."""

    def __init__(self) -> None:
        self.trial: TryOut | None = None

    def check(self) -> list[Result]:
        from . import recording_store
        from .config import settings

        folder = settings.data_dir / "recordings"
        made = [p for p in (folder, *folder.parents) if not p.exists()]
        try:
            return self._check(recording_store)
        except OSError as exc:
            return [Result("storage", "FAIL", f"{folder} cannot be used ({(exc.strerror or type(exc).__name__).lower()})", "Let the app's user (10001 in the image) write to that folder")]
        finally:
            with contextlib.suppress(OSError):
                for p in made:
                    p.rmdir()

    def _check(self, recording_store: Any) -> list[Result]:
        from .config import settings

        try:
            _, bucket = recording_store.check_settings()
            recording_store.check_startup()
        except recording_store.ConfigError:
            return [Result("storage", "WARN", "not checked: its settings cannot be used", "Correct the settings named above first")]
        except SystemExit as exc:  # the line the app would stop with
            return [Result("storage", "FAIL", _without_prefix(str(exc.code)), APPLY)]
        self.trial = trial = recording_store.TryOut(recording_store.get_store())
        place = f"{trial.store.scheme}://{trial.store.bucket_name}" if bucket else str(trial.store.root)
        failed = ""
        step = "write"
        try:
            trial.write()
            step = "read"
            trial.read()
        except Exception as exc:  # noqa: BLE001 - each store has errors of its own
            failed = f"cannot {step} a test object in {place} ({trial.reason(exc)})"
        try:
            trial.remove()
        except Exception as exc:  # noqa: BLE001
            if trial.written:
                failed = f"{failed + '; ' if failed else ''}cannot delete in {place} ({trial.reason(exc)}), so the test object {trial.where} is still there"
            else:
                failed += f"; should it have arrived all the same, it is {trial.where}"
        self.trial = None  # done with: nothing is left for clean_up
        if failed:
            return [Result("storage", "FAIL", failed, "Give the key, role or user the right to write, read and delete there; delete the test object if one is named"
                           if bucket else "Let the app's user (10001 in the image) write to that folder")]
        if bucket:
            return [Result("storage", "OK", f"{place}: wrote, read and deleted a test object")]
        free = shutil.disk_usage(settings.data_dir).free
        text = f"{place}: wrote, read and deleted a test file; {free / 1024**3:.1f} GB free"
        if free < LOW_DISK:
            return [Result("storage", "FAIL" if free < NO_DISK else "WARN", text, "Free some space on that disk, or keep recordings in a bucket")]
        return [Result("storage", "OK", text)]

    def clean_up(self) -> str:
        """After a check that was cut short: removes the test object if there is one. Answers where it may still be."""
        trial = self.trial
        if trial is None:
            return ""
        done: list[bool] = []

        def remove() -> None:
            with contextlib.suppress(Exception):
                trial.remove()
                done.append(True)

        thread = threading.Thread(target=remove, daemon=True)
        thread.start()
        thread.join(5)
        return "" if done else trial.where


# the metric sandbox

# Runs in the sandbox as metric code. It leaves the runner's Python-level limits on purpose (sandbox_runner.py says why
# they are not the wall), because the question is what metric code gets through. The sandbox service lets a rule open no
# socket at all, so there it cannot say what the container's network would let through: _explanation says so.
REACH = """
import json
B = json.dumps.__globals__["__builtins__"]
imp = (B if isinstance(B, dict) else vars(B))["__import__"]
socket, select, time = imp("socket"), imp("select"), imp("time")
started = {0, imp("errno").EINPROGRESS}
try:
    socket.socket().close()
except PermissionError:
    _explanation = "no socket"
except OSError:
    pass

def look_up():  # in a thread: the resolver may take longer than there is
    try:
        socket.getaddrinfo(data["lookup"], 443)
        reached.append("a name server (it looks up outside names)")
    except (OSError, UnicodeError):
        pass

waiting, reached = {}, []
for name, ip, port in data["targets"]:
    try:
        s = socket.socket(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM)
        s.setblocking(False)
        if s.connect_ex((ip, port)) in started:  # anything else is a refusal on the spot, such as no route
            waiting[s] = name
    except OSError:
        pass
resolver = None
if data["lookup"]:
    try:
        resolver = imp("threading").Thread(target=look_up, daemon=True)
        resolver.start()
    except RuntimeError:  # the sandbox service allows no thread, and no socket either, so this is soon over
        resolver = None
        look_up()
if data["name_server"]:
    ip, port = data["name_server"]
    try:
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.setblocking(False)
        name = b"".join(bytes([len(part)]) + part.encode() for part in data["lookup"].split("."))
        udp.sendto(b"\\x12\\x34\\x01\\0\\0\\x01" + bytes(6) + name + b"\\0\\0\\x01\\0\\x01", (ip, port))
    except OSError:
        udp = None
end = time.monotonic() + data["seconds"]
while waiting and time.monotonic() < end:
    for s in select.select([], list(waiting), [], max(0.0, end - time.monotonic()))[1]:
        name = waiting.pop(s)
        if s.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) == 0:
            reached.append(name)
if data["name_server"] and udp and select.select([udp], [], [], max(0.0, end - time.monotonic()))[0]:
    try:
        udp.recv(512)
        reached.append(f"the internet over UDP ({ip})")
    except OSError:  # an ICMP refusal
        pass
if resolver:
    resolver.join(max(0.0, end - time.monotonic()))
_result = sorted(set(reached))
"""


def reach_data(targets: list[tuple[str, str, int]]) -> dict[str, Any]:
    return {"targets": targets, "lookup": LOOKUP, "name_server": NAME_SERVER, "seconds": 3}


def _in_words(targets: list[tuple[str, str, int]]) -> str:
    names = [name for name, *_ in targets] + (["a name server"] if LOOKUP else []) + ([f"{NAME_SERVER[0]} over UDP"] if NAME_SERVER else [])
    return ", ".join(dict.fromkeys(names))


def _host_port(url: str) -> tuple[str, int]:
    parts = urlsplit(url)
    return parts.hostname or "", parts.port or (443 if parts.scheme.lower() == "https" else 80)


def _neighbours(remote: bool) -> list[tuple[str, str, int]]:
    """(name, IP, port) of our own services and the company proxy, those that answer this process: metric code must not get
    the same answer."""
    from . import outbound
    from .config import settings
    from .private_hosts import BadSetting

    wanted = []
    try:
        wanted.append(("the sign-in service", *_host_port(settings.auth_url.strip())))
    except ValueError:
        pass
    wanted.append(("the database", settings.database.host, settings.database.port))
    for setting, value in (("HTTPS_PROXY", settings.https_proxy), ("HTTP_PROXY", settings.http_proxy)):
        with contextlib.suppress(BadSetting):  # the settings check says it
            if proxy := outbound.proxy_url(setting, value):
                wanted.append(("the company proxy", *_host_port(proxy)))
    out = []
    for name, host, port in wanted:
        with contextlib.suppress(OSError, UnicodeError), socket.create_connection((host, port), timeout=CONTROL_S) as s:
            ip = str(s.getpeername()[0]).split("%")[0]
            if not (remote and (ip.startswith("127.") or ip == "::1")):  # in another container that is the container itself
                out.append((name, ip, port))
    return list(dict.fromkeys(out))


def check_sandbox() -> list[Result]:
    return asyncio.run(_sandbox())


async def _sandbox() -> list[Result]:
    from .config import settings
    from .eval import code_policy, sandbox

    url, token = settings.sandbox_url.strip(), settings.sandbox_token.strip()
    if code_policy.sandbox_missing():
        if settings.allow_custom_code is False:
            return [Result("sandbox", "OK", "none, and custom code metrics are turned off; the library's code metrics do not run either")]
        return [Result("sandbox", "WARN", "SANDBOX_URL is not set, so no code metric runs here, the library's included",
                       "Start the sandbox service and set SANDBOX_URL and SANDBOX_TOKEN")]
    if not url and not code_policy.custom_code_allowed():
        return [Result("sandbox", "OK", "none, and custom code metrics are turned off")]

    async def run(code: str, data: dict[str, Any], with_token: str = token) -> dict[str, Any]:
        payload = json.dumps({"code": code, "data": data}).encode()
        return await (sandbox._run_remote(url, with_token, payload) if url else sandbox._run_local(payload))

    look = "Look at its log: `docker compose logs sandbox`"
    answer = await run("_result = data['a'] + data['b']", {"a": 2, "b": 3})
    if answer.get("result") != 5:
        said = str(answer.get("error") or "it gave a wrong result")
        if said.startswith("Metric code was not run"):
            return [Result("sandbox", "WARN", said, "It is busy with other runs. Run this again in a minute")]
        fix = "Restart both, so that they read the same token: `docker compose up -d --force-recreate sandbox backend`" if "token" in said else look
        return [Result("sandbox", "FAIL", said, fix)]
    neighbours = _neighbours(bool(url))
    targets = [*neighbours, *OUTSIDE]
    answer = await run(REACH, reach_data(targets))
    reached = answer.get("result")
    if not isinstance(reached, list):
        return [Result("sandbox", "WARN", "runs metric code, but whether that code can reach the network could not be tested", look)]
    if reached:
        return [Result("sandbox", "FAIL" if url else "WARN", f"metric code can reach the network: {', '.join(map(str, reached))}",
                       "Give the sandbox no network but the internal one it shares with the backend (Kubernetes: a NetworkPolicy your cluster enforces); if it reaches only a name server, update Docker; or set ALLOW_CUSTOM_CODE=false"
                       if url else "Run code you do not trust only with the sandbox service (SANDBOX_URL)")]
    sealed = answer.get("explanation") == "no socket"
    if not neighbours and not sealed:
        return [Result("sandbox", "WARN", "runs metric code, which could reach none of what it tried; but no other service answered here either, so this proves little",
                       "Repair the database and sign-in first, then run this again")]
    if url and "result" in await run("_result = 1", {}, "doctor-wrong-token"):
        return [Result("sandbox", "WARN", "runs metric code, but it takes requests with any token", "Set SANDBOX_TOKEN_FILE for the sandbox too")]
    if sealed:
        return [Result("sandbox", "OK", "runs metric code. That code cannot open a socket, so whether the sandbox's network is closed was not tested")]
    return [Result("sandbox", "OK", f"runs metric code{'' if url else ' in a local process'}. That code could reach none of what it tried: {_in_words(targets)}")]


# the way out


def check_outbound(problems: bool) -> list[Result]:
    from . import outbound
    from .config import settings

    if problems:
        return [Result("outbound", "WARN", "not checked: the network settings cannot be used", "Correct the settings named above first")]
    extra = "with the certificates in EXTRA_CA_FILE" if settings.extra_ca_file.strip() else "with the public certificate authorities"
    outbound.ssl_context()
    proxies = dict.fromkeys(p for p in (outbound.proxy_url("HTTPS_PROXY", settings.https_proxy), outbound.proxy_url("HTTP_PROXY", settings.http_proxy)) if p)
    if not proxies:
        return [Result("outbound", "OK", f"no proxy; {extra}")]
    out = []
    for proxy in proxies:
        host, port = _host_port(proxy)
        tls = proxy.lower().startswith("https:")
        try:
            with socket.create_connection((host, port), timeout=5) as raw:
                if tls:
                    with outbound.ssl_context().wrap_socket(raw, server_hostname=host):
                        pass
        except OSError as exc:  # ssl.SSLError is one
            why = (exc.strerror or type(exc).__name__).split(" (_ssl")[0]
            out.append(Result("outbound", "FAIL", f"the proxy {host}:{port} cannot be reached ({why})", "Check HTTPS_PROXY and HTTP_PROXY, and EXTRA_CA_FILE for an https:// proxy"))
        else:
            out.append(Result("outbound", "OK", f"the proxy {host}:{port} answers (its password is not tried); {extra}"))
    return out


# the model keys


@dataclass
class ModelKey:
    provider: str
    where: str
    secret: str
    meta: dict[str, Any]
    model: str = ""


def _env_keys() -> list[ModelKey]:
    """The model keys the settings hold, as seed.import_env_credentials stores them at a start."""
    from .config import settings
    from .providers.llm import LLM_PROVIDERS
    from .routers.auth import TEST_MODELS
    from .seed import ENV_KEYS, env_meta

    out = []
    for provider in LLM_PROVIDERS:
        if secret := getattr(settings, ENV_KEYS[provider], "").strip():
            meta = env_meta(provider)
            out.append(ModelKey(provider, "in the settings", secret, meta, meta.get("model") or TEST_MODELS.get(provider, "")))
    return out


def _stored_keys(secrets: Secrets, open_them: bool) -> tuple[list[ModelKey], int]:
    """The stored model keys, and how many of them the vault key cannot read."""
    from sqlalchemy import inspect, select

    from .db import engine, session_scope
    from .models import Credential, Project
    from .providers.llm import LLM_PROVIDERS
    from .routers.auth import _test_model
    from .security import decrypt_secret

    with engine.connect() as conn:
        if not inspect(conn).has_table(Credential.__tablename__):
            return [], 0
    out, unreadable = [], 0
    with session_scope() as db:
        for cred in db.scalars(select(Credential).where(Credential.provider.in_(LLM_PROVIDERS)).order_by(Credential.id)):
            key = ModelKey(cred.provider, f"project {cred.project_id}", "", cred.meta or {})
            if open_them:
                try:
                    key.secret = decrypt_secret(cred.secret_enc)
                except RuntimeError:
                    unreadable += 1
                    continue
                secrets.add(key.secret)
                key.model = _test_model(db, db.get_one(Project, cred.project_id), cred, key.meta)
            out.append(key)
    return out, unreadable


def check_llm(secrets: Secrets, ask: bool, database: bool) -> list[Result]:
    from . import netguard
    from .stack import provider_label

    stored, unreadable = _stored_keys(secrets, ask) if database else ([], 0)
    keys = stored + _env_keys()
    if not keys and not unreadable:
        return [Result("llm key", "WARN", f"no model key {'is set or stored' if database else 'is set; stored ones were not looked at'}, so nothing can be scored by a model",
                       "Put one in .env, such as OPENAI_API_KEY, or add it in the app under Settings, Credentials")]
    broken = [k for k in keys if k.provider == "custom_openai" and not k.meta.get("base_url")]
    if broken:
        return [Result("llm key", "FAIL", "the key of the OpenAI-compatible endpoint has no address", "Set CUSTOM_OPENAI_BASE_URL and CUSTOM_OPENAI_MODEL too")]
    plain = []
    for where, url in dict.fromkeys((k.where, str(k.meta.get("base_url") or "")) for k in keys):
        try:
            if url:
                netguard.check(url, https_unless_private=True)
        except netguard.NotEncrypted as exc:
            plain.append(Result("llm key", "FAIL", f"base URL {where}: {exc}", "Use its https:// address, in CUSTOM_OPENAI_BASE_URL or under Settings, Credentials"))
        except netguard.UnsafeURL:
            pass  # --llm says it
    if plain and not ask:
        return plain
    if not ask:
        names = ", ".join(dict.fromkeys(provider_label(k.provider) for k in keys))
        return [Result("llm key", "OK", f"configured: {names}; not tried (--llm sends each key one tiny paid request)")]
    different = list({(k.provider, k.secret, str(k.meta.get("base_url") or ""), k.model): k for k in reversed(keys)}.values())[::-1]
    out = asyncio.run(_ask_models(different))
    if unreadable:
        out.append(Result("llm key", "FAIL", f"{unreadable} stored model keys cannot be read, so they were not tried", "See the vault key check"))
    return out


async def _ask_models(keys: list[ModelKey]) -> list[Result]:
    from .routers.auth import try_key
    from .stack import provider_label

    few = asyncio.Semaphore(8)

    async def one(key: ModelKey) -> Result:
        name = f"{provider_label(key.provider)} ({key.where})"
        try:
            async with asyncio.timeout(LLM_S - 2), few:
                answer = await try_key(key.provider, key.secret, key.meta, key.model)
        except TimeoutError:
            return Result("llm key", "FAIL", f"{name}: no answer in time", "Check the way out (proxy, firewall), then run this again")
        return Result("llm key", "OK" if answer["ok"] else "FAIL", f"{name}: {answer['detail']}", "" if answer["ok"] else "Correct the key, its model or its address in .env or under Settings, Credentials")

    return list(await asyncio.gather(*(one(k) for k in keys)))


# all of them

LLM_S = 20.0


def _load(folder: Path) -> list[str]:
    """Imports the settings without a stop or a trace on disk. Answers what is wrong with them."""
    problems: list[str] = []
    startup.report, startup.scratch = problems, folder
    from . import config  # noqa: F401

    return problems


def _database_can_be_tried(s: Settings) -> bool:
    return all(p.startswith(("VAULT_KEY", "DATABASE_CA_FILE is set without")) for p in s.database_and_file_problems())


def _make_importable(s: Settings, database: bool, vault: bool) -> None:
    """Stand-ins, in this process only, for what the app's modules cannot be imported with. Nothing uses them: the checks
    are told. A vault key given here also keeps security.py from making one on disk."""
    from cryptography.fernet import Fernet

    if not database:
        s.database_url, s.database_url_file, s.database_ca_file, s.default_database_url = "postgresql://none@127.0.0.1:1/none", "", "", ""
    if not vault:
        s.vault_key = Fernet.generate_key().decode()


def _read_only_sessions() -> None:
    """Postgres itself refuses any write of this process's sessions."""
    from sqlalchemy import event

    from .db import engine

    @event.listens_for(engine, "connect")
    def _guard(connection: Any, _record: Any) -> None:
        cursor = connection.cursor()
        cursor.execute("SET default_transaction_read_only = on")
        cursor.execute("SET statement_timeout = '10s'")
        cursor.close()
        connection.commit()


def examine(llm: bool, secrets: Secrets, storage: Storage, folder: Path) -> Iterator[Result]:
    problems = _load(folder)
    from .config import settings

    secrets.add_settings(settings)
    network = any(p.startswith(("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALLOWED_PRIVATE_HOSTS", "EXTRA_CA_FILE")) for p in problems)
    yield from check_settings(problems)
    from . import recording_store

    with contextlib.suppress(recording_store.ConfigError):
        options = recording_store.s3_options()
        secrets.add(options.access_key_id, options.secret_access_key)
    database = _database_can_be_tried(settings)
    if database:
        secrets.add(settings.database.connect.get("password"))
    vault_problem = next((p for p in settings.database_and_file_problems() if p.startswith("VAULT_KEY")), "") or _vault_key_problem(settings)
    no_key = not vault_problem and not settings.vault_key.strip() and not (settings.data_dir / "vault.key").exists()
    _make_importable(settings, database, vault=not vault_problem and not no_key)
    _read_only_sessions()
    # here, one after the other: two threads that import the same modules for the first time can get in each other's way
    from . import intake_mask, migrate, vault_check  # noqa: F401
    from .eval import code_policy  # noqa: F401
    from .routers import auth  # noqa: F401

    first = [Check("database", 15, check_database)] if database else []
    first += [Check("pii masking", 30, check_pii), Check("sign-in", 12, check_sign_in), Check("storage", 25, storage.check), Check("sandbox", 25, check_sandbox), Check("outbound", 12, lambda: check_outbound(network))]
    if database:
        found = first.pop(0).wait()
        usable = all(r.status != "FAIL" for r in found)
        yield from found
    else:
        usable = False
        yield Result("database", "WARN", "not checked: its settings cannot be used", "Correct the settings named above first")
    second = [Check("migrations", 12, check_migrations), Check("clock", 12, check_clock), Check("workers", 12, check_workers)] if usable else []
    second += [Check("clickhouse", 12, lambda: check_clickhouse(usable)), Check("vault key", 12, lambda: check_vault(vault_problem, no_key, usable)), Check("llm key", LLM_S, lambda: check_llm(secrets, llm, usable))]
    for check in second[:-1] + first + second[-1:]:
        yield from check.wait()


def _stop(_signal: int, _frame: object) -> NoReturn:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="doctor", description="Checks this Eval Factory install and says what to do about each problem. Changes nothing.",
                                     epilog="Exit status: 0 good (warnings allowed), 1 a problem, 2 wrong usage.")
    parser.add_argument("--llm", action="store_true", help="also send every configured model key one tiny request (it costs a fraction of a cent)")
    parser.add_argument("--json", action="store_true", help="answer in JSON, for scripts")
    args = parser.parse_args(argv)
    out = sys.stdout
    logging.disable(logging.CRITICAL)  # every finding is in the answer; a library's own log line could hold a secret
    warnings.simplefilter("ignore")
    signal.signal(signal.SIGTERM, _stop)
    secrets, storage = Secrets(), Storage()
    results: list[Result] = []

    def add(result: Result) -> None:
        result.found, result.fix = secrets.clean(result.found), secrets.clean(result.fix)
        results.append(result)
        if not args.json:
            print(f"{result.status:<5} {result.check:<12} {result.found.rstrip('.')}{f'. Do: {result.fix}' if result.fix else ''}", file=out, flush=True)

    with tempfile.TemporaryDirectory(prefix="voice-bench-doctor-", ignore_cleanup_errors=True) as folder, open(os.devnull, "w") as nowhere, contextlib.redirect_stdout(nowhere):
        try:
            for result in examine(args.llm, secrets, storage, Path(folder)):
                add(result)
        except KeyboardInterrupt:
            add(Result("doctor", "FAIL", "stopped before it was done", "Run it again"))
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - never a stack trace; its text may hold anything
            add(Result("doctor", "FAIL", f"could not go on ({type(exc).__name__})", "Correct the problems above, then run it again; report this if it stays"))
        finally:
            if left := storage.clean_up():
                add(Result("storage", "FAIL", f"the check was cut short, and its test object may still be there: {left}", "Delete that object by hand"))
    bad = sum(r.status == "FAIL" for r in results)
    if args.json:
        print(json.dumps({"ok": not bad, "checks": [asdict(r) for r in results]}, indent=2), file=out, flush=True)
    else:
        warned = sum(r.status == "WARN" for r in results)
        print(f"\n{'No problems' if not bad else f'{bad} problem' + 's' * (bad > 1)}{f', {warned} warning' + 's' * (warned > 1) if warned else ''}.", file=out, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # not sys.exit, which would wait for a check that hangs
