#!/usr/bin/env python3
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Back up this Eval Factory into one file, while it runs.

    python3 selfhost/scripts/backup.py [--passphrase-file FILE] DIR_OR_NEW_FILE

The file holds the database, the recordings and the original messages on local disk, the key that opens the stored AI keys
(vault.key), the key of the masking tags (piimask.key), the sign-in secret, .env, the files in the secrets folder and your own connector files (*.py in
the folder that Compose mounts at /app/connectors: selfhost/connectors, or the one CONNECTORS_DIR names). WHOEVER HAS THE FILE HAS ALL OF THESE: keep it like
a password. It is made readable by you alone (mode 0600), and --passphrase-file encrypts it with openssl; then nothing
unencrypted is written. Restore: restore.py beside this one.

Why the parts fit together: `pg_dump` copies the database as it is at one moment, and the files are copied after it. The app
writes a recording and a key before the database names them and never changes a recording, so what the copied database names
is there. The one exception is a conversation somebody deletes during the backup: it comes back without its files.
A conversation that arrives while the database is copied may come back only when the restored app runs, up to ten minutes after it
starts, replayed from its saved raw payload: normally with its audio, but without its audio when that was not stored yet at that moment.

Exit status: 0 the backup is complete; 1 there is none; 3 the file was written, but something is missing in it, as it says.

Python 3.9+, standard library only; needs Docker with Compose. No secret is printed or put on a command line.
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import fcntl
import functools
import hashlib
import hmac
import io
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import IO, Any, Callable, Iterable, Iterator, NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[2]
KIND, FORMAT = "voice-bench-backup", 1
MANIFEST = "manifest.json"  # the last member: an archive that was cut off has none
SMALL = 1024 * 1024  # no key or settings file is larger
CHUNK = 1024 * 1024
PIECE = 16 * 1024 * 1024  # the dump is stored in pieces of this size, so that it goes from pg_dump into the archive and nowhere else
KEPT = {"recordings": "recordings", "raw": "original messages"}  # the folders of appdata that are backed up, and what is in them
DATA = "/app/data/"  # how the database names a file in them starts with this
NOT_COPIED = "NOTE: ClickHouse (the chdata volume) is not in this file, so the scores and traces are not backed up"
SECRETS = "/run/voice-bench"  # the secrets folder, as the containers see it
MOUNTED = "/app/connectors"  # the folder of the customer's connector files, likewise
MOUNTS = {"pgdata": ("postgres", "/var/lib/postgresql"), "appdata": ("backend", "/app/data"), "authdata": ("auth", "/app/data")}


class Key(NamedTuple):
    """A secret that the stored data needs: a setting, a file that NAME_FILE names, or a file made at the first start."""

    field: str  # its fingerprint in the manifest
    service: str  # which one reads the setting
    made: str  # the generated file, in the archive
    lost: str  # what happens without it

    @property
    def in_volume(self) -> str:
        """The generated file, in the container that runs FILES."""
        return self.made.replace("appdata/", "/vol/app/").replace("authdata/", "/vol/auth/")


KEYS = {"VAULT_KEY": Key("vault_key", "backend", "appdata/vault.key", "stored AI keys cannot be read"),
        "BETTER_AUTH_SECRET": Key("auth_secret", "auth", "authdata/auth.secret", "two-step sign-in will not work"),
        "PIIMASK_TAG_KEY": Key("tag_key", "backend", "appdata/piimask.key", "a masked phone number or id gets another tag than before")}
FOR_CHILDREN = ("PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "SSH_AUTH_SOCK", "DOCKER_CONFIG", "DOCKER_CERT_PATH", "DOCKER_TLS",
                "DOCKER_TLS_VERIFY", "DOCKER_API_VERSION", "DOCKER_DEFAULT_PLATFORM")
# Exported with another value than in .env, one of these means another install or other data than .env does.
DECIDES = ("COMPOSE_PROJECT_NAME", "COMPOSE_FILE", "COMPOSE_PATH_SEPARATOR", "COMPOSE_PROFILES", "COMPOSE_ENV_FILES", "COMPOSE_DISABLE_ENV_FILE",
           *KEYS, *(f"{name}_FILE" for name in KEYS), "POSTGRES_PASSWORD", "DATABASE_CA_FILE", "SECRETS_DIR", "CONNECTORS_DIR", "RECORDINGS_BUCKET", "RECORDINGS_PREFIX")
# The names that Compose looks for by itself. One that we did not know would count for `docker compose up`, and not here.
OVERRIDES = ("compose.override.yml", "compose.override.yaml", "docker-compose.override.yml", "docker-compose.override.yaml")


class Stop(Exception):
    """One or two sentences for the person at the keyboard: what is wrong and what to do."""

    def __init__(self, text: str, code: int = 1) -> None:
        super().__init__(text)
        self.code = code


# Runs as root in a throwaway container of the backend image, without a network, on the install's volumes.
# argv: command, appdata, authdata, secrets folder, and what the command needs. A volume that is not mounted is not there.
FILES = r'''
import hashlib, io, json, os, pathlib, re, shutil, stat, sys, tarfile
command, app, auth, secrets = sys.argv[1], *map(pathlib.Path, sys.argv[2:5])
more = sys.argv[5:]
OWNERS = {"appdata": (app, 10001), "authdata": (auth, 1000)}

def own(path, uid, gid, mode):
    if os.geteuid() == 0:
        os.chown(path, uid, gid, follow_symlinks=False)
    os.chmod(path, mode)

def fingerprint(path):
    try:
        return hashlib.sha256(b"voice-bench:" + path.read_bytes().strip()).hexdigest()
    except OSError:
        return ""

def info():
    revisions = []
    for f in pathlib.Path(more[0]).glob("*.py"):
        revisions += re.findall(r"""^revision(?:: str)? = ["'](\w+)["']""", f.read_text(), re.M)
    print(json.dumps({"free": shutil.disk_usage("/").free, "revisions": revisions,  # the volumes are on the same disk of Docker's
        "fingerprints": {p: fingerprint(pathlib.Path(p)) for p in more[1:]}}))

def read():
    left_out = []
    out = tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.GNU_FORMAT)
    def add(path, name):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return  # deleted meanwhile; backup.py asks the database whether it is missed
        except OSError:
            left_out.append(name)
            return
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                left_out.append(name)
                return
            member = tarfile.TarInfo(name)
            member.size, member.mtime = st.st_size, int(st.st_mtime)
            out.addfile(member, f)  # a file that still grows is cut at this size: the database names a recording only when it is whole
    def tree(folder, name):
        def unreadable(exc):
            if not isinstance(exc, FileNotFoundError):
                left_out.append(f"{name}/{os.path.relpath(exc.filename, folder)}")
        for at, dirs, files in os.walk(folder, onerror=unreadable):
            dirs.sort()
            left_out.extend(f"{name}/{os.path.relpath(os.path.join(at, d), folder)}" for d in dirs if os.path.islink(os.path.join(at, d)))
            for f in sorted(files):
                path = os.path.join(at, f)
                if f != ".gitignore":
                    add(path, f"{name}/{os.path.relpath(path, folder)}")
    for made in more:
        volume, _, rest = made.partition("/")
        add(OWNERS[volume][0] / rest, made)
    tree(secrets, "settings/secrets")
    for kept in ("recordings", "raw"):
        tree(app / kept, "appdata/" + kept)
    report = json.dumps({"left_out": left_out}).encode()
    member = tarfile.TarInfo("report.json")
    member.size = len(report)
    out.addfile(member, io.BytesIO(report))
    out.close()

def inside():
    """A file in one of the volumes, "" when there is none: `docker compose create` made them, but an override can put one on a folder that is in use."""
    print(next((str(p) for top in (app, auth, app.parent / "pg") for p in top.rglob("*") if not p.is_dir() or p.is_symlink()), ""))

def write():
    """The members of the tar on stdin, whose names restore.py has checked, into the empty volumes."""
    done = False
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
        for member in tar:
            if member.name == "end":
                done = True
                break
            volume, _, rest = member.name.partition("/")
            top, owner = OWNERS[volume]
            path = top / rest
            for folder in reversed(path.relative_to(top).parents[:-1]):
                if not (top / folder).is_dir():
                    (top / folder).mkdir()
                    own(top / folder, owner, owner, 0o750)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as f:
                shutil.copyfileobj(tar.extractfile(member), f, 1 << 20)
                f.flush()
                os.fsync(fd)
            own(path, owner, owner, 0o640 if "/" in rest else 0o600)  # a recording or an original, or a key
            os.utime(path, (member.mtime, member.mtime))
    if not done:
        sys.exit("the files did not arrive completely")

{f.__name__: f for f in (info, read, inside, write)}[command]()
'''


def fingerprint(secret: bytes) -> str:
    """Tells two keys apart without showing either."""
    return hashlib.sha256(b"voice-bench:" + secret.strip()).hexdigest()


def quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def run(cmd: list[str], what: str, *, data: Optional[bytes] = None, env: Optional[dict[str, str]] = None, quiet: bool = False) -> bytes:
    """What it printed. Stop with its own last words when it fails, or without them (`quiet`) when they may quote a secret."""
    given: dict[str, Any] = {"input": data} if data is not None else {"stdin": subprocess.DEVNULL}
    try:
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment(env), cwd=ROOT, **given)
    except FileNotFoundError:
        raise Stop(f"{cmd[0]} is not installed, or not on the PATH") from None
    if done.returncode:
        raise Stop(f"{what} failed" + ("" if quiet else f": {last_words(done.stderr)}"))
    return done.stdout or b""


def environment(more: Optional[dict[str, str]] = None) -> dict[str, str]:
    """For every program that is started here. Nothing else that is exported in the shell reaches one: Compose prefers it to .env."""
    return {**{n: os.environ[n] for n in FOR_CHILDREN if n in os.environ}, **(more or {})}


@functools.lru_cache(maxsize=None)
def docker() -> tuple[str, ...]:
    """The command for the Docker that the shell means now, decided once: `docker context use` elsewhere changes nothing here."""
    context = run(["docker", "context", "show"], "asking Docker for its context", env={n: os.environ[n] for n in ("DOCKER_HOST", "DOCKER_CONTEXT") if n in os.environ}).decode().strip()
    host = os.environ.get("DOCKER_HOST", "")
    return ("docker", "-H", host) if host and context == "default" else ("docker", "--context", context)


def last_words(stderr: bytes) -> str:
    return "\n  ".join(stderr.decode("utf-8", "replace").strip().splitlines()[-6:]) or "it gave no reason"


class Feed:
    """The input of a command that is given piece by piece."""

    def __init__(self, proc: subprocess.Popen[bytes], what: str, whole: bool) -> None:
        self.proc, self.what, self.whole, self.early = proc, what, whole, False

    def write(self, data: bytes) -> int:
        assert self.proc.stdin
        if not self.early and not self.proc.stdin.closed:
            try:
                self.proc.stdin.write(data)
            except BrokenPipeError:
                self.early = True
                self.ended()
        return len(data)

    def ended(self) -> None:
        assert self.proc.stderr
        said = self.proc.stderr.read()
        if self.proc.wait() or (self.early and self.whole):
            raise Stop(f"{self.what} failed: {last_words(said)}")


@contextlib.contextmanager
def feeding(cmd: list[str], what: str, env: Optional[dict[str, str]] = None, whole: bool = False) -> Iterator[Feed]:
    """It has ended well when the block is left without an error. `whole`: it must have taken all of its input. pg_restore may
    stop reading when it has what it needs."""
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=environment(env), cwd=ROOT)
    assert proc.stdin and proc.stderr
    feed = Feed(proc, what, whole)
    try:
        yield feed
        if not feed.early:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                feed.early = True
            feed.ended()
    finally:
        if proc.poll() is None:
            proc.kill()
        with contextlib.suppress(OSError):
            proc.stdin.close()
        proc.stderr.close()
        proc.wait()


def values(env: bytes, names: Iterable[str]) -> dict[str, str]:
    """What these settings are in a .env, read by Compose itself, with a compose file that does nothing else. No other line of the
    .env has an effect. Compose opens the file more than once; a pipe serves it each time and leaves nothing on the disk."""
    names, done = list(names), threading.Event()
    with tempfile.TemporaryDirectory(prefix="voice-bench-") as folder:  # mode 0700
        pipe, reader = Path(folder, "env"), Path(folder, "reader.json")
        os.mkfifo(pipe, 0o600)
        reader.write_text(json.dumps({"name": "reader", "services": {"reader": {"image": "none", "environment": {n: "${%s-}" % n for n in names}}}}))

        def give() -> None:
            while not done.wait(0.05):  # the one who read sees the end before it begins again
                with contextlib.suppress(BrokenPipeError), open(pipe, "wb") as f:
                    if not done.is_set():
                        f.write(env + b"\n")

        giving = threading.Thread(target=give, daemon=True)
        giving.start()
        try:
            text = run([*docker(), "compose", "--project-directory", folder, "-p", "reader", "--env-file", str(pipe), "-f", str(reader), "config", "--format", "json"], "reading a .env", quiet=True)
        finally:
            done.set()
            last = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)  # lets go of a writer that still waits for a reader
            giving.join()
            os.close(last)
    found = json.loads(text)["services"]["reader"].get("environment", {})
    return {n: (found.get(n) or "").replace("$$", "$") for n in names}


class Install:
    """The install in this folder. Which one that is, is decided here once, from the files in the folder alone: project, .env, compose
    files and Docker are in `command`, and every call uses that."""

    def __init__(self, other_env: Optional[Path] = None) -> None:
        self.env_file = ROOT / ".env"
        env = other_env or self.env_file
        self.env = env.read_bytes() if env.is_file() else b""
        chosen = values(self.env, ("COMPOSE_FILE", "COMPOSE_PATH_SEPARATOR", "CONNECTORS_DIR"))
        self.directory = ROOT
        if chosen["COMPOSE_FILE"]:
            self.files_used = [Path(ROOT, name) for name in chosen["COMPOSE_FILE"].split(chosen["COMPOSE_PATH_SEPARATOR"] or ":")]
            self.directory = self.files_used[0].parent
        elif (ROOT / "compose.yaml").is_file():
            overrides = [ROOT / n for n in OVERRIDES if (ROOT / n).is_file()]
            if len(overrides) > 1:
                raise Stop(f"Compose uses only one of {' and '.join(f.name for f in overrides)}: keep the one that this install needs. Nothing was changed")
            self.files_used = [ROOT / "compose.yaml", *overrides]
        else:
            self.files_used = [ROOT / "selfhost" / "compose.yaml"]
        if missing := [str(f) for f in self.files_used if not f.is_file()]:
            raise Stop(f"there is no {missing[0]}: run this from the folder Eval Factory was installed from")
        self.command = [*docker(), "compose", "--project-directory", str(self.directory), "--env-file", str(env if env.is_file() else os.devnull), *(x for f in self.files_used for x in ("-f", str(f)))]
        self.config: dict[str, Any] = self._config("--profile", "*")
        self.project: str = self.config["name"]
        self.command += ["-p", self.project]
        self.active = set(self._config()["services"])  # without those of a profile that nobody turned on
        self.backend: dict[str, Any] = self.config["services"]["backend"]
        # Compose writes $ as $$ in what it prints
        self.settings, self.auth_settings = ({k: (v or "").replace("$$", "$") for k, v in self.config["services"][n]["environment"].items()} for n in ("backend", "auth"))
        mounted = {name: next((v for v in self.config["services"].get(service, {}).get("volumes", []) if v["target"] == at), {"type": "nothing"}) for name, (service, at) in MOUNTS.items()}
        self.volumes = {name: self.config["volumes"][v["source"]]["name"] for name, v in mounted.items() if v["type"] == "volume"}
        self.elsewhere = {name: v["source"] for name, v in mounted.items() if v["type"] == "bind"}
        self.secrets = next((v["source"] for v in self.backend["volumes"] if v["target"] == SECRETS and v["type"] == "bind"), "")
        mount = next((v for v in self.backend["volumes"] if v["target"] == MOUNTED), {"type": "nothing", "source": ""})
        self.connectors = Path(mount["source"].replace("$$", "$")) if mount["type"] == "bind" else None
        self.connectors_in_volume = mount["type"] == "volume"
        # nobody has to make the folder that is mounted when nothing else is named; any other one must be there
        self.default_connectors = not chosen["CONNECTORS_DIR"] and self.connectors == Path(self.directory, "selfhost", "connectors")

    def _config(self, *options: str) -> dict[str, Any]:
        return json.loads(run([*self.command, *options, "config", "--format", "json"], "reading the settings (docker compose config)"))

    def shell_agrees(self) -> None:
        """What is exported in the shell is not used here, but by whoever types `docker compose` in that shell. Stop when it means another install or other data."""
        text = "".join(f.read_text(errors="replace") for f in self.files_used)
        names = {n for n in {*re.findall(r"(?<!\$)\$\{?([A-Za-z_]\w*)", text), *DECIDES} if n in os.environ and n not in FOR_CHILDREN}
        here = {**values(self.env, names), "COMPOSE_PROJECT_NAME": self.project}
        other = sorted(n for n in names if os.environ[n] != here[n])
        if wrong := [n for n in other if n in DECIDES or n.startswith("VOICE_BENCH_")]:
            raise Stop(f"your shell exports {', '.join(wrong)} with another value than {self.env_file} has. Only .env counts here, but `docker compose` in this shell would use the other one. "
                       f"Unset it (unset {' '.join(wrong)}), or write it into .env, and run this again. Nothing was changed")
        if other:
            print(f"NOTE: your shell exports {', '.join(other)}. That is not used here: only what is in {self.env_file} counts")

    def compose(self, *args: str, what: str = "", **more: Any) -> bytes:
        return run([*self.command, *args], what or f"docker compose {args[0]}", **more)

    def must_use_volumes(self, *names: str) -> None:
        for name in names:
            if name in self.elsewhere:
                raise Stop(f"{name} is not a Docker volume here, but the folder {self.elsewhere[name]}, and this only works with volumes. Change compose.override.yaml, or copy the data by other means")

    @property
    def existing(self) -> dict[str, str]:
        """The volumes that are there."""
        listed = run([*docker(), "volume", "ls", "--format", "{{.Name}}"], "asking Docker for the volumes").decode().split()
        return {name: volume for name, volume in self.volumes.items() if volume in listed}

    def files(self, command: str, *more: str, write: bool = False) -> list[str]:
        """The command line that runs a FILES command. Nothing it prints is kept in Docker's logs: `read` prints the keys."""
        existing, mode = self.existing, "" if write else ":ro"
        mounts = [f"{existing[n]}:{at}{mode}" for n, at in (("appdata", "/vol/app"), ("authdata", "/vol/auth"), ("pgdata", "/vol/pg")) if n in existing and not (write and n == "pgdata")]
        if not write:
            mounts += [f"{self.secrets}:{SECRETS}:ro"] if self.secrets and os.path.isdir(self.secrets) else []
        return [*docker(), "run", "--rm", "-i", "--pull", "never", "--network", "none", "--log-driver", "none", "--read-only", "--user", "0:0", "--cap-drop", "ALL", "--cap-add", "CHOWN",
                "--cap-add", "DAC_OVERRIDE", "--cap-add", "FOWNER", "--security-opt", "no-new-privileges", *(x for m in mounts for x in ("-v", m)),
                "--entrypoint", "python", self.backend["image"], "-I", "-c", FILES, command, "/vol/app", "/vol/auth", SECRETS, *more]

    def info(self) -> dict[str, Any]:
        named = [(self.auth_settings if key.service == "auth" else self.settings).get(f"{name}_FILE", "").strip() for name, key in KEYS.items()]
        paths = [*(key.in_volume for key in KEYS.values()), *filter(None, named)]
        return json.loads(run(self.files("info", "/app/backend/app/migrations/versions", *paths), "looking at the volumes"))

    def database(self) -> Database:
        if any(self.settings.get(n, "").strip() for n in ("DATABASE_URL", "DATABASE_URL_FILE")):
            return OwnDatabase(self)
        return BundledDatabase(self)


def keys_in_use(install: Install, prints: dict[str, str]) -> dict[str, str]:
    """{field of the manifest: fingerprint} of each key: the setting, the file a setting names, or the one made at the first start."""
    found = {}
    for name, key in KEYS.items():
        settings = install.auth_settings if key.service == "auth" else install.settings
        given = settings.get(name, "").strip()
        found[key.field] = fingerprint(given.encode()) if given else prints.get(settings.get(f"{name}_FILE", "").strip() or key.in_volume, "")
    return found


def masks(install: Install) -> bool:
    """Whether personal data is masked before it is stored. The words are those the app takes for false."""
    return install.settings.get("PII_MASKING", "").strip().lower() not in ("false", "0", "no", "off", "f", "n")


class Database:
    """Postgres' own tools, run in the postgres container (bundled) or in one started for the purpose (the client's own)."""

    bundled = True
    name = ""

    def tool(self, tool: str, *args: str, database: str = "", user: str = "") -> tuple[list[str], dict[str, str]]:
        """The command line, and the environment for it: that is where a password goes, never on the command line."""
        raise NotImplementedError

    def sql(self, text: str, database: str = "", one_transaction: bool = False) -> str:
        cmd, env = self.tool("psql", "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1", *(["-1"] if one_transaction else []), "-f", "-", database=database)
        return run(cmd, "asking the database", data=text.encode(), env=env).decode().strip()

    def dump(self, schema: str) -> Iterator[bytes]:
        """The dump, piece by piece as pg_dump makes it."""
        cmd, env = self.tool("pg_dump", "-Fc", "--no-owner", "--no-privileges", "--lock-wait-timeout=60s", "-n", quoted(schema))
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment(env), cwd=ROOT)
        assert proc.stdout and proc.stderr
        try:
            while piece := proc.stdout.read(PIECE):
                yield piece
            said = proc.stderr.read()
            if proc.wait():
                raise Stop(f"pg_dump failed: {last_words(said)}")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stdout.close()
            proc.stderr.close()
            proc.wait()

    def load(self, schema: str, database: str = "", user: str = "") -> contextlib.AbstractContextManager[Feed]:
        """pg_restore, waiting for a dump on its input. All or nothing."""
        cmd, env = self.tool("pg_restore", "--no-owner", "--no-privileges", "--exit-on-error", "--single-transaction", "-n", schema, "-d", database or self.name,
                             database=database, user=user)
        return feeding(cmd, "pg_restore", env)

    def named(self, database: str = "") -> dict[str, str]:
        """{whose: path} (one JSON a line: a path may hold a line break) of the files on local disk that the database names: recordings and original messages. An original is
        named a moment before it is written, so one of the last minute is not asked for. An older schema has none."""
        found = self.sql("SELECT json_build_array('c' || id, recording_path) FROM call_logs WHERE recording_path LIKE '/%';", database).splitlines()
        if self.sql("SELECT to_regclass('raw_payloads') IS NOT NULL;", database) == "t":
            found += self.sql("SELECT json_build_array('o' || id, uri) FROM raw_payloads WHERE uri LIKE '/%' AND status <> 'deleted' AND received_at < now() - interval '1 minute';", database).splitlines()
        return dict(json.loads(row) for row in found)

    def look(self, database: str = "") -> dict[str, Any]:
        """Where the schema is, and whose database it is; `revision` is "" when no Eval Factory has used it."""
        found = json.loads(self.sql(
            "SELECT json_build_object('oid', (SELECT oid::text FROM pg_database WHERE datname = current_database()), 'schema', current_schema(), 'server', current_setting('server_version_num')::int, "
            "'bytes', pg_database_size(current_database()), 'versioned', to_regclass('alembic_version') IS NOT NULL, 'masks', to_regclass('pii_policies') IS NOT NULL, "
            # tables, views and sequences, but for those of an extension, which a provider may have put there
            "'tables', (SELECT count(*) FROM pg_class c WHERE relkind IN ('r', 'p', 'v', 'm', 'S', 'f') AND relnamespace = current_schema()::regnamespace"
            " AND NOT EXISTS (SELECT FROM pg_depend d WHERE d.classid = 'pg_class'::regclass AND d.objid = c.oid AND d.deptype = 'e')));", database))
        found["revision"] = self.sql("SELECT string_agg(version_num, ',' ORDER BY version_num) FROM alembic_version;", database) if found["versioned"] else ""
        return found


class BundledDatabase(Database):
    def __init__(self, install: Install) -> None:
        env = install.config["services"]["postgres"]["environment"]
        self.install, self.user, self.name = install, env["POSTGRES_USER"], env["POSTGRES_DB"]

    def tool(self, tool: str, *args: str, database: str = "", user: str = "") -> tuple[list[str], dict[str, str]]:
        target = [] if tool == "pg_restore" else ["-d", database or self.name]
        return [*self.install.command, "exec", "-T", "postgres", tool, "-U", user or self.user, *target, *args], {}


# In the backend image: what the two settings mean is decided by the app's own code.
READ_URL = """
import json, os, sys
sys.path.insert(0, "/app/backend")
import certifi
from app.database_url import SettingProblem, read_database
from app.secret_files import from_file
url, problem = from_file("VOICE_BENCH_DATABASE_URL", os.environ["DATABASE_URL"], os.environ["DATABASE_URL_FILE"])
try:
    found = None if problem else read_database(url, os.environ["DATABASE_CA_FILE"], "VOICE_BENCH_DATABASE_URL").connect
except SettingProblem as exc:
    problem = str(exc)
if problem:
    sys.exit(problem)
if found.get("sslrootcert") == certifi.where():  # the public authorities, which the postgres image does not have
    found["authorities"] = open(certifi.where()).read()
print(json.dumps(found))
"""
LIBPQ = {"host": "PGHOST", "port": "PGPORT", "user": "PGUSER", "password": "PGPASSWORD", "dbname": "PGDATABASE", "sslmode": "PGSSLMODE", "sslrootcert": "PGSSLROOTCERT",
         "options": "PGOPTIONS", "channel_binding": "PGCHANNELBINDING", "connect_timeout": "PGCONNECT_TIMEOUT", "application_name": "PGAPPNAME"}


# pg_restore 18 sends a setting that a server before 17 does not know, and stops there. For those servers it writes SQL, psql runs
# it, and COMMIT comes only when pg_restore has ended well: without it nothing stays. In that SQL psql takes no commands of its
# own (\restrict, which pg_restore writes with a random word), so a dump cannot reach the shell.
FOR_OLDER = """
{ echo 'BEGIN;'; pg_restore "$@" -f - && echo 'COMMIT;'; } | sed '1,60{/^SET transaction_timeout = 0;$/d;}' | psql -X -q -v ON_ERROR_STOP=1 -f - >/dev/null
"""


class OwnDatabase(Database):
    """The client's own Postgres."""

    bundled = False

    def load(self, schema: str, database: str = "", user: str = "") -> contextlib.AbstractContextManager[Feed]:
        if self.look()["server"] >= 170000:
            return super().load(schema, database, user)
        cmd, env = self.tool("bash", "-o", "pipefail", "-c", FOR_OLDER, "restore", "--no-owner", "--no-privileges", "-n", schema)
        return feeding(cmd, "pg_restore", env)

    def __init__(self, install: Install) -> None:
        self.install = install
        names = ("DATABASE_URL", "DATABASE_URL_FILE", "DATABASE_CA_FILE")
        given = {n: install.settings.get(n, "") for n in names}
        folder = ["-v", f"{install.secrets}:{SECRETS}:ro"] if install.secrets and os.path.isdir(install.secrets) else []
        found = json.loads(run([*docker(), "run", "--rm", "--pull", "never", "--network", "none", "--log-driver", "none", *folder, *(x for n in names for x in ("-e", n)), "--entrypoint", "python",
                                install.backend["image"], "-c", READ_URL], "reading VOICE_BENCH_DATABASE_URL", env=given))
        self.env = {LIBPQ[k]: str(v) for k, v in {"connect_timeout": 10, **found}.items() if k in LIBPQ}
        self.name = self.env.get("PGDATABASE") or self.env.get("PGUSER", "")
        if "authorities" in found:
            handle, path = tempfile.mkstemp(prefix=".authorities-", suffix=".pem", dir=ROOT)  # a folder that Docker can mount from
            atexit.register(lambda: Path(path).unlink(missing_ok=True))
            with os.fdopen(handle, "w") as f:
                f.write(found["authorities"])
            os.chmod(path, 0o644)
            folder = [*folder, "-v", f"{path}:/tmp/authorities.pem:ro"]
            self.env["PGSSLROOTCERT"] = "/tmp/authorities.pem"
        self.folder = folder
        self.image = install.config["services"].get("postgres", {}).get("image", "postgres:18")

    def tool(self, tool: str, *args: str, database: str = "", user: str = "") -> tuple[list[str], dict[str, str]]:
        network = self.install.config["networks"]["default"]["name"]
        listed = run([*docker(), "network", "ls", "--format", "{{.Name}}", "--filter", f"name={network}"], "asking Docker for the networks").decode().split()
        return [*docker(), "run", "--rm", "-i", "--network", network if network in listed else "bridge", "--add-host", "host.docker.internal:host-gateway", "--log-driver", "none",
                "--user", "10001:10001", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", *self.folder, *(x for n in self.env for x in ("-e", n)), "--entrypoint", tool, self.image, *args], self.env


IN_KEPT = tuple(f"appdata/{folder}/" for folder in KEPT)
CONNECTORS = "connectors/"  # in the archive: the customer's connector files, which are on this machine and in no volume


def in_archive(path: str) -> str:
    """The name in an archive of a file that the database names."""
    return "appdata/" + path.removeprefix(DATA)


def kept(names: Iterable[str]) -> str:
    """How many of each kind, for a message."""
    names = list(names)
    return " and ".join(f"{sum(n.startswith(f'appdata/{folder}/') for n in names)} {what}" for folder, what in KEPT.items())


def allowed(name: str) -> bool:
    """The names an archive may hold, and so the only paths a restore can write."""
    if re.fullmatch(r"database/\d{6}", name, re.ASCII) or name == "settings/env" or name in [key.made for key in KEYS.values()]:
        return True
    if name.startswith(CONNECTORS):  # *.py directly in the folder
        part = name[len(CONNECTORS):]
        return part.endswith(".py") and "/" not in part and "\\" not in part and part.isprintable() and len(part.encode()) < 256
    for folder in (*IN_KEPT, "settings/secrets/"):
        if name.startswith(folder):
            parts = name[len(folder):].split("/")
            return len(name) < 1000 and all(p not in ("", ".", "..") and len(p.encode()) < 256 and "\\" not in p and p.isprintable() for p in parts)
    return False


class Hashing:
    """A file that is read once, and measured meanwhile."""

    def __init__(self, f: Any) -> None:
        self.f, self.sum, self.size = f, hashlib.sha256(), 0

    def read(self, n: int = -1) -> bytes:
        data = self.f.read(n)
        self.sum.update(data)
        self.size += len(data)
        return data


@contextlib.contextmanager
def openssl(way: list[str], passphrase: Path, **pipes: Any) -> Iterator[Any]:
    # -iter: OWASP's number for PBKDF2 with SHA-256. All of it is named here, because the defaults differ between versions.
    try:
        proc = subprocess.Popen(["openssl", "enc", *way, "-aes-256-cbc", "-md", "sha256", "-pbkdf2", "-iter", "600000", "-pass", f"file:{passphrase}"], stderr=subprocess.PIPE, env=environment(), **pipes)
    except FileNotFoundError:
        raise Stop("openssl is not installed, and an encrypted backup needs it") from None
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe:
                with contextlib.suppress(OSError):
                    pipe.close()
        proc.wait()


def usable_passphrase(path: Optional[str]) -> Optional[Path]:
    if not path:
        return None
    file = Path(path).expanduser().absolute()
    try:
        with open(file, "rb") as f:
            first, mode = f.readline().strip(), os.fstat(f.fileno()).st_mode
    except OSError as exc:
        raise Stop(f"cannot read the passphrase file {file} ({exc.strerror})") from None
    if mode & 0o077:
        raise Stop(f"others on this machine can read the passphrase file {file}: chmod 600 {file}")
    if len(first) < 12:
        raise Stop(f"the first line of {file} is the passphrase, and it needs 12 characters or more. To make one: openssl rand -base64 32")
    return file


# `openssl enc` hides the content but does not notice a change. So an encrypted backup ends with a seal: MARK, a salt, and an
# HMAC-SHA256 over all before it, whose key comes from the passphrase by a PBKDF2 of its own. It is checked before anything
# is decrypted. Without this script: head -c -56 BACKUP | openssl enc -d (as in openssl() below) | tar t
MARK = b"VBSEAL1\n"
SEAL = len(MARK) + 16 + 32


def sealed_with(file: IO[bytes], length: int, salt: bytes, passphrase: Path) -> bytes:
    with open(passphrase, "rb") as f:
        phrase = f.readline().rstrip(b"\r\n")
    mac = hmac.new(hashlib.pbkdf2_hmac("sha256", b"voice-bench seal\0" + phrase, salt, 600_000), digestmod="sha256")
    file.seek(0)
    while length and (data := file.read(min(CHUNK, length))):
        mac.update(data)
        length -= len(data)
    mac.update(MARK + salt)
    return mac.digest()


class Archive:
    """A backup file, kept open: what was checked is what is restored."""

    def __init__(self, path: Path, passphrase: Optional[Path]) -> None:
        try:
            self.file = open(path, "rb", buffering=0)
            self.length = os.fstat(self.file.fileno()).st_size
            start = self.file.read(8)
        except OSError as exc:
            raise Stop(f"cannot read {path} ({exc.strerror})") from None
        self.path, self.passphrase, self.encrypted = path, passphrase, start == b"Salted__"
        if self.encrypted and not passphrase:
            raise Stop(f"{path} is encrypted: give its passphrase with --passphrase-file")
        if not self.encrypted and passphrase:
            raise Stop(f"{path} is not encrypted, but you gave a passphrase. If somebody put this file in the place of yours, do not use it. If it is yours, leave --passphrase-file out")
        self.broken = f"{path} is damaged, changed or not complete" + (", or the passphrase is wrong" if self.encrypted else ", or is no Eval Factory backup")
        if passphrase:
            self.length = max(0, self.length - SEAL)
            self.file.seek(self.length)
            seal = self.file.read(SEAL)
            if seal[:8] != MARK or not hmac.compare_digest(sealed_with(self.file, self.length, seal[8:24], passphrase), seal[24:]):
                raise Stop(self.broken)

    @contextlib.contextmanager
    def _tar(self) -> Iterator[tarfile.TarFile]:
        self.file.seek(0)
        if not self.passphrase:
            with tarfile.open(fileobj=self.file, mode="r|") as tar:
                yield tar
            return
        with openssl(["-d"], self.passphrase, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            def give() -> None:
                left = self.length
                with contextlib.suppress(OSError, ValueError):  # it ended early: the reader sees that
                    while left and (data := self.file.read(min(CHUNK, left))):
                        proc.stdin.write(data)
                        left -= len(data)
                    proc.stdin.close()

            giving = threading.Thread(target=give, daemon=True)
            giving.start()
            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                    yield tar
            finally:
                proc.kill()
                giving.join()

    def walk(self, take: Callable[[tarfile.TarInfo, Any], None] = lambda member, f: None) -> dict[str, Any]:
        """Hands every file to `take` and answers the manifest. Stop when anything is not as the manifest says, so an effect
        that `take` had must not count before this returns."""
        broken = self.broken
        pieces = 0
        seen: dict[str, tuple[int, str]] = {}
        try:
            with self._tar() as tar:
                while member := tar.next():
                    tar.members = []  # type: ignore[assignment]  # it would remember every one
                    f = tar.extractfile(member) if member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not member.issparse() else None
                    if f is None or member.name in seen or not (member.name == MANIFEST or allowed(member.name)):
                        raise Stop(f"{self.path} holds something that is not part of a backup ({ascii(member.name)[:120]}). It was not made by backup.py, or was changed")
                    if member.name == MANIFEST:
                        manifest = json.loads(f.read())
                        if tar.next() is not None:
                            raise Stop(f"{self.path} goes on after its end. It was not made by backup.py, or was changed")
                        return self._agrees(manifest, seen, broken)
                    if not member.name.startswith(("database/", *IN_KEPT)) and member.size > SMALL:
                        raise Stop(f"{member.name} in {self.path} is too large to be what its name says")
                    if member.name.startswith("database/"):
                        if member.name != f"database/{pieces:06d}":
                            raise Stop(broken)
                        pieces += 1
                    content = Hashing(f)
                    take(member, content)
                    while content.read(CHUNK):
                        pass
                    if content.size != member.size:
                        raise Stop(broken)
                    seen[member.name] = content.size, content.sum.hexdigest()
        except (tarfile.TarError, EOFError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise Stop(broken) from exc
        raise Stop(broken)  # no manifest

    def _agrees(self, manifest: dict[str, Any], seen: dict[str, tuple[int, str]], broken: str) -> dict[str, Any]:
        if manifest["kind"] != KIND or not isinstance(manifest["format"], int):
            raise Stop(broken)
        if manifest["format"] > FORMAT:
            raise Stop(f"{self.path} was made by a newer Eval Factory ({str(manifest['version'])[:30]}): upgrade this one first")
        version_key(manifest["version"])
        if {n: (f["size"], f["sha256"]) for n, f in manifest["files"].items()} != seen or "database/000000" not in seen:
            raise Stop(broken)
        for key in ("schema", "revision"):
            if not isinstance(manifest["database"][key], str) or not manifest["database"][key].isprintable():
                raise Stop(broken)
        if not isinstance(manifest["database"]["bytes"], int) or manifest["database"]["bytes"] < 0 or not isinstance(manifest["bucket"], bool) or not isinstance(manifest.get("masking", True), bool):
            raise Stop(broken)
        for text in (manifest["project"], manifest["created"], *(manifest[key.field] for name, key in KEYS.items() if name != "PIIMASK_TAG_KEY" or key.field in manifest), *manifest["missing"]):
            if not isinstance(text, str) or not text.isprintable():
                raise Stop(broken)
        return manifest


def version_key(version: str) -> tuple[Any, ...]:
    """1.2.3-rc.1 comes before 1.2.3."""
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?", version)
    if not m:
        raise ValueError(version)
    before = tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in (m[4] or "").split("."))
    return int(m[1]), int(m[2]), int(m[3]), m[4] is None, before


def installed_version() -> str:
    version = (ROOT / "selfhost" / "VERSION").read_text().strip()
    version_key(version)
    return version


class UntilClosed:
    """tarfile writes its end once more when it is thrown away, also after an error closed the file."""

    def __init__(self, f: IO[bytes]) -> None:
        self.f = f

    def write(self, data: bytes) -> int:
        return len(data) if self.f.closed else self.f.write(data)


class Writer:
    def __init__(self, out: IO[bytes]) -> None:
        self.tar = tarfile.open(fileobj=UntilClosed(out), mode="w|", format=tarfile.GNU_FORMAT)  # type: ignore[call-overload]
        self.files: dict[str, dict[str, Any]] = {}

    def add(self, name: str, size: int, f: Any, mtime: float = 0) -> None:
        if not allowed(name):
            raise Stop(f"{ascii(name)} cannot be backed up under this name: rename or remove it")
        member = tarfile.TarInfo(name)
        member.size, member.mtime, member.mode = size, int(mtime or time.time()), 0o600
        content = Hashing(f)
        self.tar.addfile(member, content)  # type: ignore[arg-type]
        self.files[name] = {"size": size, "sha256": content.sum.hexdigest()}

    def close(self, manifest: dict[str, Any]) -> None:
        text = json.dumps({**manifest, "files": self.files}, indent=1).encode()
        member = tarfile.TarInfo(MANIFEST)
        member.size, member.mtime, member.mode = len(text), int(time.time()), 0o600
        self.tar.addfile(member, io.BytesIO(text))
        self.tar.close()


def copy_files(install: Install, archive: Writer) -> list[str]:
    """The files of the volumes and the secrets folder. Answers the names of what could not be read, links included."""
    proc = subprocess.Popen(install.files("read", *(key.made for key in KEYS.values())), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment(), cwd=ROOT)
    assert proc.stdout and proc.stderr
    left_out: Optional[list[str]] = None
    problem = "it ended early"
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as files:
            while member := files.next():
                files.members = []  # type: ignore[assignment]
                f = files.extractfile(member)
                assert f
                if member.name == "report.json":
                    left_out = json.loads(f.read())["left_out"]
                    break
                if member.size > SMALL and not member.name.startswith(IN_KEPT):
                    raise Stop(f"{member.name} is larger than 1 MB, so it is no key, certificate or setting: move it out of the folder")
                archive.add(member.name, member.size, f, member.mtime)
        proc.stdout.read()
    except tarfile.TarError as exc:
        problem = str(exc)
    finally:
        if sys.exc_info()[0]:
            proc.kill()
        said = proc.stderr.read()
        proc.stdout.close()
        proc.stderr.close()
        code = proc.wait()
    if code or left_out is None:
        raise Stop(f"copying the files failed: {last_words(said) if said.strip() else problem}")
    return left_out


def copy_connectors(install: Install, archive: Writer) -> list[str]:
    """The *.py files directly in the connectors folder, without following a link. Answers what is missing."""
    folder = install.connectors
    if folder is None:
        return [f"the connector files: {MOUNTED} is not a folder of this machine, so copy them by other means"] if install.connectors_in_volume else []
    try:
        names = sorted(n for n in os.listdir(folder) if n.endswith(".py"))
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) and install.default_connectors and not os.path.lexists(folder):
            return []
        return [f"the connector files in {ascii(str(folder))}: {exc.strerror}"]
    missing = []
    for name in names:
        file, shown = folder / name, f"connector file {ascii(name)}"
        try:
            found = os.lstat(file)
            if stat.S_ISDIR(found.st_mode):
                continue
            if stat.S_ISLNK(found.st_mode):
                missing.append(f"{shown}: it is a link, which is not followed")
                continue
            if not stat.S_ISREG(found.st_mode):
                missing.append(f"{shown}: it is no regular file")
                continue
            with os.fdopen(os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
                content = f.read(SMALL + 1)
        except OSError:
            missing.append(f"{shown}: it cannot be read")
            continue
        if len(content) > SMALL:
            missing.append(f"{shown}: it is larger than 1 MB")
        elif not allowed(CONNECTORS + name):
            missing.append(f"{shown}: it cannot be backed up under this name")
        else:
            archive.add(CONNECTORS + name, len(content), io.BytesIO(content), found.st_mtime)
    return missing


def write(install: Install, out: IO[bytes]) -> tuple[dict[str, Any], list[str]]:
    """Answers the manifest, and what is missing in the backup."""
    database = install.database()
    before = database.look()
    if not before["revision"]:
        raise Stop(f"the database of {install.project} holds no Eval Factory yet: there is nothing to back up")
    print(f"copying the database of {install.project} ({size(before['bytes'])})", flush=True)
    named = database.named()
    archive = Writer(out)
    for n, piece in enumerate(database.dump(before["schema"])):
        archive.add(f"database/{n:06d}", len(piece), io.BytesIO(piece))
    if install.env_file.is_file():
        text = install.env_file.read_bytes()
        archive.add("settings/env", len(text), io.BytesIO(text))
    else:
        print(f"NOTE: there is no {install.env_file}, so the backup has no settings. Write down what you set elsewhere")
    print("copying the keys, settings, recordings and original messages", flush=True)
    missing = [f"{ascii(name)}: it cannot be read, or is a link" for name in copy_files(install, archive)]
    missing += copy_connectors(install, archive)
    prints = install.info()["fingerprints"]
    after, still = database.look(), database.named()
    if (after["oid"], after["revision"]) != (before["oid"], before["revision"]):
        raise Stop("the database was upgraded or replaced meanwhile, so the parts may not fit together. Run the backup again")
    # Nobody misses a file whose row was deleted meanwhile. A conversation that got another recording is counted: the dump may name the old one.
    gone = [path for whose, path in named.items() if whose in still and in_archive(path) not in archive.files]
    if gone:
        missing.append(f"{kept(map(in_archive, gone))} that the database names, of {len(named)} files, for example {ascii(gone[0])}. They are not on the disk, or were replaced during the backup")
    keys = keys_in_use(install, prints)
    # The app makes all three at its start. But one from before masking has made no key for tags, nor has one with masking off.
    without = [k for name, k in KEYS.items() if not keys[k.field] and (name != "PIIMASK_TAG_KEY" or (before["masks"] and masks(install)))]
    missing += [f"{k.field}: there is none, so {k.lost} after a restore" for k in without]
    manifest = {
        "kind": KIND, "format": FORMAT, "version": installed_version(), "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "project": install.project,
        "database": {k: before[k] for k in ("schema", "revision", "server", "bytes")},
        "bucket": bool(install.settings.get("RECORDINGS_BUCKET", "").strip()), "masking": masks(install), **keys, "missing": missing,
        "connectors": True}  # this backup has them: an older one has no such line
    archive.close(manifest)
    manifest["files"] = archive.files
    return manifest, missing


def size(n: float) -> str:
    for unit in ("bytes", "KB", "MB"):
        if n < 1000:
            return f"{n:.0f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def private(path: Path) -> IO[bytes]:
    return os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600), "w+b")


def remove_stale(folder: Path) -> None:
    """What a backup left that was killed. One that still runs holds a lock on its file."""
    for path in folder.glob(".*.voice-bench-partial"):
        with contextlib.suppress(OSError), open(path, "rb") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path.unlink()
            print(f"removed {path}, which a backup that was killed had left")


def backup(target: Path, passphrase: Optional[Path]) -> None:
    install = Install()
    install.shell_agrees()
    install.must_use_volumes("appdata", "authdata")
    suffix = ".tar.enc" if passphrase else ".tar"
    if target.is_dir():
        target = target / f"{install.project}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}{suffix}"
    if os.path.lexists(target):
        raise Stop(f"{target} is there already, and a backup never replaces a file")
    if not target.parent.is_dir():
        raise Stop(f"there is no folder {target.parent}")
    remove_stale(target.parent)
    partial = target.parent / f".{target.name}.{os.getpid()}.voice-bench-partial"
    try:
        with private(partial) as out:
            with contextlib.suppress(OSError):  # some network shares have no locks
                fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if passphrase:
                with openssl(["-e", "-salt"], passphrase, stdin=subprocess.PIPE, stdout=out) as proc:
                    try:
                        manifest, missing = write(install, proc.stdin)
                        proc.stdin.close()
                    except BrokenPipeError:
                        raise Stop(f"openssl failed: {last_words(proc.stderr.read())}") from None
                    said = proc.stderr.read()
                    if proc.wait():
                        raise Stop(f"openssl failed: {last_words(said)}")
                salt = os.urandom(16)
                seal = MARK + salt + sealed_with(out, out.seek(0, os.SEEK_END), salt, passphrase)
                out.seek(0, os.SEEK_END)
                out.write(seal)
            else:
                manifest, missing = write(install, out)
            out.flush()
            os.fsync(out.fileno())
            print("reading the backup again to check it", flush=True)
            Archive(partial, passphrase).walk()
            os.close(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))  # takes the name, or fails when somebody else did
            os.replace(partial, target)
    except FileExistsError as exc:
        raise Stop(f"{exc.filename} is there already, and a backup never replaces a file") from None
    except OSError as exc:
        raise Stop(f"cannot write the backup: {exc.strerror} ({exc.filename or target.parent})") from None
    finally:
        partial.unlink(missing_ok=True)
    connectors = sum(n.startswith(CONNECTORS) for n in manifest["files"])
    print(f"wrote {target} ({size(target.stat().st_size)}): Eval Factory {manifest['version']}, the database, {kept(manifest['files'])}, {connectors} connector files, keys and settings")
    print(NOT_COPIED)
    if manifest["bucket"]:
        print("NOTE: new recordings and original messages are kept in your bucket, which is not in this file. Back it up with your storage provider's own tools")
    print("This file opens every stored AI key and every conversation" + (". Keep the passphrase in another place: nobody can open the file without it" if passphrase
                                                                       else ", and it is NOT encrypted. Keep it where only you can read it, on another machine (--passphrase-file encrypts it)"), flush=True)
    if missing:
        raise Stop("the file was written, but THE BACKUP IS NOT COMPLETE. Missing:\n  " + "\n  ".join(missing), code=3)


def main(work: Callable[[], None], name: str) -> int:
    def ended(*_: Any) -> None:
        raise KeyboardInterrupt

    for one in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(one) is not signal.SIG_IGN:  # as nohup starts it
            signal.signal(one, ended)
    try:
        work()
    except Stop as exc:
        print(f"{name}: {exc}", file=sys.stderr)
        return exc.code
    except KeyboardInterrupt:
        print(f"{name}: stopped", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", metavar="DIR_OR_NEW_FILE", type=Path, help="a folder (the file gets a name with project and time), or the name of a new file")
    ap.add_argument("--passphrase-file", help="encrypt with the passphrase in the first line of this file")
    given = ap.parse_args()
    sys.exit(main(lambda: backup(given.target.expanduser().absolute(), usable_passphrase(given.passphrase_file)), "backup"))
