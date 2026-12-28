#!/usr/bin/env python3
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Make a new Eval Factory from a backup of backup.py. It only ever fills a new, empty install, and never changes one that is there.

    python3 selfhost/scripts/restore.py [--passphrase-file FILE] BACKUP              # on a new machine, or after the install was lost
    python3 selfhost/scripts/restore.py --as voice-bench-2 --port 8081 BACKUP        # beside an install on this machine, in a new folder
    python3 selfhost/scripts/restore.py --check BACKUP                               # only: is the file complete and undamaged?
    python3 selfhost/scripts/restore.py --settings NEW_FOLDER BACKUP                 # only: write the .env and secrets in it there

What happens, in this order:
  1. The whole file is checked. A damaged, incomplete or changed one, or one from a newer version, is refused.
  2. It stops when the project has a volume or a container already, or when your own Postgres is not empty. There is no way around this.
  3. .env gets the keys the data needs, and a line with which the app does not start. Then the files and the database are filled.
     Connector files go to the folder .env names; a different file that is there already is kept.
     Jobs that waited or ran in the backup are taken out of the queue: alerts, releases and calls must not go out from a copy.
     Data sources and alerts are switched off: a copy reads and sends nothing until somebody switches one on.
  4. The line is taken out, the app starts (and upgrades an older database), and `doctor` and a count of the data must agree.
When it fails or is cut off, the app does not start. Remove what it made with the command it prints, and run it again.

Of the backup's .env only the keys that its data needs are used. What decides about images, folders, ports, addresses and the
database is never taken from a backup: `--settings` shows it to you, and you copy what you want.

Python 3.9+, standard library only; needs Docker with Compose.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import secrets
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import IO, Any, Iterator

sys.dont_write_bytecode = True
from backup import (  # noqa: E402  the file beside this one
    CONNECTORS, IN_KEPT, KEYS, MOUNTED, NOT_COPIED, ROOT, SMALL, Archive, BundledDatabase, Database, Install, Stop, docker, environment, feeding, fingerprint, in_archive, installed_version, kept, keys_in_use, main, masks, private, quoted, run,
    size, usable_passphrase, values, version_key)

IN_SECRETS = "settings/secrets/"
VITAL = ("settings", "database", "migrations", "vault key", "pii masking", "sign-in", "storage")  # doctor's checks that a restore can break
MODEL_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "VERTEX_AI_SERVICE_ACCOUNT_JSON")
FROM_SHELL = ("VOICE_BENCH_IMAGE_REPO", "VOICE_BENCH_VERSION", "VOICE_BENCH_POSTGRES_IMAGE", "VOICE_BENCH_CLICKHOUSE_IMAGE")
UNCHANGED = "Nothing was changed"
RESERVE = 10**9  # stays free on Docker's disk
KEYS_ADDED = "# From the backup (restore.py): the keys its data was saved with\n"
UNFINISHED = "VOICE_BENCH_RESTORE_UNFINISHED"  # PROJECT/RUN: while .env has it, the backend and the sign-in service refuse to start
RUN = "com.hyprel.voice-bench.restore"  # the label of the volumes that a restore made, with the number of its run
PROJECT = "com.docker.compose.project"


def line(name: str, value: str) -> str:
    """For .env. In single quotes Compose takes everything as it is, but for a quote."""
    if "'" in value or not value.isprintable():
        raise Stop(f"{name} in the backup has characters that cannot be written to .env by this script. Set it by hand (--settings shows it) and run this again. {UNCHANGED}")
    return f"{name}='{value}'\n"


def names_in(env: bytes) -> list[str]:
    """The settings a .env gives a value to, for a message."""
    return sorted(set(re.findall(r"(?m)^\s*(?:export\s+)?([A-Za-z_]\w*)[ \t]*[=:][ \t]*[^\s#]", env.decode("utf-8", "replace"), re.ASCII)))


@contextlib.contextmanager
def trial(env: Path, text: str) -> Iterator[Install]:
    """The install as it would be with this .env."""
    waiting = env.with_name(env.name + ".restoring")
    try:
        write(waiting, text)
        yield Install(waiting)
    finally:
        waiting.unlink(missing_ok=True)


def write(file: Path, text: str) -> None:
    file.unlink(missing_ok=True)
    with private(file) as f:
        f.write(text.encode(errors="surrogateescape"))
        f.flush()
        os.fsync(f.fileno())


def put(env: Path, text: str) -> None:
    """Write .env in one step, with the owner's mode when there was one."""
    waiting = env.with_name(env.name + ".restoring")
    write(waiting, text)
    if env.exists():
        shutil.copymode(env, waiting)
    os.replace(waiting, env)


def holds(file: Path, content: bytes) -> bool:
    """A regular file, not a link, with exactly this in it."""
    try:
        return stat.S_ISREG(os.lstat(file).st_mode) and file.read_bytes() == content
    except OSError:
        return False


def add_file(file: Path, content: bytes) -> None:
    """A new file that the containers can read, whole or not at all. FileExistsError when there is one: none is replaced."""
    handle, waiting = tempfile.mkstemp(prefix=".restoring-", dir=file.parent)  # no *.py: a connector folder ignores it
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(content)
            f.flush()
            os.fchmod(f.fileno(), 0o644)
            os.fsync(f.fileno())
        try:
            os.link(waiting, file)
        except FileExistsError:
            raise
        except OSError:  # a file system without hard links: still whole or not at all
            if os.path.lexists(file):
                raise FileExistsError(f"{file} is there already") from None
            os.rename(waiting, file)
    finally:
        Path(waiting).unlink(missing_ok=True)


def read(env: Path) -> str:
    return env.read_text(errors="surrogateescape")


def finished(text: str) -> str:
    """.env without the line that keeps the app from starting."""
    return re.sub(rf"(?m)^{UNFINISHED}=.*\n?", "", text)


def ended(text: str) -> str:
    return text + ("" if not text or text.endswith("\n") else "\n")


def unfinished(text: str, project: str, number: str) -> str:
    return ended(finished(text)) + f"{UNFINISHED}={project}/{number}\n"


# The job queue of Procrastinate brings types, functions and triggers. A function is code that would run as the app's user, so
# each one is accepted only when all that decides what it does is exactly as the migration makes it: these are the md5 of
# QUEUE_FUNCTION and QUEUE_TRIGGER over its schema. tests/test_backup.py fails when a new migration changes one.
QUEUE_FUNCTION = """md5(concat_ws(chr(10), proname,
    replace(pg_get_function_arguments(oid), (SELECT quote_ident(nspname) FROM pg_namespace n WHERE n.oid = pronamespace) || '.', ''),
    replace(pg_get_function_result(oid), (SELECT quote_ident(nspname) FROM pg_namespace n WHERE n.oid = pronamespace) || '.', ''),
    prosrc, (SELECT lanname FROM pg_language l WHERE l.oid = prolang), prosecdef::text, coalesce(proconfig::text, ''), prokind::text, (prosupport = 0)::text))"""
QUEUE_TRIGGER = """md5(tgenabled::text || replace(pg_get_triggerdef(oid),
    (SELECT quote_ident(nspname) FROM pg_namespace n JOIN pg_proc p ON p.pronamespace = n.oid WHERE p.oid = tgfoid) || '.', ''))"""
# sor_audit_events_immutable, the function and the trigger that keep the audit ledger append-only (migration c3f1a0b2d411),
# pinned by the same two hashes as the queue's.
AUDIT_FUNCTION = "457ef656b90445cd13964fae29ab5909"
AUDIT_TRIGGER = "b8b1a214cd82312819fac14df0d4021f"
QUEUE_ENUMS = "('procrastinate_job_status', 'procrastinate_job_event_type', 'procrastinate_lock_mode')"
QUEUE_FUNCTIONS = """(
    '129e3dd7442c801d0bc65fff0f928c59', '162b77cfa442e8a00ef09d960edeb89e', '2230866e9efd19ec2c64ab1a3e5fd7f1', '37e1a13b2aab2de8db69868a3c88a9fd', '3b69bbcb84907d5d544f4d11696dca46',
    '3c4e2894ee589e467fada2ea42b7ad0f', '5b6a26d563d20383231064411e080c3a', '7b3a03504fcbdb2f900cef53b295b29f', '979aa3b08ec694f6bcf6791c410a2599', '97f4ec7771c104c44c87f8bce0ac540a',
    'a3e84db97eaba1305d1a2adf661f4c18', 'a703ed8848d33ea2b797d3959ae7ac0b', 'b82a8ab0cc13cd057fbb2494b007997b', 'ceee8dea5a9e40d396aa63a83375de73', 'dfbd17853c36ab2d745fefa6e50fe1b1',
    'ebea01226a78dc64f482ee4a50d21cb3', 'f18269a9c2c769bf7dec77c959e98cd9', 'fc84d1e52fb767820f4e922f5140cca5')"""
QUEUE_TRIGGERS = """(
    '56649660c75bbb9fcac5b1f78722aba8', '6dc9d206f944fbfe044974583279efec', '7770a5857ea84d18c884a839b6592847', '78af142ad718db6eccb2c7b5431a8aa7', '882c6f1ec406dd9391ad3313ba81e9fe',
    'bbdc98037a5b3878e25a755f7049c845', 'e9c128a4baf77e00834879302ca71119')"""

# The app connects to the bundled Postgres as a superuser, so whatever the dump left in the database could later run as one: a
# trigger, a default, the statistics that autovacuum computes. So this is a list of what a dump may leave, and not of what it
# may not: Postgres is asked for all its catalogs, and an object in any other one is refused, also of a kind that does not exist yet.
KNOWN = {
    "pg_class": "(relkind IN ('r', 'i', 'S', 't') OR (relkind = 'c' AND relname = 'procrastinate_job_to_defer_v2')) AND relpersistence = 'p' AND relowner = ROLE AND relacl IS NULL AND NOT relrowsecurity AND NOT relispartition AND NOT relhassubclass",
    "pg_type": "(typtype = 'c' AND typrelid <> 0) OR (typtype = 'b' AND typelem <> 0 AND typinput = 'array_in'::regproc) OR (typtype = 'e' AND typname IN " + QUEUE_ENUMS + ")",  # each table has the first two
    "pg_attrdef": "true",  # the expressions of these two are looked at below
    "pg_constraint": "contype IN ('p', 'u', 'f', 'c', 'n')",
    "pg_trigger": f"(tgisinternal AND tgfoid < 16384) OR {QUEUE_TRIGGER} IN {QUEUE_TRIGGERS} OR {QUEUE_TRIGGER} = '{AUDIT_TRIGGER}'",  # a foreign key's, the queue's, the audit ledger's
    "pg_proc": f"{QUEUE_FUNCTION} IN {QUEUE_FUNCTIONS} OR {QUEUE_FUNCTION} = '{AUDIT_FUNCTION}'",
    "pg_enum": f"enumtypid IN (SELECT t.oid FROM pg_type t WHERE typname IN {QUEUE_ENUMS})",
    "pg_namespace": "nspname = SCHEMA AND nspacl IS NULL",
}
# One statement for each catalog that gives its objects a number. The numbers below 16384 are Postgres' own. Each answer is a line:
# what it is, a tab, and which one it is. A client's user may not read pg_user_mapping, which holds only names and passwords.
CATALOGS = r"""
SET search_path = pg_catalog;
SELECT format('SELECT %L || oid FROM pg_catalog.%I WHERE oid >= 16384 AND NOT (%s);', c.relname || chr(9), c.relname, coalesce(k.condition, 'false'))
FROM pg_class c JOIN pg_attribute a ON a.attrelid = c.oid AND a.attname = 'oid' LEFT JOIN (VALUES KNOWN) k(name, condition) ON k.name = c.relname
WHERE c.relnamespace = 'pg_catalog'::regnamespace AND c.relkind = 'r' AND NOT c.relisshared AND has_table_privilege(c.oid, 'SELECT') \gexec
"""
# What has no number, or can be given a low one; and in the expressions no function but the one that counts rows, since many read
# files or run statements.
REST = r"""
SELECT 'a large object' || chr(9) || oid FROM pg_largeobject_metadata;
SELECT 'an inherited table' || chr(9) || inhrelid FROM pg_inherits;
SELECT 'a right to a column' || chr(9) || attrelid || ' ' || attnum || ' ' || attacl::text FROM pg_attribute WHERE attrelid >= 16384 AND attacl IS NOT NULL;
SELECT 'a label' || chr(9) || objoid || ' ' || label FROM pg_seclabel;
SELECT 'a changed schema' || chr(9) || nspname || ' ' || nspowner || ' ' || coalesce(nspacl::text, '') FROM pg_namespace WHERE oid < 16384;
SELECT DISTINCT 'the function ' || called || chr(9) || o FROM (
    SELECT o, (regexp_matches(e, '(\w+)"?\s*\(', 'g'))[1] AS called FROM (
        SELECT oid, pg_get_expr(adbin, adrelid) FROM pg_attrdef
        UNION ALL SELECT oid, pg_get_constraintdef(oid) FROM pg_constraint WHERE contype NOT IN ('p', 'u', 'f', 'n') AND oid >= 16384
        UNION ALL SELECT indexrelid, pg_get_indexdef(indexrelid) FROM pg_index WHERE indexrelid >= 16384 AND (indexprs IS NOT NULL OR indpred IS NOT NULL)) x(o, e)) y
WHERE called NOT IN ('nextval', 'now') AND EXISTS (SELECT FROM pg_proc WHERE proname = called);
"""
# Of what all databases of a server share, what the one who loads a dump could change.
SHARED = r"""
SET search_path = pg_catalog;
SELECT 'a setting' || chr(9) || setdatabase || ' ' || setrole || ' ' || setconfig::text FROM pg_db_role_setting WHERE setrole = ROLE OR setdatabase = (SELECT oid FROM pg_database WHERE datname = NAME);
SELECT 'a changed database' || chr(9) || concat_ws(' ', datdba, datistemplate, datconnlimit, datacl::text) FROM pg_database WHERE datname = NAME;
SELECT 'another database' || chr(9) || datname FROM pg_database WHERE datdba = ROLE AND datname <> NAME;
"""


def literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


# The question whether this user, or a role it can become, may do what must not be done with SQL from a file. Who may make roles can
# leave one behind, and before Postgres 16 give itself the right to run programs.
TOO_STRONG = """SELECT EXISTS (SELECT FROM pg_roles WHERE pg_has_role(current_user, oid, 'MEMBER') AND (rolsuper OR rolcreaterole
    OR rolname IN ('pg_execute_server_program', 'pg_write_server_files', 'pg_read_server_files')));"""


def regrole(role: str) -> str:
    return literal(quoted(role)) + "::regrole"


def shared(role: str, name: str) -> str:
    return SHARED.replace("ROLE", regrole(role)).replace("NAME", literal(name))


def strange(role: str, schema: str) -> str:
    """The question for the database into which this role loads a dump."""
    known = ", ".join(f"({literal(name)}, {literal(condition.replace('ROLE', regrole(role)).replace('SCHEMA', literal(schema)))})" for name, condition in KNOWN.items())
    return CATALOGS.replace("KNOWN", known) + REST


# As if a person had cancelled what waited, and the worker of what ran had died: then the app itself says on the record of a release or
# a test call that it was interrupted, and queues the conversations that still have to be scored.
EMPTY_QUEUE = """WITH ended AS (UPDATE procrastinate_jobs SET status = (CASE status WHEN 'todo' THEN 'cancelled' ELSE 'failed' END)::procrastinate_job_status
    WHERE status NOT IN ('succeeded', 'failed', 'cancelled', 'aborted') RETURNING 1) SELECT count(*) FROM ended;"""


def empty_queue(database: Database, name: str) -> int:
    """After Watch found the queue's functions and triggers to be ours, and before the app can find the database. Answers how many jobs there were."""
    if database.sql("SELECT to_regclass('procrastinate_jobs') IS NOT NULL;", name) != "t":
        return 0  # from before there was a queue
    return int(database.sql(EMPTY_QUEUE, name))


def switch_off(database: Database, name: str, table: str) -> int:
    """Before the app can find the database: within minutes its workers would read the customer's systems (`sources`) and post
    to their webhooks (`alert_rules`). Answers how many were on."""
    if database.sql(f"SELECT to_regclass('{table}') IS NOT NULL;", name) != "t":
        return 0  # from before there were any
    return int(database.sql(f"WITH off AS (UPDATE {table} SET enabled = false WHERE enabled RETURNING 1) SELECT count(*) FROM off;", name))


class Watch:
    """A database before and after a dump is loaded into it. What is in it afterwards, and was not before, may only be tables with what
    belongs to them. A client's own database may hold extensions before, for example."""

    def __init__(self, database: Database, name: str, role: str, schema: str) -> None:
        # The bundled one is first asked from another database: a setting left for this one would apply to whoever connects to it.
        self.questions = [(shared(role, name), "postgres" if database.bundled else ""), (strange(role, schema), name if database.bundled else "")]
        self.database = database
        self.before = [self.lines(*question) for question in self.questions]

    def lines(self, question: str, name: str) -> set[str]:
        return set(self.database.sql(question, name).splitlines())

    def refuse(self) -> None:
        for question, before in zip(self.questions, self.before):
            if found := sorted({ascii(line.split("\t")[0])[1:-1] for line in self.lines(*question) - before}):
                raise Stop(f"the database in the backup holds {', '.join(found)}, which Eval Factory never makes. It was not made by backup.py, or was changed")


class NewDatabase:
    """The bundled Postgres of the new install. The dump goes into a database of its own, and only when all is in order does
    that take the name the app looks for: until then the app finds no database, also when somebody replaced .env."""

    def __init__(self, database: BundledDatabase) -> None:
        self.database, self.name, self.role = database, f"{database.name}_restore", f"{database.name}_restore"

    def make(self, schema: str) -> None:
        """Owned by a role that can do nothing outside it: whoever made the dump chose its SQL."""
        self.database.sql(f"DROP DATABASE {quoted(self.database.name)};\n"  # the empty one that Postgres made at its first start
                          f"CREATE ROLE {quoted(self.role)} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;\n"
                          f"CREATE DATABASE {quoted(self.name)} OWNER {quoted(self.role)} TEMPLATE template0 ENCODING 'UTF8';", "postgres")
        if schema != "public":
            self.database.sql(f"CREATE SCHEMA {quoted(schema)} AUTHORIZATION {quoted(self.role)};", self.name)

    @contextlib.contextmanager
    def bounded(self, limit: int) -> Iterator[None]:
        """Stops Postgres when it takes more of the disk than this, or leaves too little: the SQL in a crafted dump can write without end."""
        done, tripped = threading.Event(), threading.Event()
        ask = [*self.database.install.command, "exec", "-T", "postgres", "sh", "-c", "du -sk /var/lib/postgresql | cut -f1; df -Pk /var/lib/postgresql | awk 'NR == 2 {print $4}'"]

        def watch() -> None:
            while not done.wait(1):
                said = subprocess.run(ask, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL, capture_output=True).stdout.split()
                if len(said) == 2 and (int(said[0]) * 1024 > limit or int(said[1]) * 1024 < RESERVE // 2):
                    tripped.set()
                    with contextlib.suppress(Stop):
                        self.database.install.compose("kill", "postgres")
                    return

        watching = threading.Thread(target=watch, daemon=True)
        watching.start()
        try:
            yield
        except Stop:
            if tripped.is_set():
                raise Stop("loading the database took far more of the disk than its size in the backup, or the disk is nearly full. Postgres was stopped") from None
            raise
        finally:
            done.set()
            watching.join()

    def close(self) -> None:
        """Until now all belongs to a role without rights, as which autovacuum too works on it. From here that role can do nothing any more."""
        # MATERIALIZED: first the list, then the ending. In one condition Postgres may end every session before it looks whose it is.
        if self.database.sql(f"ALTER ROLE {quoted(self.role)} NOLOGIN;\nWITH its AS MATERIALIZED (SELECT pid FROM pg_stat_activity WHERE usename = {literal(self.role)})\n"
                             "SELECT 'one' FROM its WHERE NOT pg_terminate_backend(pid, 5000);", "postgres"):
            raise Stop("a session that loads the backup does not end")

    def adopt(self, schema: str) -> None:
        """The app's user takes the loaded tables over, after Watch found only tables."""
        self.database.sql((f"DROP SCHEMA public;\nALTER SCHEMA {quoted(schema)} RENAME TO public;\n" if schema != "public" else "")  # from a client's own Postgres
                          + f"REASSIGN OWNED BY {quoted(self.role)} TO {quoted(self.database.user)};\nDROP OWNED BY {quoted(self.role)};\nDROP ROLE {quoted(self.role)};", self.name, one_transaction=True)

    def take_the_name(self) -> None:
        self.database.sql(f"ALTER DATABASE {quoted(self.name)} RENAME TO {quoted(self.database.name)};", "postgres")


def removal(install: Install) -> str:
    """The command that removes this project and no other, on this Docker, whatever the shell and the folder it is typed in."""
    return shlex.join([*install.command, "down", "-v"])


class Restore:
    def __init__(self, archive: Archive, name: str = "", port: int = 0) -> None:
        self.archive, self.name, self.port = archive, name, port
        self.small: dict[str, bytes] = {}  # keys and settings

    def check(self) -> None:
        def take(member: tarfile.TarInfo, f: Any) -> None:
            if not member.name.startswith(("database/", *IN_KEPT)):
                self.small[member.name] = f.read(SMALL)

        print(f"checking {self.archive.path}", flush=True)
        self.manifest = m = self.archive.walk(take)
        here = installed_version()
        if version_key(m["version"]) > version_key(here):
            raise Stop(f"the backup is from Eval Factory {m['version']} and this is {here}: upgrade this one first. {UNCHANGED}")
        self.files = {n: f["size"] for n, f in m["files"].items() if n.startswith(("appdata/", "authdata/"))}
        print(f"it is undamaged: {m['project']}, {m['created']}, Eval Factory {m['version']}, database {size(m['database']['bytes'])}, {kept(self.files)} ({size(sum(self.files.values()))})", flush=True)
        for text in m["missing"]:
            print(f"NOTE: missing since it was made: {ascii(text)}")

    def settings_to(self, folder: Path) -> None:
        self.check()
        try:
            folder.mkdir(mode=0o700)
        except OSError as exc:
            raise Stop(f"cannot make the folder {folder} ({exc.strerror}): give the name of a new one") from None
        for name, content in self.small.items():
            file = folder / ("env" if name == "settings/env" else name.removeprefix("settings/"))
            file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with private(file) as f:
                f.write(content)
        print(f"wrote {len(self.small)} files to {folder}. They are secret: delete the folder when you have copied what you need")

    def go(self) -> None:
        self.check()
        run([*docker(), "version"], "asking Docker")
        self.env = ROOT / ".env"
        there = self.env.exists()
        text = read(self.env) if there else self.first_settings()
        with contextlib.nullcontext(Install()) if there else trial(self.env, text) as install:
            ports = {str(p["published"]) for p in install.config["services"]["web"].get("ports", [])}
            if there and self.name and (install.project, ports) != (self.name, {str(self.port)}):
                raise Stop(f"{self.env} is there already, and names another project or port. Use a new folder for another install, or leave --as and --port out to fill the one that this .env describes. {UNCHANGED}")
            install.shell_agrees()
            install.must_use_volumes(*install.elsewhere)
            self.must_be_new(install, text)
            self.fits(install, ports)
            self.database = install.database()
            if not isinstance(self.database, BundledDatabase):
                self.must_be_empty(self.database)
            text, project = self.with_keys(install, text), install.project
        if "COMPOSE_PROJECT_NAME" not in names_in(text.encode(errors="surrogateescape")):  # or it would be whichever name the shell or the folder gives
            text = ended(text) + line("COMPOSE_PROJECT_NAME", project)
        before, self.number = read(self.env) if there else None, secrets.token_hex(8)
        put(self.env, unfinished(text, project, self.number))
        try:
            self.install = install = self.same(project)
            self.claim()
        except (Stop, KeyboardInterrupt):
            self.env.unlink() if before is None else put(self.env, before)
            raise
        print(f"making {project} from the backup. Should this be cut off, its app does not start. Then remove what was made, and run this again:\n  {removal(install)}", flush=True)
        try:
            self.fill()
            self.prove()
        except (Stop, KeyboardInterrupt, OSError) as exc:
            with contextlib.suppress(Stop, OSError):
                put(self.env, unfinished(read(self.env), project, self.number))
            said = f"{str(exc) or 'stopped'}\nTHE RESTORE IS NOT COMPLETE, and the app of {project} does not start. "
            code = 130 if isinstance(exc, KeyboardInterrupt) else 1
            try:
                self.step("stop")
            except (Stop, KeyboardInterrupt) as other:
                raise Stop(f"{said}It could not be stopped, and nothing else was touched: {str(other) or 'stopped'}", code) from None
            own = "" if isinstance(self.database, BundledDatabase) else (f" The database {self.database.name} of yours may be filled, and its user may have got settings: make a new, empty one with a new user, "
                                                                        "and name them in VOICE_BENCH_DATABASE_URL.")
            raise Stop(f"{said}No other install was touched.\nCorrect the reason, remove what was made, and run this again:{own}\n  {removal(install)}", code) from None
        if not there:
            print(f"wrote {self.env} with the keys the data needs")
        taken = [n for n, key in KEYS.items() if key.field in self.manifest]
        known = {*taken, *(f"{n}_FILE" for n in taken), *MODEL_KEYS, "POSTGRES_PASSWORD", *names_in(read(self.env).encode(errors="surrogateescape"))}
        theirs, folder = names_in(self.small.get("settings/env", b"")), self.install.connectors
        if "CONNECTORS_DIR" in theirs and "CONNECTORS_DIR" not in known and folder:  # copied as it is, it can name a folder that is not here
            where = (f"The backup's connector files were put in {folder}" if any(n.startswith(CONNECTORS) for n in self.small)
                     else f"Put your connector files in {folder}")
            print(f"NOTE: the backup's .env names a folder for connector files (CONNECTORS_DIR) and this one does not. {where}, which already works. "
                  "Do not copy CONNECTORS_DIR into .env, unless you copy the files to the folder it names too")
            known.add("CONNECTORS_DIR")
        if others := [n for n in theirs if n not in known]:
            print(f"NOTE: these settings are in the backup's .env and not in this one: {', '.join(others)}. To see them: restore.py --settings NEW_FOLDER BACKUP. "
                  "Copy what this install needs into .env, and run `docker compose up -d`")

    # before anything changes

    def first_settings(self) -> str:
        """For a folder without .env. Which images to run comes from the person's shell, never from the backup."""
        given = values(self.small.get("settings/env", b""), MODEL_KEYS)
        chosen = {n: os.environ[n] for n in FROM_SHELL if os.environ.get(n)}
        if self.name:  # without one, go() writes the name that compose.yaml has
            chosen.update({"COMPOSE_PROJECT_NAME": self.name, "COOKIE_PREFIX": self.name, "VOICE_BENCH_PORT": str(self.port)})
        chosen["POSTGRES_PASSWORD"] = secrets.token_hex(24)
        return "# Written by restore.py. .env.example explains every setting.\n" + "".join(line(n, v) for n, v in {**chosen, **given}.items() if v)

    def same(self, project: str) -> Install:
        """The install that .env describes now, when it still is the one that was looked at."""
        install = Install()
        if install.project != project:
            raise Stop(f"{self.env} names the project {install.project} now, and not {project}")
        return install

    def must_be_new(self, install: Install, text: str) -> None:
        """Compose finds volumes and containers by the project's name alone, whichever folder they were made from. A volume can also have a name of its own."""
        ours, others = self.whose(install, dict(re.findall(rf"(?m)^{UNFINISHED}=(\S+)/(\w+)$", text)).get(install.project, ""))
        named = {v["name"] for v in install.config["volumes"].values()}
        listed = set(run([*docker(), "volume", "ls", "--format", "{{.Name}}"], "asking Docker for the volumes").decode().split())
        if found := sorted({*others, *(named & listed - ours)} | {v["name"] for v in install.config["volumes"].values() if v.get("external")}):
            raise Stop(f"{', '.join(found)} {'is' if len(found) == 1 else 'are'} on this machine already, or not a part of the project {install.project}, and a restore only fills a new install. "
                       "To put the backup beside another install, unpack or clone Eval Factory into a new folder, without its .env and compose.override.yaml, and run this there with --as NAME --port PORT "
                       f"(docs/self-hosting/backup.md). {UNCHANGED}")
        if ours:
            raise Stop(f"{install.project} is from a restore in this folder that did not finish. Remove it, and run this again:\n  {removal(install)}")

    def whose(self, install: Install, number: str) -> tuple[set[str], set[str]]:
        """What Docker has of this project: what the restore with this number made from this folder, and the rest."""
        ours, others = set(), set()
        label = f"label={PROJECT}={install.project}"
        volumes = run([*docker(), "volume", "ls", "--format", '{{.Name}}\t{{.Label "%s"}}' % RUN, "--filter", label], "asking Docker for the volumes").decode()
        containers = run([*docker(), "ps", "-a", "--format", '{{.Names}}\t{{.Label "%s.working_dir"}}' % PROJECT, "--filter", label], "asking Docker for the containers").decode()
        for text, mark in ((volumes, number), (containers, str(install.directory))):
            for name, _, its in (row.partition("\t") for row in text.splitlines() if row):
                (ours if number and its == mark else others).add(name)
        return ours, others

    def claim(self) -> None:
        """Makes the volumes, before Compose would. Docker makes a name only once, so of two restores into the same project on one
        Docker, from whatever folders, one finds its number on the first volume, and the other stops here."""
        services = self.install.active
        used = {v["source"] for s in services for v in self.install.config["services"][s].get("volumes", []) if v["type"] == "volume" and v.get("source")}
        made = []
        try:
            for key in sorted(used):
                v = self.install.config["volumes"][key]
                labels = {**(v.get("labels") or {}), PROJECT: self.install.project, "com.docker.compose.volume": key, RUN: self.number}
                run([*docker(), "volume", "create", "--driver", v.get("driver") or "local", *(x for n, o in (v.get("driver_opts") or {}).items() for x in ("--opt", f"{n}={o}")),
                     *(x for n, o in labels.items() for x in ("--label", f"{n}={o}")), v["name"]], "making a volume")
                if run([*docker(), "volume", "inspect", "-f", '{{index .Labels "%s"}}' % RUN, v["name"]], "looking at a volume").decode().strip() != self.number:
                    raise Stop(f"somebody else made the volume {v['name']} a moment ago, perhaps another restore into {self.install.project}. {UNCHANGED}")
                made.append(v["name"])
            self.still_ours()
        except (Stop, KeyboardInterrupt):
            if made:
                run([*docker(), "volume", "rm", *made], "removing the empty volumes made a moment ago")
            raise

    def still_ours(self) -> None:
        if others := self.whose(self.install, self.number)[1]:
            raise Stop(f"somebody else uses the project {self.install.project} on this Docker as well: {', '.join(sorted(others))}. Look whose they are before you remove anything")

    def step(self, *args: str, what: str = "") -> None:
        """Every Compose command that changes something."""
        self.still_ours()
        self.install.compose(*args, what=what)

    def fits(self, install: Install, ports: set[str]) -> None:
        self.images(install)
        info = install.info()
        if self.manifest["database"]["revision"] not in info["revisions"]:
            raise Stop(f"the backup's database was made by a newer build than the one installed here: upgrade this one first. {UNCHANGED}")
        need = sum(self.files.values()) + RESERVE + (self.room() if isinstance(install.database(), BundledDatabase) else 0)
        if info["free"] < need:
            raise Stop(f"Docker's disk has {size(info['free'])} free and this needs {size(need)}. Free some space, or restore on another machine. {UNCHANGED}")
        for port in ports:
            with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", int(port)), 1):
                raise Stop(f"port {port} of this machine is in use: choose another one (--port, or VOICE_BENCH_PORT in .env). {UNCHANGED}")

    def room(self) -> int:
        """For the bundled Postgres, which also writes all of it to its log and keeps about 1 GB of that."""
        tables = int(self.manifest["database"]["bytes"] * 1.1)
        return tables + min(tables, 10**9)

    def images(self, install: Install) -> None:
        services = install.config["services"]
        needed = {services[n]["image"] for n in ("backend", "auth", "web", "sandbox", "postgres", "clickhouse") if n in services}
        missing = [i for i in sorted(needed) if not run([*docker(), "image", "ls", "-q", i], "asking Docker for the images").strip()]
        if missing:
            print(f"fetching {', '.join(missing)}", flush=True)
            try:
                install.compose("--profile", "*", "pull", "--quiet", what="fetching the images")
            except Stop as exc:
                raise Stop(f"{exc}\nLoad or build the images first (docs/self-hosting/install.md). {UNCHANGED}") from None

    def must_be_empty(self, database: Database) -> None:
        """The client's own Postgres."""
        found = database.look()
        if found["tables"]:
            raise Stop("your database is not empty, and a restore only fills an empty one. Make a new one, name it in VOICE_BENCH_DATABASE_URL, and run this again. " + UNCHANGED)
        if found["schema"] != self.manifest["database"]["schema"]:
            raise Stop(f"the backup's tables are in the schema {self.manifest['database']['schema']}, and the first schema in your database's search path is {found['schema']}: "
                       f"they must have the same name. {UNCHANGED}")
        if database.sql(TOO_STRONG) != "f":
            raise Stop("the user in VOICE_BENCH_DATABASE_URL is a superuser of your Postgres, or may make roles or read and write the server's files, and SQL from a backup file must not run as one. Use a user that owns only this "
                       f"database (docs/self-hosting/configuration.md, Your own Postgres). {UNCHANGED}")

    def wrong_keys(self, install: Install) -> list[str]:
        """The keys that are not the backup's. With another one, what it says in KEYS is lost."""
        prints = install.info()["fingerprints"]
        prints.update({key.in_volume: fingerprint(self.small[key.made]) if key.made in self.small else "" for key in KEYS.values()})  # a generated one comes with the backup
        here = keys_in_use(install, prints)
        return [n for n, key in KEYS.items() if self.manifest.get(key.field) and here[key.field] != self.manifest[key.field]]

    def with_keys(self, install: Install, text: str) -> str:
        """.env, with the backup's keys where it has others. The last line of a name counts."""
        wrong = self.wrong_keys(install)
        given = values(self.small.get("settings/env", b""), tuple(wrong)) if wrong else {}
        added = ""
        for name in wrong:
            field, made = KEYS[name].field, KEYS[name].made
            candidates = [given[name].encode(), *(v for n, v in self.small.items() if n.startswith(IN_SECRETS))]
            if fingerprint(self.small.get(made, b"")) == self.manifest[field]:
                value = ""  # the one made at the first start, which is in the backup
            elif found := [c for c in candidates if fingerprint(c) == self.manifest[field]]:
                value = found[0].decode("utf-8", "replace").strip()
            else:
                raise Stop(f"the backup does not hold the {name} its data was saved with: it was set outside .env. Set it in {self.env} and run this again. {UNCHANGED}")
            added += line(name, value) + line(f"{name}_FILE", "")
        return text + ("" if not text or text.endswith("\n") else "\n") + KEYS_ADDED + added if added else text

    # filling the new install

    def put_connectors(self) -> None:
        """Into the folder that .env names now; where the backup's install had them is not taken over."""
        files = {n[len(CONNECTORS):]: content for n, content in self.small.items() if n.startswith(CONNECTORS)}
        folder, others = self.install.connectors, []
        if files and folder is None:
            print(f"NOTE: {MOUNTED} is not a folder of this machine here, so these connector files of the backup were not restored: {', '.join(files)}. "
                  "To get them: restore.py --settings NEW_FOLDER BACKUP", flush=True)
            return
        if files:
            made = [f for f in (folder, *folder.parents) if not f.exists()]
            folder.mkdir(parents=True, exist_ok=True)
            for one in made:
                one.chmod(0o755)  # the containers run as another user, whatever the umask here is
        for name, content in files.items():
            if not os.path.lexists(folder / name):
                print(f"NOTE: putting the connector file {folder / name} in place, from the backup. It runs as code in Eval Factory", flush=True)
                add_file(folder / name, content)
            elif not holds(folder / name, content):
                others.append(name)
        for name in others:
            print(f"NOTE: {folder / name} is not the file in the backup: it is kept, and the backup's {name} was not restored. "
                  f"To get that one: restore.py --settings NEW_FOLDER BACKUP writes it to NEW_FOLDER/{CONNECTORS}{name}", flush=True)

    def fill(self) -> None:
        install, schema = self.install, self.manifest["database"]["schema"]
        self.database = database = install.database()
        self.put_connectors()  # before the containers: Docker would make a missing folder as root
        self.step("create", "--no-build", what="creating the containers")
        if found := run(install.files("inside"), "looking into the new volumes").decode().strip():
            raise Stop(f"a new volume of {install.project} is not empty ({ascii(found)}). Does compose.override.yaml put it on a folder that is in use? Nothing was written there")
        print("filling the files", flush=True)
        self.still_ours()
        with feeding(install.files("write", write=True), "putting the files in place", whole=True) as pipe:
            out = tarfile.open(fileobj=pipe, mode="w|", format=tarfile.GNU_FORMAT)  # type: ignore[call-overload]

            def take(member: tarfile.TarInfo, f: Any) -> None:
                if member.name in self.files:
                    sent = tarfile.TarInfo(member.name)
                    sent.size, sent.mtime = member.size, member.mtime
                    out.addfile(sent, f)

            self.archive.walk(take)
            out.addfile(tarfile.TarInfo("end"))
            out.close()
        print("filling the database", flush=True)
        if isinstance(database, BundledDatabase):
            self.step("up", "-d", "--no-build", "--wait", "postgres", what="starting Postgres")
            new = NewDatabase(database)
            new.make(schema)
            watch = Watch(database, new.name, new.role, schema)
            with new.bounded(2 * self.room() + 4 * 10**9), database.load(schema, new.name, new.role) as dump:
                self.archive.walk(lambda member, f: shutil.copyfileobj(f, dump, 1 << 20) if member.name.startswith("database/") else None)
            new.close()
            watch.refuse()
            new.adopt(schema)
            self.ended = empty_queue(database, new.name)
            self.sources, self.alerts = (switch_off(database, new.name, table) for table in ("sources", "alert_rules"))
            self.compare(new.name)
            new.take_the_name()
        else:
            watch = Watch(database, database.name, database.sql("SELECT current_user;"), schema)
            with database.load(schema) as dump:
                self.archive.walk(lambda member, f: shutil.copyfileobj(f, dump, 1 << 20) if member.name.startswith("database/") else None)
            watch.refuse()
            self.ended = empty_queue(database, "")
            self.sources, self.alerts = (switch_off(database, "", table) for table in ("sources", "alert_rules"))
            self.compare("")

    def compare(self, name: str) -> None:
        """What arrived is what the backup says."""
        found = self.database.look(name)
        if found["masks"] and "tag_key" not in self.manifest:
            print("NOTE: this backup was made before backup.py kept the key of the masking tags. A phone number or id that was masked before gets another tag here. "
                  "If you have the old key (PIIMASK_TAG_KEY or piimask.key), set PIIMASK_TAG_KEY in .env and run `docker compose up -d` before conversations arrive")
        if found["revision"] != self.manifest["database"]["revision"]:
            raise Stop("the database did not arrive as it was in the backup")
        paths = [in_archive(p) for p in self.database.named(name).values()]
        if gone := [p for p in paths if p not in self.files]:
            print(f"NOTE: {kept(gone)} that the database names are not in the backup: they were missing when it was made, or were deleted meanwhile")
        self.counts = counts(self.database, name)

    def prove(self) -> None:
        print("starting the app", flush=True)
        put(self.env, finished(read(self.env)))
        self.install = install = self.same(self.install.project)
        self.step("up", "-d", "--no-build", what="starting the app")
        wrong = doctor(install)
        # doctor is content with an empty install as well: is this the data that was restored?
        if any(now < then for now, then in zip(counts(self.database), self.counts)):
            wrong.append("the app does not see the restored accounts and conversations")
        if wrong:
            raise Stop("the app started, but something is wrong:\n  " + "\n  ".join(wrong))
        print(f"restored. {install.project} runs at {install.settings.get('APP_URL', '')}, with {self.counts[0]} accounts, {self.counts[1]} conversations and {kept(self.files)}, "
              "and doctor finds its database, keys, sign-in and storage in order")
        print(NOT_COPIED)
        if self.ended:
            print(f"NOTE: {self.ended} background jobs waited or ran when the backup was made. They do not run here, so no alert, release or test call goes out from this copy: start again what you still want. "
                  "Conversations that waited to be scored are scored within about ten minutes")
        if self.sources:
            print(f"NOTE: {self.sources} of the data sources were switched on in the backup. All are switched off here, so nothing is read from your systems. "
                  "Switch them on again in Settings > Ingestion once this is the install to use")
        if self.alerts:
            print(f"NOTE: {self.alerts} of the alerts were switched on in the backup. All are switched off here, so nothing is sent to your webhooks. "
                  "Switch them on again under Alerts once this is the install to use")
        # an older backup says nothing about connector files, and none are in it
        if "connectors" not in self.manifest and not any(n.startswith(CONNECTORS) for n in self.small) and install.connectors:
            print(f"NOTE: this backup was made before backup.py kept connector files, so yours are not in it. Copy them by hand from the old install into {install.connectors}")
        there, here = self.manifest.get("masking"), masks(install)
        if there is not None and there != here:
            print(f"NOTE: masking of personal data (PII_MASKING) was {'on' if there else 'off'} in the backup's install and is {'on' if here else 'off'} here. "
                  "What is stored stays as it is; what arrives from now on is " + ("masked" if here else "NOT masked"))
        if self.manifest["bucket"] and not install.settings.get("RECORDINGS_BUCKET"):
            print("NOTE: the backup's install kept recordings in a bucket. They play when RECORDINGS_BUCKET and its settings are in .env. With them, deleting a conversation here deletes the recording there")


def counts(database: Database, name: str = "") -> list[int]:
    """Accounts and conversations."""
    return [int(n) for n in database.sql('SELECT count(*) FROM "user" UNION ALL SELECT count(*) FROM call_logs;', name).split()]


def doctor(install: Install) -> list[str]:
    """What would make the restored data useless. Other findings (a sandbox, a proxy) have nothing to do with a restore."""
    for _ in range(10):
        done = subprocess.run([*install.command, "exec", "-T", "backend", "doctor", "--json"], cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL, capture_output=True)
        try:
            checks = json.loads(done.stdout)["checks"]
        except (ValueError, KeyError):
            raise Stop("doctor gave no answer (docker compose exec backend doctor)") from None
        if not any(c["check"] == "workers" and c["status"] == "FAIL" for c in checks):
            break
        time.sleep(3)  # they start after the backend, and need a few seconds
    vital = [f"{name}: it was not checked" for name in VITAL if name not in {c["check"] for c in checks}]
    for c in checks:
        if c["status"] == "FAIL":
            text = f"{c['check']}: {c['found']}. {c['fix']}"
            if c["check"] in VITAL:
                vital.append(text)
            else:
                print(f"NOTE: doctor says: {text}")
    return vital


def only_one() -> IO[bytes]:
    """Held until this ends, however it ends."""
    held = open(ROOT / "selfhost" / "VERSION", "rb")
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise Stop(f"another restore is running in this folder. {UNCHANGED}") from None
    return held


def work(args: argparse.Namespace) -> None:
    restore = Restore(Archive(args.backup.expanduser().absolute(), usable_passphrase(args.passphrase_file)), args.name or "", args.port or 0)
    if args.check:
        restore.check()
    elif args.settings:
        restore.settings_to(args.settings.expanduser().absolute())
    else:
        with only_one():
            restore.go()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("backup", metavar="BACKUP", type=Path)
    ap.add_argument("--passphrase-file", help="the passphrase of an encrypted backup, in the first line of this file")
    ap.add_argument("--as", dest="name", metavar="NAME", help="the project name of the new install, when another one is on this machine")
    ap.add_argument("--port", type=int, help="its port")
    ap.add_argument("--check", action="store_true", help="only check the file")
    ap.add_argument("--settings", metavar="NEW_FOLDER", type=Path, help="only write the backup's .env, keys and secrets to a new folder")
    given = ap.parse_args()
    if bool(given.name) != bool(given.port) or (given.name and not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", given.name)) or (given.port and not 0 < given.port < 65536):
        ap.error("--as and --port go together: a name of lower-case letters, digits, - and _, and a free port")
    sys.exit(main(lambda: work(given), "restore"))
