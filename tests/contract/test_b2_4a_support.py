# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Shared helpers for the B2-4 PR 4a contract tests (BUCKET2-CONTRACT.md §7). Holds no tests of its own.

Everything is black box: the `hyprel_ingest` SDK, `python -m hyprel_ingest.cli`, the functions of `app.services.pull`,
the stores, and HTTP. Every row, name and number here is synthetic.

Where the contract prints no signature, one adapter below states the assumption it makes: `discover`'s return type
(`listing`), and the parameters of `dry_run_source` (`dry_run`).
"""
import asyncio
import contextlib
import importlib
import inspect
import json
import os
import secrets
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
from pydantic import TypeAdapter
from sqlalchemy import text
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
CONNECTORS = ROOT / "selfhost" / "connectors"
REFERENCE = CONNECTORS / "turn_pairs.py"
FIXTURE = ROOT / "tests" / "fixtures" / "turn_pairs.sql"
PAIR = ("event_time", "user_message", "bot_response")


def now() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(value) -> datetime:
    at = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return at.replace(tzinfo=timezone.utc) if at.tzinfo is None else at.astimezone(timezone.utc)


def listing(found) -> dict[str, dict]:
    """What `discover` returned, by file name: {name, error}. Assumes a list (or a dict) of objects or mappings that
    have `name` and `error` as in the §7.5 listing, or connector classes for the files that loaded."""
    out: dict[str, dict] = {}
    for item in found.values() if isinstance(found, dict) else found:
        def get(key, item=item):
            return item.get(key) if isinstance(item, dict) else getattr(item, key, None)

        file = get("file") or get("path")
        if file is None:
            file = inspect.getsourcefile(item if isinstance(item, type) else (get("connector") or type(item)))
        out[Path(str(file)).name] = {"name": get("name"), "error": get("error")}
    return out


def connector_class(path: Path):
    """The one PullConnector subclass defined in `path`, loaded the way a user of the SDK would."""
    import importlib.util

    import hyprel_ingest as sdk

    name = f"b24a_loaded_{path.stem}_{secrets.token_hex(3)}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    found = [c for c in vars(module).values() if isinstance(c, type) and issubclass(c, sdk.PullConnector)
             and c is not sdk.PullConnector and c.__module__ == name]
    assert len(found) == 1, f"{path} should define one connector, it defines {found}"
    return found[0]


def cli_check(file: Path, *args: str) -> subprocess.CompletedProcess:
    """`python -m hyprel_ingest.cli check`, with no database, ClickHouse or vault in its environment."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DATABASE_URL", "CLICKHOUSE_URL", "VAULT_KEY", "PYTEST_"))}
    env["PYTHONPATH"] = str(BACKEND)
    return subprocess.run([sys.executable, "-m", "hyprel_ingest.cli", "check", str(file), *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)


@contextlib.contextmanager
def customer_database():
    """A throwaway Postgres database that stands for the customer's: yields its DSN."""
    name = f"b24a_src_{secrets.token_hex(5)}_test"
    url = make_url(os.environ["DATABASE_URL"]).set(drivername="postgresql")
    admin = url.set(database="postgres").render_as_string(hide_password=False)
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    try:
        yield url.set(database=name).render_as_string(hide_password=False)
    finally:
        with psycopg.connect(admin, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def pair_table(dsn: str, rows: list[tuple], table: str = "helpdesk_pairs") -> dict:
    """Create `table` with (ticket_id, event_time, user_message, bot_response) rows; returns the connector's config."""
    with psycopg.connect(dsn) as conn:
        conn.execute(f"CREATE TABLE {table} (ticket_id text, event_time timestamptz, user_message text, bot_response text)")
        with conn.cursor() as cur:
            cur.executemany(f"INSERT INTO {table} VALUES (%s, %s, %s, %s)", rows)
    return {"table": table, "id_column": "ticket_id", "columns": dict(zip(("time", "user", "bot"), PAIR))}


PROBE = '''
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from hyprel_ingest import Conversation, PullConnector, ToolCall, Turn
from pydantic import BaseModel, ConfigDict

PII = "My card is 4111 1111 1111 1111 and my phone is +91 9876543210"


class Crash(BaseException):
    """The worker dying: nothing may catch this and carry on."""


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prefix: str = "p"
    count: int = 1
    base: str = "2026-01-01T00:00:00+00:00"
    mode: str = "ok"
    bad: int = 0
    flag: str = ""
    report: str = ""


class Probe(PullConnector[Config]):
    name = "b24a_probe"
    description = "synthetic probe"
    Config = Config
    secret_names = ("token",)
    sample_rows = [{"i": 0, "external_id": "sample-1", "ended_at": "2026-01-01T00:00:00+00:00"}]

    def fetch(self, config, secrets, cursor, cutoff):
        if config.report:
            Path(config.report).write_text(json.dumps({"env": dict(os.environ), "argv": sys.argv}))
        if config.mode == "boom":
            token = secrets["token"].get_secret_value()
            raise ValueError(f"login failed, password={token}")
        if config.mode == "slow":
            time.sleep(2)

        def rows():
            for i in range(config.count):
                if config.mode == "crash" and i == 120 and Path(config.flag).exists():
                    raise Crash()
                ended = datetime.now(timezone.utc).isoformat() if config.mode == "future" else config.base
                yield {"i": i, "external_id": f"{config.prefix}-{i}", "ended_at": ended}

        yield from self.build(rows(), config)

    def build(self, rows, config):
        for row in rows:
            ended = datetime.fromisoformat(row["ended_at"])
            said = f"synthetic question {row['i']}"
            steps = [Turn(idx=1, role="user", content=said, start_ms=0),
                     Turn(idx=2, role="assistant", content="synthetic answer", start_ms=1000)]
            metadata = {}
            if config.mode == "pii":
                steps[0] = Turn(idx=1, role="user", content=PII, start_ms=0)
                steps.append(ToolCall(idx=3, call_id="t1", name="lookup_account", start_ms=2000,
                                      arguments={"card_number": "4111111111111111", "phone": "9876543210"}))
                metadata = {"note": PII}
            if config.mode == "role" and row["i"] < config.bad:
                steps[1] = Turn.model_construct(idx=2, kind="turn", role="Advisor", content="synthetic answer", start_ms=1000.0)
            made = Conversation(source_type="b24a_probe", external_id=row["external_id"], channel="chat",
                                started_at=ended - timedelta(seconds=30), ended_at=ended, metadata=metadata)
            yield made.model_copy(update={"steps": steps})
'''


def connector_dir(where: Path) -> Path:
    """The reference connector beside the probe, as a deployment's connectors folder."""
    (where / "b24a_probe.py").write_text(PROBE)
    shutil.copy(REFERENCE, where / "turn_pairs.py")
    return where


def pull_module():
    return importlib.import_module("app.services.pull")


def run_pull(source_id: int, started_by: str = "manual"):
    """`pull_source(source_id, started_by)` (§5.3). Returns what it raised, or None: a failed run may raise for a retry."""
    fn = pull_module().pull_source
    kwargs = {"started_by": started_by} if "started_by" in inspect.signature(fn).parameters else {}
    try:
        made = fn(source_id, **kwargs)
        if inspect.iscoroutine(made):
            asyncio.run(made)
    except Exception as exc:  # noqa: BLE001 - the contract's evidence of a failure is the source_runs row
        return exc
    return None


def dry_run(source_id: int) -> dict:
    """`dry_run_source`, whose parameters the contract does not print. Assumes it takes the source's id, or the `Source`,
    with a session first if it asks for one, and returns the §7.5 body {last_cutoff, cutoff, report, conversations}."""
    from app.db import session_scope
    from app.models import Source

    fn = pull_module().dry_run_source
    with session_scope() as db:
        args = []
        for p in inspect.signature(fn).parameters.values():
            if p.default is not p.empty:
                continue
            if p.name in ("db", "session"):
                args.append(db)
            elif p.name == "source":
                args.append(db.get_one(Source, source_id))
            else:
                assert p.name in ("source_id", "id"), f"dry_run_source takes an unexpected parameter {p.name}"
                args.append(source_id)
        made = fn(*args)
        if inspect.iscoroutine(made):
            made = asyncio.run(made)
        return TypeAdapter(object).dump_python(made, mode="json")


def pg(statement: str, **values) -> list:
    from app.db import engine

    with engine.begin() as conn:
        result = conn.execute(text(statement), values)
        return list(result.all()) if result.returns_rows else []


def credential(project_id: int, **secret: str) -> int:
    from app.db import session_scope
    from app.models import Credential
    from app.security import encrypt_secret

    with session_scope() as db:
        row = Credential(project_id=project_id, provider="connector", name=f"c-{secrets.token_hex(4)}",
                         secret_enc=encrypt_secret(json.dumps(secret)), hint=", ".join(secret)[:40], meta={})
        db.add(row)
        db.flush()
        return row.id


def source(project_id: int, connector: str, config: dict, *, last_cutoff: datetime, secret: dict | None = None,
           agent_id: int | None = None, quiet: int = 20, enabled: bool = True, evaluate: bool = False) -> int:
    from app.db import session_scope
    from app.models import Source

    credential_id = credential(project_id, **(secret or {"token": "synthetic-token"}))
    with session_scope() as db:
        row = Source(project_id=project_id, agent_id=agent_id, name=f"s-{secrets.token_hex(4)}", connector=connector, config=config,
                     credential_id=credential_id, quiet_window_minutes=quiet, enabled=enabled, evaluate=evaluate,
                     cursor={"last_cutoff": last_cutoff.isoformat()})
        db.add(row)
        db.flush()
        return row.id


def cursor_of(source_id: int) -> datetime:
    return as_utc(pg("SELECT cursor->>'last_cutoff' FROM sources WHERE id = :i", i=source_id)[0][0])


def set_cursor(source_id: int, at: datetime) -> None:
    pg("UPDATE sources SET cursor = jsonb_build_object('last_cutoff', CAST(:at AS text)) WHERE id = :i", at=at.isoformat(), i=source_id)


def runs(source_id: int) -> list:
    return pg("SELECT * FROM source_runs WHERE source_id = :i ORDER BY id", i=source_id)


def calls(project_id: int) -> dict[str, int]:
    """external_id -> conversation id, failing if one is stored twice."""
    rows = pg("SELECT external_id, id FROM call_logs WHERE project_id = :p", p=project_id)
    assert len({r[0] for r in rows}) == len(rows), "a conversation was stored twice"
    return {r[0]: r[1] for r in rows}


def old_base() -> datetime:
    return now().replace(microsecond=0) - timedelta(hours=1)
