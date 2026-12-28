# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Contract tests for the two regressions of main: restore.py and the system of record ledger, and the shipped connectors.

1. restore.py's question about a loaded dump (`strange`) finds nothing in the schema as the migrations make it, with the
   ledger's function and trigger. The allowance is for exactly those: a changed one, or any other, is still found.
2. `GET /api/v1/connectors` on selfhost/connectors lists `genesys_cloud` and `turn_pairs`, neither of them custom."""
from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

import psycopg
import pytest
from app.config import settings
from app.main import app
from app.migrate import migrate
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "selfhost" / "scripts"))
import restore  # noqa: E402

ROLE = f"vb_ci_contract_loads_a_dump_{os.getpid()}"
FUNCTION = "sor_audit_events_immutable"


def lines(conn, question: str) -> set[str]:
    """What restore.py asks, without psql: \\gexec runs each row of the answer as a statement."""
    catalogs, gexec, rest = question.rpartition(r"\gexec")
    statements = []
    if gexec:
        path, first = catalogs.split(";", 1)
        conn.execute(path)
        statements = [row[0] for row in conn.execute(first).fetchall()]
        assert len(statements) > 30, "every catalog with numbered objects is asked"
    found: set[str] = set()
    for part in [*statements, *(p for p in rest.split(";") if p.strip())]:
        cursor = conn.execute(part)
        if "SELECT" in part:
            found |= {row[0] for row in cursor.fetchall()}
    return found


@pytest.fixture(scope="module")
def migrated():
    """A migrated database owned by a role without rights, as after pg_restore, and what the empty one held before."""
    url = make_url(os.environ["DATABASE_URL"]).set(drivername="postgresql")
    name = f"{url.database.removesuffix('_test')}_ci_contract_dump_test"
    target = url.set(database=name).render_as_string(hide_password=False)
    with psycopg.connect(url.set(database="postgres").render_as_string(hide_password=False), autocommit=True) as admin:
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.execute(f"CREATE ROLE {ROLE}")
        try:
            admin.execute(f'CREATE DATABASE "{name}" OWNER {ROLE} TEMPLATE template0')
            with psycopg.connect(target) as conn:
                before = lines(conn, restore.strange(ROLE, "public"))
            engine = create_engine(url.set(database=name, drivername="postgresql+psycopg"), connect_args={"options": f"-c role={ROLE}"})
            try:
                migrate(engine)
            finally:
                engine.dispose()
            yield target, before
        finally:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            admin.execute(f"DROP ROLE {ROLE}")


@pytest.fixture
def dump(migrated):
    """A superuser's connection to the migrated database. All is rolled back."""
    target, before = migrated
    with psycopg.connect(target) as conn:

        def unexpected() -> set[str]:
            return {line.split("\t")[0] for line in lines(conn, restore.strange(ROLE, "public")) - before}

        yield conn, unexpected
        conn.rollback()


def test_the_migrated_schema_with_the_ledger_holds_nothing_unexpected(dump):
    conn, unexpected = dump
    ledger = conn.execute("SELECT p.proname, t.tgname FROM pg_trigger t JOIN pg_proc p ON p.oid = t.tgfoid "
                          "WHERE t.tgrelid = 'public.sor_audit_events'::regclass AND NOT t.tgisinternal").fetchall()
    assert ledger == [(FUNCTION, FUNCTION)], "the ledger's function and trigger are in the schema that is inspected"
    assert unexpected() == set()


def body(statements: str) -> str:
    return f"CREATE OR REPLACE FUNCTION {FUNCTION}() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN {statements} END $$"


def trigger(rest: str) -> str:
    return f"CREATE OR REPLACE TRIGGER {FUNCTION} {rest}"


@pytest.mark.parametrize(("sql", "found"), [
    pytest.param(body("RETURN COALESCE(NEW, OLD);"), "pg_proc", id="function no longer raises"),
    pytest.param(body("RAISE EXCEPTION 'sor_audit_events is append-only' USING ERRCODE = '55000';"), "pg_proc", id="function body rewritten"),
    pytest.param(f"ALTER FUNCTION {FUNCTION}() SECURITY DEFINER", "pg_proc", id="function security definer"),
    pytest.param(f"ALTER FUNCTION {FUNCTION}() SET search_path = evil", "pg_proc", id="function search_path"),
    pytest.param("CREATE FUNCTION other() RETURNS int LANGUAGE sql AS 'SELECT 1'", "pg_proc", id="another function"),
    pytest.param(f"ALTER TABLE sor_audit_events DISABLE TRIGGER {FUNCTION}", "pg_trigger", id="trigger disabled"),
    pytest.param(trigger(f"BEFORE UPDATE ON sor_audit_events FOR EACH ROW EXECUTE FUNCTION {FUNCTION}()"), "pg_trigger", id="trigger no longer on delete"),
    pytest.param(trigger(f"BEFORE UPDATE OR DELETE ON sor_audit_events FOR EACH ROW WHEN (false) EXECUTE FUNCTION {FUNCTION}()"), "pg_trigger",
                 id="trigger never fires"),
    pytest.param(f"CREATE TRIGGER other BEFORE UPDATE ON call_logs FOR EACH ROW EXECUTE FUNCTION {FUNCTION}()", "pg_trigger", id="ledger function on another table"),
    pytest.param("CREATE TRIGGER other BEFORE UPDATE ON sor_audit_events FOR EACH ROW EXECUTE FUNCTION suppress_redundant_updates_trigger()", "pg_trigger",
                 id="another trigger"),
])
def test_a_tampered_ledger_or_another_object_is_still_refused(dump, sql, found):
    conn, unexpected = dump
    assert unexpected() == set(), "only a clean schema shows that the change is what gets refused"
    conn.execute("SET search_path = public")  # the question above leaves it on pg_catalog
    conn.execute(sql)
    assert unexpected() == {found}


def test_the_shipped_connectors_are_listed_with_their_names_and_labels_and_are_not_custom(monkeypatch):
    monkeypatch.setattr(settings, "connectors_path", ROOT / "selfhost" / "connectors")
    with TestClient(app) as client:
        sign_in(client, f"Shipped connectors {secrets.token_hex(4)}")
        answer = client.get("/api/v1/connectors")
    assert answer.status_code == 200, answer.text[:300]
    rows = {row["name"]: row for row in answer.json()}
    assert sorted(row["name"] for row in answer.json()) == ["genesys_cloud", "turn_pairs"]
    shown = {name: (row["display_name"], row["custom"], row["secret_labels"], sorted(row["secret_names"]), row["error"]) for name, row in rows.items()}
    assert shown == {
        "genesys_cloud": ("Genesys Cloud CX", False, {"client_id": "OAuth Client ID", "client_secret": "OAuth Client Secret"}, ["client_id", "client_secret"], ""),
        "turn_pairs": ("Postgres table", False, {"dsn": "Connection string"}, ["dsn"], ""),
    }
