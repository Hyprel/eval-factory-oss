# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Database migrations (backend/app/migrations, backend/app/migrate.py, docs/backend/app/db.md "Changing the schema").

Three guards run in the normal suite: a model change without a migration, two migration heads, and a migration that
takes away, tightens or deletes something without saying why the previous release still runs on the result. (A fourth, a
change to a migration that is already on main, is a step of the `lint` job in CI.) The
rest is what an operator sees: an empty database is built, a complete one is left alone, one that is behind is
brought up to date as the startup code used to do it, one at an unknown revision is left alone, and a failure
changes nothing. Each test migrates a scratch database of its own, never the suite's."""
import logging
import os
import re
import secrets
import shutil
import threading
from typing import NamedTuple

import psycopg
import pytest
from alembic import command
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from app import migrate as migrations
from app.db import Base
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

BASELINE = ScriptDirectory.from_config(migrations.alembic_config()).get_bases()[0]
REAL_SCRIPTS = migrations.SCRIPTS
BOOKKEEPING = {"alembic_version", "migrations_run"}
# the job queue's own tables: made by its saved schema (revision c3f1a0b2d402), not by models.py
PROCRASTINATE = {"procrastinate_jobs", "procrastinate_events", "procrastinate_periodic_defers", "procrastinate_workers"}
HEAD = ScriptDirectory.from_config(migrations.alembic_config()).get_heads()[0]  # not get_current_head(): with two heads the guard below must still run to say so


@pytest.fixture()
def scratch():
    """An empty database next to the suite's, dropped afterwards."""
    base = make_url(os.environ["DATABASE_URL"])
    name = f"{base.database}_migrations_{secrets.token_hex(4)}"
    admin = base.set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    eng = create_engine(base.set(database=name), pool_pre_ping=True)
    yield eng
    eng.dispose()
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def sql_of(eng, work) -> list[str]:
    """The statements `work()` sent to the database."""
    seen: list[str] = []
    listener = lambda conn, cursor, statement, *a: seen.append(statement)  # noqa: E731
    event.listen(eng, "before_cursor_execute", listener)
    try:
        work()
    finally:
        event.remove(eng, "before_cursor_execute", listener)
    return seen


def changes(statements: list[str]) -> list[str]:
    return [s for s in statements if re.match(r"\s*(CREATE|ALTER|DROP|INSERT|UPDATE|DELETE)", s, re.I) and not any(t in s for t in BOOKKEEPING)]


def constraints(eng) -> dict[str, set[str]]:
    """Every CHECK constraint named ck_<table>_<column>, with the values it allows."""
    with eng.connect() as conn:
        rows = conn.execute(text("SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE contype = 'c' AND connamespace = 'public'::regnamespace")).all()
    return {name: set(re.findall(r"'((?:[^']|'')*)'::", definition)) for name, definition in rows if name.startswith("ck_")}


def version(eng) -> list[str]:
    with eng.connect() as conn:
        return [r[0] for r in conn.execute(text("SELECT version_num FROM alembic_version"))]


def complete_database_of_main(eng) -> None:
    """What main's init_db built for the app's tables before there were migrations (the frozen baseline), with a project in it."""
    with eng.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), BASELINE)
        conn.execute(text("DROP TABLE alembic_version, migrations_run"))
        conn.execute(text("INSERT INTO projects (name, settings, created_at) VALUES ('Default project', '{}', now())"))


LINES = ("c7e2ba02c7cb", "9e4b2f7a6c13")  # two lines of migrations that began at one parent and were joined later


@pytest.mark.parametrize("ran", LINES)
def test_a_database_of_either_line_gets_the_other(scratch, ran):
    """Raw payloads and root causes were made on one branch, key scopes and intake on another. A database of one is brought to
    the same schema as a new one, and its rows stay."""
    with scratch.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), ran)
        conn.execute(text("INSERT INTO projects (name, settings, created_at) VALUES ('Kept', '{}', now())"))
        other = next(r for r in LINES if r != ran)
        assert other not in conn.execute(text("SELECT revision FROM migrations_run")).scalars().all()
    migrations.migrate(scratch)
    assert version(scratch) == [HEAD]
    with scratch.begin() as conn:
        command.check(migrations.alembic_config(conn))
        assert set(LINES) <= set(conn.execute(text("SELECT revision FROM migrations_run")).scalars())
        assert conn.execute(text("SELECT name FROM projects")).scalars().all() == ["Kept"]


# the three guards


def test_a_model_change_needs_a_migration(scratch):
    """The migrated database must equal what models.py describes: tables, columns, types, nullability, server
    defaults, indexes, keys. Alembic's own comparison (`alembic check`) says what is missing."""
    migrations.migrate(scratch)
    with scratch.begin() as conn:
        try:
            command.check(migrations.alembic_config(conn))
        except CommandError as e:
            pytest.fail("models.py and the migrations disagree. Write a revision: `uv run alembic revision --autogenerate -m "
                        f"\"what changed\"`, read what it wrote, and keep it additive (docs/backend/app/db.md).\n{e}")


@pytest.mark.parametrize("break_it", [
    "DROP INDEX {name}",
    "DROP INDEX {name}; CREATE INDEX {name} ON {table} (id)",
])
@pytest.mark.parametrize("name, table", [("ix_agents_bolna_webhook_token", "agents"), ("ix_credentials_elevenlabs_webhook_token", "credentials"),
                                         ("ix_credentials_sarvam_webhook_token", "credentials")])
def test_the_model_check_notices_a_missing_or_wrong_webhook_index(scratch, name, table, break_it):
    """Alembic compares expression indexes: a token index that is missing, or made on something else, is reported like a
    column would be. Its WHERE clause is not compared; the plan test in tests/test_webhook_lookup.py covers that."""
    migrations.migrate(scratch)
    with scratch.begin() as conn:
        conn.exec_driver_sql(break_it.format(name=name, table=table))
        with pytest.raises(CommandError, match=name):
            command.check(migrations.alembic_config(conn))


def test_the_migrations_have_one_head():
    heads = ScriptDirectory.from_config(migrations.alembic_config()).get_heads()
    assert len(heads) == 1, f"two migrations start from the same parent: {heads}. Give the later one the other as down_revision."


CHANGES_ROWS = re.compile(r"\bDELETE\s+FROM\b(?!\s+alembic_version)|\bTRUNCATE\b|^\s*UPDATE\b(?!\s+alembic_version)", re.I)


class Part(NamedTuple):
    """One table, column, index or constraint, as Postgres itself describes it."""
    what: str  # its type or its definition
    id: int  # new when something was dropped and made again under the same name
    loose: bool = True  # a column that may be NULL; an index that is not unique
    default: bool = False
    columns: tuple[str, ...] = ()  # the columns an index or a constraint is on


def state(eng) -> dict[tuple[str, str, str], Part]:
    """Every table, column, index and constraint in the database, by kind, table and name."""
    query = """
        SELECT 'table', relname, '', 'table', oid::bigint, true, false, '{}'::text[] FROM pg_class WHERE relkind = 'r' AND relnamespace = 'public'::regnamespace
        UNION ALL SELECT 'column', c.relname, a.attname, format_type(a.atttypid, a.atttypmod) || CASE a.attidentity WHEN 'a' THEN ' GENERATED ALWAYS' ELSE '' END,
            a.attnum, NOT a.attnotnull, a.atthasdef OR a.attidentity <> '', '{}'
            FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
            WHERE c.relkind = 'r' AND c.relnamespace = 'public'::regnamespace AND a.attnum > 0 AND NOT a.attisdropped
        UNION ALL SELECT 'index', t.relname, i.relname, pg_get_indexdef(x.indexrelid), 0, NOT x.indisunique, false,
            (SELECT array_agg(pg_get_indexdef(x.indexrelid, n, true)) FROM generate_series(1, x.indnkeyatts) n)
            FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_class t ON t.oid = x.indrelid WHERE t.relnamespace = 'public'::regnamespace
        UNION ALL SELECT 'constraint', c.relname, k.conname, pg_get_constraintdef(k.oid), 0, false, false,
            ARRAY(SELECT attname::text FROM pg_attribute WHERE attrelid = k.conrelid AND attnum = ANY (k.conkey))
            FROM pg_constraint k JOIN pg_class c ON c.oid = k.conrelid
            WHERE k.connamespace = 'public'::regnamespace AND k.contype <> 'n'"""  # n: NOT NULL, read from the column
    with eng.connect() as conn:
        return {(kind, table, name): Part(what, id_, loose, default, tuple(columns or ()))
                for kind, table, name, what, id_, loose, default, columns in conn.execute(text(query))}


def breaks_the_previous_release(before: dict, after: dict) -> list[str]:
    """What a migration took away from, or newly demands of, the tables that existed before it. The database is compared,
    not the SQL, so it does not matter how a revision wrote it."""
    found = []
    for key, old in before.items():
        name = " ".join(filter(None, key))
        new = after.get(key)
        if new is None:
            found.append(f"{name} is gone (dropped or renamed)")
        elif new.what != old.what:
            found.append(f"{name} changed from {old.what} to {new.what}")
        elif new.id != old.id:
            found.append(f"{name} was dropped and made again, so what it held is gone")
        elif new.loose != old.loose:
            found.append(f"{name} may now be NULL, which the previous release never met" if new.loose else f"{name} is now NOT NULL")
        elif old.default and not (new.default or new.loose):
            found.append(f"{name} lost its default")

    def never_written(table: str, columns: tuple[str, ...]) -> bool:
        """The previous release leaves these columns NULL, which every CHECK and unique index accepts."""
        added = [after.get(("column", table, c)) for c in columns if ("column", table, c) not in before]
        return bool(columns) and len(added) == len(columns) and all(c and c.loose and not c.default for c in added)

    for key, new in after.items():
        kind, table, name = key
        if key in before or ("table", table, "") not in before:
            continue
        if kind == "column" and not (new.loose or new.default):
            found.append(f"{table}.{name}: a new NOT NULL column with no default")
        elif (kind == "constraint" and (new.what.startswith("FOREIGN KEY") or not never_written(table, new.columns))
              or kind == "index" and not new.loose and not never_written(table, new.columns)):
            found.append(f"{table}: a new restriction, {new.what}")
    return found


def forbidden_without_reason(eng) -> list[str]:
    """Run the revisions one at a time on an empty database; list the ones that take away, tighten or delete something
    without a SAFE_WITH_PREVIOUS_RELEASE saying why the previous release still runs on the result."""
    scripts = ScriptDirectory.from_config(migrations.alembic_config())
    found = []
    for revision in reversed(list(scripts.walk_revisions())):
        def upgrade(revision=revision):
            with eng.begin() as conn:
                command.upgrade(migrations.alembic_config(conn), revision.revision)

        before = state(eng)
        statements = sql_of(eng, upgrade)
        bad = breaks_the_previous_release(before, state(eng)) + [s.strip() for s in statements if CHANGES_ROWS.search(s)]
        if bad and not getattr(revision.module, "SAFE_WITH_PREVIOUS_RELEASE", ""):
            found.append(f"{revision.path}: {bad[0][:200]}")
    return found


def test_a_migration_that_removes_or_tightens_says_why_it_is_safe(scratch):
    unexplained = forbidden_without_reason(scratch)
    assert not unexplained, ("the previous release still runs on this database after a deploy and after a rollback, so a release only "
                             "adds. If this one must drop, rename, retype or tighten (a NOT NULL column without a default, a constraint, a unique "
                             "index on an existing table), add SAFE_WITH_PREVIOUS_RELEASE = \"why\" to the "
                             "revision:\n" + "\n".join(unexplained))


@pytest.mark.parametrize("statement", [
    "ALTER TABLE projects DROP COLUMN timezone",
    "DROP INDEX ix_projects_org_id",
    "ALTER TABLE projects RENAME COLUMN name TO title",
    "ALTER TABLE projects ALTER COLUMN name TYPE text",
    "ALTER TABLE projects ALTER COLUMN name SET DATA TYPE text",
    "ALTER TABLE projects ALTER COLUMN org_id SET NOT NULL",
    "ALTER TABLE projects ADD COLUMN region varchar(40) NOT NULL",
    "ALTER TABLE projects ADD COLUMN region varchar(40) NOT NULL, ADD COLUMN zone varchar(40)",
    "ALTER TABLE projects ADD CONSTRAINT projects_name_key UNIQUE (name)",
    "ALTER TABLE projects ADD CONSTRAINT projects_name_not_empty CHECK (name <> '')",
    "ALTER TABLE projects ADD CONSTRAINT projects_org_fk FOREIGN KEY (org_id) REFERENCES api_keys (key_hash)",
    "CREATE UNIQUE INDEX ux_projects_name ON projects (name)",
    "ALTER TABLE projects ADD UNIQUE (name)",
    "ALTER TABLE projects ADD CHECK (name <> '')",
    "ALTER TABLE projects ADD FOREIGN KEY (org_id) REFERENCES api_keys (key_hash)",
    "ALTER TABLE projects ADD COLUMN size text CHECK (size <> name)",
    "ALTER TABLE projects ADD COLUMN size text DEFAULT 'm' UNIQUE",
    "ALTER TABLE projects ADD COLUMN size text REFERENCES api_keys (key_hash)",
    "ALTER TABLE projects ALTER name TYPE text",
    "ALTER TABLE projects ALTER org_id SET NOT NULL",
    "DROP TABLE harvester_runs",
    "ALTER TABLE projects ALTER timezone DROP DEFAULT",
    "ALTER TABLE projects ALTER name DROP NOT NULL",
    "ALTER TABLE harvester_runs ALTER id DROP DEFAULT, ALTER id ADD GENERATED ALWAYS AS IDENTITY",
    "ALTER TABLE sme_notes DROP COLUMN author; ALTER TABLE sme_notes ADD COLUMN author varchar(80)",
    "DELETE FROM projects",
    "UPDATE projects SET settings = '{}'",
])
def test_the_guard_flags_what_it_is_meant_to(scratch, tmp_path, monkeypatch, statement):
    with_revision(tmp_path, monkeypatch, f'def upgrade():\n    from alembic import op\n    op.execute("{statement}")\n')
    assert len(forbidden_without_reason(scratch)) == 1


def test_the_guard_flags_a_table_made_again_under_its_old_name(scratch, tmp_path, monkeypatch):
    """Everything about it looks as before; its rows are gone."""
    with_revision(tmp_path, monkeypatch, """def upgrade():
    from alembic import op
    from app.models import Base
    op.drop_table("sme_notes")
    Base.metadata.tables["sme_notes"].create(op.get_bind())
""")
    [found] = forbidden_without_reason(scratch)
    assert "table sme_notes was dropped and made again" in found


@pytest.mark.parametrize("call", [
    'op.create_unique_constraint(None, "projects", ["name"])',
    'op.create_foreign_key(None, "projects", "api_keys", ["org_id"], ["key_hash"])',
    'op.alter_column("projects", "name", type_=sa.Text())',
    'op.add_column("projects", sa.Column("region", sa.String(40), nullable=False))',
])
def test_the_guard_flags_what_autogenerate_writes(scratch, tmp_path, monkeypatch, call):
    with_revision(tmp_path, monkeypatch, f"def upgrade():\n    import sqlalchemy as sa\n    from alembic import op\n    {call}\n")
    assert len(forbidden_without_reason(scratch)) == 1


@pytest.mark.parametrize("statements", [
    ["ALTER TABLE projects ADD COLUMN region varchar(40)"],
    ["ALTER TABLE projects ADD COLUMN region varchar(40) NOT NULL DEFAULT 'eu'"],
    ["ALTER TABLE projects ADD COLUMN region bigint GENERATED ALWAYS AS IDENTITY"],
    ["CREATE INDEX ix_projects_name ON projects (name)"],
    ["ALTER TABLE projects ADD COLUMN size text CHECK (size IN ('s', 'm'))"],  # what a new enum column is
    ["ALTER TABLE projects ADD COLUMN size text UNIQUE"],
    ["CREATE TABLE regions (id serial PRIMARY KEY, name varchar(40) NOT NULL, project_id integer NOT NULL)",
     "ALTER TABLE regions ADD CONSTRAINT regions_name_key UNIQUE (name)",
     "ALTER TABLE regions ADD CONSTRAINT regions_project_fk FOREIGN KEY (project_id) REFERENCES projects (id)",
     "CREATE UNIQUE INDEX ux_regions_project ON regions (project_id)"],
])
def test_the_guard_lets_additions_through(scratch, tmp_path, monkeypatch, statements):
    run = "".join(f'    op.execute("{statement}")\n' for statement in statements)
    with_revision(tmp_path, monkeypatch, f"def upgrade():\n    from alembic import op\n{run}")
    assert forbidden_without_reason(scratch) == []


@pytest.mark.parametrize("statement", [
    "ALTER TABLE projects DROP COLUMN timezone",
    "ALTER TABLE projects ADD COLUMN region varchar(40) NOT NULL",
    "CREATE UNIQUE INDEX ux_projects_name ON projects (name)",
])
def test_a_reason_in_the_revision_lets_it_through(scratch, tmp_path, monkeypatch, statement):
    with_revision(tmp_path, monkeypatch, 'SAFE_WITH_PREVIOUS_RELEASE = "nothing reads it"\n'
                                         f'def upgrade():\n    from alembic import op\n    op.execute("{statement}")\n')
    assert forbidden_without_reason(scratch) == []


def test_the_guard_flags_two_heads(tmp_path, monkeypatch):
    with_revision(tmp_path, monkeypatch, "def upgrade():\n    pass\n", name="20990101_second_a", revision="second_a")
    with_revision(tmp_path, monkeypatch, "def upgrade():\n    pass\n", name="20990101_second_b", revision="second_b", copy=False)
    assert len(ScriptDirectory.from_config(migrations.alembic_config()).get_heads()) == 2


def with_revision(tmp_path, monkeypatch, body: str, *, name="20990101_second", revision="second", copy=True) -> None:
    """Point the migrations at a copy of the real ones with one more revision after the baseline."""
    dest = tmp_path / "migrations"
    if copy:
        shutil.copytree(migrations.SCRIPTS, dest, ignore=shutil.ignore_patterns("__pycache__"))
        monkeypatch.setattr(migrations, "SCRIPTS", dest)
    (dest / "versions" / f"{name}.py").write_text(f'revision = "{revision}"\ndown_revision = "{HEAD}"\n{body}')


# what an operator sees


def test_an_empty_database_is_built_and_stamped(scratch):
    migrations.migrate(scratch)
    assert version(scratch) == [HEAD]
    assert set(inspect(scratch).get_table_names()) == set(Base.metadata.tables) | BOOKKEEPING | PROCRASTINATE
    assert changes(sql_of(scratch, lambda: migrations.migrate(scratch))) == []  # the next start does nothing


def test_a_database_main_built_is_left_exactly_as_it_is(scratch):
    """The first deploy on production: complete tables and rows, no alembic_version. The baseline finds nothing to do."""
    complete_database_of_main(scratch)
    before = state(scratch)

    def baseline():
        with scratch.begin() as conn:
            command.upgrade(migrations.alembic_config(conn), BASELINE)

    assert changes(sql_of(scratch, baseline)) == []
    assert {k: v for k, v in state(scratch).items() if k[1] not in BOOKKEEPING} == before
    migrations.migrate(scratch)
    assert version(scratch) == [HEAD]
    with scratch.connect() as conn:
        assert conn.execute(text("SELECT name FROM projects")).scalars().all() == ["Default project"]


def test_the_token_indexes_cover_tokens_stored_before_them(scratch):
    """Nothing is copied or backfilled: the indexes are built over the rows the database already has."""
    complete_database_of_main(scratch)
    with scratch.begin() as conn:
        conn.execute(text("""INSERT INTO agents (project_id, name, description, language, provider, provider_config, loop_jobs, created_at, updated_at)
            VALUES (1, 'bolna', '', 'en', 'bolna', '{"agent_id": "b-1", "webhook_token": "old-token"}', '{}', now(), now()),
                   (1, 'vapi', '', 'en', 'vapi', '{"webhook_token": "old-token"}', '{}', now(), now())"""))
        conn.execute(text("""INSERT INTO credentials (project_id, provider, name, secret_enc, hint, meta, source, created_at)
            VALUES (1, 'elevenlabs_webhook', 'default', '', '', '{"token": "old-el-token"}', 'ui', now()),
                   (1, 'vapi', 'default', '', '', '{"token": "old-el-token"}', 'ui', now())"""))
    migrations.migrate(scratch)
    find = {"agents": "SELECT id FROM agents WHERE provider = 'bolna' AND (provider_config ->> 'webhook_token') = 'old-token'",
            "credentials": "SELECT id FROM credentials WHERE provider = 'elevenlabs_webhook' AND (meta ->> 'token') = 'old-el-token'"}
    with scratch.begin() as conn:
        conn.execute(text("SET LOCAL enable_seqscan = off"))  # only an index can answer
        for table, sql in find.items():
            assert "_webhook_token" in "\n".join(conn.execute(text("EXPLAIN " + sql)).scalars()), table
            assert len(conn.execute(text(sql)).scalars().all()) == 1, table


def test_existing_projects_get_india_time_when_the_column_is_added(scratch):
    """A project made before the time zone column existed reads Asia/Kolkata, not NULL (the column's database default)."""
    complete_database_of_main(scratch)
    with scratch.begin() as conn:
        conn.execute(text("ALTER TABLE projects DROP COLUMN timezone"))
    migrations.migrate(scratch)
    with scratch.connect() as conn:
        assert conn.execute(text("SELECT timezone FROM projects")).scalars().all() == ["Asia/Kolkata"]


def test_keys_that_exist_become_admin_keys_and_later_ones_default_to_ingest(scratch):
    """What a key could do until now, it still can. A row the previous release writes (it names no scope) gets the smaller right."""
    insert = "INSERT INTO api_keys (project_id, name, prefix, key_hash, created_at) VALUES (1, :n, 'cb_x', :n, now())"
    with scratch.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), "45718c42191f")
        conn.execute(text("INSERT INTO projects (name, settings, created_at) VALUES ('p', '{}', now())"))
        conn.execute(text(insert), [{"n": "old 1"}, {"n": "old 2"}])
    migrations.migrate(scratch)
    with scratch.begin() as conn:
        conn.execute(text(insert), {"n": "new"})
        assert dict(conn.execute(text("SELECT name, scope FROM api_keys")).all()) == {"old 1": "admin", "old 2": "admin", "new": "ingest"}
    with pytest.raises(IntegrityError, match="ck_api_keys_scope"), scratch.begin() as conn:
        conn.execute(text("UPDATE api_keys SET scope = 'root'"))


def test_a_database_that_is_behind_is_brought_up_to_date(scratch):
    """Releases behind, as the startup code handled them: missing tables, columns and indexes are added. A column that
    cannot be NOT NULL on existing rows (no default to give them) comes back nullable, as it always did."""
    complete_database_of_main(scratch)
    with scratch.begin() as conn:
        conn.execute(text("DROP TABLE insight_items, insight_maps, insight_facets"))
        conn.execute(text("ALTER TABLE agent_versions DROP COLUMN first_message"))
        conn.execute(text("ALTER TABLE projects DROP COLUMN name"))
        conn.execute(text("DROP INDEX ix_spans_project_agent_start"))
    migrations.migrate(scratch)
    insp = inspect(scratch)
    assert {"insight_facets", "insight_items", "insight_maps"} <= set(insp.get_table_names())
    assert "first_message" in {c["name"] for c in insp.get_columns("agent_versions")}
    assert "ix_spans_project_agent_start" in {i["name"] for i in insp.get_indexes("spans")}
    assert {c["name"]: c["nullable"] for c in insp.get_columns("projects")}["name"] is True
    with scratch.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM projects")).scalar() == 1


def test_adding_a_column_waits_at_most_5_seconds_for_its_lock(scratch):
    """ALTER TABLE takes an exclusive lock; behind a long query it would queue every request on that table. The
    migration sets lock_timeout for its own transaction before it changes anything, so it fails fast instead."""
    complete_database_of_main(scratch)
    with scratch.begin() as conn:
        conn.execute(text("ALTER TABLE projects DROP COLUMN timezone"))
    seen = sql_of(scratch, lambda: migrations.migrate(scratch))
    alter = next(i for i, s in enumerate(seen) if "ADD COLUMN" in s and "timezone" in s)
    assert any("lock_timeout" in s and "5s" in s and "LOCAL" in s.upper() for s in seen[:alter])
    with scratch.connect() as conn:  # scoped to that transaction: a later connection has the server's default
        assert conn.execute(text("SHOW lock_timeout")).scalar() in ("0", "0ms")


def test_a_database_at_a_revision_this_release_does_not_know_is_left_alone(scratch, caplog):
    """A rollback runs the older release on a database a newer one migrated. Releases only add, so it runs as it is."""
    migrations.migrate(scratch)
    with scratch.begin() as conn:
        conn.execute(text("UPDATE alembic_version SET version_num = '20991231_from_a_newer_release'"))
    before = state(scratch)
    with caplog.at_level(logging.WARNING, logger="app.migrate"):
        seen = sql_of(scratch, lambda: migrations.migrate(scratch))
    assert "20991231_from_a_newer_release" in caplog.text and "does not know" in caplog.text
    assert changes(seen) == []
    assert state(scratch) == before
    assert version(scratch) == ["20991231_from_a_newer_release"]


def release_with(tmp_path, monkeypatch, name: str, statement: str) -> None:
    """The code is now a release that has the real migrations and one of its own."""
    monkeypatch.setattr(migrations, "SCRIPTS", REAL_SCRIPTS)
    with_revision(tmp_path / name, monkeypatch, 'SAFE_WITH_PREVIOUS_RELEASE = "test"\n'
                  f'def upgrade():\n    from alembic import op\n    op.execute("{statement}")\n', name=f"20990101_{name}", revision=name)


@pytest.mark.parametrize("own", [
    "ALTER TABLE projects ADD COLUMN region varchar(40)",
    "ALTER TABLE projects ALTER name TYPE varchar(4000)",  # no table or column is missing, and long names would still fail
])
def test_a_release_whose_own_migration_would_be_skipped_stops(scratch, tmp_path, monkeypatch, own):
    """Release B is reverted together with its migration. Release C, built without B, brings another. C does not know the
    database's revision, so it cannot run its own; starting without it would fail while the health check says ok."""
    release_with(tmp_path, monkeypatch, "release_b", "ALTER TABLE projects ADD COLUMN from_release_b text")
    migrations.migrate(scratch)
    before = state(scratch)
    release_with(tmp_path, monkeypatch, "release_c", own)
    with pytest.raises(RuntimeError, match="at revision release_b, .* own release_c cannot run"):
        migrations.migrate(scratch)
    assert state(scratch) == before and version(scratch) == ["release_b"]


@pytest.mark.parametrize("newer", [False, True], ids=["nothing newer", "one more to run"])
def test_a_migration_put_in_front_of_one_that_ran_is_not_skipped_silently(scratch, tmp_path, monkeypatch, newer):
    """`mine` ran on a developer's database. Main then gained `theirs`, and `mine` was given it as its parent, as db.md says.
    The database is at a revision this code knows, so Alembic would never go back for `theirs`."""
    release_with(tmp_path, monkeypatch, "mine", "ALTER TABLE projects ADD COLUMN mine text")
    migrations.migrate(scratch)
    before = state(scratch)
    versions = migrations.SCRIPTS / "versions"
    mine = (versions / "20990101_mine.py").read_text()
    (versions / "20990101_theirs.py").write_text(mine.replace('"mine"', '"theirs"').replace("COLUMN mine", "COLUMN theirs"))
    (versions / "20990101_mine.py").write_text(mine.replace(f'down_revision = "{HEAD}"', 'down_revision = "theirs"'))
    if newer:
        (versions / "20990102_newer.py").write_text(mine.replace('"mine"', '"newer"').replace(f'"{HEAD}"', '"mine"').replace("COLUMN mine", "COLUMN newer"))
    with pytest.raises(RuntimeError, match="theirs never ran"):
        migrations.migrate(scratch)
    assert state(scratch) == before and version(scratch) == ["mine"]


def test_the_previous_release_starts_after_a_drop_it_can_live_with(scratch, tmp_path, monkeypatch, caplog):
    """The newer release dropped a column nothing uses any more, then turned out unhealthy. The one before it still names the
    column in its models, and has to come back."""
    release_with(tmp_path, monkeypatch, "drops", "ALTER TABLE sme_notes DROP COLUMN author")
    migrations.migrate(scratch)
    monkeypatch.setattr(migrations, "SCRIPTS", REAL_SCRIPTS)
    migrations.migrate(scratch)
    assert "does not know" in caplog.text and version(scratch) == ["drops"]
    assert "may still use: sme_notes.author" in caplog.text


def test_a_failed_migration_changes_nothing(scratch, tmp_path, monkeypatch):
    """One transaction for the whole run: a revision that fails undoes the ones before it, and the database stays at the
    revision it was at, in the schema it had."""
    real = migrations.SCRIPTS
    with_revision(tmp_path, monkeypatch, 'def upgrade():\n    from alembic import op\n    op.execute("CREATE TABLE half_done (id int)")\n    raise RuntimeError("boom")\n')
    broken = migrations.SCRIPTS
    with pytest.raises(RuntimeError, match="boom"):
        migrations.migrate(scratch)  # from empty: the baseline ran first, then the failing revision
    assert inspect(scratch).get_table_names() == []
    monkeypatch.setattr(migrations, "SCRIPTS", real)
    migrations.migrate(scratch)
    before = state(scratch)
    monkeypatch.setattr(migrations, "SCRIPTS", broken)
    with pytest.raises(RuntimeError, match="boom"):
        migrations.migrate(scratch)  # from the baseline: only the failing revision ran
    assert state(scratch) == before and "half_done" not in inspect(scratch).get_table_names()
    assert version(scratch) == [HEAD]


def test_two_starts_at_once_both_succeed(scratch):
    """The advisory lock queues the second start, which then finds nothing left to do."""
    complete_database_of_main(scratch)
    with scratch.begin() as conn:
        conn.execute(text("ALTER TABLE projects DROP COLUMN timezone"))
    errors: list[BaseException] = []
    go = threading.Barrier(4)

    def start():
        try:
            go.wait()
            migrations.migrate(scratch)
        except BaseException as e:  # noqa: BLE001 - reported below
            errors.append(e)

    threads = [threading.Thread(target=start) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert "timezone" in {c["name"] for c in inspect(scratch).get_columns("projects")}
    assert version(scratch) == [HEAD]


def test_a_start_waits_for_a_migration_longer_than_the_lock_timeout(scratch, caplog, monkeypatch):
    """lock_timeout counts for the advisory lock too when it is set first: a container restarting during a long migration failed.
    It says that it is waiting, or a release that hangs on it shows an empty log."""
    caplog.set_level("INFO", logger="app.migrate")
    monkeypatch.setattr(migrations, "LOCK_TIMEOUT", "300ms")  # 5 s in production: the wait below only has to outlast it
    with scratch.connect() as first:
        first.execute(text(f"SELECT pg_advisory_lock({migrations.LOCK_KEY})"))
        second = threading.Thread(target=migrations.migrate, args=(scratch,))
        second.start()
        second.join(1)
        waiting = second.is_alive()
        assert "waiting for another start" in caplog.text
        first.execute(text(f"SELECT pg_advisory_unlock({migrations.LOCK_KEY})"))
    second.join()
    assert waiting and version(scratch) == [HEAD]


def test_better_auth_tables_are_never_touched_or_reported(scratch):
    """The auth server's tables share the database. Migrating leaves them alone, and the model check does not list them."""
    with scratch.begin() as conn:
        conn.execute(text('CREATE TABLE "user" (id text PRIMARY KEY, email text NOT NULL, "emailVerified" boolean)'))
        conn.execute(text('CREATE TABLE session (id text PRIMARY KEY, "userId" text REFERENCES "user" (id), token text)'))
        conn.execute(text("INSERT INTO \"user\" VALUES ('u1', 'a@example.test', true)"))
    migrations.migrate(scratch)
    insp = inspect(scratch)
    assert [c["name"] for c in insp.get_columns("user")] == ["id", "email", "emailVerified"]
    with scratch.begin() as conn:
        command.check(migrations.alembic_config(conn))
        assert conn.execute(text('SELECT email FROM "user"')).scalars().all() == ["a@example.test"]


# the revision that adds the enum CHECK constraints (backend/app/enums.py)

BEFORE_ENUMS = "bfcdb3c4feff"
ADD_PROJECT = "INSERT INTO projects (name, settings, timezone, created_at) VALUES ('p', '{}', 'UTC', now())"


def memory_row(applies_to: str, text_: str) -> str:
    return (f"INSERT INTO memories (project_id, text, applies_to, note_ids, enabled, batch, created_at) VALUES (1, '{text_}', '{applies_to}', '[]', true, 1, now())")


def database_before_enums(eng, *statements: str) -> None:
    with eng.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), BEFORE_ENUMS)
        for statement in statements:
            conn.execute(text(statement))


def rows_of(eng) -> list[str]:
    with eng.connect() as conn:
        return [r[0] for r in conn.execute(text("SELECT m::text FROM memories m ORDER BY id"))]


def test_a_stray_value_stops_the_enum_migration_with_one_message_and_changes_nothing(scratch):
    database_before_enums(scratch, ADD_PROJECT, memory_row("everyone", "a"), memory_row("everyone", "b"), memory_row("both", "c"),
                         "INSERT INTO harvester_runs (project_id, industry, status, stage, log, error, intents, stats, created_at) "
                         "VALUES (1, 'x', 'paused', '', '', '', '[]', '{}', now())")
    before = (state(scratch), rows_of(scratch))
    with pytest.raises(RuntimeError) as stopped:
        migrations.migrate(scratch)
    message = str(stopped.value)
    assert message.count("cannot add the CHECK constraints") == 1
    assert "memories.applies_to = 'everyone' in 2 rows" in message and "harvester_runs.status = 'paused' in 1 row" in message
    assert version(scratch) == [BEFORE_ENUMS] and constraints(scratch) == {} and (state(scratch), rows_of(scratch)) == before


def test_the_enum_migration_adds_every_constraint_and_changes_no_row(scratch):
    database_before_enums(scratch, ADD_PROJECT, memory_row("both", "a"), memory_row("judge", "b"))
    before = rows_of(scratch)
    migrations.migrate(scratch)
    assert version(scratch) == [HEAD] and rows_of(scratch) == before
    assert constraints(scratch)["ck_memories_applies_to"] == {"judge", "agent", "both"} and len(constraints(scratch)) > 20
