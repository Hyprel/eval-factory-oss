# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A column that holds one of a fixed set of values is an enum in the code and a CHECK constraint in the database
(backend/app/enums.py, docs/backend/app/db.md "A column with a fixed set of values"). Four guards, then what the type does:

- a String column is either an `EnumString` or declared free text / an open set in `NOT_AN_ENUM`;
- the CHECK constraint in a migrated database holds exactly the enum's members (Alembic does not compare CHECKs);
- no code writes a raw string where an enum column's value goes (the finder is tests/enum_literals.py; basedpyright
  reports the typed uses in CI: a typo in a comparison, a str given to an enum-typed parameter or attribute);
- a value outside the set is refused by the type before the statement is sent, and by the database if it gets there.
"""
import json
import logging
import re
from pathlib import Path

import app.insights_models  # noqa: F401  (registers the Insights tables)
import app.tracker_models  # noqa: F401  (registers the repository and ticket tables)
import enum_literals
import pytest
from app import migrate as migrations
from app.db import Base
from app.enums import NOT_AN_ENUM, CallEnvironment, EnumString, IssueStatus, ScoreStatus
from app.models import CallLog, Issue
from sqlalchemy import String, Text, event, insert, select, text, update
from sqlalchemy.exc import IntegrityError, StatementError
from sqlalchemy.orm import Session
from test_migrations import constraints, scratch  # noqa: F401  (scratch: an empty database of its own, dropped afterwards)

ROOT = Path(__file__).resolve().parent.parent
HOW_TO = 'docs/backend/app/db.md, "A column with a fixed set of values"'


def columns_of(kind) -> dict[str, object]:
    return {f"{t.name}.{c.name}": c for t in Base.metadata.tables.values() for c in t.columns if kind(c.type)}


# a. every String column says what it holds


def test_every_string_column_is_an_enum_or_says_why_it_is_not():
    plain = set(columns_of(lambda t: type(t) is String))
    undeclared = sorted(plain - NOT_AN_ENUM.keys())
    assert not undeclared, (
        f"{', '.join(undeclared)}: a String column that is not an EnumString and not in NOT_AN_ENUM (backend/app/enums.py). "
        "If it holds one of a fixed set of values, make it EnumString(<Enum>, <length>) with the enum in enums.py and add a "
        f"revision with its CHECK ({HOW_TO}). If it is free text, or a set that customers or providers can extend, add it to "
        "NOT_AN_ENUM with why."
    )
    stale = sorted(NOT_AN_ENUM.keys() - plain)
    assert not stale, f"NOT_AN_ENUM names {', '.join(stale)}, which is no longer a String column (renamed, removed or now an enum): delete the entry."


def test_a_text_column_is_not_a_status_in_disguise():
    """Text is for prose and is not listed in NOT_AN_ENUM. A name like these says the column holds one of a fixed set."""
    fixed = re.compile(r"(^|_)(status|state|kind|type|source|level|mode|purpose|environment|role|stage|trigger|fit)$")
    found = [name for name in columns_of(lambda t: type(t) is Text) if fixed.search(name.split(".")[1])]
    assert not found, f"{', '.join(found)}: make it an EnumString, or a String listed in NOT_AN_ENUM with why ({HOW_TO})."


# b. the constraint is the enum


def test_each_enum_column_has_a_check_constraint_holding_exactly_its_members(scratch):  # noqa: F811
    migrations.migrate(scratch)
    found = constraints(scratch)
    wrong = []
    for name, col in columns_of(lambda t: isinstance(t, EnumString)).items():
        table, column = name.split(".")
        members = {m.value for m in col.type.enum}  # type: ignore[attr-defined]
        allowed = found.pop(f"ck_{table}_{column}", None)
        if allowed is None:
            wrong.append(f"{name}: no CHECK constraint ck_{table}_{column}")
        elif allowed != members:
            wrong.append(f"{name}: the database allows {sorted(allowed)}, {col.type.enum.__name__} has {sorted(members)}")  # type: ignore[attr-defined]
    wrong += [f"{name}: a CHECK for a column that is not an EnumString" for name, allowed in found.items() if allowed - {""}]  # a range or non-empty check holds no set of values
    assert not wrong, ("an enum and its CHECK constraint disagree. A member added or removed needs a revision that replaces the "
                       f"constraint ({HOW_TO}):\n" + "\n".join(wrong))


# c. no raw literal where a member goes

# `x.status == "running"` where x is not a model row but has a column's name and a value of its enum. Receiver and attribute
# as the code spells them, with the file: a new one needs a reason.
NOT_A_COLUMN = {
    ("backend/app/insights.py", "job", "status"): "the in-memory state of one Insights run (running | done | failed)",
    ("backend/app/insights.py", "running", "status"): "the same state, read from the table of runs in progress",
    ("backend/app/routers/insights.py", "job", "status"): "the same state, on the Insights page",
    ("scripts/insights_backfill.py", "job", "status"): "the same state, in the backfill script",
    ("backend/app/evalcore/schema.py", "s", "status"): "a ToolResult step's own status; evalcore imports nothing from the app",
    ("backend/app/eval/record.py", "step", "status"): "the same ToolResult step, read for the judge's prompt",
}


def test_no_raw_string_is_compared_with_assigned_to_or_passed_for_an_enum_column():
    files = [p for d in ("backend/app", "scripts") for p in (ROOT / d).rglob("*.py") if p.name != "enums.py" and "migrations" not in p.parts]
    found = [v for v in enum_literals.find(files, ROOT) if (v.path, v.receiver, v.attr) not in NOT_A_COLUMN]
    assert not found, "write the enum member, not its string (backend/app/enums.py):\n" + "\n".join(v.message() for v in found)


FINDER_CASES = [
    ('Issue.status == "open"', 'raw \'open\' for IssueStatus (status): write IssueStatus.OPEN'),
    ('select(Issue).where(Issue.status.in_(("open", "fixed")))', "write IssueStatus.OPEN"),
    ('Issue(status="escalated")', "write IssueStatus.ESCALATED"),
    ('update(Issue).values(status="resolved")', "write IssueStatus.RESOLVED"),
    ('issue.status = "verified"', "write IssueStatus.VERIFIED"),
    ('call.status != "stored"', "write CallStatus.STORED"),
    ('Issue.status == "opne"', "'opne' is not a value of IssueStatus"),
    ('Score.metric_type == "sme"', "write ScoreMetricType.SME"),
    ('issue.status, issue.reopened = "open", 1', "or IssueStatus.OPEN"),  # eval_runs.status can be "open" too
    ('call.status, call.error = ("failed", e) if e else ("received", "")', "write CallStatus.RECEIVED"),
]


@pytest.mark.parametrize(("code", "message"), FINDER_CASES)
def test_the_finder_names_the_member_to_use(code, message):
    found = enum_literals.find_source(code, "x.py")
    assert found and any(message in v.message() for v in found)


@pytest.mark.parametrize("code", [
    'Issue.status == IssueStatus.OPEN',
    'Issue.status == status',
    'call.source == "elevenlabs"',        # an open set, not an enum
    'job["status"] == "running"',         # a dict, not a column
    'resp.status == "weird"',             # a name that only looks like a column's, with no value of its enum
    'Issue.title == "open"',              # another column of the same table
])
def test_the_finder_leaves_alone_what_is_not_an_enum_column_value(code):
    assert enum_literals.find_source(code, "x.py") == []


def test_every_library_and_starter_metric_uses_declared_values():
    """The library files are plain dicts (`"type": "llm_judge"`), which no type checker follows; a typo there would only show when
    someone adds that metric."""
    from app.enums import EvalType, MetricType, Trigger
    from app.eval import builtin, library

    wrong = []
    for spec in [*library.library(), *builtin.STARTER_METRICS]:
        for key, enum in (("type", MetricType), ("eval_type", EvalType), ("trigger", Trigger)):
            if spec.get(key) is not None and spec[key] not in set(enum):
                wrong.append(f"{spec.get('builtin_key') or spec.get('slug')}: {key} {spec[key]!r} is not a value of {enum.__name__}")
    assert not wrong, "\n".join(wrong)


# d. what the type does


def test_a_member_is_the_string_it_names():
    """Why nothing that reads a status needs to change: JSON, f-strings, sorting, dict keys and sets see "open"."""
    s = IssueStatus.OPEN
    assert json.dumps({"status": s, s: s}) == '{"status": "open", "open": "open"}'
    assert f"{s}" == str(s) == "%s" % s == "open"
    assert {"open": 1}[s] == 1 and {s: 1}["open"] == 1 and s in {"open"} and "open" in {s}
    assert sorted([ScoreStatus.OK, "a", ScoreStatus.ERROR]) == ["a", "error", "ok"]
    assert "not_applicable" == ScoreStatus.NOT_APPLICABLE and {"not_applicable": 1}[ScoreStatus.NOT_APPLICABLE] == 1


def test_a_value_outside_the_set_is_refused_before_the_statement_is_sent(scratch):  # noqa: F811
    migrations.migrate(scratch)
    sent: list[str] = []
    event.listen(scratch, "before_cursor_execute", lambda conn, cursor, statement, *a: sent.append(statement))
    with Session(scratch) as db:
        db.add(Issue(project_id=1, agent_id=1, title="t", cause="c", status="opne"))
        with pytest.raises(StatementError, match="'opne' is not a valid IssueStatus"):
            db.flush()
        db.rollback()
        for bad in (insert(Issue).values(status="opne"), update(Issue).values(status="opne")):
            with pytest.raises(StatementError, match="not a valid IssueStatus"):
                db.execute(bad)
            db.rollback()
    assert not [s for s in sent if "issues" in s.lower() and s.lstrip().upper().startswith(("INSERT", "UPDATE"))], sent


def test_the_database_refuses_a_value_outside_the_set_that_reaches_it(scratch):  # noqa: F811
    migrations.migrate(scratch)
    with scratch.begin() as conn:
        conn.execute(text("INSERT INTO projects (name, settings, timezone, created_at) VALUES ('p', '{}', 'UTC', now())"))
    with pytest.raises(IntegrityError, match="ck_call_logs_status"), scratch.begin() as conn:
        conn.execute(text(
            "INSERT INTO call_logs (project_id, source, external_id, status, unscored, transcript, duration_s, ended_reason, recording_url, "
            "recording_path, customer_number, latency, metadata, dynamic_variables, error, created_at, started_at, started_at_source) "
            "VALUES (1, 'api', 'x', 'compleet', 0, '[]', 0, '', '', '', '', '{}', '{}', '{}', '', now(), now(), 'received')"))


def test_reading_a_value_the_code_does_not_know_does_not_raise_and_is_logged_once(scratch, caplog):  # noqa: F811
    """After a rollback this release meets what a newer one wrote: one unknown status must not break a list page."""
    migrations.migrate(scratch)
    with scratch.begin() as conn:
        conn.execute(text("ALTER TABLE call_logs DROP CONSTRAINT ck_call_logs_environment"))  # what a newer release's wider set looks like
        conn.execute(text("INSERT INTO projects (name, settings, timezone, created_at) VALUES ('p', '{}', 'UTC', now())"))
        for n in (1, 2):
            conn.execute(text(
                "INSERT INTO call_logs (project_id, source, external_id, status, unscored, transcript, duration_s, ended_reason, recording_url, "
                f"recording_path, customer_number, latency, metadata, dynamic_variables, error, environment, created_at, started_at, started_at_source) VALUES (1, 'api', 'n{n}', 'received', 0, "
                "'[]', 0, '', '', '', '', '{}', '{}', '{}', '', 'from_a_newer_release', now(), now(), 'received')"))
    caplog.set_level(logging.WARNING, logger="app.enums")
    with Session(scratch) as db:
        envs = [c.environment for c in db.scalars(select(CallLog).order_by(CallLog.id))]
        assert envs == ["from_a_newer_release"] * 2 and not isinstance(envs[0], CallEnvironment)
        assert db.scalars(select(CallLog).where(CallLog.environment == "from_a_newer_release")).all()  # and it can be filtered on
    assert [r.getMessage() for r in caplog.records].count("CallEnvironment has no member 'from_a_newer_release' (a newer release wrote it); reading it as plain text") == 1


def test_a_value_a_newer_release_wrote_can_be_saved_again_and_copied(scratch):  # noqa: F811
    """After a rollback: scoring copies a metric's type to the score, and duplicating a metric copies it to the new one."""
    migrations.migrate(scratch)
    with scratch.begin() as conn:
        conn.execute(text("ALTER TABLE issues DROP CONSTRAINT ck_issues_status"))  # what a newer release's wider set looks like
        conn.execute(text("INSERT INTO projects (name, settings, timezone, created_at) VALUES ('p', '{}', 'UTC', now())"))
        conn.execute(text("INSERT INTO agents (project_id, name, description, language, provider, provider_config, loop_jobs, created_at, updated_at) "
                          "VALUES (1, 'a', '', 'en', 'mock', '{}', '{}', now(), now())"))
    with Session(scratch) as db:
        db.add(Issue(project_id=1, agent_id=1, title="t", cause="c"))
        db.commit()
        db.execute(text("UPDATE issues SET status = 'from_a_newer_release'"))
        db.commit()
        old = db.scalars(select(Issue)).one()
        db.add(Issue(project_id=1, agent_id=1, title="copy", cause="c2", status=old.as_dict()["status"]))
        db.commit()
        assert [i.status for i in db.scalars(select(Issue))] == ["from_a_newer_release"] * 2
        old.status = "typo"
        with pytest.raises(StatementError, match="'typo' is not a valid IssueStatus"):
            db.flush()


def test_a_filter_on_a_value_that_is_not_a_member_finds_nothing_and_does_not_raise(scratch):  # noqa: F811
    """?status=anything on a list endpoint answered with an empty list before and still does."""
    migrations.migrate(scratch)
    with Session(scratch) as db:
        assert db.scalars(select(Issue).where(Issue.status == "no_such_status")).all() == []
        assert db.scalars(select(Issue).where(Issue.status.in_(("no_such_status", IssueStatus.OPEN)))).all() == []
