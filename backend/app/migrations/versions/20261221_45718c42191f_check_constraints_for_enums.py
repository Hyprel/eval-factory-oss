# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""a CHECK constraint on every column that holds a fixed set of values (backend/app/enums.py)

The database now refuses a value that is not in the column's set. The check is in two steps and nothing changes unless
both pass: first the revision counts, per column, the rows that hold something else, and if there are any it stops with
one message naming each table, column, value and count (the transaction rolls back and the release before this one keeps
serving); then it adds the constraints, one ALTER TABLE per table. NULL always passes a CHECK, and the empty string
is a member only where the code writes one (alert_rules.last_status).

CHECKS is a frozen copy of the enums at this release: it never imports enums.py, and a later change to a set is a new
revision (tests/test_enums.py fails when a set and its constraint differ).

Revision ID: 45718c42191f
Revises: bfcdb3c4feff
"""
import sqlalchemy as sa
from alembic import op

revision = "45718c42191f"
down_revision = "bfcdb3c4feff"

SAFE_WITH_PREVIOUS_RELEASE = (
    "adding a CHECK only refuses values the release before this one never writes. Its code was read for every value it "
    "stores in these columns, and its whole test suite passes on a database that has these constraints (one test set an "
    "issue to 'closed', which no code does; it was changed). The demo data fits, and production held no value outside the "
    "sets when it was read on 2026-12-21. No row is changed, NULL passes, and a database that holds a stray value stops "
    "the migration before anything changes."
)

CHECKS: dict[str, dict[str, tuple[str, ...]]] = {
    "activity": {
        "kind": ("action", "job", "log"),
        "level": ("info", "warning", "error"),
        "status": ("ok", "refused", "error"),
    },
    "agent_versions": {
        "status": ("draft", "live", "retired", "set_aside"),
        "source": ("manual", "fix"),
    },
    "alert_rules": {
        "last_status": ("", "ok", "breached", "no_data", "metric_off"),
    },
    "call_logs": {
        "status": ("transcribing", "received", "evaluating", "completed", "failed", "stored"),
        "environment": ("production", "uat", "simulation"),
    },
    "credentials": {
        "source": ("ui", "env"),
    },
    "harvester_runs": {
        "status": ("running", "completed", "failed", "stopped"),
    },
    "insight_facets": {
        "kind": ("builtin", "custom"),
    },
    "insight_items": {
        "fit": ("fit", "loose", "none"),
    },
    "issues": {
        "kind": ("business", "technical"),
        "status": ("open", "fixed", "verified", "escalated", "resolved"),
        "reopened_by": ("prompt",),
    },
    "memories": {
        "applies_to": ("judge", "agent", "both"),
    },
    "metrics": {
        "type": ("llm_judge", "custom_code", "deepeval"),
        "eval_type": ("binary", "score", "numeric", "enum"),
        "trigger": ("always", "automatic", "custom", "code"),
    },
    "scores": {
        "metric_type": ("llm_judge", "custom_code", "deepeval", "sme"),
        "eval_type": ("binary", "score", "numeric", "enum"),
        "status": ("ok", "not_applicable", "error"),
    },
    "sim_runs": {
        "environment": ("production", "uat"),
        "purpose": ("manual", "uat", "confirm"),
        "status": ("queued", "calling", "importing", "scoring", "done", "failed"),
    },
    "spans": {
        "status": ("ok", "error", "unset"),
    },
}


def upgrade() -> None:
    conn = op.get_bind()
    stray: dict[tuple[str, str, str], int] = {}
    for table, columns in CHECKS.items():  # one pass over each table
        names = ", ".join(f'"{c}"' for c in columns)
        for *values, rows in conn.execute(sa.text(f'SELECT {names}, count(*) FROM "{table}" GROUP BY {names}')):
            for column, value in zip(columns, values):
                if value is not None and value not in columns[column]:
                    stray[(table, column, value)] = stray.get((table, column, value), 0) + rows
    if stray:
        found = "; ".join(f"{t}.{c} = {v!r} in {n} row{'s' if n != 1 else ''}" for (t, c, v), n in sorted(stray.items()))
        raise RuntimeError(
            f"cannot add the CHECK constraints, so nothing was changed: {found}. Correct those rows, then migrate again. If a "
            "value is right, it was missed: before any database has run this revision, add it to its enum and to CHECKS here."
        )
    for table, columns in CHECKS.items():
        checks = ", ".join(
            f'ADD CONSTRAINT "ck_{table}_{c}" CHECK ("{c}" IN ({", ".join(repr(v) for v in values)}))' for c, values in columns.items()
        )
        op.execute(f'ALTER TABLE "{table}" {checks}')
