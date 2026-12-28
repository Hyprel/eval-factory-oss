# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Revision c3f1a0b2d405: labels and evidence of the previous release, with the odd rows it left, in their own tables."""
import json
import logging
import time
from datetime import datetime, timedelta, timezone

import pytest
from alembic import command
from app import migrate as migrations
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from test_migrations import scratch  # noqa: F401  a database of its own

BEFORE, REVISION = "c3f1a0b2d402", "c3f1a0b2d405"
T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


def to(eng, revision):
    with eng.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), revision)


@pytest.fixture()
def old(scratch):  # noqa: F811
    """A database at the previous revision: projects 1 and 2, one agent and one metric (at version 3) each, five conversations
    in project 1 and one, number 6, in project 2."""
    to(scratch, BEFORE)
    with scratch.begin() as conn:
        for p in (1, 2):
            conn.execute(text("INSERT INTO projects (name, settings, created_at) VALUES (:n, '{}', now())"), {"n": f"p{p}"})
            conn.execute(text("INSERT INTO agents (project_id, name, description, language, provider, provider_config, loop_jobs, created_at, updated_at) "
                              "VALUES (:p, 'a', '', 'en', 'custom', '{}', '{}', now(), now())"), {"p": p})
            insert(conn, "metrics", project_id=p, name="m", slug="m", version=3)
        for n in range(1, 7):
            insert(conn, "call_logs", project_id=2 if n == 6 else 1, external_id=f"c{n}", source="api", started_at=T0, started_at_source="received")
    return scratch


def insert(conn, table, **values):
    """One row; columns that must have a value and have no default get an empty one."""
    columns = conn.execute(text("SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = 'public' AND table_name = :t "
                                "AND is_nullable = 'NO' AND column_default IS NULL AND is_identity = 'NO'"), {"t": table})
    enums = {("metrics", "type"): "llm_judge", ("metrics", "eval_type"): "binary", ("metrics", "trigger"): "always", ("call_logs", "status"): "completed",
             ("scores", "metric_type"): "llm_judge", ("scores", "eval_type"): "binary", ("scores", "status"): "ok",
             ("issues", "kind"): "business", ("issues", "status"): "open"}
    empty = {"integer": 0, "double precision": 0, "boolean": False, "json": "{}", "timestamp with time zone": T0}
    row = {name: enums.get((table, name), empty.get(kind, "")) for name, kind in columns} | values
    conn.execute(text(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join(':' + c for c in row)})"), row)


def label(conn, call, metric=1, project=1, **values):
    insert(conn, "feedback", **{"project_id": project, "metric_id": metric, "call_log_id": call, "agrees": True, "judged_value": "true", "expected_value": "null",
                                "history": "[]", "created_at": T0, **values})


def issue(conn, evidence, cause, project=1):
    insert(conn, "issues", project_id=project, agent_id=project, title="t", cause=cause, created_at=T0, evidence=evidence if isinstance(evidence, str) else json.dumps(evidence))


def rows(eng, sql):
    with eng.connect() as conn:
        return [r._asdict() for r in conn.execute(text(sql))]


def given(agrees, at, who, email=None, **more):
    return {"agrees": agrees, "judged_value": True, "expected_value": None, "comment": "", "reviewer": who, "reviewer_email": email,
            "at": at.isoformat() if at else None, **more}


def test_a_label_and_its_history(old):
    first, second, third = (T0 + timedelta(hours=h) for h in (1, 2, 3))
    with old.begin() as conn:
        insert(conn, "scores", project_id=1, call_log_id=1, metric_id=1, metric_version=2)
        label(conn, 1, agrees=False, expected_value="false", comment="no", reviewer="Asha", reviewer_email="Asha@Example.test", updated_at=third,
              history=json.dumps([given(True, first, "Asha", "asha@example.test", comment="fine"), given(False, second, "API key: CI")]))
        label(conn, 2, reviewer="", judged_value=json.dumps("a\u0000b"))
    before = rows(old, "SELECT * FROM feedback ORDER BY id")
    to(old, REVISION)
    got = rows(old, "SELECT * FROM human_labels WHERE conversation_id = 1 ORDER BY created_at")
    assert [(r["reviewer_key"], r["agrees"], r["created_at"], r["archived_at"], r["archived_reason"]) for r in got] == [
        ("asha@example.test", True, first, second, "replaced"), ("API key: CI", False, second, third, "replaced"), ("asha@example.test", False, third, None, None)]
    assert {r["metric_version"] for r in got} == {2}  # the version of the result they were given on
    assert got[0]["comment"] == "fine" and got[2]["comment"] == "no" and got[2]["expected_value"] is False and got[2]["id"] == before[0]["id"]
    assert all(r["pinned_text"] is None for r in got)
    [plain] = rows(old, "SELECT * FROM human_labels WHERE conversation_id = 2")
    assert (plain["reviewer_key"], plain["metric_version"], plain["archived_at"], plain["judged_value"]) == ("unknown", 3, None, "a\u0000b")
    assert rows(old, "SELECT * FROM feedback ORDER BY id") == before


def test_odd_labels(old, caplog):
    with old.begin() as conn:
        conn.execute(text("ALTER TABLE feedback DROP CONSTRAINT feedback_metric_id_call_log_id_key, DROP CONSTRAINT feedback_call_log_id_fkey, DROP CONSTRAINT feedback_metric_id_fkey"))
        secret = json.dumps([given(True, None, "Asha", comment="secret words")])
        label(conn, None, reviewer="Asha", comment="secret words", history=secret)  # its conversation is gone
        label(conn, 99, reviewer="Asha", comment="secret words", history=secret)
        label(conn, 6, reviewer="Asha", comment="secret words")  # another project's conversation
        label(conn, 1, metric=77, reviewer="Asha", comment="secret words")  # its metric is gone
        label(conn, 3, reviewer="Asha", comment="older")  # the same person twice
        label(conn, 3, reviewer="Asha", comment="newer")
        label(conn, 4, history="null")
        label(conn, 5, history=json.dumps(["x", {"agrees": "yes"}, given(False, None, "Ravi\u0000 \ud800"), {**given(True, None, "Ravi"), "at": "yesterday"}]), judged_value="null")
    with caplog.at_level(logging.INFO, logger="app.migrate"):
        to(old, REVISION)
    gone = rows(old, "SELECT * FROM human_labels WHERE conversation_id IS NULL")
    assert len(gone) == 5 and {r["reviewer"] for r in gone} == {"Asha"}
    assert all(r["archived_at"] and not r["comment"] and r["judged_value"] is None and r["agrees"] for r in gone)
    assert sorted(r["archived_reason"] for r in gone) == ["conversation_deleted"] * 3 + ["replaced"] * 2
    assert rows(old, "SELECT 1 FROM human_labels WHERE metric_id = 77") == []
    twice = rows(old, "SELECT comment, archived_reason FROM human_labels WHERE conversation_id = 3 ORDER BY id")
    assert twice == [{"comment": "older", "archived_reason": "replaced"}, {"comment": "newer", "archived_reason": None}]
    assert len(rows(old, "SELECT 1 FROM human_labels WHERE conversation_id = 4")) == 1
    assert [r["reviewer"] for r in rows(old, "SELECT reviewer FROM human_labels WHERE conversation_id = 5 AND archived_reason = 'replaced' ORDER BY id")] == ["Ravi ?", "Ravi"]
    assert "3 active, 4 from their history, 3 whose conversation is gone (kept without text); 2 unreadable" in caplog.text


def test_new_labels_never_take_an_id_of_the_old_table(old):
    with old.begin() as conn:
        label(conn, 1)
    to(old, REVISION)
    with old.begin() as conn:
        label(conn, 2)  # the previous release is still running
        conn.execute(text("INSERT INTO human_labels (project_id, conversation_id, metric_id, metric_version, reviewer_key, agrees) VALUES (1, 3, 1, 1, 'x', true)"))
    assert [r["id"] for r in rows(old, "SELECT id FROM feedback ORDER BY id")] == [1, 2]
    assert [r["id"] for r in rows(old, "SELECT id FROM human_labels ORDER BY id")] == [1, 1_000_002]


def test_evidence(old, caplog):
    def cite(call, **more):
        return {"call_id": call, "quote": f"q{call}", "span": "", "note": "", **more}

    with old.begin() as conn:
        issue(conn, [cite(3, metrics=["A"]), cite("1", explanation="why"), cite(3, quote="later", metrics=["A", "B"]), cite(2, span="x" * 300, quote="n\u0000ul \ud800")], "order")
        issue(conn, [cite(99), cite(6), cite(None), cite(True), cite("abc"), cite(2**40), "text", None, cite(5, metrics="A")], "odd")
        for n, empty in enumerate(("[]", "null", "{}", '""')):
            issue(conn, empty, f"empty{n}")
    before = rows(old, "SELECT id, evidence::text FROM issues ORDER BY id")
    with caplog.at_level(logging.INFO, logger="app.migrate"):
        to(old, REVISION)
    got = rows(old, "SELECT * FROM issue_conversations ORDER BY issue_id, added_at")
    assert [(r["issue_id"], r["conversation_id"]) for r in got] == [(1, 3), (1, 1), (1, 2), (2, 5)]  # oldest first, as in the list
    assert got[0]["quote"] == "q3" and got[0]["metrics"] == ["A", "B"] and got[1]["note"] == "why"
    assert got[2]["quote"] == "nul ?" and len(got[2]["span"]) == 200 and got[3]["metrics"] == ["A"]
    assert all(r["detached_at"] is None and r["added_at"] - T0 < timedelta(seconds=1) for r in got)
    assert "4 conversations of issues; 2 skipped because the conversation is gone, 6 because the entry is unreadable" in caplog.text
    assert rows(old, "SELECT id, evidence::text FROM issues ORDER BY id") == before


def test_people_go_on_working_while_it_runs(old):
    """Everything but deleting a row the copies point to."""
    with old.begin() as conn:
        label(conn, 1)
        issue(conn, [{"call_id": 2}], "c")
    with old.connect() as migrating, migrating.begin():
        command.upgrade(migrations.alembic_config(migrating), REVISION)
        with old.begin() as conn:
            conn.execute(text("SET LOCAL lock_timeout = '1s'"))
            conn.execute(text("UPDATE call_logs SET success = true, content_version = 5"))
            conn.execute(text("UPDATE feedback SET agrees = false"))
            conn.execute(text("UPDATE issues SET evidence = '[]'"))
            conn.execute(text("UPDATE metrics SET name = 'new'"))
            insert(conn, "scores", project_id=1, call_log_id=1, metric_id=1)
            label(conn, 3)
            conn.execute(text("DELETE FROM call_logs WHERE id = 4"))
        for held in ("DELETE FROM call_logs WHERE id = 1", "DELETE FROM issues"):
            with pytest.raises(OperationalError, match="lock timeout"), old.begin() as conn:
                conn.execute(text("SET LOCAL lock_timeout = '200ms'"))
                conn.execute(text(held))


def test_it_is_quick_with_many_results(old):
    """The version of a label's result is found by its conversation, never by reading all results."""
    with old.begin() as conn:
        ids = []
        for n in range(200):
            insert(conn, "call_logs", project_id=1, external_id=f"b{n}", source="api", started_at=T0, started_at_source="received")
            ids.append(conn.scalar(text("SELECT max(id) FROM call_logs")))
            insert(conn, "scores", project_id=1, call_log_id=ids[-1], metric_id=1, metric_version=2)
        for i in ids:
            label(conn, i)
        conn.execute(text("""INSERT INTO scores (project_id, call_log_id, metric_id, metric_name, metric_slug, metric_version, metric_type, eval_type, status, explanation, evidence, details, latency_ms, created_at)
            SELECT 1, 1, 1, '', '', 1, 'llm_judge', 'binary', 'ok', '', '[]', '{}', 0, now() FROM generate_series(1, 300000)"""))
    with old.begin() as conn:
        conn.execute(text("ANALYZE"))
    start = time.monotonic()
    to(old, REVISION)
    assert time.monotonic() - start < 5
    assert rows(old, "SELECT DISTINCT metric_version FROM human_labels") == [{"metric_version": 2}]
