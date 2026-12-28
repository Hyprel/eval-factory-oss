# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The Bucket 3 schema on a database and an analytics store that already hold the rows of before: channels are set by the
one rule, a knowledge base becomes a document (bucket3-contract.md §2.8, §7), and an eval_scores without run kinds is
moved to the new table inside ClickHouse, whenever that is stopped (§4.5)."""
import hashlib
import re
import secrets
from datetime import datetime, timezone

import pytest
from alembic import command
from app import analytics_store, intake_mask
from app import migrate as migrations
from app.config import settings
from app.models import Agent, CallLog, KnowledgeDocument
from app.services import context
from app.services.errors import AnalyticsUnavailable
from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, MetaData, Table, insert, select, text
from sqlalchemy.orm import Session
from test_migrations import scratch  # noqa: F401  (an empty database of its own, dropped afterwards)

BEFORE = "c3f1a0b2d405"
AT = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)

# eval_scores as the previous release made it
OLD_SCORES = """
CREATE TABLE eval_scores
(
    project_id UInt32, conversation_id UInt64, conversation_started_at DateTime('UTC') CODEC(Delta, ZSTD(1)), metric_id UInt32,
    scoring_version UInt32, target_step_idx UInt32 DEFAULT 0, target_span_id String DEFAULT '', run_id UInt64, content_version UInt64,
    state LowCardinality(String), has_rule UInt8, reason_code LowCardinality(String) DEFAULT '', value String DEFAULT 'null',
    value_num Nullable(Float64), explanation String DEFAULT '', quotes Array(Tuple(step_idx Nullable(UInt32), quote String, timestamp String)),
    details String DEFAULT '{}', metric_slug LowCardinality(String), metric_name LowCardinality(String), metric_type LowCardinality(String),
    eval_type LowCardinality(String), engine_version LowCardinality(String), judge_model LowCardinality(String) DEFAULT '',
    judge_tokens_in UInt32 DEFAULT 0, judge_tokens_out UInt32 DEFAULT 0, latency_ms UInt32 DEFAULT 0, agent_id UInt32 DEFAULT 0,
    agent_version LowCardinality(String) DEFAULT '', environment LowCardinality(String), channel LowCardinality(String),
    source LowCardinality(String), tags Array(LowCardinality(String)) DEFAULT [], metadata Map(LowCardinality(String), String) DEFAULT map(),
    created_at DateTime64(3, 'UTC'), written_at DateTime64(6, 'UTC') DEFAULT now64(6),
    CONSTRAINT state_known CHECK state IN ('pass', 'fail', 'not_applicable', 'not_derivable', 'error')
)
ENGINE = ReplacingMergeTree(written_at)
PARTITION BY toYYYYMM(conversation_started_at)
ORDER BY (project_id, toDate(conversation_started_at), conversation_id, metric_id, scoring_version, target_step_idx, target_span_id)
"""


def add(conn, into: str, **values):
    """One row of a table as it was before this revision: what must be there and is not given is filled in."""
    table = Table(into, MetaData(), autoload_with=conn)
    for column in table.columns:
        if column.name in values or column.nullable or column.server_default is not None or column.identity or (column.primary_key and column.name == "id"):
            continue
        kind = column.type
        values[column.name] = (0 if isinstance(kind, Integer) else False if isinstance(kind, Boolean) else 0.0 if isinstance(kind, Float)
                               else AT if isinstance(kind, DateTime) else {} if isinstance(kind, JSON) else [] if str(kind).endswith("[]") else "")
    return conn.execute(insert(table).values(**values).returning(table.c.id)).scalar_one()


def conversation(conn, project: int, **values):
    return add(conn, "call_logs", **{"project_id": project, "source": "api", "external_id": secrets.token_hex(6), "status": "completed",
                                     "started_at": AT, "started_at_source": "received", "transcript": [], "latency": {}, "metadata": {},
                                     "dynamic_variables": {}, **values})


def test_the_migration_copies_knowledge_and_sets_channels(scratch):  # noqa: F811
    with scratch.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), BEFORE)
        project = add(conn, "projects", name="p")
        kb = "Refunds take 5 days. ₹ only.\n"
        agent = add(conn, "agents", project_id=project, name="a", provider="custom", provider_config={"knowledge_base": kb})
        add(conn, "agents", project_id=project, name="b", provider="custom", provider_config={"knowledge_base": "  "})
        metric = add(conn, "metrics", project_id=project, name="m", slug="m", type="llm_judge", eval_type="binary", trigger="always", version=4)
        chat = conversation(conn, project, metadata={"channel": "chat"})
        spoken = conversation(conn, project, metadata={"channel": "phone"})

    migrations.migrate(scratch)

    with scratch.connect() as conn:
        [doc] = conn.execute(text("SELECT agent_id, name, kind, text, bytes FROM knowledge_documents")).all()
        assert tuple(doc) == (agent, "Knowledge base", "text", kb.strip(), len(kb.strip().encode()))
        assert dict(conn.execute(text("SELECT id, channel FROM call_logs")).all()) == {chat: "chat", spoken: "voice"}
        assert conn.scalar(text("SELECT role FROM metrics WHERE id = :m"), {"m": metric}) == "observational"
        assert conn.scalar(text("SELECT count(*) FROM agents WHERE provider_config ->> 'knowledge_base' IS NOT NULL")) == 0  # moved, not copied


def agent_with_box(conn, typed: str) -> tuple[int, int]:
    """An agent with `typed` in its old knowledge base box, and a conversation of it."""
    project = add(conn, "projects", name="p")
    agent = add(conn, "agents", project_id=project, name="a", provider="custom", provider_config={"knowledge_base": typed, "git_url": "g"})
    return agent, conversation(conn, project, agent_id=agent)


def test_the_migration_keeps_only_masked_knowledge(scratch, monkeypatch):  # noqa: F811
    """Contract §7: only masked text is kept. The box stored what was typed; production always masks."""
    monkeypatch.setattr(settings, "pii_masking", True)
    typed = "Refunds: call 9876543210 or write to asha.rao@example.com. Loan LN-445566."
    with scratch.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), BEFORE)
        agent, call = agent_with_box(conn, typed)
        project = conn.scalar(text("SELECT project_id FROM agents WHERE id = :a"), {"a": agent})
        add(conn, "pii_policies", project_id=project, version=1, policy={"custom_patterns": [{"name": "loan", "type": "LOAN_ID", "pattern": r"LN-\d{6}"}]})

    migrations.migrate(scratch)

    with Session(scratch) as db:
        [doc] = db.scalars(select(KnowledgeDocument)).all()
        [judged] = context.context_for(db, db.get_one(CallLog, call)).knowledge  # what a judge is given
        kept = db.get_one(Agent, agent).provider_config  # what GET /agents answers
        for text_ in (doc.text, judged["text"], str(kept)):
            assert "9876543210" not in text_ and "asha.rao@example.com" not in text_ and "445566" not in text_  # the project's own too
        assert doc.text.startswith("Refunds: call ") and judged["text"] == doc.text and kept == {"git_url": "g"}
        assert (doc.bytes, doc.sha256) == (len(doc.text.encode()), hashlib.sha256(doc.text.encode()).hexdigest())


def test_a_box_that_cannot_be_masked_stays_where_it_was(scratch, monkeypatch):  # noqa: F811
    """Here it is too large. The upgrade goes on: one agent's text must not keep the app from starting."""
    monkeypatch.setattr(settings, "pii_masking", True)
    typed = "No fee. " * 100_000
    with scratch.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), BEFORE)
        agent, _ = agent_with_box(conn, typed)

    migrations.migrate(scratch)

    with Session(scratch) as db:
        assert not db.scalars(select(KnowledgeDocument)).all()
        assert db.get_one(Agent, agent).provider_config["knowledge_base"] == typed


def test_the_upgrade_stops_when_masking_is_broken(scratch, monkeypatch):  # noqa: F811
    """A broken detector setup would otherwise keep every box as typed, or lose it: nothing changes and the start fails."""
    monkeypatch.setattr(settings, "pii_masking", True)

    def broken(*_):
        raise intake_mask.MaskingQuarantinedError("masking failed")

    monkeypatch.setattr(intake_mask, "_build", broken)
    with scratch.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), BEFORE)
        agent_with_box(conn, "No fee.")

    with pytest.raises(intake_mask.MaskingQuarantinedError):
        migrations.migrate(scratch)

    with scratch.connect() as conn:
        assert conn.scalar(text("SELECT version_num FROM alembic_version")) == BEFORE
        assert conn.scalar(text("SELECT provider_config ->> 'knowledge_base' FROM agents")) == "No fee."


@pytest.fixture()
def own_store(monkeypatch):
    """A ClickHouse database of this test's own."""
    suite = settings.clickhouse_url
    base, _, name = suite.rpartition("/")
    mine = f"{name.removesuffix('_test')}_schema_{secrets.token_hex(4)}_test"
    analytics_store._command(f"CREATE DATABASE `{mine}`")
    monkeypatch.setattr(settings, "clickhouse_url", f"{base}/{mine}")
    monkeypatch.setattr(analytics_store, "_MERGE_POLL_S", 0.01)  # the move does not linger between looks at the merges
    yield
    monkeypatch.undo()
    analytics_store._command(f"DROP DATABASE `{mine}` SYNC")


def _old_results() -> None:
    """An old eval_scores holding: two months, a result written twice, a second scoring version, and a deleted conversation."""
    analytics_store._command("DROP TABLE IF EXISTS eval_scores SYNC")
    analytics_store._command("DROP TABLE IF EXISTS eval_scores_moving SYNC")
    analytics_store._command(OLD_SCORES)
    for conversation_id, at, version, explanation in ((1, "2026-11-01", 1, "first"), (1, "2026-11-01", 1, "again"), (1, "2026-11-01", 2, "v2"),
                                                      (2, "2026-12-01", 1, "december"), (3, "2026-12-01", 1, "deleted")):
        analytics_store._command(
            "INSERT INTO eval_scores (project_id, conversation_id, conversation_started_at, metric_id, scoring_version, run_id, content_version, "
            "state, has_rule, explanation, quotes, metric_slug, metric_name, metric_type, eval_type, engine_version, environment, channel, source, "
            f"created_at) SELECT 1, {conversation_id}, '{at} 09:00:00', 5, {version}, 7, 1, 'fail', 1, '{explanation}', "
            "[(3, 'no', '00:04')], 'm', 'M', 'llm_judge', 'binary', '1', 'production', 'voice', 'api', now64(3)")
    analytics_store._command("DELETE FROM eval_scores WHERE conversation_id = 3")


MOVED = [(1, 1, "again", "live", 0, "observational"), (1, 2, "v2", "live", 0, "observational"), (2, 1, "december", "live", 0, "observational")]


def _check_moved() -> None:
    rows = analytics_store._query("SELECT conversation_id, scoring_version, explanation, run_kind, run_scope_id, role, quotes, tools "
                                  "FROM eval_scores FINAL ORDER BY conversation_id, scoring_version")
    assert [(r["conversation_id"], r["scoring_version"], r["explanation"], r["run_kind"], r["run_scope_id"], r["role"]) for r in rows] == MOVED
    ref = analytics_store.ConversationRef(1, 2, datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc), 1)
    [record] = analytics_store.read_scores([ref])[2]
    assert record.quotes == [analytics_store.Quote(role="supporting", source="step", step_idx=3, quote="no", match="none", timestamp="00:04")]
    assert record.tools == []
    assert not analytics_store._query("SELECT name FROM system.tables WHERE database = currentDatabase() AND name = 'eval_scores_moving'")


def test_old_results_are_moved_whenever_the_move_is_stopped(own_store, monkeypatch):
    analytics_store.init_schema()
    command_ = analytics_store._command
    _old_results()
    sent: list[str] = []
    monkeypatch.setattr(analytics_store, "_command", lambda sql, *args, **kwargs: (sent.append(sql), command_(sql, *args, **kwargs)))
    analytics_store.init_schema()
    monkeypatch.setattr(analytics_store, "_command", command_)
    _check_moved()
    assert any(s.startswith("EXCHANGE TABLES") for s in sent)

    for stop_at in range(len(sent)):
        _old_results()
        left = [stop_at]

        def stopping(sql, *args, **kwargs):
            if not left[0]:
                raise KeyboardInterrupt(sql)
            left[0] -= 1
            command_(sql, *args, **kwargs)

        monkeypatch.setattr(analytics_store, "_command", stopping)
        with pytest.raises(KeyboardInterrupt):
            analytics_store.init_schema()
        monkeypatch.setattr(analytics_store, "_command", command_)
        analytics_store.init_schema()
        _check_moved()


def test_a_swap_that_is_sent_twice_still_leaves_the_new_table(own_store, monkeypatch):
    """The client may resend a request after a dropped connection, and a second swap puts the old table back."""
    analytics_store.init_schema()
    command_ = analytics_store._command
    _old_results()
    resent: list[str] = []

    def resending(sql, *args, **kwargs):
        command_(sql, *args, **kwargs)
        if sql.startswith("EXCHANGE TABLES") and not resent:
            resent.append(sql)
            command_(sql, *args, **kwargs)

    monkeypatch.setattr(analytics_store, "_command", resending)
    analytics_store.init_schema()
    assert resent
    _check_moved()


def _spread_results() -> list[dict]:
    """An old eval_scores of 3 projects, each with 10 conversations in each of 3 months and 3 results of each; what it holds."""
    analytics_store._command("DROP TABLE IF EXISTS eval_scores SYNC")
    analytics_store._command("DROP TABLE IF EXISTS eval_scores_moving SYNC")
    analytics_store._command(OLD_SCORES)
    analytics_store._command(
        "INSERT INTO eval_scores (project_id, conversation_id, conversation_started_at, metric_id, scoring_version, run_id, content_version, state, "
        "has_rule, explanation, quotes, metric_slug, metric_name, metric_type, eval_type, engine_version, environment, channel, source, created_at) "
        "SELECT intDiv(number, 90) + 1, intDiv(number, 3), toDateTime('2026-10-01 09:00:00') + toIntervalMonth(intDiv(number % 90, 30)), number % 3 + 1, "
        "1, 7, 1, 'pass', 1, concat('why ', toString(number), repeat(' and so', number % 40)), [(3, toString(number), '00:04')], 'm', 'M', "
        "'llm_judge', 'binary', '1', 'production', 'voice', 'api', now64(3) FROM numbers(270)")
    held = _held()
    assert len(held) == 270
    return held


def _held() -> list[dict]:
    """Every row under the name eval_scores, a row written twice twice, in the columns both forms of the table have."""
    return analytics_store._query("SELECT project_id, conversation_id, conversation_started_at, metric_id, scoring_version, explanation, "
                                  "arrayMap(q -> (q.step_idx, q.quote, q.timestamp), quotes) AS said, created_at, written_at "
                                  "FROM eval_scores ORDER BY project_id, conversation_id, metric_id")


def _moved() -> bool:
    return bool(analytics_store._query("SELECT 1 AS x FROM system.columns WHERE database = currentDatabase() AND table = 'eval_scores' AND name = 'run_kind'"))


@pytest.fixture
def small_pieces(own_store, monkeypatch):
    """The move takes a few rows in each statement; what it sends and asks, in order."""
    analytics_store.init_schema()
    monkeypatch.setattr(analytics_store, "_MOVE_BYTES", 8000)
    sent: list[str] = []
    for name in ("_command", "_query"):
        monkeypatch.setattr(analytics_store, name, lambda sql, *a, _real=getattr(analytics_store, name), **k: (sent.append(sql), _real(sql, *a, **k))[1])
    return sent


def _copies(sent: list[str]) -> list[str]:
    return [s for s in sent if s.startswith("INSERT INTO eval_scores_moving")]


def test_the_move_takes_the_table_piece_by_piece_and_waits_for_merges_between(small_pieces):
    before = _spread_results()
    small_pieces.clear()
    analytics_store.init_schema()

    assert len(_copies(small_pieces)) >= 5
    order = "".join("I" if s in _copies(small_pieces) else "M" if "system.merges" in s else "X" if s.startswith("EXCHANGE") else "" for s in small_pieces)
    assert re.fullmatch(r"(IM{3,})+X+", order), order  # nothing merging three looks in a row, before the next one and the swap
    assert _moved() and _held() == before


def test_a_conversation_larger_than_a_piece_is_one_statement(small_pieces, monkeypatch):
    monkeypatch.setattr(analytics_store, "_MOVE_BYTES", 1)
    _old_results()
    small_pieces.clear()
    analytics_store.init_schema()

    assert len(_copies(small_pieces)) == 2  # one for each conversation the old table still shows
    _check_moved()


def test_a_piece_of_the_move_is_found_by_the_sorting_key(small_pieces):
    """Each statement reads its own part of the old table, not all of it."""
    _spread_results()
    where, params = analytics_store._move_ranges()[1]
    plan = "\n".join(r["explain"] for r in analytics_store._query(f"EXPLAIN indexes = 1 SELECT explanation FROM eval_scores WHERE {where}", params))
    by_key = plan.split("PrimaryKey")[1]
    assert "conversation_id" in by_key and "Condition: true" not in by_key, plan


def test_a_move_that_fails_in_a_middle_statement_leaves_the_old_table_in_use(small_pieces, monkeypatch):
    before = _spread_results()
    command_ = analytics_store._command
    copies: list[str] = []

    def failing(sql, *args, **kwargs):
        if sql.startswith("INSERT INTO eval_scores_moving"):
            copies.append(sql)
            if len(copies) == 3:
                raise AnalyticsUnavailable("gone")
        command_(sql, *args, **kwargs)

    monkeypatch.setattr(analytics_store, "_command", failing)
    with pytest.raises(AnalyticsUnavailable):
        analytics_store.init_schema()
    assert not _moved() and _held() == before

    monkeypatch.setattr(analytics_store, "_command", command_)
    analytics_store.init_schema()  # drops the half-filled one and starts again
    assert _moved() and _held() == before


def test_a_merge_that_does_not_end_stops_the_upgrade_and_says_so(small_pieces, monkeypatch):
    before = _spread_results()
    query_ = analytics_store._query
    monkeypatch.setattr(analytics_store, "_query", lambda sql, *a, **k: [{"n": 1}] if "system.merges" in sql else query_(sql, *a, **k))
    monkeypatch.setattr(analytics_store, "_MERGE_WAIT_S", 0.2)
    with pytest.raises(AnalyticsUnavailable, match="finish merging eval_scores_moving"):
        analytics_store.init_schema()
    assert not _moved() and _held() == before

    monkeypatch.setattr(analytics_store, "_query", query_)
    analytics_store.init_schema()
    assert _moved() and _held() == before


def test_the_results_table_merges_long_texts_column_by_column(own_store):
    """A merge that reads every column of every part at once takes more memory than the server has."""
    _old_results()
    analytics_store.init_schema()
    [table] = analytics_store._query("SELECT engine_full FROM system.tables WHERE database = currentDatabase() AND name = 'eval_scores'")
    for setting in ("vertical_merge_algorithm_min_rows_to_activate = 1", "vertical_merge_algorithm_min_columns_to_activate = 1",
                    "merge_max_block_size_bytes = 1048576"):
        assert setting in table["engine_full"]


@pytest.mark.alone  # beside other tests the server's own memory limit is reached first
def test_a_large_table_is_moved_within_the_memory_a_query_may_use(own_store):
    """selfhost/clickhouse/users.xml allows a query 1 GiB. Copied as one stream, this table needs more, and the app never starts."""
    analytics_store.init_schema()
    _old_results()
    analytics_store._command(
        "INSERT INTO eval_scores (project_id, conversation_id, conversation_started_at, metric_id, scoring_version, run_id, content_version, state, has_rule, "
        "explanation, details, metric_slug, metric_name, metric_type, eval_type, engine_version, environment, channel, source, created_at) "
        "SELECT 2, number, toDateTime('2026-11-01 09:00:00') + number % 60 * 86400, 5, 1, 7, 1, 'pass', 1, randomPrintableASCII(600), randomPrintableASCII(1500), "
        "'m', 'M', 'llm_judge', 'binary', '1', 'production', 'voice', 'api', now64(3) FROM numbers(200000) "
        "SETTINGS max_threads = 1, max_block_size = 8192, min_insert_block_size_rows = 8192, min_insert_block_size_bytes = 16777216", limit_s=300)

    analytics_store.init_schema()

    [moved] = analytics_store._query("SELECT count() AS n FROM eval_scores FINAL WHERE project_id = 2 AND run_kind = 'live'", limit_s=60)
    assert moved["n"] == 200_000


def test_evidence_and_run_kinds_in_the_new_table(own_store):
    analytics_store.init_schema()
    record = analytics_store.ScoreRecord(
        project_id=1, conversation_id=2, conversation_started_at=AT, metric_id=3, scoring_version=1, run_id=4, content_version=1, state="fail",
        has_rule=True, metric_slug="m", metric_name="M", metric_type="llm_judge", eval_type="binary", engine_version="1",
        environment="production", channel="voice", source="api", created_at=AT, tools=[{"tool": "read_tool_call", "args": {"step": 4}}],
        quotes=[analytics_store.Quote.of({"quote": "no", "timestamp": "00:04", "step_idx": "x", "extra": 1}),
                analytics_store.Quote.of({"role": "violating", "source": "knowledge:7", "step_idx": 3, "quote": "q", "match": "exact", "field": "total"})])
    analytics_store.write_scores([record])
    analytics_store.init_schema()  # a second start drops nothing
    ref = analytics_store.ConversationRef(1, 2, AT, 1)
    [back] = analytics_store.read_scores([ref])[2]
    assert back.quotes == record.quotes and back.tools == record.tools and (back.run_kind, back.run_scope_id) == ("live", 0)
    assert back.quotes[0].as_evidence() == {"quote": "no", "timestamp": "00:04"}
    assert back.quotes[1].as_evidence() == {"quote": "q", "timestamp": "", "role": "violating", "source": "knowledge:7", "step_idx": 3, "match": "exact",
                                            "field": "total"}

    # a draft, calibration or replay row stays inside its run; live and rescore ones have no scope
    for kind, scope, fine in (("draft", 4, True), ("draft", 0, False), ("live", 4, False), ("manual", 0, False), ("rescore", 0, True)):
        row = record.model_copy(update={"run_kind": kind, "run_scope_id": scope})
        if fine:
            analytics_store.write_scores([row])
        else:
            with pytest.raises(AnalyticsUnavailable) as refused:
                analytics_store.write_scores([row])
            assert "_known" in str(refused.value.__cause__)
    stored = analytics_store._query("SELECT run_kind, run_scope_id FROM eval_scores FINAL ORDER BY run_scope_id")
    assert [(r["run_kind"], r["run_scope_id"]) for r in stored] == [("rescore", 0), ("draft", 4)]


def test_the_migration_gives_a_chat_agents_conversations_its_channel(scratch):  # noqa: F811
    """Contract §2.8: one that names no channel takes its agent's; one that names one keeps it."""
    with scratch.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), BEFORE)
        project = add(conn, "projects", name="p")
        chat = add(conn, "agents", project_id=project, name="c", provider="custom", channel="chat")
        voice = add(conn, "agents", project_id=project, name="v", provider="custom", channel="voice")
        expected = {conversation(conn, project, agent_id=chat): "chat",
                    conversation(conn, project, agent_id=chat, metadata={"channel": ""}): "chat",
                    conversation(conn, project, agent_id=chat, metadata={"channel": "voice"}): "voice",
                    conversation(conn, project, agent_id=chat, metadata={"channel": "phone"}): "voice",
                    conversation(conn, project, agent_id=voice): "voice",
                    conversation(conn, project): "voice"}

    migrations.migrate(scratch)

    with scratch.connect() as conn:
        assert dict(conn.execute(text("SELECT id, channel FROM call_logs")).all()) == expected


def test_old_rows_of_a_chat_agent_become_chat_when_the_store_is_upgraded_and_only_then(scratch, own_store):  # noqa: F811
    """Contract §2.8: the analytics rows are corrected as the backfill is, and a later change of an agent's channel moves none."""
    migrations.migrate(scratch)
    with scratch.begin() as conn:
        project = add(conn, "projects", name="p")
        agent = add(conn, "agents", project_id=project, name="c", provider="custom", channel="chat")
    analytics_store.init_schema()
    _old_results()
    analytics_store._command(f"ALTER TABLE eval_scores UPDATE agent_id = {agent} WHERE project_id = 1 SETTINGS mutations_sync = 1")
    analytics_store._command("ALTER TABLE eval_scores UPDATE metadata = map('channel', 'voice') WHERE conversation_id = 2 SETTINGS mutations_sync = 1")
    analytics_store._command("INSERT INTO conversations (project_id, conversation_id, started_at, content_version, external_id, source, channel, "
                             f"environment, agent_id) SELECT 1, 1, '2026-11-01 09:00:00', 1, 'e', 'api', 'voice', 'production', {agent}")

    def channels() -> list[tuple[str, int, str]]:
        return [(table, r["conversation_id"], r["channel"]) for table in ("conversations", "eval_scores")
                for r in analytics_store._query(f"SELECT DISTINCT conversation_id, channel FROM {table} FINAL ORDER BY conversation_id")]

    migrations.init_analytics(scratch)
    assert channels() == [("conversations", 1, "chat"), ("eval_scores", 1, "chat"), ("eval_scores", 2, "voice")]

    analytics_store._command("ALTER TABLE eval_scores UPDATE channel = 'voice' WHERE conversation_id = 1 SETTINGS mutations_sync = 1")
    migrations.init_analytics(scratch)  # the next start: that row was stored as voice, whatever its agent is now
    assert ("eval_scores", 1, "voice") in channels()
