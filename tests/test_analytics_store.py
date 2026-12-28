# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The ClickHouse store on its own: what a write that never committed leaves behind, what round-trips, and how metadata is
flattened. Rows are made for a project id no other test uses."""
from datetime import datetime, timezone

import pytest
from conftest import start_on_empty_tables

from app import analytics_store
from app.analytics_store import ConversationFact, ConversationRef
from app.evalcore.schema import Span

PROJECT = 900_001
STARTED = datetime(2026, 3, 4, 10, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module", autouse=True)
def schema():
    analytics_store.init_schema()


def _fact(ref: ConversationRef, turn_count: int) -> ConversationFact:
    return ConversationFact(project_id=ref.project_id, conversation_id=ref.id, started_at=ref.started_at,
                            content_version=ref.content_version, external_id="x", source="api", channel="voice",
                            environment="production", turn_count=turn_count)


def test_a_write_that_never_committed_leaves_the_committed_summary():
    committed = ConversationRef(PROJECT, 1, STARTED, 1)
    rolled_back = committed._replace(content_version=2)  # Postgres still points at version 1
    analytics_store.write_conversation(committed, _fact(committed, turn_count=3))
    analytics_store.write_conversation(rolled_back, _fact(rolled_back, turn_count=9))
    analytics_store._command("OPTIMIZE TABLE conversations FINAL")

    rows = analytics_store._query("SELECT turn_count FROM conversations FINAL WHERE project_id = {p:UInt32} AND conversation_id = 1 "
                                  "AND content_version = {v:UInt64}", {"p": PROJECT, "v": committed.content_version})
    assert rows == [{"turn_count": 3}]


def test_span_metadata_stays_apart_from_its_attributes_and_events():
    ref = ConversationRef(PROJECT, 2, STARTED, 1)
    span = Span(trace_id="a" * 32, span_id="b" * 16, started_at=STARTED, metadata={"attributes": "mine"}, attributes={"k": 1},
                events=[{"name": "e"}], tokens_reasoning=4, tokens_cached=5, cost_usd=0.25)
    analytics_store.write_spans(ref, [span])

    (back,) = analytics_store.read_steps([ref])[ref.id]
    assert isinstance(back, Span)
    assert (back.metadata, back.attributes, back.events) == ({"attributes": "mine"}, {"k": 1}, [{"name": "e"}])
    assert (back.tokens_reasoning, back.tokens_cached, back.cost_usd) == (4, 5, 0.25)


def test_metadata_is_flattened_to_dotted_keys_and_capped():
    flat = analytics_store.flatten_metadata({"a": {"b": 1, "c": True}, "long": "x" * 300, "none": None})
    assert flat == {"a.b": "1", "a.c": "true", "long": "x" * 256}
    assert len(analytics_store.flatten_metadata({str(i): i for i in range(100)})) == 64


def test_replaced_parts_do_not_pile_up_in_the_tests_clickhouse():
    """Kept for ClickHouse's 8 minutes, the parts of a whole run filled the server's 2 GiB and it refused other tests' queries."""
    start_on_empty_tables()  # as before every file; the first one had no tables yet
    settled = analytics_store._query("SELECT name FROM system.tables WHERE database = currentDatabase() AND name IN {names:Array(String)} "
                                     "AND engine_full LIKE '%old_parts_lifetime = 1'", {"names": list(analytics_store.TABLES)})
    assert {row["name"] for row in settled} == set(analytics_store.TABLES)
