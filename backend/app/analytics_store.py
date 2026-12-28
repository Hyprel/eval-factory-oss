# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ClickHouse: what was said in a conversation and what was scored. The only module that imports `clickhouse_connect`.

Postgres holds what changes; `call_logs.content_version` decides what is visible. Steps are written here first under a new
version, and the Postgres commit then points at it, so rows of a write that did not commit are never read
(services/conversations.py). Every read uses FINAL and filters on the project; reads of known conversations also on the
partition and the conversation.

Dashboards count `eval_scores` through a `ScoreScope`. Its `CountRule` comes from Postgres (services/scores.py) and says
which results count. A conversation's day is the local day of its frozen start."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timedelta, timezone
from typing import Any, NamedTuple, Optional, TypeVar
from urllib.parse import unquote, urlsplit

import clickhouse_connect
from clickhouse_connect.driver.client import Client
from clickhouse_connect.driver.exceptions import ClickHouseError, DataError
from pydantic import BaseModel, Field
from urllib3.exceptions import HTTPError

from .config import settings
from .evalcore.schema import InternalNote, Retrieval, Span, Step, ToolCall, ToolResult, Turn
from .services.errors import AnalyticsUnavailable, Busy, Invalid

log = logging.getLogger(__name__)
_FAILURES = (ClickHouseError, HTTPError, OSError)
_UNREADABLE = "Results cannot be read right now. Nothing is lost. Try again in a moment."

# what the DateTime and UInt32 columns of a conversation's start and length can hold
FIRST_START = datetime(1970, 1, 1, tzinfo=timezone.utc)
LAST_START = datetime(2106, 2, 7, 6, 28, 15, tzinfo=timezone.utc)
MAX_DURATION_MS = 2**32 - 1
# the metadata "channel" values that make a conversation text (conversations.channel_of, bucket3-contract.md §2.8)
TEXT_CHANNELS = ("chat", "text", "sms", "email", "whatsapp")

# seconds a statement may take; anything not named here has settings.clickhouse_timeout_s
COUNT_LIMIT_S = 30  # counting and searching over a period
ERASE_LIMIT_S = 25 * 60  # rewriting a month of a table without its hidden rows

_REFS_AT_ONCE = 1000  # conversations named in one statement
_DELETED_AT_ONCE = 5000  # the same, in one that deletes
_HELD_AT_ONCE = 100_000  # and looked at together by the sweep
UPKEEP_LIMIT_S = 120.0  # a statement of the nightly clean-up

PAGES_AT_ONCE = 8  # requests that may wait for ClickHouse to count; the server has 40 request threads
COUNTS_AT_ONCE = 2  # of their queries at the same time: ClickHouse has 2 GB and 2 CPUs, and three large ones run out of memory
PAGE_WAIT_S = 1.0  # how long one more waits for its turn before it is told to try again

CONVERSATIONS_DDL = """
CREATE TABLE IF NOT EXISTS conversations
(
    project_id              UInt32,
    conversation_id         UInt64,
    started_at              DateTime('UTC') CODEC(Delta, ZSTD(1)),
    ended_at                Nullable(DateTime('UTC')),
    content_version         UInt64,
    external_id             String CODEC(ZSTD(1)),
    external_id_source      LowCardinality(String) DEFAULT 'provided',
    source                  LowCardinality(String),
    channel                 LowCardinality(String),
    environment             LowCardinality(String),
    agent_id                UInt32 DEFAULT 0,
    agent_version           LowCardinality(String) DEFAULT '',
    end_reason              LowCardinality(String) DEFAULT '',
    duration_ms             UInt32 DEFAULT 0,
    turn_count              UInt32 DEFAULT 0,
    ai_turn_count           UInt32 DEFAULT 0,
    human_turn_count        UInt32 DEFAULT 0,
    tool_call_count         UInt32 DEFAULT 0,
    tool_error_count        UInt32 DEFAULT 0,
    interrupted_count       UInt32 DEFAULT 0,
    has_human_handoff       UInt8 DEFAULT 0,
    has_recording           UInt8 DEFAULT 0,
    tokens_in               UInt32 DEFAULT 0,
    tokens_out              UInt32 DEFAULT 0,
    tokens_reasoning        UInt32 DEFAULT 0,
    tokens_cached           UInt32 DEFAULT 0,
    cost_usd                Float64 DEFAULT 0,
    tags                    Array(LowCardinality(String)) DEFAULT [],
    metadata                Map(LowCardinality(String), String) DEFAULT map(),
    written_at              DateTime64(6, 'UTC') DEFAULT now64(6)
)
ENGINE = ReplacingMergeTree(written_at)
PARTITION BY toYYYYMM(started_at)
ORDER BY (project_id, toDate(started_at), conversation_id, content_version)
"""

STEPS_DDL = """
CREATE TABLE IF NOT EXISTS conversation_steps
(
    project_id              UInt32,
    conversation_id         UInt64,
    conversation_started_at DateTime('UTC') CODEC(Delta, ZSTD(1)),
    content_version         UInt64,
    idx                     UInt32,
    step_key                String CODEC(ZSTD(1)),
    kind                    LowCardinality(String),
    role                    LowCardinality(String) DEFAULT '',
    speaker_name            LowCardinality(String) DEFAULT '',
    content                 String DEFAULT '' CODEC(ZSTD(3)),
    interrupted             Nullable(UInt8),
    heard_content           String DEFAULT '' CODEC(ZSTD(3)),
    attachments             String DEFAULT '[]' CODEC(ZSTD(3)),
    author                  LowCardinality(String) DEFAULT '',
    call_id                 String DEFAULT '' CODEC(ZSTD(1)),
    tool_name               LowCardinality(String) DEFAULT '',
    arguments               String DEFAULT '' CODEC(ZSTD(3)),
    result                  String DEFAULT '' CODEC(ZSTD(3)),
    result_status           LowCardinality(String) DEFAULT '',
    error                   String DEFAULT '' CODEC(ZSTD(3)),
    query                   String DEFAULT '' CODEC(ZSTD(3)),
    documents               String DEFAULT '' CODEC(ZSTD(3)),
    start_ms                Nullable(Float64),
    end_ms                  Nullable(Float64),
    trace_id                String DEFAULT '' CODEC(ZSTD(1)),
    span_id                 String DEFAULT '' CODEC(ZSTD(1)),
    parent_span_id          String DEFAULT '' CODEC(ZSTD(1)),
    span_name               LowCardinality(String) DEFAULT '',
    span_kind               LowCardinality(String) DEFAULT '',
    span_status             LowCardinality(String) DEFAULT '',
    span_started_at         Nullable(DateTime64(6, 'UTC')),
    span_ended_at           Nullable(DateTime64(6, 'UTC')),
    model                   LowCardinality(String) DEFAULT '',
    tokens_in               Nullable(UInt32),
    tokens_out              Nullable(UInt32),
    tokens_reasoning        Nullable(UInt32),
    tokens_cached           Nullable(UInt32),
    cost_usd                Nullable(Float64),
    input                   String DEFAULT '' CODEC(ZSTD(3)) SETTINGS (min_compress_block_size = 1048576, max_compress_block_size = 8388608),
    output                  String DEFAULT '' CODEC(ZSTD(3)),
    metadata                String DEFAULT '{}' CODEC(ZSTD(3)),
    written_at              DateTime64(6, 'UTC') DEFAULT now64(6)
)
ENGINE = ReplacingMergeTree(written_at)
PARTITION BY toYYYYMM(conversation_started_at)
ORDER BY (project_id, toDate(conversation_started_at), conversation_id, content_version, idx, step_key)
"""

SCORES_DDL = """
CREATE TABLE IF NOT EXISTS eval_scores
(
    project_id              UInt32,
    conversation_id         UInt64,
    conversation_started_at DateTime('UTC') CODEC(Delta, ZSTD(1)),
    metric_id               UInt32,
    scoring_version         UInt32,
    target_step_idx         UInt32 DEFAULT 0,
    target_span_id          String DEFAULT '' CODEC(ZSTD(1)),
    run_kind                LowCardinality(String) DEFAULT 'live',
    run_id                  UInt64,
    run_scope_id            UInt64 DEFAULT 0,
    role                    LowCardinality(String) DEFAULT 'observational',
    content_version         UInt64,
    state                   LowCardinality(String),
    has_rule                UInt8,
    reason_code             LowCardinality(String) DEFAULT '',
    value                   String DEFAULT 'null' CODEC(ZSTD(1)),
    value_num               Nullable(Float64),
    explanation             String DEFAULT '' CODEC(ZSTD(3)),
    quotes                  Array(Tuple(role String, source String, step_idx Nullable(UInt32), quote String, match String, timestamp String, field String)),
    tools                   String DEFAULT '[]' CODEC(ZSTD(3)),
    details                 String DEFAULT '{}' CODEC(ZSTD(3)),
    metric_slug             LowCardinality(String),
    metric_name             LowCardinality(String),
    metric_type             LowCardinality(String),
    eval_type               LowCardinality(String),
    engine_version          LowCardinality(String),
    judge_model             LowCardinality(String) DEFAULT '',
    judge_tokens_in         UInt32 DEFAULT 0,
    judge_tokens_out        UInt32 DEFAULT 0,
    latency_ms              UInt32 DEFAULT 0,
    agent_id                UInt32 DEFAULT 0,
    agent_version           LowCardinality(String) DEFAULT '',
    environment             LowCardinality(String),
    channel                 LowCardinality(String),
    source                  LowCardinality(String),
    tags                    Array(LowCardinality(String)) DEFAULT [],
    metadata                Map(LowCardinality(String), String) DEFAULT map(),
    created_at              DateTime64(3, 'UTC'),
    written_at              DateTime64(6, 'UTC') DEFAULT now64(6),
    CONSTRAINT state_known CHECK state IN ('pass', 'fail', 'not_applicable', 'not_derivable', 'error'),
    CONSTRAINT kind_known CHECK run_kind IN ('live', 'rescore', 'calibration', 'draft', 'replay'),
    CONSTRAINT scope_known CHECK if(run_kind IN ('live', 'rescore'), run_scope_id = 0, run_scope_id = run_id AND run_id > 0)
)
ENGINE = ReplacingMergeTree(written_at)
PARTITION BY toYYYYMM(conversation_started_at)
ORDER BY (project_id, toDate(conversation_started_at), conversation_id, metric_id, scoring_version, run_scope_id, target_step_idx, target_span_id)
-- a merge holds a block of every part it reads: column by column and 1 MB blocks keep long texts within the server's 2 GB
SETTINGS vertical_merge_algorithm_min_rows_to_activate = 1, vertical_merge_algorithm_min_columns_to_activate = 1, merge_max_block_size_bytes = 1048576
"""

TABLES = ("conversations", "conversation_steps", "eval_scores")
# the column that holds the conversation's start in each table: it selects the partition
_STARTED = {"conversations": "started_at", "conversation_steps": "conversation_started_at", "eval_scores": "conversation_started_at"}
_STEP_COLUMNS = ("project_id", "conversation_id", "conversation_started_at", "content_version", "idx", "step_key", "kind", "role",
                 "speaker_name", "content", "interrupted", "heard_content", "attachments",
                 "author", "call_id", "tool_name", "arguments", "result", "result_status", "error", "query", "documents", "start_ms", "end_ms",
                 "trace_id", "span_id", "parent_span_id", "span_name", "span_kind", "span_status", "span_started_at", "span_ended_at", "model",
                 "tokens_in", "tokens_out", "tokens_reasoning", "tokens_cached", "cost_usd", "input", "output", "metadata")


class ConversationRef(NamedTuple):
    project_id: int
    id: int
    started_at: datetime  # always from Postgres: it selects the partition
    content_version: int


class Quote(BaseModel):
    """One quote a result rests on. What is left out reads as: supporting, a step, no step number, not proven."""

    role: str = "supporting"  # violating | supporting | source
    source: str = "step"  # step | prompt | knowledge:<doc_id>
    step_idx: Optional[int] = None
    quote: str = ""
    match: str = "none"  # exact | normalized | none
    timestamp: str = ""
    field: str = ""  # the extracted field it proves; "": none

    @classmethod
    def of(cls, evidence: Mapping[str, Any]) -> "Quote":
        """From an entry of a result's `evidence`, which may hold only some of these, or others."""
        held: dict[str, Any] = {name: str(evidence[name]) for name in cls.model_fields if evidence.get(name) not in (None, "")}
        step = evidence.get("step_idx")
        held["step_idx"] = step if isinstance(step, int) and 0 <= step < 2**32 else None
        return cls(**held)

    def as_evidence(self) -> dict[str, Any]:
        """`quote` and `timestamp` alone, as results from before have it, or every key once one of the others says something."""
        said = self.model_dump(exclude_defaults=True)
        return self.model_dump() if said.keys() - {"quote", "timestamp"} else {"quote": self.quote, "timestamp": self.timestamp}


class ConversationFact(BaseModel):
    """One row of conversations: what a conversation was, for filtering and counting."""

    project_id: int
    conversation_id: int
    started_at: datetime
    ended_at: Optional[datetime] = None
    content_version: int
    external_id: str
    external_id_source: str = "provided"
    source: str
    channel: str
    environment: str
    agent_id: int = 0
    agent_version: str = ""
    end_reason: str = ""
    duration_ms: int = 0
    turn_count: int = 0
    ai_turn_count: int = 0
    human_turn_count: int = 0  # turns by a person on the agent's side (human_agent), not by the user
    tool_call_count: int = 0
    tool_error_count: int = 0
    interrupted_count: int = 0
    has_human_handoff: bool = False
    has_recording: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_reasoning: int = 0
    tokens_cached: int = 0
    cost_usd: float = 0.0
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)


class ScoreRecord(BaseModel):
    """One row of eval_scores."""

    project_id: int
    conversation_id: int
    conversation_started_at: datetime
    metric_id: int
    scoring_version: int
    target_step_idx: int = 0  # 0: the whole conversation
    target_span_id: str = ""
    run_kind: str = "live"  # enums.EvalRunKind, manual written as rescore; ClickHouse refuses any other
    run_id: int
    run_scope_id: int = 0  # 0: it counts (live, rescore); else the run it stays inside
    role: str = "observational"  # the metric's role when it was scored (enums.MetricRole)
    content_version: int
    state: str  # enums.EvalState; ClickHouse refuses any other
    has_rule: bool
    reason_code: str = ""
    value: Any = None
    value_num: Optional[float] = None
    explanation: str = ""
    quotes: list[Quote] = Field(default_factory=list)
    tools: list[dict[str, Any]] = Field(default_factory=list)  # what the judge looked up
    details: dict[str, Any] = Field(default_factory=dict)
    metric_slug: str
    metric_name: str
    metric_type: str
    eval_type: str
    engine_version: str
    judge_model: str = ""
    judge_tokens_in: int = 0
    judge_tokens_out: int = 0
    latency_ms: int = 0
    agent_id: int = 0
    agent_version: str = ""
    environment: str
    channel: str
    source: str
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)
    created_at: datetime


class CountRule(NamedTuple):
    """Which results count now. Built from Postgres, where metrics and agents live."""

    live: Sequence[tuple[int, int]]  # (metric id, the scoring version dashboards count)
    agents: Sequence[int]  # the project's agents: a result of any other (deleted) one counts as "no agent"
    excluded: Sequence[tuple[int, int]] = ()  # (metric id, agent id) pairs that do not count; agent 0 is "no agent"
    # the metrics that decide a conversation's verdict; None: all of them (one metric alone: its own pass or fail)
    deciding: Optional[Sequence[int]] = None
    informational: Sequence[int] = ()  # metrics whose results neither pass nor fail, whatever their rows hold


class ScoreScope(NamedTuple):
    """The results a dashboard counts: those of whole conversations, never of single steps."""

    project_id: int
    rule: CountRule
    start: Optional[datetime] = None  # inclusive
    end: Optional[datetime] = None  # exclusive
    tz: str = "UTC"  # days are local to it
    environments: Optional[Sequence[str]] = ("production", "unknown")  # None: all
    agent_id: Optional[int] = None  # 0: conversations of no agent
    left_out: Sequence[int] = ()  # conversations that do not count: those not copied yet, whatever a broken-off write left here
    up_to: Optional[int] = None  # nor do those with a higher id: the copy of older results has not reached them


class ScoreTally(NamedTuple):
    passed: int  # with a pass rule, as `failed`: the rate is passed / (passed + failed)
    failed: int
    errored: int
    not_applicable: int
    not_derivable: int
    measured: int  # has a pass or fail state, with or without a pass rule
    value_sum: float  # of the numeric values; yes and no are not numbers
    value_count: int


class MetricDay(NamedTuple):
    day: date
    metric_id: int
    tally: ScoreTally


class SliceRow(NamedTuple):
    group: dict[str, Any]  # by the names asked for; None: no agent, or the metadata key is missing
    tally: ScoreTally


class ScoreSlice(NamedTuple):
    rows: list[SliceRow]  # the largest groups first
    truncated: bool


class ValueCount(NamedTuple):
    """Conversations where a metric gave this value, and how many of them passed or failed as a whole."""

    metric_id: int
    value: Any
    conversations: int
    passed: int
    failed: int


class MetadataCount(NamedTuple):
    key: str
    value: str
    conversations: int
    passed: int
    failed: int


class TraceHead(NamedTuple):
    trace_id: str
    started_at: datetime
    conversation_id: int


class TraceSpan(NamedTuple):
    conversation_id: int
    span: Span


T = TypeVar("T")


_clients: dict[tuple[str, float], Client] = {}
_lock = threading.Lock()
_bulk: ContextVar[bool] = ContextVar("analytics_bulk", default=False)
_Held = dict[tuple[str, tuple[str, ...]], list[list[Any]]]  # (table, columns) -> rows not sent yet
_together: ContextVar[Optional[_Held]] = ContextVar("analytics_together", default=None)
_pages = threading.BoundedSemaphore(PAGES_AT_ONCE)
_counts = threading.BoundedSemaphore(COUNTS_AT_ONCE)
_beside = ThreadPoolExecutor(PAGES_AT_ONCE, thread_name_prefix="analytics")


@contextmanager
def page() -> Iterator[None]:
    """A request whose answer waits for ClickHouse. Only so many at once, so a slow ClickHouse never holds every request
    thread and the rest of the app keeps answering."""
    if not _pages.acquire(timeout=PAGE_WAIT_S):
        raise Busy("Too many pages are being worked out right now. Try again in a moment.")
    try:
        yield
    finally:
        _pages.release()


def beside(ask: Callable[[], T]) -> Future[T]:
    """Ask ClickHouse in another thread while the caller asks Postgres. One per `page`."""
    return _beside.submit(ask)


@contextmanager
def bulk() -> Iterator[None]:
    """Inserts in this block are batches written at once (the backfill), not collected by the server."""
    token = _bulk.set(True)
    try:
        yield
    finally:
        _bulk.reset(token)


@contextmanager
def together() -> Iterator[None]:
    """Inserts in this block are sent when it ends, one per table, and none when it raises. Every insert is a file part.
    Reads inside the block do not see them."""
    held: _Held = {}
    token = _together.set(held)
    try:
        yield
    finally:
        _together.reset(token)
    with bulk():
        for (table, columns), rows in held.items():
            _insert(table, columns, rows)


@contextmanager
def _guard(what: str = "The store of conversations and results does not answer right now. Try again in a moment.") -> Iterator[None]:
    try:
        yield
    except DataError:  # a value no column can hold: asking again cannot help, so it is not "unavailable"
        raise
    except _FAILURES as exc:
        log.warning("ClickHouse did not answer (%s)", type(exc).__name__)
        raise AnalyticsUnavailable(what) from exc


def _client(limit_s: Optional[float] = None) -> Client:
    """The client whose answers may take `limit_s`. It waits a little longer, so the server's own limit is met first."""
    url, wait_s = settings.clickhouse_url, limit_s + 5 if limit_s else settings.clickhouse_timeout_s
    with _lock:
        if (client := _clients.get((url, wait_s))) is not None:
            return client
    # not under the lock: a server that does not answer would keep every other caller waiting in line
    parts = urlsplit(url)
    made = clickhouse_connect.get_client(
        host=parts.hostname or "localhost", port=parts.port or (8443 if parts.scheme == "https" else 8123), secure=parts.scheme == "https",
        username=unquote(parts.username or "default"), password=unquote(parts.password or ""), database=parts.path.strip("/") or "default",
        connect_timeout=settings.clickhouse_timeout_s, send_receive_timeout=wait_s,
        form_encode_query_params=True,  # in the body: a list of ids does not fit in an address
        autogenerate_session_id=False)  # one client serves every thread
    with _lock:
        return _clients.setdefault((url, wait_s), made)


def reset() -> None:
    """Forget the connections (a changed CLICKHOUSE_URL, tests)."""
    with _lock:
        _clients.clear()


def _query(sql: str, parameters: Optional[dict[str, Any]] = None, settings_: Optional[dict[str, Any]] = None,
           limit_s: Optional[float] = None) -> list[dict[str, Any]]:
    # the server stops too, instead of working on for a caller that has gone
    limits = {"max_execution_time": max(1, round(limit_s or settings.clickhouse_timeout_s))}
    with _guard(_UNREADABLE):
        result = _client(limit_s).query(sql, parameters=parameters, settings={**limits, **(settings_ or {})})
        return [dict(zip(result.column_names, row)) for row in result.result_rows]


def _count(sql: str, parameters: dict[str, Any]) -> list[dict[str, Any]]:
    """A query over a period. A conversation's rows are all in one partition, so FINAL need not compare partitions. Only a few
    run at once and the others wait their turn, which with several large pages is also faster than all together."""
    if not _counts.acquire(timeout=COUNT_LIMIT_S):
        raise AnalyticsUnavailable(_UNREADABLE)
    try:
        return _query(sql, parameters, {"do_not_merge_across_partitions_select_final": 1}, COUNT_LIMIT_S)
    finally:
        _counts.release()


def _command(sql: str, parameters: Optional[dict[str, Any]] = None, limit_s: Optional[float] = None) -> None:
    with _guard():
        _client(limit_s).command(sql, parameters=parameters)


def _insert(table: str, columns: Sequence[str], rows: list[list[Any]]) -> None:
    if not rows:
        return
    if (held := _together.get()) is not None:
        held.setdefault((table, tuple(columns)), []).extend(rows)
        return
    how = {"async_insert": 0} if _bulk.get() else {"async_insert": 1, "wait_for_async_insert": 1, "async_insert_busy_timeout_max_ms": 50}
    with _guard():
        _client().insert(table, rows, column_names=list(columns), settings=how)


_MOVING = "eval_scores_moving"  # the new table while rows are copied into it; after the swap, the old one
# The copy takes the rows a few at a time: as one stream it passes a query's 1 GiB from some 200,000 results on.
_MOVE_SETTINGS = ("max_partitions_per_insert_block = 0, max_threads = 1, max_insert_threads = 1, max_block_size = 8192, "
                  "min_insert_block_size_rows = 65536, min_insert_block_size_bytes = 33554432, max_insert_delayed_streams_for_parallel_write = 0")
# It also takes them in several statements, and lets the merges of one finish before the next: the new parts of a single
# statement over long texts are more than the server can merge at once.
_MOVE_BYTES = 1 << 30  # of rows, uncompressed, that one statement takes
_MOVE_KEY = "(project_id, toDate(conversation_started_at), conversation_id)"  # how the sorting key starts, old and new
# The rows from a key on, or before it. Spelled out: ClickHouse does not look a comparison of two tuples up in the sorting key.
_MOVE_SIDE = ("(project_id {far} {{{n}_p:UInt32}} OR project_id = {{{n}_p:UInt32}} AND (toDate(conversation_started_at) {far} {{{n}_d:Date}} "
              "OR toDate(conversation_started_at) = {{{n}_d:Date}} AND conversation_id {near} {{{n}_c:UInt64}}))")
_MERGE_WAIT_S = 15 * 60  # for the merges after one statement
_MERGE_POLL_S = 1.0
_MERGE_QUIET = 3  # looks in a row that find none: one is not chosen the moment its parts are there


def init_schema(chat_agents: Sequence[int] = ()) -> None:
    """Create the tables. Run by app.migrate, never by a worker. `chat_agents`: the ids of the agents whose channel is chat."""
    _command(CONVERSATIONS_DDL)
    _command(STEPS_DDL)
    _move_scores(chat_agents)
    _command(SCORES_DDL)
    _set_chat("metadata['channel'] IN {text:Array(String)}", {"text": list(TEXT_CHANNELS)})


def _set_chat(which: str, params: dict[str, Any]) -> None:
    """Rows written before the one channel rule copied the column, which defaults to voice (bucket3-contract.md §2.8).
    Nothing writes a conversation again once it is copied, so they are corrected here. Does nothing when none is wrong."""
    wrong = f"channel != 'chat' AND {which}"
    for table in ("conversations", "eval_scores"):
        if _query(f"SELECT 1 AS x FROM {table} WHERE {wrong} LIMIT 1", params, limit_s=UPKEEP_LIMIT_S):
            _command(f"ALTER TABLE {table} UPDATE channel = 'chat' WHERE {wrong} SETTINGS mutations_sync = 1", params, limit_s=ERASE_LIMIT_S)


def _move_scores(chat_agents: Sequence[int]) -> None:
    """An eval_scores from before run kinds has another sorting key, so it cannot be altered: its rows are copied into a new
    table inside ClickHouse, a range of the sorting key at a time, and the two swap names (bucket3-contract.md §4.5).
    Stopped at any point, the next start finishes it: the old table is whole until the swap, and what is left under the
    other name is dropped, so no row is lost or doubled. Not from Postgres, which holds only the newest result of each
    metric."""
    old = [r["name"] for r in _query("SELECT name FROM system.columns WHERE database = currentDatabase() AND table = 'eval_scores' "
                                     "ORDER BY position")]
    _command(f"DROP TABLE IF EXISTS {_MOVING} SYNC")
    if not old or "run_kind" in old:
        return
    # A chat agent's conversations that name no channel were stored as voice. Corrected only here, while the old table says
    # this is the upgrade: at a later start the agent's channel may have changed, and no stored conversation follows it.
    if chat_agents:
        _set_chat("metadata['channel'] = '' AND agent_id IN {agents:Array(UInt32)}", {"agents": list(chat_agents)})
    _command(SCORES_DDL.replace("eval_scores", _MOVING, 1))
    # an older quote is (step_idx, quote, timestamp)
    copied = ["arrayMap(q -> ('supporting', 'step', q.1, q.2, 'none', q.3, ''), quotes)" if name == "quotes" else name for name in old]
    for where, params in _move_ranges():
        _command(f"INSERT INTO {_MOVING} ({', '.join(old)}, run_kind, run_scope_id, role) "
                 f"SELECT {', '.join(copied)}, 'live', 0, 'observational' FROM eval_scores WHERE {where} "
                 f"SETTINGS {_MOVE_SETTINGS}", params, limit_s=ERASE_LIMIT_S)
        _wait_for_merges(_MOVING)
    # Until the new one is under the name: a request resent after a dropped connection swaps them back, and the drop
    # would then take the new table and leave the old one in use.
    while not _query("SELECT 1 AS x FROM system.columns WHERE database = currentDatabase() AND table = 'eval_scores' AND name = 'run_kind'"):
        _command(f"EXCHANGE TABLES eval_scores AND {_MOVING}")
    _command(f"DROP TABLE IF EXISTS {_MOVING} SYNC")


def _move_ranges() -> list[tuple[str, dict[str, Any]]]:
    """The old table cut along its sorting key into pieces of about _MOVE_BYTES, each a condition and its values. Every row
    meets exactly one, whatever the table has merged meanwhile, and no conversation is cut: a larger one is one piece."""
    starts = [r["first"] for r in _query(
        "SELECT min(key) AS first FROM (SELECT key, sum(bytes) OVER (ORDER BY key) - bytes AS before FROM "
        f"(SELECT {_MOVE_KEY} AS key, sum(byteSize(*)) AS bytes FROM eval_scores GROUP BY key)) "
        "GROUP BY intDiv(before, {size:UInt64}) ORDER BY first",
        {"size": _MOVE_BYTES}, {"max_threads": 1}, ERASE_LIMIT_S)]
    edges = [None, *starts[1:], None]  # the first and the last are open
    ranges = []
    for low, high in zip(edges, edges[1:]):
        where, params = [], {}
        for name, far, near, edge in (("low", ">", ">=", low), ("high", "<", "<", high)):
            if edge is not None:
                where.append(_MOVE_SIDE.format(n=name, far=far, near=near))
                params |= {f"{name}_p": edge[0], f"{name}_d": edge[1], f"{name}_c": edge[2]}
        ranges.append((" AND ".join(where) or "1", params))
    return ranges


def _wait_for_merges(table: str) -> None:
    """Until ClickHouse merges nothing of `table`."""
    quiet, until = 0, time.monotonic() + _MERGE_WAIT_S
    while quiet < _MERGE_QUIET:
        if time.monotonic() >= until:
            raise AnalyticsUnavailable(f"The upgrade of the results table waited {_MERGE_WAIT_S // 60} minutes for ClickHouse to finish merging "
                                       f"{table}. Nothing is lost. Look at system.merges and the ClickHouse log, then start again.")
        running = _query("SELECT count() AS n FROM system.merges WHERE database = currentDatabase() AND table = {name:String}", {"name": table})[0]["n"]
        quiet = 0 if running else quiet + 1
        time.sleep(_MERGE_POLL_S)


def ping() -> str:
    """The server's version."""
    with _guard():
        return str(_client().command("SELECT version()"))


def health() -> tuple[str, list[str], list[str]]:
    """For the doctor, read only: the version, the tables that exist, and why each failing mutation fails."""
    limited = {"readonly": 1, "max_execution_time": 3}
    try:
        version = _query("SELECT version() AS v", settings_=limited)[0]["v"]
    except AnalyticsUnavailable as exc:  # an operator reads this one
        raise AnalyticsUnavailable(f"it does not answer ({type(exc.__cause__).__name__})") from exc.__cause__
    tables = [r["name"] for r in _query("SELECT name FROM system.tables WHERE database = currentDatabase() AND name IN {t:Array(String)}",
                                        {"t": list(TABLES)}, limited)]
    failing = [r["latest_fail_reason"] for r in _query(
        "SELECT latest_fail_reason FROM system.mutations WHERE database = currentDatabase() AND NOT is_done AND latest_fail_reason != ''",
        settings_=limited)]
    return str(version), tables, failing


def _utc(at: datetime) -> datetime:
    return at.replace(tzinfo=timezone.utc) if at.tzinfo is None else at.astimezone(timezone.utc)


def _json(value: Any) -> str:
    return "" if value is None else json.dumps(value, ensure_ascii=False, default=str)


def _load(text: str) -> Any:
    return json.loads(text) if text else None


def flatten_metadata(d: dict[str, Any]) -> dict[str, str]:
    """The scalar values of `d` as text, nested keys joined with a dot: at most 64 keys of 256 characters a value."""
    out: dict[str, str] = {}

    def walk(prefix: str, value: Any) -> None:
        if len(out) >= 64 or value is None or isinstance(value, (list, tuple)):
            return
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{prefix}.{key}" if prefix else str(key), inner)
        else:
            out[prefix[:256]] = (str(value).lower() if isinstance(value, bool) else str(value))[:256]

    walk("", d)
    return out


def write_conversation(ref: ConversationRef, fact: ConversationFact) -> None:
    row = fact.model_dump()
    row.update(project_id=ref.project_id, conversation_id=ref.id, content_version=ref.content_version, started_at=_utc(ref.started_at),
               ended_at=_utc(fact.ended_at) if fact.ended_at else None, has_human_handoff=int(fact.has_human_handoff),
               has_recording=int(fact.has_recording))
    _insert("conversations", list(row), [list(row.values())])


def read_fact(ref: ConversationRef) -> Optional[ConversationFact]:
    """The summary row of the version the ref points at."""
    for _, params, where in _by_project([ref], "conversations"):
        rows = _query(f"SELECT * EXCEPT written_at FROM conversations FINAL WHERE {where} AND content_version = {{v:UInt64}}",
                      {**params, "v": ref.content_version})
        if rows:
            return ConversationFact(**rows[0])
    return None


def same_fact(left: ConversationFact, right: ConversationFact) -> bool:
    """Whether two summaries would be stored the same, whatever their versions."""

    def stored(fact: ConversationFact) -> dict[str, Any]:
        row = fact.model_dump(exclude={"content_version", "tags", "metadata"})
        for name in ("started_at", "ended_at"):
            row[name] = _utc(row[name]).replace(microsecond=0) if row[name] else None
        return {**row, "tags": list(fact.tags), "metadata": dict(fact.metadata), "cost_usd": round(fact.cost_usd, 9)}

    return stored(left) == stored(right)


def carry_scores(ref: ConversationRef, from_version: Optional[int], inputs_sha256: str) -> None:
    """Results made on `from_version` from these very inputs count for ref.content_version too."""
    current = [r.model_copy(update={"content_version": ref.content_version}) for r in read_scores([ref])[ref.id]
               if r.content_version == from_version and r.details.get("inputs_sha256") == inputs_sha256]
    write_scores(current)


def _row(ref: ConversationRef, step: Step, version: int) -> list[Any]:
    f: dict[str, Any] = {name: "" for name in _STEP_COLUMNS}
    f.update(project_id=ref.project_id, conversation_id=ref.id, conversation_started_at=_utc(ref.started_at), content_version=version,
             idx=step.idx, step_key=str(step.idx), kind=step.kind, start_ms=step.start_ms, end_ms=step.end_ms, span_id=step.span_id or "",
             span_started_at=None, span_ended_at=None, tokens_in=None, tokens_out=None,
             tokens_reasoning=None, tokens_cached=None, cost_usd=None, interrupted=None, attachments="[]",
             metadata=json.dumps(step.metadata, ensure_ascii=False, default=str))
    if isinstance(step, Turn):
        f.update(role=step.role, content=step.content, speaker_name=step.speaker_name or "", heard_content=step.heard_content or "",
                 interrupted=None if step.interrupted is None else int(step.interrupted),
                 attachments=json.dumps(step.attachments, ensure_ascii=False, default=str))
    elif isinstance(step, ToolCall):
        f.update(call_id=step.call_id, tool_name=step.name, arguments=_json(step.arguments))
    elif isinstance(step, ToolResult):
        f.update(call_id=step.call_id, tool_name=step.name, result_status=step.status, result=_json(step.result), error=step.error or "")
    elif isinstance(step, Retrieval):
        f.update(query=step.query, documents=_json(step.documents))
    elif isinstance(step, InternalNote):
        f.update(author=step.author, content=step.content)
    else:
        f.update(idx=0, step_key=f"{step.trace_id}:{step.span_id}", trace_id=step.trace_id, parent_span_id=step.parent_span_id or "",
                 span_name=step.name, span_kind=step.span_kind, span_status=step.status, span_started_at=_utc(step.started_at),
                 span_ended_at=_utc(step.ended_at) if step.ended_at else None, model=step.model or "", tokens_in=step.tokens_in,
                 tokens_out=step.tokens_out, tokens_reasoning=step.tokens_reasoning, tokens_cached=step.tokens_cached, cost_usd=step.cost_usd,
                 input=step.input, output=step.output,
                 metadata=json.dumps({"attributes": step.attributes, "events": step.events, "step_metadata": step.metadata}, ensure_ascii=False,
                                     default=str))
    return [f[name] for name in _STEP_COLUMNS]


def write_steps(ref: ConversationRef, steps: Sequence[Step]) -> None:
    """All steps except spans, under ref.content_version."""
    _insert("conversation_steps", _STEP_COLUMNS, [_row(ref, s, ref.content_version) for s in steps if not isinstance(s, Span)])


def write_spans(ref: ConversationRef, spans: Sequence[Span]) -> None:
    """Under content_version 0 and keyed by trace and span id, so a resent batch replaces itself."""
    _insert("conversation_steps", _STEP_COLUMNS, [_row(ref, s, 0) for s in spans])


def _step(row: dict[str, Any]) -> Step:
    kind = row["kind"]
    extra = json.loads(row["metadata"] or "{}")
    common: dict[str, Any] = {"idx": row["idx"], "start_ms": row["start_ms"], "end_ms": row["end_ms"], "span_id": row["span_id"] or None,
                              "metadata": (extra.get("step_metadata") or {}) if kind == "span" else extra}
    if kind == "turn":
        return Turn(role=row["role"], content=row["content"], speaker_name=row["speaker_name"] or None,
                    heard_content=row["heard_content"] or None,
                    interrupted=None if row["interrupted"] is None else bool(row["interrupted"]),
                    attachments=_load(row["attachments"]) or [], **common)
    if kind == "tool_call":
        return ToolCall(call_id=row["call_id"], name=row["tool_name"], arguments=_load(row["arguments"]), **common)
    if kind == "tool_result":
        return ToolResult(call_id=row["call_id"], name=row["tool_name"], status=row["result_status"], result=_load(row["result"]),
                          error=row["error"] or None, **common)
    if kind == "retrieval":
        return Retrieval(query=row["query"], documents=_load(row["documents"]) or [], **common)
    if kind == "note":
        return InternalNote(author=row["author"], content=row["content"], **common)
    return Span(trace_id=row["trace_id"], parent_span_id=row["parent_span_id"] or None, name=row["span_name"], span_kind=row["span_kind"],
                status=row["span_status"], started_at=_utc(row["span_started_at"]),
                ended_at=_utc(row["span_ended_at"]) if row["span_ended_at"] else None, model=row["model"] or None, tokens_in=row["tokens_in"],
                tokens_out=row["tokens_out"], tokens_reasoning=row["tokens_reasoning"], tokens_cached=row["tokens_cached"],
                cost_usd=row["cost_usd"], input=row["input"], output=row["output"], attributes=extra.get("attributes") or {},
                events=extra.get("events") or [], **{**common, "span_id": row["span_id"]})


def _by_project(refs: Sequence[ConversationRef], table: str = "eval_scores") -> Iterator[tuple[list[ConversationRef], dict[str, Any], str]]:
    """The refs of each project, a thousand at a time, with the filter that selects their rows."""
    grouped: defaultdict[int, list[ConversationRef]] = defaultdict(list)
    for ref in refs:
        grouped[ref.project_id].append(ref)
    where = f"project_id = {{p:UInt32}} AND toDate({_STARTED[table]}) IN {{days:Array(Date)}} AND conversation_id IN {{ids:Array(UInt64)}}"
    for project_id, all_of_it in grouped.items():
        for mine in (all_of_it[i:i + _REFS_AT_ONCE] for i in range(0, len(all_of_it), _REFS_AT_ONCE)):
            yield mine, {"p": project_id, "days": sorted({_utc(r.started_at).date() for r in mine}), "ids": [r.id for r in mine]}, where


def _steps(refs: Sequence[ConversationRef], columns: str, which: str) -> dict[int, list[Step]]:
    out: dict[int, list[Step]] = {ref.id: [] for ref in refs}
    for mine, params, where in _by_project(refs, "conversation_steps"):
        rows = _query(f"SELECT {columns} FROM conversation_steps FINAL WHERE {where} AND ({which}(conversation_id, content_version) IN "
                      "{at:Array(Tuple(UInt64, UInt64))}) ORDER BY conversation_id, idx = 0, idx, span_started_at, step_key",
                      {**params, "at": [(r.id, r.content_version) for r in mine]})
        for row in rows:
            out[row["conversation_id"]].append(_step(row))
    return out


def read_steps(refs: Sequence[ConversationRef]) -> dict[int, list[Step]]:
    """Each conversation's steps at the version its ref points at, in order, then its spans by start time."""
    return _steps(refs, "*", "content_version = 0 OR ")


def read_transcripts(refs: Sequence[ConversationRef]) -> dict[int, list[Step]]:
    """`read_steps` without the spans, whose inputs and outputs can be large: for many conversations at once."""
    return _steps(refs, "* EXCEPT (input, output)", "content_version > 0 AND ")


def read_spans(ref: ConversationRef) -> list[Span]:
    """A conversation's spans by start time."""
    return [s for s in _steps([ref._replace(content_version=0)], "*", "")[ref.id] if isinstance(s, Span)]


def turn_counts(refs: Sequence[ConversationRef]) -> dict[int, int]:
    """How many turns the AI agent and the caller spoke, at the version each ref points at."""
    out = {ref.id: 0 for ref in refs}
    for mine, params, where in _by_project(refs, "conversation_steps"):
        for row in _query(f"SELECT conversation_id, count() AS n FROM conversation_steps FINAL WHERE {where} AND kind = 'turn' "
                          "AND role IN ('assistant', 'user') AND (conversation_id, content_version) IN {at:Array(Tuple(UInt64, UInt64))} "
                          "GROUP BY conversation_id", {**params, "at": [(r.id, r.content_version) for r in mine]}):
            out[row["conversation_id"]] = row["n"]
    return out


def first_customer_turns(refs: Sequence[ConversationRef]) -> dict[int, str]:
    """What the caller said first, as stored (masked as it is), "" for a conversation where they said nothing. One question for
    the page that carries only that turn, not the conversations."""
    out = {ref.id: "" for ref in refs}
    for mine, params, where in _by_project(refs, "conversation_steps"):
        for row in _query(f"SELECT conversation_id, argMin(content, idx) AS first FROM conversation_steps FINAL WHERE {where} AND kind = 'turn' "
                          "AND role = 'user' AND (conversation_id, content_version) IN {at:Array(Tuple(UInt64, UInt64))} "
                          "GROUP BY conversation_id", {**params, "at": [(r.id, r.content_version) for r in mine]}):
            out[row["conversation_id"]] = row["first"] or ""
    return out


def write_scores(rows: Sequence[ScoreRecord]) -> None:
    columns = list(ScoreRecord.model_fields)
    data: list[list[Any]] = []
    for record in rows:
        f = {name: getattr(record, name) for name in columns}
        f["conversation_started_at"] = _utc(record.conversation_started_at)
        f["created_at"] = _utc(record.created_at)
        f["value"] = json.dumps(record.value, ensure_ascii=False, default=str)
        f["details"] = json.dumps(record.details, ensure_ascii=False, default=str)
        f["tools"] = json.dumps(record.tools, ensure_ascii=False, default=str)
        f["quotes"] = [(q.role, q.source, q.step_idx, q.quote, q.match, q.timestamp, q.field) for q in record.quotes]
        f["has_rule"] = int(record.has_rule)
        data.append([f[name] for name in columns])
    _insert("eval_scores", columns, data)


def _record(row: dict[str, Any]) -> ScoreRecord:
    row["value"] = json.loads(row["value"])
    row["details"] = json.loads(row["details"])
    row["tools"] = json.loads(row["tools"])
    row["quotes"] = [q if isinstance(q, dict) else dict(zip(Quote.model_fields, q)) for q in row["quotes"]]
    row["conversation_started_at"] = _utc(row["conversation_started_at"])
    row["created_at"] = _utc(row["created_at"])
    return ScoreRecord(**row)


def read_scores(refs: Sequence[ConversationRef], *, metric_ids: Optional[Sequence[int]] = None, scoped: bool = False) -> dict[int, list[ScoreRecord]]:
    """Every metric's row (or only these metrics') at every scoring version, by conversation; a row of a scoped run only when
    `scoped`."""
    out: dict[int, list[ScoreRecord]] = {ref.id: [] for ref in refs}
    asked = "" if metric_ids is None else " AND metric_id IN {metrics:Array(UInt32)}"
    for _, params, where in _by_project(refs):
        for row in _query(f"SELECT * EXCEPT written_at FROM eval_scores FINAL WHERE {where} AND {'1' if scoped else _COUNTS_HERE}{asked} "
                          "ORDER BY conversation_id, metric_id, scoring_version",
                          params if metric_ids is None else {**params, "metrics": list(metric_ids)}):
            out[row["conversation_id"]].append(_record(row))
    return out


def read_run(refs: Sequence[ConversationRef], run_id: int) -> dict[int, list[ScoreRecord]]:
    """The rows one run keeps to itself (a comparison's, bucket3-contract.md §12.1), by conversation."""
    out: dict[int, list[ScoreRecord]] = {ref.id: [] for ref in refs}
    for _, params, where in _by_project(refs):
        for row in _query(f"SELECT * EXCEPT written_at FROM eval_scores FINAL WHERE {where} AND run_scope_id = {{run:UInt64}} "
                          "ORDER BY conversation_id, metric_id, scoring_version", {**params, "run": run_id}):
            out[row["conversation_id"]].append(_record(row))
    return out


_COUNTS_HERE = "run_scope_id = 0"  # a draft, calibration or replay result stays inside its run (bucket3-contract.md §5.1)
# the result of a conversation, not of one of its steps
_WHOLE = f"{_COUNTS_HERE} AND target_step_idx = 0 AND target_span_id = ''"
_LIVE = "(metric_id, scoring_version) IN {live:Array(Tuple(UInt32, UInt32))}"
_UP_TO_LIVE = ("metric_id IN {metrics:Array(UInt32)} "
               "AND scoring_version <= transform(metric_id, {metrics:Array(UInt32)}, {versions:Array(UInt32)}, toUInt32(0))")
_AGENT = "if(agent_id IN {agents:Array(UInt32)}, agent_id, 0)"  # a deleted agent's number stays on its rows
# whether a row passes or fails: by the metric's role now, so that a change of role rewrites no row (needs _applies' parameters)
_RULED = "has_rule = 1 AND metric_id NOT IN {informational:Array(UInt32)}"
_VALUES_AT_ONCE = 5000  # ClickHouse takes 128 KB in one parameter


def _versions(live: Sequence[tuple[int, int]]) -> dict[str, Any]:
    return {"live": list(live), "metrics": [m for m, _ in live], "versions": [v for _, v in live]}


def _one_of(what: str, name: str, kind: str, values: Sequence[Any]) -> tuple[str, dict[str, Any]]:
    """`what IN values`, for a list of any length."""
    parts = {f"{name}{i}": list(values[i:i + _VALUES_AT_ONCE]) for i in range(0, max(1, len(values)), _VALUES_AT_ONCE)}
    return "(" + " OR ".join(f"{what} IN {{{part}:Array({kind})}}" for part in parts) + ")", parts


def _applies(rule: CountRule) -> tuple[str, dict[str, Any]]:
    excluded, params = _one_of(f"(metric_id, {_AGENT})", "excluded", "Tuple(UInt32, UInt32)", rule.excluded)
    return f"NOT {excluded}", {**_versions(rule.live), "agents": list(rule.agents), "informational": list(rule.informational), **params}


def newest_scores(refs: Sequence[ConversationRef], live: Sequence[tuple[int, int]]) -> dict[int, list[ScoreRecord]]:
    """Each metric's newest result up to its live version, by conversation. A metric that is not in `live` is left out."""
    out: dict[int, list[ScoreRecord]] = {ref.id: [] for ref in refs}
    if not live:
        return out
    for _, params, where in _by_project(refs):
        for row in _query(f"SELECT * EXCEPT written_at FROM eval_scores FINAL WHERE {where} AND {_WHOLE} AND {_UP_TO_LIVE} "
                          "ORDER BY conversation_id, metric_id, scoring_version DESC LIMIT 1 BY conversation_id, metric_id",
                          {**params, **_versions(live)}):
            out[row["conversation_id"]].append(_record(row))
    return out


def failed_metrics(refs: Sequence[ConversationRef], rule: CountRule) -> dict[int, list[str]]:
    """The names of the metrics that decide and that each conversation failed, in the order they were scored: why it counts as failed."""
    out: dict[int, list[str]] = {ref.id: [] for ref in refs}
    if not rule.live:
        return out
    applies, counted = _applies(rule)
    if rule.deciding is not None:
        decides, ids = _one_of("metric_id", "deciding", "UInt32", rule.deciding)
        applies, counted = f"{applies} AND {decides}", {**counted, **ids}
    for _, params, where in _by_project(refs):
        for row in _query("SELECT conversation_id, metric_name FROM (SELECT conversation_id, metric_id, metric_name, state, has_rule, created_at "
                          f"FROM eval_scores FINAL WHERE {where} AND {_WHOLE} AND {_UP_TO_LIVE} AND {applies} "
                          "ORDER BY conversation_id, metric_id, scoring_version DESC LIMIT 1 BY conversation_id, metric_id) "
                          f"WHERE state = 'fail' AND {_RULED} ORDER BY conversation_id, created_at, metric_id", {**params, **counted}):
            out[row["conversation_id"]].append(row["metric_name"])
    return out


def _full_second(end: Optional[datetime]) -> Optional[datetime]:
    """Starts are kept to the second: a period that ends within one has that whole second in it. Lists ask Postgres too, which
    knows the rest."""
    if end is None or not end.microsecond:
        return end
    return min(end + timedelta(seconds=1, microseconds=-end.microsecond), LAST_START)


def _in_scope(scope: ScoreScope, versions: str = _LIVE) -> tuple[str, dict[str, Any]]:
    """The filter of a dashboard's results, and its parameters."""
    applies, params = _applies(scope.rule)
    where = ["project_id = {p:UInt32}", _WHOLE, versions, applies]
    params |= {"p": scope.project_id, "tz": scope.tz}
    for name, sign, at in (("start", ">=", scope.start), ("end", "<", _full_second(scope.end))):
        if at is not None:
            params |= {name: _utc(at), f"{name}_day": _utc(at).date()}  # the day selects the partitions
            where += [f"toDate(conversation_started_at) {sign[0]}= {{{name}_day:Date}}",
                      f"conversation_started_at {sign} {{{name}:DateTime('UTC')}}"]
    if scope.environments is not None:
        params["environments"] = list(scope.environments)
        where.append("environment IN {environments:Array(String)}")
    if scope.agent_id is not None:
        params["agent"] = scope.agent_id
        where.append(f"{_AGENT} = {{agent:UInt32}}")
    if scope.up_to is not None:
        params["up_to"] = scope.up_to
        where.append("conversation_id <= {up_to:UInt64}")
    if scope.left_out:
        left_out, ids = _one_of("conversation_id", "left_out", "UInt64", scope.left_out)
        where.append(f"NOT {left_out}")
        params |= ids
    return " AND ".join(where), params


# a result without a value passed nothing; `true` and `false` are also stored as 1 and 0 and are not averaged
# sumKahan: a plain sum of decimals drifts, and an average that ends in 5 is then rounded the other way
_NUMBER = "state IN ('pass', 'fail') AND value_num IS NOT NULL AND value NOT IN ('true', 'false')"
_TALLY = f"""countIf(state = 'pass' AND {_RULED} AND value != 'null') AS passed, countIf(state = 'fail' AND {_RULED}) AS failed,
    countIf(state = 'error') AS errored, countIf(state = 'not_applicable') AS not_applicable, countIf(state = 'not_derivable') AS not_derivable,
    countIf(state IN ('pass', 'fail')) AS measured, sumKahanIf(ifNull(value_num, 0), {_NUMBER}) AS value_sum, countIf({_NUMBER}) AS value_count"""


def _tally(row: dict[str, Any]) -> ScoreTally:
    return ScoreTally(*(row[name] for name in ScoreTally._fields))


def count_scores(scope: ScoreScope) -> list[MetricDay]:
    """Results by metric and local day."""
    where, params = _in_scope(scope)
    rows = _count(f"SELECT toDate(conversation_started_at, {{tz:String}}) AS day, metric_id, {_TALLY} FROM eval_scores FINAL WHERE {where} "
                  "GROUP BY day, metric_id ORDER BY day, metric_id", params)
    return [MetricDay(r["day"], r["metric_id"], _tally(r)) for r in rows]


def edited_since(scope: ScoreScope) -> set[int]:
    """The metrics that have results in this period from before their live version."""
    where, params = _in_scope(scope, _UP_TO_LIVE)
    return {r["metric_id"] for r in _count(f"SELECT DISTINCT metric_id FROM eval_scores FINAL WHERE {where} AND NOT {_LIVE}", params)}


# what /scores/slice can group by, and nothing else: a name from a request is never part of the SQL
_DIMENSIONS = {"day": "toDate(conversation_started_at, {tz:String})", "agent_id": f"nullIf({_AGENT}, 0)", "agent_version": "agent_version",
               "environment": "environment", "channel": "if(channel = 'chat', 'text', channel)",  # stored as chat, shown as text
               "source": "source", "metric_id": "metric_id"}
_METADATA_DIMENSION = re.compile(r"metadata\.([a-zA-Z0-9_.-]{1,64})")
MAX_GROUPINGS = 3
MAX_GROUPS = 1000


def slice_scores(scope: ScoreScope, group_by: Sequence[str]) -> ScoreSlice:
    """Results by up to three dimensions: `_DIMENSIONS`, or `metadata.<key>`."""
    where, params = _in_scope(scope)
    if not 1 <= len(group_by) <= MAX_GROUPINGS or len(set(group_by)) != len(group_by):
        raise Invalid(f"group_by takes 1 to {MAX_GROUPINGS} different dimensions.")
    columns: list[str] = []
    for i, name in enumerate(group_by):
        if (expression := _DIMENSIONS.get(name)) is None:
            if not (match := _METADATA_DIMENSION.fullmatch(name)):
                raise Invalid(f"group_by must be one of {', '.join(_DIMENSIONS)}, or metadata.<key>.")
            params[f"key{i}"] = match[1]
            expression = f"if(mapContains(metadata, {{key{i}:String}}), metadata[{{key{i}:String}}], NULL)"
        columns.append(f"{expression} AS g{i}")
    groups = ", ".join(f"g{i}" for i in range(len(columns)))
    rows = _count(f"SELECT {', '.join(columns)}, {_TALLY} FROM eval_scores FINAL WHERE {where} GROUP BY {groups} "
                  f"ORDER BY count() DESC, {groups} LIMIT {MAX_GROUPS + 1}", params)
    return ScoreSlice([SliceRow({name: r[f"g{i}"] for i, name in enumerate(group_by)}, _tally(r)) for r in rows[:MAX_GROUPS]],
                      len(rows) > MAX_GROUPS)


def _verdicts(scope: ScoreScope, expert_failed: Sequence[int]) -> tuple[str, dict[str, Any]]:
    """A subquery: each conversation's verdict by the rule of eval/verdict.call_outcome, as a number: 3 failed, 2 incomplete,
    1 passed, 0 not scored. After a prompt edit a conversation keeps its verdict until it is scored again, so this reads the
    newest result up to the live version. `expert_failed`: conversations an expert's note failed, which only Postgres knows."""
    where, params = _in_scope(scope, _UP_TO_LIVE)
    noted, ids = _one_of("conversation_id", "expert_failed", "UInt64", expert_failed)
    result = f"multiIf(NOT ({_RULED}), 0, state = 'fail', 3, state = 'error', 2, state = 'pass' AND value != 'null', 1, 0)"
    deciding, needed, decides = scope.rule.deciding, "0", "1"
    if deciding is not None:
        # a Deciding metric with no verdict here, or no result at all, keeps the conversation from passing
        off = set(scope.rule.excluded)
        agents = [0, *scope.rule.agents]
        params |= {"deciding": list(deciding), "of_agents": agents,
                   "needed": [sum((m, a) not in off for m in deciding) for a in agents]}
        decides = "metric_id IN {deciding:Array(UInt32)}"
        needed = "transform(any(agent), {of_agents:Array(UInt32)}, {needed:Array(UInt32)}, toUInt32(0))"
    newest = (f"SELECT conversation_id, metric_id, any({_AGENT}) AS agent, argMax(if({decides}, {result}, 0), scoring_version) AS result, "
              f"argMax({decides} AND state IN ('pass', 'fail', 'not_applicable'), scoring_version) AS known "
              f"FROM eval_scores FINAL WHERE {where} GROUP BY conversation_id, metric_id")
    return (f"SELECT conversation_id, multiIf({noted} OR max(result) = 3, 3, countIf(known) < {needed}, 2, max(result)) AS verdict "
            f"FROM ({newest}) GROUP BY conversation_id", {**params, **ids})


_BY_VERDICT = "count() AS conversations, countIf(verdict = 1) AS passed, countIf(verdict = 3) AS failed"
MAX_VALUES = 1000


def count_values(scope: ScoreScope, expert_failed: Sequence[int] = ()) -> list[ValueCount]:
    """The labels and the yes and no answers of each metric, most frequent first (at most 1,000 of a metric)."""
    where, params = _in_scope(scope)
    verdicts, more = _verdicts(scope, expert_failed)
    rows = _count(f"SELECT metric_id, value, {_BY_VERDICT} FROM (SELECT conversation_id, metric_id, value FROM eval_scores FINAL WHERE {where} "
                  "AND state IN ('pass', 'fail') AND eval_type IN ('enum', 'binary') AND value != 'null') AS given "
                  f"INNER JOIN ({verdicts}) AS decided USING (conversation_id) GROUP BY metric_id, value "
                  f"ORDER BY metric_id, conversations DESC, value LIMIT {MAX_VALUES} BY metric_id", {**params, **more})
    return [ValueCount(r["metric_id"], json.loads(r["value"]), r["conversations"], r["passed"], r["failed"]) for r in rows]


MAX_LABELS = 60  # a metadata key with more values than this splits nothing usefully; also the longest label
_SAMPLE = 2000


def count_metadata(scope: ScoreScope, expert_failed: Sequence[int] = ()) -> list[MetadataCount]:
    """Conversations with a result, by metadata key and value, for keys of at most 60 values. Values are text here, so 3
    and "3" are one label and true is "true": a page that must tell them apart, or count conversations without a result,
    asks Postgres."""
    where, params = _in_scope(scope, _UP_TO_LIVE)
    # a key with too many values in the sample has too many in all: it is left out before the full count
    wide = _count("SELECT pair.1 AS key FROM (SELECT arrayJoin(CAST(metadata, 'Array(Tuple(String, String))')) AS pair FROM "
                  f"(SELECT metadata FROM eval_scores FINAL WHERE {where} LIMIT 1 BY conversation_id LIMIT {_SAMPLE})) "
                  f"GROUP BY key HAVING uniqExact(pair.2) > {MAX_LABELS}", params)
    verdicts, more = _verdicts(scope, expert_failed)
    labels = (f"arrayFilter(x -> NOT has({{wide:Array(String)}}, x.1) AND lengthUTF8(x.2) BETWEEN 1 AND {MAX_LABELS}, "
              "CAST(metadata, 'Array(Tuple(String, String))'))")
    rows = _count(f"SELECT * FROM (SELECT pair.1 AS key, pair.2 AS label, {_BY_VERDICT}, count() OVER (PARTITION BY key) AS labels FROM "
                  "(SELECT verdict, arrayJoin(pairs) AS pair FROM "
                  f"(SELECT conversation_id, argMax({labels}, created_at) AS pairs FROM eval_scores FINAL WHERE {where} GROUP BY conversation_id) AS last "
                  f"INNER JOIN ({verdicts}) AS decided USING (conversation_id)) GROUP BY key, label) "
                  f"WHERE labels <= {MAX_LABELS} ORDER BY key, conversations DESC, label", {**params, **more, "wide": [r["key"] for r in wide]})
    return [MetadataCount(r["key"], r["label"], r["conversations"], r["passed"], r["failed"]) for r in rows]


def common_reasons(scope: ScoreScope, metric_ids: Sequence[int], chars: int = 301) -> dict[int, str]:
    """The most frequent reason each of these metrics did not apply, cut to `chars`."""
    where, params = _in_scope(scope)
    rows = _count(f"SELECT metric_id, trim(BOTH ' \\t\\r\\n' FROM leftUTF8(explanation, {{chars:UInt32}})) AS reason FROM eval_scores FINAL "
                  f"WHERE {where} AND state = 'not_applicable' AND metric_id IN {{asked:Array(UInt32)}} AND reason != '' "
                  "GROUP BY metric_id, reason ORDER BY count() DESC, reason LIMIT 1 BY metric_id",
                  {**params, "chars": chars, "asked": list(metric_ids)})
    return {r["metric_id"]: r["reason"] for r in rows}


_SHOWN_AS = {"yes": "true", "no": "false"}


def conversations_with(scope: ScoreScope, metric_id: int, *, passed: Optional[bool] = None, state: Optional[str] = None,
                       value: Optional[str] = None, has_value: bool = False) -> list[int]:
    """The conversations a number of `count_scores` or `count_values` counts. `state`: an EvalState, or "ok" for pass and
    fail alike. `value` is the text a page shows: a label, a number, yes or no."""
    where, params = _in_scope(scope)
    where += " AND metric_id = {metric:UInt32}"
    params["metric"] = metric_id
    if passed is not None:
        where += f" AND state = 'pass' AND {_RULED} AND value != 'null'" if passed else f" AND state = 'fail' AND {_RULED}"
    if state is not None:
        where += " AND state IN {states:Array(String)}"
        params["states"] = ["pass", "fail"] if state == "ok" else [state]
    if value is not None or has_value:
        where += " AND state IN ('pass', 'fail') AND value != 'null'"
    if value is not None:
        where += " AND value IN {texts:Array(String)}"
        params["texts"] = [json.dumps(value, ensure_ascii=False), value, _SHOWN_AS.get(value.lower(), value.lower())]
    return [r["conversation_id"] for r in _count(f"SELECT conversation_id FROM eval_scores FINAL WHERE {where}", params)]


def without_words(project_id: int, start: Optional[datetime] = None, end: Optional[datetime] = None) -> list[int]:
    """The conversations in which nobody spoke, such as one whose recording could not be transcribed: no metric judges them.
    A system message alone is nobody speaking, as in transcript.has_speech."""
    where, params = "project_id = {p:UInt32}", {"p": project_id}
    for name, sign, at in (("start", ">=", start), ("end", "<", _full_second(end))):
        if at is not None:
            params |= {name: _utc(at), f"{name}_day": _utc(at).date()}
            where += f" AND toDate(started_at) {sign[0]}= {{{name}_day:Date}} AND started_at {sign} {{{name}:DateTime('UTC')}}"
    rows = _count("SELECT conversation_id, max(content_version) AS version, argMax(turn_count, content_version) AS turns "
                  f"FROM conversations FINAL WHERE {where} GROUP BY conversation_id "
                  "HAVING turns = 0 OR argMax(ai_turn_count + human_turn_count, content_version) = 0", params)
    # the summary counts a caller's turns and system messages together: for these few the steps say which it was
    unsure, spoke = [(r["conversation_id"], r["version"]) for r in rows if r["turns"]], set[int]()
    for some in (unsure[i:i + _VALUES_AT_ONCE] for i in range(0, len(unsure), _VALUES_AT_ONCE)):
        spoke |= {r["conversation_id"] for r in _count(
            "SELECT DISTINCT conversation_id FROM conversation_steps FINAL WHERE project_id = {p:UInt32} AND kind = 'turn' AND role = 'user' "
            "AND (conversation_id, content_version) IN {some:Array(Tuple(UInt64, UInt64))}", {"p": project_id, "some": some})}
    return [r["conversation_id"] for r in rows if r["conversation_id"] not in spoke]


def search_text(project_id: int, text: str, start: datetime, end: Optional[datetime] = None) -> list[tuple[int, int]]:
    """(conversation, content version) wherever a turn, a tool call or its result has this text, in any case. Older versions
    are found too: keep only the pairs Postgres points at."""
    if not (text := text.strip()):
        raise Invalid("Enter a text to search for.")
    end = _full_second(end)
    until = "" if end is None else " AND toDate(conversation_started_at) <= {end_day:Date} AND conversation_started_at < {end:DateTime('UTC')}"
    params = {"p": project_id, "text": text, "start": _utc(start), "start_day": _utc(start).date()}
    if end is not None:
        params |= {"end": _utc(end), "end_day": _utc(end).date()}
    rows = _count("SELECT DISTINCT conversation_id, content_version FROM conversation_steps FINAL WHERE project_id = {p:UInt32} "
                  "AND toDate(conversation_started_at) >= {start_day:Date} AND conversation_started_at >= {start:DateTime('UTC')}" + until +
                  " AND content_version > 0 AND kind IN ('turn', 'tool_call', 'tool_result') AND (positionCaseInsensitiveUTF8(content, {text:String}) > 0 "
                  "OR (kind != 'turn' AND positionCaseInsensitiveUTF8(concat(tool_name, '(', arguments, ')\\n', result, '\\n', error), {text:String}) > 0))",
                  params)
    return [(r["conversation_id"], r["content_version"]) for r in rows]


_SPANS = "project_id = {p:UInt32} AND kind = 'span' AND content_version = 0"


def list_traces(project_id: int, *, agent_id: Optional[int] = None, errors: bool = False, before: Optional[tuple[datetime, str]] = None,
                limit: int = 50) -> list[TraceHead]:
    """Customers' traces, newest first. `before`: the start and id of the last one shown. A trace that moved belongs to the
    conversation it was written to last."""
    where, having = _SPANS, ["1"]
    params: dict[str, Any] = {"p": project_id, "limit": limit}
    if agent_id is not None:  # the newest version of a conversation says whose it is
        where += (" AND conversation_id IN (SELECT conversation_id FROM conversations FINAL WHERE project_id = {p:UInt32} "
                  "GROUP BY conversation_id HAVING argMax(agent_id, content_version) = {agent:UInt32})")
        params["agent"] = agent_id
    if errors:
        having.append("countIf(span_status = 'error') > 0")
    if before is not None:
        having.append("(started, trace_id) < ({at:DateTime64(6, 'UTC')}, {last:String})")
        params |= {"at": _utc(before[0]).strftime("%Y-%m-%d %H:%M:%S.%f"), "last": before[1]}
    rows = _count("SELECT trace_id, min(span_started_at) AS started, argMax(conversation_id, written_at) AS conversation "
                  f"FROM conversation_steps FINAL WHERE {where} GROUP BY trace_id HAVING {' AND '.join(having)} "
                  "ORDER BY started DESC, trace_id DESC LIMIT {limit:UInt32}", params)
    return [TraceHead(r["trace_id"], _utc(r["started"]), r["conversation"]) for r in rows]


def read_traces(project_id: int, trace_ids: Sequence[str], *, content: bool = True) -> dict[str, list[TraceSpan]]:
    """The spans of these traces by start time, each once and with its conversation; a trace nobody sent is missing. Without
    `content`, for lists: no input, output, attributes or events."""
    out: dict[str, list[TraceSpan]] = {}
    if not trace_ids:
        return out
    named = f"{_SPANS} AND trace_id IN {{traces:Array(String)}}"
    # a span whose trace moved can still be under its old conversation too: the one written last is right
    rows = _count(f"SELECT * FROM (SELECT * {'' if content else 'EXCEPT (input, output, metadata) '}FROM conversation_steps FINAL WHERE {named} "
                  "AND (toDate(conversation_started_at), conversation_id) IN (SELECT toDate(conversation_started_at), conversation_id "
                  f"FROM conversation_steps FINAL WHERE {named}) ORDER BY written_at DESC LIMIT 1 BY step_key) "
                  "ORDER BY span_started_at, step_key", {"p": project_id, "traces": list(trace_ids)})
    for row in rows:
        span = _step(row if content else {**row, "input": "", "output": "", "metadata": "{}"})
        assert isinstance(span, Span)
        out.setdefault(span.trace_id, []).append(TraceSpan(row["conversation_id"], span))
    return out


def scored_in_run(ref: ConversationRef, run_id: int) -> set[int]:
    """The metrics this run has already scored on this version of the conversation."""
    for _, params, where in _by_project([ref]):
        rows = _query(f"SELECT metric_id FROM eval_scores FINAL WHERE {where} AND run_id = {{run:UInt64}} AND content_version = {{v:UInt64}}",
                      {**params, "run": run_id, "v": ref.content_version})
        return {r["metric_id"] for r in rows}
    return set()


def misplaced(ref: ConversationRef, *, agent_id: int | None, agent_version: str, environment: str, channel: str) -> bool:
    """Whether the conversation or one of its results is still counted for where it was."""
    for table in ("conversations", "eval_scores"):
        for _, params, where in _by_project([ref], table):
            if _query(f"SELECT 1 AS x FROM {table} FINAL WHERE {where} AND (agent_id != {{a:UInt32}} OR agent_version != {{av:String}} "
                      "OR environment != {e:String} OR channel != {c:String}) LIMIT 1",
                      {**params, "a": agent_id or 0, "av": agent_version, "e": environment, "c": channel}):
                return True
    return False


def restamp(ref: ConversationRef, *, agent_id: int | None, agent_version: str, environment: str, channel: str) -> None:
    """The conversation moved: it and its scores are counted for where it is now."""
    for table in ("conversations", "eval_scores"):
        for _, params, where in _by_project([ref], table):
            _command(f"ALTER TABLE {table} UPDATE agent_id = {{a:UInt32}}, agent_version = {{av:String}}, environment = {{e:String}}, "
                     f"channel = {{c:String}} WHERE {where} SETTINGS mutations_sync = 1",
                     {**params, "a": agent_id or 0, "av": agent_version, "e": environment, "c": channel})


def partition_of(at: datetime) -> int:
    """The month (YYYYMM) a conversation that started then is stored in."""
    at = _utc(at)
    return at.year * 100 + at.month


def delete_conversations(refs: Sequence[ConversationRef], *, if_there: bool = False, keep_results: bool = False) -> None:
    """Hidden when this returns; still on disk until purge_partitions. Each statement names its month: with 100,000 conversations in
    four months a delete takes 0.08 s so, and 0.6 s without. Every DELETE also leaves an old copy of the description of every part of its
    table in memory for eight minutes, so whoever has many gives them at once. `if_there`: ask first, and send nothing when no row is left.
    `keep_results`: what was said goes, and the rows of eval_scores stay."""
    by_month: defaultdict[tuple[int, int], list[ConversationRef]] = defaultdict(list)
    for ref in refs:
        by_month[ref.project_id, partition_of(ref.started_at)].append(ref)
    for (project_id, month), mine in sorted(by_month.items()):
        for some in (mine[i:i + _DELETED_AT_ONCE] for i in range(0, len(mine), _DELETED_AT_ONCE)):
            named = {"p": project_id, "days": sorted({_utc(r.started_at).date() for r in some}), "ids": sorted({r.id for r in some})}
            for table, started in _STARTED.items():
                if keep_results and table == "eval_scores":
                    continue
                where = f"project_id = {{p:UInt32}} AND toDate({started}) IN {{days:Array(Date)}} AND conversation_id IN {{ids:Array(UInt64)}}"
                if not if_there or _query(f"SELECT 1 AS x FROM {table} WHERE {where} LIMIT 1", named):
                    _command(f"DELETE FROM {table} IN PARTITION {month} WHERE {where}", named)


def delete_project(project_id: int) -> None:
    """Hide everything of a project, as `delete_conversations`."""
    for table in TABLES:
        _command(f"DELETE FROM {table} WHERE project_id = {{p:UInt32}}", {"p": project_id})


def rename_metric(project_id: int, metric_id: int, name: str) -> None:
    """Give all stored results of a metric this name; waits until none has another."""
    _command("ALTER TABLE eval_scores UPDATE metric_name = {n:String} WHERE project_id = {p:UInt32} AND metric_id = {m:UInt32} "
             "AND metric_name != {n:String} SETTINGS mutations_sync = 1", {"p": project_id, "m": metric_id, "n": name}, limit_s=UPKEEP_LIMIT_S)


def delete_spans(ref: ConversationRef, span_keys: Sequence[str]) -> None:
    for _, params, where in _by_project([ref], "conversation_steps"):
        _command(f"DELETE FROM conversation_steps WHERE {where} AND content_version = 0 AND step_key IN {{keys:Array(String)}}",
                 {**params, "keys": list(span_keys)})


def purge_partitions(months: Sequence[int], halt: Optional[threading.Event] = None) -> bool:
    """Erase the rows deletes hid, in these months (YYYYMM); waits until it is done, for much longer than a page would.
    False: `halt` was set, and not every table was rewritten."""
    for table in TABLES:
        for month in months:
            if halt and halt.is_set():
                return False
            _command(f"ALTER TABLE {table} APPLY DELETED MASK IN PARTITION {int(month)} SETTINGS mutations_sync = 1", limit_s=ERASE_LIMIT_S)
    return True


def months_with_hidden_rows() -> list[int]:
    """Where purge_partitions has something to do, newest first."""
    return [r["month"] for r in _query(
        "SELECT DISTINCT toUInt32(partition) AS month FROM system.parts WHERE database = currentDatabase() AND table IN {tables:Array(String)} "
        "AND active AND has_lightweight_delete ORDER BY month DESC", {"tables": list(TABLES)})]


class Held(NamedTuple):
    """The rows one table has of one conversation."""

    versions: set[int]
    days: set[date]


def held_rows(table: str, older_than_s: int) -> Iterator[tuple[int, dict[int, Held]]]:
    """For the sweep: project and conversations, with their versions not written to for that long. One month and at most
    _HELD_AT_ONCE conversations at a time; a conversation is in one month only. Results have no version here: 0."""
    started, version = _STARTED[table], "0" if table == "eval_scores" else "content_version"
    parts = _query(f"SELECT DISTINCT toYYYYMM({started}) AS m, intDiv(conversation_id, {_HELD_AT_ONCE}) AS part FROM {table} ORDER BY m, part", limit_s=UPKEEP_LIMIT_S)
    for at in parts:
        rows = _query(
            f"SELECT project_id, conversation_id AS id, {version} AS v, groupUniqArray(toDate({started})) AS days FROM {table} "
            f"WHERE toYYYYMM({started}) = {{m:UInt32}} AND conversation_id >= {{low:UInt64}} AND conversation_id < {{end:UInt64}} "
            "GROUP BY project_id, id, v HAVING max(written_at) < now64(6) - toIntervalSecond({age:UInt32})",
            {"m": at["m"], "low": at["part"] * _HELD_AT_ONCE, "end": (at["part"] + 1) * _HELD_AT_ONCE, "age": older_than_s}, limit_s=UPKEEP_LIMIT_S)
        found: defaultdict[int, dict[int, Held]] = defaultdict(dict)
        for r in rows:
            held = found[r["project_id"]].setdefault(r["id"], Held(set(), set()))
            held.versions.add(r["v"])
            held.days.update(r["days"])
        yield from found.items()


def with_version(project_id: int, versions: Sequence[tuple[int, int]]) -> set[int]:
    """The conversations of these (conversation, version) pairs that are there. `conversations` says it for the steps too: it is
    written after them, and a version may have none."""
    out: set[int] = set()
    for some in (versions[i:i + _REFS_AT_ONCE] for i in range(0, len(versions), _REFS_AT_ONCE)):
        out |= {r["conversation_id"] for r in _query(
            "SELECT DISTINCT conversation_id FROM conversations WHERE project_id = {p:UInt32} AND (conversation_id, content_version) IN {at:Array(Tuple(UInt64, UInt64))}",
            {"p": project_id, "at": list(some)}, limit_s=UPKEEP_LIMIT_S)}
    return out


def delete_held(table: str, project_id: int, what: Mapping[int, Held], *, versions: bool = False, halt: Optional[threading.Event] = None) -> None:
    """Hide the rows of these conversations in one table. `versions`: only the versions named. Once `halt` is set the rest is left."""
    started, ids = _STARTED[table], sorted(what)
    for some in (ids[i:i + _REFS_AT_ONCE] for i in range(0, len(ids), _REFS_AT_ONCE)):
        if halt and halt.is_set():
            return
        params: dict[str, Any] = {"p": project_id, "days": sorted({d for i in some for d in what[i].days}), "ids": some}
        where = f"project_id = {{p:UInt32}} AND toDate({started}) IN {{days:Array(Date)}} AND conversation_id IN {{ids:Array(UInt64)}}"
        if versions:
            where += " AND (conversation_id, content_version) IN {old:Array(Tuple(UInt64, UInt64))}"
            params["old"] = [(i, v) for i in some for v in sorted(what[i].versions)]
        _command(f"DELETE FROM {table} WHERE {where}", params, limit_s=UPKEEP_LIMIT_S)
