# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-3 upgrades an install that runs PR #113 (bucket3-contract.md §4.5 items 1 and 8, §6, §13 item 4).

The install is made as #113 leaves it: Postgres at its head, ClickHouse tables in its shape (the DDL below is #113's)."""
import contextlib
import json
import re
import socket
import threading
import time
from urllib.parse import unquote_plus, urlsplit

import pytest
from test_b2_1_ops_contract import legacy_insert, metric as legacy_metric, score as legacy_score
from test_b2_1_support import PREVIOUS_HEAD, ch, stores, wait_until, with_address  # noqa: F401
from test_b3_3_support import B2_5_HEAD, old_agent, running

SCORES_DDL = """
CREATE TABLE eval_scores
(
    project_id              UInt32,
    conversation_id         UInt64,
    conversation_started_at DateTime('UTC') CODEC(Delta, ZSTD(1)),
    metric_id               UInt32,
    scoring_version         UInt32,
    target_step_idx         UInt32 DEFAULT 0,
    target_span_id          String DEFAULT '' CODEC(ZSTD(1)),
    run_id                  UInt64,
    content_version         UInt64,
    state                   LowCardinality(String),
    has_rule                UInt8,
    reason_code             LowCardinality(String) DEFAULT '',
    value                   String DEFAULT 'null' CODEC(ZSTD(1)),
    value_num               Nullable(Float64),
    explanation             String DEFAULT '' CODEC(ZSTD(3)),
    quotes                  Array(Tuple(step_idx Nullable(UInt32), quote String, timestamp String)),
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
    CONSTRAINT state_known CHECK state IN ('pass', 'fail', 'not_applicable', 'not_derivable', 'error')
)
ENGINE = ReplacingMergeTree(written_at)
PARTITION BY toYYYYMM(conversation_started_at)
ORDER BY (project_id, toDate(conversation_started_at), conversation_id, metric_id, scoring_version, target_step_idx, target_span_id)
"""

CONVERSATIONS_DDL = """
CREATE TABLE conversations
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

KEY = "project_id, conversation_started_at, conversation_id, metric_id, scoring_version, target_step_idx, target_span_id"
# every column of #113's table but `quotes`, which gets new fields
KEPT = (f"{KEY}, run_id, content_version, state, has_rule, reason_code, value, value_num, explanation, details, metric_slug, metric_name, "
        "metric_type, eval_type, engine_version, judge_model, judge_tokens_in, judge_tokens_out, latency_ms, agent_id, agent_version, "
        "environment, channel, source, tags, metadata, created_at, written_at")

# -- the move of eval_scores ----------------------------------------------------------------------------------------------------


def put_score(url: str, conversation: int, started: str, metric: int, version: int, state: str, written: str, *, step: int = 0,
              span: str = "", quotes: str = "[]") -> None:
    value = {"pass": "true", "fail": "false"}.get(state, "null")
    ch("INSERT INTO eval_scores (project_id, conversation_id, conversation_started_at, metric_id, scoring_version, target_step_idx, "
       "target_span_id, run_id, content_version, state, has_rule, reason_code, value, value_num, explanation, quotes, details, metric_slug, "
       "metric_name, metric_type, eval_type, engine_version, judge_model, judge_tokens_in, judge_tokens_out, latency_ms, agent_id, "
       "agent_version, environment, channel, source, tags, metadata, created_at, written_at) VALUES "
       f"(1, {conversation}, '{started}', {metric}, {version}, {step}, '{span}', 40, 3, '{state}', 1, 'why', '{value}', NULL, "
       f"'synthetic {state} v{version}', {quotes}, '{{\"inputs_sha256\": \"x\"}}', 'greets', 'Greets', 'llm_judge', 'binary', '1', 'model-a', "
       f"10, 2, 30, 5, 'v2', 'production', 'voice', 'api', ['a'], map('plan', 'gold'), '{started}', '{written}')", url)


def install_scores(url: str) -> None:
    """Results of two scoring versions of one metric, over two months, with a step's and a span's result and one rewritten."""
    ch(SCORES_DDL, url)
    october, december = "2026-10-30 23:00:00", "2026-12-05 10:00:00"
    put_score(url, 11, october, 7, 1, "pass", "2026-10-30 23:00:01", quotes="[(3, 'said this', '00:03'), (NULL, 'bare', '')]")
    put_score(url, 11, october, 7, 2, "fail", "2026-12-01 09:00:00", quotes="[(NULL, 'said that', '00:04')]")
    put_score(url, 11, october, 7, 2, "pass", "2026-12-01 09:00:01", step=2)
    put_score(url, 11, october, 7, 2, "not_applicable", "2026-12-01 09:00:02", span="7" * 16)
    put_score(url, 12, december, 7, 1, "error", "2026-12-05 10:00:01")
    put_score(url, 12, december, 7, 2, "fail", "2026-12-05 10:00:02")
    put_score(url, 12, december, 7, 2, "pass", "2026-12-05 10:00:03")  # the same result written again: the later one counts
    put_score(url, 12, december, 8, 1, "not_derivable", "2026-12-05 10:00:04")


def read_scores(url: str, extra: str = "") -> list[dict]:
    return ch(f"SELECT {KEPT}, quotes{extra} FROM eval_scores FINAL ORDER BY {KEY}", url)


def moved(before: list[dict], url: str) -> None:
    columns = {r["name"] for r in ch("SELECT name FROM system.columns WHERE database = currentDatabase() AND table = 'eval_scores'", url)}
    assert {"run_kind", "run_scope_id", "role", "tools"} <= columns, f"eval_scores was not moved: {sorted(columns)}"
    after = read_scores(url, ", run_kind, run_scope_id, role, tools")
    assert len(after) == len(before), f"{len(before)} rows before, {len(after)} after"
    for old, new in zip(before, after, strict=True):
        quotes = [{"role": "supporting", "source": "step", "step_idx": q["step_idx"], "quote": q["quote"], "match": "none",
                   "timestamp": q["timestamp"], "field": ""} for q in old["quotes"]]
        assert new == {**old, "quotes": quotes, "run_kind": "live", "run_scope_id": 0, "role": "observational", "tools": "[]"}
    tables = {r["name"] for r in ch("SELECT name FROM system.tables WHERE database = currentDatabase()", url)}
    assert tables == {"conversations", "conversation_steps", "eval_scores"}, f"the move left {tables}"


def test_01_an_old_eval_scores_is_moved_with_every_row_kept_once(stores):
    stores.upgrade_to(B2_5_HEAD)
    install_scores(stores.ch_url)
    before = read_scores(stores.ch_url)
    assert len(before) == 7
    stores.migrate()
    moved(before, stores.ch_url)
    stores.migrate()
    moved(before, stores.ch_url)


class Cut:
    """ClickHouse behind a proxy that goes away for good at the first statement matching `at`: before it reaches the server,
    or with `after` once the server has done it and before the answer arrives."""

    def __init__(self, url: str, at: re.Pattern, after: bool):
        parts = urlsplit(url)
        self.upstream, self.at, self.after = (parts.hostname, parts.port or 8123), at, after
        self.fired = threading.Event()
        self._open: list[socket.socket] = []
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = with_address(url, "127.0.0.1", self._listener.getsockname()[1])
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        with contextlib.suppress(OSError):
            while True:
                client, _ = self._listener.accept()
                threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client: socket.socket) -> None:
        server = socket.create_connection(self.upstream)
        self._open += [client, server]
        asked, armed = bytearray(), threading.Event()

        def answers() -> None:
            with contextlib.suppress(OSError):
                while data := server.recv(65536):
                    asked.clear()
                    if armed.is_set():
                        time.sleep(1)
                        break
                    client.sendall(data)
            self._drop(client, server)

        threading.Thread(target=answers, daemon=True).start()
        with contextlib.suppress(OSError):
            while data := client.recv(65536):
                asked.extend(data)
                if not self.fired.is_set() and self.at.search(unquote_plus(asked.decode("latin-1"))):
                    self.fired.set()
                    if not self.after:
                        self.close()
                        return
                    armed.set()
                server.sendall(data)

    def _drop(self, *sockets: socket.socket) -> None:
        if self.fired.is_set():
            self.close()
        for s in sockets:
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        for s in [self._listener, *self._open]:
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)
            s.close()


COPY = re.compile(r"\bINSERT\s+INTO\b.*?\bSELECT\b.*?\beval_scores\b", re.IGNORECASE | re.DOTALL)
SWAP = re.compile(r"\bEXCHANGE\s+TABLES\b", re.IGNORECASE)


@pytest.mark.parametrize("at, after", [(COPY, False), (COPY, True), (SWAP, True)],
                         ids=["before-the-copy", "after-the-copy", "after-the-swap"])
def test_02_a_move_cut_off_is_finished_by_the_next_start(stores, at, after):
    stores.upgrade_to(B2_5_HEAD)
    install_scores(stores.ch_url)
    before = read_scores(stores.ch_url)
    cut = Cut(stores.ch_url, at, after)
    try:
        code, out = stores.run("app.migrate", CLICKHOUSE_URL=cut.url)
    finally:
        cut.close()
    assert cut.fired.is_set(), f"the move sent no statement like {at.pattern!r} (§4.5 item 1): {out[-1500:]}"
    assert code != 0, "a start that lost ClickHouse reported success"
    stores.migrate()
    moved(before, stores.ch_url)


# -- an install whose copy is done ------------------------------------------------------------------------------------------------


def installed(stores) -> tuple[int, dict[int, str]]:
    """Conversations a #113 install holds, each with a failed result and each stored as `voice`, as every release before B3-3
    wrote them: chats that say so, conversations of a chat agent that name no channel, and phone calls. Its copy of older
    results is DONE. Answers with (project, conversation -> right channel)."""
    stores.upgrade_to(PREVIOUS_HEAD)  # the rows are old ones, which the release after it brought up to B2_5_HEAD
    project = stores.project()
    greets = legacy_metric(stores, project, "greets")
    # (the agent's channel, the channel the conversation names, what it should be)
    rows = (("", "chat", "chat"), ("", "whatsapp", "chat"), ("", "", "voice"), ("chat", "", "chat"), ("chat", "voice", "voice"),
            ("voice", "", "voice"))
    old = [legacy_insert(stores, project, "koreai", external_id=f"k-{n}") for n in range(len(rows))]
    for call in old:
        legacy_score(stores, project, call, greets, "ok", False)
    stores.upgrade_to(B2_5_HEAD)
    agents = {channel: old_agent(stores, project, channel) for channel in ("chat", "voice")}
    stores.sql("INSERT INTO eval_runs (project_id, kind, status, live_key, engine_version, metric_versions, scope, finished_at) VALUES "
               "(:p, 'manual', 'done', 'results-copy-1', '1', '{}', json_build_object('last_id', 0, 'served_from', now()), now())", p=project)
    ch(CONVERSATIONS_DDL, stores.ch_url)
    ch(SCORES_DDL, stores.ch_url)
    want = {}
    for call, (agent_channel, said, right) in zip(old, rows, strict=True):
        metadata = {"channel": said} if said else {}
        agent = agents.get(agent_channel)
        stores.sql("UPDATE call_logs SET channel = 'voice', content_version = 1, success = false, metadata = CAST(:m AS json), agent_id = :a "
                   "WHERE id = :i", m=json.dumps(metadata), a=agent, i=call)
        pairs = ", ".join(f"'{k}', '{v}'" for k, v in metadata.items())
        ch("INSERT INTO conversations (project_id, conversation_id, started_at, content_version, external_id, source, channel, environment, "
           f"agent_id, metadata) VALUES ({project}, {call}, now(), 1, 'k-{call}', 'koreai', 'voice', 'production', {agent or 0}, map({pairs}))",
           stores.ch_url)
        ch("INSERT INTO eval_scores (project_id, conversation_id, conversation_started_at, metric_id, scoring_version, run_id, "
           "content_version, state, has_rule, value, metric_slug, metric_name, metric_type, eval_type, engine_version, environment, channel, "
           f"source, agent_id, metadata, created_at) VALUES ({project}, {call}, now(), {greets}, 1, 1, 1, 'fail', 1, 'false', 'greets', 'greets', "
           f"'llm_judge', 'binary', '1', 'production', 'voice', 'koreai', {agent or 0}, map({pairs}), now64(3))", stores.ch_url)
        want[call] = right
    return project, want


def channels(stores, table: str) -> dict[int, str]:
    return {r["conversation_id"]: r["channel"] for r in ch(f"SELECT conversation_id, channel FROM {table} FINAL", stores.ch_url)}


def test_03_the_channel_is_corrected_in_clickhouse_where_the_copy_is_done(stores):
    _, want = installed(stores)
    stores.migrate()
    assert dict(stores.sql("SELECT id, channel FROM call_logs")) == want, "the Postgres backfill"

    def corrected() -> bool:
        return channels(stores, "conversations") == want and channels(stores, "eval_scores") == want

    with contextlib.suppress(AssertionError), running(stores):  # in the migration itself or in a job after it
        wait_until(corrected, 90, "ClickHouse to say chat")
    assert channels(stores, "conversations") == want
    assert channels(stores, "eval_scores") == want
    assert ch("SELECT count() AS n FROM eval_scores FINAL", stores.ch_url)[0]["n"] == len(want)


def test_04_stored_outcomes_stop_failing_where_the_copy_is_done(stores):
    """Every metric is Observational after the migration, and none fails a conversation."""
    installed(stores)
    stores.migrate()

    def outcomes() -> set:
        return {tuple(r) for r in stores.sql("SELECT success, unscored FROM call_logs")}

    with contextlib.suppress(AssertionError), running(stores):
        wait_until(lambda: outcomes() == {(None, 0)}, 90, "the outcomes to be worked out again")
    assert {r[0] for r in stores.sql("SELECT role FROM metrics")} == {"observational"}  # the app adds its starters
    assert outcomes() == {(None, 0)}


# -- a large install --------------------------------------------------------------------------------------------------------------

MANY, BLOCK = 200_000, 20_000


def many_scores(url: str) -> None:
    """MANY results of judge-sized text, one per conversation, over four months."""
    ch(SCORES_DDL, url)
    for first in range(0, MANY, BLOCK):
        ch("INSERT INTO eval_scores (project_id, conversation_id, conversation_started_at, metric_id, scoring_version, run_id, content_version, "
           "state, has_rule, reason_code, value, explanation, quotes, details, metric_slug, metric_name, metric_type, eval_type, engine_version, "
           "environment, channel, source, metadata, created_at) "
           "SELECT 1, number, toDateTime('2026-09-01 00:00:00', 'UTC') + (number % 120) * 86400, 7, 1, 40, 3, "
           "if(number % 10 = 0, 'fail', 'pass'), 1, 'why', if(number % 10 = 0, 'false', 'true'), hex(randomString(300)), "
           "[(1, hex(randomString(60)), '00:01'), (NULL, hex(randomString(60)), '')], concat('{\"raw\": \"', hex(randomString(600)), '\"}'), "
           "'greets', 'Greets', 'llm_judge', 'binary', '1', 'production', 'voice', 'api', map('customer', toString(number), 'plan', 'gold'), "
           f"toDateTime64('2026-12-01 09:00:00', 3, 'UTC') FROM numbers({first}, {BLOCK})", url)


def whole(url: str) -> dict:
    """How many results there are, and a sum over what every one of them says."""
    said = (f"{KEY}, run_id, content_version, state, has_rule, reason_code, value, ifNull(value_num, -1), explanation, details, metric_slug, "
            "metric_name, metric_type, eval_type, engine_version, environment, channel, source, toString(metadata), created_at, written_at, "
            "arrayMap(q -> (ifNull(q.step_idx, 0), q.quote, q.timestamp), quotes)")
    return ch(f"SELECT count() AS results, uniqExact({KEY}) AS keys, sum(cityHash64({said})) AS says FROM eval_scores FINAL", url)[0]


@pytest.mark.alone  # its 200,000 results and another test's load together pass the server's own memory limit
def test_05_an_install_with_many_results_starts_within_the_memory_limit(stores):
    [limit] = ch("SELECT value FROM system.settings WHERE name = 'max_memory_usage'", stores.ch_url)
    assert int(limit["value"]) == 1 << 30, "this ClickHouse does not run with the install's limit (selfhost/clickhouse/users.xml)"
    stores.upgrade_to(B2_5_HEAD)
    many_scores(stores.ch_url)
    before = whole(stores.ch_url)
    assert (int(before["results"]), int(before["keys"])) == (MANY, MANY), before
    stores.migrate()
    assert whole(stores.ch_url) == before
    [seen] = ch("SELECT count() AS rows, countIf(run_kind = 'live' AND run_scope_id = 0 AND role = 'observational') AS live FROM eval_scores FINAL", stores.ch_url)
    assert (int(seen["rows"]), int(seen["live"])) == (MANY, MANY), seen
