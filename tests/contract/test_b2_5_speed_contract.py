# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-5: number 19 of bucket2-contract.md §8.8. It fills 300,000 conversations with 10 metrics into both stores, so it runs
only when asked for, by itself:

    B2_5_SPEED=1 uv run pytest tests/contract/test_b2_5_speed_contract.py -s

The rows are made by the two databases themselves from the same arithmetic on a row number, so the stores agree and the
expected numbers can be worked out here."""
import os
import time

import pytest
from sqlalchemy import text
from test_b2_1_support import ch, client  # noqa: F401
from test_b2_5_support import Shop, pending, worker  # noqa: F401

pytestmark = [pytest.mark.alone, pytest.mark.skipif(not os.environ.get("B2_5_SPEED"), reason="set B2_5_SPEED=1: it fills 300,000 conversations")]
CONVERSATIONS, METRICS, AGENTS, LIMIT_S, FILL_S = 300_000, 10, 5, 1.0, 90
BLOCK = 30_000  # conversations per insert into eval_scores
# of conversation number i and metric number k: one in 20 has no result, one in 10 of the rest fails
STATE = "CASE WHEN (i + k * 7) % 20 = 0 THEN 'error' WHEN (i + k * 7) % 10 = 1 THEN 'fail' ELSE 'pass' END"


def fill(shop: Shop) -> dict[int, tuple[int, int, int]]:
    """metric -> passed, failed, errors. Every conversation is in the last 29 days, none within an hour of midnight."""
    from app.db import engine

    metrics = [shop.metric(f"Metric {k}") for k in range(METRICS)]
    agents = [shop.agent(f"Agent {n}") for n in range(AGENTS)]
    p, m0, a0 = shop.project_id, metrics[0], agents[0]
    assert metrics == list(range(m0, m0 + METRICS)) and agents == list(range(a0, a0 + AGENTS))
    noon = "date_trunc('day', now()) - (1 + i % 28) * interval '1 day' + interval '9 hours'"
    with engine.begin() as db:
        first = db.scalar(text("SELECT coalesce(max(id), 0) + 1000 FROM call_logs"))
        at = db.scalar(text("SELECT extract(epoch FROM date_trunc('day', now()))::bigint"))
        db.execute(text(f"""
            INSERT INTO call_logs (id, project_id, agent_id, source, external_id, status, success, unscored, transcript, duration_s, ended_reason, recording_url,
              recording_path, customer_number, latency, metadata, dynamic_variables, error, environment, call_started_at, created_at, started_at, started_at_source, content_version)
            SELECT {first} + i, {p}, {a0} + i % {AGENTS}, 'api', 'speed-' || i, 'completed', r.ok, r.errors, '[]', 60 + i % 240, '', '', '', '', '{{}}',
              json_build_object('tier', (ARRAY['gold', 'silver', 'none'])[1 + i % 3], 'customer', 'c' || i), '{{}}', '', 'production', {noon}, {noon}, {noon}, 'provided', {first} + i
            FROM generate_series(0, {CONVERSATIONS - 1}) i CROSS JOIN LATERAL (SELECT
              CASE WHEN bool_or(({STATE}) = 'fail') THEN false WHEN bool_or(({STATE}) = 'error') THEN NULL ELSE true END AS ok,
              count(*) FILTER (WHERE ({STATE}) = 'error') AS errors FROM generate_series(0, {METRICS - 1}) k) r"""))
        db.execute(text(f"""
            INSERT INTO scores (project_id, call_log_id, metric_id, metric_name, metric_slug, metric_version, metric_type, eval_type, status, value, passed, explanation,
              evidence, details, latency_ms, created_at)
            SELECT {p}, {first} + i, {m0} + k, 'Metric ' || k, 'metric-' || k, 1, 'llm_judge', 'binary', CASE s WHEN 'error' THEN 'error' ELSE 'ok' END,
              CASE s WHEN 'pass' THEN 'true'::json WHEN 'fail' THEN 'false'::json END, CASE s WHEN 'pass' THEN true WHEN 'fail' THEN false END, '', '[]', '{{}}', 0, now()
            FROM (SELECT i, k, {STATE} AS s FROM generate_series(0, {CONVERSATIONS - 1}) i, generate_series(0, {METRICS - 1}) k) r"""))
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as db:
        db.execute(text("ANALYZE call_logs"))
        db.execute(text("ANALYZE scores"))
    started = f"toDateTime({at} - (1 + i % 28) * 86400 + 32400, 'UTC')"
    ch(f"""INSERT INTO conversations (project_id, conversation_id, started_at, content_version, external_id, source, channel, environment, agent_id, duration_ms, turn_count, metadata)
           SELECT {p}, {first} + number AS id, {started.replace('i %', 'number %')}, id, concat('speed-', toString(number)), 'api', 'voice', 'production', {a0} + number % {AGENTS},
             (60 + number % 240) * 1000, 2, map('tier', ['gold', 'silver', 'none'][1 + number % 3], 'customer', concat('c', toString(number)))
           FROM numbers({CONVERSATIONS})""")
    for first_i in range(0, CONVERSATIONS, BLOCK):  # one statement for every row passes the 1 GiB a ClickHouse query may use
        ch(f"""INSERT INTO eval_scores (project_id, conversation_id, conversation_started_at, metric_id, scoring_version, run_id, content_version, state, has_rule, value, value_num,
                 metric_slug, metric_name, metric_type, eval_type, engine_version, agent_id, environment, channel, source, created_at, run_kind, run_scope_id)
               SELECT {p}, {first} + i, {started}, {m0} + k, 1, 1, {first} + i, {STATE} AS s, 1, multiIf(s = 'pass', 'true', s = 'fail', 'false', 'null'),
                 multiIf(s = 'pass', 1, s = 'fail', 0, NULL), concat('metric-', toString(k)), concat('Metric ', toString(k)), 'llm_judge', 'binary', 'contract',
                 {a0} + i % {AGENTS}, 'production', 'voice', 'api', now64(3), 'live', 0
               FROM (SELECT number AS i, arrayJoin(range({METRICS})) AS k FROM numbers({first_i}, {BLOCK}))""")
    expected = {}
    for k in range(METRICS):
        left = [(i + k * 7) % 20 for i in range(20)]  # every 20 conversations are alike
        errors, failed = left.count(0), sum(n % 10 == 1 for n in left)
        expected[m0 + k] = tuple(n * CONVERSATIONS // 20 for n in (20 - errors - failed, failed, errors))
    return expected


def test_19_thirty_days_of_300000_conversations_take_under_a_second(client):
    shop = Shop(client)
    began = time.monotonic()
    expected = fill(shop)
    filled = time.monotonic() - began
    stored = ch(f"SELECT metric_id AS m, countIf(state = 'pass') AS p, countIf(state = 'fail') AS f, countIf(state = 'error') AS e FROM eval_scores FINAL "
                f"WHERE project_id = {shop.project_id} GROUP BY m")
    assert {int(r["m"]): (int(r["p"]), int(r["f"]), int(r["e"])) for r in stored} == expected, "the generator filled the two stores differently"
    took = []
    for _ in range(3):
        began = time.monotonic()
        seen = shop.monitor()
        took.append(round(time.monotonic() - began, 2))
    print(f"\nfilled in {filled:.0f} s; /monitor took {took} s")
    assert seen["totals"]["calls"] == CONVERSATIONS
    assert {m["metric_id"]: (m["passed"], m["failed"], m["errors"]) for m in seen["metrics"]} == expected
    assert filled < FILL_S, f"the generator took {filled:.0f} s"
    assert min(took) < LIMIT_S, f"the best of 3 took {min(took):.2f} s: {took}"
