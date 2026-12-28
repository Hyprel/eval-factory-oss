# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-1 (spine and ClickHouse): the contract tests of BUCKET2-CONTRACT.md §4.9 that run against the app in this process.
The number in each test's name is its invariant there. Invariants about processes, commands and lint are in
tests/contract/test_b2_1_ops_contract.py. Every conversation here is synthetic."""
import json
import re
import secrets
import time
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError
from sqlalchemy import text
from background import worker  # noqa: F401
from test_b2_1_support import (
    Tenant,
    ch,
    client,  # noqa: F401
    conversation,
    find,
    ingest,
    judge,  # noqa: F401
    otlp_json,
    read_back,
    ref,
    row,
    span,
    stored_steps,
    turn,
    wait_until,
)

SPOKEN = [{"role": "user", "content": "Where is synthetic order 17?", "start_time": 0.0, "end_time": 1.0},
          {"role": "assistant", "content": "It shipped yesterday.", "start_time": 2.0, "end_time": 3.0}]
STATES = ("pass", "fail", "not_applicable", "not_derivable", "error")
PROMPT = "Grade it.\n{{transcript}}\nSTATS={{stats}}\nLATENCY={{latency}}\nJSON={{transcript_json}}"


@pytest.fixture()
def tenant(client):
    return Tenant(client)


def said(conv) -> list[tuple[str, str]]:
    return [(s.role, s.content) for s in conv.steps if s.kind == "turn"]


def embedded(prompt: str, marker: str):
    at = prompt.index(marker) + len(marker)
    return json.JSONDecoder().raw_decode(prompt[at:].lstrip())[0]


def pg(statement: str, **values):
    from app.db import engine

    with engine.begin() as conn:
        result = conn.execute(text(statement), values)
        return list(result.all()) if result.returns_rows else []


def scores_in_clickhouse(call_id: int) -> list[dict]:
    r = row(call_id)
    return ch(f"SELECT metric_id, scoring_version, run_id, content_version, state, reason_code FROM eval_scores FINAL "
              f"WHERE project_id = {r.project_id} AND conversation_id = {call_id} ORDER BY metric_id, scoring_version")


def test_01_one_external_id_in_two_projects_is_two_conversations(client):
    one, two, external_id = Tenant(client), Tenant(client), f"shared-{secrets.token_hex(4)}"
    first = one.added(SPOKEN, external_id, evaluate=False)
    second = two.added(SPOKEN, external_id, evaluate=False)
    assert first != second
    assert (row(first).project_id, row(second).project_id) == (one.project_id, two.project_id)
    assert row(first).external_id == row(second).external_id == external_id
    assert said(read_back(first)[0]) == said(read_back(second)[0])


def rows_of(project_id: int, external_id: str) -> dict[str, int]:
    """source -> conversation id, one entry per row."""
    found = pg("SELECT source, id FROM call_logs WHERE project_id = :p AND external_id = :e", p=project_id, e=external_id)
    assert len({source for source, _ in found}) == len(found), found
    return dict(found)


def sources_of(call_id: int) -> list[str]:
    return [s for (s,) in pg("SELECT source FROM conversation_sources WHERE conversation_id = :i ORDER BY source", i=call_id)]


def spans_of(call_id: int) -> list[str]:
    return sorted(s.span_id for s in read_back(call_id)[0].spans)


def primary(source: str, content: str, external_id: str = "1001", **fields):
    return conversation([turn(1, "user", content, 0, 1), turn(2, "assistant", f"Reply from {source}.", 2, 3)], external_id,
                        source_type=source, **fields)


def traced(span_id: str, external_id: str = "1001", **fields):
    return conversation([span(span_id)], external_id, source_type="otel", **fields)


def test_01_two_primary_sources_with_one_external_id_are_never_merged(tenant):
    vapi = ingest(tenant.project_id, primary("vapi", "Said on vapi."), via="webhook")
    bolna = ingest(tenant.project_id, primary("bolna", "Said on bolna."), via="webhook")
    assert vapi != bolna
    assert rows_of(tenant.project_id, "1001") == {"vapi": vapi, "bolna": bolna}
    assert said(read_back(vapi)[0])[0] == ("user", "Said on vapi.")
    assert said(read_back(bolna)[0])[0] == ("user", "Said on bolna.")

    untouched = row(vapi).content_version
    assert ingest(tenant.project_id, primary("bolna", "Said again on bolna."), via="webhook") == bolna
    assert row(vapi).content_version == untouched
    assert said(read_back(vapi)[0])[0] == ("user", "Said on vapi.")
    assert said(read_back(bolna)[0])[0] == ("user", "Said again on bolna.")
    assert (sources_of(vapi), sources_of(bolna)) == (["vapi"], ["bolna"])


def test_02_otel_attaches_to_the_only_conversation_with_its_id(tenant):
    vapi = ingest(tenant.project_id, primary("vapi", "Said on vapi."), via="webhook")
    assert ingest(tenant.project_id, traced("1" * 16), via="otel") == vapi
    assert rows_of(tenant.project_id, "1001") == {"vapi": vapi}
    assert sources_of(vapi) == ["otel", "vapi"]
    assert spans_of(vapi) == ["1" * 16]
    assert said(read_back(vapi)[0]) == [("user", "Said on vapi."), ("assistant", "Reply from vapi.")]


def test_02_a_primary_source_adopts_the_otel_only_row(tenant):
    otel = ingest(tenant.project_id, traced("2" * 16), via="otel")
    assert rows_of(tenant.project_id, "1001") == {"otel": otel}
    assert ingest(tenant.project_id, primary("vapi", "Said on vapi."), via="webhook") == otel
    assert rows_of(tenant.project_id, "1001") == {"vapi": otel}
    assert sources_of(otel) == ["otel", "vapi"]
    assert spans_of(otel) == ["2" * 16]
    assert said(read_back(otel)[0])[0] == ("user", "Said on vapi.")

    bolna = ingest(tenant.project_id, primary("bolna", "Said on bolna."), via="webhook")
    assert bolna != otel
    assert rows_of(tenant.project_id, "1001") == {"vapi": otel, "bolna": bolna}


def test_02_otel_that_could_mean_two_conversations_stays_its_own_row(tenant):
    vapi = ingest(tenant.project_id, primary("vapi", "Said on vapi."), via="webhook")
    bolna = ingest(tenant.project_id, primary("bolna", "Said on bolna."), via="webhook")
    versions = (row(vapi).content_version, row(bolna).content_version)

    otel = ingest(tenant.project_id, traced("3" * 16), via="otel")
    assert otel not in (vapi, bolna)
    assert ingest(tenant.project_id, traced("4" * 16), via="otel") == otel
    assert rows_of(tenant.project_id, "1001") == {"vapi": vapi, "bolna": bolna, "otel": otel}
    assert spans_of(otel) == ["3" * 16, "4" * 16]
    assert spans_of(vapi) == spans_of(bolna) == []
    assert (row(vapi).content_version, row(bolna).content_version) == versions


def test_02_an_agent_id_match_picks_one_of_two_conversations(tenant):
    first, second = tenant.agent("First"), tenant.agent("Second")
    vapi = ingest(tenant.project_id, primary("vapi", "Said on vapi.", agent_id=first), via="webhook")
    bolna = ingest(tenant.project_id, primary("bolna", "Said on bolna.", agent_id=second), via="webhook")
    assert ingest(tenant.project_id, traced("5" * 16, agent_id=second), via="otel") == bolna
    assert rows_of(tenant.project_id, "1001") == {"vapi": vapi, "bolna": bolna}
    assert (spans_of(vapi), spans_of(bolna)) == ([], ["5" * 16])


@pytest.mark.parametrize("named", ["", "bolna"])
def test_02_an_otlp_export_attaches_over_http_only_when_it_is_unambiguous(tenant, named):
    """`named` is the `hyprel.source` attribute: with it the export names one of the two conversations."""
    vapi = ingest(tenant.project_id, primary("vapi", "Said on vapi."), via="webhook")
    bolna = ingest(tenant.project_id, primary("bolna", "Said on bolna."), via="webhook")
    body = otlp_json("1001", secrets.token_hex(16), extra={"hyprel.source": named} if named else None)
    answer = tenant.client.post("/v1/traces", content=body, headers={**tenant.headers, "Content-Type": "application/json"})
    assert answer.status_code == 200, answer.text

    found = rows_of(tenant.project_id, "1001")
    assert set(found) == ({"vapi", "bolna"} if named else {"vapi", "bolna", "otel"})
    assert (found["vapi"], found["bolna"]) == (vapi, bolna)
    assert len(spans_of(found[named or "otel"])) == 3
    assert spans_of(vapi) == []
    assert said(read_back(bolna)[0]) == [("user", "Said on bolna."), ("assistant", "Reply from bolna.")]


def conversations_in_clickhouse(call_id: int) -> list[dict]:
    r = row(call_id)
    return ch(f"SELECT * FROM conversations FINAL WHERE project_id = {r.project_id} AND conversation_id = {call_id}")


def test_03_the_new_fields_round_trip_through_both_stores(tenant):
    from app import analytics_store
    from app.evalcore.schema import InternalNote, Retrieval, ToolCall, ToolResult, Turn

    extra = {"k": 1, "nested": {"flag": True}}
    attachments = [{"type": "image", "url": "https://example.invalid/synthetic.png"}]
    sent = [
        Turn(idx=1, role="user", content="Where is synthetic order 17?", start_ms=0, end_ms=1000, speaker_name="Caller One",
             attachments=attachments, metadata=extra),
        ToolCall(idx=2, call_id="tc-9", name="lookup_order", arguments={"order_id": 17}, start_ms=1100, metadata=extra),
        ToolResult(idx=3, call_id="tc-9", name="lookup_order", status="error", error="synthetic timeout", start_ms=1200),
        Retrieval(idx=4, query="returns", documents=[{"id": "d1", "score": 0.5}], start_ms=1300, metadata=extra),
        InternalNote(idx=5, author="planner", content="Synthetic note.", start_ms=1400, metadata=extra),
        Turn(idx=6, role="assistant", content="It shipped yesterday, and more.", start_ms=2000, end_ms=3000, interrupted=True,
             heard_content="It shipped"),
        Turn(idx=7, role="human_agent", content="A person here.", start_ms=4000, end_ms=5000, interrupted=False),
        span("6" * 16, tokens_in=11, tokens_out=12, tokens_reasoning=13, tokens_cached=14, cost_usd=0.0125, model="synthetic-model",
             attributes={"count": 3}, events=[{"name": "retry"}]),
    ]
    tags = ["vip", "refund"]
    metadata = {"tier": "gold", "seats": 3, "nested": {"leaf": "leaf-value"}, "long": "x" * 400}
    conv = conversation(sent, "fields-1", source_type="vapi", external_id_source="generated", tags=tags, metadata=metadata,
                        channel="chat", environment="uat")
    call_id = ingest(tenant.project_id, conv, via="webhook")

    back = read_back(call_id)[0]
    assert (back.schema_version, back.external_id_source, back.tags) == (1, "generated", tags)
    by_idx = {s.idx: s for s in back.steps if s.kind != "span"}
    for step in sent[:-1]:
        got = by_idx[step.idx]
        assert got.kind == step.kind
        wanted = step.model_dump(exclude={"span_id"})
        assert got.model_dump(include=set(wanted)) == wanted
    [got] = back.spans
    fields = ("tokens_in", "tokens_out", "tokens_reasoning", "tokens_cached", "cost_usd", "model", "attributes", "events")
    assert {f: getattr(got, f) for f in fields} == {f: getattr(sent[-1], f) for f in fields}

    stored = row(call_id)
    assert (stored.external_id_source, stored.tags) == ("generated", tags)
    [fact] = conversations_in_clickhouse(call_id)
    assert int(fact["content_version"]) == stored.content_version
    assert (fact["external_id"], fact["external_id_source"], fact["source"], fact["channel"], fact["environment"]) == (
        "fields-1", "generated", "vapi", "chat", "uat")
    assert fact["tags"] == tags
    assert fact["metadata"] == analytics_store.flatten_metadata(back.metadata)
    assert (fact["metadata"]["tier"], fact["metadata"]["seats"], fact["metadata"]["long"]) == ("gold", "3", "x" * 256)
    assert "leaf-value" in fact["metadata"].values()
    assert (int(fact["has_human_handoff"]), int(fact["interrupted_count"]), int(fact["tool_call_count"]), int(fact["tool_error_count"])) == (1, 1, 1, 1)


def test_03_flatten_metadata_keeps_at_most_64_keys_of_at_most_256_characters():
    from app.analytics_store import flatten_metadata

    flat = flatten_metadata({f"key{i}": "y" * 300 for i in range(100)})
    assert len(flat) == 64
    assert set(map(len, flat.values())) == {256}
    leaves = flatten_metadata({"n": 7, "deep": {"er": {"est": "leaf"}}})
    assert leaves["n"] == "7" and "leaf" in leaves.values()
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in leaves.items())


def test_03_all_three_clickhouse_tables_carry_the_committed_version(tenant):
    tenant.metric("Always passes", type="custom_code", code="_result = True")
    call_id = ingest(tenant.project_id, primary("vapi", "Said on vapi.", tags=["triad"]), via="webhook")
    tenant.score(call_id)
    version = row(call_id).content_version
    assert version > 0
    [fact] = conversations_in_clickhouse(call_id)
    assert (int(fact["content_version"]), fact["tags"]) == (version, ["triad"])
    steps = ch(f"SELECT content_version FROM conversation_steps FINAL WHERE project_id = {tenant.project_id} AND conversation_id = {call_id}")
    assert [int(s["content_version"]) for s in steps] == [version, version]
    scores = ch(f"SELECT content_version, target_step_idx FROM eval_scores FINAL WHERE project_id = {tenant.project_id} AND conversation_id = {call_id}")
    assert [(int(s["content_version"]), int(s["target_step_idx"])) for s in scores] == [(version, 0)]


def test_05_a_failed_commit_after_write_steps_leaves_the_old_steps_visible(tenant):
    tenant.metric("Always passes", type="custom_code", code="_result = True")
    external_id = f"commit-{secrets.token_hex(4)}"
    call_id = tenant.added(SPOKEN, external_id, evaluate=False)
    before, version = said(read_back(call_id)[0]), row(call_id).content_version
    assert version > 0 and len(before) == 2
    tenant.score(call_id)
    scored = scores_in_clickhouse(call_id)
    assert [int(s["content_version"]) for s in scored] == [version]
    name = f"b21_refuse_{secrets.token_hex(4)}"
    pg(f"CREATE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'contract: commit refused'; END $$")
    pg(f"CREATE CONSTRAINT TRIGGER {name} AFTER UPDATE ON call_logs DEFERRABLE INITIALLY DEFERRED FOR EACH ROW "
       f"WHEN (NEW.id = {call_id}) EXECUTE FUNCTION {name}()")
    try:
        changed = [SPOKEN[0], {**SPOKEN[1], "content": "UNCOMMITTED-REPLY"}]
        answer = tenant.add(changed, external_id, evaluate=False)
        assert answer.status_code >= 500, answer.text
    finally:
        pg(f"DROP TRIGGER {name} ON call_logs")
        pg(f"DROP FUNCTION {name}()")
    assert row(call_id).content_version == version

    def orphans():
        return ch(f"SELECT content_version FROM conversation_steps WHERE project_id = {tenant.project_id} "
                  f"AND conversation_id = {call_id} AND content = 'UNCOMMITTED-REPLY'")

    assert orphans(), "write_steps did not run before the Postgres commit (§4.6)"
    from app.db import session_scope
    from app.services.scores import scores_of

    for optimize in (False, True):
        if optimize:
            for table in ("conversations", "conversation_steps", "eval_scores"):
                ch(f"OPTIMIZE TABLE {table} FINAL")
        assert scores_in_clickhouse(call_id) == scored
        with session_scope() as db:
            assert [(v["state"], v["stale"]) for v in scores_of(db, [call_id])[call_id]] == [("pass", False)]
        assert [(s.role, s.content) for s in stored_steps(call_id) if s.kind == "turn"] == before
        assert said(read_back(call_id)[0]) == before


def test_06_the_same_delivery_twice_changes_nothing_and_scores_once(tenant, judge):
    tenant.metric("Judged once", type="llm_judge", prompt=PROMPT)
    external_id = f"twice-{secrets.token_hex(4)}"
    call_id = tenant.added(SPOKEN, external_id)
    tenant.settled(call_id)
    version, asked = row(call_id).content_version, len(judge.prompts)
    assert version > 0 and asked == 1
    assert tenant.added(SPOKEN, external_id) == call_id
    time.sleep(2)  # a second scoring job would have started in this process by now
    assert len(judge.prompts) == asked
    assert row(call_id).content_version == version
    assert pg("SELECT count(*) FROM call_logs WHERE project_id = :p", p=tenant.project_id)[0][0] == 1


def test_08_the_same_span_batch_twice_stores_each_span_once(tenant):
    session, trace = f"spans-{secrets.token_hex(4)}", secrets.token_hex(16)
    body = otlp_json(session, trace)
    for _ in range(2):
        answer = tenant.client.post("/v1/traces", content=body, headers={**tenant.headers, "Content-Type": "application/json"})
        assert answer.status_code == 200, answer.text
    [(call_id,)] = pg("SELECT id FROM call_logs WHERE project_id = :p AND external_id = :e", p=tenant.project_id, e=session)
    wanted = [f"{i:016x}" for i in (1, 2, 3)]

    def in_clickhouse():
        return ch(f"SELECT span_id, step_key, content_version, count() AS n FROM conversation_steps FINAL "
                  f"WHERE project_id = {tenant.project_id} AND conversation_id = {call_id} AND kind = 'span' "
                  f"GROUP BY span_id, step_key, content_version ORDER BY span_id")

    assert [(r["span_id"], r["step_key"], int(r["content_version"]), int(r["n"])) for r in in_clickhouse()] == [(s, f"{trace}:{s}", 0, 1) for s in wanted]
    assert sorted(s.span_id for s in read_back(call_id)[0].spans) == wanted

    from app import analytics_store

    spans = [s for s in stored_steps(call_id) if s.kind == "span"]
    for _ in range(2):
        analytics_store.write_spans(ref(call_id), spans)
    assert [int(r["n"]) for r in in_clickhouse()] == [1, 1, 1]


def tool_exchange(result: bool) -> list[dict]:
    call = {"role": "tool_call", "content": 'lookup_order({"order_id": "17"})', "start_time": 1.2, "end_time": 1.2,
            "data": {"id": "tc-1", "name": "lookup_order", "arguments": {"order_id": "17"}}}
    answer = {"role": "tool_result", "content": "shipped", "start_time": 1.5, "end_time": 1.5,
              "data": {"id": "tc-1", "name": "lookup_order", "result": "shipped"}}
    return [SPOKEN[0], call, *([answer] if result else []), SPOKEN[1]]


def test_09_a_tool_call_without_a_result_reads_back_not_recorded(tenant):
    call_id = tenant.added(tool_exchange(result=False), evaluate=False)
    conv = read_back(call_id)[0]
    assert [s.kind for s in conv.steps] == ["turn", "tool_call", "tool_result", "turn"]
    missing = conv.steps[2]
    assert (missing.status, missing.result, missing.error, missing.call_id) == ("not_recorded", None, None, conv.steps[1].call_id)
    assert [s.status for s in stored_steps(call_id) if s.kind == "tool_result"] == ["not_recorded"]
    assert "tool_calls" in conv.capabilities and "tool_results" not in conv.capabilities

    recorded = read_back(tenant.added(tool_exchange(result=True), evaluate=False))[0]
    [result] = [s for s in recorded.steps if s.kind == "tool_result"]
    assert result.status == "ok" and "shipped" in json.dumps(result.result)
    assert "tool_results" in recorded.capabilities


def test_10_a_note_is_never_speech(tenant, judge):
    from app.evalcore.schema import InternalNote

    tenant.metric("Reads everything", type="llm_judge", prompt=PROMPT)
    marker = "PLANNER-NOTE-ZEBRA route to refunds with many extra words here"
    turns = [turn(1, "user", "I want a refund.", 0, 1), turn(2, "assistant", "I can help with that.", 3, 4)]
    noted = [turns[0], InternalNote(idx=2, author="planner", content=marker, start_ms=1500, end_ms=2500), turns[1].model_copy(update={"idx": 3})]
    with_note, without = ingest(tenant.project_id, conversation(noted)), ingest(tenant.project_id, conversation(turns))

    conv, transcript = read_back(with_note)
    assert [s.content for s in conv.steps if s.kind == "note"] == [marker], "the note is stored, not thrown away"
    assert "ZEBRA" not in json.dumps(transcript) and len(transcript) == 2
    assert "ZEBRA" not in json.dumps(row(with_note).transcript)
    assert "ZEBRA" not in json.dumps(tenant.get(with_note)["transcript"])

    tenant.score(with_note)
    tenant.score(without)
    noted_prompt, plain_prompt = judge.prompts
    assert "I want a refund." in noted_prompt and "ZEBRA" not in noted_prompt
    assert embedded(noted_prompt, "STATS=") == embedded(plain_prompt, "STATS=")


@pytest.mark.parametrize("speaker", ["Advisor", "advisor"])
def test_11_an_unknown_speaker_raises_instead_of_being_dropped_or_joined(speaker):
    from app import evalcore

    unknown_role = find("UnknownRole", "app.evalcore", "app.evalcore.schema", "app.evalcore.normalize")
    raw = [{"role": "user", "content": "Is my synthetic policy active?"}, {"role": speaker, "content": "Yes, it is active."}]
    with pytest.raises(unknown_role) as raised:
        evalcore.normalize_turns(raw)
    assert speaker.lower() in f"{getattr(raised.value, 'role', '')} {raised.value}".lower()


def test_12_a_later_time_moves_call_started_at_and_never_started_at(tenant):
    external_id = f"time-{secrets.token_hex(4)}"
    first, later = datetime(2026, 11, 3, 10, 0, tzinfo=timezone.utc), datetime(2026, 12, 5, 16, 30, tzinfo=timezone.utc)
    call_id = tenant.added(SPOKEN, external_id, started_at=first.isoformat(), evaluate=False)
    assert (row(call_id).started_at, row(call_id).started_at_source, row(call_id).call_started_at) == (first, "provided", first)
    assert tenant.added([*SPOKEN, {"role": "user", "content": "Thanks."}], external_id, started_at=later.isoformat(), evaluate=False) == call_id
    after = row(call_id)
    assert (after.started_at, after.call_started_at) == (first, later)
    months = ch(f"SELECT DISTINCT toYYYYMM(conversation_started_at) AS m FROM conversation_steps WHERE project_id = {tenant.project_id} AND conversation_id = {call_id}")
    assert [int(r["m"]) for r in months] == [202611]
    assert len([s for s in stored_steps(call_id) if s.kind == "turn"]) == 3


def score_values(project_id: int, conversation_id: int, started: datetime) -> dict:
    """Every ScoreRecord field the contract gives no default, except metric_id and state."""
    return dict(project_id=project_id, conversation_id=conversation_id, conversation_started_at=started, scoring_version=1, run_id=1,
                content_version=1, has_rule=1, run_kind="live", run_scope_id=0, role="observational", reason_code="", value=None, value_num=None, explanation="synthetic", quotes=[], details={},
                metric_slug="m", metric_name="Metric", metric_type="llm_judge", eval_type="binary", engine_version="contract",
                judge_model="", latency_ms=0, agent_id=0, agent_version="", environment="production", channel="voice", source="api", created_at=started)


def test_03_a_conversation_score_and_a_step_score_do_not_collide(client):
    from app import analytics_store

    record = find("ScoreRecord", "app.services.scores", "app.analytics_store")
    project_id, conversation_id = 900_000_000 + secrets.randbelow(10**6), 900_000_000 + secrets.randbelow(10**6)
    started = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    values = {**score_values(project_id, conversation_id, started), "metric_id": 1}
    where = analytics_store.ConversationRef(project_id, conversation_id, started, 1)

    analytics_store.write_scores([record(**values, state="pass")])
    analytics_store.write_scores([record(**values, state="fail", target_step_idx=2, target_span_id="7" * 16, judge_tokens_in=21,
                                         judge_tokens_out=22, tags=["step"], metadata={"k": "v"})])

    def by_step() -> dict:
        ch("OPTIMIZE TABLE eval_scores FINAL")
        return {s.target_step_idx: s for s in analytics_store.read_scores([where])[conversation_id]}

    found = by_step()
    assert {idx: s.state for idx, s in found.items()} == {0: "pass", 2: "fail"}
    step = found[2]
    assert (step.target_span_id, step.judge_tokens_in, step.judge_tokens_out, step.tags, step.metadata) == ("7" * 16, 21, 22, ["step"], {"k": "v"})

    analytics_store.write_scores([record(**values, state="error", target_step_idx=2, target_span_id="7" * 16)])
    assert {idx: s.state for idx, s in by_step().items()} == {0: "pass", 2: "error"}

    analytics_store.write_scores([record(**values, state="not_applicable", target_span_id="a" * 16)])
    ch("OPTIMIZE TABLE eval_scores FINAL")
    whole = [(s.target_span_id, s.state) for s in analytics_store.read_scores([where])[conversation_id] if s.target_step_idx == 0]
    assert sorted(whole) == [("", "pass"), ("a" * 16, "not_applicable")]


def test_13_every_verdict_state_round_trips_and_an_unknown_one_is_refused(client):
    from app import analytics_store

    record = find("ScoreRecord", "app.services.scores", "app.analytics_store")
    project_id, conversation_id = 900_000_000 + secrets.randbelow(10**6), 900_000_000 + secrets.randbelow(10**6)
    started = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    values = score_values(project_id, conversation_id, started)
    analytics_store.write_scores([record(**values, metric_id=i, state=state) for i, state in enumerate(STATES, 1)])
    back = analytics_store.read_scores([analytics_store.ConversationRef(project_id, conversation_id, started, 1)])[conversation_id]
    assert {s.metric_id: s.state for s in back} == dict(enumerate(STATES, 1))

    def insert(metric_id: int, state: str):
        ch("INSERT INTO eval_scores (project_id, conversation_id, conversation_started_at, metric_id, scoring_version, run_id, content_version, "
           "state, has_rule, run_kind, run_scope_id, quotes, metric_slug, metric_name, metric_type, eval_type, engine_version, environment, channel, source, created_at) VALUES "
           f"({project_id}, {conversation_id}, '2026-12-01 09:00:00', {metric_id}, 1, 1, 1, '{state}', 1, 'live', 0, [], 'm', 'Metric', 'llm_judge', 'binary', "
           "'contract', 'production', 'voice', 'api', '2026-12-01 09:00:00.000')")

    insert(6, "pass")
    with pytest.raises(RuntimeError, match="state_known"):
        insert(7, "maybe")
    assert not ch(f"SELECT state FROM eval_scores WHERE project_id = {project_id} AND state = 'maybe'")


def test_14_twenty_live_scorings_in_one_day_are_one_eval_run(tenant):
    metric_id = tenant.metric("Always passes", type="custom_code", code="_result = True")
    ids = [tenant.added([{**SPOKEN[0], "content": f"Synthetic question {i}"}, SPOKEN[1]]) for i in range(20)]
    for call_id in ids:
        tenant.settled(call_id)
    runs = pg("SELECT id, kind, status FROM eval_runs WHERE project_id = :p", p=tenant.project_id)
    assert [(kind, status) for _, kind, status in runs] == [("live", "open")]
    scores = [s for call_id in ids for s in scores_in_clickhouse(call_id)]
    assert len(scores) == 20
    assert {(int(s["metric_id"]), s["state"], int(s["run_id"])) for s in scores} == {(metric_id, "pass", runs[0][0])}


def test_15_a_rescore_under_one_scoring_version_leaves_the_newer_row(tenant, judge):
    from app.db import session_scope
    from app.services.scores import scores_of

    metrics = [tenant.metric(name, type="llm_judge", prompt=PROMPT) for name in ("First rule", "Second rule")]
    judge.value = False
    call_id = tenant.added(SPOKEN)
    tenant.settled(call_id)
    assert [(int(s["metric_id"]), s["state"]) for s in scores_in_clickhouse(call_id)] == [(m, "fail") for m in metrics]
    judge.value = True
    tenant.score(call_id)
    assert len(judge.prompts) == 4
    after = scores_in_clickhouse(call_id)
    assert [(int(s["metric_id"]), s["state"]) for s in after] == [(m, "pass") for m in metrics]
    assert {int(s["content_version"]) for s in after} == {row(call_id).content_version}
    with session_scope() as db:
        views = scores_of(db, [call_id])[call_id]
    assert sorted((v["metric_id"], v["state"], v["stale"]) for v in views) == [(m, "pass", False) for m in metrics]


ALTERNATION = [("user", "First the order."), ("user", "Also the refund."), ("assistant", "Checking the order."), ("assistant", "And the refund.")]


@pytest.mark.parametrize("route", ["calls_add", "ingest_canonical"])
def test_20_consecutive_turns_of_one_role_stay_four_turns_in_order(tenant, judge, route):
    from app.eval.context import format_transcript

    tenant.metric("Order kept", type="llm_judge", prompt=PROMPT)
    if route == "calls_add":
        call_id = tenant.added([{"role": role, "content": content, "start_time": i, "end_time": i + 0.5} for i, (role, content) in enumerate(ALTERNATION)],
                               evaluate=False)
    else:
        call_id = ingest(tenant.project_id, conversation([turn(i + 1, role, content, i, i + 0.5) for i, (role, content) in enumerate(ALTERNATION)]))
    conv, transcript = read_back(call_id)
    assert said(conv) == ALTERNATION
    assert [(s.role, s.content) for s in stored_steps(call_id) if s.kind == "turn"] == ALTERNATION
    assert [t.content for t in conv.turns] == [c for _, c in ALTERNATION]
    legacy = [("caller" if role == "user" else "agent", content) for role, content in ALTERNATION]
    assert [(t["role"], t["content"]) for t in transcript] == legacy
    assert [(t["role"], t["content"]) for t in tenant.get(call_id)["transcript"]] == legacy
    lines = format_transcript(transcript).splitlines()
    assert len(lines) == 4 and all(content in line for line, (_, content) in zip(lines, ALTERNATION))
    tenant.score(call_id)
    [prompt] = judge.prompts
    # the judge reads one numbered line per step (B3 §9.2), in the same order
    numbered = [f"[{n}] {line[1:6]} {line[8:]}" for n, line in enumerate(lines, 1)]
    assert "\n".join(numbered) in prompt


def test_21_a_human_agent_is_kept_and_labelled_and_is_not_the_ai(tenant, judge):
    from app.latency import latency_stats

    tenant.metric("Sees the handoff", type="llm_judge", prompt=PROMPT)
    human = "A person here now, I have taken over this synthetic case with several words."
    plain = [("user", "Hello.", 0, 1), ("assistant", "Hi, how can I help?", 2, 3), ("user", "I need a person.", 4, 5),
             ("user", "Thank you.", 26, 27), ("assistant", "You are welcome.", 29, 30)]
    handed = [*plain[:3], ("human_agent", human, 8, 25), *plain[3:]]

    def build(turns):
        return conversation([turn(i + 1, *t) for i, t in enumerate(turns)])

    with_person, without = ingest(tenant.project_id, build(handed)), ingest(tenant.project_id, build(plain))
    conv, transcript = read_back(with_person)
    assert said(conv) == [(t[0], t[1]) for t in handed]
    assert [(s.role, s.content) for s in stored_steps(with_person) if s.kind == "turn"] == said(conv)
    assert [(t["role"], t["content"]) for t in transcript][3] == ("human_agent", human)
    plain_transcript = read_back(without)[1]
    answered = lambda figures: {k: v for k, v in figures.items() if k != "unanswered_turns"}  # noqa: E731
    assert answered(latency_stats(transcript)) == answered(latency_stats(plain_transcript))
    assert latency_stats(transcript)["unanswered_turns"] == 0 and latency_stats(plain_transcript)["unanswered_turns"] == 1
    assert latency_stats(transcript)["turn_ms"] == [1000, 2000]
    assert answered(tenant.get(with_person)["latency"]) == answered(tenant.get(without)["latency"])

    tenant.score(with_person)
    tenant.score(without)
    prompt, plain_prompt = judge.prompts
    assert re.search(rf"Human agent: {re.escape(human)}", prompt)
    instructions = [line for line in prompt.splitlines() if "Human agent" in line and human not in line and not line.startswith(("STATS=", "JSON=", "["))]
    assert any("context" in line.lower() for line in instructions), "the judge is not told that Human agent turns are context"
    with_stats, plain_stats = embedded(prompt, "STATS="), embedded(plain_prompt, "STATS=")
    for key in ("agent_talk_s", "agent_turns", "agent_words", "caller_talk_s", "caller_turns", "caller_words", "talk_ratio"):
        assert with_stats[key] == plain_stats[key], key
    assert answered(embedded(prompt, "LATENCY=")) == answered(embedded(plain_prompt, "LATENCY="))


def test_22_without_an_ai_turn_every_judged_metric_is_not_applicable_and_no_model_is_called(tenant, judge, monkeypatch):
    from app.db import session_scope
    from app.services.scores import scores_of

    judged = [tenant.metric("Judged one", type="llm_judge", prompt=PROMPT),
              tenant.metric("Judged two", type="llm_judge", prompt=PROMPT, eval_type="numeric")]
    call_id = ingest(tenant.project_id, conversation([turn(1, "user", "I need a person.", 0, 1), turn(2, "human_agent", "I am a person.", 2, 3)]))
    tenant.score(call_id)
    assert not judge.prompts
    assert [(int(s["metric_id"]), s["state"], s["reason_code"]) for s in scores_in_clickhouse(call_id)] == [(m, "not_applicable", "no_ai_turns") for m in judged]
    with session_scope() as db:
        assert {v["state"] for v in scores_of(db, [call_id])[call_id]} == {"not_applicable"}


STEPS = {
    "Turn": {"role": "user", "content": "hi"},
    "ToolCall": {"name": "lookup"},
    "ToolResult": {"status": "ok"},
    "Retrieval": {"query": "q"},
    "InternalNote": {"author": "planner", "content": "route"},
    "Span": {"trace_id": "t", "span_id": "s", "started_at": "2026-12-01T00:00:00Z"},
}


@pytest.mark.parametrize("name", STEPS)
def test_23_an_unknown_field_on_a_step_is_refused(name):
    from app.evalcore import schema

    step = getattr(schema, name)
    good = step(**STEPS[name])
    with pytest.raises(ValidationError, match="surprise"):
        step(**STEPS[name], surprise=1)
    with pytest.raises(ValidationError, match="surprise"):
        schema.Conversation(source_type="api", external_id="x", steps=[{**good.model_dump(), "surprise": 1}])


def test_23_an_unknown_field_on_a_conversation_is_refused():
    from app.evalcore.schema import Conversation

    Conversation(source_type="api", external_id="x")
    with pytest.raises(ValidationError, match="surprise"):
        Conversation(source_type="api", external_id="x", surprise=1)


def test_07_two_concurrent_ingests_of_one_new_id_make_one_row(tenant):
    """Two sessions in two threads; the HTTP form of the same invariant runs against a server process."""
    import threading

    for _ in range(8):
        external_id, barrier, ids, errors = f"race-{secrets.token_hex(4)}", threading.Barrier(2), [], []

        def deliver():
            try:
                barrier.wait(10)
                ids.append(ingest(tenant.project_id, conversation([turn(1, "user", "Same delivery.", 0, 1)], external_id)))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=deliver) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert not errors and len(ids) == 2 and ids[0] == ids[1], (ids, errors)
        found = wait_until(lambda: pg("SELECT id FROM call_logs WHERE project_id = :p AND external_id = :e", p=tenant.project_id, e=external_id))
        assert len(found) == 1
