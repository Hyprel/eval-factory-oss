# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The ClickHouse queries dashboards read (app/analytics_store.py): one test for each way a number could be wrong. Every test
has a project id of its own that no other test uses. The same numbers as today's pages: test_analytics_reads_parity.py."""
import itertools
import time
from datetime import date, datetime, timedelta, timezone

import pytest

from app import analytics_store as store
from app.analytics_store import ConversationFact, ConversationRef, CountRule, MetadataCount, ScoreRecord, ScoreScope, TraceHead, ValueCount
from app.evalcore.schema import InternalNote, Span, ToolCall, ToolResult, Turn
from app.services.errors import AnalyticsUnavailable, Invalid

AT = datetime(2026, 3, 4, 10, 0, tzinfo=timezone.utc)
AGENT, OTHER = 71, 72
_projects = itertools.count(910_001)


@pytest.fixture(scope="module", autouse=True)
def schema():
    store.init_schema()
    with store.bulk():
        yield


@pytest.fixture
def project() -> int:
    return next(_projects)


def score(project: int, conversation: int, metric: int = 1, state: str = "pass", **more) -> ScoreRecord:
    fields = {"conversation_started_at": AT, "scoring_version": 1, "run_id": 1, "content_version": 1, "has_rule": True, "value": state == "pass",
              "value_num": float(state == "pass"), "metric_slug": f"m{metric}", "metric_name": f"M{metric}", "metric_type": "llm_judge",
              "eval_type": "binary", "engine_version": "1", "agent_id": AGENT, "environment": "production", "channel": "voice", "source": "api",
              "created_at": AT}
    return ScoreRecord(project_id=project, conversation_id=conversation, metric_id=metric, state=state, **{**fields, **more})


def label(project: int, conversation: int, value: str, metric: int = 2, **more) -> ScoreRecord:
    return score(project, conversation, metric, value=value, value_num=None, eval_type="enum", has_rule=False, **more)


def scope(project: int, live=((1, 1), (2, 1)), excluded=(), agents=(AGENT, OTHER), **more) -> ScoreScope:
    return ScoreScope(project, CountRule(live, agents, excluded), **more)


def ref(project: int, conversation: int, version: int = 1) -> ConversationRef:
    return ConversationRef(project, conversation, AT, version)


def total(found, metric: int = 1) -> tuple[int, int]:
    mine = [row.tally for row in found if row.metric_id == metric]
    return sum(t.passed for t in mine), sum(t.failed for t in mine)


# counting results

def test_every_outcome_is_counted_apart_and_only_a_pass_rule_makes_a_pass(project):
    states = ["pass"] * 8 + ["fail"] * 2 + ["error"] * 5 + ["not_derivable"] * 3 + ["not_applicable"]
    store.write_scores([score(project, i, state=s) for i, s in enumerate(states, 1)] + [label(project, 1, "claim")])
    ruled, informational = store.count_scores(scope(project))
    assert ruled.tally[:6] == (8, 2, 5, 1, 3, 10)
    assert informational.tally[:6] == (0, 0, 0, 0, 0, 1)


def test_a_result_scored_again_counts_once(project):
    store.write_scores([score(project, 1, state="fail")])
    store.write_scores([score(project, 1, state="pass")])
    assert total(store.count_scores(scope(project))) == (1, 0)
    assert store.count_values(scope(project)) == [ValueCount(1, True, 1, 1, 0)]


def test_a_result_without_a_value_is_not_a_pass(project):
    store.write_scores([score(project, 1, value=None, value_num=None), score(project, 2, metric=2, state="error", value=None)])
    assert total(store.count_scores(scope(project))) == (0, 0)


def test_a_conversation_counts_on_its_local_day_also_across_a_month_end(project):
    late = datetime(2026, 3, 31, 18, 15, tzinfo=timezone.utc)  # 23:45 in India
    store.write_scores([score(project, 1, conversation_started_at=late), score(project, 2, conversation_started_at=late + timedelta(minutes=30))])
    start = datetime(2026, 3, 30, 18, 30, tzinfo=timezone.utc)
    found = store.count_scores(scope(project, tz="Asia/Kolkata", start=start))
    assert [(r.day, r.tally.passed) for r in found] == [(date(2026, 3, 31), 1), (date(2026, 4, 1), 1)]
    # the start is inside the period, the end is not
    assert total(store.count_scores(scope(project, start=late, end=late + timedelta(minutes=30)))) == (1, 0)


def test_yes_and_no_are_not_averaged(project):
    store.write_scores([score(project, 1), score(project, 2, state="fail"),
                        score(project, 1, 2, value=4, value_num=4, eval_type="score"), score(project, 2, 2, value=1, value_num=1, eval_type="score")])
    yes_no, points = store.count_scores(scope(project))
    assert (yes_no.tally.value_sum, yes_no.tally.value_count) == (0, 0)
    assert (points.tally.value_sum, points.tally.value_count) == (5, 2)


def test_the_result_of_one_step_is_not_a_conversations_result(project):
    store.write_scores([score(project, 1), score(project, 1, state="fail", target_step_idx=3), score(project, 1, state="fail", target_span_id="ab")])
    assert total(store.count_scores(scope(project))) == (1, 0)
    assert store.conversations_with(scope(project), 1, passed=False) == []
    assert store.failed_metrics([ref(project, 1)], scope(project).rule) == {1: []}
    assert [r.state for r in store.newest_scores([ref(project, 1)], [(1, 1)])[1]] == ["pass"]


def test_only_the_live_version_of_a_metric_counts(project):
    store.write_scores([score(project, 1, state="fail"), score(project, 1, scoring_version=2), score(project, 2, state="fail")])
    assert total(store.count_scores(scope(project, live=[(1, 2)]))) == (1, 0)


def test_a_metric_does_not_count_for_an_excluded_agent(project):
    store.write_scores([score(project, 1), score(project, 2, agent_id=OTHER), score(project, 3, agent_id=0)])
    assert total(store.count_scores(scope(project, excluded=[(1, OTHER)]))) == (2, 0)
    assert total(store.count_scores(scope(project, excluded=[(1, 0)]))) == (2, 0)


def test_a_deleted_agent_is_no_agent(project):
    gone = 99
    store.write_scores([score(project, 1), score(project, 2, agent_id=gone), score(project, 3, agent_id=0)])
    assert total(store.count_scores(scope(project, agent_id=0))) == (2, 0)
    assert total(store.count_scores(scope(project, excluded=[(1, 0)]))) == (1, 0)  # a rule for "no agent" covers it
    assert {r.group["agent_id"]: r.tally.passed for r in store.slice_scores(scope(project), ["agent_id"]).rows} == {AGENT: 1, None: 2}


def test_test_calls_are_left_out_and_unknown_ones_are_not(project):
    store.write_scores([score(project, i, environment=e) for i, e in enumerate(("production", "unknown", "uat", "simulation"), 1)])
    assert total(store.count_scores(scope(project))) == (2, 0)
    assert total(store.count_scores(scope(project, environments=None))) == (4, 0)


def test_nothing_counts_without_metrics_and_projects_are_apart(project):
    store.write_scores([score(project, 1)])
    assert store.count_scores(scope(project, live=[], agents=[])) == []
    assert store.count_scores(scope(project + 50_000)) == []


# labels, and the verdict of the whole conversation

def test_labels_say_how_their_conversations_ended(project):
    store.write_scores([label(project, i, "claim") for i in (1, 2, 3, 4)] + [label(project, 5, "प्रीमियम")] +
                       [score(project, 1), score(project, 2, state="fail"), score(project, 3, state="error"), score(project, 4), score(project, 5)])
    found = store.count_values(scope(project), expert_failed=[4])
    assert [v for v in found if v.metric_id == 2] == [ValueCount(2, "claim", 4, 1, 2), ValueCount(2, "प्रीमियम", 1, 1, 0)]
    assert [(v.value, v.conversations) for v in found if v.metric_id == 1] == [(True, 3), (False, 1)]


def test_after_a_prompt_edit_a_conversation_keeps_its_verdict_until_it_is_scored_again(project):
    # metric 1 is edited: conversation 1 failed the old prompt, 2 failed it too and passes the new one
    store.write_scores([label(project, i, "claim") for i in (1, 2)] + [score(project, i, state="fail") for i in (1, 2)] +
                       [score(project, 2, scoring_version=2), score(project, 2, state="fail", scoring_version=3)])  # 3 is not live yet
    edited = scope(project, live=[(1, 2), (2, 1)])
    assert [v for v in store.count_values(edited) if v.metric_id == 2] == [ValueCount(2, "claim", 2, 1, 1)]
    assert store.failed_metrics([ref(project, 1), ref(project, 2)], edited.rule) == {1: ["M1"], 2: []}
    newest = store.newest_scores([ref(project, 1), ref(project, 2)], edited.rule.live)
    assert {c: [(r.metric_id, r.scoring_version) for r in rows] for c, rows in newest.items()} == {1: [(1, 1), (2, 1)], 2: [(1, 2), (2, 1)]}


def test_a_metric_that_does_not_count_fails_nobody(project):
    store.write_scores([label(project, 1, "claim"), score(project, 1, state="fail"), score(project, 1, 3, state="fail")])
    off = scope(project, excluded=[(1, AGENT)])  # and metric 3 is switched off: not in `live`
    assert [(v.passed, v.failed) for v in store.count_values(off)] == [(0, 0)]
    assert store.failed_metrics([ref(project, 1)], off.rule) == {1: []}


def test_the_most_common_reason(project):
    reasons = ["No timing was recorded."] * 2 + [" \n", "", "x" * 400]
    store.write_scores([score(project, i, state="not_applicable", explanation=r) for i, r in enumerate(reasons, 1)] +
                       [score(project, 9, 2, state="not_applicable", explanation="y" * 400)])
    assert store.common_reasons(scope(project), [1, 2, 3]) == {1: "No timing was recorded.", 2: "y" * 301}


# metadata

def test_a_metadata_key_with_a_different_value_everywhere_is_no_breakdown(project, monkeypatch):
    monkeypatch.setattr(store, "_SAMPLE", 70)
    meta = [{"tier": "gold" if i % 2 else "silver", "customer": f"c{i}", "note": "x" * 61, "empty": ""} for i in range(1, 81)]
    store.write_scores([score(project, i, state="fail" if i <= 10 else "pass", metadata=m) for i, m in enumerate(meta, 1)])
    assert store.count_metadata(scope(project)) == [MetadataCount("tier", "gold", 40, 35, 5), MetadataCount("tier", "silver", 40, 35, 5)]
    # also when the sample does not show it
    monkeypatch.setattr(store, "_SAMPLE", 5)
    assert {row.key for row in store.count_metadata(scope(project))} == {"tier"}


def test_a_wide_metadata_key_is_dropped_before_the_full_count(project, monkeypatch):
    store.write_scores([score(project, i, metadata={"customer": f"c{i}"}) for i in range(1, 81)])
    asked = []
    count = store._count
    monkeypatch.setattr(store, "_count", lambda sql, params: asked.append(params) or count(sql, params))
    assert store.count_metadata(scope(project)) == []
    assert asked[-1]["wide"] == ["customer"]


def test_a_conversation_counts_once_per_metadata_value_with_what_it_had_last(project):
    store.write_scores([score(project, 1, metadata={"tier": "silver"}), label(project, 1, "claim", metadata={"tier": "gold"}, created_at=AT + timedelta(hours=1))])
    assert store.count_metadata(scope(project)) == [MetadataCount("tier", "gold", 1, 1, 0)]


# slices

def test_a_slice_groups_by_up_to_three_dimensions(project):
    store.write_scores([score(project, 1, metadata={"plan.tier": "gold"}), score(project, 2, state="fail", metadata={"plan.tier": "gold"}),
                        score(project, 3, agent_id=OTHER)])
    found = store.slice_scores(scope(project), ["day", "agent_id", "metadata.plan.tier"])
    assert [(r.group, r.tally.passed, r.tally.failed) for r in found.rows] == [
        ({"day": AT.date(), "agent_id": AGENT, "metadata.plan.tier": "gold"}, 1, 1),
        ({"day": AT.date(), "agent_id": OTHER, "metadata.plan.tier": None}, 1, 0)]
    assert not found.truncated
    for name in store._DIMENSIONS:
        assert sum(r.tally.measured for r in store.slice_scores(scope(project), [name]).rows) == 3, name


@pytest.mark.parametrize("group_by", [["external_id"], ["day", "agent_id", "source", "channel"], [], ["day", "day"], ["metadata."],
                                      ["metadata.a b"], ["metadata." + "k" * 65], ["day) --"], ["metadata.k'"], ["day\n"], ["metadata.k\n"]])
def test_a_slice_by_anything_else_is_refused(project, group_by, monkeypatch):
    monkeypatch.setattr(store, "_query", lambda *a, **k: pytest.fail("asked ClickHouse"))
    with pytest.raises(Invalid):
        store.slice_scores(scope(project), group_by)


def test_a_slice_with_too_many_groups_says_so(project):
    store.write_scores([score(project, i, metadata={"customer": str(i)}) for i in range(1, 1002)] + [score(project, 2000, metadata={"customer": "7"})])
    found = store.slice_scores(scope(project), ["metadata.customer"])
    assert (len(found.rows), found.truncated, found.rows[0].group) == (1000, True, {"metadata.customer": "7"})


# finding conversations

def test_conversations_by_what_a_metric_found(project):
    store.write_scores([score(project, 1), score(project, 2, state="fail"), score(project, 3, state="error", value=None),
                        score(project, 4, state="not_applicable", value=None), score(project, 5, value=None), label(project, 1, "क्लेम"),
                        label(project, 2, "3"), label(project, 3, 3), label(project, 4, None)])

    def found(metric=1, **how):
        return sorted(store.conversations_with(scope(project), metric, **how))

    assert found() == [1, 2, 3, 4, 5]
    assert (found(passed=True), found(passed=False)) == ([1], [2])
    assert (found(state="ok"), found(state="error"), found(state="not_applicable")) == ([1, 2, 5], [3], [4])
    assert (found(value="yes"), found(value="no")) == ([1], [2])
    assert (found(2, value="क्लेम"), found(2, value="3"), found(2, value="null"), found(2, has_value=True)) == ([1], [2, 3], [], [1, 2, 3])
    assert found(3) == []


def test_text_search_names_the_version_it_found(project):
    steps = [Turn(role="user", content="मेरा Claim नंबर", idx=1), ToolCall(call_id="1", name="find_policy", arguments={"city": "Pune"}, idx=2),
             ToolResult(call_id="1", name="find_policy", status="ok", result={"state": "lapsed"}, idx=3), InternalNote(author="ops", content="secret", idx=4)]
    store.write_steps(ref(project, 1, 5), steps)
    store.write_steps(ref(project, 1, 6), [Turn(role="user", content="masked", idx=1)])  # what Postgres points at now
    store.write_spans(ref(project, 1, 6), [Span(trace_id="a" * 32, span_id="b" * 16, started_at=AT, input="secret")])

    def found(text, start=AT - timedelta(days=1), end=None):
        return store.search_text(project, text, start, end)

    for text in ("claim", "मेरा", "FIND_POLICY", "pune", "lapsed"):
        assert found(text) == [(1, 5)], text
    assert found("masked") == [(1, 6)]
    assert found("secret") == found("%") == found("mask_d") == []
    assert found("masked", start=AT + timedelta(seconds=1)) == found("masked", end=AT) == []
    with pytest.raises(Invalid):
        found("  ")


# pages of conversations

def _fact(at: ConversationRef, agent_id: int) -> ConversationFact:
    return ConversationFact(project_id=at.project_id, conversation_id=at.id, started_at=at.started_at, content_version=at.content_version,
                            external_id="x", source="api", channel="voice", environment="production", agent_id=agent_id)


def test_turns_and_transcripts_are_those_of_the_version_asked_for(project):
    said = [Turn(role="assistant", content="Hello", idx=1), Turn(role="user", content="Hi", idx=2), Turn(role="human_agent", content="Me", idx=3),
            Turn(role="system", content="s", idx=4), ToolCall(call_id="1", name="t", idx=5)]
    store.write_steps(ref(project, 1, 1), said + [Turn(role="user", content="old", idx=6)])
    store.write_steps(ref(project, 1, 2), said)
    store.write_steps(ref(project, 2, 3), said[:1])
    store.write_spans(ref(project, 1, 2), [Span(trace_id="a" * 32, span_id="b" * 16, started_at=AT, input="big")])
    page = [ref(project, 1, 2), ref(project, 2, 3), ref(project, 3, 4)]
    assert store.turn_counts(page) == {1: 2, 2: 1, 3: 0}
    assert store.read_transcripts(page) == {1: said, 2: said[:1], 3: []}
    assert len(store.read_steps(page)[1]) == 6  # with the span


def test_more_conversations_than_fit_in_one_statement(project):
    many = [ref(project, i) for i in range(1, 2502)]
    store.write_scores([score(project, r.id, state="fail") for r in many])
    failed = store.failed_metrics(many, scope(project).rule)
    assert len(failed) == 2501 and all(names == ["M1"] for names in failed.values())
    assert store.read_transcripts(many) == {r.id: [] for r in many}
    # lists far larger than ClickHouse takes in one parameter
    assert store.count_values(scope(project), expert_failed=range(1, 100_000))[0].failed == 2501
    assert store.count_scores(scope(project, excluded=[(1, 100 + i) for i in range(20_000)] + [(1, AGENT)])) == []


# traces

def _span(trace: str, n: int, at: datetime, **more) -> Span:
    return Span(trace_id=trace * 32, span_id=f"{n:016x}", started_at=at, **more)


def test_traces_page_by_page_newest_first(project):
    tick = timedelta(microseconds=1)
    store.write_spans(ref(project, 1), [_span("a", 1, AT), _span("a", 2, AT + tick * 9, status="error")])
    store.write_spans(ref(project, 2), [_span("b", 3, AT + tick), _span("c", 4, AT + tick)])
    store.write_spans(ref(project, 2), [_span("b", 3, AT + tick)])  # sent again
    a, b, c = (TraceHead(t * 32, at, who) for t, at, who in (("a", AT, 1), ("b", AT + tick, 2), ("c", AT + tick, 2)))
    assert store.list_traces(project) == [c, b, a]
    first = store.list_traces(project, limit=1)
    second = store.list_traces(project, limit=1, before=(first[0].started_at, first[0].trace_id))
    third = store.list_traces(project, limit=1, before=(second[0].started_at, second[0].trace_id))
    assert first + second + third == [c, b, a]
    assert store.list_traces(project, errors=True) == [a]
    store.write_spans(ref(project, 1), [_span("a", 2, AT + tick * 9, status="ok")])  # corrected by its sender
    assert store.list_traces(project, errors=True) == []

    store.write_conversation(ref(project, 1), _fact(ref(project, 1), OTHER))
    store.write_conversation(ref(project, 1, 2), _fact(ref(project, 1, 2), AGENT))  # moved since
    assert (store.list_traces(project, agent_id=AGENT), store.list_traces(project, agent_id=OTHER)) == ([a], [])


def test_a_trace_that_moved_is_read_once_from_where_it_is_now(project):
    before, after = ref(project, 1), ref(project, 2)
    for where in (before, after):  # the old copy is removed after the move, or left when ClickHouse did not answer
        store.write_spans(where, [_span("a", 1, AT), _span("a", 2, AT)])
    assert store.list_traces(project) == [TraceHead("a" * 32, AT, 2)]
    assert [(t.conversation_id, t.span.span_id[-1]) for t in store.read_traces(project, ["a" * 32])["a" * 32]] == [(2, "1"), (2, "2")]
    assert [s.span_id[-1] for s in store.read_spans(after)] == ["1", "2"] and store.read_spans(ref(project, 3)) == []


def test_one_trace_whole_and_a_page_of_them_light(project):
    sent = _span("d", 1, AT, input="in", output="out", attributes={"k": 1}, model="m", tokens_in=3)
    store.write_spans(ref(project, 1), [_span("d", 2, AT + timedelta(seconds=1), parent_span_id=sent.span_id), sent])
    found = store.read_traces(project, ["d" * 32])["d" * 32]
    whole = [t.span for t in found]
    assert {t.conversation_id for t in found} == {1}
    assert whole[0] == sent and [s.span_id for s in whole] == [f"{1:016x}", f"{2:016x}"]
    light = store.read_traces(project, ["d" * 32, "e" * 32], content=False)
    assert {i: [t.span for t in of] for i, of in light.items()} == {"d" * 32: [sent.model_copy(update={"input": "", "output": "", "attributes": {}}), whole[1]]}
    assert store.read_traces(project + 50_000, ["d" * 32]) == store.read_traces(project, []) == {}


# deletes and limits

def test_what_was_deleted_is_not_read(project):
    store.write_scores([score(project, 1), score(project, 2)])
    store.write_steps(ref(project, 1), [Turn(role="user", content="gone", idx=1)])
    store.write_spans(ref(project, 1), [_span("f", 1, AT)])
    store.delete_conversations([ref(project, 1)])
    assert total(store.count_scores(scope(project))) == (1, 0)
    assert store.search_text(project, "gone", AT) == store.list_traces(project) == []


def test_erasing_may_take_longer_than_a_page_waits(project, monkeypatch):
    monkeypatch.setattr(store.settings, "clickhouse_timeout_s", 1)
    with pytest.raises(AnalyticsUnavailable):
        store._command("SELECT sleep(2)")
    store._command("SELECT sleep(2)", limit_s=store.ERASE_LIMIT_S)
    allowed = []
    monkeypatch.setattr(store, "_command", lambda sql, parameters=None, limit_s=None: allowed.append(limit_s))
    store.purge_partitions([202603])
    assert allowed == [25 * 60] * 3


def test_the_server_stops_a_query_at_its_limit_and_that_is_unavailable_not_zero(project, monkeypatch):
    slow = "SELECT sum(sleepEachRow(0.1)) FROM numbers(50) SETTINGS max_block_size = 1"
    began = time.monotonic()
    with pytest.raises(AnalyticsUnavailable) as stopped:
        store._query(slow, limit_s=1)
    assert time.monotonic() - began < 4 and "TIMEOUT_EXCEEDED" in str(stopped.value.__cause__)


@pytest.mark.parametrize("ask", [
    lambda s, r: store.count_scores(s), lambda s, r: store.count_values(s), lambda s, r: store.count_metadata(s),
    lambda s, r: store.common_reasons(s, [1]), lambda s, r: store.slice_scores(s, ["day"]), lambda s, r: store.conversations_with(s, 1),
    lambda s, r: store.search_text(1, "x", AT), lambda s, r: store.failed_metrics([r], s.rule), lambda s, r: store.newest_scores([r], [(1, 1)]),
    lambda s, r: store.turn_counts([r]), lambda s, r: store.read_transcripts([r]), lambda s, r: store.list_traces(1),
    lambda s, r: store.read_traces(1, ["a"]), lambda s, r: store.read_spans(r), lambda s, r: store.edited_since(s)])
def test_without_clickhouse_every_read_says_so(project, ask, monkeypatch):
    monkeypatch.setattr(store.settings, "clickhouse_url", "http://voicebench:voicebench@127.0.0.1:9/none_test")
    with pytest.raises(AnalyticsUnavailable):
        ask(scope(project), ref(project, 1))
