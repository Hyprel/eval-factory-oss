# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-5: the contract tests of bucket2-contract.md §8.8 about what dashboards count and answer. The number in each test's
name is its number there. Number 1 is in test_b2_5_golden_contract.py, number 19 in test_b2_5_speed_contract.py. Every
conversation here is synthetic."""
import ast
import secrets

import pytest
from test_b2_1_support import BACKEND, client, otlp_json  # noqa: F401
from test_b2_5_support import (
    NotBuilt,
    Shop,
    clickhouse_down,
    local,
    pending,
    shop,  # noqa: F401
    today,
    worker,  # noqa: F401
)



def groups(answer: dict) -> list[dict]:
    """The groups of a /scores/slice answer. §8.4 does not name the list: it is the only one in the answer."""
    [found] = [v for v in answer.values() if isinstance(v, list)]
    return found


def by_day(rows: list[dict]) -> dict[str, dict]:
    return {r["date"]: r for r in rows}


def month_end(shop) -> tuple[int, int, int]:
    """23:30 on the last day of last month and 00:30 the next day, both in Kolkata. The second is still the last day of
    the month in UTC: another partition than its local month."""
    metric = shop.metric("Month end")
    shop.decide(metric)
    late, early = shop.conv(local(today().day, "23:30")), shop.conv(local(today().day - 1, "00:30"))
    shop.plant(late, metric, "pass")
    shop.plant(early, metric, "fail")
    return metric, late, early


def test_02_a_conversation_counts_on_its_local_day_also_across_a_month_end(shop):
    metric, _, _ = month_end(shop)
    last, first = (local(today().day - n, "12:00").date().isoformat() for n in (0, 1))
    seen = shop.monitor(days=40)
    days = by_day(seen["daily"])
    assert [(days[d]["calls"], days[d]["passed"], days[d]["failed"]) for d in (last, first)] == [(1, 1, 0), (1, 0, 1)]
    of_metric = by_day(next(m for m in seen["metrics"] if m["metric_id"] == metric)["daily"])
    assert [(of_metric[d]["evaluations"], of_metric[d]["pass_rate"]) for d in (last, first)] == [(1, 1.0), (1, 0.0)]
    assert sum(d["evaluations"] for d in of_metric.values()) == 2


def test_02_a_window_that_starts_on_the_first_leaves_out_the_night_before(shop):
    metric, _, _ = month_end(shop)
    seen = shop.of_metric(metric, days=today().day)
    assert (seen["passed"], seen["failed"]) == (0, 1)


def test_02_days_are_those_of_the_projects_own_time_zone(client):
    """23:30 in New York is already the next day in UTC and in Kolkata."""
    tz = "America/New_York"
    there = Shop(client, tz)
    metric = there.metric("Late in New York")
    there.plant(there.conv(local(3, "23:30", tz)), metric, "pass")
    day = local(3, "12:00", tz).date().isoformat()
    seen = there.monitor(days=7)
    assert [d["date"] for d in seen["daily"] if d["calls"]] == [day]
    assert [d["date"] for d in seen["metrics"][0]["daily"] if d["evaluations"]] == [day]


def test_02_a_slice_by_day_uses_the_same_days(shop):
    metric, _, _ = month_end(shop)
    last, first = (local(today().day - n, "12:00").date().isoformat() for n in (0, 1))
    answer = shop.ask("GET", "/scores/slice", params={"metric_id": metric, "group_by": "day", "from": last, "to": first})
    assert {g["day"]: (g["passed"], g["failed"]) for g in groups(answer)} == {last: (1, 0), first: (0, 1)}
    only = shop.ask("GET", "/scores/slice", params={"metric_id": metric, "group_by": "day", "from": last, "to": last})
    assert [g["day"] for g in groups(only)] == [last]


def rated(shop) -> tuple[int, int]:
    """A metric with 8 passes, 2 failures and 5 errors, and one without a pass rule beside it."""
    metric, label = shop.metric("Rated"), shop.metric("Topic", eval_type="enum", enum_values=["order", "refund"])
    shop.decide(metric)
    for i, state in enumerate(["pass"] * 8 + ["fail"] * 2 + ["error"] * 5):
        call = shop.conv(local(1 + i % 5))
        shop.plant(call, metric, state)
        shop.plant(call, label, "pass", "order" if i % 2 else "refund")
    return metric, label


def test_03_a_rate_is_of_passes_and_failures_only(shop):
    metric, label = rated(shop)
    seen = shop.monitor()
    of = {m["metric_id"]: m for m in seen["metrics"]}
    assert (of[metric]["pass_rate"], of[metric]["passed"], of[metric]["failed"], of[metric]["scored"], of[metric]["errors"]) == (0.8, 8, 2, 10, 5)
    assert (of[label]["pass_rate"], of[label]["scored"], of[label]["evaluations"]) == (None, 0, 15)
    totals = seen["totals"]
    assert (totals["pass_rate"], totals["passed"], totals["failed"], totals["incomplete"], totals["judge_errors"]) == (0.8, 8, 2, 5, 5)


def test_03_the_eight_results_without_a_verdict_are_all_visible(shop):
    """`Monitor` has `errors` and `not_applicable`; §8.4 names no field for not_derivable, so it may have one of its own
    or be counted in one of those two."""
    metric, _ = rated(shop)
    for _ in range(3):
        shop.plant(shop.conv(local(2)), metric, "not_derivable")
    seen = shop.of_metric(metric)
    visible = seen["errors"] + seen["not_applicable"] + seen.get("not_derivable", 0)
    assert seen["pass_rate"] == 0.8
    assert visible == 8, f"/monitor shows {visible} of the 8 results without a verdict"


def reads(shop) -> dict[str, tuple[str, dict]]:
    """Every route that shows numbers or words from ClickHouse, and one conversation with a trace to ask about."""
    session, trace = f"traced-{secrets.token_hex(4)}", secrets.token_hex(16)
    sent = shop.client.post("/v1/traces", content=otlp_json(session, trace), headers={**shop.headers, "Content-Type": "application/json"})
    assert sent.status_code == 200, sent.text
    metric, call = shop.metric("Read"), shop.conv()
    shop.plant(call, metric, "pass")
    traced = next(c["id"] for c in shop.ask("GET", "/calls") if c["external_id"] == session)
    return {
        "monitor": ("/monitor", {}), "slice": ("/scores/slice", {"metric_id": metric, "group_by": "day"}),
        "search": ("/calls", {"q": "synthetic"}), "metric filter": ("/calls", {"metric_id": metric, "metric_passed": True}), "list": ("/calls", {}),
        "conversation": (f"/calls/{call}", {}), "traces": ("/traces", {}), "trace": (f"/traces/{trace}", {}), "spans": (f"/calls/{traced}/spans", {}),
        "metrics": ("/metrics", {}), "agreement": (f"/metrics/{metric}/feedback", {}),
    }


@pytest.mark.parametrize("name", [
    "monitor", "slice", "search", "metric filter", "list", "conversation", "traces", "trace", "spans",
    "metrics", "agreement",
])
def test_14_with_clickhouse_down_a_route_says_so_and_shows_no_zeros(shop, name):
    path, params = reads(shop)[name]
    with clickhouse_down():
        answer = shop.client.get(f"/api/v1{path}", params=params, headers=shop.headers)
    if answer.status_code == (404 if name == "slice" else 200):
        raise NotBuilt(f"{path} answered {answer.status_code} without ClickHouse")
    assert answer.status_code == 503, answer.text
    assert answer.headers.get("retry-after") == "5"
    assert set(answer.json()) == {"detail"}


@pytest.mark.parametrize("path", ["/overview/voice", "/settings", "/agents", "/projects"])
def test_14_what_needs_no_clickhouse_still_answers(shop, path):
    shop.conv(recording_url="https://example.invalid/a.wav")
    with clickhouse_down():
        shop.ask("GET", path)


def environments(shop) -> int:
    metric = shop.metric("Everywhere")
    shop.decide(metric)
    for environment, state in (("production", "pass"), ("unknown", "pass"), ("unknown", "fail"), ("simulation", "fail"), ("uat", "fail")):
        shop.plant(shop.conv(environment=environment), metric, state)
    return metric


def test_15_unknown_is_counted_and_a_simulation_is_not(shop):
    metric = environments(shop)
    seen = shop.monitor()
    assert (seen["totals"]["calls"], seen["totals"]["passed"], seen["totals"]["failed"]) == (3, 2, 1)
    [of] = [m for m in seen["metrics"] if m["metric_id"] == metric]
    assert (of["passed"], of["failed"], of["evaluations"]) == (2, 1, 3)


def test_15_the_answer_says_how_many_are_unknown(shop):
    environments(shop)
    assert shop.monitor()["unknown_environment"] == 2


def test_15_a_slice_by_environment_counts_the_same(shop):
    metric = environments(shop)
    found = groups(shop.ask("GET", "/scores/slice", params={"metric_id": metric, "group_by": "environment"}))
    assert {g["environment"]: (g["passed"], g["failed"]) for g in found} == {"production": (1, 0), "unknown": (1, 1)}


@pytest.mark.parametrize("group_by", ["external_id", "day,agent_id,channel,source", "metadata.", "metadata.a b", f"metadata.{'k' * 65}", "nonsense"])
def test_17_a_group_the_contract_does_not_name_is_refused(shop, group_by):
    metric = shop.metric("Sliced")
    shop.ask("GET", "/scores/slice", status=422, params={"metric_id": metric, "group_by": group_by})


def test_17_another_projects_metric_is_not_found(shop, client):
    mine, theirs = shop.metric("Mine"), Shop(client).metric("Theirs")
    shop.ask("GET", "/scores/slice", params={"metric_id": mine, "group_by": "day"})
    shop.ask("GET", "/scores/slice", status=404, params={"metric_id": theirs, "group_by": "day"})


def test_17_three_groups_and_a_metadata_key_are_answered(shop):
    metric, agent = shop.metric("Sliced"), shop.agent("Asha")
    for tier, state in (("gold", "pass"), ("gold", "fail"), ("silver", "pass"), ("silver", "error")):
        shop.plant(shop.conv(local(1), agent_id=agent, metadata={"tier": tier}), metric, state, metadata={"tier": tier})
    answer = shop.ask("GET", "/scores/slice", params={"metric_id": metric, "group_by": "day,agent_id,metadata.tier"})
    assert answer["truncated"] is False
    found = {g["metadata.tier"]: (g["agent_id"], g["passed"], g["failed"]) for g in groups(answer)}
    assert found == {"gold": (agent, 1, 1), "silver": (agent, 1, 0)}


def test_17_more_than_a_thousand_groups_are_cut_and_said_to_be(shop):
    from app import analytics_store

    metric, call = shop.metric("Many groups"), shop.conv()
    shop.plant(call, metric, "pass")
    [row] = analytics_store.read_scores([analytics_store.ConversationRef(shop.project_id, call, local(1), 0)])[call]
    # results alone: a slice counts results, and 1,001 conversations would take a minute to send
    analytics_store.write_scores([row.model_copy(update={"conversation_id": 800_000_000 + i, "metadata": {"ticket": f"t{i}"}}) for i in range(1001)])
    answer = shop.ask("GET", "/scores/slice", params={"metric_id": metric, "group_by": "metadata.ticket"})
    assert (len(groups(answer)), answer["truncated"]) == (1000, True)


# which columns and tables §8.1 stops filling, by the names the models give them
OLD_TABLES = {"Score", "Feedback"}
OLD_COLUMNS = {("CallLog", "transcript"), ("Issue", "evidence")}
ROW_NAMES = {"transcript": {"call", "c", "row", "known", "existing", "control", "conversation"}, "evidence": {"issue", "i", "target", "keep", "survivor"}}


def old_writes(tree: ast.AST) -> list[tuple[int, str]]:
    """Where code fills a column or table that B2-5 retires. Deleting from them is no writing."""
    found = []
    names = {a.asname or a.name: a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and (n.module or "").endswith("models") for a in n.names}

    def model(node) -> str:
        if isinstance(node, ast.Attribute) and getattr(node.value, "id", "") == "models":
            return node.attr
        return names.get(getattr(node, "id", ""), "")

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            made = model(node.func)
            if made in OLD_TABLES:
                found.append((node.lineno, f"{made}(...)"))
            for k in node.keywords:
                if (made, k.arg) in OLD_COLUMNS:
                    found.append((node.lineno, f"{made}({k.arg}=...)"))
                if made == "Span" and k.arg == "source" and getattr(k.value, "value", None) == "otel":
                    found.append((node.lineno, "Span(source='otel')"))
            called = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if called in ("insert", "pg_insert", "update", "bulk_insert_mappings") and node.args and model(node.args[0]) in OLD_TABLES:
                found.append((node.lineno, f"{called}({model(node.args[0])})"))
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in (e for target in targets for e in (target.elts if isinstance(target, ast.Tuple) else [target])):
                if isinstance(t, ast.Attribute) and getattr(t.value, "id", None) in ROW_NAMES.get(t.attr, ()):
                    found.append((node.lineno, f"{t.value.id}.{t.attr} = ..."))
    return found


@pending("5d", "code still fills the retired columns")
def test_20_no_code_fills_the_old_columns():
    app = BACKEND / "app"
    found = [f"{path.relative_to(app).as_posix()}:{line}: {what}" for path in sorted(app.rglob("*.py")) if "migrations" not in path.parts
             for line, what in old_writes(ast.parse(path.read_text(encoding="utf-8")))]
    assert not found, "code still fills the retired columns:\n" + "\n".join(found)


@pytest.mark.parametrize("source, flagged", [
    ("from ..models import Score\ndb.add(Score(project_id=1))", True),
    ("from ..models import Feedback as F\nF(agrees=True)", True),
    ("from ..models import Score\ndb.execute(update(Score).values(passed=True))", True),
    ("from ..models import CallLog\nCallLog(transcript=[])", True),
    ("call.transcript = []", True),
    ("issue.evidence, issue.title = [], ''", True),
    ("from ..models import Span as SpanRow\nSpanRow(source='otel')", True),
    ("from ..models import Score\ndb.execute(delete(Score))", False),
    ("from ..models import Span\nSpan(source='eval')", False),
    ("from ..models import CallLog\nCallLog(external_id='x')", False),
])
def test_20_the_lint_flags_what_it_is_meant_to(source, flagged):
    assert bool(old_writes(ast.parse(source))) is flagged
