# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The ClickHouse queries give the numbers /monitor and /calls take from Postgres: one filled project, copied by the
product's own backfill, then compared number by number. Once a page reads ClickHouse itself, its comparison here says
nothing more and can go."""
import json
import random
import secrets
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import pytest
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import analytics_store as store
from app import windows
from app.analytics_store import CountRule, ScoreScope
from app.db import session_scope
from app.eval.verdict import passes
from app.main import app
from app.models import Agent, AgentMetricOff, CallLog, Metric, Score
from app.routers.monitor import _rate
from app.services import backfill, conversations, scores

CONVERSATIONS = 240
METRICS = [("Greeting", "binary", {}), ("Resolved", "binary", {}), ("Polite", "binary", {}), ("Compliant", "binary", {}), ("Off", "binary", {}),
           ("Quality", "score", {"op": ">=", "value": 3}), ("Intent", "enum", {}), ("Mood", "enum", {"op": "!=", "value": "angry"}),
           ("Latency", "numeric", {"op": "<", "value": 4}), ("Never", "binary", {})]


def _value(rng: random.Random, name: str, kind: str):
    if kind == "enum":
        return rng.choice(["calm", "angry", "happy"] if name == "Mood" else ["claim", "billing", "नवीनीकरण"])
    return rng.random() < 0.95 if kind == "binary" else rng.randint(1, 5) if kind == "score" else rng.randint(0, 45) / 10


def _fill(project_id: int) -> int:
    """Conversations of 40 days with every kind of result; returns the id of the agent that is deleted later."""
    rng = random.Random(5)
    now = datetime.now(timezone.utc)
    with session_scope() as db:
        agents = [Agent(project_id=project_id, name=f"A{i}", provider="mock", provider_config={"eval_scope": "agent"} if i == 2 else {})
                  for i in range(4)]
        db.add_all(agents)
        db.flush()
        metrics = [Metric(project_id=project_id, name=name, slug=name.lower(), type="custom_code", code="result = True", eval_type=kind,
                          pass_condition=rule, enabled=name != "Off", agent_id=agents[2].id if name == "Polite" else None,
                          role="deciding")
                   for name, kind, rule in METRICS]
        db.add_all(metrics)
        db.flush()
        db.add(AgentMetricOff(agent_id=agents[1].id, metric_id=metrics[3].id))
        for i in range(CONVERSATIONS):
            at = now - timedelta(minutes=rng.randint(1, 40 * 24 * 60))
            call = CallLog(project_id=project_id, agent_id=None if i % 11 == 0 else agents[i % 4].id, source="api", external_id=f"p-{i}",
                           status="completed", duration_s=30.0, call_started_at=at, started_at=at, created_at=at,
                           environment=rng.choice(["production"] * 6 + ["unknown", "uat", "simulation"]),
                           call_metadata={"tier": rng.choice(["gold", "silver"]), "vip": i % 3 == 0, "customer": f"c{i}"},
                           transcript=[{"role": "agent", "content": f"Hello {i}"}, {"role": "caller", "content": f"My Claim {i % 7} is open"},
                                       {"role": "tool_call", "content": "find({})", "data": {"id": "1", "name": "find", "arguments": {}}},
                                       {"role": "tool_result", "content": f"found {i % 5}", "data": {"id": "1", "name": "find", "result": f"found {i % 5}"}},
                                       {"role": "system", "content": "s"}])
            db.add(call)
            db.flush()
            for m in metrics:
                status = "not_applicable" if m.name == "Never" else rng.choices(["ok", "error", "not_applicable"], [90, 4, 6])[0]
                value = _value(rng, m.name, m.eval_type) if status == "ok" else None
                db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_slug=m.slug, metric_version=1,
                             metric_type="custom_code", eval_type=m.eval_type, status=status, value=value,
                             passed=passes(m.eval_type, value, m.pass_condition),
                             explanation=rng.choice(["Not heard in this call.", "", " \n"]) if status == "not_applicable" else "Because."))
            if i % 40 == 7:
                db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=None, metric_name="SME review", metric_slug="sme", metric_type="sme",
                             eval_type="binary", status="ok", value=False, passed=False, explanation="expert"))
        return agents[3].id


def _muddy(project_id: int) -> None:
    """What ClickHouse holds besides the results that count."""
    with session_scope() as db:
        refs = [conversations.ref_of(c) for c in db.scalars(select(CallLog).where(CallLog.project_id == project_id))]
        facts = {r.id: store.read_fact(r) for r in refs[::9]}
    current = [r for rows in store.read_scores(refs).values() for r in rows]
    again = [r.model_copy(update={"run_id": r.run_id + 1}) for r in current]
    draft = [r.model_copy(update={"scoring_version": 9, "state": "fail", "has_rule": True}) for r in current[::3]]  # a version not live yet
    steps = [r.model_copy(update={"target_step_idx": 2, "state": "fail", "has_rule": True}) for r in current[::3]]
    store.write_scores(again + draft + steps)
    for ref in refs[::9]:  # a write that never committed
        ghost = ref._replace(content_version=ref.content_version + 10**9)
        store.write_conversation(ghost, facts[ref.id].model_copy(update={"content_version": ghost.content_version}))
        store.write_steps(ghost, store.read_transcripts([ref])[ref.id])


@pytest.fixture(scope="module")
def filled():
    with TestClient(app) as client:
        sign_in(client, f"Parity {secrets.token_hex(4)}")
        project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
        gone = _fill(project_id)
        with store.bulk():
            assert backfill.run(project_id) == CONVERSATIONS
            _muddy(project_id)
        with session_scope() as db:
            db.delete(db.get(Agent, gone))
        with session_scope() as db:
            ids = list(db.scalars(select(CallLog.id).where(CallLog.project_id == project_id)))
            assert not db.scalar(select(CallLog.id).where(CallLog.agent_id == gone))
            scores.reconcile_calls(db, ids)
        yield client, project_id


def _scope(project_id: int, agent_id=None) -> tuple[ScoreScope, list[int]]:
    """What services/scores.py will build from Postgres, and the conversations an expert failed."""
    with session_scope() as db:
        agents = {a.id: a for a in db.scalars(select(Agent).where(Agent.project_id == project_id))}
        metrics = list(db.scalars(select(Metric).where(Metric.project_id == project_id, Metric.enabled.is_(True))))
        off = {tuple(row) for row in db.execute(select(AgentMetricOff.metric_id, AgentMetricOff.agent_id))}
        own = {i for i, a in agents.items() if a.provider_config.get("eval_scope") == "agent"}
        excluded = [(m.id, a) for m in metrics for a in (0, *agents)
                    if (m.id, a) in off or (m.agent_id not in (None, a)) or (m.agent_id is None and a in own)]
        expert = list(db.scalars(select(Score.call_log_id).where(Score.project_id == project_id, Score.metric_type == "sme")))
        rule = CountRule([(m.id, m.scoring_version or m.version) for m in metrics], list(agents), excluded)
    window = windows.window(30, windows.DEFAULT_TZ)
    return ScoreScope(project_id, rule, start=window.start, tz=window.tz, agent_id=agent_id), [i for i in expert if i]


def _shown(value) -> str:
    return ("yes" if value else "no") if isinstance(value, bool) else str(value)


@pytest.mark.parametrize("whose", ["all", "one agent"])
def test_the_numbers_of_monitor(filled, whose):
    client, project_id = filled
    with session_scope() as db:
        agent = db.scalar(select(Agent.id).where(Agent.project_id == project_id, Agent.name == "A1")) if whose == "one agent" else None
    page = client.get("/api/v1/monitor", params={"days": 30, "agent_id": agent or "all"}).json()
    scope, expert = _scope(project_id, agent)
    assert page["totals"]["calls"] > 10 and page["range"]["tz"] == scope.tz

    by_metric = defaultdict(list)
    for row in store.count_scores(scope):
        by_metric[row.metric_id].append(row)
    labels = defaultdict(list)
    for row in store.count_values(scope, expert):
        labels[row.metric_id].append(row)
    assert set(by_metric) == {m["metric_id"] for m in page["metrics"]}
    assert page["totals"]["judge_errors"] == sum(r.tally.errored for rows in by_metric.values() for r in rows) > 0

    def average(rows):
        n = sum(r.tally.value_count for r in rows)
        return round(sum(r.tally.value_sum for r in rows) / n, 2) if n else None

    for m in page["metrics"]:
        rows = by_metric[m["metric_id"]]
        sums = {name: sum(getattr(r.tally, field) for r in rows) for name, field in
                (("passed", "passed"), ("failed", "failed"), ("errors", "errored"), ("not_applicable", "not_applicable"), ("evaluations", "measured"))}
        assert sums == {name: m[name] for name in sums}, m["name"]
        assert average(rows) == m["avg_value"], m["name"]
        days = {r.day.isoformat(): r for r in rows}
        for d in m["daily"]:
            mine = [days[d["date"]]] if d["date"] in days else []
            assert (d["evaluations"], d["pass_rate"], d["avg_value"]) == (
                sum(r.tally.measured for r in mine), _rate(sum(r.tally.passed for r in mine), sum(r.tally.failed for r in mine)), average(mine))
        assert {x["value"]: x["count"] for x in m["distribution"]} == {_shown(v.value): v.conversations for v in labels[m["metric_id"]]}, m["name"]

    never = next(m for m in page["metrics"] if m["not_measured"])
    assert store.common_reasons(scope, [never["metric_id"]]) == {never["metric_id"]: "Not heard in this call."}
    assert "Not heard in these conversations." in never["not_measured_reason"]

    compared = Counter()
    metadata = {(r.key, _shown({"true": True, "false": False}.get(r.value, r.value))): r for r in store.count_metadata(scope, expert)}
    for b in page["breakdowns"]:
        for v in (v for v in b["values"] if not v["no_label"]):
            found = (metadata[b["key"], v["value"]] if b["source"] == "metadata"
                     else next(x for x in labels[b["metric_id"]] if x.value == v["value"]))
            assert (found.conversations, found.passed + found.failed, found.failed) == (v["calls"], v["scored"], v["failed"]), (b["key"], v)
            compared[b["source"]] += 1
    assert compared["metadata"] >= 4 and compared["metric"] >= 5
    assert {key for key, _ in metadata} >= {"tier", "vip"}


def test_the_conversations_behind_each_number(filled):
    client, project_id = filled
    scope, _ = _scope(project_id)
    page = client.get("/api/v1/monitor", params={"days": 30, "agent_id": "all"}).json()

    def listed(link):
        items = client.get(link["path"].replace("/calls", "/api/v1/calls"), params={**link["query"], "limit": 500}).json()
        return sorted(i["id"] for i in items)

    for m in page["metrics"]:
        for name, how in (("passed", {"passed": True}), ("failed", {"passed": False}), ("evaluated", {"state": "ok"}), ("errors", {"state": "error"}),
                          ("not_applicable", {"state": "not_applicable"})):
            assert sorted(store.conversations_with(scope, m["metric_id"], **how)) == listed(m["links"][name]), (m["name"], name)
    for b in (b for b in page["breakdowns"] if b["source"] == "metric"):
        for v in (v for v in b["values"] if not v["no_label"]):
            assert sorted(store.conversations_with(scope, b["metric_id"], value=v["value"])) == listed(v["link"])


def test_the_rows_and_the_search_of_the_conversation_list(filled):
    client, project_id = filled
    scope, expert = _scope(project_id)
    items = {i["id"]: i for i in client.get("/api/v1/calls", params={"limit": 500}).json()}
    with session_scope() as db:
        refs = [conversations.ref_of(c) for c in db.scalars(select(CallLog).where(CallLog.project_id == project_id))]
        said = {c.id: conversations.mirrored(c) for c in db.scalars(select(CallLog).where(CallLog.project_id == project_id))}
    assert len(refs) == len(items) == CONVERSATIONS
    assert store.turn_counts(refs) == {i: item["turns"] for i, item in items.items()}
    failed = store.failed_metrics(refs, scope.rule)
    assert {i: sorted([*names, *["SME review"] * (i in expert)]) for i, names in failed.items()} == {
        i: sorted(item["failed_metrics"]) for i, item in items.items()}
    transcripts = store.read_transcripts(refs)
    assert {i: [t["content"] for t in conversations.transcript_of_steps(steps)] for i, steps in transcripts.items()} == {
        i: [t["content"] for t in turns] for i, turns in said.items()}

    pointed_at = {(r.id, r.content_version) for r in refs}
    long_ago = datetime.now(timezone.utc) - timedelta(days=60)
    for text in ("claim 3", "HELLO 12", "found 4", "find({", "caller", "100%"):
        hits = {i for i, version in store.search_text(project_id, text, long_ago) if (i, version) in pointed_at}
        assert hits == {i["id"] for i in client.get("/api/v1/calls", params={"q": text, "limit": 500, "days": 60}).json()}, text


def test_a_slice_adds_up_to_the_same_totals(filled):
    _, project_id = filled
    scope, _ = _scope(project_id)
    per_metric = Counter()
    for row in store.count_scores(scope):
        per_metric[row.metric_id] += row.tally.measured
    found = store.slice_scores(scope, ["metric_id", "day", "metadata.tier"])
    sliced = Counter()
    for row in found.rows:
        sliced[row.group["metric_id"]] += row.tally.measured
        assert row.group["metadata.tier"] in ("gold", "silver")
    assert not found.truncated and +sliced == +per_metric
    assert json.dumps(found.rows, default=str)


def test_a_corrected_start_does_not_move_or_double_a_result(filled):
    """Last in the file: it changes the project. The page shows the corrected time, counts stay on the first one."""
    _, project_id = filled
    scope, _ = _scope(project_id)
    before = store.count_scores(scope)
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.project_id == project_id, CallLog.environment == "production",
                                                CallLog.started_at > scope.start + timedelta(days=5)).order_by(CallLog.id)).first()
        call.call_started_at = call.started_at - timedelta(days=2)
        results = [r.as_dict() for r in scores.rows(db, call_ids=[call.id]) if r.metric_id]
        scores.publish_results(db, call, results, scores.manual_run(db, project_id))
    # value_sum is a float sum, and ClickHouse may add in another order once there are new parts
    assert store.count_scores(scope) == [r._replace(tally=r.tally._replace(value_sum=pytest.approx(r.tally.value_sum, abs=1e-9))) for r in before]
