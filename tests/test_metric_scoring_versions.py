# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Which version of a metric a result belongs to, what an edit does to old results, and which results count."""
from __future__ import annotations

import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from app import analytics_store
from app.db import session_scope
from app.main import app
from app.models import Agent, AgentMetricOff, CallLog, Metric, Score
from app.services import conversations, deletion
from app.services import scores as score_store
from b2_5_versions_support import edit, live, mirror, moved, new_call, new_metric, result, rows, score, sql, verdict, view
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

STRICTER = {"op": ">=", "value": 5}
LOOSER = {"op": ">=", "value": 1}


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Scoring versions {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def test_a_rename_starts_no_new_version(client):
    mid, first, second = new_metric(client), new_call(client.pid), new_call(client.pid)
    score(first, result(mid, 4))
    assert edit(client, mid, name=f"Renamed {secrets.token_hex(3)}") is None
    assert edit(client, mid, description="New words") is None
    score(second, result(mid, 4))  # made with version 3
    assert live(mid) == 1
    assert rows(first, mid) == rows(second, mid) == {1: (4, "pass")}
    assert mirror(second, mid).metric_version == 1
    assert not view(first, mid)["stale"] and not view(second, mid)["stale"]


def test_a_pointer_the_migration_put_on_a_rename_keeps_receiving_results(client):
    mid, call = new_metric(client), new_call(client.pid)
    edit(client, mid, name=f"Renamed {secrets.token_hex(3)}")
    sql("UPDATE metrics SET scoring_version = version WHERE id = :m", m=mid)
    edit(client, mid, description="Renamed again")
    score(call, result(mid, 4))
    assert live(mid) == 2 and rows(call, mid) == {2: (4, "pass")}


def test_a_new_pass_rule_judges_the_stored_answers_again(client):
    mid, calls = new_metric(client), [new_call(client.pid) for _ in range(5)]
    for value, call in enumerate(calls, 1):
        score(call, result(mid, value))
    todo = edit(client, mid, pass_condition=STRICTER)
    assert todo == (mid, 1, 2, 5) and live(mid) == 1  # the page changes when all are done
    assert score_store.restate_metric(*todo[:3]) == 5
    assert live(mid) == 2
    assert [rows(c, mid)[2] for c in calls] == [(v, "pass" if v == 5 else "fail") for v in range(1, 6)]
    assert [rows(c, mid)[1][1] for c in calls] == ["fail", "fail", "pass", "pass", "pass"]  # the old ones stay
    assert [mirror(c, mid).passed for c in calls] == [view(c, mid)["passed"] for c in calls] == [False] * 4 + [True]
    assert score_store.restate_metric(*todo[:3]) == 0  # a second run finds nothing


def test_a_new_prompt_leaves_old_results_marked_and_the_verdict_as_it_was(client):
    mid, old, new = new_metric(client), new_call(client.pid), new_call(client.pid)
    score(old, result(mid, 2))
    assert edit(client, mid, prompt="Rate the tone.") is None
    assert live(mid) == 2
    score(new, result(mid, 2))
    assert rows(old, mid) == {1: (2, "fail")} and rows(new, mid) == {2: (2, "fail")}
    assert (view(old, mid)["stale"], view(new, mid)["stale"]) == (True, False)
    todo = edit(client, mid, pass_condition=LOOSER)  # reaches only answers to the new prompt
    score_store.restate_metric(*todo[:3])
    assert (verdict(old), verdict(new)) == (False, True)
    assert (view(old, mid)["passed"], view(new, mid)["passed"]) == (False, True)
    score(old, result(mid, 2))
    assert verdict(old) is True and not view(old, mid)["stale"]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_two_quick_edits_never_move_the_live_version_back(client, order):
    mid, call, between = new_metric(client), new_call(client.pid), new_call(client.pid)
    score(call, result(mid, 4))
    first = edit(client, mid, pass_condition=STRICTER)
    score(between, result(mid, 4))  # made with version 2 before anything was judged again
    second = edit(client, mid, pass_condition=LOOSER)
    seen = []
    for i in order:
        score_store.restate_metric(*(first, second)[i][:3])
        seen.append(live(mid))
    assert seen == sorted(seen) and live(mid) == 3
    assert rows(call, mid)[3] == rows(between, mid)[3] == (4, "pass")


def test_a_new_prompt_overtakes_a_pass_rule_that_waits(client):
    mid, call = new_metric(client), new_call(client.pid)
    score(call, result(mid, 4))
    todo = edit(client, mid, pass_condition=STRICTER)
    assert edit(client, mid, prompt="Rate the tone.") is None and live(mid) == 3
    score_store.restate_metric(*todo[:3])
    assert live(mid) == 3
    assert view(call, mid)["passed"] is False and view(call, mid)["stale"]  # as Postgres has it
    assert mirror(call, mid).passed is False


def test_results_that_arrive_while_old_ones_are_judged_again(client, monkeypatch):
    mid, calls, late = new_metric(client), [new_call(client.pid) for _ in range(4)], new_call(client.pid)
    for call in calls:
        score(call, result(mid, 4))
    in_flight, again = result(mid, 4), result(mid, 3)
    todo = edit(client, mid, pass_condition=STRICTER)
    monkeypatch.setattr(score_store, "RESTATE_BATCH", 2)
    restate, batches = score_store._restate, []

    def interrupted(db, *args):
        written = restate(db, *args)
        batches.append(args)
        if len(batches) == 1:
            db.commit()
            score(late, in_flight)  # scored with the rule from before the edit
            score(calls[0], again)  # scored again: newer than what was just written
            score(calls[3], result(mid, 5))
        return written

    monkeypatch.setattr(score_store, "_restate", interrupted)
    score_store.restate_metric(*todo[:3])
    assert live(mid) == 2
    assert [rows(c, mid)[2] for c in [*calls, late]] == [(3, "fail"), (4, "fail"), (4, "fail"), (5, "pass"), (4, "fail")]


def test_an_edit_while_old_results_are_judged_again(client, monkeypatch):
    mid, calls = new_metric(client), [new_call(client.pid) for _ in range(4)]
    for call in calls:
        score(call, result(mid, 4))
    todo = edit(client, mid, pass_condition=STRICTER)
    monkeypatch.setattr(score_store, "RESTATE_BATCH", 2)
    restate, more = score_store._restate, []

    def interrupted(db, *args):
        written = restate(db, *args)
        if not more:
            db.commit()
            more.append(None)
            more[0] = edit(client, mid, pass_condition=LOOSER)
        return written

    monkeypatch.setattr(score_store, "_restate", interrupted)
    score_store.restate_metric(*todo[:3])
    assert live(mid) == 2
    score_store.restate_metric(*more[0][:3])
    assert live(mid) == 3 and [rows(c, mid)[3] for c in calls] == [(4, "pass")] * 4


def test_a_killed_restatement_leaves_the_page_as_it_was_and_can_run_again(client, monkeypatch):
    mid, calls = new_metric(client), [new_call(client.pid) for _ in range(4)]
    for call in calls:
        score(call, result(mid, 4))
    todo = edit(client, mid, pass_condition=STRICTER)
    monkeypatch.setattr(score_store, "RESTATE_BATCH", 2)
    write, done = analytics_store.write_scores, []

    def killed(records):
        if done:
            raise KeyboardInterrupt
        done.append(1)
        write(records)

    monkeypatch.setattr(analytics_store, "write_scores", killed)
    with pytest.raises(KeyboardInterrupt):
        score_store.restate_metric(*todo[:3])
    assert live(mid) == 1 and [view(c, mid)["passed"] for c in calls] == [True] * 4
    monkeypatch.setattr(analytics_store, "write_scores", write)
    assert score_store.restate_metric(*todo[:3]) == 2
    assert live(mid) == 2 and [view(c, mid)["passed"] for c in calls] == [False] * 4


def test_the_scorer_waits_for_a_batch_and_then_sees_the_new_rule(client):
    mid, call = new_metric(client), new_call(client.pid)
    old = result(mid, 4)
    todo = edit(client, mid, pass_condition=STRICTER)
    score_store.restate_metric(*todo[:3])
    with ThreadPoolExecutor(1) as pool, session_scope() as db:
        assert score_store._to_restate(db, mid, 2) is None  # nothing to do, but the metric is locked
        waiting = pool.submit(score, call, old)
        time.sleep(0.4)
        assert not waiting.done()
        db.commit()
        waiting.result(timeout=5)
    assert rows(call, mid)[2] == (4, "fail")


def test_a_result_for_a_deleted_conversation_is_not_written(client):
    mid, call = new_metric(client), new_call(client.pid)
    late = result(mid, 4)
    with session_scope() as db:
        gone = db.get_one(CallLog, call)
        ref = conversations.ref_of(gone)
        db.expunge(gone)
    with ThreadPoolExecutor(1) as pool, session_scope() as db:
        db.delete(db.get_one(CallLog, call))
        db.flush()  # the delete has the row, and has not committed

        def scored():
            with session_scope() as other:
                score_store.publish_results(other, gone, [late], 1)

        waiting = pool.submit(scored)
        time.sleep(0.4)
        assert not waiting.done()
        db.commit()
        waiting.result(timeout=5)
    assert analytics_store.read_scores([ref])[call] == []


def test_a_delete_during_a_restatement_leaves_nothing(client, monkeypatch):
    mid, call = new_metric(client), new_call(client.pid)
    score(call, result(mid, 4))
    todo = edit(client, mid, pass_condition=STRICTER)
    with session_scope() as db:
        ref = conversations.ref_of(db.get_one(CallLog, call))
    write = analytics_store.write_scores

    def crossed(records):
        with session_scope() as db:
            deletion.delete_conversation(db, call, reason="user")
        write(records)

    monkeypatch.setattr(analytics_store, "write_scores", crossed)
    score_store.restate_metric(*todo[:3])
    assert analytics_store.read_scores([ref])[call] == []


@pytest.mark.parametrize("metrics", [1, 3])
def test_edits_scoring_and_deletes_together_neither_deadlock_nor_fail(client, metrics):
    mids, calls = [new_metric(client) for _ in range(metrics)], [new_call(client.pid) for _ in range(12)]
    for call in calls:
        score(call, *(result(m, 4) for m in mids))
    began = time.monotonic()
    counts, lock = {"scored": 0, "edited": 0}, threading.Lock()

    def going() -> bool:
        """6 seconds, and on a busy machine until both counts are over 5, 30 at most. Scorers and editors stop together."""
        took = time.monotonic() - began
        return took < 6 or (took < 30 and min(counts.values()) <= 5)

    def scorer(n: int) -> None:
        while going():
            for call in calls[n::2][:4]:
                score(call, *(result(m, 1 + n) for m in mids))
                with lock:
                    counts["scored"] += 1

    def editor(mid: int) -> None:
        i = 0
        while going():
            i += 1
            with session_scope() as db:
                m = db.get_one(Metric, mid, with_for_update=True)
                before = m.pass_condition
                m.pass_condition = {"op": ">=", "value": 1 + i % 5}
                assert m.pass_condition != before
                m.version += 1
                db.add(score_store.MetricVersion(metric_id=mid, version=m.version, snapshot={k: getattr(m, k) for k in score_store.VERSIONED}))
                todo = score_store.metric_edited(db, m)
                score_store.reconcile_calls(db, score_store.calls_scored_by(db, [mid]))
            score_store.restate_metric(*todo[:3])
            with lock:
                counts["edited"] += 1

    def deleter() -> None:
        for call in calls[8:]:
            time.sleep(1)
            with session_scope() as db:
                deletion.delete_conversation(db, call, reason="user")

    with ThreadPoolExecutor(6) as pool:
        for job in [pool.submit(scorer, 0), pool.submit(scorer, 1), *(pool.submit(editor, m) for m in mids), pool.submit(deleter)]:
            job.result(timeout=60)
    assert min(counts.values()) > 5, counts

    def rule(mid: int) -> int:
        with session_scope() as db:
            return db.get_one(Metric, mid).pass_condition["value"]

    for mid in mids:
        for call in calls[:8]:
            assert view(call, mid)["scoring_version"] == live(mid)
            shown = view(call, mid)
            assert shown["passed"] == (shown["value"] >= rule(mid)) and shown["value"] == mirror(call, mid).value
            if metrics == 1:
                assert mirror(call, mid).passed == shown["passed"]


def test_a_conversation_not_copied_yet_is_read_from_the_old_columns(client):
    mid, call = new_metric(client), new_call(client.pid, copied=False)
    with session_scope() as db:
        db.add(Score(project_id=client.pid, call_log_id=call, **result(mid, 4)))
        db.add(Score(project_id=client.pid, call_log_id=call, metric_id=None, metric_name="Review", metric_type="sme", passed=False))
    with session_scope() as db:
        views = score_store.scores_of(db, [call])[call]
        assert db.get_one(CallLog, call).content_version == 0
    assert [(v["metric_id"], v["state"], v["scoring_version"], v["stale"]) for v in views] == [(mid, "pass", 1, False), (None, "fail", 1, False)]
    edit(client, mid, prompt="Rate the tone.")
    assert view(call, mid)["stale"]


def test_a_checklist_keeps_its_items(client):
    mid, call = new_metric(client), new_call(client.pid)
    items = [{"item": "Greeting", "verdict": "yes", "reason": "said hello"}, {"quote": "It shipped.", "timestamp": "00:01"}]
    score(call, {**result(mid, 4), "evidence": items, "details": {"logs": "x"}})
    assert (view(call, mid)["evidence"], view(call, mid)["details"]) == (items, {"logs": "x"})


def test_an_archived_metric_stops_counting_and_gives_its_name_back(client):
    mid, call = new_metric(client, name="Solved"), new_call(client.pid)
    score(call, result(mid, 1))
    assert verdict(call) is False
    with session_scope() as db:
        m = db.get_one(Metric, mid)
        slug = m.slug
        score_store.archive_metric(db, m)
        score_store.archive_metric(db, m)
        assert m.slug == f"{slug}~{mid}"
        score_store.reconcile_calls(db, [call])
    assert verdict(call) is None and view(call, mid)["passed"] is False
    with session_scope() as db:
        assert mid not in [m for m, _ in score_store.counting(db, client.pid).live]
        assert score_store.not_counted_labels(db, db.get_one(CallLog, call), [mid]) == {mid: "metric deleted: not counted"}
        assert db.scalar(select(score_store.MetricVersion.id).where(score_store.MetricVersion.metric_id == mid))
    again = new_metric(client, name="Solved")
    with session_scope() as db:
        assert db.get_one(Metric, again).slug == slug


def test_the_pairs_that_count_are_those_of_score_counts_and_coverage_follows(client):
    with session_scope() as db:
        plain = Agent(project_id=client.pid, name="Plain", provider="mock")
        own = Agent(project_id=client.pid, name="Own", provider="mock", provider_config={"eval_scope": "agent"})
        db.add_all([plain, own])
        db.flush()
        agents = [plain.id, own.id]
    shared, off_for_one, owned_by, disabled = (new_metric(client) for _ in range(4))
    with session_scope() as db:
        db.add(AgentMetricOff(metric_id=off_for_one, agent_id=agents[0]))
        db.get_one(Metric, owned_by).agent_id = agents[1]
        db.get_one(Metric, disabled).enabled = False
    calls = {a: new_call(client.pid, agent_id=a) for a in [None, *agents]}
    mids = [shared, off_for_one, owned_by, disabled]
    for call in calls.values():
        with session_scope() as db:
            db.add_all([Score(project_id=client.pid, call_log_id=call, **result(m, 4)) for m in mids])
    with session_scope() as db:
        pairs = score_store.counting(db, client.pid)
        on = [m for m, _ in pairs.live]
        mine = {(m, a or 0) for m in mids if m in on for a in calls if (m, a or 0) not in pairs.excluded}
        theirs = {(m, a or 0) for a, call in calls.items() for m in
                  db.scalars(select(Score.metric_id).where(Score.call_log_id == call, score_store.score_counts()))}
        assert mine == theirs and pairs.agents == agents
        found = score_store.coverage(db, client.pid, {shared: 1, owned_by: 9})
    assert found[shared] == {"scored": 1, "eligible": 2} and found[off_for_one] == {"scored": 0, "eligible": 1}
    assert found[owned_by] == {"scored": 1, "eligible": 1} and disabled not in found


def test_a_rename_keeps_the_days_run(client):
    mid = new_metric(client)
    with session_scope() as db:
        before = score_store.live_run(db, client.pid, [{"id": mid, "version": 1}])
    edit(client, mid, name=f"Renamed {secrets.token_hex(3)}")
    with session_scope() as db:
        assert score_store.live_run(db, client.pid, [{"id": mid, "version": 2}]) == before
    assert moved(mid) is None


def test_a_restatement_told_to_stop_takes_no_further_batch_and_keeps_the_live_version(client, monkeypatch):
    mid, calls = new_metric(client), [new_call(client.pid) for _ in range(4)]
    for call in calls:
        score(call, result(mid, 4))
    todo = edit(client, mid, pass_condition=STRICTER)
    monkeypatch.setattr(score_store, "RESTATE_BATCH", 2)
    restate, halt, batches = score_store._restate, threading.Event(), []

    def stopping(db, *args):
        written = restate(db, *args)
        batches.append(args)
        halt.set()
        return written

    monkeypatch.setattr(score_store, "_restate", stopping)
    before = live(mid)
    score_store.restate_metric(*todo[:3], halt)
    assert len(batches) == 1 and live(mid) == before
    monkeypatch.setattr(score_store, "_restate", restate)
    assert score_store.restate_metric(*todo[:3]) == 2  # the next try writes only what the first did not get to
    assert live(mid) == 2
