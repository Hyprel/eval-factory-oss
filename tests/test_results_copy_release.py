# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The switch to ClickHouse as a release does it: the migration and the start of the app decide which version old results count
as, a job copies them, and until that is done no page shows a number that is silently wrong."""
from __future__ import annotations

import secrets
import time

import pytest
from app import doctor, migrate, seed
from app.config import settings
from app.db import engine, session_scope
from app.eval import engine as scorer
from app.main import app
from app.models import AlertRule, EvalRun
from app.services import alerts, backfill, jobs
from app.services import scores as score_store
from b2_5_versions_support import live, new_call, new_metric, result, rows, score, sql, view
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from test_results_copy import all_copied, as_before

RULE = {"op": ">=", "value": 5}


@pytest.fixture()
def client(monkeypatch):
    async def no_model(*_args, **_kwargs):
        raise AssertionError("the copy asked a model")

    monkeypatch.setattr(scorer, "judge", no_model)
    with TestClient(app) as c:
        sign_in(c, f"Release {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        sql("DELETE FROM eval_runs WHERE live_key = :k", k=backfill.RESULTS_COPY)  # nothing of this release has started yet
        sql("DELETE FROM procrastinate_jobs")
        yield c
        all_copied()


def by_the_old_release(client, mid: int, **fields) -> None:
    """An edit as `main` stores it: a version more, and nothing about which one counts."""
    with session_scope() as db:
        kept = db.scalar(text("SELECT scoring_version FROM metrics WHERE id = :m"), {"m": mid})
    assert client.patch(f"/api/v1/metrics/{mid}", json=fields).status_code == 200
    sql("UPDATE metrics SET scoring_version = :v WHERE id = :m", v=kept, m=mid)
    sql("DELETE FROM procrastinate_jobs")


def start() -> None:
    """What the start of the app does after the migration."""
    seed.init_db()


def waiting_jobs() -> list[int]:
    with session_scope() as db:
        return list(db.scalars(text("SELECT (args->>'project_id')::int FROM procrastinate_jobs WHERE task_name = 'copy_results' AND status = 'todo' ORDER BY id")))


def seen(client, mid: int) -> dict:
    page = client.get("/api/v1/monitor").json()
    metric = next((m for m in page["metrics"] if m["metric_id"] == mid), None)
    listed = next(m for m in client.get("/api/v1/metrics").json() if m["id"] == mid)
    return {"pending": page["backfill_pending"], "calls": page["totals"]["calls"], "tile": metric and (metric["passed"], metric["failed"]),
            "list": (listed["stats"]["evaluations"], listed["stats"]["pass_rate"]), "to_score": listed["scoring"]["to_score"], "copying": listed["scoring"]["copying"]}


@pytest.mark.parametrize("edit", [{"name": "Another name"}, {"prompt": "Rate the tone."}, {"pass_condition": RULE}], ids=["rename", "prompt", "rule"])
def test_after_the_release_a_page_shows_the_right_number_or_says_that_some_are_missing(client, edit):
    """20 results, an edit, 10 more, all in the previous release, which counted all 30."""
    mid, calls = new_metric(client), [new_call(client.pid, environment="production") for _ in range(30)]
    for call in calls[:20]:
        as_before(call, result(mid, 4, 1))
    by_the_old_release(client, mid, **edit)
    for call in calls[20:]:
        as_before(call, result(mid, 5, 2))
    if "pass_condition" in edit:  # what the previous release did in the save
        with session_scope() as db:
            score_store.reconcile_calls(db, calls)
    right = (10, 20) if "pass_condition" in edit else (30, 0)
    start()
    before = seen(client, mid)
    assert before == {"pending": 30, "calls": 0, "tile": None, "list": (30, right[0] / 30 if right[1] else 1.0) if not right[1] else before["list"],
                      "to_score": None, "copying": 30}
    assert before["list"][0] == 30 and abs(before["list"][1] - right[0] / 30) < 0.001
    refused = client.post(f"/api/v1/metrics/{mid}/backfill", json={"others": True})
    assert refused.status_code == 409 and "being copied" in refused.json()["detail"]
    assert client.get(f"/api/v1/metrics/{mid}/backfill", params={"calls": 5}).json()["calls"] == 5  # the most recent ones, asked for by number
    assert backfill.remaining(client.pid) == 30 and waiting_jobs().count(client.pid) == 1
    backfill.step(client.pid)
    after = seen(client, mid)
    assert (after["pending"], after["calls"], after["tile"], after["to_score"], after["copying"]) == (0, 30, right, 0, 0)
    assert backfill.remaining(client.pid) == 0 and waiting_jobs().count(client.pid) == 1  # the one queued at the start


def test_an_edit_after_the_release_never_turns_old_results_into_new_ones(client):
    mid, calls = new_metric(client), [new_call(client.pid, environment="production") for _ in range(30)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    start()
    assert client.patch(f"/api/v1/metrics/{mid}", json={"prompt": "Rate the tone."}).status_code == 200
    for call in calls[:2]:
        score(call, result(mid, 1, 2))
    for again in range(2):  # and the app starts again before the copy has begun
        assert seen(client, mid)["list"] == (2, 0.0) and live(mid) == 2
        start()
    backfill.step(client.pid)
    now = seen(client, mid)
    assert (now["tile"], now["list"], now["to_score"]) == ((0, 2), (2, 0.0), 28)
    assert view(calls[5], mid)["metric_changed"] and not view(calls[0], mid)["metric_changed"]
    start()  # nor does a later start
    backfill.run(client.pid)
    assert seen(client, mid)["tile"] == (0, 2)


def test_what_the_old_web_app_does_between_the_migration_and_the_start_counts(client):
    """The migration has fixed the versions; the previous release still answers until its container is replaced."""
    mid, ruled, calls = new_metric(client), new_metric(client), [new_call(client.pid, environment="production") for _ in range(6)]
    for call in calls[:4]:
        as_before(call, result(mid, 4, 1), result(ruled, 4, 1))
    migrate.migrate()
    assert live(mid) == 1
    by_the_old_release(client, mid, prompt="Rate the tone.")
    by_the_old_release(client, ruled, pass_condition=RULE)
    late = new_metric(client)
    by_the_old_release(client, late, prompt="A new metric, edited at once.")
    sql("UPDATE metrics SET scoring_version = NULL WHERE id = :m", m=late)
    for call in calls[4:]:
        as_before(call, result(mid, 1, 2), result(ruled, 5, 2), result(late, 4, 1))
    start()
    assert (live(mid), live(late)) == (2, 2)
    backfill.step(client.pid)
    assert [seen(client, m)["tile"] for m in (mid, ruled, late)] == [(4, 2), (2, 4), (2, 0)]
    assert live(ruled) == 2


def test_a_project_the_old_web_app_makes_in_between_is_copied_and_a_later_one_is_not(client):
    migrate.migrate()
    with TestClient(app) as other:
        sign_in(other, f"Between {secrets.token_hex(4)}")
        between = other.get("/api/v1/auth/me").json()["project"]["id"]
        sql("DELETE FROM eval_runs WHERE live_key = :k AND scope->>'served_from' IS NOT NULL", k=backfill.RESULTS_COPY)  # TestClient started the app
        sql("DELETE FROM eval_runs WHERE live_key = :k AND project_id = :p", k=backfill.RESULTS_COPY, p=between)
        new_call(between)
        start()
        sign_in(other, f"After {secrets.token_hex(4)}")
        later = other.get("/api/v1/auth/me").json()["project"]["id"]
        new_call(later)
        start()
    assert between in waiting_jobs() and later not in waiting_jobs()
    assert backfill.remaining(between) == 1 and backfill.remaining(later) == 0


def test_a_release_that_cannot_decide_the_versions_does_not_start_and_changes_nothing(client, monkeypatch):
    mid = new_metric(client)
    new_call(client.pid)

    def fails(*_args, **_kwargs):
        sql("SELECT 1")
        raise ValueError("synthetic")

    monkeypatch.setattr(backfill, "_settle", fails)
    with pytest.raises(RuntimeError, match="which version of each metric the older results count as"):
        migrate.migrate()
    monkeypatch.undo()
    with session_scope() as db:
        assert db.scalar(select(EvalRun.id).where(EvalRun.live_key == backfill.RESULTS_COPY, EvalRun.project_id == client.pid)) is None
    assert live(mid) == 1


# the job


def test_a_killed_job_goes_on_where_it_was_and_two_never_copy_one_project(client, monkeypatch):
    mid, calls = new_metric(client), [new_call(client.pid, environment="production") for _ in range(12)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    by_the_old_release(client, mid, prompt="Rate the tone.")
    start()
    monkeypatch.setattr(backfill, "LOCKED_AT_ONCE", 4)
    copy, asked = backfill._copy_results_of, []

    def killed(project_id, ids, *args, **kwargs):
        if len(asked) == 2:
            raise KeyboardInterrupt
        asked.append(list(ids))
        return copy(project_id, ids, *args, **kwargs)

    monkeypatch.setattr(backfill, "_copy_results_of", killed)
    with pytest.raises(KeyboardInterrupt):
        backfill.step(client.pid)
    now = seen(client, mid)
    assert (now["pending"], now["calls"], now["tile"]) == (4, 8, (8, 0))  # those that count are right, the others are named
    monkeypatch.setattr(backfill, "_copy_results_of", copy)
    with engine.connect() as other:  # somebody runs the command by hand at this moment
        other.execute(text("SELECT pg_advisory_xact_lock(:k, :p)"), {"k": backfill._LOCK, "p": client.pid})
        backfill.step(client.pid)
        assert seen(client, mid)["pending"] == 4
        other.rollback()
    backfill.step(client.pid)
    now = seen(client, mid)
    assert (now["pending"], now["tile"]) == (0, (12, 0)) and all(2 in rows(c, mid) for c in calls)


def test_a_job_stops_after_its_minute_and_queues_the_next(client, monkeypatch):
    mid, calls = new_metric(client), [new_call(client.pid) for _ in range(6)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    start()
    sql("DELETE FROM procrastinate_jobs")
    monkeypatch.setattr(backfill, "LOCKED_AT_ONCE", 2)
    monkeypatch.setattr(backfill, "STEP_S", 0)
    clock = time.monotonic
    monkeypatch.setattr(backfill.time, "monotonic", lambda: clock() - 0.05)  # one batch, and the time is over
    backfill.step(client.pid)
    assert waiting_jobs() == [client.pid] and backfill.remaining(client.pid) > 0
    monkeypatch.undo()
    backfill.step(client.pid)
    assert backfill.remaining(client.pid) == 0


def test_a_conversation_that_cannot_be_masked_holds_up_nobody_and_stays_visible(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    mid = new_metric(client)
    calls = [new_call(client.pid, copied=i % 2 == 0, environment="production", call_metadata={"n": i}) for i in range(6)]
    for call in calls:
        as_before(call, result(mid, 4, 1))
    mask = backfill.intake_mask.mask_record

    def refuses(project_id, record):
        if (record.get("metadata") or {}).get("n") in (0, 1):  # one that has a copy, and one that has none
            raise backfill.intake_mask.MaskingQuarantinedError("no")
        return mask(project_id, record)

    monkeypatch.setattr(backfill.intake_mask, "mask_record", refuses)
    monkeypatch.setattr("app.services.conversations.intake_mask.mask_record", refuses)
    start()
    sql("DELETE FROM procrastinate_jobs")
    for _ in range(2):  # trying again changes nothing
        backfill.step(client.pid)
        now = seen(client, mid)
        assert (now["pending"], now["calls"], now["tile"], now["copying"]) == (2, 4, (4, 0), 0)
        assert backfill.remaining(client.pid) == 2 and waiting_jobs() == [client.pid]
    [said] = [r for r in doctor.check_clickhouse(database=True)]
    assert "not copied yet" in said.found
    monkeypatch.setattr(backfill.intake_mask, "mask_record", mask)
    monkeypatch.setattr("app.services.conversations.intake_mask.mask_record", mask)
    backfill.step(client.pid)
    now = seen(client, mid)
    assert (now["pending"], now["tile"]) == (0, (6, 0)) and backfill.remaining(client.pid) == 0


def test_the_sweep_takes_up_a_copy_whose_job_is_gone(client):
    new_call(client.pid)
    start()
    sql("DELETE FROM procrastinate_jobs")
    assert backfill.reconcile() > 0 and waiting_jobs().count(client.pid) == 1
    assert backfill.reconcile() == 0


def test_an_alert_counts_old_results_while_they_are_copied(client):
    mid, calls = new_metric(client), [new_call(client.pid, environment="production") for _ in range(4)]
    for call in calls[:3]:
        as_before(call, result(mid, 4, 1))
    by_the_old_release(client, mid, prompt="Rate the tone.")
    as_before(calls[3], result(mid, 1, 2))
    start()
    with session_scope() as db:
        rule = AlertRule(project_id=client.pid, metric_id=mid, name="A", threshold=0.9, min_evaluations=1, window_hours=24)
        db.add(rule)
        db.flush()
        for _ in range(2):
            assert alerts._alert_state(db, rule)["current"]["evaluations"] == 4
            db.commit()
            backfill.step(client.pid)
    assert jobs.JOBS["copy_results"].lock == "copy"


def test_an_alert_fires_on_results_the_copy_has_not_reached_and_counts_them_once(client):
    """An agent's own alert too; an errored one is reported as an error, not counted."""
    mid, agent = new_metric(client), client.post("/api/v1/agents", json={"name": "Copy"}).json()["id"]
    calls = [new_call(client.pid, environment="production") for _ in range(3)] + [new_call(client.pid, environment="production", agent_id=agent)]
    errored = {**result(mid, 1, 1), "status": "error", "passed": None, "value": None}
    for call, stored in zip(calls, (result(mid, 1, 1), result(mid, 4, 1), errored, result(mid, 1, 1))):
        as_before(call, stored)
    by_the_old_release(client, mid, name="Renamed")
    start()
    with session_scope() as db:
        rules = [AlertRule(project_id=client.pid, metric_id=mid, agent_id=of, name="A", threshold=0.9, min_evaluations=1, window_hours=24) for of in (None, agent)]
        db.add_all(rules)
        db.flush()

        def seen_by_the_alerts() -> list[tuple]:
            states = [alerts._alert_state(db, rule) for rule in rules]
            return [(s["status"], s["current"]["evaluations"], s["current"]["errors"], s["current"]["pass_rate"]) for s in states]

        right = [("breached", 3, 1, 0.3333), ("breached", 1, 0, 0.0)]
        assert seen_by_the_alerts() == right
        db.commit()
        backfill.step(client.pid)
        assert seen_by_the_alerts() == right
