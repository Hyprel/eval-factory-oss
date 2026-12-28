# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Alerts on health (contract §11, §12): a broken judge turns nothing red or green, the 5-minute check tells it once, and a
notice that was not delivered stays on the alert and can be sent again."""
import asyncio
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from app.db import session_scope
from app.main import app
from app.models import AlertDelivery, AlertRule
from app.services import alert_checks
from app.services import alerts as alert_service
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from both_stores import copy_to_clickhouse
from test_contract_rate_bounds import _agent, _alert, _many, _metric, _project

HOOK = "https://hooks.example.test/alert"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _watched(client, passed, failed, errors, **rule):
    pid = _project(client)
    with session_scope() as db:
        mid = _metric(db, pid)
        _many(db, pid, _agent(db, pid), mid, passed, failed, errors)
        alert_id = _alert(db, pid, mid, webhook_url=HOOK, **rule)
    copy_to_clickhouse(pid)
    return pid, mid, alert_id


def _out(client, alert_id):
    return next(a for a in client.get("/api/v1/alerts").json() if a["id"] == alert_id)


def _events(alert_id):
    with session_scope() as db:
        return [d.event for d in db.scalars(select(AlertDelivery).where(AlertDelivery.alert_id == alert_id).order_by(AlertDelivery.id))]


def test_failures_a_broken_judge_could_overturn_are_not_breached(client):
    """0 passed, 20 failed, 380 errored: the rate of the scored ones is 0, and nobody knows the metric's (§11)."""
    pid, mid, alert_id = _watched(client, 0, 20, 380, min_evaluations=20)  # the pages judge from 20 results
    out = _out(client, alert_id)
    assert (out["status"], out["health"]["state"]) == ("ok", "cannot_measure")  # "ok" with errors reads "Judge errors"
    alert_service.evaluate(pid)
    assert _events(alert_id) == []
    # the same object on the other pages
    monitor = client.get("/api/v1/monitor", params={"days": 30}).json()
    assert next(m for m in monitor["metrics"] if m["metric_id"] == mid)["health"] == out["health"]
    assert next(m for m in client.get("/api/v1/metrics").json() if m["id"] == mid)["health"] == out["health"]
    assert next(m for m in client.get("/api/v1/overview/voice").json()["metrics"] if m["metric_id"] == mid)["health"] == out["health"]


def test_only_the_five_minute_checks_tell_of_a_broken_judge_and_they_tell_it_once(client):
    pid, _, alert_id = _watched(client, 1, 0, 39)
    for _ in range(3):
        alert_service.evaluate(pid)  # after each conversation of a rescore
    assert _events(alert_id) == []
    assert alert_service.check_all() == 0
    assert _events(alert_id) == []
    alert_service.check_all()
    alert_service.check_all()
    assert _events(alert_id) == ["cannot_measure"]


def test_silence_after_a_window_with_conversations_is_told_once(client):
    pid, _, alert_id = _watched(client, 20, 0, 0)
    with session_scope() as db:  # a day and a half ago: in the window before this one
        db.execute(text("UPDATE call_logs SET started_at = :at, call_started_at = :at WHERE project_id = :p"),
                   {"at": datetime.now(timezone.utc) - timedelta(hours=30), "p": pid})
        db.execute(text("UPDATE call_logs SET content_version = 0 WHERE project_id = :p"), {"p": pid})
    copy_to_clickhouse(pid)
    alert_service.check_all()
    alert_service.check_all()
    assert _events(alert_id) == ["no_data"]


def test_a_notice_that_could_not_be_delivered_stays_and_is_sent_again(client, monkeypatch):
    pid, _, alert_id = _watched(client, 0, 20, 0)
    alert_service.evaluate(pid)
    [sent] = _out(client, alert_id)["deliveries"]
    assert (sent["event"], sent["status"], sent["attempts"]) == ("breached", "retrying", 0)

    answers, got = [500, 200], []

    async def hook(method, url, **kwargs):
        got.append(kwargs["json"])
        return httpx.Response(answers.pop(0), request=httpx.Request(method, url))

    monkeypatch.setattr(alert_checks.netguard, "request", hook)
    args = {"alert_id": alert_id, "fired_at": sent["at"], "delivery_id": sent["id"]}
    with pytest.raises(alert_service.NotDelivered):
        asyncio.run(alert_service.deliver(**args))
    alert_service.delivery_stopped(alert_id, sent["at"], "Webhook answered 500", False, sent["id"])  # no tries left
    out = _out(client, alert_id)
    assert (out["deliveries"][0]["status"], out["deliveries"][0]["last_error"], out["last_fired_at"]) == ("failed", "Webhook answered 500", None)

    retry = f"/api/v1/alerts/{alert_id}/deliveries/{sent['id']}/retry"
    assert client.post(retry).status_code == 200
    assert client.post(retry).status_code == 409  # already on its way
    asyncio.run(alert_service.deliver(**args))
    asyncio.run(alert_service.deliver(**args))  # the job run again: nothing more is sent
    out = _out(client, alert_id)
    assert (out["deliveries"][0]["status"], out["deliveries"][0]["attempts"], out["last_error"]) == ("sent", 2, "")
    assert out["last_fired_at"] and len(got) == 2 and got[1]["type"] == "alert.breached"


def test_a_preview_stores_nothing_and_a_test_message_changes_no_state(client, monkeypatch):
    pid, mid, alert_id = _watched(client, 0, 20, 0)

    def stored():
        with session_scope() as db:
            rule = db.get_one(AlertRule, alert_id)
            return (db.scalar(text("SELECT count(*) FROM alert_rules")), rule.last_status, rule.last_state, rule.last_fired_at, rule.last_error)

    before = stored()
    seen = client.post("/api/v1/alerts/preview", json={"metric_id": mid, "threshold": 0.9, "min_evaluations": 20}).json()
    assert (seen["would_fire"], seen["health"]["state"], seen["health"]["failed"]) == (True, "failing", 20)
    assert stored() == before and _events(alert_id) == []

    async def refused(method, url, **kwargs):
        assert kwargs["json"]["test"] is True and kwargs["json"]["type"] == "alert.test"
        raise alert_checks.netguard.UnsafeURL(f"{url} is private")

    monkeypatch.setattr(alert_checks.netguard, "request", refused)
    answer = client.post(f"/api/v1/alerts/{alert_id}/test").json()
    assert answer["status"] == "failed" and "example.test" not in answer["last_error"]
    assert stored() == before and _events(alert_id) == ["test"]


@pytest.mark.parametrize("changed", ["threshold", "window_hours", "metric_id", "agent_id"])
def test_changing_what_an_alert_watches_forgets_what_the_checks_saw(client, changed):
    pid, _, alert_id = _watched(client, 0, 20, 0)
    alert_service.check_all()
    with session_scope() as db:
        rule = db.get_one(AlertRule, alert_id)
        rule.noticed_state = rule.last_state
        assert (rule.last_status, rule.last_state) == ("breached", "failing")
        other = {"threshold": 0.5, "window_hours": 48, "metric_id": _metric(db, pid), "agent_id": _agent(db, pid)}[changed]
    assert client.patch(f"/api/v1/alerts/{alert_id}", json={"name": "Renamed"}).status_code == 200
    with session_scope() as db:
        assert db.get_one(AlertRule, alert_id).last_status == "breached"  # a new name watches the same
    assert client.patch(f"/api/v1/alerts/{alert_id}", json={changed: other}).status_code == 200
    with session_scope() as db:
        rule = db.get_one(AlertRule, alert_id)
        assert (rule.last_status, rule.last_state, rule.noticed_state) == ("", None, None)


def test_a_notice_sent_again_later_says_what_it_said(client, monkeypatch):
    pid, mid, alert_id = _watched(client, 0, 20, 0)
    alert_service.evaluate(pid)
    [sent] = _out(client, alert_id)["deliveries"]
    with session_scope() as db:  # by the time it goes out the metric has recovered
        _many(db, pid, _agent(db, pid), mid, 400, 0, 0)
    copy_to_clickhouse(pid)
    assert _out(client, alert_id)["health"]["state"] == "passing"
    got = []

    async def hook(method, url, **kwargs):
        got.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request(method, url))

    monkeypatch.setattr(alert_checks.netguard, "request", hook)
    asyncio.run(alert_service.deliver(alert_id=alert_id, fired_at=sent["at"], delivery_id=sent["id"]))
    [body] = got
    assert body["type"] == "alert.breached" and (body["pass_rate"], body["evaluations"]) == (0.0, 20) and "below its target" in body["message"]


def _more(pid, mid, passed, errors):
    with session_scope() as db:
        _many(db, pid, _agent(db, pid), mid, passed, 0, errors)
    copy_to_clickhouse(pid)


@pytest.mark.parametrize("state", ["insufficient_data", "cannot_measure"])
def test_a_fired_alert_stays_breached_until_a_check_passes(client, state):
    """§12: results that are too few, or unknown, in between change nothing."""
    pid, mid, alert_id = _watched(client, 0, 20, 0, threshold=0.5)
    alert_service.evaluate(pid)
    if state == "insufficient_data":
        assert client.patch(f"/api/v1/alerts/{alert_id}", json={"min_evaluations": 100}).status_code == 200
    else:
        _more(pid, mid, 0, 40)
    for _ in range(2):
        out = _out(client, alert_id)
        assert (out["status"], out["health"]["state"]) == ("breached", state)
        monitor = client.get("/api/v1/monitor", params={"days": 30}).json()
        assert next(m for m in monitor["metrics"] if m["metric_id"] == mid)["alert"]["breached"] is True
        alert_service.evaluate(pid)
    assert _events(alert_id) == ["breached"]
    _more(pid, mid, 100, 0)
    assert _out(client, alert_id)["status"] == "ok"
    alert_service.evaluate(pid)
    assert _events(alert_id) == ["breached", "recovered"] and _out(client, alert_id)["status"] == "ok"


def test_a_recovery_on_fewer_passes_and_fails_than_the_minimum_is_not_left_breached(client):
    """The health counts unknown results toward its minimum, the status does not: the check still ends the breach."""
    pid, mid, alert_id = _watched(client, 0, 20, 0, threshold=0.5)
    alert_service.evaluate(pid)
    assert client.patch(f"/api/v1/alerts/{alert_id}", json={"min_evaluations": 100}).status_code == 200
    _more(pid, mid, 70, 20)
    assert _out(client, alert_id)["health"]["state"] == "passing"
    alert_service.evaluate(pid)
    alert_service.evaluate(pid)
    assert _events(alert_id) == ["breached", "recovered"]
    with session_scope() as db:
        assert db.get_one(AlertRule, alert_id).last_status == "ok"


def test_an_alert_that_never_fired_reports_what_it_sees_now(client):
    for counts, state in (((5, 0, 0), "insufficient_data"), ((1, 0, 39), "cannot_measure")):
        pid, _, alert_id = _watched(client, *counts)
        alert_service.evaluate(pid)
        out = _out(client, alert_id)
        assert (out["status"], out["health"]["state"]) == ("no_data", state)
