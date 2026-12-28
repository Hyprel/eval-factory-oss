# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A judge outage never reads as a green pass rate: /monitor and /alerts send the lowest and highest pass rate the
errored results could still make (`rate_low`, `rate_high`), so the UI can tell good, bad and unknown apart. Status,
pass_rate and counts are unchanged."""
import secrets
from datetime import datetime, timezone

import pytest
from app.db import session_scope
from app.main import app
from app.models import CallLog
from app.services.alerts import rate_bounds
from app.services.scores import refresh_call_outcome
from both_stores import copy_to_clickhouse
from conftest import sign_in
from fastapi.testclient import TestClient
from ovr_seed import _metric, _score


@pytest.mark.parametrize("counts, expected", [
    ((10, 0, 990), (0.01, 1.0)),
    ((95, 5, 0), (0.95, 0.95)),
    ((95, 5, 2), (0.9314, 0.951)),
    ((90, 10, 1), (0.8911, 0.901)),
    ((50, 50, 5), (0.4762, 0.5238)),
    ((0, 50, 950), (0.0, 0.95)),
    ((0, 0, 1000), (0.0, 1.0)),
    ((0, 0, 0), (None, None)),
])
def test_rate_bounds(counts, expected):
    assert rate_bounds(*counts) == expected


def test_outage_sends_bounds_on_monitor_and_alerts():
    with TestClient(app) as c:
        sign_in(c, f"No false green {secrets.token_hex(3)}")
        pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        with session_scope() as db:
            metric = _metric(db, pid, "Disclosure")
            metric.role = "deciding"  # only a Deciding metric gives conversations an outcome (contract §6)
            for i in range(60):  # 10 pass, 50 judge errors
                call = CallLog(project_id=pid, source="api", external_id=f"nfg-{i}-{secrets.token_hex(3)}", status="completed",
                               transcript=[{"role": "agent", "content": "Hello"}], call_started_at=datetime.now(timezone.utc), duration_s=30.0)
                db.add(call)
                db.flush()
                _score(db, pid, call, metric, status="ok", passed=True) if i < 10 else _score(db, pid, call, metric, status="error")
                db.flush()
                refresh_call_outcome(db, call)
            metric_id = metric.id
        copy_to_clickhouse(pid)
        m = c.get("/api/v1/monitor", params={"agent_id": "all"}).json()
        assert (m["totals"]["passed"], m["totals"]["failed"], m["totals"]["incomplete"]) == (10, 0, 50)
        assert m["totals"]["pass_rate"] == 1.0  # unchanged: the old number is still sent
        assert (m["totals"]["rate_low"], m["totals"]["rate_high"]) == (0.1667, 1.0)
        row = next(x for x in m["metrics"] if x["metric_id"] == metric_id)
        assert (row["pass_rate"], row["rate_low"], row["rate_high"], row["errors"]) == (1.0, 0.1667, 1.0, 50)

        alert = c.post("/api/v1/alerts", json={"metric_id": metric_id, "threshold": 0.9, "min_evaluations": 10}).json()
        assert alert["status"] == "ok"  # unchanged: bucket 3 owns the status
        assert alert["current"] == {"pass_rate": 1.0, "rate_low": 0.1667, "rate_high": 1.0, "evaluations": 10, "errors": 50}
        assert c.get("/api/v1/alerts").json()[0]["current"]["rate_low"] == 0.1667


def test_monitor_says_which_metrics_have_a_pass_rule():
    """A label metric's judge errors decide no colour: the page needs to know it has no pass rule, even when every
    result errored. A metric with a rule that only errored stays one that has a rule."""
    with TestClient(app) as c:
        sign_in(c, f"Has rule {secrets.token_hex(3)}")
        pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        with session_scope() as db:
            rule, label = _metric(db, pid, "Disclosure"), _metric(db, pid, "Customer intent", eval_type="enum")
            for metric in (rule, label):
                call = CallLog(project_id=pid, source="api", external_id=f"hr-{secrets.token_hex(3)}", status="completed",
                               transcript=[{"role": "agent", "content": "Hello"}], call_started_at=datetime.now(timezone.utc), duration_s=30.0)
                db.add(call)
                db.flush()
                _score(db, pid, call, metric, status="error")  # every result of both metrics errored
                db.flush()
                refresh_call_outcome(db, call)
            ids = {rule.id: True, label.id: False}
        copy_to_clickhouse(pid)
        rows = {x["metric_id"]: x["has_rule"] for x in c.get("/api/v1/monitor", params={"agent_id": "all"}).json()["metrics"]}
        assert rows == ids
