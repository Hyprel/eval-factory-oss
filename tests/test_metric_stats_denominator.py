# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""QA 17 Dec: a metric's "evaluations" counted N/A results while its pass rate left them out. The list and the metric
page now count what /monitor counts: evaluated (a usable result), not applicable and errors apart, all time."""
import secrets

import pytest
from app.db import session_scope
from app.main import app
from app.models import CallLog, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Stats {secrets.token_hex(3)}")
        yield c


def test_stats_count_evaluated_and_not_applicable_apart(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    tag = secrets.token_hex(3)
    with session_scope() as db:
        m = Metric(project_id=pid, name=f"Den {tag}", slug=f"den_{tag}", type="custom_code", eval_type="binary", code="_result = True")
        db.add(m)
        db.flush()
        rows = [("ok", True)] * 7 + [("ok", False)] * 3 + [("not_applicable", None)] * 5 + [("error", None)] * 2
        for i, (status, passed) in enumerate(rows):
            call = CallLog(project_id=pid, external_id=f"den-{tag}-{i}", status="completed", transcript=[])
            db.add(call)
            db.flush()
            db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m.id, metric_name=m.name, eval_type="binary",
                         status=status, value=passed, passed=passed))
        mid = m.id
    for stats in (next(x for x in client.get("/api/v1/metrics").json() if x["id"] == mid)["stats"],
                  client.get(f"/api/v1/metrics/{mid}").json()["stats"]):
        assert stats["evaluations"] == 10  # usable results only, as on /monitor
        assert stats["not_applicable"] == 5 and stats["errors"] == 2
        assert stats["pass_rate"] == 0.7
        assert stats["window"] == "all_time"
