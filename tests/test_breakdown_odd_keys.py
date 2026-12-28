# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A metadata key /calls cannot filter on (outside [A-Za-z0-9_.\\- ]{1,80}) is never offered as a breakdown, and /calls
answers 422 for such a key instead of quietly dropping the filter and listing every conversation."""
import secrets

import pytest
from app.db import session_scope
from app.services.scores import refresh_call_outcome
from app.main import app
from app.models import Agent, CallLog, Metric, Score
from fastapi.testclient import TestClient
from both_stores import copy_to_clickhouse
from conftest import sign_in

ODD = "queue/name"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Odd keys {secrets.token_hex(4)}")
        pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        with session_scope() as db:
            agent = Agent(project_id=pid, name="Asha", provider="mock")
            db.add(agent)
            db.flush()
            m = Metric(project_id=pid, name="Rule", slug=f"rule_{secrets.token_hex(3)}", type="custom_code", eval_type="binary", code="result = True", enabled=True)
            db.add(m)
            db.flush()
            for i in range(6):
                call = CallLog(project_id=pid, agent_id=agent.id, source="api", external_id=f"odd-{i}", status="completed", transcript=[],
                               call_metadata={ODD: ["a", "b"][i % 2], "tier": ["gold", "silver"][i % 2]})
                db.add(call)
                db.flush()
                db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_slug=m.slug, metric_type="custom_code",
                             eval_type="binary", status="ok", value=i % 3 != 0, passed=i % 3 != 0))
                db.flush()
                refresh_call_outcome(db, call)
        copy_to_clickhouse(pid)
        yield c


def test_odd_key_is_not_a_breakdown_and_every_breakdown_row_matches(client):
    m = client.get("/api/v1/monitor", params={"days": 30, "agent_id": "all"}).json()
    keys = [b["key"] for b in m["breakdowns"] if b["source"] == "metadata"]
    assert ODD not in keys and "tier" in keys
    for b in m["breakdowns"]:
        for v in b["values"]:
            r = client.get("/api/v1/calls", params={**v["link"]["query"], "paged": "true", "limit": 1})
            assert r.status_code == 200 and r.json()["total"] == v["calls"], (b["key"], v["value"])


@pytest.mark.parametrize("params", ({"meta_key": ODD, "meta_value": "a"}, {"meta_key": ODD, "no_label": "true"}, {"meta_key": "x" * 81, "meta_value": "a"}))
def test_calls_refuses_an_unusable_meta_key(client, params):
    r = client.get("/api/v1/calls", params={**params, "paged": "true"})
    assert r.status_code == 422, r.text
