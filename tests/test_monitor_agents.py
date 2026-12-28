# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""/monitor's per-agent rows for the Overview's Agents card and the Online evals "By agent" breakdown (owner decision
5): with agent_id=all every agent, its counts in the same window, the previous period's pass rate, open issues, and
links that open exactly those conversations."""
import secrets

import pytest
from app.db import session_scope
from app.main import app
from app.models import Issue
from fastapi.testclient import TestClient
from conftest import sign_in
from ovr_seed import seed


@pytest.fixture(scope="module")
def project():
    with TestClient(app) as c:
        sign_in(c, f"Agents card {secrets.token_hex(4)}")
        pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        data = seed(pid)
        with session_scope() as db:
            for status in ("open", "fixed", "escalated", "verified", "resolved"):
                db.add(Issue(project_id=pid, agent_id=data["asha"], title=status, kind="business", cause=f"c_{secrets.token_hex(3)}",
                             metric_id=data["rule"], metric_name="Rule", evidence=[], status=status))
        yield c, data


def _total(c, link) -> int:
    return c.get("/api/v1/calls", params={**link["query"], "paged": "true", "limit": 1}).json()["total"]


def test_every_agent_with_its_window_counts(project):
    c, data = project
    m = c.get("/api/v1/monitor", params={"days": 30, "agent_id": "all"}).json()
    rows = {r["agent_id"]: r for r in m["by_agent"]}
    assert set(rows) == {data["asha"], data["meera"], None}
    asha, meera, none = rows[data["asha"]], rows[data["meera"]], rows[None]
    assert (asha["name"], asha["calls"], asha["passed"], asha["failed"], asha["incomplete"]) == ("Asha", 6, 2, 3, 1)
    assert (meera["calls"], meera["passed"], meera["failed"]) == (2, 1, 1)
    assert none["name"] == "(no agent)" and none["calls"] == 1 and none["open_issues"] is None
    for key in ("calls", "passed", "failed", "incomplete", "scored"):
        assert sum(r[key] for r in m["by_agent"]) == m["totals"][key], key
    assert asha["pass_rate"] == 0.4 and asha["previous"] == {"calls": 2, "pass_rate": 0.5}
    assert meera["previous"] == {"calls": 0, "pass_rate": None}
    # open = not closed: open, released (being confirmed) and escalated; verified and resolved are closed
    assert asha["open_issues"] == 3 and meera["open_issues"] == 0
    assert abs(sum(r["share"] for r in m["by_agent"]) - 1) < 0.001
    for r in m["by_agent"]:
        assert _total(c, r["link"]) == r["calls"]
        assert _total(c, r["links"]["failed"]) == r["failed"]
    assert asha["monitor_link"] == {"path": "/monitor", "query": {"days": "30", "agent_id": str(data["asha"])}}
    assert none["monitor_link"] is None
    # the no-agent row lists exactly the calls with no agent
    assert none["link"]["query"]["agent_id"] == "none"


def test_one_agent_in_scope_has_one_row(project):
    c, data = project
    m = c.get("/api/v1/monitor", params={"days": 30, "agent_id": data["meera"]}).json()
    assert [r["agent_id"] for r in m["by_agent"]] == [data["meera"]]
    assert m["scope"]["agent_id"] == data["meera"] and m["scope"]["agent_name"] == "Meera"


def test_an_agent_with_no_calls_is_listed(project):
    c, _ = project
    new = c.post("/api/v1/agents", json={"name": "Ravi", "provider": "vapi"})
    assert new.status_code in (200, 201), new.text
    m = c.get("/api/v1/monitor", params={"days": 30}).json()
    ravi = next(r for r in m["by_agent"] if r["agent_id"] == new.json()["id"])
    assert ravi["calls"] == 0 and ravi["pass_rate"] is None and ravi["share"] == 0
    assert m["by_agent"][-1]["agent_id"] in (None, ravi["agent_id"])  # busiest first
