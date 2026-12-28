# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Link parity: for the same period, environment and agent scope, the
/calls list holds exactly what each /monitor tile and metric row counts. Seeded with calls over more than 90 days and
right at the window's India-time midnight."""
import secrets

import pytest
from app.main import app
from fastapi.testclient import TestClient
from conftest import sign_in
from ovr_seed import seed


@pytest.fixture(scope="module")
def project():
    with TestClient(app) as c:
        sign_in(c, f"Parity {secrets.token_hex(4)}")
        pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c, seed(pid)


def _total(c, params) -> int:
    r = c.get("/api/v1/calls", params={**params, "paged": "true", "limit": 1})
    assert r.status_code == 200, (params, r.text)
    return r.json()["total"]


SCOPES = ("all", "asha", None)


@pytest.mark.parametrize("days", (7, 30, 90))
@pytest.mark.parametrize("scope", SCOPES)
def test_tiles_and_metric_rows_match_the_calls_list(project, days, scope):
    c, data = project
    agent = {"all": "all", "asha": data["asha"], None: None}[scope]
    q = {"days": days} | ({"agent_id": agent} if agent is not None else {})
    m = c.get("/api/v1/monitor", params=q).json()
    base = {"environment": "production", "days": days, "agent_id": agent if agent is not None else "all"}
    t = m["totals"]
    assert _total(c, base) == t["calls"]
    assert _total(c, base | {"success": "scored"}) == t["scored"]
    assert _total(c, base | {"success": "true"}) == t["passed"]
    assert _total(c, base | {"success": "false"}) == t["failed"]
    assert _total(c, base | {"success": "incomplete"}) == t["incomplete"]
    for row in m["metrics"]:
        mid = {"metric_id": row["metric_id"]}
        assert _total(c, base | mid | {"metric_passed": "false"}) == row["failed"], row["name"]
        assert _total(c, base | mid | {"metric_passed": "true"}) == row["passed"], row["name"]
        assert _total(c, base | mid | {"metric_status": "ok"}) == row["evaluations"], row["name"]
        assert _total(c, base | mid | {"metric_status": "not_applicable"}) == row["not_applicable"], row["name"]
        assert _total(c, base | mid | {"metric_status": "error"}) == row["errors"], row["name"]


def test_scored_is_passed_plus_failed(project):
    c, _ = project
    m = c.get("/api/v1/monitor", params={"days": 90}).json()["totals"]
    assert m["scored"] == m["passed"] + m["failed"] == 11 and m["incomplete"] == 1
    assert _total(c, {"environment": "production", "days": 90, "success": "scored"}) == 11


def test_agent_all_means_every_agent(project):
    c, data = project
    every = _total(c, {"environment": "production", "days": 30})
    assert _total(c, {"environment": "production", "days": 30, "agent_id": "all"}) == every == 9
    assert _total(c, {"environment": "production", "days": 30, "agent_id": data["asha"]}) == 6
    assert c.get("/api/v1/calls", params={"agent_id": "someone"}).status_code == 422
    assert c.get("/api/v1/monitor", params={"agent_id": "all"}).json()["totals"]["calls"] == 9


def test_metadata_values_match_only_labels_the_breakdown_counts(project):
    """A breakdown value is a string (or true/false, listed as yes/no). The list's meta filter matches the same values,
    and `no_label=true` lists the rest: missing, a number, or a string too long to be a label."""
    c, _ = project
    base = {"environment": "production", "days": 30}
    gold, silver = _total(c, base | {"meta_key": "tier", "meta_value": "gold"}), _total(c, base | {"meta_key": "tier", "meta_value": "silver"})
    assert (gold, silver) == (3, 2)
    unlabelled = _total(c, base | {"meta_key": "tier", "no_label": "true"})
    assert unlabelled == 9 - gold - silver == 4  # tier 7 (a number), a 61-character value, and two calls with none
    assert _total(c, base | {"meta_key": "transferred", "meta_value": "yes"}) == 1
    assert _total(c, base | {"meta_key": "transferred", "meta_value": "no"}) == 2
    assert _total(c, base | {"meta_key": "transferred", "no_label": "true"}) == 6


def test_metric_label_no_label(project):
    c, data = project
    base = {"environment": "production", "days": 30, "metric_id": data["intent"]}
    labelled = _total(c, base | {"metric_value": "payment"}) + _total(c, base | {"metric_value": "balance"})
    assert labelled == 3
    assert _total(c, base | {"no_label": "true"}) == 9 - 3
