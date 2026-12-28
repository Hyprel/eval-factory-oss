# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""FEATURES (backend/app/features.py): parsing, the all-on default, dependency checks, and a feature that is off
answering 404 on every path it owns while the rest keep working."""
import re

import pytest
from app import features, main, permissions
from app.config import ROOT, settings
from app.main import app
from conftest import sign_in
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient


@pytest.mark.parametrize("raw", [None, "", "  ", "all", " ALL "])
def test_unset_blank_or_all_turns_everything_on(raw):
    assert features.parse(raw) == frozenset(features.FEATURES)


def test_list_is_trimmed_and_case_free():
    assert features.parse(" Agents , Logs,,") == {"agents", "logs"}


def test_unknown_key_names_it_and_the_valid_ones():
    with pytest.raises(features.FeatureError, match=r"unknown nope\..*conversations"):
        features.parse("agents,nope")


def test_missing_dependency_names_what_to_add():
    with pytest.raises(features.FeatureError, match="overview needs conversations, metrics, online_evals"):
        features.parse("agents,overview")
    with pytest.raises(features.FeatureError, match="loop needs simulations"):
        features.parse("agents,conversations,metrics,loop")


def test_every_dependency_is_a_key_and_the_v0_1_preset_is_valid():
    assert all(d in features.FEATURES for needs in features.FEATURES.values() for d in needs)
    assert features.parse(",".join(features.V0_1)) == features.V0_1


def test_hosted_default_mounts_every_route():
    """FEATURES unset (as in tests and on the hosted server): every route of every router is mounted, as before."""
    assert features.ENABLED == frozenset(features.FEATURES)
    for router, feature, _ in main.ROUTERS:
        assert features.routes_on(router, feature) is router
    served = {(path, method.upper()) for path, ops in app.openapi()["paths"].items() for method in ops}
    for router, _, prefix in main.ROUTERS:
        for r in router.routes:
            if isinstance(r, APIRoute) and r.include_in_schema:
                assert {(prefix + r.path, m) for m in r.methods} <= served


def test_route_overrides_name_real_routes():
    """A renamed path must not silently escape its feature."""
    paths = {r.path for router, _, _ in main.ROUTERS for r in router.routes}
    assert set(features.ROUTE_FEATURES) <= paths
    assert set(features.ROUTE_FEATURES.values()) <= set(features.FEATURES)


def test_features_endpoint_lists_all_without_sign_in():
    with TestClient(app) as c:
        r = c.get("/api/v1/features")
    assert r.status_code == 200
    assert r.json()["enabled"] == list(features.FEATURES) and "harvester" not in r.json()["enabled"]
    # the name and default time zone the app shows, from APP_NAME and DEFAULT_TIMEZONE
    assert r.json()["app_name"] == settings.app_name and r.json()["default_timezone"] == settings.timezone_default
    assert r.json()["api_docs"] is settings.api_docs  # the app links to /docs only when it is served
    assert r.json()["demo"] is False  # only a self-hosted server offers the demo project (tests/test_demo_project.py)


@pytest.fixture(scope="module")
def v01():
    """A server built with the v0.1 preset: everything up to traces, no review, insights, simulations, loop or
    harvester. The real app's lifespan creates the tables."""
    with TestClient(app):
        pass
    small = FastAPI()
    permissions.install(small)
    main.mount(small, features.V0_1)
    with TestClient(small) as c:
        sign_in(c, "Feature flags")
        yield c


@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/api/v1/loop/summary"),  # ledger.py
        ("GET", "/api/v1/agents/1/loop"),  # loop.py
        ("POST", "/api/v1/agents/1/loop/recheck"),  # loop route inside simulate.py
        ("POST", "/api/v1/agents/1/simulate"),
        ("GET", "/api/v1/sme/notes"),
        ("GET", "/api/v1/memories"),
        ("GET", "/api/v1/insights"),
    ],
)
def test_disabled_feature_paths_are_404(v01, method, path):
    assert v01.request(method, path).status_code == 404


@pytest.mark.parametrize("path", ["/api/v1/calls", "/api/v1/agents", "/api/v1/metrics", "/api/v1/monitor", "/api/v1/alerts", "/api/v1/traces", "/api/v1/settings"])
def test_enabled_feature_paths_answer(v01, path):
    assert v01.get(path).status_code == 200


def test_a_route_of_another_feature_inside_a_router_follows_that_feature():
    """sync off: /calls/sync is gone, the rest of calls.py stays. POST /calls/sync now meets GET /calls/{call_id}
    only, hence 405 rather than 404: either way nothing answers it."""
    small = FastAPI()
    permissions.install(small)
    main.mount(small, features.V0_1 - {"sync"})
    with TestClient(small) as c:
        sign_in(c, "Feature flags")
        assert c.post("/api/v1/calls/sync", json={}).status_code in (404, 405)
        assert c.post("/api/v1/agents/import", json={}).status_code in (404, 405)
        assert c.get("/api/v1/integrations/vapi/agents").status_code == 404
        assert c.get("/api/v1/calls").status_code == 200


def test_the_retired_harvester_key_is_ignored_with_one_log_line(caplog):
    """A server whose FEATURES still names the retired key starts; every other unknown key still stops it."""
    with caplog.at_level("WARNING", logger=features.log.name):
        assert features.parse("agents,harvester,conversations") == {"agents", "conversations"}
    assert [r.getMessage() for r in caplog.records if "harvester" in r.getMessage()] == [
        "FEATURES: harvester is retired and ignored. Remove it from FEATURES."]
    assert features.parse("harvester") == frozenset()  # nothing else was asked for, so nothing else is on
    assert features.parse("harvester,all") == features.parse("all")
    assert "harvester" not in features.parse("all") and "harvester" not in features.FEATURES
    assert features.enabled("harvester") is False and features.enabled("harvester", ["agents"]) is False
    with pytest.raises(features.FeatureError, match="unknown nope"):
        features.parse("harvester,nope")
    with pytest.raises(KeyError):
        features.enabled("nope")


def test_the_selfhost_default_is_the_released_features():
    """selfhost/compose.yaml turns on what this release offers when .env leaves FEATURES empty, and nothing more."""
    folder = ROOT / "selfhost"
    compose = next(p for p in (folder / "compose.yaml", ROOT / "compose.yaml") if p.is_file()).read_text()
    default = re.search(r"FEATURES: \$\{FEATURES:-([a-z_,]+)\}", compose)
    assert default and features.parse(default[1]) == features.RELEASED
    assert "ALLOW_PRIVATE_PROVIDER_URLS: ${ALLOW_PRIVATE_PROVIDER_URLS:-false}" in compose


def test_a_self_hosted_server_offers_data_sources_by_default():
    assert features.RELEASED == {"agents", "conversations", "metrics", "overview", "online_evals", "test_suites", "sources"}


def test_insights_does_no_work_while_it_is_off(monkeypatch):
    """A scored conversation is handed to Insights only on a server that offers it."""
    from app import insights

    spawned = []
    monkeypatch.setattr(insights.cfg, "live", True)
    monkeypatch.setattr(insights, "_on_conversation", lambda call_id: call_id)
    monkeypatch.setattr(insights, "_spawn", spawned.append)
    monkeypatch.setattr(features, "enabled", lambda key: key != "insights")
    insights.on_conversation(1)
    assert spawned == []
    monkeypatch.setattr(features, "enabled", lambda key: True)
    insights.on_conversation(2)
    assert spawned == [2]
