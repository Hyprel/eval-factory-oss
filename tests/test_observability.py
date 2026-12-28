# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The Observability page's API: the project's system log and its summary."""
import logging
import secrets
from datetime import datetime, timedelta, timezone

import pytest
from app import permissions
from app.activity import DBHandler
from app.db import session_scope
from app.deps import Principal, current
from app.main import app
from app.models import Activity
from conftest import sign_in
from fastapi import Depends
from fastapi.testclient import TestClient

ORG = "Observability project"


def warn(p: Principal = Depends(current)):
    """A test-only endpoint that logs a warning inside an authenticated request."""
    logging.getLogger("app.test_observability").warning("quota at %d%%", 95)
    return {"ok": True}


app.add_api_route("/api/v1/test/warn", warn)
permissions.KINDS["GET /api/v1/test/warn"] = permissions.Kind.READ
app.router.routes.insert(0, app.router.routes.pop())  # ahead of the SPA catch-all


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, ORG)
        yield c


def project_id(client):
    return client.get("/api/v1/auth/me").json()["project"]["id"]


def add(pid, name, **kw):
    """Insert one activity row and return its trace id."""
    trace_id = kw.pop("trace_id", None) or secrets.token_hex(16)
    row = {"kind": "action", "status": "ok", "duration_ms": 100.0, "started_at": datetime.now(timezone.utc), **kw}
    with session_scope() as db:
        db.add(Activity(project_id=pid, trace_id=trace_id, name=name, **row))
    return trace_id


def logs(client, **params):
    return client.get("/api/v1/observability/logs", params=params).json()


def test_logs_page_newest_first_within_the_project(client):
    pid, name = project_id(client), f"job {secrets.token_hex(3)}"
    parent = add(pid, "POST /api/v1/sims")
    add(pid + 10**6, name)  # another project
    ids = [add(pid, name, kind="job", parent_trace_id=parent) for _ in range(3)]
    first = logs(client, name=name, limit=2)
    assert [r["trace_id"] for r in first["items"]] == ids[:0:-1]
    assert first["items"][0]["started_by"] == "POST /api/v1/sims" and "langfuse_url" not in first["items"][0]
    second = logs(client, name=name, before_id=first["next_before_id"])
    assert [r["trace_id"] for r in second["items"]] == ids[:1] and second["next_before_id"] is None


def test_logs_filter_by_level_kind_and_trace(client):
    pid, trace_id = project_id(client), secrets.token_hex(16)
    add(pid, "POST /api/v1/x", trace_id=trace_id, status="error", level="error")
    add(pid, "app.loop", trace_id=trace_id, kind="log", level="warning", message="slow judge")
    add(pid, "app.loop", trace_id=secrets.token_hex(16), kind="log", level="error", message="other trace")
    by_trace = logs(client, trace_id=trace_id)["items"]
    assert [(r["kind"], r["level"]) for r in by_trace] == [("log", "warning"), ("action", "error")]
    assert [r["message"] for r in logs(client, trace_id=trace_id, kind="log")["items"]] == ["slow judge"]
    assert [r["kind"] for r in logs(client, trace_id=trace_id, level="error")["items"]] == ["action"]


def test_a_warning_in_a_request_is_logged_with_its_trace_and_project(client):
    resp = client.get("/api/v1/test/warn")
    trace_id = resp.headers["X-Trace-Id"]
    for handler in logging.getLogger("app").handlers:
        if isinstance(handler, DBHandler):
            handler.queue.join()
    (row,) = logs(client, trace_id=trace_id, kind="log")["items"]
    assert (row["level"], row["status"], row["name"], row["message"]) == (
        "warning", "ok", "app.test_observability", "quota at 95%")
    assert "logger" not in row
    assert row["project_id"] == project_id(client)


def test_summary_rates_and_p95(client):
    pid, name, model = project_id(client), f"score {secrets.token_hex(3)}", f"m-{secrets.token_hex(3)}"
    for i in range(1, 21):
        status = "error" if i <= 2 else "refused" if i == 3 else "ok"
        add(pid, name, status=status, duration_ms=float(i * 10), models={model: {"calls": 2, "errors": int(i <= 2), "tokens": 10}})
    add(pid, name, duration_ms=1.0, started_at=datetime.now(timezone.utc) - timedelta(hours=30))  # outside the window
    body = client.get("/api/v1/observability/summary").json()
    (group,) = [g for g in body["by_name"] if g["name"] == name]
    assert (group["count"], group["errors"], group["refused"], group["error_rate"]) == (20, 2, 1, 0.1)
    assert (group["p50_ms"], group["p95_ms"]) == (100.0, 190.0)
    (m,) = [m for m in body["by_model"] if m["model"] == model]
    assert (m["calls"], m["errors"], m["error_rate"], m["tokens"]) == (40, 2, 0.05, 200)
    assert body["window_hours"] == 24 and "langfuse" not in body and "can_inspect" not in body


def test_summary_counts_log_rows_apart(client):
    pid, name = project_id(client), f"app.{secrets.token_hex(3)}"
    before = client.get("/api/v1/observability/summary").json()["totals"]
    add(pid, name, kind="log", level="warning", duration_ms=0.0)
    add(pid, name, kind="log", level="error", status="error", duration_ms=0.0)
    add(pid, name, kind="log", level="error", status="error", duration_ms=0.0)
    body = client.get("/api/v1/observability/summary").json()
    totals = body["totals"]
    assert not [g for g in body["by_name"] if g["name"] == name]
    assert (totals["count"], totals["errors"]) == (before["count"], before["errors"]) and "refused" not in totals
    assert (totals["warnings"] - before["warnings"], totals["logged_errors"] - before["logged_errors"]) == (1, 2)


def test_only_admins_see_the_logs(client):
    trace_id = add(project_id(client), "GET /api/v1/x")
    viewer = sign_in(None, ORG, role="viewer")
    for path in ("logs", "summary"):
        assert client.get(f"/api/v1/observability/{path}", headers=viewer).status_code == 403
    items = client.get("/api/v1/observability/logs", params={"trace_id": trace_id}).json()["items"]
    assert [r["trace_id"] for r in items] == [trace_id]
