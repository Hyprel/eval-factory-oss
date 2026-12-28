# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The one "last N days" window (backend/app/windows.py): days start at midnight in the project's time zone,
and /monitor, its previous period and daily buckets, /calls?days=N, the voice band and the loop all use it."""
import secrets
from datetime import datetime, timezone

import pytest
from app import windows
from app.main import app
from fastapi.testclient import TestClient
from conftest import sign_in
from ovr_seed import seed

UTC = timezone.utc


def test_window_starts_at_india_midnight():
    now = datetime(2026, 12, 19, 9, 58, tzinfo=UTC)  # the project 38 reading
    w = windows.window(30, "Asia/Kolkata", now)
    assert w.start == datetime(2026, 11, 19, 18, 30, tzinfo=UTC)  # 20 Nov 00:00 IST
    assert w.previous_start == datetime(2026, 10, 20, 18, 30, tzinfo=UTC)
    assert w.end == now and w.days == 30 and w.tz == "Asia/Kolkata"
    assert w.dates()[0] == "2026-11-20" and w.dates()[-1] == "2026-12-19" and len(w.dates()) == 30
    # UTC, as the app used to count: the reconciliation's 587 window
    assert windows.window(30, "UTC", now).start == datetime(2026, 11, 20, 0, 0, tzinfo=UTC)


def test_window_near_midnight():
    # 00:30 IST on 19 Dec is still 18 Dec in UTC: "today" is the 19th in India
    now = datetime(2026, 12, 18, 19, 0, tzinfo=UTC)
    w = windows.window(1, "Asia/Kolkata", now)
    assert w.start == datetime(2026, 12, 18, 18, 30, tzinfo=UTC) and w.dates() == ["2026-12-19"]
    assert w.local_date(datetime(2026, 12, 18, 18, 29, tzinfo=UTC)) == "2026-12-18"
    assert w.local_date(datetime(2026, 12, 18, 18, 30, tzinfo=UTC)) == "2026-12-19"
    assert w.local_date(datetime(2026, 12, 18, 18, 30)) == "2026-12-19"  # a naive time is UTC


def test_window_follows_daylight_saving():
    # London: clocks went back on 25 Oct 2026, so 1 Oct midnight is 23:00 UTC the day before and 1 Nov is 00:00 UTC
    now = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    w = windows.window(32, "Europe/London", now)
    assert w.start == datetime(2026, 9, 30, 23, 0, tzinfo=UTC)
    assert windows.window(1, "Europe/London", now).start == datetime(2026, 11, 1, 0, 0, tzinfo=UTC)


def test_window_clamps_and_defaults():
    now = datetime(2026, 12, 19, 9, 58, tzinfo=UTC)
    assert windows.window(0, "UTC", now).days == 1 and windows.window(9999, "UTC", now).days == 365
    assert windows.window(30, "Not/AZone", now).tz == "Asia/Kolkata"
    assert windows.window(30, None, now).start == windows.window(30, "Asia/Kolkata", now).start


@pytest.fixture(scope="module")
def project():
    with TestClient(app) as c:
        sign_in(c, f"Windows {secrets.token_hex(4)}")
        pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        data = seed(pid)
        yield c, data


def test_monitor_counts_india_days(project):
    c, data = project
    m = c.get("/api/v1/monitor", params={"days": 30}).json()
    t = m["totals"]
    assert (t["calls"], t["passed"], t["failed"], t["incomplete"], t["scored"]) == (9, 3, 5, 1, 8)
    assert m["range"]["tz"] == "Asia/Kolkata"
    w = windows.window(30, "Asia/Kolkata")
    assert m["range"]["from"] == w.start.isoformat()
    # the call in the window's first minute is on the first India date, not the UTC date before it
    first = m["daily"][0]
    assert first["date"] == w.dates()[0] and first["calls"] == 2
    assert [d["date"] for d in m["daily"]] == w.dates()
    assert m["previous"] == {"calls": 2, "pass_rate": 0.5}

    assert [c.get("/api/v1/monitor", params={"days": d}).json()["totals"]["calls"] for d in (7, 90)] == [6, 12]


def test_monitor_follows_the_project_time_zone(project):
    c, _ = project
    assert c.patch("/api/v1/settings", json={"timezone": "UTC"}).status_code == 200
    try:
        m = c.get("/api/v1/monitor", params={"days": 30}).json()
        assert m["range"]["tz"] == "UTC" and m["range"]["from"] == windows.window(30, "UTC").start.isoformat()
    finally:
        c.patch("/api/v1/settings", json={"timezone": "Asia/Kolkata"})


def test_calls_days_is_the_monitor_window(project):
    c, data = project
    for days, want in ((7, 6), (30, 9), (90, 12)):
        r = c.get("/api/v1/calls", params={"days": days, "environment": "production", "paged": "true"}).json()
        assert r["total"] == want, days
    ids = {x["id"] for x in c.get("/api/v1/calls", params={"days": 30, "environment": "production", "limit": 500}).json()}
    assert data["w30_first_minute"] in ids


@pytest.mark.parametrize("path", ["/api/v1/calls", "/api/v1/monitor", "/api/v1/overview/voice", "/api/v1/loop/summary"])
def test_days_outside_1_to_365_is_a_422_everywhere(project, path):
    """One rule for `days` on every endpoint that takes it: 0 is not "no filter", nothing is clamped."""
    c, _ = project
    for bad in (0, -5, 366, 400):
        assert c.get(path, params={"days": bad}).status_code == 422, (path, bad)
    for ok in (1, 365):
        assert c.get(path, params={"days": ok}).status_code == 200, (path, ok)


def test_voice_band_and_loop_use_the_same_window(project):
    c, data = project
    v = c.get("/api/v1/overview/voice", params={"days": 30}).json()
    assert v["days"] == 30 and v["range"]["from"] == windows.window(30, "Asia/Kolkata").start.isoformat()
    s = c.get("/api/v1/loop/summary").json()
    i = s["issues"]
    # linked to an agent, with a completed result that counts: 7 production calls in the window (the no-agent one and
    # the incomplete one, whose only results are an error and a not-applicable, are left out); 4 of them fail
    assert (i["scored"], i["flagged"]) == (7, 4)
    assert i["left_out"]["no_agent"] == 1


def test_agents_list_recent_counts_use_the_same_window(project):
    c, data = project
    agents = {a["id"]: a for a in c.get("/api/v1/agents").json()}
    assert agents[data["asha"]]["recent_count"] == 6 and agents[data["meera"]]["recent_count"] == 2
    per = {a: c.get("/api/v1/monitor", params={"days": 30, "agent_id": a}).json()["totals"]["calls"] for a in (data["asha"], data["meera"])}
    assert per == {data["asha"]: 6, data["meera"]: 2}
