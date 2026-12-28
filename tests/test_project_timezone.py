# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A project's time zone: days on Overview, Online evals and Conversations start at midnight in this zone.
Every project has one, Asia/Kolkata unless an admin picks another; members read it, only admins change it."""
import secrets

import pytest
from app.db import engine
from app.main import app
from app.models import Project
from fastapi.testclient import TestClient
from sqlalchemy import text
from conftest import sign_in


@pytest.fixture()
def org():
    return f"Time zone {secrets.token_hex(4)}"


def test_a_project_is_in_india_time_until_an_admin_changes_it(org):
    with TestClient(app) as c:
        sign_in(c, org)
        assert c.get("/api/v1/auth/me").json()["project"]["timezone"] == "Asia/Kolkata"
        assert c.get("/api/v1/settings").json()["project"]["timezone"] == "Asia/Kolkata"

        r = c.patch("/api/v1/settings", json={"timezone": "Europe/London"})
        assert r.status_code == 200, r.text
        assert r.json()["project"]["timezone"] == "Europe/London"
        assert c.get("/api/v1/settings").json()["project"]["timezone"] == "Europe/London"

        # a name tzdata does not know, an offset, or blank is refused and nothing changes
        for bad in ("Mars/Olympus_Mons", "+05:30", "", "IST "):
            r = c.patch("/api/v1/settings", json={"timezone": bad})
            assert r.status_code == 422, (bad, r.text)
        assert c.get("/api/v1/settings").json()["project"]["timezone"] == "Europe/London"
        # another field alone leaves the time zone as it is
        assert c.patch("/api/v1/settings", json={"name": "Renamed"}).json()["project"]["timezone"] == "Europe/London"


def test_members_read_the_time_zone_but_cannot_change_it(org):
    with TestClient(app) as owner, TestClient(app) as member:
        sign_in(owner, org)
        sign_in(member, org, role="viewer")
        assert owner.get("/api/v1/settings").status_code == 200  # an admin's first request makes the project
        assert member.get("/api/v1/settings").json()["project"]["timezone"] == "Asia/Kolkata"
        assert member.patch("/api/v1/settings", json={"timezone": "UTC"}).status_code == 403
        assert owner.get("/api/v1/settings").json()["project"]["timezone"] == "Asia/Kolkata"


def test_the_column_has_a_database_default():
    """A row inserted without the ORM (a raw INSERT, an older app version mid-deploy) still gets India time."""
    assert Project.__table__.c.timezone.server_default is not None
    with engine.begin() as conn:
        pid = conn.execute(text("INSERT INTO projects (name, settings, created_at) VALUES ('raw', '{}', now()) RETURNING id")).scalar()
        assert conn.execute(text("SELECT timezone FROM projects WHERE id = :i"), {"i": pid}).scalar() == "Asia/Kolkata"
