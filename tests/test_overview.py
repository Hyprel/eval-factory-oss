# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The Overview's voice band counts production calls with a recording, pools their response times, and leaves UAT calls out."""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from app import recording_store
from app.db import session_scope
from app.main import app
from app.models import Agent, CallLog
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Overview")  # a project of its own, so other tests' calls stay out
        yield c


def test_voice_band(client):
    empty = client.get("/api/v1/overview/voice").json()
    assert empty["calls"] == 0 and empty["recent"] == [] and empty["latency"]["avg_ms"] is None and empty["voice_agent"] is None
    assert empty["recorded_ever"] is False

    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": "Helpline", "provider": "elevenlabs", "description": "Answer claim questions."}).json()
    now = datetime.now(timezone.utc)

    def call(key, *, env=None, audio=True, source="elevenlabs", turns=(1000, 3000), ago=timedelta(hours=1), success=True):
        return CallLog(project_id=project_id, agent_id=agent["id"], source=source, external_id=key, status="completed", success=success, transcript=[],
                       duration_s=60.0, latency={"turn_ms": list(turns)} if turns else {}, call_metadata={"has_audio": audio} if source == "elevenlabs" else {},
                       environment=env, call_started_at=now - ago)

    with session_scope() as db:
        db.get(Agent, agent["id"]).provider_config = {"agent_id": "el_agent"}
        db.add_all([
            call("live-1", turns=(1000, 3000), ago=timedelta(hours=2), success=False),
            call("live-2", turns=(2000, 10000), ago=timedelta(hours=1)),
            call("uat-1", env="uat", turns=(50000,)),              # a test call to the UAT copy
            call("no-audio", audio=False, turns=(50000,)),         # a voice platform row without a recording
            call("chat-1", source="api", turns=(50000,)),          # a chat conversation
            call("old-1", turns=(50000,), ago=timedelta(days=60)),  # outside the window
        ])

    v = client.get("/api/v1/overview/voice", params={"days": 30}).json()
    assert v["calls"] == 2 and v["passed"] == 1 and v["failed"] == 1 and v["recorded_ever"] is True
    assert v["latency"] == {"avg_ms": 4000, "p95_ms": 10000, "turns": 4}
    assert [r["agent_name"] for r in v["recent"]] == ["Helpline", "Helpline"]
    assert v["recent"][0]["success"] is True and v["recent"][0]["at"].endswith("+00:00")
    assert v["voice_agent"] == {"id": agent["id"], "name": "Helpline"}


def test_recorded_ever_says_whether_the_card_has_anything_to_show():
    """No recorded call in the window: the card hides only if the project never had one (rows without audio, chat
    conversations and UAT recordings do not count)."""
    with TestClient(app) as c:
        sign_in(c, "Overview ever")
        project_id = c.get("/api/v1/auth/me").json()["project"]["id"]
        now = datetime.now(timezone.utc)

        def call(key, *, source="elevenlabs", audio=False, url="", env=None, ago=timedelta(hours=1)):
            return CallLog(project_id=project_id, source=source, external_id=key, status="completed", transcript=[], recording_url=url,
                           call_metadata={"has_audio": audio} if source == "elevenlabs" else {}, environment=env, call_started_at=now - ago)

        with session_scope() as db:
            db.add_all([call("no-audio"), call("chat", source="api"), call("uat", audio=True, env="uat")])
        v = c.get("/api/v1/overview/voice", params={"days": 30}).json()
        assert v["calls"] == 0 and v["recorded_ever"] is False

        with session_scope() as db:
            db.add(call("old-link", source="vapi", url="https://example.test/a.wav", ago=timedelta(days=60)))
        v = c.get("/api/v1/overview/voice", params={"days": 30}).json()
        assert v["calls"] == 0 and v["recorded_ever"] is True


def test_a_recent_call_whose_stored_file_is_gone_says_so():
    """The row still names a file that no longer exists: the band must not offer to play it. A platform that can give
    the audio again is not missing."""
    with TestClient(app) as c:
        sign_in(c, "Overview missing file")
        project_id = c.get("/api/v1/auth/me").json()["project"]["id"]
        gone = str(Path(recording_store.settings.recordings_dir) / "call-0-deadbeef.mp3")
        now = datetime.now(timezone.utc)
        with session_scope() as db:
            for key, url in (("gone", ""), ("refetch", "https://example.test/a.mp3")):
                db.add(CallLog(project_id=project_id, source="api", external_id=key, status="completed", transcript=[],
                               recording_path=gone, recording_url=url, call_started_at=now))
        with session_scope() as db:
            keys = {x.id: x.external_id for x in db.query(CallLog).filter(CallLog.project_id == project_id)}
        recent = c.get("/api/v1/overview/voice", params={"days": 30}).json()["recent"]
        assert {keys[r["id"]]: r["recording_missing"] for r in recent} == {"gone": True, "refetch": False}
