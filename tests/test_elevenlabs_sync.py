# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ElevenLabs Sync and its audio.

A conversation's `has_audio` read at sync time can be false only because ElevenLabs had not finished the audio yet,
and a later Sync skipped known ids, so such a call never got a player. Sync now always tries to fetch the audio,
retries later when it is not there yet, and a later Sync fetches again for known calls still without a recording.
ElevenLabs is never called: its client and the audio download are patched.
"""
import secrets
import time

import httpx
import pytest
from app import recordings
from app import elevenlabs_import
from app.db import session_scope
from app.integrations import elevenlabs
from app.integrations.elevenlabs import ElevenLabsClient
from app.main import app
from app.models import CallLog
from app.recordings import RecordingError
from conftest import sign_in
from real_audio import mp3
from fastapi.testclient import TestClient

EL_ID = "agent_01jxyz8k2m3n4p5q6r7s8t9v0w"
MP3 = mp3()  # a tag and MPEG frames: a body with no frames is "no audio"


def conversation(cid: str, has_audio: bool) -> dict:
    return {
        "conversation_id": cid, "agent_id": EL_ID, "status": "done", "has_audio": has_audio,
        "metadata": {"call_duration_secs": 12, "start_time_unix_secs": 1765000000},
        "transcript": [
            {"role": "agent", "message": "Hello, this is Asha from Kaveri Bank. How can I help?", "time_in_call_secs": 0},
            {"role": "user", "message": "I lost my card.", "time_in_call_secs": 4},
            {"role": "agent", "message": "I can block it for you right away.", "time_in_call_secs": 7},
        ],
    }


class Platform:
    """The ElevenLabs account as the patched client and download see it."""

    def __init__(self):
        self.conversations: dict[str, dict] = {}
        self.audio: dict[str, bytes] = {}  # conversation id -> audio, once ElevenLabs has it
        self.downloads: list[str] = []

    async def list_conversations(self, agent_id=None, limit=50):
        return [{"conversation_id": c["conversation_id"], "status": c["status"]} for c in self.conversations.values()]

    async def get_conversation(self, cid):
        return self.conversations[cid]

    async def download(self, url, headers=None):
        cid = url.rsplit("/conversations/", 1)[1].split("/", 1)[0]
        self.downloads.append(cid)
        if cid not in self.audio:
            raise RecordingError("The recording link answered 404")
        return self.audio[cid]


@pytest.fixture()
def platform(monkeypatch):
    p = Platform()
    monkeypatch.setattr(ElevenLabsClient, "list_conversations", lambda self, agent_id=None, limit=50: p.list_conversations(agent_id, limit))
    monkeypatch.setattr(ElevenLabsClient, "get_conversation", lambda self, cid: p.get_conversation(cid))
    monkeypatch.setattr(recordings, "download", p.download)
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", (0.05, 0.05))
    # timing the fetched audio asks Scribe: it hears nothing here, so no request leaves the test
    scribe = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"words": []})))
    monkeypatch.setattr(elevenlabs, "http", lambda: scribe)
    return p


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"EL sync {secrets.token_hex(3)}")
        assert c.post("/api/v1/credentials", json={"provider": "elevenlabs", "secret": "sk_test"}).status_code == 200
        c.agent = c.post("/api/v1/agents", json={"name": "Asha", "provider": "elevenlabs", "provider_config": {"agent_id": EL_ID}}).json()["id"]
        yield c


def until(check, what: str, seconds: float = 5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        got = check()
        if got:
            return got
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def sync(client) -> dict:
    resp = client.post("/api/v1/calls/sync", json={"agent_id": client.agent, "evaluate": False})
    assert resp.status_code == 200, resp.text
    return resp.json()


def stored(call_id: int) -> CallLog:
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        db.expunge(call)
        return call


def has_audio(call_id: int) -> bool:
    """The fetch is finished: it stores the recording first and marks the conversation after, in a second transaction."""
    call = stored(call_id)
    return bool(call.recording_path) and (call.call_metadata or {}).get("has_audio") is True


def test_audio_is_fetched_even_when_has_audio_was_false_at_sync_time(client, platform):
    platform.conversations["conv_a"] = conversation("conv_a", has_audio=False)
    platform.audio["conv_a"] = MP3  # ElevenLabs finished the audio after the conversation was listed
    (cid,) = sync(client)["ids"]
    until(lambda: has_audio(cid), "the recording")
    call = client.get(f"/api/v1/calls/{cid}").json()
    assert call["has_recording"] is True and call["metadata"]["has_audio"] is True
    assert client.get(f"/api/v1/calls/{cid}/recording").content == MP3


def test_audio_not_ready_yet_is_fetched_again_later(client, platform, monkeypatch):
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", (1.0,))  # time to make the audio ready below, on a busy machine too
    platform.conversations["conv_b"] = conversation("conv_b", has_audio=False)
    (cid,) = sync(client)["ids"]
    until(lambda: platform.downloads.count("conv_b") >= 1, "the first attempt")
    platform.audio["conv_b"] = MP3  # ready before the retry
    until(lambda: has_audio(cid), "the retried recording")
    assert stored(cid).call_metadata["has_audio"] is True


def test_no_audio_after_every_retry_says_why(client, platform):
    platform.conversations["conv_c"] = conversation("conv_c", has_audio=False)
    (cid,) = sync(client)["ids"]
    until(lambda: (stored(cid).call_metadata or {}).get("audio_error"), "the reason")
    assert platform.downloads.count("conv_c") == 1 + len(elevenlabs_import.RETRY_DELAYS_S)
    call = client.get(f"/api/v1/calls/{cid}").json()
    assert call["has_recording"] is False and call["metadata"]["has_audio"] is False
    assert "ElevenLabs has no audio for this conversation" in call["metadata"]["audio_error"]


def test_a_later_sync_fetches_audio_for_known_calls_still_without_it(client, platform, monkeypatch):
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    platform.conversations["conv_d"] = conversation("conv_d", has_audio=False)
    (cid,) = sync(client)["ids"]
    until(lambda: (stored(cid).call_metadata or {}).get("audio_error"), "the first sync to give up")
    platform.audio["conv_d"] = MP3
    again = sync(client)
    assert again["imported"] == 0 and again["refreshed"] == 1
    until(lambda: has_audio(cid), "the refreshed recording")
    meta = stored(cid).call_metadata
    assert meta["has_audio"] is True and "audio_error" not in meta
    # a call that has its recording is not fetched again
    before = len(platform.downloads)
    assert "refreshed" not in sync(client)
    time.sleep(0.2)
    assert len(platform.downloads) == before
