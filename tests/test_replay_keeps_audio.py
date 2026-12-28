# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A backup made, or a server killed, between "payload saved" and "conversation written" leaves a payload that is still
"received" and an audio file that no conversation names. The replay puts the two together again."""
import io
import json
import secrets
import time
import wave
from datetime import timedelta

import pytest
from app.db import session_scope
from app.main import app
from app.models import CallLog, Project, RawPayload, utcnow
from app.routers import calls_intake
from app.services import ingest
from app import raw_payloads, recording_store, reparse
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

TRANSCRIPT = json.dumps([{"role": "agent", "content": "Hello"}, {"role": "caller", "content": "My balance."}])


def sound() -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(secrets.token_bytes(16000))
    return out.getvalue()


@pytest.mark.parametrize("named", [True, False])
def test_a_replayed_conversation_has_the_audio_that_was_stored(monkeypatch: pytest.MonkeyPatch, named: bool) -> None:
    external_id = f"audio-{secrets.token_hex(4)}" if named else ""
    seen: list[tuple[int, str, str]] = []
    real = calls_intake._write_added

    def moment(db, p, conv, original, evaluate):  # what a database copy made right here holds
        with session_scope() as other:
            row = other.get_one(RawPayload, original.id)
            seen.append((row.id, row.status, row.note))
        return real(db, p, conv, original, evaluate)

    monkeypatch.setattr(calls_intake, "_write_added", moment)
    with TestClient(app) as client:
        sign_in(client, f"Replay keeps audio {secrets.token_hex(3)}")
        audio = sound()
        sent = client.post("/api/v1/calls/add", data={"external_id": external_id, "transcript": TRANSCRIPT, "evaluate": "false"}, files={"file": ("a.wav", audio, "audio/wav")})
        assert sent.status_code == 200, sent.text
        [(payload, status, note)] = seen
        assert status == "received"
        with session_scope() as db:
            assert db.get_one(RawPayload, payload).note == ""  # an ordinary delivery keeps no trace of this
            project = db.get_one(RawPayload, payload).project_id
            db.execute(delete(CallLog).where(CallLog.id == sent.json()["id"]))
            row = db.get_one(RawPayload, payload)
            row.status, row.note, row.received_at = status, note, utcnow() - timedelta(minutes=6)
            if not named:
                row.refs = []
        def down(uri: str) -> bool:
            raise ConnectionError("the bucket does not answer")

        with monkeypatch.context() as m, session_scope() as db:
            m.setattr(recording_store, "exists", down)
            assert ingest.replay_unstored(db)["skipped"] == 1
        with session_scope() as db:
            assert db.get_one(RawPayload, payload).status == "received"  # tried again later, not given up
            assert ingest.replay_unstored(db)["stored"] == 1
        with session_scope() as db:
            [call] = db.scalars(select(CallLog.id).where(CallLog.project_id == project)).all()
        got = client.get(f"/api/v1/calls/{call}/recording")
        assert (got.status_code, got.content == audio) == (200, True), got.text[:200]


def waiting(project: int, uri: str, transcript: str = TRANSCRIPT, status: str = "received", external_id: str = "") -> int:
    """A payload as a stopped server leaves it: saved, its audio stored, and no conversation."""
    external_id = external_id or f"audio-{secrets.token_hex(4)}"
    form = {"external_id": external_id, **({"transcript": json.loads(transcript)} if transcript else {})}
    original = raw_payloads.Original(None, None)
    raw_payloads._begin(original, project, "api", "calls_add", form, time.monotonic())
    assert original.id
    with session_scope() as db:
        row = db.get_one(RawPayload, original.id)
        row.status, row.note, row.received_at = status, raw_payloads.with_audio(row.note, uri), utcnow() - timedelta(minutes=6)
    return original.id


@pytest.fixture()
def project():
    with TestClient(app) as client:
        sign_in(client, f"Replay keeps audio {secrets.token_hex(3)}")
        with session_scope() as db:
            yield db.scalars(select(Project.id).order_by(Project.id.desc())).first()


def note_of(payload: int) -> str:
    with session_scope() as db:
        return db.get_one(RawPayload, payload).note


def test_a_payload_that_is_not_stored_keeps_the_address_and_takes_the_audio_along_when_it_goes(project: int) -> None:
    uri = recording_store.get_store().put(project, 0, sound())
    payload = waiting(project, uri, transcript="")
    with session_scope() as db:
        assert ingest.replay_unstored(db)["stored"] == 0
    assert note_of(payload) == f"no transcript [audio: {uri}]"
    raw_payloads.prune(30)
    assert recording_store.exists(uri)  # it is as young as the payload
    with session_scope() as db:
        db.get_one(RawPayload, payload).received_at = utcnow() - timedelta(days=31)
    raw_payloads.prune(30)
    assert not recording_store.exists(uri)


def test_a_replay_that_fails_keeps_the_address_for_the_next(project: int, monkeypatch: pytest.MonkeyPatch) -> None:
    uri = recording_store.get_store().put(project, 0, sound())
    payload = waiting(project, uri)

    def broken(*_: object, **__: object) -> None:
        raise ValueError("synthetic")

    with monkeypatch.context() as m, session_scope() as db:
        m.setattr(reparse, "read_saved", broken)
        assert ingest.replay_unstored(db)["failed"] == 1
    assert note_of(payload) == f"ValueError [audio: {uri}]"
    assert reparse.run(project=project, status="failed", apply=True)["stored"] == 1
    assert note_of(payload) == ""
    with session_scope() as db:
        assert db.scalars(select(CallLog.id).where(CallLog.recording_path == uri)).all()


def test_a_sender_that_tries_again_leaves_no_second_file(project: int) -> None:
    """The first try died after its audio was stored. The same payload comes again with its own audio."""
    first, external_id = recording_store.get_store().put(project, 0, sound()), f"audio-{secrets.token_hex(4)}"
    payload = waiting(project, first, external_id=external_id)
    second = recording_store.get_store().put(project, 0, sound())
    assert waiting(project, second, external_id=external_id) == payload
    raw_payloads.prune(30)
    assert recording_store.exists(first)  # that first request may still be running
    with session_scope() as db:
        for row in db.scalars(select(RawPayload).where(RawPayload.source == raw_payloads.RECORDING, RawPayload.project_id == project)):
            row.received_at = utcnow() - timedelta(hours=2)
    raw_payloads.prune(30)
    assert not recording_store.exists(first) and recording_store.exists(second) and note_of(payload) == f"[audio: {second}]"


def test_a_refused_request_whose_audio_cannot_be_removed_keeps_the_address(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(self: object, uri: str) -> None:
        raise PermissionError(uri)

    def broken(*_: object) -> None:
        raise ValueError("synthetic")

    with TestClient(app, raise_server_exceptions=False) as client:
        sign_in(client, f"Replay keeps audio {secrets.token_hex(3)}")
        for stuck in (True, False):
            with monkeypatch.context() as m:
                m.setattr(calls_intake, "_write_added", broken)
                if stuck:
                    m.setattr(recording_store.LocalStore, "delete", refuse)
                sent = client.post("/api/v1/calls/add", data={"external_id": f"bad-{secrets.token_hex(4)}", "transcript": TRANSCRIPT}, files={"file": ("a.wav", sound(), "audio/wav")})
            assert sent.status_code == 500
            with session_scope() as db:
                row = db.scalars(select(RawPayload).order_by(RawPayload.id.desc())).first()
                assert row is not None and row.status == "failed" and bool(raw_payloads.audio_of(row)) is stuck
