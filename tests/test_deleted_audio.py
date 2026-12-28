# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The audio of a deleted conversation goes, whatever its file is called and whatever fails on the way. `/calls/add` stores
audio as `call-0-…`, because the conversation has no number yet, so its address has to outlive the row that named it."""
import json
import secrets
import sys
import threading
from datetime import timedelta
from pathlib import Path

import pytest
from app import raw_payloads, recording_store
from app.config import settings
from app.db import session_scope
from app.models import CallLog, RawPayload, utcnow
from app.services import deletion, jobs, retention
from real_audio import wav

sys.path.insert(0, str(Path(__file__).parent / "contract"))
from test_b2_1_support import client  # noqa: E402, F401
from test_b2_5_support import Shop, one, pg, settle, shop, worker  # noqa: E402, F401

TURNS = [{"role": "user", "content": "Hello.", "start_time": 0, "end_time": 1}]
DONE = "SELECT bool_and(files_removed_at IS NOT NULL) FROM deleted_conversations WHERE conversation_id = :c"
WAITS = "SELECT count(*) FROM raw_payloads WHERE project_id = :p AND source = 'recording'"


@pytest.fixture(autouse=True)
def unmasked(monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)


@pytest.fixture(params=["folder", "bucket"])
def where(request, monkeypatch, tmp_path):
    """Both kinds of store. In the bucket this machine also has a cached copy."""
    if request.param == "folder":
        yield None
        return
    from fake_s3 import KEY_ID, SECRET, FakeS3

    server = FakeS3()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    options = recording_store.S3Options(endpoint_url=server.url, region="us-east-1", access_key_id=KEY_ID, secret_access_key=SECRET)
    store = recording_store.S3Store("test-bucket", "recordings", options=options, cache=recording_store.DiskCache(tmp_path / "cache", 10**9))
    monkeypatch.setattr(recording_store, "_store", store)
    yield store
    server.shutdown()


def sent(shop: Shop, external_id: str = "") -> tuple[int, str]:  # noqa: F811
    """A conversation with audio, sent as a client's system does: its number and where the audio is."""
    answer = shop.client.post("/api/v1/calls/add", headers=shop.headers, files={"file": ("a.wav", wav(), "audio/wav")},
                              data={"external_id": external_id or f"a-{secrets.token_hex(4)}", "transcript": json.dumps(TURNS), "evaluate": "false"})
    assert answer.status_code == 200, answer.text
    call = answer.json()["id"]
    uri = one("SELECT recording_path FROM call_logs WHERE id = :c", c=call)
    assert "/call-0-" in uri and there(uri)
    return call, uri


def there(uri: str) -> bool:
    """In the store itself or in its cache."""
    store = recording_store.store_for(uri)
    cache = getattr(store, "cache", None)
    return recording_store.exists(uri) or (cache is not None and cache.path(uri.split("test-bucket/", 1)[1]).exists())


def expire(shop: Shop, call: int) -> None:  # noqa: F811
    pg("UPDATE call_logs SET started_at = now() - interval '40 days' WHERE id = :c", c=call)
    pg("UPDATE projects SET retention_days = 30 WHERE id = :p", p=shop.project_id)


def night() -> None:
    for step in (retention.purge_left, retention.delete_expired):
        with session_scope() as db:
            step(db)


def test_a_server_that_dies_after_the_commit(shop, where):  # noqa: F811
    call, uri = sent(shop)
    with session_scope() as db:
        deletion.committed(db, shop.project_id, [call], reason="user")  # and `clear` is never reached
    assert there(uri)
    settle()
    assert not there(uri) and one(DONE, c=call) and not one(WAITS, p=shop.project_id)


def refusing(m: pytest.MonkeyPatch) -> None:
    def refuse(self, uri):
        raise PermissionError(uri)

    m.setattr(recording_store.LocalStore, "delete", refuse)
    m.setattr(recording_store.BucketStore, "delete", refuse)


def test_a_store_that_refuses(shop, where, monkeypatch):  # noqa: F811
    call, uri = sent(shop)
    with monkeypatch.context() as m:
        refusing(m)
        shop.ask("DELETE", f"/calls/{call}")
        settle()
        assert there(uri) and not one(DONE, c=call)  # the record does not say that it is gone
    night()
    assert not there(uri) and one(DONE, c=call) and not one(WAITS, p=shop.project_id)


def test_the_nightly_run(shop, where):  # noqa: F811
    call, uri = sent(shop)
    expire(shop, call)
    night()
    assert not one("SELECT count(*) FROM call_logs WHERE id = :c", c=call)
    assert not there(uri) and one(DONE, c=call) and not one(WAITS, p=shop.project_id)


@pytest.mark.parametrize("how", ["dies", "refused"])
def test_the_nightly_run_that_does_not_finish(shop, where, monkeypatch, how):  # noqa: F811
    call, uri = sent(shop)
    expire(shop, call)
    with monkeypatch.context() as m:
        if how == "dies":
            m.setattr(retention, "_purge", lambda *_: False)  # nothing after the commit of the batch
        else:
            refusing(m)
        night()
    assert there(uri) and not one(DONE, c=call)
    night()
    assert not there(uri) and one(DONE, c=call)


def test_uploaded_again_after_its_deletion(shop, where, monkeypatch):  # noqa: F811
    """The upload takes the mark away; the old audio still goes, and the new one stays."""
    external_id = f"back-{secrets.token_hex(4)}"
    old, was = sent(shop, external_id)
    with monkeypatch.context() as m:
        refusing(m)
        with session_scope() as db:
            deletion.committed(db, shop.project_id, [old], reason="user")
        new, now = sent(shop, external_id)
        assert not one("SELECT count(*) FROM deleted_conversations WHERE project_id = :p", p=shop.project_id)
        with session_scope() as db, pytest.raises(RuntimeError):  # so that the job is tried again
            deletion.purge_conversation(db, -1, conversation_id=old)
        assert there(was)
    settle()
    assert there(now) and one("SELECT recording_path FROM call_logs WHERE id = :c", c=new) == now
    assert not there(was)


def test_uploaded_again_while_its_job_starts(shop, where, monkeypatch):  # noqa: F811
    """The upload takes the mark away after the job read it and before `purge` looks for it."""
    external_id = f"back-{secrets.token_hex(4)}"
    old, was = sent(shop, external_id)
    uploaded: list[str] = []
    real = deletion.purge

    def late(*args):
        uploaded.append(sent(shop, external_id)[1])
        return real(*args)

    with monkeypatch.context() as m:
        m.setattr(jobs, "enqueue", lambda *a, **k: True)  # the job is run here, so that the order is certain
        m.setattr(deletion, "purge", late)
        with session_scope() as db:
            deletion.committed(db, shop.project_id, [old], reason="user")
        mark = one("SELECT id FROM deleted_conversations WHERE conversation_id = :c", c=old)
        with session_scope() as db:
            deletion.purge_conversation(db, mark, conversation_id=old)
    [now] = uploaded
    assert there(now) and not there(was)


def test_uploaded_again_and_the_job_is_gone(shop, where, monkeypatch):  # noqa: F811
    """No mark and no job, as after a restored backup: the nightly clean-up of saved originals finds the address."""
    external_id = f"back-{secrets.token_hex(4)}"
    old, was = sent(shop, external_id)
    with monkeypatch.context() as m:
        m.setattr(jobs, "enqueue", lambda *a, **k: True)
        with session_scope() as db:
            deletion.committed(db, shop.project_id, [old], reason="user")
    _, now = sent(shop, external_id)
    raw_payloads.prune(settings.raw_payload_days)
    assert there(now) and not there(was)


def test_audio_that_a_living_conversation_names_stays(shop, where):  # noqa: F811
    call, uri = sent(shop)
    other = shop.conv()
    pg("UPDATE call_logs SET recording_path = :u WHERE id = :c", u=uri, c=other)
    shop.ask("DELETE", f"/calls/{call}")
    settle()
    assert there(uri) and one(DONE, c=call)
    shop.ask("DELETE", f"/calls/{other}")
    settle()
    assert not there(uri)


def test_audio_that_a_message_still_waits_with_stays(shop, where):  # noqa: F811
    call, uri = sent(shop)
    with session_scope() as db:
        row = RawPayload(project_id=shop.project_id, source="api", format="calls_add", refs=["another"], sha256="x", received_at=utcnow())
        row.note = raw_payloads.with_audio("", uri)
        db.add(row)
        db.flush()
        waiting = row.id
    with session_scope() as db:
        deletion.clear(deletion.committed(db, shop.project_id, [call], reason="user"))
    raw_payloads.prune(settings.raw_payload_days)
    assert there(uri) and not one(DONE, c=call)
    pg("DELETE FROM raw_payloads WHERE id = :i", i=waiting)
    night()
    assert not there(uri) and one(DONE, c=call)


def test_audio_of_a_message_whose_conversation_is_deleted_goes(shop, where):  # noqa: F811
    """New audio for a known conversation was stored, and the server died before the conversation named it."""
    external_id = f"twice-{secrets.token_hex(4)}"
    call, first = sent(shop, external_id)
    second = recording_store.get_store().put(shop.project_id, call, wav())
    second = second.replace(f"call-{call}-", "call-0-") if where is None else second
    if where is None:
        Path(second).write_bytes(wav())
    with session_scope() as db:
        db.add(RawPayload(project_id=shop.project_id, source="api", format="calls_add", refs=[external_id], sha256="x", received_at=utcnow() - timedelta(hours=1),
                          note=raw_payloads.with_audio("", second)))
    shop.ask("DELETE", f"/calls/{call}")
    settle()
    assert not there(first) and not there(second) and one(DONE, c=call)


def test_a_replaced_recording_that_cannot_be_removed_is_tried_again(shop, where, monkeypatch):  # noqa: F811
    call, uri = sent(shop)
    with monkeypatch.context() as m:
        refusing(m)
        shop.ask("POST", f"/calls/{call}/recording", files={"file": ("b.wav", wav(9000), "audio/wav")})
    now = one("SELECT recording_path FROM call_logs WHERE id = :c", c=call)
    assert there(uri) and there(now) and now != uri
    raw_payloads.prune(settings.raw_payload_days)
    assert not there(uri) and there(now)


def test_a_rollback_takes_the_address_back(shop, where):  # noqa: F811
    call, uri = sent(shop)
    with session_scope() as db:
        deletion.remove(db, shop.project_id, [call], reason="user")
        db.rollback()
    assert there(uri) and not one(WAITS, p=shop.project_id)
    with session_scope() as db:
        assert db.get_one(CallLog, call).recording_path == uri
