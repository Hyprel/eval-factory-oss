# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Recording storage: the local and GCS stores, and the calls API on top of a bucket.

GcsStore runs against an in-memory stand-in for google.cloud.storage.Client, so nothing here touches the network.
`test_live_bucket` is the exception, and only runs with VOICE_BENCH_GCS_LIVE_BUCKET set (Application Default
Credentials that may write to that bucket):

    VOICE_BENCH_GCS_LIVE_BUCKET=voice-bench-recordings-dev uv run pytest tests/test_recording_store.py -k live
"""
import os
import secrets
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from background import worker  # noqa: F401
from app.routers import calls_media
from app.connectors import records
from app.connectors.base import SourceConfig
from app.services import ingest as ingestion
from app.services import recording as recording_service
from app import recordings
from app import stack
from app import recording_store
from app.db import SessionLocal, get_db, session_scope
from app.main import app
from app.models import CallLog
from app.recordings import MAX_BYTES, RecordingError
from fastapi.testclient import TestClient
from google.api_core.exceptions import NotFound, PreconditionFailed, RequestRangeNotSatisfiable

from conftest import sign_in
from real_audio import mp3, wav

MP3 = mp3(frames=5520)  # ~2.3 MB of MPEG frames: streamed in more than one chunk
WAV = wav()


class FakeBlob:
    def __init__(self, bucket: "FakeBucket", name: str, size=None, generation=None):
        self.bucket, self.name, self.size, self.generation = bucket, name, size, generation

    def upload_from_string(self, data, content_type=None, if_generation_match=None, timeout=60, retry=None):
        if if_generation_match == 0 and self.name in self.bucket.objects:
            raise PreconditionFailed("exists")
        self.bucket.client.ops.append(("put", self.name))
        self.bucket.objects[self.name] = {"data": bytes(data), "content_type": content_type}

    def _data(self):
        obj = self.bucket.objects.get(self.name)
        if obj is None:
            raise NotFound("no such object")
        return obj["data"]

    def download_to_file(self, file_obj, start=None, end=None):
        """One request, written out in pieces as the real client does."""
        client = self.bucket.client
        client.downloads.append((self.name, start, end))
        data = self._data()
        if client.download_delay:
            time.sleep(client.download_delay)
        data = data[start or 0:None if end is None else end + 1]
        for i in range(0, len(data), 256 * 1024):
            file_obj.write(data[i:i + 256 * 1024])

    def download_as_bytes(self, start=None, end=None):
        data = self._data()
        if start is None:
            return data
        self.bucket.client.ranges.append((start, end))
        if start >= len(data):
            raise RequestRangeNotSatisfiable("416")
        return data[start:end + 1]  # end is inclusive, as in GCS

    def delete(self):
        self.bucket.client.ops.append(("delete", self.name))
        if self.bucket.client.on_delete:
            self.bucket.client.on_delete(f"gs://{self.bucket.name}/{self.name}")
        if self.bucket.objects.pop(self.name, None) is None:
            raise NotFound("no such object")


class FakeBucket:
    def __init__(self, client, name):
        self.client, self.name, self.objects = client, name, {}

    def blob(self, name):
        return FakeBlob(self, name)

    def get_blob(self, name):
        obj = self.objects.get(name)
        return None if obj is None else FakeBlob(self, name, size=len(obj["data"]), generation=1)


class FakeClient:
    def __init__(self):
        self.buckets: dict[str, FakeBucket] = {}
        self.ops: list[tuple[str, str]] = []
        self.ranges: list[tuple[int, int]] = []
        self.downloads: list[tuple] = []  # download_to_file calls: (key, start, end)
        self.download_delay = 0.0
        self.calls = 0  # every bucket access
        self.on_delete = None

    def bucket(self, name):
        self.calls += 1
        return self.buckets.setdefault(name, FakeBucket(self, name))

    def list_blobs(self, bucket, prefix=None, max_results=None, **_kwargs):
        return [FakeBlob(self.bucket(bucket), n) for n in self.bucket(bucket).objects if n.startswith(prefix or "")][:max_results]


def gcs(prefix="recordings", cache_dir=None, max_mb=2048):
    cache = recording_store.DiskCache(cache_dir, max_mb * 1024 * 1024) if cache_dir else None
    return recording_store.GcsStore("test-bucket", prefix, client=FakeClient(), cache=cache)


def key_of(uri):
    return uri.removeprefix("gs://test-bucket/")


def test_gcs_put_get_open_delete():
    store = gcs()
    uri = store.put(7, 42, MP3)
    assert uri.startswith("gs://test-bucket/recordings/p7/call-42-") and uri.endswith(".mp3")
    key = uri.removeprefix("gs://test-bucket/")
    assert len(key.rsplit("-", 1)[1]) == len("abcd1234.mp3")
    assert store.client.bucket("test-bucket").objects[key]["content_type"] == "audio/mpeg"
    assert store.owns(uri) and store.exists(uri) and store.size(uri) == len(MP3)
    assert store.get(uri) == MP3
    assert b"".join(store.open(uri)) == MP3 and store.client.downloads == [(key, None, None)]  # one streamed download
    assert b"".join(store.open(uri, 100, 199)) == MP3[100:200] and store.client.downloads[-1] == (key, 100, 199)
    assert b"".join(store.open(uri, len(MP3) - 50)) == MP3[-50:]
    assert store.local_path(uri) is None  # no cache: nothing on this machine
    assert recording_store.media_type(uri) == "audio/mpeg"
    store.delete(uri)
    assert not store.exists(uri) and store.size(uri) is None
    store.delete(uri)  # already gone: ignored
    with pytest.raises(FileNotFoundError):
        store.get(uri)


def test_gcs_keys_are_unique_and_never_overwrite():
    store = gcs()
    a, b = store.put(1, 5, WAV), store.put(1, 5, WAV)
    assert a != b and a.endswith(".wav") and store.exists(a) and store.exists(b)
    assert store.client.bucket("test-bucket").objects[a.removeprefix("gs://test-bucket/")]["content_type"] == "audio/wav"


def test_gcs_refuses_what_is_not_playable_audio():
    store = gcs()
    with pytest.raises(RecordingError, match="not a recording"):
        store.put(1, 1, b"<html>not audio</html>")
    with pytest.raises(RecordingError, match="80 MB"):
        store.put(1, 1, b"ID3" + bytes(MAX_BYTES))
    assert store.client.ops == []


def test_gcs_owns_only_its_bucket_and_prefix():
    store = gcs()
    assert store.owns("gs://test-bucket/recordings/p1/call-1-abcdef12.mp3")
    assert not store.owns("gs://other-bucket/recordings/p1/call-1-abcdef12.mp3")
    assert not store.owns("gs://test-bucket/elsewhere/call-1.mp3")
    assert not store.owns("gs://test-bucket/recordings/")
    assert not store.owns("/data/recordings/call-1.mp3") and not store.owns("")
    assert store.size("gs://other-bucket/recordings/x.mp3") is None
    store.delete("gs://test-bucket/elsewhere/call-1.mp3")  # not ours: left alone
    assert store.client.ops == []


def test_put_writes_the_bucket_and_the_cache_and_reads_never_touch_the_bucket(tmp_path):
    store = gcs(cache_dir=tmp_path)
    uri = store.put(8, 1070, MP3)
    cached = tmp_path / key_of(uri)
    assert cached.read_bytes() == MP3 and cached.parent == tmp_path / "recordings" / "p8"
    assert store.client.bucket("test-bucket").objects[key_of(uri)]["data"] == MP3
    store.client.calls = 0
    assert store.local_path(uri) == cached.resolve() and store.get(uri) == MP3
    assert b"".join(store.open(uri)) == MP3 and b"".join(store.open(uri, 10, 19)) == MP3[10:20]
    assert store.size(uri) == len(MP3) and store.exists(uri)
    assert store.client.calls == 0 and store.client.downloads == []


def test_a_miss_is_one_download_then_hits(tmp_path):
    store = gcs(cache_dir=tmp_path)
    big = b"RIFF\x24\x00\x00\x00WAVEfmt " + os.urandom(19 * 1024 * 1024)  # 19 MB, as in a long call
    uri = store.put(8, 1, big)
    store.cache.discard(key_of(uri))
    assert not (tmp_path / key_of(uri)).exists()
    t = time.perf_counter()
    assert store.get(uri) == big
    assert store.client.downloads == [(key_of(uri), None, None)] and store.client.ranges == []  # whole, not chunked
    assert time.perf_counter() - t < 2
    assert store.get(uri) == big and store.local_path(uri).read_bytes() == big and len(store.client.downloads) == 1
    assert [p.name for p in (tmp_path / "recordings" / "p8").iterdir()] == [Path(key_of(uri)).name]  # no temp left

    store.client.bucket("test-bucket").objects.clear()
    other = uri.replace("call-1-", "call-2-")
    with pytest.raises(FileNotFoundError):
        store.local_path(other)
    assert not (tmp_path / key_of(other)).exists() and list((tmp_path / "recordings" / "p8").glob(".*.part")) == []


def test_delete_removes_the_object_and_the_cached_copy(tmp_path):
    store = gcs(cache_dir=tmp_path)
    uri = store.put(1, 2, MP3)
    store.delete(uri)
    assert not (tmp_path / key_of(uri)).exists() and store.client.bucket("test-bucket").objects == {}
    assert store.size(uri) is None

    uri = store.put(1, 3, MP3)
    store.client.on_delete = lambda u: (_ for _ in ()).throw(PermissionError("403"))
    with pytest.raises(PermissionError):
        store.delete(uri)
    assert not (tmp_path / key_of(uri)).exists()  # the cached copy goes even when the bucket refuses


def test_eviction_keeps_the_cache_under_its_cap_least_recently_used_first(tmp_path):
    cache = recording_store.DiskCache(tmp_path, 1000)
    old = time.time() - 3600
    for i in range(4):  # 4 x 240 = 960 bytes: under the cap
        p = cache.write(f"r/p1/call-{i}.wav", bytes(240))
        os.utime(p, (old + i, old + i))
    assert cache.hit("r/p1/call-0.wav")  # read just now: the most recently used, and too recent to evict
    cache.write("r/p1/call-4.wav", bytes(240))  # 1200 > 1000: evict to <= 900
    left = sorted(p.name for p in (tmp_path / "r" / "p1").iterdir())
    assert left == ["call-0.wav", "call-3.wav", "call-4.wav"]  # call-1 and call-2 were least recently used

    # files used in the last minute are never evicted, even over the cap
    cache = recording_store.DiskCache(tmp_path / "busy", 100)
    for i in range(3):
        cache.write(f"k{i}.wav", bytes(80))
    assert len(list((tmp_path / "busy").iterdir())) == 3


def test_a_zero_cap_turns_the_cache_off(monkeypatch, tmp_path):
    monkeypatch.setattr(recording_store, "_store", None)
    monkeypatch.setattr(recording_store.settings, "recordings_bucket", "test-bucket")
    monkeypatch.setattr(recording_store.settings, "recordings_cache_max_mb", 0)
    assert recording_store.get_store().cache is None
    monkeypatch.setattr(recording_store, "_store", None)
    monkeypatch.setattr(recording_store.settings, "recordings_cache_max_mb", 2048)
    cache = recording_store.get_store().cache
    assert cache.root == recording_store.settings.data_dir / "recordings-cache" and cache.max_bytes == 2048 * 1024 * 1024
    monkeypatch.setattr(recording_store, "_store", None)
    monkeypatch.setattr(recording_store.settings, "recordings_cache_dir", str(tmp_path))
    assert recording_store.get_store().cache.root == tmp_path

    store = gcs()  # no cache: every read goes to the bucket, nothing is written here
    uri = store.put(1, 1, MP3)
    assert store.get(uri) == MP3 and store.get(uri) == MP3 and store.client.calls >= 3


def test_concurrent_misses_download_once_into_one_good_file(tmp_path):
    store = gcs(cache_dir=tmp_path)
    uri = store.put(1, 9, MP3)
    store.cache.discard(key_of(uri))
    store.client.download_delay = 0.2
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda _: store.get(uri), range(8)))
    assert all(g == MP3 for g in got) and len(store.client.downloads) == 1
    assert [p.name for p in (tmp_path / "recordings" / "p1").iterdir()] == [Path(key_of(uri)).name]

    # without the lock (two caches on one folder, e.g. two processes): both download, the file is still whole
    twin = recording_store.GcsStore("test-bucket", client=store.client, cache=recording_store.DiskCache(tmp_path, 1 << 30))
    store.cache.discard(key_of(uri))
    threads = [threading.Thread(target=s.get, args=(uri,)) for s in (store, twin)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert (tmp_path / key_of(uri)).read_bytes() == MP3 and len(list((tmp_path / "recordings" / "p1").iterdir())) == 1


def test_local_store(tmp_path):
    store = recording_store.LocalStore(tmp_path)
    uri = store.put(3, 9, MP3)
    assert Path(uri).parent == tmp_path and Path(uri).name.startswith("call-9-") and uri.endswith(".mp3")
    assert store.owns(uri) and store.get(uri) == MP3 and b"".join(store.open(uri)) == MP3 and store.size(uri) == len(MP3)
    assert store.put(3, 9, MP3) != uri
    store.delete(uri)
    assert not Path(uri).exists() and store.size(uri) is None
    store.delete(uri)  # already gone: ignored
    with pytest.raises(RecordingError):
        store.put(3, 9, b"nope")

    elsewhere = tmp_path.parent / f"other-{uuid.uuid4().hex}.mp3"
    elsewhere.write_bytes(MP3)
    try:
        assert not store.owns(str(elsewhere)) and store.size(str(elsewhere)) is None
        store.delete(str(elsewhere))
        assert elsewhere.exists()  # another checkout's file is never removed
        assert not store.owns("gs://b/k.mp3") and not store.owns("relative/call-1.mp3")
    finally:
        elsewhere.unlink()


def test_store_for_reads_legacy_local_rows_when_a_bucket_is_set(monkeypatch, tmp_path):
    bucket = gcs()
    monkeypatch.setattr(recording_store, "_store", bucket)
    local = recording_store.LocalStore(recording_store.settings.recordings_dir).put(1, 1, MP3)
    try:
        assert recording_store.store_for(local).root == recording_store.settings.recordings_dir
        assert recording_store.store_for("gs://test-bucket/recordings/p1/x.mp3") is bucket
        assert recording_store.store_for("gs://someone-else/recordings/p1/x.mp3") is None
        assert recording_store.store_for("/no/such/machine/data/recordings/call-1.mp3") is None
        assert recording_store.store_for("") is None
    finally:
        Path(local).unlink()


def test_startup_check_is_one_line(monkeypatch):
    monkeypatch.setattr(recording_store.settings, "recordings_bucket", "")
    recording_store.check_startup()  # no bucket: nothing to check

    import google.auth
    from google.auth.exceptions import DefaultCredentialsError

    def no_adc(*a, **k):
        raise DefaultCredentialsError("none")

    monkeypatch.setattr(recording_store.settings, "recordings_bucket", "test-bucket")
    monkeypatch.setattr(recording_store.settings, "gcs_service_account", "sa@project.example.test")  # GCS_SERVICE_ACCOUNT
    monkeypatch.setattr(google.auth, "default", no_adc)
    with pytest.raises(SystemExit) as exc:
        recording_store.check_startup()
    assert "\n" not in str(exc.value) and "gcloud auth application-default login --impersonate-service-account=" in str(exc.value)

    class Refused(FakeClient):
        def list_blobs(self, *a, **k):
            raise PermissionError("403 caller does not have storage.objects.list access\ndetails...")

    monkeypatch.setattr(google.auth, "default", lambda *a, **k: (object(), None))
    monkeypatch.setattr(recording_store, "_store", recording_store.GcsStore("test-bucket", client=Refused()))
    with pytest.raises(SystemExit) as exc:
        recording_store.check_startup()
    assert "\n" not in str(exc.value) and "403" in str(exc.value) and "gs://test-bucket" in str(exc.value)

    monkeypatch.setattr(recording_store, "_store", gcs())
    recording_store.check_startup()  # credentials that can list the bucket: starts


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Recordings {secrets.token_hex(3)}")
        yield c


@pytest.fixture(params=["cached", "uncached"])
def bucket(request, client, monkeypatch, tmp_path):
    """The calls API on a bucket, with and without this machine's cache; each in a project of its own, so the
    external ids the tests reuse start fresh."""
    sign_in(client, f"Recordings {request.param} {secrets.token_hex(3)}")
    store = gcs(cache_dir=tmp_path / "cache" if request.param == "cached" else None)
    monkeypatch.setattr(recording_store, "_store", store)
    return store


def forget_cache(store):
    """As on another machine: nothing cached here."""
    if store.cache is not None:
        for p in [p for p in store.cache.root.rglob("*") if p.is_file()]:
            p.unlink()


def objects(store):
    return {f"gs://test-bucket/{k}": v["data"] for k, v in store.client.bucket("test-bucket").objects.items()}


def row_path(call_id):
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        return None if call is None else call.recording_path


def test_upload_is_stored_in_the_bucket_and_streamed_back(client, bucket):
    made = client.post("/api/v1/calls/add", data={"external_id": "gcs-upload"}, files={"file": ("call.mp3", MP3, "audio/mpeg")})
    assert made.status_code == 200, made.text
    cid = made.json()["id"]
    uri = row_path(cid)
    assert objects(bucket) == {uri: MP3} and made.json()["has_recording"] is True
    assert "recording_path" not in made.json()

    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 200 and got.content == MP3
    assert got.headers["content-type"] == "audio/mpeg" and got.headers["content-length"] == str(len(MP3))
    assert got.headers["content-disposition"] == f'attachment; filename="conversation-{cid}.mp3"'


def test_replacing_deletes_the_old_object_after_the_commit(client, bucket):
    cid = client.post("/api/v1/calls/add", data={"external_id": "gcs-replace"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
    old = row_path(cid)
    seen = []
    bucket.client.on_delete = lambda uri: seen.append((uri, row_path(cid)))  # what the row says when the delete happens

    r = client.post(f"/api/v1/calls/{cid}/recording", files={"file": ("call.wav", WAV, "audio/wav")})
    assert r.status_code == 200, r.text
    new = row_path(cid)
    assert new != old and new.endswith(".wav") and objects(bucket) == {new: WAV}
    assert seen == [(old, new)]  # the row already pointed at the new object
    assert [op for op, _ in bucket.client.ops] == ["put", "put", "delete"]

    # the same external id with a new file over /calls/add: same order
    client.post("/api/v1/calls/add", data={"external_id": "gcs-replace"}, files={"file": ("call.mp3", MP3, "audio/mpeg")})
    newest = row_path(cid)
    assert objects(bucket) == {newest: MP3} and seen[-1] == (new, newest)

    bad = client.post(f"/api/v1/calls/{cid}/recording", files={"file": ("x.txt", b"hello", "text/plain")})
    assert bad.status_code == 422 and row_path(cid) == newest and objects(bucket) == {newest: MP3}


def test_a_failed_commit_leaves_no_orphan(client, bucket):
    cid = client.post("/api/v1/calls/add", data={"external_id": "gcs-commit"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
    old = row_path(cid)

    saved_first = 1  # commits that work: the sign-in check's, and for /calls/add the one that gives the connection back to save the payload

    def failing_db():
        db = SessionLocal()
        works = iter([db.commit] * saved_first)  # the endpoint's own fails

        def commit():
            for real in works:
                return real()
            raise RuntimeError("database went away")

        db.commit = commit
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = failing_db
    try:
        with pytest.raises(RuntimeError, match="database went away"):
            client.post(f"/api/v1/calls/{cid}/recording", files={"file": ("call.wav", WAV, "audio/wav")})
        saved_first = 2
        with pytest.raises(RuntimeError, match="database went away"):
            client.post("/api/v1/calls/add", data={"external_id": "gcs-commit-new"}, files={"file": ("call.wav", WAV, "audio/wav")})
    finally:
        app.dependency_overrides.pop(get_db, None)
    assert row_path(cid) == old and objects(bucket) == {old: MP3}  # the new objects were written, then removed
    assert [op for op, _ in bucket.client.ops].count("put") == 3


def test_delete_removes_the_row_then_the_object(client, bucket):
    cid = client.post("/api/v1/calls/add", data={"external_id": "gcs-delete"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
    uri = row_path(cid)
    seen = []
    bucket.client.on_delete = lambda u: seen.append((u, row_path(cid)))
    assert client.delete(f"/api/v1/calls/{cid}").json() == {"ok": True}
    assert seen == [(uri, None)] and objects(bucket) == {}

    # a delete that fails at the bucket still deletes the row
    cid = client.post("/api/v1/calls/add", data={"external_id": "gcs-delete-2"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]

    def refuse(_uri):
        raise PermissionError("403")

    bucket.client.on_delete = refuse
    assert client.delete(f"/api/v1/calls/{cid}").status_code == 200 and row_path(cid) is None


def test_another_projects_recording_is_not_found(client, bucket):
    cid = client.post("/api/v1/calls/add", data={"external_id": "gcs-private"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
    other = sign_in(None, f"Other {secrets.token_hex(3)}")
    assert client.get(f"/api/v1/calls/{cid}/recording", headers=other).status_code == 404
    assert client.post(f"/api/v1/calls/{cid}/recording", files={"file": ("call.wav", WAV, "audio/wav")}, headers=other).status_code == 404
    assert client.delete(f"/api/v1/calls/{cid}", headers=other).status_code == 404
    assert objects(bucket) == {row_path(cid): MP3}


def test_a_legacy_path_from_another_machine_is_missing_not_an_error(client, bucket, monkeypatch):
    cid = client.post("/api/v1/calls/add", data={"external_id": "gcs-legacy", "transcript": "Agent: Hi\nCaller: Hello", "evaluate": "false"}).json()["id"]
    legacy = "/Users/someone-else/voice-bench/data/recordings/call-1.mp3"
    with session_scope() as db:
        db.get(CallLog, cid).recording_path = legacy
    detail = client.get(f"/api/v1/calls/{cid}").json()
    assert detail["has_recording"] is False and detail["recording_missing"] is True  # nothing to play
    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 404 and "no recording" in got.json()["detail"]
    assert row_path(cid) == legacy and bucket.client.ops == []

    # a platform call with a link is fetched again into the bucket; the old path is not touched
    fetched = []

    async def download(url, headers=None):
        fetched.append(url)
        return MP3

    monkeypatch.setattr(recordings, "download", download)
    with session_scope() as db:
        db.get(CallLog, cid).recording_url = "https://storage.example.com/call.mp3"
    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 200 and got.content == MP3 and fetched == ["https://storage.example.com/call.mp3"]
    assert row_path(cid).startswith("gs://test-bucket/recordings/") and [op for op, _ in bucket.client.ops] == ["put"]
    assert client.get(f"/api/v1/calls/{cid}/recording").content == MP3 and len(fetched) == 1  # now served from the bucket


def test_a_vanished_object_is_fetched_again(client, bucket, monkeypatch):
    async def download(url, headers=None):
        return WAV

    monkeypatch.setattr(recordings, "download", download)
    cid = client.post("/api/v1/calls/add", data={"external_id": "gcs-vanished"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
    gone = row_path(cid)
    bucket.client.bucket("test-bucket").objects.clear()
    forget_cache(bucket)  # a cached copy would still play: object keys are never reused
    with session_scope() as db:
        db.get(CallLog, cid).recording_url = "https://storage.example.com/call.wav"
    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 200 and got.content == WAV and got.headers["content-type"] == "audio/wav"
    assert row_path(cid) != gone and objects(bucket) == {row_path(cid): WAV}


def test_transcription_reads_the_bytes_from_the_bucket(client, bucket, monkeypatch):
    seen = {}

    async def scribe(api_key, audio, filename, **kwargs):
        seen.update(audio=audio, filename=filename)
        return [{"role": "agent", "content": "Hello.", "start_time": 0.0, "end_time": 1.0},
                {"role": "caller", "content": "Hi.", "start_time": 1.2, "end_time": 2.0}]

    monkeypatch.setattr(recording_service, "speech_to_text", scribe)
    monkeypatch.setattr(recording_service, "_can_transcribe", lambda db, pid: True)
    monkeypatch.setattr(stack, "get_secret", lambda *a, **k: type("S", (), {"value": "sk_test"})())
    made = client.post("/api/v1/calls/add", data={"evaluate": "false"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()
    assert made["status"] == "transcribing"
    for _ in range(80):
        call = client.get(f"/api/v1/calls/{made['id']}").json()
        if call["status"] != "transcribing":
            break
        time.sleep(0.05)
    assert call["status"] == "stored", call["error"]
    assert seen["audio"] == MP3 and seen["filename"] == row_path(made["id"]).rsplit("/", 1)[1]


@pytest.mark.parametrize("mode", ["local", "cache-hit", "cache-miss", "no-cache"])
def test_playback_answers_byte_ranges(client, monkeypatch, tmp_path, mode):
    if mode == "local":
        store = recording_store.LocalStore(recording_store.settings.recordings_dir)
    else:
        store = gcs(cache_dir=None if mode == "no-cache" else tmp_path)
    monkeypatch.setattr(recording_store, "_store", store)
    cid = client.post("/api/v1/calls/add", data={"external_id": f"range-{mode}"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
    uri = row_path(cid)
    if mode == "cache-miss":
        store.cache.discard(key_of(uri))
    url, n = f"/api/v1/calls/{cid}/recording", len(MP3)

    def get(rng=None):
        return client.get(url, headers={"Range": rng} if rng else {})

    r = get("bytes=0-99")
    assert r.status_code == 206 and r.content == MP3[:100]
    assert r.headers["content-range"] == f"bytes 0-99/{n}" and r.headers["content-length"] == "100"
    assert r.headers["content-type"] == "audio/mpeg" and r.headers["accept-ranges"] == "bytes"
    assert r.headers["content-disposition"] == f'attachment; filename="conversation-{cid}.mp3"'
    if mode == "cache-miss":
        assert (tmp_path / key_of(uri)).read_bytes() == MP3 and store.client.downloads == [(key_of(uri), None, None)]

    r = get("bytes=100-")
    assert r.status_code == 206 and r.content == MP3[100:] and r.headers["content-range"] == f"bytes 100-{n - 1}/{n}"
    r = get("bytes=-50")
    assert r.status_code == 206 and r.content == MP3[-50:] and r.headers["content-range"] == f"bytes {n - 50}-{n - 1}/{n}"
    assert r.headers["content-length"] == "50"
    r = get("bytes=999999999-")
    assert r.status_code == 416 and r.headers["content-range"] == f"bytes */{n}"
    r = get()
    assert r.status_code == 200 and r.content == MP3 and r.headers["accept-ranges"] == "bytes"
    assert r.headers["content-length"] == str(n) and r.headers["content-type"] == "audio/mpeg"
    assert r.headers["content-disposition"] == f'attachment; filename="conversation-{cid}.mp3"'

    if mode in ("cache-hit", "cache-miss"):
        assert len(store.client.downloads) == (1 if mode == "cache-miss" else 0) and store.client.ranges == []
    if mode == "no-cache":  # each range asked of the bucket, one request each
        assert store.client.downloads == [(key_of(uri), 0, 99), (key_of(uri), 100, n - 1), (key_of(uri), n - 50, n - 1), (key_of(uri), None, None)]
    client.delete(f"/api/v1/calls/{cid}")
    if mode == "local":
        assert not Path(uri).exists()
    else:
        assert objects(store) == {} and not (tmp_path / key_of(uri)).exists()


def test_a_legacy_local_row_plays_from_disk_with_ranges(client, bucket):
    cid = client.post("/api/v1/calls/add", data={"external_id": "range-legacy", "transcript": "Agent: Hi", "evaluate": "false"}).json()["id"]
    path = recording_store.LocalStore(recording_store.settings.recordings_dir).put(1, cid, MP3)
    with session_scope() as db:
        db.get(CallLog, cid).recording_path = path
    r = client.get(f"/api/v1/calls/{cid}/recording", headers={"Range": "bytes=0-9"})
    assert r.status_code == 206 and r.content == MP3[:10] and bucket.client.calls == 0
    client.delete(f"/api/v1/calls/{cid}")
    assert not Path(path).exists()


@pytest.mark.parametrize("header", ["bytes=0-1,5-9", "items=0-9", "bytes=9-1", "bytes=abc"])
def test_ranges_we_cannot_answer_get_the_whole_file(header):
    assert calls_media._byte_range(header, 100) is None
    assert calls_media._byte_range("bytes=90-200", 100) == (90, 99)
    assert calls_media._byte_range("bytes=-200", 100) == (0, 99)
    for bad in ("bytes=100-", "bytes=-0"):
        with pytest.raises(Exception) as exc:
            calls_media._byte_range(bad, 100)
        assert exc.value.status_code == 416


LIVE_BUCKET = os.environ.get("VOICE_BENCH_GCS_LIVE_BUCKET", "")


@pytest.mark.skipif(not LIVE_BUCKET, reason="set VOICE_BENCH_GCS_LIVE_BUCKET (and Application Default Credentials) to run")
def test_live_bucket(client, monkeypatch, tmp_path):
    prefix = f"test-{uuid.uuid4().hex}"
    store = recording_store.GcsStore(LIVE_BUCKET, prefix)
    uri = store.put(0, 0, MP3)
    cached = recording_store.GcsStore(LIVE_BUCKET, prefix, cache=recording_store.DiskCache(tmp_path, 1 << 30))
    cid = None
    try:
        assert store.owns(uri) and store.exists(uri) and store.size(uri) == len(MP3)
        assert store.get(uri) == MP3 and b"".join(store.open(uri)) == MP3
        assert b"".join(store.open(uri, 100, 199)) == MP3[100:200] and b"".join(store.open(uri, len(MP3) - 50)) == MP3[-50:]

        # a cache miss: one download into the cache, then read from disk
        t = time.perf_counter()
        path = cached.local_path(uri)
        took = time.perf_counter() - t
        assert path == (tmp_path / uri.removeprefix(f"gs://{LIVE_BUCKET}/")).resolve() and path.read_bytes() == MP3
        assert cached.get(uri) == MP3, took

        # the API, on the real bucket: a cache miss served with ranges, then the bucket without a cache
        monkeypatch.setattr(recording_store, "_store", cached)
        cid = client.post("/api/v1/calls/add", data={"external_id": f"live-{prefix}"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
        call_uri = row_path(cid)
        cached.cache.discard(call_uri.removeprefix(f"gs://{LIVE_BUCKET}/"))
        r = client.get(f"/api/v1/calls/{cid}/recording", headers={"Range": "bytes=100-199"})
        assert r.status_code == 206 and r.content == MP3[100:200] and r.headers["content-range"] == f"bytes 100-199/{len(MP3)}"
        monkeypatch.setattr(recording_store, "_store", recording_store.GcsStore(LIVE_BUCKET, prefix))
        r = client.get(f"/api/v1/calls/{cid}/recording", headers={"Range": "bytes=-50"})
        assert r.status_code == 206 and r.content == MP3[-50:] and r.headers["accept-ranges"] == "bytes"
        assert client.get(f"/api/v1/calls/{cid}/recording", headers={"Range": "bytes=999999999-"}).status_code == 416
        assert client.delete(f"/api/v1/calls/{cid}").status_code == 200
        cid = None
        assert not store.exists(call_uri)
    finally:
        if cid is not None:
            client.delete(f"/api/v1/calls/{cid}")
        for blob in store.client.list_blobs(LIVE_BUCKET, prefix=f"{prefix}/"):
            blob.delete()
    assert not store.exists(uri)
    store.delete(uri)  # not found: ignored


def test_migration_script(client, bucket, monkeypatch, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("migrate", Path(__file__).resolve().parents[1] / "scripts" / "migrate_recordings_to_gcs.py")
    migrate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migrate)
    monkeypatch.setattr(recording_store.settings, "recordings_bucket", "test-bucket")
    monkeypatch.setattr(recording_store, "check_startup", lambda: None)

    local = recording_store.LocalStore(recording_store.settings.recordings_dir)
    here = client.post("/api/v1/calls/add", data={"external_id": "mig-here", "transcript": "Agent: Hi", "evaluate": "false"}).json()["id"]
    gone = client.post("/api/v1/calls/add", data={"external_id": "mig-gone", "transcript": "Agent: Hi", "evaluate": "false"}).json()["id"]
    with session_scope() as db:
        db.get(CallLog, here).recording_path = path = local.put(1, here, MP3)
        call = db.get(CallLog, gone)
        call.recording_path, call.source, call.call_metadata = "/elsewhere/data/recordings/call-9.mp3", "elevenlabs", {"has_audio": True}

    project = client.get("/api/v1/auth/me").json()["project"]["id"]

    def run(*argv):
        monkeypatch.setattr("sys.argv", ["migrate", "--project", str(project), *argv])
        return migrate.main()

    try:
        assert run() == 0  # dry run
        assert row_path(here) == path and bucket.client.ops == []
        assert "would move" in capsys.readouterr().out

        assert run("--apply") == 0
        uri = row_path(here)
        assert uri.startswith("gs://test-bucket/recordings/") and objects(bucket) == {uri: MP3} and Path(path).exists()
        assert row_path(gone) == "/elsewhere/data/recordings/call-9.mp3"

        assert run("--apply") == 0  # again: nothing more to upload
        assert row_path(here) == uri and len(objects(bucket)) == 1
        assert run("--clear-foreign", "--confirm") == 0  # another machine's path: only cleared when asked to
        assert row_path(gone) == ""
    finally:
        Path(path).unlink(missing_ok=True)
        for cid in (here, gone):
            client.delete(f"/api/v1/calls/{cid}")


# review fixes: rows this server cannot read


def _platform_row(client, external_id, path, monkeypatch):
    """A conversation whose row points at `path` and whose platform link would give MP3; returns (id, downloads)."""
    cid = client.post("/api/v1/calls/add", data={"external_id": external_id, "transcript": "Agent: Hi", "evaluate": "false"}).json()["id"]
    with session_scope() as db:
        call = db.get(CallLog, cid)
        call.recording_path, call.recording_url = path, "https://storage.example.com/call.mp3"
    fetched = []

    async def download(url, headers=None):
        fetched.append(url)
        return MP3

    monkeypatch.setattr(recordings, "download", download)
    return cid, fetched


def ingest(db, project_id, source, rec, evaluate=True):
    """What a platform's record does when it arrives: parsed, written, committed."""
    conv = records.one(lambda: rec, source=source, config=SourceConfig(environment="production"), what="a conversation").conversations[0]
    call = ingestion.ingest_canonical(db, project_id, conv, via="sync", by=None, policy_version=None, evaluate=evaluate).call
    db.commit()
    ingestion.fetch_recording(call)
    return call


def test_a_bucket_row_on_a_server_without_the_bucket_is_left_alone(client, monkeypatch):
    local = recording_store.LocalStore(recording_store.settings.recordings_dir)
    monkeypatch.setattr(recording_store, "_store", local)
    monkeypatch.setattr(recording_store.settings, "recordings_bucket", "")
    uri = "gs://voice-bench-recordings-dev/recordings/p1/call-1-abcd1234.mp3"
    cid, fetched = _platform_row(client, f"elsewhere-{secrets.token_hex(3)}", uri, monkeypatch)
    folder = recording_store.settings.recordings_dir
    before = set(folder.iterdir()) if folder.exists() else set()

    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 409 and got.json()["detail"] == "This recording is stored in a bucket; set RECORDINGS_BUCKET to play it"
    assert row_path(cid) == uri and fetched == []
    assert (set(folder.iterdir()) if folder.exists() else set()) == before  # nothing written here
    assert client.get(f"/api/v1/calls/{cid}").json()["has_recording"] is True

    # the ingest path (webhooks, sync) does not start a fetch for it either
    spawned = []
    monkeypatch.setattr(recording_service, "_spawn_recording_fetch", spawned.append)
    project = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        external_id = db.get(CallLog, cid).external_id
        call = ingest(db, project, "api", {"external_id": external_id, "transcript": [], "recording_url": "https://storage.example.com/call.mp3"}, evaluate=False)
        assert call.id == cid
    assert spawned == [] and row_path(cid) == uri
    with pytest.raises(recording_store.ElsewhereError):
        import asyncio

        asyncio.run(recording_service._fetch_recording(cid))
    assert row_path(cid) == uri and fetched == []

    # a local path from this machine that went missing is still fetched again
    gone = str(folder / f"call-{cid}-deadbeef.mp3")
    with session_scope() as db:
        db.get(CallLog, cid).recording_path = gone
    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 200 and got.content == MP3 and fetched == ["https://storage.example.com/call.mp3"]
    new = row_path(cid)
    assert new != gone and local.owns(new) and Path(new).read_bytes() == MP3
    client.delete(f"/api/v1/calls/{cid}")
    assert not Path(new).exists()


def test_a_row_in_another_bucket_is_left_alone(client, bucket, monkeypatch):
    monkeypatch.setattr(recording_store.settings, "recordings_bucket", "test-bucket")
    uri = "gs://other-bucket/recordings/p1/call-1-abcd1234.mp3"
    cid, fetched = _platform_row(client, "other-bucket", uri, monkeypatch)
    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 409 and "gs://other-bucket" in got.json()["detail"] and "RECORDINGS_BUCKET" in got.json()["detail"]
    assert row_path(cid) == uri and fetched == [] and bucket.client.ops == []


def _run(coro):
    import asyncio

    return asyncio.run(coro)


def test_an_upload_landing_during_a_fetch_is_kept(client, bucket, monkeypatch):
    cid, _ = _platform_row(client, "cas-upload", "gs://test-bucket/recordings/p1/call-0-gone0000.mp3", monkeypatch)
    landed = {}

    async def download(url, headers=None):  # meanwhile, someone uploads a recording
        landed["uri"] = bucket.put(1, cid, WAV)
        with session_scope() as db:
            db.get(CallLog, cid).recording_path = landed["uri"]
        return MP3

    monkeypatch.setattr(recordings, "download", download)
    assert _run(recording_service._fetch_recording(cid)) == landed["uri"]
    assert row_path(cid) == landed["uri"] and objects(bucket) == {landed["uri"]: WAV}  # the fetch's object is gone
    assert [op for op, _ in bucket.client.ops] == ["put", "put", "delete"]


def test_two_concurrent_fetches_leave_one_object(client, bucket, monkeypatch):
    cid, _ = _platform_row(client, "cas-twice", "gs://test-bucket/recordings/p1/call-0-gone0000.mp3", monkeypatch)

    async def download(url, headers=None):
        import asyncio

        await asyncio.sleep(0.05)  # both download before either commits
        return MP3

    monkeypatch.setattr(recordings, "download", download)

    async def both():
        import asyncio

        return await asyncio.gather(recording_service._fetch_recording(cid), recording_service._fetch_recording(cid))

    a, b = _run(both())
    assert a == b == row_path(cid) and objects(bucket) == {a: MP3}
    assert [op for op, _ in bucket.client.ops].count("put") == 2


@pytest.mark.parametrize("mode", ["local", "cached"])
def test_a_reader_racing_a_replacement_gets_the_new_recording(client, monkeypatch, tmp_path, mode):
    store = recording_store.LocalStore(recording_store.settings.recordings_dir) if mode == "local" else gcs(cache_dir=tmp_path)
    monkeypatch.setattr(recording_store, "_store", store)
    cid = client.post("/api/v1/calls/add", data={"external_id": f"race-{mode}-{secrets.token_hex(3)}"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
    real_locate = recording_service._locate

    replaced = []

    async def locate_then_replace(uri):  # the reader located the old file; a replace commits and unlinks it
        found = await real_locate(uri)
        if not replaced:
            replaced.append(uri)
            new = store.put(1, cid, WAV)
            with session_scope() as db:
                db.get(CallLog, cid).recording_path = new
            store.delete(uri)
        return found

    monkeypatch.setattr(recording_service, "_locate", locate_then_replace)
    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 200 and got.content == WAV and got.headers["content-type"] == "audio/wav"
    monkeypatch.setattr(recording_service, "_locate", real_locate)

    # unlinked after it was opened (while the bytes go out): the open file still serves them
    class UnlinkedAfterOpen(calls_media._HeldFileResponse):
        def __init__(self, handle, **kwargs):
            super().__init__(handle, **kwargs)
            os.unlink(handle.name)

    monkeypatch.setattr(calls_media, "_HeldFileResponse", UnlinkedAfterOpen)
    r = client.get(f"/api/v1/calls/{cid}/recording", headers={"Range": "bytes=0-9"})
    assert r.status_code == 206 and r.content == WAV[:10]
    client.delete(f"/api/v1/calls/{cid}")


def test_a_failure_between_put_and_commit_leaves_no_orphan(client, bucket, monkeypatch):
    def broken(db, project_id):
        raise RuntimeError("credentials lookup failed")

    monkeypatch.setattr(recording_service, "_can_transcribe", broken)
    with pytest.raises(RuntimeError, match="credentials lookup failed"):
        client.post("/api/v1/calls/add", data={"external_id": "orphan"}, files={"file": ("call.mp3", MP3, "audio/mpeg")})
    assert [op for op, _ in bucket.client.ops] == ["put", "delete"] and objects(bucket) == {}


class EndlessBlob:
    """A download that writes 1 KB every `gap` seconds, forever (until the writer refuses)."""

    def __init__(self, gap):
        self.gap, self.writes = gap, 0

    def download_to_file(self, file_obj, start=None, end=None):
        while True:
            file_obj.write(b"x" * 1024)
            self.writes += 1
            time.sleep(self.gap)


def test_an_uncached_stream_times_out_and_stops_its_thread(monkeypatch):
    monkeypatch.setattr(recording_store, "STREAM_TIMEOUT_S", 0.2)
    stream = recording_store._stream_download(EndlessBlob(gap=1.0))
    assert next(stream) == b"x" * 1024
    t = time.perf_counter()
    with pytest.raises(TimeoutError, match="sent nothing"):
        next(stream)
    assert time.perf_counter() - t < 1
    stream.thread.join(3)
    assert not stream.thread.is_alive()  # stopped at its next write


def test_a_client_disconnect_stops_the_download():
    import asyncio

    blob = EndlessBlob(gap=0.001)
    stream = recording_store._stream_download(blob)

    async def read_one_then_leave():
        body = calls_media._relay(stream)
        assert await body.__anext__() == b"x" * 1024
        await body.aclose()  # what Starlette does when the client goes away

    asyncio.run(read_one_then_leave())
    assert stream.stop.is_set()
    stream.thread.join(3)
    assert not stream.thread.is_alive() and list(stream) == []
    writes = blob.writes
    time.sleep(0.05)
    assert blob.writes == writes


def test_startup_warns_when_the_bucket_is_only_unreachable(monkeypatch, caplog):
    import google.auth
    from google.api_core.exceptions import ServiceUnavailable

    class Offline(FakeClient):
        def list_blobs(self, *a, **k):
            raise ServiceUnavailable("503 backend unavailable")

    monkeypatch.setattr(recording_store.settings, "recordings_bucket", "test-bucket")
    monkeypatch.setattr(google.auth, "default", lambda *a, **k: (object(), None))
    monkeypatch.setattr(recording_store, "_store", recording_store.GcsStore("test-bucket", client=Offline()))
    with caplog.at_level("WARNING", logger="app.recording_store"):
        recording_store.check_startup()  # no SystemExit
    assert "could not reach gs://test-bucket" in caplog.text and "starting anyway" in caplog.text

    class Refreshless(FakeClient):
        def list_blobs(self, *a, **k):
            import requests

            raise requests.ConnectionError("Failed to resolve storage.googleapis.com")

    monkeypatch.setattr(recording_store, "_store", recording_store.GcsStore("test-bucket", client=Refreshless()))
    recording_store.check_startup()


def _migrate(client, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("migrate", Path(__file__).resolve().parents[1] / "scripts" / "migrate_recordings_to_gcs.py")
    migrate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migrate)
    monkeypatch.setattr(recording_store.settings, "recordings_bucket", "test-bucket")
    monkeypatch.setattr(recording_store, "check_startup", lambda: None)
    project = client.get("/api/v1/auth/me").json()["project"]["id"]

    def run(*argv):
        monkeypatch.setattr("sys.argv", ["migrate", "--project", str(project), *argv])
        return migrate.main()

    return run


def test_migration_clears_only_this_machines_paths_unless_told(client, bucket, monkeypatch, capsys, tmp_path):
    run = _migrate(client, monkeypatch)
    folder = recording_store.settings.recordings_dir
    mine_path = str(folder / "call-777-missing1.mp3")
    foreign_path = "/Users/someone-else/voice-bench/data/recordings/call-9.mp3"
    outside = tmp_path / "call-5.mp3"
    outside.write_bytes(MP3)
    ids = {}
    for name, path in (("mine", mine_path), ("foreign", foreign_path), ("outside", str(outside))):
        ids[name] = client.post("/api/v1/calls/add", data={"external_id": f"mig2-{name}", "transcript": "Agent: Hi", "evaluate": "false"}).json()["id"]
        with session_scope() as db:
            call = db.get(CallLog, ids[name])
            call.recording_path, call.source, call.call_metadata = path, "elevenlabs", {"has_audio": True}
    try:
        with pytest.raises(SystemExit):
            run("--apply", "--clear-missing")
        assert "every machine with recordings runs --apply first" in capsys.readouterr().err
        with pytest.raises(SystemExit):
            run("--confirm")
        capsys.readouterr()

        # uploads take only files in this machine's recordings folder
        assert run("--apply") == 0
        out = capsys.readouterr()
        assert f"{outside} is outside" in out.err and row_path(ids["outside"]) == str(outside) and objects(bucket) == {}

        assert run("--clear-missing") == 0  # dry run
        out = capsys.readouterr().out
        assert "would clear 1 ElevenLabs rows (this machine's paths only)" in out and "add --confirm" in out
        assert "/Users/someone-else/voice-bench/data/recordings: 1" in out and "left alone" in out
        assert row_path(ids["mine"]) == mine_path and row_path(ids["foreign"]) == foreign_path

        assert run("--clear-missing", "--confirm") == 0
        assert row_path(ids["mine"]) == "" and row_path(ids["foreign"]) == foreign_path
        assert "cleared 1 ElevenLabs rows" in capsys.readouterr().out

        assert run("--clear-foreign") == 0  # dry run, with the summary
        out = capsys.readouterr().out
        assert "would clear 1 ElevenLabs rows (this machine's and other machines' paths)" in out
        assert "/Users/someone-else/voice-bench/data/recordings: 1" in out and row_path(ids["foreign"]) == foreign_path
        assert run("--clear-foreign", "--confirm") == 0
        assert row_path(ids["foreign"]) == "" and row_path(ids["outside"]) == str(outside)
    finally:
        for cid in ids.values():
            client.delete(f"/api/v1/calls/{cid}")
