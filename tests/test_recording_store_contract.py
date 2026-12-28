# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What every recording store does, run against the local folder, Google Cloud Storage (an in-memory stand-in for its
client) and S3 (boto3 against a real local HTTP server, tests/fake_s3.py), each bucket with and without the cache.
Then what is particular to S3: settings, signing, refusals, retries, streams and the startup check."""
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

import fake_s3
import pytest
from app.services import recording as recording_service
from app import raw_payloads, recording_store
from app.config import Settings, settings
from app.db import session_scope
from app.main import app
from app.models import RawPayload
from app.recording_store import S3Options, S3Store
from app.recordings import MAX_BYTES, RecordingError
from botocore.exceptions import ClientError
from conftest import sign_in
from fastapi.testclient import TestClient
from real_audio import mp3, wav
from test_recording_store import forget_cache, gcs, row_path

ROOT = Path(__file__).resolve().parents[1]
MP3 = mp3(frames=5520)  # ~2.3 MB
WAV = wav()
S3_SETTINGS = ("s3_endpoint_url", "s3_region", "s3_path_style", "s3_access_key_id", "s3_access_key_id_file",
               "s3_secret_access_key", "s3_secret_access_key_file")


@pytest.fixture(autouse=True)
def no_aws_on_this_machine(monkeypatch, tmp_path):
    """No key, profile, region or instance role of the machine running the tests, and no proxy in the way."""
    for name in list(os.environ):
        if name.startswith("AWS_") or name.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    for name in S3_SETTINGS:
        monkeypatch.setattr(settings, name, "")


@pytest.fixture
def server():
    with fake_s3.running() as s:
        yield s


def options(server, **change) -> S3Options:
    return S3Options(**{"endpoint_url": server.url, "access_key_id": fake_s3.KEY_ID, "secret_access_key": fake_s3.SECRET, **change})


def s3(server, cache_dir=None, prefix="recordings", **change) -> S3Store:
    cache = recording_store.DiskCache(cache_dir, 1 << 30) if cache_dir else None
    return S3Store("test-bucket", prefix, options=options(server, **change), cache=cache)


# the contract


@pytest.fixture(params=["local", "gcs", "gcs-cached", "s3", "s3-cached"])
def store(request, tmp_path):
    kind, _, cached = request.param.partition("-")
    cache_dir = tmp_path / "cache" if cached else None
    if kind == "local":
        yield recording_store.LocalStore(tmp_path / "recordings")
    elif kind == "gcs":
        yield gcs(cache_dir=cache_dir)
    else:
        with fake_s3.running() as s:
            yield s3(s, cache_dir)


def test_what_is_put_can_be_read_whole_in_ranges_and_as_a_stream(store):
    uri = store.put(7, 42, MP3)
    assert uri.rsplit("/", 1)[1].startswith("call-42-") and uri.endswith(".mp3") and recording_store.media_type(uri) == "audio/mpeg"
    assert store.owns(uri) and store.exists(uri) and store.size(uri) == len(MP3)
    n = len(MP3)
    for _ in range(2):  # the second time on this machine, and then as on another one
        assert store.get(uri) == MP3
        assert store.read_range(uri, 0, 3) == MP3[:3] and store.read_range(uri, 100, 50) == MP3[100:150]
        assert store.read_range(uri, n - 5, 100) == MP3[-5:]  # shorter at the end
        assert store.read_range(uri, n, 10) == b"" and store.read_range(uri, n + 500, 10) == b""  # past it
        assert b"".join(store.open(uri)) == MP3
        assert b"".join(store.open(uri, 100, 199)) == MP3[100:200] and b"".join(store.open(uri, 0, 0)) == MP3[:1]
        assert b"".join(store.open(uri, n - 50)) == MP3[-50:]
        if getattr(store, "cache", None) is not None:
            forget_cache(store)
    path = store.local_path(uri)
    has_file = isinstance(store, recording_store.LocalStore) or store.cache is not None
    assert (path is not None) == has_file and (path is None or path.read_bytes() == MP3)


def test_a_store_never_overwrites(store, monkeypatch):
    assert store.put(1, 5, WAV) != store.put(1, 5, WAV)
    monkeypatch.setattr(recording_store, "_name", lambda call_id, ext: f"call-{call_id}-same{ext}")
    first = store.put(1, 6, MP3)
    with pytest.raises(Exception):  # noqa: B017 - each client has its own error for it
        store.put(1, 6, MP3[: len(MP3) // 2])
    assert store.get(first) == MP3


def test_a_store_takes_only_audio_it_can_play(store):
    with pytest.raises(RecordingError, match="not a recording"):
        store.put(1, 1, b"<html>not audio</html>")
    with pytest.raises(RecordingError, match="80 MB"):
        store.put(1, 1, b"ID3" + bytes(MAX_BYTES))


def test_delete_and_missing_recordings(store):
    uri = store.put(1, 2, MP3)
    kept = store.put(1, 3, WAV)
    store.delete(uri)
    store.delete(uri)  # already gone: ignored
    assert not store.exists(uri) and store.size(uri) is None and store.get(kept) == WAV
    with pytest.raises(FileNotFoundError):
        store.get(uri)
    with pytest.raises(FileNotFoundError):
        store.read_range(uri, 0, 10)


def test_a_store_touches_only_its_own(store):
    uri = store.put(1, 2, MP3)
    others = ["", "relative/call-1.mp3", "/no/such/machine/recordings/call-1.mp3", "gs://other-bucket/recordings/p1/call-1.mp3",
              "s3://other-bucket/recordings/p1/call-1.mp3", "gs://test-bucket/elsewhere/call-1.mp3", "s3://test-bucket/elsewhere/call-1.mp3",
              "gs://test-bucket/recordings/", "s3://test-bucket/recordings/"]
    if isinstance(store, recording_store.BucketStore):  # the same bucket name in the other kind of store
        others.append(uri.replace("gs://", "s3://") if store.scheme == "gs" else uri.replace("s3://", "gs://"))
        assert uri.startswith(f"{store.scheme}://test-bucket/recordings/p1/")  # each project's under its own folder
    for other in others:
        assert not store.owns(other) and store.size(other) is None and not store.exists(other), other
        store.delete(other)
        with pytest.raises(FileNotFoundError):
            store.get(other)
    assert store.get(uri) == MP3


async def test_the_audio_checks_read_ranges_of_any_store(store, monkeypatch):
    monkeypatch.setattr(recording_store, "_store", store)
    good, tag_only = store.put(1, 1, MP3), store.put(1, 2, b"ID3\x04\x00\x00\x00\x00\x00\x23" + bytes(35))
    assert await recording_store.stored_problem(good) == "" and not await recording_store.stored_empty(good)
    assert await recording_store.stored_problem(tag_only) and await recording_store.stored_empty(tag_only)
    await recording_store.aremove(good)
    assert await recording_store.stored_problem(good) is None


# the calls API on S3


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"S3 recordings {secrets.token_hex(3)}")
        yield c


@pytest.mark.parametrize("cached", [True, False])
def test_the_calls_api_on_s3(client, server, monkeypatch, tmp_path, cached):
    store = s3(server, tmp_path / "cache" if cached else None)
    monkeypatch.setattr(recording_store, "_store", store)
    cid = client.post("/api/v1/calls/add", data={"external_id": f"s3-{cached}"}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
    uri, n, url = row_path(cid), len(MP3), f"/api/v1/calls/{cid}/recording"
    key = uri.removeprefix("s3://test-bucket/")
    assert server.objects == {key: {"data": MP3, "content_type": "audio/mpeg"}} and key.startswith("recordings/p")
    forget_cache(store)
    for header, status, want in (("bytes=0-99", 206, MP3[:100]), ("bytes=-50", 206, MP3[-50:]), (f"bytes={n}-", 416, None), ("", 200, MP3)):
        got = client.get(url, headers={"Range": header} if header else {})
        assert got.status_code == status and (want is None or got.content == want), header
        assert got.headers.get("content-range") == {"bytes=0-99": f"bytes 0-99/{n}", "bytes=-50": f"bytes {n - 50}-{n - 1}/{n}", "": None}.get(header, f"bytes */{n}")
    gets = [r for r in server.requests if r[0] == "GET"]
    assert gets == ([("GET", key, "")] if cached else [("GET", key, "bytes=0-99"), ("GET", key, f"bytes={n - 50}-{n - 1}"), ("GET", key, "")])

    assert client.post(url, files={"file": ("call.wav", WAV, "audio/wav")}).status_code == 200
    assert [o["data"] for o in server.objects.values()] == [WAV]  # replaced: the old object is gone
    assert client.delete(f"/api/v1/calls/{cid}").status_code == 200 and server.objects == {}


# S3: signing, addressing, credentials


def test_wrong_keys_and_a_wrong_region_are_refused_not_missing(server):
    uri = s3(server).put(1, 1, MP3)
    for bad in ({"secret_access_key": "wrong"}, {"access_key_id": "someone-else"}, {"region": "eu-west-1"}):
        with pytest.raises(ClientError):
            s3(server, **bad).get(uri)
        with pytest.raises(ClientError):  # never "missing", which would fetch the recording again and replace the row
            s3(server, **bad).size(uri)
    server.region = "eu-west-1"
    assert s3(server, region="eu-west-1").get(uri) == MP3


@pytest.mark.parametrize("variable", ["AWS_REGION", "AWS_DEFAULT_REGION"])
def test_the_standard_aws_chain_is_used_without_keys_here(server, monkeypatch, variable):
    """No S3_* setting at all: keys, region and even the address come from the environment, as in a pod."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", fake_s3.KEY_ID)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", fake_s3.SECRET)
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", server.url)
    monkeypatch.setenv(variable, "ap-south-1")
    server.region = "ap-south-1"
    store = S3Store("test-bucket")
    assert store.get(store.put(1, 1, MP3)) == MP3
    assert "x-amz-checksum-crc32" in server.headers_seen[0]  # on AWS boto3's own checksums stay on


def test_a_compatible_store_gets_no_newer_checksum_headers(server):
    s3(server).put(1, 1, MP3)
    assert not [h for h in server.headers_seen[0] if "checksum" in h or "trailer" in h] and "content-encoding" not in server.headers_seen[0]


@pytest.mark.parametrize(("change", "url"), [
    ({"endpoint_url": "https://minio.example.test:9000"}, "https://minio.example.test:9000/test-bucket/recordings/k"),
    ({"endpoint_url": "https://minio.example.test:9000", "path_style": False}, "https://test-bucket.minio.example.test:9000/recordings/k"),
    ({"endpoint_url": "", "region": "eu-west-1"}, "https://test-bucket.s3.eu-west-1.amazonaws.com/recordings/k"),
    ({"endpoint_url": "", "region": "eu-west-1", "path_style": True}, "https://s3.eu-west-1.amazonaws.com/test-bucket/recordings/k"),
])
def test_addressing(server, change, url):
    sent = []

    def stop(request, **_):  # before it leaves
        sent.append(request.url)
        raise InterruptedError

    store = s3(server, **change)
    store.client.meta.events.register("before-send.s3", stop)
    with pytest.raises(InterruptedError):
        store.size("s3://test-bucket/recordings/k")
    assert sent == [url]


# S3: writes and streams that go wrong


def test_an_upload_whose_answer_was_lost_is_not_an_error(server):
    server.lose_next_put_answer = True  # stored, answered 500; boto3 tries again and is told the object exists
    store = s3(server)
    uri = store.put(1, 1, MP3)
    assert store.get(uri) == MP3 and len(server.objects) == 1 and [r[0] for r in server.requests].count("PUT") == 2


def test_a_store_without_conditional_writes(server, monkeypatch):
    server.conditional_writes = False
    store = s3(server)
    monkeypatch.setattr(recording_store, "_name", lambda call_id, ext: f"call-{call_id}-same{ext}")
    uri = store.put(1, 1, MP3)
    assert store.get(uri) == MP3
    with pytest.raises(ClientError):
        store.put(1, 1, MP3[:5000])
    assert store.get(uri) == MP3


def test_a_refused_upload_leaves_nothing_in_the_cache(server, tmp_path):
    store = s3(server, tmp_path)
    server.fail = [("PUT", 403, "AccessDenied")]
    with pytest.raises(ClientError):
        store.put(1, 1, MP3)
    assert server.objects == {} and not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_a_stream_stops_when_the_listener_leaves(server):
    store = s3(server)
    uri = store.put(1, 1, MP3)
    server.stall_after = recording_store.CHUNK + 10
    stream = store.open(uri)
    assert next(stream) == MP3[:recording_store.CHUNK]
    stream.close()
    assert list(stream) == []


def test_a_silent_store_ends_the_stream(server, monkeypatch):
    monkeypatch.setattr(recording_store, "STREAM_TIMEOUT_S", 0.3)
    store = s3(server)
    uri = store.put(1, 1, MP3)
    server.stall_after = 10
    started = time.monotonic()
    with pytest.raises(Exception, match="(?i)sent nothing|timed out|timeout"):  # ours or boto3's read timeout, whichever is first
        list(store.open(uri))
    assert time.monotonic() - started < 3
    assert server.stalled.wait(5)  # the connection was closed, not left open


def test_a_stream_of_a_missing_object_says_so(server):
    with pytest.raises(FileNotFoundError):
        list(s3(server).open("s3://test-bucket/recordings/p1/call-1-gone.mp3"))


def test_a_half_download_is_never_cached(server, tmp_path, monkeypatch):
    monkeypatch.setattr(recording_store, "STREAM_TIMEOUT_S", 0.3)
    store = s3(server, tmp_path)
    uri = store.put(1, 1, MP3)
    forget_cache(store)
    server.stall_after = 1000
    with pytest.raises(Exception):  # noqa: B017 - boto3's read timeout
        store.get(uri)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]
    server.stall_after = None
    assert store.get(uri) == MP3


def test_one_client_is_made_however_many_ask_first(server, monkeypatch):
    store, made = s3(server), []
    connect = store._connect
    monkeypatch.setattr(store, "_connect", lambda **k: (made.append(1), time.sleep(0.05), connect(**k))[-1])
    threads = [threading.Thread(target=lambda: store.client) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert made == [1]


# settings


@pytest.mark.parametrize(("value", "want"), [
    ("", ("", "")), ("  ", ("", "")), ("my-bucket", ("gs", "my-bucket")), ("gs://my-bucket", ("gs", "my-bucket")), ("gs://my_bucket.example/", ("gs", "my_bucket.example")),
    (" s3://my-bucket ", ("s3", "my-bucket")),
])
def test_bucket_addresses(value, want):
    assert recording_store.bucket_address(value) == want


@pytest.mark.parametrize("value", ["s3://", "gs://", "s3://bucket/folder", "bucket/folder", "https://bucket.s3.amazonaws.com", "azure://bucket", "s3://user:hunter2@bucket", "S3 bucket"])
def test_a_bucket_that_is_none_stops_the_start_with_one_line(monkeypatch, value):
    monkeypatch.setattr(settings, "recordings_bucket", value)
    line = refused()
    assert "RECORDINGS_BUCKET" in line and "s3://name" in line and "hunter2" not in line


def refused() -> str:
    with pytest.raises(SystemExit) as exc:
        recording_store.check_startup()
    assert "\n" not in str(exc.value)
    return str(exc.value)


@pytest.fixture
def on_s3(monkeypatch, server):
    """The app's settings pointing at the test server; `on_s3(name=value)` changes some of them."""
    monkeypatch.setattr(recording_store, "_store", None)

    def change(**values):
        monkeypatch.setattr(recording_store, "_store", None)
        for name, value in values.items():
            monkeypatch.setattr(settings, name, value)

    change(recordings_bucket="s3://test-bucket", s3_endpoint_url=server.url, s3_access_key_id=fake_s3.KEY_ID, s3_secret_access_key=fake_s3.SECRET)
    return change


@pytest.mark.parametrize(("change", "words"), [
    ({"s3_endpoint_url": "minio:9000"}, "S3_ENDPOINT_URL must be"),
    ({"s3_endpoint_url": "https://admin:hunter2@minio.example.test"}, "S3_ENDPOINT_URL must be"),
    ({"s3_endpoint_url": "https://minio.example.test:port"}, "S3_ENDPOINT_URL must be"),
    ({"s3_region": "eu west"}, "S3_REGION"),
    ({"s3_path_style": "maybe"}, "S3_PATH_STYLE must be true or false"),
    ({"s3_secret_access_key": ""}, "S3_ACCESS_KEY_ID is set but S3_SECRET_ACCESS_KEY is not"),
    ({"s3_access_key_id": ""}, "S3_SECRET_ACCESS_KEY is set but S3_ACCESS_KEY_ID is not"),
    ({"s3_secret_access_key_file": "/some/file"}, "S3_SECRET_ACCESS_KEY and S3_SECRET_ACCESS_KEY_FILE are both set"),
    ({"s3_secret_access_key": "", "s3_secret_access_key_file": "/no/such/file"}, "S3_SECRET_ACCESS_KEY_FILE: cannot read the file it names (no such file"),
    ({"recordings_bucket": "test-bucket"}, "write s3://test-bucket"),
])
def test_a_wrong_setting_stops_the_start_with_one_line(on_s3, change, words):
    on_s3(**change)
    line = refused()
    assert words in line and "hunter2" not in line and fake_s3.SECRET not in line


def test_keys_from_files(on_s3, tmp_path):
    (tmp_path / "id").write_text(fake_s3.KEY_ID + "\n")
    (tmp_path / "secret").write_text(fake_s3.SECRET + "\n")
    on_s3(s3_access_key_id="", s3_secret_access_key="", s3_access_key_id_file=str(tmp_path / "id"), s3_secret_access_key_file=str(tmp_path / "secret"))
    recording_store.check_startup()
    assert fake_s3.SECRET not in repr(recording_store.s3_options()) and fake_s3.KEY_ID not in repr(recording_store.s3_options())
    (tmp_path / "secret").write_text("\n")
    assert "S3_SECRET_ACCESS_KEY_FILE: " in (line := refused()) and "is empty" in line


def test_the_startup_check_lists_the_bucket(on_s3, server, caplog):
    recording_store.check_startup()
    assert server.requests == [("GET", "", "")] and isinstance(recording_store.get_store(), S3Store)

    for change, code in (({"s3_secret_access_key": "wrong-secret"}, "SignatureDoesNotMatch"), ({"s3_access_key_id": "wrong-id"}, "InvalidAccessKeyId"),
                         ({"recordings_bucket": "s3://no-such-bucket"}, "NoSuchBucket"), ({"s3_region": "eu-west-1"}, "AuthorizationHeaderMalformed")):
        on_s3(**{"s3_secret_access_key": fake_s3.SECRET, "s3_access_key_id": fake_s3.KEY_ID, "recordings_bucket": "s3://test-bucket", **change})
        line = refused()
        assert code in line and "s3:ListBucket" in line and "wrong-secret" not in line and "wrong-id" not in line


def test_the_startup_check_without_any_credentials(on_s3):
    on_s3(s3_access_key_id="", s3_secret_access_key="")
    assert "no S3 credentials were found: set S3_ACCESS_KEY_ID" in refused()


def test_a_store_that_is_only_down_does_not_stop_the_start(on_s3, server, caplog):
    server.fail = [("GET", 503, "SlowDown")]
    with caplog.at_level("WARNING", logger="app.recording_store"):
        recording_store.check_startup()
        assert "could not reach s3://test-bucket" in caplog.text and "starting anyway" in caplog.text
        caplog.clear()
        on_s3(s3_endpoint_url="http://127.0.0.1:1")
        recording_store.check_startup()
        assert "starting anyway" in caplog.text


def test_a_gcs_key_file_that_cannot_be_used(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "recordings_bucket", "gs://test-bucket")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "missing.json"))
    assert "GOOGLE_APPLICATION_CREDENTIALS cannot be used" in refused()
    (tmp_path / "broken.json").write_text("{not json")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "broken.json"))
    assert "GOOGLE_APPLICATION_CREDENTIALS cannot be used" in refused()


def test_blank_settings_are_unset(monkeypatch):
    for name in ("RECORDINGS_BUCKET", "RECORDINGS_PREFIX", "RECORDINGS_CACHE_DIR", "RECORDINGS_CACHE_MAX_MB", *(n.upper() for n in S3_SETTINGS)):
        monkeypatch.setenv(name, "")
    s = Settings(_env_file=None)
    assert s.recordings_prefix == "recordings" and s.recordings_cache_max_mb == 2048 and s.recordings_bucket == ""
    monkeypatch.setenv("RECORDINGS_CACHE_MAX_MB", "lots")
    with pytest.raises(SystemExit, match="^voice-bench: refusing to start: RECORDINGS_CACHE_MAX_MB must be"):
        Settings(_env_file=None)


def test_the_app_itself_stops_with_one_line(tmp_path):
    env = {**os.environ, "DATA_DIR": str(tmp_path), "RECORDINGS_BUCKET": "s3://b1b", "S3_ACCESS_KEY_ID": "only-this"}
    out = subprocess.run([sys.executable, "-c", "import app.main"], cwd=ROOT / "backend", capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 1 and out.stderr.strip().splitlines()[-1].startswith("voice-bench: refusing to start: S3_ACCESS_KEY_ID is set but")
    assert "Traceback" not in out.stderr


def test_boto3_is_loaded_only_for_s3():
    code = "import sys, app.recording_store as r; r.check_startup(); print('boto3' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "backend", capture_output=True, text=True, timeout=120, env={**os.environ, "RECORDINGS_BUCKET": ""})
    assert out.stdout.strip() == "False", out.stderr[-500:]


# changing the store later


@pytest.mark.parametrize(("now", "row"), [
    ("s3://test-bucket", "gs://old-bucket/recordings/p1/call-1-abcd1234.mp3"),
    ("gs://test-bucket", "s3://test-bucket/recordings/p1/call-1-abcd1234.mp3"),
    ("", "s3://old-bucket/recordings/p1/call-1-abcd1234.mp3"),
])
def test_recordings_of_the_old_store_are_left_alone(client, monkeypatch, server, now, row):
    """After a change of store the old rows keep their address: playing one is a 409 that says why, and neither the row
    nor the old object is touched, so setting the old store again brings them back."""
    monkeypatch.setattr(settings, "recordings_bucket", now)
    store = s3(server) if now.startswith("s3") else gcs() if now else recording_store.LocalStore(settings.recordings_dir)
    monkeypatch.setattr(recording_store, "_store", store)
    from test_recording_store import _platform_row

    cid, fetched = _platform_row(client, f"moved-{secrets.token_hex(3)}", row, monkeypatch)
    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 409 and "RECORDINGS_BUCKET" in got.json()["detail"]
    assert not now or "/".join(row.split("/")[:3]) in got.json()["detail"] and now in got.json()["detail"]
    assert row_path(cid) == row and fetched == [] and server.requests == []
    assert recording_service._kept_elsewhere(row)
    client.delete(f"/api/v1/calls/{cid}")


def test_local_recordings_still_play_after_moving_to_s3(client, monkeypatch, server):
    path = recording_store.LocalStore(settings.recordings_dir).put(1, 1, MP3)
    monkeypatch.setattr(recording_store, "_store", s3(server))
    from test_recording_store import _platform_row

    cid, fetched = _platform_row(client, f"local-{secrets.token_hex(3)}", path, monkeypatch)
    assert client.get(f"/api/v1/calls/{cid}/recording").content == MP3 and fetched == [] and server.requests == []
    client.delete(f"/api/v1/calls/{cid}")
    assert not Path(path).exists()


def test_the_migration_script_moves_local_files_to_s3_and_skips_bucket_rows(client, monkeypatch, server, capsys):
    from test_recording_store import _migrate, _platform_row

    path = recording_store.LocalStore(settings.recordings_dir).put(1, 1, MP3)
    old = "s3://old-bucket/recordings/p1/call-1-abcd1234.mp3"
    here, _ = _platform_row(client, "s3-mig-here", path, monkeypatch)
    there, _ = _platform_row(client, "s3-mig-there", old, monkeypatch)
    run = _migrate(client, monkeypatch)
    monkeypatch.setattr(settings, "recordings_bucket", "s3://test-bucket")
    monkeypatch.setattr(recording_store, "_store", s3(server))
    try:
        assert run("--apply") == 0 and "-> s3://test-bucket/recordings" in capsys.readouterr().out
        assert row_path(here).startswith("s3://test-bucket/recordings/") and [o["data"] for o in server.objects.values()] == [MP3]
        assert run("--clear-foreign", "--confirm") == 0 and row_path(there) == old  # a bucket row is no lost local file
    finally:
        Path(path).unlink(missing_ok=True)
        for cid in (here, there):
            client.delete(f"/api/v1/calls/{cid}")


# the self-host bundle


def test_the_bundle_passes_every_storage_setting_on():
    """compose.yaml hands each one to the backend as .env gives it (never forced), and .env.example explains it."""
    import yaml

    compose, example = (next(p for p in (ROOT / "selfhost" / name, ROOT / name) if p.is_file()).read_text() for name in ("compose.yaml", ".env.example"))
    given = yaml.safe_load(compose)["services"]["backend"]["environment"]
    for name in ("RECORDINGS_BUCKET", "RECORDINGS_PREFIX", "RECORDINGS_CACHE_MAX_MB", "GOOGLE_APPLICATION_CREDENTIALS", *(n.upper() for n in S3_SETTINGS)):
        assert given[name] == f"${{{name}:-}}" and f"\n{name}=\n" in example, name


def test_the_s3_keys_are_masked_in_an_errors_text():
    options = recording_store.S3Options(access_key_id="AKIDHUNTER1", secret_access_key="hunter2/secret")
    said = recording_store._reason(RuntimeError("refused AKIDHUNTER1 with hunter2/secret here\nmore"), options)
    assert said == "refused *** with *** here"


# saved provider payloads (raw_payloads.py) go to the same bucket


def test_write_replaces_what_is_there(store):
    uri = f"{store.scheme}://{store.bucket_name}/{store.prefix}/p1/x.gz" if isinstance(store, recording_store.BucketStore) else str(store.root / "p1" / "x.gz")
    store.write(uri, b"one", 5)
    store.write(uri, b"two", 5)
    assert store.get(uri) == b"two"
    with pytest.raises(FileNotFoundError):
        store.write("s3://another-bucket/x.gz" if "://" in uri else "/elsewhere/x.gz", b"no", 5)


def test_a_payload_is_saved_in_an_s3_bucket_and_removed_with_its_conversation(server, monkeypatch):
    monkeypatch.setattr(settings, "recordings_bucket", "s3://test-bucket")
    monkeypatch.setattr(settings, "s3_endpoint_url", server.url)
    monkeypatch.setattr(settings, "s3_access_key_id", fake_s3.KEY_ID)
    monkeypatch.setattr(settings, "s3_secret_access_key", fake_s3.SECRET)
    monkeypatch.setattr(recording_store, "_store", None)
    monkeypatch.setattr(raw_payloads, "_stores", {})
    monkeypatch.setattr(raw_payloads, "_down_until", 0.0)
    with TestClient(app) as client:
        sign_in(client, f"Raw S3 {secrets.token_hex(3)}")
        ref = f"s3-{secrets.token_hex(4)}"
        made = client.post("/observability/v1/observe", json={"call_id": ref, "transcript_json": [{"role": "agent", "content": "Hi"}]})
        assert made.status_code == 201, made.text
        with session_scope() as db:
            saved = db.query(RawPayload).filter(RawPayload.refs.contains([ref])).one()
        assert saved.uri.startswith("s3://test-bucket/raw/p") and ref.encode() in raw_payloads.load(saved)
        assert client.delete(f"/api/v1/calls/{made.json()['id']}").status_code == 200
        with pytest.raises(FileNotFoundError):
            raw_payloads.load(saved)
    monkeypatch.setattr(recording_store, "_store", None)
