# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Where call recordings are kept: a bucket (Google Cloud Storage, S3 or an S3-compatible store), or a folder here.

`call_logs.recording_path` holds what `put` returned: `gs://bucket/key` or `s3://bucket/key` when `RECORDINGS_BUCKET`
is set, else an absolute path under `data/recordings/`. Every store answers the same calls; the bucket clients are
synchronous, so the async helpers run them in a thread. With a bucket, a per-machine read-through `DiskCache` keeps
whole copies of the objects this machine wrote or read, so playback and transcription read a local file. A bucket row
this server does not own (`elsewhere`) is never fetched again or rewritten.
"""
from __future__ import annotations

import asyncio
import logging
import os
import queue
import re
import threading
import time
import uuid
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Iterator, Optional, Protocol
from urllib.parse import urlsplit

from .config import settings
from .recordings import MAX_BYTES, MEDIA_TYPES, MIN_AUDIO_BYTES, SCAN_BYTES, RecordingError, _id3_end, problem_at, sniff
from .secret_files import from_file

if TYPE_CHECKING:
    from google.cloud.storage import Bucket, Client

log = logging.getLogger(__name__)

CHUNK = 1024 * 1024
BUCKET_SCHEMES = ("gs", "s3")


class ConfigError(RuntimeError):
    """A storage setting that cannot be used: one line that names it and the fix, never its value when that is secret."""


def in_bucket(uri: str) -> bool:
    """A recording kept in a bucket (any bucket, ours or not), rather than a path on some machine."""
    return uri.startswith(tuple(f"{scheme}://" for scheme in BUCKET_SCHEMES))


def bucket_address(value: str) -> tuple[str, str]:
    """RECORDINGS_BUCKET as (scheme, bucket name): `gs://name` or a bare name is Google Cloud Storage, `s3://name` is S3
    or a compatible store. ("", "") when it is unset."""
    value = value.strip()
    if not value:
        return "", ""
    scheme, sep, name = value.partition("://")
    if not sep:
        scheme, name = "gs", value
    name = name.removesuffix("/")
    if scheme not in BUCKET_SCHEMES or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,220}[A-Za-z0-9]", name):
        raise ConfigError("RECORDINGS_BUCKET is not a bucket: use gs://name or a bare name for Google Cloud Storage, or "
                          "s3://name for S3 and compatible stores (a folder inside it goes in RECORDINGS_PREFIX)")
    return scheme, name


def adc_hint() -> str:
    """The command that gives this machine Application Default Credentials, impersonating GCS_SERVICE_ACCOUNT when
    one is configured."""
    sa = (settings.gcs_service_account or "").strip()
    return "gcloud auth application-default login" + (f" --impersonate-service-account={sa}" if sa else "")


class RecordingStore(Protocol):
    def put(self, project_id: int, call_id: int, data: bytes) -> str: ...
    def get(self, uri: str) -> bytes: ...
    def open(self, uri: str, start: int = 0, end: Optional[int] = None) -> Iterator[bytes]: ...
    def read_range(self, uri: str, offset: int, n: int) -> bytes: ...
    def local_path(self, uri: str) -> Optional[Path]: ...
    def size(self, uri: str) -> Optional[int]: ...
    def exists(self, uri: str) -> bool: ...
    def delete(self, uri: str) -> None: ...
    def owns(self, uri: str) -> bool: ...


def check(data: bytes) -> str:
    """The file extension for this audio, or RecordingError when it is too big or not audio we can play."""
    if len(data) > MAX_BYTES:
        raise RecordingError(f"The recording is larger than {MAX_BYTES // (1024 * 1024)} MB")
    ext = sniff(data)
    if not ext:
        raise RecordingError("This file is not a recording we can play (WAV, MP3, OGG, FLAC, M4A or WebM)")
    return ext


def media_type(uri: str) -> str:
    return MEDIA_TYPES.get(os.path.splitext(uri)[1].lower(), "application/octet-stream")


def _name(call_id: int, ext: str) -> str:
    return f"call-{call_id}-{uuid.uuid4().hex[:8]}{ext}"


class LocalStore:
    """Files under one folder (`data/recordings/`). The path stored is absolute, as before."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def owns(self, uri: str) -> bool:
        if not uri or in_bucket(uri) or not os.path.isabs(uri):
            return False
        return Path(uri).resolve().is_relative_to(self.root.resolve())

    def put(self, project_id: int, call_id: int, data: bytes) -> str:
        ext = check(data)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / _name(call_id, ext)
        with open(path, "xb") as f:
            f.write(data)
        return str(path)

    def write(self, uri: str, data: bytes, timeout: float = 0) -> None:
        """Write `data` at `uri`, which must be inside this folder, over what is there. Not audio: nothing is checked."""
        path = self._path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def _path(self, uri: str) -> Path:
        if not self.owns(uri):
            raise FileNotFoundError(uri)
        return Path(uri)

    def get(self, uri: str) -> bytes:
        return self._path(uri).read_bytes()

    def open(self, uri: str, start: int = 0, end: Optional[int] = None) -> Iterator[bytes]:
        return _read_file(self._path(uri), start, end)

    def read_range(self, uri: str, offset: int, n: int) -> bytes:
        with open(self._path(uri), "rb") as f:
            f.seek(offset)
            return f.read(n)

    def local_path(self, uri: str) -> Optional[Path]:
        path = self._path(uri)
        if not path.is_file():
            raise FileNotFoundError(uri)
        return path

    def size(self, uri: str) -> Optional[int]:
        try:
            return self._path(uri).stat().st_size
        except OSError:
            return None

    def exists(self, uri: str) -> bool:
        return self.size(uri) is not None

    def delete(self, uri: str) -> None:
        if self.owns(uri):
            Path(uri).unlink(missing_ok=True)


class Downloadable(Protocol):
    """One object of a bucket, written to a file object in one request (google.cloud.storage.Blob has this shape)."""

    def download_to_file(self, file_obj: Any, *, start: Optional[int] = None, end: Optional[int] = None) -> None: ...


class BucketStore:
    """Objects in one bucket under `{prefix}/p{project}/call-{id}-{uuid8}{ext}`. What GCS and S3 share; each says how to
    write, read, measure and remove one key. A missing object is FileNotFoundError from `_download` and `_read`.

    With a `cache`, `put` also writes the bytes there, and every read goes through it: a cached copy is used as is
    (keys are unique per write, so it is never stale), a missing one is downloaded whole in one request first.
    Without one, reads go to the bucket each time (`open` streams one ranged download)."""

    scheme = ""

    def __init__(self, bucket: str, prefix: str = "recordings", cache: Optional["DiskCache"] = None):
        self.bucket_name = bucket
        self.prefix = prefix.strip("/")
        self.cache = cache

    # one key, in the bucket
    def _upload(self, key: str, data: bytes, content_type: str) -> None:
        """Write a new object; an existing one is never overwritten (an error)."""
        raise NotImplementedError

    def _overwrite(self, key: str, data: bytes, content_type: str, timeout: int) -> None:
        """Write over what is there, with one attempt and `timeout` seconds."""
        raise NotImplementedError

    def _source(self, key: str) -> Downloadable:
        raise NotImplementedError

    def _download(self, key: str, f: BinaryIO) -> None:
        raise NotImplementedError

    def _read(self, key: str, start: int = 0, end: Optional[int] = None) -> bytes:
        """Bytes `start`..`end` (inclusive; None: to the end); b"" when the object ends before `start`."""
        raise NotImplementedError

    def _length(self, key: str) -> Optional[int]:
        raise NotImplementedError

    def _remove(self, key: str) -> None:
        """A missing object is ignored."""
        raise NotImplementedError

    def ping(self) -> None:
        """One list call: the credentials work and may read the bucket."""
        raise NotImplementedError

    def keys(self, start: str) -> list[str]:
        """The keys that begin with `start`."""
        raise NotImplementedError

    def _key(self, uri: str) -> str:
        if not self.owns(uri):
            raise FileNotFoundError(uri)
        return uri[len(f"{self.scheme}://{self.bucket_name}/"):]

    def owns(self, uri: str) -> bool:
        head = f"{self.scheme}://{self.bucket_name}/" + (f"{self.prefix}/" if self.prefix else "")
        return bool(uri) and uri.startswith(head) and len(uri) > len(head)

    def put(self, project_id: int, call_id: int, data: bytes) -> str:
        ext = check(data)
        key = "/".join(x for x in (self.prefix, f"p{project_id}", _name(call_id, ext)) if x)
        self._upload(key, data, MEDIA_TYPES[ext])
        if self.cache is not None:
            try:
                self.cache.write(key, data)
            except OSError as exc:  # the bucket has it; this machine reads it back on first play
                log.warning("could not cache recording %s: %s", key, exc)
        return f"{self.scheme}://{self.bucket_name}/{key}"

    def write(self, uri: str, data: bytes, timeout: int = 5) -> None:
        """Write `data` at `uri`, which must be under this prefix, over what is there, with one attempt and `timeout`
        seconds. Not audio: nothing is checked and nothing is cached."""
        self._overwrite(self._key(uri), data, "application/gzip", timeout)

    def local_path(self, uri: str) -> Optional[Path]:
        """The cached copy, downloaded first when this machine has none. None without a cache;
        FileNotFoundError when the object is gone."""
        return None if self.cache is None else self._cached(self.cache, self._key(uri))

    def _cached(self, cache: "DiskCache", key: str) -> Path:
        def download(target: Path) -> None:
            with open(target, "wb") as f:
                self._download(key, f)

        return cache.fill(key, download)

    def get(self, uri: str) -> bytes:
        key = self._key(uri)
        return self._read(key) if self.cache is None else self._cached(self.cache, key).read_bytes()

    def open(self, uri: str, start: int = 0, end: Optional[int] = None) -> Iterator[bytes]:
        """Bytes `start`..`end` (inclusive; None: to the end): from the cached copy, else one streamed download."""
        key = self._key(uri)
        if self.cache is not None:
            return _read_file(self._cached(self.cache, key), start, end)
        return _stream_download(self._source(key), start, end)

    def read_range(self, uri: str, offset: int, n: int) -> bytes:
        """`n` bytes from `offset`: from the cached copy when this machine has one, else one ranged download that
        is not cached (checking a recording must not pull every object onto this machine)."""
        key = self._key(uri)
        if self.cache is not None and (hit := self.cache.hit(key)) is not None:
            with open(hit, "rb") as f:
                f.seek(offset)
                return f.read(n)
        return self._read(key, offset, offset + n - 1)

    def size(self, uri: str) -> Optional[int]:
        if not self.owns(uri):
            return None
        key = self._key(uri)
        if self.cache is not None and (hit := self.cache.hit(key)) is not None:
            return hit.stat().st_size
        return self._length(key)

    def exists(self, uri: str) -> bool:
        return self.size(uri) is not None

    def delete(self, uri: str) -> None:
        if not self.owns(uri):
            return
        key = self._key(uri)
        try:
            self._remove(key)
        finally:
            if self.cache is not None:
                self.cache.discard(key)


class GcsStore(BucketStore):
    """A Google Cloud Storage bucket, with Application Default Credentials. `client` is a google.cloud.storage.Client,
    or a stand-in in tests."""

    scheme = "gs"

    def __init__(self, bucket: str, prefix: str = "recordings", client: Optional[Client] = None, cache: Optional["DiskCache"] = None):
        super().__init__(bucket, prefix, cache)
        self._client = client

    @property
    def client(self) -> Client:
        if self._client is None:
            from google.cloud import storage

            try:
                self._client = storage.Client()
            except OSError:  # credentials that name no project (workload identity federation); objects need none
                self._client = storage.Client(project=None)
        return self._client

    def _bucket(self) -> Bucket:
        return self.client.bucket(self.bucket_name)

    def _upload(self, key: str, data: bytes, content_type: str) -> None:
        self._bucket().blob(key).upload_from_string(data, content_type=content_type, if_generation_match=0)

    def _overwrite(self, key: str, data: bytes, content_type: str, timeout: int) -> None:
        self._bucket().blob(key).upload_from_string(data, content_type=content_type, timeout=timeout, retry=None)  # pyright: ignore[reportArgumentType]

    def _source(self, key: str) -> Downloadable:
        return self._bucket().blob(key)

    def _download(self, key: str, f: BinaryIO) -> None:
        from google.api_core.exceptions import NotFound

        try:
            self._bucket().blob(key).download_to_file(f)  # one request, checksum-verified
        except NotFound as exc:
            raise FileNotFoundError(key) from exc

    def _read(self, key: str, start: int = 0, end: Optional[int] = None) -> bytes:
        from google.api_core.exceptions import NotFound, RequestRangeNotSatisfiable

        blob = self._bucket().blob(key)
        try:
            return blob.download_as_bytes() if start == 0 and end is None else blob.download_as_bytes(start=start, end=end)
        except NotFound as exc:
            raise FileNotFoundError(key) from exc
        except RequestRangeNotSatisfiable:
            return b""

    def _length(self, key: str) -> Optional[int]:
        blob = self._bucket().get_blob(key)
        return None if blob is None else int(blob.size or 0)

    def _remove(self, key: str) -> None:
        from google.api_core.exceptions import NotFound

        try:
            self._bucket().blob(key).delete()
        except NotFound:
            pass

    def ping(self) -> None:
        """roles/storage.objectUser allows it."""
        list(self.client.list_blobs(self.bucket_name, prefix=self.prefix, max_results=1, timeout=10, retry=None))

    def keys(self, start: str) -> list[str]:
        return [b.name for b in self.client.list_blobs(self.bucket_name, prefix=start, timeout=30)]


@dataclass(frozen=True)
class S3Options:
    """How to reach an S3 store. Without keys, the standard AWS credential chain is used (environment, pod or instance
    role)."""

    endpoint_url: str = ""  # empty: AWS
    region: str = ""
    path_style: Optional[bool] = None  # None: on with an endpoint_url, else boto3 decides
    access_key_id: str = field(default="", repr=False)
    secret_access_key: str = field(default="", repr=False)


def _s3_status(exc: Any) -> tuple[int, str]:
    """(HTTP status, S3 error code) of a botocore ClientError."""
    return int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)), str(exc.response.get("Error", {}).get("Code", ""))


class S3Store(BucketStore):
    """An S3 bucket, or one in a store that speaks S3 (MinIO, Ceph, R2)."""

    scheme = "s3"

    def __init__(self, bucket: str, prefix: str = "recordings", options: S3Options = S3Options(), cache: Optional["DiskCache"] = None):
        super().__init__(bucket, prefix, cache)
        self.options = options
        self._client: Any = None
        self._once: dict[int, Any] = {}  # timeout -> a client that tries once
        self._lock = threading.Lock()

    def _connect(self, **config: Any) -> Any:
        import boto3
        from botocore.config import Config

        o = self.options
        custom = bool(o.endpoint_url)
        path_style = custom if o.path_style is None else o.path_style
        if custom:  # the newer checksum headers are refused by many compatible stores; the signature covers the body
            config |= {"request_checksum_calculation": "when_required", "response_checksum_validation": "when_required"}
        # AWS_REGION is what EKS and Lambda set, and boto3 reads only AWS_DEFAULT_REGION
        session = boto3.Session(aws_access_key_id=o.access_key_id or None, aws_secret_access_key=o.secret_access_key or None,
                                region_name=o.region or os.environ.get("AWS_REGION") or None)
        return session.client(
            "s3", endpoint_url=o.endpoint_url or None, region_name=session.region_name or "us-east-1",
            config=Config(s3={"addressing_style": "path" if path_style else "auto" if o.path_style is None else "virtual"}, **config))

    @property
    def client(self) -> Any:
        with self._lock:  # making a client is not thread-safe; using one is
            if self._client is None:
                self._client = self._connect(connect_timeout=10, read_timeout=STREAM_TIMEOUT_S, max_pool_connections=32,
                                             retries={"total_max_attempts": 3, "mode": "standard"})
            return self._client

    def _upload(self, key: str, data: bytes, content_type: str) -> None:
        from botocore.exceptions import ClientError

        args = {"Bucket": self.bucket_name, "Key": key, "Body": data, "ContentType": content_type}
        try:
            self.client.put_object(**args, IfNoneMatch="*")
        except ClientError as exc:
            status, code = _s3_status(exc)
            if status == 412:  # exists: ours when an attempt was stored but its answer was lost, and boto3 tried again
                if self._read(key) != data:
                    raise
            elif status == 501 or code == "NotImplemented":  # a store without conditional writes: look first
                if self._length(key) is not None:
                    raise
                self.client.put_object(**args)
            else:
                raise

    def _overwrite(self, key: str, data: bytes, content_type: str, timeout: int) -> None:
        with self._lock:
            if timeout not in self._once:
                self._once[timeout] = self._connect(connect_timeout=timeout, read_timeout=timeout, retries={"total_max_attempts": 1})
            client = self._once[timeout]
        client.put_object(Bucket=self.bucket_name, Key=key, Body=data, ContentType=content_type)

    def _body(self, key: str, start: Optional[int], end: Optional[int]) -> Any:
        from botocore.exceptions import ClientError

        span = {} if not start and end is None else {"Range": f"bytes={start or 0}-{'' if end is None else end}"}
        try:
            return self.client.get_object(Bucket=self.bucket_name, Key=key, **span)["Body"]
        except ClientError as exc:
            if _s3_status(exc)[0] == 404:
                raise FileNotFoundError(key) from exc
            raise

    def _source(self, key: str) -> Downloadable:
        return _S3Object(self, key)

    def _download(self, key: str, f: BinaryIO) -> None:
        _S3Object(self, key).download_to_file(f)

    def _read(self, key: str, start: int = 0, end: Optional[int] = None) -> bytes:
        from botocore.exceptions import ClientError

        try:
            with closing(self._body(key, start, end)) as body:
                return body.read()
        except ClientError as exc:
            if _s3_status(exc)[0] == 416:
                return b""
            raise

    def _length(self, key: str) -> Optional[int]:
        from botocore.exceptions import ClientError

        try:
            return int(self.client.head_object(Bucket=self.bucket_name, Key=key)["ContentLength"])
        except ClientError as exc:
            if _s3_status(exc)[0] == 404:
                return None
            raise

    def _remove(self, key: str) -> None:
        from botocore.exceptions import ClientError

        try:
            self.client.delete_object(Bucket=self.bucket_name, Key=key)
        except ClientError as exc:  # S3 answers 204 for a missing object; some compatible stores 404
            if _s3_status(exc)[0] != 404:
                raise

    def ping(self) -> None:
        """Needs s3:ListBucket, without which S3 also answers 403 instead of 404 for a missing object."""
        client = self._connect(connect_timeout=5, read_timeout=10, retries={"total_max_attempts": 1})
        client.list_objects_v2(Bucket=self.bucket_name, Prefix=f"{self.prefix}/" if self.prefix else "", MaxKeys=1)

    def keys(self, start: str) -> list[str]:
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket_name, Prefix=start)
        return [o["Key"] for page in pages for o in page.get("Contents", [])]


class _S3Object:
    def __init__(self, store: S3Store, key: str):
        self.store, self.key = store, key

    def download_to_file(self, file_obj: Any, start: Optional[int] = None, end: Optional[int] = None) -> None:
        with closing(self.store._body(self.key, start, end)) as body:
            while chunk := body.read(CHUNK):
                file_obj.write(chunk)


def _secret_setting(name: str) -> str:
    value, problem = from_file(name.upper(), getattr(settings, name).strip(), getattr(settings, f"{name}_file"))
    if problem:
        raise ConfigError(problem)
    return value


def s3_options() -> S3Options:
    """The S3_* settings, or ConfigError naming each one that cannot be used."""
    problems: list[str] = []
    endpoint = settings.s3_endpoint_url.strip().rstrip("/")
    if endpoint:
        try:
            parts = urlsplit(endpoint)
            ok = parts.scheme in ("http", "https") and bool(parts.hostname) and (parts.port is None or parts.port > 0)
        except ValueError:
            ok = False
        else:
            ok = ok and not (parts.username or parts.password or parts.query or parts.fragment)
        if not ok:  # the value is not repeated: it may hold a password
            problems.append("S3_ENDPOINT_URL must be the store's address, such as https://minio.example.com:9000, without a "
                            "user name, password or query (keys go in S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY)")
    region = settings.s3_region.strip()
    if region and not re.fullmatch(r"[A-Za-z0-9-]+", region):
        problems.append("S3_REGION is not a region name: use one such as eu-west-1, or leave it empty")
    word = settings.s3_path_style.strip().lower()
    if word not in ("", "1", "true", "yes", "on", "0", "false", "no", "off"):
        problems.append("S3_PATH_STYLE must be true or false (empty: true with S3_ENDPOINT_URL)")
    pair = []
    for name in ("s3_access_key_id", "s3_secret_access_key"):
        try:
            pair.append(_secret_setting(name))
        except ConfigError as exc:
            problems.append(str(exc))
    key, secret = pair if len(pair) == 2 else ("", "")
    if bool(key) != bool(secret):
        have, need = ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY") if key else ("S3_SECRET_ACCESS_KEY", "S3_ACCESS_KEY_ID")
        problems.append(f"{have} is set but {need} is not: set both, or neither to use the machine's or pod's own role")
    if problems:
        raise ConfigError("; ".join(problems))
    return S3Options(endpoint, region, None if not word else word in ("1", "true", "yes", "on"), key, secret)


def _read_file(path: Path, start: int = 0, end: Optional[int] = None) -> Iterator[bytes]:
    with open(path, "rb") as f:
        f.seek(start)
        left = None if end is None else end - start + 1
        while left is None or left > 0:
            chunk = f.read(CHUNK if left is None else min(CHUNK, left))
            if not chunk:
                return
            if left is not None:
                left -= len(chunk)
            yield chunk


_DONE = object()
STREAM_TIMEOUT_S = 60.0  # no bytes from the bucket for this long ends the stream with TimeoutError


def _stream_download(blob: Downloadable, start: int = 0, end: Optional[int] = None) -> "_Download":
    return _Download(blob, start, end)


class _Download:
    """One download request (`start`..`end` inclusive), handed on as it arrives. The client writes to a file object,
    so a thread writes into a small queue that this iterator drains. `close()` (from any thread: the client went
    away) or STREAM_TIMEOUT_S without a byte stops it; the thread then ends at its next write."""

    def __init__(self, blob: Downloadable, start: int = 0, end: Optional[int] = None):
        self.chunks: queue.Queue = queue.Queue(maxsize=32)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(blob, start, end), name="bucket-stream", daemon=True)
        self.thread.start()

    def _put(self, item: object) -> None:
        while not self.stop.is_set():
            try:
                self.chunks.put(item, timeout=0.5)
                return
            except queue.Full:
                continue
        raise _Stopped

    def _run(self, blob: Downloadable, start: int, end: Optional[int]) -> None:
        put = self._put

        class Writer:
            def write(self, data: bytes) -> int:
                put(bytes(data))
                return len(data)

            def flush(self) -> None:
                pass

        try:
            blob.download_to_file(Writer(), start=None if start == 0 and end is None else start, end=end)
            put(_DONE)
        except _Stopped:
            pass
        except BaseException as exc:  # noqa: BLE001 - handed to the reader
            try:
                put(exc)
            except _Stopped:
                pass

    def __iter__(self) -> "_Download":
        return self

    def __next__(self) -> bytes:
        deadline = time.monotonic() + STREAM_TIMEOUT_S
        while not self.stop.is_set():
            try:
                item = self.chunks.get(timeout=max(0.0, min(0.5, deadline - time.monotonic())))
            except queue.Empty:
                if time.monotonic() >= deadline:
                    self.close()
                    raise TimeoutError(f"the bucket sent nothing for {STREAM_TIMEOUT_S:g} s") from None
                continue
            if item is _DONE:
                break
            if isinstance(item, BaseException):
                self.close()
                raise item
            return item
        self.close()
        raise StopIteration

    def close(self) -> None:
        self.stop.set()

    def __del__(self) -> None:
        self.stop.set()


class _Stopped(Exception):
    pass


class DiskCache:
    """Whole copies of bucket objects on this machine, at `root/<object key>`. Safe to delete at any time.

    Objects are never rewritten under the same key, so a file that exists (and is not empty) is the object. A miss
    downloads into a unique temporary file next to the target and renames it into place, so a reader never sees
    half a file and two downloads of one key cannot corrupt it; a per-key lock keeps them to one. Reads touch the
    file's mtime; when the folder grows past `max_bytes`, the least recently used files go until it is under 90%,
    except files touched in the last minute (possibly being served)."""

    RECENT_S = 60.0
    LOW_WATER = 0.9

    def __init__(self, root: Path, max_bytes: int):
        self.root = Path(root)
        self.max_bytes = max_bytes
        self._locks = [threading.Lock() for _ in range(64)]
        self._evicting = threading.Lock()

    def path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root.resolve()) or path == self.root.resolve():
            raise FileNotFoundError(key)
        return path

    def hit(self, key: str) -> Optional[Path]:
        path = self.path(key)
        try:
            if path.stat().st_size > 0:
                os.utime(path)  # most recently used
                return path
        except OSError:
            pass
        return None

    def _install(self, key: str, fill: Callable[[Path], None]) -> Path:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
        try:
            fill(tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        self.evict()
        return path

    def write(self, key: str, data: bytes) -> Path:
        return self._install(key, lambda tmp: tmp.write_bytes(data))

    def fill(self, key: str, download: Callable[[Path], None]) -> Path:
        """The cached file for `key`, calling `download(temp_path)` first on a miss (once, however many ask)."""
        if (hit := self.hit(key)) is not None:
            return hit
        with self._locks[hash(key) % len(self._locks)]:
            if (hit := self.hit(key)) is not None:
                return hit
            return self._install(key, download)

    def discard(self, key: str) -> None:
        try:
            self.path(key).unlink(missing_ok=True)
        except OSError as exc:
            log.warning("could not remove cached recording %s: %s", key, exc)

    def evict(self) -> None:
        if not self._evicting.acquire(blocking=False):
            return  # another thread is at it
        try:
            now = time.time()
            files, total = [], 0
            for dirpath, _dirs, names in os.walk(self.root):
                for name in names:
                    p = os.path.join(dirpath, name)
                    try:
                        st = os.stat(p)
                    except OSError:
                        continue
                    if name.endswith(".part") and now - st.st_mtime > 3600:  # left by a crashed download
                        Path(p).unlink(missing_ok=True)
                        continue
                    files.append((st.st_mtime, st.st_size, p))
                    total += st.st_size
            if total <= self.max_bytes:
                return
            target = self.max_bytes * self.LOW_WATER
            for mtime, size, p in sorted(files):
                if total <= target:
                    break
                if now - mtime < self.RECENT_S:
                    continue
                try:
                    os.unlink(p)
                    total -= size
                except OSError:
                    continue
        finally:
            self._evicting.release()


_store: Optional[RecordingStore] = None


def bucket_store(prefix: str, cache: Optional[DiskCache] = None) -> Optional[BucketStore]:
    """The configured bucket (RECORDINGS_BUCKET) under `prefix`; None when there is none."""
    scheme, bucket = bucket_address(settings.recordings_bucket)
    if not bucket:
        return None
    return S3Store(bucket, prefix, options=s3_options(), cache=cache) if scheme == "s3" else GcsStore(bucket, prefix, cache=cache)


def get_store() -> RecordingStore:
    """The store new recordings go to: the bucket when RECORDINGS_BUCKET is set, else data/recordings/."""
    global _store
    if _store is None:
        mb = settings.recordings_cache_max_mb
        cache = DiskCache(settings.recordings_cache_path, mb * 1024 * 1024) if mb > 0 else None
        _store = bucket_store(settings.recordings_prefix, cache) or LocalStore(settings.recordings_dir)
    return _store


def store_for(uri: str) -> Optional[RecordingStore]:
    """The store that can read this recording: the configured one, or this machine's folder for rows written before
    the bucket was set. None for anything else (another machine's path, another bucket): treat as missing."""
    if not uri:
        return None
    store = get_store()
    if store.owns(uri):
        return store
    local = LocalStore(settings.recordings_dir)
    return local if local.owns(uri) else None


class ElsewhereError(RecordingError):
    """The recording is in a bucket this server is not set up for: it exists, but not for this configuration."""


def elsewhere(uri: str) -> Optional[str]:
    """Why this server cannot read a bucket recording it does not own (no RECORDINGS_BUCKET, or another store, bucket or
    prefix), else None. Such a row must be left alone: fetching it again would point the shared row at this machine."""
    if not uri or not in_bucket(uri) or store_for(uri) is not None:
        return None
    scheme, bucket = bucket_address(settings.recordings_bucket)
    if not bucket:
        return "This recording is stored in a bucket; set RECORDINGS_BUCKET to play it"
    return (f"This recording is stored in {'/'.join(uri.split('/', 3)[:3])}, outside this server's bucket "
            f"({scheme}://{bucket}/{settings.recordings_prefix.strip('/')}); check RECORDINGS_BUCKET and RECORDINGS_PREFIX")


def exists(uri: str) -> bool:
    store = store_for(uri)
    return store is not None and store.exists(uri)


def remove(uri: str) -> None:
    """Delete a stored recording, best effort: a failure is logged, never raised. Unknown paths are left alone."""
    store = store_for(uri)
    if store is None:
        return
    try:
        store.delete(uri)
    except Exception as exc:  # noqa: BLE001 - the row is already gone or replaced; an orphan object is not an error
        log.warning("could not delete recording %s: %s", uri, exc)


def written_for(project_id: int, call_ids: Collection[int]) -> dict[int, list[str]]:
    """Every recording this server wrote for these conversations, found by its name (`call-{id}-…`): for a deletion, when no
    row holds the address any more. In the bucket, in its cache, and in this machine's folder. Raises when the bucket does not
    answer. It needs the right to list the bucket, which the start check needs too."""
    wanted = {int(i) for i in call_ids}
    found: dict[int, list[str]] = {}

    def add(name: str, uri: str) -> None:
        if (m := re.match(r"call-(\d+)-", name)) and int(m.group(1)) in wanted and uri not in found.setdefault(int(m.group(1)), []):
            found[int(m.group(1))].append(uri)

    folder = Path(settings.recordings_dir)
    if folder.is_dir():
        with os.scandir(folder) as files:
            for f in files:
                add(f.name, str(folder / f.name))
    store = get_store()
    if isinstance(store, BucketStore):
        place = "/".join(x for x in (store.prefix, f"p{int(project_id)}") if x)
        with ThreadPoolExecutor(8) as pool:  # one request per conversation
            keys = {key for of_one in pool.map(lambda i: store.keys(f"{place}/call-{i}-"), sorted(wanted)) for key in of_one}
        if store.cache is not None and (cached := store.cache.root / place).is_dir():
            keys |= {f"{place}/{name}" for name in os.listdir(cached)}
        for key in sorted(keys):
            add(key.rpartition("/")[2], f"{store.scheme}://{store.bucket_name}/{key}")
    return found


async def put(project_id: int, call_id: int, data: bytes) -> str:
    return await asyncio.to_thread(get_store().put, project_id, call_id, data)


async def read(uri: str) -> bytes:
    store = store_for(uri)
    if store is None:
        raise FileNotFoundError(uri)
    return await asyncio.to_thread(store.get, uri)


async def local_file(uri: str) -> Optional[Path]:
    """A file on this machine with the recording: the local store's own, or the bucket's cached copy (downloaded on
    a miss). None when the bucket has no cache (stream it with `open`); FileNotFoundError when it is missing."""
    store = store_for(uri)
    if store is None:
        raise FileNotFoundError(uri)
    return await asyncio.to_thread(store.local_path, uri)


async def size(uri: str) -> Optional[int]:
    store = store_for(uri)
    return None if store is None else await asyncio.to_thread(store.size, uri)


def _problem(store: "RecordingStore", uri: str, quick: bool) -> Optional[str]:
    total = store.size(uri)
    if total is None:
        return None
    if total == 0:
        return "the file is empty"
    if quick and total >= SCAN_BYTES:
        return ""
    return problem_at(lambda offset, n: store.read_range(uri, offset, n) if offset < total else b"", total)


def _empty(store: "RecordingStore", uri: str) -> bool:
    total = store.size(uri)
    if total is None:
        return False
    read = lambda offset, n: store.read_range(uri, offset, n) if offset < total else b""  # noqa: E731
    tag = _id3_end(read) if read(0, 3) == b"ID3" else 0
    return tag >= 0 and total - tag < MIN_AUDIO_BYTES


async def stored_empty(uri: str) -> bool:
    """The stored recording is empty or almost (under MIN_AUDIO_BYTES after any tag): a few ranged reads."""
    store = store_for(uri)
    return store is not None and await asyncio.to_thread(_empty, store, uri)


async def stored_problem(uri: str, quick: bool = False) -> Optional[str]:
    """Why the stored recording holds no audio (`recordings.problem_at`), "" when it does, None when it is missing.

    Reads only byte ranges straight from the store (the first bytes, the bytes after an MP3's tag, a WAV's chunk
    headers) with the size from its metadata: a bucket object is never downloaded whole or put in the cache for this.
    `quick` takes a file of SCAN_BYTES or more for audio from its size alone: a tag and padding are never that long in
    practice (playback, Sync, a repeat delivery)."""
    store = store_for(uri)
    if store is None:
        return None
    return await asyncio.to_thread(_problem, store, uri, quick)


async def aremove(uri: str) -> None:
    await asyncio.to_thread(remove, uri)


def _reason(exc: BaseException, options: Optional[S3Options] = None) -> str:
    """The first line of an error for a log or an exit message, without the keys."""
    text = (str(exc).splitlines() or [""])[0]
    for secret in (options.secret_access_key, options.access_key_id) if options else ():
        if secret:
            text = text.replace(secret, "***")
    return text[:200] or type(exc).__name__


def check_settings() -> tuple[str, str]:
    """RECORDINGS_BUCKET as `bucket_address`, or ConfigError when a storage setting cannot be used."""
    scheme, bucket = bucket_address(settings.recordings_bucket)
    if scheme == "s3":
        s3_options()
    elif bucket and "://" not in settings.recordings_bucket and settings.s3_endpoint_url.strip():
        raise ConfigError(f"S3_ENDPOINT_URL is set but RECORDINGS_BUCKET={bucket} names a Google Cloud Storage bucket: "
                          f"write s3://{bucket} for S3, or unset S3_ENDPOINT_URL")
    return scheme, bucket


def check_startup() -> None:
    """With RECORDINGS_BUCKET set, stop at startup with one actionable line when a storage setting is wrong, or the
    credentials are missing or refused. Any other failure (the network, the store briefly down) is logged and the app
    starts: reads and uploads fail on their own until it is back."""
    try:
        scheme, bucket = check_settings()
    except ConfigError as exc:
        raise SystemExit(f"voice-bench: refusing to start: {exc}") from None
    if scheme == "s3":
        _check_s3()
    elif bucket:
        _check_gcs(bucket)


class TryOut:
    """app/doctor.py's test of a store: one small object of its own, under a name no recording has, written, read whole
    and in part, and removed. It never overwrites and touches nothing else, the cache included."""

    DATA = b"voice-bench doctor: a test object, safe to delete\n"

    def __init__(self, store: "LocalStore | BucketStore"):
        self.name = f"voice-bench-doctor-{uuid.uuid4().hex}.txt"
        self.store = store
        self.written = False
        if isinstance(store, BucketStore):
            store.cache = None
            self.name = "/".join(x for x in (store.prefix, self.name) if x)
            if isinstance(store, S3Store):  # the app's own client waits a minute and tries three times
                store._client = store._connect(connect_timeout=4, read_timeout=4, retries={"total_max_attempts": 1})
            self.where = f"{store.scheme}://{store.bucket_name}/{self.name}"
        else:
            self.path = store.root / self.name
            self.where = str(self.path)

    def write(self) -> None:
        if isinstance(self.store, BucketStore):
            self.store._upload(self.name, self.DATA, "text/plain")
        else:
            with open(self.path, "xb") as f:
                f.write(self.DATA)
        self.written = True

    def read(self) -> None:
        for start, end in ((0, None), (6, 10)):
            if isinstance(self.store, BucketStore):
                got = self.store._read(self.name, start, end)
            else:
                got = b"".join(_read_file(self.path, start, end))
            if got != self.DATA[start:None if end is None else end + 1]:
                raise RuntimeError("it answered other bytes than were written" if end is None else "it ignores the Range header, which playback needs")

    def remove(self) -> None:
        if isinstance(self.store, BucketStore):
            self.store._remove(self.name)
        else:
            self.path.unlink(missing_ok=True)

    def reason(self, exc: BaseException) -> str:
        return _reason(exc, self.store.options if isinstance(self.store, S3Store) else None)


def _warn_unreachable(where: str, reason: str) -> None:
    log.warning("RECORDINGS_BUCKET: could not reach %s at startup (%s); starting anyway", where, reason)


def _check_gcs(bucket: str) -> None:
    import google.auth
    from google.api_core.exceptions import Forbidden, NotFound, Unauthorized
    from google.auth.exceptions import DefaultCredentialsError, RefreshError

    key_file = bool(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))
    try:
        google.auth.default()
    except (DefaultCredentialsError, OSError) as exc:
        if key_file:
            raise SystemExit(f"RECORDINGS_BUCKET={bucket}: the key file in GOOGLE_APPLICATION_CREDENTIALS cannot be used ({_reason(exc)}). "
                             "It must be a Google credentials JSON file that the app's user may read") from None
        raise SystemExit(f"RECORDINGS_BUCKET={bucket} is set but no Application Default Credentials were found. "
                         f"Run: {adc_hint()}  (on a server: attach a service account, or name its key file in "
                         "GOOGLE_APPLICATION_CREDENTIALS; or unset RECORDINGS_BUCKET to keep recordings in data/recordings/)") from None
    store = get_store()
    if not isinstance(store, GcsStore):
        return
    try:
        store.ping()
    except Exception as exc:  # noqa: BLE001 - sorted below: configuration stops the app, the rest is a warning
        if isinstance(exc, (Forbidden, Unauthorized, NotFound, RefreshError, PermissionError)):
            fix = "Give that service account the Storage Object User role on the bucket" if key_file else f"Run: {adc_hint()}"
            raise SystemExit(f"RECORDINGS_BUCKET={bucket}: the Application Default Credentials cannot read gs://{bucket} ({_reason(exc)}). "
                             f"{fix}  (or unset RECORDINGS_BUCKET)") from None
        _warn_unreachable(f"gs://{bucket}", _reason(exc))


def _check_s3() -> None:
    from botocore.exceptions import (
        ClientError,
        CredentialRetrievalError,
        InvalidConfigError,
        NoCredentialsError,
        PartialCredentialsError,
        ProfileNotFound,
    )

    store = get_store()
    if not isinstance(store, S3Store):
        return
    where = f"s3://{store.bucket_name}"
    try:
        store.ping()
    except (NoCredentialsError, PartialCredentialsError):
        raise SystemExit(f"RECORDINGS_BUCKET={where} is set but no S3 credentials were found: set S3_ACCESS_KEY_ID and "
                         "S3_SECRET_ACCESS_KEY, or give this machine or pod a role that may use the bucket  (or unset "
                         "RECORDINGS_BUCKET to keep recordings in data/recordings/)") from None
    except Exception as exc:  # noqa: BLE001 - as for GCS
        reason = _reason(exc, store.options)
        status = _s3_status(exc)[0] if isinstance(exc, ClientError) else 0
        refused = 300 <= status < 500 and status not in (408, 429)
        if refused or isinstance(exc, (CredentialRetrievalError, InvalidConfigError, ProfileNotFound)):
            raise SystemExit(f"RECORDINGS_BUCKET={where}: the store refused to list the bucket ({reason}). Check the bucket's name, "
                             "S3_REGION, S3_ENDPOINT_URL and the keys or role, which need s3:ListBucket, s3:GetObject, s3:PutObject "
                             "and s3:DeleteObject  (or unset RECORDINGS_BUCKET)") from None
        _warn_unreachable(where, reason)
