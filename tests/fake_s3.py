# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A small S3 server on 127.0.0.1 for tests: the calls recording storage makes, over real HTTP, with every request's
Signature Version 4 recomputed from the secret. Path-style addressing only (http://host:port/bucket/key)."""
import hashlib
import hmac
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, quote, unquote, urlsplit

KEY_ID, SECRET = "test-key-id", "test/secret+value"


def _hmac(key: bytes, text: str) -> bytes:
    return hmac.new(key, text.encode(), hashlib.sha256).digest()


class FakeS3(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, bucket: str = "test-bucket"):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.bucket = bucket
        self.region = "us-east-1"
        self.objects: dict[str, dict] = {}
        self.requests: list[tuple[str, str, str]] = []  # (method, key, Range header)
        self.headers_seen: list[dict[str, str]] = []
        self.fail: list[tuple[str, int, str]] = []  # (method, status, code): answers for the next requests of a method
        self.lose_next_put_answer = False  # store the object, then answer 500, as when a reply is lost on the way
        self.conditional_writes = True  # False: a store that answers If-None-Match with 501
        self.stall_after: int | None = None  # send this many bytes of a body, then nothing more
        self.stalled = threading.Event()  # set by a stalled handler once its client has gone
        self.url = f"http://127.0.0.1:{self.server_address[1]}"

    def handle_error(self, request, client_address):
        pass  # a client that closes a stream early is part of the tests


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: FakeS3

    def log_message(self, *args):
        pass

    def _answer(self, status: int, body: bytes = b"", headers: dict | None = None, length: int | None = None):
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        if status != 204:
            self.send_header("Content-Length", str(len(body) if length is None else length))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status: int, code: str, message: str = "refused by the test server"):
        self._answer(status, f"<?xml version='1.0'?><Error><Code>{code}</Code><Message>{message}</Message></Error>".encode(),
                     {"Content-Type": "application/xml"})

    def _signature_problem(self, body: bytes) -> str:
        """The S3 error code for a request whose signature does not hold, or ""."""
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("AWS4-HMAC-SHA256 "):
            return "AccessDenied"
        given = dict(part.strip().split("=", 1) for part in auth.removeprefix("AWS4-HMAC-SHA256 ").split(","))
        key_id, day, region, service, _ = given["Credential"].rsplit("/", 4)
        if key_id != KEY_ID:
            return "InvalidAccessKeyId"
        if region != self.server.region or service != "s3":
            return "AuthorizationHeaderMalformed"
        claimed = self.headers.get("x-amz-content-sha256", "")
        if claimed != hashlib.sha256(body).hexdigest():
            return "XAmzContentSHA256Mismatch"
        url = urlsplit(self.path)
        names = given["SignedHeaders"].split(";")
        if "host" not in names or any(n.lower().startswith("x-amz-") and n.lower() not in names for n in self.headers):
            return "AccessDenied"
        query = "&".join(f"{quote(k, safe='-_.~')}={quote(v, safe='-_.~')}" for k, v in sorted(parse_qsl(url.query, keep_blank_values=True)))
        canonical = "\n".join([self.command, url.path, query, *(f"{n}:{' '.join(self.headers[n].split())}" for n in names), "",
                               given["SignedHeaders"], claimed])
        scope = f"{day}/{region}/s3/aws4_request"
        to_sign = "\n".join(["AWS4-HMAC-SHA256", self.headers["x-amz-date"], scope, hashlib.sha256(canonical.encode()).hexdigest()])
        key = _hmac(_hmac(_hmac(_hmac(f"AWS4{SECRET}".encode(), day), region), "s3"), "aws4_request")
        return "" if hmac.compare_digest(_hmac(key, to_sign).hex(), given["Signature"]) else "SignatureDoesNotMatch"

    def _handle(self):
        s = self.server
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        url = urlsplit(self.path)
        bucket, _, key = unquote(url.path).lstrip("/").partition("/")
        s.requests.append((self.command, key, self.headers.get("Range", "")))
        s.headers_seen.append({k.lower(): v for k, v in self.headers.items()})
        for i, (method, status, code) in enumerate(s.fail):
            if method == self.command:
                del s.fail[i]
                return self._error(status, code)
        if problem := self._signature_problem(body):
            return self._error(400 if problem in ("AuthorizationHeaderMalformed", "XAmzContentSHA256Mismatch") else 403, problem)
        if bucket != s.bucket:
            return self._error(404, "NoSuchBucket")
        if not key:
            return self._list(dict(parse_qsl(url.query)))
        return getattr(self, f"_{self.command.lower()}")(key, body)

    do_GET = do_PUT = do_HEAD = do_DELETE = _handle

    def _list(self, query: dict):
        keys = [k for k in sorted(self.server.objects) if k.startswith(query.get("prefix", ""))][:int(query.get("max-keys", 1000))]
        rows = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
        self._answer(200, f"<?xml version='1.0'?><ListBucketResult>{rows}<KeyCount>{len(keys)}</KeyCount></ListBucketResult>".encode(),
                     {"Content-Type": "application/xml"})

    def _put(self, key: str, body: bytes):
        s = self.server
        if self.headers.get("If-None-Match"):
            if not s.conditional_writes:
                return self._error(501, "NotImplemented")
            if key in s.objects:
                return self._error(412, "PreconditionFailed")
        s.objects[key] = {"data": body, "content_type": self.headers.get("Content-Type")}
        if s.lose_next_put_answer:
            s.lose_next_put_answer = False
            return self._error(500, "InternalError")
        self._answer(200, headers={"ETag": f'"{hashlib.md5(body).hexdigest()}"'})

    def _get(self, key: str, _body: bytes):
        s = self.server
        if key not in s.objects:
            return self._error(404, "NoSuchKey")
        data, status, headers = s.objects[key]["data"], 200, {"Content-Type": s.objects[key]["content_type"]}
        if span := self.headers.get("Range"):
            first, _, last = span.removeprefix("bytes=").partition("-")
            start, end = int(first), min(int(last or len(data) - 1), len(data) - 1)
            if start >= len(data):
                return self._error(416, "InvalidRange")
            headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
            data, status = data[start:end + 1], 206
        if s.stall_after is not None:
            self._answer(status, data[:s.stall_after], headers, length=len(data))
            self.connection.settimeout(10)
            try:
                gone = self.connection.recv(1) == b""  # returns when the client hangs up
            except OSError as exc:
                gone = not isinstance(exc, TimeoutError)
            if gone:
                s.stalled.set()
            self.close_connection = True
            return
        self._answer(status, data, headers)

    def _head(self, key: str, _body: bytes):
        obj = self.server.objects.get(key)
        if obj is None:
            return self._answer(404)
        self._answer(200, headers={"Content-Type": obj["content_type"]}, length=len(obj["data"]))

    def _delete(self, key: str, _body: bytes):
        self.server.objects.pop(key, None)
        self._answer(204)


@contextmanager
def running():
    server = FakeS3()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
