# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Real local servers for the network tests: a certificate authority, an HTTP(S) server and a company proxy, each of
which writes down what it was asked."""
import json
import select
import socket
import socketserver
import ssl
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID


class Authority:
    """A company's own certificate authority."""

    def __init__(self, folder: Path, name: str = "Example Corp Root"):
        self.folder, self.key = folder, ec.generate_private_key(ec.SECP256R1())
        self.name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
        self.cert = self._sign(self.name, self.key.public_key(), x509.BasicConstraints(ca=True, path_length=None), [])
        self.pem = folder / "corp-ca.pem"
        self.pem.write_bytes(self.cert.public_bytes(serialization.Encoding.PEM))

    def _sign(self, subject, public_key, constraints, names):
        now = datetime.now(timezone.utc)
        build = (x509.CertificateBuilder().subject_name(subject).issuer_name(self.name).public_key(public_key)
                 .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=2))
                 .add_extension(constraints, critical=True))
        if names:
            build = build.add_extension(x509.SubjectAlternativeName(names), critical=False)
        return build.sign(self.key, hashes.SHA256())

    def server_context(self, *hosts: str) -> ssl.SSLContext:
        key = ec.generate_private_key(ec.SECP256R1())
        names = []
        for host in hosts:
            try:
                names.append(x509.IPAddress(ip_address(host)))
            except ValueError:
                names.append(x509.DNSName(host))
        cert = self._sign(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "server")]), key.public_key(), x509.BasicConstraints(ca=False, path_length=None), names)
        pem = self.folder / f"server-{cert.serial_number}.pem"
        pem.write_bytes(cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(pem)
        return ctx


@contextmanager
def _running(server):
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


class _Quiet(ThreadingHTTPServer):
    def handle_error(self, request, client_address):  # a refused certificate ends the handshake: expected
        pass


@contextmanager
def web(answer=None, tls: ssl.SSLContext | None = None):
    """An HTTP(S) server on 127.0.0.1. `answer(path) -> (status, headers, body)`; default 200 {}. `server.seen` holds
    (method, path, headers)."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _any(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            self.server.seen.append((self.command, self.path, dict(self.headers.items())))
            status, headers, body = (answer or (lambda path: (200, {}, {})))(self.path)
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for k, v in {"content-type": "application/json", **headers, "content-length": str(len(data))}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_PUT = do_HEAD = _any

        def log_message(self, *args):
            pass

    server = _Quiet(("127.0.0.1", 0), Handler)
    server.seen, server.port = [], server.server_address[1]
    if tls:
        server.socket = tls.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    with _running(server):
        yield server


@contextmanager
def inspecting_proxy(ports: dict[str, int], authority: Authority):
    """A company proxy that opens TLS itself with certificates of `authority` and does not check the server's own.
    `server.seen` holds what CONNECT asked for, `server.names` the TLS names; `ports` as for `proxy`."""

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            target = self.rfile.readline().decode("latin-1").split()[1]
            while self.rfile.readline().strip():
                pass
            self.server.seen.append(target)
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            name = []

            def as_asked(sock, sni, _ctx):  # a certificate for whatever name the client wants
                name.append(sni)
                sock.context = authority.server_context(sni or target.rpartition(":")[0])

            first = authority.server_context("unnamed")
            first.sni_callback = as_asked
            unchecked = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            unchecked.check_hostname, unchecked.verify_mode = False, ssl.CERT_NONE
            with first.wrap_socket(self.connection, server_side=True) as inner:
                self.server.names += name
                request = b""
                while b"\r\n\r\n" not in request and (more := inner.recv(65536)):
                    request += more
                head, _, body = request.partition(b"\r\n\r\n")
                length = next((int(h.split(b":")[1]) for h in head.split(b"\r\n") if h.lower().startswith(b"content-length:")), 0)
                while len(body) < length and (more := inner.recv(65536)):
                    body += more
                with socket.create_connection(("127.0.0.1", ports[target.rpartition(":")[0]]), timeout=5) as raw, unchecked.wrap_socket(raw) as up:
                    up.sendall(head + b"\r\nconnection: close\r\n\r\n" + body)
                    up.settimeout(5)
                    answer = b""
                    while b"\r\n\r\n" not in answer and (more := up.recv(65536)):
                        answer += more
                    head, _, body = answer.partition(b"\r\n\r\n")
                    length = next((int(h.split(b":")[1]) for h in head.split(b"\r\n") if h.lower().startswith(b"content-length:")), 0)
                    while len(body) < length and (more := up.recv(65536)):
                        body += more
                    inner.sendall(head + b"\r\n\r\n" + body)

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

        def handle_error(self, request, client_address):
            pass

    server = Server(("127.0.0.1", 0), Handler)
    server.seen, server.names = [], []
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    with _running(server):
        yield server


@contextmanager
def proxy(ports: dict[str, int], auth: str = ""):
    """A company proxy on 127.0.0.1 that looks names up by itself: `ports` says which local port each host is. A name it
    does not know gets a 502. `server.seen` holds its request lines, `server.auth` the Proxy-Authorization values."""

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            line = self.rfile.readline().decode("latin-1").strip()
            headers = []
            while (h := self.rfile.readline().decode("latin-1").strip()):
                headers.append(h)
            if not line:
                return
            given = next((h.partition(":")[2].strip() for h in headers if h.lower().startswith("proxy-authorization:")), "")
            self.server.seen.append(line)
            self.server.headers.append(headers)
            self.server.auth.append(given)
            if auth and given != auth:
                self.wfile.write(b"HTTP/1.1 407 Proxy Authentication Required\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                return
            method, target, version = line.split(" ")
            where = target if method == "CONNECT" else target.partition("://")[2].partition("/")[0]
            port = ports.get(where.rpartition(":")[0] if ":" in where else where)
            if port is None:
                self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                return
            with socket.create_connection(("127.0.0.1", port), timeout=5) as up:
                if method == "CONNECT":
                    self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                else:
                    path = "/" + target.partition("://")[2].partition("/")[2]
                    keep = [h for h in headers if not h.lower().startswith(("proxy-", "connection:"))]
                    up.sendall("\r\n".join([f"{method} {path} {version}", *keep, "connection: close", "", ""]).encode("latin-1"))
                pair = [self.connection, up]
                while True:
                    ready, _, _ = select.select(pair, [], [], 5)
                    if not ready:
                        return
                    for one in ready:
                        try:
                            data = one.recv(65536)
                        except OSError:
                            return
                        if not data:
                            return
                        pair[1 - pair.index(one)].sendall(data)

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

        def handle_error(self, request, client_address):
            pass

    server = Server(("127.0.0.1", 0), Handler)
    server.seen, server.headers, server.auth, server.port = [], [], [], server.server_address[1]
    server.url = f"http://127.0.0.1:{server.port}"
    with _running(server):
        yield server
