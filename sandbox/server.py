# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The metric-code sandbox service: runs user-written metric code for the app, in its own container.

    POST /batch {data, rules: [{id, code}, ...]} -> {results: {id: RuleResult}}
    POST /run   {data, code}                     -> RuleResult
    GET  /healthz                                -> {ok, workers, free, waiting}

A RuleResult is {result, explanation, evidence, applicable} or {error, traceback}, always with logs and
logs_truncated.

Stdlib only. The container runs as an unprivileged uid with no capabilities, no secrets but its token, no network but
an `internal` one shared with the app, and a read-only root filesystem.

What keeps user code in: every rule runs in a process of its own that has given up everything before the first line
of it: no file descriptor but its two output pipes, and a seccomp filter that leaves no way to open a file, make a
socket, start a process or a thread, signal or trace (jail.py). Those processes are forked by a session per request,
which is forked by a single-threaded zygote (zygote.py). The zygote is started before this server reads its token or
starts a thread, and with none of this server's memory, so no process that runs user code has ever held either.

This file is the server: HTTP, the token, and who may run when. SANDBOX_WORKERS rule processes run at once over all
requests, and one tenant (the app sends the project id) at most one fewer, so one is always there for the others.
"""
from __future__ import annotations

import contextlib
import hmac
import json
import os
import select
import signal
import socket
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # `python -I` leaves the script's folder out

import jail  # noqa: E402
import zygote  # noqa: E402

PORT = int(os.environ.get("SANDBOX_PORT", "8780"))
WORKERS = int(os.environ.get("SANDBOX_WORKERS", "4"))
MAX_BODY = int(os.environ.get("SANDBOX_MAX_BODY", str(4 * 1024 * 1024)))
MAX_QUEUE = int(os.environ.get("SANDBOX_MAX_QUEUE", "64"))
TENANT_QUEUE = int(os.environ.get("SANDBOX_TENANT_QUEUE", "32"))
TENANT_RUNNING = int(os.environ.get("SANDBOX_TENANT_RUNNING", str(max(1, WORKERS - 1))))
MAX_CONNECTIONS = int(os.environ.get("SANDBOX_MAX_CONNECTIONS", "128"))
TOKEN_FILE = os.environ.get("SANDBOX_TOKEN_FILE", "")
NOT_RUN = "Not run: the batch ran out of time"


runner = zygote.load_runner()
QUEUE_WAIT_S = float(os.environ.get("SANDBOX_QUEUE_WAIT_S", str(runner.QUEUE_WAIT_S)))


def log(msg: str) -> None:
    sys.stderr.write(f"sandbox: {msg}\n")


class Busy(Exception):
    pass


class Gone(Exception):
    """The client that asked is no longer there."""


class Ticket:
    """One request in the queue: it wants a slot for each of its rules and is woken through a pipe when it gets one."""

    def __init__(self, tenant: str, wanted: int):
        self.tenant, self.wanted = tenant, wanted
        self.granted = 0
        self.started = False
        self.wake_r, self.wake_w = os.pipe()
        os.set_blocking(self.wake_r, False)

    def close(self) -> None:
        os.close(self.wake_r)
        os.close(self.wake_w)


class Pool:
    """The slots rule processes run in. Tenants take turns; within a tenant, requests are served in order."""

    def __init__(self, slots: int):
        self.lock = threading.Lock()
        self.free = slots
        self.running: dict[str, int] = {}
        self.queues: dict[str, deque[Ticket]] = {}
        self.turn: deque[str] = deque()  # tenants with requests waiting, in serving order

    def _waiting(self, tenant: str | None = None) -> int:
        return sum(not t.started for name, q in self.queues.items() if tenant in (None, name) for t in q)

    def admit(self, ticket: Ticket) -> None:
        with self.lock:
            if self._waiting() >= MAX_QUEUE or self._waiting(ticket.tenant) >= TENANT_QUEUE:
                raise Busy("the metric sandbox is busy; try again shortly")
            if ticket.tenant not in self.queues:
                self.queues[ticket.tenant] = deque()
                self.turn.append(ticket.tenant)
            self.queues[ticket.tenant].append(ticket)
            self._dispatch()

    def _dequeue(self, ticket: Ticket) -> None:
        queue = self.queues.get(ticket.tenant)
        if queue and ticket in queue:
            queue.remove(ticket)
            if not queue:
                del self.queues[ticket.tenant]
                self.turn.remove(ticket.tenant)

    def _dispatch(self) -> None:
        skipped = 0
        while self.free and skipped < len(self.turn):
            tenant = self.turn[0]
            self.turn.rotate(-1)
            if self.running.get(tenant, 0) >= TENANT_RUNNING:
                skipped += 1
                continue
            skipped = 0
            ticket = self.queues[tenant][0]
            self.free -= 1
            self.running[tenant] = self.running.get(tenant, 0) + 1
            ticket.granted += 1
            ticket.started = True
            ticket.wanted -= 1
            if not ticket.wanted:
                self._dequeue(ticket)
            os.write(ticket.wake_w, b".")

    def take(self, ticket: Ticket) -> int:
        """The slots granted to this ticket since the last call: the caller releases each."""
        with self.lock:
            with contextlib.suppress(BlockingIOError):
                os.read(ticket.wake_r, 4096)
            granted, ticket.granted = ticket.granted, 0
            return granted

    def release(self, tenant: str, slots: int = 1) -> None:
        with self.lock:
            self.free += slots
            if slots:
                self.running[tenant] -= slots
                if not self.running[tenant]:
                    del self.running[tenant]
            self._dispatch()

    def withdraw(self, ticket: Ticket) -> None:
        """No more slots for this ticket; what it was granted and has not taken goes back."""
        with self.lock:
            self._dequeue(ticket)
            ticket.wanted = 0
        self.release(ticket.tenant, self.take(ticket))

    def stats(self) -> dict[str, int]:
        with self.lock:
            return {"workers": WORKERS, "free": self.free, "waiting": self._waiting()}


POOL = Pool(WORKERS)
_control: socket.socket
_control_lock = threading.Lock()


def _new_session(body: bytes) -> socket.socket:
    ours, theirs = socket.socketpair()
    try:
        with _control_lock:
            socket.send_fds(_control, [b"s"], [theirs.fileno()])
    except OSError:
        log("the zygote is gone")
        os._exit(1)
    finally:
        theirs.close()
    ours.sendall(zygote.HEADER.pack(0, len(body)) + body)
    return ours


def _hung_up(client: socket.socket) -> bool | None:
    """For a readable client socket: True when it closed, None when it sent more (which says nothing more later)."""
    try:
        return True if not client.recv(1, socket.MSG_PEEK) else None
    except OSError:
        return True


def run_rules(tenant: str, count: int, body: bytes, client: socket.socket) -> list[bytes]:
    """The RuleResult of each rule of one request, as JSON. Busy: none of them ran."""
    results: list[bytes | None] = [None] * count
    ticket = Ticket(tenant, count)
    session: socket.socket | None = None
    running: dict[int, float] = {}  # rule index -> when it was started
    watched_client: list[socket.socket] = [client]
    failure = "The metric sandbox could not finish the run"

    def wait(sources: list[Any], timeout: float) -> list[Any]:
        ready = select.select([*sources, ticket.wake_r, *watched_client], [], [], max(0.0, timeout))[0]
        if client in ready:
            gone = _hung_up(client)
            if gone:
                raise Gone
            watched_client.clear()
        return ready

    try:
        POOL.admit(ticket)
        deadline = time.monotonic() + QUEUE_WAIT_S
        slots = POOL.take(ticket)
        while not slots:
            if time.monotonic() >= deadline:
                raise Busy(f"the metric sandbox had no free worker for {QUEUE_WAIT_S:.0f}s")
            wait([], deadline - time.monotonic())
            slots = POOL.take(ticket)
        deadline = time.monotonic() + runner.BATCH_S + QUEUE_WAIT_S
        inbox = bytearray()
        next_rule, ran, since = 0, 0.0, 0.0
        try:
            session = _new_session(body)
            while True:
                slots += POOL.take(ticket)
                while slots:
                    slots -= 1
                    if next_rule == count:
                        POOL.release(tenant)
                        continue
                    if not running:
                        since = time.monotonic()
                    running[next_rule] = time.monotonic()
                    next_rule += 1
                    session.sendall(zygote.HEADER.pack(next_rule - 1, 0))
                now = time.monotonic()
                spent = ran + (now - since if running else 0.0)
                if next_rule < count and (spent >= runner.BATCH_S or now >= deadline):
                    POOL.withdraw(ticket)
                    results[next_rule:] = [json.dumps(runner.failed(NOT_RUN)).encode()] * (count - next_rule)
                    next_rule = count
                if next_rule == count and not running:
                    break
                stuck = min(running.values()) + runner.TIMEOUT_S + runner.LATE_S if running else deadline
                if running and now >= stuck:
                    raise EOFError  # the session stopped keeping time
                timeout = stuck - now
                if next_rule < count:
                    timeout = min(timeout, deadline - now, runner.BATCH_S - spent if running else timeout)
                if session not in wait([session], timeout):
                    continue
                chunk = session.recv(1 << 20)
                if not chunk:
                    raise EOFError
                inbox += chunk
                while len(inbox) >= zygote.HEADER.size:
                    index, size = zygote.HEADER.unpack_from(inbox)
                    if len(inbox) < zygote.HEADER.size + size:
                        break
                    results[index] = bytes(inbox[zygote.HEADER.size:zygote.HEADER.size + size])
                    del inbox[:zygote.HEADER.size + size]
                    del running[index]
                    if not running:
                        ran += time.monotonic() - since
                    POOL.release(tenant)
        except (EOFError, OSError) as exc:
            log(f"a session ended early ({type(exc).__name__})")
        finally:
            POOL.release(tenant, slots + len(running))
    finally:
        POOL.withdraw(ticket)
        ticket.close()
        if session is not None:
            session.close()  # the session kills what still runs and ends
    return [r if r is not None else json.dumps(runner.failed(failure)).encode() for r in results]


def parse_request(path: str, raw: bytes) -> tuple[list[str], str]:
    """The rule ids of a /batch ([""] for a /run) and "", or an empty list and what is wrong with the request."""
    wanted = "expected a JSON object {data, rules: [{id, code}]}" if path == "/batch" else "expected a JSON object {code, data}"
    try:
        body = json.loads(raw)
        body["data"]
        if path == "/run":
            return ([""], "") if isinstance(body["code"], str) else ([], wanted)
        rules = body["rules"]
        if not isinstance(rules, list) or not 1 <= len(rules) <= runner.MAX_RULES:
            return [], f"rules must be a list of 1 to {runner.MAX_RULES} rules"
        ids = [rule["id"] for rule in rules]
        if not all(isinstance(rule["id"], str) and 1 <= len(rule["id"]) <= 64 and isinstance(rule["code"], str) for rule in rules):
            return [], "each rule needs an id of 1 to 64 characters and its code"
        if len(set(ids)) != len(ids):
            return [], "rule ids must be unique"
        return ids, ""
    except (ValueError, KeyError, TypeError, RecursionError):
        return [], wanted


TOKEN = ""
_connections = threading.BoundedSemaphore(MAX_CONNECTIONS)


class Handler(BaseHTTPRequestHandler):
    server_version = "voice-bench-sandbox"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 30  # a client that stalls mid-request loses its connection

    def log_message(self, format: str, *args: object):  # one line per request on stderr, without the client's data
        sys.stderr.write("sandbox: %s %s\n" % (self.address_string(), format % args))

    def _send(self, status: int, body: dict[str, object] | bytes) -> None:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/healthz":
            return self._send(200, {"ok": True, **POOL.stats()})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/run", "/batch"):
            self.close_connection = True
            return self._send(404, {"error": "not found"})
        if TOKEN and not hmac.compare_digest(self.headers.get("X-Sandbox-Token", "").encode(), TOKEN.encode()):
            self.close_connection = True
            return self._send(401, {"error": "the metric sandbox refused the request (bad token)"})
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.close_connection = True
            return self._send(411, {"error": "Content-Length is required"})
        if length < 0 or length > MAX_BODY:
            self.close_connection = True
            return self._send(413, {"error": f"Metric input is larger than the sandbox accepts ({MAX_BODY // (1024 * 1024)} MB)"})
        raw = self.rfile.read(length)
        ids, wrong = parse_request(self.path, raw)
        if wrong:
            return self._send(400, {"error": wrong})
        tenant = (self.headers.get("X-Sandbox-Tenant") or "-")[:64]
        try:
            results = run_rules(tenant, len(ids), raw, self.connection)
        except Busy as exc:
            return self._send(503, {"error": f"Metric code was not run: {exc}"})
        except Gone:
            self.close_connection = True
            return
        if self.path == "/run":
            return self._send(200, results[0])
        self._send(200, b'{"results": {' + b", ".join(json.dumps(i).encode() + b": " + r for i, r in zip(ids, results)) + b"}}")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def process_request(self, request: socket.socket | tuple[bytes, socket.socket], client_address: tuple[str, int]):
        if not _connections.acquire(blocking=False):
            try:
                cast(socket.socket, request).sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request: socket.socket | tuple[bytes, socket.socket], client_address: tuple[str, int]):
        try:
            super().process_request_thread(request, client_address)
        finally:
            _connections.release()


def _refuse_privileges() -> None:
    if os.getuid() == 0 or os.geteuid() == 0:
        raise SystemExit("sandbox: refusing to run as root: run the container as uid 10002")
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    if int(status["CapEff"], 16):
        raise SystemExit("sandbox: refusing to run with capabilities: drop them all (cap_drop: [ALL] and no cap_add)")


def _start_zygote() -> None:
    """Before any thread and before the token: the zygote and all it forks never have either. It is a new program, not a
    copy of this one, so that nothing this process was started with is in the memory of what runs user code."""
    global _control
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    if os.fork() == 0:
        try:
            ours.close()
            os.set_inheritable(theirs.fileno(), True)
            env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_CTYPE") if key in os.environ}
            os.execve(sys.executable, [sys.executable, "-I", "-B", str(HERE / "zygote.py"), str(theirs.fileno())], env)
        finally:
            os._exit(1)
    theirs.close()
    answer = ours.recv(1024)
    if answer != b"ok":
        raise SystemExit(f"sandbox: no metric code can run here: {answer.decode(errors='replace') or 'the zygote did not start'}")
    _control = ours


def _watch_zygote() -> None:
    while _control.recv(1):
        pass
    log("the zygote is gone")
    os._exit(1)  # the container restarts


def main() -> None:
    global TOKEN
    if sys.platform != "linux":
        raise SystemExit("sandbox: Linux only (it relies on seccomp, rlimits and /proc)")
    _refuse_privileges()
    _start_zygote()
    jail.prctl(jail.PR_SET_DUMPABLE, 0)  # rules run under this uid: nothing of it may read this process
    if TOKEN_FILE:
        try:
            TOKEN = Path(TOKEN_FILE).read_text().strip()
        except OSError as exc:
            raise SystemExit(f"sandbox: cannot read {TOKEN_FILE} as uid {os.getuid()} ({exc.strerror})") from None
        if not TOKEN:
            raise SystemExit(f"sandbox: {TOKEN_FILE} is empty")
    elif os.environ.get("SANDBOX_REQUIRE_TOKEN", "") == "1":
        raise SystemExit("sandbox: SANDBOX_TOKEN_FILE is not set")
    server = Server(("0.0.0.0", PORT), Handler)
    threading.Thread(target=_watch_zygote, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    log(f"listening on :{PORT} as uid {os.getuid()}; {WORKERS} workers; token {'on' if TOKEN else 'off'}")
    server.serve_forever()


if __name__ == "__main__":
    main()
