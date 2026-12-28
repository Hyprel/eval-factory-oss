# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The processes under the server, none of which ever has a second thread.

The zygote is started before the server has read its token or started a thread, as a program of its own with nothing in
its environment but PATH, LANG and LC_CTYPE: a rule can read any memory it was forked with. It imports everything metric code may
need, since under the filter nothing can be opened any more, and then does one thing: for each socket the server
hands it, it forks a session. It never reads request data, so no request can hold it up.

A session serves one request on that socket. It reads the request body once, then forks a rule process whenever the
server says so (the server decides how many run), feeds nothing into it, collects what it prints and what it
answers, kills it when its time is over, and sends one result per rule back. A rule process runs one rule under
jail.lock and ends.

Frames on the socket are a header of two unsigned 32-bit numbers (rule index, payload length) and the payload.
Server to session: the request body (index 0), then an empty frame for each rule to start. Session to server: one
frame per rule, its RuleResult as JSON.
"""
from __future__ import annotations

import contextlib
import encodings
import gc
import importlib
import importlib.util
import json
import os
import pkgutil
import random
import select
import signal
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # `python -I` leaves the script's folder out

import jail  # noqa: E402

HEADER = struct.Struct("!II")
# A batch's answers are held in memory on their way to the app. Each may take OUTPUT_SHARE; larger ones share
# OUTPUT_POOL, so that a rule with an ordinary answer is never affected by another rule's.
OUTPUT_SHARE = 64 * 1024
OUTPUT_POOL = 16 * 1024 * 1024
# What metric code may need although nothing imports it up front.
_LAZY = ("collections.abc", "_strptime", "_pylong", "traceback", "linecache", "warnings",
         # for the doctor's network check (backend/app/doctor.py), which must be able to try and be refused
         "socket", "select", "errno", "threading")


def load_runner() -> Any:
    """backend/app/eval/sandbox_runner.py: /sandbox/runner.py in the image."""
    path = HERE / "runner.py"
    if not path.exists():
        path = HERE.parent / "backend" / "app" / "eval" / "sandbox_runner.py"
    spec = importlib.util.spec_from_file_location("runner", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["runner"] = module
    spec.loader.exec_module(module)
    return module


def warm(runner: Any) -> None:
    for name in (*runner.ALLOWED, *_LAZY):
        importlib.import_module(name)
    for module in pkgutil.iter_modules(encodings.__path__):
        with contextlib.suppress(ImportError, AttributeError):  # the Windows ones
            importlib.import_module(f"encodings.{module.name}")
    time.strptime("2000-01-02 03:04:05", "%Y-%m-%d %H:%M:%S")
    time.localtime()  # reads the time zone
    importlib.import_module("decimal").getcontext()
    random.random()  # seeded; Python reseeds it in every fork
    gc.freeze()  # a fork then shares these pages for longer


def probe(runner: Any) -> str:
    """Locks a child down like a rule and has it try what must be refused. "" when it all was, else why not."""
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
        status = 70
        try:
            jail.lock(write_end, write_end, os.getppid(), runner.CPU_S, runner.MEMORY_MB)
            status = 71  # something got through
            for attempt in (lambda: os.open("/", os.O_RDONLY), socket.socket, os.fork):
                try:
                    attempt()
                except PermissionError:
                    continue
                os._exit(status)
            status = 0
        except OSError as exc:
            status = exc.errno or status
        finally:
            os._exit(status)
    os.close(read_end)
    os.close(write_end)
    code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    if code == 0:
        return ""
    if code < 0:
        return f"the seccomp filter killed the test process (signal {-code}): is this CPU emulated?"
    if code == 71:
        return "the seccomp filter is on but does not refuse what it must"
    return f"the seccomp filter cannot be installed ({os.strerror(code)})"


def session(fd: int, runner: Any, zygotes: socket.socket) -> None:
    """In a freshly forked child of the zygote: serves one request on `fd`. Never returns, whatever goes wrong: a child
    that did would carry on as a second zygote. `zygotes` is the zygote's own end, which the session must not keep."""
    status = 1
    try:
        zygotes.close()
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        Session(socket.socket(fileno=fd), runner).serve()
        status = 0
    except BaseException as exc:  # noqa: BLE001 - the server only sees the socket close: say why in the log
        os.write(2, f"sandbox: a session failed: {type(exc).__name__}: {exc}\n".encode())
    finally:
        os._exit(status)


def rehearse(control: socket.socket, runner: Any) -> str:
    """One trivial rule, the way a request runs it: a sandbox that cannot must never answer healthy. "" when it can."""
    ours, theirs = socket.socketpair()
    pid = os.fork()
    if pid == 0:
        control.close()
        session(theirs.detach(), runner, ours)
    theirs.close()
    body = json.dumps({"data": {}, "code": "_result = 1"}).encode()
    answer = bytearray()
    with ours, contextlib.suppress(OSError):
        ours.settimeout(runner.TIMEOUT_S + 10)
        ours.sendall(HEADER.pack(0, len(body)) + body + HEADER.pack(0, 0))
        while len(answer) < HEADER.size or len(answer) < HEADER.size + HEADER.unpack_from(answer)[1]:
            if not (chunk := ours.recv(65536)):
                break
            answer += chunk
    os.waitpid(pid, 0)  # our end is closed, so it ends
    try:
        result = json.loads(answer[HEADER.size:])
    except ValueError:
        return "a test rule did not run: its session ended (see the log above)"
    return "" if result.get("result") == 1 else f"a test rule did not run: {result.get('error')}"


def serve(control: socket.socket, runner: Any) -> None:
    """The zygote's whole life: report whether rules can be locked down, then fork sessions until the server is gone."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    warm(runner)
    jail.prctl(jail.PR_SET_CHILD_SUBREAPER, 1)  # rules of a session that died come here, also where we are not init
    why = probe(runner) or rehearse(control, runner)
    control.sendall(b"ok" if not why else why.encode())
    if why:
        return
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)  # the kernel reaps sessions, however they end
    while True:
        message, fds, _, _ = socket.recv_fds(control, 1, 1)
        if not message:
            return
        try:
            if os.fork() == 0:
                session(fds[0], runner, control)
        except OSError:
            pass  # no process to be had: closing the socket below tells the server
        for fd in fds:
            os.close(fd)


class Rule:
    def __init__(self, index: int, pid: int, log_fd: int, reply_fd: int, runner: Any):
        self.index, self.pid, self.log_fd, self.reply_fd = index, pid, log_fd, reply_fd
        self.pidfd = os.pidfd_open(pid)
        self.log = runner.LogTail()
        self.reply = bytearray()
        self.deadline = time.monotonic() + runner.TIMEOUT_S
        self.timed_out = self.too_big = False
        self.open = {log_fd, reply_fd}

    def kill(self) -> None:
        os.kill(self.pid, signal.SIGKILL)  # it cannot have started anything else

    def read(self, fd: int, limit: int) -> None:
        chunk = os.read(fd, 65536)
        if not chunk:
            self.open.discard(fd)
        elif fd == self.log_fd:
            self.log.feed(chunk)
        elif len(self.reply) <= limit:
            self.reply += chunk
            if len(self.reply) > limit:
                self.too_big = True
                self.kill()


class Session:
    def __init__(self, conn: socket.socket, runner: Any):
        self.conn, self.runner = conn, runner
        self.running: dict[int, Rule] = {}  # by pidfd
        self.output_left = OUTPUT_POOL
        self.inbox = bytearray()

    def receive(self, size: int) -> bytes:
        while len(self.inbox) < size:
            chunk = self.conn.recv(1 << 20)
            if not chunk:
                raise EOFError
            self.inbox += chunk
        out = bytes(self.inbox[:size])
        del self.inbox[:size]
        return out

    def serve(self) -> None:
        jail.oom_score(500)
        body = json.loads(self.receive(HEADER.unpack(self.receive(HEADER.size))[1]))
        self.data = body["data"]
        self.codes = [rule["code"] for rule in body["rules"]] if "rules" in body else [body["code"]]
        del body  # it holds every rule's code, and a rule can walk up to this frame
        self.call = self.runner.Call(self.data)
        try:
            while True:
                while len(self.inbox) >= HEADER.size:
                    self.start(HEADER.unpack(self.receive(HEADER.size))[0])
                self.wait()
        except (EOFError, ConnectionError):  # the server has all it wants, or nobody is waiting any more
            for rule in self.running.values():
                rule.kill()

    def start(self, index: int) -> None:
        log_read, log_write = os.pipe()
        reply_read, reply_write = os.pipe()
        me = os.getpid()
        try:
            pid = os.fork()
        except OSError:
            for fd in (log_read, log_write, reply_read, reply_write):
                os.close(fd)
            return self.send(index, self.runner.failed("The metric sandbox could not start the run"))
        if pid == 0:
            self.run(self.codes[index], log_write, reply_write, me)
        os.close(log_write)
        os.close(reply_write)
        rule = Rule(index, pid, log_read, reply_read, self.runner)
        self.running[rule.pidfd] = rule

    def run(self, code: str, log_fd: int, reply_fd: int, parent: int) -> None:
        """In the rule process. Never returns."""
        status = 70  # not locked down: the user's code has not run
        try:
            runner = self.runner
            jail.lock(log_fd, reply_fd, parent, runner.CPU_S, runner.MEMORY_MB)
            status = 1
            self.forget_the_others()  # this frame keeps `code`, its own
            sys.stdout = sys.stderr = sys.__stdout__ = sys.__stderr__ = runner.LogWriter(1)
            reply = memoryview(runner.run_rule(code, self.data, self.call))
            while reply:
                reply = reply[os.write(3, reply):]
            status = 0
        finally:
            os._exit(status)

    def forget_the_others(self) -> None:
        """In the rule process, which was forked with the session's memory: the other rules' code, and what they have
        printed and answered so far."""
        for rule in self.running.values():
            for held in (rule.log.tail, rule.reply):
                held[:] = bytes(len(held))
        self.codes.clear()
        self.running.clear()
        self.inbox.clear()

    def wait(self) -> None:
        """Until the server says something, or a rule writes, ends or runs out of time."""
        rules = list(self.running.values())
        watched = [self.conn.fileno(), *(r.pidfd for r in rules), *(fd for r in rules for fd in r.open)]
        due = [r.deadline - time.monotonic() for r in rules if not r.timed_out]
        ready = set(select.select(watched, [], [], max(0.0, min(due)) if due else None)[0])
        for rule in rules:
            for fd in rule.open & ready:
                rule.read(fd, self.runner.MAX_OUTPUT)
            if rule.pidfd in ready:
                self.finish(rule)
            elif not rule.timed_out and time.monotonic() >= rule.deadline:
                rule.timed_out = True
                rule.kill()
        if self.conn.fileno() in ready:
            chunk = self.conn.recv(4096)
            if not chunk:
                raise EOFError
            self.inbox += chunk

    def finish(self, rule: Rule) -> None:
        while rule.open:  # the only writer is dead, so this ends
            for fd in list(rule.open):
                rule.read(fd, self.runner.MAX_OUTPUT)
        _, status, usage = os.wait4(rule.pid, 0)
        del self.running[rule.pidfd]
        for fd in (rule.pidfd, rule.log_fd, rule.reply_fd):
            os.close(fd)
        code = os.waitstatus_to_exitcode(status)
        if code == 70 and not rule.reply:
            return self.send(rule.index, self.runner.failed("The metric sandbox could not lock down the run"))
        self.send(rule.index, self.runner.rule_result(bytes(rule.reply), rule.log, exit_code=code, cpu_s=usage.ru_utime + usage.ru_stime,
                                                      timed_out=rule.timed_out, too_big=rule.too_big))

    def send(self, index: int, result: dict[str, Any]) -> None:
        raw = json.dumps(result).encode()
        answer = len(raw) - len(json.dumps(result.get("logs", "")))
        if answer > OUTPUT_SHARE:
            if answer > self.output_left:
                raw = json.dumps(self.runner.failed(f"The results of this batch are larger than {OUTPUT_POOL // (1024 * 1024)} MB together",
                                                    result.get("logs", ""), result.get("logs_truncated", False))).encode()
            else:
                self.output_left -= answer
        self.conn.sendall(HEADER.pack(index, len(raw)) + raw)


def main() -> None:
    """`zygote.py FD`, as the server starts it: FD is its end of the control socket."""
    serve(socket.socket(fileno=int(sys.argv[1])), load_runner())


if __name__ == "__main__":
    main()
