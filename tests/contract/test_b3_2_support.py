# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Shared helpers for the B3-2 contract tests (bucket3-contract.md §4). Holds no tests of its own: the B2-2 lab with a
connectors folder of its own, one synthetic connector that misbehaves when told to, and the real processes it leaves.

The connector and the test talk through files in a folder that the source's config names: the connector writes the pid of
every process it starts, and waits for `go` where its mode says so. Every row and secret here is synthetic."""
import contextlib
import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, get_args

import pytest
from app.enums import DeletionReason
from app.models import Agent, AgentVersion, Credential, DeletedConversation, SimRun, Source
from app.services import jobs
from cryptography.fernet import Fernet
from sqlalchemy.orm import sessionmaker
from test_b2_1_support import BACKEND, Proxy
from test_b2_2_support import HERE, Lab

# Where a pull runs. Before this release there is no `long` lane; the tests of the child process then use `slow`, so that
# they fail for what they are about and not for the lane's name.
LANE: jobs.Queue = "long" if "long" in get_args(jobs.Queue) else "slow"  # pyright: ignore[reportAssignmentType]

PROBE = '''
import hashlib
import itertools
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from hyprel_ingest import Conversation, PullConnector, Turn
from pydantic import BaseModel, ConfigDict

GRANDCHILD = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(3600)"


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: str          # the folder through which the test and the connector talk
    base: str           # when every conversation ended
    mode: str = "ok"    # what the first run does once `before` conversations are out
    again: str = "ok"   # what every later run does
    before: int = 3
    total: int = 6
    size: int = 0
    marker: str = "synthetic"
    token_sha: str = ""


def note(state, kind, run, pid):
    with (state / "pids").open("a") as f:
        f.write(f"{kind} {run} {pid}\\n")


def grandchild(state, run):
    note(state, "grandchild", run, subprocess.Popen([sys.executable, "-c", GRANDCHILD]).pid)


def fork(state, run, session):
    """A copy of this process, in this session or in one of its own, holding everything this one holds: 0 in the copy."""
    pid = os.fork()
    if not pid:
        if session == "own":
            os.setsid()
        return 0
    note(state, "copy", run, pid)
    return pid


def ignore_sigterm():
    try:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    except ValueError:  # not the main thread
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})


class Probe(PullConnector[Config]):
    name = "b32_probe"
    description = "synthetic"
    Config = Config
    secret_names = ("token",)
    sample_rows = [{"i": 0}]

    def fetch(self, config, secrets, cursor, cutoff):
        state = Path(config.state)
        run = len(list(state.glob("run-*"))) + 1
        token = secrets["token"].get_secret_value()
        said = {"env": dict(os.environ), "argv": sys.argv, "token_ok": hashlib.sha256(token.encode()).hexdigest() == config.token_sha}
        (state / f"run-{run}.json").write_text(json.dumps(said))
        note(state, "child", run, os.getpid())
        mode = config.mode if run == 1 else config.again
        private = f"PRIVATE-{config.marker} {token}"
        if mode == "noisy":
            self.noise(config, private)
        yield from self.build(({"i": i} for i in range(config.before)), config)
        if mode == "noisy":
            self.noise(config, private)
        elif mode in ("sleep", "stubborn", "tree", "gil", "worst"):
            time.sleep(1)  # whatever still has to go out, goes
            if mode in ("tree", "worst"):
                grandchild(state, run)
            if mode in ("stubborn", "worst"):
                ignore_sigterm()
            if mode in ("gil", "worst"):
                sum(itertools.count())  # for ever, in C: no other thread of this process gets a turn again
            while True:
                time.sleep(60)
        elif mode.startswith("idle-copy-"):  # idle-copy-<same|own>-<returns|hangs>: the copy only stays alive
            session, then = mode.split("-")[2:]
            if not fork(state, run, session):
                time.sleep(3600)
                os._exit(0)
            if then == "hangs":
                while True:
                    time.sleep(60)
        elif mode.startswith("yielding-copy-"):  # yielding-copy-<same|own>-<first|along>: the copy yields too, and ends first
            session, when = mode.split("-")[2:]
            if not fork(state, run, session):
                yield from self.build(({"i": f"copy-{i}"} for i in range(config.before)), config)
                return
            if when == "first":
                time.sleep(3)  # the copy is done long before this one goes on
        elif mode == "wait":
            while not (state / "go").exists():
                time.sleep(0.05)
        elif mode == "flood":
            for i in range(config.before, 100_000):
                yield from self.build([{"i": i}], config)
                if i % 10 == 0:
                    (state / "progress").write_text(str(i))
        elif mode == "bulk":  # one more that is stored, then `total` that the gate refuses
            yield from self.build(({"i": i, "late": True} for i in range(config.before, config.before + config.total)), config)
            return
        elif mode.startswith("os_exit:"):
            print(private, file=sys.stderr, flush=True)
            os.write(2, private.encode())
            os._exit(int(mode.partition(":")[2]))
        elif mode == "sigkill":
            os.kill(os.getpid(), signal.SIGKILL)
        elif mode == "raise_exit":
            raise SystemExit(0)
        elif mode == "sys_exit":
            sys.exit(private)
        elif mode == "forge_and_exit":
            self.forge(config)
            os._exit(0)
        elif mode == "boom":
            print(private, file=sys.stderr, flush=True)
            raise ValueError(f"login failed: {private}")
        yield from self.build(({"i": i} for i in range(config.before, config.total)), config)

    def forge(self, config):
        """Lines on descriptor 1 that look like what a stream of conversations could look like."""
        made = json.loads(next(iter(self.build([{"i": "forged"}], config))).model_dump_json())
        forged = [json.dumps(m) for m in (made, {"conversation": made}, {"type": "conversation", "conversation": made},
                                          {"type": "conversation", "data": made}, ["conversation", made],
                                          {"type": "done"}, {"done": True}, ["done", None])]
        os.write(1, "".join(line + "\\n" for line in forged).encode())
        os.write(1, b"".join(len(line.encode()).to_bytes(4, "big") + line.encode() for line in forged))
        sys.__stdout__.write(forged[0] + "\\n")
        sys.__stdout__.flush()
        subprocess.run([sys.executable, "-c", "import os, sys; os.write(1, sys.argv[1].encode())", forged[1] + "\\n"], check=False)
        os.write(1, b'{"half a line": ')

    def noise(self, config, private):
        for _ in range(5000):
            print("NOISE-" + private + "x" * 1000)
        self.forge(config)
        print(private, file=sys.stderr, flush=True)

    def build(self, rows, config):
        for row in rows:
            ended = datetime.fromisoformat(config.base) + timedelta(days=2 if row.get("late") else 0)
            content = f"synthetic question {row['i']} {'x' * config.size}"
            steps = [Turn(idx=1, role="user", content=content, start_ms=0),
                     Turn(idx=2, role="assistant", content="synthetic answer", start_ms=1000)]
            yield Conversation(source_type="b32_probe", external_id=f"lane-{row['i']}", channel="chat",
                               started_at=ended - timedelta(seconds=30), ended_at=ended, steps=steps)
'''


def now() -> datetime:
    return datetime.now(timezone.utc)


def lstart(pid: int) -> str:
    """When the process began; "" when there is none, or only its remains waiting to be collected."""
    said = subprocess.run(["ps", "-o", "stat=,lstart=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return "" if not said or said.startswith("Z") else said.split(None, 1)[1]


def alive(pid: int) -> bool:
    return bool(lstart(pid))


# A webhook delivery that arrived while the analytics store was down, and so was never stored.
UNSTORED = """
import asyncio, sys
from app.analytics_store import AnalyticsUnavailable
from app.raw_payloads import keep


async def main(project, count):
    for i in range(count):
        turns = [{"role": "user", "message": "synthetic question", "secondsFromStart": 0, "duration": 1000},
                 {"role": "bot", "message": "synthetic answer", "secondsFromStart": 3, "duration": 1000}]
        body = {"message": {"type": "end-of-call-report", "call": {"id": f"later-{i}"}, "artifact": {"messages": turns}}}
        try:
            async with keep(project, "vapi", "vapi_report", body):
                raise AnalyticsUnavailable("down")
        except AnalyticsUnavailable:
            pass


asyncio.run(main(int(sys.argv[1]), int(sys.argv[2])))
"""


# "Re-score the last 50" of one metric, as the app starts it: it reads the results in ClickHouse, so it needs the lab's stores.
RESCORE = """
import sys
from app.db import SessionLocal
from app.models import Metric, Project
from app.principal import Principal
from app.services import rescore

with SessionLocal() as db:
    project, metric = db.get_one(Project, int(sys.argv[1])), db.get_one(Metric, int(sys.argv[2]))
    rescore.start(db, Principal(project=project), metric, 50)
"""


class Clickhouse(Proxy):
    """ClickHouse as a worker sees it, which can fall silent: connections are accepted, what is sent is taken, and nothing
    ever comes back."""

    def __init__(self, url: str):
        super().__init__(url)
        self.silent = threading.Event()
        self.heard: float | None = None  # when something was last sent to it while silent

    def _pipe(self, source: socket.socket, sink: socket.socket) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        with contextlib.suppress(OSError):
            while data := source.recv(65536):
                if self.silent.is_set():
                    self.heard = time.monotonic()
                    continue
                sink.sendall(data)
        if self.silent.is_set():  # the real server giving up on a connection is not passed on either
            return
        for s in (source, sink):
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)

    def answer(self) -> None:
        """Back as after a restart: what was left waiting is closed, and new connections are served."""
        self.stop()
        self.silent.clear()
        self.start()


class Pull:
    """One source and the folder its connector writes into."""

    def __init__(self, lab: "LanesLab", source_id: int, project: int, state: Path, token: str, marker: str):
        self.lab, self.id, self.project, self.state, self.token, self.marker = lab, source_id, project, state, token, marker

    def pids(self, run: int = 1) -> dict[str, int]:
        file = self.state / "pids"
        found = [line.split() for line in file.read_text().splitlines()] if file.exists() else []
        made = {kind: int(pid) for kind, at, pid in found if int(at) == run}
        for pid in made.values():
            self.lab.started.setdefault(pid, lstart(pid))
        return made

    def said(self, run: int = 1) -> dict[str, Any]:
        return json.loads((self.state / f"run-{run}.json").read_text())

    def go(self) -> None:
        (self.state / "go").touch()

    def defer(self, queue: str = LANE) -> int:
        return self.lab.defer("pull_source", queue=queue, lock=f"source:{self.id}", source_id=self.id, started_by="manual")

    def runs(self) -> list[Any]:
        return self.lab.sql("SELECT * FROM source_runs WHERE source_id = :i ORDER BY id", i=self.id)

    def done(self) -> list[Any]:
        return [r for r in self.runs() if r.status == "done"]

    def stored(self) -> set[str]:
        rows = self.lab.sql("SELECT external_id FROM call_logs WHERE project_id = :p", p=self.project)
        found = {r[0] for r in rows}
        assert len(found) == len(rows), "a conversation was stored twice"
        return found

    def cursor(self) -> datetime:
        at = datetime.fromisoformat(str(self.lab.one("SELECT cursor->>'last_cutoff' FROM sources WHERE id = :i", i=self.id)))
        return at.astimezone(timezone.utc)


def lanes(*numbers: int) -> set[str]:
    return {f"lane-{i}" for i in range(*numbers)}


class LanesLab(Lab):
    def __init__(self) -> None:
        super().__init__()
        self.connectors = Path(self.data_dir) / "connectors"
        self.connectors.mkdir()
        (self.connectors / "b32_probe.py").write_text(PROBE)
        self.release = Path(self.data_dir) / "release"
        self.phone = Path(self.data_dir) / "phone-answered"
        self.started: dict[int, str] = {}  # pid -> when it began, of every process a connector told of
        self.pulls: list[Pull] = []
        self.began_at = (now() - timedelta(days=1)).replace(microsecond=0)  # every source's first last_cutoff

    def log(self) -> str:
        return (Path(self.data_dir) / "worker.log").read_text(errors="replace")  # a connector may have written bytes

    def worker(self, queue: str = "fast", *more: str, **over: str) -> subprocess.Popen[bytes]:
        over = {"CONNECTORS_PATH": str(self.connectors), "STUCK_RELEASE": str(self.release), "VAULT_KEY": self.vault_key, **over}
        env = self.env(CALLS_FILE=str(self.calls_file), PYTHONPATH=os.pathsep.join([str(HERE), str(BACKEND)]), TMPDIR=self.data_dir, **over)
        log = open(Path(self.data_dir) / "worker.log", "ab")  # noqa: SIM115 - the child keeps it
        made = subprocess.Popen([sys.executable, "-m", "b3_2_child", "--queue", queue, *more], cwd=BACKEND, env=env, stdout=log, stderr=log, start_new_session=True)
        log.close()
        self.workers.append(made)
        return made

    def pull(self, *, project: int | None = None, evaluate: bool = False, **config: Any) -> Pull:
        project = project or self.project()
        state = Path(self.data_dir) / f"state-{secrets.token_hex(4)}"
        state.mkdir()
        token, marker = f"b32-token-{secrets.token_hex(8)}", f"b32-row-{secrets.token_hex(8)}"
        secret = Fernet(self.vault_key.encode()).encrypt(json.dumps({"token": token}).encode()).decode()
        credential = self.add(Credential(project_id=project, provider="connector", name=f"c-{secrets.token_hex(4)}", secret_enc=secret, hint="token", meta={}))
        base = (now() - timedelta(hours=1)).replace(microsecond=0)
        config = {"state": str(state), "base": base.isoformat(), "marker": marker, "token_sha": hashlib.sha256(token.encode()).hexdigest(), **config}
        source_id = self.add(Source(project_id=project, name=f"s-{secrets.token_hex(4)}", connector="b32_probe", config=config, credential_id=credential,
                                    quiet_window_minutes=20, enabled=False, evaluate=evaluate, cursor={"last_cutoff": self.began_at.isoformat()}))
        made = Pull(self, source_id, project, state, token, marker)
        self.pulls.append(made)
        return made

    def ran_apart(self, pull: Pull, worker: subprocess.Popen[bytes], *kinds: str) -> dict[str, int]:
        """Waits for the first run's processes, and holds that the connector is not the worker itself."""
        kinds = kinds or ("child",)

        def found():
            assert worker.poll() is None, f"the worker ended with {worker.poll()}\n{self.log()[-3000:]}"
            made = pull.pids()
            return made if set(kinds) <= set(made) else None

        made = self.until(found, 60, "the connector to begin")
        assert made["child"] != worker.pid, "connector.fetch ran inside the worker process, not in a child of its own"
        return made

    def ask(self, task: jobs.TaskName, **args: Any) -> None:
        """Enqueued as the app does, so the queue, lock and priority are the ones jobs.JOBS gives."""
        with sessionmaker(self.engine, autoflush=False)() as db:
            assert jobs.enqueue(db, task, **args)
            db.commit()

    def voice_agent(self, project: int) -> int:
        """An agent with a draft in UAT: `run_uat` on it writes the prompt (stand-in "prompt"), then phones."""
        agent = self.add(Agent(project_id=project, name=f"Helpline {secrets.token_hex(3)}", provider="elevenlabs",
                               provider_config={"agent_id": "live-agent", "uat": {"agent_id": "uat-copy"}}))
        self.add(AgentVersion(project_id=project, agent_id=agent, number=2, prompt="Answer questions.", status="draft", source="fix", issue_ids=[],
                              test={"uat": {"status": "running", "steps": [], "sim_ids": []}, "confirm": {"status": "running", "steps": [], "sim_ids": []}}))
        return agent

    def call_in_progress(self, queue: str) -> int:
        """A test call on a worker started with PHONE_RELEASE=lab.phone: it goes on until that file exists. Its job."""
        project = self.project()
        agent = self.voice_agent(project)
        sim = self.add(SimRun(project_id=project, agent_id=agent, environment="production", purpose="manual", scenario="", script=["Hello"], variables={}))
        return self.defer("run_simulation", queue=queue, lock=f"b32-call:{sim}", sim_id=sim)

    def unstored(self, project: int, count: int) -> None:
        """`count` payloads that were received ten minutes ago and never stored."""
        ran = subprocess.run([sys.executable, "-c", UNSTORED, str(project), str(count)], cwd=BACKEND, env=self.env(), capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stderr[-3000:]
        aged = self.sql("UPDATE raw_payloads SET received_at = now() - interval '10 minutes' WHERE project_id = :p RETURNING id", p=project)
        assert len(aged) == count

    def deleted(self, project: int, months: int) -> None:
        """One conversation deleted in each of `months` months, its files gone, its rows not yet erased from ClickHouse."""
        for i in range(months):
            at = now() - timedelta(days=40 + 31 * i)
            self.add(DeletedConversation(project_id=project, source="api", external_id_sha256=hashlib.sha256(f"gone-{i}".encode()).hexdigest(),
                                         conversation_id=1_000_000 + i, started_at=at, reason=DeletionReason.USER, files_removed_at=now()))

    def rescore(self, project: int, metric: int) -> None:
        ran = subprocess.run([sys.executable, "-c", RESCORE, str(project), str(metric)], cwd=BACKEND, env=self.env(), capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stderr[-3000:]

    def statuses(self, task: str) -> list[str]:
        return [r.s for r in self.sql("SELECT status::text AS s FROM procrastinate_jobs WHERE task_name = :t ORDER BY id", t=task)]

    def connections(self, queue: str) -> int:
        from app.worker import name_of

        return self.one("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND application_name = :n", n=name_of(queue)) or 0  # pyright: ignore[reportArgumentType]

    def close(self) -> None:
        for pull in self.pulls:
            for run in range(1, 8):
                pull.pids(run)  # also those no test looked at
        for pid, began in self.started.items():
            if began and pid not in {w.pid for w in self.workers} and lstart(pid) == began:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for worker in self.workers:
            worker.poll()  # collects one that already ended: macOS refuses to signal a group that is only its remains
        super().close()


@pytest.fixture()
def lanes_lab() -> Iterator[LanesLab]:
    made = LanesLab()
    try:
        made.migrate()
        yield made
    finally:
        made.close()
