# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""PR 4A §1: at most N conversations per pull (`max_conversations_per_run`, 1..2000, default 500).

Black box: HTTP, `app.services.pull.pull_source`, the stored rows, and one connector that does what its config says. All
data is synthetic. Small numbers stand for "1,200 new conversations, limit 500". A test marked GUARD passes without the
change and keeps the change from breaking what already works; every other test fails without it."""
import contextlib
import json
import os
import secrets
import threading
import time
from datetime import timedelta
from pathlib import Path

import pytest
from test_b2_1_support import client  # noqa: F401
from test_b2_4a_support import as_utc, calls, cursor_of, now, old_base, pg, run_pull, runs, source
from test_b2_4b_routes_and_workers_contract import Admin, export, listed_source

WARNING = "Reached the {}-conversation per-run safety cap — remaining conversations will be picked up next run, or raise the limit in settings"
KEY = "max_conversations_per_run"

CONNECTOR = '''
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from hyprel_ingest import Conversation, OtlpTraces, PullConnector, Turn
from pydantic import BaseModel, ConfigDict


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a key of ours that reached the connector would fail the run
    state: str
    base: str
    count: int = 0
    orders: list[list[int]] = []  # the order of each run; the last repeats
    reject: list[int] = []        # items the gate refuses
    changed: list[int] = []       # items that have grown a turn
    boom_after: int = -1          # raise when this many are out
    wait_after: int = -1          # wait for the file `go` when this many are out
    hang_after: int = -1          # start a process of its own and sleep when this many are out
    traces: dict | None = None    # one export, sent before the conversations
    untimed: bool = False         # turns without times, which a run warns of
    churn: bool = False           # every read gives every conversation another text
    exports: list[dict] = []      # trace exports, each an item of its own
    renumber: bool = False        # every read gives every export new trace and span ids


class CapProbe(PullConnector[Config]):
    name = "cap_probe"
    description = "synthetic"
    Config = Config
    sample_rows = [{"i": 0}]

    def fetch(self, config, secrets, cursor, cutoff):
        state = Path(config.state)
        run = self.read = len(list(state.glob("run-*"))) + 1
        (state / f"run-{run}.json").write_text(json.dumps({"config": config.model_dump(), "cursor": cursor.model_dump(mode="json"),
                                                           "pid": os.getpid()}))
        if config.traces:
            yield OtlpTraces(payload=config.traces)
        for sent, payload in enumerate(config.exports):
            self.pause(config, state, sent)
            if config.renumber:
                made = hashlib.sha256(f"{run}-{sent}".encode()).hexdigest()
                for resource in payload["resourceSpans"]:
                    for scope in resource["scopeSpans"]:
                        for span in scope["spans"]:
                            span["traceId"], span["spanId"] = made[:32], made[32:48]
            yield OtlpTraces(payload=payload)
        order = config.orders[min(run, len(config.orders)) - 1] if config.orders else range(config.count)
        for sent, i in enumerate(order):
            self.pause(config, state, sent)
            yield from self.build([{"i": i}], config)
        self.pause(config, state, len(order))

    def pause(self, config, state, sent):
        if sent == config.boom_after:
            raise ValueError("synthetic failure")
        if sent == config.wait_after:
            (state / "waiting").touch()
            while not (state / "go").exists():
                time.sleep(0.05)
        if sent == config.hang_after:
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            (state / "grandchild").write_text(str(child.pid))
            time.sleep(20)

    def build(self, rows, config):
        for row in rows:
            i = row["i"]
            ended = datetime.fromisoformat(config.base)
            steps = [Turn(idx=1, role="user", content=f"synthetic question {i}", start_ms=0),
                     Turn(idx=2, role="assistant", content="synthetic answer", start_ms=1000)]
            if i in config.changed:
                steps.append(Turn(idx=3, role="user", content="synthetic follow up", start_ms=2000))
            if config.churn:
                steps[0] = Turn(idx=1, role="user", content=f"synthetic question {i}, read {getattr(self, 'read', 0)}", start_ms=0)
            if config.untimed:
                steps = [s.model_copy(update={"start_ms": None}) for s in steps]
            made = Conversation(source_type="cap_probe", external_id=f"cap-{i}", channel="chat",
                                started_at=ended - timedelta(seconds=30), ended_at=ended, steps=steps)
            if i in config.reject:
                steps[1] = Turn.model_construct(idx=2, kind="turn", role="Advisor", content="synthetic answer", start_ms=1000.0)
                made = made.model_copy(update={"steps": steps})
            yield made
'''


@pytest.fixture(scope="module")
def connectors(tmp_path_factory) -> Path:
    where = tmp_path_factory.mktemp("cap-connectors")
    (where / "cap_probe.py").write_text(CONNECTOR)
    return where


@pytest.fixture(autouse=True)
def deployment(connectors, monkeypatch):
    from app.config import settings

    monkeypatch.setenv("CONNECTORS_PATH", str(connectors))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2] / "backend"))
    monkeypatch.setattr(settings, "connectors_path", type(settings.connectors_path)(connectors))


@pytest.fixture()
def admin(client):
    return Admin(client)


class Src:
    """A source of cap_probe, made over HTTP, and the folder its connector writes into."""

    def __init__(self, admin: Admin, tmp_path: Path, limit: int | None = None, **config):
        self.admin = admin
        self.state = tmp_path / f"state-{secrets.token_hex(4)}"
        self.state.mkdir()
        self.config = {"state": str(self.state), "base": old_base().isoformat(), **config}
        extra = {} if limit is None else {KEY: limit}
        body = admin.source_body(connector="cap_probe", config=self.config, credential_id=None,
                                 start_at=(old_base() - timedelta(hours=1)).isoformat(), **extra)
        made = admin.post("/api/v1/sources", body)
        assert made.status_code == 201, made.text
        self.id, self.created, self.start = made.json()["id"], made.json(), cursor_of(made.json()["id"])

    def run(self):
        """One run that must end well; its `source_runs` row."""
        raised = run_pull(self.id)
        assert raised is None, raised
        return runs(self.id)[-1]

    def stored(self) -> set[str]:
        return set(calls(self.admin.project_id))

    def patch(self, body: dict):
        return self.admin.patch(f"/api/v1/sources/{self.id}", body)

    def limit(self) -> int:
        return listed_source(self.admin, self.id)[KEY]

    def said(self, run: int = 1) -> dict:
        return json.loads((self.state / f"run-{run}.json").read_text())

    def assert_capped(self, run, limit: int):
        assert (run.status, run.error) == ("done", ""), (run.status, run.error)
        # exactly one line about the cap; any other warning of the run stays beside it
        assert [w for w in run.warnings if "safety cap" in w] == [WARNING.format(limit)], run.warnings
        assert cursor_of(self.id) == self.start, "a capped run must leave the cursor"

    def assert_finished(self, run):
        assert (run.status, run.error, run.warnings) == ("done", "", [])
        assert cursor_of(self.id) == as_utc(run.cutoff), "a run that read everything moves the cursor to its cutoff"

    def assert_finished_after_raising(self, limit: int):
        """The next run, with a higher limit, reads the rest and moves the cursor; the limit is still there."""
        assert self.patch({KEY: limit}).status_code == 200
        self.assert_finished(self.run())
        assert self.limit() == limit
        [row] = pg("SELECT cursor FROM sources WHERE id = :i", i=self.id)
        assert row.cursor[KEY] == limit, "the run that moved the cursor lost the limit"


def ids(*numbers: int) -> set[str]:
    return {f"cap-{i}" for i in range(*numbers)}


def test_the_backlog_is_taken_limit_by_limit_and_only_the_last_run_moves_the_cursor(admin, tmp_path):
    src = Src(admin, tmp_path, limit=7, count=17)
    first = src.run()
    assert (first.accepted, first.skipped, src.stored()) == (7, 0, ids(7))
    src.assert_capped(first, 7)
    second = src.run()
    assert (second.accepted, second.skipped, src.stored()) == (7, 7, ids(14))
    src.assert_capped(second, 7)
    third = src.run()
    assert (third.accepted, third.skipped, src.stored()) == (3, 14, ids(17))
    src.assert_finished(third)
    listed = listed_source(admin, src.id)
    assert listed["latest_run"]["warnings"] == []
    assert [r["warnings"] for r in admin.get(f"/api/v1/sources/{src.id}/runs").json()] == [[], [WARNING.format(7)], [WARNING.format(7)]]


def test_a_limit_above_one_batch_is_exact(admin, tmp_path):
    """Runs store 50 at a time: the last batch is cut to what is left."""
    src = Src(admin, tmp_path, limit=60, count=130)
    first = src.run()
    assert (first.accepted, src.stored()) == (60, ids(60))
    src.assert_capped(first, 60)
    second = src.run()
    assert (second.accepted, second.skipped, src.stored()) == (60, 60, ids(120))
    src.assert_capped(second, 60)
    src.assert_finished(src.run())
    assert src.stored() == ids(130)


@pytest.mark.parametrize("limit", [1, 7, 50, 60])
def test_exactly_at_the_limit_is_a_normal_finish(admin, tmp_path, limit):
    """GUARD: passes without the change."""
    src = Src(admin, tmp_path, limit=limit, count=limit)
    run = src.run()
    assert (run.accepted, src.stored()) == (limit, ids(limit))
    src.assert_finished(run)


@pytest.mark.parametrize("kind", ["rejected", "skipped"])
def test_one_more_item_of_any_kind_caps_the_run(admin, tmp_path, kind):
    """After the limit is reached the connector has one more item, which would not itself count."""
    if kind == "rejected":
        src = Src(admin, tmp_path, limit=4, count=5, reject=[4])
    else:
        src = Src(admin, tmp_path, limit=4, orders=[[0, 1, 2, 3, 0]])
    run = src.run()
    assert (run.accepted, src.stored()) == (4, ids(4))
    src.assert_capped(run, 4)


def test_skipped_and_rejected_items_do_not_count(admin, tmp_path):
    src = Src(admin, tmp_path, limit=5, count=20, reject=[5, 6, 7])
    first = src.run()
    assert (first.accepted, src.stored()) == (5, ids(5))
    src.assert_capped(first, 5)
    second = src.run()
    assert (second.accepted, second.skipped, second.rejected) == (5, 5, 3)
    assert src.stored() == ids(5) | ids(8, 13)
    src.assert_capped(second, 5)


def test_a_capped_run_keeps_its_other_warnings(admin, tmp_path):
    src = Src(admin, tmp_path, limit=3, count=5, untimed=True)
    run = src.run()
    src.assert_capped(run, 3)
    assert sorted(run.warnings) == sorted(["3 conversations have no turn times", WARNING.format(3)]), run.warnings
    assert sorted(listed_source(admin, src.id)["latest_run"]["warnings"]) == sorted(run.warnings)


def test_a_changed_conversation_does_not_count(admin, tmp_path):
    src = Src(admin, tmp_path, limit=5, count=8)
    src.assert_capped(src.run(), 5)
    answer = src.patch({"config": {**src.config, "changed": [0, 1]}, KEY: 2})
    assert answer.status_code == 200, answer.text
    run = src.run()
    assert (run.updated, run.accepted, run.skipped) == (2, 2, 3)
    assert src.stored() == ids(7)
    src.assert_capped(run, 2)


def test_conversations_that_change_on_every_read_never_hold_the_source(admin, tmp_path):
    src = Src(admin, tmp_path, limit=2, count=5, churn=True)
    first = src.run()
    assert (first.accepted, first.updated, src.stored()) == (2, 0, ids(2))
    src.assert_capped(first, 2)
    second = src.run()
    assert (second.accepted, second.updated, src.stored()) == (2, 2, ids(4))
    src.assert_capped(second, 2)
    third = src.run()
    assert (third.accepted, third.updated, src.stored()) == (1, 4, ids(5))
    src.assert_finished(third)


def test_trace_conversations_read_again_with_scoring_off_never_hold_the_source(admin, tmp_path):
    """Five exports of one conversation with spoken turns each, `evaluate` false (`Admin.source_body`)."""
    sessions = [f"cap-again-{i}" for i in range(5)]
    src = Src(admin, tmp_path, limit=2, exports=[traces(s) for s in sessions])
    for new, held in ((2, 2), (2, 4)):
        run = src.run()
        assert (run.accepted, src.stored()) == (new, set(sessions[:held]))
        src.assert_capped(run, 2)
    last = src.run()
    assert (last.accepted, src.stored()) == (1, set(sessions))
    src.assert_finished(last)


def test_sessions_with_new_trace_ids_on_every_read_never_hold_the_source(admin, tmp_path):
    """A conversation is new when its session was not stored before, whatever its trace ids."""
    sessions = [f"cap-renumbered-{i}" for i in range(5)]
    src = Src(admin, tmp_path, limit=2, exports=[traces(s) for s in sessions], renumber=True)
    for held in (2, 4):
        run = src.run()
        assert (run.accepted, src.stored()) == (2, set(sessions[:held]))
        src.assert_capped(run, 2)
    last = src.run()
    assert (last.accepted, src.stored()) == (1, set(sessions))
    src.assert_finished(last)


def key_headers(project_id: int) -> dict:
    """An admin API key of the project, for live trace intake."""
    from app.db import session_scope
    from app.models import ApiKey
    from app.security import hash_token, new_token

    raw = new_token("cb_")
    with session_scope() as db:
        db.add(ApiKey(project_id=project_id, name="cap-live", prefix=raw[:7], key_hash=hash_token(raw), scope="admin"))
    return {"X-API-Key": raw}


def live(admin: Admin, *sessions: str) -> None:
    """The sessions arrive by live trace intake, with trace ids of their own, and are stored."""
    before = len(calls(admin.project_id))
    answer = admin.http.post("/v1/traces", json=traces(*sessions), headers=key_headers(admin.project_id))
    assert answer.status_code == 200, answer.text
    wait(lambda: len(calls(admin.project_id)) == before + len(sessions), "live intake to store the sessions")


def stored_rows(project_id: int) -> list[str]:
    return sorted(r[0] for table in ("call_logs", "spans")
                  for r in pg(f"SELECT row_to_json(held_row)::text FROM {table} held_row WHERE project_id = :p", p=project_id))


def trace_source(admin: Admin, tmp_path: Path, sessions: list[str], **config) -> Src:
    """Each session is an export, and an item, of its own."""
    return Src(admin, tmp_path, limit=2, exports=[traces(s) for s in sessions], **config)


@pytest.mark.parametrize("earlier", [(0, 1), (1, 3)], ids=["first-in-line", "in-between"])
def test_sessions_live_intake_stored_earlier_take_no_part_of_the_limit(admin, tmp_path, earlier):
    sessions = [f"cap-live-{i}" for i in range(5)]
    live(admin, *[sessions[i] for i in earlier])
    src = trace_source(admin, tmp_path, sessions)
    first = src.run()
    assert first.accepted == 2
    src.assert_capped(first, 2)
    last = src.run()
    assert last.accepted == 1
    src.assert_finished(last)
    assert src.stored() == set(sessions)


def test_the_same_sessions_in_another_project_are_new_here(admin, client, tmp_path):
    sessions = [f"cap-elsewhere-{i}" for i in range(5)]
    other = Admin(client)
    live(other, *sessions)
    theirs = stored_rows(other.project_id)
    src = trace_source(admin, tmp_path, sessions)
    for held in (2, 4):
        run = src.run()
        assert (run.accepted, src.stored()) == (2, set(sessions[:held]))
        src.assert_capped(run, 2)
    last = src.run()
    assert (last.accepted, src.stored()) == (1, set(sessions))
    src.assert_finished(last)
    assert stored_rows(other.project_id) == theirs, "the other project's rows were touched"


@pytest.mark.parametrize("kind", ["conversations", "traces", "traces-with-new-ids"])
def test_a_deleted_conversation_stays_deleted_and_takes_no_part_of_the_limit(admin, tmp_path, kind):
    if kind == "conversations":
        sessions = [f"cap-{i}" for i in range(5)]
        src = Src(admin, tmp_path, limit=2, count=5)
    else:
        sessions = [f"cap-deleted-{i}" for i in range(5)]
        src = trace_source(admin, tmp_path, sessions, renumber=kind == "traces-with-new-ids")
    src.assert_capped(src.run(), 2)
    gone = sessions[0]
    answer = admin.delete(f"/api/v1/calls/{calls(admin.project_id)[gone]}")
    assert answer.status_code in (200, 204), answer.text
    second = src.run()
    assert (second.accepted, src.stored()) == (2, set(sessions[1:4]))
    src.assert_capped(second, 2)
    last = src.run()
    assert (last.accepted, src.stored()) == (1, set(sessions[1:]))
    src.assert_finished(last)


@pytest.mark.parametrize("renumber", [False, True], ids=["same-trace-ids", "new-trace-ids"])
def test_sessions_whose_ids_masking_replaces_never_hold_the_source(admin, tmp_path, monkeypatch, renumber):
    from app.config import settings

    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "cap-contract-key")
    phones = [f"987650123{i}" for i in range(5)]
    src = trace_source(admin, tmp_path, phones, renumber=renumber)
    held: set[str] = set()
    for total in (2, 4):
        run = src.run()
        assert (run.accepted, len(src.stored())) == (2, total)
        assert held <= src.stored()
        held = src.stored()
        src.assert_capped(run, 2)
    last = src.run()
    assert (last.accepted, len(src.stored())) == (1, 5)
    assert held <= src.stored()
    src.assert_finished(last)
    assert not [(phone, stored) for phone in phones for stored in src.stored() if phone in stored], src.stored()


@pytest.mark.parametrize("follower", ["a-new-session", "a-stored-session"])
def test_an_export_of_four_sessions_is_stored_whole_and_the_end_is_reached(admin, tmp_path, follower):
    sessions = [f"cap-four-{i}" for i in range(4)]
    after = "cap-four-later" if follower == "a-new-session" else sessions[0]
    src = Src(admin, tmp_path, limit=2, exports=[traces(*sessions), traces(after)])
    first = src.run()
    assert (first.accepted, src.stored()) == (4, set(sessions))
    src.assert_capped(first, 2)
    last = src.run()
    assert (last.accepted, src.stored()) == (int(follower == "a-new-session"), {*sessions, after})
    src.assert_finished(last)


def test_any_order_from_the_connector_gets_everything_in_the_end(admin, tmp_path):
    orders = [[11, 3, 16, 0, 8, 14, 5, 1, 12, 9, 2, 15, 6, 13, 4, 10, 7],
              [7, 10, 4, 13, 6, 15, 2, 9, 12, 1, 5, 14, 8, 0, 16, 3, 11],
              [5, 0, 7, 16, 2, 11, 4, 9, 14, 3, 13, 8, 1, 6, 15, 10, 12]]
    src = Src(admin, tmp_path, limit=7, orders=orders)
    src.assert_capped(src.run(), 7)
    assert src.stored() == {f"cap-{i}" for i in orders[0][:7]}
    second = src.run()
    assert second.accepted == 7
    src.assert_capped(second, 7)
    third = src.run()
    assert third.accepted == 3
    src.assert_finished(third)
    assert src.stored() == ids(17)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    with contextlib.suppress(ChildProcessError):
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    stat = Path(f"/proc/{pid}/stat")
    return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z" if stat.exists() else True


def test_a_capped_run_stops_the_connector_and_leaves_no_process(admin, tmp_path):
    """The connector sleeps 20 seconds after one item more than the limit: the run does not wait for it, and neither the
    connector nor the process it started is left."""
    src = Src(admin, tmp_path, limit=4, count=40, hang_after=5)
    began = time.monotonic()
    run = src.run()
    took = time.monotonic() - began
    src.assert_capped(run, 4)
    assert (run.accepted, src.stored()) == (4, ids(4))
    assert took < 15, f"the run waited {took:.0f}s for a connector it had no use for"
    pids = [src.said()["pid"]]
    if (src.state / "grandchild").exists():  # the run may stop the connector before it gets that far
        pids.append(int((src.state / "grandchild").read_text()))
    deadline = time.monotonic() + 5
    while any(alive(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not [p for p in pids if alive(p)], "a process of the connector outlived the run"


def test_a_connector_error_before_the_limit_is_still_a_failed_run(admin, tmp_path):
    """GUARD: passes without the change."""
    src = Src(admin, tmp_path, limit=7, count=17, boom_after=3)
    assert run_pull(src.id) is not None
    [run] = runs(src.id)
    assert (run.status, run.warnings) == ("failed", [])
    assert run.error.startswith("ValueError at cap_probe.py:")
    assert cursor_of(src.id) == src.start


def test_an_error_the_connector_would_raise_after_the_limit_is_never_reached(admin, tmp_path):
    src = Src(admin, tmp_path, limit=3, count=17, boom_after=5)
    run = src.run()
    assert (run.accepted, src.stored()) == (3, ids(3))
    src.assert_capped(run, 3)


def traces(*sessions: str) -> dict:
    return {"resourceSpans": [group for s in sessions for group in export(s)["resourceSpans"]]}


def test_one_export_of_several_conversations_is_stored_whole_even_past_the_limit(admin, tmp_path):
    sessions = [f"cap-trace-{i}" for i in range(4)]
    src = Src(admin, tmp_path, limit=2, count=1, traces=traces(*sessions))
    run = src.run()
    assert (run.accepted, src.stored()) == (4, set(sessions))
    src.assert_capped(run, 2)


def test_an_export_that_passes_the_limit_with_nothing_after_it_is_a_normal_finish(admin, tmp_path):
    """GUARD: passes without the change."""
    sessions = [f"cap-alone-{i}" for i in range(4)]
    src = Src(admin, tmp_path, limit=2, count=0, traces=traces(*sessions))
    run = src.run()
    assert (run.accepted, src.stored()) == (4, set(sessions))
    src.assert_finished(run)


def test_the_limit_is_between_1_and_2000_and_500_unless_said(admin, tmp_path):
    assert Src(admin, tmp_path).created[KEY] == 500
    for good in (1, 2000):
        src = Src(admin, tmp_path, limit=good)
        assert src.created[KEY] == good and src.limit() == good
    for bad in (0, 2001, -1):
        body = admin.source_body(connector="cap_probe", config={"state": "x", "base": old_base().isoformat()}, credential_id=None,
                                 **{KEY: bad})
        answer = admin.post("/api/v1/sources", body)
        assert answer.status_code == 422, f"{bad}: {answer.status_code} {answer.text}"
    src = Src(admin, tmp_path, limit=7)
    for bad in (0, 2001, -1):
        answer = src.patch({KEY: bad})
        assert answer.status_code == 422, f"{bad}: {answer.status_code} {answer.text}"
    assert src.limit() == 7
    for good in (2000, 1):
        answer = src.patch({KEY: good})
        assert answer.status_code == 200 and answer.json()[KEY] == good, answer.text


def test_a_patch_that_leaves_the_limit_out_keeps_it_and_a_patch_of_it_keeps_the_cursor(admin, tmp_path):
    src = Src(admin, tmp_path, limit=7)
    renamed = src.patch({"name": f"renamed-{secrets.token_hex(3)}"})
    assert renamed.status_code == 200 and renamed.json()[KEY] == 7, renamed.text
    changed = src.patch({KEY: 9})
    assert changed.status_code == 200 and changed.json()[KEY] == 9, changed.text
    assert cursor_of(src.id) == src.start and as_utc(changed.json()["last_cutoff"]) == src.start


def test_the_limit_is_kept_beside_the_cursor_and_never_reaches_the_connector(admin, tmp_path):
    src = Src(admin, tmp_path, limit=3, count=5)
    src.assert_capped(src.run(), 3)
    listed = listed_source(admin, src.id)
    assert listed["config"] == src.config and listed[KEY] == 3
    [row] = pg("SELECT config, cursor FROM sources WHERE id = :i", i=src.id)
    assert KEY not in row.config
    assert row.cursor[KEY] == 3 and "last_cutoff" in row.cursor
    said = src.said()
    assert KEY not in said["config"] and KEY not in said["cursor"], said
    src.assert_finished_after_raising(10)


def test_an_older_source_without_the_key_reads_500(admin, tmp_path):
    state = tmp_path / "older"
    state.mkdir()
    made = source(admin.project_id, "cap_probe", {"state": str(state), "base": old_base().isoformat(), "count": 501},
                  last_cutoff=old_base() - timedelta(hours=1))
    assert listed_source(admin, made)[KEY] == 500
    assert run_pull(made) is None
    [run] = runs(made)
    assert (run.accepted, run.warnings) == (500, [WARNING.format(500)])
    assert cursor_of(made) == as_utc(run.last_cutoff), "a capped run must leave the cursor"


class Running:
    """`pull_source` on a thread of its own, held by the connector until `go`."""

    def __init__(self, src: Src):
        self.src, self.raised = src, []
        self.thread = threading.Thread(target=lambda: self.raised.append(run_pull(src.id)), daemon=True)
        self.thread.start()
        wait(lambda: (src.state / "waiting").exists() or not self.thread.is_alive(), "the connector to be reading")
        assert self.thread.is_alive(), self.raised

    def finish(self):
        (self.src.state / "go").touch()
        self.thread.join(60)
        assert not self.thread.is_alive(), "the run did not end"
        return runs(self.src.id)[-1]


def wait(check, what: str, seconds: float = 30.0):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, f"timed out waiting for {what}"
        time.sleep(0.05)


def test_a_new_limit_set_during_a_capped_run_applies_from_the_next(admin, tmp_path):
    src = Src(admin, tmp_path, limit=7, count=17, wait_after=2)
    running = Running(src)
    try:
        changed = src.patch({KEY: 2})
        assert changed.status_code == 200, changed.text
    finally:
        run = running.finish()
    assert running.raised == [None]
    assert run.accepted == 7
    src.assert_capped(run, 7)
    assert src.limit() == 2
    following = src.run()
    assert following.accepted == 2
    src.assert_capped(following, 2)


def test_changing_the_limit_during_a_run_is_not_the_cursor_moving(admin, tmp_path):
    src = Src(admin, tmp_path, limit=500, count=5, wait_after=2)
    running = Running(src)
    try:
        changed = src.patch({KEY: 3})
        assert changed.status_code == 200, changed.text
    finally:
        run = running.finish()
    assert running.raised == [None]
    assert run.accepted == 5
    src.assert_finished(run)
    assert src.limit() == 3


def test_the_cursor_moving_during_a_run_still_fails_it(admin, tmp_path):
    """GUARD: passes without the change."""
    src = Src(admin, tmp_path, count=5, wait_after=2)
    running = Running(src)
    try:
        pg("UPDATE sources SET cursor = jsonb_set(cursor::jsonb, '{last_cutoff}', to_jsonb(CAST(:at AS text))) WHERE id = :i",
           at=(now() - timedelta(minutes=45)).isoformat(), i=src.id)
    finally:
        run = running.finish()
    assert run.status == "failed" and run.error.startswith("CursorMoved"), (run.status, run.error)


def blocked_on_a_lock() -> int:
    return pg("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'")[0][0]


def test_a_limit_written_while_a_run_is_finishing_survives_the_run(admin, tmp_path):
    """Another transaction holds the source's row, writes the limit and commits while the run waits to move the cursor."""
    from app.db import engine
    from sqlalchemy import text

    src = Src(admin, tmp_path, limit=50, count=5, wait_after=2)
    running = Running(src)
    try:
        with engine.connect() as conn:
            with conn.begin():
                conn.execute(text("UPDATE sources SET cursor = jsonb_set(cursor::jsonb, '{max_conversations_per_run}', '9') "
                                  "WHERE id = :i"), {"i": src.id})
                (src.state / "go").touch()
                wait(lambda: blocked_on_a_lock() > 0, "the run to reach the source's row")
    finally:
        run = running.finish()
    src.assert_finished(run)
    assert src.limit() == 9, "the run wrote the cursor over the limit"


def test_a_limit_patched_while_a_run_moves_the_cursor_keeps_the_new_cursor(admin, tmp_path):
    """The other way round: a transaction standing for a finishing run holds the row and has moved the cursor."""
    from app.db import engine
    from sqlalchemy import text

    src = Src(admin, tmp_path, limit=50)
    moved = now() - timedelta(minutes=30)
    answers: list = []
    patching = threading.Thread(target=lambda: answers.append(src.patch({KEY: 9})), daemon=True)
    with engine.connect() as conn:
        with conn.begin():
            conn.execute(text("UPDATE sources SET cursor = jsonb_set(cursor::jsonb, '{last_cutoff}', to_jsonb(CAST(:at AS text))) "
                              "WHERE id = :i"), {"at": moved.isoformat(), "i": src.id})
            patching.start()
            wait(lambda: blocked_on_a_lock() > 0 or not patching.is_alive(), "the PATCH to reach the source's row")
    patching.join(30)
    assert answers and answers[0].status_code == 200, answers and answers[0].text
    assert cursor_of(src.id) == moved, "the PATCH wrote the old cursor back"
    assert src.limit() == 9


def test_a_dry_run_is_unchanged_by_the_limit(admin, tmp_path):
    """GUARD: passes without the change."""
    src = Src(admin, tmp_path, limit=1, count=5)
    answer = admin.post(f"/api/v1/sources/{src.id}/dry-run")
    assert answer.status_code == 200, answer.text
    assert len(answer.json()["conversations"]) == 5 and answer.json()["report"]["warnings"] == []
    assert runs(src.id) == []
