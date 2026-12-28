# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Pull connectors: the SDK, `hyprel-connector check`, Dry Run and the runner, end to end from a Postgres table of made-up
support chats (tests/fixtures/turn_pairs.sql) to the conversation page."""
from __future__ import annotations

import json
import logging
import os
import secrets
import signal
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
import pytest
from app import analytics_store, intake_mask, raw_payloads
from app.config import settings
from app.db import engine, session_scope
from app.enums import PayloadStatus, SourceRunStartedBy, SourceRunStatus
from app.eval import judge
from app.main import app
from app.models import Agent, CallLog, Credential, RawPayload, Source, SourceRun
from app.security import encrypt_secret
from app.services import ingest as ingestion
from app.services import pull
from background import idle, worker  # noqa: F401
from conftest import TEST_DB, sign_in
from fastapi.testclient import TestClient
from model_server import judged
from hyprel_ingest import (
    Conversation,
    Cursor,
    PairColumns,
    Turn,
    discover,
    group_rows,
    parse_timestamp,
    turns_from_pairs,
    validate,
    window_params,
)
from sqlalchemy import func, select, text
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[1]
CONNECTORS = ROOT / "selfhost" / "connectors"
FIXTURE = ROOT / "tests" / "fixtures" / "turn_pairs.sql"
DSN = make_url(TEST_DB).set(drivername="postgresql").render_as_string(hide_password=False)
CARD, PHONE = "5555 5555 5555 4444", "9012387654"
NOW = datetime(2026, 1, 5, 11, 0, tzinfo=timezone.utc)
START = NOW - timedelta(hours=2, minutes=20)  # 08:40
CUTOFF = NOW - timedelta(minutes=20)  # 10:40

# what is stored, role by role; chat-ongoing is still inside the quiet window and chat-earlier was read before
EXPECTED = {
    "chat-normal": [("caller", "Where is my parcel?"), ("agent", "It left the warehouse this morning."),
                    ("caller", "When will it arrive?"), ("agent", "By Thursday.")],
    "chat-multi": [("caller", "Can I change the address?"), ("agent", "Yes, you can."), ("agent", "What is the new address?")],
    "chat-backtoback": [("caller", "Hello"), ("caller", "Is someone there?"), ("agent", "Yes, how can I help?")],
    "chat-opened": [("agent", "Do you still need help with your return?")],
    "chat-handoff": [("caller", "I want to talk to a person."), ("agent", "I will bring one in."), ("human_agent", "Hello, this is support."),
                     ("human_agent", "One moment please."), ("human_agent", "Your refund is on its way.")],
    "chat-straddle": [("caller", "My order is late."), ("agent", "Let me look."), ("caller", "Any news?"), ("agent", "It ships today.")],
}
STORED_IDS = {*EXPECTED, "chat-private"}

# a connector over rows given as JSON, for the runner's rules: {"rows": [{"id", "at", "text"}]} in the settings
LISTED = '''
from datetime import datetime, timezone
from pydantic import BaseModel, ConfigDict
from hyprel_ingest import Conversation, PullConnector, Turn, parse_timestamp

class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[dict] = []
    boom: str = ""

class Listed(PullConnector[Config]):
    name = "listed"
    Config = Config
    sample_rows = [{"id": "a", "at": "2026-01-05T09:00:00+00:00", "text": "hi"}]

    def fetch(self, config, secrets, cursor, cutoff):
        print("a row the connector printed")
        yield from self.build(config.rows, config)
        if config.boom:
            raise RuntimeError("could not log in with " + config.boom)

    def build(self, rows, config):
        for row in rows:
            at = parse_timestamp(row["at"])
            turn = Turn(role="user", content=row["text"], start_ms=0.0)
            if "role" in row:
                turn.role = row["role"]
            yield Conversation(source_type="listed", external_id=row["id"], channel="chat", started_at=at, ended_at=at,
                               metadata=row.get("metadata", {}), steps=[turn])
'''


def row(external_id: str, at: datetime = NOW - timedelta(hours=1), **extra):
    return {"id": external_id, "at": at.isoformat(), "text": "Where is my parcel?", **extra}


@pytest.fixture()
def client(monkeypatch):
    asked: list[str] = []

    async def chat_turn(*args, **kwargs):
        asked.append(json.dumps([args, kwargs], default=str))
        return judged()

    monkeypatch.setattr(judge, "chat_turn", chat_turn)
    monkeypatch.setattr(settings, "openai_api_key", "not-a-real-key")  # the judge is stood in for above
    with TestClient(app) as c:
        sign_in(c, f"Pull {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        c.asked = asked
        yield c


@pytest.fixture()
def chats():
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(FIXTURE.read_text())
    yield
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("DROP TABLE support_chat_turns")


@pytest.fixture()
def listed(tmp_path):
    (tmp_path / "listed.py").write_text(LISTED)
    return tmp_path


def make_source(pid: int, connector: str, config: dict, *, dsn: str = "", enabled: bool = True, evaluate: bool = True) -> int:
    with session_scope() as db:
        credential_id = None
        if dsn:
            credential = Credential(project_id=pid, provider="connector", name=secrets.token_hex(4), secret_enc=encrypt_secret(json.dumps({"dsn": dsn})),
                                    hint="dsn")
            db.add(credential)
            db.flush()
            credential_id = credential.id
        source = Source(project_id=pid, name=secrets.token_hex(4), connector=connector, config=config, credential_id=credential_id,
                        cursor={"last_cutoff": START.isoformat()}, enabled=enabled, evaluate=evaluate)
        db.add(source)
        db.flush()
        return source.id


def pairs_source(pid: int, **kwargs) -> int:
    return make_source(pid, "turn_pairs", {"table": "support_chat_turns"}, dsn=DSN, **kwargs)


def listed_source(pid: int, rows: list[dict], **kwargs) -> int:
    return make_source(pid, "listed", {"rows": rows}, **{"evaluate": False, **kwargs})


def run(source_id: int, folder: Path, now: datetime = NOW, **kwargs) -> None:
    pull.pull_source(source_id, now=now, connectors_path=folder, **kwargs)


def runs(source_id: int) -> list[SourceRun]:
    with session_scope() as db:
        found = list(db.scalars(select(SourceRun).where(SourceRun.source_id == source_id).order_by(SourceRun.id)))
        db.expunge_all()
        return found


def cursor(source_id: int) -> datetime:
    with session_scope() as db:
        return Cursor.model_validate(db.get_one(Source, source_id).cursor).last_cutoff


def rewind(source_id: int) -> None:
    with session_scope() as db:
        db.get_one(Source, source_id).cursor = {"last_cutoff": START.isoformat()}


def calls(pid: int) -> dict[str, CallLog]:
    with session_scope() as db:
        found = {c.external_id: c for c in db.scalars(select(CallLog).where(CallLog.project_id == pid))}
        db.expunge_all()
        return found


def raw_count(pid: int) -> int:
    with session_scope() as db:
        return db.scalar(select(func.count()).select_from(RawPayload).where(RawPayload.project_id == pid))


def everything(pid: int) -> str:
    """Every Postgres row, ClickHouse row and saved original."""
    import gzip

    from app.db import Base

    with engine.connect() as conn:
        # `sources` is left out: the listed connector's rows are its settings, which stand in for the customer's system
        out = [str(r) for t in Base.metadata.sorted_tables if t.name not in ("pii_policies", "sources") for r in conn.execute(select(t))]
    for table in ("conversations", "conversation_steps", "eval_scores"):
        out.append(str(analytics_store._query(f"SELECT * FROM {table} WHERE project_id = {int(pid)}")))
    out += [gzip.decompress(p.read_bytes()).decode("utf-8", "replace") for p in (settings.data_dir / "raw" / f"p{pid}").rglob("*.gz")]  # this project's: others share the folder
    return "\n".join(out)


def cli(*args: str, folder: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "hyprel_ingest.cli", *args], cwd=ROOT / "backend", capture_output=True, text=True, timeout=120)


@contextmanager
def masked(monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pull-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")
    yield


def test_each_kind_of_row_becomes_its_turns():
    at = datetime(2026, 1, 5, 9, tzinfo=timezone.utc)

    def turns(user: str, bot: str):
        return [(t.role, t.content) for t in turns_from_pairs([{"event_time": at, "user_message": user, "bot_response": bot}], started_at=at)]

    assert turns("hi", "hello") == [("user", "hi"), ("assistant", "hello")]
    assert turns("hi", "A\n\nB") == [("user", "hi"), ("assistant", "A"), ("assistant", "B")]
    assert turns("hi", "") == [("user", "hi")]
    assert turns(" (Bot-Initiated) ", "A") == [("assistant", "A")]
    assert turns("hi", "A\n\n(live agent) B\n\nC") == [("user", "hi"), ("assistant", "A"), ("human_agent", "B"), ("human_agent", "C")]
    assert turns("(LIVE AGENT)", "A\n\n\n\n(live agent)\n\nB") == [("human_agent", "A"), ("human_agent", "B")]
    later = turns_from_pairs([{"t": at + timedelta(seconds=3), "u": "hi", "b": ""}], started_at=at, columns=PairColumns(time="t", user="u", bot="b"))
    assert [(t.idx, t.start_ms) for t in later] == [(1, 3000.0)]


def test_times_groups_and_the_window():
    utc = datetime(2026, 1, 5, 9, tzinfo=timezone.utc)
    assert parse_timestamp("2026-01-05T09:00:00Z") == parse_timestamp(utc.timestamp()) == utc
    assert parse_timestamp("2026-01-05 14:30:00", tz="Asia/Kolkata") == utc
    assert parse_timestamp("2026-01-05T09:00:00+00:00", tz="Asia/Kolkata") == utc
    with pytest.raises(ValueError) as refused:
        parse_timestamp("call me tomorrow")
    assert "tomorrow" not in str(refused.value)
    rows = [{"k": 1}, {"k": 1}, {"k": 2}]
    assert [(key, len(group)) for key, group in group_rows(rows, "k")] == [("1", 2), ("2", 1)]
    with pytest.raises(ValueError):
        list(group_rows([*rows, {"k": 1}], "k"))
    assert window_params(Cursor(last_cutoff=START), CUTOFF) == {"last_cutoff": START, "cutoff": CUTOFF}


def conv(**extra) -> Conversation:
    at = NOW - timedelta(hours=1)
    return Conversation(**{"source_type": "x", "external_id": "a", "started_at": at, "ended_at": at,
                           "steps": [Turn(role="user", content="secret words", start_ms=0)], **extra})


@pytest.mark.parametrize("change,reason,detail", [
    ({}, None, ""),
    ({"external_id": ""}, "missing_external_id", "external_id"),
    ({"ended_at": None}, "outside_window", "ended_at"),
    ({"ended_at": START, "started_at": START}, "outside_window", "ended_at"),
    ({"ended_at": CUTOFF + timedelta(seconds=1)}, "outside_window", "ended_at"),
    ({"started_at": datetime(2026, 1, 5, 9)}, "invalid_conversation", "started_at: must name a time zone"),
    ({"started_at": NOW}, "invalid_conversation", "ended_at: must not be before started_at"),
    ({"steps": []}, "invalid_conversation", "steps: needs at least one turn"),
    ({"steps": [Turn(role="user", content="  ")]}, "invalid_conversation", "steps[0].content"),
    ({"steps": [Turn(role="user", content="hi", start_ms=-1)]}, "invalid_conversation", "steps[0].start_ms"),
    ({"metadata": {"blob": "x" * (5 * 1024 * 1024)}}, "too_large", "5 MB"),
])
def test_the_gate(change, reason, detail):
    bad = conv().model_copy(update=change)
    found = validate(bad, Cursor(last_cutoff=START), CUTOFF, position=12)
    if reason is None:
        assert found == []
        return
    assert (found[0].reason_code, found[0].ref) == (reason, "conversation 12")
    assert detail in found[0].detail and "secret words" not in found[0].detail


def test_the_gate_never_quotes_a_value():
    bad = conv()
    bad.steps[0].role = "Advisor"  # pyright: ignore[reportAttributeAccessIssue]
    found = validate(bad, None, None)
    assert (found[0].reason_code, found[0].detail) == ("unknown_role", "steps[0].role: must be system, user, assistant or human_agent")
    extra = {**conv().model_dump(), "my card 4111": "x"}
    assert validate(extra, None, None)[0].detail == "<field>: is not a field"


def test_discovery_lists_what_cannot_be_used_and_runs_the_rest(tmp_path):
    (tmp_path / "listed.py").write_text(LISTED)
    (tmp_path / "broken.py").write_text("def (:\n")
    (tmp_path / "twice.py").write_text(LISTED.replace('name = "listed"', 'name = "twice"'))
    (tmp_path / "twice_again.py").write_text(LISTED.replace('name = "listed"', 'name = "twice"'))
    (tmp_path / "taken.py").write_text(LISTED.replace('name = "listed"', 'name = "vapi"'))
    (tmp_path / "raises.py").write_text("\nraise RuntimeError('password hunter2')\n")
    (tmp_path / "_shared.py").write_text("raise RuntimeError('not loaded')\n")
    found = {(d.file, d.name): d for d in discover(tmp_path)}
    assert found[("listed.py", "listed")].connector is not None and not found[("listed.py", "listed")].error
    assert found[("broken.py", "broken")].error == "SyntaxError at broken.py:1"
    assert found[("raises.py", "raises")].error == "RuntimeError at raises.py:2"
    assert all(found[(f, "twice")].error and found[(f, "twice")].connector is None for f in ("twice.py", "twice_again.py"))
    assert "taken" in found[("taken.py", "vapi")].error
    assert ("_shared.py", "_shared") not in found and not (tmp_path / "__pycache__").exists()


def test_check_passes_the_reference_connector():
    done = cli("check", str(CONNECTORS / "turn_pairs.py"))
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert (report["accepted"], report["rejected"]) == (2, [])


@pytest.mark.parametrize("old,new,code", [
    ("at = parse_timestamp(row[\"at\"])", "from datetime import datetime\n            at = datetime(2026, 1, 5)", 1),
    ("steps=[turn])", "steps=[turn], unknown=1)", 1),
    ("content=row[\"text\"]", "content=str(__import__('uuid').uuid4())", 1),
    ("at = parse_timestamp(row[\"at\"])", "__import__('socket').create_connection(('localhost', 1))\n            at = parse_timestamp(row[\"at\"])", 1),
    ("def fetch(self, config, secrets, cursor, cutoff):", "def fetch(self, config, secrets, cursor):", 2),
    ('name = "listed"', 'name = "Not A Name"', 2),
])
def test_check_refuses(tmp_path, old, new, code):
    file = tmp_path / "bad.py"
    file.write_text(LISTED.replace(old, new))
    done = cli("check", str(file))
    assert done.returncode == code, done.stdout + done.stderr
    if code == 1:
        json.loads(done.stdout)


def test_from_a_table_to_the_conversation_page(client, chats, monkeypatch, tmp_path):
    with masked(monkeypatch):
        metric = client.post("/api/v1/metrics", json={"name": "Helped", "prompt": "Did it help?"})
        assert metric.status_code in (200, 201), metric.text
        agent = client.post("/api/v1/agents", json={"name": f"Support {secrets.token_hex(3)}", "provider": "vapi"}).json()["id"]
        source_id = pairs_source(client.pid)
        with session_scope() as db:
            db.get_one(Source, source_id).agent_id = agent
        assert cli("check", str(CONNECTORS / "turn_pairs.py")).returncode == 0

        with session_scope() as db:
            dry = pull.dry_run_source(db, db.get_one(Source, source_id), now=NOW, connectors_path=CONNECTORS)
        assert (dry["last_cutoff"], dry["cutoff"]) == (START, CUTOFF)
        assert dry["report"].accepted == len(STORED_IDS) and not dry["report"].rejected
        assert len(dry["conversations"]) == 5
        shown = json.dumps([c.model_dump(mode="json") for c in dry["conversations"]]) + dry["report"].model_dump_json()
        assert CARD not in shown and PHONE not in shown
        assert not calls(client.pid) and not runs(source_id) and not raw_count(client.pid) and cursor(source_id) == START

        run(source_id, CONNECTORS)

        [done] = runs(source_id)
        assert (done.status, done.error, done.accepted, done.rejected, done.started_by) == (
            SourceRunStatus.DONE, "", len(STORED_IDS), 0, SourceRunStartedBy.SCHEDULE)
        assert cursor(source_id) == CUTOFF
        stored = calls(client.pid)
        assert set(stored) == STORED_IDS
        for external_id, expected in EXPECTED.items():
            assert [(t["role"], t["content"]) for t in stored[external_id].transcript] == expected, external_id
        assert {(c.source, c.agent_id, c.channel.value) for c in stored.values()} == {("turn_pairs", agent, "chat")}
        idle()  # scored before what was kept and asked is looked at
        kept = everything(client.pid)
        assert CARD not in kept and PHONE not in kept and not [a for a in client.asked if CARD in a or PHONE in a]
        assert client.asked, "nothing was scored"

        page = client.get(f"/api/v1/calls/{stored['chat-handoff'].id}")
        assert page.status_code == 200, page.text
        assert [(t["role"], t["content"]) for t in page.json()["transcript"]] == EXPECTED["chat-handoff"]
        assert page.json()["status"] == "completed" and page.json()["scores"]

        rewind(source_id)
        asked = len(client.asked)
        run(source_id, CONNECTORS, started_by=SourceRunStartedBy.MANUAL)  # the same window again
        idle()
        again = runs(source_id)[-1]
        assert (again.status, again.accepted, again.updated, again.skipped) == (SourceRunStatus.DONE, 0, 0, len(STORED_IDS))
        assert len(client.asked) == asked


def test_the_window_takes_what_ended_in_it(client, listed):
    ends = {"at-start": START, "after-start": START + timedelta(seconds=1), "at-cutoff": CUTOFF, "after-cutoff": CUTOFF + timedelta(seconds=1)}
    source_id = listed_source(client.pid, [row(k, at) for k, at in ends.items()])
    run(source_id, listed)
    [done] = runs(source_id)
    assert set(calls(client.pid)) == {"after-start", "at-cutoff"}
    assert (done.status, done.accepted, done.rejected) == (SourceRunStatus.DONE, 2, 2)
    assert {r["reason_code"] for r in done.rejections} == {"outside_window"} and cursor(source_id) == CUTOFF


def test_no_conversations_is_done_and_all_rejected_is_not(client, listed):
    empty = listed_source(client.pid, [])
    run(empty, listed)
    [done] = runs(empty)
    assert (done.status, done.accepted, done.rejected) == (SourceRunStatus.DONE, 0, 0) and cursor(empty) == CUTOFF

    some = listed_source(client.pid, [row(f"some-{i}") for i in range(9)] + [row("odd", role="Advisor")])
    run(some, listed)
    [done] = runs(some)
    assert (done.status, done.accepted, done.rejected) == (SourceRunStatus.DONE, 9, 1)
    assert done.rejections[0] == {"ref": "conversation 10", "reason_code": "unknown_role",
                                  "detail": "steps[0].role: must be system, user, assistant or human_agent"}

    none = listed_source(client.pid, [row(f"none-{i}", role="Advisor") for i in range(3)])
    run(none, listed)
    [done] = runs(none)
    assert (done.status, done.rejected) == (SourceRunStatus.FAILED, 3) and cursor(none) == START


def test_a_run_does_not_write_down_the_id_of_a_deleted_conversation(client, listed):
    source_id = listed_source(client.pid, [row("+919876543210")])
    run(source_id, listed)
    [call] = calls(client.pid).values()
    assert client.delete(f"/api/v1/calls/{call.id}").status_code == 200
    again = make_source(client.pid, "listed", {"rows": [row("+919876543210"), row("kept")]}, evaluate=False)
    run(again, listed)
    [done] = runs(again)
    assert (done.accepted, done.rejected) == (1, 1)
    assert [(r["ref"], r["reason_code"]) for r in done.rejections] == [("a deleted conversation", "deleted")]


class Killed(BaseException):
    """The worker process dying: nothing gets to handle it."""


def test_a_run_that_dies_keeps_its_batches_and_not_its_cursor(client, listed, monkeypatch):
    source_id = listed_source(client.pid, [row(f"c{i}") for i in range(130)])
    real = ingestion.ingest_canonical
    seen = []

    def dies(db, project_id, made, **kwargs):
        seen.append(made.external_id)
        if len(seen) == 120:
            raise Killed
        return real(db, project_id, made, **kwargs)

    monkeypatch.setattr(ingestion, "ingest_canonical", dies)
    with pytest.raises(Killed):
        run(source_id, listed)
    assert len(calls(client.pid)) == 100 and not runs(source_id) and cursor(source_id) == START

    monkeypatch.setattr(ingestion, "ingest_canonical", real)
    run(source_id, listed)
    [done] = runs(source_id)
    assert (done.status, done.accepted, done.skipped) == (SourceRunStatus.DONE, 30, 100) and len(calls(client.pid)) == 130


def test_a_last_commit_that_fails_leaves_no_done_row_and_no_cursor(client, listed):
    source_id = listed_source(client.pid, [row("only")])
    with engine.begin() as conn:
        conn.execute(text("CREATE FUNCTION pull_test_refuse() RETURNS trigger LANGUAGE plpgsql AS "
                          "$$ BEGIN IF NEW.status = 'done' THEN RAISE EXCEPTION 'no'; END IF; RETURN NEW; END $$"))
        conn.execute(text("CREATE TRIGGER pull_test BEFORE INSERT ON source_runs FOR EACH ROW EXECUTE FUNCTION pull_test_refuse()"))
    try:
        with pytest.raises(pull.PullFailed):
            run(source_id, listed)
    finally:
        with engine.begin() as conn:
            conn.execute(text("DROP TRIGGER pull_test ON source_runs"))
            conn.execute(text("DROP FUNCTION pull_test_refuse"))
    assert [r.status for r in runs(source_id)] == [SourceRunStatus.FAILED]
    assert cursor(source_id) == START and not calls(client.pid)


def test_another_run_that_moved_the_cursor_fails_this_one(client, listed, monkeypatch):
    source_id = listed_source(client.pid, [row("only")])
    real = ingestion.ingest_canonical

    def moves(*args, **kwargs):
        with session_scope() as db:
            db.get_one(Source, source_id).cursor = {"last_cutoff": (START + timedelta(minutes=1)).isoformat()}
        return real(*args, **kwargs)

    monkeypatch.setattr(ingestion, "ingest_canonical", moves)
    with pytest.raises(pull.PullFailed):
        run(source_id, listed)
    [failed] = runs(source_id)
    assert (failed.status, failed.error) == (SourceRunStatus.FAILED, "CursorMoved") and cursor(source_id) == START + timedelta(minutes=1)


def test_a_failure_tells_the_class_and_line_and_never_the_message(client, listed, caplog):
    secret = "hunter2-secret"
    source_id = make_source(client.pid, "listed", {"rows": [row("only")], "boom": secret})
    with caplog.at_level(logging.DEBUG), pytest.raises(pull.PullFailed):
        run(source_id, listed)
    [failed] = runs(source_id)
    assert failed.status == SourceRunStatus.FAILED and failed.error.startswith("RuntimeError at listed.py:")
    assert cursor(source_id) == START and secret not in caplog.text and secret not in json.dumps(failed.rejections) + failed.error
    with session_scope() as db, pytest.raises(pull.DryRunFailed) as refused:
        pull.dry_run_source(db, db.get_one(Source, source_id), now=NOW, connectors_path=listed)
    assert refused.value.detail.startswith("RuntimeError at listed.py:") and secret not in refused.value.detail


def test_a_connector_that_exits_fails_the_run_and_nothing_else(client, listed):
    import traceback

    secret = "hunter2-secret"
    (listed / "listed.py").write_text(LISTED.replace('raise RuntimeError("could not log in with " + config.boom)',
                                                     'raise SystemExit("could not log in with " + config.boom)'))
    source_id = make_source(client.pid, "listed", {"rows": [row("only")], "boom": secret})
    with pytest.raises(pull.PullFailed) as failed:
        run(source_id, listed)
    told = str(failed.value)
    assert told.startswith("SystemExit at listed.py:")
    shown = "".join(traceback.format_exception(failed.value))
    assert secret not in told + shown and "could not log in" not in shown
    assert [(r.status, r.error) for r in runs(source_id)] == [(SourceRunStatus.FAILED, told)]


def instead_of_its_print(folder: Path, code: str) -> None:
    (folder / "listed.py").write_text(LISTED.replace('print("a row the connector printed")', code))


@pytest.mark.parametrize("code, error", [
    ("__import__('os')._exit(0)", "The connector process ended with code 0"),  # exit 0 without the end mark is not done
    ("__import__('os').kill(__import__('os').getpid(), 9)", "The connector process ran out of memory"),
])
def test_a_connector_process_that_dies_fails_the_run(client, listed, code, error):
    instead_of_its_print(listed, code)
    source_id = listed_source(client.pid, [row("only")])
    with pytest.raises(pull.PullFailed):
        run(source_id, listed)
    assert [(r.status, r.error) for r in runs(source_id)] == [(SourceRunStatus.FAILED, error)]
    assert cursor(source_id) == START and not calls(client.pid)


def test_what_a_connector_prints_corrupts_nothing_and_stalls_nothing(client, listed, capfd):
    instead_of_its_print(listed, "__import__('os').write(1, b'{broken' * 1_000_000); __import__('os').write(2, b'x' * 5_000_000); print('y' * 5_000_000)")
    source_id = listed_source(client.pid, [row("only")])
    run(source_id, listed)
    assert [(r.status, r.accepted) for r in runs(source_id)] == [(SourceRunStatus.DONE, 1)]
    assert "broken" not in "".join(capfd.readouterr())


def test_a_value_json_cannot_hold_rejects_its_conversation_only(client, listed):
    (listed / "listed.py").write_text(LISTED.replace('metadata=row.get("metadata", {})', 'metadata={"v": object()} if row["id"] == "odd" else {}'))
    source_id = listed_source(client.pid, [row("fine"), row("odd")])
    run(source_id, listed)
    [done] = runs(source_id)
    assert (done.status, done.accepted, done.rejected) == (SourceRunStatus.DONE, 1, 1)
    assert [(r["ref"], r["reason_code"]) for r in done.rejections] == [("conversation 2", "invalid_conversation")]


def test_a_run_gives_connector_code_none_of_our_keys(client, listed, monkeypatch):
    for name in ("VAULT_KEY_FILE", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "/nowhere")
    instead_of_its_print(listed, "import os; config.rows[0]['text'] = 'seen: ' + ','.join(sorted(k for k in os.environ "
                                 "if any(n in k for n in ('VAULT_KEY', 'DATABASE_URL', 'CLICKHOUSE_URL', 'API_KEY'))))")
    source_id = listed_source(client.pid, [row("env")])
    run(source_id, listed)
    assert [t["content"] for t in calls(client.pid)["env"].transcript] == ["seen: "]


def test_clickhouse_down_fails_the_run_and_the_retry_stores_once(client, listed, monkeypatch):
    source_id = listed_source(client.pid, [row("only")])
    url = settings.clickhouse_url
    monkeypatch.setattr(analytics_store, "write_steps", lambda *a, **k: (_ for _ in ()).throw(analytics_store.AnalyticsUnavailable("down")))
    with pytest.raises(pull.PullFailed):
        run(source_id, listed)
    assert [(r.status, r.error) for r in runs(source_id)] == [(SourceRunStatus.FAILED, "AnalyticsUnavailable")]
    assert cursor(source_id) == START and settings.clickhouse_url == url
    monkeypatch.undo()
    run(source_id, listed)
    assert runs(source_id)[-1].accepted == 1 and list(calls(client.pid)) == ["only"]


def test_who_is_run_and_when(client, listed, monkeypatch):
    off = listed_source(client.pid, [row("off")], enabled=False)
    run(off, listed)
    assert not runs(off)
    run(off, listed, started_by=SourceRunStartedBy.MANUAL)
    assert [r.started_by for r in runs(off)] == [SourceRunStartedBy.MANUAL]

    on = listed_source(client.pid, [row("on")])
    with pull._one_run(on) as alone:
        assert alone
        run(on, listed)
    assert not runs(on)
    monkeypatch.setattr(settings, "connectors_path", listed)
    pull.poll_sources()
    idle()
    pull.poll_sources()
    idle()
    assert len(runs(on)) == 1 and len(runs(off)) == 1
    later = datetime.now(timezone.utc) + timedelta(minutes=30)
    run(on, listed, now=later)  # done within the interval: a scheduled one returns at once
    assert len(runs(on)) == 1
    with session_scope() as db:  # as if the last run was long ago
        db.get_one(SourceRun, runs(on)[0].id).started_at -= timedelta(minutes=121)
    pull.poll_sources()
    idle()
    assert len(runs(on)) == 2


def test_dry_run_keeps_our_keys_from_connector_code(client, tmp_path, monkeypatch):
    (tmp_path / "nosy.py").write_text(LISTED.replace("yield from self.build(config.rows, config)", (
        "import os\n        names = [k for k in os.environ if 'VAULT_KEY' in k or 'DATABASE_URL' in k or 'CLICKHOUSE_URL' in k]\n"
        "        yield from self.build([{'id': 'env', 'at': cutoff.isoformat(), 'text': 'seen: ' + ','.join(names)}], config)")))
    monkeypatch.setenv("VAULT_KEY_FILE", "/nowhere")
    source_id = make_source(client.pid, "listed", {})
    with session_scope() as db:
        dry = pull.dry_run_source(db, db.get_one(Source, source_id), now=NOW, connectors_path=tmp_path)
    assert [s.content for s in dry["conversations"][0].steps] == ["seen: "]


def test_dry_run_gives_up_after_its_time(client, tmp_path):
    (tmp_path / "slow.py").write_text(LISTED.replace("yield from self.build(config.rows, config)", "__import__('time').sleep(30)\n        yield from []"))
    source_id = make_source(client.pid, "listed", {})
    with session_scope() as db, pytest.raises(pull.DryRunTimeout):
        pull.dry_run_source(db, db.get_one(Source, source_id), now=NOW, connectors_path=tmp_path, timeout_s=3)


def test_a_phone_number_as_an_id_is_the_same_conversation_as_the_webhooks(client, listed, monkeypatch):
    with masked(monkeypatch):
        source_id = listed_source(client.pid, [row(PHONE, metadata={"note": f"call {PHONE}"})])
        run(source_id, listed)
        [(external_id, call)] = calls(client.pid).items()
        live, _ = intake_mask.mask_delivery(client.pid, "observe", {"call_id": PHONE})
        assert external_id == live["call_id"] != PHONE
        assert PHONE not in everything(client.pid)
        assert call.call_metadata["note"].startswith("call [")


def test_long_times_are_not_read_as_numbers_to_mask(client, monkeypatch):
    with masked(monkeypatch):
        body = conv(started_at=START, steps=[Turn(role="user", content="hi", start_ms=200_000_000.0, end_ms=200_000_500.0)])
        out, _ = intake_mask.mask_delivery(client.pid, "canonical", body.model_dump_json().encode())
        assert json.loads(out)["steps"][0]["start_ms"] == 200_000_000.0


def test_traces_become_the_conversation_the_trace_route_makes(client, tmp_path):
    def export(session: str) -> dict:
        def attr(key: str, value: str) -> dict:
            return {"key": key, "value": {"stringValue": value}}

        start = int((NOW - timedelta(hours=1)).timestamp() * 1e9)
        return {"resourceSpans": [{"scopeSpans": [{"spans": [{
            "traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": "llm", "startTimeUnixNano": str(start),
            "endTimeUnixNano": str(start + 10**9),
            "attributes": [attr("session.id", session), attr("openinference.span.kind", "LLM"), attr("llm.input_messages.0.message.role", "user"),
                           attr("llm.input_messages.0.message.content", "Where is my parcel?"),
                           attr("llm.output_messages.0.message.role", "assistant"), attr("llm.output_messages.0.message.content", "On its way.")]}]}]}]}

    assert client.post("/v1/traces", json=export("pushed")).status_code == 200
    (tmp_path / "traced.py").write_text(LISTED.replace("yield from self.build(config.rows, config)", "yield OtlpTraces(payload=config.rows[0])")
                                        .replace("import Conversation,", "import OtlpTraces, Conversation,"))
    source_id = make_source(client.pid, "listed", {"rows": [export("pulled")]}, evaluate=False)
    run(source_id, tmp_path)
    [done] = runs(source_id)
    assert (done.status, done.accepted, done.error) == (SourceRunStatus.DONE, 1, "")
    stored = calls(client.pid)
    said = {k: [(t["role"], t["content"]) for t in c.transcript] for k, c in stored.items()}
    assert said["pulled"] == said["pushed"] != [] and stored["pulled"].source == "otel"
    with session_scope() as db:
        assert db.scalar(select(func.count()).select_from(Agent).where(Agent.project_id == client.pid)) == 0


def tool_export(session: str, output: str = "shipped") -> str:
    """An OTLP export with one tool call of `session`, and nothing said."""
    at = int((NOW - timedelta(hours=1)).timestamp() * 1e9)
    attributes = {"session.id": session, "openinference.span.kind": "TOOL", "tool.name": "lookup_order", "tool_call.id": "tc-1",
                  "output.value": output}
    span = {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": "lookup_order", "startTimeUnixNano": str(at),
            "endTimeUnixNano": str(at + 10**9), "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attributes.items()]}
    return json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]})


def pulled_traces(pid: int, folder: Path, session: str, output: str = "shipped") -> int:
    (folder / "traced.py").write_text(LISTED.replace("yield from self.build(config.rows, config)", "yield OtlpTraces(payload=config.rows[0])")
                                      .replace("import Conversation,", "import OtlpTraces, Conversation,"))
    return make_source(pid, "listed", {"rows": [json.loads(tool_export(session, output))]}, evaluate=False)


def platform_call(pid: int, external_id: str) -> int:
    said = Conversation(source_type="vapi", external_id=external_id, channel="voice", started_at=NOW - timedelta(hours=1),
                        steps=[Turn(role="user", content="Where is my parcel?", start_ms=0.0, end_ms=1000.0)])
    with session_scope() as db:
        call = ingestion.ingest_canonical(db, pid, said, via="webhook", by=None, policy_version=None, evaluate=False).call
        assert call is not None
        return call.id


def payloads(pid: int) -> list[RawPayload]:
    with session_scope() as db:
        found = list(db.scalars(select(RawPayload).where(RawPayload.project_id == pid).order_by(RawPayload.id)))
        db.expunge_all()
        return found


def test_pulled_tool_spans_join_a_platform_conversation_masked(client, tmp_path, monkeypatch):
    call_id = platform_call(client.pid, "c1")
    with masked(monkeypatch):
        source_id = pulled_traces(client.pid, tmp_path, "c1", output=f"card {CARD}, phone {PHONE}")
        run(source_id, tmp_path)
        [done] = runs(source_id)
        assert (done.status, done.accepted, done.rejected, done.error) == (SourceRunStatus.DONE, 1, 0, "")  # new to this source
        assert [(c.id, c.source) for c in calls(client.pid).values()] == [(call_id, "vapi")]
        stored = everything(client.pid)
        assert "lookup_order" in stored and CARD not in stored and PHONE not in stored
    [saved] = payloads(client.pid)
    assert saved.status == PayloadStatus.STORED


def test_pulled_traces_of_a_deleted_conversation_are_not_kept(client, tmp_path, monkeypatch):
    call_id = platform_call(client.pid, "c1")
    assert client.delete(f"/api/v1/calls/{call_id}").status_code < 300
    monkeypatch.setattr(raw_payloads, "purge", lambda ids: None)  # or the row is gone before it can be read
    source_id = pulled_traces(client.pid, tmp_path, "c1")
    run(source_id, tmp_path)
    [done] = runs(source_id)
    assert (done.status, done.accepted, done.updated, done.error) == (SourceRunStatus.DONE, 0, 0, "")
    assert calls(client.pid) == {}
    assert [p.status for p in payloads(client.pid)] == [PayloadStatus.DELETED]


def test_a_partly_merged_conversation_counts_and_keeps_its_payload_for_review(client, tmp_path):
    assert client.post("/v1/traces", json=json.loads(tool_export("c1"))).status_code == 200
    (tmp_path / "listed.py").write_text(LISTED.replace(", start_ms=0.0", ""))  # turns with no times to order by the tool call
    source_id = listed_source(client.pid, [row("c1")])
    run(source_id, tmp_path)
    [done] = runs(source_id)
    assert (done.status, done.accepted, done.updated, done.rejected, done.error) == (SourceRunStatus.DONE, 0, 1, 1, "")
    assert [r["reason_code"] for r in done.rejections] == ["unmergeable_steps"]
    [saved] = [p for p in payloads(client.pid) if p.source == "listed"]
    assert saved.status == PayloadStatus.FAILED and saved.note.startswith("unmergeable_steps")


def test_the_reference_connector_is_the_file_to_copy(tmp_path, client, chats):
    shutil.copy(CONNECTORS / "turn_pairs.py", tmp_path / "copy.py")
    source_id = pairs_source(client.pid, evaluate=False)
    run(source_id, tmp_path)
    assert runs(source_id)[0].accepted == len(STORED_IDS)


@pytest.fixture()
def forked(tmp_path):
    """Where a connector writes the pid of a process it forked off into a session of its own; ended after the test."""
    path = tmp_path / "forked.pid"
    yield path
    if path.exists():
        with suppress(ProcessLookupError):
            os.kill(int(path.read_text()), signal.SIGKILL)


def forks_away(pid_file: Path) -> str:
    """In `fetch`: a process without exec, in a session of its own, which holds the stream open for a minute."""
    return f"""if __import__('os').fork() == 0:
            __import__('os').setsid()
            __import__('pathlib').Path({str(pid_file)!r}).write_text(str(__import__('os').getpid()))
            __import__('time').sleep(60)
            __import__('os')._exit(0)
        while not __import__('os').path.exists({str(pid_file)!r}):
            __import__('time').sleep(0.01)"""


def test_a_forked_process_with_its_own_session_does_not_keep_a_finished_pull_open(client, listed, forked):
    """And nothing the connector had written is lost, though it is more than a pipe holds."""
    instead_of_its_print(listed, forks_away(forked))
    source_id = listed_source(client.pid, [row(f"r{i}", text="where is my parcel " * 100) for i in range(100)])
    began = time.monotonic()
    run(source_id, listed)
    assert time.monotonic() - began < 45
    assert [(r.status, r.accepted) for r in runs(source_id)] == [(SourceRunStatus.DONE, 100)]


def test_a_forked_process_with_its_own_session_does_not_keep_a_dead_connectors_pull_open(client, listed, forked):
    instead_of_its_print(listed, forks_away(forked) + "\n        __import__('os')._exit(3)")
    source_id = listed_source(client.pid, [row("never")])
    began = time.monotonic()
    with pytest.raises(pull.PullFailed):
        run(source_id, listed)
    assert time.monotonic() - began < 45
    assert [(r.status, r.error) for r in runs(source_id)] == [(SourceRunStatus.FAILED, "The connector process ended with code 3")]


def test_a_forked_process_with_its_own_session_does_not_keep_a_pull_open_past_its_limit(client, listed, forked):
    instead_of_its_print(listed, forks_away(forked) + "\n        __import__('time').sleep(60)")
    source_id = listed_source(client.pid, [row("never")])
    halt = pull.Halt()

    def limit():
        while not forked.exists():
            time.sleep(0.05)
        halt.now("Stopped at its limit")

    threading.Thread(target=limit, daemon=True).start()
    began = time.monotonic()
    with pytest.raises(pull.PullFailed):
        run(source_id, listed, halt=halt)
    assert time.monotonic() - began < 30
    assert [(r.status, r.error) for r in runs(source_id)] == [(SourceRunStatus.FAILED, "Stopped at its limit")]


def test_a_forked_copy_of_the_connector_does_not_end_the_stream(client, listed):
    """The copy is through first: what it said counted, and the cursor went past what was never read."""
    instead_of_its_print(listed, """if __import__('os').fork() == 0:
            return
        __import__('time').sleep(1)""")
    source_id = listed_source(client.pid, [row(f"r{i}") for i in range(6)])
    run(source_id, listed)
    assert [(r.status, r.accepted) for r in runs(source_id)] == [(SourceRunStatus.DONE, 6)]


def test_a_connectors_group_is_killed_before_its_process_is_reaped(tmp_path, monkeypatch):
    """A reaped process's number is free for another one, whose group would then be killed."""
    unreaped, real = [], os.killpg

    def killpg(group, number):
        try:
            os.kill(group, 0)  # also succeeds for a process that has ended and is not yet reaped
            unreaped.append(True)
        except ProcessLookupError:
            unreaped.append(False)
        real(group, number)

    monkeypatch.setattr(os, "killpg", killpg)
    with pull._fetching({"connectors_path": str(tmp_path), "connector": "none"}, pull.Halt()):
        deadline = time.monotonic() + 30
        while not unreaped and time.monotonic() < deadline:  # it ends by itself, and its group is killed for that
            time.sleep(0.05)
    assert unreaped and all(unreaped)


def test_a_run_stores_at_most_the_limit_and_the_window_is_read_again(client, listed):
    source_id = listed_source(client.pid, [row(f"c{i}") for i in range(5)])
    assert client.patch(f"/api/v1/sources/{source_id}", json={"max_conversations_per_run": 2}).status_code == 200
    for _ in range(3):
        run(source_id, listed, started_by=pull.SourceRunStartedBy.MANUAL)  # a scheduled one would wait for the poll interval
    assert [(r.status, r.accepted, r.skipped, len(r.warnings)) for r in runs(source_id)] == [
        (SourceRunStatus.DONE, 2, 0, 1), (SourceRunStatus.DONE, 2, 2, 1), (SourceRunStatus.DONE, 1, 4, 0)]
    assert runs(source_id)[0].warnings[0].startswith("Reached the 2-conversation per-run safety cap")
    assert cursor(source_id) > START and len(calls(client.pid)) == 5
    with session_scope() as db:  # moving the cursor kept the limit
        assert db.get_one(Source, source_id).cursor["max_conversations_per_run"] == 2


def test_exactly_the_limit_is_not_capped(client, listed, monkeypatch):
    monkeypatch.setattr(pull, "BATCH", 2)
    source_id = listed_source(client.pid, [row(f"c{i}") for i in range(3)])
    client.patch(f"/api/v1/sources/{source_id}", json={"max_conversations_per_run": 3})
    run(source_id, listed)
    [made] = runs(source_id)
    assert (made.accepted, made.warnings) == (3, []) and cursor(source_id) > START


def test_a_limit_changed_during_a_run_is_kept_and_moves_no_cursor(client, listed, monkeypatch):
    source_id = listed_source(client.pid, [row("only")])
    real = ingestion.ingest_canonical

    def changes(*args, **kwargs):
        assert client.patch(f"/api/v1/sources/{source_id}", json={"max_conversations_per_run": 7}).status_code == 200
        return real(*args, **kwargs)

    monkeypatch.setattr(ingestion, "ingest_canonical", changes)
    run(source_id, listed)
    assert [r.status for r in runs(source_id)] == [SourceRunStatus.DONE] and cursor(source_id) > START
    with session_scope() as db:
        assert db.get_one(Source, source_id).cursor["max_conversations_per_run"] == 7


def test_a_capped_run_keeps_its_other_warnings(client, listed):
    (listed / "listed.py").write_text(LISTED.replace(", start_ms=0.0", ""))  # turns with no times
    source_id = listed_source(client.pid, [row("a"), row("b")])
    client.patch(f"/api/v1/sources/{source_id}", json={"max_conversations_per_run": 1})
    run(source_id, listed)
    [made] = runs(source_id)
    assert made.warnings[0] == "1 conversations have no turn times"
    assert made.warnings[1].startswith("Reached the 1-conversation per-run safety cap") and len(made.warnings) == 2


def test_a_capped_run_reads_masked_traces_again_without_counting_them(client, tmp_path, monkeypatch):
    """A trace read a second time, its session id masked again, is skipped: else the cap is spent on it every run."""
    (tmp_path / "traced.py").write_text(LISTED.replace("yield from self.build(config.rows, config)",
                                                       "yield from (OtlpTraces(payload=r) for r in config.rows)")
                                        .replace("import Conversation,", "import OtlpTraces, Conversation,"))
    source_id = make_source(client.pid, "listed", {"rows": [json.loads(tool_export(n)) for n in ("9876502001", "9876502002")]},
                            evaluate=False)
    assert client.patch(f"/api/v1/sources/{source_id}", json={"max_conversations_per_run": 1}).status_code == 200
    with masked(monkeypatch):
        for _ in range(2):
            run(source_id, tmp_path, started_by=pull.SourceRunStartedBy.MANUAL)
    assert [(r.accepted, r.updated, r.skipped, len(r.warnings), r.error) for r in runs(source_id)] == [(1, 0, 0, 1, ""), (1, 0, 1, 0, "")]
    assert len(calls(client.pid)) == 2 and cursor(source_id) > START and "987650200" not in "".join(calls(client.pid))


def spoken_export(session: str) -> dict:
    """An OTLP export with one model call of `session`: what the caller said and what the agent answered."""
    at = int((NOW - timedelta(hours=1)).timestamp() * 1e9)
    attributes = {"session.id": session, "openinference.span.kind": "LLM", "llm.input_messages.0.message.role": "user",
                  "llm.input_messages.0.message.content": "Where is my parcel?", "llm.output_messages.0.message.role": "assistant",
                  "llm.output_messages.0.message.content": "It left the warehouse today."}
    span = {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": "answer", "startTimeUnixNano": str(at),
            "endTimeUnixNano": str(at + 10**9), "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attributes.items()]}
    return {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}


@pytest.mark.parametrize("kind", ["traces that come back as updated", "traces under new ids on every read", "rows that change on every read"])
def test_a_capped_source_moves_on_when_what_it_read_before_comes_back_as_updated(client, tmp_path, kind):
    """Only new conversations take the limit, else the same first ones spend it on every run."""
    if kind.startswith("traces"):
        code = (LISTED.replace("yield from self.build(config.rows, config)", "yield from (OtlpTraces(payload=r) for r in config.rows)")
                .replace("import Conversation,", "import OtlpTraces, Conversation,"))
        rows = [spoken_export(f"s{i}") for i in range(5)]
    if kind == "traces under new ids on every read":
        code = code.replace("OtlpTraces(payload=r)", 'OtlpTraces(payload=__import__("json").loads(__import__("json").dumps(r)'
                            '.replace(r["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"], __import__("secrets").token_hex(16))))')
    else:
        code = LISTED.replace('content=row["text"]', 'content=row["text"] + str(__import__("time").time_ns())')
        rows = [row(f"c{i}") for i in range(5)]
    (tmp_path / "listed.py").write_text(code)
    source_id = listed_source(client.pid, rows)
    assert client.patch(f"/api/v1/sources/{source_id}", json={"max_conversations_per_run": 2}).status_code == 200
    for _ in range(3):
        run(source_id, tmp_path, started_by=pull.SourceRunStartedBy.MANUAL)
    made = runs(source_id)
    assert [(r.accepted, len(r.warnings), r.error) for r in made] == [(2, 1, ""), (2, 1, ""), (1, 0, "")]
    assert [r.updated for r in made] == [0, 2, 4] and len(calls(client.pid)) == 5 and cursor(source_id) > START
