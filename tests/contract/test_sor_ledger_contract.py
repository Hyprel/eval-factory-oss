# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""System of Record: the append-only, hash-chained audit ledger (table sor_audit_events, /api/v1/sor/*), written from
the frozen contract. Black box: actions go through the real API, the chain is read back from Postgres. Each test uses a
project of its own, so its chain starts at seq 1. Every name and secret here is made up."""
import importlib
import json
import os
import pkgutil
import secrets
from concurrent.futures import ThreadPoolExecutor

import app as app_package
import psycopg
import pytest
from alembic import command
from app import migrate as migrations
from app.db import engine, session_scope
from app.main import app
from app.models import CallLog, Metric, Score
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError

PREVIOUS, REVISION = "c3f1a0b2d410", "c3f1a0b2d411"
TABLE = "sor_audit_events"


def new_org() -> str:
    return f"Ledger {secrets.token_hex(5)}"


@pytest.fixture(scope="module")
def server():
    with TestClient(app) as c:
        yield c


def member(org: str, role: str = "admin", email: str = "") -> TestClient:
    client = TestClient(app)
    sign_in(client, org, role=role, email=email, name="Priya Testwell")
    return client


@pytest.fixture()
def owner(server):
    client = member(new_org(), email=f"priya-{secrets.token_hex(4)}@example.test")
    assert client.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
    return client


def project_id(client) -> int:
    return client.get("/api/v1/auth/me").json()["project"]["id"]


def make_agent(client, name: str, description: str = "Takes payment calls.") -> int:
    made = client.post("/api/v1/agents", json={"name": name, "provider": "vapi", "description": description})
    assert made.status_code == 200, made.text
    return made.json()["id"]


def ledger(pid: int) -> list[dict]:
    """The project's rows, oldest first, as stored."""
    with engine.connect() as conn:
        rows = conn.execute(text(f"SELECT * FROM {TABLE} WHERE project_id = :p ORDER BY seq"), {"p": pid}).mappings().all()
    return [dict(r) for r in rows]


def stored_text(pid: int) -> str:
    with engine.connect() as conn:
        return "\n".join(conn.execute(text(f"SELECT t::text FROM {TABLE} t WHERE project_id = :p ORDER BY seq"), {"p": pid}).scalars())


def as_text(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


def items(response) -> list[dict]:
    assert response.status_code == 200, f"{response.status_code} {response.text}"
    body = response.json()
    if isinstance(body, list):
        return body
    lists = [body[k] for k in ("items", "events") if isinstance(body.get(k), list)]
    assert lists, f"no list of events in {sorted(body)}"
    return lists[0]


def verify(client) -> dict:
    answer = client.post("/api/v1/sor/verify")
    assert answer.status_code == 200, f"{answer.status_code} {answer.text}"
    return answer.json()


def genesis() -> str:
    """GENESIS_HASH, from whichever app module declares it."""
    for info in pkgutil.walk_packages(app_package.__path__, "app."):
        if info.name.startswith("app.migrations") or not any(w in info.name for w in ("sor", "ledger", "audit", "record", "model", "enums")):
            continue
        value = getattr(importlib.import_module(info.name), "GENESIS_HASH", None)
        if value is not None:
            return value
    pytest.fail("no app module declares GENESIS_HASH")


def assert_chain(rows: list[dict]) -> None:
    assert [r["seq"] for r in rows] == list(range(1, len(rows) + 1))
    assert rows[0]["prev_hash"] == genesis()
    for before, row in zip(rows, rows[1:]):
        assert row["prev_hash"] == before["entry_hash"], f"seq {row['seq']} does not follow seq {before['seq']}"
    assert len({r["entry_hash"] for r in rows}) == len(rows)
    assert all(r["entry_hash"] for r in rows)


# migration


@pytest.fixture()
def scratch():
    base = make_url(os.environ["DATABASE_URL"])
    name = f"{base.database}_sor_{secrets.token_hex(4)}"
    admin = base.set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    eng = create_engine(base.set(database=name), pool_pre_ping=True)
    yield eng
    eng.dispose()
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_the_migration_upgrades_from_the_previous_head_and_downgrades(scratch):
    def run(step, revision):
        with scratch.begin() as conn:
            step(migrations.alembic_config(conn), revision)

    def state():
        with scratch.connect() as conn:
            return (TABLE in inspect(conn).get_table_names(),
                    list(conn.execute(text("SELECT version_num FROM alembic_version")).scalars()))

    run(command.upgrade, PREVIOUS)
    assert state() == (False, [PREVIOUS])
    run(command.upgrade, REVISION)
    assert state() == (True, [REVISION])
    run(command.downgrade, PREVIOUS)
    assert state() == (False, [PREVIOUS])
    run(command.upgrade, REVISION)  # nothing left behind that stops a second upgrade
    assert state() == (True, [REVISION])


# immutability


@pytest.mark.parametrize("statement", [
    f"UPDATE {TABLE} SET summary = 'rewritten' WHERE project_id = :p",
    f"DELETE FROM {TABLE} WHERE project_id = :p",
])
def test_the_database_refuses_to_change_or_remove_an_event(owner, statement):
    make_agent(owner, "Immutable agent")
    pid = project_id(owner)
    before = stored_text(pid)
    assert before, "creating an agent wrote no event"
    with pytest.raises(DBAPIError) as refused:
        with engine.begin() as conn:
            conn.execute(text(statement), {"p": pid})
    assert refused.value.orig.sqlstate == "55000"
    assert stored_text(pid) == before


# hash chain


def test_events_form_one_chain_that_verifies(owner):
    for n in range(5):
        make_agent(owner, f"Chain agent {n}")
    rows = ledger(project_id(owner))
    assert len(rows) >= 5
    assert_chain(rows)
    result = verify(owner)
    assert result["valid"] is True and result["checked"] == len(rows)
    assert not result.get("broken_at_seq")


def test_each_project_has_a_chain_of_its_own(owner):
    other = member(new_org())
    make_agent(owner, "Mine")
    make_agent(other, "Theirs")
    make_agent(owner, "Mine too")
    assert_chain(ledger(project_id(owner)))
    assert_chain(ledger(project_id(other)))


@pytest.mark.parametrize("change", [
    "summary = 'nothing happened here'",
    "after_state = '{\"name\": \"forged\"}'",
    "entry_hash = repeat('f', 64)",
])
def test_verify_names_the_row_that_was_altered(owner, change):
    for n in range(5):
        make_agent(owner, f"Tamper agent {n}")
    pid = project_id(owner)
    assert verify(owner)["valid"] is True
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE {TABLE} DISABLE TRIGGER USER"))
        changed = conn.execute(text(f"UPDATE {TABLE} SET {change} WHERE project_id = :p AND seq = 3"), {"p": pid})
        conn.execute(text(f"ALTER TABLE {TABLE} ENABLE TRIGGER USER"))
    assert changed.rowcount == 1
    result = verify(owner)
    assert result["valid"] is False
    assert result["broken_at_seq"] == 3


def test_concurrent_writes_keep_the_chain_unbroken(owner):
    org = owner.get("/api/v1/auth/me").json()["project"]["name"]
    pid = project_id(owner)
    writers = [member(org) for _ in range(8)]
    start = len(ledger(pid))

    def write(at: int) -> list[int]:
        return [writers[at].post("/api/v1/agents", json={"name": f"Parallel {at}-{n}", "provider": "vapi", "description": "x"}).status_code
                for n in range(4)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = [code for got in pool.map(write, range(8)) for code in got]
    assert codes == [200] * 32
    rows = ledger(pid)
    assert len(rows) - start >= 32
    assert_chain(rows)
    result = verify(owner)
    assert result["valid"] is True and result["checked"] == len(rows)


# secrets


def test_no_secret_is_ever_stored_in_the_ledger(owner):
    mark = secrets.token_hex(8)
    sk = f"sk-proj-{mark}abcdefghijklmnopqrstuvwx"
    aiza = f"AIzaSy{mark}abcdefghijklmnopq"
    key_body = f"MIIEowIBAAKCAQEA{mark}ZZZZ"
    pem = f"-----BEGIN RSA PRIVATE KEY-----\n{key_body}\n-----END RSA PRIVATE KEY-----"
    api_key, password, client_secret = f"apk-{mark}-9f8e7d", f"Hunter2-{mark}", f"cs-{mark}-5a4b3c"
    pid = project_id(owner)

    for body in (
        {"provider": "openai", "secret": sk},
        {"provider": "connector", "name": "crm", "secret": {"api_key": api_key, "password": password, "client_secret": client_secret}},
        {"provider": "connector", "name": "google", "secret": {"api_key": aiza, "private_key": pem}},
    ):
        saved = owner.post("/api/v1/credentials", json=body)
        assert saved.status_code == 200, saved.text
    after_credentials = len(ledger(pid))
    assert after_credentials >= 3, "saving a credential wrote no event"

    agent_id = make_agent(owner, "Secretive agent", f"Use key {sk} and {aiza}.\n{pem}")
    changed = owner.patch(f"/api/v1/agents/{agent_id}", json={"description": f"Now use {sk}x",
                                                              "provider_config": {"api_key": api_key, "password": password, "client_secret": client_secret}})
    assert changed.status_code < 500, changed.text
    assert len(ledger(pid)) > after_credentials

    stored = stored_text(pid)
    for secret in (sk, aiza, key_body, api_key, password, client_secret):
        assert secret not in stored, f"the ledger holds a raw secret: {secret[:8]}..."
    served = owner.get("/api/v1/sor/events")
    assert served.status_code == 200
    for secret in (sk, aiza, key_body, api_key, password, client_secret):
        assert secret not in served.text


# capture


def new_rows(pid: int, after: int) -> list[dict]:
    return [r for r in ledger(pid) if r["seq"] > after]


def last_seq(pid: int) -> int:
    rows = ledger(pid)
    return rows[-1]["seq"] if rows else 0


def test_creating_and_updating_an_agent_records_before_and_after(owner):
    pid = project_id(owner)
    email = owner.get("/api/v1/auth/me").json()["user"]["email"]
    old, new = f"Collections {secrets.token_hex(4)}", f"Recoveries {secrets.token_hex(4)}"
    seq = last_seq(pid)
    agent_id = make_agent(owner, old)
    created = new_rows(pid, seq)
    assert any(old in as_text(r["after_state"]) for r in created)
    assert email in as_text(created), "the event does not say who did it"

    seq = last_seq(pid)
    assert owner.patch(f"/api/v1/agents/{agent_id}", json={"name": new}).status_code == 200
    assert any(old in as_text(r["before_state"]) and new in as_text(r["after_state"]) for r in new_rows(pid, seq))
    assert new in owner.get("/api/v1/sor/events").text


def test_creating_a_metric_and_saving_a_credential_are_recorded(owner):
    pid = project_id(owner)
    name = f"Greets politely {secrets.token_hex(4)}"
    seq = last_seq(pid)
    made = owner.post("/api/v1/metrics", json={"name": name, "type": "llm_judge", "eval_type": "binary", "prompt": "Did the agent greet politely?"})
    assert made.status_code == 200, made.text
    assert any(name in as_text(r["after_state"]) for r in new_rows(pid, seq))

    seq = last_seq(pid)
    credential = f"billing-{secrets.token_hex(4)}"
    assert owner.post("/api/v1/credentials", json={"provider": "connector", "name": credential, "secret": {"dsn": "made-up"}}).status_code == 200
    assert any(credential in as_text(r) for r in new_rows(pid, seq))


def test_an_expert_review_is_recorded(owner):
    pid = project_id(owner)
    with session_scope() as db:
        metric = Metric(project_id=pid, name="Polite", slug=f"sor_{secrets.token_hex(3)}", type="llm_judge", eval_type="binary",
                        prompt="Was the agent polite?", pass_condition={"op": "==", "value": True}, role="deciding")
        db.add(metric)
        db.flush()
        call = CallLog(project_id=pid, source="seed", external_id=f"sor-{secrets.token_hex(4)}", status="completed", success=True,
                       transcript=[{"role": "agent", "content": "Hello.", "start_time": 0, "end_time": 1}], duration_s=1)
        db.add(call)
        db.flush()
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=metric.id, metric_name=metric.name, metric_slug=metric.slug,
                     metric_type="llm_judge", eval_type="binary", status="ok", value=True, passed=True))
        call_id = call.id
    seq = last_seq(pid)
    reason = f"Ignored the caller's hardship {secrets.token_hex(4)}"
    reviewed = owner.post(f"/api/v1/calls/{call_id}/sme", json={"reason": reason})
    assert reviewed.status_code == 200, reviewed.text
    rows = new_rows(pid, seq)
    assert rows, "the review wrote no event"
    assert any(reason in as_text(r) for r in rows) or any(str(call_id) == str(r.get("entity_id")) for r in rows)
    assert verify(owner)["valid"] is True


# who may see it


def test_another_project_sees_none_of_the_events(owner):
    name = f"Private agent {secrets.token_hex(4)}"
    make_agent(owner, name)
    assert name in owner.get("/api/v1/sor/events").text
    other = member(new_org())
    make_agent(other, "Their own agent")
    seen = other.get("/api/v1/sor/events")
    assert items(seen) and name not in seen.text
    assert name not in other.get("/api/v1/sor/summary").text
    searched = other.get("/api/v1/sor/events", params={"q": name, "search": name})
    assert all(name not in as_text(event) for event in items(searched))
    assert verify(other)["checked"] == len(ledger(project_id(other)))


def test_an_ingest_key_is_refused(owner):
    made = owner.post("/api/v1/api-keys", json={"name": "forwarder"}).json()
    as_key = {"X-API-Key": made["key"], "cookie": ""}
    for method, path in (("GET", "/api/v1/sor/events"), ("GET", "/api/v1/sor/summary"), ("POST", "/api/v1/sor/verify")):
        answer = owner.request(method, path, headers=as_key)
        assert answer.status_code == 403, f"{method} {path}: {answer.status_code}"


def test_a_viewer_reads_events_and_summary(owner):
    make_agent(owner, "Seen by a viewer")
    org = owner.get("/api/v1/auth/me").json()["project"]["name"]
    viewer = member(org, role="viewer")
    assert items(viewer.get("/api/v1/sor/events"))
    summary = viewer.get("/api/v1/sor/summary")
    assert summary.status_code == 200, summary.text


def test_no_route_edits_or_removes_events(owner):
    make_agent(owner, "Permanent")
    first = items(owner.get("/api/v1/sor/events"))[0]
    count = len(ledger(project_id(owner)))
    for method in ("DELETE", "PATCH", "PUT"):
        for path in ("/api/v1/sor/events", f"/api/v1/sor/events/{first.get('id', first.get('seq'))}"):
            answer = owner.request(method, path)
            assert answer.status_code in (404, 405), f"{method} {path}: {answer.status_code}"
    assert len(ledger(project_id(owner))) == count
