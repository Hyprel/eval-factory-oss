# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The system of record (services/sor_ledger.py, routers/sor.py): the chain, its immutability, what gets captured."""
import importlib.util
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from alembic import command
from app import memory
from app import migrate as migrations
from app.db import engine, session_scope
from app.enums import SorCategory
from app.main import app
from app.models import CallLog, Project, SorAuditEvent
from app.routers import auth as auth_router
from app.services import scoring, sor_ledger
from conftest import SESSIONS, sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session
from test_migrations import scratch  # noqa: F401  (an empty database of its own)


def client(org: str, **kwargs) -> TestClient:
    c = TestClient(app)
    c.__enter__()
    sign_in(c, org, **kwargs)
    return c


def events(c: TestClient, **params) -> list[dict]:
    r = c.get("/api/v1/sor/events", params={"limit": 200, **params})
    assert r.status_code == 200, r.text
    return r.json()["events"]


def project_of(c: TestClient) -> int:
    return c.get("/api/v1/auth/me").json()["project"]["id"]


def add_to(db: Session, project_id: int, i: int = 0, **over) -> None:
    sor_ledger.append_event(db, **{"project_id": project_id, "actor": sor_ledger.SYSTEM, "action": "test.event",
                                   "category": SorCategory.GOVERNANCE, "entity_type": "thing", "summary": f"Event {i}", **over})


def add(project_id: int, n: int = 1, **over) -> None:
    with session_scope() as db:
        for i in range(n):
            add_to(db, project_id, i, **over)


def test_the_hash_does_not_depend_on_the_time_zone_it_is_read_in():
    at = datetime(2026, 1, 2, 3, 4, 5, 6, tzinfo=timezone.utc)
    fields = dict(project_id=1, seq=1, actor_type="system", actor_id=None, actor_email=None, actor_role=None, action="a", category="auth",
                  entity_type="t", entity_id=None, entity_name=None, summary="s", before_state=None, after_state={"b": 1, "a": 2},
                  client_ip=None, request_id=None, prev_hash=sor_ledger.GENESIS_HASH)
    first = sor_ledger.compute_entry_hash(occurred_at=at, **fields)
    elsewhere = at.astimezone(timezone(timedelta(hours=5, minutes=30)))
    assert sor_ledger.compute_entry_hash(occurred_at=elsewhere, **{**fields, "after_state": {"a": 2, "b": 1}}) == first
    assert sor_ledger.compute_entry_hash(occurred_at=at, **{**fields, "summary": "t"}) != first


def test_secrets_never_reach_a_state():
    cleaned = sor_ledger.sanitize_state({
        "secret": "a", "secret_enc": "b", "webhook_token": "c", "Password": "d", "api_key": "e", "x-api-key": "f", "dsn": "g",
        "headers": {"Authorization": "h", "Cookie": "i"}, "private_key": "j", "key_hash": "k",
        "notes": ["sk-abcdefgh123", "ghp_abcdefgh", "gho_abcdefgh", "AIzaSyAbcdefg", "Bearer abcdef1234567890",
                  "sk_abcdefgh1234567890", "gsk_abcdefgh1234567890", "AKIA" + "ABCDEFGH12345678", "xoxb" + "-abcdefgh-1234", "basic dXNlcjpodW50ZXIy",
                  "-----BEGIN RSA " + "PRIVATE KEY-----", "postgres://u:hunter2@db/x"],
        "max_tokens": 5, "description": "a task-list for the desk-side team", "secret_set": True,
    })
    flat = str(cleaned)
    for leaked in ("abcdefgh", "hunter2", "PRIVATE KEY", "'a'", "'d'"):
        assert leaked not in flat
    assert cleaned["max_tokens"] == 5 and cleaned["secret_set"] is True
    assert cleaned["description"] == "a task-list for the desk-side team"
    assert set(cleaned["notes"]) == {sor_ledger.REDACTED}
    named = sor_ledger.sanitize_state({"tokens": "a", "passphrase": "b", "access_key": "c"})
    assert set(named.values()) == {sor_ledger.REDACTED}
    assert sor_ledger.sanitize_state("Ask for Bearer certificates") == "Ask for Bearer certificates"


def test_a_long_near_miss_of_a_key_header_is_cleaned_quickly():
    started = time.perf_counter()
    sor_ledger.sanitize_state("BEGIN " * 40_000)
    assert time.perf_counter() - started < 0.5


def test_an_address_that_looks_like_a_key_is_kept():
    c = client("SOR address")
    pid = project_of(c)
    add(pid, actor=sor_ledger.Actor("user", "u1", "sk-sharma@example.test", "admin"))
    assert events(c)[0]["actor_email"] == "sk-sharma@example.test"


def test_a_held_ledger_does_not_stall_a_detached_entry():
    c = client("SOR held")
    pid = project_of(c)
    with engine.begin() as holder:
        holder.execute(text("SELECT pg_advisory_xact_lock(hashtext('sor_audit:' || :p))"), {"p": str(pid)})
        started = time.perf_counter()
        sor_ledger.record_detached(project_id=pid, actor=sor_ledger.SYSTEM, action="test.held", category=SorCategory.AUTH,
                                   entity_type="thing", summary="held")
        assert time.perf_counter() - started < 3
    assert events(c) == []


def test_a_viewer_sees_no_state_of_what_only_an_admin_may_list():
    c = client("SOR redact")
    pid = project_of(c)
    for kind in ("api_key", "credential", "source", "agent"):
        add(pid, entity_type=kind, before={"name": "old"}, after={"name": "new"})
    viewer = client("SOR redact", role="viewer")
    seen = {e["entity_type"]: (e["before_state"], e["after_state"]) for e in events(viewer)}
    assert seen.pop("agent") == ({"name": "old"}, {"name": "new"})
    assert set(seen.values()) == {(None, None)}
    assert all(e["after_state"] == {"name": "new"} for e in events(c))


def test_a_copy_of_an_experts_check_keeps_the_note_out_of_the_ledger():
    c = client("SOR copied check")
    pid = project_of(c)
    words = "Quoted a wrong closing date"
    agent = c.post("/api/v1/agents", json={"name": "Desk"}).json()
    call = c.post("/api/v1/calls/add", data={"external_id": "sor-copy", "transcript": "agent: Hello\nuser: Hi", "evaluate": "false",
                                             "agent_id": str(agent["id"])})
    assert call.status_code < 300, call.text
    with session_scope() as db:
        call_id = db.scalar(text("SELECT id FROM call_logs WHERE project_id = :p"), {"p": pid})
    assert c.post(f"/api/v1/calls/{call_id}/sme", json={"reason": words}).status_code < 300
    with session_scope() as db:
        [check] = memory.expert_checks(db, db.get(CallLog, call_id))
        db.flush()
        check_id = check.id
    assert c.patch(f"/api/v1/metrics/{check_id}", json={"name": "Dates"}).status_code == 200
    copy = c.post(f"/api/v1/metrics/{check_id}/duplicate")
    assert copy.status_code == 200, copy.text
    copy_id = copy.json()["id"]
    assert c.patch(f"/api/v1/metrics/{copy_id}", json={"name": f"Dates: {words}"}).status_code == 200
    assert c.delete(f"/api/v1/calls/{call_id}").status_code == 200
    assert c.delete(f"/api/v1/metrics/{copy_id}").status_code == 200
    assert events(c, action="metric.delete")
    assert words not in str(events(c))


def test_the_demo_snapshot_leaves_the_ledger_out_and_replaces_a_database_that_has_one(scratch, tmp_path, monkeypatch):  # noqa: F811
    spec = importlib.util.spec_from_file_location("demo_snapshot", Path(__file__).resolve().parents[1] / "scripts" / "demo_snapshot.py")
    snapshot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snapshot)
    migrations.migrate(scratch)
    with Session(scratch) as db:
        for name in ("one", "two"):
            project = Project(name=name)
            db.add(project)
            db.flush()
            add_to(db, project.id)
        db.commit()
    with scratch.connect() as conn:
        rows = snapshot.read_all(conn)
    assert len(rows["sor_audit_events"]) == 2
    snapshot.scrub(rows)
    assert rows["sor_audit_events"] == []
    snapshot.write(rows, tmp_path / "snapshot.json.gz")
    monkeypatch.setattr(snapshot, "engine", scratch)
    monkeypatch.setattr(snapshot, "migrate", lambda: None)
    monkeypatch.setattr(snapshot, "BACKUPS", tmp_path / "backups")
    snapshot.load(SimpleNamespace(file=str(tmp_path / "snapshot.json.gz"), replace=True))
    with scratch.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM sor_audit_events")).scalar() == 0
        assert conn.execute(text("SELECT count(*) FROM projects")).scalar() == 2


def test_entries_chain_and_verify_and_the_database_refuses_to_change_them():
    c = client("SOR chain")
    pid = project_of(c)
    add(pid, 3)
    rows = events(c)
    assert [e["seq"] for e in rows] == [3, 2, 1]
    assert rows[2]["prev_hash"] == sor_ledger.GENESIS_HASH
    assert rows[1]["prev_hash"] == rows[2]["entry_hash"]
    out = c.post("/api/v1/sor/verify").json()
    assert (out["valid"], out["checked"], out["head_seq"], out["head_hash"]) == (True, 3, 3, rows[0]["entry_hash"])
    for statement in ("UPDATE sor_audit_events SET summary = 'x' WHERE project_id = :p", "DELETE FROM sor_audit_events WHERE project_id = :p"):
        with pytest.raises(DBAPIError) as refused, engine.begin() as conn:
            conn.execute(text(statement), {"p": pid})
        assert refused.value.orig.sqlstate == "55000"


@pytest.mark.parametrize("tamper, broken, reason", [
    ("UPDATE sor_audit_events SET summary = 'edited' WHERE project_id = :p AND seq = 2", 2, "changed"),
    ("UPDATE sor_audit_events SET after_state = '{\"x\": 1}' WHERE project_id = :p AND seq = 3", 3, "changed"),
    ("DELETE FROM sor_audit_events WHERE project_id = :p AND seq = 2", 2, "missing"),
])
def test_verify_finds_what_was_altered_behind_the_triggers_back(tamper, broken, reason):
    c = client(f"SOR tamper {tamper[:12]} {broken}")
    pid = project_of(c)
    add(pid, 3)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE sor_audit_events DISABLE TRIGGER sor_audit_events_immutable"))
        conn.execute(text(tamper), {"p": pid})
        conn.execute(text("ALTER TABLE sor_audit_events ENABLE TRIGGER sor_audit_events_immutable"))
    out = c.post("/api/v1/sor/verify").json()
    assert out["valid"] is False and out["broken_at_seq"] == broken and reason in out["reason"]


def test_changes_are_captured_with_who_and_from_where_and_no_secret():
    c = client("SOR capture", email="audit@example.test")
    c.headers["x-request-id"] = "req-1"
    agent = c.post("/api/v1/agents", json={"name": "Front desk", "description": "Greet politely."}).json()
    assert c.patch(f"/api/v1/agents/{agent['id']}", json={"name": "Reception"}).status_code == 200
    assert c.delete(f"/api/v1/agents/{agent['id']}").status_code == 200
    key = c.post("/api/v1/api-keys", json={"name": "ci", "scope": "admin"}).json()
    assert c.delete(f"/api/v1/api-keys/{key['id']}").status_code == 200
    saved = c.post("/api/v1/credentials", json={"provider": "openai", "secret": "sk-live-SHOULD-NOT-APPEAR-9999"})
    assert saved.status_code == 200, saved.text
    assert c.delete(f"/api/v1/credentials/{saved.json()['id']}").status_code == 200

    rows = list(reversed(events(c)))
    assert [e["action"] for e in rows] == ["agent.create", "agent.update", "agent.delete", "api_key.create", "api_key.revoke",
                                           "credential.save", "credential.delete"]
    update = rows[1]
    assert (update["before_state"]["name"], update["after_state"]["name"]) == ("Front desk", "Reception")
    assert (update["actor_type"], update["actor_email"], update["actor_role"], update["request_id"]) == ("user", "audit@example.test", "admin", "req-1")
    whole = str(rows)
    assert "SHOULD-NOT-APPEAR" not in whole and key["key"] not in whole and "9999" not in whole
    assert c.post("/api/v1/sor/verify").json()["valid"] is True
    assert [e["action"] for e in events(c, category="auth")] == ["api_key.revoke", "api_key.create"]
    assert events(c, q="Reception") and not events(c, q="%") and events(c, actor="audit@")


def test_a_metric_the_policy_and_a_suite_are_captured():
    c = client("SOR more")
    metric = c.post("/api/v1/metrics", json={"name": "Greets", "type": "llm_judge", "prompt": "Did the agent greet?", "category": "Quality"})
    assert metric.status_code == 200, metric.text
    mid = metric.json()["id"]
    assert c.patch(f"/api/v1/metrics/{mid}", json={"name": "Greets well"}).status_code == 200
    assert c.delete(f"/api/v1/metrics/{mid}").status_code == 200
    policy = c.get("/api/v1/pii-policy").json()
    put = c.put("/api/v1/pii-policy", json=policy["policy"])
    assert put.status_code == 200, put.text
    agent = c.post("/api/v1/agents", json={"name": "Suite agent"}).json()
    suite = c.post("/api/v1/test-suites", json={"name": "Smoke", "agent_id": agent["id"]})
    assert suite.status_code == 200, suite.text
    actions = [e["action"] for e in reversed(events(c))]
    assert actions == ["metric.create", "metric.update", "metric.delete", "pii_policy.update", "agent.create", "test_suite.create"]


def test_scoring_leaves_a_summary_and_its_failure_breaks_nothing(monkeypatch):
    c = client("SOR scoring")
    pid = project_of(c)
    monkeypatch.setattr(sor_ledger, "append_event", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ledger down")))
    sor_ledger.record_detached(project_id=pid, action="x")  # logged, not raised
    monkeypatch.undo()
    call = c.post("/api/v1/calls/add", data={"external_id": "sor-1", "transcript": "agent: Hello\nuser: Hi", "evaluate": "false"})
    assert call.status_code < 300, call.text
    with session_scope() as db:
        call_id = db.scalar(text("SELECT id FROM call_logs WHERE project_id = :p"), {"p": pid})
    scoring._audit_verdict(pid, call_id)
    [entry] = events(c, action="verdict.score")
    assert (entry["actor_type"], entry["category"], entry["entity_id"]) == ("system", "evaluation", str(call_id))

    note = c.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "Did not confirm the date"}).json()["note"]
    assert c.delete(f"/api/v1/sme/{note['id']}").status_code == 200
    assert [e["action"] for e in events(c, category="governance")] == ["sme.review_delete", "sme.review"]
    assert "confirm the date" not in str(events(c))  # conversation content is not erasable from the ledger, so never in it


def test_summary_counts_and_who_may_read():
    c = client("SOR access")
    pid = project_of(c)
    add(pid, 2, action="auth.sign_in", category=SorCategory.AUTH, actor=sor_ledger.Actor("user", "u1", "u1@example.test", "admin"))
    out = c.get("/api/v1/sor/summary").json()
    assert (out["total_events"], out["by_category"]["auth"], out["sign_ins_7d"], out["active_actors_7d"], out["config_changes_7d"]) == (2, 2, 2, 1, 0)
    assert out["chain_head_seq"] == 2 and out["last_sign_in_at"]

    ingest = c.post("/api/v1/api-keys", json={"name": "send", "scope": "ingest"}).json()["key"]
    other = TestClient(app)
    for method, path in (("GET", "events"), ("GET", "summary"), ("POST", "verify")):
        assert other.request(method, f"/api/v1/sor/{path}", headers={"X-API-Key": ingest}).status_code == 403
    viewer = client("SOR access", role="viewer")
    assert viewer.get("/api/v1/sor/events").status_code == 200
    assert viewer.post("/api/v1/sor/verify").status_code == 403
    assert events(client("SOR neighbour")) == []
    for method in ("put", "patch", "delete"):
        assert getattr(c, method)("/api/v1/sor/events").status_code == 405


def test_sign_in_and_sign_out_through_the_proxy_are_captured(monkeypatch):
    c = client("SOR proxy")
    project_of(c)
    token = c.headers["cookie"].partition("=")[2]
    email = SESSIONS[token]["user"]["email"]

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("sign-in/email"):
            if b"wrong" in request.content:
                return httpx.Response(401, json={"message": "no"})
            return httpx.Response(200, json={"ok": True}, headers={"set-cookie": f"test_session={token}; Path=/; HttpOnly"})
        return httpx.Response(200, json={"success": True})

    monkeypatch.setattr(auth_router, "_AUTH", httpx.AsyncClient(base_url="http://auth.test", transport=httpx.MockTransport(answer)))
    anonymous = TestClient(app)
    assert anonymous.post("/api/auth/sign-in/email", json={"password": "wrong"}).status_code == 401
    assert anonymous.post("/api/auth/sign-in/email", json={"password": "hunter2-right"}).status_code == 200
    assert c.post("/api/auth/sign-out", json={}).status_code == 200
    rows = list(reversed(events(c)))
    assert [e["action"] for e in rows] == ["auth.sign_in", "auth.sign_out"]
    assert {e["actor_email"] for e in rows} == {email} and "hunter2" not in str(rows)

    monkeypatch.setattr(sor_ledger, "compute_entry_hash", lambda **k: 1 / 0)
    assert c.post("/api/auth/sign-out", json={}).status_code == 200  # an audit failure never fails the proxy


def test_only_deleting_the_whole_project_takes_its_entries():
    from app import demo_project

    with session_scope() as db:
        project = Project(name="SOR demo", settings={"demo": {"version": 1}})
        db.add(project)
        db.flush()
        pid = project.id
    add(pid, 2)
    with pytest.raises(DBAPIError), engine.begin() as conn:
        conn.execute(text("DELETE FROM sor_audit_events WHERE project_id = :p"), {"p": pid})
    with session_scope() as db:
        demo_project.delete_project(db, pid)
    with session_scope() as db:
        assert db.get(Project, pid) is None
        assert db.scalars(select(SorAuditEvent).where(SorAuditEvent.project_id == pid)).all() == []


def test_the_revision_downgrades_and_upgrades(scratch):  # noqa: F811
    migrations.migrate(scratch)
    function = "SELECT count(*) FROM pg_proc WHERE proname = 'sor_audit_events_immutable'"
    with scratch.begin() as conn:
        command.downgrade(migrations.alembic_config(conn), "c3f1a0b2d410")
        assert conn.execute(text("SELECT to_regclass('sor_audit_events')")).scalar() is None
        assert conn.execute(text(function)).scalar() == 0
    with scratch.begin() as conn:
        command.upgrade(migrations.alembic_config(conn), "head")
        assert conn.execute(text(function)).scalar() == 1
