# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-4 PR 4b: worker wiring, the `connector` credential, the source routes and two hardening fixes
(BUCKET2-CONTRACT.md §7.4 to §7.7). Black box: HTTP, `app.services.pull`, the stores and the SDK. All data is synthetic.

Assumptions where the contract prints no signature: GET /sources, GET /connectors and GET /sources/{id}/runs answer with
a JSON list, and a Dry Run runs its subprocess through `subprocess.run` (only the 504 test relies on that)."""
import json
import os
import re
import secrets
import socket
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from conftest import sign_in
from test_b2_1_support import Tenant, client, clickhouse_url, free_port, with_address  # noqa: F401
from test_b2_4a_support import (
    as_utc,
    calls,
    cli_check,
    connector_dir,
    cursor_of,
    now,
    old_base,
    pg,
    pull_module,
    run_pull,
    runs,
    source,
)

TRACED = '''
from hyprel_ingest import OtlpTraces, PullConnector
from pydantic import BaseModel, ConfigDict


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    payload: dict


class Traced(PullConnector[Config]):
    name = "b24b_traced"
    Config = Config
    sample_rows = [{"resourceSpans": []}]

    def fetch(self, config, secrets, cursor, cutoff):
        yield from self.build([config.payload], config)

    def build(self, rows, config):
        for row in rows:
            yield OtlpTraces(payload=row)
'''

IMPORT_REPORT = '''
import json
import os

with open(REPORT_PATH, "w") as out:
    json.dump({"pid": os.getpid(), "env": dict(os.environ)}, out)
'''

SERVER_SECRETS = ("DEFAULT_DATABASE_PASSWORD", "PIIMASK_TAG_KEY", "VAULT_KEY", "DATABASE_URL", "CLICKHOUSE_URL", "OPENAI_API_KEY")


@pytest.fixture(scope="module")
def connectors(tmp_path_factory) -> Path:
    where = connector_dir(tmp_path_factory.mktemp("b24b-connectors"))
    (where / "broken.py").write_text("def broken(:\n")
    (where / "b24b_traced.py").write_text(TRACED)
    (where / "b24b_import_report.py").write_text(IMPORT_REPORT.replace("REPORT_PATH", repr(str(where.parent / "b24b-import.json"))))
    return where


@pytest.fixture(autouse=True)
def deployment(connectors, monkeypatch):
    from app.config import settings

    monkeypatch.setenv("CONNECTORS_PATH", str(connectors))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2] / "backend"))
    monkeypatch.setattr(settings, "connectors_path", type(settings.connectors_path)(connectors))


@pytest.fixture()
def tenant(client):
    return Tenant(client)


@pytest.fixture()
def jobs_asked(monkeypatch):
    """Records what is enqueued, with its queue, and runs none of it."""
    from app.services import jobs

    asked: list[tuple[str, str | None, dict]] = []

    def record(db, task, *, lock=None, queueing_lock=None, schedule_in_s=0, queue=None, **args):
        asked.append((task, queue, args))
        return True

    monkeypatch.setattr(jobs, "enqueue", record)
    return asked


class Admin:
    """A signed-in admin of a project of its own: credentials take no API key."""

    def __init__(self, http):
        self.http = http
        self.org = f"b24b-{secrets.token_hex(5)}"
        self.headers = sign_in(None, self.org)
        answer = self.get("/api/v1/settings")
        assert answer.status_code == 200, answer.text
        self.project_id = answer.json()["project"]["id"]

    def request(self, method: str, path: str, **kwargs):
        return self.http.request(method, path, headers=self.headers, **kwargs)

    def get(self, path: str):
        return self.request("GET", path)

    def post(self, path: str, body=None):
        return self.request("POST", path, json=body)

    def patch(self, path: str, body: dict):
        return self.request("PATCH", path, json=body)

    def delete(self, path: str):
        return self.request("DELETE", path)

    def credential(self, secret: dict | None = None) -> int:
        answer = self.post("/api/v1/credentials", {"provider": "connector", "name": f"c-{secrets.token_hex(4)}",
                                                   "secret": json.dumps(secret or {"token": "synthetic-token"})})
        assert answer.status_code == 200, answer.text
        return answer.json()["id"]

    def source_body(self, **changes) -> dict:
        body = {"name": f"s-{secrets.token_hex(4)}", "connector": "b24a_probe", "agent_id": None, "config": {},
                "poll_interval_minutes": 120, "quiet_window_minutes": 20, "evaluate": False}
        body.update(changes)
        if "credential_id" not in body:
            body["credential_id"] = self.credential()
        return body

    def source(self, **changes) -> int:
        answer = self.post("/api/v1/sources", self.source_body(**changes))
        assert answer.status_code == 201, answer.text
        return answer.json()["id"]


@pytest.fixture()
def admin(client):
    return Admin(client)


def listed_source(admin: Admin, source_id: int) -> dict:
    answer = admin.get("/api/v1/sources")
    assert answer.status_code == 200, answer.text
    [found] = [s for s in answer.json() if s["id"] == source_id]
    return found


def probe(project_id: int, config: dict | None = None, **kwargs) -> int:
    config = {"base": old_base().isoformat(), **(config or {})}
    kwargs.setdefault("last_cutoff", old_base() - timedelta(hours=1))
    return source(project_id, "b24a_probe", config, **kwargs)


def add_run(source_id: int, started_at: datetime, status: str = "done") -> None:
    from app.db import session_scope
    from app.models import SourceRun

    with session_scope() as db:
        db.add(SourceRun(source_id=source_id, started_by="schedule", status=status, last_cutoff=started_at - timedelta(hours=1),
                         cutoff=started_at, started_at=started_at, duration_ms=1))


def export(session: str) -> dict:
    def attr(key: str, value: str) -> dict:
        return {"key": key, "value": {"stringValue": value}}

    start = int(old_base().timestamp() * 1e9)
    attributes = [attr("session.id", session), attr("openinference.span.kind", "LLM"),
                  attr("llm.input_messages.0.message.role", "user"), attr("llm.input_messages.0.message.content", "synthetic question"),
                  attr("llm.output_messages.0.message.role", "assistant"), attr("llm.output_messages.0.message.content", "synthetic answer")]
    span = {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": "llm", "startTimeUnixNano": str(start),
            "endTimeUnixNano": str(start + 10**9), "attributes": attributes}
    return {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}


def test_poll_sources_enqueues_each_due_source_and_runs_none_inline(tenant, jobs_asked, monkeypatch):
    pull = pull_module()
    inline: list = []
    monkeypatch.setattr(pull, "pull_source", lambda *a, **k: inline.append(a))
    due = probe(tenant.project_id, quiet=20)
    stale = probe(tenant.project_id)
    disabled = probe(tenant.project_id, enabled=False)
    recent = probe(tenant.project_id)
    recent_failed = probe(tenant.project_id)
    add_run(stale, now() - timedelta(minutes=121))
    add_run(recent, now() - timedelta(minutes=10))
    add_run(recent_failed, now() - timedelta(minutes=10), status="failed")

    pull.poll_sources()

    mine = {due, stale, disabled, recent, recent_failed}
    asked = [(task, args) for task, _, args in jobs_asked if args.get("source_id") in mine]
    assert sorted(args["source_id"] for _, args in asked) == sorted([due, stale])
    assert {task for task, _ in asked} == {"pull_source"}
    assert {str(args["started_by"]) for _, args in asked} == {"schedule"}
    assert inline == []
    assert runs(due) == []


def test_a_fetch_exception_records_a_failed_run_and_is_raised_again(tenant, jobs_asked):
    token = f"tok-{secrets.token_hex(8)}"
    made = probe(tenant.project_id, {"mode": "boom"}, secret={"token": token})
    start = cursor_of(made)
    raised = run_pull(made)
    assert raised is not None, "the run must raise for the job to be retried"
    assert "ValueError" in str(raised) and re.search(r"b24a_probe\.py:\d+", str(raised)), str(raised)
    assert token not in str(raised) and "login failed" not in str(raised)
    [run] = runs(made)
    assert run.status == "failed"
    assert run.error.startswith("ValueError at b24a_probe.py:") and run.error.rsplit(":", 1)[1].isdigit()
    assert token not in str(run)
    assert cursor_of(made) == start


def test_clickhouse_down_records_a_failed_run_and_is_raised_again(tenant, jobs_asked, monkeypatch):
    from app import analytics_store
    from app.config import settings

    made = probe(tenant.project_id, {"count": 2})
    start = cursor_of(made)
    with monkeypatch.context() as down:
        down.setattr(settings, "clickhouse_url", with_address(clickhouse_url(), "127.0.0.1", free_port()))
        analytics_store.reset()
        raised = run_pull(made)
    analytics_store.reset()
    assert raised is not None
    assert [r.status for r in runs(made)] == ["failed"]
    assert cursor_of(made) == start


def test_a_window_rejected_whole_fails_without_raising(tenant, jobs_asked):
    made = probe(tenant.project_id, {"mode": "role", "bad": 3, "count": 3})
    start = cursor_of(made)
    assert run_pull(made) is None
    [run] = runs(made)
    assert (run.status, run.rejected, run.error) == ("failed", 3, "")
    assert cursor_of(made) == start


def test_pulled_conversations_are_scored_on_the_slow_queue(tenant, jobs_asked):
    made = probe(tenant.project_id, {"count": 3, "prefix": "slow"}, evaluate=True)
    assert run_pull(made) is None
    scoring = [queue for task, queue, _ in jobs_asked if task == "score_conversation"]
    assert scoring == ["slow"] * 3


def test_pulled_traces_are_scored_on_the_slow_queue(tenant, jobs_asked):
    session = f"traced-{secrets.token_hex(4)}"
    made = source(tenant.project_id, "b24b_traced", {"payload": export(session)}, last_cutoff=old_base() - timedelta(hours=1),
                  evaluate=True)
    assert run_pull(made) is None
    assert session in calls(tenant.project_id)
    scoring = [queue for task, queue, _ in jobs_asked if task == "score_conversation"]
    assert scoring and set(scoring) == {"slow"}


def test_a_connector_credential_hints_its_key_names_only(admin):
    secret = {"dsn": "postgresql://zq7user:Vx9pass@kj4host/db8name", "token": "secret123"}
    answer = admin.post("/api/v1/credentials", {"provider": "connector", "name": "warehouse", "secret": json.dumps(secret)})
    assert answer.status_code == 200, answer.text
    hint = answer.json()["hint"]
    assert "dsn" in hint and "token" in hint
    listed = admin.get("/api/v1/credentials")
    assert listed.status_code == 200
    for value in secret.values():
        assert not [value[i:i + 4] for i in range(len(value) - 3) if value[i:i + 4] in hint]
        assert value not in answer.text and value not in listed.text


@pytest.mark.parametrize("secret", ["not json Qz81canary", '["Qz81canary"]', '"Qz81canary"', "{}", '{"a": 1, "b": "Qz81canary"}',
                                    '{"a": null}', '{"a": {"b": "Qz81canary"}}'])
def test_a_connector_secret_must_be_an_object_of_text(admin, secret):
    answer = admin.post("/api/v1/credentials", {"provider": "connector", "secret": secret})
    assert answer.status_code == 422, answer.text
    assert "Qz81canary" not in answer.text


def test_testing_a_connector_credential_points_to_dry_run(admin):
    answer = admin.post(f"/api/v1/credentials/{admin.credential()}/test")
    assert answer.status_code == 409, answer.text
    assert answer.json()["detail"] == "Use Dry Run on the source."


def test_secret_values_are_in_no_answer(admin, jobs_asked):
    token = f"Zx81-{secrets.token_hex(10)}"
    cred = admin.credential({"token": token})
    body = admin.source_body(credential_id=cred, config={"mode": "boom", "base": old_base().isoformat()})
    created = admin.post("/api/v1/sources", body)
    assert created.status_code == 201, created.text
    made = created.json()["id"]
    assert run_pull(made) is not None
    answers = [
        created,
        admin.post("/api/v1/sources", body),
        admin.post("/api/v1/sources", admin.source_body(credential_id=cred, connector="turn_pairs")),
        admin.patch(f"/api/v1/sources/{made}", {"name": f"renamed-{secrets.token_hex(3)}"}),
        admin.patch(f"/api/v1/sources/{made}", {"connector": "turn_pairs"}),
        admin.post(f"/api/v1/sources/{made}/dry-run"),
        admin.get("/api/v1/sources"),
        admin.get(f"/api/v1/sources/{made}/runs"),
        admin.get("/api/v1/credentials"),
    ]
    for answer in answers:
        assert answer.status_code < 500, answer.text
        assert token not in answer.text, f"{answer.request.method} {answer.request.url.path}"


def test_connectors_lists_the_valid_and_the_broken(admin):
    answer = admin.get("/api/v1/connectors")
    assert answer.status_code == 200, answer.text
    found = {c["file"]: c for c in answer.json()}
    for entry in found.values():
        assert {"name", "description", "file", "config_schema", "secret_names", "error"} <= set(entry)
    good = found["turn_pairs.py"]
    assert good["name"] == "turn_pairs" and not good["error"]
    assert good["secret_names"] == ["dsn"]
    assert {"table", "id_column"} <= set(good["config_schema"]["properties"])
    assert found["broken.py"]["error"].startswith("SyntaxError")


def test_listing_connectors_imports_them_outside_the_web_process_without_its_keys(admin, monkeypatch, connectors):
    report = connectors.parent / "b24b-import.json"
    report.unlink(missing_ok=True)
    for name in ("VAULT_KEY", "DATABASE_URL", "CLICKHOUSE_URL"):
        monkeypatch.setenv(name, f"canary-{name}")
    assert admin.get("/api/v1/connectors").status_code == 200
    seen = json.loads(report.read_text())
    assert seen["pid"] != os.getpid()
    assert not [n for n in ("VAULT_KEY", "DATABASE_URL", "CLICKHOUSE_URL") if n in seen["env"]]


def test_a_new_source_is_off_and_starts_at_start_at(admin):
    start = now().replace(microsecond=0) - timedelta(days=3)
    answer = admin.post("/api/v1/sources", admin.source_body(start_at=start.isoformat()))
    assert answer.status_code == 201, answer.text
    assert answer.json()["enabled"] is False
    made = answer.json()["id"]
    assert cursor_of(made) == start
    assert as_utc(listed_source(admin, made)["last_cutoff"]) == start


def test_a_new_source_without_start_at_starts_a_day_ago(admin):
    made = admin.source()
    assert abs(cursor_of(made) - (datetime.now(timezone.utc) - timedelta(hours=24))) < timedelta(minutes=2)


def test_a_source_name_is_unique_in_its_project_only(admin, client):
    name = f"same-{secrets.token_hex(3)}"
    admin.source(name=name)
    assert admin.post("/api/v1/sources", admin.source_body(name=name)).status_code == 409
    Admin(client).source(name=name)


@pytest.mark.parametrize("changes", [
    {"connector": "nowhere"},
    {"connector": "broken"},
    {"config": {"not_a_setting": 1}},
    {"config": {"count": "many"}},
    {"connector": "turn_pairs", "config": {"table": "t", "id_column": "id"}},
], ids=["unknown", "broken", "extra-field", "wrong-type", "credential-lacks-dsn"])
def test_a_source_that_cannot_run_is_refused(admin, changes):
    answer = admin.post("/api/v1/sources", admin.source_body(**changes))
    assert answer.status_code == 422, answer.text


def test_a_source_takes_only_this_projects_connector_credential(admin, client):
    other = admin.post("/api/v1/credentials", {"provider": "openai", "name": "judge", "secret": "sk-synthetic-000000000000"})
    assert other.status_code == 200, other.text
    for credential_id in (other.json()["id"], Admin(client).credential()):
        answer = admin.post("/api/v1/sources", admin.source_body(credential_id=credential_id))
        assert answer.status_code == 422, answer.text
        made = admin.source()
        patched = admin.patch(f"/api/v1/sources/{made}", {"credential_id": credential_id})
        assert patched.status_code == 422, patched.text


def test_the_list_shows_the_latest_run(admin):
    made = admin.source()
    assert not listed_source(admin, made)["latest_run"]
    add_run(made, now() - timedelta(hours=2), status="failed")
    add_run(made, now() - timedelta(hours=1), status="done")
    assert listed_source(admin, made)["latest_run"]["status"] == "done"


def test_patch_changes_the_mutable_fields(admin):
    made = admin.source()
    agent = admin.post("/api/v1/agents", {"provider": "custom", "name": "synthetic agent", "channel": "chat"})
    assert agent.status_code < 300, agent.text
    changes = {"name": f"new-{secrets.token_hex(3)}", "agent_id": agent.json()["id"], "credential_id": admin.credential(),
               "config": {"count": 2}, "poll_interval_minutes": 60, "quiet_window_minutes": 5, "evaluate": True, "enabled": True}
    answer = admin.patch(f"/api/v1/sources/{made}", changes)
    assert answer.status_code == 200, answer.text
    columns = ", ".join(changes)
    [row] = pg(f"SELECT {columns} FROM sources WHERE id = :i", i=made)
    assert dict(row._mapping) == changes


@pytest.mark.parametrize("changes", [{"connector": "turn_pairs"}, {"start_at": "2026-01-01T00:00:00+00:00"},
                                     {"config": {"not_a_setting": 1}}], ids=["connector", "start_at", "bad-config"])
def test_patch_refuses(admin, changes):
    made = admin.source()
    before = pg("SELECT connector, config, cursor FROM sources WHERE id = :i", i=made)
    answer = admin.patch(f"/api/v1/sources/{made}", changes)
    assert answer.status_code == 422, answer.text
    assert pg("SELECT connector, config, cursor FROM sources WHERE id = :i", i=made) == before


def test_patch_refuses_a_taken_name(admin):
    name = f"taken-{secrets.token_hex(3)}"
    admin.source(name=name)
    assert admin.patch(f"/api/v1/sources/{admin.source()}", {"name": name}).status_code == 409


def test_deleting_a_source_keeps_its_conversations(admin, jobs_asked):
    made = admin.source(config={"count": 3, "prefix": "kept", "base": old_base().isoformat()})
    assert run_pull(made) is None
    stored = calls(admin.project_id)
    assert len(stored) == 3
    answer = admin.delete(f"/api/v1/sources/{made}")
    assert answer.status_code == 200, answer.text
    assert pg("SELECT id FROM sources WHERE id = :i", i=made) == []
    assert calls(admin.project_id) == stored
    for call_id in stored.values():
        assert admin.get(f"/api/v1/calls/{call_id}").status_code == 200


def written(project_id: int, source_id: int) -> tuple:
    return (cursor_of(source_id), len(runs(source_id)), calls(project_id),
            pg("SELECT count(*) FROM raw_payloads WHERE project_id = :p", p=project_id)[0][0],
            pg("SELECT count(*) FROM procrastinate_jobs")[0][0])


def test_dry_run_shows_five_and_writes_nothing(admin):
    made = admin.source(config={"count": 8, "base": old_base().isoformat()}, evaluate=True)
    before = written(admin.project_id, made)
    answer = admin.post(f"/api/v1/sources/{made}/dry-run")
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert {"last_cutoff", "cutoff", "report", "conversations"} <= set(body)
    assert len(body["conversations"]) == 5 and body["report"]["accepted"] == 8
    assert written(admin.project_id, made) == before


def test_dry_run_answers_masked(admin, monkeypatch):
    from app.config import settings

    made = admin.source(config={"mode": "pii", "base": old_base().isoformat()})
    monkeypatch.setattr(settings, "pii_masking", True)
    answer = admin.post(f"/api/v1/sources/{made}/dry-run")
    assert answer.status_code == 200, answer.text
    assert len(answer.json()["conversations"]) == 1
    for planted in ("4111 1111 1111 1111", "4111111111111111", "9876543210"):
        assert planted not in answer.text


def test_a_failing_dry_run_names_the_file_and_line_only(admin):
    token = f"Zx81-{secrets.token_hex(10)}"
    made = admin.source(credential_id=admin.credential({"token": token}), config={"mode": "boom"})
    answer = admin.post(f"/api/v1/sources/{made}/dry-run")
    assert answer.status_code == 422, answer.text
    assert "ValueError at b24a_probe.py:" in answer.text
    assert token not in answer.text and "login failed" not in answer.text


def test_a_dry_run_that_takes_too_long_is_504(admin, monkeypatch):
    made = admin.source()
    real = subprocess.run

    def run(args, *rest, **kwargs):
        if "dry-run" in args:
            raise subprocess.TimeoutExpired(args, kwargs.get("timeout", 60))
        return real(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    answer = admin.post(f"/api/v1/sources/{made}/dry-run")
    assert answer.status_code == 504, answer.text


def test_a_connector_sees_none_of_the_servers_secrets_during_dry_run(admin, monkeypatch, tmp_path):
    seen = tmp_path / "seen.json"
    made = admin.source(config={"report": str(seen), "base": old_base().isoformat()})
    canaries = {name: f"canary-{name}-{secrets.token_hex(4)}" for name in SERVER_SECRETS}
    for name, value in canaries.items():
        monkeypatch.setenv(name, value)
    answer = admin.post(f"/api/v1/sources/{made}/dry-run")
    assert answer.status_code == 200, answer.text
    env = json.loads(seen.read_text())["env"]
    assert sorted(set(SERVER_SECRETS) & set(env)) == []
    assert sorted(name for name, value in canaries.items() if any(value in v for v in env.values())) == []


@pytest.mark.parametrize("enabled", [False, True])
def test_run_now_enqueues_one_manual_pull_on_the_long_queue(admin, enabled):
    made = admin.source()
    if enabled:
        assert admin.patch(f"/api/v1/sources/{made}", {"enabled": True}).status_code == 200
    first = admin.post(f"/api/v1/sources/{made}/run")
    assert first.status_code == 202, first.text
    second = admin.post(f"/api/v1/sources/{made}/run")
    assert second.status_code == 409, second.text
    jobs = pg("SELECT queue_name, args->>'started_by' AS started_by FROM procrastinate_jobs "
              "WHERE task_name = 'pull_source' AND (args->>'source_id')::int = :i", i=made)
    assert [(j.queue_name, j.started_by) for j in jobs] == [("long", "manual")]
    pg("DELETE FROM procrastinate_jobs WHERE task_name = 'pull_source' AND (args->>'source_id')::int = :i", i=made)


def test_runs_come_newest_first_up_to_the_limit(admin):
    made = admin.source()
    at = [now().replace(microsecond=0) - timedelta(hours=h) for h in (2, 1, 3)]
    for started in at:
        add_run(made, started)
    every = admin.get(f"/api/v1/sources/{made}/runs?limit=50")
    assert every.status_code == 200, every.text
    assert [as_utc(r["started_at"]) for r in every.json()] == sorted(at, reverse=True)
    two = admin.get(f"/api/v1/sources/{made}/runs?limit=2")
    assert [as_utc(r["started_at"]) for r in two.json()] == sorted(at, reverse=True)[:2]


def requests_on(source_id: int) -> list[tuple[str, str, dict | None]]:
    one = f"/api/v1/sources/{source_id}"
    return [("PATCH", one, {"name": "x"}), ("DELETE", one, None), ("POST", f"{one}/dry-run", None), ("POST", f"{one}/run", None),
            ("GET", f"{one}/runs", None)]


def every_request(source_id: int) -> list[tuple[str, str, dict | None]]:
    create = {"name": "x", "connector": "b24a_probe", "config": {}}
    return [("GET", "/api/v1/connectors", None), ("GET", "/api/v1/sources", None), ("POST", "/api/v1/sources", create),
            *requests_on(source_id)]


def test_another_projects_source_is_not_found(admin, client):
    made = admin.source()
    stranger = Admin(client)
    for method, path, body in requests_on(made):
        answer = stranger.request(method, path, json=body)
        assert answer.status_code == 404, f"{method} {path}: {answer.status_code} {answer.text}"
    assert made not in [s["id"] for s in stranger.get("/api/v1/sources").json()]
    assert len(pg("SELECT id FROM sources WHERE id = :i", i=made)) == 1


def test_viewers_and_ingest_keys_are_refused(admin, client):
    from app.db import session_scope
    from app.models import ApiKey
    from app.security import hash_token, new_token

    made = admin.source()
    raw = new_token("cb_")
    with session_scope() as db:
        db.add(ApiKey(project_id=admin.project_id, name="ingest", prefix=raw[:7], key_hash=hash_token(raw), scope="ingest"))
    for headers in (sign_in(None, admin.org, role="viewer"), {"X-API-Key": raw}):
        for method, path, body in every_request(made):
            answer = client.request(method, path, json=body, headers=headers)
            assert answer.status_code == 403, f"{method} {path}: {answer.status_code} {answer.text}"


def test_without_the_sources_feature_the_routes_are_not_there(admin):
    from app import features, main, permissions
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    assert "sources" in features.FEATURES
    made = admin.source()
    small = FastAPI()
    permissions.install(small)
    main.mount(small, frozenset(features.FEATURES) - {"sources"})
    with TestClient(small) as http:
        for method, path, body in every_request(made):
            answer = http.request(method, path, json=body, headers=admin.headers)
            assert answer.status_code == 404, f"{method} {path}: {answer.status_code} {answer.text}"


def conversation(**changes):
    from hyprel_ingest import Conversation, Turn

    ended = old_base()
    fields = {"source_type": "b24b", "external_id": "c-1", "channel": "chat", "started_at": ended - timedelta(seconds=30),
              "ended_at": ended, "steps": [Turn(role="user", content="synthetic question", start_ms=0.0)]}
    return Conversation(**{**fields, **changes})


def test_validate_accepts_a_clean_conversation():
    from hyprel_ingest.validate import validate

    assert validate(conversation(metadata={"score": 1.5, "note": "plain"}), None, None) == []


@pytest.mark.parametrize("where", ["external_id", "content", "metadata-value", "metadata-key", "tool-argument", "nan", "inf",
                                   "nested-inf"])
def test_validate_refuses_nul_bytes_and_non_finite_numbers(where):
    from hyprel_ingest import ToolCall, Turn
    from hyprel_ingest.validate import validate

    said = Turn(role="user", content="synthetic question", start_ms=0.0)
    changes = {
        "external_id": {"external_id": "c\x00-1"},
        "content": {"steps": [Turn(role="user", content="synthetic\x00question", start_ms=0.0)]},
        "metadata-value": {"metadata": {"note": "a\x00b"}},
        "metadata-key": {"metadata": {"a\x00b": "note"}},
        "tool-argument": {"steps": [said, ToolCall(call_id="t1", name="lookup", arguments={"q": "a\x00b"})]},
        "nan": {"metadata": {"score": float("nan")}},
        "inf": {"metadata": {"score": float("inf")}},
        "nested-inf": {"steps": [said, ToolCall(call_id="t1", name="lookup", arguments={"a": [{"b": float("-inf")}]})]},
    }[where]
    found = validate(conversation(**changes), None, None)
    assert [r.reason_code for r in found] == ["invalid_conversation"]
    assert "\x00" not in found[0].detail


@pytest.mark.parametrize("call", ['socket.create_connection(("127.0.0.1", {port}), timeout=5)',
                                  'socket.socket().connect(("127.0.0.1", {port}))'], ids=["create_connection", "connect"])
def test_check_blocks_sockets_before_it_imports_the_file(tmp_path, call):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(0.5)
        file = tmp_path / "calls_out.py"
        file.write_text(f"import socket\n\n{call.format(port=listener.getsockname()[1])}\n{TRACED}")
        done = cli_check(file)
        assert done.returncode == 2, done.stdout + done.stderr
        with pytest.raises(TimeoutError):
            listener.accept()
