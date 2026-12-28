# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Pull sources over HTTP (contract §7.5), the connector credential, and the hardening around the runner."""
from __future__ import annotations

import json
import secrets
from datetime import datetime, timedelta, timezone

import pytest
from app import features
from app.db import session_scope
from app.main import app
from app.models import Source, SourceRun
from app.services import pull
from background import Asked, taken
from conftest import sign_in
from fastapi.testclient import TestClient
from hyprel_ingest import validate
from sqlalchemy import select, text
from test_pull_sdk import LISTED, NOW, listed_source, row

from app.config import settings

TOKEN = "synthetic-secret-Q4x"


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    (tmp_path / "listed.py").write_text(LISTED.replace('name = "listed"', 'name = "listed"\n    secret_names = ("token",)'))
    (tmp_path / "broken.py").write_text("def (:\n")
    monkeypatch.setattr(settings, "connectors_path", tmp_path)
    return tmp_path


@pytest.fixture()
def client():
    Asked()  # empties the queue
    with TestClient(app) as c:
        sign_in(c, f"Sources {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def credential(client, secret=None) -> int:
    made = client.post("/api/v1/credentials", json={"provider": "connector", "name": secrets.token_hex(4),
                                                    "secret": json.dumps(secret or {"token": TOKEN})})
    assert made.status_code == 200, made.text
    return made.json()["id"]


def create(client, **body):
    return client.post("/api/v1/sources", json={"name": secrets.token_hex(4), "connector": "listed", **body})


def test_a_connector_credential_shows_key_names_only(client):
    made = client.post("/api/v1/credentials", json={"provider": "connector", "secret": json.dumps({"token": TOKEN, "dsn": "x://y"})})
    assert made.status_code == 200 and made.json()["hint"] == "dsn, token"
    assert TOKEN not in made.text + client.get("/api/v1/credentials").text
    tested = client.post(f"/api/v1/credentials/{made.json()['id']}/test")
    assert (tested.status_code, tested.json()["detail"]) == (409, "Use Dry Run on the source.")
    for bad in ("not json", "[]", "{}", '{"a": 1}', f'{{"a": {{"b": "{TOKEN}"}}}}'):
        refused = client.post("/api/v1/credentials", json={"provider": "connector", "secret": bad})
        assert refused.status_code == 422 and TOKEN not in refused.text, bad


def test_the_life_of_a_source(client, folder):
    found = {c["file"]: c for c in client.get("/api/v1/connectors").json()}
    assert found["listed.py"]["secret_names"] == ["token"] and not found["listed.py"]["error"]
    assert found["broken.py"]["error"] == "SyntaxError at broken.py:1"

    held = credential(client)
    assert create(client, connector="broken", credential_id=held).status_code == 422
    assert create(client, connector="nothing", credential_id=held).status_code == 422
    assert create(client, credential_id=held, config={"surprise": 1}).status_code == 422
    assert create(client).status_code == 422  # the connector needs `token`
    assert create(client, credential_id=credential(client, {"other": "x"})).status_code == 422
    assert create(client, credential_id=10**8).status_code == 422

    before = datetime.now(timezone.utc)
    made = create(client, name="Support", credential_id=held, config={"rows": [row("a", before - timedelta(hours=1))]}, evaluate=False)
    assert made.status_code == 201, made.text
    source = made.json()
    assert source["enabled"] is False and source["latest_run"] is None
    assert abs(datetime.fromisoformat(source["last_cutoff"]) - (before - timedelta(hours=24))) < timedelta(minutes=1)
    assert create(client, name="Support", credential_id=held).status_code == 409
    url = f"/api/v1/sources/{source['id']}"

    for change in ({"connector": "listed"}, {"start_at": NOW.isoformat()}, {"poll_interval_minutes": 1}, {"name": None}):
        assert client.patch(url, json=change).status_code == 422, change
    changed = client.patch(url, json={"enabled": True, "quiet_window_minutes": 5})
    assert changed.status_code == 200 and changed.json()["enabled"] is True

    dry = client.post(f"{url}/dry-run")
    assert dry.status_code == 200, dry.text
    assert [c["external_id"] for c in dry.json()["conversations"]] == ["a"] and TOKEN not in dry.text

    assert client.post(f"{url}/run").status_code == 202
    assert client.post(f"{url}/run").status_code == 409
    assert taken("pull_source") == {"source_id": source["id"], "started_by": "manual"}
    pull.pull_source(source["id"], started_by=pull.SourceRunStartedBy.MANUAL)
    [run] = client.get(f"{url}/runs").json()
    assert (run["status"], run["accepted"], run["started_by"]) == ("done", 1, "manual")
    assert client.get("/api/v1/sources").json()[0]["latest_run"]["id"] == run["id"]

    assert client.delete(url).status_code == 200
    assert client.get(f"{url}/runs").status_code == 404
    assert len(client.get("/api/v1/calls").json()) == 1


def test_a_failed_dry_run_names_the_line_and_never_the_message(client, folder):
    source = create(client, credential_id=credential(client), config={"boom": TOKEN}).json()
    refused = client.post(f"/api/v1/sources/{source['id']}/dry-run")
    assert refused.status_code == 422 and refused.json()["detail"].startswith("RuntimeError at listed.py:") and TOKEN not in refused.text


def test_another_projects_source_and_credential(client, folder):
    theirs = credential(client)
    source = create(client, credential_id=theirs).json()
    with TestClient(app) as other:
        sign_in(other, f"Other {secrets.token_hex(4)}")
        assert create(other, credential_id=theirs).status_code == 422
        url = f"/api/v1/sources/{source['id']}"
        for method, path in (("patch", url), ("delete", url), ("post", f"{url}/dry-run"), ("post", f"{url}/run"), ("get", f"{url}/runs")):
            answer = other.request(method, path, **({"json": {}} if method == "patch" else {}))
            assert answer.status_code == 404, path


def test_a_failed_run_raises_without_the_message_and_is_recorded(client, folder):
    source_id = listed_source(client.pid, [row("a")])
    with session_scope() as db:
        db.get_one(Source, source_id).config = {"rows": [], "boom": TOKEN}
    (folder / "listed.py").write_text(LISTED)
    with pytest.raises(pull.PullFailed) as failed:
        pull.pull_source(source_id, now=NOW)
    assert str(failed.value).startswith("RuntimeError at listed.py:") and TOKEN not in str(failed.value)
    assert failed.value.__context__ is None
    with session_scope() as db:
        assert [r.status for r in db.scalars(select(SourceRun).where(SourceRun.source_id == source_id))] == ["failed"]


def test_polling_queues_and_runs_nothing_itself(client, folder):
    source_id = listed_source(client.pid, [row("a")])
    pull.poll_sources()
    pull.poll_sources()  # one waits already
    with session_scope() as db:
        assert not list(db.scalars(select(SourceRun).where(SourceRun.source_id == source_id)))
        queued = db.execute(text("SELECT args, queue_name FROM procrastinate_jobs WHERE task_name = 'pull_source'")).all()
    assert [(q.args, q.queue_name) for q in queued if q.args["source_id"] == source_id] == [
        ({"source_id": source_id, "started_by": "schedule"}, "long")]
    Asked()


def test_pulled_conversations_are_scored_on_the_slow_queue(client, folder):
    (folder / "listed.py").write_text(LISTED)
    source_id = listed_source(client.pid, [row("a")], evaluate=True)
    pull.pull_source(source_id, now=NOW)
    with session_scope() as db:
        queues = db.scalars(text("SELECT queue_name FROM procrastinate_jobs WHERE task_name = 'score_conversation'")).all()
    assert list(queues) == ["slow"]
    Asked()


def test_the_dry_run_subprocess_gets_an_allowlist(monkeypatch):
    for key in ("DEFAULT_DATABASE_PASSWORD", "PIIMASK_TAG_KEY", "VAULT_KEY", "DATABASE_URL", "CLICKHOUSE_URL", "OPENAI_API_KEY", "UNHEARD_OF"):
        monkeypatch.setenv(key, "canary")
    monkeypatch.setenv("LC_ALL", "C")
    env = pull._child_environment()
    assert "canary" not in env.values() and env["LC_ALL"] == "C" and env["PYTHONDONTWRITEBYTECODE"] == "1"


@pytest.mark.parametrize("change,detail", [
    ({"metadata": {"a": "x\x00y"}}, "metadata.a: must not contain a NUL character"),
    ({"metadata": {"a": [float("nan")]}}, "metadata.a[0]: must be a finite number"),
    ({"metadata": {"a": float("inf")}}, "metadata.a: must be a finite number"),
    ({"steps": [{"kind": "turn", "role": "user", "content": "hi", "start_ms": 1e15}]}, "steps[0].start_ms: must be at most a year"),
    ({"steps": [{"kind": "turn", "role": "user", "content": "hi", "end_ms": -5}]}, "steps[0].end_ms: must not be negative"),
])
def test_the_gate_refuses_what_no_database_keeps(change, detail):
    said = {"source_type": "x", "external_id": "a", "ended_at": NOW.isoformat(), "steps": [{"kind": "turn", "role": "user", "content": "hi"}]}
    assert [r.detail for r in validate({**said, **change}, None, None)] == [detail]


def test_check_is_offline_while_the_file_loads_and_survives_sys_exit(tmp_path):
    from test_pull_sdk import cli

    file = tmp_path / "bad.py"
    file.write_text("import socket\nsocket.create_connection(('localhost', 1))\n" + LISTED)
    done = cli("check", str(file))
    assert done.returncode == 2 and "OSError" in done.stderr
    file.write_text(LISTED.replace("for row in rows:", "raise SystemExit(0)\n        for row in rows:"))
    done = cli("check", str(file))
    assert done.returncode == 1 and json.loads(done.stdout)["accepted"] == 0


def test_the_feature_needs_agents_and_conversations():
    assert features.FEATURES["sources"] == ("agents", "conversations")


def test_a_refused_credential_body_never_echoes_the_secret(client):
    for body in ({"provider": "connector", "secret": [TOKEN]}, {"secret": TOKEN}, {"provider": "connector", "secret": {"token": TOKEN}, "meta": TOKEN},
                 [TOKEN]):
        refused = client.post("/api/v1/credentials", json=body)
        assert refused.status_code == 422 and TOKEN not in refused.text, body


@pytest.mark.parametrize("key", ["a\x00b", "a\ud800b"])
def test_a_credential_key_name_that_is_not_text_is_refused(client, key):
    for secret in (json.dumps({key: TOKEN}), {key: TOKEN}):
        body = json.dumps({"provider": "connector", "secret": secret})  # ascii: a surrogate travels as its escape
        refused = client.post("/api/v1/credentials", content=body, headers={"content-type": "application/json"})
        assert refused.status_code == 422 and TOKEN not in refused.text, refused.text


@pytest.mark.parametrize("start_at", ["0001-01-01T00:00:00+05:00", "1969-12-31T23:59:59Z", "2100-01-01T00:00:01Z", "9999-12-31T23:59:59-05:00"])
def test_a_start_outside_the_range_is_refused(client, folder, start_at):
    assert create(client, credential_id=credential(client), start_at=start_at).status_code == 422
    assert client.get("/api/v1/sources").json() == []


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", '"\\ud800"'])
def test_config_that_no_answer_can_carry_is_refused(client, folder, value):
    held = credential(client)
    source = create(client, credential_id=held).json()
    config = '{"rows": [{"x": %s}]}' % value
    headers = {"content-type": "application/json"}
    made = client.post("/api/v1/sources", content='{"name": "n", "connector": "listed", "credential_id": %d, "config": %s}' % (held, config),
                       headers=headers)
    changed = client.patch(f"/api/v1/sources/{source['id']}", content='{"config": %s}' % config, headers=headers)
    assert (made.status_code, changed.status_code) == (422, 422)
    assert [s["config"] for s in client.get("/api/v1/sources").json()] == [{}]


@pytest.mark.parametrize("field", ["agent_id", "credential_id"])
@pytest.mark.parametrize("value", [0, -1, 2**31, 2**63])
def test_an_id_outside_32_bits_is_refused(client, folder, field, value):
    held = credential(client)
    source = create(client, credential_id=held).json()
    assert create(client, **{"credential_id": held, field: value}).status_code == 422
    assert client.patch(f"/api/v1/sources/{source['id']}", json={field: value}).status_code == 422


def test_a_connector_name_is_not_silently_overwritten(client):
    body = {"provider": "connector", "name": "warehouse", "secret": json.dumps({"token": TOKEN})}
    first = client.post("/api/v1/credentials", json=body).json()
    refused = client.post("/api/v1/credentials", json={**body, "secret": json.dumps({"other": "NEW-SECRET-Z9"})})
    assert refused.status_code == 409 and "warehouse" in refused.json()["detail"] and "NEW-SECRET-Z9" not in refused.text
    kept = next(c for c in client.get("/api/v1/credentials").json() if c["id"] == first["id"])
    assert (kept["hint"], kept["id"]) == ("token", first["id"])
    replaced = client.post("/api/v1/credentials", json={**body, "secret": json.dumps({"other": "NEW-SECRET-Z9"}), "replace": True})
    assert replaced.status_code == 200 and replaced.json()["id"] == first["id"] and replaced.json()["hint"] == "other"
    with TestClient(app) as other:  # another project's credential of the same name does not matter
        sign_in(other, f"Other {secrets.token_hex(4)}")
        assert other.post("/api/v1/credentials", json=body).status_code == 200


def test_two_creates_of_one_name_at_once_give_one_409(client):
    from concurrent.futures import ThreadPoolExecutor

    body = {"provider": "connector", "name": "racing", "secret": json.dumps({"token": TOKEN})}
    with ThreadPoolExecutor(2) as pool:
        codes = sorted(pool.map(lambda _: client.post("/api/v1/credentials", json=body).status_code, range(2)))
    assert codes == [200, 409]


def test_a_credential_a_source_uses_cannot_be_deleted(client, folder):
    held = credential(client)
    names = [f"Src{i}" for i in range(5)]
    for n in names:
        assert create(client, name=n, credential_id=held).status_code == 201
    refused = client.delete(f"/api/v1/credentials/{held}")
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert "'Src0', 'Src1', 'Src2' and 2 more" in detail
    assert any(c["id"] == held for c in client.get("/api/v1/credentials").json())
    free = credential(client)
    assert client.delete(f"/api/v1/credentials/{free}").status_code == 200
    with TestClient(app) as other:  # another project's id is not found
        sign_in(other, f"Other {secrets.token_hex(4)}")
        assert other.delete(f"/api/v1/credentials/{held}").status_code == 404


def test_deleting_a_credential_another_request_just_deleted_is_a_404(client):
    from concurrent.futures import ThreadPoolExecutor
    from time import sleep

    from app.db import engine

    gone = credential(client)
    with engine.connect() as holder, engine.connect() as watcher:
        holder.execute(text("DELETE FROM credentials WHERE id = :i"), {"i": gone})  # not committed: this request holds the row lock
        with ThreadPoolExecutor(1) as pool:
            second = pool.submit(client.delete, f"/api/v1/credentials/{gone}")
            for _ in range(100):  # until the second request is blocked on that lock
                if watcher.execute(text("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock' AND query LIKE '%FROM credentials%FOR UPDATE%'")).scalar():
                    break
                sleep(0.05)
            holder.commit()
            assert second.result(timeout=10).status_code == 404
