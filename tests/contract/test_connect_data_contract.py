# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Contract tests for track 4a (connect data), written from the frozen contract and through the public API only.

1. `GET /sources?agent_id=<id>` lists that agent's sources; another project's agent is 404; without it nothing changes.
2. `POST /sources` takes `new_credential: {name, secret: {<secret name>: <text>}}` instead of `credential_id`. Both is 422.
   The key and the source are stored together or not at all. A taken key name is the 409 `POST /credentials` gives and
   never replaces. Secret names must match the connector's `secret_names`, else 422 naming the missing or extra ones.
   No answer, error or log ever holds a secret value.
3. A source that picks a credential just as it is deleted says the credential is gone, not that the name is taken."""
from __future__ import annotations

import json
import logging
import secrets
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from app.config import settings
from app.db import engine as db_engine
from app.db import session_scope
from app.main import app
from app.models import Credential, Source, SourceRun
from app.stack import get_secret
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.orm import Session
from test_pull_sdk import LISTED, row

MARK = "QA-SECRET-"
TOKEN = f"{MARK}token-Q4x91"
OTHER = f"{MARK}other-Z9k27"
USER = f"{MARK}user-A1b02"
PASSWORD = f"{MARK}password-C3d03"
EXTRA = f"{MARK}extra-E5f04"


@pytest.fixture(autouse=True)
def no_secret_in_any_log(caplog, capfd):
    """Whatever a test does, no log line, traceback or printed text holds a secret value."""
    caplog.set_level(logging.DEBUG)
    yield
    out = capfd.readouterr()
    assert MARK not in caplog.text + out.out + out.err, "a secret value reached a log or the output"


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    (tmp_path / "listed.py").write_text(LISTED.replace('name = "listed"', 'name = "listed"\n    secret_names = ("token",)'))
    (tmp_path / "twokeys.py").write_text(LISTED.replace('name = "listed"', 'name = "twokeys"\n    secret_names = ("user", "password")'))
    (tmp_path / "broken.py").write_text("def (:\n")
    monkeypatch.setattr(settings, "connectors_path", tmp_path)
    return tmp_path


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Connect data {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


@pytest.fixture()
def other():
    with TestClient(app) as c:
        sign_in(c, f"Other project {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def blocked_or_done(pending) -> None:
    """Wait until the request behind `pending` waits on a row lock (or has already answered)."""
    deadline = time.monotonic() + 30
    waiting = text("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'")
    while not pending.done():
        with db_engine.connect() as conn:
            if conn.scalar(waiting):
                return
        assert time.monotonic() < deadline, "the request neither answered nor waited on a lock"
        time.sleep(0.05)


def agent(c, name="Support bot") -> int:
    made = c.post("/api/v1/agents", json={"name": f"{name} {secrets.token_hex(3)}", "provider": "vapi", "description": "x"})
    assert made.status_code == 200, made.text
    return made.json()["id"]


def key(name=None, **secret):
    return {"name": name or f"key-{secrets.token_hex(3)}", "secret": secret or {"token": TOKEN}}


def create(c, new_credential=None, **body):
    payload = {"name": f"src-{secrets.token_hex(3)}", "connector": "listed", **body}
    if new_credential is not None:
        payload["new_credential"] = new_credential
    return c.post("/api/v1/sources", json=payload)


def created(response) -> dict:
    assert response.status_code == 201, response.text
    return response.json()


def stored(c) -> tuple[list[str], list[str]]:
    """The names of this project's connector keys and sources, read from the database."""
    with session_scope() as db:
        keys = db.scalars(select(Credential.name).where(Credential.project_id == c.pid, Credential.provider == "connector").order_by(Credential.name))
        sources = db.scalars(select(Source.name).where(Source.project_id == c.pid).order_by(Source.name))
        return list(keys), list(sources)


def held_secret(c, credential_id) -> dict:
    with session_scope() as db:
        found = get_secret(db, c.pid, "connector", credential_id)
        assert found is not None
        return json.loads(found.value)


def api_keys(c) -> dict[int, dict]:
    return {r["id"]: r for r in c.get("/api/v1/credentials").json()}


def everything_shown(c) -> str:
    """Every route that could show a key or a source."""
    paths = ["/api/v1/credentials", "/api/v1/sources", "/api/v1/connectors", "/api/v1/auth/me"]
    return "\n".join(c.get(p).text for p in paths)


def start_run(source_id: int, accepted: int) -> None:
    at = datetime.now(timezone.utc) - timedelta(minutes=5)
    with session_scope() as db:
        db.add(SourceRun(source_id=source_id, started_by="manual", status="done", last_cutoff=at - timedelta(hours=1), cutoff=at,
                         accepted=accepted, started_at=at, duration_ms=1200))


# 1. GET /sources?agent_id=

def test_it_lists_only_that_agents_sources(client, folder):
    mine, theirs = agent(client, "Mine"), agent(client, "Theirs")
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "shared", "secret": {"token": TOKEN}}).json()["id"]
    a1 = create(client, credential_id=held, agent_id=mine, name="a1").json()
    a2 = create(client, credential_id=held, agent_id=mine, name="a2").json()
    b1 = create(client, credential_id=held, agent_id=theirs, name="b1").json()
    loose = create(client, credential_id=held, name="loose").json()
    start_run(a1["id"], 37)

    found = client.get(f"/api/v1/sources?agent_id={mine}")
    assert found.status_code == 200, found.text
    assert sorted(s["id"] for s in found.json()) == sorted([a1["id"], a2["id"]])
    assert b1["id"] not in [s["id"] for s in found.json()] and loose["id"] not in [s["id"] for s in found.json()]
    by_id = {s["id"]: s for s in found.json()}
    assert by_id[a1["id"]]["latest_run"]["accepted"] == 37 and by_id[a2["id"]]["latest_run"] is None
    everything = {s["id"]: s for s in client.get("/api/v1/sources").json()}
    assert by_id[a1["id"]] == everything[a1["id"]]  # the same row as the full list shows


def test_an_agent_with_no_sources_gets_an_empty_list(client, folder):
    empty, busy = agent(client, "Empty"), agent(client, "Busy")
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "k", "secret": {"token": TOKEN}}).json()["id"]
    create(client, credential_id=held, agent_id=busy)
    answer = client.get(f"/api/v1/sources?agent_id={empty}")
    assert answer.status_code == 200 and answer.json() == []


def test_without_agent_id_every_source_of_the_project_is_listed_as_today(client, other, folder):
    mine = agent(client)
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "k", "secret": {"token": TOKEN}}).json()["id"]
    made = [create(client, credential_id=held, agent_id=mine, name="with-agent").json(), create(client, credential_id=held, name="no-agent").json()]
    theirs = other.post("/api/v1/credentials", json={"provider": "connector", "name": "k", "secret": {"token": OTHER}}).json()["id"]
    foreign = create(other, credential_id=theirs, name="foreign").json()
    listed = client.get("/api/v1/sources")
    assert listed.status_code == 200
    assert sorted(s["id"] for s in listed.json()) == sorted(s["id"] for s in made)
    assert foreign["id"] not in [s["id"] for s in listed.json()]
    assert [s["id"] for s in other.get("/api/v1/sources").json()] == [foreign["id"]]


def test_another_projects_agent_is_404_and_names_nothing(client, other, folder):
    theirs = agent(other, "Their agent")
    held = other.post("/api/v1/credentials", json={"provider": "connector", "name": "k", "secret": {"token": OTHER}}).json()["id"]
    secret_named = create(other, credential_id=held, agent_id=theirs, name="their-private-source").json()
    refused = client.get(f"/api/v1/sources?agent_id={theirs}")
    assert refused.status_code == 404, refused.text
    said = refused.text.replace(f"Agent {theirs} ", "Agent ")  # the request named it, and the source can have the same number
    assert "their-private-source" not in said and str(secret_named["id"]) not in said
    assert [s["name"] for s in other.get(f"/api/v1/sources?agent_id={theirs}").json()] == ["their-private-source"]
    mine = agent(client)
    assert other.get(f"/api/v1/sources?agent_id={mine}").status_code == 404


def test_an_agent_that_does_not_exist_is_404(client, folder):
    assert client.get("/api/v1/sources?agent_id=99999999").status_code == 404


# 2. POST /sources with new_credential

def test_a_new_key_and_the_source_are_stored_together_and_nothing_shows_the_secret(client, folder):
    mine = agent(client)
    made = create(client, key("warehouse"), name="Support pull", agent_id=mine, config={"rows": []}, evaluate=False)
    assert made.status_code == 201, made.text
    source = made.json()
    assert source["enabled"] is False and source["agent_id"] == mine and source["name"] == "Support pull"
    assert isinstance(source["credential_id"], int)
    saved = api_keys(client)[source["credential_id"]]
    assert (saved["name"], saved["provider"], saved["hint"]) == ("warehouse", "connector", "token")
    assert held_secret(client, source["credential_id"]) == {"token": TOKEN}
    assert stored(client) == (["warehouse"], ["Support pull"])
    assert TOKEN not in made.text + everything_shown(client) + client.get(f"/api/v1/sources?agent_id={mine}").text


def test_the_source_made_with_a_new_key_dry_runs_with_that_key(client, folder):
    at = datetime.now(timezone.utc) - timedelta(hours=1)
    saved = created(create(client, key(), config={"rows": [row("conv-1", at)]}, evaluate=False))
    dry = client.post(f"/api/v1/sources/{saved['id']}/dry-run")
    assert dry.status_code == 200, dry.text
    assert [c["external_id"] for c in dry.json()["conversations"]] == ["conv-1"] and TOKEN not in dry.text
    assert client.get("/api/v1/sources").json()[0]["enabled"] is False  # a dry run does not turn it on


def test_a_connector_with_two_secret_names_takes_both(client, folder):
    made = create(client, key("pair", user=USER, password=PASSWORD), connector="twokeys")
    assert made.status_code == 201, made.text
    assert held_secret(client, made.json()["credential_id"]) == {"user": USER, "password": PASSWORD}
    assert api_keys(client)[made.json()["credential_id"]]["hint"] == "password, user"
    assert USER not in everything_shown(client) + made.text and PASSWORD not in everything_shown(client) + made.text


def test_both_credential_id_and_new_credential_is_422_and_stores_nothing(client, folder):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "old", "secret": {"token": OTHER}}).json()["id"]
    before = stored(client)
    both = create(client, key("fresh"), credential_id=held)
    assert both.status_code == 422, both.text
    assert TOKEN not in both.text and OTHER not in both.text  # the validator's own echo of the body
    assert stored(client) == before


def test_a_taken_key_name_is_the_same_409_as_post_credentials_and_never_replaces(client, folder):
    first = client.post("/api/v1/credentials", json={"provider": "connector", "name": "warehouse", "secret": {"token": OTHER}})
    assert first.status_code == 200
    plain = client.post("/api/v1/credentials", json={"provider": "connector", "name": "warehouse", "secret": {"token": TOKEN}})
    before = stored(client)
    refused = create(client, key("warehouse"))
    assert refused.status_code == plain.status_code == 409, refused.text
    assert refused.json() == plain.json()
    assert TOKEN not in refused.text and OTHER not in refused.text
    assert held_secret(client, first.json()["id"]) == {"token": OTHER}
    assert api_keys(client)[first.json()["id"]] == first.json()
    assert stored(client) == before  # no source was left behind


def test_a_replace_flag_smuggled_into_the_new_key_does_not_replace(client, folder):
    first = client.post("/api/v1/credentials", json={"provider": "connector", "name": "warehouse", "secret": {"token": OTHER}}).json()
    before = stored(client)
    sneaky = create(client, {**key("warehouse"), "replace": True})
    assert sneaky.status_code in (409, 422), sneaky.text
    assert held_secret(client, first["id"]) == {"token": OTHER}
    assert stored(client) == before


def test_a_taken_source_name_is_409_and_leaves_no_key(client, folder):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "old", "secret": {"token": OTHER}}).json()["id"]
    assert create(client, credential_id=held, name="Support").status_code == 201
    before = stored(client)
    refused = create(client, key("brand-new"), name="Support")
    assert refused.status_code == 409, refused.text
    assert TOKEN not in refused.text
    assert stored(client) == before and "brand-new" not in before[0]
    assert create(client, key("brand-new"), name="Support 2").status_code == 201  # the key name was not left taken


@pytest.mark.parametrize("config", [{"surprise": 1}, {"rows": "not a list"}, {"rows": [], "boom": 5}])
def test_a_bad_config_is_422_and_leaves_neither(client, folder, config):
    before = stored(client)
    refused = create(client, key("never-saved"), config=config)
    assert refused.status_code == 422, refused.text
    assert TOKEN not in refused.text
    assert stored(client) == before
    assert create(client, key("never-saved")).status_code == 201


@pytest.mark.parametrize("connector", ["nothing", "broken"])
def test_a_connector_that_cannot_be_used_is_422_and_leaves_neither(client, folder, connector):
    before = stored(client)
    refused = create(client, key("never-saved"), connector=connector)
    assert refused.status_code == 422, refused.text
    assert TOKEN not in refused.text and stored(client) == before


@pytest.mark.parametrize("secret, missing, extras", [
    ({}, ["token"], []),
    ({"wrong": EXTRA}, ["token"], ["wrong"]),
    ({"token": TOKEN, "wrong": EXTRA}, [], ["wrong"]),
    ({"token": TOKEN, "wrong": EXTRA, "spare": OTHER}, [], ["wrong", "spare"]),
])
def test_secret_names_must_match_the_connector_and_the_422_names_the_missing_and_counts_the_extra(client, folder, secret, missing, extras):
    """A name that is sent but not wanted may be the secret itself, so it is counted, never quoted back."""
    before = stored(client)
    refused = create(client, {"name": "never-saved", "secret": secret})
    assert refused.status_code == 422, refused.text
    for name in missing:
        assert name in refused.text, (name, refused.text)
    if extras:
        counted = "1 other name was sent" if len(extras) == 1 else f"{len(extras)} other names were sent"
        assert counted in refused.text, (counted, refused.text)
    else:
        assert "other name" not in refused.text
    for name in extras:
        assert name not in refused.text, (name, refused.text)
    for value in (TOKEN, EXTRA, OTHER):
        assert value not in refused.text
    assert stored(client) == before


def test_the_422_for_a_two_key_connector_names_only_the_one_that_is_missing(client, folder):
    refused = create(client, key("never-saved", user=USER), connector="twokeys")
    assert refused.status_code == 422, refused.text
    assert "password" in refused.text and USER not in refused.text
    assert stored(client) == ([], [])


@pytest.mark.parametrize("secret", [
    f"{TOKEN}",
    [TOKEN],
    {"token": [TOKEN]},
    {"token": {"nested": TOKEN}},
    {"token": TOKEN, "n": 5},
    {"": TOKEN},
])
def test_a_secret_of_the_wrong_shape_is_422_and_is_not_echoed(client, folder, secret):
    before = stored(client)
    refused = create(client, {"name": "never-saved", "secret": secret})
    assert refused.status_code == 422, refused.text
    assert TOKEN not in refused.text
    assert stored(client) == before


@pytest.mark.parametrize("bad", [{"poll_interval_minutes": 1}, {"quiet_window_minutes": 0}, {"start_at": "yesterday"}, {"name": ""}])
def test_another_field_the_validator_refuses_does_not_echo_the_secret_or_leave_a_key(client, folder, bad):
    before = stored(client)
    refused = create(client, key("never-saved"), **bad)
    assert refused.status_code == 422, refused.text
    assert TOKEN not in refused.text and stored(client) == before


def test_another_projects_agent_is_refused_and_leaves_neither(client, other, folder):
    foreign = agent(other)
    before = stored(client)
    refused = create(client, key("never-saved"), agent_id=foreign)
    assert refused.status_code == 404, refused.text
    assert TOKEN not in refused.text and stored(client) == before
    assert stored(other) == ([], [])


def test_the_same_key_name_in_another_project_is_not_taken(client, other, folder):
    mine = created(create(client, key("shared-name")))
    theirs = create(other, key("shared-name", token=OTHER))
    assert theirs.status_code == 201, theirs.text
    assert theirs.json()["credential_id"] != mine["credential_id"]
    assert held_secret(client, mine["credential_id"]) == {"token": TOKEN}
    assert held_secret(other, theirs.json()["credential_id"]) == {"token": OTHER}
    assert OTHER not in everything_shown(client) and TOKEN not in everything_shown(other)
    assert mine["credential_id"] not in api_keys(other)


def test_a_key_of_another_project_cannot_be_named_by_id_next_to_a_new_one(client, other, folder):
    theirs = other.post("/api/v1/credentials", json={"provider": "connector", "name": "k", "secret": {"token": OTHER}}).json()["id"]
    refused = create(client, credential_id=theirs)
    assert refused.status_code == 422, refused.text  # as today
    assert OTHER not in refused.text and stored(client) == ([], [])


def inject_failure(table: str, name: str):
    """A trigger that makes the insert of one named row fail inside the database, whatever order the code stores in."""
    trigger = f"qa_fail_{table}"
    with db_engine.begin() as conn:
        conn.execute(text("CREATE OR REPLACE FUNCTION qa_fail() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
                          "IF NEW.name = TG_ARGV[0] THEN RAISE EXCEPTION 'injected failure'; END IF; RETURN NEW; END $$"))
        conn.execute(text(f"DROP TRIGGER IF EXISTS {trigger} ON {table}"))
        conn.execute(text(f"CREATE TRIGGER {trigger} BEFORE INSERT ON {table} FOR EACH ROW EXECUTE FUNCTION qa_fail('{name}')"))
    return trigger


def clear_failure(table: str, trigger: str) -> None:
    with db_engine.begin() as conn:
        conn.execute(text(f"DROP TRIGGER IF EXISTS {trigger} ON {table}"))


@pytest.mark.parametrize("table, fails", [("sources", "the source"), ("credentials", "the key")])
def test_a_failure_inside_the_database_leaves_neither_and_shows_no_secret(client, folder, table, fails):
    name = f"qa-boom-{secrets.token_hex(3)}"
    trigger = inject_failure(table, name)
    try:
        with TestClient(app, raise_server_exceptions=False) as quiet:
            quiet.headers.update(client.headers)
            before = stored(client)
            body = key(name) if table == "credentials" else key(f"key-{name}")
            failed = create(quiet, body, name=name if table == "sources" else f"src-{name}")
            assert failed.status_code >= 400, (fails, failed.status_code)
            assert TOKEN not in failed.text
            assert stored(client) == before, f"{fails} failing left half of the pair behind"
    finally:
        clear_failure(table, trigger)
    assert create(client, key(f"key-{name}"), name=f"src-{name}").status_code == 201


def new_source(c, name: str) -> Session:
    """An uncommitted source of that name, held open by another transaction."""
    other = Session(db_engine)
    other.add(Source(project_id=c.pid, name=name, connector="listed", config={}, cursor={"last_cutoff": datetime.now(timezone.utc).isoformat()}))
    other.flush()
    return other


def test_a_create_that_loses_to_an_uncommitted_source_of_the_name_is_409_and_leaves_no_key(client, folder):
    with TestClient(app, raise_server_exceptions=False) as second, ThreadPoolExecutor(1) as pool:
        second.headers.update(client.headers)
        holder = new_source(client, "Taken a moment ago")
        try:
            pending = pool.submit(create, second, key("late-key"), name="Taken a moment ago")
            blocked_or_done(pending)
            holder.commit()
        finally:
            holder.close()
        answer = pending.result(timeout=60)
    assert answer.status_code == 409, answer.text
    assert TOKEN not in answer.text
    assert stored(client) == ([], ["Taken a moment ago"])


def test_a_create_that_loses_to_an_uncommitted_key_of_the_name_is_409_and_leaves_no_source(client, folder):
    from app.seed import upsert_credential

    with TestClient(app, raise_server_exceptions=False) as second, ThreadPoolExecutor(1) as pool:
        second.headers.update(client.headers)
        with Session(db_engine) as holder:
            cred = upsert_credential(holder, client.pid, "connector", json.dumps({"token": OTHER}), name="held-key")
            holder.flush()
            held_id = cred.id
            pending = pool.submit(create, second, key("held-key"), name="Never stored")
            blocked_or_done(pending)
            holder.commit()
        answer = pending.result(timeout=60)
    assert answer.status_code == 409, answer.text
    assert TOKEN not in answer.text and OTHER not in answer.text
    assert held_secret(client, held_id) == {"token": OTHER}
    assert stored(client) == (["held-key"], [])


def run_pair(client, first: dict, second: dict) -> list[int]:
    """Two requests released at the same instant, each on its own client; both apps are started before any thread."""
    with TestClient(app, raise_server_exceptions=False) as one, TestClient(app, raise_server_exceptions=False) as two, ThreadPoolExecutor(2) as pool:
        one.headers.update(client.headers)
        two.headers.update(client.headers)
        barrier = threading.Barrier(2)

        def go(c, body):
            barrier.wait(timeout=30)
            return c.post("/api/v1/sources", json=body).status_code

        return sorted(pool.map(go, [one, two], [first, second]))


def test_two_creates_of_one_key_name_give_one_201_and_one_409_and_the_loser_leaves_no_source(client, folder):
    for round_ in range(3):
        a = {"name": f"a-{round_}", "connector": "listed", "new_credential": key(f"race-{round_}", token=TOKEN)}
        b = {"name": f"b-{round_}", "connector": "listed", "new_credential": key(f"race-{round_}", token=OTHER)}
        assert run_pair(client, a, b) == [201, 409], round_
        keys, sources = stored(client)
        assert keys.count(f"race-{round_}") == 1
        assert len([s for s in sources if s in (f"a-{round_}", f"b-{round_}")]) == 1


def test_two_creates_of_one_source_name_give_one_201_and_one_409_and_the_loser_leaves_no_key(client, folder):
    for round_ in range(3):
        a = {"name": f"same-{round_}", "connector": "listed", "new_credential": key(f"key-a-{round_}", token=TOKEN)}
        b = {"name": f"same-{round_}", "connector": "listed", "new_credential": key(f"key-b-{round_}", token=OTHER)}
        assert run_pair(client, a, b) == [201, 409], round_
        keys, sources = stored(client)
        assert sources.count(f"same-{round_}") == 1
        assert len([k for k in keys if k in (f"key-a-{round_}", f"key-b-{round_}")]) == 1


def test_a_source_that_picks_a_credential_as_it_is_deleted_says_the_credential_is_gone(client, folder):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "going", "secret": {"token": TOKEN}}).json()["id"]
    with TestClient(app, raise_server_exceptions=False) as second, ThreadPoolExecutor(1) as pool:
        second.headers.update(client.headers)
        with Session(db_engine) as deleter:
            deleter.delete(deleter.get_one(Credential, held))
            deleter.flush()
            pending = pool.submit(create, second, credential_id=held, name="Support pull")
            blocked_or_done(pending)
            deleter.commit()
        answer = pending.result(timeout=60)
    assert answer.status_code in (404, 409, 422), answer.text
    said = answer.text.lower()
    assert "credential" in said or "key" in said, answer.text
    assert "exists already" not in said and "of this name" not in said, answer.text  # the old wrong answer
    assert stored(client) == ([], [])
    assert TOKEN not in answer.text


# unchanged behaviour

def test_picking_a_saved_key_by_id_works_as_before(client, folder):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "saved", "secret": {"token": TOKEN}}).json()["id"]
    made = create(client, credential_id=held, name="By id")
    assert made.status_code == 201 and made.json()["credential_id"] == held
    assert stored(client) == (["saved"], ["By id"])


def test_a_connector_that_needs_a_key_still_refuses_a_source_without_one(client, folder):
    refused = create(client)
    assert refused.status_code == 422 and "token" in refused.text
    assert stored(client) == ([], [])


def test_a_taken_source_name_by_id_is_still_the_old_409(client, folder):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "saved", "secret": {"token": TOKEN}}).json()["id"]
    assert create(client, credential_id=held, name="Support").status_code == 201
    again = create(client, credential_id=held, name="Support")
    assert (again.status_code, again.json()["detail"]) == (409, "A source of this name exists already")


def test_a_plain_credential_post_still_refuses_a_taken_name(client, folder):
    body = {"provider": "connector", "name": "same", "secret": {"token": TOKEN}}
    assert client.post("/api/v1/credentials", json=body).status_code == 200
    assert client.post("/api/v1/credentials", json=body).status_code == 409


# 3. the contract's later additions

def admin_key(c) -> dict:
    """The headers of an admin API key of this project, and no session."""
    made = c.post("/api/v1/api-keys", json={"name": f"ci-{secrets.token_hex(3)}", "scope": "admin"})
    assert made.status_code == 200, made.text
    return {"X-API-Key": made.json()["key"], "cookie": ""}


def test_an_admin_api_key_sending_new_credential_is_403_with_the_sentence_of_post_credentials_and_stores_nothing(client, folder):
    as_key = admin_key(client)
    plain = client.post("/api/v1/credentials", json={"provider": "connector", "name": "by-key", "secret": {"token": TOKEN}}, headers=as_key)
    assert plain.status_code == 403, plain.text
    before = stored(client)
    refused = client.post("/api/v1/sources", json={"name": "By key", "connector": "listed", "new_credential": key("by-key")}, headers=as_key)
    assert refused.status_code == 403, refused.text
    assert refused.json() == plain.json()
    assert TOKEN not in refused.text
    assert stored(client) == before


def test_an_admin_api_key_still_creates_a_source_with_an_existing_credential_id(client, folder):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "saved", "secret": {"token": TOKEN}}).json()["id"]
    made = client.post("/api/v1/sources", json={"name": "By key", "connector": "listed", "credential_id": held}, headers=admin_key(client))
    assert made.status_code == 201, made.text
    assert made.json()["credential_id"] == held
    assert stored(client) == (["saved"], ["By key"])


def holds_input(found) -> bool:
    if isinstance(found, dict):
        return "input" in found or any(holds_input(v) for v in found.values())
    return isinstance(found, list) and any(holds_input(v) for v in found)


def posted(c, **body):
    return c.post("/api/v1/sources", json={"name": f"src-{secrets.token_hex(3)}", "connector": "listed", **body})


BAD_ANSWERS = {
    "post: a secret pasted into credential_id": lambda c, sid: posted(c, credential_id=TOKEN),
    "post: a secret pasted into config": lambda c, sid: posted(c, config=TOKEN),
    "post: a secret pasted into config, with a new key": lambda c, sid: posted(c, config=TOKEN, new_credential=key("a-key")),
    "post: a number for the name": lambda c, sid: posted(c, name=12345, new_credential=key("a-key")),
    "post: new_credential is text": lambda c, sid: posted(c, new_credential=TOKEN),
    "post: new_credential is a list": lambda c, sid: posted(c, new_credential=[TOKEN]),
    "post: a secret value that is an object": lambda c, sid: posted(c, new_credential={"name": "k", "secret": {"token": {"n": TOKEN}}}),
    "post: both a credential and a new key": lambda c, sid: posted(c, credential_id=1, new_credential=key("a-key")),
    "post: a field the validator refuses, with a new key": lambda c, sid: posted(c, poll_interval_minutes=1, new_credential=key("a-key")),
    "post: the body is a list": lambda c, sid: c.post("/api/v1/sources", json=[TOKEN]),
    "post: the body is not JSON": lambda c, sid: c.post("/api/v1/sources", content=f'{{"name": "{TOKEN}"', headers={"content-type": "application/json"}),
    "patch: new_credential": lambda c, sid: c.patch(f"/api/v1/sources/{sid}", json={"new_credential": key("a-key")}),
    "patch: a secret pasted into credential_id": lambda c, sid: c.patch(f"/api/v1/sources/{sid}", json={"credential_id": TOKEN}),
    "patch: a secret pasted into config": lambda c, sid: c.patch(f"/api/v1/sources/{sid}", json={"config": TOKEN}),
    "patch: a secret pasted into enabled": lambda c, sid: c.patch(f"/api/v1/sources/{sid}", json={"enabled": TOKEN}),
    "patch: a secret as a field name": lambda c, sid: c.patch(f"/api/v1/sources/{sid}", json={TOKEN: "x"}),
    "patch: the body is a list": lambda c, sid: c.patch(f"/api/v1/sources/{sid}", json=[TOKEN]),
    "get: a secret as agent_id": lambda c, sid: c.get(f"/api/v1/sources?agent_id={TOKEN}"),
    "get runs: a secret as limit": lambda c, sid: c.get(f"/api/v1/sources/{sid}/runs?limit={TOKEN}"),
    "get runs: a limit out of range": lambda c, sid: c.get(f"/api/v1/sources/{sid}/runs?limit=0"),
}


@pytest.mark.parametrize("case", list(BAD_ANSWERS))
def test_no_422_under_sources_holds_an_input_value(client, folder, case):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "saved", "secret": {"token": OTHER}}).json()["id"]
    sid = created(posted(client, credential_id=held))["id"]
    before = stored(client)
    refused = BAD_ANSWERS[case](client, sid)
    assert refused.status_code == 422, (refused.status_code, refused.text)
    assert not holds_input(refused.json()), refused.text
    assert MARK not in refused.text
    assert stored(client) == before


@pytest.mark.parametrize("method, tail", [("patch", ""), ("delete", ""), ("get", "/runs"), ("post", "/dry-run"), ("post", "/run")])
@pytest.mark.parametrize("bad_id", ["abc", TOKEN])
def test_a_malformed_source_id_keeps_its_404(client, folder, method, tail, bad_id):
    sent = client.request(method, f"/api/v1/sources/{bad_id}{tail}", **({"json": {}} if method == "patch" else {}))
    assert sent.status_code == 404, sent.text
    assert MARK not in sent.text


def test_a_null_character_in_a_new_key_name_is_422_not_500(client, folder):
    before = stored(client)
    with TestClient(app, raise_server_exceptions=False) as quiet:
        quiet.headers.update(client.headers)
        refused = create(quiet, key("bad\x00key"))
    assert refused.status_code == 422, refused.text
    assert TOKEN not in refused.text and stored(client) == before


@pytest.mark.parametrize("with_new_key", [True, False])
def test_a_null_character_in_a_source_name_is_422_not_500(client, folder, with_new_key):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "saved", "secret": {"token": OTHER}}).json()["id"]
    before = stored(client)
    with TestClient(app, raise_server_exceptions=False) as quiet:
        quiet.headers.update(client.headers)
        refused = create(quiet, key("fine-key") if with_new_key else None, name="bad\x00name", **({} if with_new_key else {"credential_id": held}))
    assert refused.status_code == 422, refused.text
    assert stored(client) == before


def test_a_null_character_in_the_name_of_a_key_posted_alone_is_422_not_500(client):
    with TestClient(app, raise_server_exceptions=False) as quiet:
        quiet.headers.update(client.headers)
        refused = quiet.post("/api/v1/credentials", json={"provider": "connector", "name": "bad\x00key", "secret": {"token": TOKEN}})
    assert refused.status_code == 422, refused.text
    assert TOKEN not in refused.text and stored(client) == ([], [])


def test_a_null_character_in_the_new_name_of_a_source_is_422_not_500(client, folder):
    held = client.post("/api/v1/credentials", json={"provider": "connector", "name": "saved", "secret": {"token": OTHER}}).json()["id"]
    made = created(create(client, credential_id=held, name="Fine name"))
    with TestClient(app, raise_server_exceptions=False) as quiet:
        quiet.headers.update(client.headers)
        refused = quiet.patch(f"/api/v1/sources/{made['id']}", json={"name": "bad\x00name"})
    assert refused.status_code == 422, refused.text
    assert client.get("/api/v1/sources").json()[0]["name"] == "Fine name"


def test_a_null_character_in_a_secret_name_is_422_not_500(client, folder):
    before = stored(client)
    with TestClient(app, raise_server_exceptions=False) as quiet:
        quiet.headers.update(client.headers)
        refused = create(quiet, {"name": "never-saved", "secret": {"to\x00ken": TOKEN}})
    assert refused.status_code == 422, refused.text
    assert TOKEN not in refused.text and stored(client) == before


@pytest.mark.parametrize("swapped", [{TOKEN: "token"}, {"token": "token", f"my password is {TOKEN}": "x"}, {f"{TOKEN} " * 30: "token"}])
def test_a_secret_pasted_where_its_name_goes_is_never_quoted_back(client, folder, swapped):
    before = stored(client)
    refused = create(client, {"name": "never-saved", "secret": swapped})
    assert refused.status_code == 422, refused.text
    assert MARK not in refused.text and TOKEN not in refused.text
    assert stored(client) == before


def test_the_two_key_connector_does_not_quote_swapped_names_either(client, folder):
    refused = create(client, {"name": "never-saved", "secret": {PASSWORD: "password", USER: "user"}}, connector="twokeys")
    assert refused.status_code == 422, refused.text
    assert PASSWORD not in refused.text and USER not in refused.text
    assert stored(client) == ([], [])


CHAT = '''
from datetime import datetime, timedelta, timezone
from pydantic import BaseModel, ConfigDict
from hyprel_ingest import Conversation, PullConnector, Turn

class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str
    mode: str = ""

class WarehouseChat(PullConnector[Config]):
    name = "warehouse_chat"
    description = "Chat turns kept in a Postgres table"
    Config = Config
    secret_names = ("user", "password")
    sample_rows = [{"id": "a"}]

    def build(self, rows, config):
        return iter(())

    def fetch(self, config, secrets, cursor, cutoff):
        if config.mode == "boom":
            raise RuntimeError("could not log in")
        at = datetime.now(timezone.utc) - timedelta(hours=1)
        old = datetime.now(timezone.utc) - timedelta(hours=72)
        pairs = {"empty": [], "rejecting": [("a", "x"), ("b", "y"), ("c", "z")],
                 "partial": [("chat-1001", "Where is parcel 4471?"), ("b", "no"), ("chat-1002", "Can I change my delivery slot?")]}
        pairs = pairs.get(config.mode, [("chat-1001", "Where is parcel 4471?"), ("chat-1002", "Can I change my delivery slot?")])
        for ext, text in pairs:
            when = old if (config.mode == "rejecting" or (config.mode == "partial" and ext not in ("chat-1001",))) else at
            yield Conversation(source_type="warehouse_chat", external_id=ext, channel="chat", started_at=when, ended_at=when,
                               steps=[Turn(role="user", content=text, start_ms=0.0), Turn(role="assistant", content="Yes, of course.", start_ms=1000.0)])
'''
TICKETS = (CHAT.replace("WarehouseChat", "TicketExport").replace('name = "warehouse_chat"', 'name = "ticket_export"')
           .replace("Chat turns kept in a Postgres table", "Tickets from a help desk export").replace('("user", "password")', '("token",)')
           .replace("table: str", "queue: str = \'\'").replace("config.table", "config.queue"))
FIXTURE = Path(__file__).resolve().parents[2] / "e2e" / "fixtures" / "connect-data" / "answers.json"


def real_answers(c) -> dict:
    """What the routes the connect screen leans on answer, for the cases its mocked spec (e2e/tests/x08) plays."""
    agent_id = agent(c)
    got: dict = {"connectors": c.get("/api/v1/connectors").json()}
    key_row = c.post("/api/v1/credentials", json={"provider": "connector", "name": "Reporting login", "secret": {"user": "u", "password": "p"}}).json()
    c.post("/api/v1/credentials", json={"provider": "openai", "name": "Judge model key", "secret": "sk-qa-not-real-0001"})
    got["credential_row"] = key_row
    got["credentials_list"] = c.get("/api/v1/credentials").json()
    for mode in ("", "boom", "empty", "rejecting", "partial"):
        body = {"name": f"s-{mode or 'ok'}", "connector": "warehouse_chat", "credential_id": key_row["id"], "agent_id": agent_id,
                "config": {"table": "support_chat_turns", "mode": mode}, "evaluate": False}
        made = c.post("/api/v1/sources", json=body)
        assert made.status_code == 201, made.text
        if mode == "":
            got["source_created"] = made.json()
            got["source_patched"] = c.patch(f"/api/v1/sources/{made.json()['id']}", json={"enabled": True}).json()
        read = c.post(f"/api/v1/sources/{made.json()['id']}/dry-run")
        if mode == "boom":
            got["dry_run_failed"] = {"status": read.status_code, "body": read.json()}
        else:
            assert read.status_code == 200, read.text
            got["dry_run_" + (mode or "ok")] = read.json()
    taken = c.post("/api/v1/sources", json={"name": "s-ok", "connector": "warehouse_chat", "credential_id": key_row["id"]})
    got["source_taken"] = {"status": taken.status_code, "body": taken.json()}
    again = c.post("/api/v1/credentials", json={"provider": "connector", "name": "Reporting login", "secret": {"user": "u", "password": "p"}})
    got["credential_taken"] = {"status": again.status_code, "body": again.json()}
    return got


def same_shape(real, kept, where="answer") -> list[str]:
    """Differences in the shape of two JSON values: keys and kinds, not values; an empty list or a null fits any."""
    if isinstance(kept, dict):
        if not isinstance(real, dict):
            return [f"{where}: no longer an object"]
        out = [f"{where}.{k}: no longer answered" for k in kept if k not in real]
        out += [f"{where}.{k}: answered now, not in the captured answer" for k in real if k not in kept]
        for k in kept.keys() & real.keys():
            out += same_shape(real[k], kept[k], f"{where}.{k}")
        return out
    if isinstance(kept, list):
        if not isinstance(real, list):
            return [f"{where}: no longer a list"]
        return same_shape(real[0], kept[0], f"{where}[]") if real and kept else []
    if kept is None or real is None:
        return []
    return [] if type(real) is type(kept) else [f"{where}: was {type(kept).__name__}, is {type(real).__name__}"]


def test_the_answers_the_screen_spec_mocks_are_the_real_ones(client, tmp_path, monkeypatch):
    (tmp_path / "warehouse_chat.py").write_text(CHAT)
    (tmp_path / "ticket_export.py").write_text(TICKETS)
    monkeypatch.setattr(settings, "connectors_path", tmp_path)
    kept = json.loads(FIXTURE.read_text())
    real = real_answers(client)
    assert set(real) == set(kept)
    drift = []
    for name in kept:
        shape_of = (lambda v: v["body"]) if isinstance(kept[name], dict) and "status" in kept[name] else (lambda v: v)
        if isinstance(kept[name], dict) and "status" in kept[name]:
            assert real[name]["status"] == kept[name]["status"], (name, real[name])
        drift += same_shape(shape_of(real[name]), shape_of(kept[name]), name)
    assert not drift, "\n".join(drift)
