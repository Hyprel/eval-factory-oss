# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Contract tests for PR B (items 1 to 3), written from the frozen contract and through public entry points only.

1. Channel: `engine.data_for_call` says text when the `channel` column is chat OR the metadata channel is a text
   value, else voice; the judge prompt for a pulled chat then says (text).
2. A connector credential is never silently overwritten: 409 unless the body says `replace: true`.
3. A credential a data source uses is not deleted: 409 naming the sources."""
from __future__ import annotations

import json
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest
from app.config import settings
from app.db import engine as db_engine
from app.db import session_scope
from app.eval import engine
from app.eval.judge import build_judge_messages
from app.evalcore.schema import Conversation, Turn
from app.main import app
from app.models import CallLog, Source
from app.seed import upsert_credential
from app.services import ingest as ingestion
from app.stack import get_secret
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.orm import Session

OLD = "synthetic-old-secret-Q4x"
NEW = "synthetic-new-secret-Z9k"
STARTED = datetime(2026, 5, 6, 9, 0, tzinfo=timezone.utc)


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    from test_pull_sdk import LISTED as SDK_LISTED

    (tmp_path / "listed.py").write_text(SDK_LISTED.replace('name = "listed"', 'name = "listed"\n    secret_names = ("token",)'))
    monkeypatch.setattr(settings, "connectors_path", tmp_path)
    return tmp_path


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Cred contract {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def post(c, name=None, secret=None, provider="connector", **extra):
    body = {"provider": provider, "secret": secret if secret is not None else {"token": OLD}, **extra}
    if name is not None:
        body["name"] = name
    return c.post("/api/v1/credentials", json=body)


def listed(c):
    return {row["id"]: row for row in c.get("/api/v1/credentials").json()}


def held_secret(c, credential_id) -> dict:
    """What the server would hand a connector: no route shows it."""
    with session_scope() as db:
        found = get_secret(db, c.pid, "connector", credential_id)
        assert found is not None
        return json.loads(found.value)


def source(c, credential_id, name=None):
    made = c.post("/api/v1/sources", json={"name": name or secrets.token_hex(4), "connector": "listed", "credential_id": credential_id})
    assert made.status_code == 201, made.text
    return made.json()


# 1. channel

def stored_call(pid: int, channel: str, metadata: dict) -> CallLog:
    conv = Conversation(source_type="api", external_id=f"ch-{secrets.token_hex(4)}", channel=channel, metadata=metadata, started_at=STARTED,
                        steps=[Turn(idx=1, role="user", content="Where is order 17?", start_ms=0, end_ms=900),
                               Turn(idx=2, role="assistant", content="It shipped.", start_ms=1000, end_ms=1900)])
    with session_scope() as db:
        result = ingestion.ingest_canonical(db, pid, conv, via="api", by=None, policy_version=None, evaluate=False)  # type: ignore[arg-type]
        assert result.call is not None, result.rejection
        call = db.get_one(CallLog, result.call.id)
        db.expunge(call)
        return call


def prompt(data: dict) -> str:
    metric = {"id": 1, "name": "m", "type": "llm_judge", "eval_type": "binary", "prompt": "Was it helpful?"}
    return "\n".join(m["content"] for m in build_judge_messages(metric, data))


TEXT_VALUES = ["chat", "text", "sms", "email", "whatsapp"]


@pytest.mark.parametrize("meta", [{}, {"channel": "voice"}, {"channel": "phone"}, {"channel": "chat"}, {"channel": "sms"}])
def test_a_chat_column_is_text_whatever_the_metadata_says(client, meta):
    call = stored_call(client.pid, "chat", meta)
    assert call.channel == "chat"
    assert engine.data_for_call(call, None)["mode"] == "text"


@pytest.mark.parametrize("value", TEXT_VALUES)
def test_a_voice_column_with_a_text_value_in_the_metadata_stays_text(client, value):
    call = stored_call(client.pid, "voice", {"channel": value})
    assert call.channel == "chat"  # intake stores what channel_of says
    assert engine.data_for_call(call, None)["mode"] == "text"


@pytest.mark.parametrize("meta", [{}, {"channel": "voice"}, {"channel": "phone"}, {"channel": "web"}, {"channel": ""}, {"channel": None}])
def test_a_voice_column_without_a_text_value_in_the_metadata_is_voice(client, meta):
    call = stored_call(client.pid, "voice", meta)
    assert engine.data_for_call(call, None)["mode"] == "voice"


def test_a_stored_koreai_chat_stays_text(client, monkeypatch):
    """Through the Kore.ai sync: the column is left at its default and only the metadata says chat."""
    from test_koreai import FakeKore, convo, make_agent, session

    from app.integrations import koreai

    monkeypatch.setattr(koreai.netguard, "request", FakeKore([session("kc1", channel="chat")], convo("kc1")))
    assert post(client, provider="koreai", secret="abl_synthetic").status_code == 200
    agent = make_agent(client, "Kore chat")
    synced = client.post("/api/v1/calls/sync", json={"agent_id": agent, "evaluate": False})
    assert synced.status_code == 200 and synced.json()["imported"] == 1, synced.text
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.project_id == client.pid, CallLog.external_id == "kc1")).one()
        assert call.channel == "chat" and call.call_metadata["channel"] == "chat"  # intake stores what channel_of says
        data = engine.data_for_call(call, None)
    assert data["mode"] == "text"
    assert "production call (text)" in prompt(data) and "(voice)" not in prompt(data)


def test_the_judge_prompt_for_a_pulled_chat_says_text_not_voice(client):
    chat = prompt(engine.data_for_call(stored_call(client.pid, "chat", {}), None))
    assert "production call (text)" in chat and "(voice)" not in chat
    voice = prompt(engine.data_for_call(stored_call(client.pid, "voice", {}), None))
    assert "production call (voice)" in voice and "(text)" not in voice


# 2. no silent overwrite

def test_a_taken_connector_name_is_409_and_nothing_changes(client, folder):
    first = post(client, "warehouse", {"token": OLD})
    assert first.status_code == 200
    held = source(client, first.json()["id"])  # the source needs key "token": it only still works while the secret is unchanged
    second = post(client, "warehouse", {"other": NEW})
    assert second.status_code == 409, second.text
    assert "warehouse" in second.text and "replace" in second.text.lower() and "name" in second.text.lower().replace("warehouse", "")
    assert OLD not in second.text and NEW not in second.text
    after = listed(client)
    assert after[first.json()["id"]] == first.json()  # id, hint and every other shown field unchanged
    assert len([r for r in after.values() if r["provider"] == "connector" and r["name"] == "warehouse"]) == 1
    assert held_secret(client, first.json()["id"]) == {"token": OLD}
    patched = client.patch(f"/api/v1/sources/{held['id']}", json={"name": held["name"], "credential_id": first.json()["id"],
                                                                 "config": held["config"]})
    assert patched.status_code == 200, patched.text  # still holds the key "token"


def test_a_taken_name_with_the_same_keys_keeps_the_old_values(client):
    first = post(client, "warehouse", {"token": OLD}).json()
    assert post(client, "warehouse", {"token": NEW}).status_code == 409  # same keys: the hint alone would not show a write
    assert held_secret(client, first["id"]) == {"token": OLD}
    assert listed(client) == {first["id"]: first}


def test_the_refusal_names_no_secret_when_the_body_is_a_json_string_too(client):
    assert post(client, "str", '{"token": "%s"}' % OLD).status_code == 200
    again = post(client, "str", '{"token": "%s"}' % NEW)
    assert again.status_code == 409 and OLD not in again.text and NEW not in again.text


def test_the_default_name_counts_as_a_name(client):
    assert post(client).status_code == 200
    assert post(client).status_code == 409                  # no name: "default"
    assert post(client, "").status_code == 409              # an empty name: "default"
    assert post(client, "default").status_code == 409


def test_replace_true_replaces_it_and_keeps_the_id(client, folder):
    first = post(client, "warehouse", {"token": OLD}).json()
    held = source(client, first["id"])
    swapped = post(client, "warehouse", {"token": NEW, "extra": NEW}, replace=True)
    assert swapped.status_code == 200, swapped.text
    assert swapped.json()["id"] == first["id"] and swapped.json()["hint"] == "extra, token" != first["hint"]
    assert OLD not in swapped.text and NEW not in swapped.text
    assert listed(client)[first["id"]]["hint"] == "extra, token"
    assert held_secret(client, first["id"]) == {"token": NEW, "extra": NEW}
    assert client.get("/api/v1/sources").json()[0]["credential_id"] == first["id"] == held["credential_id"]


def test_replace_true_on_a_free_name_just_creates_it(client):
    made = post(client, "fresh", replace=True)
    assert made.status_code == 200 and made.json()["name"] == "fresh"
    assert post(client, "fresh").status_code == 409


def test_replace_false_is_the_same_as_leaving_it_out(client):
    assert post(client, "w", replace=False).status_code == 200
    assert post(client, "w", replace=False).status_code == 409


def test_a_refused_overwrite_can_be_followed_by_a_replace(client):
    first = post(client, "w").json()
    assert post(client, "w", {"token": NEW}).status_code == 409
    assert post(client, "w", {"token": NEW}, replace=True).json()["id"] == first["id"]
    assert post(client, "w", {"token": OLD}).status_code == 409


def test_another_projects_credential_of_the_same_name_does_not_matter(client):
    mine = post(client, "shared-name").json()
    with TestClient(app) as other:
        sign_in(other, f"Other {secrets.token_hex(4)}")
        theirs = post(other, "shared-name", {"token": NEW})
        assert theirs.status_code == 200, theirs.text
        assert theirs.json()["id"] != mine["id"]
        assert post(other, "shared-name").status_code == 409  # and their own name is theirs to protect
    assert listed(client)[mine["id"]] == mine


def test_the_unique_name_is_per_provider(client):
    assert post(client, "same", provider="connector").status_code == 200
    assert post(client, "same", "sk-first-key-0001", provider="openai").status_code == 200


@pytest.mark.parametrize("provider", ["openai", "anthropic", "openrouter", "groq"])
def test_other_providers_still_overwrite_in_place(client, provider):
    name = f"n-{secrets.token_hex(3)}"
    first = post(client, name, "sk-first-key-AAAA1111", provider=provider)
    assert first.status_code == 200, first.text
    second = post(client, name, "sk-second-key-BBBB2222", provider=provider)
    assert second.status_code == 200, second.text
    assert second.json()["id"] == first.json()["id"] and second.json()["hint"] != first.json()["hint"]
    assert post(client, name, "sk-third-key-CCCC3333", provider=provider, replace=True).json()["id"] == first.json()["id"]


def test_two_simultaneous_creates_of_one_name_give_one_200_and_one_409_never_500(client):
    # both apps are started here, one after the other: a slow start inside a thread would break the barrier
    with TestClient(app, raise_server_exceptions=False) as one, TestClient(app, raise_server_exceptions=False) as two, \
            ThreadPoolExecutor(2) as pool:
        one.headers.update(client.headers)
        two.headers.update(client.headers)
        for round_ in range(5):
            name = f"race-{round_}"
            barrier = threading.Barrier(2)

            def create(c, secret):
                barrier.wait(timeout=20)
                return post(c, name, {"token": secret}).status_code

            codes = sorted(pool.map(create, [one, two], [OLD, NEW]))
            assert codes == [200, 409], (round_, codes)
            assert len([r for r in listed(client).values() if r["name"] == name]) == 1


def blocked_or_done(pending) -> None:
    """Wait until the request behind `pending` waits on a row lock (or has already answered)."""
    deadline = time.monotonic() + 15
    waiting = text("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'")
    while not pending.done():
        with db_engine.connect() as conn:
            if conn.scalar(waiting):
                return
        assert time.monotonic() < deadline, "the request neither answered nor waited on a lock"
        time.sleep(0.05)


def test_a_create_that_loses_to_an_uncommitted_one_is_409_and_does_not_overwrite_it(client):
    """The race made certain: the other create has written its row but not committed when this one arrives."""
    with TestClient(app, raise_server_exceptions=False) as second, ThreadPoolExecutor(1) as pool:
        second.headers.update(client.headers)
        with Session(db_engine) as first:
            cred = upsert_credential(first, client.pid, "connector", json.dumps({"token": OLD}), name="held")
            first.flush()
            cred_id = cred.id
            pending = pool.submit(post, second, "held", {"token": NEW})
            blocked_or_done(pending)
            first.commit()
        answer = pending.result(timeout=30)
    assert answer.status_code == 409, answer.text
    assert OLD not in answer.text and NEW not in answer.text
    assert held_secret(client, cred_id) == {"token": OLD}


# 3. in use

def test_a_credential_a_source_uses_is_not_deleted(client, folder):
    cred = post(client, "used").json()
    source(client, cred["id"], "Support pull")
    refused = client.delete(f"/api/v1/credentials/{cred['id']}")
    assert refused.status_code == 409, refused.text
    assert "Support pull" in refused.text and OLD not in refused.text
    assert listed(client)[cred["id"]] == cred
    assert client.get("/api/v1/sources").json()[0]["credential_id"] == cred["id"]


def test_a_delete_racing_a_source_taking_the_credential_is_409(client, folder):
    """A source starts using the credential in a transaction that has not committed when the DELETE arrives: the delete
    must wait for the credential row before it looks for sources, or it removes a credential in use."""
    cred, spare = post(client, "wanted").json(), post(client, "spare").json()
    made = source(client, spare["id"], "Late source")
    with TestClient(app, raise_server_exceptions=False) as second, ThreadPoolExecutor(1) as pool:
        second.headers.update(client.headers)
        with Session(db_engine) as other:
            other.get_one(Source, made["id"]).credential_id = cred["id"]
            other.flush()
            pending = pool.submit(second.delete, f"/api/v1/credentials/{cred['id']}")
            blocked_or_done(pending)
            other.commit()
        refused = pending.result(timeout=30)
    assert refused.status_code == 409, refused.text
    assert "Late source" in refused.text
    assert cred["id"] in listed(client)
    assert client.get("/api/v1/sources").json()[0]["credential_id"] == cred["id"]


def test_it_names_three_sources_then_and_n_more(client, folder):
    cred = post(client, "used").json()
    for n in "abcde":
        source(client, cred["id"], f"src-{n}")
    refused = client.delete(f"/api/v1/credentials/{cred['id']}")
    assert refused.status_code == 409
    text = refused.text
    assert all(f"src-{n}" in text for n in "abc") and not any(f"src-{n}" in text for n in "de")
    assert "and 2 more" in text


@pytest.mark.parametrize("count, tail", [(3, False), (4, "and 1 more")])
def test_the_more_count_starts_after_three(client, folder, count, tail):
    cred = post(client, "used").json()
    for n in range(count):
        source(client, cred["id"], f"src-{n}")
    refused = client.delete(f"/api/v1/credentials/{cred['id']}")
    assert refused.status_code == 409
    assert (tail in refused.text) if tail else (" more" not in refused.text)


def test_it_deletes_once_the_sources_are_gone(client, folder):
    cred = post(client, "used").json()
    made = source(client, cred["id"])
    assert client.delete(f"/api/v1/credentials/{cred['id']}").status_code == 409
    assert client.delete(f"/api/v1/sources/{made['id']}").status_code == 200
    assert client.delete(f"/api/v1/credentials/{cred['id']}").status_code == 200
    assert cred["id"] not in listed(client)


def test_a_credential_no_source_uses_deletes_as_today(client, folder):
    used, free = post(client, "used").json(), post(client, "free").json()
    source(client, used["id"])
    assert client.delete(f"/api/v1/credentials/{free['id']}").status_code == 200
    assert set(listed(client)) >= {used["id"]} and free["id"] not in listed(client)


def test_another_projects_credential_id_is_404_used_or_not(client, folder):
    used, free = post(client, "used").json(), post(client, "free").json()
    source(client, used["id"])
    with TestClient(app) as other:
        sign_in(other, f"Other {secrets.token_hex(4)}")
        assert other.delete(f"/api/v1/credentials/{used['id']}").status_code == 404
        assert other.delete(f"/api/v1/credentials/{free['id']}").status_code == 404
    assert {used["id"], free["id"]} <= set(listed(client))


def test_another_projects_source_does_not_block_my_delete(client, folder):
    mine = post(client, "mine").json()
    with TestClient(app) as other:
        sign_in(other, f"Other {secrets.token_hex(4)}")
        theirs = post(other, "mine").json()
        source(other, theirs["id"])
        assert client.delete(f"/api/v1/credentials/{mine['id']}").status_code == 200
        assert other.delete(f"/api/v1/credentials/{theirs['id']}").status_code == 409


def test_deleting_a_non_connector_credential_is_unchanged(client):
    name = f"n-{secrets.token_hex(3)}"
    made = post(client, name, "sk-first-key-AAAA1111", provider="groq").json()
    assert client.delete(f"/api/v1/credentials/{made['id']}").status_code == 200
    assert client.delete(f"/api/v1/credentials/{made['id']}").status_code == 404


def test_a_credential_only_an_agent_uses_deletes_as_today(client):
    made = post(client, "judge", "sk-first-key-AAAA1111", provider="groq").json()
    agent = client.post("/api/v1/agents", json={"name": "bot", "provider": "custom", "channel": "chat", "credential_id": made["id"]})
    assert agent.status_code == 200, agent.text
    assert client.delete(f"/api/v1/credentials/{made['id']}").status_code == 200
