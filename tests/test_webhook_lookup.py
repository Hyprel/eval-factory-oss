# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A webhook address finds its owner from the token in it without reading other projects' rows.

The Bolna hook (POST /api/v1/hooks/bolna/<token>, a token in the agent's provider_config) and the ElevenLabs and Sarvam
hooks (POST /api/v1/hooks/elevenlabs/<token>, a token in the project's `elevenlabs_webhook` credentials row) need no
sign-in, so anyone can send a made-up token. They used to load every project's rows and compare in Python, inside an async route,
so the whole server waited. These tests count what the database returns to the route and read the plan it runs, on a
table of 2000 other projects' rows with fresh statistics (a plan that reads the table is the cheaper one on a small table)."""
import json
import re
import secrets
from contextlib import contextmanager

import pytest
from app.db import engine, session_scope
from app.main import app
from app.models import Agent, Credential, Project
from app.security import encrypt_secret
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import event, text

IN_PROGRESS = {"id": "exec-1", "agent_id": "bolna-agent-1", "status": "in-progress"}
OTHER_PROJECTS = 40
OTHER_ROWS = 2000


@contextmanager
def reads(table: str):
    """What the database was asked on `table` and how many rows each answer had: (statement, parameters, rows)."""
    seen: list[tuple[str, object, int]] = []

    def after(conn, cursor, statement, parameters, context, executemany):
        if re.search(rf"\bFROM {table}\b", statement):
            seen.append((statement, parameters, cursor.rowcount))

    event.listen(engine, "after_cursor_execute", after)
    try:
        yield seen
    finally:
        event.remove(engine, "after_cursor_execute", after)


def rows(seen) -> int:
    return sum(n for _, _, n in seen)


def plan(statement: str, parameters: dict, generic: bool = False) -> str:
    """The plan Postgres makes for a statement the route ran: for these parameter values, or (generic) the one plan a
    prepared statement that has run many times is given for any values, which cannot depend on the token or the provider."""
    with engine.begin() as conn:
        if not generic:
            return "\n".join(r[0] for r in conn.exec_driver_sql("EXPLAIN " + statement, parameters))
        names = list(parameters)
        numbered = re.sub(r"%\((\w+)\)s", lambda m: f"${names.index(m.group(1)) + 1}", statement)
        quoted = ", ".join("'" + str(v).replace("'", "''") + "'" for v in parameters.values())
        conn.exec_driver_sql("SET LOCAL plan_cache_mode = force_generic_plan")
        name = f"lookup_{secrets.token_hex(4)}"  # it outlives the transaction on a pooled connection
        conn.exec_driver_sql(f"PREPARE {name}({', '.join(['varchar'] * len(names))}) AS {numbered}")
        return "\n".join(r[0] for r in conn.exec_driver_sql(f"EXPLAIN EXECUTE {name}({quoted})"))


@pytest.fixture(scope="module", autouse=True)
def other_projects():
    """OTHER_ROWS Bolna agents and as many ElevenLabs and Sarvam webhook rows in projects other than the ones under test, with fresh
    statistics, so the planner sees a table of a size where reading it all is the wrong plan. Removed afterwards."""
    with TestClient(app):  # the app's start-up builds the tables
        pass
    with session_scope() as db:
        projects = []
        for i in range(OTHER_PROJECTS):
            projects.append(Project(name=f"Webhook lookup neighbour {i}"))
        db.add_all(projects)
        db.flush()
        first = projects[0].id
        db.execute(text("""INSERT INTO agents (project_id, name, description, language, provider, provider_config, loop_jobs, created_at, updated_at)
            SELECT :first + (g % :projects), 'Webhook lookup neighbour', '', 'en', 'bolna',
                   json_build_object('agent_id', 'b-n' || g, 'webhook_token', md5(random()::text) || md5(random()::text)), '{}', now(), now()
            FROM generate_series(1, :rows) g"""), {"first": first, "projects": OTHER_PROJECTS, "rows": OTHER_ROWS})
        db.execute(text("""INSERT INTO credentials (project_id, provider, name, secret_enc, hint, meta, source, created_at)
            SELECT :first + (g % :projects), hook, 'neighbour ' || g, '', '',
                   json_build_object('token', md5(random()::text) || md5(random()::text)), 'ui', now()
            FROM generate_series(1, :rows) g, unnest(ARRAY['elevenlabs_webhook', 'sarvam_webhook']) hook"""), {"first": first, "projects": OTHER_PROJECTS, "rows": OTHER_ROWS})
        db.execute(text("ANALYZE agents"))
        db.execute(text("ANALYZE credentials"))
    yield
    with session_scope() as db:
        db.execute(text("DELETE FROM credentials WHERE name LIKE 'neighbour %'"))
        db.execute(text("DELETE FROM agents WHERE name = 'Webhook lookup neighbour'"))
        db.execute(text("DELETE FROM projects WHERE name LIKE 'Webhook lookup neighbour %'"))


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Webhook lookup {secrets.token_hex(3)}")
        c.project_id = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def bolna_agent(client, agent_id: str = "bolna-agent-1") -> str:
    made = client.post("/api/v1/agents", json={"name": f"Bolna {secrets.token_hex(3)}", "provider": "bolna", "provider_config": {"agent_id": agent_id}}).json()
    return client.get(f"/api/v1/agents/{made['id']}/webhook").json()["token"]


def add_agent(project_id: int, provider: str, config: dict) -> int:
    with session_scope() as db:
        agent = Agent(project_id=project_id, name=f"{provider} {secrets.token_hex(3)}", provider=provider, provider_config=config)
        db.add(agent)
        db.flush()
        return agent.id


def add_credential(project_id: int, provider: str, meta: dict) -> int:
    with session_scope() as db:
        cred = Credential(project_id=project_id, provider=provider, name=f"hook {secrets.token_hex(3)}", secret_enc="", meta=meta)
        db.add(cred)
        db.flush()
        return cred.id


# Bolna


def test_an_unknown_bolna_token_reads_no_agent_rows(client):
    with reads("agents") as seen:
        r = client.post(f"/api/v1/hooks/bolna/{secrets.token_urlsafe(24)}", json=IN_PROGRESS)
    assert r.status_code == 404 and r.json() == {"detail": "Unknown webhook address"}
    assert rows(seen) == 0, f"{rows(seen)} agent rows were read to say a made-up token is unknown"


def test_a_known_bolna_token_reads_only_its_agent(client):
    token = bolna_agent(client)
    with reads("agents") as seen:
        r = client.post(f"/api/v1/hooks/bolna/{token}", json=IN_PROGRESS)
    assert r.status_code == 200 and r.json() == {"ok": True, "stored": False, "reason": "call still in progress"}
    assert rows(seen) == 1, f"{rows(seen)} agent rows were read to find one"


@pytest.mark.parametrize("generic", [False, True], ids=["for the token sent", "for any token"])
def test_the_bolna_lookup_is_answered_from_the_token_index(client, generic):
    with reads("agents") as seen:
        client.post(f"/api/v1/hooks/bolna/{secrets.token_urlsafe(24)}", json=IN_PROGRESS)
    (statement, parameters, _), = seen
    assert "ix_agents_bolna_webhook_token" in plan(statement, parameters, generic), "the lookup cannot use an index on the token"


def test_a_token_stored_before_the_index_still_works(client):
    """Rows written by a release that had no index: the token is just a key in the JSON, in any position, beside other keys."""
    token = secrets.token_urlsafe(24)
    add_agent(client.project_id, "bolna", {"sim_scenarios": ["a caller who is in a hurry"], "webhook_token": token, "agent_id": "bolna-agent-1", "eval_scope": "agent"})
    r = client.post(f"/api/v1/hooks/bolna/{token}", json=IN_PROGRESS)
    assert r.status_code == 200 and r.json()["reason"] == "call still in progress"
    assert client.post(f"/api/v1/hooks/bolna/{token[:-1]}", json=IN_PROGRESS).status_code == 404
    assert client.post(f"/api/v1/hooks/bolna/{token}x", json=IN_PROGRESS).status_code == 404


@pytest.mark.parametrize("provider", ["vapi", "elevenlabs", "phone", "mock"])
def test_another_providers_agent_with_the_same_token_is_not_a_bolna_address(client, provider):
    token = secrets.token_urlsafe(24)
    add_agent(client.project_id, provider, {"agent_id": "bolna-agent-1", "webhook_token": token})
    r = client.post(f"/api/v1/hooks/bolna/{token}", json=IN_PROGRESS)
    assert r.status_code == 404 and r.json() == {"detail": "Unknown webhook address"}


def test_two_agents_sharing_a_token_answer_as_the_lower_id(client):
    token = secrets.token_urlsafe(24)
    first = add_agent(client.project_id, "bolna", {"agent_id": "twin-low", "webhook_token": token})
    add_agent(client.project_id, "bolna", {"agent_id": "twin-high", "webhook_token": token})
    with session_scope() as db:  # saved again, its row moves behind the other one: only an ORDER BY still finds it first
        db.get(Agent, first).provider_config = {"agent_id": "twin-low", "webhook_token": token, "note": "saved again"}
    low = client.post(f"/api/v1/hooks/bolna/{token}", json={**IN_PROGRESS, "agent_id": "twin-low"})
    high = client.post(f"/api/v1/hooks/bolna/{token}", json={**IN_PROGRESS, "agent_id": "twin-high"})
    assert low.status_code == 200 and high.status_code == 422  # the call is the first agent's; the second agent's id is a different Bolna agent


@pytest.mark.parametrize("token", ["ab%00cd", "%00", "a b", "a%27b", "%25"])
def test_an_odd_bolna_token_is_just_unknown(client, token):
    add_agent(client.project_id, "bolna", {"agent_id": "bolna-agent-1", "webhook_token": secrets.token_urlsafe(24)})  # a stored token to compare with
    r = client.post(f"/api/v1/hooks/bolna/{token}", json=IN_PROGRESS)
    assert r.status_code == 404 and r.json() == {"detail": "Unknown webhook address"}


def test_a_non_ascii_bolna_token_is_unknown_not_a_server_error(client):
    """Comparing a stored token with one that has a non-ASCII character used to raise TypeError (a 500, for anyone who
    sends such an address) whenever any agent had a token. The database finds no row for it, so there is nothing to compare."""
    add_agent(client.project_id, "bolna", {"agent_id": "bolna-agent-1", "webhook_token": secrets.token_urlsafe(24)})
    r = client.post("/api/v1/hooks/bolna/caf%C3%A9", json=IN_PROGRESS)
    assert r.status_code == 404 and r.json() == {"detail": "Unknown webhook address"}


@pytest.mark.parametrize("text", ["a\x00b", "half an emoji \ud83d"], ids=["NUL", "half an emoji"])
def test_a_bolna_config_the_token_index_cannot_read_is_refused(client, text):
    """Postgres cannot read such a config for the index, so the save would end in a server error."""
    def save(method, path, **body):
        return client.request(method, path, content=json.dumps(body), headers={"content-type": "application/json"})

    bad = {"agent_id": "5a1f8a3e-1d0b-4c7e-9a43-0f6f3c1b2d4e", "note": text}
    r = save("POST", "/api/v1/agents", name="Asha", provider="bolna", provider_config=bad)
    assert r.status_code == 422 and "cannot be saved" in r.json()["detail"], r.text
    good = save("POST", "/api/v1/agents", name="Asha", provider="bolna", provider_config={**bad, "note": "a literal \\u0000 is text"})
    assert good.status_code == 200, good.text
    assert save("PATCH", f"/api/v1/agents/{good.json()['id']}", provider_config=bad).status_code == 422


def test_another_providers_config_is_not_held_to_what_the_token_index_can_read(client):
    aid = add_agent(client.project_id, "vapi", {"note": "a\x00b"})
    assert client.get(f"/api/v1/agents/{aid}").json()["provider_config"]["note"] == "a\x00b"
    r = client.patch(f"/api/v1/agents/{aid}", json={"provider": "bolna"})  # its config now has to suit the index
    assert r.status_code == 422 and "cannot be saved" in r.json()["detail"], r.text
    with session_scope() as db:
        db.delete(db.get(Agent, aid))


# ElevenLabs and Sarvam

NO_SECRET = {"elevenlabs": "No ElevenLabs webhook secret", "sarvam": "No Sarvam signing secret"}
UNSIGNED = {"elevenlabs": "Missing ElevenLabs-Signature header", "sarvam": "The delivery is not signed."}


@pytest.fixture(params=["elevenlabs", "sarvam"])
def hook(request):
    return request.param


def test_an_unknown_credential_token_reads_no_credential_rows(client, hook):
    with reads("credentials") as seen:
        r = client.post(f"/api/v1/hooks/{hook}/{secrets.token_urlsafe(24)}", content=b"{}")
    assert r.status_code == 404 and r.json() == {"detail": "Unknown webhook address"}
    assert rows(seen) == 0, f"{rows(seen)} credential rows were read to say a made-up token is unknown"


def test_a_known_credential_token_reads_only_its_row(client, hook):
    path = client.get(f"/api/v1/integrations/{hook}-webhook").json()["path"]
    with reads("credentials") as seen:
        r = client.post(path, content=b"{}")
    assert r.status_code == 401 and r.json()["detail"].startswith(NO_SECRET[hook])  # found, and no secret saved yet
    assert rows(seen) == 1, f"{rows(seen)} credential rows were read to find one"


@pytest.mark.parametrize("generic", [False, True], ids=["for the token sent", "for any token"])
def test_the_credential_lookup_is_answered_from_the_token_index(client, hook, generic):
    with reads("credentials") as seen:
        client.post(f"/api/v1/hooks/{hook}/{secrets.token_urlsafe(24)}", content=b"{}")
    (statement, parameters, _), = seen
    assert f"ix_credentials_{hook}_webhook_token" in plan(statement, parameters, generic), "the lookup cannot use an index on the token"


def test_a_credential_token_stored_before_the_index_still_works(client, hook):
    token = secrets.token_urlsafe(24)
    add_credential(client.project_id, f"{hook}_webhook", {"secret_saved_at": "2026-01-01T00:00:00+00:00", "token": token})
    r = client.post(f"/api/v1/hooks/{hook}/{token}", content=b"{}")
    assert r.status_code == 401 and r.json()["detail"].startswith(NO_SECRET[hook])
    assert client.post(f"/api/v1/hooks/{hook}/{token[:-1]}", content=b"{}").status_code == 404


@pytest.mark.parametrize("provider", ["vapi", "elevenlabs", "bolna", "the other hook"])
def test_another_providers_credential_with_the_same_token_is_not_its_address(client, hook, provider):
    token = secrets.token_urlsafe(24)
    if provider == "the other hook":
        provider = {"elevenlabs": "sarvam_webhook", "sarvam": "elevenlabs_webhook"}[hook]
    add_credential(client.project_id, provider, {"token": token})
    r = client.post(f"/api/v1/hooks/{hook}/{token}", content=b"{}")
    assert r.status_code == 404 and r.json() == {"detail": "Unknown webhook address"}


def test_two_credential_rows_sharing_a_token_answer_as_the_lower_id(client, hook):
    token = secrets.token_urlsafe(24)
    first = add_credential(client.project_id, f"{hook}_webhook", {"token": token})
    add_credential(client.project_id, f"{hook}_webhook", {"token": token})
    with session_scope() as db:
        # the row that has a secret answers differently from the one that has none; this save also moves it behind the other
        db.get(Credential, first).secret_enc = encrypt_secret("wsec_x")
    r = client.post(f"/api/v1/hooks/{hook}/{token}", content=b"{}")
    assert r.status_code == 401 and r.json()["detail"].startswith(UNSIGNED[hook])


@pytest.mark.parametrize("token", ["ab%00cd", "%00", "caf%C3%A9", "a b", "a%27b"])
def test_an_odd_credential_token_is_just_unknown(client, hook, token):
    r = client.post(f"/api/v1/hooks/{hook}/{token}", content=b"{}")
    assert r.status_code == 404 and r.json() == {"detail": "Unknown webhook address"}
