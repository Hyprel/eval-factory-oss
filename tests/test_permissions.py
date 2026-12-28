# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Who may call which route (backend/app/permissions.py): every route of the app, as it is mounted with every feature on,
called by every kind of caller. The expected answer is written here, from the contract, not read from the code under test."""
import json
import os
import re
import secrets
import subprocess
import sys
from datetime import timedelta
from itertools import count

import fastapi.routing
import httpx
import pytest
from app import recordings
from app import demo_project, deps, features, main, permissions
from app.config import ROOT
from app.db import Base, SessionLocal, engine, session_scope
from app.main import app
from app.services import conversations
from app.enums import AlertEvent, DeliveryStatus, EvalRunKind, EvalRunStatus, TestExecutionMode, TestRunStatus
from app.models import (
    Agent,
    AgentVersion,
    AlertDelivery,
    AlertRule,
    ApiKey,
    CallLog,
    Credential,
    EvalRun,
    Feedback,
    Issue,
    KnowledgeDocument,
    Memory,
    Metric,
    MetricVersion,
    Project,
    Score,
    SimRun,
    Suite,
    SuiteCase,
    SuitePersona,
    SuiteProfile,
    SuiteRun,
    SmeNote,
    Span,
    utcnow,
    Source,
)
from app.permissions import Kind
from app.routers import auth as auth_router
from app.security import encrypt_secret, hash_token, new_token
from conftest import SESSIONS, sign_in
from fastapi import FastAPI, Request
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
from sqlalchemy import select, text

VIEWER_SAYS = "Viewers can only look. Ask an admin to make this change."


def live_routes() -> list[tuple[str, str, Kind]]:
    """(method, path, kind) of every route the running app serves."""
    out = []
    for route in iter_route_contexts(app.routes):
        for name in permissions.names(route):
            method, path = name.split(" ", 1)
            out.append((method, path, permissions.KINDS[name]))
    return sorted(set(out))


ROUTES = live_routes()


def table_digest(leave_out: tuple[str, ...] = ()) -> dict[str, str]:
    """A fingerprint of every row of every table. `activity` is the system log, which records refused actions on purpose."""
    names = [t.name for t in Base.metadata.sorted_tables if t.name not in ("activity", *leave_out)]
    query = " UNION ALL ".join(f"SELECT '{n}', count(*) || md5(coalesce(string_agg(t::text, '|' ORDER BY t::text), '')) FROM \"{n}\" t" for n in names)
    with engine.connect() as conn:
        return dict(conn.execute(text(query)).all())


def make_key(project_id: int, scope: str) -> str:
    raw = new_token("cb_")
    with session_scope() as db:
        db.add(ApiKey(project_id=project_id, name=scope, prefix=raw[:7], key_hash=hash_token(raw), scope=scope))
    return raw


@pytest.fixture(scope="module")
def client():
    """No credentials of its own: each request brings them. The sign-in service is a stand-in that answers 200."""
    real, auth_router._AUTH = auth_router._AUTH, httpx.AsyncClient(
        base_url="http://auth.test", transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"from": "the sign-in service"})))
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
    auth_router._AUTH = real


@pytest.fixture(scope="module")
def org(client):
    name = f"Permissions {secrets.token_hex(3)}"
    admin = sign_in(None, name)
    project_id = client.get("/api/v1/auth/me", headers=admin).json()["project"]["id"]
    return name, project_id


@pytest.fixture(scope="module")
def callers(org) -> dict[str, dict[str, str]]:
    name, project_id = org
    people = {role or "no role": sign_in(None, name, role=role) for role in ("admin", "viewer", "owner", "member", "superuser", "admin,viewer", "Admin", "")}
    return {
        "signed out": {},
        "unknown session": {"cookie": "test_session=nobody"},
        "bad key": {"X-API-Key": "cb_not-a-key"},
        "bad key with an admin's cookie": {"X-API-Key": "cb_not-a-key", **people["admin"]},
        **people,
        "ingest key": {"X-API-Key": make_key(project_id, "ingest")},
        "admin key": {"X-API-Key": make_key(project_id, "admin")},
    }


KEYS = ("ingest key", "admin key")
# kind -> who gets in. Everyone else is refused: 401 when nobody is known, 403 when somebody is.
LET_IN = {
    Kind.WHOAMI: {"admin", "viewer", *KEYS},
    Kind.INGEST: {"admin", *KEYS},
    Kind.READ: {"admin", "viewer", "admin key"},
    Kind.ADMIN: {"admin", "admin key"},
    Kind.HUMAN_ADMIN: {"admin"},
}
NOBODY = {"signed out", "unknown session", "bad key", "bad key with an admin's cookie"}


def address(path: str) -> str:
    """The path with ids and names that exist nowhere."""
    numbers = r"\{(agent_id|call_id|mid|fid|cred_id|key_id|alert_id|issue_id|facet_id|memory_id|note_id|sim_id|run_id|delivery_id|doc_id|number|version)\}"
    path = re.sub(numbers, "2147480000", path).replace("{path:path}", "no-such-page")
    return re.sub(r"\{\w+\}", "no-such-name-0000000000", path)


@pytest.mark.parametrize(("method", "path", "kind"), ROUTES, ids=[f"{m} {p}" for m, p, _ in ROUTES])
def test_every_route_for_every_caller(client, callers, method, path, kind):
    if method == "*":
        method, path = "GET", f"{path}/none.js"
    url = address(path)

    def call(who):
        return client.request(method, url, headers=callers[who])  # no body: a refusal must come before the body is checked

    if kind not in LET_IN:
        assert kind in (Kind.PUBLIC, Kind.AUTH, Kind.HOOK)
        answers = {who: call(who) for who in callers}
        if kind == Kind.HOOK and "vapi" in path:  # its own credential is a project API key of either type; a session is none
            assert {who for who, r in answers.items() if r.status_code != 401} == set(KEYS)
        else:
            assert len({(r.status_code, r.text) for r in answers.values()}) == 1, "who is calling must make no difference"
            assert next(iter(answers.values())).status_code not in (401, 403)
        return

    before = table_digest()
    for who in callers.keys() - LET_IN[kind]:
        r = call(who)
        assert r.status_code == (401 if who in NOBODY else 403), (who, r.text)
        detail = r.json()["detail"]
        if who == "viewer":
            assert r.json() == {"detail": VIEWER_SAYS}
        elif who == "ingest key" and kind != Kind.HUMAN_ADMIN:
            assert "Use an Admin key" in detail
        elif who in KEYS:
            assert "No API key can do this. Sign in as an admin." == detail
    assert table_digest() == before, "a refused call changed a row"  # also no last_used_at on a refused key
    for who in LET_IN[kind]:
        r = call(who)
        assert r.status_code not in (401, 403, 500), (who, r.status_code, r.text)


# Written out by hand, never read from permissions.py: giving one of these callers another route has to be done here too.
WITHOUT_SIGNING_IN = {
    "GET /api/health", "GET /api/v1/features", "GET /{path:path}", "* /assets", "GET /openapi.json", "GET /docs", "GET /docs/oauth2-redirect", "GET /redoc",
    "GET /api/auth/{path:path}", "POST /api/auth/{path:path}",  # the sign-in service decides
    # each checks its own token, signature or key
    "POST /api/v1/hooks/bolna/{token}", "POST /api/v1/hooks/elevenlabs/{token}", "POST /api/v1/hooks/sarvam/{token}",
    "POST /observability/v1/vapi/observe", "POST /observability/v1/vapi/observe/",
}
WITH_AN_INGEST_KEY = {
    "GET /api/v1/auth/me", "POST /api/v1/calls/add", "POST /observability/v1/observe", "POST /observability/v1/observe/", "POST /v1/traces", "POST /api/public/otel/v1/traces",
}
WRITES_OF_A_VIEWER: set[str] = set()


def test_the_routes_open_to_strangers_ingest_keys_and_viewers_are_these_and_no_more(client, callers):
    """Asks the app itself, whatever kind its table gives a route."""
    let_in = {"signed out": set(), "ingest key": set(), "viewer": set()}
    for method, path, _ in ROUTES:
        name = f"{method} {path}"
        for who, found in let_in.items():
            if name in WITHOUT_SIGNING_IN or (who == "viewer" and method == "GET"):
                continue  # test_every_route_for_every_caller calls these
            if client.request(method.replace("*", "GET"), address(path), headers=callers[who]).status_code not in (401, 403):
                found.add(name)
    assert let_in == {"signed out": set(), "ingest key": WITH_AN_INGEST_KEY, "viewer": WRITES_OF_A_VIEWER}
    kinds = permissions.KINDS.items()
    assert {n for n, k in kinds if k in (Kind.PUBLIC, Kind.AUTH, Kind.HOOK)} == WITHOUT_SIGNING_IN
    assert {n for n, k in kinds if k in (Kind.WHOAMI, Kind.INGEST)} == WITH_AN_INGEST_KEY  # also routes that this app does not serve


def test_the_table_and_the_app_agree():
    """No rule is left for a route that is gone, and the kinds follow the method."""
    on_this_app = {f"{m} {p}" for m, p, _ in ROUTES}
    not_here = {"GET /{path:path}", "* /assets"} if not main.DIST.exists() else set()  # the page, only where it is built
    assert set(permissions.KINDS) - on_this_app == not_here
    for name, kind in permissions.KINDS.items():
        if name.split()[0] not in ("GET", "*"):
            assert kind not in (Kind.PUBLIC, Kind.READ, Kind.WHOAMI), name
    for name, kind in permissions.KINDS.items():
        if "/api-keys" in name or "/credentials" in name or name.endswith(("/webhook", "-webhook", "-webhook/secret", "-webhook/token", "/demo")):
            assert kind == Kind.HUMAN_ADMIN, name
        if "/observability/" in name and name.startswith("GET "):
            assert kind == Kind.ADMIN, name


def test_every_feature_preset_is_declared():
    for on in (features.RELEASED, features.V0_1, frozenset()):
        small = FastAPI()
        main.mount(small, on)
        assert permissions.problems(small) == []


# a route nobody decided about


def test_an_undeclared_route_is_named():
    small = FastAPI()
    small.get("/api/v1/new-thing")(lambda: 1)
    with pytest.raises(permissions.UndeclaredRoute, match="GET /api/v1/new-thing has no kind"):
        permissions.check(small)
    with pytest.raises(permissions.UndeclaredRoute, match="has no kind"):
        socket = FastAPI()
        socket.websocket("/ws")(lambda ws: None)
        permissions.check(socket)
    with pytest.raises(permissions.UndeclaredRoute, match=r"app.frontend\(\) routes are not covered"):  # matched after every other route, out of `answering`'s sight
        page = FastAPI()
        page.frontend("/app", directory=str(ROOT / "tests"))
        permissions.check(page, {})
    with pytest.raises(permissions.UndeclaredRoute, match="is not a GET"):
        writes = FastAPI()
        writes.post("/x")(lambda: 1)
        permissions.check(writes, {"POST /x": Kind.READ})
    with pytest.raises(permissions.UndeclaredRoute, match="two kinds"):
        permissions._table({Kind.READ: "GET /x", Kind.ADMIN: "GET /x"})


def test_an_undeclared_route_stops_the_start():
    code = "from app import permissions; del permissions.KINDS['GET /api/v1/agents']; import app.main"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "backend", capture_output=True, text=True, env=os.environ, timeout=120)
    assert out.returncode != 0 and "GET /api/v1/agents has no kind" in out.stderr


def test_a_route_added_later_is_refused_not_served(callers):
    small = FastAPI()
    permissions.install(small)
    ran = []
    small.get("/api/v1/new-thing")(lambda: ran.append(1))
    with TestClient(small) as c:
        assert c.get("/api/v1/new-thing", headers=callers["admin"]).status_code == 403
    assert ran == []


def test_a_route_that_asks_who_is_calling_needs_the_check(callers):
    """Without the middleware there is no caller, whatever the request carries."""
    bare = FastAPI()
    main.mount(bare, features.RELEASED)
    with TestClient(bare, raise_server_exceptions=False) as c:
        assert c.get("/api/v1/agents", headers=callers["admin"]).status_code == 500


def test_a_caller_let_into_one_route_is_nobody_in_another(org, callers):
    """The second lock: should the check and the router ever pick different routes, the one that runs refuses."""
    with session_scope() as db:
        key_id = db.scalars(select(ApiKey.id).where(ApiKey.project_id == org[1])).first()

    def checked(): ...

    def running(): ...

    def request(caller):
        return Request({"type": "http", "method": "GET", "path": "/x", "headers": [], "query_string": b"", "server": ("x", 80), "scheme": "http", "endpoint": running, "state": {"caller": caller} if caller else {}})

    with SessionLocal() as db:
        for caller in (None, deps.Caller(key_id=key_id), deps.Caller(key_id=key_id, endpoint=checked)):
            with pytest.raises(RuntimeError, match="no permission check ran"):
                deps.current(request(caller), None, db)
        assert deps.current(request(deps.Caller(key_id=key_id, endpoint=running)), None, db).project_id == org[1]


# the route is found as the router finds it


def served(page: bool) -> FastAPI:
    """The API as main.py serves it, with the built page behind it or (a build without frontend/dist) not."""
    out = FastAPI()
    permissions.install(out)
    main.mount(out)
    if page:
        out.get("/{path:path}")(lambda path: "the page")
    permissions.check(out)
    return out


@pytest.fixture
def ran(monkeypatch):
    """The route functions that ran."""
    names, real = [], fastapi.routing.run_endpoint_function

    async def spy(*, dependant, values, is_coroutine):
        names.append(dependant.call.__name__)
        return await real(dependant=dependant, values=values, is_coroutine=is_coroutine)

    monkeypatch.setattr(fastapi.routing, "run_endpoint_function", spy)
    return names


@pytest.mark.parametrize("page", [True, False], ids=["with the page", "without the page"])
@pytest.mark.parametrize("path", ["/api/v1/agents/", "/api/v1//agents", "/api/v1/%61gents", "/api/v1/agents%2F", "/API/v1/agents", "/api/v1/x/../agents",
                                  "/api/v1/agents;x=1", "/api/v1/agents%00", "/%2e/api/v1/agents"])
def test_another_spelling_of_a_path_gives_a_viewer_nothing(callers, ran, path, page):
    before = table_digest()
    with TestClient(served(page), follow_redirects=False) as c:
        r = c.post(path, headers=callers["viewer"], json={"name": "sneaked in"})
        # 307: the router offers the address without the final slash, which is then checked like any other
        assert r.status_code in (307, 403, 404, 405), (r.status_code, r.text)
        assert ran == [] and table_digest() == before
        assert c.get("/api/v1/agents", headers=callers["viewer"]).status_code == 200 and ran == ["list_agents"]  # the spy sees one that runs


def test_an_encoded_path_is_the_same_route(client, callers):
    assert client.get("/api/v1/%61gents", headers=callers["viewer"]).status_code == 200
    assert client.get("/api/v1/%61gents").status_code == 401
    assert client.delete("/api/v1/%61gents/1", headers=callers["viewer"]).json() == {"detail": VIEWER_SAYS}


def test_method_override_has_no_effect(client, callers):
    before = table_digest()
    agents = "/api/v1/agents"
    for name in ("X-HTTP-Method-Override", "X-HTTP-Method", "X-Method-Override"):
        assert client.get(agents, headers={**callers["viewer"], name: "POST"}).status_code == 200  # still a list
        assert client.post(agents, headers={**callers["viewer"], name: "GET"}, json={"name": "x"}).status_code == 403
    assert client.post(f"{agents}?_method=GET", headers=callers["viewer"], data={"_method": "GET"}).status_code == 403
    assert table_digest() == before


def test_head_and_unknown_addresses(client, callers):
    for who in ("signed out", "viewer", "admin"):
        assert client.get("/api/v1/no-such-thing", headers=callers[who]).status_code == 404
        assert client.head("/api/v1/agents", headers=callers[who]).status_code == 405  # no route answers HEAD; nothing runs
        assert client.head("/openapi.json", headers=callers[who]).status_code == 200
        assert client.request("TRACE", "/api/v1/agents", headers=callers[who]).status_code == 405


async def test_a_refusal_does_not_read_the_body(callers):
    async def receive():
        raise AssertionError("the body was read")

    sent = []

    async def send(message):
        sent.append(message)

    for path in ("/api/v1/calls/7/recording", "/api/v1/calls/add"):
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
                 "query_string": b"", "root_path": "", "headers": [(b"host", b"x"), (b"cookie", callers["viewer"]["cookie"].encode()), (b"content-length", b"9999999999")],
                 "client": ("127.0.0.1", 1), "server": ("x", 80), "app": app}
        sent.clear()
        await permissions.PermissionMiddleware(app.router)(scope, receive, send)
        assert sent[0]["status"] == 403 and json.loads(sent[1]["body"]) == {"detail": VIEWER_SAYS}


# who is calling


def test_one_session_lookup_per_request_and_a_new_role_counts_at_once(client, org, monkeypatch):
    asked = []
    real = deps.auth_get

    async def counted(path, cookie, ip=""):
        asked.append(path)
        return await real(path, cookie, ip)

    monkeypatch.setattr(deps, "auth_get", counted)
    person = sign_in(None, org[0], role="viewer")
    session = SESSIONS[person["cookie"].partition("=")[2]]
    assert client.post("/api/v1/metrics/library/install", headers=person, json={}).status_code == 403
    session["role"] = "admin"
    assert client.post("/api/v1/metrics/library/install", headers=person, json={}).status_code == 422
    session["role"] = "viewer"
    assert client.post("/api/v1/metrics/library/install", headers=person, json={}).status_code == 403
    session["organization"] = None  # removed from the project
    assert client.get("/api/v1/agents", headers=person).status_code == 403
    assert asked == ["get-session"] * 4
    assert client.get("/api/v1/agents", headers={**person, "X-API-Key": "cb_x"}).status_code == 401
    assert len(asked) == 4  # a key is enough: the cookie beside it is not asked about


def test_who_am_i(client, callers):
    for who, role in (("admin", "admin"), ("viewer", "viewer"), ("ingest key", ""), ("admin key", "")):
        assert client.get("/api/v1/auth/me", headers=callers[who]).json()["role"] == role


def test_a_viewer_cannot_write_with_a_foreign_origin_or_a_stale_tab(client, callers, org):
    write = {"method": "POST", "url": "/api/v1/agents", "json": {"name": "x"}}
    assert client.request(**write, headers={**callers["admin"], "origin": "https://elsewhere.example"}).json()["detail"] == "Cross-site request refused"
    # the tab shows another project than the session's: say so, whatever the role in the one that is open now
    assert client.request(**write, headers={**callers["viewer"], "X-Project-Id": "another"}).status_code == 409


def test_cors_preflight_needs_no_sign_in(client):
    r = client.options("/api/v1/agents", headers={"origin": "http://localhost:5173", "access-control-request-method": "POST"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "http://localhost:5173"


# keys


def test_a_new_key_is_an_ingest_key_unless_asked(client, callers):
    admin = callers["admin"]
    plain = client.post("/api/v1/api-keys", json={"name": "forwarder"}, headers=admin).json()
    full = client.post("/api/v1/api-keys", json={"name": "ci", "scope": "admin"}, headers=admin).json()
    assert (plain["scope"], full["scope"]) == ("ingest", "admin")
    assert {k["id"]: k["scope"] for k in client.get("/api/v1/api-keys", headers=admin).json()}.items() >= {plain["id"]: "ingest", full["id"]: "admin"}.items()
    assert client.post("/api/v1/api-keys", json={"name": "x", "scope": "root"}, headers=admin).status_code == 422

    said = {"transcript": "Agent: hello\nCaller: hi", "evaluate": "false"}
    for key in (plain, full):
        assert client.post("/api/v1/calls/add", data=said, headers={"X-API-Key": key["key"]}).status_code == 200
    assert client.get("/api/v1/calls", headers={"X-API-Key": plain["key"]}).status_code == 403
    assert client.get("/api/v1/calls", headers={"X-API-Key": full["key"]}).status_code == 200


def test_a_key_in_authorization_counts_on_the_trace_routes_only(client, callers):
    key = callers["ingest key"]["X-API-Key"]
    bearer = {"Authorization": f"Bearer {key}"}
    for path in ("/v1/traces", "/api/public/otel/v1/traces"):
        assert client.post(path, json={"resourceSpans": []}, headers=bearer).status_code == 200
    assert client.post("/api/v1/calls/add", headers=bearer).status_code == 401
    # an Authorization header that is no key of ours leaves the decision to the cookie
    assert client.post("/v1/traces", json={"resourceSpans": []}, headers={"Authorization": "Bearer x", **callers["admin"]}).status_code == 200
    assert client.post("/v1/traces", json={"resourceSpans": []}, headers={"Authorization": "Bearer x", **callers["viewer"]}).status_code == 403


# looking changes nothing


@pytest.fixture(scope="module")
def full_project(client):
    """The demo's calls and results, and one of everything else a page shows, in states a page view once moved on: a
    released issue with enough passing calls to close, jobs a restart cut off, a webhook address not made yet."""
    name = f"Viewed {secrets.token_hex(3)}"
    project_id = client.get("/api/v1/auth/me", headers=sign_in(None, name)).json()["project"]["id"]
    n = count(1)
    with session_scope() as db:
        demo_project.load(db, db.get(Project, project_id), demo_project.read())
        db.flush()
        agent = db.scalars(select(Agent).where(Agent.project_id == project_id).order_by(Agent.id)).first()
        metric = db.scalars(select(Metric).where(Metric.project_id == project_id).order_by(Metric.id)).first()
        calls = db.scalars(select(CallLog).where(CallLog.agent_id == agent.id).order_by(CallLog.id)).all()
        shown = next(c for c in calls[3:] if c.success is False)  # the Loop page has only failing ones
        ago = utcnow() - timedelta(days=2)
        agent.loop_jobs = {"diagnose": {"status": "running", "started_at": ago.isoformat()}, "fix": {"status": "running", "started_at": ago.isoformat()}}
        issue = Issue(project_id=project_id, agent_id=agent.id, title="Zebra stripes", kind="business", cause=f"c_{next(n)}", metric_id=metric.id, metric_name=metric.name, status="fixed",
                      evidence=[{"call_id": shown.id, "quote": "", "span": "", "note": ""}],
                      # analysed, so that its ticket can be exported
                      root_cause={"cause": "tool", "runner_up": None, "reason": "r", "evidence": "", "evidence_verified": False, "next_step": "",
                                  "results": [], "model": "mock", "analysed_at": ago.isoformat(), "review": None, "past_reviews": []})
        db.add(issue)
        db.flush()
        db.add(AgentVersion(project_id=project_id, agent_id=agent.id, number=1, prompt="p", status="live", source="fix", issue_ids=[issue.id], released_at=ago))
        db.add(AgentVersion(project_id=project_id, agent_id=agent.id, number=2, prompt="p2", status="draft", source="fix", issue_ids=[issue.id],
                            test={"call_ids": [], "replay": {"status": "running", "started_at": ago.isoformat()}}))
        for call in calls[:3]:
            call.call_started_at = utcnow() - timedelta(hours=1)
            db.query(Score).filter(Score.call_log_id == call.id, Score.metric_id == metric.id).delete()
            db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=metric.id, metric_name=metric.name, metric_type="llm_judge", eval_type="binary", status="ok", value=True, passed=True))
        made = {
            "alert": AlertRule(project_id=project_id, metric_id=metric.id, name="Drop", webhook_url="https://hooks.slack.com/services/T0/B0/secret-part"),
            "sim": SimRun(project_id=project_id, agent_id=agent.id),
            "note": SmeNote(project_id=project_id, agent_id=agent.id, call_log_id=shown.id, reason="Too slow"),
            "memory": Memory(project_id=project_id, agent_id=agent.id, text="Be quick"),
            "doc": KnowledgeDocument(project_id=project_id, agent_id=agent.id, name="Fees", kind="text", text="No fee.", bytes=7, sha256="0" * 64),
            "version": MetricVersion(metric_id=metric.id, version=99, snapshot={}),
            "span": Span(project_id=project_id, call_log_id=shown.id, agent_id=agent.id, trace_id="ab" * 16, span_id="cd" * 8, name="chat", kind="LLM", source="otel", start_time=ago, end_time=ago),
        }
        db.add_all(made.values())
        db.flush()
        compared = EvalRun(project_id=project_id, kind=EvalRunKind.DRAFT, status=EvalRunStatus.DONE, engine_version="test", metric_versions={str(metric.id): 1}, scope={"metric_id": metric.id, "draft": {}, "call_ids": [shown.id]})
        told = AlertDelivery(alert_id=made["alert"].id, event=AlertEvent.BREACHED, status=DeliveryStatus.FAILED, attempts=1, last_error="Webhook answered 500")
        db.add_all([compared, told])
        db.flush()
        conversations.write_spans(shown, [made["span"]])  # pages read a customer's spans from ClickHouse
        persona, profile = SuitePersona(project_id=project_id, name="Hurried"), SuiteProfile(project_id=project_id, name="Staging account")
        suite = Suite(project_id=project_id, agent_id=agent.id, name="Booking")
        db.add_all([persona, profile, suite])
        db.flush()
        case = SuiteCase(project_id=project_id, suite_id=suite.id, name="Books", goal="Book a slot", script={"role": "", "first_message": "", "turns": []})
        tested = SuiteRun(project_id=project_id, suite_id=suite.id, agent_id=agent.id, execution_mode=TestExecutionMode.PROMPT_SIMULATION, status=TestRunStatus.COMPLETED)
        db.add_all([case, tested])
        db.flush()
        ids = {"agent_id": agent.id, "call_id": shown.id, "mid": metric.id, "issue_id": issue.id, "sim_id": made["sim"].id, "doc_id": made["doc"].id, "trace_id": "ab" * 16,
               "run_id": compared.id, "delivery_id": told.id, "provider": "vapi", "facet_id": 0,
               "persona_id": persona.id, "profile_id": profile.id, "suite_id": suite.id, "case_id": case.id, "test_run_id": tested.id}
    facets = client.get("/api/v1/insights", headers=sign_in(None, name)).json()["facets"]
    ids["facet_id"] = facets[0]["id"]
    return name, project_id, ids


def filled(path: str, ids: dict) -> str:
    """The route's address with this project's ids."""
    if path.startswith("/api/v1/test-runs/"):  # {run_id} there is a test run, not a comparison run
        ids = {**ids, "run_id": ids["test_run_id"]}
    return re.sub(r"\{(\w+)\}", lambda m: str(ids[m[1]]), path)


def test_a_viewer_can_open_everything_and_changes_nothing(client, full_project):
    name, _, ids = full_project
    viewer = sign_in(None, name, role="viewer")
    SESSIONS[viewer["cookie"].partition("=")[2]]["organization"] = {"id": name, "name": "Renamed since"}  # no project is renamed by a look either
    changed, answers = {}, {}
    before = table_digest()
    for method, path, kind in ROUTES:
        if kind not in (Kind.READ, Kind.WHOAMI) or path.endswith("/test/warn"):
            continue
        url = filled(path, ids)
        answers[path] = client.get(url, headers=viewer).status_code
        if (now := table_digest()) != before:
            changed[path], before = [t for t in now if now[t] != before[t]], now
    assert changed == {}
    without = {p: s for p, s in answers.items() if s != 200}
    assert set(without) <= {f"/api/v1/calls/{{call_id}}/{what}" for what in ("audio", "recording", "recording/peaks")}, without
    assert set(without.values()) <= {404}


def test_the_loop_page_shows_a_cut_off_job_as_failed_without_saving_it(client, full_project):
    name, _, ids = full_project
    loop = client.get(f"/api/v1/agents/{ids['agent_id']}/loop", headers=sign_in(None, name, role="viewer")).json()
    assert loop["jobs"]["diagnose"]["status"] == loop["jobs"]["fix"]["status"] == "failed" and "restarted" in loop["jobs"]["fix"]["error"]
    assert loop["versions"][-1]["test"]["replay"]["status"] == "failed"
    with SessionLocal() as db:
        assert db.get(Agent, ids["agent_id"]).loop_jobs["fix"]["status"] == "running"


def test_a_viewer_sees_where_an_alert_goes_but_not_the_secret_address(client, full_project):
    name, _, _ = full_project
    [seen] = client.get("/api/v1/alerts", headers=sign_in(None, name, role="viewer")).json()
    assert seen["webhook_url"] == "https://hooks.slack.com/…"
    [full] = client.get("/api/v1/alerts", headers=sign_in(None, name)).json()
    assert full["webhook_url"].endswith("/secret-part")


def test_only_an_admin_makes_the_project_behind_an_organization(client):
    name = f"Not opened {secrets.token_hex(3)}"
    viewer = sign_in(None, name, role="viewer")
    before = table_digest()
    r = client.get("/api/v1/auth/me", headers=viewer)
    assert r.status_code == 403 and "Ask an admin to open it" in r.json()["detail"]
    assert table_digest() == before
    assert client.get("/api/v1/auth/me", headers=sign_in(None, name)).status_code == 200
    assert client.get("/api/v1/auth/me", headers=viewer).json()["project"]["name"] == name


async def test_playing_a_recording_first_brings_it_here_and_changes_nothing_else(client, full_project, monkeypatch):
    """The one write a viewer's GET makes (docs/backend/app/permissions.md): the platform's audio, when the background fetch
    has not stored it yet, is stored on first play. The conversation then points at it, and nothing else differs."""
    name, project_id, _ = full_project
    with session_scope() as db:
        call = CallLog(project_id=project_id, source="vapi", external_id=f"rec-{secrets.token_hex(3)}", status="completed", transcript=[{"role": "agent", "content": "Hi"}],
                       recording_url="https://recordings.example/x.mp3", call_metadata={"intent": "billing"})
        db.add(call)
        db.flush()
        call_id = call.id

    async def download(url, headers=None):
        return b"\xff\xfb\x90\x00" + b"\x00" * 5000

    def row():
        with engine.connect() as conn:
            return dict(conn.execute(text("SELECT * FROM call_logs WHERE id = :i"), {"i": call_id}).mappings().one())

    monkeypatch.setattr(recordings, "download", download)
    before, was = table_digest(), row()
    viewer = sign_in(None, name, role="viewer")
    for _ in range(2):  # the second play finds it stored
        assert client.get(f"/api/v1/calls/{call_id}/recording", headers=viewer).status_code == 200
    after, now = table_digest(), row()
    assert [t for t in after if after[t] != before[t]] == ["call_logs"]
    assert {k for k in now if now[k] != was[k]} == {"recording_path", "metadata"}
    assert now["metadata"] == {**was["metadata"], "recording_source": "provider"}


# one project never reaches another


@pytest.fixture(scope="module")
def theirs(client, full_project):
    """Project B: the full project, with the rows it lacked."""
    name, project_id, ids = full_project
    admin = sign_in(None, name)
    with session_scope() as db:
        feedback = Feedback(project_id=project_id, metric_id=ids["mid"], call_log_id=ids["call_id"], agrees=True)
        credential = Credential(project_id=project_id, provider="vapi", name="theirs", secret_enc=encrypt_secret("s"), hint="…s")
        db.add_all([feedback, credential])
        db.flush()
        more = {"fid": feedback.id, "cred_id": credential.id}
        for column, model in (("alert_id", AlertRule), ("note_id", SmeNote), ("memory_id", Memory)):
            more[column] = db.scalars(select(model.id).where(model.project_id == project_id)).first()
        key = ApiKey(project_id=project_id, name="b", prefix="b", key_hash=secrets.token_hex(16))
        db.add(key)
        db.flush()
        more["key_id"] = key.id
        source = Source(project_id=project_id, name="theirs", connector="x", cursor={"last_cutoff": "2026-01-01T00:00:00+00:00"})
        db.add(source)
        db.flush()
        more["source_id"] = source.id
    made = client.post("/api/v1/insights/facets", json={"name": "Why", "instruction": "Why did they call?"}, headers=admin)
    return {**ids, **more, "facet_id": made.json()["id"], "number": 2, "version": 99, "project_id": project_id}


@pytest.fixture(scope="module")
def mine(client, callers):
    """Rows of project A, for addresses that name two things."""
    agent = client.post("/api/v1/agents", json={"name": "Mine"}, headers=callers["admin"]).json()["id"]
    metric = client.get("/api/v1/metrics", headers=callers["admin"]).json()[0]["id"]
    return {"agent_id": agent, "mid": metric}


# a body each route accepts, so that the answer is about the id and not about the body
BODIES = {
    "PATCH /api/v1/agents/{agent_id}": {"name": "x"}, "PUT /api/v1/agents/{agent_id}/metrics-scope": {"own_only": True}, "PUT /api/v1/agents/{agent_id}/metrics/{mid}": {"on": False},
    "PATCH /api/v1/metrics/{mid}": {"name": "x"}, "POST /api/v1/metrics/{mid}/backfill": {"calls": 1}, "PATCH /api/v1/alerts/{alert_id}": {"name": "x"},
    "PATCH /api/v1/calls/{call_id}": {"agent_id": None}, "PATCH /api/v1/sources/{source_id}": {"enabled": False}, "POST /api/v1/calls/{call_id}/evaluate": {}, "POST /api/v1/calls/{call_id}/sme": {"reason": "x"},
    "POST /api/v1/agents/{agent_id}/loop/diagnose": {}, "POST /api/v1/agents/{agent_id}/loop/fix": {"issue_ids": [1]}, "POST /api/v1/agents/{agent_id}/simulate": {"script": ["Hi"]},
    "PATCH /api/v1/insights/facets/{facet_id}": {"name": "x"}, "POST /api/v1/insights/facets/{facet_id}/read": {}, "POST /api/v1/insights/facets/{facet_id}/rebuild": {},
    "PATCH /api/v1/memories/{memory_id}": {"text": "x"}, "PATCH /api/v1/projects/{project_id}/retention": {"retention_days": 30}, "POST /api/v1/agents/{agent_id}/issues/{issue_id}/root-cause/review": {"correct": True},
    "POST /api/v1/test-suites/{suite_id}/cases": {"name": "x", "goal": "y"}, "POST /api/v1/test-suites/{suite_id}/runs": {},
    "PATCH /api/v1/test-personas/{persona_id}": {"name": "x"}, "PATCH /api/v1/test-profiles/{profile_id}": {"name": "x"},
    "PATCH /api/v1/test-suites/{suite_id}": {"name": "x"}, "PATCH /api/v1/test-cases/{case_id}": {"name": "x"},
    "POST /api/v1/agents/{agent_id}/chat-target/test": {"url": "https://bot.example.com/chat"},
    "PUT /api/v1/agents/{agent_id}/repository": {"source": "github", "repository": "a/b", "branch": "main"},
    "POST /api/v1/agents/{agent_id}/issues/{issue_id}/ticket": {"project_key": "A", "issue_type_id": "1"},
}
BY_ID = [(m, p, k) for m, p, k in ROUTES if k in LET_IN and re.search(r"\{(\w+_id|mid|fid)\}", p) and "model-call-test" not in p]


@pytest.mark.parametrize(("method", "path", "kind"), BY_ID, ids=[f"{m} {p}" for m, p, _ in BY_ID])
def test_another_projects_rows_do_not_exist(client, callers, theirs, mine, method, path, kind):
    fields = re.findall(r"\{(\w+)\}", path)
    addresses = [theirs]
    if "agent_id" in fields and len(fields) > 1:  # our agent, their issue or metric
        addresses.append({**theirs, "agent_id": mine["agent_id"]})
    if path.endswith("/metrics/{mid}") and "agent_id" in fields:  # their agent, our metric
        addresses.append({**theirs, "mid": mine["mid"]})
    before = table_digest(("api_keys",))  # last_used_at of our own key
    for ids in addresses:
        url = filled(path, ids)
        for who in ("admin", "admin key") if kind != Kind.HUMAN_ADMIN else ("admin",):
            sent = {"files": {"file": ("a.mp3", b"\xff\xfb\x90\x00" * 2000)}} if (method, path) == ("POST", "/api/v1/calls/{call_id}/recording") else {"json": BODIES.get(f"{method} {path}")}
            r = client.request(method, url, headers=callers[who], **sent)
            assert r.status_code == 404, (who, url, r.status_code, r.text)
    assert table_digest(("api_keys",)) == before


def test_another_projects_ids_in_a_body_or_a_query(client, callers, theirs, mine):
    agent, call, metric = theirs["agent_id"], theirs["call_id"], theirs["mid"]
    ours = f"/api/v1/agents/{mine['agent_id']}"
    prompt = {"name": "x", "type": "llm_judge", "eval_type": "binary", "prompt": "{{transcript}}"}
    refused = [
        ("PATCH", ours, {"credential_id": theirs["cred_id"]}), ("POST", "/api/v1/agents", {"name": "x", "credential_id": theirs["cred_id"]}),
        ("POST", "/api/v1/metrics", {**prompt, "agent_id": agent}), ("PATCH", f"/api/v1/metrics/{mine['mid']}", {"agent_id": agent}),
        ("POST", "/api/v1/metrics/library/install", {"keys": ["x"], "agent_id": agent}), ("POST", "/api/v1/metrics/draft", {"description": "is polite", "agent_id": agent}),
        ("POST", "/api/v1/metrics/preview", {"metric_id": metric, "call_ids": [call]}),
        ("POST", "/api/v1/metrics/render-prompt", {"metric": prompt, "call_id": call}),
        ("POST", "/api/v1/feedback", {"metric_id": metric, "call_log_id": call, "agrees": True}), ("POST", "/api/v1/feedback", {"metric_id": mine["mid"], "call_log_id": call, "agrees": True}),
        ("POST", "/api/v1/alerts", {"metric_id": metric}), ("POST", "/api/v1/alerts", {"metric_id": mine["mid"], "agent_id": agent}),
        ("POST", "/api/v1/calls/sync", {"agent_id": agent}), ("POST", "/api/v1/memories/optimize", {"agent_id": agent}),
        ("POST", "/api/v1/test-suites", {"name": "x", "agent_id": agent}),
        ("PATCH", "/api/v1/settings", {"settings": {"judge_llm": {"provider": "vapi", "credential_id": theirs["cred_id"]}}}),
        ("POST", f"{ours}/loop/diagnose", {"call_ids": [call]}), ("POST", f"{ours}/loop/fix", {"issue_ids": [theirs["issue_id"]]}),
    ]
    before = table_digest(("api_keys",))
    for method, url, body in refused:
        for who in ("admin", "admin key"):
            r = client.request(method, url, json=body, headers=callers[who])
            assert r.status_code in (404, 422), (url, body, r.status_code, r.text)
            assert "Clinic" not in r.text
    r = client.post("/api/v1/calls/add", data={"transcript": "Agent: hi", "agent_id": str(agent), "evaluate": "false"}, headers=callers["ingest key"])
    assert r.status_code == 404
    # a list of conversations to try a metric on: theirs is left out
    assert client.post("/api/v1/metrics/preview", json={"metric": prompt, "call_ids": [call]}, headers=callers["admin"]).json()["results"] == []
    assert table_digest(("api_keys",)) == before

    for url in (f"/api/v1/calls?agent_id={agent}", f"/api/v1/calls?metric_id={metric}", f"/api/v1/monitor?agent_id={agent}", f"/api/v1/traces?agent_id={agent}", f"/api/v1/sme/notes?agent_id={agent}",
                f"/api/v1/memories?agent_id={agent}", f"/api/v1/loop/issues?agent_id={agent}", f"/api/v1/loop/items?agent_id={agent}", f"/api/v1/loop/summary?agent_id={agent}",
                f"/api/v1/overview/voice?agent_id={agent}"):
        r = client.get(url, headers=callers["admin"])
        assert r.status_code in (200, 404), (url, r.text)
        for theirs_only in ("Too slow", "Be quick", "Zebra stripes", f'"call_id":{call},'):
            assert theirs_only not in r.text, (url, r.text[:300])


# nothing on the way keeps an answer


def test_answers_are_not_stored_by_proxies(client, callers):
    admin = callers["admin"]
    for method, path, headers in (("GET", "/api/v1/agents", admin), ("GET", "/api/v1/agents", {}), ("POST", "/api/v1/agents", callers["viewer"]), ("GET", "/api/v1/features", {}),
                                  ("GET", "/api/health", {}), ("GET", "/api/auth/get-session", admin), ("GET", "/api/v1/nope", {}), ("POST", "/v1/traces", {}),
                                  ("POST", "/observability/v1/observe/", {}), ("PUT", "/api/v1/agents", admin)):
        assert client.request(method, path, headers=headers).headers["cache-control"] == "no-store", (method, path)
    assert "cache-control" not in client.get("/openapi.json").headers


async def test_a_route_keeps_its_own_cache_header():
    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"cache-control", b"private, no-store")]})

    sent = []

    async def send(message):
        sent.append(message)

    await main.NoStore(inner)({"type": "http", "path": "/api/v1/x"}, None, send)
    assert sent[0]["headers"] == [(b"cache-control", b"private, no-store")]
