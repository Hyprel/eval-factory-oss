# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Watching the platform itself: which traces are kept, how they are named and linked, and model calls."""
import asyncio
import logging
import sys
from types import SimpleNamespace

import pytest
from app import telemetry
from app.main import app
from app.providers import llm
from conftest import sign_in
from fastapi import APIRouter, Depends, FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind

EXPORTER = InMemorySpanExporter()
EMAIL = "person@example.test"

router = APIRouter()


@router.get("/items/{item_id}")
async def read_item(item_id: int, fail: bool = False):
    return JSONResponse({}, status_code=503 if fail else 200)


def caller() -> None:
    """Like deps.current: a sync dependency, so FastAPI runs it in a threadpool copy of the request's context."""
    telemetry.identify(9, "user-1", EMAIL)


@router.post("/items/{item_id}", dependencies=[Depends(caller)])
async def write_item(item_id: int):
    with telemetry.job("child job"):
        pass
    return {}


mini = FastAPI()
mini.middleware("http")(telemetry.middleware)
mini.include_router(router, prefix="/api")


@pytest.fixture(scope="module")
def client():
    telemetry.setup(EXPORTER)
    with TestClient(app) as c:
        sign_in(c, "Telemetry project", email="watcher@example.test")
        yield c


@pytest.fixture(scope="module")
def small(client):
    return TestClient(mini)


@pytest.fixture(autouse=True)
def recorded(monkeypatch):
    """Stand-in for activity.record: the (spans, user) pairs it was handed."""
    calls = []
    fake = lambda spans, user: calls.append((spans, user))  # noqa: E731
    try:
        import app.activity as activity

        monkeypatch.setattr(activity, "record", fake)
    except ImportError:
        monkeypatch.setitem(sys.modules, "app.activity", SimpleNamespace(record=fake))
    return calls


@pytest.fixture
def spans():
    EXPORTER.clear()

    def finished():
        trace.get_tracer_provider().force_flush()
        return EXPORTER.get_finished_spans()

    return finished


def roots(spans):
    return [s for s in spans if s.parent is None]


def test_a_fast_read_is_dropped(small, spans):
    assert small.get("/api/items/1").status_code == 200
    assert spans() == ()


def test_a_failed_or_slow_read_is_kept(small, spans, monkeypatch):
    small.get("/api/items/1?fail=true")
    (root,) = roots(spans())
    assert root.name == "GET /api/items/{item_id}" and root.attributes["http.response.status_code"] == 503

    monkeypatch.setattr(telemetry.settings, "observability_slow_ms", -1)
    small.get("/nowhere/42")
    assert [r.name for r in roots(spans())][-1] == "GET unmatched"


def test_an_action_is_kept_named_by_its_template_and_returns_its_trace_id(client, spans, recorded):
    r = client.delete("/api/v1/alerts/987654")
    (root,) = [s for s in roots(spans()) if s.attributes.get("hyprel.kind") == "action"]
    assert root.name == "DELETE /api/v1/alerts/{alert_id}"
    assert root.attributes["http.route"] == "/api/v1/alerts/{alert_id}"
    assert r.headers["X-Trace-Id"] == format(root.context.trace_id, "032x")
    assert root.attributes["hyprel.project_id"] > 0
    assert root.attributes["user.id"] != "watcher@example.test"
    (user,) = [u for s, u in recorded if root in s]
    assert user == "watcher@example.test"


def test_a_job_inside_an_action_is_its_own_linked_trace(small, spans, recorded):
    r = small.post("/api/items/1")
    action, job = sorted(roots(spans()), key=lambda s: s.attributes["hyprel.kind"])
    assert action.attributes["hyprel.kind"] == "action" and job.name == "child job"
    assert job.context.trace_id != action.context.trace_id
    assert job.attributes["hyprel.parent_trace_id"] == r.headers["X-Trace-Id"]
    assert job.links[0].context.trace_id == action.context.trace_id
    assert job.attributes["hyprel.project_id"] == 9
    assert action.attributes["user.id"] == "user-1"
    assert all(EMAIL not in str(v) for s in spans() for v in s.attributes.values())
    assert [u for _, u in recorded] == [EMAIL, EMAIL]  # the job is credited to who started it


def test_a_job_outside_any_action_starts_its_own_trace(spans):
    async def _run_uat(agent_id, number, llm=None):
        return 7

    assert asyncio.run(telemetry.traced("simulate", _run_uat(5, 2, object()), project_id=3)) == 7
    (span,) = spans()
    assert span.name == "simulate: run uat" and span.parent is None and not span.links
    assert span.attributes["hyprel.kind"] == "job" and span.attributes["hyprel.project_id"] == 3
    assert span.attributes["langfuse.observation.metadata.agent_id"] == "5"
    assert "langfuse.observation.metadata.llm" not in span.attributes


def test_a_model_call_is_a_genai_client_span_under_its_job(spans, monkeypatch):
    assert type(telemetry.settings).model_fields["langfuse_content"].default is False
    monkeypatch.setattr(telemetry.settings, "langfuse_content", False)
    cfg = llm.LLMConfig(provider="mock", model="mock")

    async def judge():
        with telemetry.job("score conversation"):
            return await llm.chat_json(cfg, [{"role": "user", "content": "hi"}], name="judge", metric="Politeness", data_class="synthetic")

    asyncio.run(judge())
    gen = next(s for s in spans() if s.name == "chat mock")
    assert gen.kind == SpanKind.CLIENT and gen.parent is not None
    assert gen.attributes["gen_ai.operation.name"] == "chat" and gen.attributes["gen_ai.request.model"] == "mock"
    assert gen.attributes["hyprel.purpose"] == "judge" and gen.attributes["hyprel.metric"] == "Politeness"
    assert "langfuse.observation.input" not in gen.attributes


def test_the_harvester_continues_the_job_trace(monkeypatch):
    monkeypatch.setattr(telemetry.settings, "langfuse_public_key", "pk")
    monkeypatch.setattr(telemetry.settings, "langfuse_secret_key", "sk")
    with telemetry.job("harvester: run") as span:
        env = telemetry.carrier()
    assert format(span.get_span_context().trace_id, "032x") in env["TRACEPARENT"]


@pytest.mark.parametrize("hook", ["bolna", "elevenlabs", "sarvam"])
def test_a_webhook_token_never_reaches_a_span_or_the_access_log(client, spans, hook):
    """The token in /api/v1/hooks/<platform>/<token> is a credential: spans and the access log show the path without it."""
    import logging

    token = "secret-hook-token-abcdef123456"
    client.post(f"/api/v1/hooks/{hook}/{token}", json={"id": "x"})
    seen = [(s.name, dict(s.attributes or {})) for s in spans()]
    assert seen, "the webhook request is traced"
    assert all(token not in s and all(token not in str(v) for v in a.values()) for s, a in seen), seen
    assert telemetry.redact_path(f"/api/v1/hooks/{hook}/{token}") == f"/api/v1/hooks/{hook}/…"
    assert telemetry.redact_path("/api/v1/agents/7") == "/api/v1/agents/7"
    assert telemetry.redact_path("/api/v1/calls?agent_id=7") == "/api/v1/calls?agent_id=7"
    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                               ("1.2.3.4:5", "POST", f"/api/v1/hooks/{hook}/{token}?x=1", "1.1", 200), None)
    assert telemetry.AccessLogRedaction().filter(record) and token not in record.getMessage()


@pytest.mark.parametrize("hook, table", [("bolna", "agents"), ("elevenlabs", "credentials"), ("sarvam", "credentials")])
def test_a_failed_webhook_lookup_does_not_carry_the_token_into_a_trace(client, spans, hook, table):
    """The lookup sends the token to Postgres as a statement parameter. A failed statement's error goes into the trace of
    its request (a 500 is always kept), and SQLAlchemy puts the statement's parameters in that message unless told not to."""
    from app.db import engine
    from sqlalchemy import event

    token = "secret-hook-token-abcdef123456"

    def fail(conn, cursor, statement, parameters, context, executemany):
        if f"FROM {table}" not in statement:
            return statement, parameters
        return f"SELECT 1/0 WHERE %({next(iter(parameters))})s::VARCHAR IS NOT NULL", parameters  # the database refuses it, with the values in hand

    event.listen(engine, "before_cursor_execute", fail, retval=True)
    try:
        r = TestClient(app, raise_server_exceptions=False).post(f"/api/v1/hooks/{hook}/{token}", content=b"{}")
    finally:
        event.remove(engine, "before_cursor_execute", fail)
    assert r.status_code == 500
    errors = [e for s in spans() for e in s.events if e.name == "exception"]
    assert any("division by zero" in str(e.attributes["exception.message"]) for e in errors), "the failure was recorded in the trace"
    assert all(token not in str(e.attributes) for e in errors), errors


INVITATION = "Kq3vN8xWm2TzRb7Y"


@pytest.mark.parametrize(("path", "shown"), [
    (f"/invite/{INVITATION}", "/invite/…"),
    (f"/invite/{INVITATION}?x=1", "/invite/…?x=1"),
    (f"http://10.0.0.1:8080/invite/{INVITATION}", "http://10.0.0.1:8080/invite/…"),
    (f"/login?next=%2Finvite%2F{INVITATION}&a=1", "/login?next=%2Finvite%2F…&a=1"),
    (f"/api/auth/organization/get-invitation?id={INVITATION}", "/api/auth/organization/get-invitation?…"),
    (f"http://auth:3001/api/auth/organization/get-invitation?a=1&id={INVITATION}", "http://auth:3001/api/auth/organization/get-invitation?…"),
    (f"/api/auth/organization/list-user-invitations?x={INVITATION}", "/api/auth/organization/list-user-invitations?…"),
])
def test_an_invitations_id_is_taken_out_of_an_address(path, shown):
    assert telemetry.redact_path(path) == shown
    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d', ("1.2.3.4:5", "GET", path, "1.1", 200), None)
    assert telemetry.AccessLogRedaction().filter(record) and INVITATION not in record.getMessage()


def test_the_sign_in_proxy_passes_secrets_on_and_records_none(client, spans, monkeypatch, caplog):
    """An invitation's id (query and x-invitation-id) and the setup code reach the sign-in service, and no span or log line."""
    import httpx
    from app.routers import auth as auth_router

    seen = []
    code = "setup-7f3kd9"

    def service(request):
        seen.append((str(request.url), request.headers.get("x-setup-code"), request.headers.get("x-invitation-id")))
        return httpx.Response(500, json={})  # a failure is always kept

    fake = httpx.AsyncClient(base_url="http://auth.test", transport=httpx.MockTransport(service))
    monkeypatch.setattr(auth_router, "_AUTH", fake)
    headers = {"x-setup-code": code, "x-invitation-id": INVITATION}
    with caplog.at_level(logging.DEBUG):
        client.get(f"/api/auth/organization/get-invitation?id={INVITATION}", headers=headers)
        client.post("/api/auth/sign-up/email", json={}, headers=headers)
    assert [s[1:] for s in seen] == [(code, INVITATION)] * 2 and seen[0][0].endswith(f"?id={INVITATION}")
    kept = spans()
    assert len(kept) >= 2
    recorded = "\n".join([str((s.name, dict(s.attributes), [dict(e.attributes) for e in s.events])) for s in kept])
    assert code not in recorded and INVITATION not in recorded
    ours = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith(("app", "uvicorn")))
    assert code not in ours and INVITATION not in ours


def test_an_agent_id_that_only_looks_like_a_number_gets_a_normal_answer(client):
    assert "²".isdigit()  # but int("²") raises
    assert client.get("/api/v1/agents/%C2%B2").status_code == 404  # as for /agents/abc
