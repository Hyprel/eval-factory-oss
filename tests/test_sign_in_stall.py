# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A slow or hung sign-in service must not slow what does not need it, and a signed-in request must fail with a
sentence. The app runs as its own process (the test cannot see which client it uses), talking to a stand-in
sign-in service that hangs or answers slowly. API-key requests, webhooks and the health check are timed while many
cookie requests wait on it."""
import asyncio
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import anyio.to_thread
import httpx
import pytest
from app import deps, permissions
from app.config import settings
from app.db import SessionLocal, engine
from app.deps import Principal, current
from app.main import app
from app.models import ApiKey, Project
from app.security import hash_token
from app.seed import init_db
from conftest import sign_in
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import inspect

ROOT = Path(__file__).resolve().parent.parent
ORG = {"id": "org-sign-in-stall", "name": "Sign-in stall project"}
SESSION = {"user": {"id": "u-stall", "email": "stall@example.test", "name": "Stall"}, "session": {}, "role": "admin", "organization": ORG}
COOKIE = {"cookie": "session=1"}
ME = "/api/v1/auth/me"
EXPORT = "/api/public/otel/v1/traces"
API_KEY = "stall-" + secrets.token_hex(8)


class SignInService(ThreadingHTTPServer):
    """Better Auth's routes the app uses: /healthz, get-session and organization/list. The last two hang (`hang`: both, or the one
    it names) or answer after `delay` seconds."""
    daemon_threads = True
    request_queue_size = 256  # with the default 5, macOS resets connections of the crowd below

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.hang, self.delay, self.healthy, self.release = False, 0.0, True, threading.Event()
        self.open = set()  # the callers' ports of the connections open now

    def reset(self, hang=False, delay=0.0, healthy=True):
        self.release.set()  # let a held request go, so the app's threads are free for the next test
        self.hang, self.delay, self.healthy, self.release = hang, delay, healthy, threading.Event()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # connections stay open between requests, as Better Auth's do

    def setup(self):
        super().setup()
        self.server.open.add(self.client_address[1])

    def finish(self):
        super().finish()
        self.server.open.discard(self.client_address[1])

    def do_GET(self):
        svc = self.server
        if self.path == "/healthz":
            status, body = (200, b"{}") if svc.healthy else (500, b"{}")
        else:
            if svc.hang is True or (svc.hang and self.path.endswith(svc.hang)):
                svc.release.wait(30)
                self.close_connection = True
                return
            time.sleep(svc.delay)
            status, body = 200, json.dumps([ORG] if self.path.endswith("organization/list") else SESSION).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@contextmanager
def running():
    svc = SignInService()
    threading.Thread(target=svc.serve_forever, daemon=True).start()
    yield svc
    svc.reset()
    svc.shutdown()


@pytest.fixture(scope="module")
def service():
    with running() as svc:
        yield svc


@pytest.fixture(scope="module")
def app_url(service):
    """The real app, as `uvicorn app.main:app`, on the test database and with this service as its sign-in service."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = {**os.environ, "AUTH_URL": f"http://127.0.0.1:{service.server_address[1]}", "APP_URL": url, "CORS_ORIGINS": url,
           "CF_ACCESS_TEAM_DOMAIN": "", "CF_ACCESS_AUD": "", "ENV": ""}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--app-dir", str(ROOT / "backend"), "--host", "127.0.0.1",
                             "--port", str(port), "--no-proxy-headers", "--log-level", "warning"], env=env, cwd=ROOT)
    try:
        for _ in range(300):  # up when a request without credentials gets its 401
            try:
                if httpx.get(url + ME, timeout=2).status_code == 401:
                    break
            except httpx.HTTPError:
                pass
            assert proc.poll() is None, "the app exited"
            time.sleep(0.1)
        else:
            raise AssertionError("the app did not start")
        with SessionLocal() as db:
            project = Project(name=ORG["name"], org_id=ORG["id"], settings={})
            db.add(project)
            db.flush()
            db.add(ApiKey(project_id=project.id, name="stall", prefix="stall", key_hash=hash_token(API_KEY)))
            db.commit()
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:  # still answering requests it cannot finish
            proc.kill()
            proc.wait()
        with SessionLocal() as db:
            db.query(ApiKey).filter(ApiKey.key_hash == hash_token(API_KEY)).delete()
            db.query(Project).filter(Project.org_id == ORG["id"]).delete()
            db.commit()


@pytest.fixture()
def stall(service, app_url):
    service.reset()
    yield service
    service.reset()


async def answer(http: httpx.AsyncClient, method: str, path: str, **kw):
    """The response and how long it took; a request the app leaves unanswered shows as status "no answer"."""
    start = time.perf_counter()
    try:
        resp = await http.request(method, path, **kw)
    except httpx.TimeoutException:
        resp = SimpleNamespace(status_code="no answer")
    return resp, time.perf_counter() - start


async def test_requests_that_do_not_need_sign_in_stay_prompt_while_it_hangs(stall, app_url):
    stall.reset(hang=True)
    async with httpx.AsyncClient(base_url=app_url, timeout=3) as http:
        waiting = [asyncio.create_task(http.get(ME, headers=COOKIE, timeout=30)) for _ in range(60)]
        await asyncio.sleep(0.5)
        key, took_key = await answer(http, "GET", ME, headers={"x-api-key": API_KEY})
        both, took_both = await answer(http, "GET", ME, headers={"x-api-key": API_KEY, **COOKIE})
        export, took_export = await answer(http, "POST", EXPORT, content=b"", headers={"authorization": f"Bearer {API_KEY}", "content-type": "application/x-protobuf", **COOKIE})
        health, took_health = await answer(http, "GET", "/api/health")
        hook, took_hook = await answer(http, "POST", "/api/v1/hooks/elevenlabs/no-such-token", content=b"{}")
        for task in waiting:
            task.cancel()
    assert key.status_code == 200 and took_key < 1
    assert both.status_code == 200 and took_both < 1  # a key is enough: the cookie beside it is not asked about
    assert export.status_code == 200 and took_export < 1
    assert health.status_code == 200 and took_health < 1
    assert hook.status_code == 404 and took_hook < 1


async def test_api_keys_stay_prompt_while_the_list_of_projects_hangs(stall, app_url):
    stall.reset(hang="organization/list")
    async with httpx.AsyncClient(base_url=app_url, timeout=3) as http:
        waiting = [asyncio.create_task(http.get("/api/v1/projects", headers=COOKIE, timeout=30)) for _ in range(60)]
        await asyncio.sleep(0.5)
        key, took = await answer(http, "GET", ME, headers={"x-api-key": API_KEY})
        for task in waiting:
            task.cancel()
    assert key.status_code == 200 and took < 1


def test_a_hung_sign_in_service_gives_a_signed_in_request_a_503(service, monkeypatch):
    service.reset(hang=True)
    monkeypatch.setattr(settings, "auth_url", f"http://127.0.0.1:{service.server_address[1]}")
    monkeypatch.setattr(deps, "AUTH_TIMEOUT", 0.3)
    monkeypatch.setattr(deps, "auth_get", deps._real_auth_get)
    with TestClient(app) as client:
        resp = client.get(ME, headers=COOKIE)
    service.reset()
    assert resp.status_code == 503 and "sign-in service is not reachable" in resp.json()["detail"]


async def test_a_slow_sign_in_service_still_signs_people_in(stall, app_url):
    stall.reset(delay=0.5)
    async with httpx.AsyncClient(base_url=app_url, timeout=10) as http:
        resp, took = await answer(http, "GET", ME, headers=COOKIE)
    assert resp.status_code == 200 and resp.json()["user"]["email"] == "stall@example.test"
    assert 0.5 <= took < 3


def test_the_session_lookup_works_from_one_request_after_another_in_new_event_loops(service, monkeypatch):
    """TestClient runs each request in an event loop of its own; a pooled connection made in one is useless in the next."""
    service.reset()
    monkeypatch.setattr(settings, "auth_url", f"http://127.0.0.1:{service.server_address[1]}")
    for _ in range(3):
        assert asyncio.run(deps._real_auth_get("get-session", "session=1", "203.0.113.7"))["user"]["id"] == "u-stall"


def test_shutdown_closes_the_connection_to_the_sign_in_service(app_url, monkeypatch):
    with running() as own:  # not `service`: the app process may still be connecting to it from the tests above
        monkeypatch.setattr(settings, "auth_url", f"http://127.0.0.1:{own.server_address[1]}")
        monkeypatch.setattr(deps, "auth_get", deps._real_auth_get)
        with TestClient(app) as client:
            assert client.get(ME, headers=COOKIE).status_code == 200
            assert len(own.open) == 1  # kept open for the next request
        for _ in range(50):
            if not own.open:
                break
            time.sleep(0.02)
        assert not own.open


async def test_health_still_says_when_the_sign_in_service_is_down(stall, app_url):
    async with httpx.AsyncClient(base_url=app_url, timeout=10) as http:
        up, _ = await answer(http, "GET", "/api/health")
        stall.reset(healthy=False)
        down, _ = await answer(http, "GET", "/api/health")
    assert up.status_code == 200 and up.json() == {"ok": True, "db": "ok", "auth": "ok"}
    assert down.status_code == 503 and down.json() == {"ok": False, "db": "ok", "auth": "down"}


async def test_the_database_pool_has_a_connection_for_every_request_thread():
    """With fewer, threads wait for connections that requests hold while they wait for a thread, and the app stands still."""
    threads = int(anyio.to_thread.current_default_thread_limiter().total_tokens)
    everyone_holds_one = threading.Barrier(threads, timeout=5)

    def hold():
        with engine.connect():
            everyone_holds_one.wait()

    with ThreadPoolExecutor(threads) as pool:
        for done in [pool.submit(hold) for _ in range(threads)]:
            done.result()  # BrokenBarrierError when the pool made some threads wait


def test_current_gives_the_connection_back_before_the_endpoint_runs(monkeypatch):
    """An endpoint runs in another thread. A connection held across that hop is held while the request waits for a thread."""
    probe = FastAPI()
    permissions.install(probe, {"GET /held": permissions.Kind.READ, "GET /known": permissions.Kind.READ})

    @probe.get("/held")
    def held(p: Principal = Depends(current)):
        return engine.pool.checkedout()

    @probe.get("/known")
    def known(p: Principal = Depends(current)):
        """What the endpoint would have to read again: a project it could no longer read once its session is closed."""
        return sorted(inspect(p.project).unloaded)

    raw = "held-" + secrets.token_hex(8)
    init_db()
    with SessionLocal() as db:
        project = Project(name="Held project", org_id="org-held", settings={})
        db.add(project)
        db.flush()
        db.add(ApiKey(project_id=project.id, name="held", prefix="held", key_hash=hash_token(raw), scope="admin"))
        db.commit()
    try:
        with TestClient(probe) as client:
            before = engine.pool.checkedout()
            assert client.get("/held", headers={"x-api-key": raw}).json() == before
            sign_in(client)
            client.get("/held")  # the first request makes the project, and that commit alone gives the connection back
            assert client.get("/held").json() == before
            assert client.get("/known").json() == []
    finally:
        with SessionLocal() as db:
            db.query(ApiKey).filter(ApiKey.key_hash == hash_token(raw)).delete()
            db.query(Project).filter(Project.org_id == "org-held").delete()
            db.commit()


# Last: on a server that stalls, it leaves the other tests nothing to answer with.
@pytest.mark.alone
async def test_a_crowd_of_signed_in_requests_does_not_freeze_the_app(stall, app_url):
    """The sign-in service is healthy here: 60 people clicking around at once must not leave an API-key request or a
    webhook waiting. They may be slow, since the app is busy, but not stuck: stuck waits for the database pool's 30 s."""
    async with httpx.AsyncClient(base_url=app_url, timeout=10) as http:
        crowd = [asyncio.create_task(keep_asking(app_url)) for _ in range(60)]
        await asyncio.sleep(1)
        answers = []
        for _ in range(10):
            key, _ = await answer(http, "GET", ME, headers={"x-api-key": API_KEY})
            hook, _ = await answer(http, "POST", "/api/v1/hooks/elevenlabs/no-such-token", content=b"{}")
            answers += [key.status_code, hook.status_code]
            await asyncio.sleep(0.05)
        stopped = [person for person in crowd if person.done()]  # before the cancelling below, which is no one's error
        for person in crowd:
            person.cancel()
        await asyncio.gather(*crowd, return_exceptions=True)
    assert set(answers) == {200, 404}  # the API key's, the unknown webhook token's; nothing left unanswered
    assert not [person.exception() or person.result() for person in stopped]  # nobody got an error


async def keep_asking(app_url: str):
    """One person: a signed-in request as soon as the last one is answered. Returns the odd status out, if any.

    With a connection of their own, as in a browser, which is therefore never idle. In a pool shared by everyone some
    connections lay idle for the 5 s after which uvicorn closes them, and a request sent at that very moment was lost: a
    ReadError that says nothing about the app under load. Any connection dropped here was dropped in use."""
    async with httpx.AsyncClient(base_url=app_url, timeout=60, verify=False) as http:  # plain http: no certificates to load
        while True:
            resp = await http.get(ME, headers=COOKIE)
            if resp.status_code != 200:
                return resp.status_code
