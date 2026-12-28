# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""One visitor's sign-in never reaches another through the clients the app shares for the sign-in service."""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest
from app import deps
from app.main import app
from app.routers import auth as auth_router
from fastapi.testclient import TestClient


@pytest.fixture
def service():
    """A stand-in sign-in service on plain http: signing in sets a cookie; every request's Cookie header is recorded."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("cookie"))
            self.send_response(200)
            self.send_header("Set-Cookie", "better-auth.session_token=owner; Path=/; HttpOnly; SameSite=Lax")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_POST = do_GET

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()
    server.server_close()


def test_the_proxy_does_not_replay_the_last_sign_in(service, monkeypatch):
    url, seen = service
    # the app's own client, pointed at the stand-in: its cookie jar is what is under test
    with TestClient(app) as owner:
        monkeypatch.setattr(auth_router._AUTH, "_base_url", httpx.URL(url + "/"))
        signed_in = owner.post("/api/auth/sign-in/email", json={})
        assert "better-auth.session_token=owner" in signed_in.headers["set-cookie"]  # still handed to the one who signed in
        owner.cookies.clear()
        owner.get("/api/auth/get-session")  # a visitor with no cookie
        owner.get("/api/auth/get-session", headers={"cookie": "better-auth.session_token=other"})
    assert seen == [None, None, "better-auth.session_token=other"]


async def test_the_session_lookup_does_not_replay_a_cookie(service, monkeypatch):
    url, seen = service
    monkeypatch.setattr(deps.settings, "auth_url", url)
    try:
        await deps._real_auth_get("get-session", "better-auth.session_token=mine")
        await deps._real_auth_get("get-session", "")
    finally:
        await deps.close_auth_client()
    assert seen[0] == "better-auth.session_token=mine" and not seen[1]
