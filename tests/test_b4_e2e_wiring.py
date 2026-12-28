# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The two halves of code-aware root causes together: the GitHub connection and agent repository (routers/integrations.py)
are what the root-cause job reads code through, and what it cites is what the Jira ticket carries. GitHub and Jira are
local HTTP servers; only the model is stubbed."""
import asyncio
import base64
import json
import secrets
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from app import root_cause
from app.config import settings
from app.db import session_scope
from app.main import app
from app.models import Credential
from app.services import loop_jobs, tickets
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_root_cause import answer, make_issue

COMMIT = "9f1c2e7ab34d5566778899aabbccddeeff001122"
FILES = {"src/hours.py": 'def saturday_close(day):\n    if day == "sat":\n        return 17\n    return 18\n', "README.md": "# Agent\n"}
FAULT = 'if day == "sat":\n        return 17'
GITHUB_TOKEN = "github_pat_" + "Qx9" * 10
JIRA_TOKEN = "jira-secret-" + "Zq7" * 8


@contextmanager
def serving(answer_to):
    """A local server: `answer_to(method, path, body)` gives (status, JSON value or bytes)."""
    seen: list[tuple[str, str, dict | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def _do(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.loads(raw) if raw else None
            seen.append((self.command, self.path, body))
            status, out = answer_to(self.command, self.path.partition("?")[0], body)
            data = out if isinstance(out, bytes) else json.dumps(out).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = _do

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()


def github(method, path, body):
    if path == "/user/repos":
        return 200, [{"full_name": "acme/agent", "default_branch": "main", "private": True}]
    if path == "/repos/acme/agent/branches":
        return 200, [{"name": "main", "commit": {"sha": COMMIT}}]
    if path == "/repos/acme/agent/commits/heads%2Fmain":
        return 200, COMMIT.encode()
    if path == f"/repos/acme/agent/git/trees/{COMMIT}":
        rows = [{"path": name, "type": "blob", "mode": "100644", "sha": f"{i:040x}", "size": len(text)} for i, (name, text) in enumerate(FILES.items())]
        return 200, {"tree": rows, "truncated": False}
    if path.startswith("/repos/acme/agent/git/blobs/"):
        text = list(FILES.values())[int(path.rsplit("/", 1)[1], 16)].encode()
        return 200, {"encoding": "base64", "content": base64.b64encode(text).decode(), "size": len(text)}
    return 404, {}


def jira(method, path, body):
    if path == "/rest/api/2/myself":
        return 200, {"displayName": "Filer Bot"}
    if path == "/rest/api/3/search/jql":
        return 200, {"issues": []}
    if (method, path) == ("POST", "/rest/api/2/issue"):
        return 201, {"key": "VOICE-1"}
    return 404, {}


@pytest.fixture
def client():
    with TestClient(app) as c:
        sign_in(c, f"Wiring {secrets.token_hex(4)}", email="admin@example.test")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture
def model(monkeypatch):
    """The stubbed model: what it was sent is kept in `seen`; it always blames the Saturday line."""
    seen: list[tuple[str, str]] = []

    async def chat_json(llm, messages, **kw):
        seen.append((kw["data_class"], messages[1]["content"]))
        return answer("code", evidence="def saturday_close(day):", citations=[{"source": "code", "ref": "src/hours.py", "quote": FAULT}])

    monkeypatch.setattr(root_cause, "chat_json", chat_json)
    return seen


def connected_issue(client, monkeypatch, github_url):
    """GitHub connected, and an issue whose agent reads acme/agent: (agent id, issue id)."""
    monkeypatch.setattr(settings, "github_api_base", github_url)
    saved = client.put("/api/v1/integrations/github", json={"token": GITHUB_TOKEN})
    assert saved.status_code == 200, saved.text
    agent_id, issue_id, _ = make_issue(client)
    repository = {"source": "github", "repository": "acme/agent", "branch": "main", "send_code": True}
    assert client.put(f"/api/v1/agents/{agent_id}/repository", json=repository).status_code == 200
    return agent_id, issue_id


def analyse(client, agent_id, issue_id):
    r = client.post(f"/api/v1/agents/{agent_id}/issues/{issue_id}/root-cause")
    assert r.status_code == 200, r.text
    data = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    return data["jobs"]["root_cause"], next(i for i in data["issues"] if i["id"] == issue_id)["root_cause"]


def test_code_read_from_github_is_cited_and_reaches_the_jira_ticket(client, model, monkeypatch):
    with serving(github) as (github_url, asked_github), serving(jira) as (jira_url, asked_jira):
        agent_id, issue_id = connected_issue(client, monkeypatch, github_url)
        connection = {"mode": "cloud", "base_url": jira_url, "email": "bot@example.com", "token": JIRA_TOKEN}
        saved = client.put("/api/v1/integrations/jira", json=connection)
        assert saved.status_code == 200, saved.text

        job, found = analyse(client, agent_id, issue_id)
        assert job["status"] == "done", job
        assert any(path == f"/repos/acme/agent/git/trees/{COMMIT}?recursive=1" for _, path, _ in asked_github)
        [(data_class, sent)] = model
        assert data_class == "source_code" and '<file path="src/hours.py">' in sent
        assert found["cause"] == "code" and found["category"] == "codebase"
        assert found["repository"] == f"acme/agent@{COMMIT}"
        [cited] = found["citations"]
        assert (cited["source"], cited["ref"], cited["verified"], cited["start_line"], cited["end_line"]) == ("code", "src/hours.py", True, 2, 3)

        made = []
        build = tickets.ticket_of
        monkeypatch.setattr(tickets, "ticket_of", lambda *args: made.append(build(*args)) or made[-1])
        filed = client.post(f"/api/v1/agents/{agent_id}/issues/{issue_id}/ticket", json={"project_key": "VOICE", "issue_type_id": "1"})
        assert filed.status_code == 200, filed.text
        ticket = filed.json()["ticket"]
        assert (ticket["key"], ticket["url"], ticket["state"]) == ("VOICE-1", f"{jira_url}/browse/VOICE-1", "filed")
        [ref] = made[0].code_refs
        assert (ref.commit, ref.path, ref.lines) == (COMMIT, "src/hours.py", "2-3")
        [fields] = [body["fields"] for method, path, body in asked_jira if (method, path) == ("POST", "/rest/api/2/issue")]
        assert f"src/hours.py:2-3 ({COMMIT})" in fields["description"]


def test_after_find_issues_an_unchanged_commit_is_seen_without_downloading_the_code(client, model, monkeypatch):
    with serving(github) as (github_url, asked_github):
        agent_id, issue_id = connected_issue(client, monkeypatch, github_url)
        analyse(client, agent_id, issue_id)
        project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
        asked_github.clear()

        asyncio.run(loop_jobs._explain(agent_id, project_id, [issue_id]))
        assert [path for _, path, _ in asked_github] == ["/repos/acme/agent/commits/heads%2Fmain"]
        assert len(model) == 1  # the analysis on record is up to date


def test_an_empty_folder_is_not_analysed_again_until_the_commit_changes(client, model, monkeypatch):
    with serving(github) as (github_url, asked_github):
        agent_id, issue_id = connected_issue(client, monkeypatch, github_url)
        repository = {"source": "github", "repository": "acme/agent", "branch": "main", "path": "nothing/here", "send_code": True}
        assert client.put(f"/api/v1/agents/{agent_id}/repository", json=repository).status_code == 200
        _, found = analyse(client, agent_id, issue_id)
        assert found["repository"] == f"acme/agent/nothing/here@{COMMIT}"
        assert "No readable files were found under 'nothing/here'" in found["reason"]
        project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
        asked_github.clear()

        asyncio.run(loop_jobs._explain(agent_id, project_id, [issue_id]))
        assert [path for _, path, _ in asked_github] == ["/repos/acme/agent/commits/heads%2Fmain"]
        assert len(model) == 1


@pytest.mark.parametrize("broken", ["deleted", "undecryptable"])
def test_without_a_usable_github_token_the_analysis_goes_on_and_says_so(client, model, monkeypatch, broken):
    with serving(github) as (github_url, asked_github):
        agent_id, issue_id = connected_issue(client, monkeypatch, github_url)
        if broken == "deleted":
            assert client.delete("/api/v1/integrations/github").status_code == 200
        else:
            project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
            with session_scope() as db:
                db.scalars(select(Credential).where(Credential.project_id == project_id, Credential.provider == "github")).one().secret_enc = "x"
        asked_github.clear()

        job, found = analyse(client, agent_id, issue_id)
        assert job["status"] == "done", job
        assert asked_github == []
        [(data_class, sent)] = model
        assert data_class == "masked" and "<file path=" not in sent
        assert found["repository"] == "" and not any(c["verified"] for c in found["citations"])
        why = "Connect GitHub under Settings → Integrations first." if broken == "deleted" else "The saved GitHub token could not be read."
        assert "code could not be read" in found["reason"] and why in found["reason"] and why in job["text"]
