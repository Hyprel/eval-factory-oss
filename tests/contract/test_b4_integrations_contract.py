# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for Bucket 4 track 4A: GitHub and Jira integrations, an agent's repository, and filing a
ticket. Written from the frozen contract, not from the implementation. GitHub and Jira (Cloud and Data Center) are real
HTTP servers on this machine; nothing here reaches the internet.

The contract names routes and behaviour but not the JSON of a request or an answer. So a request body is filled from
the field names the app's own OpenAPI publishes for the route (`body_for`), and an answer is searched for the values it
must hold, whatever its keys are. ALIASES below is the only place that guesses names."""
import asyncio
import base64
import hashlib
import inspect
import json
import re
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
import pytest
from app import netguard
from app.config import settings
from app.db import session_scope
from app.enums import Cause, IssueStatus, RepoSourceKind
from app.main import app
from app.models import CallLog, Credential, Issue, Metric, utcnow
from app.rca.types import RepoSnapshot
from app.security import decrypt_secret
from app.tracker_models import AgentRepository, TrackerLink
from app.trackers import TicketState, fingerprint, marker
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

GH_TOKEN = "github_pat_" + "QaContractToken0123456789" * 2
JIRA_API_TOKEN = "ATATT-qa-cloud-api-token-7f3c9d2e51"
JIRA_PAT = "qa-datacenter-personal-access-token-4b8a1c"
JIRA_EMAIL = "jira.bot@example.test"
REPO = "acme/voice-agent"
COMMIT = "c0ffee" + "1" * 34
TREE = "7ee5" + "2" * 36
CLAIM = "ZEPHYRCLAIM the agent promises a refund it never books"
QUOTE = "I have booked your refund, it arrives tomorrow."


# local stub servers

class Stub:
    """An HTTP server on loopback that writes down every request and answers from `answer`."""

    def __init__(self):
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _serve(self):
                url = urlsplit(self.path)
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw.decode(errors="replace")
                asked = {"method": self.command, "path": unquote(url.path), "query": parse_qs(url.query),
                         "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body}
                stub.seen.append(asked)
                status, answer = stub.answer(asked)
                if isinstance(answer, bytes):
                    data, kind = answer, "application/octet-stream"
                else:
                    data, kind = (b"" if answer is None else json.dumps(answer).encode()), "application/json"
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                for name, value in stub.reply_headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PUT = do_DELETE = _serve

        self.seen: list[dict] = []
        self.reply_headers: dict[str, str] = {}
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def asked(self, method: str, pattern: str) -> list[dict]:
        return [r for r in self.seen if r["method"] == method and re.fullmatch(pattern, r["path"])]

    def answer(self, asked):
        raise NotImplementedError


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class GitHubStub(Stub):
    def __init__(self):
        super().__init__()
        self.token = GH_TOKEN
        self.tree_truncated = False
        self.repositories = [{"full_name": REPO, "name": "voice-agent", "owner": {"login": "acme"}, "default_branch": "main", "private": True}]
        self.files: dict[str, bytes] = {"app/main.py": b"def handle_call():\n    return 'hello'\n"}
        self._by_sha: tuple[dict, dict[str, bytes]] = ({}, {})

    def blob(self, sha: str) -> bytes | None:
        files, known = self._by_sha
        if files is not self.files:
            files, known = self._by_sha = (self.files, {blob_sha(d): d for d in self.files.values()})
        return known.get(sha)

    def answer(self, asked):
        path, accept = asked["path"], asked["headers"].get("accept", "")
        if asked["headers"].get("authorization") not in (f"Bearer {self.token}", f"token {self.token}"):
            return 401, {"message": "Bad credentials"}
        branches = [{"name": n, "commit": {"sha": COMMIT}} for n in ("main", "release")]
        if path == "/user/repos":
            return 200, self.repositories
        if path == "/installation/repositories":
            return 200, {"total_count": len(self.repositories), "repositories": self.repositories}
        base = f"/repos/{REPO}"
        if path == base:
            return 200, next(r for r in self.repositories if r["full_name"] == REPO)
        if path == f"{base}/branches":
            return 200, branches
        if path.startswith(f"{base}/branches/"):
            return 200, branches[0]
        if path.startswith(f"{base}/commits/"):
            if "sha" in accept:
                return 200, COMMIT.encode()
            return 200, {"sha": COMMIT, "commit": {"tree": {"sha": TREE}}}
        if path.startswith(f"{base}/git/ref"):
            return 200, {"ref": "refs/heads/main", "object": {"sha": COMMIT, "type": "commit"}}
        if path.startswith(f"{base}/git/commits/"):
            return 200, {"sha": COMMIT, "tree": {"sha": TREE}}
        if path.startswith(f"{base}/git/trees/"):
            entries = [{"path": p, "mode": "100644", "type": "blob", "sha": blob_sha(d), "size": len(d)} for p, d in sorted(self.files.items())]
            return 200, {"sha": TREE, "truncated": self.tree_truncated, "tree": entries}
        if path.startswith(f"{base}/git/blobs/"):
            wanted = path.rsplit("/", 1)[1]
            data = self.blob(wanted)
            if data is not None:
                if "raw" in accept:
                    return 200, data
                return 200, {"sha": wanted, "size": len(data), "encoding": "base64", "content": base64.encodebytes(data).decode()}
        return 404, {"message": "Not Found"}


class JiraStub(Stub):
    """Jira Cloud (`cloud`) or Data Center, each with only its own search and project routes."""

    def __init__(self, cloud: bool):
        super().__init__()
        self.cloud = cloud
        self.types_key = "issueTypes" if cloud else "values"
        self.boards_status = 200
        self.created: list[dict] = []
        self.existing: dict[str, str] = {}  # marker -> key, of a ticket Jira already has
        self.create_delay = 0.0
        self.lose_create_answer = False

    @property
    def authorization(self) -> str:
        if self.cloud:
            return "Basic " + base64.b64encode(f"{JIRA_EMAIL}:{JIRA_API_TOKEN}".encode()).decode()
        return f"Bearer {JIRA_PAT}"

    def answer(self, asked):
        method, path = asked["method"], asked["path"]
        if asked["headers"].get("authorization") != self.authorization:
            return 401, {"errorMessages": ["You are not authenticated."]}
        if path in ("/rest/api/2/myself", "/rest/api/3/myself"):
            return 200, {"accountId": "abc", "name": "bot", "displayName": "QA Bot", "emailAddress": JIRA_EMAIL}
        if path == "/rest/api/2/serverInfo":
            return 200, {"deploymentType": "Cloud" if self.cloud else "Server", "baseUrl": self.url, "version": "10.0.0"}
        project = {"id": "10000", "key": "SUP", "name": "Support Desk"}
        if path == "/rest/api/3/project/search" and self.cloud:
            return 200, {"values": [project], "isLast": True, "startAt": 0, "maxResults": 50, "total": 1}
        if path == "/rest/api/2/project" and not self.cloud:
            return 200, [project]
        if path == "/rest/api/2/issue/createmeta/SUP/issuetypes":
            types = [{"id": "10001", "name": "Bug", "subtask": False}]
            return 200, {self.types_key: types, "startAt": 0, "maxResults": 50, "total": 1, "isLast": True}
        if path == "/rest/agile/1.0/board":
            if self.boards_status != 200:
                return self.boards_status, {"errorMessages": ["no agile here"]}
            return 200, {"values": [{"id": 7, "name": "Support board", "type": "kanban"}], "isLast": True, "startAt": 0, "maxResults": 50, "total": 1}
        if path == ("/rest/api/3/search/jql" if self.cloud else "/rest/api/2/search"):
            jql = json.dumps([asked["query"], asked["body"]])
            found = [key for mark, key in self.existing.items() if mark in jql]
            found += [c["key"] for c in self.created if any(m in jql for m in re.findall(r"vb[0-9a-f]{24}", json.dumps(c["payload"])))]
            issues = [{"id": "1", "key": k, "fields": {"summary": "x", "status": {"name": "To Do"}}} for k in dict.fromkeys(found)]
            return 200, {"issues": issues, "total": len(issues), "startAt": 0, "maxResults": 50, "isLast": True}
        if method == "POST" and path == "/rest/api/2/issue":
            time.sleep(self.create_delay)
            key = f"SUP-{len(self.created) + 1}"
            self.created.append({"key": key, "payload": asked["body"]})
            if self.lose_create_answer:
                self.lose_create_answer = False
                return 502, {"errorMessages": ["the answer was lost"]}
            return 201, {"id": str(10100 + len(self.created)), "key": key, "self": f"{self.url}/rest/api/2/issue/{key}"}
        if method == "GET" and re.fullmatch(r"/rest/api/2/issue/[A-Z]+-\d+", path):
            return 200, {"key": path.rsplit("/", 1)[1], "fields": {"status": {"name": "To Do"}, "updated": "2026-12-27T00:00:00.000+0000"}}
        if method == "POST" and re.fullmatch(r"/rest/api/2/issue/[A-Z]+-\d+/comment", path):
            return 201, {"id": "1"}
        if method == "POST" and re.fullmatch(r"/rest/agile/1\.0/board/\d+/issue", path):
            return 204, None
        return 404, {"errorMessages": [f"no such route {path}"]}


# request bodies and answers

ALIASES = {
    "gh_token": ("token", "api_token", "access_token"),
    "jira_url": ("base_url", "url", "site_url", "server_url", "host", "site"),
    "jira_email": ("email", "user_email", "username"),
    "jira_api_token": ("api_token", "token"),
    "jira_pat": ("token", "pat", "personal_access_token", "bearer_token", "api_token"),
    "jira_deployment": ("deployment", "deployment_type", "type", "kind", "flavor", "auth_type", "mode"),
    "project_key": ("project_key", "project"),
    "issue_type_id": ("issue_type_id", "issuetype_id", "issue_type"),
    "board_id": ("board_id", "board"),
    "source": ("source", "kind"),
    "repository": ("repository", "repo", "full_name"),
    "branch": ("branch", "ref"),
    "path": ("path", "subpath", "folder"),
    "send_code": ("send_code",),
}


def _shape(path: str) -> str:
    return re.sub(r"\{[^}]*\}", "{}", path)


def require_route(method: str, path: str) -> dict:
    """The route's OpenAPI operation. A test that expects a refusal calls this first: a route that does not exist
    answers 404 too, and must not pass for one that refuses."""
    for template, operations in app.openapi()["paths"].items():
        if _shape(template) == _shape(path) and method.lower() in operations:
            return operations[method.lower()]
    pytest.fail(f"contract route is not served: {method} {path}")


def _variants(schema: dict, spec: dict) -> list[dict]:
    if ref := schema.get("$ref"):
        return _variants(spec["components"]["schemas"][ref.rsplit("/", 1)[1]], spec)
    if union := schema.get("oneOf") or schema.get("anyOf"):
        return [v for member in union if member.get("type") != "null" for v in _variants(member, spec)]
    return [schema]


def _resolved(schema: dict, spec: dict) -> dict:
    found = _variants(schema, spec)
    return found[0] if found else schema


def _deployment(schema: dict, cloud: bool) -> str:
    offered = schema.get("enum") or ([schema["const"]] if "const" in schema else [])
    wanted = r"cloud" if cloud else r"data|center|server|^dc$"
    for value in offered:
        if re.search(wanted, str(value), re.I):
            return value
    return "cloud" if cloud else "data_center"


def body_for(method: str, path: str, values: dict, *, cloud: bool | None = None) -> dict:
    """A JSON body for the route: each value under the name the route's schema gives it."""
    op = require_route(method, path)
    spec = app.openapi()
    schema = op["requestBody"]["content"]["application/json"]["schema"]
    best, missing_of_best = None, None
    for variant in _variants(schema, spec):
        props = variant.get("properties", {})
        body = {}
        for meaning, value in values.items():
            name = next((n for n in ALIASES[meaning] if n in props and n not in body), None)
            if name is not None:
                body[name] = value
        if cloud is not None:
            name = next((n for n in ALIASES["jira_deployment"] if n in props and n not in body), None)
            if name is not None:
                prop = _resolved(props[name], spec)
                wanted = _deployment(prop, cloud)
                if "const" not in prop or prop["const"] == wanted:
                    body[name] = wanted
                else:
                    continue  # the other deployment's variant
        missing = [n for n in variant.get("required", []) if n not in body]
        if best is None or (len(missing), -len(body)) < (len(missing_of_best), -len(best)):
            best, missing_of_best = body, missing
    assert best is not None and not missing_of_best, f"{method} {path} requires fields these tests cannot name: {missing_of_best}"
    return best


def leaves(value) -> list[str]:
    if isinstance(value, dict):
        return [s for v in value.values() for s in leaves(v)]
    if isinstance(value, list):
        return [s for v in value for s in leaves(v)]
    return [] if value is None or isinstance(value, bool) else [str(value)]


def no_items(value) -> bool:
    if isinstance(value, list):
        return not value
    if isinstance(value, dict):
        return all(no_items(v) for v in value.values() if isinstance(v, (list, dict)))
    return True


def refused(answer) -> None:
    assert 400 <= answer.status_code < 500, f"expected a refusal, got {answer.status_code}: {answer.text}"


@pytest.fixture(autouse=True)
def _loopback_only(monkeypatch):
    """No name outside this machine resolves, so a client that ignores a stub's address cannot reach the internet."""
    real = socket.getaddrinfo

    def getaddrinfo(host, *args, **kw):
        if host not in (None, "localhost", "127.0.0.1", "::1", b"localhost", b"127.0.0.1"):
            raise socket.gaierror(f"these tests do not look up {host!r}")
        return real(host, *args, **kw)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


# the app

@pytest.fixture(scope="module")
def web():
    with TestClient(app) as c:
        yield c


class Member:
    """An admin of a project of their own, and a viewer of the same project."""

    def __init__(self, web):
        org = f"b4-{secrets.token_hex(4)}"
        self.web, self.email, self.name = web, f"asha-{org}@example.test", "Asha Contract"
        self.admin = sign_in(None, org, email=self.email, name=self.name)
        self.project_id = self.get("/api/v1/auth/me").json()["project"]["id"]
        self.viewer = sign_in(None, org, role="viewer")
        assert self.web.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}, headers=self.admin).status_code == 200

    def request(self, method, url, *, viewer=False, **kw):
        return self.web.request(method, url, headers=self.viewer if viewer else self.admin, **kw)

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def post(self, url, **kw):
        return self.request("POST", url, **kw)

    def put(self, url, **kw):
        return self.request("PUT", url, **kw)

    def delete(self, url, **kw):
        return self.request("DELETE", url, **kw)


@pytest.fixture()
def me(web):
    return Member(web)


@pytest.fixture()
def github(monkeypatch):
    stub = GitHubStub()
    monkeypatch.setattr(settings, "github_api_base", stub.url)
    yield stub
    stub.close()


@pytest.fixture()
def jira_server():
    made = []

    def start(cloud: bool = True) -> JiraStub:
        made.append(JiraStub(cloud))
        return made[-1]

    yield start
    for stub in made:
        stub.close()


GH = "/api/v1/integrations/github"
JIRA = "/api/v1/integrations/jira"


def github_body(method: str, path: str, token: str = GH_TOKEN) -> dict:
    return body_for(method, path, {"gh_token": token})


def jira_body(method: str, path: str, stub: JiraStub) -> dict:
    secret = {"jira_email": JIRA_EMAIL, "jira_api_token": JIRA_API_TOKEN} if stub.cloud else {"jira_pat": JIRA_PAT}
    return body_for(method, path, {"jira_url": stub.url, **secret}, cloud=stub.cloud)


def connect_github(me: Member):
    answer = me.put(GH, json=github_body("PUT", GH))
    assert answer.status_code == 200, answer.text
    return answer


def connect_jira(me: Member, stub: JiraStub):
    answer = me.put(JIRA, json=jira_body("PUT", JIRA, stub))
    assert answer.status_code == 200, answer.text
    return answer


def stored(project_id: int, provider: str) -> list[tuple[str, str, str]]:
    with session_scope() as db:
        rows = db.scalars(select(Credential).where(Credential.project_id == project_id, Credential.provider == provider)).all()
        return [(r.secret_enc, r.hint, json.dumps(r.meta)) for r in rows]


# 1. the GitHub client and RepoSource

def run(value):
    return asyncio.run(value) if inspect.isawaitable(value) else value


def github_client(*args, **kw):
    from app.github_sync.client import GitHubClient

    return GitHubClient(*args, **kw)


def test_github_client_reads_the_api_base_setting(github):
    check = run(github_client(GH_TOKEN, api_base=github.url).check())
    assert check.repository == REPO
    github.seen.clear()
    assert run(github_client(GH_TOKEN).check()).repository == REPO
    assert github.seen, "settings.github_api_base was not used"


@pytest.mark.parametrize("env", ["production", "selfhost"])
def test_a_hardened_server_calls_only_the_real_github(monkeypatch, github, env):
    asked: list[str] = []

    async def netguard_request(method, url, **kw):
        asked.append(str(url))
        raise httpx.ConnectError("no network in tests")

    async def send(self, request, **kw):
        asked.append(f"{request.url.scheme}://{request.headers.get('host')}{request.url.path}")
        raise httpx.ConnectError("no network in tests")

    def send_sync(self, request, **kw):
        asked.append(f"{request.url.scheme}://{request.headers.get('host')}{request.url.path}")
        raise httpx.ConnectError("no network in tests")

    from app.github_sync.client import GitHubError

    monkeypatch.setattr(netguard, "request", netguard_request)
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr(httpx.Client, "send", send_sync)
    monkeypatch.setattr(settings, "env", env)
    with pytest.raises(GitHubError):
        run(github_client(GH_TOKEN, api_base=github.url).check())
    assert asked and all(url.startswith("https://api.github.com/") for url in asked), asked
    assert not github.seen


def _text(blob) -> str | None:
    for attribute in ("content", "text"):
        if hasattr(blob, attribute):
            blob = getattr(blob, attribute)
    return blob.decode() if isinstance(blob, bytes) else blob


def test_tree_is_read_at_the_commit_and_blob_gives_only_text(github):
    text = "def refund():\n    return 'né ₹'\n".encode()
    binary = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\xff\xfe"
    huge = b"x = 1  # padding padding padding\n" * 400_000  # about 13 MB
    github.files = {"a.py": text, "logo.png": binary, "huge.py": huge}
    client = github_client(GH_TOKEN, api_base=github.url)
    tree = run(client.tree(REPO, COMMIT))
    listed = json.dumps(tree, default=lambda o: getattr(o, "__dict__", None) or [getattr(o, s) for s in getattr(o, "__slots__", ())] or str(o))
    assert "a.py" in listed
    assert all(r["path"].rsplit("/", 1)[1] in (COMMIT, TREE) for r in github.asked("GET", rf"/repos/{REPO}/git/trees/.+"))
    assert _text(run(client.blob(REPO, blob_sha(text)))) == text.decode()
    from app.github_sync.client import GitHubError

    for skipped in (binary, huge):
        try:
            got = _text(run(client.blob(REPO, blob_sha(skipped))))
        except GitHubError:
            continue
        assert not got, f"a binary or oversized blob came back as {len(got)} characters of text"


def repo_source(token: str = GH_TOKEN, repository: str = REPO, branch: str = "main", path: str = ""):
    """GitHubRepoSource with whatever of these its constructor takes."""
    from app.github_sync.source import GitHubRepoSource

    params = inspect.signature(GitHubRepoSource).parameters
    assert params, "GitHubRepoSource takes no arguments: it cannot know which repository to read"
    offered = {"token": token, "repository": repository, "repo": repository, "full_name": repository, "branch": branch, "ref": branch,
               "path": path, "subpath": path}
    kwargs = {name: value for name, value in offered.items() if name in params}
    for name in ("client", "github", "gh"):
        if name in params:
            kwargs[name] = github_client(token)
    for name in ("config", "agent_repository", "agent_repo", "row"):
        if name in params:
            kwargs[name] = AgentRepository(source=RepoSourceKind.GITHUB, repository=repository, branch=branch, path=path, send_code=True)
    unknown = [n for n, p in params.items() if n not in kwargs and p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    assert not unknown, f"GitHubRepoSource requires arguments these tests cannot name: {unknown}"
    return GitHubRepoSource(**kwargs)


def test_snapshot_is_synchronous_pinned_to_a_commit_and_leaves_out_secrets_vendor_and_binaries(github):
    secret = b"SECRET_KEY=do-not-read-me\n"
    left_out = {
        ".git/config": b"[core]\n", "node_modules/left-pad/index.js": b"module.exports = 1\n", ".venv/lib/site.py": b"x = 1\n",
        ".env": secret, ".env.production": secret, "config/.env.local": secret, "certs/server.pem": secret, "certs/server.key": secret,
        ".ssh/id_rsa": secret, "vendor/lib/thing.go": b"package lib\n", "assets/logo.png": b"\x89PNG\r\n\x1a\n\x00\x00\xff",
    }
    github.files = {"app/main.py": b"def handle_call():\n    return 1\n", "app/tools.py": b"def refund():\n    pass\n", **left_out}
    snapshot = repo_source().snapshot()
    assert isinstance(snapshot, RepoSnapshot)
    assert snapshot.commit_sha == COMMIT
    assert (snapshot.source, snapshot.repository, snapshot.branch, snapshot.truncated) == (RepoSourceKind.GITHUB, REPO, "main", False)
    assert {f.path for f in snapshot.files} == {"app/main.py", "app/tools.py"}
    assert {f.content for f in snapshot.files} == {"def handle_call():\n    return 1\n", "def refund():\n    pass\n"}
    read = {r["path"].rsplit("/", 1)[1] for r in github.asked("GET", rf"/repos/{REPO}/git/blobs/.+")}
    assert blob_sha(secret) not in read, "a secrets file was downloaded"


def test_snapshot_of_a_tree_github_cut_short_says_truncated(github):
    github.tree_truncated = True
    assert repo_source().snapshot().truncated is True


def test_snapshot_caps_its_size_and_keeps_the_hinted_file(github):
    github.files = {f"pkg/module_{n:04d}.py": (f"# module {n}\n" + "value = 'abcdefghij'\n" * 400).encode() for n in range(1500)}  # 12 MB
    github.files["zzz_last/refund_policy.py"] = b"def refund_policy():\n    return 30\n"
    snapshot = repo_source().snapshot(hints=("refund",))
    assert snapshot.truncated is True
    assert len(snapshot.files) < len(github.files)
    assert "zzz_last/refund_policy.py" in {f.path for f in snapshot.files}


# 2 and 3. integrations

def test_github_test_save_and_disconnect(me, github):
    before = me.get("/api/v1/integrations")
    assert before.status_code == 200, before.text
    tested = me.post(f"{GH}/test", json=github_body("POST", f"{GH}/test"))
    assert tested.status_code == 200, tested.text
    assert tested.json().get("ok", True) is True
    assert GH_TOKEN not in tested.text
    assert github.seen and not stored(me.project_id, "github"), "testing a token must not save it"

    saved = connect_github(me)
    assert GH_TOKEN not in saved.text
    [(secret_enc, hint, meta)] = stored(me.project_id, "github")
    assert GH_TOKEN not in secret_enc + hint + meta
    assert GH_TOKEN in decrypt_secret(secret_enc)
    for viewer in (False, True):
        listed = me.get("/api/v1/integrations", viewer=viewer)
        assert listed.status_code == 200, listed.text
        assert GH_TOKEN not in listed.text and secret_enc not in listed.text
        assert listed.json() != before.json(), "the answer does not say that GitHub is connected"
    assert GH_TOKEN not in me.get("/api/v1/credentials").text

    gone = me.delete(GH)
    assert gone.status_code == 200, gone.text
    assert not stored(me.project_id, "github")


def test_saving_github_again_replaces_the_token(me, github):
    connect_github(me)
    github.token = newer = "github_pat_" + "ReplacementToken987654321" * 2
    assert me.put(GH, json=github_body("PUT", GH, newer)).status_code == 200
    [(secret_enc, _, _)] = stored(me.project_id, "github")
    assert newer in decrypt_secret(secret_enc)


def test_github_test_of_a_rejected_token_does_not_succeed_or_echo_it(me, github):
    wrong = "github_pat_" + "RevokedToken000000000000" * 2
    answer = me.post(f"{GH}/test", json=github_body("POST", f"{GH}/test", wrong))
    assert_github_test_refused(answer)
    assert wrong not in answer.text


def assert_github_test_refused(answer) -> None:
    assert answer.status_code == 200, f"{answer.status_code}: {answer.text}"
    said = answer.json()
    assert said["detail"]
    assert {k: said.get(k) for k in ("ok", "account", "repositories", "truncated")} == {
        "ok": False, "account": "", "repositories": [], "truncated": False}, answer.text


def repo_row(name: str, default_branch: str = "main", private: bool = False) -> dict:
    return {"full_name": name, "name": name.split("/")[1], "owner": {"login": name.split("/")[0]},
            "default_branch": default_branch, "private": private}


@pytest.mark.parametrize("more", [False, True], ids=["one-page", "link-next"])
def test_github_test_returns_the_readable_repositories_without_more_calls(me, github, more):
    # GitHub's order; the first private one is the repository whose branches are read
    github.repositories = [repo_row("Zeta/site", "trunk"), repo_row(REPO, private=True), repo_row("acme/Beta", "develop"),
                           repo_row("beta-org/Tools", private=True), repo_row("acme/alpha")]
    if more:
        github.reply_headers = {"Link": f'<{github.url}/user/repos?page=2>; rel="next"'}
    answer = me.post(f"{GH}/test", json=github_body("POST", f"{GH}/test"))
    assert answer.status_code == 200, answer.text
    said = answer.json()
    assert said["ok"] is True
    assert said["repositories"] == [
        {"name": "acme/alpha", "default_branch": "main", "private": False},
        {"name": "acme/Beta", "default_branch": "develop", "private": False},
        {"name": REPO, "default_branch": "main", "private": True},
        {"name": "beta-org/Tools", "default_branch": "main", "private": True},
        {"name": "Zeta/site", "default_branch": "trunk", "private": False},
    ]
    assert said["truncated"] is more
    assert GH_TOKEN not in answer.text
    assert [r["path"] for r in github.seen] == ["/user/repos", f"/repos/{REPO}/branches"]
    assert github.seen[0]["query"]["page"] == ["1"]


@pytest.mark.parametrize("cloud", [True, False], ids=["cloud", "datacenter"])
def test_jira_test_save_and_disconnect(me, jira_server, cloud):
    stub = jira_server(cloud)
    secret = JIRA_API_TOKEN if cloud else JIRA_PAT
    tested = me.post(f"{JIRA}/test", json=jira_body("POST", f"{JIRA}/test", stub))
    assert tested.status_code == 200, tested.text
    assert tested.json().get("ok", True) is True
    assert stub.seen and all(r["headers"]["authorization"] == stub.authorization for r in stub.seen)
    assert not stored(me.project_id, "jira"), "testing a connection must not save it"

    saved = connect_jira(me, stub)
    assert secret not in tested.text + saved.text
    [(secret_enc, hint, meta)] = stored(me.project_id, "jira")
    assert secret not in secret_enc + hint + meta
    assert secret in decrypt_secret(secret_enc)
    for viewer in (False, True):
        listed = me.get("/api/v1/integrations", viewer=viewer)
        assert listed.status_code == 200, listed.text
        assert secret not in listed.text and secret_enc not in listed.text
        assert stub.authorization.split()[1] not in listed.text

    assert me.delete(JIRA).status_code == 200
    assert not stored(me.project_id, "jira")


def test_jira_test_with_a_wrong_secret_does_not_succeed_or_echo_it(me, jira_server):
    stub = jira_server(True)
    wrong = "ATATT-wrong-token-0000000000"
    body = body_for("POST", f"{JIRA}/test", {"jira_url": stub.url, "jira_email": JIRA_EMAIL, "jira_api_token": wrong}, cloud=True)
    answer = me.post(f"{JIRA}/test", json=body)
    assert answer.status_code < 500, answer.text
    assert answer.status_code >= 400 or answer.json().get("ok") is False, answer.text
    assert wrong not in answer.text


ADMIN_ONLY = [
    ("POST", f"{GH}/test"), ("PUT", GH), ("DELETE", GH), ("POST", f"{JIRA}/test"), ("PUT", JIRA), ("DELETE", JIRA),
    ("GET", f"{GH}/repos"), ("GET", f"{GH}/repos/acme/voice-agent/branches"), ("GET", "/api/v1/integrations/local/repos"),
    ("GET", f"{JIRA}/projects"), ("GET", f"{JIRA}/projects/SUP/issue-types"), ("GET", f"{JIRA}/projects/SUP/boards"),
]


def _template(path: str) -> str:
    return path.replace("/repos/acme/voice-agent/", "/repos/{owner}/{repo}/").replace("/projects/SUP/", "/projects/{key}/")


@pytest.mark.parametrize("method,path", ADMIN_ONLY, ids=[f"{m} {p}" for m, p in ADMIN_ONLY])
def test_only_an_admin_may(me, github, method, path):
    require_route(method, _template(path))
    answer = me.request(method, path, viewer=True, json={"token": GH_TOKEN} if method in ("POST", "PUT") else None)
    assert answer.status_code == 403, f"{answer.status_code}: {answer.text}"
    assert GH_TOKEN not in answer.text
    assert not github.seen


BROKEN = {
    "token-is-a-list": lambda t: {"token": [t], "api_token": [t]},
    "token-is-an-object": lambda t: {"token": {"value": t}, "api_token": {"value": t}},
    "only-a-wrong-name": lambda t: {"tokne": t},
    "body-is-a-list": lambda t: [t],
    "body-is-a-string": lambda t: t,
    "other-field-invalid": lambda t: {"token": t, "api_token": t, "base_url": 5, "email": ["x"], "deployment": 7},
}


@pytest.mark.parametrize("path", [GH, JIRA, f"{GH}/test", f"{JIRA}/test"])
@pytest.mark.parametrize("broken", list(BROKEN))
def test_a_refused_body_never_echoes_the_token(me, github, path, broken):
    method = "POST" if path.endswith("/test") else "PUT"
    require_route(method, path)
    token = "github_pat_" + "MustNeverBeEchoed1234567" * 2
    answer = me.request(method, path, json=BROKEN[broken](token))
    assert answer.status_code < 500, answer.text
    assert token not in answer.text


USER_TOKENS = {"classic": "ghp_" + "A1b2C3d4" * 5, "oauth": "gho_" + "E5f6G7h8" * 5}


@pytest.mark.parametrize("token", USER_TOKENS.values(), ids=USER_TOKENS.keys())
def test_a_classic_or_oauth_github_token_is_tested_saved_and_lists_repositories(me, github, token):
    github.token = token
    tested = me.post(f"{GH}/test", json=github_body("POST", f"{GH}/test", token))
    assert tested.status_code == 200, tested.text
    assert tested.json().get("ok", True) is True
    assert tested.json()["repositories"] == [{"name": REPO, "default_branch": "main", "private": True}]
    assert tested.json()["truncated"] is False
    assert not stored(me.project_id, "github"), "testing a token must not save it"

    saved = me.put(GH, json=github_body("PUT", GH, token))
    assert saved.status_code == 200, saved.text
    [(secret_enc, hint, meta)] = stored(me.project_id, "github")
    assert token not in secret_enc + hint + meta
    assert decrypt_secret(secret_enc) == token

    repos = me.get(f"{GH}/repos")
    assert repos.status_code == 200, repos.text
    assert REPO in leaves(repos.json())
    listed = me.get("/api/v1/integrations")
    assert listed.status_code == 200, listed.text
    assert token not in tested.text + saved.text + repos.text + listed.text

    asked = github.asked("GET", "/user/repos")
    assert asked and not github.asked("GET", "/installation/repositories")
    assert all(r["query"]["sort"] == ["full_name"] and r["query"]["direction"] == ["asc"] for r in asked)
    assert all(r["method"] == "GET" and r["headers"]["authorization"] == f"Bearer {token}" for r in github.seen)


_BODY = "Q9w8E7r6" * 5
# id: (what is sent, the secret part that no answer may hold)
MALFORMED_TOKENS = {
    "empty": ("", ""),
    "whitespace-only": (" \t\r\n ", ""),
    "prefix-only": ("ghp_", "ghp_"),
    "nineteen-characters": ("gho_" + "a1B2c3D4e5F6g7H", "a1B2c3D4e5F6g7H"),
    "too-long": ("gho_" + _BODY * 50, _BODY),
    "internal-space": ("gho_" + _BODY + " " + _BODY, _BODY),
    "bearer-header": ("Bearer " + "gho_" + _BODY, _BODY),
    "url": ("https://github.com/org/repo", "github.com/org/repo"),
    "crlf-injection": ("gho_" + _BODY + "\r\nX-Evil: 1", _BODY),
    "control-character": ("gho_" + _BODY + "\x00" + _BODY, _BODY),
    "non-ascii": ("gho_" + _BODY + "\u00e9", _BODY),
    "short-fine-grained": ("github_pat_" + "short", "github_pat_short"),
    "short-installation": ("ghs_" + "short", "ghs_short"),
    # long enough to pass as a user token, so only the prefix rules these out
    "malformed-fine-grained": ("github_pat_" + "Zx81" * 5 + ".dot", "Zx81" * 5),
    "malformed-installation": ("ghs_" + "Zx81Zx81Zx81Zx81Zx8", "Zx81Zx81Zx81Zx81Zx8"),
}


@pytest.mark.parametrize("method,path", [("POST", f"{GH}/test"), ("PUT", GH)], ids=["test", "save"])
@pytest.mark.parametrize("token,secret", MALFORMED_TOKENS.values(), ids=MALFORMED_TOKENS.keys())
def test_a_malformed_github_token_is_refused_before_github_is_called(me, github, method, path, token, secret):
    github.token = token  # GitHub would accept it, so the refusal is the app's own
    answer = me.request(method, path, json=github_body(method, path, token))
    if method == "POST" and token.strip():  # /test reports a refused token in its answer
        assert_github_test_refused(answer)
    else:  # an empty one is no token at all: 422 on both routes
        assert answer.status_code == 422, f"{answer.status_code}: {answer.text}"
    if secret:
        assert secret not in answer.text
    assert not github.seen
    assert not stored(me.project_id, "github")


def test_a_refused_jira_address_never_echoes_the_token(me):
    body = body_for("PUT", JIRA, {"jira_url": "not a url", "jira_email": JIRA_EMAIL, "jira_api_token": JIRA_API_TOKEN}, cloud=True)
    answer = me.put(JIRA, json=body)
    refused(answer)
    assert JIRA_API_TOKEN not in answer.text
    assert not stored(me.project_id, "jira")


def test_github_repositories_and_branches(me, github):
    connect_github(me)
    repos = me.get(f"{GH}/repos")
    assert repos.status_code == 200, repos.text
    assert REPO in leaves(repos.json())
    branches = me.get(f"{GH}/repos/{REPO}/branches")
    assert branches.status_code == 200, branches.text
    assert {"main", "release"} <= set(leaves(branches.json()))


@pytest.mark.parametrize("path", [f"{GH}/repos", f"{JIRA}/projects"])
def test_reading_from_something_not_connected_is_a_refusal(me, github, path):
    require_route("GET", path)
    refused(me.get(path))
    assert not github.seen


def test_local_repositories_are_the_projects_own_safe_directories(me, monkeypatch, tmp_path):
    root, outside = tmp_path / "repos", tmp_path / "outside"
    mine = root / str(me.project_id)
    for folder in (mine / "alpha", mine / "beta", root / str(me.project_id + 1000) / "other-tenant", outside / "loot"):
        folder.mkdir(parents=True)
    (mine / "notes.txt").write_text("not a repository")
    (mine / "escape").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(settings, "rca_local_repos_dir", str(root))
    answer = me.get("/api/v1/integrations/local/repos")
    assert answer.status_code == 200, answer.text
    names = leaves(answer.json())
    assert {"alpha", "beta"} <= set(names)
    for hidden in ("escape", "notes.txt", "other-tenant", "loot"):
        assert not any(n == hidden or n.endswith(f"/{hidden}") for n in names), f"{hidden} is listed"

    monkeypatch.setattr(settings, "rca_local_repos_dir", "")
    answer = me.get("/api/v1/integrations/local/repos")
    assert answer.status_code == 200, answer.text
    assert no_items(answer.json())


@pytest.mark.parametrize("cloud", [True, False], ids=["cloud", "datacenter"])
def test_jira_projects_issue_types_and_boards(me, jira_server, cloud):
    stub = jira_server(cloud)
    connect_jira(me, stub)
    stub.seen.clear()
    projects = me.get(f"{JIRA}/projects")
    assert projects.status_code == 200, projects.text
    assert {"SUP", "Support Desk"} <= set(leaves(projects.json()))
    assert stub.asked("GET", "/rest/api/3/project/search" if cloud else "/rest/api/2/project")
    types = me.get(f"{JIRA}/projects/SUP/issue-types")
    assert types.status_code == 200, types.text
    assert {"10001", "Bug"} <= set(leaves(types.json()))
    boards = me.get(f"{JIRA}/projects/SUP/boards")
    assert boards.status_code == 200, boards.text
    assert {"7", "Support board"} <= set(leaves(boards.json()))
    [asked] = stub.asked("GET", "/rest/agile/1.0/board")
    assert asked["query"]["projectKeyOrId"] == ["SUP"]
    assert all(r["headers"]["authorization"] == stub.authorization for r in stub.seen)


@pytest.mark.parametrize("key", ["issueTypes", "values"])
def test_issue_types_are_read_from_either_field(me, jira_server, key):
    stub = jira_server(True)
    stub.types_key = key
    connect_jira(me, stub)
    types = me.get(f"{JIRA}/projects/SUP/issue-types")
    assert types.status_code == 200, types.text
    assert {"10001", "Bug"} <= set(leaves(types.json()))


def test_a_jira_without_boards_has_an_empty_list(me, jira_server):
    stub = jira_server(False)
    stub.boards_status = 404
    connect_jira(me, stub)
    boards = me.get(f"{JIRA}/projects/SUP/boards")
    assert boards.status_code == 200, boards.text
    assert no_items(boards.json())


# an agent's repository

def make_agent(me: Member) -> int:
    answer = me.post("/api/v1/agents", json={"name": f"Refunds {secrets.token_hex(2)}", "provider": "vapi", "description": "Takes refund calls."})
    assert answer.status_code in (200, 201), answer.text
    return answer.json()["id"]


def repository_row(agent_id: int) -> dict | None:
    with session_scope() as db:
        row = db.get(AgentRepository, agent_id)
        return None if row is None else {c: getattr(row, c) for c in ("source", "repository", "branch", "path", "send_code", "project_id")}


def repository_url(agent_id: int) -> str:
    return f"/api/v1/agents/{agent_id}/repository"


def test_an_agents_repository_is_saved_without_sending_code_by_default(me, github):
    connect_github(me)
    url = repository_url(make_agent(me))
    agent_id = int(url.split("/")[4])
    empty = me.get(url)
    assert empty.status_code == 200, empty.text
    assert REPO not in empty.text

    template = "/api/v1/agents/{id}/repository"
    saved = me.put(url, json=body_for("PUT", template, {"source": "github", "repository": REPO, "branch": "main", "path": ""}))
    assert saved.status_code == 200, saved.text
    row = repository_row(agent_id)
    assert row == {"source": RepoSourceKind.GITHUB, "repository": REPO, "branch": "main", "path": "", "send_code": False, "project_id": me.project_id}
    read = me.get(url, viewer=True)
    assert read.status_code == 200, read.text
    assert {REPO, "main"} <= set(leaves(read.json()))

    on = me.put(url, json=body_for("PUT", template, {"source": "github", "repository": REPO, "branch": "release", "path": "src", "send_code": True}))
    assert on.status_code == 200, on.text
    assert repository_row(agent_id)["send_code"] is True
    assert (repository_row(agent_id)["branch"], repository_row(agent_id)["path"]) == ("release", "src")

    assert me.put(url, viewer=True, json=body_for("PUT", template, {"source": "github", "repository": REPO, "branch": "main"})).status_code == 403
    assert me.delete(url, viewer=True).status_code == 403
    assert repository_row(agent_id)["branch"] == "release"
    assert me.delete(url).status_code == 200
    assert repository_row(agent_id) is None


def test_another_projects_agent_has_no_repository_here(web, me, github):
    url = repository_url(make_agent(me))
    assert me.get(url).status_code == 200
    other = Member(web)
    body = body_for("PUT", "/api/v1/agents/{id}/repository", {"source": "github", "repository": REPO, "branch": "main"})
    for answer in (other.get(url), other.put(url, json=body), other.delete(url)):
        assert answer.status_code == 404, f"{answer.status_code}: {answer.text}"
    assert repository_row(int(url.split("/")[4])) is None


def test_a_local_repository_cannot_leave_the_projects_directory(me, monkeypatch, tmp_path):
    root, outside = tmp_path / "repos", tmp_path / "outside"
    mine = root / str(me.project_id)
    (mine / "alpha").mkdir(parents=True)
    (root / str(me.project_id + 1000) / "secret").mkdir(parents=True)
    outside.mkdir()
    (mine / "escape").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(settings, "rca_local_repos_dir", str(root))
    agent_id = make_agent(me)
    url, template = repository_url(agent_id), "/api/v1/agents/{id}/repository"
    require_route("PUT", template)
    for name, path in [("..", ""), (f"../{me.project_id + 1000}/secret", ""), ("/etc", ""), ("escape", ""), ("alpha", "../.."), ("alpha", "/etc")]:
        answer = me.put(url, json=body_for("PUT", template, {"source": "local", "repository": name, "path": path}))
        refused(answer)
        assert repository_row(agent_id) is None, f"saved {name!r} {path!r}"
    answer = me.put(url, json=body_for("PUT", template, {"source": "local", "repository": "alpha"}))
    assert answer.status_code == 200, answer.text
    assert repository_row(agent_id)["source"] == RepoSourceKind.LOCAL


# filing a ticket

def make_issue(me: Member, agent_id: int, metric_id: int | None = None, *, rca: bool = True, cause: Cause = Cause.TOOL,
               title: str = CLAIM, slug: str = "", conversations: int = 2, quote: str = QUOTE, extra: dict | None = None) -> tuple[int, int]:
    """(issue id, metric id) of an open issue with `conversations` failing conversations."""
    with session_scope() as db:
        if metric_id is None:
            metric = Metric(project_id=me.project_id, agent_id=agent_id, name="Refund Booked", slug=f"m_{secrets.token_hex(4)}", type="llm_judge",
                            eval_type="binary", prompt="Was it booked?", pass_condition={"op": "==", "value": True})
            db.add(metric)
            db.flush()
            metric_id = metric.id
        calls = []
        for _ in range(conversations):
            call = CallLog(project_id=me.project_id, agent_id=agent_id, source="seed", external_id=f"b4-{secrets.token_hex(4)}", status="completed",
                           success=False, transcript=[{"role": "agent", "content": quote, "start_time": 1}], duration_s=5)
            db.add(call)
            db.flush()
            calls.append(call.id)
        found = None
        if rca:
            found = {"cause": cause.value, "runner_up": None, "reason": title, "evidence": quote, "evidence_verified": True,
                     "next_step": "Book the refund before saying so.", "results": [], "model": "mock",
                     "analysed_at": utcnow().isoformat(), "review": None, "past_reviews": [], **(extra or {})}
        issue = Issue(project_id=me.project_id, agent_id=agent_id, title=title[:200], cause=slug or f"cause_{secrets.token_hex(4)}",
                      metric_id=metric_id, metric_name="Refund Booked", status=IssueStatus.OPEN,
                      evidence=[{"call_id": c, "quote": quote, "span": "", "note": ""} for c in calls], root_cause=found)
        db.add(issue)
        db.flush()
        return issue.id, metric_id


def links(me: Member) -> list[dict]:
    fields = ("issue_id", "agent_id", "state", "external_key", "url", "created_by", "project_key", "issue_type_id", "board_id", "fingerprint")
    with session_scope() as db:
        return [{f: getattr(row, f) for f in fields} for row in db.scalars(select(TrackerLink).where(TrackerLink.project_id == me.project_id)).all()]


TICKET = "/api/v1/agents/{id}/issues/{iid}/ticket"


def ticket_url(agent_id: int, issue_id: int) -> str:
    return f"/api/v1/agents/{agent_id}/issues/{issue_id}/ticket"


def ticket_body(board: bool = False) -> dict:
    values = {"project_key": "SUP", "issue_type_id": "10001"}
    if board:
        values["board_id"] = 7
        schema = _variants(require_route("POST", TICKET)["requestBody"]["content"]["application/json"]["schema"], app.openapi())[0]
        prop = schema["properties"].get("board_id") or schema["properties"].get("board") or {}
        if _resolved(prop, app.openapi()).get("type") == "string":
            values["board_id"] = "7"
    return body_for("POST", TICKET, values)


class Filing:
    """A connected Jira and one issue with a root cause."""

    def __init__(self, me: Member, stub: JiraStub, **issue):
        connect_jira(me, stub)
        self.me, self.jira = me, stub
        self.agent_id = make_agent(me)
        self.issue_id, self.metric_id = make_issue(me, self.agent_id, **issue)
        self.url = ticket_url(self.agent_id, self.issue_id)
        stub.seen.clear()

    def file(self, **kw):
        return self.me.post(self.url, json=ticket_body(**kw))


WIKI = re.compile(r"(^|\n)h[1-6]\. |\{quote\}|\{code|\{noformat|(^|\n)bq\. ")


@pytest.mark.parametrize("cloud", [True, False], ids=["cloud", "datacenter"])
def test_filing_searches_for_the_marker_then_creates_once_in_wiki_markup(me, jira_server, cloud):
    filing = Filing(me, jira_server(cloud))
    stub = filing.jira
    answer = filing.file()
    assert answer.status_code in (200, 201), answer.text
    assert "SUP-1" in answer.text

    mark = marker(fingerprint(filing.agent_id, filing.metric_id, Cause.TOOL))
    search = "/rest/api/3/search/jql" if cloud else "/rest/api/2/search"
    paths = [r["path"] for r in stub.seen]
    assert search in paths and paths.index(search) < paths.index("/rest/api/2/issue"), paths
    assert any(mark in json.dumps([r["query"], r["body"]]) for r in stub.seen if r["path"] == search)
    assert len(stub.created) == 1
    fields = stub.created[0]["payload"]["fields"]
    assert fields["project"] in ({"key": "SUP"}, {"id": "10000"})
    assert fields["issuetype"] == {"id": "10001"}
    assert not any("board" in key.lower() or "sprint" in key.lower() for key in fields), fields.keys()
    assert not stub.asked("POST", r"/rest/agile/.+"), "no board was chosen"
    summary, description = fields["summary"], fields["description"]
    assert "\n" not in summary and 0 < len(summary) <= 255
    assert isinstance(description, str), "REST v2 takes wiki markup as a string"
    assert "ZEPHYRCLAIM" in summary + description
    assert mark in description
    assert WIKI.search(description), description
    assert "```" not in description and "**" not in description and "\n## " not in "\n" + description, description
    assert all(r["headers"]["authorization"] == stub.authorization for r in stub.seen)

    [link] = links(me)
    assert (link["state"], link["external_key"], link["issue_id"], link["agent_id"]) == (TicketState.FILED, "SUP-1", filing.issue_id, filing.agent_id)
    assert (link["project_key"], link["issue_type_id"], link["board_id"]) == ("SUP", "10001", None)
    assert link["fingerprint"] == fingerprint(filing.agent_id, filing.metric_id, Cause.TOOL)
    assert link["url"] and "SUP-1" in link["url"]
    assert link["created_by"] in (me.name, me.email), link["created_by"]
    read = me.get(filing.url)
    assert read.status_code == 200, read.text
    assert "SUP-1" in read.text and (me.name in read.text or me.email in read.text)
    assert JIRA_API_TOKEN not in read.text and JIRA_PAT not in read.text


def test_a_chosen_board_is_set_after_the_ticket_is_created(me, jira_server):
    filing = Filing(me, jira_server(True))
    answer = filing.file(board=True)
    assert answer.status_code in (200, 201), answer.text
    [move] = filing.jira.asked("POST", r"/rest/agile/1\.0/board/7/issue")
    assert move["body"] == {"issues": ["SUP-1"]}
    paths = [r["path"] for r in filing.jira.seen if r["method"] == "POST"]
    assert paths.index("/rest/api/2/issue") < paths.index("/rest/agile/1.0/board/7/issue")
    fields = filing.jira.created[0]["payload"]["fields"]
    assert not any("board" in key.lower() for key in fields), "the board is never part of the create request"
    assert str(links(me)[0]["board_id"]) == "7"


def test_filing_twice_creates_one_ticket(me, jira_server):
    filing = Filing(me, jira_server(True))
    assert filing.file().status_code in (200, 201)
    again = filing.file()
    assert again.status_code in (200, 201, 409), again.text
    assert len(filing.jira.created) == 1 and len(links(me)) == 1


def test_the_same_problem_on_another_issue_is_not_filed_again(me, jira_server):
    filing = Filing(me, jira_server(True))
    assert filing.file().status_code in (200, 201)
    second, _ = make_issue(me, filing.agent_id, filing.metric_id)
    answer = me.post(ticket_url(filing.agent_id, second), json=ticket_body())
    assert answer.status_code in (200, 201, 409), answer.text
    assert len(filing.jira.created) == 1 and len(links(me)) == 1


def test_a_ticket_jira_already_has_is_adopted(me, jira_server):
    filing = Filing(me, jira_server(False))
    filing.jira.existing[marker(fingerprint(filing.agent_id, filing.metric_id, Cause.TOOL))] = "SUP-42"
    answer = filing.file()
    assert answer.status_code in (200, 201), answer.text
    assert "SUP-42" in answer.text
    assert not filing.jira.created
    [link] = links(me)
    assert (link["state"], link["external_key"]) == (TicketState.FILED, "SUP-42")


def test_a_lost_create_answer_does_not_make_a_second_ticket(me, jira_server):
    filing = Filing(me, jira_server(True))
    filing.jira.lose_create_answer = True
    first = filing.file()
    assert first.status_code >= 400, first.text
    assert all(link["state"] != TicketState.FILED for link in links(me))
    second = filing.file()
    assert second.status_code in (200, 201), second.text
    assert len(filing.jira.created) == 1
    [link] = links(me)
    assert (link["state"], link["external_key"]) == (TicketState.FILED, "SUP-1")


def test_an_analysis_that_cites_code_can_be_filed(me, jira_server):
    citation = {"source": "code", "ref": "app/tools.py", "quote": "def refund():", "start_line": 1, "end_line": 1, "snippet": None, "verified": True}
    filing = Filing(me, jira_server(True), cause=Cause.CODE, extra={"category": "codebase", "citations": [citation], "repository": REPO})
    answer = filing.file()
    assert answer.status_code in (200, 201), answer.text
    assert len(filing.jira.created) == 1


def test_an_issue_without_a_root_cause_is_not_filed_or_exported(me, jira_server):
    filing = Filing(me, jira_server(True), rca=False)
    answer = filing.file()
    assert answer.status_code in (409, 422), answer.text
    require_route("GET", f"{TICKET}/export")
    assert me.get(f"{filing.url}/export").status_code in (409, 422)
    assert not filing.jira.created and not links(me)


def test_only_an_admin_files_and_only_in_their_project(web, me, jira_server):
    filing = Filing(me, jira_server(True))
    body = ticket_body()
    assert me.post(filing.url, viewer=True, json=body).status_code == 403
    other = Member(web)
    connect_jira(other, filing.jira)
    for answer in (other.get(filing.url), other.post(filing.url, json=body), other.get(f"{filing.url}/export")):
        assert answer.status_code == 404, f"{answer.status_code}: {answer.text}"
    assert not filing.jira.created and not links(me) and not links(other)


def test_without_jira_filing_is_refused_and_the_export_still_works(me):
    agent_id = make_agent(me)
    issue_id, metric_id = make_issue(me, agent_id)
    url = ticket_url(agent_id, issue_id)
    refused(me.post(url, json=ticket_body()))
    assert not links(me)
    exported = me.get(f"{url}/export")
    assert exported.status_code == 200, exported.text
    mark = marker(fingerprint(agent_id, metric_id, Cause.TOOL))
    assert mark in exported.text and "ZEPHYRCLAIM" in exported.text


def test_the_export_and_the_filed_ticket_are_masked(me, jira_server, monkeypatch):
    email, phone = "priya.sharma@example.test", "9876501234"
    said = f"Send it to {email} or call me on {phone}."
    filing = Filing(me, jira_server(True), title=f"{CLAIM} for {email} on {phone}", quote=said)
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "b4-contract-tag-key")
    monkeypatch.setattr(settings, "piimask_config", "")
    exported = me.get(f"{filing.url}/export")
    assert exported.status_code == 200, exported.text
    assert filing.file().status_code in (200, 201)
    for text in (exported.text, exported.text.replace("\\", ""), json.dumps(filing.jira.created[0]["payload"])):
        assert email not in text and phone not in text, text


# merging duplicate issues

def seed_link(me: Member, agent_id: int, issue_id: int, metric_id: int, cause: Cause, key: str) -> None:
    with session_scope() as db:
        db.add(TrackerLink(project_id=me.project_id, agent_id=agent_id, issue_id=issue_id, tracker="jira",
                           fingerprint=fingerprint(agent_id, metric_id, cause), state=TicketState.FILED, project_key="SUP",
                           issue_type_id="10001", external_key=key, url=f"https://jira.example.test/browse/{key}", created_by=me.name))


@pytest.mark.parametrize("survivor_has_one_too", [False, True], ids=["only-the-duplicate", "both"])
def test_merging_duplicate_issues_keeps_their_tickets_on_the_survivor(me, survivor_has_one_too):
    agent_id = make_agent(me)
    survivor, metric_id = make_issue(me, agent_id, conversations=3, cause=Cause.TOOL)
    duplicate, _ = make_issue(me, agent_id, metric_id, conversations=1, cause=Cause.KNOWLEDGE)
    seed_link(me, agent_id, duplicate, metric_id, Cause.KNOWLEDGE, "SUP-9")
    if survivor_has_one_too:
        seed_link(me, agent_id, survivor, metric_id, Cause.TOOL, "SUP-8")
    answer = me.post(f"/api/v1/agents/{agent_id}/loop/consolidate")
    assert answer.status_code == 200, answer.text
    assert answer.json()["merged"] == 1
    after = links(me)
    assert sorted(link["external_key"] for link in after) == (["SUP-8", "SUP-9"] if survivor_has_one_too else ["SUP-9"])
    assert {link["issue_id"] for link in after} == {survivor}
    if not survivor_has_one_too:
        read = me.get(ticket_url(agent_id, survivor))
        assert read.status_code == 200, read.text
        assert "SUP-9" in read.text


# Last in the file: a lock taken on the event loop would freeze the app for every test after it.
def test_two_people_filing_at_once_create_one_ticket(me, jira_server):
    filing = Filing(me, jira_server(True))
    filing.jira.create_delay = 0.5
    body = ticket_body()
    answers: list = []
    threads = [threading.Thread(target=lambda: answers.append(me.post(filing.url, json=body)), daemon=True) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert not any(t.is_alive() for t in threads), "filing at the same time never finished"
    assert len(answers) == 3 and any(a.status_code in (200, 201) for a in answers), [a.text for a in answers]
    assert all(a.status_code in (200, 201, 409) for a in answers), [(a.status_code, a.text) for a in answers]
    assert len(filing.jira.created) == 1 and len(links(me)) == 1
