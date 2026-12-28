# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""GitHub and Jira: the repository snapshot, the Jira client, the connections, an agent's repository and ticket filing.
Nothing reaches the network: netguard.request is replaced by a fake that answers for both services. The fake GitHub token
is put together at run time, because scripts/oss/forbidden.txt blocks strings shaped like real ones."""
import asyncio
import base64
import secrets

import httpx
import pytest
from app import issue_merge, netguard
from app.config import settings
from app.db import session_scope
from app.github_sync.client import GitHubClient
from app.github_sync.source import MAX_BYTES, GitHubRepoSource
from app.jira import wiki
from app.jira.client import JiraClient, JiraError
from app.main import app
from app.models import Agent, CallLog, Credential, Issue, Metric, Score, utcnow
from app.tracker_models import TrackerLink
from app.trackers import Evidence, Ticket, TicketState
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

GITHUB_TOKEN = "github_pat_" + "Qx9" * 10
JIRA_TOKEN = "jira-secret-" + "Zq7" * 8
SITE = "https://jira.example.com"
SHA = "0123456789abcdef0123456789abcdef01234567"


class Fake:
    """GitHub and Jira behind netguard.request. `issues` are the Jira tickets made so far."""

    def __init__(self):
        self.calls: list[tuple[str, str, dict]] = []
        self.files: dict[str, bytes] = {"agent/main.py": b"def quote_price():\n    return 1\n", "README.md": b"# Agent\n"}
        self.issues: list[str] = []
        self.found_by_marker = False
        self.fail_board = False
        self.no_boards = False

    async def __call__(self, method, url, *, headers=None, params=None, json=None, timeout=None, **extra):
        self.calls.append((method, url, {"headers": headers or {}, "params": params or {}, "json": json, "extra": extra}))
        if "/commits/" in url:
            return httpx.Response(200, content=SHA.encode())
        answer = self.github(url) if url.startswith("https://api.github.com") else self.jira(method, url)
        return httpx.Response(*answer[:1], json=answer[1]) if answer[1] is not None else httpx.Response(answer[0])

    def github(self, url):
        path = url.removeprefix("https://api.github.com")
        if path == "/user/repos":
            return 200, [{"full_name": "acme/agent", "default_branch": "main", "private": True}]
        if path.endswith("/branches"):
            return 200, [{"name": "main", "commit": {"sha": SHA}}]
        if "/git/trees/" in path:
            folders = {f.rsplit("/", 1)[0] for f in self.files if "/" in f}
            rows = [{"path": d, "type": "tree", "mode": "040000", "sha": SHA} for d in sorted(folders)]
            rows += [{"path": f, "type": "blob", "mode": "100644", "sha": f"{i:040x}", "size": len(data)} for i, (f, data) in enumerate(self.files.items())]
            return 200, {"tree": rows, "truncated": False}
        if "/git/blobs/" in path:
            data = list(self.files.values())[int(path.rsplit("/", 1)[1], 16)]
            return 200, {"encoding": "base64", "content": base64.encodebytes(data).decode(), "size": len(data)}
        raise AssertionError(path)

    def jira(self, method, url):
        path = url.removeprefix(SITE)
        if path == "/rest/api/2/myself":
            return 200, {"displayName": "Filer Bot"}
        if path == "/rest/api/3/project/search":
            return 200, {"values": [{"id": "10", "key": "VOICE", "name": "Voice"}], "isLast": True}
        if path == "/rest/api/2/project":
            return 200, [{"id": "11", "key": "DC", "name": "Data center"}]
        if path.endswith("/issuetypes"):
            rows = [{"id": "1", "name": "Bug", "subtask": False}, {"id": "2", "name": "Sub-task", "subtask": True}]
            return 200, {"issueTypes": rows, "total": 2}
        if path == "/rest/agile/1.0/board":
            return (404, {}) if self.no_boards else (200, {"values": [{"id": 5, "name": "Voice board"}], "isLast": True})
        if path in ("/rest/api/3/search/jql", "/rest/api/2/search"):
            return 200, {"issues": [{"key": "VOICE-99"}] if self.found_by_marker else []}
        if method == "POST" and path == "/rest/api/2/issue":
            self.issues.append(f"VOICE-{len(self.issues) + 1}")
            return 201, {"key": self.issues[-1]}
        if path.startswith("/rest/agile/1.0/board/"):
            return (400, {"errorMessages": ["The board has no backlog."]}) if self.fail_board else (204, None)
        if path.endswith("/comment"):
            return 201, {"id": "1"}
        raise AssertionError(path)

    def sent(self, method, suffix):
        return [c[2] for c in self.calls if c[0] == method and c[1].endswith(suffix)]


@pytest.fixture()
def fake(monkeypatch):
    fake = Fake()
    monkeypatch.setattr(netguard, "request", fake)
    return fake


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Integrations {secrets.token_hex(4)}", email="admin@example.test")
        yield c


# the repository snapshot


def test_the_snapshot_reads_one_commit_and_leaves_secrets_vendor_and_binary_out(fake):
    fake.files = {
        ".env": b"KEY=1", "config/.env.local": b"KEY=1", "keys/server.pem": b"x", "node_modules/a/index.js": b"x", ".venv/lib.py": b"x",
        "logo.png": b"x", "blob.dat": b"a\x00b", "src/util.py": b"u = 1\n", "src/pricing.py": b"p = 1\n", "notes.md": b"n",
    }
    snapshot = GitHubRepoSource(GitHubClient(GITHUB_TOKEN), "acme/agent", "main").snapshot(hints=["pricing"])
    assert snapshot.commit_sha == SHA and not snapshot.truncated
    assert [f.path for f in snapshot.files] == ["src/pricing.py", "src/util.py", "notes.md"]
    assert all("/search" not in url for _, url, _ in fake.calls)  # never the default branch's code search
    assert any(url.endswith(f"/git/trees/{SHA}") for _, url, _ in fake.calls)


def test_the_snapshot_stops_at_its_size_and_says_so_and_keeps_to_the_folder(fake):
    fake.files = {f"a/{n}.py": b"x" * 50_000 for n in range(4)} | {"b/other.py": b"y"}
    snapshot = GitHubRepoSource(GitHubClient(GITHUB_TOKEN), "acme/agent", "main", "a").snapshot()
    assert snapshot.truncated and [f.path for f in snapshot.files] == ["a/0.py", "a/1.py"]
    assert sum(len(f.content) for f in snapshot.files) <= MAX_BYTES and snapshot.subpath == "a"


@pytest.mark.parametrize(("env", "host"), [("", "http://127.0.0.1:9100"), ("production", "https://api.github.com"), ("selfhost", "https://api.github.com")])
def test_a_github_api_base_is_ignored_on_a_hardened_server(monkeypatch, fake, env, host):
    monkeypatch.setattr(settings, "env", env)
    monkeypatch.setattr(settings, "github_api_base", "http://127.0.0.1:9100")
    urls = []

    async def record(method, url, **kwargs):
        urls.append(url)
        return httpx.Response(200, json=[])

    monkeypatch.setattr(netguard, "request", record)
    for client in (GitHubClient(GITHUB_TOKEN), GitHubClient(GITHUB_TOKEN, api_base="http://127.0.0.1:9100")):
        asyncio.run(client.list_branches("acme/agent"))
    assert urls == [f"{host}/repos/acme/agent/branches"] * 2


# Jira


def test_cloud_signs_in_with_basic_and_data_center_with_bearer_and_both_insist_on_https_outside(fake):
    cloud = JiraClient(SITE + "/", "cloud", "bot@example.com", JIRA_TOKEN)
    dc = JiraClient(SITE, "datacenter", "", JIRA_TOKEN)
    assert [p.key for p in asyncio.run(cloud.projects())] == ["VOICE"]
    assert [p.key for p in asyncio.run(dc.projects())] == ["DC"]
    first, second = fake.calls
    assert first[2]["headers"]["Authorization"] == "Basic " + base64.b64encode(f"bot@example.com:{JIRA_TOKEN}".encode()).decode()
    assert second[2]["headers"]["Authorization"] == f"Bearer {JIRA_TOKEN}"
    assert first[2]["extra"] == second[2]["extra"] == {"https_unless_private": True}


def test_issue_types_without_subtasks_and_no_boards_is_an_empty_list(fake):
    jira = JiraClient(SITE, "cloud", "bot@example.com", JIRA_TOKEN)
    assert [t.name for t in asyncio.run(jira.issue_types("VOICE"))] == ["Bug"]
    fake.no_boards = True
    assert asyncio.run(jira.boards("VOICE")) == []


def test_a_refusal_never_repeats_the_token_and_keeps_no_request(monkeypatch):
    async def refuse(method, url, **kwargs):
        return httpx.Response(400, json={"errorMessages": [f"bad {JIRA_TOKEN}"], "errors": {"summary": "is required"}})

    monkeypatch.setattr(netguard, "request", refuse)
    with pytest.raises(JiraError) as caught:
        asyncio.run(JiraClient(SITE, "datacenter", "", JIRA_TOKEN).create_issue("VOICE", "1", "t", "d"))
    assert JIRA_TOKEN not in str(caught.value) and "summary: is required" in str(caught.value)
    assert caught.value.__context__ is None and caught.value.__cause__ is None


@pytest.mark.parametrize("path", ["/rest/api/3/../x", "VOICE/../../x", "a b"])
def test_a_project_key_that_is_no_key_is_refused_before_a_request(fake, path):
    with pytest.raises(JiraError):
        asyncio.run(JiraClient(SITE, "datacenter", "", JIRA_TOKEN).issue_types(path))
    assert fake.calls == []


def test_no_text_of_a_ticket_becomes_wiki_markup():
    ticket = Ticket(title="t", claim="h1. *bold* [~admin] {code} a\\b :)", facts_line="1 of 2", code_refs=(), not_shown=0,
                    evidence=(Evidence(7, "quote {noformat} {NoFormat} !http://x/a.png!"),), marker="vb" + "a" * 24, fingerprint="a" * 64)
    text = wiki.description(ticket)
    assert r"\*bold\* \[\~admin\] \{code\} a&#92;b \:)" in text
    assert text.count("{noformat}") == 2  # the block's own two: the quote cannot end it
    assert text.endswith("vb" + "a" * 24)


# connections


def jira_body(**more):
    return {"mode": "cloud", "base_url": SITE, "email": "bot@example.com", "token": JIRA_TOKEN, **more}


def test_tokens_are_stored_encrypted_and_never_answered(client, fake):
    saved = client.put("/api/v1/integrations/github", json={"token": GITHUB_TOKEN})
    assert saved.status_code == 200, saved.text
    assert saved.json()["github"]["account"] == "acme"
    saved = client.put("/api/v1/integrations/jira", json=jira_body(default_project_key="VOICE"))
    assert saved.status_code == 200, saved.text
    answer = client.get("/api/v1/integrations")
    assert GITHUB_TOKEN not in answer.text and JIRA_TOKEN not in answer.text
    assert answer.json()["jira"] == {"connected": True, "mode": "cloud", "base_url": SITE, "email": "bot@example.com", "hint": "jir…7Zq7",
                                     "account": "Filer Bot", "default_project_key": "VOICE", "default_issue_type_id": "",
                                     "default_board_id": ""}
    with session_scope() as db:
        assert all(JIRA_TOKEN not in c.secret_enc and GITHUB_TOKEN not in c.secret_enc for c in db.scalars(select(Credential)))
    assert client.delete("/api/v1/integrations/jira").json() == {"ok": True}
    assert client.get("/api/v1/integrations").json()["jira"]["connected"] is False


def test_testing_github_answers_the_repositories_the_token_can_read(client, fake):
    answer = client.post("/api/v1/integrations/github/test", json={"token": GITHUB_TOKEN}).json()
    assert answer["ok"] is True and answer["truncated"] is False
    assert answer["repositories"] == [{"name": "acme/agent", "default_branch": "main", "private": True}]
    assert len(fake.calls) == 2


def test_a_failed_github_test_answers_no_repositories(client, fake):
    answer = client.post("/api/v1/integrations/github/test", json={"token": "not a token"}).json()
    assert answer["ok"] is False and answer["repositories"] == [] and answer["truncated"] is False
    assert fake.calls == []


def test_a_saved_token_is_only_sent_where_it_was_saved_for(client, fake):
    assert client.put("/api/v1/integrations/jira", json=jira_body()).status_code == 200
    before = len(fake.calls)
    for change in ({"base_url": "https://elsewhere.example.com"}, {"email": "other@example.com"}, {"mode": "datacenter"}):
        refused = client.post("/api/v1/integrations/jira/test", json=jira_body(token="", **change))
        assert refused.status_code == 422, refused.text
    assert len(fake.calls) == before
    assert client.post("/api/v1/integrations/jira/test", json=jira_body(token="")).json()["ok"] is True
    kept = client.put("/api/v1/integrations/jira", json=jira_body(token="", default_issue_type_id="1"))
    assert kept.json()["jira"]["default_issue_type_id"] == "1"


@pytest.mark.parametrize(("path", "body"), [
    ("/api/v1/integrations/github/test", {"token": [GITHUB_TOKEN]}),
    ("/api/v1/integrations/jira/test", {"mode": "cloud", "token": {"value": JIRA_TOKEN}}),
    ("/api/v1/integrations/jira/test", [JIRA_TOKEN]),
])
def test_a_mistyped_body_does_not_echo_the_token(client, path, body):
    answer = client.post(path, json=body)
    assert answer.status_code == 422 and GITHUB_TOKEN not in answer.text and JIRA_TOKEN not in answer.text


# an agent's repository


def agent_of(client):
    return client.post("/api/v1/agents", json={"name": f"Bank {secrets.token_hex(2)}", "provider": "vapi", "description": "x"}).json()["id"]


def test_the_code_is_not_sent_to_the_judge_unless_switched_on(client):
    agent_id = agent_of(client)
    url = f"/api/v1/agents/{agent_id}/repository"
    assert client.get(url).json() == {"configured": False, "source": "github", "repository": "", "branch": "", "path": "", "send_code": False}
    saved = client.put(url, json={"source": "github", "repository": "acme/agent", "branch": "main", "path": "/src/"}).json()
    assert saved["send_code"] is False and saved["path"] == "src" and saved["configured"]
    assert client.put(url, json={"source": "github", "repository": "acme/agent", "branch": "main", "path": "../x"}).status_code == 422
    assert client.delete(url).status_code == 200 and client.get(url).json()["configured"] is False


def test_local_repositories_are_plain_directories_of_the_project(client, monkeypatch, tmp_path):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    assert client.get("/api/v1/integrations/local/repos").json() == {"items": []}
    root = tmp_path / str(project_id)
    (root / "agent" / "src" / "node_modules").mkdir(parents=True)
    (root / "escape").symlink_to(tmp_path)
    (root / "agent" / "out").symlink_to(tmp_path)
    (root / "file.txt").write_text("x")
    monkeypatch.setattr(settings, "rca_local_repos_dir", str(tmp_path))
    assert client.get("/api/v1/integrations/local/repos").json() == {"items": ["agent"]}
    assert client.get("/api/v1/integrations/local/repos/agent/folders").json() == {"items": ["src"], "truncated": False}
    assert client.get("/api/v1/integrations/local/repos/escape/folders").status_code == 404
    agent_id = agent_of(client)
    url = f"/api/v1/agents/{agent_id}/repository"
    assert client.put(url, json={"source": "local", "repository": "escape"}).status_code == 422
    assert client.put(url, json={"source": "local", "repository": ".."}).status_code == 422
    assert client.put(url, json={"source": "local", "repository": "agent"}).json()["source"] == "local"


# tickets


def root_cause(cause="instruction_missing", error=""):
    return {"cause": cause, "runner_up": None, "reason": "No rule covers quoting a price.", "evidence": "", "evidence_verified": False,
            "next_step": "Add the rule.", "model": "mock", "analysed_at": utcnow().isoformat(), "review": None, "past_reviews": [],
            "results": [{"call_id": 1, "metric": "Tone", "check_really_failed": True, "cause": cause, "runner_up": None, "evidence": "",
                         "evidence_verified": False, "reason": "", "next_step": "", "error": error}]}


def make_issue(client, *, analysed=True, cause_slug="price", metric_id=None, agent_id=None):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent_id = agent_id or agent_of(client)
    with session_scope() as db:
        if metric_id is None:
            metric = Metric(project_id=project_id, agent_id=agent_id, name="Tone", slug=f"m_{secrets.token_hex(4)}", type="llm_judge",
                            eval_type="binary", prompt="Tone?", pass_condition={"op": "==", "value": True})
            db.add(metric)
            db.flush()
            metric_id = metric.id
        call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"t-{secrets.token_hex(4)}", status="completed",
                       success=False, transcript=[{"role": "agent", "content": "Free.", "start_time": 0}], duration_s=5)
        db.add(call)
        db.flush()
        db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=metric_id, metric_name="Tone", metric_type="llm_judge",
                     eval_type="binary", status="ok", value=False, passed=False))
        issue = Issue(project_id=project_id, agent_id=agent_id, title="Wrong price quoted", cause=cause_slug, metric_id=metric_id,
                      metric_name="Tone", status="open", evidence=[{"call_id": call.id, "quote": "It is free.", "span": "", "note": ""}],
                      root_cause=root_cause() if analysed else None)
        db.add(issue)
        db.flush()
        return agent_id, issue.id, metric_id


def connect(client):
    assert client.put("/api/v1/integrations/jira", json=jira_body()).status_code == 200


def ticket_url(agent_id, issue_id):
    return f"/api/v1/agents/{agent_id}/issues/{issue_id}/ticket"


def test_no_ticket_without_a_root_cause_analysis(client, fake):
    connect(client)
    agent_id, issue_id, _ = make_issue(client, analysed=False)
    url = ticket_url(agent_id, issue_id)
    view = client.get(url).json()
    assert view["connected"] and view["preview"] is None and "analysis" in view["blocked"]
    for answer in (client.post(url, json={"project_key": "VOICE", "issue_type_id": "1"}), client.get(url + "/export")):
        assert answer.status_code == 409 and "root-cause analysis" in answer.json()["detail"]
    assert fake.issues == []


def test_a_ticket_is_previewed_filed_once_placed_on_the_board_and_shown(client, fake):
    connect(client)
    agent_id, issue_id, _ = make_issue(client)
    url = ticket_url(agent_id, issue_id)
    preview = client.get(url).json()["preview"]
    assert "Wrong price quoted" in preview["title"] and "1 of 1 conversations failed" in preview["description"]
    assert "It is free." in preview["description"] and preview["marker"] in preview["description"]
    filed = client.post(url, json={"project_key": "VOICE", "issue_type_id": "1", "board_id": "5"})
    assert filed.status_code == 200, filed.text
    ticket = filed.json()["ticket"]
    assert (ticket["key"], ticket["url"], ticket["state"], filed.json()["warning"]) == ("VOICE-1", f"{SITE}/browse/VOICE-1", "filed", "")
    assert ticket["created_by"] == "admin@example.test"
    fields = fake.sent("POST", "/rest/api/2/issue")[0]["json"]["fields"]
    assert set(fields) == {"project", "issuetype", "summary", "description"}  # no board in the create
    assert fake.sent("POST", "/board/5/issue")[0]["json"] == {"issues": ["VOICE-1"]}
    assert client.post(url, json={"project_key": "VOICE", "issue_type_id": "1"}).json()["ticket"]["key"] == "VOICE-1"
    assert fake.issues == ["VOICE-1"]
    assert client.get(url + "?preview=false").json()["ticket"]["key"] == "VOICE-1"


def test_a_draft_saved_before_a_failure_finds_the_ticket_by_its_marker(client, fake, monkeypatch):
    connect(client)
    agent_id, issue_id, _ = make_issue(client)
    url = ticket_url(agent_id, issue_id)

    async def lost(method, url_, **kwargs):
        if method == "POST":
            raise httpx.ReadTimeout("no answer")
        return await fake(method, url_, **kwargs)

    monkeypatch.setattr(netguard, "request", lost)
    assert client.post(url, json={"project_key": "VOICE", "issue_type_id": "1"}).status_code == 424
    draft = client.get(url + "?preview=false").json()["ticket"]
    assert (draft["key"], draft["state"]) == (None, "draft")
    monkeypatch.setattr(netguard, "request", fake)
    fake.found_by_marker = True
    assert client.post(url, json={"project_key": "VOICE", "issue_type_id": "1"}).json()["ticket"]["key"] == "VOICE-99"
    assert fake.issues == []


def test_a_board_that_refuses_the_ticket_is_a_warning(client, fake):
    connect(client)
    agent_id, issue_id, _ = make_issue(client)
    fake.fail_board = True
    filed = client.post(ticket_url(agent_id, issue_id), json={"project_key": "VOICE", "issue_type_id": "1", "board_id": "5"}).json()
    assert filed["ticket"]["state"] == "filed" and "could not be put on the board" in filed["warning"]


def test_the_export_is_a_masked_markdown_file_without_jira(client, fake, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    agent_id, issue_id, _ = make_issue(client)
    with session_scope() as db:
        issue = db.get_one(Issue, issue_id)
        issue.evidence = [{**issue.evidence[0], "quote": "Call me on 9876543210."}]
    answer = client.get(ticket_url(agent_id, issue_id) + "/export")
    assert answer.status_code == 200 and answer.headers["content-type"].startswith("text/markdown")
    assert "attachment" in answer.headers["content-disposition"] and "9876543210" not in answer.text and "Call me on" in answer.text


def test_merging_root_causes_keeps_their_tickets_on_the_survivor(client, fake):
    connect(client)
    agent_id, first, metric_id = make_issue(client, cause_slug="price_a")
    _, second, _ = make_issue(client, cause_slug="price_b", metric_id=metric_id, agent_id=agent_id)
    assert client.post(ticket_url(agent_id, second), json={"project_key": "VOICE", "issue_type_id": "1"}).status_code == 200
    with session_scope() as db:
        merged: dict[int, int] = {}
        assert asyncio.run(issue_merge.consolidate(db, db.get_one(Agent, agent_id), None, merged)) == 1
        db.commit()
    survivor = merged[second] if second in merged else first
    with session_scope() as db:
        link = db.scalars(select(TrackerLink).where(TrackerLink.agent_id == agent_id)).one()
        assert link.issue_id == survivor and link.state == TicketState.FILED
    assert client.get(ticket_url(agent_id, survivor) + "?preview=false").json()["ticket"]["key"] == "VOICE-1"


def test_a_token_saved_under_another_key_says_to_connect_again(client, fake):
    connect(client)
    assert client.put("/api/v1/integrations/github", json={"token": GITHUB_TOKEN}).status_code == 200
    agent_id, issue_id, _ = make_issue(client)
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        for cred in db.scalars(select(Credential).where(Credential.project_id == project_id)).all():
            cred.secret_enc = "not encrypted with this key"
    for answer, label in ((client.get("/api/v1/integrations/github/repos"), "GitHub"), (client.post("/api/v1/integrations/github/test", json={}), "GitHub"),
                          (client.get("/api/v1/integrations/jira/projects"), "Jira"), (client.post("/api/v1/integrations/jira/test", json={**jira_body(), "token": ""}), "Jira"),
                          (client.post(ticket_url(agent_id, issue_id), json={"project_key": "VOICE", "issue_type_id": "1"}), "Jira")):
        assert answer.status_code == 409 and answer.json()["detail"] == f"Your saved {label} token could not be read. Connect {label} again.", answer.text


@pytest.mark.parametrize("change,why", [({"root_cause": root_cause("no_failure")}, "no real failure"), ({"evidence": []}, "No conversation")])
def test_nothing_to_show_means_no_ticket(client, fake, change, why):
    connect(client)
    agent_id, issue_id, _ = make_issue(client)
    with session_scope() as db:
        issue = db.get_one(Issue, issue_id)
        for name, value in change.items():
            setattr(issue, name, value)
    url = ticket_url(agent_id, issue_id)
    view = client.get(url).json()
    assert view["preview"] is None and why in view["blocked"]
    assert client.post(url, json={"project_key": "VOICE", "issue_type_id": "1"}).status_code == 409 and fake.issues == []


def test_the_preview_reads_as_text_and_jira_gets_markup(client, fake):
    connect(client)
    agent_id, issue_id, _ = make_issue(client)
    with session_scope() as db:
        issue = db.get_one(Issue, issue_id)
        issue.root_cause = {**issue.root_cause, "reason": "hours_of_notice is read as a two-day window."}
    url = ticket_url(agent_id, issue_id)
    preview = client.get(url).json()["preview"]["description"]
    assert "hours_of_notice" in preview and "two-day" in preview and "\\" not in preview and "{noformat}" not in preview and "h3." not in preview
    assert client.post(url, json={"project_key": "VOICE", "issue_type_id": "1"}).status_code == 200
    sent = fake.sent("POST", "/rest/api/2/issue")[0]["json"]["fields"]["description"]
    assert "hours\\_of\\_notice" in sent and "h3. Quotes" in sent and "{noformat}" in sent


def test_a_symlinked_project_folder_lists_no_repositories(client, monkeypatch, tmp_path):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    (tmp_path / "elsewhere" / "agent").mkdir(parents=True)
    (tmp_path / str(project_id)).symlink_to(tmp_path / "elsewhere")
    monkeypatch.setattr(settings, "rca_local_repos_dir", str(tmp_path))
    assert client.get("/api/v1/integrations/local/repos").json() == {"items": []}
