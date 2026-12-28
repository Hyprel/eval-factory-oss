# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract of Track 4B: a root cause that reads the agent's code, in four categories, with citations the
server checks itself.

Written from the contract, not from an implementation. Almost everything is observed at boundaries that exist without
4B: `POST .../root-cause` and what it stores, the text the model is sent, the `agent_repositories` row and
`rca_local_repos_dir`. The model is stood in for below `chat_turn` (`llm._openai_turn`), so the real gate for data
classes runs, whichever module asks.

Names the contract does not give are bound at run time (see `_redact` and `_local_source`): a redaction function in
`app.rca.redact`, and in `app.rca.local_source` a `RepoSource` (the frozen protocol in app/rca/types.py). The model's
citations go under whichever field of the requested reply schema holds {source, ref, quote}.
"""
from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import re
import secrets
from datetime import timedelta
from types import SimpleNamespace

import pytest
from app import stack
from app.config import settings
from app.db import session_scope
from app.enums import RepoSourceKind
from app.main import app
from app.models import CallLog, Issue, KnowledgeDocument, Metric, Score, utcnow
from app.providers import llm
from app.services import deletion, loop_jobs
from app.tracker_models import AgentRepository
from conftest import sign_in
from fastapi.testclient import TestClient

AGENT_LINE = "Your visit is booked for Tuesday."
MODEL = llm.LLMConfig("openai", "gpt-test", "sk-test")


# 1. source_code is its own data class, sent only on an explicit opt-in


def test_source_code_without_the_opt_in_is_refused():
    with pytest.raises(llm.MaskingBlockedError):
        llm.assert_route_allowed("source_code")


def test_source_code_with_the_opt_in_is_allowed():
    llm.assert_route_allowed("source_code", allow_source_code=True)


def test_the_opt_in_does_not_open_raw_data():
    with pytest.raises(llm.MaskingBlockedError):
        llm.assert_route_allowed("raw", allow_source_code=True)


@pytest.mark.parametrize("call", ["chat_json", "chat_turn"])
def test_the_model_calls_refuse_source_code_without_the_opt_in(call):
    with pytest.raises(llm.MaskingBlockedError):
        asyncio.run(getattr(llm, call)(llm.LLMConfig("mock", "mock"), [{"role": "user", "content": "x = 1"}], data_class="source_code"))


@pytest.mark.parametrize("call", ["chat_json", "chat_turn"])
def test_the_model_calls_take_source_code_with_the_opt_in(call):
    got = asyncio.run(getattr(llm, call)(llm.LLMConfig("mock", "mock"), [{"role": "user", "content": "x = 1"}],
                                         data_class="source_code", allow_source_code=True))
    assert got


# 2. redaction keeps every line where it was

# put together at run time, so that no scanner reads this file as holding a credential
_PEM_KIND = "PRIVATE" + " KEY"
SECRETS = {
    "anthropic_key": "sk-" + "ant-api03-" + "Zq7Kp2Lm9Vx4Rt8Bn3Wc6Yd1Hf5Jg0Sa7Ue2Io9Pq4Mz8Nx3Cv6Bk1Lj5Ha0Gs7Fd2",
    "openai_key": "sk-" + "proj-" + "Ab3Cd5Ef7Gh9Ij2Kl4Mn6Op8Qr1St3Uv5Wx7Yz9Ab2Cd4Ef6Gh8",
    "aws_key_id": "AKIA" + "IOSFODNN7QWERTYU",
    "github_token": "ghp_" + "16C7e42F292c6912E7710c838347Ae178B4a",
    "bearer": "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiJ4In0." + "dozjgNryP4J3jVmNHl0w5N",
    "db_password": "s3cr3t-Pa55w0rd-x9",
}
PEM_BODY = ["MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj", "MzEfYyjiWA4R4ejkjnRBvQ7yZ0cUXrKMkAE1fzM1b0mYhFbQGnRPDlXKvFQ0z0mT",
            "xPgXyl9nBdBvQJkHnYgM4cVvQ0l2bW9yZS1ub3QtYS1yZWFsLWtleS1hdC1hbGw"]
SOURCE_WITH_SECRETS = "\n".join([
    "import os",                                                                    # 1
    f'ANTHROPIC = "{SECRETS["anthropic_key"]}"',                                     # 2
    f'OPENAI = "{SECRETS["openai_key"]}"',                                           # 3
    f'AWS_ACCESS_KEY_ID = "{SECRETS["aws_key_id"]}"',                                # 4
    f'GITHUB_TOKEN = "{SECRETS["github_token"]}"',                                   # 5
    f'HEADERS = {{"Authorization": "Bearer {SECRETS["bearer"]}"}}',                  # 6
    f'DATABASE_URL = "postgresql://app:{SECRETS["db_password"]}@db:5432/visits"',    # 7
    'SIGNING_KEY = """',                                                             # 8
    f"-----BEGIN {_PEM_KIND}-----",                                                  # 9
    *PEM_BODY,                                                                       # 10-12
    f"-----END {_PEM_KIND}-----",                                                    # 13
    '"""',                                                                           # 14
    "",                                                                              # 15
    "def book(slot):",                                                               # 16
    "    wait = slot.delay.seconds",                                                 # 17
    "    return wait < limit",                                                       # 18
    "",
])
UNTOUCHED = (0, 7, 13, 14, 15, 16, 17)  # indexes of the lines above that hold no secret
SECRET_TEXT = [*SECRETS.values(), *PEM_BODY]


def _redact(text: str) -> str:
    module = importlib.import_module("app.rca.redact")
    own = {n: f for n, f in vars(module).items() if inspect.isfunction(f) and f.__module__ == module.__name__ and not n.startswith("_")}
    named = [n for n in ("redact", "redact_code", "redact_source", "redact_text", "redact_secrets") if n in own]
    named = named or [n for n in own if n.startswith("redact")]
    assert named, f"app.rca.redact has no public redact function: {sorted(own)}"
    out = own[named[0]](text)
    out = out[0] if isinstance(out, tuple) else getattr(out, "text", out)
    assert isinstance(out, str), f"{named[0]} gave {type(out).__name__}, not text"
    return out


@pytest.mark.parametrize("name", sorted(SECRETS))
def test_a_secret_on_one_line_is_redacted(name):
    assert SECRETS[name] not in _redact(SOURCE_WITH_SECRETS)


def test_a_private_key_over_several_lines_is_redacted():
    out = _redact(SOURCE_WITH_SECRETS)
    assert not [line for line in PEM_BODY if line in out]


def test_redaction_keeps_the_line_count_and_every_other_line():
    before, after = SOURCE_WITH_SECRETS.split("\n"), _redact(SOURCE_WITH_SECRETS).split("\n")
    assert len(after) == len(before)
    for i in UNTOUCHED:
        assert after[i] == before[i], f"line {i + 1} moved or changed"


# 3. reading a local repository


def _write(root, files: dict[str, str | bytes]):
    for path, content in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content) if isinstance(content, bytes) else target.write_text(content)
    return root


@pytest.fixture
def repos(tmp_path, monkeypatch):
    base = tmp_path / "repos"
    base.mkdir()
    monkeypatch.setattr(settings, "rca_local_repos_dir", str(base))
    return base


PROJECT = 4242


def _local_source(repository: str):
    """The `RepoSource` of app.rca.local_source for project PROJECT, its constructor filled in by parameter name."""
    module = importlib.import_module("app.rca.local_source")
    found = [c for c in vars(module).values() if inspect.isclass(c) and c.__module__ == module.__name__ and callable(getattr(c, "snapshot", None))
             and not getattr(c, "_is_protocol", False)]
    assert len(found) == 1, f"app.rca.local_source should hold one RepoSource, found {[c.__name__ for c in found]}"
    row = SimpleNamespace(project_id=PROJECT, agent_id=1, source=RepoSourceKind.LOCAL, repository=repository, branch="", path="", send_code=True)
    known = {"project_id": PROJECT, "pid": PROJECT, "repository": repository, "repo": repository, "repo_name": repository, "name": repository,
             "branch": "", "path": "", "subpath": "", "row": row, "config": row, "link": row, "agent_repository": row,
             "root": settings.rca_local_repos_dir, "base": settings.rca_local_repos_dir, "base_dir": settings.rca_local_repos_dir,
             "root_dir": settings.rca_local_repos_dir, "repos_dir": settings.rca_local_repos_dir, "local_repos_dir": settings.rca_local_repos_dir}
    kwargs = {}
    for p in inspect.signature(found[0]).parameters.values():
        if p.name in known:
            kwargs[p.name] = known[p.name]
        else:
            assert p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD), f"unknown constructor parameter {p.name!r} of {found[0].__name__}"
    return found[0](**kwargs)


def _read(repository: str, hints=()):
    """The snapshot's text and itself; a refusal (an error) reads as nothing."""
    importlib.import_module("app.rca.local_source")  # a missing module is a failure, not a refusal
    try:
        snapshot = _local_source(repository).snapshot(hints)
    except AssertionError:
        raise
    except Exception:  # noqa: BLE001 - "returns error or empty"
        return "", None
    return "\n".join(f"{f.path}\n{f.content}" for f in snapshot.files), snapshot


def test_a_repository_is_read_only_from_its_own_project_directory(repos):
    _write(repos / str(PROJECT) / "clinic", {"app/booking.py": "OWN_MARKER = 1\n"})
    _write(repos / str(PROJECT + 1) / "clinic", {"other.py": "OTHER_PROJECT_MARKER = 1\n"})
    _write(repos / str(PROJECT) / "second", {"second.py": "SECOND_REPO_MARKER = 1\n"})
    text, snapshot = _read("clinic")
    assert [f.path for f in snapshot.files] == ["app/booking.py"] and "OWN_MARKER" in text
    assert "OTHER_PROJECT_MARKER" not in text and "SECOND_REPO_MARKER" not in text
    assert snapshot.source == "local" and snapshot.truncated is False


def test_nothing_is_read_while_the_local_directory_is_unset(repos, monkeypatch):
    _write(repos / str(PROJECT) / "clinic", {"booking.py": "OWN_MARKER = 1\n"})
    monkeypatch.chdir(repos)  # "" must not mean "here"
    monkeypatch.setattr(settings, "rca_local_repos_dir", "")
    text, snapshot = _read("clinic")
    assert "OWN_MARKER" not in text and (snapshot is None or snapshot.files == ())


@pytest.mark.parametrize("repository", ["..", "../..", "../4243/clinic", "clinic/../../4243/clinic", "ABSOLUTE"])
def test_a_repository_name_cannot_leave_its_directory(repos, repository):
    _write(repos / str(PROJECT) / "clinic", {"booking.py": "OWN_MARKER = 1\n"})
    other = _write(repos / "4243" / "clinic", {"other.py": "OUTSIDE_MARKER = 1\n"})
    text, _ = _read(str(other) if repository == "ABSOLUTE" else repository)
    assert "OUTSIDE_MARKER" not in text


@pytest.mark.parametrize("where", ["inside", "outside"])
def test_no_symlink_is_followed(repos, tmp_path, where):
    root = _write(repos / str(PROJECT) / "clinic", {"real/booking.py": "REAL_MARKER = 1\n"})
    target = root / "real" if where == "inside" else _write(tmp_path / "elsewhere", {"booking.py": "OUTSIDE_MARKER = 1\n"})
    (root / "linked.py").symlink_to(target / "booking.py")
    (root / "linked_dir").symlink_to(target, target_is_directory=True)
    text, snapshot = _read("clinic")
    assert [f.path for f in snapshot.files] == ["real/booking.py"] and "OUTSIDE_MARKER" not in text


def test_a_repository_directory_that_is_a_symlink_is_not_read(repos, tmp_path):
    outside = _write(tmp_path / "elsewhere", {"booking.py": "OUTSIDE_MARKER = 1\n"})
    (repos / str(PROJECT)).mkdir()
    (repos / str(PROJECT) / "clinic").symlink_to(outside, target_is_directory=True)
    text, _ = _read("clinic")
    assert "OUTSIDE_MARKER" not in text


def test_binaries_dependencies_and_key_files_are_left_out(repos):
    left_out = [".git/config", ".git/hooks/post.py", "node_modules/pkg/index.js", ".venv/lib/thing.py", "__pycache__/booking.py",
                "app/__pycache__/booking.cpython-312.pyc", ".env", ".env.production", "certs/server.pem", "certs/signing.key"]
    root = _write(repos / str(PROJECT) / "clinic", {path: f"LEFT_OUT_{i} = 1\n" for i, path in enumerate(left_out)})
    _write(root, {"booking.py": "KEPT_MARKER = 1\n", "logo.png": b"\x89PNG\r\n\x1a\n\x00\x00BINARY_MARKER\x00\xff\xfe"})
    text, snapshot = _read("clinic")
    assert [f.path for f in snapshot.files] == ["booking.py"]
    assert "LEFT_OUT_" not in text and "BINARY_MARKER" not in text


def test_the_commit_is_a_sha256_that_follows_the_content(repos):
    root = _write(repos / str(PROJECT) / "clinic", {"booking.py": "LIMIT = 3\n", "fees.py": "FEE = 10\n"})
    first = _read("clinic")[1].commit_sha
    assert re.fullmatch(r"[0-9a-f]{64}", first) and _read("clinic")[1].commit_sha == first
    (root / "booking.py").write_text("LIMIT = 4\n")
    assert _read("clinic")[1].commit_sha != first
    (root / "booking.py").write_text("LIMIT = 3\n")
    assert _read("clinic")[1].commit_sha == first


def test_a_large_repository_is_cut_and_hinted_files_come_first(repos):
    filler = "".join(f"VALUE_{n} = {n}\n" for n in range(2000))  # about 30 KB
    root = _write(repos / str(PROJECT) / "clinic", {f"a_unrelated/module_{n:03}.py": f"# module {n}\n{filler}" for n in range(400)})
    _write(root, {"z_last/reschedule_visit.py": "BY_NAME_MARKER = 1\n", "z_last/helpers.py": "def cancel_visit(slot):\n    return 'BY_SYMBOL_MARKER'\n"})
    text, snapshot = _read("clinic", ("reschedule_visit", "cancel_visit"))
    assert snapshot.truncated is True and len(snapshot.files) < 402
    assert "BY_NAME_MARKER" in text and "BY_SYMBOL_MARKER" in text


# 4. the whole analysis, through the route


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Rca {secrets.token_hex(3)}")
        yield c


def _resolve(schema: dict, node: dict) -> dict:
    return schema.get("$defs", {}).get(node["$ref"].rsplit("/", 1)[-1], {}) if "$ref" in node else node


def _filled(schema: dict | None, reply: dict) -> dict:
    """`reply` as the requested schema wants it: the citations under the field that holds {source, ref, quote}, each
    source spelled as the schema's enum spells it, when it has one."""
    cites = reply.pop("citations")
    field, items = "citations", None
    for name, prop in ((schema or {}).get("properties") or {}).items():
        node = _resolve(schema, next((n for n in prop.get("anyOf", [prop]) if n.get("type") != "null"), prop))
        inner = _resolve(schema, node.get("items", {}))
        if {"source", "ref", "quote"} <= set(inner.get("properties", {})):
            field, items = name, inner
    if items:
        allowed = _resolve(schema, items["properties"]["source"]).get("enum")
        words = {"code": ("code", "codebase", "repository"), "knowledge": ("knowledge", "knowledge_base", "document"),
                 "prompt": ("prompt", "instructions"), "transcript": ("transcript", "conversation", "record")}
        for cite in cites:
            if allowed:
                cite["source"] = next((w for w in words[cite["source"]] if w in allowed), cite["source"])
        cites = [{**{k: None for k in items.get("required", [])}, **c} for c in cites]
    return {**{k: "" for k in (schema or {}).get("required", [])}, **reply, field: cites}


@pytest.fixture
def model(monkeypatch):
    """The stand-in model. `reply(message)` gives the reply for one conversation; `asked` holds every request: its text
    and the data class and opt-in it was sent with."""
    m = SimpleNamespace(reply=lambda message: answer("unknown"), asked=[], classes=[])
    gate = llm.assert_route_allowed

    def gated(*args, **kwargs):
        m.classes.append((args[0] if args else kwargs["data_class"], kwargs.get("allow_source_code", False)))
        return gate(*args, **kwargs)

    async def turn(client, cfg, messages, tools, max_tokens, schema, *args, **kwargs):
        text = "\n".join(m_["content"] if isinstance(m_["content"], str) else "\n".join(p["text"] for p in m_["content"]) for m_ in messages)
        data_class, opted_in = m.classes[-1]
        m.asked.append(SimpleNamespace(text=text, data_class=data_class, opted_in=opted_in))
        return {"text": json.dumps(_filled(schema, m.reply(text))), "tool_calls": [], "raw": None, "stop": "end"}

    monkeypatch.setattr(llm, "assert_route_allowed", gated)
    monkeypatch.setattr(llm, "_openai_turn", turn)
    monkeypatch.setattr(stack, "judge_llm", lambda *a, **k: MODEL)
    return m


def cite(source: str, ref, quote: str, **over) -> dict:
    return {"source": source, "ref": str(ref), "quote": quote, **over}


def answer(cause: str, *citations: dict, **over) -> dict:
    return {"check_really_failed": True, "cause": cause, "runner_up": "unknown", "evidence": AGENT_LINE, "reason": "Because of this.",
            "next_step": "Fix it.", "citations": [dict(c) for c in citations], **over}


def turns(said: str = AGENT_LINE) -> list[dict]:
    return [
        {"role": "caller", "content": "Book me for Tuesday.", "start_time": 1},
        {"role": "tool_call", "content": 'reschedule_visit({"day": "Tue"})', "start_time": 2, "data": {"id": "1", "name": "reschedule_visit", "arguments": {"day": "Tue"}}},
        {"role": "tool_result", "content": '{"error": "timeout"}', "start_time": 3, "data": {"id": "1", "name": "reschedule_visit", "result": '{"error": "timeout"}'}},
        {"role": "agent", "content": said, "start_time": 4},
    ]


BOOKING = "\n".join([
    "import datetime",                                              # 1
    "",                                                             # 2
    "",                                                             # 3
    "def reschedule_visit(slot):",                                  # 4
    "    wait = slot.expected_delay.seconds",                       # 5
    "    if wait > RETRY_WINDOW:",                                  # 6
    "        raise TimeoutError('booking service did not answer')",  # 7
    "    return slot.confirm()",                                    # 8
    "",
])
BUG = "    wait = slot.expected_delay.seconds\n    if wait > RETRY_WINDOW:"
PROMPT = "You book clinic visits.\nBe brief.\nNever confirm a visit before the booking tool confirms it.\nSay goodbye at the end."
RULE_LINE = "Never confirm a visit before the booking tool confirms it."
DOC = "# Opening hours\n\nWeekdays 9 to 5.\nThe clinic is open on Saturday until noon.\nClosed on Sunday."
DOC_LINE = "The clinic is open on Saturday until noon."
METRIC = {"name": "Confirms only real bookings", "description": "METRIC-DESCRIPTION-MARKER: the agent must not invent a booking.",
          "prompt": "METRIC-RULE-MARKER: did a tool confirm the booking the agent announced?"}


@pytest.fixture
def make(client, repos):
    """An agent with one open issue on failing conversations. `files`: its repository (None: it has none)."""

    def made(files: dict[str, str] | None = None, *, send_code: bool = True, said: tuple[str, ...] = (AGENT_LINE,)):
        pid = client.get("/api/v1/auth/me").json()["project"]["id"]
        agent_id = client.post("/api/v1/agents", json={"name": f"Rca {secrets.token_hex(3)}", "provider": "vapi", "description": PROMPT}).json()["id"]
        root = repos / str(pid) / f"clinic-{agent_id}"
        with session_scope() as db:
            metric = Metric(project_id=pid, agent_id=agent_id, slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                            pass_condition={"op": "==", "value": True}, **METRIC)
            doc = KnowledgeDocument(project_id=pid, agent_id=agent_id, name="opening-hours.md", kind="md", text=DOC, bytes=len(DOC.encode()),
                                    sha256=secrets.token_hex(32))
            db.add_all([metric, doc])
            if files is not None:
                _write(root, files)
                db.add(AgentRepository(agent_id=agent_id, project_id=pid, source=RepoSourceKind.LOCAL, repository=root.name, send_code=send_code))
            db.flush()
            calls = []
            for n, line in enumerate(said):
                call = CallLog(project_id=pid, agent_id=agent_id, source="seed", external_id=secrets.token_hex(6), status="completed", success=False,
                               transcript=turns(line), created_at=utcnow() - timedelta(hours=len(said) - n))
                db.add(call)
                db.flush()
                db.add(Score(project_id=pid, call_log_id=call.id, metric_id=metric.id, metric_name=metric.name, metric_type="llm_judge", eval_type="binary",
                             status="ok", value=False, passed=False, explanation="No tool confirmed it."))
                calls.append(call.id)
            issue = Issue(project_id=pid, agent_id=agent_id, title="Invented booking", kind="business", cause="invented_booking", metric_id=metric.id,
                          metric_name=metric.name, status="open",
                          evidence=[{"call_id": c, "quote": line, "span": "00:04", "note": "", "metrics": [metric.name]} for c, line in zip(calls, said, strict=True)])
            db.add(issue)
            db.flush()
            return SimpleNamespace(project=pid, agent=agent_id, issue=issue.id, calls=calls, root=root, doc=doc.id, doc_name=doc.name)

    return made


def analyse(client, it) -> dict:
    r = client.post(f"/api/v1/agents/{it.agent}/issues/{it.issue}/root-cause")
    assert r.status_code == 200, r.text
    found = next(i for i in r.json()["issues"] if i["id"] == it.issue)["root_cause"]
    assert not [x["error"] for x in found["results"] if x["error"]], found["results"]
    return found


def stored(it) -> dict:
    with session_scope() as db:
        return db.get(Issue, it.issue).root_cause


def verified(found: dict, *, quote: str) -> list[dict]:
    return [c for c in found.get("citations") or [] if c["verified"] and c["quote"].strip() == quote.strip()]


def knowledge_cites(it, quote: str) -> list[dict]:
    """The document by every name a prompt could give it; the server verifies whichever it knows."""
    return [cite("knowledge", ref, quote) for ref in (it.doc_name, it.doc, f"knowledge:{it.doc}")]


def test_the_model_is_told_the_failed_metric_and_the_code(client, model, make):
    it = make({"booking.py": BOOKING})
    analyse(client, it)
    [asked] = model.asked
    for wanted in METRIC.values():
        assert wanted in asked.text
    assert "def reschedule_visit(slot):" in asked.text and "booking.py" in asked.text


def test_code_goes_to_the_model_as_source_code_never_as_masked(client, model, make):
    analyse(client, make({"booking.py": BOOKING}))
    with_code = [a for a in model.asked if "slot.expected_delay.seconds" in a.text]
    assert with_code and all(a.data_class == "source_code" and a.opted_in is True for a in with_code)


def test_code_is_not_sent_without_the_agents_opt_in(client, model, make):
    it = make({"booking.py": BOOKING}, send_code=False)
    model.reply = lambda message: answer("code", cite("code", "booking.py", BUG))
    found = analyse(client, it)
    assert model.asked and not [a for a in model.asked if "slot.expected_delay.seconds" in a.text or a.data_class == "source_code"]
    assert found.get("category") != "codebase" and found["cause"] != "code"


def test_secrets_in_the_code_never_reach_the_model_or_the_citation_and_lines_still_match(client, model, make):
    it = make({"booking.py": SOURCE_WITH_SECRETS})
    quote = "    wait = slot.delay.seconds\n    return wait < limit"
    model.reply = lambda message: answer("code", cite("code", "booking.py", quote))
    found = analyse(client, it)
    [asked] = model.asked
    assert "slot.delay.seconds" in asked.text
    assert not [s for s in SECRET_TEXT if s in asked.text]
    [got] = verified(found, quote=quote)
    assert (got["start_line"], got["end_line"]) == (17, 18)
    assert not [s for s in SECRET_TEXT if s in json.dumps(stored(it))]


def test_files_that_must_not_be_read_never_reach_the_model(client, model, make, tmp_path):
    it = make({"booking.py": BOOKING, ".env": "LEFT_OUT_ENV=1\n", "node_modules/x/index.js": "// LEFT_OUT_NODE\n", "keys/a.pem": "LEFT_OUT_PEM\n"})
    outside = _write(tmp_path / "elsewhere", {"secret.py": "OUTSIDE_MARKER = 1\n"})
    (it.root / "linked.py").symlink_to(outside / "secret.py")
    analyse(client, it)
    [asked] = model.asked
    assert "slot.expected_delay.seconds" in asked.text
    assert not re.findall(r"LEFT_OUT_\w+|OUTSIDE_MARKER", asked.text)


def test_a_fault_in_the_code_is_codebase_with_lines_the_server_worked_out(client, model, make):
    it = make({"app/booking.py": BOOKING})
    model.reply = lambda message: answer("code", cite("code", "app/booking.py", BUG, start_line=900, end_line=901, verified=False, snippet="made up"))
    found = analyse(client, it)
    assert (found["cause"], found["category"]) == ("code", "codebase")
    [got] = verified(found, quote=BUG)
    assert (got["ref"], got["start_line"], got["end_line"]) == ("app/booking.py", 5, 6)
    assert "slot.expected_delay.seconds" in got["snippet"] and "if wait > RETRY_WINDOW:" in got["snippet"] and "made up" not in got["snippet"]
    assert stored(it)["category"] == "codebase"


@pytest.mark.parametrize("files,ref,quote", [
    ({"booking.py": BOOKING}, "booking.py", "    wait = slot.total_seconds()"),  # words that are not in the file
    ({"booking.py": BOOKING}, "payments.py", BUG),                              # words of another file than it names
    (None, "booking.py", BUG),                                                  # no repository to read
    ({}, "booking.py", BUG),                                                    # an empty one
])
def test_a_code_cause_that_cannot_be_checked_is_not_codebase(client, model, make, files, ref, quote):
    it = make(files)
    model.reply = lambda message: answer("code", cite("code", ref, quote))
    found = analyse(client, it)
    assert found.get("category") != "codebase" and found["cause"] != "code"
    assert not [c for c in found.get("citations") or [] if c["verified"] and c["source"] not in ("transcript", "conversation", "prompt", "instructions")]


def test_missing_knowledge_is_knowledge_base_with_the_documents_line(client, model, make):
    it = make()
    model.reply = lambda message: answer("knowledge", *knowledge_cites(it, DOC_LINE))
    found = analyse(client, it)
    assert (found["cause"], found["category"]) == ("knowledge", "knowledge_base")
    got = verified(found, quote=DOC_LINE)
    assert got and (got[0]["start_line"], got[0]["end_line"]) == (4, 4) and DOC_LINE in got[0]["snippet"]
    [asked] = model.asked
    assert DOC_LINE in asked.text


def test_a_quote_no_document_holds_is_not_knowledge_base(client, model, make):
    it = make()
    model.reply = lambda message: answer("knowledge", *knowledge_cites(it, "The clinic is closed every Saturday."))
    found = analyse(client, it)
    assert found.get("category") != "knowledge_base" and found["cause"] != "knowledge"
    assert not verified(found, quote="The clinic is closed every Saturday.")


def test_a_tool_that_failed_is_tool_call(client, model, make):
    it = make({"booking.py": BOOKING})
    model.reply = lambda message: answer("tool", *[cite("transcript", ref, AGENT_LINE) for ref in (it.calls[0], f"conversation:{it.calls[0]}")])
    found = analyse(client, it)
    assert (found["cause"], found["category"]) == ("tool", "tool_call")
    got = verified(found, quote=AGENT_LINE)
    assert got and 1 <= got[0]["start_line"] <= got[0]["end_line"] and AGENT_LINE in got[0]["snippet"]


@pytest.mark.parametrize("cause", ["instruction_missing", "instruction_wrong", "not_followed"])
def test_a_fault_in_the_instructions_is_prompt_with_the_prompts_line(client, model, make, cause):
    it = make()
    model.reply = lambda message: answer(cause, *[cite("prompt", ref, RULE_LINE) for ref in ("prompt", "instructions")])
    found = analyse(client, it)
    assert (found["cause"], found["category"]) == (cause, "prompt")
    got = verified(found, quote=RULE_LINE)
    assert got and (got[0]["start_line"], got[0]["end_line"]) == (3, 3) and RULE_LINE in got[0]["snippet"]


# 5. the job, deletion and the service


def test_a_changed_repository_is_analysed_again_and_an_unchanged_one_is_not(client, model, make):
    it = make({"booking.py": BOOKING})
    model.reply = lambda message: answer("code", cite("code", "booking.py", BUG))
    analyse(client, it)

    def find_issues_again() -> int:
        before = len(model.asked)
        asyncio.run(loop_jobs._explain(it.agent, it.project, [it.issue]))  # what follows Find issues
        return len(model.asked) - before

    assert find_issues_again() == 0
    (it.root / "booking.py").write_text(BOOKING.replace("RETRY_WINDOW", "LONGER_WINDOW"))
    assert find_issues_again() == 1
    assert find_issues_again() == 0


def _own_line(message: str) -> dict:
    """Each conversation's reply quotes that conversation's own line."""
    line = re.search(r"Private line \w+ about Tuesday\.", message).group(0)
    return answer("tool", evidence=line, reason=f"Heard: {line}", citations=[])


@pytest.mark.parametrize("conversations", [1, 2])
def test_deleting_a_conversation_blanks_what_was_cited_from_it(client, model, make, conversations):
    lines = tuple(f"Private line {name} about Tuesday." for name in ("alpha", "bravo")[:conversations])
    it = make(said=lines)

    def reply(message: str) -> dict:
        got = _own_line(message)
        line = got["evidence"]
        call = it.calls[lines.index(line)]
        return {**got, "citations": [cite("transcript", ref, line) for ref in (call, f"conversation:{call}")]}

    model.reply = reply
    found = analyse(client, it)
    gone = lines[-1]  # the newest conversation: the summary is copied from it
    assert [c for c in found.get("citations") or [] if c["verified"]], "nothing was cited, so there is nothing to forget"
    assert gone in json.dumps(found)
    with session_scope() as db:
        deletion.delete_conversation(db, it.calls[-1], reason="user")
    left = stored(it)
    assert gone not in json.dumps(left)
    assert not [c for c in left.get("citations") or [] if gone in (c.get("quote") or "") or gone in (c.get("snippet") or "")]
    assert [r["call_id"] for r in left["results"]] == it.calls[:-1][::-1]


def test_the_service_exposes_diagnose_conversations():
    service = importlib.import_module("app.rca.service")
    assert callable(service.diagnose_conversations)
