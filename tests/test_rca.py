# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The parts of the code-aware root cause (app/rca): redaction, reading a local repository, choosing files, checking
citations, the source-code opt-in and the engine without a database."""
import asyncio
import hashlib
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from app.config import settings
from app.enums import Cause, RepoSourceKind
from app.github_sync.client import GitHubError
from app.github_sync.source import GitHubRepoSource, readable
from app.providers import llm
from app.providers.llm import LLMConfig
from app.rca import service
from app.rca.local_source import LocalRepoSource, RepoUnavailable
from app.rca.redact import redact
from app.rca.select import hints_from, select
from app.rca.types import RepoFile, RepoSnapshot
from app.rca.verify import Sources, cite, locate
from app.root_cause import repository_of

# put together here so that no scanner of the repository takes them for real ones
KEYS = ["sk-ant-" + "api03-" + "Zk9" * 10, "ghp_" + "a1B2" * 9, "AKIA" + "ABCDEFGHIJKLMNOP", "AIza" + "Sy" + "b7" * 17, "xoxb-" + "1234567890-abcdefghij",
        "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiIxMjM0NSJ9" + ".c2lnbmF0dXJlLXZhbHVl"]


@pytest.mark.parametrize("line,gone", [
    *((f"KEY = '{k}'", k) for k in KEYS),
    ('headers = {"Authorization": "Bearer abc123def456ghi789"}', "abc123def456ghi789"),
    ("db = 'postgresql://app:hunter2pass@db.internal:5432/x'", "hunter2pass"),
    ('password = "correct horse battery"', "correct horse battery"),
    ('client_secret: "9f8e7d6c5b4a"', "9f8e7d6c5b4a"),
    ('if token == "s3cr3t-value-42":', "s3cr3t-value-42"),
    ('os.environ["API_KEY"] = "plainvalue123"', "plainvalue123"),
    ("  api_key: a8Kd92LmQz71xPqW", "a8Kd92LmQz71xPqW"),
    ("contact = 'priya.sharma@clinic.example.com'", "priya.sharma@clinic.example.com"),
    ("# call +1 415-555-0199 for help", "415-555-0199"),
    ("# (415) 555-0199", "555-0199"),
    ("ssn = '123-45-6789'", "123-45-6789"),
    ("card = '4111 1111 1111 1111'", "4111 1111 1111 1111"),
])
def test_a_secret_or_personal_detail_is_taken_out(line, gone):
    out = redact(f"a = 1\n{line}\nb = 2")
    assert gone not in out and out.split("\n")[0] == "a = 1" and out.split("\n")[2] == "b = 2" and out.count("\n") == 2


@pytest.mark.parametrize("line", [
    "def saturday_close(day: str) -> int:", "    return 17 if day == 'sat' else 13", "token = get_token(request)", "max_tokens = 4000",
    "password: str", "hours = {'sat': (9, 13)}", "SATURDAY = '09:00-13:00'", "order_id = 1234567890123", "secret = settings.client_secret",
    "released = '2026-12-19/2026-12-20'",
])
def test_ordinary_code_is_left_as_it_is(line):
    assert redact(line) == line


def test_a_redaction_over_several_lines_keeps_every_line_where_it_was():
    begin, end = "-----BEGIN RSA " + "PRIVATE KEY-----", "-----END RSA " + "PRIVATE KEY-----"
    source = f'x = 1\nKEY = """{begin}\nMIIEpAIBAAKCAQEA\nabcdef\n{end}"""\ny = 2\npassword = """first line\nsecond line"""\nz = 3\n'
    out = redact(source)
    assert out.count("\n") == source.count("\n") and "MIIEp" not in out and "second line" not in out
    lines = out.split("\n")
    assert (lines[0], lines[5], lines[8]) == ("x = 1", "y = 2", "z = 3") and all("[REDACTED]" in line for line in lines[1:5] + lines[6:8])
    assert "MIIEp" not in redact(f"{begin}\nMIIEp\n")  # cut off before its end


@pytest.mark.parametrize("unit", ["a.", "a-", "token.", "password = ", ":  ", "\n", "a://a:", "secret_key_"])
def test_a_generated_file_is_redacted_in_moments(unit):
    source = unit * (120_000 // len(unit))
    started = time.monotonic()
    assert redact(source).count("\n") == source.count("\n") and time.monotonic() - started < 5


@pytest.fixture
def repos(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "rca_local_repos_dir", str(tmp_path))
    top = tmp_path / "7" / "clinic"
    top.mkdir(parents=True)
    (top / "hours.py").write_text("def saturday_hours():\n    return '9-5'\n")
    return top


def read(**kw) -> RepoSnapshot:
    return LocalRepoSource(7, "clinic", **kw).snapshot()


def test_a_local_repository_is_read_without_its_secrets_binaries_and_dependencies(repos):
    for path in ("src/a.py", ".git/config", "node_modules/x/index.js", ".venv/lib.py", "__pycache__/a.pyc", ".env", ".env.local", "server.pem",
                 "deploy.key", "id_rsa"):
        (repos / path).parent.mkdir(parents=True, exist_ok=True)
        (repos / path).write_text("text")
    (repos / "logo.png").write_bytes(b"\x89PNG\x00\x01")
    (repos / "latin.txt").write_bytes(b"caf\xe9")
    found = read(branch="main")
    assert sorted(f.path for f in found.files) == ["hours.py", "src/a.py"]
    assert (found.source, found.repository, found.branch, found.subpath, found.truncated) == (RepoSourceKind.LOCAL, "clinic", "main", "", False)
    assert found.files[0].sha == hashlib.sha256(found.files[0].content.encode()).hexdigest()
    assert [f.path for f in read(subpath="src").files] == ["a.py"]


def test_the_hash_changes_with_the_code_and_not_with_the_hints_or_the_size_limit(repos):
    first = read()
    assert len(first.commit_sha) == 64 and read().commit_sha == first.commit_sha
    small = LocalRepoSource(7, "clinic", max_bytes=10).snapshot(["saturday_hours"])
    assert small.commit_sha == first.commit_sha and small.files == () and small.truncated
    (repos / "hours.py").write_text("def saturday_hours():\n    return '9-1'\n")
    assert read().commit_sha != first.commit_sha


@pytest.mark.parametrize("inside", [True, False])
@pytest.mark.parametrize("what", ["file", "directory"])
def test_a_symlink_inside_the_repository_is_skipped_and_the_rest_is_read(repos, tmp_path, inside, what):
    target = repos if inside else tmp_path / "elsewhere"
    (target / "real").mkdir(parents=True)
    (target / "real" / "x.py").write_text("linked_to = 1")
    (repos / "link").symlink_to(target / "real" / "x.py" if what == "file" else target / "real")
    read = [f.path for f in LocalRepoSource(7, "clinic").snapshot().files]
    assert read == (["hours.py", "real/x.py"] if inside else ["hours.py"])


@pytest.mark.parametrize("inside", [True, False])
@pytest.mark.parametrize("what", ["the repository", "the folder in it"])
def test_a_symlink_on_the_way_to_what_is_read_is_refused(repos, tmp_path, inside, what):
    target = repos if inside else tmp_path / "elsewhere"
    (target / "real").mkdir(parents=True)
    (target / "real" / "x.py").write_text("linked_to = 1")
    if what == "the repository":
        (repos.parent / "linked").symlink_to(target / "real")
        source = LocalRepoSource(7, "linked")
    else:
        (repos / "link").symlink_to(target / "real")
        source = LocalRepoSource(7, "clinic", subpath="link")
    with pytest.raises(RepoUnavailable, match="symbolic link"):
        source.snapshot()


@pytest.mark.parametrize("name,subpath", [
    ("..", ""), ("../8", ""), ("/etc", ""), ("a/b", ""), ("", ""), (".", ""), ("clinic", ".."), ("clinic", "a/../.."), ("clinic", "/etc"),
    ("clinic", "..\\x"), ("missing", ""), ("clinic", "hours.py"),
])
def test_nothing_outside_the_projects_repository_is_read(repos, name, subpath):
    with pytest.raises(RepoUnavailable):
        LocalRepoSource(7, name, subpath=subpath).snapshot()


def test_local_code_is_off_without_the_setting_and_another_project_has_its_own_directory(repos, monkeypatch):
    with pytest.raises(RepoUnavailable, match="no local repository"):
        LocalRepoSource(8, "clinic").snapshot()
    monkeypatch.setattr(settings, "rca_local_repos_dir", "")
    with pytest.raises(RepoUnavailable, match="off"):
        read()


def test_the_files_the_conversations_point_at_are_chosen_first():
    turns = [{"role": "tool_call", "content": "", "data": {"id": "1", "name": "get_clinic_hours", "arguments": {"date_range": "x"}}}]
    hints = hints_from([turns])
    assert hints[:2] == ("get_clinic_hours", "date_range")
    files = [RepoFile("a_billing.py", "x" * 50, "1"), RepoFile("b_util.py", "def getClinicHours(): pass", "2"), RepoFile("tests/test_hours.py", "get_clinic_hours", "3")]
    chosen, left_out = select(files, hints, max_bytes=80)
    assert [f.path for f in chosen] == ["b_util.py", "a_billing.py"] and left_out
    assert select(files, hints)[1] is False


def test_a_quote_is_placed_on_its_lines_exactly_or_with_spacing_aside():
    text = "one\nif day == 'sat':\n    return    17\nfour"
    assert locate("return    17", text) == (3, 3)
    assert locate("if day == 'sat':\n    return    17", text) == (2, 3)
    assert locate("if day == 'sat': return 17", text) == (2, 3)
    assert locate("return 18", text) is None and locate("'sat'", text) is None  # too short to prove anything


def test_a_citation_is_looked_up_in_the_one_text_it_names():
    sources = Sources(call_id=42, prompt="Be kind to every caller.", knowledge=[{"doc_id": 3, "name": "Hours", "text": "Saturday: 9 to 5"}],
                      record="agent: We close at five.", files=[RepoFile("src/a.py", "CLOSE = 17\n", "1"), RepoFile("kb/hours.md", "Open till 5 PM\n", "2")])
    found = cite([{"source": "code", "ref": "./src/a.py", "quote": "CLOSE = 17"}, {"source": "code", "ref": "other.py", "quote": "CLOSE = 17"},
                  {"source": "knowledge", "ref": "3", "quote": "Saturday: 9 to 5"}, {"source": "knowledge", "ref": "kb/hours.md", "quote": "Open till 5 PM"},
                  {"source": "prompt", "ref": "x", "quote": "Be kind to every"}, {"source": "transcript", "ref": "7", "quote": "We close at five."},
                  {"source": "code", "ref": "src/a.py", "quote": ""}], sources)
    assert [(c["source"], c["ref"], c["verified"]) for c in found] == [
        ("code", "src/a.py", True), ("knowledge", "Hours", True), ("knowledge", "kb/hours.md", True), ("prompt", "prompt", True),
        ("transcript", "42", True), ("code", "other.py", False)]
    assert found[-1]["snippet"] is None and found[-1]["start_line"] is None


@pytest.mark.parametrize("data_class,allow", [("raw", True), ("source_code", False), ("anything", True)])
def test_source_code_goes_only_with_the_callers_opt_in_and_nothing_else_gets_in_with_it(data_class, allow):
    with pytest.raises(llm.MaskingBlockedError):
        llm.assert_route_allowed(data_class, allow_source_code=allow)
    for call in (llm.chat_turn, llm.chat_json):
        with pytest.raises(llm.MaskingBlockedError):
            asyncio.run(call(LLMConfig("openai", "gpt-4.1"), [], data_class=data_class, allow_source_code=allow))


def test_with_the_opt_in_the_code_goes_to_the_model_and_not_into_traces(monkeypatch):
    traced = []
    real = llm.telemetry.generation

    def generation(purpose, model, provider, messages, *a, **k):
        traced.append(messages)
        return real(purpose, model, provider, messages, *a, **k)

    monkeypatch.setattr(llm.telemetry, "generation", generation)
    llm.assert_route_allowed("source_code", allow_source_code=True)
    for call in (llm.chat_turn, llm.chat_json):
        asyncio.run(call(LLMConfig("mock", "mock"), [{"role": "user", "content": "def secret_sauce(): pass"}], data_class="source_code", allow_source_code=True))
    assert len(traced) == 2 and "secret_sauce" not in json.dumps(traced)


def test_a_reply_that_quotes_source_code_is_in_no_trace(monkeypatch):
    kept = []
    real = llm.telemetry.generation_output

    def generation_output(span, text):
        real(span, text)
        held = llm.telemetry._content.get(span.get_span_context().span_id)
        kept.append((str(span.attributes.get("langfuse.observation.output")), str(held and held[1])))

    monkeypatch.setattr(llm.telemetry, "generation_output", generation_output)
    monkeypatch.setattr(llm.telemetry.settings, "langfuse_content", True)
    monkeypatch.setattr(llm, "MOCK_REPLY", json.dumps({"quote": "def secret_sauce(): pass"}))
    with llm.telemetry.job("test"):
        for call in (llm.chat_turn, llm.chat_json):
            asyncio.run(call(LLMConfig("mock", "mock"), [], data_class="source_code", allow_source_code=True))
    assert len(kept) == 2 and all("not recorded" in output and "not recorded" in held for output, held in kept)
    assert "secret_sauce" not in json.dumps(kept)


@pytest.mark.parametrize("line,gone", [
    ('pw = os.getenv("DB_PASSWORD", "hunter2hunter2")', "hunter2hunter2"),
    ("key = os.environ.get('API_KEY', 'fallbackvalue')", "fallbackvalue"),
    ('key = getenv("CLIENT_SECRET", default=b"zz9")', "zz9"),
    ('API_KEY = b"plainbytessecret"', "plainbytessecret"),
    ('api_key=("parenthesised-secret")', "parenthesised-secret"),
    ('token = rf"raw-format-secret"', "raw-format-secret"),
    ('secret = (\n    "secret-on-its-own-line")', "secret-on-its-own-line"),
    ('db_pass = "tfvarsecret99"', "tfvarsecret99"),
    ('PASSPHRASE = "open sesame now"', "open sesame now"),
    ('pass: "quoted-pass-value"', "quoted-pass-value"),
    ("password: My.Pass123", "My.Pass123"),
    ("DB_PASSWORD=Hunter2$xyz9", "Hunter2$xyz9"),
    ("  - db_pass: pa.ss$word", "pa.ss$word"),
    ("export PASS=Str0ng.Value", "Str0ng.Value"),
])
def test_a_secret_in_these_shapes_is_taken_out_and_no_line_moves(line, gone):
    source = f"a = 1\n{line}\nb = 2"
    out = redact(source)
    assert gone not in out and "[REDACTED]" in out and out.count("\n") == source.count("\n")
    assert out.startswith("a = 1\n") and out.endswith("\nb = 2")


@pytest.mark.parametrize("path,line,gone", [
    ("app.yaml", "password: correcthorse", "correcthorse"), ("settings.ini", "secret = horse.battery", "horse.battery"),
    ("values.yml", "  apiKey: letmein", "letmein"),
])
def test_in_a_config_file_a_word_is_a_secret_too(path, line, gone):
    assert gone not in redact(line, path)


@pytest.mark.parametrize("path,line", [
    ("app.py", "password = userPassword"), ("app.yaml", "password: ${DB_PASSWORD}"), ("app.yaml", "password: null"),
    ("app.yaml", "token_url: https://auth.example.com/token"), ("app.py", "passed = 'all the checks'"),
    ("app.py", "compass = 'north by northwest'"), ("app.py", "name = os.getenv('APP_NAME', 'clinic desk')"),
])
def test_what_is_not_a_secret_stays(path, line):
    assert redact(line, path) == line


@pytest.mark.parametrize("name", [
    ".env", ".env.local", "prod.env", "prod.tfvars", "terraform.tfstate", "secrets.yaml", "secrets.yml", "secrets.json", "secrets.toml",
    "service-account.json", "credentials", "credentials.json", ".htpasswd", ".npmrc", ".netrc", ".pypirc", "id_rsa", "id_dsa", "id_ecdsa",
    "id_ed25519", "a.pem", "a.key", "a.p12", "a.pfx", "a.ppk", "a.jks", "a.keystore", "a.der", "a.crt", "a.cer",
])
def test_no_reader_opens_a_secret_file(name, tmp_path, monkeypatch):
    repo = tmp_path / "1" / "clinic"
    repo.mkdir(parents=True)
    (repo / name).write_text("x = 1\n")
    (repo / "app.py").write_text("y = 2\n")
    monkeypatch.setattr(settings, "rca_local_repos_dir", str(tmp_path))
    assert [f.path for f in LocalRepoSource(1, "clinic").snapshot().files] == ["app.py"]
    assert not readable(f"deploy/{name}")


def test_a_github_folder_with_nothing_to_read_says_so():
    class Client:
        async def resolve_commit(self, repository, ref):
            return "a" * 40

        async def tree(self, repository, commit):
            return SimpleNamespace(entries=[], truncated=False)

    source = GitHubRepoSource(Client(), "acme/clinic", "main", "agnet")
    with pytest.raises(GitHubError, match="No readable files were found under 'agnet' on branch 'main'"):
        source.snapshot()


def test_the_folder_read_is_part_of_the_version_and_the_commit_stays_last():
    assert repository_of(SNAPSHOT) == "clinic@abc"
    assert repository_of(replace(SNAPSHOT, subpath="agent/tools")) == "clinic/agent/tools@abc"


@pytest.mark.parametrize("quote", ["[REDACTED]", "[EMAIL] [PHONE]", "'[REDACTED]'"])
def test_a_quote_of_only_what_was_taken_out_is_not_verified(quote):
    assert locate(quote, f"x = {quote}\n") is None


def test_a_quote_found_in_two_places_is_not_verified():
    assert locate("return 17", "return 17\nx\nreturn 17") is None
    assert locate("if a: return 17", "if a:\n    return 17\nif a:  return 17") is None
    assert locate("return 17", "return 17; return 17\n") == (1, 1)  # one place to point at


METRIC = {"name": "saturday_hours_accuracy", "description": "Saturday hours are right", "prompt": "Saturdays are 9 AM to 1 PM."}
CONVERSATION = {"id": 11, "transcript": [{"role": "agent", "content": "Saturday we close at 5.", "start_time": 3}], "why_failed": "Wrong closing time."}
SNAPSHOT = RepoSnapshot(commit_sha="abc", files=(RepoFile("hours.py", "SATURDAY_CLOSE = 17\n", "1"),), truncated=True, source=RepoSourceKind.LOCAL,
                        repository="clinic", branch="", subpath="")


def diagnose(reply, **kw):
    seen = []

    async def call(cfg, messages, **how):
        seen.append((messages[1]["content"], how["data_class"], how["allow_source_code"]))
        return reply

    found = asyncio.run(service.diagnose_conversations([CONVERSATION], metric=METRIC, agent_prompt="Answer questions.", llm=LLMConfig("mock", "mock"), call=call, **kw))
    return found, seen[0]


REPLY = {"check_really_failed": True, "cause": "code", "runner_up": "tool", "evidence": "Saturday we close at 5.", "reason": "The code says 17.",
         "next_step": "Fix the constant.", "citations": [{"source": "code", "ref": "hours.py", "quote": "SATURDAY_CLOSE = 17"}]}


def test_the_engine_runs_on_given_conversations():
    found, (sent, data_class, allowed) = diagnose(REPLY, snapshot=SNAPSHOT, allow_source_code=True)
    assert (data_class, allowed) == ("source_code", True) and "Some files were left out" in sent and "Saturdays are 9 AM to 1 PM." in sent
    assert (found["cause"], found["category"], found["repository"], found["runner_up"]) == (Cause.CODE, "codebase", "clinic@abc", "tool")
    assert found["citations"][0]["start_line"] == 1 and [r["call_id"] for r in found["results"]] == [11]


@pytest.mark.parametrize("kw", [{"snapshot": SNAPSHOT}, {"allow_source_code": True}])
def test_the_engine_keeps_the_code_back_without_the_opt_in_and_gives_no_verdict_on_code_it_did_not_read(kw):
    found, (sent, data_class, allowed) = diagnose(REPLY, **kw)
    assert (data_class, allowed) == ("masked", False) and "SATURDAY_CLOSE" not in sent
    assert found["cause"] == "unknown" and "category" not in found and found["repository"] == "" and found["citations"] == []


@pytest.mark.parametrize("path,line,gone", [
    ("app.yaml", "api_key: dGhpc2lzYXNlY3JldDEyMw==", "dGhpc2lzYXNlY3JldDEyMw"),
    ("run.sh", "export API_KEY=dGhpc2lzYXNlY3JldDEyMw==", "dGhpc2lzYXNlY3JldDEyMw"),
    ("", "SECRET_KEY=abc123def456ghi=", "abc123def456ghi"),
    ("app.yaml", "password: p@ss=word1", "word1"),
    ("app.properties", "PASSWORD=ab,cd1234", "cd1234"),
    ("app.yaml", "password: Hunter2;xyz", "xyz"),
    ("a.js", 'const k = process.env.DB_PASSWORD || "hunter2hunter2";', "hunter2hunter2"),
    ("a.ts", 'const k = process.env.DB_PASSWORD ?? "hunter2hunter2";', "hunter2hunter2"),
    ("a.js", "const k = process.env['API_KEY'] || 'fb1';", "fb1"),
    ("a.py", 'k = os.getenv("DB_PASSWORD") or "hunter2hunter2"', "hunter2hunter2"),
    ("a.py", 'k = config("DB_PASSWORD", default="hunter2hunter2")', "hunter2hunter2"),
    ("a.py", 'k = config("DB_PASSWORD", cast=str, default="zz9")', "zz9"),
    ("A.java", 'String dbPass = "correct horse";', "correct horse"),
    ("Dockerfile", "ENV DB_PASSWORD=correcthorsebattery", "correcthorsebattery"),
    ("deploy/Dockerfile.prod", "ARG DB_PASSWORD=correcthorsebattery", "correcthorsebattery"),
])
def test_values_with_punctuation_fallbacks_and_dockerfiles_are_redacted_on_their_line(path, line, gone):
    source = f"a = 1\n{line}\nb = 2\n"
    out = redact(source, path)
    assert gone not in out and "[REDACTED]" in out
    assert out.count("\n") == 3 and out.split("\n")[0] == "a = 1" and out.split("\n")[2] == "b = 2"


@pytest.mark.parametrize("line", [
    "if password == expected:", "if token==other_token:", 'mode = os.getenv("APP_MODE") or "production"',
    "const url = process.env.API_URL || 'http://localhost';", 'compass = "north by northwest"', "password, token = first, second",
])
def test_comparisons_and_ordinary_fallbacks_stay(line):
    assert redact(line, "a.py") == line


@pytest.mark.parametrize("name", ["terraform.tfstate.backup", "prod.tfvars.json", "secrets.prod.yaml", "secrets.dev.yml", "secrets.a.json", "secrets.b.toml"])
def test_copies_of_state_and_per_stage_secrets_are_never_read(name):
    assert not readable(f"infra/{name}")


@pytest.mark.parametrize("text,quote", [
    ("return 17\n" * 12_000, "return 17"), ("return 17; " * 11_000, "return 17"),
    ("return    17\n" * 9_000, "return 17"), ("return    17; " * 8_000, "return 17"),
])
def test_a_quote_is_looked_for_in_repetitive_text_in_moments(text, quote):
    began = time.perf_counter()
    for _ in range(10):
        locate(quote, text)
    assert time.perf_counter() - began < 2
