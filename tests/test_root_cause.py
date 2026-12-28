# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Root cause analysis of an issue: what the model is told, how answers are checked and combined, the job, a person's
review, and that it is advice only: the loop drafts and releases the same with it on, off, or failing."""
import asyncio
import secrets
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
from background import worker  # noqa: F401
from app.services import loop_jobs
from app import fixer, issue_merge, root_cause
from app.config import settings
from app.db import session_scope
from app.enums import Cause, RepoSourceKind
from app.main import app
from app.models import Agent, AgentVersion, CallLog, Issue, KnowledgeDocument, Metric, Project, Score, utcnow
from app.providers.llm import LLMConfig, LLMError
from app.tracker_models import AgentRepository
from conftest import sign_in
from fastapi.testclient import TestClient

QUOTE = "Your booking is confirmed."
LLM = LLMConfig("mock", "mock")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Cause {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def answer(cause="tool", **over):
    return {"check_really_failed": True, "cause": cause, "runner_up": "not_followed", "evidence": QUOTE, "reason": "The tool failed.", "next_step": "Fix the tool.", **over}


@pytest.fixture
def model(monkeypatch):
    """The stubbed model: `replies` are used up in order, the last one stays; an exception is raised. `seen` is what it was sent."""
    m = SimpleNamespace(replies=[answer()], seen=[], sent_as=[])

    async def chat_json(llm, messages, **kw):
        assert kw["schema"] is root_cause.RootCauseReply
        m.seen.append(messages[1]["content"])
        m.sent_as.append((kw["data_class"], kw["allow_source_code"]))
        reply = m.replies.pop(0) if len(m.replies) > 1 else m.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(root_cause, "chat_json", chat_json)
    return m


TOOL_TURNS = [
    {"role": "caller", "content": "Book me for Tuesday.", "start_time": 1},
    {"role": "tool_call", "content": 'book({"day": "Tue"})', "start_time": 2, "data": {"id": "1", "name": "book", "arguments": {"day": "Tue"}}},
    {"role": "tool_result", "content": '{"error": "timeout"}', "start_time": 3, "data": {"id": "1", "name": "book", "result": '{"error": "timeout"}'}},
    {"role": "agent", "content": QUOTE, "start_time": 4},
]


def make_issue(client, conversations=1, **call):
    """An agent with one open issue on `conversations` failing conversations, oldest first: (agent id, issue id, call ids)."""
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent_id = client.post("/api/v1/agents", json={"name": f"Cause {secrets.token_hex(3)}", "provider": "vapi", "description": "Book visits for {{clinic}}."}).json()["id"]
    with session_scope() as db:
        m = Metric(project_id=pid, agent_id=agent_id, name="Real bookings", slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                   prompt="Did a tool confirm the booking?", pass_condition={"op": "==", "value": True})
        db.add(m)
        db.flush()
        ids = []
        for n in range(conversations):
            row = CallLog(**{"project_id": pid, "agent_id": agent_id, "source": "seed", "external_id": secrets.token_hex(6), "status": "completed", "success": False,
                             "transcript": TOOL_TURNS, "created_at": utcnow() - timedelta(hours=conversations - n), **call})
            db.add(row)
            db.flush()
            db.add(Score(project_id=pid, call_log_id=row.id, metric_id=m.id, metric_name=m.name, metric_type="llm_judge", eval_type="binary", status="ok",
                         value=False, passed=False, explanation="No tool confirmed it."))
            ids.append(row.id)
        issue = Issue(project_id=pid, agent_id=agent_id, title="Invented booking", kind="business", cause="invented_booking", metric_id=m.id, metric_name=m.name, status="open",
                      evidence=[{"call_id": c, "quote": QUOTE, "span": "00:04", "note": "", "metrics": [m.name]} for c in ids])
        db.add(issue)
        db.flush()
        return agent_id, issue.id, ids


def analyse(client, agent_id, issue_id):
    r = client.post(f"/api/v1/agents/{agent_id}/issues/{issue_id}/root-cause")
    assert r.status_code == 200, r.text
    return next(i for i in r.json()["issues"] if i["id"] == issue_id)["root_cause"]


def result(cause=None, error="", verified=True, call_id=1):
    return {"call_id": call_id, "metric": "m", "check_really_failed": None if error else True, "cause": cause, "runner_up": None, "evidence": f"quote {call_id}",
            "evidence_verified": verified, "reason": f"reason {call_id}", "next_step": "", "error": error}


def test_every_cause_has_a_label_and_an_owner_and_only_two_are_prompt_fixable():
    assert {c["cause"] for c in root_cause.CAUSES} == set(Cause)
    assert all(c["label"] and c["owner"] for c in root_cause.CAUSES)
    assert {c["cause"] for c in root_cause.CAUSES if c["prompt_fixable"]} == {"instruction_missing", "instruction_wrong"}


def test_the_model_is_offered_every_cause_and_told_where_a_tool_fault_ends_and_a_code_fault_begins():
    assert "- code:" in root_cause.SYSTEM and "tool or code:" in root_cause.SYSTEM
    offered = root_cause.RootCauseReply.model_json_schema()["$defs"]["Cause"]["enum"]
    assert set(offered) == set(Cause)


@pytest.mark.parametrize("cause,category", [
    ("tool", "tool_call"), ("instruction_missing", "prompt"), ("instruction_wrong", "prompt"), ("not_followed", "prompt"),
    ("caller", None), ("platform", None), ("unknown", None),
])
def test_the_category_follows_from_the_cause(client, model, cause, category):
    agent_id, issue_id, _ = make_issue(client)
    model.replies = [answer(cause)]
    found = analyse(client, agent_id, issue_id)
    assert found["cause"] == cause and found.get("category") == category and found["citations"] == []


@pytest.mark.parametrize("cause", ["code", "knowledge"])
def test_a_verdict_on_code_or_knowledge_needs_a_line_that_is_there(client, model, cause):
    agent_id, issue_id, _ = make_issue(client)
    made_up = {"source": cause, "ref": "hours.py" if cause == "code" else "Hours", "quote": "Saturdays run until 5 PM."}
    model.replies = [answer(cause, runner_up=cause, citations=[made_up, {"source": "transcript", "ref": "", "quote": QUOTE}])]
    found = analyse(client, agent_id, issue_id)
    assert found["cause"] == "unknown" and "category" not in found and found["citations"] == [] and found["runner_up"] is None
    assert found["reason"].startswith("Not enough evidence:") and found["next_step"] == "A person needs to look."


def test_the_check_and_the_knowledge_base_are_what_a_stale_document_is_found_by(client, model):
    """The rule says Saturdays 9 to 1; the agent's document still says 9 to 5."""
    agent_id, issue_id, [call_id] = make_issue(client)
    with session_scope() as db:
        issue = db.get(Issue, issue_id)
        metric = db.get(Metric, issue.metric_id)
        metric.description, metric.prompt = "Saturday hours accuracy", "The clinic is open on Saturdays from 9 AM to 1 PM."
        db.add(KnowledgeDocument(project_id=issue.project_id, agent_id=agent_id, name="kb/hours.md", kind="text", text="# Hours\n\nSaturday: 9 AM - 5 PM",
                                 bytes=30, sha256=secrets.token_hex(32)))
    model.replies = [answer("knowledge", citations=[{"source": "knowledge", "ref": "kb/hours.md", "quote": "Saturday: 9 AM - 5 PM"}])]
    found = analyse(client, agent_id, issue_id)
    [sent] = model.seen
    assert "What the check is for: Saturday hours accuracy" in sent and "from 9 AM to 1 PM" in sent and '<document name="kb/hours.md">' in sent
    assert found["cause"] == "knowledge" and found["category"] == "knowledge_base"
    [cited] = found["citations"]
    assert cited == {"source": "knowledge", "ref": "kb/hours.md", "quote": "Saturday: 9 AM - 5 PM", "start_line": 3, "end_line": 3,
                     "snippet": "Saturday: 9 AM - 5 PM", "verified": True}
    assert all("citations" not in r for r in found["results"])  # kept once, on the analysis


CODE = 'API_KEY = "sk-" "not-a-key"\ndef saturday_close(day):\n    return 17 if day == "sat" else 13\n'


def with_repository(client, tmp_path, monkeypatch, send_code=True, **issue):
    """An issue whose agent has a local repository, `hours.py` in it."""
    agent_id, issue_id, ids = make_issue(client, **issue)
    with session_scope() as db:
        project_id = db.get(Issue, issue_id).project_id
        db.add(AgentRepository(agent_id=agent_id, project_id=project_id, source=RepoSourceKind.LOCAL, repository="clinic", send_code=send_code))
    repo = tmp_path / str(project_id) / "clinic"
    repo.mkdir(parents=True)
    (repo / "hours.py").write_text(CODE.replace('"sk-" "not-a-key"', '"sk-' + "a1b2c3d4" * 4 + '"'))
    monkeypatch.setattr(settings, "rca_local_repos_dir", str(tmp_path))
    return agent_id, issue_id, ids, repo


CITED = {"source": "code", "ref": "hours.py", "quote": 'return 17 if day == "sat" else 13'}


def test_code_is_read_redacted_cited_by_line_and_analysed_again_when_it_changes(client, model, monkeypatch, tmp_path):
    agent_id, issue_id, _, repo = with_repository(client, tmp_path, monkeypatch)
    model.replies = [answer("code", evidence="def saturday_close(day):", citations=[CITED])]
    found = analyse(client, agent_id, issue_id)
    [sent] = model.seen
    assert model.sent_as == [("source_code", True)]
    assert '<file path="hours.py">' in sent and "a1b2c3d4" not in sent and 'API_KEY = "[REDACTED]"' in sent
    assert found["cause"] == "code" and found["category"] == "codebase" and found["evidence_verified"] is True
    [cited] = found["citations"]
    assert (cited["start_line"], cited["end_line"], cited["snippet"], cited["verified"]) == (3, 3, '    return 17 if day == "sat" else 13', True)
    assert found["repository"].startswith("clinic@") and len(found["repository"]) == len("clinic@") + 64

    def current() -> bool:
        with session_scope() as db:
            code = loop_jobs._code_source(db, db.get(Agent, agent_id))
            return root_cause.up_to_date(db, db.get(Issue, issue_id), root_cause.repository_of(code.snapshot()))

    assert current()
    (repo / "hours.py").write_text("def saturday_close(day):\n    return 13\n")
    assert not current()


def test_code_is_not_read_without_send_code(client, model, monkeypatch, tmp_path):
    agent_id, issue_id, _, _ = with_repository(client, tmp_path, monkeypatch, send_code=False)
    model.replies = [answer("code", citations=[CITED])]
    found = analyse(client, agent_id, issue_id)
    assert model.sent_as == [("masked", False)] and "saturday_close" not in model.seen[0]
    assert found["cause"] == "unknown" and "category" not in found and found["repository"] == ""
    assert "none of it was read" in found["reason"]


def test_code_that_cannot_be_read_is_left_out_and_said_so(client, model, monkeypatch, tmp_path):
    agent_id, issue_id, _, repo = with_repository(client, tmp_path, monkeypatch)
    repo.rename(tmp_path / "moved")
    repo.symlink_to(tmp_path / "moved")
    found = analyse(client, agent_id, issue_id)
    assert found["cause"] == "tool" and found["repository"] == "" and "symbolic link" in found["reason"]
    assert model.sent_as == [("masked", False)]
    job = client.get(f"/api/v1/agents/{agent_id}/loop").json()["jobs"]["root_cause"]
    assert job["status"] == "done" and "could not be read" in job["text"] and str(tmp_path) not in job["text"]


def test_the_model_reads_the_whole_record_the_check_the_facts_and_the_prompt(client, model):
    agent_id, issue_id, [call_id] = make_issue(client, ended_reason="customer-ended-call", latency={"turn_ms": [900, 4200]})
    found = analyse(client, agent_id, issue_id)
    [sent] = model.seen
    assert "Did a tool confirm the booking?" in sent and "No tool confirmed it." in sent
    assert '[00:02] tool_call: book({"day": "Tue"})' in sent and '[00:03] tool_result: {"error": "timeout"}' in sent
    assert "tools used: book (1)" in sent and "tools that returned an error: book (1)" in sent
    assert "why the call ended: customer-ended-call" in sent and "agent turns: 1; last to speak: agent" in sent
    assert "slower than 3 s: 1 of 2 (4.2 s)" in sent
    assert "as they are now" in sent and "Book visits for {{clinic}}." in sent
    assert (found["cause"], found["runner_up"], found["evidence"], found["evidence_verified"]) == ("tool", "not_followed", QUOTE, True)
    assert [r["call_id"] for r in found["results"]] == [call_id] and found["model"] == "mock/mock" and found["analysed_at"]


def test_the_prompt_the_call_ran_on_comes_first(client, model):
    snapshot = {"system_prompt": "You are Riley at {{branch}}.", "tools": [{"name": "book"}, {"name": "cancel"}]}
    agent_id, issue_id, _ = make_issue(client, agent_snapshot=snapshot)
    model.replies = [answer("instruction_wrong", evidence="You are   Riley\nat")]
    found = analyse(client, agent_id, issue_id)
    [sent] = model.seen
    assert "exactly as the platform sent them for this call" in sent and "You are Riley" in sent and "Book visits" not in sent
    assert "tools the agent had: book, cancel" in sent and "left unfilled in the instructions: branch" in sent
    assert found["evidence_verified"] is True  # a quote from the prompt counts, spacing aside


def test_what_the_platform_did_not_give_is_not_reported():
    call = CallLog(transcript=[{"role": "caller", "content": "Hi"}, {"role": "agent", "content": "Hello {{name}}"}], latency={}, ended_reason="", dynamic_variables={})
    told = root_cause.facts(call, "Greet {{name}}.", sent=False, config={})
    assert "why the call ended: not reported" in told and "tools the agent had: not reported" in told
    assert "none in the record (the platform may not have reported them)" in told
    assert "slower than 3 s: not reported" in told
    assert "left unfilled in the instructions: not reported" in told  # a template: whether it was filled is unknown
    assert "the agent spoke unfilled: name" in told
    call.dynamic_variables = {"name": "Asha"}
    assert "no value reported for this call: clinic" in root_cause.facts(call, "Greet {{name}} at {{clinic}}.", sent=False, config={})


@pytest.mark.parametrize("value,failed", [
    ({"error": "x"}, True), ('{"success": false}', True), ({"data": [{"error": "x"}]}, True), ("Error: not found", True), ({"status": "failed"}, True),
    ({"error": None, "slots": []}, False), ("No errors found", False), ({"status": "ok"}, False), (None, False), ("[]", False),
])
def test_a_tool_result_that_says_it_failed(value, failed):
    assert root_cause._has_error(value) is failed


def test_a_quote_that_is_not_there_is_kept_but_unverified(client, model):
    agent_id, issue_id, _ = make_issue(client)
    model.replies = [answer(evidence="I never said this.")]
    found = analyse(client, agent_id, issue_id)
    assert found["cause"] == "tool" and found["evidence"] == "I never said this." and found["evidence_verified"] is False


def test_the_verdict_on_the_check_and_the_cause_must_agree(client, model):
    agent_id, issue_id, _ = make_issue(client)
    model.replies = [answer("tool", check_really_failed=False)]
    assert analyse(client, agent_id, issue_id)["cause"] == "no_failure"
    model.replies = [answer("no_failure")]
    assert analyse(client, agent_id, issue_id)["cause"] == "unknown"


def test_an_issue_reads_its_three_newest_conversations(client, model):
    agent_id, issue_id, ids = make_issue(client, conversations=5)
    found = analyse(client, agent_id, issue_id)
    assert [r["call_id"] for r in found["results"]] == ids[:1:-1] and len(model.seen) == 3


def test_the_majority_names_the_cause_and_a_tie_or_errors_do_not():
    combined = root_cause.combine([result("caller", call_id=1), result("tool", verified=False, call_id=2), result("tool", call_id=3)], "m")
    assert combined["cause"] == "tool" and combined["reason"] == "reason 3"  # the one with a verified quote
    assert root_cause.combine([result("tool"), result("tool"), result(error="boom")], "m")["cause"] == "tool"
    for tie in ([result("tool"), result("caller")], [result("tool"), result("caller"), result("platform")], [result("tool"), result(error="boom")]):
        assert root_cause.combine(tie, "m")["cause"] == "unknown"
    failed = root_cause.combine([result("tool"), result(error="boom"), result(error="boom")], "m")
    assert failed["cause"] == "unknown" and "2 of 3 could not be analysed: boom" in failed["reason"]


def test_a_model_error_is_an_error_never_a_cause(client, model):
    for bad in (LLMError("overloaded"), {"passed": True}):
        agent_id, issue_id, _ = make_issue(client)
        model.replies = [bad]
        found = analyse(client, agent_id, issue_id)
        assert found["cause"] == "unknown" and found["results"][0]["cause"] is None and found["results"][0]["error"]
        assert client.post(f"/api/v1/agents/{agent_id}/issues/{issue_id}/root-cause/review", json={"correct": True}).status_code == 409  # nothing to judge


def test_an_analysis_that_got_no_answer_does_not_replace_a_good_one(client, model):
    agent_id, issue_id, _ = make_issue(client)
    good = analyse(client, agent_id, issue_id)
    model.replies = [LLMError("overloaded")]
    r = client.post(f"/api/v1/agents/{agent_id}/issues/{issue_id}/root-cause")
    data = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert r.status_code == 502 and data["jobs"]["root_cause"]["status"] == "failed" and "nothing was changed" in data["jobs"]["root_cause"]["error"]
    assert data["issues"][0]["root_cause"] == good


@pytest.mark.parametrize("snapshot,config,said", [
    ({"tools": [{"name": "book"}]}, {"tools": [], "synced_at": "2026-12-22T10:00:00"}, "had: book"),  # the call's own list wins
    ({}, {"tools": [], "synced_at": "2026-12-22T10:00:00"}, "last synced from its platform (2026-12-22) it had: none"),
    ({}, {"tools": [{"name": "book"}, {"name": "cancel"}], "synced_at": "2026-12-22T10:00:00"}, "it had: book, cancel"),
    ({}, {"tools": []}, "had: not reported"),  # never synced: an empty list says nothing
    ({}, {}, "had: not reported"),
])
def test_the_tools_the_agent_had_come_from_the_call_or_the_last_sync(snapshot, config, said):
    call = CallLog(transcript=[], agent_snapshot=snapshot, latency={}, ended_reason="", dynamic_variables={})
    assert said in root_cause.facts(call, "", sent=False, config=config)


def test_an_analysis_does_not_touch_the_issues_updated_at(client, model):
    """loop_stages reads updated_at as the time of an old release."""
    agent_id, issue_id, _ = make_issue(client)
    with session_scope() as db:
        before = db.get(Issue, issue_id).updated_at
    analyse(client, agent_id, issue_id)
    client.post(f"/api/v1/agents/{agent_id}/issues/{issue_id}/root-cause/review", json={"correct": True})
    with session_scope() as db:
        issue = db.get(Issue, issue_id)
        assert issue.root_cause["review"]["correct"] is True and issue.updated_at == before


def test_reviews_are_counted_and_outlive_a_new_analysis(client, model):
    agent_id, issue_id, _ = make_issue(client)
    url = f"/api/v1/agents/{agent_id}/issues/{issue_id}/root-cause/review"
    assert client.post(url, json={"correct": True}).status_code == 409  # nothing to review yet
    analyse(client, agent_id, issue_id)
    assert client.post(url, json={"correct": False, "actual_cause": "tool"}).status_code == 422  # what it said is not a correction
    assert client.post(url, json={"correct": False, "actual_cause": "gremlins"}).status_code == 422
    assert client.post(url, json={"correct": True}).json()["root_cause_reviews"] == {"reviewed": 1, "right": 1}
    data = client.post(url, json={"correct": False, "actual_cause": "knowledge"}).json()  # a change of mind replaces it
    review = data["issues"][0]["root_cause"]["review"]
    assert data["root_cause_reviews"] == {"reviewed": 1, "right": 0}
    assert (review["cause"], review["actual_cause"]) == ("tool", "knowledge") and "@" in review["by"] and review["at"]

    found = analyse(client, agent_id, issue_id)
    assert found["review"] is None and found["past_reviews"] == [review]
    assert client.post(url, json={"correct": True}).json()["root_cause_reviews"] == {"reviewed": 2, "right": 1}


def test_a_merge_keeps_every_review(client, model):
    agent_id, first, _ = make_issue(client)
    with session_scope() as db:
        a = db.get(Issue, first)
        twin = Issue(project_id=a.project_id, agent_id=agent_id, title=a.title, kind=a.kind, cause="made_up_booking", metric_id=a.metric_id, metric_name=a.metric_name, status="open", evidence=a.evidence)
        db.add(twin)
        db.flush()
        second = twin.id
    for i in (first, second):
        analyse(client, agent_id, i)
        client.post(f"/api/v1/agents/{agent_id}/issues/{i}/root-cause/review", json={"correct": True})
    with session_scope() as db:
        assert asyncio.run(issue_merge.consolidate(db, db.get(Agent, agent_id), None)) == 1
    data = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert [i["id"] for i in data["issues"]] == [first] and data["root_cause_reviews"] == {"reviewed": 2, "right": 2}


def test_another_project_cannot_analyse_or_review(client, model):
    agent_id, issue_id, _ = make_issue(client)
    other_agent, _, _ = make_issue(client)
    url = "/api/v1/agents/{}/issues/{}/root-cause"
    assert client.post(url.format(other_agent, issue_id)).status_code == 404  # an issue of another agent
    with TestClient(app) as stranger:
        sign_in(stranger, f"Stranger {secrets.token_hex(3)}")
        assert stranger.post(url.format(agent_id, issue_id)).status_code == 404
        assert stranger.post(url.format(agent_id, issue_id) + "/review", json={"correct": True}).status_code == 404
    assert model.seen == []


def test_an_issue_whose_conversations_are_gone_is_refused(client, model):
    agent_id, issue_id, _ = make_issue(client)
    with session_scope() as db:
        db.get(Issue, issue_id).evidence = [{"call_id": 2_000_000_000, "quote": "", "span": "", "note": ""}]
    assert client.post(f"/api/v1/agents/{agent_id}/issues/{issue_id}/root-cause").status_code == 409


def test_it_runs_in_the_background_and_a_second_issue_waits_its_turn(client, model, monkeypatch):
    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    agent_id, first, _ = make_issue(client)
    with session_scope() as db:
        a = db.get(Issue, first)
        twin = Issue(project_id=a.project_id, agent_id=agent_id, title="Other", kind=a.kind, cause="other", metric_id=a.metric_id, metric_name=a.metric_name, status="open", evidence=a.evidence)
        db.add(twin)
        db.flush()
        second = twin.id
    gate = {"open": False}
    real = root_cause.analyse

    async def held(case, llm):
        while not gate["open"]:
            await asyncio.sleep(0.01)
        return await real(case, llm)

    monkeypatch.setattr(root_cause, "analyse", held)
    url = f"/api/v1/agents/{agent_id}/issues/{{}}/root-cause"
    try:
        job = client.post(url.format(first)).json()["jobs"]["root_cause"]
        assert job["status"] == "running" and job["issue_ids"] == [first]
        assert client.post(url.format(first)).status_code == 409
        assert client.post(url.format(first) + "/review", json={"correct": True}).status_code == 409
        assert client.post(url.format(second)).json()["jobs"]["root_cause"]["queued"] == [second]
    finally:
        gate["open"] = True
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        data = client.get(f"/api/v1/agents/{agent_id}/loop").json()
        if all(i["root_cause"] for i in data["issues"]) and data["jobs"]["root_cause"]["status"] == "done":
            break
        time.sleep(0.05)
    assert [i["root_cause"]["cause"] for i in data["issues"]] == ["tool", "tool"]
    assert data["jobs"]["root_cause"]["issue_ids"] == [second] and data["jobs"]["root_cause"]["text"] == "Analysed the cause of 1 issue"


@pytest.fixture
def setting(client):
    yield lambda on: client.patch("/api/v1/loop/settings", json={"root_cause": on})
    assert client.patch("/api/v1/loop/settings", json={"root_cause": False}).status_code == 200


def _stub_loop(monkeypatch):
    """Find issues, drafting and replay without a model; returns what the drafter was given."""
    drafted = []

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        return [{"cause": "invented_booking", "title": "Invented booking", "kind": "business", "metric_id": failed[0]["metric_id"], "metric_name": failed[0]["metric_name"],
                 "metric_names": [failed[0]["metric_name"]], "quote": QUOTE, "span": "00:04", "note": "Invented."}]

    async def propose(prompt, issues, llm, guidance="", findings="", first_message=""):
        drafted.append((prompt, [(i.title, i.kind, i.status, [e["quote"] for e in i.evidence]) for i in issues], guidance, findings, first_message))
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": "Never invent a booking.", "why": "."} for i in issues], "Real bookings."

    async def replay(db, calls, controls, issues, prompt, llm, first_message=""):
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in issues]
        return {"call_ids": [c.id for c in calls], "control_ids": [], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []}}

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", replay)
    return drafted


def _whole_chain(client, monkeypatch) -> tuple:
    """Find issues, then the automatic chain, on a fresh agent: everything the loop decided, without ids and times."""
    drafted = _stub_loop(monkeypatch)
    chained = []
    monkeypatch.setattr(loop_jobs, "start_auto", lambda agent_id, project_id: chained.append(agent_id) or True)
    agent_id, issue_id, _ = make_issue(client)
    with session_scope() as db:
        pid = db.get(Issue, issue_id).project_id
        db.delete(db.get(Issue, issue_id))
    r = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    assert r.status_code == 200, r.text
    asyncio.run(loop_jobs.auto_chain(agent_id, pid))
    data = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    with session_scope() as db:
        versions = [(v.number, v.status, v.source, v.prompt, len(v.issue_ids or []), len(v.hunks or [])) for v in db.query(AgentVersion).filter_by(agent_id=agent_id).order_by(AgentVersion.number)]
    states = [(v["green"], v["uat_status"], v["releasable"]) for v in data["versions"]]
    issues = [(i["title"], i["cause"], i["kind"], i["status"], i["stage"]) for i in data["issues"]]
    job = data["jobs"]["diagnose"]
    return (len(chained), drafted, versions, states, issues, job["status"], job["text"], data["auto"]["state"], len(data["escalated"])), data["issues"][0]["root_cause"]


def test_switching_it_on_leaves_drafting_and_release_unchanged(client, model, monkeypatch, setting):
    monkeypatch.setattr(settings, "loop_auto", True)
    off, nothing = _whole_chain(client, monkeypatch)
    assert nothing is None and model.seen == []  # off by default: no model call is spent
    assert off[0] == 1 and len(off[1]) == 1 and off[3][-1][0] is True  # the chain ran, drafted and replayed

    assert setting(True).json()["root_cause"] is True
    on, found = _whole_chain(client, monkeypatch)
    assert found["cause"] == "tool"  # not a prompt problem, and still drafted: it is advice only
    assert on == off

    model.replies = [RuntimeError("the analysis broke")]
    assert _whole_chain(client, monkeypatch)[0] == off


def test_a_failed_analysis_never_fails_find_issues(client, model, monkeypatch, setting):
    _stub_loop(monkeypatch)
    monkeypatch.setattr(settings, "loop_auto", False)
    setting(True)

    def broken(*a, **k):
        raise RuntimeError("no analysis today")

    monkeypatch.setattr(root_cause, "cases", broken)
    agent_id, issue_id, _ = make_issue(client)
    jobs = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).json()["jobs"]
    assert jobs["diagnose"]["status"] == "done" and jobs["diagnose"]["updated"] == 1
    assert jobs["root_cause"]["status"] == "failed" and "no analysis today" in jobs["root_cause"]["error"]
    monkeypatch.setattr(root_cause, "up_to_date", broken)  # before the job even starts
    assert client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).json()["jobs"]["diagnose"]["status"] == "done"


def test_find_issues_analyses_again_only_when_there_is_something_new_to_read(client, model, monkeypatch, setting):
    _stub_loop(monkeypatch)
    monkeypatch.setattr(settings, "loop_auto", False)
    setting(True)
    agent_id, _, _ = make_issue(client)
    for _ in range(2):
        assert client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).status_code == 200
    assert len(model.seen) == 1
    assert client.get(f"/api/v1/agents/{agent_id}/loop/diagnose/estimate").json()["root_cause"] is True


def test_find_issues_analyses_at_most_a_few_issues_by_itself(client, model, monkeypatch, setting):
    monkeypatch.setattr(root_cause, "AUTO_ISSUES", 2)
    agent_id, issue_id, [call_id] = make_issue(client)
    with session_scope() as db:
        one = db.get(Issue, issue_id)
        pid = one.project_id
        more = [Issue(project_id=pid, agent_id=agent_id, title=f"Other {n}", kind="business", cause=f"other_{n}", metric_id=one.metric_id, metric_name=one.metric_name,
                      status="open", evidence=one.evidence) for n in range(3)]
        db.add_all(more)
        db.flush()
        ids = [issue_id, *(i.id for i in more)]
    asyncio.run(loop_jobs._explain(agent_id, pid, ids))
    with session_scope() as db:
        assert [db.get(Issue, i).root_cause is not None for i in ids] == [True, True, False, False]


def test_the_two_settings_do_not_change_each_other(client, setting):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    assert client.get("/api/v1/loop/settings").json()["root_cause"] is False
    before = client.get("/api/v1/loop/settings").json()
    assert setting(True).json() == {**before, "root_cause": True}  # auto still follows the server default
    with session_scope() as db:
        assert "loop_auto" not in db.get(Project, pid).settings
    assert setting("yes").status_code == 422
    member = TestClient(app)
    with member:
        sign_in(member, client.get("/api/v1/auth/me").json()["project"]["name"], role="member")
        assert member.patch("/api/v1/loop/settings", json={"root_cause": False}).status_code == 403
