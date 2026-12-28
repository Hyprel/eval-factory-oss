# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Track 9: a root cause whose only conversation was deleted has a blank title (services/deletion.py clears it, because the title
was written from that conversation). When Find issues later matches a new finding to that root cause, the finding's title fills
the blank. A title that is not blank is never replaced, and only the root cause the finding matched is touched.

Written from the track contract alone. The model call is faked as tests/test_loop_jobs.py fakes it (`fixer.diagnose`); the
blank title is reached the way a person reaches it: Find issues opens the root cause, then its only conversation is deleted."""
import asyncio
import re
import secrets
import sys
import types
from datetime import timedelta
from pathlib import Path

import pytest
from app import fixer, loop_stages, stack, voicesim
from app.config import settings
from app.db import session_scope
from app.models import Agent, CallLog, Issue, SimRun, utcnow
from app.providers.llm import LLMConfig
from app.services import loop_jobs, scoring, sim_jobs
from app.services import recording as recording_service

sys.path.insert(0, str(Path(__file__).parent))
from test_b2_1_support import client  # noqa: E402, F401
from test_b2_5_support import one, pg, shop  # noqa: E402, F401

QUOTE = "Fees are roughly a few hundred."


@pytest.fixture(autouse=True)
def a_model_that_is_faked(monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)
    monkeypatch.setattr(loop_jobs, "_llm", lambda db, p: LLMConfig("mock", "synthetic", "key"))
    monkeypatch.setattr(stack, "require_secret", lambda *a, **k: types.SimpleNamespace(value="key", meta={}))
    monkeypatch.setattr(loop_jobs.settings, "loop_auto", False)


SAYS: dict[int, tuple[str, str]] = {}  # conversation id -> (cause slug, title) the faked model finds in it


@pytest.fixture(autouse=True)
def the_model_says(monkeypatch):
    SAYS.clear()

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        cause, title = SAYS[call.id]
        return [{"cause": cause, "title": title, "kind": "business", "metric_id": failed[0]["metric_id"], "metric_name": failed[0]["metric_name"],
                 "metric_names": [failed[0]["metric_name"]], "quote": QUOTE, "span": "00:01", "note": "It did not help."}]

    monkeypatch.setattr(fixer, "diagnose", diagnose)


def failing(shop, agent: int, cause: str, title: str) -> int:  # noqa: F811
    """A failed conversation of `agent`, in which the faked model will find the root cause `cause`, titled `title`."""
    call = shop.conv(utcnow() - timedelta(days=40), ("user", "I am cross and my order is late."), ("assistant", "I cannot help."))
    pg("UPDATE call_logs SET agent_id = :a WHERE id = :c", a=agent, c=call)
    metric = shop.metric(f"Helpful {call}", prompt="Did it help?", role="deciding")  # only a Deciding metric fails a conversation
    shop.plant(call, metric, "fail")
    SAYS[call] = (cause, title)
    return call


def find_issues(shop, agent: int, call: int) -> None:  # noqa: F811
    """Press Find issues on one conversation. The job runs inside the request here (conftest sets RUN_INLINE)."""
    answer = shop.client.post(f"/api/v1/agents/{agent}/loop/diagnose", json={"call_ids": [call]}, headers=shop.headers)
    assert answer.status_code == 200, f"Find issues answered {answer.status_code}: {answer.text[:400]}"
    job = answer.json()["jobs"]["diagnose"]
    assert job["status"] == "done", f"Find issues did not finish: {job}"


def titles(agent: int) -> dict[str, str]:
    """cause slug -> title, for the agent's root causes."""
    return {cause: title for cause, title in pg("SELECT cause, title FROM issues WHERE agent_id = :a", a=agent)}


def cited(agent: int, cause: str) -> set[int]:
    return {e["call_id"] for (evidence,) in pg("SELECT evidence FROM issues WHERE agent_id = :a AND cause = :c", a=agent, c=cause) for e in evidence}


def root_cause_with_a_deleted_conversation(shop, agent: int, cause: str, title: str) -> int:  # noqa: F811
    """A root cause found in one conversation, then that conversation deleted: the root cause is left with a blank title."""
    call = failing(shop, agent, cause, title)
    find_issues(shop, agent, call)
    assert titles(agent)[cause] == title, "setup: Find issues should have opened the root cause under the model's title"
    shop.ask("DELETE", f"/calls/{call}")
    assert not one("SELECT count(*) FROM call_logs WHERE id = :c", c=call), "setup: the conversation should be gone"
    assert titles(agent)[cause] == "", "setup: a root cause left with no conversation should have lost its title (this is what the track reads as 'blank')"
    return call


def test_a_new_finding_fills_the_blank_title_of_the_root_cause_it_matches(shop):  # noqa: F811
    agent = shop.agent("Asha")
    root_cause_with_a_deleted_conversation(shop, agent, "ignored_caller", "Ignored the caller")
    again = failing(shop, agent, "ignored_caller", "Ignored the caller twice")
    find_issues(shop, agent, again)
    assert one("SELECT count(*) FROM issues WHERE agent_id = :a", a=agent) == 1, "the finding should have matched the existing root cause, not opened another"
    assert cited(agent, "ignored_caller") == {again}
    assert titles(agent) == {"ignored_caller": "Ignored the caller twice"}, "the finding's title should fill the blank one"


def test_a_title_that_is_not_blank_is_never_replaced(shop):  # noqa: F811
    agent = shop.agent("Asha")
    first = failing(shop, agent, "ignored_caller", "Ignored the caller")
    find_issues(shop, agent, first)
    second = failing(shop, agent, "ignored_caller", "Hung up on the caller")
    find_issues(shop, agent, second)
    assert cited(agent, "ignored_caller") == {first, second}, "the finding should have matched the existing root cause"
    assert titles(agent) == {"ignored_caller": "Ignored the caller"}


def test_only_the_blank_root_cause_the_finding_matched_is_filled(shop):  # noqa: F811
    agent = shop.agent("Asha")
    root_cause_with_a_deleted_conversation(shop, agent, "ignored_caller", "Ignored the caller")
    kept = failing(shop, agent, "wrong_fee", "Quoted the wrong fee")
    find_issues(shop, agent, kept)
    assert titles(agent) == {"ignored_caller": "", "wrong_fee": "Quoted the wrong fee"}, "setup"

    # a finding for the root cause that has a title: it keeps that title, and the other one stays blank, as nothing matched it
    third = failing(shop, agent, "wrong_fee", "Gave a fee that was wrong")
    find_issues(shop, agent, third)
    assert cited(agent, "wrong_fee") == {kept, third}
    assert titles(agent) == {"ignored_caller": "", "wrong_fee": "Quoted the wrong fee"}

    # a finding for the blank one fills that one only
    fourth = failing(shop, agent, "ignored_caller", "Ignored the caller again")
    find_issues(shop, agent, fourth)
    assert cited(agent, "ignored_caller") == {fourth}
    assert titles(agent) == {"ignored_caller": "Ignored the caller again", "wrong_fee": "Quoted the wrong fee"}


ONLINE_EVAL = re.compile(r"online[\s-]*evals?", re.IGNORECASE)


def an_issue(shop, agent: int, cause: str, title: str) -> int:  # noqa: F811
    with session_scope() as db:
        issue = Issue(project_id=shop.project_id, agent_id=agent, title=title, kind="business", cause=cause, metric_name="", evidence=[], status="open")
        db.add(issue)
        db.flush()
        return issue.id


def the_title_of(issue: int) -> str:
    return one("SELECT title FROM issues WHERE id = :i", i=issue)


def rca_step_of(shop, agent: int, issue: int) -> str:  # noqa: F811
    rows = [r for r in shop.ask("GET", "/loop/issues", params={"agent_id": agent})["items"] if r["id"] == issue]
    assert len(rows) == 1, f"GET /loop/issues lists root cause {issue} {len(rows)} times"
    return next(s["detail"] for s in rows[0]["progress"] if s["key"] == "rca")


def timeline_of(shop, call: int) -> dict:  # noqa: F811
    return shop.ask("GET", f"/loop/items/{call}")


def test_the_step_text_of_a_root_cause_that_lost_its_only_conversation_reads_the_fallback(shop):  # noqa: F811
    agent = shop.agent("Asha")
    root_cause_with_a_deleted_conversation(shop, agent, "ignored_caller", "Ignored the caller")
    issue = one("SELECT id FROM issues WHERE agent_id = :a", a=agent)
    assert rca_step_of(shop, agent, issue) == f"Root cause #{issue}"


def test_the_timeline_of_a_conversation_names_a_blank_root_cause_by_its_number(shop):  # noqa: F811
    agent = shop.agent("Asha")
    call = failing(shop, agent, "wrong_fee", "Quoted the wrong fee")
    find_issues(shop, agent, call)
    issue = one("SELECT id FROM issues WHERE agent_id = :a", a=agent)
    # with its title, as a control: what the timeline says today
    texts = [e["text"] for e in timeline_of(shop, call)["events"] if e["type"] == "rca"]
    assert texts == ["Root cause logged: Quoted the wrong fee"], "setup"
    # the title is blank while a live conversation still cites the root cause
    pg("UPDATE issues SET title = '' WHERE id = :i", i=issue)
    detail = timeline_of(shop, call)
    events = [e["text"] for e in detail["events"]]
    logged = [t for t in events if t.startswith("Root cause logged")]
    assert len(logged) == 1, f"the timeline has {len(logged)} lines that say a root cause was logged: {events}"
    assert logged[0].removeprefix("Root cause logged:").strip() == f"Root cause #{issue}", f"the timeline line reads {logged[0]!r}"
    assert next(s["detail"] for s in detail["progress"] if s["key"] == "rca") == f"Root cause #{issue}"
    assert rca_step_of(shop, agent, issue) == f"Root cause #{issue}"


def test_the_recheck_after_a_release_refills_only_the_blank_root_cause_it_matches(shop):  # noqa: F811
    asha, ravi = shop.agent("Asha"), shop.agent("Ravi")
    blank = an_issue(shop, asha, "ignored_caller", "")
    kept = an_issue(shop, asha, "wrong_fee", "Quoted the wrong fee")
    others = an_issue(shop, ravi, "ignored_caller", "")
    call = failing(shop, asha, "ignored_caller", "unused")

    def file(cause: str, title: str) -> bool:
        found = {"cause": cause, "title": title, "kind": "business", "metric_id": None, "metric_name": "", "metric_names": [], "quote": QUOTE, "span": "00:01", "note": "It did not help."}
        with session_scope() as db:
            return loop_stages._file_finding(db, db.get_one(Agent, asha), [], db.get_one(CallLog, call), found)

    file("wrong_fee", "Gave a fee that was wrong")
    assert (the_title_of(blank), the_title_of(kept), the_title_of(others)) == ("", "Quoted the wrong fee", ""), "a finding for a root cause that has a title changed something"
    file("ignored_caller", "Ignored the caller again")
    assert the_title_of(blank) == "Ignored the caller again", "the finding's title should fill the blank root cause"
    assert the_title_of(kept) == "Quoted the wrong fee"
    assert the_title_of(others) == "", "another agent's blank root cause was touched"
    file("ignored_caller", "Said something else")
    assert the_title_of(blank) == "Ignored the caller again", "a title that is not blank was replaced"


def test_the_timeline_of_a_conversation_does_not_say_online_eval(shop):  # noqa: F811
    agent = shop.agent("Asha")
    call = failing(shop, agent, "wrong_fee", "Quoted the wrong fee")
    detail = timeline_of(shop, call)
    events = [e["text"] for e in detail["events"]]
    assert any(t.startswith("Conversation received") for t in events) and len(events) >= 2, f"setup: the timeline is {events}"
    assert [t for t in events if ONLINE_EVAL.search(t)] == [], "the timeline still says 'Online eval'"


def test_the_log_of_a_simulated_call_does_not_say_online_eval(shop, monkeypatch):  # noqa: F811
    agent = shop.agent("Asha")
    with session_scope() as db:
        db.get_one(Agent, agent).provider = "elevenlabs"
        db.get_one(Agent, agent).provider_config = {"agent_id": "prod_agent"}
        sim = SimRun(project_id=shop.project_id, agent_id=agent, environment="production", purpose="confirm", version_number=2, scenario="s", script=["Hello."], variables={})
        db.add(sim)
        db.flush()
        sim_id = sim.id

    async def place_call(*_a, **_k):
        return {"conversation_id": f"conv_{secrets.token_hex(4)}"}

    async def wait_for_conversation(_c, conversation_id, _log=None):
        return {"conversation_id": conversation_id, "agent_id": "prod_agent", "status": "done", "metadata": {"call_duration_secs": 5},
                "transcript": [{"role": "agent", "message": "Hello.", "time_in_call_secs": 0}, {"role": "user", "message": "Refund?", "time_in_call_secs": 2}]}

    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(voicesim, "place_call", place_call)
    monkeypatch.setattr(voicesim, "wait_for_conversation", wait_for_conversation)
    monkeypatch.setattr(recording_service, "_fetch_recording", nothing)
    monkeypatch.setattr(scoring, "score_now", nothing)
    assert asyncio.run(sim_jobs.run_sim(sim_id)) is not None, "the simulated call did not finish"
    with session_scope() as db:
        lines = [line["text"] for line in db.get_one(SimRun, sim_id).log]
    assert any(t.startswith("Scoring the conversation") for t in lines) and len(lines) >= 3, f"setup: the log is {lines}"
    assert [t for t in lines if ONLINE_EVAL.search(t)] == [], "the simulation's log still says 'online eval'"
