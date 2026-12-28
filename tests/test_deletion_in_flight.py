# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A conversation is deleted while something that has read it is still busy with it, mostly because a model is asked, and saves
its result afterwards (docs/backend/app/deletion.md, "It stays deleted"). No word of it may come back.

`how`: the button, or the nightly run with a limit the conversation is past. `when`: the work saves before the clean-up jobs of
the deletion ran ("early"), or after both of them ("late")."""
import asyncio
import json
import secrets
import sys
import types
from datetime import timedelta
from pathlib import Path

import pytest
from app import fixer, insights, issue_merge, loop_stages, memory, root_cause, stack, tasks, telemetry, voicesim
from app.config import settings
from app.db import session_scope
from app.models import AgentVersion, Issue, utcnow
from app.providers.llm import LLMConfig
from app.services import deletion, evidence, loop_jobs, scoring, sim_jobs
from held import Hold, Work, after_statement, at_once

sys.path.insert(0, str(Path(__file__).parent / "contract"))
from test_b2_1_support import client  # noqa: E402, F401
from test_b2_5_support import leftovers, one, pg, retained, shop  # noqa: E402, F401

MODEL = LLMConfig("anthropic", "synthetic", "key")
HOW = pytest.mark.parametrize("how", ["button", "night"])
WHEN = pytest.mark.parametrize("when", ["early", "late"])


@pytest.fixture(autouse=True)
def a_model_that_is_not_the_mock(monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)
    monkeypatch.setattr(stack, "judge_llm", lambda db, project, override=None: MODEL)
    monkeypatch.setattr(stack, "require_secret", lambda *a, **k: types.SimpleNamespace(value="key", meta={}))


def word() -> str:
    """A phrase that occurs nowhere else."""
    return f"zebra{secrets.token_hex(6)}"


def failing(shop, words: str, agent: int = 0) -> tuple[int, int, int]:  # noqa: F811
    """A failed conversation, 40 days old, in which the caller said `words`: (agent, conversation, metric)."""
    agent = agent or shop.agent("Asha")
    call = shop.conv(utcnow() - timedelta(days=40), ("user", f"I am {words} and my order is late."), ("assistant", "I cannot help."))
    pg("UPDATE call_logs SET agent_id = :a WHERE id = :c", a=agent, c=call)
    metric = shop.metric(f"Helpful {call}", prompt="Did it help?", role="deciding")
    shop.plant(call, metric, "fail")
    assert one("SELECT success FROM call_logs WHERE id = :c", c=call) is False
    return agent, call, metric


def noted(shop, call: int, phrase: str) -> int:  # noqa: F811
    return shop.ask("POST", f"/calls/{call}/sme", json={"reason": f"It ignored {phrase}."}, headers=shop.person("expert@example.test"))["note"]["id"]


def an_issue(shop, agent: int, metric: int, *cites: tuple[int, str], **fields) -> int:  # noqa: F811
    with session_scope() as db:
        issue = Issue(**{"project_id": shop.project_id, "agent_id": agent, "title": "Synthetic", "cause": "synthetic", "metric_id": metric, "metric_name": name_of(metric),
                         "evidence": [], **fields})
        db.add(issue)
        db.flush()
        evidence.add_evidence(db, issue.id, [{"call_id": c, "quote": quote, "span": "", "note": "", "metrics": []} for c, quote in cites])
        return issue.id


def a_version(shop, agent: int, status: str, issue: int, **fields) -> int:  # noqa: F811
    with session_scope() as db:
        db.add(AgentVersion(project_id=shop.project_id, agent_id=agent, number=2, prompt="Be kind.", status=status, source="fix", issue_ids=[issue], **fields))
    return 2


def name_of(metric: int) -> str:
    return one("SELECT name FROM metrics WHERE id = :m", m=metric)


def finding(metric: int, quote: str, note: str = "It did not help.") -> dict:
    return {"metrics": [name_of(metric)], "cause": "ignored", "title": "Ignored the caller", "kind": "business", "quote": quote, "note": note}


def delete(shop, call: int, how: str) -> None:  # noqa: F811
    if how == "button":
        shop.ask("DELETE", f"/calls/{call}")
    else:
        pg("UPDATE projects SET retention_days = 30, settings = CAST(:s AS json) WHERE id = :p", p=shop.project_id, s=json.dumps({"retention_includes_labelled": True}))
        retained("delete_expired")
    assert not one("SELECT count(*) FROM call_logs WHERE id = :c", c=call)


def clean_up() -> None:
    """The two jobs of a deletion. This file has no worker, so that it decides when they run."""
    for (deleted_id,) in pg("SELECT id FROM deleted_conversations WHERE files_removed_at IS NULL ORDER BY id"):
        with session_scope() as db:
            deletion.purge_conversation(db, deleted_id)
    retained("purge_deleted")


def night() -> None:
    for step in tasks.CLEANING:
        retained(step.__name__)


def deleted_meanwhile(shop, call: int, hold: Hold, work, phrase: str, how: str = "button", when: str = "early"):  # noqa: F811
    """`work` waits in `hold`, the conversation is deleted, `work` saves. Then no word is left, also after a night. What it returned."""
    busy = Work(work)
    busy.reaches(hold)
    delete(shop, call, how)
    if when == "late":
        clean_up()
    assert not leftovers(phrase)
    hold.go.set()
    out = busy.end()
    assert not leftovers(phrase), "it came back"
    clean_up()
    night()
    assert not leftovers(phrase)
    return out


# rules learned from experts' notes


@HOW
@WHEN
def test_a_rule_is_not_learned_from_a_deleted_note(shop, monkeypatch, how, when):  # noqa: F811
    phrase = word()
    agent, call, _ = failing(shop, "Asha")
    other, theirs = failing(shop, "Ravi", agent)[1], word()
    notes = [noted(shop, call, phrase), noted(shop, other, theirs)]
    if how == "night":  # the other conversation is not past the limit
        pg("UPDATE call_logs SET started_at = now() WHERE id = :c", c=other)
    hold = Hold({"memories": [{"text": f"Never ignore {phrase}", "applies_to": "both", "note_ids": notes[:1]}, {"text": "Be patient", "applies_to": "both", "note_ids": notes}]})
    monkeypatch.setattr(memory, "chat_json", hold)
    out = deleted_meanwhile(shop, call, hold, lambda: shop.ask("POST", "/memories/optimize", json={"agent_id": agent}), phrase, how, when)
    assert out["created"] == 1
    assert [tuple(r) for r in pg("SELECT text, note_ids, enabled FROM memories WHERE project_id = :p", p=shop.project_id)] == [("Be patient", notes[1:], True)]


def test_a_delete_waits_for_rules_that_are_being_saved(shop, monkeypatch):  # noqa: F811
    """They are written and not committed yet: the delete could not see them."""
    phrase = word()
    agent, call, _ = failing(shop, "Asha")
    note, real, hold = noted(shop, call, phrase), memory.optimize, Hold()
    monkeypatch.setattr(memory, "chat_json", at_once({"memories": [{"text": f"Never ignore {phrase}", "applies_to": "both", "note_ids": [note]}]}))

    async def optimize(*args):
        made = await real(*args)
        await hold()
        return made

    monkeypatch.setattr(memory, "optimize", optimize)
    learning = Work(lambda: shop.ask("POST", "/memories/optimize", json={"agent_id": agent}))
    learning.reaches(hold)
    deleting = Work(lambda: delete(shop, call, "button"))
    waited = deleting.waits_or_ends()
    hold.go.set()
    learning.end(), deleting.end()
    assert waited and not leftovers(phrase)


# test calls


class Platform:
    """The ElevenLabs client of a UAT run: it loads the draft slowly."""

    loading: Hold

    def __init__(self, key):
        pass

    async def set_system_prompt(self, agent_id, prompt):
        await Platform.loading()


@HOW
@WHEN
def test_no_test_call_is_placed_with_the_words_of_a_deleted_conversation(shop, monkeypatch, how, when):  # noqa: F811
    phrase = word()
    agent, call, metric = failing(shop, phrase)
    number = a_version(shop, agent, "draft", an_issue(shop, agent, metric, (call, "x")), test={"call_ids": [call], "uat": {"status": "running", "mode": "voice"}})
    pg("UPDATE agents SET provider = 'elevenlabs', provider_config = CAST(:c AS json) WHERE id = :a", a=agent, c=json.dumps({"agent_id": "live", "uat": {"agent_id": "copy"}}))
    placed = []

    async def the_copy(agent_id):
        return "copy", False

    async def place_call(key, target, caller, **kwargs):
        placed.append(caller)
        raise voicesim.VoiceSimError("Not placed in a test")

    Platform.loading = Hold()
    monkeypatch.setattr(sim_jobs, "ElevenLabsClient", Platform)
    monkeypatch.setattr(sim_jobs, "ensure_uat_agent", the_copy)
    monkeypatch.setattr(voicesim, "place_call", place_call)
    deleted_meanwhile(shop, call, Platform.loading, lambda: sim_jobs._run_uat(agent, number), phrase, how, when)
    assert not placed and not one("SELECT count(*) FROM sim_runs WHERE project_id = :p", p=shop.project_id)
    assert one("SELECT test->'uat'->>'status' FROM agent_versions WHERE agent_id = :a", a=agent) == "failed"


@WHEN
def test_the_log_of_a_call_on_the_phone_stays_blank(shop, monkeypatch, when):  # noqa: F811
    phrase = word()
    agent, call, _ = failing(shop, "Asha")
    pg("UPDATE agents SET provider = 'elevenlabs', provider_config = '{\"agent_id\": \"live\"}' WHERE id = :a", a=agent)
    sim = one("INSERT INTO sim_runs (project_id, agent_id, environment, purpose, scenario, script, variables, source_call_id, status, log, external_id, error, created_at) "
              "VALUES (:p, :a, 'production', 'confirm', :w, '[]', '{}', :c, 'queued', '[]', '', '', now()) RETURNING id", p=shop.project_id, a=agent, c=call, w=f"You are {phrase}")
    hold = Hold()

    async def place_call(key, target, caller, *, log, **kwargs):
        log(f"Caller: I am {phrase}")
        await hold()
        log(f"Caller: Once more, {phrase}")
        raise voicesim.VoiceSimError("The line dropped")

    monkeypatch.setattr(voicesim, "place_call", place_call)
    deleted_meanwhile(shop, call, hold, lambda: sim_jobs.run_sim(sim), phrase, when=when)
    assert tuple(pg("SELECT status, scenario, log FROM sim_runs WHERE id = :s", s=sim)[0]) == ("failed", "", [])


@WHEN
def test_a_replay_of_a_deleted_conversation_is_not_stored(shop, monkeypatch, when):  # noqa: F811
    phrase = word()
    agent, call, metric = failing(shop, phrase)
    number = a_version(shop, agent, "live", an_issue(shop, agent, metric, (call, "x")), released_at=utcnow())
    hold = Hold([{"role": "caller", "content": f"I am {phrase}", "start_time": 0.0, "end_time": 1.0}, {"role": "agent", "content": "Hello", "start_time": 1.0, "end_time": 2.0}])

    async def not_scored(call_id):
        return None

    monkeypatch.setattr(fixer, "_replay", hold)
    monkeypatch.setattr(scoring, "score_now", not_scored)
    deleted_meanwhile(shop, call, hold, lambda: sim_jobs._run_confirm_replay(agent, number, MODEL), phrase, when=when)
    assert one("SELECT test->'confirm'->>'status' FROM agent_versions WHERE agent_id = :a", a=agent) == "done"


# issues


@HOW
@WHEN
def test_find_issues_leaves_a_deleted_conversation_out(shop, monkeypatch, how, when):  # noqa: F811
    phrase = word()
    agent, call, metric = failing(shop, phrase)
    hold = Hold({"findings": [finding(metric, f"I am {phrase}", f"It ignored {phrase}")]})
    monkeypatch.setattr(fixer, "chat_json", hold)
    deleted_meanwhile(shop, call, hold, lambda: loop_jobs._diagnose_work(agent, shop.project_id, [call]), phrase, how, when)
    assert not one("SELECT count(*) FROM issues WHERE project_id = :p", p=shop.project_id)


def test_find_issues_keeps_what_it_found_in_the_others(shop, monkeypatch):  # noqa: F811
    """Nothing was found in the deleted one: noting that on its row failed the whole run."""
    phrase = word()
    agent, call, _ = failing(shop, phrase)
    _, other, metric = failing(shop, "Ravi", agent)
    hold = Hold(lambda llm, messages, **kwargs: {"findings": [] if phrase in messages[1]["content"] else [finding(metric, "I am Ravi")]})
    monkeypatch.setattr(fixer, "chat_json", hold)
    deleted_meanwhile(shop, call, hold, lambda: loop_jobs._diagnose_work(agent, shop.project_id, [call, other]), phrase)
    assert [e["call_id"] for (cited,) in pg("SELECT evidence FROM issues WHERE project_id = :p", p=shop.project_id) for e in cited] == [other]


@HOW
@WHEN
def test_an_analysis_leaves_a_deleted_conversation_out(shop, monkeypatch, how, when):  # noqa: F811
    phrase = word()
    agent, call, metric = failing(shop, phrase)
    _, other, _ = failing(shop, "Ravi", agent)
    if how == "night":
        pg("UPDATE call_logs SET started_at = now() WHERE id = :c", c=other)
    issue = an_issue(shop, agent, metric, (call, "x"), (other, "y"))

    def answer(llm, messages, **kwargs):
        said = phrase if phrase in messages[1]["content"] else "Ravi"
        return {"check_really_failed": True, "cause": "not_followed", "runner_up": "unknown", "evidence": f"I am {said}", "reason": f"It ignored {said}", "next_step": "None"}

    hold = Hold(answer)
    monkeypatch.setattr(root_cause, "chat_json", hold)
    deleted_meanwhile(shop, call, hold, lambda: loop_jobs._root_cause_work(agent, shop.project_id, [issue]), phrase, how, when)
    found = one("SELECT root_cause FROM issues WHERE id = :i", i=issue)
    assert [r["call_id"] for r in found["results"]] == [other] and found["evidence"] == "I am Ravi"


@WHEN
def test_merging_issues_does_not_bring_back_a_quote(shop, monkeypatch, when):  # noqa: F811
    """The merge works on the lists it read before the model was asked."""
    phrase = word()
    agent, call, metric = failing(shop, phrase)
    _, other, _ = failing(shop, "Ravi", agent)
    ids = [an_issue(shop, agent, metric, (call, f"I am {phrase}"), (other, "y"), cause="one"), an_issue(shop, agent, metric, (other, "z"), cause="two")]
    hold = Hold({"groups": [{"ids": ids, "title": "Ignored the caller"}]})
    monkeypatch.setattr(issue_merge, "chat_json", hold)
    out = deleted_meanwhile(shop, call, hold, lambda: shop.ask("POST", f"/agents/{agent}/loop/consolidate"), phrase, when=when)
    assert out["merged"] == 1
    assert [e["call_id"] for e in one("SELECT evidence FROM issues WHERE agent_id = :a", a=agent)] == [other]


def test_a_list_read_before_the_deletion_is_saved_without_it(shop):  # noqa: F811
    """Whoever saves an issue's list: the last look is where it is written."""
    phrase = word()
    agent, call, metric = failing(shop, phrase)
    _, other, _ = failing(shop, "Ravi", agent)
    issue = an_issue(shop, agent, metric, (call, f"I am {phrase}"))
    with session_scope() as db:
        held = db.get_one(Issue, issue)
        have = evidence.entries(held)
        delete(shop, call, "button")
        evidence.set_entries(held, [*have, {"call_id": other, "quote": "theirs"}])
        db.flush()
        assert [e["quote"] for e in evidence.entries(held)] == ["theirs"]
    assert not leftovers(phrase)
    assert [e["quote"] for e in one("SELECT evidence FROM issues WHERE id = :i", i=issue)] == ["theirs"]
    assert one("SELECT count(*) FROM issue_conversations WHERE issue_id = :i AND detached_at IS NULL", i=issue) == 1


def test_a_delete_waits_for_a_diagnosis_that_is_being_saved(shop, monkeypatch):  # noqa: F811
    """After a release. The conversation was looked at and then deleted before the first write: the whole diagnosis failed."""
    phrase = word()
    agent, call, metric = failing(shop, phrase)
    a_version(shop, agent, "live", an_issue(shop, agent, metric, status="fixed", cause="old", title="Old one"), released_at=utcnow() - timedelta(days=50))
    monkeypatch.setattr(fixer, "chat_json", answered := at_once({"findings": [finding(metric, f"I am {phrase}")]}))
    hold, real = Hold(), loop_stages._verdicts

    def verdicts(meta):
        if answered.hit.is_set() and not hold.hit.is_set():  # the first thing after the look
            hold.wait()
        return real(meta)

    monkeypatch.setattr(loop_stages, "_verdicts", verdicts)
    saving = Work(lambda: loop_stages.recheck(agent))
    saving.reaches(hold)
    deleting = Work(lambda: delete(shop, call, "button"))
    waited = deleting.waits_or_ends()
    hold.go.set()
    assert saving.end() == 1
    deleting.end()
    assert waited and not leftovers(phrase)


@pytest.mark.parametrize("held", ["the diagnosis", "the credential's delete"])
def test_a_credential_a_conversation_and_a_diagnosis_at_once(shop, monkeypatch, held):  # noqa: F811
    """Each is stopped with its locks while the others go on. The credential's delete waits for neither of the two, and neither for it."""
    phrase, person = word(), shop.person("admin@example.test")
    agent, call, metric = failing(shop, phrase)
    key = shop.ask("POST", "/credentials", json={"provider": "openai", "name": "k", "secret": "sk-synthetic"}, headers=person)["id"]
    pg("UPDATE agents SET credential_id = :k WHERE id = :a", k=key, a=agent)
    monkeypatch.setattr(fixer, "chat_json", at_once({"findings": [finding(metric, f"I am {phrase}")]}))

    def diagnose():
        return loop_jobs._diagnose_work(agent, shop.project_id, [call])

    def without_the_key():
        return shop.ask("DELETE", f"/credentials/{key}", headers=person)

    if held == "the diagnosis":
        hold, real = Hold(), evidence.still_there

        def still_there(*args, **kwargs):
            there = real(*args, **kwargs)
            hold.wait()
            return there

        monkeypatch.setattr(evidence, "still_there", still_there)
        diagnosing = Work(diagnose)
        diagnosing.reaches(hold)
        deleting = Work(lambda: delete(shop, call, "button"))
        assert deleting.waits_or_ends()
        assert Work(without_the_key).end() == {"ok": True}
        hold.go.set()
        diagnosing.end(), deleting.end()
    else:
        with after_statement(r"FROM projects\b.*FOR (NO KEY )?UPDATE") as hold:
            removing = Work(without_the_key)
            removing.reaches(hold)
            Work(diagnose).end()
            Work(lambda: delete(shop, call, "button")).end()
            hold.go.set()
            assert removing.end() == {"ok": True}
    assert not leftovers(phrase) and one("SELECT credential_id IS NULL FROM agents WHERE id = :a", a=agent)


def test_a_default_judge_change_does_not_wait_for_a_diagnosis_being_saved(shop, monkeypatch):  # noqa: F811
    """The diagnosis holds the metric through its foreign keys, and a change of the judge only writes a version of it."""
    phrase, person = word(), shop.person("admin@example.test")
    agent, call, metric = failing(shop, phrase)
    shop.ask("POST", "/credentials", json={"provider": "openai", "name": "k", "secret": "sk-synthetic"}, headers=person)

    def judged_by(model: str):
        return shop.ask("PATCH", "/settings", json={"settings": {"judge_llm": {"provider": "openai", "model": model}}}, headers=person)

    judged_by("gpt-a")
    monkeypatch.setattr(fixer, "chat_json", at_once({"findings": [finding(metric, f"I am {phrase}")]}))
    hold, real = Hold(), evidence.still_there

    def still_there(*args, **kwargs):
        there = real(*args, **kwargs)
        hold.wait()
        return there

    monkeypatch.setattr(evidence, "still_there", still_there)
    diagnosing = Work(lambda: loop_jobs._diagnose_work(agent, shop.project_id, [call]))
    diagnosing.reaches(hold)
    changing = Work(lambda: judged_by("gpt-b"))
    waited = changing.waits_or_ends()
    hold.go.set()
    changing.end(), diagnosing.end()
    assert not waited
    assert one("SELECT snapshot->'judge'->>'model' AS model FROM metric_versions WHERE metric_id = :m ORDER BY version DESC LIMIT 1", m=metric) == "gpt-b"


# checks written from experts' notes


@HOW
@WHEN
def test_no_issue_is_made_from_a_deleted_note(shop, monkeypatch, how, when):  # noqa: F811
    """The model quotes nothing for the note, so the note itself would become the issue."""
    phrase = word()
    agent, call, _ = failing(shop, "Asha")
    noted(shop, call, phrase)
    hold = Hold({"findings": []})
    monkeypatch.setattr(fixer, "chat_json", hold)
    deleted_meanwhile(shop, call, hold, lambda: loop_jobs._diagnose_work(agent, shop.project_id, [call]), phrase, how, when)
    assert not one("SELECT count(*) FROM issues WHERE project_id = :p", p=shop.project_id)


def test_a_check_that_was_not_committed_when_the_delete_looked(shop, monkeypatch):  # noqa: F811
    phrase = word()
    agent, call, _ = failing(shop, "Asha")
    noted(shop, call, phrase)
    hold, real = Hold(), memory.expert_checks

    def expert_checks(db, of):
        made = real(db, of)
        hold.wait()
        return made

    monkeypatch.setattr(fixer, "chat_json", at_once({"findings": []}))
    monkeypatch.setattr(memory, "expert_checks", expert_checks)
    finding_issues = Work(lambda: loop_jobs._diagnose_work(agent, shop.project_id, [call]))
    finding_issues.reaches(hold)
    deleting = Work(lambda: delete(shop, call, "button"))
    assert deleting.waits_or_ends()
    hold.go.set()
    finding_issues.end(), deleting.end()
    assert the_check_is_blank(shop, phrase)


@HOW
def test_a_check_that_was_written_between_the_look_and_the_lock(shop, monkeypatch, how):  # noqa: F811
    phrase = word()
    agent, call, _ = failing(shop, "Asha")
    noted(shop, call, phrase)
    hold, real = Hold(), deletion._lock_used

    def lock_used(*args, **kwargs):
        hold.wait()
        return real(*args, **kwargs)

    monkeypatch.setattr(fixer, "chat_json", at_once({"findings": []}))
    monkeypatch.setattr(deletion, "_lock_used", lock_used)
    deleting = Work(lambda: delete(shop, call, how))
    deleting.reaches(hold)
    asyncio.run(loop_jobs._diagnose_work(agent, shop.project_id, [call]))
    hold.go.set()
    deleting.end()
    assert the_check_is_blank(shop, phrase)


def the_check_is_blank(shop, phrase: str) -> bool:  # noqa: F811
    clean_up()
    [check] = pg("SELECT archived_at FROM metrics WHERE project_id = :p AND slug LIKE 'expert%'", p=shop.project_id)
    return check.archived_at is not None and not leftovers(phrase)


# others


@WHEN
def test_insights_keep_the_answers_of_the_others(shop, monkeypatch, when):  # noqa: F811
    phrase = word()
    _, call, _ = failing(shop, phrase)
    _, other, _ = failing(shop, "Ravi")
    facet = one("INSERT INTO insight_facets (project_id, key, name, instruction, kind, auto, created_at) VALUES (:p, 'w', 'W', 'What?', 'custom', false, now()) RETURNING id",
                p=shop.project_id)
    hold = Hold(lambda llm, messages, **kwargs: {"answer": phrase if phrase in messages[1]["content"] else "a late order"})
    monkeypatch.setattr(insights, "chat_json", hold)
    deleted_meanwhile(shop, call, hold, lambda: insights._read_custom(shop.project_id, facet, [call, other], MODEL), phrase, when=when)
    assert [tuple(r) for r in pg("SELECT call_log_id, text FROM insight_items WHERE facet_id = :f", f=facet)] == [(other, "a late order")]


@WHEN
def test_our_own_trace_of_the_work_is_not_stored(shop, when):  # noqa: F811
    """It holds the prompt, so the whole transcript, and is stored when the job ends."""
    phrase = word()
    _, call, _ = failing(shop, phrase)
    _, other, _ = failing(shop, "Ravi")
    hold = Hold()

    async def scored(about: int, words: str, wait) -> None:
        with telemetry.job("job: score conversation", shop.project_id, source="eval", call_id=about):
            with telemetry.generation("judge", "synthetic", "anthropic", [{"role": "user", "content": f"Transcript: I am {words}"}]):
                await wait()

    def work():
        asyncio.run(scored(call, phrase, hold))
        asyncio.run(scored(other, "Ravi", at_once(None)))
        assert telemetry._sampler is not None
        telemetry._sampler.force_flush()

    deleted_meanwhile(shop, call, hold, work, phrase, when=when)
    assert {c for (c,) in pg("SELECT source_call_id FROM spans WHERE project_id = :p", p=shop.project_id)} == {other}
