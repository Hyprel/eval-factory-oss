# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-3 tests that need `eval/engine.py`, which waits for PR A (bucket3-contract.md §4.5): a rescore's own run and the
conversation's lock (§5.1, §13 item 2), what the judge is given (§7, §13 item 7) and `_call_mode` (§2.8)."""
import asyncio
import json
import secrets
import threading

import pytest
from background import worker  # noqa: F401
from test_b2_1_support import client, wait_until  # noqa: F401
from test_b3_3_support import (Project, add_text, context_of, one, platform_call, result_of, scores_of, settle, sql, stand_in_judge,
                               trace_of, turns, vapi_report)

MODES = {"selected": {"calls": 10}, "others": {"others": True}}


def jobs_of(run_id: int) -> list:
    return sql("SELECT queue_name, lock, args FROM procrastinate_jobs WHERE task_name = 'score_conversation' AND args->>'run_id' = :r ORDER BY id",
               r=str(run_id))


def rescore(t: Project, metric_id: int, mode: str) -> int:
    return t.ok("POST", f"/metrics/{metric_id}/backfill", json=MODES[mode])["progress"]["run"]


def done(t: Project, metric_id: int, run_id: int, total: int) -> None:
    progress = t.get(f"/metrics/{metric_id}/backfill")["progress"]
    assert (progress["run"], progress["total"], progress["done"]) == (run_id, total, total) and progress["finished_at"], progress
    assert one("SELECT status FROM eval_runs WHERE id = :i", i=run_id) == "done"


@pytest.mark.parametrize("mode", MODES)
def test_07_a_rescore_has_a_run_of_its_own_and_one_slow_job_each(client, mode):
    t = Project(client)
    other = t.code_metric("Closes", "B")
    calls = [t.scored(turns("All good.")), t.scored(turns("FAIL-A"))]
    empty = t.scored(turns("All good."))
    sql("UPDATE call_logs SET transcript = CAST(:t AS json) WHERE id = :i", t=json.dumps([{"role": "system", "content": "Nobody spoke."}]), i=empty)
    mid = t.code_metric("Greets", "A")  # no conversation has a result of it: they are "the others" too
    live_runs = {r["run_id"] for r in scores_of(t.project_id)}
    run_id = rescore(t, mid, mode)
    assert run_id not in live_runs
    settle()
    jobs = [(q, lock, args["call_id"], args["metric_ids"]) for q, lock, args in jobs_of(run_id) if args["call_id"] != empty]
    assert sorted(jobs) == sorted(("slow", f"conv:{c}", c, [mid]) for c in calls), jobs
    rows = scores_of(t.project_id, metric_id=mid)
    assert [(r["conversation_id"], r["run_kind"], r["run_id"], r["run_scope_id"]) for r in rows] == [(c, "rescore", run_id, 0) for c in sorted(calls)], rows
    assert {r["run_kind"] for r in scores_of(t.project_id, metric_id=other)} == {"live"}
    done(t, mid, run_id, 3)


@pytest.mark.parametrize("mode", MODES)
def test_08_live_scoring_during_a_rescore_neither_overlaps_nor_loses(client, monkeypatch, mode):
    fake = stand_in_judge(monkeypatch)
    busy: dict[str, int] = {}
    worst: dict[str, int] = {}
    lock = threading.Lock()

    async def slow(prompt: str) -> bool:
        who = prompt.split("order-")[1][:2]
        with lock:
            busy[who] = busy.get(who, 0) + 1
            worst[who] = max(worst.get(who, 0), busy[who])
        await asyncio.sleep(0.4)
        with lock:
            busy[who] -= 1
        return True

    fake.answer = slow
    t = Project(client)
    second = t.judge_metric("Polite", "Was the agent polite?")
    first = t.judge_metric("Helpful", "Was the agent helpful?") if mode == "selected" else 0
    calls = [t.scored(turns(f"About order-{n:02d}.")) for n in range(12, 18)]
    first = first or t.judge_metric("Helpful", "Was the agent helpful?")
    worst.clear()
    run_id = rescore(t, first, mode)
    for call_id in calls[:3]:
        t.ok("POST", f"/calls/{call_id}/evaluate", json={}, status=(202,))
    settle(120)
    assert worst and max(worst.values()) <= 2, worst  # one scoring's two metrics at once, never two scorings
    for call_id in calls:
        rows = {r["metric_id"]: r for r in scores_of(t.project_id, call_id) if r["run_scope_id"] == 0}
        assert set(rows) == {first, second}, (call_id, rows)
        assert t.call(call_id)["status"] == "completed"
    assert jobs_of(run_id), "the rescore gave no conversation to score_conversation"
    done(t, first, run_id, 6)


def test_15b_a_chat_agents_conversation_is_text_for_code_and_the_judge(client, monkeypatch):
    """§2.8 and §13 item 13: the agent's channel counts when the conversation names none; one that says voice is voice."""
    fake = stand_in_judge(monkeypatch)
    t = Project(client)
    mid = t.metric("Mode", type="custom_code", code="_result = True\n_explanation = data['mode']\n", pass_condition={"op": "==", "value": True})
    t.judge_metric("Helpful", "Was the agent helpful?")
    chat_agent = t.agent("Web", channel="chat")
    for metadata, mode in (({}, "text"), ({"channel": "voice"}, "voice")):
        fake.prompts.clear()
        call_id = t.scored(turns("All good."), agent_id=chat_agent, metadata=metadata)
        assert result_of(t.call(call_id), mid)["explanation"] == mode, metadata
        assert [p for p in fake.prompts if f"({mode})" in p] == fake.prompts and fake.prompts, fake.prompts[-1][:800]


@pytest.mark.parametrize("mode", MODES)
def test_09_a_rescore_job_that_runs_again_after_it_finished_skips_nothing_and_judges_nothing_twice(client, monkeypatch, mode):
    """Its worker died after the work and before the job was marked done, so recovery runs the same job again."""
    fake = stand_in_judge(monkeypatch)
    t = Project(client)
    t.code_metric("Closes", "B")
    calls = [t.scored(turns(f"About order-{n}.")) for n in (12, 13, 14)]
    mid = t.judge_metric("Helpful", "Was the agent helpful?")
    for held in calls[1:]:  # their jobs wait for the conversation's lock
        sql("INSERT INTO procrastinate_jobs (queue_name, task_name, lock, lock_mode, status, args) "
            "VALUES ('slow', 'blocker', :l, 'mutex', 'doing', '{}')", l=f"conv:{held}")
    run_id = rescore(t, mid, mode)

    def first_job() -> int | None:
        return one("SELECT id FROM procrastinate_jobs WHERE task_name = 'score_conversation' AND args->>'run_id' = :r "
                   "AND args->>'call_id' = :c AND status = 'succeeded'", r=str(run_id), c=str(calls[0]))

    job = wait_until(first_job, 40, "the first conversation's job")
    assert len(fake.prompts) == 1, fake.prompts
    sql("UPDATE procrastinate_jobs SET status = 'todo', attempts = attempts + 1 WHERE id = :i", i=job)
    wait_until(first_job, 40, "the same job to run again")
    assert len(fake.prompts) == 1, "the conversation was judged twice"
    progress = t.get(f"/metrics/{mid}/backfill")["progress"]
    assert (progress["total"], bool(progress["finished_at"])) == (3, False) and progress["done"] < 3, progress
    assert one("SELECT status FROM eval_runs WHERE id = :i", i=run_id) != "done"
    sql("DELETE FROM procrastinate_jobs WHERE task_name = 'blocker'")
    settle()
    assert [(r["conversation_id"], r["run_id"]) for r in scores_of(t.project_id, metric_id=mid)] == [(c, run_id) for c in sorted(calls)]
    assert len(fake.prompts) == 3, f"{len(fake.prompts)} verdicts for 3 conversations"
    done(t, mid, run_id, 3)


# -- §7: what the judge is given, read by a code metric ---------------------------------------------------------------------

GIVEN = "_result = True\n_explanation = 'PROMPT ' + str(data.get('agent_description')) + ' KNOWLEDGE ' + str(data.get('knowledge'))\n"


def setup(t: Project) -> tuple[int, dict, int]:
    agent = t.agent("Desk", "OLD-PROMPT-ALPHA: always greet.")
    doc = add_text(t, agent, "Hours", "OLD-KNOWLEDGE-ALPHA: open till nine.")
    mid = t.metric("Given", type="custom_code", code=GIVEN, pass_condition={"op": "==", "value": True})
    return agent, doc, mid


def change(t: Project, agent: int, old_doc: dict) -> None:
    t.ok("PATCH", f"/agents/{agent}", json={"description": "NEW-PROMPT-BETA: never greet."})
    t.ok("DELETE", f"/agents/{agent}/knowledge/{old_doc['id']}")
    add_text(t, agent, "Hours", "NEW-KNOWLEDGE-BETA: open till five.")


def given(t: Project, call_id: int, mid: int) -> str:
    return result_of(t.call(call_id), mid)["explanation"]


def the_old(said: str) -> None:
    assert "OLD-PROMPT-ALPHA" in said and "OLD-KNOWLEDGE-ALPHA" in said, said
    assert "NEW-PROMPT-BETA" not in said and "NEW-KNOWLEDGE-BETA" not in said, said


def details_of(t: Project, call_id: int, mid: int) -> dict:
    [found] = scores_of(t.project_id, call_id, mid)
    return json.loads(found["details"])


def test_20_a_rescore_judges_by_the_rules_of_the_day(client):
    t = Project(client)
    agent, old_doc, mid = setup(t)
    first = t.scored(turns("All good."), agent_id=agent)
    the_old(given(t, first, mid))
    sha = context_of(first)[2]
    assert (details_of(t, first, mid)["context_sha256"], details_of(t, first, mid)["context"]) == (sha, "call_time")

    change(t, agent, old_doc)
    t.rescore(first)
    the_old(given(t, first, mid))
    t.ok("POST", f"/metrics/{mid}/backfill", json={"calls": 10})
    settle()
    the_old(given(t, first, mid))
    assert (details_of(t, first, mid)["context_sha256"], details_of(t, first, mid)["context"]) == (sha, "call_time")


def test_21_a_conversation_scored_later_is_judged_by_the_rules_it_was_stored_with(client):
    t = Project(client)
    agent, old_doc, mid = setup(t)
    call_id = t.add(turns("All good."), agent_id=agent, evaluate=False)
    change(t, agent, old_doc)
    t.rescore(call_id)
    the_old(given(t, call_id, mid))


def test_22_the_judge_gets_the_platforms_prompt(client):
    t = Project(client)
    agent, _, mid = setup(t)
    said = given(t, platform_call(t, agent), mid)
    assert "PLATFORM-PROMPT-GAMMA" in said and "OLD-PROMPT-ALPHA" not in said, said


def test_23_an_older_conversation_is_judged_by_the_present_rules_and_says_so(client):
    t = Project(client)
    agent, old_doc, mid = setup(t)
    call_id = t.scored(turns("All good."), agent_id=agent)
    sql("UPDATE call_logs SET context_snapshot_id = NULL WHERE id = :i", i=call_id)  # as one stored before B3-3
    change(t, agent, old_doc)
    t.rescore(call_id)
    said = given(t, call_id, mid)
    assert "NEW-PROMPT-BETA" in said and "NEW-KNOWLEDGE-BETA" in said, said
    assert details_of(t, call_id, mid)["context"] == "current"


@pytest.mark.parametrize("system", ["", "PLATFORM-PROMPT-GAMMA: the one the call ran on."], ids=["agents-prompt", "platforms-prompt"])
def test_24_after_a_trace_a_rescore_still_judges_by_the_first_delivery(client, system):
    t = Project(client)
    agent, old_doc, mid = setup(t)
    session = f"vapi-{secrets.token_hex(6)}"
    call_id = vapi_report(t, agent, session, system)
    sha = context_of(call_id)[2]
    change(t, agent, old_doc)
    trace_of(t, agent, call_id, session)
    t.rescore(call_id)
    said = given(t, call_id, mid)
    assert (system or "OLD-PROMPT-ALPHA") in said and "OLD-KNOWLEDGE-ALPHA" in said, said
    assert "NEW-PROMPT-BETA" not in said and "NEW-KNOWLEDGE-BETA" not in said, said
    assert (details_of(t, call_id, mid)["context_sha256"], details_of(t, call_id, mid)["context"]) == (sha, "call_time")


def test_25_after_a_second_platform_prompt_the_judge_has_it_with_the_calls_knowledge(client):
    t = Project(client)
    agent, _, mid = setup(t)
    session = f"vapi-{secrets.token_hex(6)}"
    call_id = vapi_report(t, agent, session, "PLATFORM-PROMPT-ONE: greet first.")
    add_text(t, agent, "Refunds", "LATER-KNOWLEDGE-DELTA: refunds take a week.")
    assert vapi_report(t, agent, session, "PLATFORM-PROMPT-TWO: ask the name first.") == call_id
    t.rescore(call_id)
    said = given(t, call_id, mid)
    assert "PLATFORM-PROMPT-TWO" in said and "PLATFORM-PROMPT-ONE" not in said, said
    assert "OLD-KNOWLEDGE-ALPHA" in said and "LATER-KNOWLEDGE-DELTA" not in said, said
