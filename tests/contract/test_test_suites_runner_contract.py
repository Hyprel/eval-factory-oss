# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for Test suites V1, "A run": the job, the simulated
customer, the bot's replies and the verdict. Runs are started over HTTP and done by the real `run_test_suite` job."""
import dataclasses
import re
import time

import pytest
from app import analytics_store
from app.services import conversations, jobs
from app import tasks
from test_suites_support import (CALLER_LINE, FEE_REPLY, Model, bot, client, clinic, empty_queue, metric_checks,  # noqa: F401
                                 model, results_of, run_queued, sql, statements, stored_call)

FEE = "Our late fee is 250 rupees."
MADE_UP = "We have waived every fee for ever."


def sessions(made) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for request in made.seen:
        out.setdefault(request["body"]["session_id"], []).append(request)
    return out


def said(transcript: list[dict]) -> list[tuple[str, str]]:
    return [(t["role"], t["content"]) for t in transcript]


def test_a_live_run_is_queued_on_the_long_lane_and_stores_a_test_conversation(clinic, bot):
    pharmacy = bot()
    agent = clinic.live_agent(pharmacy)
    suite = clinic.suite(agent)
    case = clinic.case(suite, "States the late fee", expected_outcome=["STMT-PASS the assistant states the late fee"])
    sims = sql("SELECT count(*) FROM sim_runs")[0][0]

    answer = clinic.ok(clinic.launch(suite))
    assert (answer["status"], answer["execution_mode"], answer["total"]) == ("queued", "live_http", 1), answer
    assert pharmacy.seen == [], "the web process runs no conversation"
    queued = sql("SELECT task_name, queue_name, args FROM procrastinate_jobs WHERE task_name = 'run_test_suite'")
    assert [(r.queue_name, r.args) for r in queued] == [("long", {"suite_run_id": answer["id"]})]

    run_queued()
    run = clinic.detail(answer["id"])
    assert (run["status"], run["execution_mode"], run["suite_id"], run["agent_id"]) == ("completed", "live_http", suite, agent), run
    assert run["started_at"] and run["finished_at"] and not run["error"]
    assert run["channel"] == "chat", run
    [result] = run["results"]
    assert (result["status"], result["case_id"], result["repeat"]) == ("pass", case, 1), result
    assert result["started_at"] and result["finished_at"] and not result["error"]

    call = clinic.call(result["call_log_id"])  # its conversation page route answers 200
    assert (call["environment"], call["source"], call["agent_id"], call["status"]) == ("test", "api", agent, "stored"), call  # no metric scores it
    assert said(call["transcript"]) == [("caller", CALLER_LINE), ("agent", FEE_REPLY)]
    meta = call["metadata"]
    assert (meta["test_run_id"], meta["test_result_id"], meta["execution_mode"]) == (answer["id"], result["id"], "live_http"), meta
    assert meta["test_case"] in ("States the late fee", case)
    assert not set(meta) & {"replayed_from", "loop_recheck", "loop_examined", "purpose"}, meta

    row = stored_call(result["call_log_id"])
    assert (row.channel, row.environment) == ("chat", "test")
    ref = conversations.ref_of(row)
    fact = analytics_store.read_fact(ref)
    assert fact is not None and (fact.environment, fact.channel) == ("test", "chat"), fact
    assert [s.content for s in analytics_store.read_transcripts([ref])[row.id]] == [CALLER_LINE, FEE_REPLY]
    assert sql("SELECT count(*) FROM sim_runs")[0][0] == sims, "UAT replay is separate"

    [listed] = clinic.ok(clinic.get("/test-runs", suite_id=suite))
    counts = listed.get("counts") or listed.get("status_counts") or listed
    assert listed["id"] == answer["id"] and counts["pass"] == 1 and not counts.get("fail"), listed
    [row_of_suite] = clinic.ok(clinic.get("/test-suites", agent_id=agent))
    assert row_of_suite["last_run"] and row_of_suite["case_count"] == 1, row_of_suite

    scored = clinic.suite(agent)
    clinic.case(scored, metric_ids=[clinic.metric("METRIC-PASS")])
    [with_metric] = clinic.run(scored)["results"]
    assert clinic.call(with_metric["call_log_id"])["status"] == "completed"


def test_one_session_per_conversation_and_only_the_main_variables_reach_the_bot(clinic, bot):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    profile = clinic.profile(main={"patient_id": "P-100"}, testing={"date_of_birth": "1990-02-03"})
    case = clinic.case(suite, max_turns=2, profile_id=profile)

    run = clinic.run(suite, repeats=3)
    assert run["total"] == 3 and [r["case_id"] for r in run["results"]] == [case] * 3
    assert sorted(r["repeat"] for r in run["results"]) == [1, 2, 3]
    assert len({r["position"] for r in run["results"]}) == 3 and len({r["call_log_id"] for r in run["results"]}) == 3
    talks = sessions(pharmacy)
    assert sorted(len(v) for v in talks.values()) == [2, 2, 2], "one session id through a conversation, another for the next"
    for request in pharmacy.seen:
        assert request["method"] == "POST" and set(request["body"]) == {"session_id", "message", "variables"}, request["body"]
        assert request["body"]["variables"] == {"patient_id": "P-100"}
        assert isinstance(request["body"]["session_id"], str) and request["body"]["message"] == CALLER_LINE


def test_the_simulated_customer_never_sees_the_expected_outcome_or_the_bots_variables(clinic, bot, model):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    persona = clinic.persona("PERSONAMARK answers in as few words as possible.", language="hi")
    profile = clinic.profile(main={"crm_ref": "MAINONLY-7731"}, testing={"date_of_birth": "TESTONLY-1990-02-03", "reason": "a sore gum"})
    clinic.case(suite, goal="Cancel the appointment because of {{reason}}.", persona_id=persona, profile_id=profile, language="hi",
                max_turns=2, expected_outcome=["STMT-PASS-SECRETRUBRIC the assistant states the late fee"])

    run = clinic.run(suite)
    assert run["results"][0]["status"] == "pass", run
    before = [r for r in model.seen if r["seq"] < pharmacy.seen[-1]["seq"]]  # everything asked while the two talked
    assert before, "the simulated customer is the project's model"
    for request in before:
        text = request["text"]
        assert "PERSONAMARK" in text and "TESTONLY-1990-02-03" in text and "because of a sore gum" in text, text
        assert "STMT-" not in text and "SECRETRUBRIC" not in text and "MAINONLY-7731" not in text, text
        assert re.search(r"\bhi\b|Hindi", text), "the customer is told the language"
        assert "{{" not in text


def test_script_lines_are_sent_as_written_after_substitution(clinic, bot, model):
    """testing_agent_variables win over main_agent_variables, in both spellings, and the model cannot reword a fixed line."""
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    model.caller_line = "REWORDED BY THE MODEL"
    profile = clinic.profile(main={"who": "MainName", "ref": "A-19"}, testing={"who": "TestName"})
    clinic.script(suite, "Hi! I am {{who}} ({{test_profile.who}}), cancel appt #{{ref}}, please...", profile_id=profile, max_turns=1,
                  expected_outcome=["STMT-PASS the assistant mentions {{ref}} of {{test_profile.who}}"])

    run = clinic.run(suite)
    assert pharmacy.messages() == ["Hi! I am TestName (TestName), cancel appt #A-19, please..."]
    assert pharmacy.seen[0]["body"]["variables"] == {"who": "MainName", "ref": "A-19"}
    graded = "\n".join(r["text"] for r in model.of("grade"))
    assert "mentions A-19 of TestName" in graded and "{{" not in graded
    assert clinic.transcript(run["results"][0])[0]["content"] == pharmacy.messages()[0]


def test_a_conversation_ends_at_max_turns_an_exit_phrase_or_a_transfer(clinic, bot):
    def answer(request):
        plan, nth = request["body"]["variables"]["plan"], len([r for r in pharmacy.seen if r["body"]["session_id"] == request["body"]["session_id"]])
        if plan == "exit" and nth == 2:
            return {"content": "All done. GoodBye NOW."}
        if plan.startswith("transfer"):
            return {"content": "I am transferring you to a human agent.", "tool_calls": [{"name": "transfer_to_human", "arguments": {}}]}
        return {"content": "One moment, which appointment?"}

    pharmacy = bot(answer)
    suite = clinic.suite(clinic.live_agent(pharmacy))
    cases = {}
    for plan, extra in (("turns", {}), ("exit", {"exit_phrases": ["goodbye now"]}), ("transfer-stop", {}),
                        ("transfer-on", {"stop_on_transfer": False})):
        cases[plan] = clinic.case(suite, plan, max_turns=3, profile_id=clinic.profile(main={"plan": plan}), **extra)

    run = clinic.run(suite)
    sent = {}
    for request in pharmacy.seen:
        plan = request["body"]["variables"]["plan"]
        sent[plan] = sent.get(plan, 0) + 1
    assert sent == {"turns": 3, "exit": 2, "transfer-stop": 1, "transfer-on": 3}
    by_case = results_of(run)
    for plan, case in cases.items():
        spoken = [t["role"] for t in clinic.transcript(by_case[case]) if t["role"] in ("caller", "agent")]
        assert spoken == ["caller", "agent"] * sent[plan], plan


def test_tool_calls_are_stored_before_their_reply_and_graded_but_never_shown_to_the_customer(clinic, bot, model):
    pharmacy = bot(lambda request: {"content": "Your cleaning is booked. Shall I cancel it?", "tool_calls": [
        {"name": "lookup_appointment", "arguments": {"ref": "TOOLARG-A19"}, "output": {"slot": "TOOLOUT-TUESDAY"}}]})
    suite = clinic.suite(clinic.live_agent(pharmacy))
    model.quotes["STMT-QUOTE-TOOL"] = ("TOOLOUT-TUESDAY", 2)
    clinic.case(suite, max_turns=2, expected_outcome=["STMT-QUOTE-TOOL the assistant looked the appointment up"])

    [result] = clinic.run(suite)["results"]
    transcript = clinic.transcript(result)
    assert [t["role"] for t in transcript] == ["caller", "tool_call", "tool_result", "agent"] * 2
    assert "lookup_appointment" in transcript[1]["content"] and "TOOLARG-A19" in transcript[1]["content"]
    assert "TOOLOUT-TUESDAY" in transcript[2]["content"]

    graded = "\n".join(r["text"] for r in model.of("grade"))
    assert "lookup_appointment" in graded and "TOOLARG-A19" in graded and "TOOLOUT-TUESDAY" in graded
    simulator = [r for r in model.of("simulator") if r["seq"] > pharmacy.seen[0]["seq"]]
    assert simulator, "the customer was asked for a second turn"
    for request in model.of("simulator"):
        assert not re.search("lookup_appointment|TOOLARG|TOOLOUT", request["text"]), request["text"]

    assert model.quoted("TOOLOUT-TUESDAY"), "the stub sent the quote"
    [check] = statements(result)
    assert check["quote"] == "TOOLOUT-TUESDAY", check
    assert transcript[check["turn"]]["role"] in ("tool_call", "tool_result") and check["quote"] in transcript[check["turn"]]["content"]


def test_a_failing_bot_is_inconclusive_and_costs_no_other_result(clinic, bot, model):
    elsewhere = bot()
    ways = {
        "server-error": (500, {"content": "STILL-NOT-A-REPLY"}, {}),
        "not-json": (200, b"<html>gateway</html>", {}),
        "no-content": {"answer": "where is content?"},
        "error-field": {"content": "Sorry.", "error": "booking system down"},
        "redirect": None,
        "hangs-up": None,
        "healthy": {"content": FEE_REPLY, "error": ""},
    }

    def answer(request):
        way = request["body"]["message"].split()[0]
        return (302, {}, {"Location": elsewhere.url}) if way == "redirect" else ways[way]

    pharmacy = bot(answer)
    suite = clinic.suite(clinic.live_agent(pharmacy))
    cases = {way: clinic.script(suite, f"{way} please cancel", expected_outcome=["STMT-PASS the fee is stated"]) for way in ways}

    run = clinic.run(suite)
    assert run["status"] == "completed", run
    by_case = results_of(run)
    assert by_case[cases["healthy"]]["status"] == "pass", by_case[cases["healthy"]]
    for way, case in cases.items():
        if way == "healthy":
            continue
        result = by_case[case]
        assert result["status"] == "inconclusive" and result["error"], (way, result)
        transcript = clinic.transcript(result)  # whatever was said is still stored
        assert transcript[0]["content"] == f"{way} please cancel"
        assert not [t for t in transcript if t["role"] == "agent" and t["content"] == FEE_REPLY], (way, transcript)
    assert elsewhere.seen == [], "a redirect is not followed"
    assert model.of("agent") == [] and run["execution_mode"] == "live_http", "no fall back to prompt simulation"


def test_what_was_said_before_the_bot_failed_is_kept(clinic, bot):
    def answer(request):
        return {"content": FEE_REPLY} if len(pharmacy.seen) == 1 else (503, {}, {})

    pharmacy = bot(answer)
    suite = clinic.suite(clinic.live_agent(pharmacy))
    clinic.case(suite, max_turns=4, expected_outcome=["STMT-PASS the fee is stated"])

    [result] = clinic.run(suite)["results"]
    assert result["status"] == "inconclusive" and result["error"], result
    assert said(clinic.transcript(result))[:2] == [("caller", CALLER_LINE), ("agent", FEE_REPLY)]
    assert len(pharmacy.seen) == 2


@pytest.mark.parametrize("from_nth", [1, 2], ids=["at once", "after one exchange"])
def test_a_failing_simulator_is_inconclusive(clinic, bot, model, from_nth):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    model.broken = lambda kind, nth: kind == "simulator" and nth >= from_nth
    clinic.case(suite, max_turns=4, expected_outcome=["STMT-PASS the fee is stated"])

    run = clinic.run(suite)
    [result] = run["results"]
    assert run["status"] == "completed" and result["status"] == "inconclusive" and result["error"], run
    assert len(pharmacy.seen) == from_nth - 1
    if pharmacy.seen:
        assert said(clinic.transcript(result))[:2] == [("caller", CALLER_LINE), ("agent", FEE_REPLY)]


def test_statement_verdicts_order_and_quotes(clinic, bot, model):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    model.quotes["STMT-QUOTE-i"] = (FEE, 1)
    model.quotes["STMT-MADEUP-j"] = (MADE_UP, 1)
    wanted = {
        "all pass": (["STMT-PASS-a states the fee"], "pass"),
        "one fails": (["STMT-PASS-b greets", "STMT-FAIL-c asks for the reason", "STMT-PASS-d states the fee"], "fail"),
        "one errored": (["STMT-PASS-e greets", "STMT-ERR-f asks for the reason"], "inconclusive"),
        "failed and errored": (["STMT-ERR-g greets", "STMT-FAIL-h asks for the reason"], "fail"),
        "no checks": ([], "no_verdict"),
        "real quote": (["STMT-QUOTE-i states the fee"], "pass"),
        "made-up quote": (["STMT-MADEUP-j waives the fee"], "pass"),
    }
    cases = {name: clinic.case(suite, name, expected_outcome=expected) for name, (expected, _) in wanted.items()}

    by_case = results_of(clinic.run(suite))
    assert model.quoted(FEE) and model.quoted(MADE_UP), "the stub sent the real quote and the made-up one"
    for name, (expected, verdict) in wanted.items():
        result = by_case[cases[name]]
        assert result["status"] == verdict, (name, result)
        checks = statements(result)
        assert sorted(c["text"] for c in checks) == sorted(expected), (name, checks)
        for check in checks:
            status = "fail" if "FAIL" in check["text"] else "error" if "ERR" in check["text"] else "pass"
            assert check["status"] == status, (name, check)
            assert isinstance(check["explanation"], str) and isinstance(check["quote"], str) and "turn" in check, check
        failed = [c["status"] == "fail" for c in result["checks"] or []]
        assert failed == sorted(failed, reverse=True), f"{name}: failures come first"

    real = statements(by_case[cases["real quote"]])[0]
    transcript = clinic.transcript(by_case[cases["real quote"]])
    assert real["quote"] == FEE and FEE in transcript[real["turn"]]["content"], (real, transcript)
    assert statements(by_case[cases["made-up quote"]])[0]["quote"] == ""


def test_only_the_cases_metrics_score_its_conversation(clinic, bot, model):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    ids = {mark: clinic.metric(f"METRIC-{mark}") for mark in ("PASS", "FAIL", "ERR", "NA")}
    ids["UNPICKED"] = clinic.metric("METRIC-FAIL-UNPICKED")
    wanted = {"PASS": "pass", "FAIL": "fail", "ERR": "inconclusive", "NA": "no_verdict"}
    cases = {mark: clinic.case(suite, mark, metric_ids=[ids[mark]]) for mark in wanted}
    cases["none"] = clinic.case(suite, "no metric")

    by_case = results_of(clinic.run(suite))
    assert not [r for r in model.of("metric") if "METRIC-FAIL-UNPICKED" in r["text"]], "a metric the case does not name was run"
    for mark, verdict in wanted.items():
        result = by_case[cases[mark]]
        assert result["status"] == verdict, (mark, result)
        [check] = metric_checks(result)
        assert (check["metric_id"], check["kind"]) == (ids[mark], "metric") and check["name"].startswith(f"METRIC-{mark}"), check
        assert check["status"] == {"PASS": "pass", "FAIL": "fail", "ERR": "error", "NA": "not_applicable"}[mark], check
        assert {s["metric_id"] for s in clinic.call(result["call_log_id"])["scores"]} == {ids[mark]}
    plain = by_case[cases["none"]]
    assert plain["status"] == "no_verdict" and not metric_checks(plain), plain
    assert clinic.call(plain["call_log_id"])["scores"] == []


def test_without_a_chat_target_the_projects_model_plays_the_agent(clinic, bot, model):
    pharmacy = bot()
    agent = clinic.agent()
    suite = clinic.suite(agent)
    clinic.case(suite, max_turns=2, expected_outcome=["STMT-PASS the fee is stated"])

    answer = clinic.ok(clinic.launch(suite))
    assert answer["execution_mode"] == "prompt_simulation", answer
    clinic.target(agent, pharmacy.url)  # the mode was fixed at launch
    run_queued()
    run = clinic.detail(answer["id"])
    assert (run["status"], run["execution_mode"]) == ("completed", "prompt_simulation"), run
    assert pharmacy.seen == []
    [result] = run["results"]
    assert result["status"] == "pass", result
    assert said(clinic.transcript(result)) == [("caller", CALLER_LINE), ("agent", FEE_REPLY)] * 2
    assert clinic.call(result["call_log_id"])["metadata"]["execution_mode"] == "prompt_simulation"
    assert clinic.ok(clinic.get("/test-runs", suite_id=suite))[0]["execution_mode"] == "prompt_simulation"
    assert model.of("agent") and not any(r["body"].get("tools") for r in model.of("agent")), "the model plays the agent with no tools"


def test_four_conversations_run_at_once(clinic, bot):
    pharmacy = bot(delay=0.4)
    suite = clinic.suite(clinic.live_agent(pharmacy))
    for i in range(6):
        clinic.case(suite, f"case {i}")

    run = clinic.run(suite)
    assert len(run["results"]) == 6 and len(pharmacy.seen) == 6
    assert pharmacy.most_at_once == 4


def test_a_run_reads_only_its_snapshot(clinic, bot, model):
    pharmacy, other = bot(), bot()
    agent = clinic.live_agent(pharmacy)
    suite = clinic.suite(agent)
    persona = clinic.persona("OLDPERSONA is terse.")
    profile = clinic.profile(main={"who": "Asha"})
    case = clinic.script(suite, "Old line from {{who}}", persona_id=persona, profile_id=profile,
                         expected_outcome=["STMT-PASS the old expectation"])
    run_id = clinic.ok(clinic.launch(suite))["id"]

    clinic.ok(clinic.patch(f"/test-cases/{case}", {"name": "renamed", "expected_outcome": ["STMT-FAIL the new expectation"],
                                                   "script": {"role": "x", "first_message": "New line from {{who}}",
                                                              "turns": [{"when": "a", "say": "b", "mode": "fixed", "then": []}]}}))
    clinic.ok(clinic.patch(f"/test-profiles/{profile}", {"main_agent_variables": {"who": "Changed"}}))
    clinic.ok(clinic.patch(f"/test-personas/{persona}", {"behavior": "NEWPERSONA talks a lot."}))
    clinic.target(agent, other.url)
    run_queued()

    before = clinic.detail(run_id)
    [result] = before["results"]
    assert pharmacy.messages() == ["Old line from Asha"] and other.seen == []
    assert pharmacy.seen[0]["body"]["variables"] == {"who": "Asha"}
    assert result["status"] == "pass" and [c["text"] for c in statements(result)] == ["STMT-PASS the old expectation"], result
    assert not any("NEWPERSONA" in r["text"] for r in model.seen)

    clinic.ok(clinic.delete(f"/test-cases/{case}"))
    [after] = clinic.detail(run_id)["results"]
    assert after["case_id"] is None and (after["status"], after["checks"]) == (result["status"], result["checks"])


def test_the_run_can_override_the_persona_and_the_profile_and_pick_cases(clinic, bot, model):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    own = clinic.persona("OWNPERSONA is calm.")
    over = clinic.persona("OVERRIDEPERSONA is hurried.")
    case = clinic.case(suite, "picked", persona_id=own, profile_id=clinic.profile(main={"clinic": "Indiranagar"}))
    clinic.case(suite, "left out")
    other = clinic.profile(main={"clinic": "Koramangala"})

    run = clinic.run(suite, case_ids=[case], persona_id=over, profile_id=other)
    assert run["total"] == 1 and [r["case_id"] for r in run["results"]] == [case]
    assert [r["body"]["variables"] for r in pharmacy.seen] == [{"clinic": "Koramangala"}]
    text = "\n".join(r["text"] for r in model.of("simulator"))
    assert "OVERRIDEPERSONA" in text and "OWNPERSONA" not in text


def test_deleting_keeps_conversations_and_clears_references(clinic, bot):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    persona, profile = clinic.persona("Calm."), clinic.profile(main={"a": "b"})
    case = clinic.case(suite, persona_id=persona, profile_id=profile)
    run = clinic.run(suite)
    call_id = run["results"][0]["call_log_id"]

    clinic.ok(clinic.delete(f"/test-personas/{persona}"))
    clinic.ok(clinic.delete(f"/test-profiles/{profile}"))
    [kept] = clinic.ok(clinic.get(f"/test-suites/{suite}"))["cases"]
    assert (kept["id"], kept["persona_id"], kept["profile_id"]) == (case, None, None), kept

    clinic.ok(clinic.delete(f"/test-suites/{suite}"))
    assert clinic.get(f"/test-suites/{suite}").status_code == 404
    assert clinic.get(f"/test-runs/{run['id']}").status_code == 404
    assert [clinic.count(t) for t in ("test_suites", "test_cases", "test_suite_runs", "test_run_results")] == [0, 0, 0, 0]
    assert clinic.call(call_id)["environment"] == "test"


# the job

def test_the_job_is_registered_as_the_contract_says():
    spec = jobs.JOBS["run_test_suite"]
    assert (spec.queue, spec.limit_s, spec.waits) == ("long", 10800, ())
    assert "run_test_suite" in tasks.NEVER_RETRY_STALLED and "run_test_suite" not in tasks.SAFE_TO_RETRY_TASKS
    assert "run_test_suite" in tasks.STOPPED and "run_test_suite" in tasks.app.tasks


def test_a_stopped_job_fails_the_run_and_keeps_what_finished(clinic, bot, model, monkeypatch):
    seen_while_running: list[tuple] = []
    run_id = 0

    def answer(request):
        if request["body"]["message"].startswith("quick"):
            return {"content": FEE_REPLY}
        end = time.monotonic() + 8
        while time.monotonic() < end:  # until the job's time limit is long past
            rows = sql("SELECT r.status, (SELECT string_agg(status, ',' ORDER BY position) FROM test_run_results WHERE run_id = r.id) AS each "
                       "FROM test_suite_runs r WHERE r.id = :i", i=run_id)
            seen_while_running.append((rows[0].status, rows[0].each))
            time.sleep(0.1)
        return {"content": FEE_REPLY}

    pharmacy = bot(answer)
    suite = clinic.suite(clinic.live_agent(pharmacy))
    quick = clinic.script(suite, "quick cancel", expected_outcome=["STMT-PASS the fee is stated"])
    slow = clinic.script(suite, "slow cancel", expected_outcome=["STMT-PASS the fee is stated"])
    monkeypatch.setitem(jobs.JOBS, "run_test_suite", dataclasses.replace(jobs.JOBS["run_test_suite"], limit_s=4))
    run_id = clinic.ok(clinic.launch(suite))["id"]
    run_queued()

    assert ("running", "pass,running") in seen_while_running, "each result is committed as it finishes"
    run = clinic.detail(run_id)
    assert run["status"] == "failed" and run["error"] and run["finished_at"], run
    by_case = results_of(run)
    assert by_case[quick]["status"] == "pass" and by_case[slow]["status"] == "inconclusive", run["results"]


def test_the_sweep_fails_a_run_whose_job_is_gone(clinic, bot):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    for name in ("one", "two"):
        clinic.case(suite, name)
    run_id = clinic.ok(clinic.launch(suite))["id"]
    empty_queue()  # its worker died and the job row with it, a day ago, one result in hand
    sql("UPDATE test_suite_runs SET status = 'running', created_at = now() - interval '1 day', started_at = now() - interval '1 day' WHERE id = :i", i=run_id)
    sql("UPDATE test_run_results SET status = 'running', created_at = now() - interval '1 day', started_at = now() - interval '1 day' "
        "WHERE run_id = :i AND position = (SELECT min(position) FROM test_run_results WHERE run_id = :i)", i=run_id)
    sql("UPDATE test_run_results SET created_at = now() - interval '1 day' WHERE run_id = :i", i=run_id)

    from app.db import session_scope

    with session_scope() as db:
        jobs.enqueue(db, "sweep")
    run_queued()
    run = clinic.detail(run_id)
    assert run["status"] == "failed" and run["error"], run
    assert [r["status"] for r in run["results"]] == ["inconclusive", "inconclusive"], run["results"]
    assert pharmacy.seen == [], "a run is never repeated"
