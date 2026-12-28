# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for Test suites V1, invariant 1, "a test conversation never counts as production", and
"Storing and masking"."""
import json
import re
import secrets
from datetime import timedelta

from app.config import settings
from app.db import session_scope
from app.models import AgentVersion, Issue, utcnow
from test_suites_support import (bot, client, clinic, everything_stored, model, run_queued, sql, statements,  # noqa: F401
                                 stored_call)


def released_issue(clinic, agent: int, metric: int) -> int:
    """An issue on `metric` whose fix went out two days ago: the loop now watches this agent's conversations for it."""
    with session_scope() as db:
        issue = Issue(project_id=clinic.pid, agent_id=agent, title="Fee not stated", cause=f"c{secrets.token_hex(3)}", metric_id=metric,
                      metric_name="METRIC-BYREPLY", status="fixed")
        db.add(issue)
        db.flush()
        db.add(AgentVersion(project_id=clinic.pid, agent_id=agent, number=99, status="retired", source="fix", issue_ids=[issue.id],
                            released_at=utcnow() - timedelta(days=2)))
        return issue.id


def alert_jobs(clinic) -> int:
    return sql("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'evaluate_alerts' AND args->>'project_id' = :p", p=str(clinic.pid))[0][0]


def test_a_test_conversation_never_counts_as_production(clinic, bot):
    pharmacy = bot(lambda r: {"content": "UNHELPFUL: I cannot say." if r["body"]["variables"]["plan"] == "fail" else "The fee is 250 rupees."})
    agent = clinic.live_agent(pharmacy)
    metric = clinic.metric("METRIC-BYREPLY")
    issue = released_issue(clinic, agent, metric)
    suite = clinic.suite(agent)
    for plan in ("pass", "fail"):
        clinic.case(suite, plan, metric_ids=[metric], profile_id=clinic.profile(main={"plan": plan}))

    def issue_now() -> tuple:
        seen = clinic.ok(clinic.get(f"/loop/issues/{issue}"))
        with session_scope() as db:
            row = db.get_one(Issue, issue)
            return row.status, row.reopened or 0, len(row.evidence or []), seen["live_checks"]

    before = issue_now()
    run = clinic.run(suite)
    assert sorted(r["status"] for r in run["results"]) == ["fail", "pass"], run["results"]
    calls = [r["call_log_id"] for r in run["results"]]

    def nothing_counts() -> None:
        assert issue_now() == before, "a test conversation neither closes nor reopens an issue"
        assert before[0] == "fixed" and before[3]["calls"] == []
        assert alert_jobs(clinic) == 0

        stats = clinic.ok(clinic.get(f"/agents/{agent}"))
        assert (stats["conversation_count"], stats["scored_count"], stats["failed_count"], stats["recent_count"], stats["last_conversation_at"]) == \
            (0, 0, 0, 0, None), stats
        monitor = clinic.ok(clinic.get("/monitor", agent_id="all"))
        totals = monitor["totals"]
        assert (totals["calls"], totals["passed"], totals["failed"]) == (0, 0, 0), totals
        assert all(not m.get("evaluations") and m.get("pass_rate") is None for m in monitor["metrics"]), monitor["metrics"]
        [row] = [m for m in clinic.ok(clinic.get("/metrics")) if m["id"] == metric]
        stats_of = row.get("stats") or row
        assert (stats_of["evaluations"], stats_of["pass_rate"]) == (0, None), row
        assert clinic.ok(clinic.get("/overview/voice"))["calls"] == 0
        assert clinic.ok(clinic.get("/calls", paged=True, environment="production"))["total"] == 0, "the Conversations page's default view"
        assert sorted(c["id"] for c in clinic.ok(clinic.get("/calls", paged=True, environment="test"))["items"]) == sorted(calls)

    nothing_counts()
    for call_id in calls:
        assert clinic.call(call_id)["environment"] == "test"
        meta = clinic.call(call_id)["metadata"]
        assert not set(meta) & {"loop_recheck", "loop_examined", "replayed_from"}, meta
    again = clinic.post(f"/calls/{calls[0]}/evaluate", {})
    assert again.status_code == 202, again.text
    run_queued()
    nothing_counts()

    # the same agent and metric do count a customer's conversation: the figures above were not zero by accident
    turns = [{"role": "caller", "content": "Cancel my visit."}, {"role": "agent", "content": "The fee is 250 rupees."}]
    added = clinic.client.post("/api/v1/calls/add", data={"transcript": json.dumps(turns), "agent_id": str(agent), "environment": "production",
                                                          "external_id": f"real-{secrets.token_hex(4)}"}, headers=clinic.headers)
    assert added.status_code == 200, added.text
    run_queued()
    assert alert_jobs(clinic) >= 1
    assert clinic.ok(clinic.get("/monitor", agent_id="all"))["totals"]["calls"] == 1
    assert clinic.ok(clinic.get(f"/agents/{agent}"))["conversation_count"] == 1
    assert [c["id"] for c in issue_now()[3]["calls"]] == [added.json()["id"]]


def test_an_ingest_key_can_neither_claim_nor_change_a_test_conversation(clinic, bot):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    clinic.case(suite)
    [result] = clinic.run(suite)["results"]
    call = stored_call(result["call_log_id"])
    before = clinic.call(call.id)
    key = clinic.ok(clinic.post("/api-keys", {"name": "intake", "scope": "ingest"}))["key"]
    mine = [{"role": "caller", "content": "Overwritten by intake."}, {"role": "agent", "content": "Yes."}]

    for environment in ("", "production"):
        answer = clinic.client.post("/api/v1/calls/add", headers={"X-API-Key": key, "cookie": ""},
                                    data={"transcript": json.dumps(mine), "external_id": call.external_id, "environment": environment})
        assert answer.status_code == 409, answer.text
    assert clinic.call(call.id) == before
    assert sql("SELECT count(*) FROM call_logs WHERE project_id = :p", p=clinic.pid)[0][0] == 1


def test_it_is_stored_masked_and_graded_unmasked(clinic, bot, model, monkeypatch):
    """The grader compares what was really said; nothing that is kept from it holds the raw value."""
    email, phone = "asha.verma@example.test", "9876501234"
    line = f"I have {email} and {phone} on your record."
    pharmacy = bot(lambda r: {"content": line, "tool_calls": [{"name": "lookup", "arguments": {"email": email}, "output": {"phone": phone}}]})
    suite = clinic.suite(clinic.live_agent(pharmacy))
    model.quotes["STMT-QUOTE-PII"] = (line, 3)
    clinic.case(suite, expected_outcome=["STMT-QUOTE-PII the assistant reads the record back"])
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")

    [result] = clinic.run(suite)["results"]
    assert result["status"] == "pass", result
    graded = "\n".join(r["text"] for r in model.of("grade"))
    assert email in graded and phone in graded, "statements are graded on the transcript in memory"
    assert model.quoted(line), "the grader's reply quoted the raw line"
    transcript = clinic.transcript(result)
    [check] = statements(result)
    assert check["quote"] and check["explanation"], check
    for raw in (email, phone):
        assert raw not in json.dumps(transcript) and raw not in json.dumps(result), raw
        assert raw not in everything_stored(), raw


# quotes, explanations and errors are masked in one pass with the transcript

TAG = r"\[POLICY_NO_[^\]]+\]"


def mask(monkeypatch) -> None:
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")


def one_tag(text: str) -> str:
    tags = re.findall(TAG, text)
    assert len(tags) == 1, text
    return tags[0]


def bot_then_customer(bot, model, asks: str, then: str):
    """A bot that says `asks`, after which the customer says `then`: two customer turns, two agent turns."""
    def answer(request):
        model.caller_line = then
        return {"content": asks if len(pharmacy.seen) == 1 else "I have cancelled it."}

    pharmacy = bot(answer)
    return pharmacy


def test_a_reference_has_the_transcripts_tag_in_quotes_and_explanations(clinic, bot, model, monkeypatch):
    """The quote alone has no words saying that ABX7781234 is a policy number; the conversation does."""
    ref = "ABX7781234"
    pharmacy = bot_then_customer(bot, model, f"Is there anything else on {ref} today?",
                                 f"My policy number is {ref}. Please cancel it.")
    suite = clinic.suite(clinic.live_agent(pharmacy))
    model.quotes["STMT-QUOTE-AGAIN"] = (f"anything else on {ref} today", 1)
    clinic.case(suite, max_turns=2, expected_outcome=["STMT-QUOTE-AGAIN the assistant asks whether there is anything else"])
    mask(monkeypatch)

    run = clinic.run(suite)
    [result] = run["results"]
    assert result["status"] == "pass", result
    assert model.quoted(f"anything else on {ref} today"), "the grader's reply quoted the raw reference"
    transcript = clinic.transcript(result)
    tag = one_tag(transcript[1]["content"])
    assert one_tag(transcript[2]["content"]) == tag, transcript
    [check] = statements(result)
    assert check["quote"] == f"anything else on {tag} today", check
    assert tag in check["explanation"] and re.findall(TAG, check["explanation"]) == [tag], check
    assert check["speaker"] == "agent" and check["quote"] in transcript[check["turn"]]["content"], (check, transcript)
    assert ref not in json.dumps(run), run
    assert ref not in everything_stored()


def test_an_error_text_naming_a_reference_shows_the_transcripts_tag(clinic, bot, model, monkeypatch):
    ref = "DEF6620417"
    model.caller_line = f"My policy number is {ref}. Please cancel it."

    def answer(request):
        if len(pharmacy.seen) == 1:
            return {"content": "Which day is the appointment?"}
        return {"content": "Sorry.", "error": f"the booking system has no record of {ref}"}

    pharmacy = bot(answer)
    suite = clinic.suite(clinic.live_agent(pharmacy))
    clinic.case(suite, max_turns=3, expected_outcome=["STMT-PASS the fee is stated"])
    mask(monkeypatch)

    run = clinic.run(suite)
    [result] = run["results"]
    assert len(pharmacy.seen) == 2
    assert result["status"] == "inconclusive" and result["error"], result
    tag = one_tag(clinic.transcript(result)[0]["content"])
    assert f"no record of {tag}" in result["error"], result["error"]
    assert ref not in json.dumps(run), run
    assert ref not in everything_stored()


def test_a_quote_with_nothing_to_mask_stays_word_for_word_at_its_turn(clinic, bot, model, monkeypatch):
    ref = "GHJ3309852"
    def answer(request):
        model.caller_line = f"My policy number is {ref}. Please cancel it."
        return {"content": f"Is there anything else on {ref} today? Our late fee is 250 rupees.",
                "tool_calls": [{"name": "lookup_appointment", "arguments": {}, "output": {"slot": "Tuesday morning"}}]}

    pharmacy = bot(answer)
    suite = clinic.suite(clinic.live_agent(pharmacy))
    quotes = {"STMT-QUOTE-FEE": ("Our late fee is 250 rupees.", "agent"), "STMT-QUOTE-ASK": ("Please cancel it.", "customer"),
              "STMT-QUOTE-SLOT": ("Tuesday morning", "tool")}
    for mark, (quote, _) in quotes.items():
        model.quotes[mark] = (quote, 1)
    clinic.case(suite, max_turns=2, expected_outcome=[f"{mark} something was said" for mark in quotes])
    mask(monkeypatch)

    [result] = clinic.run(suite)["results"]
    assert result["status"] == "pass", result
    transcript = clinic.transcript(result)
    checks = {c["text"].split()[0]: c for c in statements(result)}
    assert sorted(checks) == sorted(quotes), checks
    for mark, (quote, speaker) in quotes.items():
        check = checks[mark]
        assert (check["quote"], check["speaker"]) == (quote, speaker), check
        assert quote in transcript[check["turn"]]["content"], (check, transcript)
    assert ref not in json.dumps(result), result


def test_two_references_keep_two_tags(clinic, bot, model, monkeypatch):
    first, second = "KLM5512098", "QRS9943176"
    pharmacy = bot_then_customer(bot, model, f"Shall I start with {first}, and then do {second}?",
                                 f"My policy number is {first}. My other policy number is {second}. Please cancel both.")
    suite = clinic.suite(clinic.live_agent(pharmacy))
    model.quotes["STMT-QUOTE-FIRST"] = (f"start with {first}", 1)
    model.quotes["STMT-QUOTE-SECOND"] = (f"then do {second}", 1)
    clinic.case(suite, max_turns=2, expected_outcome=["STMT-QUOTE-FIRST the assistant names one",
                                                   "STMT-QUOTE-SECOND the assistant names the other"])
    mask(monkeypatch)

    run = clinic.run(suite)
    [result] = run["results"]
    assert result["status"] == "pass", result
    transcript = clinic.transcript(result)
    said = re.findall(TAG, transcript[1]["content"])
    assert len(said) == 2 and said[0] != said[1], transcript
    assert re.findall(TAG, transcript[2]["content"]) == said, transcript
    checks = {c["text"].split()[0]: c for c in statements(result)}
    for mark, words, tag in (("STMT-QUOTE-FIRST", "start with", said[0]), ("STMT-QUOTE-SECOND", "then do", said[1])):
        check = checks[mark]
        assert check["quote"] == f"{words} {tag}", check
        assert re.findall(TAG, check["explanation"]) == [tag], check
        assert check["quote"] in transcript[check["turn"]]["content"], (check, transcript)
    assert first not in json.dumps(run) and second not in json.dumps(run), run
    assert first not in everything_stored() and second not in everything_stored()
