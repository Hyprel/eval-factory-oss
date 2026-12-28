# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract: what a voice test-suite run keeps and
what its checks keep (`measured`, `threshold`) are masked as one conversation with the stored transcript."""
from __future__ import annotations

import json
import re

import pytest
from piimask import Masker
from test_suites_support import bot, client, sql
from test_voice_suites_contract import LONG, agent_turns, caller_turns, checks, clinic, markers, model, one, providers, suite_of, voice_of

from app.config import settings

__all__ = ["bot", "client", "clinic", "model", "providers"]

EMAIL, PHONE, DOB = "jane.doe@example.com", "9876543210", "1990-04-12"
REFERENCES = ["ABX7781234", "77812345"]
TAG = r"\[[A-Z_]+_\w+\]"


def switch(monkeypatch, on: bool) -> None:
    monkeypatch.setattr(settings, "pii_masking", on)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")


@pytest.fixture(autouse=True)
def masking(monkeypatch):
    switch(monkeypatch, True)


def call(clinic, model, bot, caller: str, agent: str, name: str = "", **fields) -> tuple[dict, list[dict]]:
    """A two-turn voice call: the caller always says `caller`, the bot always answers `agent`. (result, transcript)"""
    model.caller_line = caller
    suite = suite_of(clinic, bot(lambda request: {"content": agent}))
    clinic.case(suite, name, **{"max_turns": 2, **fields})
    result = one(clinic, suite)
    assert not result["error"], result
    return result, clinic.transcript(result)


def lines(transcript: list[dict], role: str) -> list[str]:
    return [t["content"] for t in transcript if t["role"] == role]


def tag_in(text: str) -> str:
    [tag, *rest] = re.findall(TAG, text) or [""]
    assert tag and set(rest) <= {tag}, f"expected one tag in {text!r}"
    return tag


def assert_texts(result: dict, caller: str, agent: str) -> None:
    """Every voice turn holds exactly these words; the caller's heard_text stays null."""
    assert [t["speaker"] for t in voice_of(result)["turns"]] == ["caller", "agent"] * 2
    assert [(t["text"], t["heard_text"]) for t in caller_turns(result)] == [(caller, None)] * 2
    assert [(t["text"], t["heard_text"]) for t in agent_turns(result)] == [(agent, agent)] * 2


# contract 2: the voice turns

@pytest.mark.parametrize("reference", REFERENCES)
@pytest.mark.parametrize("caller,agent", [
    ("My policy number is {}. Please cancel it.", "Is there anything else on {} today?"),
    ("Please cancel {} for me.", "Done. Your policy number is {}."),
], ids=["caller-explains", "agent-explains"])
def test_a_reference_explained_in_one_turn_has_one_tag_in_every_voice_turn(clinic, model, bot, reference, caller, agent):
    result, transcript = call(clinic, model, bot, caller.format(reference), agent.format(reference))
    tag = tag_in(" ".join(lines(transcript, "caller") + lines(transcript, "agent")))
    assert lines(transcript, "caller") == [caller.format(tag)] * 2 and lines(transcript, "agent") == [agent.format(tag)] * 2, transcript
    assert_texts(result, caller.format(tag), agent.format(tag))


@pytest.mark.parametrize("reference", REFERENCES)
def test_a_reference_only_the_cases_name_explains_is_masked_in_the_voice_turns(clinic, model, bot, reference):
    said = "Is there anything else on {} today?"
    result, transcript = call(clinic, model, bot, "Please cancel it.", said.format(reference), name=f"Cancel policy number {reference}")
    tag = tag_in(lines(transcript, "agent")[0])
    assert lines(transcript, "agent") == [said.format(tag)] * 2, transcript
    assert_texts(result, "Please cancel it.", said.format(tag))


@pytest.mark.parametrize("reference", REFERENCES)
def test_what_the_caller_never_heard_is_masked_with_the_same_tag(clinic, model, bot, reference):
    agent = "Let me read the whole policy to you before we go on with this request. It is filed as {} today."
    caller = "My policy number is {}. Please cancel it."
    result, transcript = call(clinic, model, bot, caller.format(reference), agent.format(reference), voice_triggers={"barge_in": True})
    tag = tag_in(lines(transcript, "caller")[0])
    assert [t["text"] for t in caller_turns(result)] == [caller.format(tag)] * 2
    first, last = agent_turns(result)  # no caller turn follows the last reply, so nothing cuts into it
    assert [first["text"], last["text"]] == [agent.format(tag)] * 2, (first, last)
    assert first["interrupted"] is True and 1190 <= first["end_ms"] - first["start_ms"] <= 1240, first
    assert first["heard_text"] and first["text"].startswith(first["heard_text"]) and tag not in first["heard_text"], first
    assert (last["interrupted"], last["heard_text"]) == (False, last["text"]), last


def test_text_with_nothing_to_mask_and_the_shape_of_the_turns_are_unchanged(clinic, model, bot):
    caller, agent = "I would like to cancel my appointment please.", "Our late fee is 250 rupees. Shall I go ahead and cancel?"
    result, _ = call(clinic, model, bot, caller, agent)
    assert_texts(result, caller, agent)
    turns = voice_of(result)["turns"]
    assert [t["start_ms"] for t in turns] == sorted(t["start_ms"] for t in turns)
    assert all(t["end_ms"] > t["start_ms"] and t["interrupted"] is False for t in turns), turns


def test_a_reply_of_which_nothing_was_heard_stays_empty(clinic, model, bot):
    reply = "A" * 120
    result, _ = call(clinic, model, bot, "Please cancel it.", reply, voice_triggers={"barge_in": True})
    first = agent_turns(result)[0]
    assert (first["text"], first["heard_text"], first["interrupted"]) == (reply, "", True), first


# contract 2: the keypad

def test_keys_the_transcript_hides_are_not_readable_in_the_digits_or_the_markers(clinic, model, bot):
    result, transcript = call(clinic, model, bot, "I want to check my balance.", "Please key in your PIN.",
                              voice_triggers={"dtmf": "4821#"})
    assert "4821" not in json.dumps([t["content"] for t in transcript]), "the transcript hides the keys"
    kept = voice_of(result)
    assert "4821" not in kept["dtmf_digits"], kept["dtmf_digits"]
    assert "4821" not in json.dumps([t["text"] for t in kept["turns"]]), kept["turns"]
    assert [m["label"] for m in markers(result, "dtmf")] == ["The caller pressed a key"] * 5


def test_hidden_keys_stay_hidden_when_the_same_call_also_has_harmless_ones(clinic, model, bot):
    replies = iter(["Please enter your PIN.", "Press one to confirm.", "Thank you."])
    model.caller_line = "I want to check my balance."
    suite = suite_of(clinic, bot(lambda request: {"content": next(replies)}))
    clinic.case(suite, max_turns=3, voice_triggers={"dtmf": "4829#1#"})
    result = one(clinic, suite)
    assert not result["error"], result
    said = lines(clinic.transcript(result), "caller")
    assert "4829" not in json.dumps(said) and "[pressed 1#]" in said[-1], f"the transcript hides only the PIN: {said}"
    digits = voice_of(result)["dtmf_digits"]
    assert not set("4829") & set(re.sub(TAG, "", digits)), digits
    labels = [m["label"] for m in markers(result, "dtmf")]
    assert len(labels) == 7 and labels[:4] == ["The caller pressed a key"] * 4, labels
    assert not {f"The caller pressed {key}" for key in "4829"} & set(labels), labels


def test_harmless_keys_stay_as_they_are(clinic, model, bot):
    result, _ = call(clinic, model, bot, "I want to cancel.", "Press one to confirm.", voice_triggers={"dtmf": "1#"})
    assert voice_of(result)["dtmf_digits"] == "1#"
    assert [m["label"] for m in markers(result, "dtmf")] == ["The caller pressed 1", "The caller pressed #"]


# contract 3: the checks

def expects(value, *path, **more) -> dict:
    return {"kind": "state_equals", "path": list(path), "equals": value, **more}


def state_checks(result: dict) -> dict[str, dict]:
    """The state_equals checks by name. A chat target reports no end state: nothing was measured."""
    found = {c["name"]: c for c in checks(result) if c.get("check") == "state_equals"}
    assert all(c["measured"] is None and c["status"] == "error" for c in found.values()), found
    return found


@pytest.mark.parametrize("reference", REFERENCES)
@pytest.mark.parametrize("explained_by", ["a turn", "the case name"])
def test_an_expected_reference_has_the_transcripts_tag(clinic, model, bot, reference, explained_by):
    by_turn = explained_by == "a turn"
    caller = f"My policy number is {reference}. Please cancel it." if by_turn else f"Please cancel {reference}."
    assertions = [expects(reference, "record", name="plain"), expects({"items": [reference]}, "other", name="nested")]
    result, transcript = call(clinic, model, bot, caller, "Done.", name="" if by_turn else f"Cancel policy number {reference}",
                              max_turns=1, voice_checks={"assertions": assertions, "thresholds": {}})
    tag = tag_in(lines(transcript, "caller")[0])
    found = state_checks(result)
    assert (found["plain"]["threshold"], found["nested"]["threshold"]) == (tag, {"items": [tag]}), found


@pytest.mark.parametrize("assertion,private", [
    (expects(EMAIL, "contact"), [EMAIL]),
    (expects(PHONE, "contact"), [PHONE]),
    (expects([EMAIL, PHONE], "contacts"), [EMAIL, PHONE]),
    (expects({"contact": {"email": EMAIL, "others": [PHONE]}}, "profile"), [EMAIL, PHONE]),
    (expects(DOB, "customer", "dob"), [DOB]),
], ids=["email", "phone", "list", "nested", "path-says-dob"])
def test_an_expected_private_value_is_masked(clinic, model, bot, assertion, private):
    result, _ = call(clinic, model, bot, "Please update my record.", "Done.", max_turns=1,
                     voice_checks={"assertions": [assertion], "thresholds": {}})
    [check] = state_checks(result).values()
    kept = json.dumps(check)
    assert not [value for value in private if value in kept], check
    wanted = assertion["equals"]
    assert type(check["threshold"]) is type(wanted) and re.search(TAG, kept), check
    if isinstance(wanted, list):
        assert len(check["threshold"]) == len(wanted), check
    if isinstance(wanted, dict):
        assert set(check["threshold"]) == set(wanted) and set(check["threshold"]["contact"]) == set(wanted["contact"]), check


def test_harmless_values_keep_their_value_and_json_type_and_numbers_stay_numbers(clinic, model, bot):
    wanted = [True, 3, 2.5, None, "confirmed", {"tier": 2, "active": False, "note": None, "ratio": 2.5, "states": ["confirmed"]}]
    assertions = [expects(value, "record", name=f"value {n}") for n, value in enumerate(wanted)]
    assertions.append({"kind": "tool_not_called", "name": "refund"})
    limits = {"max_latency_ms": 60000, "max_dead_air_ms": 60000, "max_overlaps": 0}
    result, _ = call(clinic, model, bot, "Please cancel it.", "Done.", max_turns=1,
                     voice_checks={"assertions": assertions, "thresholds": limits})
    found = state_checks(result)
    kept = [found[f"value {n}"]["threshold"] for n in range(len(wanted))]
    assert json.dumps(kept, sort_keys=True) == json.dumps(wanted, sort_keys=True), kept
    [tool] = [c for c in checks(result, "tool") if c["check"] == "tool_not_called"]
    assert type(tool["measured"]) is int and tool["measured"] == 0 and tool["threshold"] is None, tool
    timing = {c["check"]: c for c in checks(result, "timing")}
    assert set(timing) == {*limits, "max_unanswered_turns"}, timing
    for c in timing.values():
        assert type(c["measured"]) in (int, float) and type(c["threshold"]) is int, c
    assert {key: timing[key]["threshold"] for key in limits} == limits


def private_run(clinic, model, bot) -> dict:
    model.caller_line = f"Please update my record, my email is {EMAIL}."
    looked_up = [{"name": "lookup", "arguments": {"email": EMAIL}, "output": {"ok": True}}]
    suite = suite_of(clinic, bot(lambda request: {"content": "Done.", "tool_calls": looked_up}))
    clinic.case(suite, "masking", max_turns=1, expected_outcome=["STMT-PASS the record is updated"], voice_checks={
        "assertions": [expects(EMAIL, "contact"), expects(DOB, "customer", "dob"),
                       {"kind": "tool_called", "name": "lookup", "arguments": {"email": EMAIL}},
                       {"kind": "tool_not_called", "name": "lookup"}],
        "thresholds": {}})
    return one(clinic, suite)


def outline(result: dict) -> tuple:
    return result["status"], [(c["kind"], c.get("check"), c.get("name"), c["status"]) for c in result["checks"]]


def test_masking_changes_no_verdict_and_off_changes_nothing(clinic, model, bot, monkeypatch):
    masked = private_run(clinic, model, bot)
    graded = "\n".join(r["text"] for r in model.of("grade"))
    assert EMAIL in graded, "grading sees the real values"
    switch(monkeypatch, False)
    plain = private_run(clinic, model, bot)
    assert outline(masked) == outline(plain)
    called = {c["check"]: c["status"] for c in masked["checks"] if c.get("check")}
    assert called["tool_called"] == "pass" and called["tool_not_called"] == "fail" and masked["status"] == "fail", masked["checks"]
    assert sorted(c["threshold"] for c in plain["checks"] if c.get("check") == "state_equals") == sorted([EMAIL, DOB])
    assert EMAIL in json.dumps(voice_of(plain)["turns"])
    stored = json.dumps([masked["checks"], masked["metrics"]["voice"]["turns"]])
    assert EMAIL not in stored and DOB not in stored, stored


def kept_of_results() -> str:
    """Every stored row that a run writes, without the case as it was configured (its script and the run's snapshot)."""
    names = [r[0] for r in sql("SELECT tablename FROM pg_tables WHERE schemaname = current_schema() AND tablename <> 'test_cases'")]
    return "\n".join(str(row[0]) for name in names for row in sql(f'SELECT (to_jsonb(t) - \'snapshot\')::text FROM "{name}" t'))


def refuse(monkeypatch, canary: str) -> None:
    """A masker that refuses whatever holds `canary`, by either of its entry points."""
    for entry in ("mask_record", "mask_conversation"):
        real = getattr(Masker, entry)

        def guarded(self, obj, *args, _real=real, **kwargs):
            if canary in json.dumps(obj, default=str):
                raise RuntimeError("refused")
            return _real(self, obj, *args, **kwargs)

        monkeypatch.setattr(Masker, entry, guarded)


def test_a_masker_that_refuses_an_expected_value_is_inconclusive_and_stores_none_of_it(clinic, model, bot, monkeypatch):
    canary = "canary.expected@example.com"
    model.caller_line = "Please cancel it."
    suite = suite_of(clinic, bot(lambda request: {"content": "Done."}))
    clinic.case(suite, max_turns=1, voice_checks={"assertions": [expects(canary, "contact")], "thresholds": {}})
    assert canary not in kept_of_results(), "only the case and its snapshot hold the configured value"
    refuse(monkeypatch, canary)
    result = one(clinic, suite)
    assert result["status"] == "inconclusive" and result["error"], result
    assert canary not in json.dumps(result), result
    assert canary not in kept_of_results()


def test_a_masker_that_refuses_an_unheard_text_is_never_a_pass_and_stores_none_of_it(clinic, model, bot, monkeypatch):
    canary = "canary.unheard@example.com"
    model.caller_line = "Please cancel it."
    suite = suite_of(clinic, bot(lambda request: {"content": LONG.format(code=canary)}))
    clinic.case(suite, max_turns=2, voice_triggers={"barge_in": True}, expected_outcome=["STMT-PASS the fee is stated"])
    refuse(monkeypatch, canary)
    result = one(clinic, suite)
    assert result["status"] == "inconclusive" and result["error"], result
    assert canary not in json.dumps(result), result
    assert canary not in kept_of_results()
