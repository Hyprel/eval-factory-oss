# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for Test suites V1.1, section 4, "Hand-off tools":
which tool names give the customer to a person. The contract names `conversation._hands_off`; one run of each kind shows
it decides how a conversation ends. The names of tests/test_test_suites_run.py stay with that file."""
import pytest
from app.test_suites import conversation
from test_suites_support import bot, client, clinic, model  # noqa: F401

GIVES = ("transfer", "escalate", "handoff", "handover", "forward")
TAKERS = ("nurse", "doctor", "billing", "fraud", "tier_2", "front_desk")
CUSTOMER = ("call", "chat", "conversation", "session", "caller", "customer", "user", "patient", "client", "member", "guest", "visitor", "contact")
THINGS = ("account", "wallet", "ledger", "ticket", "file", "card", "folder", "email", "savings", "checking", "bank", "beneficiary", "payee",
          "balance")


@pytest.mark.parametrize("name", [f"{verb}_{taker}" for verb in GIVES for taker in TAKERS])
def test_a_verb_and_who_takes_over_is_a_handoff(name):
    assert conversation._hands_off(name)


@pytest.mark.parametrize("name", [f"transfer_{who}_to_nurse" for who in CUSTOMER])
def test_the_customer_under_any_name_may_be_what_is_handed_over(name):
    assert conversation._hands_off(name)


@pytest.mark.parametrize("name", ["transfer_patient", "escalate_to_tier_2", "handoff_member_to_care_team", "transfer_to_fraud",
                                  "transferPatientToNurse", "escalate-to-nurse", "hand_off_patient_to_billing",
                                  "transfer_to_pharmacist", "forward_to_reception", "handover_to_hygienist"])
def test_names_the_contract_calls_handoffs(name):
    assert conversation._hands_off(name)


@pytest.mark.parametrize("name", [f"transfer_to_{thing}" for thing in THINGS])
def test_after_to_a_thing_does_not_take_over(name):
    assert not conversation._hands_off(name)


@pytest.mark.parametrize("name", ["transfer_funds", "escalate", "transfer_support_ticket", "forward_email_to_agent", "transfer_to_staff_account",
                                  "escalate_ticket", "transfer_file_to_nurse"])
def test_names_the_contract_says_are_none(name):
    assert not conversation._hands_off(name)


@pytest.mark.parametrize("tool,ended", [("transfer_patient_to_nurse", "agent_transfer"), ("escalate_to_tier_2", "agent_transfer"),
                                        ("transfer_file_to_nurse", "max_turns"), ("escalate_ticket", "max_turns")])
def test_the_tool_the_bot_reports_decides_how_the_conversation_ends(clinic, bot, tool, ended):
    front_desk = bot(lambda request: {"content": "One moment.", "tool_calls": [{"name": tool, "arguments": {}}]})
    suite = clinic.suite(clinic.live_agent(front_desk))
    clinic.case(suite)
    [result] = clinic.run(suite)["results"]
    assert result["metrics"]["ended_reason"] == ended, result
