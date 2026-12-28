# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What the first review of PR 3 found: speaker labels, one bad record in a sync, traces that move or arrive in batches, and
deleted conversations that came back or left their resent words behind."""
import secrets
from types import SimpleNamespace

import pytest
from app.connectors import speakers
from test_b2_1_support import Tenant, client, judge, read_back, stores  # noqa: F401 - fixtures
from test_b2_3_intake_and_custom_contract import (  # noqa: F401 - helpers and fixtures
    bolna_agent, bolna_payload, conversations_of, ingest_key, masked, pg, reparse, shape, tenant, tool_span, traces, unmasked, vapi,
    vapi_stored)
from test_b2_3_plugins_contract import (  # noqa: F401
    ASKED, bolna_execution, exchange, otlp, saved_payloads, span, vapi_messages, vapi_report)

DATED = "assistant: Your booking is confirmed.\nDate: Monday\nTime: 3 PM\nuser: Thanks"


@pytest.mark.parametrize("text", [
    DATED, "Agent: Here you are.\nOrder: 123\nTotal: $50\nStatus: paid\nAddress: 1 Main Street\nUser: Ok", "Date: Monday\nTime: 3 PM",
    "assistant: We open:\nMonday: 9 to 5\nuser: Ok"])
def test_a_field_on_a_line_of_its_own_is_not_a_speaker(text):
    assert speakers.problem(text) == ""


@pytest.mark.parametrize("text", [
    "Client: hi\nAdvisor: hello", "assistant: hi\nPatient: hello", "agent: hi\nSpeaker 1: hello", "agent: hi\nPerson A: hello",
    "agent: hi\nLive Agent: hello", "agent: hi\n[00:04] Date: hello", "Maria: hi\nTom: hello"])
def test_an_unknown_speaker_is_still_refused(text):
    assert speakers.problem(text).endswith("unknown speaker role")


def test_a_reply_with_field_lines_is_stored_from_a_hook_and_the_intake_api(tenant):
    agent_id, path = bolna_agent(tenant)
    hooked = tenant.client.post(path, json=bolna_payload(agent_id, bolna_execution("dated-1", DATED)))
    assert hooked.json()["stored"] is True, hooked.text
    added = tenant.add("Agent: Here is your booking.\nDate: Monday\nUser: Thanks")
    assert added.status_code == 200, added.text


def _bolna_sync(tenant, monkeypatch, *executions):
    from app import stack
    from app.integrations.bolna import BolnaClient

    async def listed(self, *args, **kwargs):
        return list(executions)

    monkeypatch.setattr(BolnaClient, "list_executions", listed)
    monkeypatch.setattr(stack, "require_secret", lambda *a, **k: SimpleNamespace(value="synthetic", meta={}, id=None))
    agent_id, _ = bolna_agent(tenant)
    return lambda: tenant.client.post("/api/v1/calls/sync", headers=tenant.headers, json={"agent_id": agent_id, "evaluate": False})


def test_a_refused_record_does_not_stop_a_sync(tenant, monkeypatch):
    sync = _bolna_sync(tenant, monkeypatch, bolna_execution("s1"), bolna_execution("s2", DATED),
                       bolna_execution("s3", "assistant: Hi.\nClient: MARKER-WORDS"), bolna_execution("s4"))
    answer = sync()
    assert answer.status_code == 200 and answer.json()["imported"] == 3, answer.text
    assert {c[2] for c in conversations_of(tenant)} == {"s1", "s2", "s4"}
    [(bad, _)] = [(r, b) for r, b in saved_payloads(tenant.project_id, "bolna_execution") if r.status == "failed"]
    assert bad.note.startswith("unknown_role: ") and "MARKER" not in bad.note


def _tool(trace: str, sid: str, session: str, name: str, at: int) -> dict:
    return span(trace, sid * 16, "", name, at, at + 1, {"openinference.span.kind": "TOOL", "session.id": session, "tool.name": name,
                                                       "tool_call.id": f"tc-{name}", "input.value": "{}", "output.value": "ok"})


@pytest.mark.parametrize("order", ["platform_first", "trace_first"])
@pytest.mark.parametrize("who", ["admin", "ingest"])
def test_tools_from_two_trace_batches_are_both_kept(tenant, order, who):
    session = f"multi-{secrets.token_hex(3)}"
    key = ingest_key(tenant) if who == "ingest" else None
    if order == "platform_first":
        call = vapi_stored(tenant, session, vapi_messages())
    traces(tenant, otlp([_tool(secrets.token_hex(16), "a", session, "first_tool", 1)]), key)
    traces(tenant, otlp([_tool(secrets.token_hex(16), "b", session, "second_tool", 2)]), key)
    if order == "trace_first":
        call = vapi_stored(tenant, session, vapi_messages())
    assert [s[1] for s in shape(call) if s[0] == "tool_call"] == ["first_tool", "second_tool"]


def test_a_trace_whose_spans_all_move_away_takes_its_steps_with_it(tenant):
    first, second = f"from-{secrets.token_hex(3)}", f"to-{secrets.token_hex(3)}"
    trace = secrets.token_hex(16)
    call = vapi_stored(tenant, first, vapi_messages())
    before = shape(call)
    traces(tenant, otlp([_tool(trace, "a", first, "moved_tool", 1)]))
    traces(tenant, otlp([_tool(trace, "b", second, "other_tool", 2)]))
    assert shape(call) == before


def _delete(tenant, call: int) -> None:
    assert tenant.client.delete(f"/api/v1/calls/{call}", headers=tenant.headers).status_code == 200


def test_a_late_batch_that_names_no_session_does_not_bring_a_conversation_back(tenant):
    session, trace = f"del-{secrets.token_hex(3)}", secrets.token_hex(16)
    traces(tenant, exchange(session, trace))
    [(call, _, _)] = conversations_of(tenant)
    _delete(tenant, call)
    traces(tenant, otlp([span(trace, "9" * 16, "1" * 16, "agent", 0, 5,
                              {"openinference.span.kind": "AGENT", "input.value": "SECRET-ASK", "output.value": "SECRET-ANSWER"})]))
    assert not conversations_of(tenant)
    assert not saved_payloads(tenant.project_id, "otlp_traces_json")


def test_reparse_does_not_bring_back_the_trace_of_a_deleted_platform_call(tenant):
    session, trace = f"rp-{secrets.token_hex(3)}", secrets.token_hex(16)
    call = vapi_stored(tenant, session, vapi_messages())
    traces(tenant, otlp([span(trace, "c" * 16, "a" * 16, "agent", 0, 5,
                              {"openinference.span.kind": "AGENT", "input.value": "SECRET-ASK", "output.value": "SECRET-ANSWER"})]))
    traces(tenant, otlp([span(trace, "a" * 16, "", "root", 0, 6, {"openinference.span.kind": "CHAIN", "session.id": session})]))
    _delete(tenant, call)
    reparse(tenant.project_id, "stored")
    assert not conversations_of(tenant)


@pytest.mark.parametrize("mask", [False, True])
def test_a_resend_of_a_deleted_conversation_leaves_nothing_saved(tenant, mask, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "pii_masking", mask)
    monkeypatch.setattr(settings, "piimask_tag_key", "k")
    session = f"ar-{secrets.token_hex(3)}"
    _delete(tenant, vapi_stored(tenant, session, vapi_messages()))
    vapi(tenant, vapi_report(session, vapi_messages()))
    traces(tenant, exchange(session, secrets.token_hex(16)))
    added = tenant.client.post("/api/v1/calls/add", headers=ingest_key(tenant), data={"external_id": session, "transcript": f"user: {ASKED}"})
    assert added.status_code < 500
    assert not [r for f in ("vapi_report", "otlp_traces_json") for r, _ in saved_payloads(tenant.project_id, f)]


def test_repeated_syncs_of_a_deleted_conversation_save_nothing(tenant, monkeypatch):
    session = f"sy-{secrets.token_hex(3)}"
    sync = _bolna_sync(tenant, monkeypatch, bolna_execution(session))
    sync()
    [(call, _, _)] = conversations_of(tenant)
    _delete(tenant, call)
    for _ in range(2):
        assert sync().status_code == 200
    assert not conversations_of(tenant)
    assert not saved_payloads(tenant.project_id, "bolna_execution")


def test_an_admin_who_recreates_a_conversation_gets_its_traces_again(tenant):
    session = f"rc-{secrets.token_hex(3)}"
    call = vapi_stored(tenant, session, vapi_messages())
    traces(tenant, tool_span(session, trace=secrets.token_hex(16)))
    _delete(tenant, call)
    again = tenant.added([{"role": "user", "content": "a", "start_time": 0, "end_time": 1},
                          {"role": "assistant", "content": "b", "start_time": 4, "end_time": 5}], session, evaluate=False)
    traces(tenant, tool_span(session, trace=secrets.token_hex(16)))
    assert ("tool_call", "lookup_order") in [s[:2] for s in shape(again)]
    assert not pg("SELECT 1 FROM deleted_conversations WHERE project_id = :p AND source <> 'otel'", p=tenant.project_id)
