# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-3 (live connector plugins): intake over HTTP and `custom` agents (BUCKET2-CONTRACT.md §6.2 to §6.7). The number
in a test's name is its item in §6.7; item 1 is in tests/contract/test_b2_3_plugins_contract.py. Every conversation,
card number and phone number here is synthetic."""
import gzip
import json
import logging
import os
import random
import re
import secrets
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from background import worker  # noqa: F401
from sqlalchemy import select, text
from test_b2_1_support import (
    BACKEND,
    Proxy,
    Tenant,
    ch,
    client,  # noqa: F401
    conversation,
    ingest,
    judge,  # noqa: F401
    read_back,
    row,
    stores,  # noqa: F401
    turn,
)
from test_b2_3_plugins_contract import (
    ANSWERED,
    ASKED,
    TRACE,
    bolna_execution,
    exchange,
    observe_body,
    otlp,
    saved_payloads,
    span,
    turns_of,
    vapi_call,
    vapi_messages,
    vapi_report,
)

VAPI = "/observability/v1/vapi/observe/"
OBSERVE = "/observability/v1/observe/"
SPOKEN = [{"role": "user", "content": ASKED}, {"role": "assistant", "content": ANSWERED}]
CUSTOM_409 = re.compile(r"^This agent runs in your own code, so Eval Factory cannot .+ it\.$")


@pytest.fixture(autouse=True)
def unmasked(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "pii_masking", False)
    monkeypatch.setattr(settings, "piimask_config", "")


@pytest.fixture()
def masked(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "b23-contract-key")


@pytest.fixture()
def tenant(client):
    return Tenant(client)


def pg(statement: str, **values) -> list:
    from app.db import engine

    with engine.begin() as conn:
        result = conn.execute(text(statement), values)
        return list(result.all()) if result.returns_rows else []


def conversations_of(tenant, external_id: str | None = None) -> list[tuple[int, str, str]]:
    """(id, source, external_id) of the project's conversations."""
    query = "SELECT id, source, external_id FROM call_logs WHERE project_id = :p"
    if external_id is not None:
        query += " AND external_id = :e"
    return [tuple(r) for r in pg(query + " ORDER BY id", p=tenant.project_id, e=external_id)]


def sources_of(call_id: int) -> set[str]:
    return {s for (s,) in pg("SELECT source FROM conversation_sources WHERE conversation_id = :i", i=call_id)}


def analytics_rows(project_id: int) -> list[dict]:
    return [r for table in ("conversations", "conversation_steps", "eval_scores") for r in ch(f"SELECT * FROM {table} WHERE project_id = {project_id}")]


def vapi(tenant, body: dict):
    return tenant.client.post(VAPI, json=body, headers=tenant.headers)


def vapi_stored(tenant, external_id: str, messages: list[dict] | None = None, **artifact) -> int:
    answer = vapi(tenant, vapi_report(external_id, messages, **artifact))
    assert answer.status_code == 201, answer.text
    return answer.json()["id"]


def traces(tenant, body: bytes, headers: dict | None = None):
    answer = tenant.client.post("/v1/traces", content=body, headers={**(headers or tenant.headers), "Content-Type": "application/json"})
    assert answer.status_code == 200, answer.text
    return answer


def observe(tenant, body: dict, headers: dict | None = None):
    return tenant.client.post(OBSERVE, json=body, headers=headers or tenant.headers)


def ingest_key(tenant) -> dict:
    from app.db import session_scope
    from app.models import ApiKey
    from app.security import hash_token, new_token

    raw = new_token("cb_")
    with session_scope() as db:
        db.add(ApiKey(project_id=tenant.project_id, name="ingest", prefix=raw[:7], key_hash=hash_token(raw), scope="ingest"))
    return {"X-API-Key": raw}


def tool_span(session: str, *, trace: str = TRACE, output: str = "shipped") -> bytes:
    """A trace that says nothing aloud: a root that starts the clock and one tool call two seconds in."""
    root = span(trace, "a" * 16, "", "agent", 0, 5, {"openinference.span.kind": "AGENT", "session.id": session})
    tool = span(trace, "b" * 16, "a" * 16, "lookup_order", 2, 3, {"openinference.span.kind": "TOOL", "session.id": session, "tool.name": "lookup_order",
                                                                  "tool_call.id": "tc-1", "input.value": '{"order_id": "17"}', "output.value": output})
    return otlp([root, tool])


def shape(call_id: int) -> list[tuple]:
    made = []
    for s in read_back(call_id)[0].steps:
        if s.kind == "turn":
            made.append(("turn", s.role, s.content))
        elif s.kind == "tool_call":
            made.append(("tool_call", s.name))
        elif s.kind == "tool_result":
            made.append(("tool_result", s.status))
    return made


MERGED = [("turn", "user", ASKED), ("tool_call", "lookup_order"), ("tool_result", "ok"), ("turn", "assistant", ANSWERED)]


@pytest.mark.parametrize("order", ["vapi_first", "otlp_first"])
def test_02_vapi_and_otlp_with_one_id_are_one_conversation_in_either_order(tenant, order):
    external_id = f"two-{secrets.token_hex(4)}"
    trace = secrets.token_hex(16)
    if order == "vapi_first":
        call_id = vapi_stored(tenant, external_id, vapi_messages())
        traces(tenant, tool_span(external_id, trace=trace))
    else:
        traces(tenant, tool_span(external_id, trace=trace))
        call_id = vapi_stored(tenant, external_id, vapi_messages())
    assert conversations_of(tenant) == [(call_id, "vapi", external_id)]
    assert sources_of(call_id) == {"vapi", "otel"}
    assert shape(call_id) == MERGED
    assert sorted(s.span_id for s in read_back(call_id)[0].spans) == ["a" * 16, "b" * 16]


def test_03_a_later_delivery_with_metadata_only_erases_nothing(tenant):
    external_id = f"meta-{secrets.token_hex(4)}"
    recording = "https://example.invalid/synthetic.wav"
    call_id = vapi_stored(tenant, external_id, vapi_messages(tool="result"), recordingUrl=recording)
    before = shape(call_id)
    assert [k for k, *_ in before] == ["turn", "tool_call", "tool_result", "turn"]

    assert vapi(tenant, vapi_report(external_id, [])).status_code in (200, 201)
    ingest(tenant.project_id, conversation([], external_id, source_type="vapi", metadata={"later": "yes"}), via="webhook")

    assert conversations_of(tenant) == [(call_id, "vapi", external_id)]
    assert shape(call_id) == before
    assert row(call_id).recording_url == recording
    assert read_back(call_id)[0].metadata["later"] == "yes"
    assert len(row(call_id).transcript) == len(before)


def test_04_a_late_result_replaces_not_recorded_and_never_the_reverse(tenant):
    external_id = f"tool-{secrets.token_hex(4)}"

    def statuses(call_id: int) -> list[str]:
        return [s.status for s in read_back(call_id)[0].steps if s.kind == "tool_result"]

    call_id = vapi_stored(tenant, external_id, vapi_messages(tool="call"))
    assert statuses(call_id) == ["not_recorded"]
    assert vapi_stored(tenant, external_id, vapi_messages(tool="result")) == call_id
    assert statuses(call_id) == ["ok"]
    assert vapi(tenant, vapi_report(external_id, vapi_messages(tool="call"), recordingUrl="")).status_code in (200, 201)
    assert statuses(call_id) == ["ok"]


def test_05_a_phone_number_as_the_id_joins_both_routes_and_is_stored_nowhere(tenant, masked):
    from app.config import settings
    from app.db import Base, engine

    number = f"98765{random.randrange(10**5):05d}"
    vapi_stored(tenant, number, vapi_messages())
    traces(tenant, tool_span(number, trace=secrets.token_hex(16)))

    [(call_id, source, external_id)] = conversations_of(tenant)
    assert source == "vapi" and external_id != number
    assert sources_of(call_id) == {"vapi", "otel"}
    with engine.connect() as conn:
        postgres = "\n".join(str(r) for table in Base.metadata.sorted_tables if table.name != "pii_policies" for r in conn.execute(select(table)))
    assert number not in postgres
    assert number not in json.dumps(analytics_rows(tenant.project_id), default=str)
    for path in (settings.data_dir / "raw").rglob("*.gz"):
        assert number.encode() not in gzip.decompress(path.read_bytes())


def test_06_planner_text_is_a_note_and_never_speech(tenant, judge):
    marker = "PLANNER-ZEBRA call the order lookup then answer"
    external_id, trace = f"plan-{secrets.token_hex(4)}", secrets.token_hex(16)
    tenant.metric("Reads everything", type="llm_judge", prompt="Grade it.\n{{transcript}}\nJSON={{transcript_json}}")
    root = span(trace, "a" * 16, "", "support_agent", 0, 5, {"openinference.span.kind": "AGENT", "session.id": external_id,
                                                            "input.value": ASKED, "output.value": ANSWERED})
    planner = span(trace, "b" * 16, "a" * 16, "planner", 0.1, 0.5, {
        "openinference.span.kind": "LLM", "session.id": external_id,
        "llm.input_messages.0.message.role": "system", "llm.input_messages.0.message.content": "You plan the next steps for the support agent.",
        "llm.input_messages.1.message.role": "user", "llm.input_messages.1.message.content": ASKED,
        "llm.output_messages.0.message.role": "assistant", "llm.output_messages.0.message.content": marker})
    traces(tenant, otlp([root, planner]))

    [(call_id, _, _)] = conversations_of(tenant, external_id)
    conv, transcript = read_back(call_id)
    assert [s for s in conv.steps if s.kind == "note" and "PLANNER-ZEBRA" in s.content], conv.steps
    assert turns_of(conv) == [("user", ASKED), ("assistant", ANSWERED)]
    assert "ZEBRA" not in json.dumps(transcript)
    assert "ZEBRA" not in json.dumps(tenant.get(call_id)["transcript"])
    judge.prompts.clear()
    tenant.score(call_id)
    assert judge.prompts and not [p for p in judge.prompts if "ZEBRA" in p]


@pytest.mark.parametrize("labels", ["Client: {words}\nAdvisor: Done.", "Agent: How can I help?\nClient: {words}\nAgent: Done."])
def test_07_client_and_advisor_labels_are_422_and_nothing_is_stored(tenant, labels):
    from app.enums import PayloadStatus

    words = "please close my synthetic account"
    answer = tenant.add(labels.format(words=words), f"labels-{secrets.token_hex(4)}")
    assert answer.status_code == 422, answer.text
    assert "unknown_role" in answer.text and words not in answer.text
    assert not conversations_of(tenant)
    assert not analytics_rows(tenant.project_id)
    [(saved, body)] = saved_payloads(tenant.project_id, "calls_add")
    assert saved.status == PayloadStatus.FAILED
    assert "unknown_role" in saved.note and words not in saved.note
    assert body and words.encode() in body


def bolna_agent(tenant) -> tuple[int, str]:
    """A Bolna agent of this project: (id, webhook path)."""
    from app.db import session_scope
    from app.models import Agent

    made = tenant.client.post("/api/v1/agents", headers=tenant.headers,
                              json={"name": "Bolna contract", "provider": "bolna", "provider_config": {"agent_id": str(uuid.uuid4())}})
    assert made.status_code == 200, made.text
    with session_scope() as db:
        token = db.get_one(Agent, made.json()["id"]).provider_config["webhook_token"]
    return made.json()["id"], f"/api/v1/hooks/bolna/{token}"


def bolna_payload(agent_id: int, execution: dict) -> dict:
    from app.db import session_scope
    from app.models import Agent

    with session_scope() as db:
        return {**execution, "agent_id": db.get_one(Agent, agent_id).provider_config["agent_id"]}


def refused(tenant, format: str, reason: str, marker: str) -> None:
    """A strict rejection: no conversation anywhere, the masked payload kept as failed with its reason code."""
    from app.enums import PayloadStatus

    assert not conversations_of(tenant)
    assert not analytics_rows(tenant.project_id)
    [(saved, body)] = saved_payloads(tenant.project_id, format)
    assert saved.status == PayloadStatus.FAILED, (saved.status, saved.note)
    assert reason in saved.note and marker not in saved.note
    assert body and marker.encode() in body


@pytest.mark.parametrize(("reason", "body"), [
    ("unknown_role", observe_body("strict-1", [{"role": "assistant", "content": "Hi."}, {"role": "Advisor", "content": "MARKER-WORDS"}])),
    ("missing_external_id", observe_body("", [{"role": "user", "content": "MARKER-WORDS"}])),
    ("invalid_conversation", observe_body("x" * 201, [{"role": "user", "content": "MARKER-WORDS"}])),
], ids=["unknown_role", "missing_external_id", "invalid_conversation"])
def test_a_rejected_observe_is_422_and_its_payload_is_kept_as_failed(tenant, reason, body):
    answer = observe(tenant, body)
    assert answer.status_code == 422, answer.text
    assert reason in answer.text and "MARKER-WORDS" not in answer.text
    refused(tenant, "observe", reason, "MARKER-WORDS")


def test_a_hook_answers_a_rejection_200_stored_false(tenant):
    agent_id, path = bolna_agent(tenant)
    said = "assistant: How can I help?\nClient: MARKER-WORDS"
    answer = tenant.client.post(path, json=bolna_payload(agent_id, bolna_execution(f"b-{secrets.token_hex(4)}", said)))
    assert answer.status_code == 200, answer.text
    assert answer.json()["stored"] is False
    refused(tenant, "bolna_execution", "unknown_role", "MARKER-WORDS")


def test_unmergeable_steps_leave_the_conversation_and_mark_the_payload_failed(tenant):
    from app.enums import PayloadStatus

    external_id = f"untimed-{secrets.token_hex(4)}"
    call_id = ingest(tenant.project_id, conversation([turn(1, "user", ASKED), turn(2, "assistant", ANSWERED)], external_id,
                                                     source_type="vapi", capabilities=frozenset({"turn_text"})), via="webhook")
    before = shape(call_id)
    traces(tenant, tool_span(external_id, trace=secrets.token_hex(16), output="MARKER-RESULT"))
    assert conversations_of(tenant) == [(call_id, "vapi", external_id)]
    assert shape(call_id) == before
    [(saved, body)] = saved_payloads(tenant.project_id, "otlp_traces_json")
    assert saved.status == PayloadStatus.FAILED, (saved.status, saved.note)
    assert "unmergeable_steps" in saved.note and "MARKER-RESULT" not in saved.note
    assert body and b"MARKER-RESULT" in body


def test_08_an_ingest_key_adds_spans_but_never_changes_speech(tenant):
    external_id = f"ingest-{secrets.token_hex(4)}"
    call_id = vapi_stored(tenant, external_id, vapi_messages())
    key = ingest_key(tenant)
    before = (shape(call_id), row(call_id).transcript, row(call_id).agent_id)

    traces(tenant, tool_span(external_id, trace=secrets.token_hex(16)), key)
    assert sorted(s.span_id for s in read_back(call_id)[0].spans) == ["a" * 16, "b" * 16]
    assert turns_of(read_back(call_id)[0]) == [("user", ASKED), ("assistant", ANSWERED)]
    traces(tenant, exchange(external_id, secrets.token_hex(16), "OVERWRITTEN", "OVERWRITTEN"), key)
    assert turns_of(read_back(call_id)[0]) == [("user", ASKED), ("assistant", ANSWERED)]

    after = (shape(call_id), row(call_id).transcript, row(call_id).agent_id)
    answer = tenant.client.post("/api/v1/calls/add", headers=key, data={"external_id": external_id, "transcript": "Agent: OVERWRITTEN"})
    assert answer.status_code == 409, answer.text
    observed = observe(tenant, {"call_id": external_id, "transcript_type": "vapi", "transcript_json": [{"role": "bot", "message": "OVERWRITTEN"}]}, key)
    assert observed.status_code == 409, observed.text
    assert (shape(call_id), row(call_id).transcript, row(call_id).agent_id) == after
    assert turns_of(read_back(call_id)[0]) == [("user", ASKED), ("assistant", ANSWERED)]
    assert after[2] == before[2]
    assert conversations_of(tenant, external_id) == [(call_id, "vapi", external_id)]


REPLAY = """
import asyncio, inspect, json
from app.db import session_scope
from app.services.ingest import replay_unstored

async def main():
    with session_scope() as db:
        summary = replay_unstored(db)
        if inspect.isawaitable(summary):
            summary = await summary
    print("SUMMARY=" + json.dumps(summary, default=str))

asyncio.run(main())
"""


def replay(env: dict) -> dict:
    ran = subprocess.run([sys.executable, "-c", REPLAY], cwd=BACKEND, env=env, capture_output=True, text=True, timeout=180)
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-4000:]
    [summary] = [line.removeprefix("SUMMARY=") for line in ran.stdout.splitlines() if line.startswith("SUMMARY=")]
    made = json.loads(summary)
    assert isinstance(made, dict), made
    return made


def test_09_clickhouse_down_during_a_bolna_hook_then_replay_creates_it_once(stores):
    stores.migrate()
    project = stores.project()
    admin = {"X-API-Key": stores.api_key(project)}
    proxy = Proxy(stores.ch_url)
    proxy.start()
    try:
        with stores.server(CLICKHOUSE_URL=proxy.url) as (http, _):
            platform_agent, external_id = str(uuid.uuid4()), f"down-{secrets.token_hex(4)}"
            made = http.post("/api/v1/agents", headers=admin, json={"name": "Bolna down", "provider": "bolna", "provider_config": {"agent_id": platform_agent}})
            assert made.status_code == 200, made.text
            token = stores.one("SELECT provider_config->>'webhook_token' FROM agents WHERE id = :i", i=made.json()["id"])
            proxy.stop()
            answer = http.post(f"/api/v1/hooks/bolna/{token}", json=bolna_execution(external_id, agent_id=platform_agent))
            assert answer.status_code == 503, answer.text
            assert answer.headers["retry-after"] == "5"
            assert stores.one("SELECT count(*) FROM call_logs WHERE project_id = :p", p=project) == 0
            assert stores.sql("SELECT status FROM raw_payloads WHERE project_id = :p", p=project) == [("received",)]
            proxy.start()
            stores.sql("UPDATE raw_payloads SET received_at = now() - interval '6 minutes' WHERE project_id = :p", p=project)
            for _ in range(2):
                replay(stores.env())
                assert stores.sql("SELECT source, external_id FROM call_logs WHERE project_id = :p", p=project) == [("bolna", external_id)]
    finally:
        proxy.stop()


def test_replay_waits_five_minutes_and_gives_up_after_a_day(tenant):
    agent_id, path = bolna_agent(tenant)
    ages = {"fresh": "1 minute", "due": "6 minutes", "old": "25 hours"}
    for name in ages:
        answer = tenant.client.post(path, json=bolna_payload(agent_id, bolna_execution(f"{name}-{tenant.project_id}")))
        assert answer.status_code == 200 and answer.json()["stored"], answer.text
    pg("DELETE FROM call_logs WHERE project_id = :p", p=tenant.project_id)
    for name, age in ages.items():
        pg(f"UPDATE raw_payloads SET status = 'received', received_at = now() - interval '{age}' WHERE project_id = :p AND :e = ANY(refs)",
           p=tenant.project_id, e=f"{name}-{tenant.project_id}")

    replay({**os.environ, "PII_MASKING": "false"})

    assert [(s, e) for _, s, e in conversations_of(tenant)] == [("bolna", f"due-{tenant.project_id}")]
    statuses = {refs[0].split("-")[0]: status for refs, status in pg("SELECT refs, status FROM raw_payloads WHERE project_id = :p", p=tenant.project_id)}
    assert statuses == {"fresh": "received", "due": "stored", "old": "failed"}


def delete(call_id: int) -> None:
    from app.db import session_scope
    from app.services.deletion import delete_conversation

    with session_scope() as db:
        delete_conversation(db, call_id, reason="user")


def reparse(project_id: int, status: str) -> str:
    ran = subprocess.run([sys.executable, "-m", "app.reparse", "--project", str(project_id), "--status", status, "--apply"], cwd=BACKEND,
                         env={**os.environ, "PII_MASKING": "false"}, capture_output=True, text=True, timeout=180)
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-4000:]
    return ran.stdout


def test_10_a_deleted_conversation_stays_gone_except_for_an_admin(tenant, monkeypatch):
    from app import stack
    from app.integrations.vapi import VapiClient

    external_id, assistant = f"gone-{secrets.token_hex(4)}", str(uuid.uuid4())
    call_id = vapi_stored(tenant, external_id, vapi_messages())
    delete(call_id)
    assert not conversations_of(tenant)

    again = vapi(tenant, vapi_report(external_id, vapi_messages(answered="Said after deletion.")))
    assert again.status_code == 200, again.text
    assert not conversations_of(tenant)

    agent = tenant.client.post("/api/v1/agents", headers=tenant.headers,
                               json={"name": "Vapi sync", "provider": "vapi", "provider_config": {"assistant_id": assistant}})
    assert agent.status_code == 200, agent.text

    async def list_calls(self, *args, **kwargs):
        return [vapi_call(external_id, assistantId=assistant)]

    monkeypatch.setattr(VapiClient, "list_calls", list_calls)
    monkeypatch.setattr(stack, "require_secret", lambda *a, **k: SimpleNamespace(value="synthetic", meta={}, id=None))
    synced = tenant.client.post("/api/v1/calls/sync", headers=tenant.headers, json={"agent_id": agent.json()["id"], "evaluate": False})
    assert synced.status_code == 200, synced.text
    assert not conversations_of(tenant)

    traces(tenant, tool_span(external_id, trace=secrets.token_hex(16)))
    assert not conversations_of(tenant, external_id)

    pg("UPDATE raw_payloads SET status = 'received' WHERE project_id = :p AND status <> 'deleted'", p=tenant.project_id)
    reparse(tenant.project_id, "received")
    assert not conversations_of(tenant, external_id)

    added = tenant.added(SPOKEN, external_id, evaluate=False)
    assert [(c, e) for c, _, e in conversations_of(tenant)] == [(added, external_id)]


def test_10_only_an_admin_brings_back_a_deleted_calls_add_conversation(tenant):
    external_id = f"back-{secrets.token_hex(4)}"
    delete(tenant.added(SPOKEN, external_id, evaluate=False))
    answer = tenant.client.post("/api/v1/calls/add", headers=ingest_key(tenant),
                                data={"external_id": external_id, "transcript": json.dumps(SPOKEN), "evaluate": "false"})
    assert answer.status_code != 200 and answer.status_code < 500, answer.text
    assert not conversations_of(tenant)
    added = tenant.added(SPOKEN, external_id, evaluate=False)
    assert conversations_of(tenant) == [(added, "api", external_id)]
    assert tenant.added(SPOKEN, external_id, evaluate=False) == added


def card_number() -> str:
    """A made-up card number that passes the Luhn check."""
    digits = [4, *(random.randrange(10) for _ in range(14))]
    total = sum(d if i % 2 else (d * 2 - 9 if d > 4 else d * 2) for i, d in enumerate(digits))
    return "".join(map(str, [*digits, (10 - total % 10) % 10]))


def test_11_no_plugin_log_or_rejection_sees_a_planted_card_number(tenant, masked, monkeypatch, caplog):
    from app.connectors import registry

    card, seen, rejections = card_number(), [], []

    def spy(original):
        def parse(self, raw, config):
            seen.append((self.name, bytes(raw)))
            result = original(self, raw, config)
            rejections.extend(result.report.rejected)
            return result

        return parse

    for cls in {type(plugin) for plugin in registry.PLUGINS.values()}:
        monkeypatch.setattr(cls, "parse", spy(cls.parse))
    caplog.set_level(logging.DEBUG)
    said = f"My card number is {card}, please check it."
    agent_id, path = bolna_agent(tenant)

    vapi_stored(tenant, f"card-v-{tenant.project_id}", vapi_messages(asked=said))
    assert tenant.client.post(path, json=bolna_payload(agent_id, bolna_execution(f"card-b-{tenant.project_id}", f"user: {said}\nassistant: Ok."))).status_code == 200
    assert observe(tenant, observe_body(f"card-o-{tenant.project_id}", [{"role": "user", "content": said}])).status_code == 201
    tenant.added([{"role": "user", "content": said}], f"card-a-{tenant.project_id}", evaluate=False)
    traces(tenant, exchange(f"card-t-{tenant.project_id}", secrets.token_hex(16), said, "Ok."))
    bad = observe(tenant, observe_body(f"card-x-{tenant.project_id}", [{"role": "Advisor", "content": said}]))
    assert bad.status_code == 422, bad.text

    assert {name for name, _ in seen} >= {"vapi_report", "bolna_execution", "observe", "calls_add", "otlp_traces_json"}
    assert not [name for name, raw in seen if card.encode() in raw]
    assert card not in caplog.text
    assert rejections and not [r for r in rejections if card in r.detail or "please check it" in r.detail]
    assert card not in bad.text


def test_12_ingest_canonical_with_masking_on_and_no_policy_version_stores_nothing(tenant, masked):
    from app.db import session_scope
    from app.services.ingest import MaskingRequired, ingest_canonical

    conv = conversation([turn(1, "user", ASKED, 0, 1)], f"mask-{secrets.token_hex(4)}", source_type="vapi")
    with pytest.raises(MaskingRequired), session_scope() as db:
        ingest_canonical(db, tenant.project_id, conv, via="webhook", by=None, policy_version=None)
    assert not conversations_of(tenant)
    assert not analytics_rows(tenant.project_id)


def two_batches(tenant, session: str, trace: str) -> None:
    child = span(trace, "c" * 16, "a" * 16, "llm", 0.5, 1, {"openinference.span.kind": "LLM", "llm.model_name": "synthetic"})
    traces(tenant, otlp([child]))
    root = span(trace, "a" * 16, "", "agent", 0, 5, {"openinference.span.kind": "AGENT", "session.id": session,
                                                     "input.value": ASKED, "output.value": ANSWERED})
    traces(tenant, otlp([root]))


def test_13_a_session_id_in_the_last_batch_leaves_one_conversation(tenant):
    session, trace = f"late-{secrets.token_hex(4)}", secrets.token_hex(16)
    two_batches(tenant, session, trace)
    [(call_id, source, external_id)] = conversations_of(tenant)
    assert (source, external_id) == ("otel", session)
    assert sorted(s.span_id for s in read_back(call_id)[0].spans) == ["a" * 16, "c" * 16]


def test_13_a_late_session_id_moves_the_spans_to_the_platforms_conversation(tenant):
    session, trace = f"late-{secrets.token_hex(4)}", secrets.token_hex(16)
    call_id = vapi_stored(tenant, session, vapi_messages())
    two_batches(tenant, session, trace)
    assert conversations_of(tenant) == [(call_id, "vapi", session)]
    assert sorted(s.span_id for s in read_back(call_id)[0].spans) == ["a" * 16, "c" * 16]


def custom(tenant, **fields):
    made = tenant.client.post("/api/v1/agents", headers=tenant.headers, json={"provider": "custom", "name": "Own code", "channel": "voice", **fields})
    assert made.status_code == 200, made.text
    return made.json()


def agent_of(tenant, agent_id: int) -> dict:
    answer = tenant.client.get(f"/api/v1/agents/{agent_id}", headers=tenant.headers)
    assert answer.status_code == 200, answer.text
    return answer.json()


def refused_as_custom(answer) -> None:
    assert answer.status_code == 409, answer.text
    assert CUSTOM_409.match(answer.json()["detail"]), answer.json()


@pytest.mark.parametrize("channel", ["voice", "chat"])
def test_14_a_custom_agent_needs_only_a_name_and_a_channel(tenant, channel):
    made = custom(tenant, channel=channel)
    assert (made["provider"], made["channel"]) == ("custom", channel)
    assert agent_of(tenant, made["id"])["channel"] == channel


@pytest.mark.parametrize("body", [{"name": "No channel"}, {"name": "Bad channel", "channel": "email"}, {"name": "Empty", "channel": ""},
                                  {"channel": "voice"}], ids=["no_channel", "bad_channel", "empty_channel", "no_name"])
def test_14_a_custom_agent_without_a_name_or_a_channel_is_422(tenant, body):
    answer = tenant.client.post("/api/v1/agents", headers=tenant.headers, json={"provider": "custom", **body})
    assert answer.status_code == 422, answer.text
    assert not tenant.client.get("/api/v1/agents", headers=tenant.headers).json()


def test_14_instructions_is_an_alias_of_description_and_the_rest_is_provider_config(tenant):
    links = {"knowledge_base": "Synthetic knowledge.", "git_url": "https://example.invalid/agent.git"}
    made = custom(tenant, instructions="Be brief.", provider_config=links)
    seen = agent_of(tenant, made["id"])
    assert seen["description"] == "Be brief."
    assert {k: seen["provider_config"].get(k) for k in links} == links
    patched = tenant.client.patch(f"/api/v1/agents/{made['id']}", headers=tenant.headers, json={"instructions": "Be kind."})
    assert patched.status_code == 200, patched.text
    assert agent_of(tenant, made["id"])["description"] == "Be kind."
    assert custom(tenant, description="From description.")["description"] == "From description."


def test_14_a_custom_agent_accepts_and_scores_a_conversation(tenant):
    made = custom(tenant)
    metric_id = tenant.metric("Always passes", type="custom_code", code="_result = True")
    from app.db import engine

    with engine.begin() as db:  # only a Deciding metric makes a conversation pass (bucket3-contract.md §6)
        db.execute(text("UPDATE metrics SET role = 'deciding' WHERE id = :m"), {"m": metric_id})
    call_id = tenant.added(SPOKEN, agent_id=made["id"])
    call = tenant.settled(call_id)
    assert call["agent_id"] == made["id"] and call["success"] is True
    scores = ch(f"SELECT metric_id, state FROM eval_scores FINAL WHERE project_id = {tenant.project_id} AND conversation_id = {call_id}")
    assert [(int(s["metric_id"]), s["state"]) for s in scores] == [(metric_id, "pass")]


def test_14_what_needs_a_platform_is_409_for_a_custom_agent(tenant):
    made = custom(tenant, description="Be brief.")
    base, headers, post = f"/api/v1/agents/{made['id']}", tenant.headers, tenant.client.post
    patched = tenant.client.patch(base, headers=headers, json={"description": "Be brief and kind."})
    assert patched.status_code == 200, patched.text
    loop = tenant.client.get(f"{base}/loop", headers=headers)
    assert loop.status_code == 200, loop.text
    number = max(v["number"] for v in loop.json()["versions"])

    refused_as_custom(post(f"{base}/sync", headers=headers))
    refused_as_custom(post("/api/v1/calls/sync", headers=headers, json={"agent_id": made["id"]}))
    refused_as_custom(post("/api/v1/agents/import", headers=headers, json={"provider": "custom", "external_id": "x"}))
    refused_as_custom(post(f"{base}/versions/{number}/deploy", headers=headers, json={"push": True}))
    refused_as_custom(post(f"{base}/versions/{number}/uat", headers=headers, json={}))
    refused_as_custom(post(f"{base}/simulate", headers=headers, json={"script": ["Hello."]}))
    assert len(tenant.client.get("/api/v1/agents", headers=headers).json()) == 1


def test_14_fix_is_409_until_a_prompt_is_set_and_then_drafts(tenant, judge, monkeypatch):
    from app import fixer
    from app.db import session_scope
    from app.models import Issue

    async def propose(prompt, issues, llm, guidance="", **_kw):
        return [{"issue_id": i.id, "before": "", "after": "Always state the fee."} for i in issues], "Drafted."

    monkeypatch.setattr(fixer, "propose", propose)
    made = custom(tenant)
    call_id = tenant.added(SPOKEN, agent_id=made["id"], evaluate=False)
    metric_id = tenant.metric("Exact fees", type="llm_judge", prompt="Exact fees?")
    with session_scope() as db:
        issue = Issue(project_id=tenant.project_id, agent_id=made["id"], title="Fee problem", kind="business", cause="fee", metric_id=metric_id,
                      metric_name="Exact fees", status="open", evidence=[{"call_id": call_id, "quote": ANSWERED, "span": "", "note": ""}])
        db.add(issue)
        db.flush()
        issue_id = issue.id
    fix = f"/api/v1/agents/{made['id']}/loop/fix"

    early = tenant.client.post(fix, headers=tenant.headers, json={"issue_ids": [issue_id]})
    assert early.status_code == 409, early.text
    patched = tenant.client.patch(f"/api/v1/agents/{made['id']}", headers=tenant.headers, json={"description": "Answer fee questions."})
    assert patched.status_code == 200, patched.text
    drafted = tenant.client.post(fix, headers=tenant.headers, json={"issue_ids": [issue_id]})
    assert drafted.status_code == 200, drafted.text
    version = drafted.json()["version"]
    assert "Answer fee questions." in version["prompt"] and "Always state the fee." in version["prompt"]


def test_15_a_hundred_additions_without_an_id_are_a_hundred_conversations(tenant):
    data = {"transcript": "Caller: hello\nAgent: hi", "evaluate": "false"}

    def add(_):
        answer = tenant.client.post("/api/v1/calls/add", data=data, headers=tenant.headers)
        assert answer.status_code == 200, answer.text
        return answer.json()["id"], answer.json()["external_id"]

    with ThreadPoolExecutor(32) as pool:
        made = list(pool.map(add, range(100)))
    assert len({i for i, _ in made}) == len({e for _, e in made}) == 100
    assert len(conversations_of(tenant)) == 100
    for _, external_id in made:
        assert external_id.startswith("call-")
        assert uuid.UUID(external_id.removeprefix("call-")).version == 4, external_id


def said_by(call_id: int) -> dict:
    conv = read_back(call_id)[0]
    return {"source": row(call_id).source, "external_id": conv.external_id, "steps": shape(call_id), "end_reason": conv.end_reason,
            "customer_number": conv.customer_number}


@pytest.mark.parametrize("route", ["vapi_report", "bolna_execution", "observe", "calls_add", "otlp_traces_json"])
def test_16_reparse_gives_the_conversation_live_intake_gave(tenant, route):
    external_id = f"reparse-{secrets.token_hex(4)}"
    if route == "vapi_report":
        vapi_stored(tenant, external_id, vapi_messages(tool="result"))
    elif route == "bolna_execution":
        agent_id, path = bolna_agent(tenant)
        assert tenant.client.post(path, json=bolna_payload(agent_id, bolna_execution(external_id))).status_code == 200
    elif route == "observe":
        assert observe(tenant, observe_body(external_id)).status_code == 201
    elif route == "calls_add":
        tenant.added(SPOKEN, external_id, evaluate=False)
    else:
        traces(tenant, exchange(external_id, secrets.token_hex(16)))
    [(call_id, _, _)] = conversations_of(tenant)
    live = said_by(call_id)
    assert live["steps"]

    pg("DELETE FROM call_logs WHERE id = :i", i=call_id)
    pg("UPDATE raw_payloads SET status = 'failed' WHERE project_id = :p", p=tenant.project_id)
    reparse(tenant.project_id, "failed")

    [(again, _, _)] = conversations_of(tenant)
    assert said_by(again) == live


@pytest.mark.parametrize("answer_to", ["first", "repeat"])
def test_17_an_ingest_key_answer_holds_four_keys(tenant, answer_to):
    key = ingest_key(tenant)
    data = {"external_id": f"keys-{secrets.token_hex(4)}", "transcript": json.dumps(SPOKEN), "evaluate": "false"}
    for _ in range(1 if answer_to == "first" else 2):
        answer = tenant.client.post("/api/v1/calls/add", data=data, headers=key)
        assert answer.status_code == 200, answer.text
    assert set(answer.json()) == {"id", "external_id", "status", "has_recording"}


FIVE = [("user", "First the order."), ("user", "Also the refund."), ("assistant", "Checking."), ("human_agent", "A person here."),
        ("human_agent", "Still a person.")]


@pytest.mark.parametrize("route", ["calls_add", "observe"])
def test_18_five_turns_stay_five_turns_with_their_roles(tenant, route):
    turns = [{"role": role, "content": content} for role, content in FIVE]
    if route == "calls_add":
        call_id = tenant.added(turns, evaluate=False)
    else:
        answer = observe(tenant, observe_body(f"five-{secrets.token_hex(4)}", turns))
        assert answer.status_code == 201, answer.text
        call_id = answer.json()["id"]
    assert turns_of(read_back(call_id)[0]) == FIVE


def test_webhooks_are_production_and_an_unknown_environment_is_unknown(tenant):
    hooked = vapi_stored(tenant, f"env-{secrets.token_hex(4)}", vapi_messages())
    assert row(hooked).environment == "production"
    assert row(tenant.added(SPOKEN, environment="uat", evaluate=False)).environment == "uat"
    assert row(tenant.added(SPOKEN, environment="banana", evaluate=False)).environment == "unknown"


def test_an_unchanged_redelivery_answers_the_same_success_code(tenant):
    body = vapi_report(f"same-{secrets.token_hex(4)}", vapi_messages())
    first, second = vapi(tenant, body), vapi(tenant, body)
    assert (first.status_code, second.status_code) == (201, 201), second.text
    assert first.json() == second.json()
    assert len(conversations_of(tenant)) == 1
