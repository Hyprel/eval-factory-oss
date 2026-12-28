# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""PR 4A §3: a reference masked anywhere in a delivery gets the same tag everywhere else in that delivery.

A reply says "your refund reference is RF-3288" and is stored as [CLAIM_NO_…]; the tool result beside it must not keep
`RF-3288`. Black box: HTTP, what the API answers and the stored rows. Every value is made up per test. A test marked
GUARD passes without the change."""
import json
import random
import re
import secrets
import time
import uuid

import pytest
from test_b2_1_support import Tenant, client  # noqa: F401
from test_b3_3_support import sql
from test_otel import hex_id, json_export, json_span

from app.config import Settings, settings

POLICY = "/api/v1/pii-policy"
TAG_KEY = "qa-synthetic-tag-key-4a-0123456789abcdef0123456789abcdef"


@pytest.fixture(autouse=True)
def masking_on(monkeypatch):
    monkeypatch.setenv("PIIMASK_TAG_KEY", TAG_KEY)
    monkeypatch.delenv("PIIMASK_CONFIG", raising=False)
    for name, value in (("pii_masking", True), ("piimask_tag_key", TAG_KEY), ("otel_score_delay_s", 0.05)):
        if name in Settings.model_fields:
            monkeypatch.setattr(settings, name, value)


@pytest.fixture()
def tenant(client):
    return Tenant(client)


def digits(n: int) -> str:
    return str(random.randint(1, 9)) + "".join(secrets.choice("0123456789") for _ in range(n - 1))


def refund() -> str:
    return f"RF-{digits(4)}"


# Account numbers are fixed: a random one passes the card checksum one time in ten, and is then another type.
ACCOUNT, ACCOUNT_CARD_LIKE = "50231398779685", "50231398779686"  # fails the checksum, passes it
CKYC, CKYC_CARD_LIKE = "40719265830185", "40719265830189"

# (type, a new value, the sentence that makes it recognised)
REFERENCES = {
    "refund": ("CLAIM_NO", refund, "Your refund reference is {}."),
    "claim": ("CLAIM_NO", lambda: f"CLM-{digits(5)}Q", "Your claim number is {}."),
    "claim-digits": ("CLAIM_NO", lambda: digits(8), "Your claim number is {}."),
    "policy": ("POLICY_NO", lambda: f"HL{digits(5)}XZ", "I see policy number {} here."),
    "customer": ("CUSTOMER_ID", lambda: f"CU{digits(5)}A", "I see customer id {} here."),
    "agent": ("AGENT_ID", lambda: f"AG{digits(5)}", "I see agent code {} here."),
    "account": ("BANK_ACCOUNT", lambda: ACCOUNT, "I see account number {} here."),
    "account-card-like": ("BANK_ACCOUNT", lambda: ACCOUNT_CARD_LIKE, "I see account number {} here."),
    "ckyc": ("CKYC", lambda: CKYC, "I see CKYC number {} here."),
    "ckyc-card-like": ("CKYC", lambda: CKYC_CARD_LIKE, "I see CKYC number {} here."),
}


def tags(kind: str, text: str) -> list[str]:
    return re.findall(rf"\[{kind}_[0-9a-f]{{10}}\]", text)


def mentions(value: str, text: str) -> list[str]:
    """Whole-token mentions, ignoring case."""
    return re.findall(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", text, re.IGNORECASE)


def add(t: Tenant, turns: list[dict], metadata: dict | None = None, external_id: str = "") -> dict:
    form = {"evaluate": False} | ({"metadata": json.dumps(metadata)} if metadata else {})
    return t.get(t.added(turns, external_id or f"ext-{uuid.uuid4().hex}", **form))


def result_of(call: dict) -> dict:
    """The one stored tool result."""
    [found] = [turn for turn in call["transcript"] if turn["role"] == "tool_result"]
    return found


def said(call: dict) -> str:
    return json.dumps({"transcript": call["transcript"], "metadata": call["metadata"]})


def rows_of(t: Tenant) -> str:
    """Every stored row of the project, as text."""
    found = []
    for (table,) in sql("SELECT table_name FROM information_schema.columns WHERE table_schema = 'public' AND column_name = 'project_id'"):
        found += [r[0] for r in sql(f'SELECT row_to_json(held_row)::text FROM "{table}" held_row WHERE project_id = :p', p=t.project_id)]
    return "\n".join(found)


def lookup(value: str, call_id: str = "call_1", **result) -> list[dict]:
    """A tool call and its result, both naming the value."""
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {
                "name": "lookup_case", "arguments": json.dumps({"ref": value})}}]},
            {"role": "tool", "tool_call_id": call_id, "name": "lookup_case",
             "content": json.dumps(result or {"ref": value, "note": f"raised under {value} today"})}]


def assert_one_tag(kind: str, value: str, call: dict, t: Tenant, at_least: int) -> str:
    text = said(call)
    assert not mentions(value, text), f"{value} is still readable: {text}"
    found = tags(kind, text)
    assert len(found) >= at_least and len(set(found)) == 1, (found, text)
    assert not mentions(value, rows_of(t)), f"{value} is still in a stored row"
    return found[0]


@pytest.mark.parametrize("order", ["tool-result-before-the-reply", "tool-result-after-the-reply"])
@pytest.mark.parametrize("name", REFERENCES)
def test_a_reference_named_in_a_reply_has_that_tag_in_the_whole_delivery(tenant, name, order):
    kind, make, sentence = REFERENCES[name]
    value = make()
    reply = [{"role": "assistant", "content": sentence.format(value)}]
    tool = lookup(value)
    turns = [{"role": "user", "content": "Where is my case?"}, *(tool + reply if "before" in order else reply + tool),
             {"role": "user", "content": f"Thanks, {value.lower()} noted."}]
    call = add(tenant, turns, metadata={"crm": {"ref": value, "history": [f"opened {value}"]}})
    # reply, later turn, the call's argument, two in the result, two in metadata
    assert_one_tag(kind, value, call, tenant, 7)


def test_a_json_document_in_a_string_stays_json(tenant):
    value = refund()
    inner = json.dumps({"case": value})
    turns = [*lookup(value, ref=value, raw=inner), {"role": "assistant", "content": f"Your refund reference is {value}."}]
    call = add(tenant, turns, metadata={"payload": inner})
    tag = assert_one_tag("CLAIM_NO", value, call, tenant, 3)
    result = result_of(call)
    document = json.loads(result["content"])
    assert document["ref"] == tag and json.loads(document["raw"]) == {"case": tag}
    assert json.loads(call["metadata"]["payload"]) == {"case": tag}


@pytest.mark.parametrize("value", [ACCOUNT, ACCOUNT_CARD_LIKE], ids=["account", "account-card-like"])
def test_a_reference_held_as_a_number_gets_the_same_tag_and_the_json_stays_valid(tenant, value):
    turns = [*lookup(value, held=int(value), amount=250), {"role": "assistant", "content": f"I see account number {value} here."}]
    call = add(tenant, turns, metadata={"held": int(value)})
    tag = assert_one_tag("BANK_ACCOUNT", value, call, tenant, 3)
    result = result_of(call)
    assert json.loads(result["content"]) == {"held": tag, "amount": 250}
    assert call["metadata"]["held"] == tag


def test_a_near_miss_is_not_the_reference(tenant):
    value = refund()
    near = [f"{value}1", f"X{value}", f"{value}A"]
    turns = [{"role": "assistant", "content": f"Your refund reference is {value}."},
             {"role": "tool", "name": "lookup_case", "content": json.dumps({"exact": value, "near": near})}]
    call = add(tenant, turns)
    assert_one_tag("CLAIM_NO", value, call, tenant, 2)
    result = result_of(call)
    assert json.loads(result["content"])["near"] == near


def test_two_references_keep_their_own_tags(tenant):
    first, second = refund(), f"HL{digits(5)}XZ"
    turns = [{"role": "tool", "name": "lookup_case", "content": json.dumps({"a": first, "b": second})},
             {"role": "assistant", "content": f"Your refund reference is {first}. I see policy number {second} here."}]
    call = add(tenant, turns)
    [claim] = set(tags("CLAIM_NO", said(call)))
    [policy] = set(tags("POLICY_NO", said(call)))
    result = result_of(call)
    assert json.loads(result["content"]) == {"a": claim, "b": policy}


def test_a_passed_through_id_that_equals_the_reference_is_not_touched(tenant):
    value = refund()
    turns = [*lookup(value, call_id=value), {"role": "assistant", "content": f"Your refund reference is {value}."}]
    call = add(tenant, turns, external_id=value)
    assert call["external_id"] == value
    result = result_of(call)
    assert json.loads(result["content"])["ref"] == tags("CLAIM_NO", said(call))[0]
    assert result["data"]["id"] == value, "the tool call's id was touched"
    # everything but that id
    assert not mentions(value, json.dumps([[turn["content"], {k: v for k, v in (turn.get("data") or {}).items() if k != "id"}]
                                           for turn in call["transcript"]]))


def test_a_type_the_project_keeps_is_not_spread(tenant):
    claim, policy = refund(), f"HL{digits(5)}XZ"
    answer = tenant.client.put(POLICY, json={"types": {"CLAIM_NO": "keep"}}, headers=tenant.headers)
    assert answer.status_code == 200, answer.text
    turns = [{"role": "tool", "name": "lookup_case", "content": json.dumps({"a": claim, "b": policy})},
             {"role": "assistant", "content": f"Your refund reference is {claim}. I see policy number {policy} here."}]
    call = add(tenant, turns)
    assert len(mentions(claim, said(call))) >= 2 and not tags("CLAIM_NO", said(call))
    assert_one_tag("POLICY_NO", policy, call, tenant, 2)


def test_an_allow_listed_value_stays_readable_everywhere(tenant):
    allowed, other = refund(), f"CLM-{digits(5)}Q"
    answer = tenant.client.put(POLICY, json={"allowlist": {"terms": [allowed]}}, headers=tenant.headers)
    assert answer.status_code == 200, answer.text
    turns = [{"role": "tool", "name": "lookup_case", "content": json.dumps({"a": allowed, "b": other})},
             {"role": "assistant", "content": f"Your refund reference is {allowed}. Your claim number is {other}."}]
    call = add(tenant, turns)
    assert len(mentions(allowed, said(call))) >= 2
    assert_one_tag("CLAIM_NO", other, call, tenant, 2)


def test_a_value_nothing_recognises_stays_readable(tenant):
    """GUARD: passes without the change."""
    value = f"ZQ{digits(5)}K"
    turns = [{"role": "assistant", "content": f"The label said {value}."},
             {"role": "tool", "name": "lookup_case", "content": json.dumps({"label": value})}]
    call = add(tenant, turns)
    assert len(mentions(value, said(call))) >= 2 and not re.search(r"\[[A-Z_]+_[0-9a-f]{10}\]", said(call)), said(call)


def test_a_reference_of_seven_digits_is_not_spread(tenant):
    """GUARD: passes without the change. Digits only need at least 8 to be looked for elsewhere."""
    value = digits(7)
    turns = [{"role": "assistant", "content": f"Your claim number is {value}."},
             {"role": "tool", "name": "lookup_case", "content": json.dumps({"seats": value})}]
    call = add(tenant, turns)
    assert tags("CLAIM_NO", said(call)), "the reply is masked as before"
    result = result_of(call)
    assert json.loads(result["content"]) == {"seats": value}


def test_masking_a_masked_delivery_changes_nothing(tenant):
    value = refund()
    turns = [*lookup(value), {"role": "assistant", "content": f"Your refund reference is {value}."}]
    first = add(tenant, turns, metadata={"ref": value})
    assert_one_tag("CLAIM_NO", value, first, tenant, 5)
    again = add(tenant, first["transcript"], metadata=first["metadata"])
    assert (again["transcript"], again["metadata"]) == (first["transcript"], first["metadata"])


def test_span_attributes_of_one_export_get_the_same_tag(tenant):
    value = refund()
    session, trace = "one-tag-session", hex_id(16)  # no run of hex: a random one is sometimes masked itself
    root, tool, llm = hex_id(8), hex_id(8), hex_id(8)
    spans = [
        json_span(trace, root, "", "agent", 0, 900, {"openinference.span.kind": "AGENT", "session.id": session, "app.case": value}),
        json_span(trace, tool, root, "lookup_case", 100, 200, {
            "openinference.span.kind": "TOOL", "tool.name": "lookup_case", "tool_call.id": value, "session.id": session,
            "input.value": json.dumps({"ref": value}), "output.value": json.dumps({"ref": value, "state": "open"})}),
        json_span(trace, llm, root, "llm", 400, 300, {
            "openinference.span.kind": "LLM", "session.id": session,
            "llm.input_messages.0.message.role": "user", "llm.input_messages.0.message.content": "Where is my case?",
            "llm.output_messages.0.message.role": "assistant",
            "llm.output_messages.0.message.content": f"Your refund reference is {value}."}),
    ]
    answer = tenant.client.post("/v1/traces", json=json_export(spans), headers=tenant.headers)
    assert answer.status_code == 200, answer.text
    deadline = time.monotonic() + 30
    while not (found := sql("SELECT id FROM call_logs WHERE project_id = :p AND external_id = :e", p=tenant.project_id, e=session)):
        assert time.monotonic() < deadline, "the trace was never stored"
        time.sleep(0.1)
    stored = [r[0] for r in sql("SELECT row_to_json(s)::text FROM spans s WHERE project_id = :p", p=tenant.project_id)]
    assert len(stored) == 3
    call = tenant.get(found[0][0])
    # the tool call's id is an id: it stays. Everywhere else the value is its tag.
    text = json.dumps([without_call_ids([json.loads(row) for row in stored], value), without_call_ids(call["transcript"], value)])
    assert not mentions(value, text), text
    assert any(value in row for row in stored), "the tool call's id was touched"
    assert len(set(tags("CLAIM_NO", text))) == 1 and len(tags("CLAIM_NO", text)) >= 4, tags("CLAIM_NO", text)


def without_call_ids(found, value: str):
    """`found` without the fields that hold `value` as a tool call's id."""
    if isinstance(found, dict):
        return {k: without_call_ids(v, value) for k, v in found.items() if not (k in ("id", "call_id", "tool_call_id", "tool_call.id") and v == value)}
    return [without_call_ids(v, value) for v in found] if isinstance(found, list) else found


SPLIT = [("nine 8 seven 65", "43 two 10"), ("card 4111 double 1 11", "11 double 1 1 1111"), ("UID-234567", "UID-890123"),
         ("98765hai", "43210hai"), ("the otp is 4 double 5", "8 double 2"), ("ph-98765", "num-43210"), ("no98765", "then43210"),
         ("card-41111111", "rest-11111111"), ("acct-12345678", "contd-90123"), ("4 triple 1 1111", "1111 1 triple 1")]
ASKED = {"plain": "How can I help you today?", "asked-for-a-number": "Please read me the number, slowly."}


@pytest.mark.parametrize("asked", ASKED)
@pytest.mark.parametrize("first,second", SPLIT, ids=[a for a, _ in SPLIT])
def test_a_number_split_over_two_turns_leaves_no_digit_readable(tenant, first, second, asked):
    """GUARD: passes without the change. One speaker, two turns, a short agent turn between."""
    turns = [{"role": "assistant", "content": ASKED[asked]}, {"role": "user", "content": first},
             {"role": "assistant", "content": "Okay."}, {"role": "user", "content": second}]
    call = add(tenant, turns)
    spoken = [turn["content"] for turn in call["transcript"] if turn["role"] in ("caller", "user")]
    assert len(spoken) == 2, call["transcript"]
    left = re.sub(r"\[[A-Z0-9_]+_[0-9a-f]{10}\]", "", " | ".join(spoken))
    assert not re.search(r"[0-9]", left), f"digits are readable in {spoken}"
    held = rows_of(tenant)
    assert first not in held and second not in held


@pytest.mark.parametrize("second_name", ["claim", "policy"])
def test_two_whole_codes_in_consecutive_turns_keep_one_tag_each(tenant, second_name):
    kind_a, make_a, sentence_a = REFERENCES["claim"]
    kind_b, make_b, sentence_b = REFERENCES[second_name]
    first, second = make_a(), make_b()
    turns = [{"role": "user", "content": sentence_a.format(first)}, {"role": "assistant", "content": "Okay."},
             {"role": "user", "content": sentence_b.format(second)},
             {"role": "tool", "name": "lookup_case", "content": json.dumps({"a": first, "b": second})},
             {"role": "assistant", "content": f"I have {first.lower()} and {second.lower()}."}]
    call = add(tenant, turns)
    text = said(call)
    assert not mentions(first, text) and not mentions(second, text), text
    held = json.loads(result_of(call)["content"])
    one, two = held["a"], held["b"]
    assert one != two and tags(kind_a, one) == [one] and tags(kind_b, two) == [two], held
    heard = [turn["content"] for turn in call["transcript"] if turn["role"] != "tool_result"]
    assert one in heard[0] and two in heard[2] and one in heard[3] and two in heard[3], heard
    assert not mentions(first, rows_of(tenant)) and not mentions(second, rows_of(tenant))


def test_an_account_number_that_passes_the_card_checksum_is_one_type_everywhere(tenant):
    value = ACCOUNT_CARD_LIKE
    turns = [{"role": "assistant", "content": f"I see account number {value} here."},
             {"role": "tool", "name": "lookup_case", "content": json.dumps({"held": value})}]
    call = add(tenant, turns, metadata={"held": value})
    tag = assert_one_tag("BANK_ACCOUNT", value, call, tenant, 3)
    assert json.loads(result_of(call)["content"]) == {"held": tag} and call["metadata"]["held"] == tag, said(call)


PHONE, CLAIM = "Your phone number please?", "Your claim number please?"
THREE = {"phone-then-claim": ([PHONE, CLAIM, CLAIM], ["23", "45678", "90124"]),
         "cued-pieces": ([PHONE, CLAIM, CLAIM], ["then 5555555", "ref 555 55 ok", "customer id CU444 4"])}


@pytest.mark.parametrize("name", THREE)
def test_a_number_split_over_three_turns_leaves_no_digit_readable(tenant, name):
    """GUARD: passes without the change. The agent asks before each piece."""
    asked, pieces = THREE[name]
    turns = [turn for question, piece in zip(asked, pieces)
             for turn in ({"role": "assistant", "content": question}, {"role": "user", "content": piece})]
    call = add(tenant, turns)
    spoken = [turn["content"] for turn in call["transcript"] if turn["role"] in ("caller", "user")]
    assert len(spoken) == 3, call["transcript"]
    left = re.sub(r"\[[A-Z0-9_]+_[0-9a-f]{10}\]", "", " | ".join(spoken))
    assert not re.search(r"[0-9]", left), f"digits are readable in {spoken}"
