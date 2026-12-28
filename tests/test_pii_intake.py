# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""PII masking at intake (backend/app/intake_mask.py): what is stored never holds what was masked, the policy API, failing
closed, and the rule that a route parses only the masked body."""
import ast
import gzip
import inspect
import json
import random
import re
import secrets
import string
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
from app.services import conversations, evidence, ingest, runs, scoring
from app.services import scores as score_store
from app.services import trace_scoring
from app.services.errors import AnalyticsUnavailable
from app import analytics_store, intake_mask, reparse
from app.config import Settings, settings
from app.db import Base, engine, session_scope
from app.enums import EvalRunKind, PayloadStatus
from app.eval import judge
from app.main import app
from app.models import Agent, ApiKey, CallLog, ContextSnapshot, HumanLabel, Issue, IssueConversation, Metric, Project, RawPayload, Score, SmeNote, Span, utcnow
from app.providers import llm
from app.security import hash_token, new_token
from background import Asked
from conftest import sign_in
from held import Hold, Work, after_statement
from fastapi.testclient import TestClient
from model_server import judged
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from piimask import QuarantineError
from sqlalchemy import delete, select, text, update
from sqlalchemy.orm import Session

EMAIL, PHONE, LOAN, CODE, NICK = "qa.person@example.test", "9876501234", "LN-482913", "QX7Z91K", "Zorblat"
CANARIES = (EMAIL, PHONE, LOAN, CODE, NICK)
SAID = f"email {EMAIL}, phone {PHONE}, loan {LOAN}, member code {CODE}, I live in Pune"
TURNS = [{"role": "agent", "content": "How can I help?"}, {"role": "user", "content": SAID}]
POLICY = {
    "types": {"LOCATION": "keep"},
    "custom_patterns": [{"name": "loan", "type": "LOAN_ID", "pattern": r"LN-\d{6}"}],
    "context_rules": [{"name": "member", "type": "MEMBER_CODE", "cues": ["member code"], "value_shape": "alphanumeric"}],
    "key_hints": {"nickname": "PERSON"},
}
APP = Path(__file__).resolve().parents[1] / "backend" / "app"


@pytest.fixture(autouse=True)
def masking(monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")

    async def score(call_id):
        return None

    monkeypatch.setattr(scoring, "_score_and_alert", score)
    monkeypatch.setattr(trace_scoring, "_schedule", lambda call_id: None)


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"PII {secrets.token_hex(3)}")
        assert c.put("/api/v1/pii-policy", json=POLICY).status_code == 200
        yield c


def stored_text(skip: tuple[str, ...] = ()) -> str:
    """Every row of every table and every saved original."""
    out = []
    with engine.connect() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in ("pii_policies", *skip):
                out += [str(row) for row in conn.execute(select(table))]
    for path in (settings.data_dir / "raw").rglob("*.gz"):
        out.append(gzip.decompress(path.read_bytes()).decode("utf-8", "replace"))
    return "\n".join(out)


def assert_masked(*tags: str) -> None:
    text = stored_text()
    assert not [c for c in CANARIES if c in text]
    for tag in tags or ("EMAIL", "PHONE", "LOAN_ID", "MEMBER_CODE"):
        assert f"[{tag}_" in text


def test_calls_add_stores_only_tags(client):
    r = client.post("/api/v1/calls/add", data={"transcript": json.dumps(TURNS), "external_id": "pii-add-1", "customer_number": PHONE,
                                              "metadata": json.dumps({"nickname": NICK}), "dynamic_variables": json.dumps({"loan": LOAN})},
                    files={"file": (f"{PHONE}.wav", b"RIFF0000WAVE", "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.json()["external_id"] == "pii-add-1"
    assert_masked("EMAIL", "PHONE", "LOAN_ID", "MEMBER_CODE", "PERSON")
    assert "Pune" in stored_text()


def test_observe_masks_the_row_and_the_saved_original(client):
    body = {"call_id": "pii-obs-1", "transcript": TURNS, "metadata": {"nickname": NICK}, "customer_number": PHONE, "timestamp": "2026-12-01T10:00:00Z"}
    for _ in range(2):  # sent twice: one conversation
        r = client.post("/observability/v1/observe/", json=body)
        assert r.status_code == 201 and r.json()["call_id"] == "pii-obs-1", r.text
    with session_scope() as db:
        rows = db.scalars(select(CallLog).where(CallLog.external_id == "pii-obs-1")).all()
        assert len(rows) == 1 and rows[0].call_started_at is not None
    assert_masked()


def otlp_json(session: str) -> dict:
    attributes = [{"key": "session.id", "value": {"stringValue": session}}, {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}},
                  {"key": "input.value", "value": {"stringValue": json.dumps({"messages": [{"role": "user", "content": SAID}]})}},
                  {"key": "output.value", "value": {"stringValue": "Noted."}}]
    span = {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": "turn", "startTimeUnixNano": "1760000000000000000",
            "endTimeUnixNano": "1760000001000000000", "attributes": attributes, "status": {"message": SAID}}
    return {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}


def test_otlp_json_and_protobuf_are_masked_and_keep_their_ids(client):
    assert client.post("/v1/traces", json=otlp_json("pii-sess-json")).status_code == 200
    message = ExportTraceServiceRequest()
    span = message.resource_spans.add().scope_spans.add().spans.add()
    span.trace_id, span.span_id, span.name = secrets.token_bytes(16), secrets.token_bytes(8), "turn"
    span.start_time_unix_nano, span.end_time_unix_nano = 1760000000000000000, 1760000002000000000
    span.status.message = SAID
    for key, value in (("session.id", "pii-sess-pb"), ("input.value", SAID), ("output.value", "Noted.")):
        attribute = span.attributes.add()
        attribute.key, attribute.value.string_value = key, value
    r = client.post("/v1/traces", content=message.SerializeToString(), headers={"content-type": "application/x-protobuf"})
    assert r.status_code == 200, r.text
    with session_scope() as db:
        ids = set(db.scalars(select(CallLog.external_id).where(CallLog.source == "otel")).all())
    assert {"pii-sess-json", "pii-sess-pb"} <= ids
    assert_masked()


def test_reviewer_text_is_masked(client):
    call = client.post("/api/v1/calls/add", data={"transcript": "agent: hi\nuser: hello", "external_id": "pii-note"}).json()
    r = client.post(f"/api/v1/calls/{call['id']}/sme", json={"reason": f"they read out {PHONE} and {EMAIL}"})
    assert r.status_code == 200, r.text
    assert_masked("EMAIL", "PHONE")


def test_an_ingest_uses_the_policy_saved_last(client):
    def add(external_id):
        r = client.post("/api/v1/calls/add", data={"transcript": f"agent: hi\nuser: loan {LOAN}", "external_id": external_id})
        return json.dumps(r.json()["transcript"])

    assert LOAN not in add("hot-1")
    assert client.put("/api/v1/pii-policy", json={}).json()["version"] == 2
    assert LOAN in add("hot-2")
    assert client.put("/api/v1/pii-policy", json=POLICY).json()["version"] == 3
    assert LOAN not in add("hot-3")


def test_policies_are_per_project(client):
    with TestClient(app) as other:
        sign_in(other, f"PII other {secrets.token_hex(3)}")
        got = other.get("/api/v1/pii-policy").json()
        assert got["version"] == 0 and got["policy"] == {} and got["model"] == "rules"
        assert {p["id"] for p in got["presets"]} == {"default", "keep_context", "ids_and_contacts"}
        r = other.post("/api/v1/calls/add", data={"transcript": f"agent: hi\nuser: loan {LOAN}", "external_id": "iso"})
        assert LOAN in json.dumps(r.json()["transcript"])


@pytest.mark.parametrize("policy", [
    {"detectors": [{"kind": "rules"}]}, {"skip_keys": ["content"]}, {"only_keys": ["x"]}, {"tag_format": "{type}"}, {"tag_style": "numbered"},
    {"scope": "file"}, {"nonsense": "SECRETSAMPLE"}, {"types": {"SECRETSAMPLE": "mask"}}, {"types": {"PHONE": "SECRETSAMPLE"}},
    {"types": []}, {"custom_patterns": [{"name": "a", "type": "SECRET_X", "pattern": "(SECRETSAMPLE+)+$"}]},
    {"custom_patterns": [{"name": "a", "type": "lower", "pattern": "SECRETSAMPLE"}]},
    {"custom_patterns": [{"name": "a", "type": "OK_TYPE", "pattern": "(["}]},
    {"context_rules": [{"name": "a", "type": "OK_TYPE", "cues": [], "value_shape": "digits"}]},
    {"key_hints": {"bad key": "PERSON"}},
])
def test_a_bad_policy_is_refused_without_echoing_it(client, policy):
    before = client.get("/api/v1/pii-policy").json()
    for r in (client.put("/api/v1/pii-policy", json=policy),
              client.post("/api/v1/pii-policy/preview", json={"policy": policy, "sample": "SECRETSAMPLE"})):
        assert r.status_code == 422, r.text
        assert "SECRETSAMPLE" not in r.text and '"input"' not in r.text
    assert client.get("/api/v1/pii-policy").json() == before


def test_preview_masks_a_draft_and_writes_nothing(client):
    audit = ("activity", "spans")  # the request trail: method and route only
    before = stored_text(audit)
    canary = f"{secrets.token_hex(4)}@preview.example"
    sample = [*TURNS, {"role": "user", "content": f"or {canary}"}]
    r = client.post("/api/v1/pii-policy/preview", json={"policy": {"custom_patterns": POLICY["custom_patterns"]}, "sample": sample})
    assert r.status_code == 200, r.text
    out = r.json()
    assert not out["quarantined"] and LOAN not in json.dumps(out) and EMAIL not in json.dumps(out)
    assert {"EMAIL", "PHONE", "LOAN_ID"} <= {e["type"] for e in out["entities"]}
    assert stored_text(audit) == before and canary not in stored_text() and client.get("/api/v1/pii-policy").json()["version"] == 1
    assert client.post("/api/v1/pii-policy/preview", json={"policy": {}, "sample": "x" * 100_001}).status_code == 413


def test_a_member_reads_but_cannot_change_or_preview(client):
    with TestClient(app) as member:
        org = f"PII viewer {secrets.token_hex(3)}"
        assert member.get("/api/v1/pii-policy", headers=sign_in(None, org)).status_code == 200  # an admin's visit makes the project
        sign_in(member, org, role="viewer")
        assert member.get("/api/v1/pii-policy").status_code == 200
        assert member.put("/api/v1/pii-policy", json={}).status_code == 403
        assert member.post("/api/v1/pii-policy/preview", json={"policy": {}, "sample": "a"}).status_code == 403


def test_a_broken_model_config_stores_nothing(client, monkeypatch, tmp_path):
    broken = tmp_path / "broken.yaml"
    broken.write_text("detectors:\n  - kind: hf\n    model: /nonexistent/model\n    label_map: {PERSON: PERSON}\n")
    monkeypatch.setattr(settings, "piimask_config", str(broken))
    canary = f"{secrets.token_hex(4)}@broken.example"
    turns = [{"role": "user", "content": f"write to {canary}"}]
    body = {"call_id": "pii-broken", "transcript": turns}
    r = client.post("/observability/v1/observe/", json=body)
    assert r.status_code == 422 and canary not in r.text
    assert client.post("/api/v1/calls/add", data={"transcript": json.dumps(turns), "external_id": "pii-broken-2"}).status_code == 422
    export = json.loads(json.dumps(otlp_json("pii-broken-3")).replace(EMAIL, canary))
    assert client.post("/v1/traces", json=export).status_code == 422
    with session_scope() as db:
        assert not db.scalars(select(CallLog).where(CallLog.external_id.like("pii-broken%"))).all()
        failed = db.scalars(select(RawPayload).where(RawPayload.status == "failed", RawPayload.note.like("masking failed%"))).all()
        assert failed and all(r.uri == "" and r.refs == [] and r.size == 0 for r in failed)
    assert canary not in stored_text()


def test_intake_always_gives_mask_payload_a_real_masker(client, monkeypatch):
    seen = []
    real = intake_mask.mask_payload

    def spy(raw, *, masker=None, fail_closed=True, policy="default"):
        seen.append((masker is not None, fail_closed))
        return real(raw, masker=masker, fail_closed=fail_closed, policy=policy)

    monkeypatch.setattr(intake_mask, "mask_payload", spy)
    assert client.post("/observability/v1/observe/", json={"call_id": "spy", "transcript": TURNS}).status_code == 201
    assert seen and all(passed and closed for passed, closed in seen)
    callers = [p.name for p in APP.rglob("*.py") if "mask_payload(" in p.read_text() and p.name != "piigate.py"]
    assert callers == ["intake_mask.py"]


def test_structural_fields_are_kept_only_when_they_look_like_one():
    body = {"type": "post_call_transcription", "event_timestamp": 1760000000,
            "data": {"conversation_id": "conv_01jabc", "agent_id": PHONE, "metadata": {"start_time_unix_secs": 1760000000, "call_duration_secs": 62}}}
    out = json.loads(intake_mask.mask_delivery(0, "elevenlabs_event", json.dumps(body).encode())[0])
    assert out["event_timestamp"] == 1760000000 and out["data"]["metadata"] == body["data"]["metadata"]
    assert out["data"]["conversation_id"] == "conv_01jabc" and out["data"]["agent_id"].startswith("[")


def test_a_missing_tag_key_is_made_once_and_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "piimask_tag_key", "")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    intake_mask.check_startup()
    made = (tmp_path / "piimask.key").read_text()
    assert len(made) >= 32 and (tmp_path / "piimask.key").stat().st_mode & 0o777 == 0o600
    assert intake_mask.tag_key() == made and intake_mask.tag_key() == made
    out, _ = intake_mask.mask_delivery(987653, "observe", {"a": "mail me at asha@example.com"})
    assert "asha@example.com" not in str(out)


def test_production_needs_a_tag_key(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "piimask_tag_key", " ")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "env", "production")
    with pytest.raises(SystemExit, match="PIIMASK_TAG_KEY"):
        intake_mask.check_startup()
    with pytest.raises(intake_mask.MaskingQuarantinedError):
        intake_mask.mask_delivery(987654, "observe", {"a": "b"})
    bad = Settings(_env_file=None, env="production", pii_masking=False, piimask_tag_key="").production_problems()
    assert any("PII_MASKING" in p for p in bad) and any("PIIMASK_TAG_KEY" in p for p in bad)
    assert not (tmp_path / "piimask.key").exists()


@pytest.mark.parametrize("call", [llm.chat_turn, llm.chat, llm.chat_json, judge.judge])
def test_every_model_call_states_its_data_class(call):
    param = inspect.signature(call).parameters["data_class"]
    assert param.kind is param.KEYWORD_ONLY and param.default is param.empty


def _derived(node: ast.expr, names: set[str]) -> bool:
    """Whether `node` reads a payload variable as data: the name itself, json.loads of it, or a .get on it."""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.BoolOp):
        return any(_derived(v, names) for v in node.values)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        target = node.args[0] if ast.unparse(node.func) == "json.loads" and node.args else node.func.value
        return _derived(target, names)
    return False


def test_routes_never_touch_the_unmasked_body_inside_keep():
    blocks = 0
    for path in (APP / "routers").glob("*.py"):
        for function in ast.walk(ast.parse(path.read_text())):
            if not isinstance(function, ast.AsyncFunctionDef):
                continue
            for block in ast.walk(function):
                if not isinstance(block, ast.AsyncWith):
                    continue
                call = block.items[0].context_expr
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "keep"):
                    continue
                blocks += 1
                body = call.args[3]
                assert isinstance(body, ast.Name), f"{path.name}: pass keep() a variable"
                unmasked = {body.id}
                assigns = [n for n in ast.walk(function) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.lineno < block.lineno]
                for _ in range(3):  # raw -> body -> message, in either direction
                    for a in assigns:
                        if _derived(a.value, unmasked):
                            unmasked.add(a.targets[0].id)
                        if a.targets[0].id in unmasked:
                            unmasked |= {n.id for n in ast.walk(a.value) if isinstance(n, ast.Name) and n.id in ("raw", "body")}
                used = {n.id for statement in block.body for n in ast.walk(statement) if isinstance(n, ast.Name)}
                assert not used & unmasked, f"{path.name}:{block.lineno} reads the unmasked {used & unmasked}"
    assert blocks == 8


# values that must never be taken for an id or a time: phones, PAN, Aadhaar, cards, a US number
NOT_IDS = ("98765-43210", "91-9876543210", "call-919876543210", "ABCPE1234F", "2345-6789-0124", "4111111111111111",
           "4012-8888-8888-1881", "20261201/9876543210", "4155551234")


@pytest.mark.parametrize("value", NOT_IDS)
def test_a_pii_value_in_an_id_or_time_field_is_not_restored(client, value):
    time_field = int(value) if value.isdigit() else value
    r = client.post("/api/v1/calls/add", data={"transcript": "agent: hi\nuser: hello", "external_id": value})
    assert r.status_code in (200, 422), r.text  # 422: piimask itself refuses a number it cannot place
    r = client.post("/observability/v1/observe/", json={"call_id": value, "agent_id": value, "timestamp": time_field, "transcript": TURNS})
    assert r.status_code in (201, 422), r.text
    export = otlp_json(value)
    span = export["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    span["traceId"] = value
    span["attributes"].append({"key": "agent.id", "value": {"stringValue": value}})
    assert client.post("/v1/traces", json=export).status_code in (200, 400, 422)
    text = stored_text(("activity", "spans"))
    assert value not in text
    with session_scope() as db:
        assert all(value not in str((row.trace_id, row.span_id, row.attributes)) for row in db.scalars(select(Span)))


@pytest.mark.parametrize("value", ["8c1f2b9e-4a3d-4c6b-9f10-2a7be5d03c11", "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7",
                                   "conv_4bf92f3577b34da6a3ce929d0e0e4736", "20261201/abc-def", "pii-add-1"])
def test_a_real_id_is_restored(value):
    body = {"call_id": value, "transcript": TURNS}
    assert intake_mask.mask_delivery(0, "observe", body)[0]["call_id"] == value


@pytest.mark.parametrize("metadata", [{"customer": {"name": "Zorblatina", "result": "approved"}},
                                      {"lead": {"name": "BNZPM2501F", "parameters": {}}}])
@pytest.mark.parametrize("field", ["metadata", "dynamic_variables"])
def test_a_name_beside_result_is_not_taken_for_a_tool_name(client, monkeypatch, metadata, field):
    name = next(iter(metadata.values()))["name"]
    asked = []

    async def chat_json(*args, **kwargs):
        asked.append(json.dumps([args, kwargs], default=str))
        return {"applicable": True, "value": True, "explanation": "ok", "evidence": []}

    async def chat_turn(*args, **kwargs):
        asked.append(json.dumps([args, kwargs], default=str))
        return judged()

    monkeypatch.setattr(llm, "chat_json", chat_json)
    monkeypatch.setattr(judge, "chat_turn", chat_turn)
    r = client.post("/observability/v1/observe/", json={"call_id": "pii-tool-meta", "transcript": TURNS, field: metadata})
    assert r.status_code == 201, r.text
    assert name not in stored_text() and not [a for a in asked if name in a]


def test_tool_names_stay_at_their_own_paths():
    turns = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok", "tool_calls": [{"id": "c1", "function": {"name": "lookup_member", "arguments": "{}"}}]},
             {"role": "tool", "tool_call_id": "c1", "name": "lookup_member", "content": "found"}]
    out = intake_mask.mask_delivery(0, "observe", {"call_id": "t", "transcript": turns})[0]["transcript"]
    assert out[1]["tool_calls"][0]["function"]["name"] == "lookup_member" and out[2]["name"] == "lookup_member"


def test_only_the_id_string_of_an_attribute_is_restored(client):
    export = otlp_json("sib-1")
    export["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"][0] = {"key": "session.id", "value": {
        "stringValue": "sib-1", "kvlistValue": {"values": [{"key": "note", "value": {"stringValue": "call 9876501234 or sib.canary@example.test"}}]}}}
    assert client.post("/v1/traces", json=export).status_code in (200, 400, 422)
    saved = "\n".join(gzip.decompress(p.read_bytes()).decode("utf-8", "replace") for p in (settings.data_dir / "raw").rglob("*.gz"))
    assert "sib-1" in saved and "9876501234" not in saved and "sib.canary" not in saved


def test_a_long_unbroken_blob_is_cut_out_quickly():
    for blob in ("a" * 100_000, "7" * 100_000):
        started = time.monotonic()
        out = intake_mask.mask_delivery(0, "observe", {"note": f"see {blob} now"})[0]
        assert time.monotonic() - started < 1.0 and out["note"] == "see [LONG_BLOB_REDACTED] now"


def test_a_string_over_512_kb_is_refused():
    with pytest.raises(intake_mask.MaskingQuarantinedError, match="string too large"):
        intake_mask.mask_delivery(0, "observe", {"note": "word " * 110_000})


@pytest.mark.parametrize("path", ["/observability/v1/observe/", "/observability/v1/vapi/observe/"])
def test_a_body_over_5_mb_is_413(path):
    key = new_token("cb_")
    with session_scope() as db:
        project = Project(name=f"PII big {secrets.token_hex(3)}", settings={})
        db.add(project)
        db.flush()
        db.add(ApiKey(project_id=project.id, name="big", prefix=key[:7], key_hash=hash_token(key)))
    with TestClient(app) as c:
        r = c.post(path, content=b'{"x":"' + b"y " * (3 * 1024 * 1024) + b'"}', headers={"X-API-Key": key, "content-type": "application/json"})
    assert r.status_code == 413, r.text[:200]


def test_an_export_that_repeats_its_history_masks_it_once(monkeypatch):
    history = json.dumps({"messages": [{"role": "user", "content": SAID} for _ in range(20)]})
    spans = [{"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": "turn",
              "attributes": [{"key": "input.value", "value": {"stringValue": history}}]} for _ in range(200)]
    gated = []
    real = intake_mask.mask_payload

    def spy(raw, **kwargs):
        gated.append(len(json.dumps(raw)))
        return real(raw, **kwargs)

    monkeypatch.setattr(intake_mask, "mask_payload", spy)
    started = time.monotonic()
    body = json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}).encode()
    out = json.loads(intake_mask.mask_delivery(0, "otlp_traces_json", body)[0])
    assert time.monotonic() - started < 5.0 and gated[0] < 3 * len(history) + 100 * len(spans) * 3
    masked = [s["attributes"][0]["value"]["stringValue"] for s in out["resourceSpans"][0]["scopeSpans"][0]["spans"]]
    assert len(set(masked)) == 1 and PHONE not in masked[0] and "[PHONE_" in masked[0]


def test_a_reference_masked_in_a_reply_is_masked_in_the_tool_result_that_came_before_it(client):
    spans = [{"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": name,
              "attributes": [{"key": "output.value", "value": {"stringValue": value}}]}
             for name, value in (("refund", json.dumps({"ref": "RF-3288"})), ("reply", "Your refund reference is RF-3288"))]
    body = json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}).encode()
    out = json.loads(intake_mask.mask_delivery(0, "otlp_traces_json", body)[0])
    result, reply = (s["attributes"][0]["value"]["stringValue"] for s in out["resourceSpans"][0]["scopeSpans"][0]["spans"])
    tag = json.loads(result)["ref"]
    assert tag.startswith("[CLAIM_NO_") and reply == f"Your refund reference is {tag}"


@pytest.mark.parametrize("first, second", [
    ("nine 8 seven 65", "43 two 10"), ("card 4111 double 1 11", "11 double 1 1 1111"), ("UID-234567", "UID-890123"),
    ("98765hai", "43210hai"), ("the otp is 4 double 5", "8 double 2"), ("ph-98765", "num-43210"), ("no98765", "then43210"),
    ("card-41111111", "rest-11111111"), ("acct-12345678", "contd-90123"), ("4 triple 1 1111", "1111 1 triple 1")])
def test_a_delivery_leaves_no_digits_of_a_number_split_over_two_turns(client, first, second):
    for question in ("Sure, go on.", "What is your phone number?", "Can you share the card number?", "Please tell me the OTP.",
                     "May I have your Aadhaar number?", "Your claim number please?"):
        turns = [{"role": "agent", "content": question}, {"role": "user", "content": first}, {"role": "agent", "content": "Okay."},
                 {"role": "user", "content": second}]
        out = intake_mask.mask_delivery(0, "observe", {"call_id": "s", "transcript": turns})[0]["transcript"]
        left = re.sub(r"\[[A-Z_]+_\w+\]", "", f"{out[1]['content']} | {out[3]['content']}")
        assert not re.search(r"\d|\b(?:two|seven|nine|double|triple)\b", left), (question, out)


@pytest.mark.parametrize("said", [["23", "45678", "90124"], ["then 5555555", "ref 555 55 ok", "customer id CU444 4"]])
def test_a_delivery_leaves_no_digits_of_a_number_split_over_three_turns(client, said):
    asks = ["Your phone number please?", "Your claim number please?", "Your claim number please?"]
    turns = [{"role": role, "content": text} for ask, answer in zip(asks, said) for role, text in (("agent", ask), ("user", answer))]
    out = intake_mask.mask_delivery(0, "observe", {"call_id": "s", "transcript": turns})[0]["transcript"]
    assert not any(re.search(r"\d", re.sub(r"\[[A-Z_]+_\w+\]", "", t["content"])) for t in out[1::2]), out


def test_one_project_cannot_hold_every_masking_thread():
    release = threading.Event()
    busy = [intake_mask._submit(1, release.wait) for _ in range(intake_mask.MASK_WORKERS * 3)]
    try:
        assert intake_mask._submit(2, lambda: "served").result(timeout=2) == "served"
    finally:
        release.set()
    for job in busy:
        job.result(timeout=5)


def test_reviewer_free_text_and_expected_values_are_masked(client):
    masked = intake_mask.mask_value(0, {"phone": PHONE, "list": [EMAIL, int(PHONE), True, 3]})
    assert PHONE not in json.dumps(masked) and EMAIL not in json.dumps(masked) and masked["list"][2:] == [True, 3]


def test_a_refused_policy_never_repeats_a_clients_key(client):
    r = client.put("/api/v1/pii-policy", json={"types": {"SECRETSAMPLEx": "mask"}, "SECRETSAMPLEy": 1})
    assert r.status_code == 422 and "SECRETSAMPLE" not in r.text and "<key>" in r.text


def test_a_lone_surrogate_in_a_preview_is_not_a_server_error(client):
    r = client.post("/api/v1/pii-policy/preview", content=b'{"policy": {}, "sample": "a \\ud800 b"}', headers={"content-type": "application/json"})
    assert r.status_code in (200, 422), r.text


def observe(client, call_id: str, **extra):
    return client.post("/observability/v1/observe/", json={"call_id": call_id, "transcript": TURNS, **extra})


def test_a_file_name_with_an_aadhaar_is_masked(client):
    said = [{"role": "user", "content": "Please open claims_portal.in/claim/2345_6789_0124.pdf today"}]
    r = client.post("/observability/v1/observe/", json={"call_id": "pii-file", "transcript": said})
    assert r.status_code == 201, r.text
    text = stored_text()
    assert "2345_6789_0124" not in text and "claim/[AADHAAR_" in text


@pytest.mark.parametrize(("pii", "tag"), [("ABCPE1234F", "PAN"), ("9876501299", "PHONE"), ("2345_6789_0124", "AADHAAR"),
                                          ("qa.url@example.test", "EMAIL")])
def test_pii_in_a_recording_url_stays_masked(client, pii, tag):
    url = f"https://recordings.example.com/calls/{pii}.wav"
    r = observe(client, f"pii-url-{tag}", voice_recording_url=url)
    assert r.status_code == 201, r.text
    text = stored_text()
    assert pii not in text and "[URL_REDACTED]" in text
    out = intake_mask.mask_delivery(0, "vapi_report", {"message": {"recordingUrl": url}})[0]
    assert pii not in out["message"]["recordingUrl"]


def test_a_url_full_of_pii_is_redacted_whole(client):
    url = "https://recordings.example.com/calls/ABCPE1234F/9876501299/2345_6789_0124/qa.url@example.test.wav"
    observe(client, "pii-url-all", voice_recording_url=url)
    text = stored_text()
    assert not [pii for pii in ("ABCPE1234F", "9876501299", "2345_6789_0124", "qa.url@") if pii in text]


@pytest.mark.parametrize("url", [
    "https://storage.example.com/rec.wav?X-Goog-Signature=abc123&Expires=1765000000",
    "https://apps.sarvam.ai/api/analytics/v1/o/w/a/recordings/20261201%2Fs1",
    "https://storage.googleapis.com/b/rec_20261201_101010.wav?X-Goog-Credential=sa%40p.iam.gservice" "account.com%2F20261201&X-Goog-Expires=900"
    f"&X-Goog-Signature={'9f8a76b5c4d3e2f1a0987654321098765432abcdef0123456789abcdef012345' * 8}",
])
def test_a_signed_recording_url_is_kept(client, url):
    r = observe(client, "pii-url-signed", voice_recording_url=url)
    assert r.status_code == 201, r.text
    for key in ("voice_recording_url", "recording_url"):
        fmt = "observe" if key == "voice_recording_url" else "sarvam_event"
        assert intake_mask.mask_delivery(0, fmt, {key: url})[0][key] == url


@pytest.mark.parametrize("value", ["4532015112830366a000000000000000", "call-9876543210abcdefabcdefabcdefab",
                                   "00000000-0000-0000-0000-987654321000", "a000234567890124"])
def test_a_number_padded_into_a_token_is_not_restored(client, value):
    assert not intake_mask._is_token(value)
    client.post("/api/v1/calls/add", data={"transcript": "agent: hi\nuser: hello", "external_id": value})
    observe(client, value)
    assert value not in stored_text(("activity",))


def test_a_random_prefixed_token_is_kept():
    value = "otlp-4bf92f3577b34da6a3ce929d0e0e4736"
    assert intake_mask.mask_delivery(0, "observe", {"call_id": value})[0]["call_id"] == value


def saved_originals() -> str:
    return "\n".join(gzip.decompress(p.read_bytes()).decode("utf-8", "replace") for p in (settings.data_dir / "raw").rglob("*.gz"))


def random_trace(rng: random.Random, size: int) -> list[tuple[str, str, str]]:
    """(traceId, spanId, parentSpanId) for one trace: a root and its children, chained."""
    trace, ids = f"{rng.getrandbits(128):032x}", [f"{rng.getrandbits(64):016x}" for _ in range(size)]
    return [(trace, span, ids[i - 1] if i else "") for i, span in enumerate(ids)]


def assert_links_kept(sent: list[tuple[str, str, str]], got: list[tuple[str, str, str]]) -> int:
    """Every id maps to one id of the same length, so parents and traces still match; returns how many were replaced."""
    mapping: dict[str, str] = {}
    for before, after in zip((i for row in sent for i in row), (i for row in got for i in row), strict=True):
        assert len(after) == len(before) and mapping.setdefault(before, after) == after
    assert len(set(mapping.values())) == len(mapping)
    return sum(k != v for k, v in mapping.items())


def test_100_000_random_otlp_ids_are_never_refused_and_keep_their_links():
    rng = random.Random(7)
    ids = 0
    while ids < 100_000:
        sent = [row for _ in range(20) for row in random_trace(rng, 50)]
        spans = [{"traceId": t, "spanId": s, "parentSpanId": p, "name": "turn"} for t, s, p in sent]
        body = json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}).encode()
        out = json.loads(intake_mask.mask_delivery(0, "otlp_traces_json", body)[0])["resourceSpans"][0]["scopeSpans"][0]["spans"]
        assert assert_links_kept(sent, [(x["traceId"], x["spanId"], x["parentSpanId"]) for x in out]) <= 40  # 16 hex: under 1%, twice each
        ids += len({i for row in sent for i in row if i})
    assert ids >= 100_000


def test_512_span_protobuf_batches_are_accepted(client):
    rng = random.Random(11)
    for batch in range(10):
        sent = [*random_trace(rng, 511), (f"{batch + 1:032x}", "1207104755612628", "9876501234abdecf")]
        message = ExportTraceServiceRequest()
        spans = message.resource_spans.add().scope_spans.add().spans
        for trace, span_id, parent in sent:
            span = spans.add()
            span.trace_id, span.span_id, span.parent_span_id, span.name = bytes.fromhex(trace), bytes.fromhex(span_id), bytes.fromhex(parent), "turn"
        out = ExportTraceServiceRequest()
        out.ParseFromString(intake_mask.mask_delivery(0, "otlp_traces_protobuf", message.SerializeToString())[0])
        got = [(x.trace_id.hex(), x.span_id.hex(), x.parent_span_id.hex()) for x in out.resource_spans[0].scope_spans[0].spans]
        assert got[-1][1] == "1207104755612628" and got[-1][2] != "9876501234abdecf"
        assert_links_kept(sent[:-1], got[:-1])
        r = client.post("/v1/traces", content=message.SerializeToString(), headers={"content-type": "application/x-protobuf"})
        assert r.status_code == 200, r.text


@pytest.mark.parametrize("value", ["14519262-6664-4d15-8584-49906895a388", "conv_ccfb34806252b7baaadb32b5e5e5e8a8"])
def test_a_real_id_that_looks_repetitive_is_untouched(client, value):
    r = observe(client, value)
    assert r.status_code == 201 and r.json()["call_id"] == value, r.text
    export = otlp_json(value)
    export["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["spanId"] = "1207104755612628"
    assert client.post("/v1/traces", json=export).status_code == 200
    assert "1207104755612628" in saved_originals()


DRESSED = ("9876501234abdecf", "234567890124abcd", "visa-4539578763621486abdecfbadcfeabdf", "45395787-6362-1486-abde-cfbadcfeabdc",
           "4532015112830366a000000000000000", "call-9876543210abcdefabcdefabcdefab", "00000000-0000-0000-0000-987654321000", "a000234567890124")


@pytest.mark.parametrize("value", DRESSED)
def test_a_dressed_up_id_gets_a_stable_keyed_one(client, value):
    seen = set()
    for _ in range(2):
        r = observe(client, value, agent_id=value)
        assert r.status_code == 201, r.text
        seen.add(r.json()["call_id"])
    assert len(seen) == 1
    stored = seen.pop()  # id-shaped: the keyed tag
    assert stored.startswith("[ID_")
    assert client.post("/api/v1/calls/add", data={"transcript": "agent: hi\nuser: hello", "external_id": value}).status_code == 200
    export = otlp_json(value)
    export["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["spanId"] = "9876501234abdecf"
    assert client.post("/v1/traces", json=export).status_code == 200
    text = stored_text(("activity",))
    assert value not in text and "9876501234abdecf" not in text


LEAKY_URLS = (
    ("a.wav?email=asha.rao%40example.test", "asha.rao"),
    ("a.wav?email=asha.rao%2540example.test", "asha.rao"),
    ("a.wav?X-Goog-Signature=bina.rao%40example.test", "bina.rao"),
    (f"a.wav?X-Goog-Signature={'0f9e8d7c6b5a4f3e' * 4}ABCPE1234F", "ABCPE1234F"),
    (f"a.wav?X-Goog-Signature={'0f9e8d7c6b5a4f3e' * 3}0f9e8d7c6b5a4f339876501277", "9876501277"),
    (f"a.wav?X-Amz-Security-Token={'IQoJb3JpZ2luX2Vj' * 8}9876501277", "9876501277"),
    ("98765%2001234.wav", "01234.wav"),
    ("98765/01234.wav", "98765/01234"),
    ("(98765)01234.wav", "(98765)01234"),
    ("4539,5787,6362,1486.wav", "4539,5787"),
)


@pytest.mark.parametrize(("tail", "secret"), LEAKY_URLS)
def test_a_url_hiding_pii_is_redacted(client, tail, secret):
    r = observe(client, f"leak-{secrets.token_hex(4)}", voice_recording_url=f"https://r.example.com/{tail}")
    assert r.status_code in (201, 422), r.text  # 422: the masker itself refuses what it cannot place, storing nothing
    text = stored_text(("activity",))
    assert secret not in text and (r.status_code == 422 or "[URL_REDACTED]" in text)


# random signature whose 17-digit run passes as a card number
CARDLIKE_SIGNATURE = "18177a938cf6fa57ffeb1994a4b045656d230a7d445856121923132407b38a0d"


@pytest.mark.parametrize("url", [
    f"https://storage.googleapis.com/b/r.wav?Expires=1765000000&X-Goog-Signature={'0f9e8d7c6b5a4f3e' * 32}",
    "https://storage.googleapis.com/b/r.wav?GoogleAccessId=svc@my-project.iam.gservice" "account.com&Expires=1765000000",
    f"https://s3.amazonaws.com/b/r.wav?X-Amz-Expires=900&X-Amz-Signature={CARDLIKE_SIGNATURE}"
    f"&X-Amz-Security-Token={'IQoJb3JpZ2luX2Vj%2F%2Bab' * 20}%3D%3D",
])
def test_real_signed_urls_stay(client, url):
    assert observe(client, "pii-real-signed", voice_recording_url=url).status_code == 201
    assert intake_mask.mask_delivery(0, "observe", {"voice_recording_url": url})[0]["voice_recording_url"] == url
    assert url in saved_originals()


@pytest.mark.parametrize("value", [2221000000000009, "2221000000000009", 2221000000000009.0])
def test_a_card_number_in_a_time_field_is_not_stored(client, value):
    assert observe(client, "pii-card-time", timestamp=value).status_code in (201, 422)
    assert "2221000000000009" not in stored_text(("activity",))


@pytest.mark.parametrize("value", [1_796_000_000, 1_796_000_000_000, 1_796_000_000_000_000, 1_796_000_000_000_000_000, 946_684_800])
def test_a_real_time_is_restored(value):
    assert intake_mask._is_time(value) and intake_mask._is_time(str(value))


def test_a_preview_flood_is_429_and_blocks_nobody_else(client, monkeypatch):
    release, body = threading.Event(), {"policy": {}, "sample": "call 9876501234 today. " * 4000}
    real = intake_mask._previewed

    def held(*args):
        release.wait(timeout=30)
        return real(*args)

    monkeypatch.setattr(intake_mask, "_previewed", held)
    with TestClient(app) as other:
        sign_in(other, f"PII flood {secrets.token_hex(3)}")
        with ThreadPoolExecutor(20) as pool:
            flood = [pool.submit(client.post, "/api/v1/pii-policy/preview", json=body) for _ in range(20)]
            try:
                deadline = time.monotonic() + 20
                while sum(f.done() for f in flood) < 18 and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert [f.result().status_code for f in flood if f.done()] == [429] * 18
                # the two admitted previews are still held: nobody else waits for them
                assert client.get("/api/v1/pii-policy").status_code == 200
                assert other.get("/api/v1/pii-policy").status_code == 200
                assert other.post("/observability/v1/observe/", json={"call_id": "pii-flood", "transcript": TURNS}).status_code == 201
            finally:
                release.set()
            assert sorted(f.result().status_code for f in flood) == [200] * 2 + [429] * 18
    assert client.post("/api/v1/pii-policy/preview", json=body).status_code == 200


def test_a_project_holds_at_most_two_previews(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(intake_mask, "_previewed", lambda *args: release.wait())
    held = [intake_mask._submit_preview(1, {}, "") for _ in range(intake_mask.PREVIEW_PER_PROJECT)]
    try:
        with pytest.raises(intake_mask.PreviewBusyError):
            intake_mask.preview(1, {}, "")
        held.append(intake_mask._submit_preview(2, {}, ""))
    finally:
        release.set()
    for job in held:
        job.result(timeout=5)
    held = [intake_mask._submit_preview(1, {}, "") for _ in range(intake_mask.PREVIEW_PER_PROJECT)]
    for job in held:
        job.result(timeout=5)


def _uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def _vapi(rng: random.Random) -> str:
    return f"https://storage.vapi.ai/{_uuid(rng)}-{rng.randrange(1_700_000_000_000, 1_900_000_000_000)}-{_uuid(rng)}-mono.wav"


def _hex(rng: random.Random, chars: int) -> str:
    return f"{rng.getrandbits(chars * 4):0{chars}x}"


def _sts(rng: random.Random) -> str:
    return "IQoJb3JpZ2luX2Vj" + "".join(rng.choices(string.ascii_letters, k=200)) + "%2F%2Bab%3D%3D"


PROVIDER_URLS = {
    "vapi": (100, _vapi),
    "twilio": (100, lambda r: f"https://api.twilio.com/2010-04-01/Accounts/AC{_hex(r, 32)}/Recordings/RE{_hex(r, 32)}.mp3"),
    "exotel": (100, lambda r: f"https://s3.amazonaws.com/exotelrecordings/exotel/{_hex(r, 32)}.mp3"),
    "gcs": (300, lambda r: f"https://storage.googleapis.com/b/{_uuid(r)}.wav?Expires={r.randrange(1_700_000_000, 1_900_000_000)}"
                           f"&X-Goog-Signature={_hex(r, 512)}"),
    "aws": (300, lambda r: f"https://s3.amazonaws.com/b/{_uuid(r)}.wav?X-Amz-Date=20261201T101010Z&X-Amz-Expires=900"
                           f"&X-Amz-Signature={_hex(r, 64)}&X-Amz-Security-Token={_sts(r)}"),
    "sarvam": (300, lambda r: f"https://apps.sarvam.ai/api/analytics/v1/o/w/a/recordings/20261201%2F{_uuid(r)}"),
    "dated": (100, lambda r: f"https://store.example/recordings/2026/{_uuid(r)}.wav"),
}


@pytest.mark.parametrize("provider", PROVIDER_URLS)
def test_a_providers_recording_url_is_never_refused_or_redacted(client, provider):
    rng = random.Random(23)
    count, make = PROVIDER_URLS[provider]
    for url in (make(rng) for _ in range(count)):
        out = intake_mask.mask_delivery(0, "observe", {"voice_recording_url": url})[0]
        assert out["voice_recording_url"] == url


@pytest.mark.parametrize("url", [
    "https://storage.vapi.ai/293892e8-18af-4d53-94cc-4fddca1299be-1742944774811-7156af23-1548-4b38-bf89-a4b916c804b6-mono.wav",
    "http://minio.internal:9000/recordings/a.wav", "https://pbx.bank.example:8443/a.wav", "http://localhost:8000/a.wav",
    "https://store.example/calls/2026/december/a.wav",
])
def test_a_plain_recording_url_is_accepted_and_kept(client, url):
    r = observe(client, f"plain-{secrets.token_hex(4)}", voice_recording_url=url)
    assert r.status_code == 201, r.text
    assert client.get(f"/api/v1/calls/{r.json()['id']}").json()["recording_url"] == url
    assert url in saved_originals()


def test_every_vapi_recording_url_field_is_kept(client):
    url = _vapi(random.Random(3))
    mono = dict.fromkeys(("combinedUrl", "assistantUrl", "customerUrl"), url)
    urls = {"recordingUrl": url, "stereoRecordingUrl": url}
    message = {**urls, "artifact": {**urls, "recording": {"stereoUrl": url, "mono": mono}}}
    body = {"message": {"type": "end-of-call-report", **message, "call": message}}
    assert intake_mask.mask_delivery(0, "vapi_report", body)[0] == body
    assert intake_mask.mask_delivery(0, "vapi_call", message)[0] == message


SPLIT_URLS = (
    ("98765%C2%A001277.wav", "98765%C2%A001277"),
    ("98765%0901278.wav", "98765%0901278"),
    ("4539;5787;6362;1486.wav", "4539;5787"),
    ("4539*5787*6362*1486.wav", "4539*5787"),
    ("2345%7C6789%7C0124.wav", "2345%7C6789"),
    ("98765\u201301277.wav", "98765\u201301277"),
    ("a.wav?a=98765&b=01277", "a=98765&b=01277"),
    ("\u096f\u096e\u096d\u096c\u096b\u0966\u0967\u0968\u096d\u096d.wav", "\u096f\u096e\u096d"),
    ("asha.rao\uff20example.test.wav", "asha.rao"),
    ("scan_ABCPE1234F.wav", "ABCPE1234F"),
    ("ABCPE-1234-F.wav", "ABCPE-1234"),
    ("a.wav?pan=ABCPE1234F", "ABCPE1234F"),
    ("1001_9876501277.wav", "9876501277"),
    ("9876501277/1.wav", "9876501277"),
    ("9876501277_9123456780.wav", "9876501277"),
    ("4539578763621486_1.wav", "4539578763621486"),
    ("2345-6789-0124_1.wav", "2345-6789-0124"),
    ("9876501277-1742944774.wav", "9876501277"),
    ("out-9876501277-1001-20261201-101010-1733047810.123.wav", "9876501277"),
    ("a.wav?vpa=asha.rao@okhdfcbank", "asha.rao"),
    ("14155550123.wav", "14155550123"),
    ("acct-123456789012.wav", "123456789012"),
    ("HDFC0001234.wav", "HDFC0001234"),
    ("a.wav?account=123456789012", "123456789012"),
    ("a.wav?acct=123456789012", "123456789012"),
    ("account_no=123456789012.wav", "123456789012"),
    ("a.wav?ifsc=hdfc0001234", "hdfc0001234"),
)


@pytest.mark.parametrize(("tail", "secret"), SPLIT_URLS)
def test_a_number_split_inside_a_url_is_redacted(client, tail, secret):
    url = f"https://r.example.com/{tail}"
    assert intake_mask.mask_delivery(0, "observe", {"voice_recording_url": url})[0]["voice_recording_url"] == "[URL_REDACTED]"
    r = observe(client, f"split-{secrets.token_hex(4)}", voice_recording_url=url)
    assert r.status_code == 201, r.text
    assert client.get(f"/api/v1/calls/{r.json()['id']}").json()["recording_url"] == ""  # the row keeps web links only
    text = stored_text(("activity",))
    assert secret not in text and json.dumps(secret)[1:-1] not in text


@pytest.mark.parametrize("repeats", [4_000, 150_000])
def test_a_long_digit_chain_url_is_checked_quickly(client, repeats):
    url = "https://r.example.com/" + "1-" * repeats
    started = time.perf_counter()
    found = intake_mask._url_has_pii(url)
    took = time.perf_counter() - started
    print(f"{len(url)} byte digit-chain URL: {took:.4f}s")
    assert took < 0.2
    if len(url) > 8192:
        assert found
        out = intake_mask.mask_delivery(0, "observe", {"voice_recording_url": url})[0]
        assert out["voice_recording_url"] == "[URL_REDACTED]"


def test_a_card_number_with_a_fraction_in_a_time_field_is_not_stored(client):
    for value in (2221000000000009.5, "2221000000000009.5"):
        assert observe(client, f"card-{secrets.token_hex(4)}", timestamp=value).status_code in (201, 422)
    assert "2221000000000009" not in stored_text(("activity",))


@pytest.mark.parametrize("value", ["1a2b9876501234ab", "a4532015112830366b1c2d3e4f5a6b7c"])
def test_a_number_between_hex_letters_gets_a_keyed_id(client, value):
    r = observe(client, value)
    assert r.status_code == 201 and r.json()["call_id"].startswith("[ID_"), r.text
    assert value not in stored_text(("activity",))


def test_previews_of_many_projects_are_capped_and_never_delay_intake(client, monkeypatch):
    release, body = threading.Event(), {"policy": {}, "sample": "hello"}
    real = intake_mask._previewed

    def held(*args):
        release.wait(timeout=30)
        return real(*args)

    monkeypatch.setattr(intake_mask, "_previewed", held)
    others = [TestClient(app) for _ in range(5)]
    for i, other in enumerate(others):
        sign_in(other, f"PII preview {i} {secrets.token_hex(3)}")
        assert other.get("/api/v1/pii-policy").status_code == 200  # the project is set up before requests race for it
    with ThreadPoolExecutor(10) as pool:
        flood = [pool.submit(other.post, "/api/v1/pii-policy/preview", json=body) for other in others for _ in range(2)]
        try:
            deadline = time.monotonic() + 20
            while sum(f.done() for f in flood) < 6 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert [f.result().status_code for f in flood if f.done()] == [429] * 6
            started = time.monotonic()
            assert observe(client, "pii-preview-flood").status_code == 201
            took = time.monotonic() - started
            print(f"intake during a preview flood: {took:.3f}s")
            assert took < 1
        finally:
            release.set()
        assert sorted(f.result().status_code for f in flood) == [200] * 4 + [429] * 6
    assert not intake_mask._previewing


def saved_unmasked(client, monkeypatch) -> int:
    """A JSON and a protobuf payload saved before masking was on, which no parser has stored yet. Returns the project id."""
    monkeypatch.setattr(settings, "pii_masking", False)
    session = f"old-{secrets.token_hex(4)}"
    r = observe(client, session, customer_number=PHONE, metadata={"nickname": NICK})
    assert r.status_code == 201, r.text
    message = ExportTraceServiceRequest()
    span = message.resource_spans.add().scope_spans.add().spans.add()
    span.trace_id, span.span_id, span.name = secrets.token_bytes(16), secrets.token_bytes(8), "turn"
    span.status.message = SAID
    for key, value in (("session.id", f"{session}-pb"), ("input.value", SAID), ("output.value", "Noted.")):
        attribute = span.attributes.add()
        attribute.key, attribute.value.string_value = key, value
    assert client.post("/v1/traces", content=message.SerializeToString(), headers={"content-type": "application/x-protobuf"}).status_code == 200
    with session_scope() as db:
        pid = db.scalars(select(CallLog.project_id).where(CallLog.external_id == session)).one()
        for model in (Span, CallLog):
            db.execute(delete(model).where(model.project_id == pid))
        db.execute(update(RawPayload).where(RawPayload.project_id == pid).values(status="failed"))
    monkeypatch.setattr(settings, "pii_masking", True)
    return pid


def rows_of(pid: int, *models) -> str:
    with session_scope() as db:
        return "\n".join(str(row) for model in models for row in db.execute(select(model.__table__).where(model.project_id == pid)))


def test_a_reparse_of_an_unmasked_payload_stores_only_tags(client, monkeypatch):
    pid = saved_unmasked(client, monkeypatch)
    out = reparse.run(apply=True, project=pid)
    assert (out["stored"], out["failed"]) == (2, 0)
    text = rows_of(pid, CallLog, Span)
    assert not [c for c in CANARIES if c in text]
    with session_scope() as db:
        assert len(db.scalars(select(CallLog).where(CallLog.project_id == pid)).all()) == 2
        assert db.scalars(select(Span).where(Span.project_id == pid)).all()
    assert all(f"[{tag}_" in text for tag in ("EMAIL", "PHONE", "LOAN_ID", "MEMBER_CODE", "PERSON"))


def test_a_reparse_of_a_masked_payload_keeps_its_tags(client):
    r = observe(client, "pii-reparse-twice", customer_number=PHONE, metadata={"nickname": NICK})
    assert r.status_code == 201, r.text

    def stored() -> tuple[int, str, str]:
        with session_scope() as db:
            call = db.scalars(select(CallLog).where(CallLog.external_id == "pii-reparse-twice")).one()
            return call.project_id, json.dumps([call.transcript, call.call_metadata]), call.customer_number

    before = stored()
    assert "[PHONE_" in before[2]
    assert reparse.run(apply=True, project=before[0])["failed"] == 0
    assert stored() == before


def test_a_reparse_that_fails_stores_nothing_and_quotes_nothing(client, monkeypatch, tmp_path, capsys):
    pid = saved_unmasked(client, monkeypatch)
    broken = tmp_path / "broken.yaml"
    broken.write_text("detectors:\n  - kind: hf\n    model: /nonexistent/model\n    label_map: {PERSON: PERSON}\n")

    def notes() -> set[str]:
        with session_scope() as db:
            return set(db.scalars(select(RawPayload.note).where(RawPayload.project_id == pid)))

    with monkeypatch.context() as m:
        m.setattr(settings, "piimask_config", str(broken))
        out = reparse.run(apply=True, project=pid)
    assert (out["failed"], out["stored"]) == (2, 0)
    assert all(note.startswith("masking failed") for note in notes())
    assert rows_of(pid, CallLog, Span) == ""

    def quoting(*args):
        raise ValueError(f"cannot read {EMAIL}")

    monkeypatch.setattr(intake_mask, "mask_delivery", quoting)
    capsys.readouterr()
    assert reparse.run(apply=True, project=pid)["failed"] == 2
    assert notes() == {"ValueError"} and EMAIL not in capsys.readouterr().out
    assert rows_of(pid, CallLog, Span) == ""


def numeric_ids(rng: random.Random, count: int) -> list[str]:
    """Ids the platforms really send: epoch seconds, Asterisk's seconds.sequence, epoch milliseconds, long numbers."""
    shapes = (lambda: str(rng.randrange(1_700_000_000, 1_800_000_000)),
              lambda: f"{rng.randrange(1_700_000_000, 1_800_000_000)}.{rng.randrange(1, 9999)}",
              lambda: str(rng.randrange(1_700_000_000_000, 1_800_000_000_000)),
              *(lambda n=n: str(rng.randrange(10 ** (n - 1), 10 ** n)) for n in (12, 16, 18)))
    return [shapes[i % len(shapes)]() for i in range(count)]


EPOCH_IDS = ["e2e-c01-1798108655008-0", "e2e-c2-1798108655008-0", "call-1733050000123", "1766784392.1042", "1766784392"]
# numbers no other test stores: the database is shared, and some tests save rows with masking off
HIDDEN_IDS = ["9123456780", "4155551234", "4539-5787-6362-1486", "2345-6789-0124", "ABCPE1234F", "1798108655008-9123456780",
              "2348031234567", "2250701234567"]


def test_a_numeric_id_is_never_refused_and_a_number_that_is_no_epoch_is_never_stored_raw(client):
    rng = random.Random(5)
    long_ids = [str(rng.randrange(10 ** (n - 1), 10 ** n)) for n in (12, 16, 18) for _ in range(20)]
    ids = [*HIDDEN_IDS, *long_ids]
    for value in [*ids, *EPOCH_IDS, "order-55512"]:
        a = observe(client, value)
        assert a.status_code == 201, (value, a.text)
        b = client.post("/api/v1/calls/add", data={"transcript": "agent: hi\nuser: hello", "external_id": value})
        assert b.status_code == 200, (value, b.text)
        assert client.post("/v1/traces", json=otlp_json(value)).status_code == 200, value
        stored = (a.json()["call_id"], b.json()["external_id"])
        kept = value in EPOCH_IDS or value == "order-55512"
        assert all(s == value if kept else s.startswith("[ID_") for s in stored), (value, stored)
    assert observe(client, ids[0]).json()["call_id"] == observe(client, ids[0]).json()["call_id"]
    text = stored_text(("activity",))
    assert not [v for v in ids if v in text]
    with session_scope() as db:
        for value in [*EPOCH_IDS, "order-55512"]:
            assert db.scalars(select(CallLog).where(CallLog.external_id == value)).first() is not None, value


def test_every_example_call_is_masked_not_refused():
    """Masking the address in `check_verification_code(...)` pulls "verification_code" within reach of the code."""
    files = sorted((APP.parents[1] / "selfhost" / "examples" / "calls").glob("*.json"))
    assert len(files) == 20
    out, refused = {}, []
    for path in files:
        try:
            out[path.stem] = intake_mask.mask_delivery(0, "observe", json.loads(path.read_text()))[0]
        except intake_mask.MaskingQuarantinedError as exc:
            refused.append((path.stem, str(exc)))
    assert not refused
    for name, code, mail in (("saas-01-2fa-lockout", "419072", "billing@harborlight-studio.example"),
                             ("saas-05-cancel-respected", "770318", "jo@fernway-design.example")):
        stored = json.dumps(out[name])
        said = " ".join(turn["content"] for turn in out[name]["transcript"])
        assert code not in stored and " ".join(code) not in stored and mail not in stored
        assert "[SECRET_" in said and "[EMAIL_" in said
        check = next(t["data"] for t in out[name]["transcript"] if t.get("data", {}).get("name") == "check_verification_code")
        assert check["arguments"]["code"] in said  # the same tag as in the text


def _masked_call(name: str, arguments: object) -> dict:
    turns = [{"role": "tool_call", "content": "calling", "data": {"id": "tc_1", "name": name, "arguments": arguments}},
             {"role": "assistant", "content": "ok", "tool_calls": [{"id": "c1", "function": {"name": name, "arguments": arguments}}]}]
    return intake_mask.mask_delivery(0, "observe", {"call_id": "t", "transcript": turns})[0]["transcript"]


@pytest.mark.parametrize("name", ["check_verification_code", "verifyOTP", "validate_2fa", "mfa.check", "checkPin", "confirm_passcode"])
@pytest.mark.parametrize("key", ["code", "otp", "passcode", "pin", "token"])
@pytest.mark.parametrize("value", ["731946", 731946])
def test_a_code_given_to_a_verification_tool_is_masked(name, key, value):
    for arguments in ({key: value}, json.dumps({key: value})):
        out = _masked_call(name, arguments)
        assert "731946" not in json.dumps(out) and "[SECRET_" in json.dumps(out)
        assert out == _masked_call(name, arguments)  # the same tag every time


@pytest.mark.parametrize(("name", "code"), [("lookup_country", "IN"), ("http_request", 404), ("get_error_details", "ERR_TIMEOUT"),
                                            ("apply_promo", "SAVE20"), ("book_airport", "SFO"), ("ping_host", "A1"),
                                            ("get_shipping_rate", "B2"), ("verify_country", "IN"), ("verify_address", "SFO"),
                                            ("verify_coupon", "SAVE20"), ("hotpot_order", "H1"), ("lookup_pin_code_area", "560001"),
                                            ("check_pincode", "560001"),
                                            ("check_coupon_code", "SAVE20"), ("validateCouponCode", "SAVE20")])
def test_another_tools_code_argument_is_kept(name, code):
    out = _masked_call(name, {"code": code})
    assert out[0]["data"]["arguments"]["code"] == code and out[1]["tool_calls"][0]["function"]["arguments"]["code"] == code


def test_a_leak_that_a_second_pass_cannot_mask_still_quarantines(monkeypatch):
    masker = intake_mask._build({})
    passes = []

    def leaking(value, *, fail_closed=False, **_):
        passes.append(fail_closed)
        if fail_closed:
            raise QuarantineError("leak suspects remain after masking", [{"type": "SECRET", "count": 1}])
        return {"data": value, "entities": [{"type": "EMAIL"}], "leak_suspects": {"SECRET": 1}}

    monkeypatch.setattr(masker, "mask_record", leaking)
    with pytest.raises(intake_mask.MaskingQuarantinedError, match="leak suspect"):
        intake_mask._gate(masker, {"note": "x"}, "leak", [])
    assert passes == [True, False, False]


def test_an_unlabelled_long_number_in_metadata_is_tagged_not_refused(client, caplog):
    number = "1764294761312"
    metadata = {"order_ref": number, "epoch": int(number), "note": json.dumps({"ref": number})}
    a = client.post("/api/v1/calls/add", data={"transcript": "agent: hi\nuser: hello", "external_id": "long-add", "metadata": json.dumps(metadata)})
    b = observe(client, "long-observe", metadata=metadata)
    assert (a.status_code, b.status_code) == (200, 201), (a.text, b.text)
    text = stored_text(("activity",))
    assert number not in text and "[NUMBER_" in text and number not in caplog.text


def test_the_number_scrub_keeps_what_the_policy_keeps():
    masker = intake_mask._build({"types": {"PHONE": "keep"}})
    out = intake_mask._gate(masker, {"note": f"call {PHONE}", "order_ref": "1764294761312"}, "keep", [])
    assert PHONE in out["note"] and out["order_ref"].startswith("[NUMBER_")


def test_a_reparse_finds_a_conversation_stored_under_its_unmasked_id(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)
    assert observe(client, PHONE).status_code == 201
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.external_id == PHONE).order_by(CallLog.id.desc())).first()
        pid, call_id = call.project_id, call.id
    monkeypatch.setattr(settings, "pii_masking", True)
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        calls = db.scalars(select(CallLog).where(CallLog.project_id == pid)).all()
        rows = db.scalars(select(RawPayload).where(RawPayload.project_id == pid)).all()
        assert [c.id for c in calls] == [call_id] and calls[0].external_id.startswith("[ID_")
        assert [r.status for r in rows] == ["stored"] and rows[0].refs == [calls[0].external_id]
    assert PHONE not in rows_of(pid, CallLog) and PHONE not in json.dumps([r.refs for r in rows])


def test_a_reparse_never_brings_unmasked_values_back_over_redacted_secrets(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)
    said = f"my mail {EMAIL} key sk-1234567890abcdef1234567890"
    session = f"secret-{secrets.token_hex(4)}"
    r = client.post("/observability/v1/observe/", json={"call_id": session, "transcript": [{"role": "user", "content": said}],
                                                         "metadata": {"note": said}})
    assert r.status_code == 201, r.text
    export = otlp_json(f"{session}-otel")
    span = export["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    for attribute in span["attributes"]:
        if attribute["key"] in ("input.value", "output.value"):
            attribute["value"]["stringValue"] = said
    assert client.post("/v1/traces", json=export).status_code == 200
    with session_scope() as db:
        pid = db.scalars(select(CallLog.project_id).where(CallLog.external_id == session)).one()
    assert EMAIL in rows_of(pid, CallLog, Span)
    monkeypatch.setattr(settings, "pii_masking", True)
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        calls = db.scalars(select(CallLog).where(CallLog.project_id == pid)).all()
        spans = db.scalars(select(Span).where(Span.project_id == pid)).all()
        kept = json.dumps([[c.transcript, c.call_metadata] for c in calls] + [[s.attributes, s.input, s.output] for s in spans])
    assert spans and EMAIL not in kept


def test_concurrent_first_starts_agree_on_one_tag_key(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "piimask_tag_key", "")
    for trial in range(50):
        data_dir = tmp_path / str(trial)
        data_dir.mkdir()
        monkeypatch.setattr(settings, "data_dir", data_dir)
        start = threading.Barrier(8)

        def first_start():
            start.wait(timeout=10)
            return intake_mask.tag_key()

        with ThreadPoolExecutor(8) as pool:
            keys = {f.result() for f in [pool.submit(first_start) for _ in range(8)]}
        assert len(keys) == 1 and len(keys.pop()) >= 32
        assert [p.name for p in data_dir.iterdir()] == ["piimask.key"]
        assert (data_dir / "piimask.key").stat().st_mode & 0o777 == 0o600


def saved_before_masking(client, monkeypatch, call_id: str, **body) -> int:
    """A conversation stored while masking was off; masking is on again afterwards. Returns the project id."""
    monkeypatch.setattr(settings, "pii_masking", False)
    r = client.post("/observability/v1/observe/", json={"call_id": call_id, **body})
    assert r.status_code == 201, r.text
    with session_scope() as db:
        pid = db.scalars(select(CallLog.project_id).where(CallLog.external_id == call_id).order_by(CallLog.id.desc())).first()
    monkeypatch.setattr(settings, "pii_masking", True)
    return pid


def test_a_reparse_masks_the_turns_it_keeps_for_their_audio_times(client, monkeypatch):
    call_id = f"timed-{secrets.token_hex(4)}"
    turns = [{"role": "agent", "content": "How can I help?"}, {"role": "user", "content": "Thank you"}]
    pid = saved_before_masking(client, monkeypatch, call_id, transcript=turns)
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.project_id == pid)).one()
        call.call_metadata = {**(call.call_metadata or {}), "timings": {"source": "audio", "aligned_turns": 2}}  # only the server sets it
        call.transcript = [*call.transcript, {"role": "tool", "content": f"email {EMAIL}, phone {PHONE}"}]  # not one of the words
        assert EMAIL in json.dumps(call.transcript)
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.project_id == pid)).one()
        said, timings = json.dumps(call.transcript), call.call_metadata["timings"]
    assert EMAIL not in said and PHONE not in said and "[EMAIL_" in said
    assert timings == {"source": "audio", "aligned_turns": 2}


def test_a_reparse_masks_a_name_known_from_another_field_beside_a_secret(client, monkeypatch):
    call_id, name = f"cross-{secrets.token_hex(4)}", "Zorblatina Quux"  # a name only its field gives away
    pid = saved_before_masking(client, monkeypatch, call_id, metadata={"customer_name": name},
                               transcript=[{"role": "user", "content": f"{name} key sk-1234567890abcdef1234567890"}])
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.project_id == pid)).one()
        said, metadata = json.dumps(call.transcript), json.dumps(call.call_metadata)
    assert name not in said and name not in metadata


def test_a_reparse_scrubs_the_copy_stored_before_the_same_conversation_came_again(client, monkeypatch):
    pid = saved_before_masking(client, monkeypatch, PHONE, transcript=TURNS)
    assert observe(client, PHONE).status_code == 201
    with session_scope() as db:
        assert len(db.scalars(select(CallLog).where(CallLog.project_id == pid)).all()) == 2
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        ids = db.scalars(select(CallLog.external_id).where(CallLog.project_id == pid)).all()
        refs = db.scalars(select(RawPayload.refs).where(RawPayload.project_id == pid)).all()
    assert len(set(ids)) == 2 and all(i.startswith("[ID_") for i in ids)
    text = rows_of(pid, CallLog) + json.dumps(refs)
    assert not [c for c in CANARIES if c in text]


@pytest.mark.parametrize("second_after_masking", [True, False])
def test_a_reparse_masks_stored_fields_the_newest_payload_left_out(client, monkeypatch, second_after_masking):
    call_id, mail, phone = "order-abcdefab", "qa.person@example.test", "9876501234"  # random hex is sometimes all digits, a number
    said = f"mail {mail}, call {phone}"
    pid = saved_before_masking(client, monkeypatch, call_id, transcript=TURNS, metadata={"note": said})
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.project_id == pid)).one()
        call.agent_snapshot, call_pk = {"system_prompt": said}, call.id  # observe cannot send one
    monkeypatch.setattr(settings, "pii_masking", second_after_masking)
    r = client.post("/observability/v1/observe/", json={"call_id": call_id, "transcript": TURNS, "metadata": {"outcome": "done"}})
    assert r.status_code == 201, r.text
    monkeypatch.setattr(settings, "pii_masking", True)
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.project_id == pid)).one()
        metadata, kept = call.call_metadata, json.dumps([call.call_metadata, call.agent_snapshot])
    shown = client.get(f"/api/v1/calls/{call_pk}")
    assert shown.status_code == 200, shown.text
    assert metadata["outcome"] == "done" and "[EMAIL_" in metadata["note"]
    assert not [v for v in (mail, phone) if v in kept or v in shown.text]


def test_a_reparse_never_restores_a_span_name_over_a_redacted_secret(client, monkeypatch):
    name = "Zorblatina Quux"  # a name only its field gives away
    said = f"{name} key sk-1234567890abcdef1234567890"
    session = f"span-{secrets.token_hex(4)}"
    export = otlp_json(session)
    attributes = export["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    next(a for a in attributes if a["key"] == "input.value")["value"]["stringValue"] = said
    attributes.append({"key": "customer_name", "value": {"stringValue": name}})
    monkeypatch.setattr(settings, "pii_masking", False)
    assert client.post("/v1/traces", json=export).status_code == 200
    with session_scope() as db:
        pid = db.scalars(select(CallLog.project_id).where(CallLog.external_id == session)).one()
    monkeypatch.setattr(settings, "pii_masking", True)
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        span = db.scalars(select(Span).where(Span.project_id == pid)).one()
        kept = [span.input, span.attributes["input.value"], span.attributes["hyprel.user_text"]]
        call = json.dumps(db.scalars(select(CallLog.transcript).where(CallLog.project_id == pid)).one())
    assert all("[removed]" in value and name not in value for value in kept), kept
    assert name not in call


def test_a_reparse_never_restores_a_name_the_parser_drops_over_a_redacted_secret(client, monkeypatch):
    call_id, name = f"dropped-{secrets.token_hex(4)}", "Zorblatina Quux"
    pid = saved_before_masking(client, monkeypatch, call_id, customer_name=name,
                               transcript=[{"role": "user", "content": f"{name} key sk-1234567890abcdef1234567890"}])
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        said = json.dumps(db.scalars(select(CallLog.transcript).where(CallLog.project_id == pid)).one())
    assert "[removed]" in said and name not in said


@pytest.mark.parametrize("score", [False, True])
def test_a_reparse_scrub_made_for_a_superseded_payload_still_counts_as_a_change(client, monkeypatch, score):
    call_id = f"superseded-{secrets.token_hex(4)}"
    pid = saved_before_masking(client, monkeypatch, call_id, transcript=TURNS, metadata={"attempt": 0})
    assert saved_before_masking(client, monkeypatch, call_id, transcript=TURNS, metadata={"attempt": 1}) == pid
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.project_id == pid)).one()
        call.status, call_pk = "completed", call.id
        db.add(Score(project_id=pid, call_log_id=call_pk, metric_name="greeting"))
    scored: list[int] = []

    async def record(cid):
        scored.append(cid)

    monkeypatch.setattr(scoring, "_score_and_alert", record)
    assert reparse.run(apply=True, project=pid, score=score)["failed"] == 0
    if score:
        assert scored == [call_pk]
    else:
        with session_scope() as db:
            assert db.get(CallLog, call_pk).call_metadata.get("scores_stale") is True


VERIFY = "check_verification_code"


def _delivery(arguments: object, *turns: dict, result: object = None, **body: object) -> dict:
    call = {"role": "assistant", "content": "one moment", "tool_calls": [{"id": "c1", "function": {"name": VERIFY, "arguments": arguments}}]}
    answer = [] if result is None else [{"role": "tool", "tool_call_id": "c1", "content": result}]
    return intake_mask.mask_delivery(0, "observe", {"call_id": "t", "transcript": [call, *answer, *turns], **body})[0]


def _arguments(out: dict) -> object:
    return out["transcript"][0]["tool_calls"][0]["function"]["arguments"]


@pytest.mark.parametrize("name", ["confirm_code", "check_code", "submit_code", "validate_mfa_pin", "verify_pin", "OTPCheck", "reset2FA",
                                  "auth:token", "submitSecurityCode"])
def test_these_names_check_a_code(name):
    assert intake_mask._checks_a_code(name)


@pytest.mark.parametrize("result", ['{"ok": false, "received": 419072}', '{"ok": false, "received": "419072"}', '[419072, 419072.0]'])
def test_an_echoed_code_leaves_the_result_valid_json(result):
    out = _delivery({"code": "419072"}, result=result)
    echoed = out["transcript"][1]["content"]
    assert "419072" not in echoed and "[SECRET_" in echoed
    json.loads(echoed)


def test_an_echoed_number_in_a_result_object_is_masked():
    turns = [{"role": "tool_call", "content": "", "data": {"id": "tc_2", "name": VERIFY, "arguments": {"code": "419072"}}},
             {"role": "tool_result", "content": "", "data": {"id": "tc_2", "result": {"received": 419072, "again": 419072.0, "valid": True}}}]
    out = intake_mask.mask_delivery(0, "observe", {"call_id": "t", "transcript": turns})[0]["transcript"]
    result = out[1]["data"]["result"]
    assert result["received"] == result["again"] == out[0]["data"]["arguments"]["code"] and result["valid"] is True


def test_other_tools_and_metadata_are_not_scrubbed():
    charge = json.dumps({"amount": 4040, "order": "4040"})
    other = {"role": "assistant", "content": "done", "tool_calls": [{"id": "c2", "function": {"name": "charge_card", "arguments": charge}}]}
    answer = {"role": "tool", "tool_call_id": "c2", "content": '{"received": 4040}'}
    out = _delivery({"code": "4040"}, other, answer, metadata={"build": "4040", "note": "code 4040"})
    assert out["transcript"][1]["tool_calls"][0]["function"]["arguments"] == charge
    assert out["transcript"][2]["content"] == '{"received": 4040}'
    assert out["metadata"] == {"build": "4040", "note": "code 4040"}


@pytest.mark.parametrize(("code", "text"), [("2026", "Renews 2026/12/24."), ("2026", "Call me on 24/12/2026"), ("2026", "on 2026-12-24"),
                                            ("2026", "order ORD-2026-A"), ("1000", "that is $1000"), ("1000", "that is ₹ 1000"),
                                            ("1000", "it took 1000ms"), ("1000", "on v1000 now"), ("2026", "we met in December 2026"),
                                            ("4040", "see https://x.example/4040/4040?x=1000")])
def test_a_short_code_leaves_dates_amounts_and_ids_alone(code, text):
    out = _delivery({"code": code}, {"role": "user", "content": text})
    assert out["transcript"][1]["content"] == text


@pytest.mark.parametrize("text", ["4040", "Sure, 4040.", "My code is 4040", "4 0 4 0, one more time", "four zero four zero"])
def test_a_short_code_that_is_read_out_is_masked(text):
    out = _delivery({"code": "4040"}, {"role": "user", "content": text})
    assert "[SECRET_" in out["transcript"][1]["content"] and "4040" not in out["transcript"][1]["content"]


@pytest.mark.parametrize("given", ["419072", "419 072", "419-072", "4 1 9 0 7 2", ["419072"], {"v": "419072"}, 419072.0, 419072])
@pytest.mark.parametrize("text", ["It is 419072, 2 minutes left.", "4 1 9 0 7 2, one more time", "I got 419-072 just now"])
def test_a_code_in_any_shape_is_masked_in_what_is_said(given, text):
    out = _delivery({"code": given, "verbose": True, "note": None}, {"role": "user", "content": text})
    said, arguments = out["transcript"][1]["content"], _arguments(out)
    tag = re.search(r"\[SECRET_[0-9a-f]{10}\]", said)
    assert tag and tag[0] in json.dumps(arguments) and arguments["verbose"] is True and arguments["note"] is None
    stored = json.dumps(out)
    assert not [leak for leak in ("419072", "419 072", "419-072", "4 1 9 0 7 2") if leak in stored]


def test_scrubbing_codes_takes_linear_time():
    pattern, said = intake_mask._code_pattern(["4040"]), {"4040": "[SECRET_0000000000]"}
    text = "code 4040, " * 20_000 + "404 " * 50_000
    started = time.monotonic()
    out = intake_mask._scrub_code_text(text, pattern, said)
    assert time.monotonic() - started < 3.0 and out.count("[SECRET_") == 20_000


@pytest.mark.parametrize("key", ["verification_code", "otp_code", "auth_code", "security_code"])
def test_a_longer_code_key_is_masked(key):
    out = _delivery({key: "419072"})
    assert "419072" not in json.dumps(out) and "[SECRET_" in _arguments(out)[key]


@pytest.mark.parametrize(("code", "said"), [("419072", "User: It is 419072"), ("419072", "User: 4 1 9 0 7 2"), ("4040", "User: 4040")])
def test_a_transcript_kept_as_one_string_is_scrubbed(code, said):
    text = f"AI: what is the code?\n{said}\nAI: thanks"
    messages = [{"role": "tool_calls", "toolCalls": [{"id": "c1", "function": {"name": VERIFY, "arguments": {"code": code}}}]}]
    body = {"message": {"type": "end-of-call-report", "transcript": text, "artifact": {"transcript": text, "messages": messages}}}
    out = intake_mask.mask_delivery(0, "vapi_report", body)[0]["message"]
    for kept in (out["transcript"], out["artifact"]["transcript"]):
        assert kept.count("\n") == 2 and code not in kept and "4 1 9" not in kept and "User: " in kept and "[SECRET_" in kept


@pytest.mark.parametrize("text", ["it is 4 1 9, 0 7 2", "4, 1, 9, 0, 7, 2", "419  072", "419072-"])
def test_a_code_spoken_with_commas_gaps_or_a_trailing_hyphen_is_masked(text):
    said = _delivery({"code": "419072"}, {"role": "user", "content": text})["transcript"][1]["content"]
    assert "[SECRET_" in said and "419" not in said.split("[")[0] and "072" not in said.split("]")[-1]


@pytest.mark.parametrize("name", ["check_zip_code", "check_postal_code", "check_status_code", "check_error_code", "validate_promo_code",
                                  "validate_voucher_code", "verify_country_code", "verify_promo_code"])
def test_a_tool_about_another_kind_of_code_is_left_alone(name):
    out = _masked_call(name, {"code": 404})
    assert out[0]["data"]["arguments"]["code"] == 404 and out[1]["tool_calls"][0]["function"]["arguments"]["code"] == 404


@pytest.mark.parametrize("key", ["verificationCode", "otpCode", "mfa_code", "mfaCode", "one_time_code", "oneTimeCode"])
def test_a_secret_key_in_any_casing_is_masked(key):
    out = _delivery({key: "419072"})
    assert "419072" not in json.dumps(out) and "[SECRET_" in _arguments(out)[key]


# span and trace ids that masking replaces (intake_mask._suspect_hex), and ids it keeps
CARD_SPAN, CARD_TRACE = "78255d6807923986", "fa4539578763621486bcdefabcdefabc"
TRACE, CHILD, LATER = "5b8efff798038103d269b633813fc60c", "00f067aa0ba902b7", "b7ad6b7169203331"
OTHER = "0af7651916cd43dd8448eb211c80319c"  # a second trace


def new_project(client) -> None:
    sign_in(client, f"PII {secrets.token_hex(3)}")
    assert client.put("/api/v1/pii-policy", json=POLICY).status_code == 200


def export(trace: str, *spans: tuple[str, str, int], session: str = "", kind: str = "LLM") -> dict:
    """Spans of one trace as (span id, parent id, second it began)."""
    out = []
    for span_id, parent, at in spans:
        said = {"openinference.span.kind": kind, "input.value": f"question {at}, mail {EMAIL}", "output.value": f"answer {at}"}
        if kind == "TOOL":
            said["tool.name"] = "lookup_order"
        if session:
            said["session.id"] = session
        out.append({"traceId": trace, "spanId": span_id, "parentSpanId": parent, "name": "turn", "startTimeUnixNano": str(1760000000 + at) + "0" * 9,
                    "endTimeUnixNano": str(1760000001 + at) + "0" * 9, "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in said.items()]})
    return {"resourceSpans": [{"scopeSpans": [{"spans": out}]}]}


def send(client, *bodies: dict) -> int:
    """Post the exports; the project they are in."""
    for body in bodies:
        r = client.post("/v1/traces", json=body)
        assert r.status_code == 200, r.text
    with session_scope() as db:
        return db.scalars(select(RawPayload.project_id).order_by(RawPayload.id.desc())).first()


def clickhouse_spans(pid: int) -> list[tuple[str, str, str]]:
    rows = analytics_store._query("SELECT step_key, parent_span_id, input FROM conversation_steps FINAL "
                                  "WHERE project_id = {p:UInt32} AND content_version = 0", {"p": pid})
    return sorted((r["step_key"], r["parent_span_id"], r["input"]) for r in rows)


def traced(pid: int) -> dict:
    """What screens show of the project's traces."""
    with session_scope() as db:
        calls = db.scalars(select(CallLog).where(CallLog.project_id == pid).order_by(CallLog.external_id)).all()
        spans = db.scalars(select(Span).where(Span.project_id == pid)).all()
        shown = conversations.transcripts_of(db, calls)
        return {"calls": [(c.external_id, c.transcript, shown[c.id], c.duration_s, c.latency, (c.call_metadata or {}).get("span_count")) for c in calls],
                "spans": sorted((s.trace_id, s.span_id, s.parent_span_id, s.input) for s in spans), "clickhouse": clickhouse_spans(pid)}


def everything(pid: int) -> str:
    return rows_of(pid, CallLog, Span, RawPayload) + json.dumps(traced(pid))


def note_on_the_conversation(pid: int) -> int:
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.project_id == pid).order_by(CallLog.id)).first()
        db.add(SmeNote(project_id=pid, call_log_id=call.id, reason="too slow", author="QA"))
        return call.id


def payloads(monkeypatch, client, trace: str, session: str, first_only: bool = False) -> int:
    """Two exports of one trace, saved before masking was on. The second one's span hangs under the first one's."""
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, export(trace, (CARD_SPAN, "", 0), (CHILD, CARD_SPAN, 2), session=session),
               export(trace, (LATER, CARD_SPAN, 4), session=session))
    monkeypatch.setattr(settings, "pii_masking", True)
    if first_only:
        with session_scope() as db:
            second = db.scalars(select(RawPayload).where(RawPayload.project_id == pid).order_by(RawPayload.id.desc())).first()
            second.status = "not_stored"
    return pid


REMASKED = [pytest.param(TRACE, "remask-session", id="span id"), pytest.param(CARD_TRACE, "remask-session", id="both ids"),
            pytest.param(CARD_TRACE, "", id="both, the trace id names the conversation")]


@pytest.mark.parametrize("value", [CARD_SPAN, CARD_TRACE])
def test_the_remask_ids_are_replaced_once(value):
    assert intake_mask._wire_id(value) != value == value.lower()
    assert intake_mask._wire_id(intake_mask._wire_id(value)) == intake_mask._wire_id(value)


@pytest.mark.parametrize(("trace", "session"), REMASKED)
def test_a_reparse_leaves_nothing_under_a_replaced_id(client, monkeypatch, trace, session):
    new_project(client)
    twin = send(client, export(trace, (CARD_SPAN, "", 0), (CHILD, CARD_SPAN, 2), session=session),
                export(trace, (LATER, CARD_SPAN, 4), session=session))
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    other = send(client, export(trace, (CARD_SPAN, "", 0), session=session))
    others = rows_of(other, CallLog, Span, RawPayload), clickhouse_spans(other)
    pid = payloads(monkeypatch, client, trace, session)
    call_id = note_on_the_conversation(pid)

    assert reparse.run(apply=False, project=pid)["failed"] == 0 and CARD_SPAN in everything(pid)
    for _ in range(2):  # the second run finds nothing to change
        assert reparse.run(apply=True, project=pid)["failed"] == 0
        assert traced(pid) == traced(twin)
        text = everything(pid)
        assert CARD_SPAN not in text and CARD_TRACE not in text and EMAIL not in text
    assert (rows_of(other, CallLog, Span, RawPayload), clickhouse_spans(other)) == others
    with session_scope() as db:
        assert db.scalars(select(SmeNote.call_log_id).where(SmeNote.project_id == pid)).all() == [call_id]
    assert client.delete(f"/api/v1/calls/{call_id}").status_code in (200, 204)
    with session_scope() as db:
        assert not db.scalars(select(RawPayload.id).where(RawPayload.project_id == pid, RawPayload.status != "deleted")).all()


@pytest.mark.parametrize(("trace", "session"), REMASKED)
def test_a_reparse_keeps_another_payloads_span_of_the_trace(client, monkeypatch, trace, session):
    pid = payloads(monkeypatch, client, trace, session, first_only=True)
    assert reparse.run(apply=True, project=pid, status="stored")["failed"] == 0
    new_trace, new_span = intake_mask._wire_id(trace), intake_mask._wire_id(CARD_SPAN)
    keys = sorted([(new_trace, new_span, ""), (new_trace, CHILD, new_span), (trace, LATER, new_span)])
    now = traced(pid)
    assert [s[:3] for s in now["spans"]] == keys
    assert [c[:2] for c in now["clickhouse"]] == sorted((f"{t}:{s}", p) for t, s, p in keys)
    assert EMAIL in next(s[3] for s in now["spans"] if s[1] == LATER)  # not parsed again
    assert [c[0] for c in now["calls"]] == [session or new_trace] and now["calls"][0][5] == 3
    with session_scope() as db:
        refs = db.scalars(select(RawPayload.refs).where(RawPayload.project_id == pid)).all()
    assert refs == [[new_trace], [new_trace]]


def test_a_reparse_joins_a_trace_already_stored_under_its_masked_id(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, export(CARD_TRACE, (CARD_SPAN, "", 0)))
    call_id = note_on_the_conversation(pid)
    monkeypatch.setattr(settings, "pii_masking", True)
    send(client, export(CARD_TRACE, (LATER, CARD_SPAN, 4)))
    assert len(traced(pid)["calls"]) == 2
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    now = traced(pid)
    assert [(c[0], c[5]) for c in now["calls"]] == [(intake_mask._wire_id(CARD_TRACE), 2)] and len(now["clickhouse"]) == 2
    assert CARD_SPAN not in everything(pid) and CARD_TRACE not in everything(pid)
    with session_scope() as db:
        assert db.scalars(select(SmeNote.call_log_id).where(SmeNote.project_id == pid)).all() == [call_id]
        assert db.scalars(select(CallLog.id).where(CallLog.project_id == pid)).all() == [call_id]


@pytest.mark.parametrize("sent_with", ["admin", "ingest"])
def test_a_reparse_replaces_what_a_span_added_to_a_platforms_conversation(client, monkeypatch, sent_with):
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    said = [{"role": "agent", "content": "How can I help?", "start_time": 0, "end_time": 1}, {"role": "user", "content": "An order.", "start_time": 2, "end_time": 3}]
    r = client.post("/observability/v1/observe/", json={"call_id": "remask-platform", "transcript": said, "timestamp": "2025-10-09T08:53:20Z"})
    assert r.status_code == 201, r.text
    pid = send(client, export(TRACE, (CARD_SPAN, "", 0), session="remask-platform", kind="TOOL"))
    with session_scope() as db:
        db.execute(update(RawPayload).where(RawPayload.project_id == pid, RawPayload.source == "otel").values(sent_with=sent_with))
    monkeypatch.setattr(settings, "pii_masking", True)
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    now = traced(pid)
    assert [s[1] for s in now["spans"]] == [intake_mask._wire_id(CARD_SPAN)] and len(now["clickhouse"]) == 1
    assert [t["role"] for t in now["calls"][0][1]].count("tool_call") == 1
    assert CARD_SPAN not in everything(pid) and EMAIL not in everything(pid)


def stored_before_and_after(monkeypatch, client, session: str = "") -> tuple[int, int, int]:
    """One trace exported before masking was on and again after it: the project and its two conversations."""
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, export(CARD_TRACE, (CARD_SPAN, "", 0)))
    monkeypatch.setattr(settings, "pii_masking", True)
    send(client, export(CARD_TRACE, (LATER, CARD_SPAN, 4), session=session))
    with session_scope() as db:
        first, second = db.scalars(select(CallLog.id).where(CallLog.project_id == pid).order_by(CallLog.id)).all()
    return pid, first, second


def scored(client, call_id: int, metric_id: int, value: bool, label: str = "") -> None:
    with session_scope() as db:
        call = db.get_one(CallLog, call_id)
        score_store.save_results(db, call, [{"metric_id": metric_id, "metric_name": f"m{metric_id}", "metric_slug": f"m{metric_id}", "metric_version": 1,
                                             "status": "ok", "value": value, "passed": value}], score_store.manual_run(db, call.project_id))
    if label:
        r = client.post("/api/v1/feedback", json={"metric_id": metric_id, "call_log_id": call_id, "agrees": True, "comment": label})
        assert r.status_code == 200, r.text


def test_a_reparse_that_makes_two_conversations_one_keeps_what_both_were_given(client, monkeypatch):
    pid, first, second = stored_before_and_after(monkeypatch, client)
    with session_scope() as db:
        both, only = Metric(project_id=pid, name="Both", slug="both"), Metric(project_id=pid, name="Only", slug="only")
        agent = Agent(project_id=pid, name="Asha")
        db.add_all((both, only, agent))
        db.flush()
        issues = [Issue(project_id=pid, agent_id=agent.id, title="Synthetic", cause=cause, evidence=[]) for cause in ("one", "two")]
        db.add_all(issues)
        db.flush()
        for issue, calls in ((issues[0], (first, second)), (issues[1], (second,))):
            evidence.add_evidence(db, issue.id, [{"call_id": c, "quote": f"word {c}", "span": "", "note": "", "metrics": []} for c in calls])
        both_id, only_id, issue_ids = both.id, only.id, [i.id for i in issues]
    scored(client, first, both_id, False, "older")
    scored(client, second, both_id, True, "newer")
    scored(client, second, only_id, False)
    for call_id in (first, second):
        assert client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": f"note on {call_id}"}).status_code == 200

    assert reparse.run(apply=True, project=pid)["failed"] == 0

    with session_scope() as db:
        assert db.scalars(select(CallLog.id).where(CallLog.project_id == pid)).all() == [first]
        notes = db.scalars(select(SmeNote.call_log_id).where(SmeNote.project_id == pid)).all()
        assert notes == [first, first]
        results = db.execute(select(Score.call_log_id, Score.metric_id, Score.value).where(Score.project_id == pid, Score.metric_id.is_not(None))).all()
        assert sorted(results) == sorted([(first, both_id, True), (first, only_id, False)])
        reviews = db.scalars(select(Score.explanation).where(Score.project_id == pid, Score.metric_id.is_(None))).all()
        assert reviews == [f"note on {first}\n\nnote on {second}"]
        labels = db.execute(select(HumanLabel.conversation_id, HumanLabel.comment, HumanLabel.archived_reason)
                            .where(HumanLabel.project_id == pid).order_by(HumanLabel.id)).all()
        assert labels == [(first, "older", "replaced"), (first, "newer", None)]
        links = db.execute(select(IssueConversation.issue_id, IssueConversation.conversation_id)
                           .where(IssueConversation.issue_id.in_(issue_ids), IssueConversation.detached_at.is_(None))).all()
        assert sorted(links) == [(i, first) for i in issue_ids]
        assert [[e["call_id"] for e in db.get_one(Issue, i).evidence] for i in issue_ids] == [[first], [first]]
        held = analytics_store.read_scores([conversations.ref_of(db.get_one(CallLog, first))])[first]
        assert {(r.metric_id, r.value) for r in held} == {(both_id, True), (only_id, False)}
    assert [f["comment"] for f in client.get(f"/api/v1/metrics/{both_id}/feedback").json()["labels"]] == ["newer"]


def test_a_merge_keeps_each_results_run_and_channel_and_decides_by_deciding_metrics(client, monkeypatch):
    """bucket3-contract.md §2.8, §5.1 and §6, where a re-parse makes two conversations one."""
    pid, first, second = stored_before_and_after(monkeypatch, client)
    with session_scope() as db:
        decides, mood = Metric(project_id=pid, name="Decides", slug="decides", role="deciding"), Metric(
            project_id=pid, name="Mood", slug="mood", role="informational")
        db.add_all((decides, mood))
        db.flush()
        decides_id, mood_id = decides.id, mood.id

    def result(metric_id: int, value: bool, ago: int) -> dict:
        return {"metric_id": metric_id, "metric_name": f"m{metric_id}", "metric_slug": f"m{metric_id}", "metric_version": 1, "status": "ok",
                "value": value, "passed": value, "created_at": utcnow() - timedelta(minutes=ago)}

    with session_scope() as db:
        kept, gone = db.get_one(CallLog, first), db.get_one(CallLog, second)
        score_store.save_results(db, kept, [result(decides_id, False, 20), result(mood_id, False, 20)], score_store.manual_run(db, pid))
        again = runs.open_run(db, pid, EvalRunKind.RESCORE, {decides_id: 1})
        score_store.save_results(db, gone, [result(decides_id, True, 10)], again)
        draft = runs.open_run(db, pid, EvalRunKind.DRAFT, {decides_id: 1})
        score_store.publish_results(db, gone, [result(decides_id, False, 0)], draft)
        # the kept one is a chat by what it names; its column and the results of both still say voice
        kept.call_metadata = {**(kept.call_metadata or {}), "channel": "chat"}

    assert reparse.run(apply=True, project=pid)["failed"] == 0

    with session_scope() as db:
        call = db.get_one(CallLog, first)
        held = analytics_store._query("SELECT metric_id, run_scope_id, run_kind, run_id, role, value, channel FROM eval_scores FINAL "
                                      "WHERE project_id = {p:UInt32} AND conversation_id = {c:UInt64}", {"p": pid, "c": first})
        assert sorted((r["metric_id"], r["run_scope_id"], r["role"], r["value"], r["channel"]) for r in held) == sorted([
            (decides_id, 0, "deciding", "true", "chat"), (decides_id, draft, "deciding", "false", "chat"),
            (mood_id, 0, "informational", "false", "chat")])
        assert {(r["run_kind"], r["run_id"]) for r in held if r["metric_id"] == decides_id} == {("rescore", again), ("draft", draft)}
        assert (call.success, call.unscored) == (True, 0)  # the later result of the Deciding metric; the informational one says nothing


@pytest.mark.parametrize("kept_has_one", [True, False])
def test_a_merge_leaves_the_kept_conversation_one_prompt_snapshot(client, monkeypatch, kept_has_one):
    pid, first, second = stored_before_and_after(monkeypatch, client)
    with session_scope() as db:
        made = {}
        for call_id in (first, second) if kept_has_one else (second,):
            snapshot = ContextSnapshot(project_id=pid, sha256=str(call_id), agent_prompt=f"ran on {call_id}", knowledge=[])
            db.add(snapshot)
            db.flush()
            db.get_one(CallLog, call_id).context_snapshot_id = made[call_id] = snapshot.id

    assert reparse.run(apply=True, project=pid)["failed"] == 0

    expected = made[first if kept_has_one else second]
    with session_scope() as db:
        assert db.get_one(CallLog, first).context_snapshot_id == expected
        assert db.scalars(select(ContextSnapshot.id).where(ContextSnapshot.project_id == pid)).all() == [expected]


def test_a_reparse_gives_a_trace_with_a_session_to_the_sessions_conversation(client, monkeypatch):
    pid, first, second = stored_before_and_after(monkeypatch, client, session="remask-session")
    with session_scope() as db:
        db.add(SmeNote(project_id=pid, call_log_id=first, reason="too slow", author="QA"))
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    now = traced(pid)
    assert [(c[0], c[5]) for c in now["calls"]] == [("remask-session", 2)] and len(now["spans"]) == len(now["clickhouse"]) == 2
    with session_scope() as db:
        assert db.scalars(select(SmeNote.call_log_id).where(SmeNote.project_id == pid)).all() == [second]


@pytest.mark.parametrize("down", ["delete_spans", "delete_conversations"])
@pytest.mark.parametrize("next_run", ["command", "worker"])
def test_a_reparse_waits_while_clickhouse_cannot_remove_the_old_rows(client, monkeypatch, down, next_run):
    pid = stored_before_and_after(monkeypatch, client)[0]
    with monkeypatch.context() as m:
        def unreachable(*_args, **_kwargs):
            raise AnalyticsUnavailable("down")

        m.setattr(analytics_store, down, unreachable)
        assert reparse.run(apply=True, project=pid)["failed"] == 1
    assert CARD_SPAN in rows_of(pid, Span) and len(traced(pid)["calls"]) == 2  # nothing is half done
    with session_scope() as db:
        waiting = db.scalars(select(RawPayload).where(RawPayload.project_id == pid, RawPayload.status == "received")).all()
        assert len(waiting) == 1
        waiting[0].received_at = utcnow() - timedelta(days=3)  # saved long before the re-parse
    if next_run == "worker":
        with session_scope() as db:
            ingest.replay_unstored(db)
    else:
        assert reparse.run(apply=True, project=pid)["failed"] == 0
    assert CARD_SPAN not in everything(pid) and CARD_TRACE not in everything(pid)
    assert [c[5] for c in traced(pid)["calls"]] == [2]


def test_a_payload_a_reparse_put_back_is_given_up_a_day_later(client, monkeypatch):
    pid = payloads(monkeypatch, client, CARD_TRACE, "")
    with session_scope() as db:
        db.execute(update(RawPayload).where(RawPayload.project_id == pid).values(received_at=utcnow() - timedelta(days=3)))

    def waiting() -> list[tuple[str, str]]:
        with session_scope() as db:
            return [tuple(r) for r in db.execute(select(RawPayload.status, RawPayload.note).where(RawPayload.project_id == pid))]

    def unreachable(*_):
        raise AnalyticsUnavailable("down")

    monkeypatch.setattr(analytics_store, "delete_spans", unreachable)
    assert reparse.run(apply=True, project=pid)["failed"] == 2
    with session_scope() as db:
        ingest.replay_unstored(db)
    assert [status for status, _ in waiting()] == ["received", "received"]
    monkeypatch.setattr(ingest, "utcnow", lambda: utcnow() + timedelta(hours=25))
    with session_scope() as db:
        ingest.replay_unstored(db)
    given_up = "not stored within 24 hours of a re-parse putting it back (AnalyticsUnavailable)"
    assert waiting() == [("failed", given_up), ("failed", given_up)]


def commit_fails_once_after_the_spans_go(m) -> None:
    removed: list[bool] = []
    delete_spans, commit = analytics_store.delete_spans, Session.commit

    def remove(*args):
        delete_spans(*args)
        removed.append(True)

    def fail_once(db):
        if removed and False not in removed:  # the first commit after the spans left ClickHouse
            removed.append(False)
            raise RuntimeError("the commit failed")
        commit(db)

    m.setattr(analytics_store, "delete_spans", remove)
    m.setattr(Session, "commit", fail_once)


def test_a_reparse_is_whole_after_a_commit_that_failed(client, monkeypatch):
    new_project(client)
    twin = send(client, export(CARD_TRACE, (CARD_SPAN, "", 0)), export(CARD_TRACE, (LATER, CARD_SPAN, 4)))
    pid = stored_before_and_after(monkeypatch, client)[0]
    with monkeypatch.context() as m:
        commit_fails_once_after_the_spans_go(m)
        assert reparse.run(apply=True, project=pid)["failed"] == 1
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    assert traced(pid) == traced(twin)


def test_a_reparse_stores_nothing_of_a_conversation_deleted_under_its_old_id(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, export(CARD_TRACE, (CARD_SPAN, "", 0)), export(CARD_TRACE, (LATER, CARD_SPAN, 4)))
    with session_scope() as db:  # a payload the deletion does not find
        second = db.scalars(select(RawPayload).where(RawPayload.project_id == pid).order_by(RawPayload.id.desc())).first()
        second.refs = []
        call_id = db.scalar(select(CallLog.id).where(CallLog.project_id == pid))
    assert client.delete(f"/api/v1/calls/{call_id}").status_code in (200, 204)
    monkeypatch.setattr(settings, "pii_masking", True)
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        assert not db.scalars(select(CallLog.id).where(CallLog.project_id == pid)).all()
        assert not db.scalars(select(Span.span_id).where(Span.project_id == pid)).all()


@pytest.mark.parametrize("sent_since", [False, True], ids=["nothing since", "sent again since"])
def test_a_reparse_stores_nothing_of_a_session_deleted_under_its_old_id(client, monkeypatch, sent_since):
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, export(TRACE, (CHILD, "", 0), session=PHONE))
    with monkeypatch.context() as m:  # another trace of the session, saved and never stored: ClickHouse was down
        def unreachable(*_):
            raise AnalyticsUnavailable("down")

        m.setattr(analytics_store, "_insert", unreachable)
        assert client.post("/v1/traces", json=export(OTHER, (LATER, "", 4), session=PHONE)).status_code == 503
    with session_scope() as db:
        call_id = db.scalars(select(CallLog.id).where(CallLog.project_id == pid)).one()
    assert client.delete(f"/api/v1/calls/{call_id}").status_code in (200, 204)
    monkeypatch.setattr(settings, "pii_masking", True)
    if sent_since:  # a live export names the deleted session: nothing comes back, as with masking off
        send(client, export(TRACE[::-1], (CARD_SPAN[::-1], "", 8), session=PHONE))
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        assert OTHER not in db.scalars(select(Span.trace_id).where(Span.project_id == pid)).all()
        assert not db.scalars(select(CallLog.id).where(CallLog.project_id == pid)).all()


def test_a_reparse_keeps_results_through_a_commit_that_failed_when_the_session_id_is_masked(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, export(TRACE, (CARD_SPAN, "", 0), session=PHONE))
    with session_scope() as db:
        metric = Metric(project_id=pid, name="Polite", slug="polite")
        db.add(metric)
        db.flush()
        metric_id, first = metric.id, db.scalar(select(CallLog.id).where(CallLog.project_id == pid))
    scored(client, first, metric_id, False)
    monkeypatch.setattr(settings, "pii_masking", True)
    with monkeypatch.context() as m:
        commit_fails_once_after_the_spans_go(m)
        assert reparse.run(apply=True, project=pid)["failed"] == 1
    assert reparse.run(apply=True, project=pid)["failed"] == 0
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.project_id == pid)).one()
        assert PHONE not in call.external_id  # the premise: the conversation is under the new id
        held = analytics_store.read_scores([conversations.ref_of(call)])[call.id]
        assert [(r.metric_id, r.value) for r in held] == [(metric_id, False)]


def test_a_replay_that_loses_a_deadlock_leaves_its_payload_waiting(client, monkeypatch):
    pid = payloads(monkeypatch, client, CARD_TRACE, "")
    with session_scope() as db:
        first, second = db.scalars(select(RawPayload).where(RawPayload.project_id == pid).order_by(RawPayload.id)).all()
        first.status, first.received_at = "received", utcnow() - timedelta(minutes=10)
        first_id, second_id = first.id, second.id
    with engine.connect() as other, ThreadPoolExecutor(1) as pool:
        other.execute(text("SELECT id FROM raw_payloads WHERE id = :i FOR UPDATE"), {"i": second_id})

        def then_ask_for_the_conversation() -> None:
            with engine.connect() as watch:  # once the replay waits for the row this session holds
                for _ in range(500):  # bounded: a replay that stopped waiting there fails the test instead of hanging it
                    if watch.execute(text("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'")).scalar():
                        break
                    watch.rollback()
                    time.sleep(0.02)
            other.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": f"{pid}:{CARD_TRACE}"})
            other.rollback()

        asking = pool.submit(then_ask_for_the_conversation)
        with session_scope() as db:
            ingest.replay_unstored(db)
        asking.result(timeout=30)
    with session_scope() as db:
        assert db.get_one(RawPayload, first_id).status == "received"


def unreachable(*_args, **_kwargs):
    raise AnalyticsUnavailable("down")


def saved_while_clickhouse_was_down(client, monkeypatch, body: dict) -> int:
    """A delivery that waits for the worker: the project it is in."""
    with monkeypatch.context() as m:
        m.setattr(analytics_store, "_insert", unreachable)
        assert client.post("/v1/traces", json=body).status_code == 503
    with session_scope() as db:
        return db.scalars(select(RawPayload.project_id).order_by(RawPayload.id.desc())).first()


def replay(pid: int) -> None:
    """The worker's run, ten minutes after the project's waiting payloads arrived."""
    with session_scope() as db:
        db.execute(update(RawPayload).where(RawPayload.project_id == pid, RawPayload.status == "received").values(received_at=utcnow() - timedelta(minutes=10)))
    with session_scope() as db:
        ingest.replay_unstored(db)


@pytest.mark.parametrize("runs", [[False], [True], [False, True]], ids=["without --score", "with --score", "with --score the second time"])
def test_the_worker_scores_a_payload_put_back_only_when_that_reparse_asked_for_it(client, monkeypatch, runs):
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, export(TRACE, (CARD_SPAN, "", 0)))
    monkeypatch.setattr(settings, "pii_masking", True)
    asked = Asked()
    with monkeypatch.context() as m:
        m.setattr(analytics_store, "delete_spans", unreachable)
        for score in runs:
            assert reparse.run(apply=True, score=score, project=pid)["failed"] == 1
    replay(pid)
    with session_scope() as db:
        call_id = db.scalars(select(CallLog.id).where(CallLog.project_id == pid)).one()
        assert db.scalars(select(RawPayload.status).where(RawPayload.project_id == pid)).all() == ["stored"]
    assert asked.ids().count(call_id) == int(any(runs))


def test_a_reparse_leaves_a_waiting_delivery_to_be_scored_once(client, monkeypatch):
    new_project(client)
    asked = Asked()
    pid = saved_while_clickhouse_was_down(client, monkeypatch, export(TRACE, (CHILD, "", 0)))
    with monkeypatch.context() as m:
        m.setattr(analytics_store, "_insert", unreachable)
        assert reparse.run(apply=True, project=pid)["failed"] == 1
    with session_scope() as db:
        assert db.execute(select(RawPayload.status, RawPayload.note).where(RawPayload.project_id == pid)).all() == [("received", "")]
    replay(pid)
    replay(pid)
    with session_scope() as db:
        call_id = db.scalars(select(CallLog.id).where(CallLog.project_id == pid)).one()
    assert asked.ids().count(call_id) == 1


def test_a_replay_queues_scoring_as_each_reparse_asked_and_a_stop_leaves_the_rest_as_it_is(client, monkeypatch):
    traces = [OTHER[::-1], TRACE, OTHER, TRACE[::-1]]  # in the order the replay takes their payloads
    unreadable, without, with_score, live = traces
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, export(without, (CARD_SPAN, "", 0)), export(with_score, (CARD_SPAN, "", 0)))
    monkeypatch.setattr(settings, "pii_masking", True)

    def payload_of(db: Session, trace: str) -> RawPayload:
        return db.scalars(select(RawPayload).where(RawPayload.project_id == pid, RawPayload.refs.overlap([trace]))).one()

    with monkeypatch.context() as m:  # ClickHouse is down for a re-parse without --score, then for one with it
        m.setattr(analytics_store, "delete_spans", unreachable)
        for trace, score in ((without, False), (with_score, True)):
            with session_scope() as db:
                payload_of(db, with_score).status = PayloadStatus.STORED if score else PayloadStatus.NOT_STORED
            assert reparse.run(apply=True, score=score, project=pid, status="stored")["failed"] == 1
    for trace in (unreadable, live):
        saved_while_clickhouse_was_down(client, monkeypatch, export(trace, (CHILD, "", 0)))
    with session_scope() as db:
        payload_of(db, unreadable).note = ingest.PUT_BACK + "no time; x"
        for i, trace in enumerate(traces):
            payload_of(db, trace).received_at = utcnow() - timedelta(minutes=20 - i)

    def waiting() -> list[tuple[str, str]]:
        with session_scope() as db:
            rows = [payload_of(db, trace) for trace in traces]
            return [(row.status, row.note) for row in rows]

    def calls() -> dict[str, int]:
        with session_scope() as db:
            return {external: i for external, i in db.execute(select(CallLog.external_id, CallLog.id).where(CallLog.project_id == pid))}

    before, asked, stop, process = waiting(), Asked(), threading.Event(), reparse._process

    def stop_during_the_second(db, row, *args):
        if row.id == payload_of(db, without).id:
            stop.set()
        return process(db, row, *args)

    with monkeypatch.context() as m:
        m.setattr(reparse, "_process", stop_during_the_second)
        with session_scope() as db:
            assert ingest.replay_unstored(db, stop)["stored"] == 2
    assert [status for status, _ in waiting()] == ["stored", "stored", "received", "received"]
    assert waiting()[2:] == before[2:] and ingest.TO_SCORE in before[2][1]
    assert asked.ids() == []  # neither the unreadable note nor the run without --score asked for a model

    with session_scope() as db:
        assert ingest.replay_unstored(db)["stored"] == 2
    assert sorted(asked.ids()) == sorted((calls()[with_score], calls()[live]))


@pytest.mark.parametrize("days", [0, 3], ids=["arrived just now", "arrived days ago"])
def test_a_put_back_note_that_cannot_be_read_counts_from_the_arrival(client, monkeypatch, days):
    new_project(client)
    pid = saved_while_clickhouse_was_down(client, monkeypatch, export(TRACE, (CHILD, "", 0)))
    with session_scope() as db:
        row = db.scalars(select(RawPayload).where(RawPayload.project_id == pid)).one()
        row.note, row.received_at = ingest.PUT_BACK + "no time; x", utcnow() - timedelta(days=days, minutes=10)
    with session_scope() as db:
        ingest.replay_unstored(db)
    with session_scope() as db:
        assert db.scalars(select(RawPayload.status).where(RawPayload.project_id == pid)).one() == ("failed" if days else "stored")


@pytest.mark.parametrize("exports", [1, 2], ids=["one export", "two exports"])
@pytest.mark.parametrize(("trace", "session"), [(CARD_TRACE, ""), (TRACE, PHONE)], ids=["trace id", "session id"])
def test_a_reparse_stores_nothing_of_a_conversation_being_deleted(client, monkeypatch, trace, session, exports):
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, *[export(trace, (CARD_SPAN, "", 0), session=session), export(trace, (LATER, CARD_SPAN, 4), session=session)][:exports])
    monkeypatch.setattr(settings, "pii_masking", True)
    with session_scope() as db:
        call_id = db.scalars(select(CallLog.id).where(CallLog.project_id == pid)).one()
    with after_statement("pg_advisory_xact_lock") as hold:
        deleting = Work(lambda: client.delete(f"/api/v1/calls/{call_id}"))
        deleting.reaches(hold)  # it has its lock and has not committed
        parsing = Work(lambda: reparse.run(apply=True, project=pid))
        parsing.waits_or_ends()
        hold.go.set()
        assert deleting.end().status_code == 200
        assert parsing.end()["failed"] == 0
    with session_scope() as db:
        assert not db.scalars(select(CallLog.id).where(CallLog.project_id == pid)).all()
        assert not db.scalars(select(Span.span_id).where(Span.project_id == pid)).all()
    assert not clickhouse_spans(pid)


def assert_one_conversation_holds(pid: int, spans: int) -> None:
    shown = traced(pid)
    assert [c[5] for c in shown["calls"]] == [spans] and len(shown["spans"]) == len(shown["clickhouse"]) == spans
    with session_scope() as db:
        assert len(set(db.scalars(select(Span.call_log_id).where(Span.project_id == pid)))) == 1


def test_a_batch_that_waits_while_a_session_batch_moves_its_trace_does_not_split_it(client, monkeypatch):
    new_project(client)
    pid = send(client, export(TRACE, (CHILD, "", 0)))
    saved_while_clickhouse_was_down(client, monkeypatch, export(TRACE, (CARD_SPAN, CHILD, 2), session="remask-session"))
    with session_scope() as db:
        db.execute(update(RawPayload).where(RawPayload.project_id == pid, RawPayload.status == "received").values(received_at=utcnow() - timedelta(minutes=10)))
    with engine.connect() as other:
        other.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": f"{pid}:{TRACE}"})
        waiting = Work(lambda: client.post("/v1/traces", json=export(TRACE, (LATER, CHILD, 4))))
        assert waiting.waits_or_ends()  # it has read its spans and waits for its first lock
        with session_scope() as db:
            assert ingest.replay_unstored(db)["stored"] == 1  # the worker moves the trace to the session's conversation
        other.rollback()
        assert waiting.end().status_code == 200
    assert_one_conversation_holds(pid, 3)


def test_a_batch_that_waits_while_a_reparse_merges_its_conversation_away_does_not_split_the_trace(client, monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, export(CARD_TRACE, (CARD_SPAN, "", 0), session="remask-session"))
    monkeypatch.setattr(settings, "pii_masking", True)
    send(client, export(CARD_TRACE, (LATER, CARD_SPAN, 4)))  # no session id: a second conversation, under the masked trace id
    with after_statement("DELETE FROM call_logs") as hold:
        parsing = Work(lambda: reparse.run(apply=True, project=pid))
        parsing.reaches(hold)  # the re-parse moved that trace to the session's conversation and has not committed
        waiting = Work(lambda: client.post("/v1/traces", json=export(CARD_TRACE, (CHILD, CARD_SPAN, 8))))
        assert waiting.waits_or_ends()
        hold.go.set()
        assert waiting.end().status_code == 200
        assert parsing.end()["failed"] == 0
    assert_one_conversation_holds(pid, 3)


@pytest.mark.parametrize("added", ["note", "score"])
def test_a_reparse_moves_what_is_being_added_to_the_conversation_it_removes(client, monkeypatch, added):
    monkeypatch.setattr(settings, "pii_masking", False)
    new_project(client)
    pid = send(client, export(CARD_TRACE, (CARD_SPAN, "", 0)), export(CARD_TRACE, (LATER, CARD_SPAN, 4)))
    monkeypatch.setattr(settings, "pii_masking", True)
    send(client, export(CARD_TRACE, (CHILD, CARD_SPAN, 8), session="remask-session"))
    with session_scope() as db:
        first, second = db.scalars(select(CallLog.id).where(CallLog.project_id == pid).order_by(CallLog.id)).all()
        metric = Metric(project_id=pid, name="Polite", slug="polite")
        db.add(metric)
        db.flush()
        metric_id = metric.id
        later = db.scalars(select(RawPayload).where(RawPayload.project_id == pid).order_by(RawPayload.id)).all()[1]
        later.status = PayloadStatus.NOT_STORED  # left for a run of its own
    assert reparse.run(apply=True, project=pid, status="stored")["failed"] == 0
    # the first is now filed under the masked id, so the next run removes it without renaming it first
    hold = Hold()

    def add():
        with session_scope() as db:
            db.add(SmeNote(project_id=pid, call_log_id=first, reason="late", author="QA") if added == "note"
                   else Score(project_id=pid, call_log_id=first, metric_id=metric_id, metric_name="Polite"))
            db.flush()
            hold.wait()

    writer = Work(add)
    writer.reaches(hold)  # written and not committed
    parsing = Work(lambda: reparse.run(apply=True, project=pid, status="not_stored"))
    assert parsing.waits_or_ends()
    hold.go.set()
    writer.end()
    assert parsing.end()["failed"] == 0
    with session_scope() as db:
        assert db.scalars(select(CallLog.id).where(CallLog.project_id == pid)).all() == [second]
        held = select(SmeNote.call_log_id).where(SmeNote.project_id == pid) if added == "note" else select(Score.call_log_id).where(Score.metric_id == metric_id)
        assert db.scalars(held).all() == [second]
