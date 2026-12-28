# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract for PII masking at intake (Phase 4) and the four-knob policy API, /api/v1/pii-policy.

Everything is driven over HTTP and observed from outside. The oracle: a raw canary is in no database row, no file under
DATA_DIR (gzip opened), no request the judge received and no log record, and its tag [TYPE_<10 hex>] is in what was
stored and what the judge read. All data is synthetic. The judge is a capture server on this machine; no provider is
called."""
import asyncio
import gzip
import inspect
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import textwrap
import threading
import time
import types
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from background import worker  # noqa: F401
from app.services import recording as recording_service
from app import recordings
from app import elevenlabs_import, raw_payloads
from app.config import Settings, settings
from app.db import engine, session_scope
from app.integrations import sarvam
from app.integrations.elevenlabs import ElevenLabsClient
from app.integrations.vapi import VapiClient
from app.main import app
from app.models import ApiKey, CallLog, Project, RawPayload
from app.providers import llm
from app.recordings import RecordingError
from app.routers import el_webhook, sarvam_webhook
from app.security import hash_token, new_token
from conftest import sign_in
from fastapi.testclient import TestClient
from opentelemetry.proto.trace.v1.trace_pb2 import Span as PbSpan
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import select
from test_otel import export, hex_id, json_export, json_span, kvs, span

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
POLICY = "/api/v1/pii-policy"
TAG_KEY = "qa-synthetic-tag-key-0123456789abcdef0123456789abcdef"
ALLOW_EMAIL = "helpdesk@example-shield.test"
ALLOW_PLAN = "Example Shield Plus"
FULL_POLICY = {
    "types": {"LOCATION": "keep"},
    "custom_patterns": [{"name": "LOAN_ID", "type": "LOAN_ID", "pattern": r"LN-\d{6}"}],
    "context_rules": [{"name": "MEMBER_CODE", "type": "MEMBER_CODE", "cues": ["member code"], "value_shape": "alphanumeric"}],
    "allowlist": {"terms": [ALLOW_EMAIL, ALLOW_PLAN], "use_default_orgs": True},
    "key_hints": {"nominee_ref": "NOMINEE_REF", "nickname": "PERSON"},
}
TRANSCRIPT_TYPES = ("EMAIL", "PHONE", "LOAN_ID", "MEMBER_CODE")
JUDGE_REPLY = {"applicable": True, "value": True, "explanation": "ok", "evidence": []}
# the system log gets a row for any write request (method and route only), so it is scanned but not counted
LOG_TABLES = {"activity"}
INGEST_PATHS = ("/api/v1/calls/add", "/observability/v1/observe/", "/observability/v1/vapi/observe/", "/v1/traces")
# these hold or hand out secrets: no API key may use them (permissions.Kind.HUMAN_ADMIN)
SIGNED_IN_PATHS = ("/api/v1/credentials", "/api/v1/integrations/")


def tag(kind: str) -> str:
    return rf"\[{kind}_[0-9a-f]{{10}}\]"


def letters(n: int) -> str:
    return "".join(secrets.choice("bcdfghjklmnpqrstvwz") for _ in range(n))


def digits(n: int) -> str:
    return "".join(secrets.choice("0123456789") for _ in range(n))


_ISSUED: set[str] = set()


def member_code(prefix: str) -> str:
    """A member code no other canary of this run has: a repeat would be found where an earlier test stored it."""
    while (code := f"{prefix}{digits(1)}{letters(1).upper()}{digits(2)}{letters(1).upper()}") in _ISSUED:
        pass
    _ISSUED.add(code)
    return code


class Canaries:
    def __init__(self):
        self.email = f"qa.{letters(8)}@example.test"
        self.phone = "98" + digits(8)
        self.loan = "LN-" + digits(6)
        self.member = member_code("QX")
        self.uncued = member_code("ZT")
        self.nick = "Zorblat" + letters(6)
        self.nominee = "Quillby" + letters(6)

    @property
    def secret(self) -> list[str]:
        return [self.email, self.phone, self.loan, self.member]

    def sentence(self) -> str:
        return f"My email is {self.email} and my phone number is {self.phone}. My loan is {self.loan} and member code {self.member}."

    def turns(self) -> list[dict]:
        said = [
            ("agent", f"Hello, this is the help desk. You can write to {ALLOW_EMAIL} or ask about {ALLOW_PLAN}."),
            ("caller", f"My email is {self.email} and my phone number is {self.phone}. I am calling from Pune."),
            ("caller", f"My loan is {self.loan} and member code {self.member}."),
            ("agent", "Thank you, I have noted all of that and opened a request for you."),
            ("caller", f"The courier label on the parcel said {self.uncued}."),
        ]
        return [{"role": r, "content": c, "start_time": i * 4.0, "end_time": i * 4.0 + 3.0} for i, (r, c) in enumerate(said)]


class Judge(BaseHTTPRequestHandler):
    bodies: list[str] = []

    def do_POST(self):
        Judge.bodies.append(self.rfile.read(int(self.headers.get("content-length") or 0)).decode("utf-8", "replace"))
        out = json.dumps({"id": "qa", "object": "chat.completion", "created": int(time.time()), "model": "qa-judge",
                          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(JUDGE_REPLY)}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def judge_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Judge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module", autouse=True)
def masking_on():
    """Switches masking on for this file only; whatever the rest of the suite runs with is put back."""
    mp = pytest.MonkeyPatch()
    mp.setenv("PIIMASK_TAG_KEY", TAG_KEY)
    mp.delenv("PIIMASK_CONFIG", raising=False)
    for name, value in (("pii_masking", True), ("piimask_tag_key", TAG_KEY), ("otel_score_delay_s", 0.05)):
        if name in Settings.model_fields:
            mp.setattr(settings, name, value)
    yield
    mp.undo()


class Records(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.lines: list[str] = []
        self.setFormatter(logging.Formatter("%(name)s %(message)s"))

    def emit(self, record):
        self.lines.append(self.format(record))


@pytest.fixture(autouse=True)
def logs():
    handler = Records()
    logging.getLogger().addHandler(handler)
    yield handler
    logging.getLogger().removeHandler(handler)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    async def no_audio(*args, **kwargs):
        raise RecordingError("no audio in tests")

    async def no_network(*args, **kwargs):
        raise AssertionError("network")

    monkeypatch.setattr(recordings, "download", no_audio)
    monkeypatch.setattr(recording_service, "_spawn_recording_fetch", lambda call_id: None)
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    monkeypatch.setattr(elevenlabs_import, "_in_flight", set())
    monkeypatch.setattr(ElevenLabsClient, "get_conversation", no_network)
    monkeypatch.setattr(sarvam.netguard, "request", no_network)


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def db_text() -> str:
    rows: list[str] = []
    with engine.connect() as conn:
        for table in sa_inspect(conn).get_table_names():
            rows += [f"{table}: {r[0]}" for r in conn.exec_driver_sql(f'SELECT row_to_json(t)::text FROM "{table}" t')]
    return "\n".join(rows)


def row_counts() -> dict[str, int]:
    with engine.connect() as conn:
        return {t: conn.exec_driver_sql(f'SELECT count(*) FROM "{t}"').scalar_one()
                for t in sa_inspect(conn).get_table_names() if t not in LOG_TABLES}


def data_files() -> list[Path]:
    return [p for p in Path(settings.data_dir).rglob("*") if p.is_file()]


def file_text(path: Path) -> str:
    try:
        raw = path.read_bytes()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
    except FileNotFoundError:
        return ""
    return raw.decode("utf-8", "replace")


def assert_absent(values: list[str], logs: Records, *extra: str):
    places = {"database": db_text(), "judge requests": "\n".join(Judge.bodies), "app log": "\n".join(logs.lines),
              "process output": "\n".join(extra)}
    places |= {f"file {p}": file_text(p) for p in data_files()}
    for value in values:
        found = [name for name, text in places.items() if value.lower() in text.lower()]
        assert not found, f"raw canary {value!r} is in: {found[:5]}"


def until(check, what: str, seconds: float = 30.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if got := check():
            return got
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


class Tenant:
    """A project of its own with an Ingest key, an Admin key and a signed-in admin, the capture judge, one agent and one
    LLM-judge metric. Conversations and traces are sent with the Ingest key."""

    def __init__(self, client: TestClient, judge_url: str):
        self.client, key, admin_key = client, new_token("cb_"), new_token("cb_")
        org = f"PII QA {letters(8)}"
        with session_scope() as db:
            project = Project(name=org, org_id=org, settings={})
            db.add(project)
            db.flush()
            db.add(ApiKey(project_id=project.id, name="pii qa", prefix=key[:7], key_hash=hash_token(key)))
            db.add(ApiKey(project_id=project.id, name="pii qa admin", prefix=admin_key[:7], key_hash=hash_token(admin_key), scope="admin"))
            self.project_id = project.id
        self.key, self.headers = key, {"X-API-Key": key}
        self.admin, self.session = {"X-API-Key": admin_key}, sign_in(None, org)
        self.ok("post", "/api/v1/credentials", json={"provider": "custom_openai", "secret": "qa-not-a-key", "name": "judge",
                                                     "meta": {"base_url": judge_url, "model": "qa-judge"}})
        self.ok("patch", "/api/v1/settings", json={"settings": {"judge_llm": {"provider": "custom_openai"}}})
        self.agent = self.new_agent()
        self.metric = self.ok("post", "/api/v1/metrics", json={"name": "Helped", "type": "llm_judge", "eval_type": "binary",
                                                               "prompt": "Was the caller helped?", "category": "qa",
                                                               "pass_condition": {"op": "==", "value": True}})["id"]

    def request(self, method: str, path: str, **kwargs):
        if path in INGEST_PATHS:
            auth = self.headers
        elif path.startswith(SIGNED_IN_PATHS) or path.endswith("/webhook"):
            auth = self.session
        else:
            auth = self.admin
        kwargs["headers"] = {**auth, **kwargs.pop("headers", {})}
        return self.client.request(method.upper(), path, **kwargs)

    def ok(self, method: str, path: str, **kwargs):
        r = self.request(method, path, **kwargs)
        assert r.status_code in (200, 201), f"{method.upper()} {path} -> {r.status_code} {r.text[:600]}"
        return r.json()

    def new_agent(self, provider: str = "vapi", **config) -> int:
        body = {"name": f"Agent {letters(6)}", "provider": provider, "description": "A help desk agent."}
        if config:
            body["provider_config"] = config
        return self.ok("post", "/api/v1/agents", json=body)["id"]

    def policy(self) -> dict:
        return self.ok("get", POLICY)

    def put(self, policy: dict) -> dict:
        return self.ok("put", POLICY, json=policy)

    def add(self, turns: list[dict], *, external_id: str = "", evaluate: bool = True, **form) -> int:
        data = {"external_id": external_id or f"ext-{uuid.uuid4().hex}", "transcript": json.dumps(turns), "agent_id": str(self.agent),
                "evaluate": str(evaluate).lower()}
        data |= {k: v if isinstance(v, str) else json.dumps(v) for k, v in form.items()}
        return self.ok("post", "/api/v1/calls/add", data=data)["id"]

    def call(self, call_id: int) -> dict:
        return self.ok("get", f"/api/v1/calls/{call_id}")

    def scored(self, call_id: int) -> dict:
        def done():
            call = self.call(call_id)
            return call if call["status"] in ("completed", "failed") and call["scores"] else None

        call = until(done, f"call {call_id} to be scored")
        assert [s["status"] for s in call["scores"] if s["metric_id"] == self.metric] == ["ok"], call["scores"]
        return call

    def calls(self) -> list[CallLog]:
        with session_scope() as db:
            rows = list(db.scalars(select(CallLog).where(CallLog.project_id == self.project_id).order_by(CallLog.id)))
            db.expunge_all()
        return rows

    def by_external(self, external_id: str) -> int:
        def found():
            return [c.id for c in self.calls() if c.external_id == external_id]

        ids = until(found, f"conversation {external_id}")
        assert len(ids) == 1, ids
        return ids[0]


@pytest.fixture()
def tenant(client, judge_url):
    return Tenant(client, judge_url)


@pytest.fixture()
def masked_tenant(tenant):
    tenant.put(FULL_POLICY)
    return tenant


def assert_transcript_masked(tenant: Tenant, call_id: int, c: Canaries, mark: int, logs: Records, types=TRANSCRIPT_TYPES) -> str:
    call = tenant.scored(call_id)
    stored, judged = json.dumps(call["transcript"]), "\n".join(Judge.bodies[mark:])
    assert judged, "the judge got no request"
    for kind in types:
        for where, text in (("stored transcript", stored), ("judge request", judged)):
            assert re.search(tag(kind), text), f"no {kind} tag in the {where}: {text[:800]}"
    assert_absent(c.secret, logs)
    return stored


def test_settings_has_the_masking_switch():
    assert "pii_masking" in Settings.model_fields


def test_get_without_a_saved_policy_shows_the_default(tenant):
    got = tenant.policy()
    assert set(got) == {"version", "policy", "types", "presets", "model"}
    assert got["version"] == 0 and got["policy"].get("preset", "default") == "default"
    by_name = {t["name"]: t for t in got["types"]}
    for name in ("EMAIL", "PHONE", "LOCATION"):
        assert {"name", "group", "description", "action"} <= set(by_name[name])
        assert by_name[name]["action"] == "mask"
    assert {"default", "keep_context", "ids_and_contacts"} <= {p["id"] for p in got["presets"]}
    assert isinstance(got["model"], str) and got["model"]


def test_put_saves_the_policy_and_counts_versions(tenant):
    policy = {**FULL_POLICY, "preset": "default", "types": {"LOCATION": "keep", "EMAIL": {"action": "mask", "min_confidence": 0.5}}}
    first = tenant.put(policy)
    assert set(first) == {"version", "policy", "types", "presets", "model"} and first["version"] == 1
    got = tenant.policy()
    assert got["version"] == 1
    assert got["policy"]["types"]["LOCATION"] == "keep"
    assert got["policy"]["custom_patterns"][0]["pattern"] == r"LN-\d{6}"
    assert got["policy"]["context_rules"][0]["cues"] == ["member code"]
    assert got["policy"]["allowlist"]["terms"] == [ALLOW_EMAIL, ALLOW_PLAN]
    assert got["policy"]["key_hints"] == FULL_POLICY["key_hints"]
    assert {t["name"]: t["action"] for t in got["types"]}["LOCATION"] == "keep"
    assert tenant.put(policy)["version"] == 2


def test_default_policy_masks_email_and_phone(tenant, logs):
    c, mark = Canaries(), len(Judge.bodies)
    call_id = tenant.add(c.turns())
    stored = json.dumps(tenant.scored(call_id)["transcript"])
    judged = "\n".join(Judge.bodies[mark:])
    for kind in ("EMAIL", "PHONE"):
        assert re.search(tag(kind), stored) and re.search(tag(kind), judged)
    assert_absent([c.email, c.phone], logs)


def test_all_four_knobs(masked_tenant, logs):
    c, mark = Canaries(), len(Judge.bodies)
    call_id = masked_tenant.add(c.turns(), metadata={"nominee_ref": c.nominee, "profile": {"nickname": c.nick}},
                                dynamic_variables={"nickname": c.nick})
    stored = assert_transcript_masked(masked_tenant, call_id, c, mark, logs)
    for readable in ("Pune", c.uncued, ALLOW_PLAN):
        assert readable in stored, f"{readable!r} should stay readable"
        assert readable in "\n".join(Judge.bodies[mark:]), f"{readable!r} should reach the judge"
    assert ALLOW_EMAIL not in stored and ALLOW_EMAIL not in "\n".join(Judge.bodies[mark:])
    call = masked_tenant.call(call_id)
    assert re.search(tag("NOMINEE_REF"), call["metadata"]["nominee_ref"])
    assert re.search(tag("PERSON"), call["metadata"]["profile"]["nickname"])
    assert re.search(tag("PERSON"), call["dynamic_variables"]["nickname"])
    assert_absent([c.nick, c.nominee], logs)


def test_the_built_in_field_hints_stay_when_hints_are_added(masked_tenant, logs):
    c = Canaries()
    phone_word, email_word = "Deskline" + letters(6), "Mailbox" + letters(6)
    call_id = masked_tenant.add(c.turns(), evaluate=False, metadata={"phone": phone_word, "email": email_word, "nickname": c.nick})
    meta = masked_tenant.call(call_id)["metadata"]
    assert re.search(tag("PHONE"), meta["phone"]) and re.search(tag("EMAIL"), meta["email"]) and re.search(tag("PERSON"), meta["nickname"])
    assert_absent([phone_word, email_word, c.nick], logs)


def test_a_type_switched_off_stays_readable(tenant):
    tenant.put({"types": {"EMAIL": "keep"}})
    c = Canaries()
    stored = json.dumps(tenant.call(tenant.add(c.turns(), evaluate=False))["transcript"])
    assert c.email in stored and c.phone not in stored


@pytest.mark.parametrize("policy,kept", [
    ({"preset": "default"}, False),
    ({"preset": "keep_context"}, True),
    ({"preset": "ids_and_contacts"}, True),
    ({"preset": "keep_context", "types": {"LOCATION": "mask"}}, False),
], ids=["default", "keep_context", "ids_and_contacts", "types-override-preset"])
def test_presets(tenant, policy, kept):
    tenant.put({**policy, "key_hints": {"home_city": "LOCATION"}})
    c, city = Canaries(), "Velmora" + letters(6)
    call = tenant.call(tenant.add(c.turns(), evaluate=False, metadata={"home_city": city}))
    assert (call["metadata"]["home_city"] == city) is kept, call["metadata"]
    assert c.email not in json.dumps(call)


def test_intake_calls_add(masked_tenant, logs):
    c, mark = Canaries(), len(Judge.bodies)
    call_id = masked_tenant.add(c.turns(), customer_number=c.phone, metadata={"note": c.sentence(), "nickname": c.nick},
                                dynamic_variables={"nominee_ref": c.nominee, "contact": c.email})
    assert_transcript_masked(masked_tenant, call_id, c, mark, logs)
    call = masked_tenant.call(call_id)
    assert re.search(tag("PHONE"), call["customer_number"])
    assert re.search(tag("LOAN_ID"), call["metadata"]["note"])
    assert re.search(tag("NOMINEE_REF"), call["dynamic_variables"]["nominee_ref"])
    assert_absent([c.nick, c.nominee], logs)


def test_intake_observe(masked_tenant, logs):
    c, mark, external = Canaries(), len(Judge.bodies), f"obs-{uuid.uuid4().hex}"
    out = masked_tenant.ok("post", "/observability/v1/observe/", json={
        "call_id": external, "agent": masked_tenant.agent, "transcript_json": c.turns(), "customer_number": c.phone,
        "metadata": {"nickname": c.nick}, "dynamic_variables": {"nominee_ref": c.nominee}})
    assert_transcript_masked(masked_tenant, out["id"], c, mark, logs)
    assert_absent([c.nick, c.nominee], logs)


def otlp_spans(session: str, c: Canaries, extra: dict[str, str]):
    trace, root, chat, tool = hex_id(16), hex_id(8), hex_id(8), hex_id(8)
    said = c.sentence()
    payload = json.dumps({"nickname": c.nick, "note": f"write to {extra['input']}"})
    return [
        (trace, root, "", "support_agent", 0, 2000,
         {"openinference.span.kind": "AGENT", "session.id": session, "app.customer_note": f"reach me at {extra['attribute']}"}),
        (trace, chat, root, "ChatCompletion", 50, 600,
         {"openinference.span.kind": "LLM", "llm.model_name": "gpt-4o-mini", "llm.input_messages.0.message.role": "user",
          "llm.input_messages.0.message.content": said, "llm.output_messages.0.message.role": "assistant",
          "llm.output_messages.0.message.content": "Thank you, I have noted that."}),
        (trace, tool, root, "lookup_member", 700, 300,
         {"openinference.span.kind": "TOOL", "tool.name": "lookup_member", "input.value": payload, "output.value": "found"}),
    ]


@pytest.mark.parametrize("encoding", ["json", "protobuf-gzip"])
def test_intake_otlp(masked_tenant, logs, encoding):
    c, mark, session = Canaries(), len(Judge.bodies), f"otlp-{hex_id(16)}"
    extra = {k: f"{k}.{letters(8)}@example.test" for k in ("attribute", "event", "status", "resource", "input")}
    rows = otlp_spans(session, c, extra)
    event_attrs = {"exception.message": f"could not mail {extra['event']}"}
    status, resource = f"lookup failed for {extra['status']}", {"deployment.owner": f"owner {extra['resource']}"}
    if encoding == "json":
        spans = [json_span(*row) for row in rows]
        spans[2]["status"] = {"code": 2, "message": status}
        spans[2]["events"] = [{"name": "exception", "timeUnixNano": spans[2]["startTimeUnixNano"],
                               "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in event_attrs.items()]}]
        body = json_export(spans)
        body["resourceSpans"][0]["resource"]["attributes"] += [{"key": k, "value": {"stringValue": v}} for k, v in resource.items()]
        content, headers = json.dumps(body).encode(), {"Content-Type": "application/json"}
    else:
        spans = [span(*row, error=status if i == 2 else "") for i, row in enumerate(rows)]
        spans[2].events.append(PbSpan.Event(name="exception", time_unix_nano=spans[2].start_time_unix_nano, attributes=kvs(event_attrs)))
        content = gzip.compress(export(spans, **resource).SerializeToString())
        headers = {"Content-Type": "application/x-protobuf", "Content-Encoding": "gzip"}
    r = masked_tenant.request("post", "/v1/traces", content=content, headers={**headers, "X-Agent-Id": str(masked_tenant.agent)})
    assert r.status_code == 200, r.text
    call_id = masked_tenant.by_external(session)
    assert_transcript_masked(masked_tenant, call_id, c, mark, logs)
    tree = json.dumps(masked_tenant.ok("get", f"/api/v1/calls/{call_id}/spans"))
    assert re.search(tag("PERSON"), tree) and re.search(tag("EMAIL"), tree), tree[:800]
    assert masked_tenant.call(call_id)["agent_id"] == masked_tenant.agent
    assert_absent([c.nick, *extra.values()], logs)


def vapi_messages(c: Canaries) -> list[dict]:
    return [{"role": "bot" if t["role"] == "agent" else "user", "message": t["content"], "secondsFromStart": t["start_time"],
             "duration": 3000} for t in c.turns()]


def test_intake_vapi_report(masked_tenant, logs):
    c, mark, external = Canaries(), len(Judge.bodies), str(uuid.uuid4())
    out = masked_tenant.ok("post", "/observability/v1/vapi/observe/", params={"agent_id": str(masked_tenant.agent)}, json={
        "message": {"type": "end-of-call-report", "endedReason": "customer-ended-call",
                    "call": {"id": external, "customer": {"number": c.phone}},
                    "artifact": {"messages": vapi_messages(c)}}})
    assert_transcript_masked(masked_tenant, out["id"], c, mark, logs)


def test_intake_elevenlabs_webhook(masked_tenant, logs):
    c, mark, external = Canaries(), len(Judge.bodies), f"el-{uuid.uuid4().hex}"
    platform_agent, signing = f"agent_{uuid.uuid4().hex}", "wsec_" + secrets.token_hex(20)
    masked_tenant.new_agent("elevenlabs", agent_id=platform_agent)
    hook = masked_tenant.ok("get", "/api/v1/integrations/elevenlabs-webhook")
    masked_tenant.ok("put", "/api/v1/integrations/elevenlabs-webhook/secret", json={"secret": signing})
    body = json.dumps({"type": "post_call_transcription", "event_timestamp": int(time.time()), "data": {
        "conversation_id": external, "agent_id": platform_agent, "status": "done", "has_audio": False,
        "metadata": {"call_duration_secs": 20, "start_time_unix_secs": 1765000000, "phone_call": {"external_number": c.phone}},
        "conversation_initiation_client_data": {"dynamic_variables": {"nickname": c.nick}},
        "transcript": [{"role": "agent" if t["role"] == "agent" else "user", "message": t["content"],
                        "time_in_call_secs": t["start_time"]} for t in c.turns()]}}).encode()
    r = masked_tenant.client.post(hook["path"], content=body, headers={"content-type": "application/json",
                                                                       "ElevenLabs-Signature": el_webhook.sign(signing, body)})
    assert r.status_code == 201, r.text
    assert_transcript_masked(masked_tenant, masked_tenant.by_external(external), c, mark, logs)
    assert_absent([c.nick], logs)


def test_intake_sarvam_webhook(masked_tenant, logs):
    c, mark, external = Canaries(), len(Judge.bodies), f"sv-{uuid.uuid4().hex}"
    app_id, signing = f"app-{uuid.uuid4().hex}", "whsec_" + secrets.token_hex(20)
    masked_tenant.new_agent("sarvam", app_id=app_id)
    hook = masked_tenant.ok("get", "/api/v1/integrations/sarvam-webhook")
    masked_tenant.ok("put", "/api/v1/integrations/sarvam-webhook/secret", json={"secret": signing})
    body = json.dumps({"app_id": app_id, "app_version": 1, "deployment_id": "dep-1", "interaction_id": external,
                       "user_phone_number": c.phone, "agent_phone_number": "+15550199", "duration": 20.0,
                       "final_agent_variables": {"nickname": c.nick}, "output_agent_variables": {},
                       "start_datetime": "2026-12-01T10:00:00Z", "end_datetime": "2026-12-01T10:00:20Z", "metadata": {},
                       "interaction_transcript": [{"role": "agent" if t["role"] == "agent" else "user", "en_text": t["content"],
                                                   "indic_text": None} for t in c.turns()]}).encode()
    r = masked_tenant.client.post(hook["path"], content=body,
                                  headers={"content-type": "application/json", **sarvam_webhook.sign(signing, body)})
    assert r.status_code == 200, r.text
    assert_transcript_masked(masked_tenant, masked_tenant.by_external(external), c, mark, logs)
    assert_absent([c.nick], logs)


def test_intake_bolna_webhook(masked_tenant, logs):
    c, mark, external = Canaries(), len(Judge.bodies), f"bolna-{uuid.uuid4().hex}"
    agent = masked_tenant.new_agent("bolna", agent_id="bolna-qa")
    token = masked_tenant.ok("get", f"/api/v1/agents/{agent}/webhook")["token"]
    said = "\n".join(f"{'assistant' if t['role'] == 'agent' else 'user'}: {t['content']}" for t in c.turns())
    r = masked_tenant.client.post(f"/api/v1/hooks/bolna/{token}", json={
        "id": external, "agent_id": "bolna-qa", "status": "completed", "conversation_duration": 20.0, "transcript": said,
        "user_number": c.phone, "context_details": {"recipient_data": {"nickname": c.nick}}})
    assert r.status_code == 200 and r.json()["stored"] is True, r.text
    assert_transcript_masked(masked_tenant, r.json()["id"], c, mark, logs)
    assert_absent([c.nick], logs)


def test_intake_provider_sync(masked_tenant, logs, monkeypatch):
    c, mark, external, assistant = Canaries(), len(Judge.bodies), str(uuid.uuid4()), str(uuid.uuid4())
    masked_tenant.ok("post", "/api/v1/credentials", json={"provider": "vapi", "secret": "e2e-qa-vapi"})
    agent = masked_tenant.new_agent("vapi", assistant_id=assistant)

    async def list_calls(self, *args, **kwargs):
        return [{"id": external, "status": "ended", "assistantId": assistant, "customer": {"number": c.phone},
                 "startedAt": "2026-12-01T10:00:00Z", "endedAt": "2026-12-01T10:00:20Z", "artifact": {"messages": vapi_messages(c)}}]

    monkeypatch.setattr(VapiClient, "list_calls", list_calls)
    out = masked_tenant.ok("post", "/api/v1/calls/sync", json={"agent_id": agent})
    assert out["imported"] == 1, out
    assert_transcript_masked(masked_tenant, out["ids"][0], c, mark, logs)


def test_intake_transcribed_audio(masked_tenant, logs, monkeypatch):
    c, mark = Canaries(), len(Judge.bodies)
    masked_tenant.ok("post", "/api/v1/credentials", json={"provider": "elevenlabs", "secret": "e2e-qa-scribe"})

    async def mono(*args, **kwargs):
        return c.turns()

    async def stereo(*args, **kwargs):
        return c.turns(), 0, "detected"

    monkeypatch.setattr(recording_service, "speech_to_text", mono)
    monkeypatch.setattr(recording_service, "speech_to_text_stereo", stereo)
    audio = (ROOT / "tests" / "fixtures" / "two_speaker_call.mp3").read_bytes()
    call_id = masked_tenant.ok("post", "/api/v1/calls/add", files={"file": ("call.mp3", audio, "audio/mpeg")},
                               data={"external_id": f"stt-{uuid.uuid4().hex}", "agent_id": str(masked_tenant.agent)})["id"]
    until(lambda: masked_tenant.call(call_id)["transcript"], "the transcription")
    assert_transcript_masked(masked_tenant, call_id, c, mark, logs)


def test_intake_expert_note_and_feedback_comment(masked_tenant, logs):
    c = Canaries()
    call_id = masked_tenant.add([{"role": "caller", "content": "Block my card."}, {"role": "agent", "content": "Done."}])
    masked_tenant.scored(call_id)
    masked_tenant.ok("post", f"/api/v1/calls/{call_id}/sme", json={"reason": f"Wrong account. {c.sentence()}"})
    note = json.dumps(masked_tenant.ok("get", f"/api/v1/calls/{call_id}/sme"))
    fed = json.dumps(masked_tenant.ok("post", "/api/v1/feedback", json={"metric_id": masked_tenant.metric, "call_log_id": call_id,
                                                                        "agrees": False, "comment": f"Not helped. {c.sentence()}"}))
    for kind in TRANSCRIPT_TYPES:
        assert re.search(tag(kind), note), f"no {kind} tag in the saved note: {note[:600]}"
        assert re.search(tag(kind), fed), f"no {kind} tag in the saved comment: {fed[:600]}"
    assert_absent(c.secret, logs)


def test_the_same_external_id_twice_is_one_conversation(masked_tenant, logs):
    c, external = Canaries(), f"dup-{uuid.uuid4().hex}"
    first = masked_tenant.add(c.turns(), external_id=external)
    before = masked_tenant.scored(first)["transcript"]
    assert masked_tenant.add(c.turns(), external_id=external) == first
    assert [x.external_id for x in masked_tenant.calls()] == [external]
    assert masked_tenant.scored(first)["transcript"] == before
    assert_absent(c.secret, logs)


def test_a_session_over_two_batches_is_one_conversation_with_stable_tags(masked_tenant, logs):
    c, session = Canaries(), f"two-{hex_id(16)}"
    for n, at in enumerate((0, 10_000)):
        said = f"{'First' if n == 0 else 'Second'} time: {c.sentence()}"
        row = span(hex_id(16), hex_id(8), "", "ChatCompletion", at, 600, {
            "openinference.span.kind": "LLM", "session.id": session, "llm.input_messages.0.message.role": "user",
            "llm.input_messages.0.message.content": said, "llm.output_messages.0.message.role": "assistant",
            "llm.output_messages.0.message.content": f"Noted number {n}."})
        r = masked_tenant.request("post", "/v1/traces", content=export([row]).SerializeToString(),
                                  headers={"Content-Type": "application/x-protobuf"})
        assert r.status_code == 200, r.text
    call_id = masked_tenant.by_external(session)
    callers = [t["content"] for t in masked_tenant.scored(call_id)["transcript"] if t["role"] == "caller"]
    assert len(callers) == 2 and callers[0].startswith("First") and callers[1].startswith("Second"), callers
    for kind in TRANSCRIPT_TYPES:
        first, second = re.findall(tag(kind), callers[0]), re.findall(tag(kind), callers[1])
        assert first and first == second, (kind, callers)
    assert_absent(c.secret, logs)


def test_agent_start_time_and_duration_are_kept(masked_tenant):
    c = Canaries()
    call = masked_tenant.call(masked_tenant.add(c.turns(), evaluate=False, started_at="2026-12-01T10:15:00+00:00", duration_s="73.5"))
    assert call["agent_id"] == masked_tenant.agent and call["duration_s"] == 73.5
    assert call["call_started_at"].startswith("2026-12-01T10:15:00")
    assert [t["start_time"] for t in call["transcript"]] == [t["start_time"] for t in c.turns()]
    assert c.email not in json.dumps(call)


def test_deleting_a_conversation_removes_its_saved_original(masked_tenant, logs):
    c, before = Canaries(), set(data_files())
    call_id = masked_tenant.ok("post", "/observability/v1/observe/", json={
        "call_id": f"del-{uuid.uuid4().hex}", "agent": masked_tenant.agent, "transcript_json": c.turns()})["id"]
    masked_tenant.scored(call_id)

    def saved() -> list[RawPayload]:
        with session_scope() as db:
            rows = list(db.scalars(select(RawPayload).where(RawPayload.project_id == masked_tenant.project_id, RawPayload.uri != "")))
            db.expunge_all()
        return rows

    rows = saved()
    assert len(rows) == 1, "the delivery has no saved original"
    raw_payloads.load(rows[0])
    new = [p for p in set(data_files()) - before if p.suffix == ".gz"]
    assert new, "no saved original on disk"
    assert_absent(c.secret, logs)
    masked_tenant.ok("delete", f"/api/v1/calls/{call_id}")
    until(lambda: not any(p.exists() for p in new), "the saved original to be removed", 10)
    with pytest.raises(FileNotFoundError):
        raw_payloads.load(rows[0])


def bad(body: dict, marker: str) -> dict:
    """The invalid body plus a harmless field carrying the marker, so an answer that echoes its input shows."""
    return {"allowlist": {"terms": [marker]}, **body}


def pattern(value: str, kind: str = "QA_CODE", **more) -> dict:
    return {"custom_patterns": [{"name": "qa", "type": kind, "pattern": value, **more}]}


INVALID = {
    "nested-quantifier": lambda m: bad(pattern(m + r"(a+)+$"), m),
    "huge-repeat": lambda m: bad(pattern(m + r"\d{100000000}"), m),
    "unclosed-group": lambda m: bad(pattern(m + "(["), m),
    "backreference": lambda m: bad(pattern(m + r"(a)\1"), m),
    "lowercase-custom-type": lambda m: bad(pattern(m, "loan_ref"), m),
    "type-with-space": lambda m: bad(pattern(m, "LOAN ID"), m),
    "unknown-type": lambda m: bad({"types": {"NOPE": "mask"}}, m),
    "action-hide": lambda m: bad({"types": {"EMAIL": "hide"}}, m),
    "unknown-preset": lambda m: bad({"preset": "everything_off"}, m),
    "unknown-key": lambda m: bad({"surprise": m}, m),
    "detectors": lambda m: bad({"detectors": []}, m),
    "skip_keys": lambda m: bad({"skip_keys": ["email"]}, m),
    "only_keys": lambda m: bad({"only_keys": ["note"]}, m),
    "tag_style": lambda m: bad({"tag_style": "plain"}, m),
    "tag_format": lambda m: bad({"tag_format": "{type}"}, m),
    "scope": lambda m: bad({"scope": m}, m),
    "key-hint-bad-key": lambda m: bad({"key_hints": {"bad key!": "PERSON"}}, m),
    "key-hint-long-key": lambda m: bad({"key_hints": {"k" * 65: "PERSON"}}, m),
    "key-hint-lowercase-type": lambda m: bad({"key_hints": {"loan": "loan_ref"}}, m),
    "types-is-a-list": lambda m: bad({"types": [m]}, m),
    "key-hints-is-a-list": lambda m: bad({"key_hints": [m]}, m),
    "patterns-is-an-object": lambda m: bad({"custom_patterns": {"name": m}}, m),
    "too-many-patterns": lambda m: bad({"custom_patterns": [{"name": f"p{i}", "type": "QA_CODE", "pattern": m} for i in range(51)]}, m),
    "too-many-context-rules": lambda m: bad({"context_rules": [{"name": f"r{i}", "type": "QA_CODE", "cues": [m], "value_shape": "digits"}
                                                               for i in range(51)]}, m),
    "bad-value-shape": lambda m: bad({"context_rules": [{"name": "r", "type": "QA_CODE", "cues": [m], "value_shape": "anything"}]}, m),
    "allowlist-is-a-list": lambda m: {"allowlist": [m]},
    "body-is-a-list": lambda m: [m],
    "body-is-a-string": lambda m: m,
}


@pytest.mark.parametrize("case", list(INVALID))
def test_an_invalid_policy_is_refused_without_echo_and_changes_nothing(masked_tenant, logs, case):
    marker = "Echo" + letters(10)
    before = masked_tenant.policy()
    for method, path, body in (("put", POLICY, INVALID[case](marker)),
                               ("post", f"{POLICY}/preview", {"policy": INVALID[case](marker), "sample": f"sample {marker}"})):
        started = time.monotonic()
        r = masked_tenant.request(method, path, json=body)
        assert time.monotonic() - started < 2.0, "validation must answer within 2 s"
        assert r.status_code == 422, f"{method} {case}: {r.status_code} {r.text[:400]}"
        assert marker.lower() not in r.text.lower(), f"the 422 echoes its input: {r.text[:400]}"
        assert '"input"' not in r.text
    assert masked_tenant.policy() == before
    assert_absent([marker], logs)


def test_preview_masks_an_unsaved_draft_and_writes_nothing(tenant, logs):
    c = Canaries()
    before, counts, files = tenant.policy(), row_counts(), set(data_files())
    samples = [c.sentence(), c.turns(), {"resourceSpans": [{"note": c.sentence(), "nickname": c.nick}]}]
    for sample in samples:
        out = tenant.ok("post", f"{POLICY}/preview", json={"policy": FULL_POLICY, "sample": sample})
        assert set(out) == {"masked", "entities", "quarantined", "reason"}
        assert out["quarantined"] is False and type(out["masked"]) is type(sample)
        shown = json.dumps(out)
        for kind in TRANSCRIPT_TYPES:
            assert re.search(tag(kind), json.dumps(out["masked"])), (kind, shown[:600])
        assert not [v for v in c.secret if v in shown], shown[:600]
        assert out["entities"] and all({"type", "tag", "path"} <= set(e) and re.fullmatch(tag(e["type"]), e["tag"]) for e in out["entities"])
        assert set(TRANSCRIPT_TYPES) <= {e["type"] for e in out["entities"]}
    assert tenant.policy() == before
    assert row_counts() == counts
    assert set(data_files()) == files
    assert_absent([*c.secret, c.nick], logs)
    stored = json.dumps(tenant.call(tenant.add(c.turns(), evaluate=False))["transcript"])
    assert c.loan in stored, "a previewed draft must not take effect"


def test_preview_refuses_a_sample_over_100_kb(tenant, logs):
    c = Canaries()
    r = tenant.request("post", f"{POLICY}/preview", json={"policy": {}, "sample": f"{c.email} " + "x" * 101_000})
    assert r.status_code == 413, r.text[:400]
    assert c.email not in r.text
    assert_absent([c.email], logs)


def test_a_policy_change_applies_at_once_and_leaves_earlier_rows(tenant):
    tenant.put(FULL_POLICY)
    c = Canaries()

    def stored() -> tuple[int, str]:
        call_id = tenant.add(c.turns(), evaluate=False)
        return call_id, json.dumps(tenant.call(call_id)["transcript"])

    first_id, first = stored()
    assert c.loan not in first
    tenant.put({**FULL_POLICY, "custom_patterns": []})
    second_id, second = stored()
    assert c.loan in second
    tenant.put(FULL_POLICY)
    assert c.loan not in stored()[1]
    assert json.dumps(tenant.call(first_id)["transcript"]) == first
    assert json.dumps(tenant.call(second_id)["transcript"]) == second


def test_one_projects_policy_never_reaches_another(client, judge_url):
    a, b = Tenant(client, judge_url), Tenant(client, judge_url)
    default = b.policy()
    a.put(FULL_POLICY)
    a.put({**FULL_POLICY, "types": {"EMAIL": "keep"}})
    assert b.policy() == default
    spoofed = b.ok("get", POLICY, headers={"X-Project-Id": str(a.project_id)})
    assert spoofed == default
    a_before = a.policy()
    b.request("put", POLICY, json={"types": {"PHONE": "keep"}}, headers={"X-Project-Id": str(a.project_id)})
    b.ok("post", f"{POLICY}/preview", json={"policy": {"types": {"PHONE": "keep"}}, "sample": "nothing here"})
    assert a.policy() == a_before
    c = Canaries()
    b.put({})
    stored = json.dumps(b.call(b.add(c.turns(), evaluate=False))["transcript"])
    assert c.loan in stored and c.email not in stored and c.phone not in stored


def test_interleaved_ingests_each_follow_their_own_policy(client, judge_url, logs):
    a, b = Tenant(client, judge_url), Tenant(client, judge_url)
    a.put(FULL_POLICY)
    work = [(a, Canaries()) if i % 2 == 0 else (b, Canaries()) for i in range(40)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        ids = list(pool.map(lambda w: w[0].add(w[1].turns(), evaluate=False), work))
    for (tenant, c), call_id in zip(work, ids):
        stored = json.dumps(tenant.call(call_id)["transcript"])
        assert c.email not in stored and c.phone not in stored
        assert (c.loan in stored) is (tenant is b), stored
    assert_absent([v for tenant, c in work for v in ([c.email, c.phone, c.loan] if tenant is a else [c.email, c.phone])], logs)


def test_only_an_admin_or_an_admin_key_may_change_or_preview(client, tenant):
    org = f"PII roles {letters(8)}"
    admin, viewer = sign_in(None, org, role="admin"), sign_in(None, org, role="viewer")
    assert client.put(POLICY, json={}, headers=admin).status_code == 200
    assert client.get(POLICY, headers=viewer).status_code == 200
    assert client.put(POLICY, json={}, headers=viewer).status_code == 403
    assert client.post(f"{POLICY}/preview", json={"policy": {}, "sample": "x"}, headers=viewer).status_code == 403
    assert client.put(POLICY, json={}, headers=tenant.headers).status_code == 403
    assert client.post(f"{POLICY}/preview", json={"policy": {}, "sample": "x"}, headers=tenant.headers).status_code == 403
    assert tenant.policy()["version"] == 0
    assert client.get(POLICY).status_code == 401
    assert client.put(POLICY, json={}).status_code == 401
    assert client.get(POLICY, headers=admin).json()["version"] == 1


def run_python(script: str, tmp_path: Path, env: dict[str, str | None], *args: str) -> subprocess.CompletedProcess[str]:
    path = tmp_path / f"run_{letters(6)}.py"
    path.write_text(textwrap.dedent(script), encoding="utf-8")
    return subprocess.run([sys.executable, str(path), *args], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                          env={k: v for k, v in {**os.environ, "PYTHONPATH": str(BACKEND), **env}.items() if v is not None})


FRESH_SERVER = """
    import json, sys, time
    from app.main import app
    from fastapi.testclient import TestClient
    key, agent, turns = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    with TestClient(app, raise_server_exceptions=False) as c:
        h = {"X-API-Key": key}
        added = c.post("/api/v1/calls/add", headers=h, data={"external_id": "boot-add", "agent_id": agent, "transcript": json.dumps(turns)})
        seen = c.post("/observability/v1/observe/", headers=h, json={"call_id": "boot-observe", "agent": int(agent), "transcript_json": turns})
        time.sleep(3)
    print("RESULT", added.status_code, seen.status_code)
"""


def test_a_working_fresh_server_masks_what_it_is_sent(masked_tenant, logs, tmp_path):
    c = Canaries()
    env = {"PII_MASKING": "true", "PIIMASK_TAG_KEY": TAG_KEY, "DATABASE_URL": settings.database_url, "DATA_DIR": str(settings.data_dir)}
    run = run_python(FRESH_SERVER, tmp_path, env, masked_tenant.key, str(masked_tenant.agent), json.dumps(c.turns()))
    assert "RESULT" in run.stdout, run.stderr[-2000:]
    assert len(masked_tenant.calls()) == 2
    assert_absent(c.secret, logs, run.stdout, run.stderr)


def test_a_broken_masker_config_stores_nothing(masked_tenant, logs, tmp_path):
    c, mark, files = Canaries(), len(Judge.bodies), set(data_files())
    env = {"PII_MASKING": "true", "PIIMASK_TAG_KEY": TAG_KEY, "DATABASE_URL": settings.database_url, "DATA_DIR": str(settings.data_dir),
           "PIIMASK_CONFIG": str(tmp_path / "no-such-model" / "piimask.json")}
    run = run_python(FRESH_SERVER, tmp_path, env, masked_tenant.key, str(masked_tenant.agent), json.dumps(c.turns()))
    if "RESULT" not in run.stdout:
        assert any(word in run.stderr.lower() for word in ("piimask", "pii_masking", "piimask_config")), run.stderr[-2000:]
    assert masked_tenant.calls() == []
    assert not [p for p in set(data_files()) - files if "raw" in p.relative_to(settings.data_dir).parts]
    assert len(Judge.bodies) == mark
    assert_absent(c.secret, logs, run.stdout, run.stderr)


HARDENED = {"production": {"CF_ACCESS_TEAM_DOMAIN": "qa.cloudflareaccess.com", "CF_ACCESS_AUD": "qa-audience"},
            "selfhost": {"ALLOW_CUSTOM_CODE": "false"}}


def hardened_env(tmp_path: Path, mode: str, **changes: str) -> dict[str, str]:
    from cryptography.fernet import Fernet

    return {"ENV": mode, "VAULT_KEY": Fernet.generate_key().decode(), "APP_URL": "https://vb.internal",
            "CORS_ORIGINS": "https://vb.internal", "SANDBOX_URL": "", "DATA_DIR": str(tmp_path / "data"),
            "RECORDINGS_BUCKET": "", "PII_MASKING": "true", "PIIMASK_TAG_KEY": TAG_KEY, **HARDENED[mode], **changes}


@pytest.mark.parametrize("mode", list(HARDENED))
def test_a_hardened_server_boots_with_masking_configured(tmp_path, mode):
    run = run_python("import app.main", tmp_path, hardened_env(tmp_path, mode))
    assert run.returncode == 0, run.stderr[-2000:]


@pytest.mark.parametrize("name,value", [("PII_MASKING", "false"), ("PIIMASK_TAG_KEY", "")], ids=["masking-off", "no-tag-key"])
def test_a_production_server_refuses_to_boot_without_masking(tmp_path, name, value):
    run = run_python("import app.main", tmp_path, hardened_env(tmp_path, "production", **{name: value}))
    assert run.returncode != 0, f"ENV=production booted with {name}={value!r}"
    assert name in run.stderr, run.stderr[-2000:]
    assert not (tmp_path / "data" / "piimask.key").exists()


SELFHOST_SERVER = """
    import json, sys
    from app.main import app
    from fastapi.testclient import TestClient
    key, agent, turns, external_id = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4]
    with TestClient(app, raise_server_exceptions=False) as c:
        added = c.post("/api/v1/calls/add", headers={"X-API-Key": key},
                       data={"external_id": external_id, "agent_id": agent, "transcript": json.dumps(turns), "evaluate": "false"})
    print("RESULT", added.status_code)
    assert added.status_code in (200, 201), added.text[:600]
"""


def test_a_selfhost_server_boots_with_default_masking_and_persists_tag_key(masked_tenant, logs, tmp_path):
    from cryptography.fernet import Fernet

    c = Canaries()
    env = {"ENV": "selfhost", "APP_URL": "http://localhost:8080", "CORS_ORIGINS": "http://localhost:8080",
           "ALLOW_CUSTOM_CODE": "false", "VAULT_KEY": Fernet.generate_key().decode(), "SANDBOX_URL": "", "RECORDINGS_BUCKET": "",
           "PIIMASK_TAG_KEY": "", "PIIMASK_TAG_KEY_FILE": "", "PIIMASK_CONFIG": "", "PII_MASKING": None,
           "DATABASE_URL": settings.database_url, "DATA_DIR": str(tmp_path / "data")}
    key_path = tmp_path / "data" / "piimask.key"
    runs, keys = [], []
    for external_id in ("selfhost-boot-1", "selfhost-boot-2"):
        run = run_python(SELFHOST_SERVER, tmp_path, env, masked_tenant.key, str(masked_tenant.agent), json.dumps(c.turns()), external_id)
        assert run.returncode == 0 and "RESULT" in run.stdout, run.stderr[-2000:]
        assert key_path.is_file() and key_path.read_text(), "no tag key was generated"
        assert (key_path.stat().st_mode & 0o777) == 0o600
        runs.append(run)
        keys.append(key_path.read_text())
    assert keys[0] == keys[1], "the tag key changed across a restart"
    stored = [json.dumps(masked_tenant.call(masked_tenant.by_external(e))["transcript"]) for e in ("selfhost-boot-1", "selfhost-boot-2")]
    for kind in TRANSCRIPT_TYPES:
        first, second = (set(re.findall(tag(kind), text)) for text in stored)
        assert first and second, (kind, stored)
        assert first == second, f"{kind} tags changed across a restart"
    assert_absent(c.secret, logs, *(out for run in runs for out in (run.stdout, run.stderr)))


@pytest.mark.parametrize("name", ["chat", "chat_turn", "chat_json", "chat_json_with_schema"])
def test_every_model_door_requires_a_data_class(name):
    door = getattr(llm, name)
    cfg = llm.LLMConfig(provider="mock", model="mock", api_key="not-a-key")
    args = (cfg, [{"role": "user", "content": "hello"}], *([{}] if name == "chat_json_with_schema" else []))

    async def call():
        out = door(*args)
        if inspect.isawaitable(out):
            await out

    assert isinstance(door, types.FunctionType)
    with pytest.raises(TypeError, match="data_class"):
        asyncio.run(call())
