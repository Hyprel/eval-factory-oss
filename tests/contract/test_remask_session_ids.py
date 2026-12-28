# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Turning masking on does not cost a conversation its notes when masking replaces its session id (a phone number): the
conversation used to be removed as "merged" into one made under the stand-in. Every id is fixed and synthetic."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from app import recording_store
from app.config import settings
from app.connectors.otlp import OtlpJson
from app.db import engine, session_scope
from app.routers import otel
from app.security import hash_token
from app.services import pull
from hyprel_ingest.sdk import OtlpTraces
from sqlalchemy import text
from test_b2_1_support import Proxy, Tenant, client, stores  # noqa: F401 - fixtures
from test_b2_3_intake_and_custom_contract import conversations_of, pg, tenant, traces, vapi_stored  # noqa: F401 - helpers and fixtures
from test_b2_3_plugins_contract import otlp, protobuf_of, vapi_messages
from test_b2_5_support import through
from test_remask_spans_contract import (
    EARLIER,
    LATER,
    NUMBER_SESSION,
    OTHER_PLAIN_SPAN,
    OTHER_PLAIN_TRACE,
    PLAIN_SPAN,
    PLAIN_TRACE,
    ROOT,
    assert_holds,
    cited,
    delete_the_only_conversation,
    evaluations,
    given,
    issue_of,
    mask_on,
    metric_of,
    noted,
    notes_of,
    orphans,
    payload_statuses,
    postgres,
    refusing,
    replayed,
    reparsed,
    scored,
    the_one_left,
    tool,
    wait_in_the_past,
)

SESSIONS = [NUMBER_SESSION, "+919876501234", "qa.person@example.test"]


def export(trace: str, session: str, span_id: str = PLAIN_SPAN, name: str = "lookup_order") -> bytes:
    return otlp([tool(trace, span_id, "", name, 1, session, f"{name}-in", f"{name}-out")])


FIRST = export(PLAIN_TRACE, NUMBER_SESSION)
NEW_TRACE = export(OTHER_PLAIN_TRACE, NUMBER_SESSION, OTHER_PLAIN_SPAN, "cancel_order")


def annotated(tenant: Tenant, body: bytes = FIRST) -> tuple[int, list[tuple[str, int, int]]]:
    """The export stored unmasked, then a note, a score, a label and an issue link."""
    traces(tenant, body)
    call_id = the_one_left(tenant)
    made = [("first", metric_of(tenant, "Helpful"), issue_of(tenant, "rude"))]
    given(tenant, call_id, *made[0])
    return call_id, made


def assert_renamed(tenant: Tenant, made: list[tuple[str, int, int]], spans: int, session: str = NUMBER_SESSION) -> None:
    call_id = the_one_left(tenant)
    [(_, _, external_id)] = conversations_of(tenant)
    assert session not in external_id
    assert len(tenant.client.get(f"/api/v1/calls/{call_id}/spans", headers=tenant.headers).json()["spans"]) == spans
    assert_holds(tenant, call_id, ["first"], made)
    assert not orphans(tenant)


@pytest.mark.parametrize("session", SESSIONS)
@pytest.mark.parametrize(("again", "spans"), [("same", 1), ("new_trace", 2)])
def test_an_export_after_masking_keeps_what_was_given_to_the_conversation(tenant, monkeypatch, session, again, spans):
    _, made = annotated(tenant, export(PLAIN_TRACE, session))
    mask_on(monkeypatch)
    later = export(PLAIN_TRACE, session) if again == "same" else export(OTHER_PLAIN_TRACE, session, OTHER_PLAIN_SPAN, "cancel_order")
    traces(tenant, later)
    assert_renamed(tenant, made, spans, session)


def test_a_protobuf_export_after_masking_keeps_the_notes(client, tenant, monkeypatch):
    _, made = annotated(tenant)
    mask_on(monkeypatch)
    answer = client.post("/v1/traces", content=protobuf_of(FIRST), headers={**tenant.headers, "Content-Type": "application/x-protobuf"})
    assert answer.status_code == 200, answer.text
    assert_renamed(tenant, made, 1)


def test_a_reparse_of_a_plain_trace_id_keeps_what_was_given(tenant, monkeypatch):
    _, made = annotated(tenant)
    mask_on(monkeypatch)
    reparsed(tenant)
    assert_renamed(tenant, made, 1)


def test_a_conversation_already_under_the_new_id_becomes_one_with_the_old(tenant, monkeypatch):
    mask_on(monkeypatch)
    traces(tenant, NEW_TRACE)
    second = the_one_left(tenant)
    noted(tenant, second, "second")
    monkeypatch.setattr(settings, "pii_masking", False)
    traces(tenant, FIRST)
    [first] = [c[0] for c in conversations_of(tenant) if c[0] != second]
    noted(tenant, first, "first")
    mask_on(monkeypatch)
    traces(tenant, FIRST)
    assert notes_of(tenant, the_one_left(tenant)) == ["note-first", "note-second"]
    assert not orphans(tenant)


def test_deleting_the_renamed_conversation_finds_the_payload_saved_before_masking(tenant, monkeypatch):
    traces(tenant, FIRST)
    mask_on(monkeypatch)
    traces(tenant, NEW_TRACE)
    delete_the_only_conversation(tenant)
    assert set(payload_statuses(tenant)) <= {"deleted"}, payload_statuses(tenant)


def test_a_conversation_deleted_under_the_old_id_does_not_come_back(tenant, monkeypatch):
    traces(tenant, FIRST)
    delete_the_only_conversation(tenant)
    mask_on(monkeypatch)
    traces(tenant, FIRST)
    traces(tenant, NEW_TRACE)
    assert not conversations_of(tenant)


def test_two_phone_sessions_stay_two_and_another_projects_is_untouched(client, tenant, monkeypatch):
    other_session = "9876501235"
    other = Tenant(client)
    traces(other, FIRST)
    traces(tenant, FIRST)
    traces(tenant, export(OTHER_PLAIN_TRACE, other_session, OTHER_PLAIN_SPAN))
    mask_on(monkeypatch)
    traces(tenant, FIRST)
    traces(tenant, export(OTHER_PLAIN_TRACE, other_session, OTHER_PLAIN_SPAN))
    ids = [c[2] for c in conversations_of(tenant)]
    assert len(set(ids)) == 2 and not {NUMBER_SESSION, other_session} & set(ids), ids
    assert [c[2] for c in conversations_of(other)] == [NUMBER_SESSION]


def test_an_ingest_key_does_not_rename_what_it_may_not_send_again(tenant, monkeypatch):
    traces(tenant, FIRST)
    call_id = the_one_left(tenant)
    pg("UPDATE call_logs SET intake = false WHERE id = :i", i=call_id)
    pg("UPDATE api_keys SET scope = 'ingest' WHERE key_hash = :h", h=hash_token(tenant.headers["X-API-Key"]))
    mask_on(monkeypatch)
    traces(tenant, NEW_TRACE)
    assert (call_id, "otel", NUMBER_SESSION) in conversations_of(tenant)


def test_clickhouse_away_changes_nothing_and_the_same_export_completes_it(client, tenant, monkeypatch):
    call_id, made = annotated(tenant)
    mask_on(monkeypatch)
    proxy = Proxy(settings.clickhouse_url)
    with through(proxy):
        proxy.stop()
        answer = client.post("/v1/traces", content=NEW_TRACE, headers={**tenant.headers, "Content-Type": "application/json"})
        assert answer.status_code >= 500, answer.text
    assert conversations_of(tenant) == [(call_id, "otel", NUMBER_SESSION)]
    traces(tenant, NEW_TRACE)
    assert_renamed(tenant, made, 2)


def test_a_masked_payload_stored_late_keeps_the_notes(client, tenant, monkeypatch):
    """ClickHouse was away for the export, and the exporter gave up: the worker stores the saved, masked copy."""
    _, made = annotated(tenant)
    mask_on(monkeypatch)
    proxy = Proxy(settings.clickhouse_url)
    with through(proxy):
        proxy.stop()
        assert client.post("/v1/traces", content=FIRST, headers={**tenant.headers, "Content-Type": "application/json"}).status_code >= 500
    wait_in_the_past(tenant, minutes=10)
    assert replayed(tenant, monkeypatch)["stored"] == 1
    assert_renamed(tenant, made, 1)


def test_two_exports_of_the_session_at_once_lose_nothing(tenant, monkeypatch):
    _, made = annotated(tenant)
    mask_on(monkeypatch)
    bodies = [NEW_TRACE, export(PLAIN_TRACE, NUMBER_SESSION, ROOT, "refund_order")]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda body: traces(tenant, body), bodies))
    assert_renamed(tenant, made, 3)


def test_a_session_id_masking_leaves_alone_is_decoded_once(tenant, monkeypatch):
    mask_on(monkeypatch)
    real, decoded = OtlpJson.decode, []
    monkeypatch.setattr(OtlpJson, "decode", lambda self, raw: decoded.append(raw) or real(self, raw))
    traces(tenant, export(PLAIN_TRACE, "plain-session"))
    assert len(decoded) == 1, len(decoded)
    traces(tenant, FIRST)
    assert len(decoded) == 3, len(decoded)
    assert [s for s in payload_statuses(tenant)] == ["stored", "stored"]


@pytest.mark.parametrize("later_on", ["old", "new"])
@pytest.mark.parametrize("fault", ["down", "cut", "error"])
def test_a_merge_answered_503_is_right_after_the_retry(client, tenant, monkeypatch, fault, later_on):
    """With "cut" and "error" the results are already copied to the conversation that stays when the removal is refused."""
    mask_on(monkeypatch)
    traces(tenant, NEW_TRACE)
    second = the_one_left(tenant)
    monkeypatch.setattr(settings, "pii_masking", False)
    traces(tenant, FIRST)
    [first] = [c[0] for c in conversations_of(tenant) if c[0] != second]
    calls = {"old": first, "new": second}
    metric_id = metric_of(tenant, "Helpful")
    scored(tenant, calls["new" if later_on == "old" else "old"], metric_id, "earlier", value=True, at=EARLIER)
    scored(tenant, calls[later_on], metric_id, "later", value=False, at=LATER)
    mask_on(monkeypatch)
    before = postgres(tenant)
    with refusing(first, fault):
        answer = client.post("/v1/traces", content=FIRST, headers={**tenant.headers, "Content-Type": "application/json"})
    assert answer.status_code == 503, answer.text
    assert {t: r for t, r in postgres(tenant).items() if t != "api_keys"} == {t: r for t, r in before.items() if t != "api_keys"}
    traces(tenant, FIRST)
    left = the_one_left(tenant)
    [result] = [x for x in tenant.get(left)["scores"] if x["metric_id"] == metric_id]
    assert (result["explanation"], result["value"]) == ("gave-later", False)
    assert evaluations(tenant, metric_id) == (1, 0, 1)
    assert not orphans(tenant)


def split(tenant: Tenant, monkeypatch) -> tuple[int, int]:
    """A conversation under the masked id (a trace received masked), then one under the old id. Masking is left on."""
    mask_on(monkeypatch)
    traces(tenant, NEW_TRACE)
    second = the_one_left(tenant)
    monkeypatch.setattr(settings, "pii_masking", False)
    traces(tenant, FIRST)
    [first] = [c[0] for c in conversations_of(tenant) if c[0] != second]
    mask_on(monkeypatch)
    return first, second


def span_names(tenant: Tenant) -> list[str]:
    return sorted(r[0] for r in pg("SELECT name FROM spans WHERE project_id = :p", p=tenant.project_id))


THIRD = export("1f2e3d4c5b6a79880f1e2d3c4b5a6978", NUMBER_SESSION, "0a1b2c3d4e5f6a7b", "third_tool")


def test_a_new_trace_reaches_the_conversation_alive_under_the_new_id_when_the_old_one_was_deleted(tenant, monkeypatch):
    first, second = split(tenant, monkeypatch)
    assert tenant.client.delete(f"/api/v1/calls/{first}", headers=tenant.headers).status_code == 200
    traces(tenant, THIRD)
    assert [c[0] for c in conversations_of(tenant)] == [second]
    assert span_names(tenant) == ["cancel_order", "third_tool"]


def test_a_mark_for_the_old_id_does_not_refuse_the_conversation_alive_under_it(tenant, monkeypatch):
    traces(tenant, FIRST)
    pg("INSERT INTO deleted_conversations (project_id, source, external_id_sha256, conversation_id, started_at, reason, deleted_at) "
       "SELECT project_id, 'vapi', encode(sha256(external_id::bytea), 'hex'), id + 100000, started_at, 'user', now() "
       "FROM call_logs WHERE project_id = :p", p=tenant.project_id)
    mask_on(monkeypatch)
    traces(tenant, NEW_TRACE)
    assert len(conversations_of(tenant)) == 1
    assert span_names(tenant) == ["cancel_order", "lookup_order"]


def cited_split(tenant: Tenant, monkeypatch) -> tuple[int, int, int]:
    first, second = split(tenant, monkeypatch)
    issue = issue_of(tenant, "rude")
    cited(tenant, first, issue, "a")
    cited(tenant, second, issue, "b")
    return first, second, issue


def send(client, tenant: Tenant, body: bytes):
    return client.post("/v1/traces", content=body, headers={**tenant.headers, "Content-Type": "application/json"})


def wait_for_a_lock_on_issues() -> None:
    for _ in range(500):
        if pg("SELECT 1 FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND query ILIKE '%issues%'"):
            return
        time.sleep(0.01)
    raise AssertionError("the export never asked for the issue")


def test_a_merge_does_not_deadlock_with_one_who_holds_an_issue_and_asks_for_its_conversations(client, tenant, monkeypatch):
    first, second, issue = cited_split(tenant, monkeypatch)
    with engine.connect() as other, ThreadPoolExecutor(1) as pool:
        other.execute(text("UPDATE issues SET title = title WHERE id = :i"), {"i": issue})
        answer = pool.submit(send, client, tenant, FIRST)
        wait_for_a_lock_on_issues()
        other.execute(text("SELECT id FROM call_logs WHERE id IN (:a, :b) ORDER BY id FOR KEY SHARE"), {"a": first, "b": second})
        other.commit()
        assert answer.result(60).status_code == 200, answer.result().text
    assert len(conversations_of(tenant)) == 1


def test_a_merge_that_cannot_get_its_issue_in_time_is_left_for_the_worker(client, tenant, monkeypatch):
    _, _, issue = cited_split(tenant, monkeypatch)
    with engine.connect() as other:
        other.execute(text("UPDATE issues SET title = title WHERE id = :i"), {"i": issue})
        answer = send(client, tenant, FIRST)
        other.rollback()
    assert answer.status_code == 503, answer.text
    assert payload_statuses(tenant)[-1] == "received"
    wait_in_the_past(tenant, minutes=10)
    assert replayed(tenant, monkeypatch)["stored"] == 1


def test_a_scheduled_pull_after_masking_keeps_the_notes(tenant, monkeypatch):
    _, made = annotated(tenant)
    mask_on(monkeypatch)
    source = SimpleNamespace(id=0, project_id=tenant.project_id, agent_id=None, connector="probe", evaluate=False)
    masking = pull._Masking()
    with session_scope() as db:
        pull._Run(db, source, None, None, masking, pull.Halt()).store([OtlpTraces(payload=json.loads(FIRST))])  # type: ignore[arg-type]
    masking.close()
    assert_renamed(tenant, made, 1)


# the conversation under the old id stays; the one under the new id goes
@pytest.mark.parametrize("kept, gone, stays", [
    pytest.param("upload", None, "kept", id="only the old conversation has one"),
    pytest.param(None, "upload", "gone", id="only the conversation that goes has one"),
    pytest.param("upload", "upload", "kept", id="both have one"),
    pytest.param("provider", "upload", "gone", id="an upload wins over a platform copy"),
])
def test_a_merge_keeps_one_recording_and_removes_the_other(tenant, monkeypatch, kept, gone, stays):
    old, new = split(tenant, monkeypatch)
    uris = {}
    for name, call, source in (("kept", old, kept), ("gone", new, gone)):
        if source is None:
            continue
        uris[name] = recording_store.get_store().put(tenant.project_id, call, b"RIFF\0\0\0\0WAVE" + name.encode() * 500)
        with engine.begin() as db:
            db.execute(text("UPDATE call_logs SET recording_path = :u, metadata = (coalesce(metadata::jsonb, '{}') || "
                            "jsonb_build_object('recording_source', CAST(:s AS text)))::json WHERE id = :c"), {"u": uris[name], "s": source, "c": call})
    traces(tenant, FIRST)  # the masked resend: the two become one
    with engine.connect() as db:
        [(call_id, path, source)] = db.execute(text("SELECT id, recording_path, metadata->>'recording_source' FROM call_logs WHERE project_id = :p"),
                                               {"p": tenant.project_id}).all()
    assert call_id == old
    assert path == uris[stays] and source == {"kept": kept, "gone": gone}[stays]
    assert {name: recording_store.exists(uri) for name, uri in uris.items()} == {name: name == stays for name in uris}


def test_an_export_with_nothing_left_to_rename_does_not_wait_for_a_held_issue(client, tenant, monkeypatch):
    _, made = annotated(tenant)
    mask_on(monkeypatch)
    traces(tenant, FIRST)  # renamed
    with engine.connect() as other:
        other.execute(text("UPDATE issues SET title = title WHERE id = :i"), {"i": made[0][2]})
        answer = send(client, tenant, NEW_TRACE)
        other.rollback()
    assert answer.status_code == 200, answer.text


def test_a_platforms_conversation_under_the_old_id_does_not_bring_a_deleted_trace_back(tenant, monkeypatch):
    traces(tenant, FIRST)
    otel_call = the_one_left(tenant)
    delete_the_only_conversation(tenant)
    platform = vapi_stored(tenant, "platform-call", vapi_messages())
    pg("UPDATE call_logs SET external_id = :e WHERE id = :c", e=NUMBER_SESSION, c=platform)
    assert platform != otel_call
    mask_on(monkeypatch)
    traces(tenant, NEW_TRACE)
    assert [c[0] for c in conversations_of(tenant)] == [platform] and span_names(tenant) == []


def test_a_reparse_that_loses_to_a_live_merge_goes_again(tenant, monkeypatch):
    split(tenant, monkeypatch)
    real, merged = otel.lock, []

    def lock(db, project_id, session):
        if not merged:
            merged.append(True)
            traces(tenant, FIRST)  # the export merges the two while the re-parse holds what was there before
        return real(db, project_id, session)

    monkeypatch.setattr(otel, "lock", lock)
    reparsed(tenant)
    assert merged and "failed" not in payload_statuses(tenant), payload_statuses(tenant)
    assert len(conversations_of(tenant)) == 1 and span_names(tenant) == ["cancel_order", "lookup_order"]


def test_a_trace_joins_the_platforms_conversation_under_the_new_id_despite_a_mark_for_the_old(client, tenant, monkeypatch):
    traces(tenant, FIRST)
    delete_the_only_conversation(tenant)
    mask_on(monkeypatch)
    other = Tenant(client)
    traces(other, FIRST)
    [(_, _, stand_in)] = conversations_of(other)
    platform = vapi_stored(tenant, "platform-call", vapi_messages())
    pg("UPDATE call_logs SET external_id = :e WHERE id = :c", e=stand_in, c=platform)
    traces(tenant, NEW_TRACE)
    assert [c[0] for c in conversations_of(tenant)] == [platform] and span_names(tenant) == ["cancel_order"]

