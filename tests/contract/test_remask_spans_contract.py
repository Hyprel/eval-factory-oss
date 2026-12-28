# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A re-parse with masking on leaves no unmasked copy of a span behind: a span whose id or trace id the masker replaces
used to stay under its old id, with its text. The number in a test's comment is its point in the contract. Every id is
fixed, and every phone number and address is synthetic."""
import contextlib
import re
from datetime import datetime, timedelta, timezone

import pytest
from app import analytics_store, reparse
from app.config import settings
from app.db import Base, session_scope
from app.intake_mask import _suspect_hex
from app.models import ApiKey, CallLog, Issue, Metric, Score
from app.security import hash_token
from app.services import evidence, ingest, retention, scoring
from app.services import scores as score_store
from app.services.errors import AnalyticsUnavailable
from sqlalchemy import select
from test_b2_1_support import Proxy, Tenant, ch, client, ref, stores  # noqa: F401 - fixtures
from test_b2_3_intake_and_custom_contract import (  # noqa: F401 - helpers and fixtures
    MERGED,
    conversations_of,
    pg,
    shape,
    tenant,
    traces,
    unmasked,
    vapi_messages,
    vapi_stored,
)
from test_b2_3_plugins_contract import otlp, protobuf_of, saved_payloads, span
from test_b2_5_support import through

PHONE, EMAIL = "9812345670", "qa.person@example.test"
ROOT, CHILD = "1a2b3c4d5e6f7a8b", "7a1f3c9e5b2d8a4c"
PLAIN_SPAN, OTHER_PLAIN_SPAN = "d4c3b2a1e5f60718", "5e6f7a8b9c0d1e2f"
SUSPECT_SPAN, OTHER_SUSPECT_SPAN = "78255d6807923986", "ab9876501234cdef"
PLAIN_TRACE, OTHER_PLAIN_TRACE = "7a1f3c9e5b2d8a4c6f0e1d2c3b4a5968", "d4c3b2a1e5f60718293a4b5c6d7e8f90"
SUSPECT_TRACE = "abcdef9876501234fedcbaacebdfcafe"
SESSION = "remask-session"
# what changes under masking: (trace id, id of the tool span)
CHANGED = {"span_id": (PLAIN_TRACE, SUSPECT_SPAN), "trace_id": (SUSPECT_TRACE, PLAIN_SPAN), "both": (SUSPECT_TRACE, SUSPECT_SPAN)}


def test_the_fixed_ids_are_what_their_names_say():
    assert all(_suspect_hex(i) for i in (SUSPECT_SPAN, OTHER_SUSPECT_SPAN, SUSPECT_TRACE))
    assert not any(_suspect_hex(i) for i in (ROOT, CHILD, PLAIN_SPAN, OTHER_PLAIN_SPAN, PLAIN_TRACE, OTHER_PLAIN_TRACE))


# payloads


def tool(trace: str, span_id: str, parent: str, name: str, at: float, session: str, said: str, output: str) -> dict:
    attrs = {"openinference.span.kind": "TOOL", "tool.name": name, "tool_call.id": f"tc-{name}", "input.value": said,
             "output.value": output, **({"session.id": session} if session else {})}
    return span(trace, span_id, parent, name, at, at + 1, attrs)


def first_spans(trace: str, tool_id: str, session: str = SESSION) -> list[dict]:
    """A root that says both sides, a tool call with personal data, and a child of the tool call."""
    root = {"openinference.span.kind": "AGENT", "input.value": f"my phone is {PHONE}", "output.value": f"mailed {EMAIL}",
            **({"session.id": session} if session else {})}
    child = {"openinference.span.kind": "CHAIN", "input.value": f"GET /orders for {PHONE}",
             **({"session.id": session} if session else {})}
    return [span(trace, ROOT, "", "agent", 0, 10, root),
            tool(trace, tool_id, ROOT, "lookup_order", 2, session, f'{{"phone": "{PHONE}"}}', f"shipped, receipt to {EMAIL}"),
            span(trace, CHILD, tool_id, "http", 2.2, 2.5, child)]


def second_spans(trace: str, session: str = SESSION) -> list[dict]:
    """A later export of the same trace: one plain span id and one suspect one, neither in the first export."""
    return [tool(trace, OTHER_PLAIN_SPAN, ROOT, "cancel_order", 4, session, "bravo-kept-cancel", "cancelled"),
            tool(trace, OTHER_SUSPECT_SPAN, ROOT, "refund_order", 6, session, "bravo-kept-refund", "refunded")]


# what is stored


def mask_on(monkeypatch) -> None:
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "remask-contract-key")


def again(tenant: Tenant, apply: bool = True, **kwargs) -> dict:
    return reparse.run(apply=apply, project=tenant.project_id, **kwargs)


def reparsed(tenant: Tenant, **kwargs) -> dict:
    out = again(tenant, **kwargs)
    assert out["failed"] == 0, out
    return out


def pg_rows(project_id: int) -> dict[str, list[str]]:
    """Every row of the project, by table."""
    made = {}
    with session_scope() as db:
        for table in Base.metadata.sorted_tables:
            if "project_id" in table.c:
                made[table.name] = sorted(str(dict(r._mapping)) for r in db.execute(select(table).where(table.c.project_id == project_id)))
    return made


def comparable_rows(project_id: int) -> dict[str, list[str]]:
    """`pg_rows` without the system log: a thread writes the row of a request at any moment after it was answered."""
    return {t: rows for t, rows in pg_rows(project_id).items() if t != "activity"}


def ch_rows(project_id: int, final: str = "FINAL") -> dict[str, list[dict]]:
    return {t: ch(f"SELECT * FROM {t} {final} WHERE project_id = {project_id}") for t in analytics_store.TABLES}


def leftovers(tenant: Tenant, *needles: str) -> list[str]:
    """Where any of `needles` is still in a row of the project. In ClickHouse, the spans and the visible version of each
    conversation, plus rows of conversations Postgres no longer has; a replaced transcript version waits for the sweep.
    A label keeps the text its reviewer saw, which is not a copy of a span: `human_labels` is not looked at."""
    found = [f"postgres {table}: {needle}" for table, rows in pg_rows(tenant.project_id).items() if table != "human_labels"
             for row in rows for needle in needles if needle in row]
    visible = dict(tuple(r) for r in pg("SELECT id, content_version FROM call_logs WHERE project_id = :p", p=tenant.project_id))
    for table, rows in ch_rows(tenant.project_id).items():
        for row in rows:
            held = row.get("conversation_id")
            if held in visible and row.get("content_version", 0) not in (0, visible[held]):
                continue
            found += [f"clickhouse {table}: {needle}" for needle in needles if needle in str(row)]
    return sorted(set(found))


def pg_spans(tenant: Tenant) -> list[tuple]:
    return sorted(tuple(r) for r in pg("SELECT trace_id, span_id, parent_span_id, name, input, output FROM spans "
                                       "WHERE project_id = :p AND source = 'otel'", p=tenant.project_id))


def ch_spans(tenant: Tenant) -> list[tuple[str, str]]:
    return sorted((r["step_key"], r["parent_span_id"]) for r in ch_rows(tenant.project_id)["conversation_steps"]
                  if r["content_version"] == 0)


def view(tenant: Tenant) -> list[dict]:
    """The project's conversations as the API shows them."""
    made = []
    for call_id, source, external_id in conversations_of(tenant):
        call = tenant.get(call_id)
        answer = tenant.client.get(f"/api/v1/calls/{call_id}/spans", headers=tenant.headers)
        assert answer.status_code == 200, answer.text
        spans = sorted((s["trace_id"], s["span_id"], s["parent_span_id"], s["name"], s["input"], s["output"]) for s in answer.json()["spans"])
        made.append({"source": source, "external_id": external_id, "transcript": call["transcript"], "duration_s": call["duration_s"],
                     "latency": call["latency"], "spans": spans})
    return made


def state(tenant: Tenant) -> tuple:
    payloads = pg("SELECT id, status, refs FROM raw_payloads WHERE project_id = :p ORDER BY id", p=tenant.project_id)
    return view(tenant), [c[0] for c in conversations_of(tenant)], pg_spans(tenant), ch_spans(tenant), [tuple(r) for r in payloads]


def payload_statuses(tenant: Tenant) -> list[str]:
    return [r.status for r, _ in saved_payloads(tenant.project_id, "otlp_traces_json")]


def delete_the_only_conversation(tenant: Tenant) -> None:
    assert len(conversations_of(tenant)) == 1, conversations_of(tenant)
    [(call_id, _, _)] = conversations_of(tenant)
    assert tenant.client.delete(f"/api/v1/calls/{call_id}", headers=tenant.headers).status_code == 200


def old_ids(changed: str) -> tuple[str, ...]:
    return tuple(i for i in CHANGED[changed] if i in (SUSPECT_TRACE, SUSPECT_SPAN))


def as_received_masked(client, monkeypatch, *bodies: bytes) -> list[dict]:
    """The view of a project of its own that received `bodies` with masking on."""
    mask_on(monkeypatch)
    other = Tenant(client)
    for body in bodies:
        traces(other, body)
    return view(other)


# 1 and 4: nothing under an old id, and the conversation of the same trace received masked


@pytest.mark.parametrize("session", [SESSION, ""], ids=["session", "trace_as_id"])
@pytest.mark.parametrize("changed", list(CHANGED))
def test_a_reparse_removes_the_spans_under_their_old_ids(client, tenant, monkeypatch, changed, session):
    body = otlp(first_spans(*CHANGED[changed], session=session))
    traces(tenant, body)
    assert leftovers(tenant, PHONE, EMAIL, *old_ids(changed))  # the scan does see them before
    mask_on(monkeypatch)
    reparsed(tenant)
    assert not leftovers(tenant, PHONE, EMAIL, *old_ids(changed))
    assert view(tenant) == as_received_masked(client, monkeypatch, body)
    assert len(pg_spans(tenant)) == len(ch_spans(tenant)) == 3
    assert payload_statuses(tenant) == ["stored"]


def test_a_reparse_of_a_protobuf_payload_removes_the_spans_under_their_old_ids(client, tenant, monkeypatch):
    body = protobuf_of(otlp(first_spans(SUSPECT_TRACE, SUSPECT_SPAN)))
    answer = client.post("/v1/traces", content=body, headers={**tenant.headers, "Content-Type": "application/x-protobuf"})
    assert answer.status_code == 200, answer.text
    mask_on(monkeypatch)
    reparsed(tenant)
    assert not leftovers(tenant, PHONE, EMAIL, SUSPECT_TRACE, SUSPECT_SPAN)
    assert len(conversations_of(tenant)) == 1 and len(pg_spans(tenant)) == len(ch_spans(tenant)) == 3


def test_a_platform_conversation_keeps_its_turns_and_loses_the_old_trace(client, tenant, monkeypatch):
    call_id = vapi_stored(tenant, SESSION, vapi_messages())
    body = otlp(first_spans(SUSPECT_TRACE, SUSPECT_SPAN))
    traces(tenant, body)
    mask_on(monkeypatch)
    reparsed(tenant)
    assert not leftovers(tenant, PHONE, EMAIL, SUSPECT_TRACE, SUSPECT_SPAN)
    other = Tenant(client)
    reference = vapi_stored(other, SESSION, vapi_messages())
    traces(other, body)
    assert conversations_of(tenant) == [(call_id, "vapi", SESSION)]
    assert shape(call_id) == shape(reference)
    assert [s for s in shape(call_id) if s[0] == "turn"] == [s for s in MERGED if s[0] == "turn"]
    assert view(tenant) == view(other)


@pytest.mark.parametrize("session", [SESSION, ""], ids=["session", "trace_as_id"])
def test_a_resend_after_masking_then_a_reparse_has_each_span_once_and_keeps_the_labels(client, tenant, monkeypatch, session):
    body = otlp(first_spans(SUSPECT_TRACE, SUSPECT_SPAN, session=session))
    traces(tenant, body)
    [(call_id, _, _)] = conversations_of(tenant)
    given = annotate(tenant, call_id)
    mask_on(monkeypatch)
    traces(tenant, body)  # the exporter retries
    reparsed(tenant)
    assert not leftovers(tenant, PHONE, EMAIL, SUSPECT_TRACE, SUSPECT_SPAN)
    assert len(pg_spans(tenant)) == len(ch_spans(tenant)) == 3
    holding = [c[0] for c in conversations_of(tenant) if pg("SELECT 1 FROM spans WHERE call_log_id = :c", c=c[0])]
    assert len(holding) == 1
    if session:
        assert [c[0] for c in conversations_of(tenant)] == [call_id]
    assert_annotated(tenant, given)


# 2: only those rows go


@pytest.mark.parametrize("session", [SESSION, ""], ids=["session", "trace_as_id"])
@pytest.mark.parametrize("which", ["first", "second", "first_and_second_sent_masked"])
@pytest.mark.parametrize("changed", list(CHANGED))
def test_a_reparse_of_one_payload_keeps_the_spans_of_the_other(tenant, monkeypatch, changed, which, session):
    trace, tool_id = CHANGED[changed]
    traces(tenant, otlp(first_spans(trace, tool_id, session=session)))
    if which == "first_and_second_sent_masked":  # the second export arrives after masking was turned on
        mask_on(monkeypatch)
    traces(tenant, otlp(second_spans(trace, session=session)))
    mask_on(monkeypatch)
    first, second = {"agent", "lookup_order", "http"}, {"cancel_order", "refund_order"}
    parsed, other = (second, first) if which == "second" else (first, second)

    def of(names: set[str]) -> list[tuple[str, str]]:
        return sorted((s[3], s[1]) for s in pg_spans(tenant) if s[3] in names)

    untouched = of(other)
    ids = [r.id for r, _ in saved_payloads(tenant.project_id, "otlp_traces_json")]
    pg("UPDATE raw_payloads SET status = 'failed' WHERE id = :i", i=ids[1] if which == "second" else ids[0])
    assert reparsed(tenant, status="failed")["read"] == 1

    assert of(other) == untouched  # under the ids they had
    assert sorted(s[3] for s in pg_spans(tenant)) == sorted(first | second)  # and each of the parsed payload's once
    assert len(ch_spans(tenant)) == 5
    assert sorted(s[4] for s in pg_spans(tenant) if s[3] in second) == ["bravo-kept-cancel", "bravo-kept-refund"]
    parsed_text = str([s for s in pg_spans(tenant) if s[3] in parsed])
    assert not [v for v in (PHONE, EMAIL) if v in parsed_text]
    if which != "second" and tool_id == SUSPECT_SPAN:
        assert not leftovers(tenant, SUSPECT_SPAN)
    if which == "second":
        assert not leftovers(tenant, OTHER_SUSPECT_SPAN)
    assert len(conversations_of(tenant)) == 1

    reparsed(tenant)  # then every payload
    assert not leftovers(tenant, PHONE, EMAIL, OTHER_SUSPECT_SPAN, *old_ids(changed))
    assert sorted(s[3] for s in pg_spans(tenant)) == sorted(first | second)
    assert len(ch_spans(tenant)) == 5
    [conversation] = view(tenant)
    said = str(conversation["transcript"])
    assert all(name in said for name in ("lookup_order", "cancel_order", "refund_order"))


@pytest.mark.parametrize("session", [SESSION, ""], ids=["session", "trace_as_id"])
def test_deleting_after_a_reparse_of_one_payload_finds_both(tenant, monkeypatch, session):
    traces(tenant, otlp(first_spans(SUSPECT_TRACE, SUSPECT_SPAN, session=session)))
    traces(tenant, otlp(second_spans(SUSPECT_TRACE, session=session)))
    mask_on(monkeypatch)
    pg("UPDATE raw_payloads SET status = 'failed' WHERE id = :i", i=saved_payloads(tenant.project_id, "otlp_traces_json")[0][0].id)
    reparsed(tenant, status="failed")
    delete_the_only_conversation(tenant)
    assert set(payload_statuses(tenant)) <= {"deleted"}
    again(tenant)
    assert not conversations_of(tenant) and not pg_spans(tenant)


def test_the_same_span_id_in_another_trace_of_the_project_stays(tenant, monkeypatch):
    traces(tenant, otlp(first_spans(PLAIN_TRACE, SUSPECT_SPAN)))
    traces(tenant, otlp([tool(OTHER_PLAIN_TRACE, SUSPECT_SPAN, "", "other_tool", 1, "other-session", "other-in", "other-out")]))
    mask_on(monkeypatch)
    pg("UPDATE raw_payloads SET status = 'failed' WHERE id = :i", i=saved_payloads(tenant.project_id, "otlp_traces_json")[0][0].id)
    reparsed(tenant, status="failed")
    assert (OTHER_PLAIN_TRACE, SUSPECT_SPAN, "", "other_tool", "other-in", "other-out") in pg_spans(tenant)
    assert (f"{OTHER_PLAIN_TRACE}:{SUSPECT_SPAN}", "") in ch_spans(tenant)


# 3: not from OTLP, or another project's


@pytest.mark.parametrize("changed", list(CHANGED))
def test_another_projects_rows_with_the_same_ids_are_not_touched(client, tenant, monkeypatch, changed):
    body = otlp(first_spans(*CHANGED[changed]))
    other = Tenant(client)
    traces(tenant, body)
    traces(other, body)
    mask_on(monkeypatch)
    before = comparable_rows(other.project_id), ch_rows(other.project_id, final="")
    reparsed(tenant)
    after = comparable_rows(other.project_id), ch_rows(other.project_id, final="")
    assert after[0] == before[0]
    assert {t: sorted(map(str, rows)) for t, rows in after[1].items()} == {t: sorted(map(str, rows)) for t, rows in before[1].items()}


@pytest.mark.parametrize("changed", list(CHANGED))
def test_a_span_that_did_not_come_from_otlp_is_not_touched(tenant, monkeypatch, changed):
    trace, tool_id = CHANGED[changed]
    traces(tenant, otlp(first_spans(trace, tool_id)))
    pg("UPDATE spans SET source = 'eval', call_log_id = NULL, name = 'judge', input = 'ours' "
       "WHERE project_id = :p AND trace_id = :t AND span_id = :s", p=tenant.project_id, t=trace, s=tool_id)
    ours = ("SELECT id, source, trace_id, span_id, parent_span_id, name, input, output, attributes::text FROM spans "
            "WHERE project_id = :p AND source = 'eval'")
    before = [tuple(r) for r in pg(ours, p=tenant.project_id)]
    assert len(before) == 1
    mask_on(monkeypatch)
    again(tenant)
    assert [tuple(r) for r in pg(ours, p=tenant.project_id)] == before


# 4: what a person or a metric gave the conversation


def annotate(tenant: Tenant, call_id: int) -> tuple[int, str]:
    """A metric's result, a person's label on it, and a person's note. Returns the metric id and the note."""
    with session_scope() as db:
        metric = Metric(project_id=tenant.project_id, name="Helpful", slug="helpful", type="llm_judge", eval_type="binary",
                        prompt="Helpful?", version=1)
        db.add(metric)
        db.flush()
        db.add(Score(project_id=tenant.project_id, call_log_id=call_id, metric_id=metric.id, metric_name="Helpful", metric_version=1,
                     eval_type="binary", status="ok", value=True, passed=True))
        metric_id = metric.id
    label = tenant.client.post("/api/v1/feedback", headers=tenant.headers,
                               json={"metric_id": metric_id, "call_log_id": call_id, "agrees": False, "comment": "label-kept"})
    assert label.status_code == 200, label.text
    note = tenant.client.post(f"/api/v1/calls/{call_id}/sme", headers=tenant.headers, json={"reason": "note-kept"})
    assert note.status_code == 200, note.text
    return metric_id, "note-kept"


def assert_annotated(tenant: Tenant, given: tuple[int, str]) -> None:
    metric_id, reason = given
    held = []
    for call_id, _, _ in conversations_of(tenant):
        notes = tenant.client.get(f"/api/v1/calls/{call_id}/sme", headers=tenant.headers).json()["notes"]
        scores = [s for s in tenant.get(call_id)["scores"] if s["metric_id"] == metric_id]
        if notes or scores:
            held.append((call_id, [n["reason"] for n in notes], [(s["value"], (s["feedback"] or {}).get("comment")) for s in scores]))
    assert [(reasons, scores) for _, reasons, scores in held] == [([reason], [(True, "label-kept")])], held
    listed = tenant.client.get(f"/api/v1/metrics/{metric_id}/feedback", headers=tenant.headers).json()["labels"]
    assert [label["comment"] for label in listed] == ["label-kept"]


@pytest.mark.parametrize("session", [SESSION, ""], ids=["session", "trace_as_id"])
def test_labels_notes_and_results_stay_on_the_one_conversation(tenant, monkeypatch, session):
    traces(tenant, otlp(first_spans(SUSPECT_TRACE, SUSPECT_SPAN, session=session)))
    [(call_id, _, _)] = conversations_of(tenant)
    given = annotate(tenant, call_id)
    assert_annotated(tenant, given)
    mask_on(monkeypatch)
    reparsed(tenant)
    assert len(conversations_of(tenant)) == 1
    assert_annotated(tenant, given)


@pytest.mark.parametrize("session", [SESSION, ""], ids=["session", "trace_as_id"])
def test_deleting_the_reparsed_conversation_finds_all_its_payloads(tenant, monkeypatch, session):
    traces(tenant, otlp(first_spans(SUSPECT_TRACE, SUSPECT_SPAN, session=session)))
    traces(tenant, otlp(second_spans(SUSPECT_TRACE, session=session)))
    mask_on(monkeypatch)
    reparsed(tenant)
    delete_the_only_conversation(tenant)
    assert set(payload_statuses(tenant)) <= {"deleted"}
    again(tenant)
    assert not conversations_of(tenant) and not pg_spans(tenant) and not ch_spans(tenant)


# 5: twice is once


@pytest.mark.parametrize("session", [SESSION, ""], ids=["session", "trace_as_id"])
@pytest.mark.parametrize("changed", list(CHANGED))
def test_a_second_reparse_changes_nothing(tenant, monkeypatch, changed, session):
    traces(tenant, otlp(first_spans(*CHANGED[changed], session=session)))
    traces(tenant, otlp(second_spans(CHANGED[changed][0], session=session)))
    mask_on(monkeypatch)
    reparsed(tenant)
    once = state(tenant)
    reparsed(tenant)
    assert state(tenant) == once
    assert not leftovers(tenant, PHONE, EMAIL, OTHER_SUSPECT_SPAN, *old_ids(changed))


# 6: ClickHouse does not answer


class NoDeletes(Proxy):
    """ClickHouse answers everything except a DELETE, whose connection is cut."""

    def _pipe(self, source, sink):
        with contextlib.suppress(OSError):
            while (data := source.recv(65536)) and b"DELETE FROM" not in data:
                sink.sendall(data)
        for s in (source, sink):
            with contextlib.suppress(OSError):
                s.shutdown(2)


@pytest.mark.parametrize("fault", ["unreachable", "deletes_fail"])
@pytest.mark.parametrize("changed", list(CHANGED))
def test_a_reparse_without_clickhouse_is_repaired_by_a_later_one(client, tenant, monkeypatch, changed, fault):
    body = otlp(first_spans(*CHANGED[changed]))
    traces(tenant, body)
    [(call_id, _, _)] = conversations_of(tenant)
    mask_on(monkeypatch)
    proxy = (NoDeletes if fault == "deletes_fail" else Proxy)(settings.clickhouse_url)
    with through(proxy):
        if fault == "unreachable":
            proxy.stop()
        with pytest.raises(AnalyticsUnavailable):  # the fault is there
            analytics_store.delete_spans(ref(call_id), ["none"])
        again(tenant)  # whether it says it failed or not
    reparsed(tenant)
    monkeypatch.setattr(retention, "SETTLED", timedelta(0))
    with session_scope() as db:
        retention.sweep_superseded(db)
    assert not leftovers(tenant, PHONE, EMAIL, *old_ids(changed))
    assert view(tenant) == as_received_masked(client, monkeypatch, body)
    assert len(pg_spans(tenant)) == len(ch_spans(tenant)) == 3


# 7: nothing to do


@pytest.mark.parametrize("masking", [False, True], ids=["masking_off", "saved_masked"])
@pytest.mark.parametrize("changed", list(CHANGED))
def test_a_reparse_with_nothing_to_mask_changes_nothing(tenant, monkeypatch, changed, masking):
    if masking:
        mask_on(monkeypatch)
    traces(tenant, otlp(first_spans(*CHANGED[changed])))
    traces(tenant, otlp(second_spans(CHANGED[changed][0])))
    before = state(tenant)
    assert len(before[2]) == 5
    reparsed(tenant)
    assert state(tenant) == before


# 9: a dry run


@pytest.mark.parametrize("session", [SESSION, ""], ids=["session", "trace_as_id"])
def test_a_dry_run_writes_nothing(tenant, monkeypatch, session):
    traces(tenant, otlp(first_spans(SUSPECT_TRACE, SUSPECT_SPAN, session=session)))
    mask_on(monkeypatch)

    def everything() -> tuple:
        return comparable_rows(tenant.project_id), {t: sorted(map(str, rows)) for t, rows in ch_rows(tenant.project_id, final="").items()}

    before = everything()
    again(tenant, apply=False)
    assert everything() == before


# Revision 2 of the contract

NUMBER_SESSION = "9876501234"  # a session id that is a phone number: masking replaces it
EARLIER, LATER = datetime(2023, 11, 15, tzinfo=timezone.utc), datetime(2023, 11, 16, tzinfo=timezone.utc)


def twins(tenant: Tenant, monkeypatch, changed: str) -> tuple[int, int]:
    """One export stored unmasked, then masking is turned on and the exporter sends it again: two conversations."""
    body = otlp(first_spans(*CHANGED[changed], session=""))
    traces(tenant, body)
    [(first, _, _)] = conversations_of(tenant)
    mask_on(monkeypatch)
    traces(tenant, body)
    [second] = [c[0] for c in conversations_of(tenant) if c[0] != first]
    assert len(conversations_of(tenant)) == 2
    return first, second


def metric_of(tenant: Tenant, name: str) -> int:
    with session_scope() as db:
        metric = Metric(project_id=tenant.project_id, name=name, slug=name.lower(), type="llm_judge", eval_type="binary",
                        prompt=f"{name}?", version=1)
        db.add(metric)
        db.flush()
        return metric.id


def issue_of(tenant: Tenant, title: str) -> int:
    agent_id = tenant.agent(f"agent of {title}")
    with session_scope() as db:
        issue = Issue(project_id=tenant.project_id, agent_id=agent_id, title=title, cause=title, metric_name="Helpful", evidence=[])
        db.add(issue)
        db.flush()
        return issue.id


def scored(tenant: Tenant, call_id: int, metric_id: int, tag: str, value: bool = True, at: datetime = EARLIER) -> None:
    with session_scope() as db:
        metric, call = db.get_one(Metric, metric_id), db.get_one(CallLog, call_id)
        made = {"metric_id": metric_id, "metric_name": metric.name, "metric_slug": metric.slug, "metric_version": 1,
                "metric_type": metric.type, "eval_type": metric.eval_type, "status": "ok", "value": value, "passed": value,
                "explanation": f"gave-{tag}", "evidence": [], "details": {}, "latency_ms": 1, "created_at": at}
        score_store.save_results(db, call, [made], score_store.manual_run(db, tenant.project_id))
        score_store.reconcile_calls(db, [call_id])


def labelled(tenant: Tenant, call_id: int, metric_id: int, tag: str, headers: dict | None = None) -> None:
    answer = tenant.client.post("/api/v1/feedback", headers=headers or tenant.headers,
                                json={"metric_id": metric_id, "call_log_id": call_id, "agrees": False, "comment": f"label-{tag}"})
    assert answer.status_code == 200, answer.text


def noted(tenant: Tenant, call_id: int, tag: str) -> None:
    answer = tenant.client.post(f"/api/v1/calls/{call_id}/sme", headers=tenant.headers, json={"reason": f"note-{tag}"})
    assert answer.status_code == 200, answer.text


def cited(tenant: Tenant, call_id: int, issue_id: int, tag: str) -> None:
    with session_scope() as db:
        evidence.add_evidence(db, issue_id, [{"call_id": call_id, "quote": f"quote-{tag}", "span": "", "note": "", "metrics": []}])


def given(tenant: Tenant, call_id: int, tag: str, metric_id: int, issue_id: int) -> None:
    """A result, a person's label on it, a person's note and a link to an issue."""
    scored(tenant, call_id, metric_id, tag)
    labelled(tenant, call_id, metric_id, tag)
    noted(tenant, call_id, tag)
    cited(tenant, call_id, issue_id, tag)


def the_one_left(tenant: Tenant) -> int:
    assert len(conversations_of(tenant)) == 1, conversations_of(tenant)
    return conversations_of(tenant)[0][0]


def issue_page(tenant: Tenant, issue_id: int) -> tuple[list[int], int]:
    answer = tenant.client.get(f"/api/v1/loop/issues/{issue_id}", headers=tenant.headers)
    assert answer.status_code == 200, answer.text
    return [m["call_id"] for m in answer.json()["members"]], answer.json()["evidence_total"]


def labels_of(tenant: Tenant, metric_id: int) -> list[dict]:
    answer = tenant.client.get(f"/api/v1/metrics/{metric_id}/feedback", headers=tenant.headers)
    assert answer.status_code == 200, answer.text
    return answer.json()["labels"]


def notes_of(tenant: Tenant, call_id: int) -> list[str]:
    answer = tenant.client.get(f"/api/v1/calls/{call_id}/sme", headers=tenant.headers)
    assert answer.status_code == 200, answer.text
    return sorted(n["reason"] for n in answer.json()["notes"])


def evaluations(tenant: Tenant, metric_id: int) -> tuple[int, int, int]:
    """(evaluations, passed, failed) of the metric as a breakdown counts them, from ClickHouse."""
    answer = tenant.client.get(f"/api/v1/scores/slice?metric_id={metric_id}&from=2023-11-13&to=2023-11-16", headers=tenant.headers)
    assert answer.status_code == 200, answer.text
    groups = answer.json()["groups"]
    return tuple(sum(g[k] for g in groups) for k in ("evaluations", "passed", "failed"))


def orphans(tenant: Tenant) -> list[tuple[str, int]]:
    """Visible ClickHouse rows of conversations that Postgres no longer has."""
    live = {c[0] for c in conversations_of(tenant)}
    return sorted({(table, int(row["conversation_id"])) for table, rows in ch_rows(tenant.project_id).items()
                   for row in rows if int(row["conversation_id"]) not in live})


def assert_holds(tenant: Tenant, call_id: int, tags: list[str], made: list[tuple[str, int, int]]) -> None:
    """The conversation shows the notes of `tags`, and for each (tag, metric, issue) of `made` the result, the label and the link."""
    assert notes_of(tenant, call_id) == sorted(f"note-{t}" for t in tags)
    shown = tenant.get(call_id)["scores"]
    [review] = [s for s in shown if s["metric_id"] is None]  # one per conversation, from all its notes
    assert all(f"note-{t}" in review["explanation"] for t in tags), review
    for tag, metric_id, issue_id in made:
        [result] = [s for s in shown if s["metric_id"] == metric_id]
        assert (result["explanation"], (result["feedback"] or {}).get("comment")) == (f"gave-{tag}", f"label-{tag}"), result
        assert [(x["call_log_id"], x["comment"]) for x in labels_of(tenant, metric_id)] == [(call_id, f"label-{tag}")]
        assert issue_page(tenant, issue_id) == ([call_id], 1)
        assert evaluations(tenant, metric_id)[0] == 1


# 4a: two conversations become one. Without a session id the trace id names the conversation, so only a replaced trace id
# makes a second one. (A replaced session id does not: intake moves the trace and removes the emptied conversation.)
TWICE = ["trace_id", "both"]


@pytest.mark.parametrize("changed", TWICE)
def test_what_was_given_to_the_second_conversation_is_on_the_one_left(tenant, monkeypatch, changed):
    _, second = twins(tenant, monkeypatch, changed)
    metric_id, issue_id = metric_of(tenant, "Helpful"), issue_of(tenant, "rude")
    given(tenant, second, "second", metric_id, issue_id)
    assert_holds(tenant, second, ["second"], [("second", metric_id, issue_id)])
    reparsed(tenant)
    assert_holds(tenant, the_one_left(tenant), ["second"], [("second", metric_id, issue_id)])
    assert not orphans(tenant)


@pytest.mark.parametrize("changed", TWICE)
def test_what_was_given_to_both_conversations_is_all_on_the_one_left(tenant, monkeypatch, changed):
    first, second = twins(tenant, monkeypatch, changed)
    made = [("first", metric_of(tenant, "Helpful"), issue_of(tenant, "rude")),
            ("second", metric_of(tenant, "Polite"), issue_of(tenant, "slow"))]
    for call_id, (tag, metric_id, issue_id) in zip((first, second), made, strict=True):
        given(tenant, call_id, tag, metric_id, issue_id)
    reparsed(tenant)
    assert_holds(tenant, the_one_left(tenant), ["first", "second"], made)
    assert not orphans(tenant)


@pytest.mark.parametrize("later_on", ["first", "second"])
@pytest.mark.parametrize("changed", TWICE)
def test_of_two_results_of_one_metric_the_one_scored_later_stays(tenant, monkeypatch, changed, later_on):
    calls = dict(zip(("first", "second"), twins(tenant, monkeypatch, changed), strict=True))
    earlier_on = "second" if later_on == "first" else "first"
    metric_id = metric_of(tenant, "Helpful")
    scored(tenant, calls[earlier_on], metric_id, "earlier", value=True, at=EARLIER)
    scored(tenant, calls[later_on], metric_id, "later", value=False, at=LATER)
    assert evaluations(tenant, metric_id) == (2, 1, 1)
    reparsed(tenant)
    left = the_one_left(tenant)
    [result] = [s for s in tenant.get(left)["scores"] if s["metric_id"] == metric_id]
    assert (result["explanation"], result["value"], result["passed"]) == ("gave-later", False, False)
    assert evaluations(tenant, metric_id) == (1, 0, 1)
    assert not orphans(tenant)


@pytest.mark.parametrize("later_on", ["first", "second"])
@pytest.mark.parametrize("changed", TWICE)
def test_of_two_labels_by_one_person_the_later_stays_active_and_the_earlier_is_history(tenant, monkeypatch, changed, later_on):
    calls = dict(zip(("first", "second"), twins(tenant, monkeypatch, changed), strict=True))
    earlier_on = "second" if later_on == "first" else "first"
    metric_id = metric_of(tenant, "Helpful")
    for call_id in calls.values():
        scored(tenant, call_id, metric_id, "same")
    labelled(tenant, calls[earlier_on], metric_id, "earlier")
    labelled(tenant, calls[later_on], metric_id, "later")
    reparsed(tenant)
    left = the_one_left(tenant)
    [label] = labels_of(tenant, metric_id)
    assert (label["call_log_id"], label["comment"]) == (left, "label-later")
    assert [h["comment"] for h in label["history"]] == ["label-earlier"]
    [result] = [s for s in tenant.get(left)["scores"] if s["metric_id"] == metric_id]
    assert result["feedback"]["comment"] == "label-later"
    rows = pg("SELECT comment, archived_at IS NULL FROM human_labels WHERE project_id = :p AND conversation_id = :c ORDER BY comment",
              p=tenant.project_id, c=left)
    assert [tuple(r) for r in rows] == [("label-earlier", False), ("label-later", True)]


@pytest.mark.parametrize("changed", TWICE)
def test_the_labels_of_two_people_both_stay_active(tenant, monkeypatch, changed):
    first, second = twins(tenant, monkeypatch, changed)
    raw = f"cb_remask-second-reviewer-{tenant.project_id}"
    with session_scope() as db:
        db.add(ApiKey(project_id=tenant.project_id, name="second", prefix=raw[:7], key_hash=hash_token(raw), scope="admin"))
    metric_id = metric_of(tenant, "Helpful")
    for call_id in (first, second):
        scored(tenant, call_id, metric_id, "same")
    labelled(tenant, first, metric_id, "of-one")
    labelled(tenant, second, metric_id, "of-other", headers={"X-API-Key": raw})
    reparsed(tenant)
    left = the_one_left(tenant)
    assert sorted((x["call_log_id"], x["comment"]) for x in labels_of(tenant, metric_id)) == [(left, "label-of-one"), (left, "label-of-other")]


@pytest.mark.parametrize("changed", TWICE)
def test_one_issue_that_cites_both_conversations_cites_the_one_left_once(tenant, monkeypatch, changed):
    first, second = twins(tenant, monkeypatch, changed)
    issue_id = issue_of(tenant, "rude")
    cited(tenant, first, issue_id, "first")
    cited(tenant, second, issue_id, "second")
    assert issue_page(tenant, issue_id)[1] == 2
    reparsed(tenant)
    left = the_one_left(tenant)
    assert issue_page(tenant, issue_id) == ([left], 1)
    rows = pg("SELECT conversation_id FROM issue_conversations WHERE issue_id = :i AND detached_at IS NULL", i=issue_id)
    assert [r[0] for r in rows] == [left]
    [(held,)] = pg("SELECT evidence FROM issues WHERE id = :i", i=issue_id)
    assert [e["call_id"] for e in held] == [left]


# 4b: a session conversation stays the session's


@pytest.mark.parametrize("annotated", ["first", "second"])
@pytest.mark.parametrize("order", ["as_received", "session_first"])
@pytest.mark.parametrize("changed", ["trace_id", "both"])
def test_the_one_conversation_left_is_the_sessions(tenant, monkeypatch, changed, order, annotated):
    trace, tool_id = CHANGED[changed]
    traces(tenant, otlp(first_spans(trace, tool_id, session="")))
    [(first, _, _)] = conversations_of(tenant)
    mask_on(monkeypatch)
    traces(tenant, otlp(second_spans(trace)))  # a later export of the trace, now with a session id
    [(second, _, external_id)] = [c for c in conversations_of(tenant) if c[0] != first]
    assert external_id == SESSION
    metric_id, issue_id = metric_of(tenant, "Helpful"), issue_of(tenant, "rude")
    given(tenant, first if annotated == "first" else second, annotated, metric_id, issue_id)
    if order == "session_first":
        later = saved_payloads(tenant.project_id, "otlp_traces_json")[1][0].id
        pg("UPDATE raw_payloads SET received_at = received_at - interval '1 hour' WHERE id = :i", i=later)

    reparsed(tenant)
    left = the_one_left(tenant)
    assert [c[2] for c in conversations_of(tenant)] == [SESSION]
    assert sorted(s[3] for s in pg_spans(tenant)) == ["agent", "cancel_order", "http", "lookup_order", "refund_order"]
    assert len(ch_spans(tenant)) == 5
    said = str(view(tenant)[0]["transcript"])
    assert all(name in said for name in ("lookup_order", "cancel_order", "refund_order"))
    assert_holds(tenant, left, [annotated], [(annotated, metric_id, issue_id)])
    assert not leftovers(tenant, PHONE, EMAIL, OTHER_SUSPECT_SPAN, *old_ids(changed))
    assert not orphans(tenant)


# 6a: ClickHouse refuses the removal

REMOVAL = re.compile(rb"(?i)(?<![a-z_])(delete|truncate|drop(\s|\+|%20)+(part|partition))(?![a-z_])")
NO_MEMORY = b"Code: 241. DB::Exception: Memory limit (total) exceeded. (MEMORY_LIMIT_EXCEEDED)\n"


class Refuses(Proxy):
    """ClickHouse answers everything except a statement that removes rows: `cut` closes the connection, `error` answers as
    ClickHouse does when it is out of memory. Whichever code sends the statement, and whenever."""

    def __init__(self, url: str, how: str):
        super().__init__(url)
        self.how, self.refused = how, 0

    def _pipe(self, source, sink):
        with contextlib.suppress(OSError):
            asking = sink.getpeername()[1] == self.upstream[1]
            while data := source.recv(65536):
                if asking and REMOVAL.search(data):
                    self.refused += 1
                    if self.how == "error":
                        source.sendall(b"HTTP/1.1 500 Internal Server Error\r\nX-ClickHouse-Exception-Code: 241\r\n"
                                       b"Content-Type: text/plain\r\nConnection: close\r\nContent-Length: %d\r\n\r\n%s"
                                       % (len(NO_MEMORY), NO_MEMORY))
                    break
                sink.sendall(data)
        for s in (source, sink):
            with contextlib.suppress(OSError):
                s.shutdown(2)


@contextlib.contextmanager
def refusing(call_id: int, fault: str):
    """`down`: ClickHouse does not answer at all."""
    removing = ref(call_id)
    proxy = Refuses(settings.clickhouse_url, fault)
    with through(proxy):
        if fault == "down":
            proxy.stop()
        with pytest.raises(AnalyticsUnavailable):  # the fault is there
            analytics_store.delete_spans(removing, ["none"])
        yield proxy


def postgres(tenant: Tenant) -> dict[str, list[str]]:
    """What a re-parse that stores nothing leaves as it was: every table but the payloads' own and the system log."""
    return {t: rows for t, rows in pg_rows(tenant.project_id).items() if t not in ("raw_payloads", "activity")}


def wait_in_the_past(tenant: Tenant, **how_long) -> None:
    """The project's payloads arrived this much earlier: time passes."""
    pg("UPDATE raw_payloads SET received_at = received_at - make_interval(secs => :s) WHERE project_id = :p",
       s=timedelta(**how_long).total_seconds(), p=tenant.project_id)


def replayed(tenant: Tenant, monkeypatch) -> dict:
    """The worker's replay, for this project's payloads only."""
    async def not_scored(call_id: int) -> None:
        pass

    monkeypatch.setattr(scoring, "_score_and_alert", not_scored)
    pg("UPDATE raw_payloads SET status = 'not_stored' WHERE status = 'received' AND project_id <> :p", p=tenant.project_id)
    with session_scope() as db:
        return ingest.replay_unstored(db)


def assert_clean(client, tenant: Tenant, monkeypatch, body: bytes, changed: str) -> None:
    assert not leftovers(tenant, PHONE, EMAIL, *old_ids(changed))
    assert view(tenant) == as_received_masked(client, monkeypatch, body)
    live = {c[0] for c in conversations_of(tenant)}
    assert len(pg_spans(tenant)) == 3
    assert len([r for r in ch_rows(tenant.project_id)["conversation_steps"] if r["content_version"] == 0 and r["conversation_id"] in live]) == 3
    assert payload_statuses(tenant) == ["stored"]


REFUSED = [("span_id", SESSION), ("trace_id", SESSION), ("both", SESSION), ("trace_id", "")]
REFUSED_IDS = ["span_id", "trace_id", "both", "trace_as_id"]


@pytest.mark.parametrize("next_run", ["manual", "worker"])
@pytest.mark.parametrize("fault", ["cut", "error", "down"])
@pytest.mark.parametrize(("changed", "session"), REFUSED, ids=REFUSED_IDS)
def test_a_refused_removal_is_not_stored_and_the_next_run_finishes(client, tenant, monkeypatch, changed, session, fault, next_run):
    body = otlp(first_spans(*CHANGED[changed], session=session))
    traces(tenant, body)
    [(call_id, _, _)] = conversations_of(tenant)
    mask_on(monkeypatch)
    before = postgres(tenant)
    with refusing(call_id, fault):
        out = again(tenant)
    assert out["stored"] == 0 and out["failed"] + out["not_stored"] + out["unavailable"] == 1, out
    assert postgres(tenant) == before
    assert payload_statuses(tenant) != ["stored"]

    if next_run == "manual":
        reparsed(tenant)
    else:
        wait_in_the_past(tenant, minutes=10)
        replayed(tenant, monkeypatch)
    assert_clean(client, tenant, monkeypatch, body, changed)


def test_the_replay_picks_up_a_refused_payload_that_arrived_days_ago(client, tenant, monkeypatch):
    body = otlp(first_spans(PLAIN_TRACE, SUSPECT_SPAN))
    traces(tenant, body)
    [(call_id, _, _)] = conversations_of(tenant)
    wait_in_the_past(tenant, days=3)  # a re-parse is for payloads stored long ago
    mask_on(monkeypatch)
    with refusing(call_id, "cut"):
        assert again(tenant)["stored"] == 0
    wait_in_the_past(tenant, minutes=10)
    replayed(tenant, monkeypatch)
    assert_clean(client, tenant, monkeypatch, body, "span_id")


@pytest.mark.parametrize("fault", ["cut", "error", "down"])
@pytest.mark.parametrize("changed", ["span_id", "both"])
def test_a_removal_refused_to_the_replay_is_tried_again_by_the_replay(client, tenant, monkeypatch, changed, fault):
    body = otlp(first_spans(*CHANGED[changed]))
    traces(tenant, body)
    [(call_id, _, _)] = conversations_of(tenant)
    mask_on(monkeypatch)
    before = postgres(tenant)
    pg("UPDATE raw_payloads SET status = 'received' WHERE project_id = :p", p=tenant.project_id)  # arrived, never stored
    wait_in_the_past(tenant, minutes=10)
    with refusing(call_id, fault):
        assert replayed(tenant, monkeypatch)["stored"] == 0
    assert postgres(tenant) == before
    assert payload_statuses(tenant) != ["stored"]
    wait_in_the_past(tenant, minutes=10)
    replayed(tenant, monkeypatch)
    assert_clean(client, tenant, monkeypatch, body, changed)


@pytest.mark.parametrize("next_run", ["manual", "worker"])
@pytest.mark.parametrize("fault", [None, "cut", "error"], ids=["no_fault", "cut", "error"])
def test_no_old_id_stays_in_a_conversation_the_trace_moved_out_of(tenant, monkeypatch, fault, next_run):
    """Two traces of one session whose id is masked too; only the first trace's payload is parsed again."""
    traces(tenant, otlp(first_spans(PLAIN_TRACE, SUSPECT_SPAN, session=NUMBER_SESSION)))
    traces(tenant, otlp([tool(OTHER_PLAIN_TRACE, OTHER_PLAIN_SPAN, "", "other_tool", 20, NUMBER_SESSION, "other-in", "other-out")]))
    [(call_id, _, _)] = conversations_of(tenant)
    mask_on(monkeypatch)
    first = saved_payloads(tenant.project_id, "otlp_traces_json")[0][0].id
    pg("UPDATE raw_payloads SET status = 'failed' WHERE id = :i", i=first)
    if fault:
        before = postgres(tenant)
        with refusing(call_id, fault):
            out = again(tenant, status="failed")
        assert out["stored"] == 0, out
        assert postgres(tenant) == before
    if next_run == "manual":
        assert reparsed(tenant, status=["failed", "received", "not_stored"])["stored"] == 1
    else:
        pg("UPDATE raw_payloads SET status = 'received' WHERE id = :i AND status <> 'stored' AND :f", i=first, f=not fault)
        wait_in_the_past(tenant, minutes=10)
        assert replayed(tenant, monkeypatch)["stored"] == 1
    assert not leftovers(tenant, PHONE, EMAIL, SUSPECT_SPAN)
    assert sorted(s[3] for s in pg_spans(tenant)) == ["agent", "http", "lookup_order", "other_tool"]
    assert (OTHER_PLAIN_TRACE, OTHER_PLAIN_SPAN, "", "other_tool", "other-in", "other-out") in pg_spans(tenant)
    live = {c[0] for c in conversations_of(tenant)}
    assert len([r for r in ch_rows(tenant.project_id)["conversation_steps"] if r["content_version"] == 0 and r["conversation_id"] in live]) == 4


@pytest.mark.parametrize("fault", ["cut", "error", "down"])
@pytest.mark.parametrize("changed", TWICE)
def test_a_refused_removal_while_two_conversations_become_one_loses_nothing(tenant, monkeypatch, changed, fault):
    first, second = twins(tenant, monkeypatch, changed)
    made = [("first", metric_of(tenant, "Helpful"), issue_of(tenant, "rude")),
            ("second", metric_of(tenant, "Polite"), issue_of(tenant, "slow"))]
    for call_id, (tag, metric_id, issue_id) in zip((first, second), made, strict=True):
        given(tenant, call_id, tag, metric_id, issue_id)
    unmasked_one = saved_payloads(tenant.project_id, "otlp_traces_json")[0][0].id
    pg("UPDATE raw_payloads SET status = 'failed' WHERE id = :i", i=unmasked_one)
    before = postgres(tenant)
    with refusing(first, fault):
        out = again(tenant, status="failed")
    assert out["stored"] == 0, out
    assert postgres(tenant) == before
    reparsed(tenant, status=["failed", "received", "not_stored"])
    assert_holds(tenant, the_one_left(tenant), ["first", "second"], made)
    assert not orphans(tenant)


@contextlib.contextmanager
def commits_fail(project_id: int):
    """Postgres refuses, at commit, a transaction that writes or removes a span of this project."""
    pg("CREATE FUNCTION remask_refuse_commit() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
       f"IF (CASE WHEN TG_OP = 'DELETE' THEN OLD.project_id ELSE NEW.project_id END) = {int(project_id)} THEN "
       "RAISE EXCEPTION 'commit refused by the test'; END IF; RETURN NULL; END $$")
    try:
        pg("CREATE CONSTRAINT TRIGGER remask_refuse_commit AFTER INSERT OR UPDATE OR DELETE ON spans "
           "DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION remask_refuse_commit()")
        yield
    finally:
        pg("DROP FUNCTION remask_refuse_commit() CASCADE")


@pytest.mark.parametrize(("changed", "session"), REFUSED, ids=REFUSED_IDS)
def test_a_commit_that_fails_is_made_good_by_the_next_run(client, tenant, monkeypatch, changed, session):
    body = otlp(first_spans(*CHANGED[changed], session=session))
    traces(tenant, body)
    mask_on(monkeypatch)
    before = postgres(tenant)
    with commits_fail(tenant.project_id):
        out = again(tenant)
    assert out["stored"] == 0 and out["failed"] + out["not_stored"] + out["unavailable"] == 1, out
    assert postgres(tenant) == before
    reparsed(tenant)
    assert_clean(client, tenant, monkeypatch, body, changed)


# 10: a deleted conversation stays deleted


@pytest.mark.parametrize("masking", [False, True], ids=["masking_off", "masking_on"])
def test_a_conversation_deleted_under_its_old_id_does_not_come_back(client, tenant, monkeypatch, masking):
    traces(tenant, otlp(first_spans(PLAIN_TRACE, SUSPECT_SPAN, session=NUMBER_SESSION)))
    [(call_id, _, _)] = conversations_of(tenant)
    # a later export of another trace of the session, saved but not stored: ClickHouse was down
    late = otlp([tool(OTHER_PLAIN_TRACE, OTHER_PLAIN_SPAN, "", "other_tool", 20, NUMBER_SESSION, f"call {PHONE}", "other-out")])
    proxy = Proxy(settings.clickhouse_url)
    with through(proxy):
        proxy.stop()
        answer = client.post("/v1/traces", content=late, headers={**tenant.headers, "Content-Type": "application/json"})
        assert answer.status_code >= 500, answer.text
    assert [c[0] for c in conversations_of(tenant)] == [call_id]
    assert tenant.client.delete(f"/api/v1/calls/{call_id}", headers=tenant.headers).status_code == 200
    assert [s for s in payload_statuses(tenant) if s != "deleted"], "the payload the re-parse would read is still there"

    if masking:
        mask_on(monkeypatch)
    for _ in range(2):
        again(tenant)  # base counts a payload of a deleted conversation as "stored": what exists afterwards is what counts
        assert not conversations_of(tenant) and not pg_spans(tenant)
        assert not orphans(tenant)
