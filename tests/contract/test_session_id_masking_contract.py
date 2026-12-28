# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Turning masking on does not cost a conversation its notes when its session id looks like a phone number: the masked
session is the conversation filed under the id it had before. The number in a test's comment is its point in the
contract. Every id is fixed, and every phone number and address is synthetic."""
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import timedelta

import pytest
from app.config import settings
from app.connectors.otlp import OtlpJson
from app.db import Base, engine, session_scope
from app.enums import SourceRunStartedBy, SourceRunStatus
from app.models import ApiKey, Source
from app.security import hash_token
from app.services import retention
from app.services.pull import PullFailed
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError
from test_remask_spans_contract import (  # noqa: F401 - helpers and fixtures
    EARLIER,
    LATER,
    OTHER_PLAIN_SPAN,
    OTHER_PLAIN_TRACE,
    PLAIN_SPAN,
    PLAIN_TRACE,
    SESSION,
    SUSPECT_SPAN,
    SUSPECT_TRACE,
    Proxy,
    Tenant,
    again,
    assert_holds,
    ch,
    ch_rows,
    ch_spans,
    cited,
    client,
    comparable_rows,
    conversations_of,
    delete_the_only_conversation,
    first_spans,
    given,
    issue_of,
    issue_page,
    mask_on,
    metric_of,
    noted,
    notes_of,
    orphans,
    otlp,
    payload_statuses,
    pg,
    pg_spans,
    postgres,
    protobuf_of,
    refusing,
    reparsed,
    replayed,
    saved_payloads,
    scored,
    shape,
    stores,
    tenant,
    tool,
    traces,
    unmasked,
    vapi_messages,
    vapi_stored,
    wait_in_the_past,
)
from test_b2_1_support import BACKEND
from test_b2_5_support import through
from test_pull_sdk import LISTED, NOW, make_source, runs
from test_pull_sdk import run as pull_run

NUMBER, OTHER_NUMBER = "9876501234", "9876501235"
PLUS, OTHER_PLUS = "+919876501234", "+919876501235"
MAIL, OTHER_MAIL = "qa.session.one@example.test", "qa.session.two@example.test"
FIRST_NAMES, NEW_NAMES = ["agent", "http", "lookup_order"], ["other_tool"]


def mask_off(monkeypatch) -> None:
    monkeypatch.setattr(settings, "pii_masking", False)


def first_export(session: str = NUMBER, trace: str = PLAIN_TRACE, span_id: str = PLAIN_SPAN) -> bytes:
    return otlp(first_spans(trace, span_id, session=session))


def new_trace_spans(session: str = NUMBER) -> list[dict]:
    return [tool(OTHER_PLAIN_TRACE, OTHER_PLAIN_SPAN, "", "other_tool", 20, session, "other-in", "other-out")]


def new_export(session: str = NUMBER) -> bytes:
    return otlp(new_trace_spans(session))


def post(tenant: Tenant, body: bytes, headers: dict | None = None):
    return tenant.client.post("/v1/traces", content=body, headers={**(headers or tenant.headers), "Content-Type": "application/json"})


def stand_in(client, monkeypatch, session: str = NUMBER) -> str:
    """The external id a project that receives `session` with masking on files it under. Leaves masking on."""
    mask_on(monkeypatch)
    other = Tenant(client)
    traces(other, first_export(session))
    [(_, _, external_id)] = conversations_of(other)
    assert external_id != session, f"masking leaves {session!r} alone"
    return external_id


def annotated(tenant: Tenant, body: bytes, tag: str = "first", known: tuple = ()) -> tuple[int, list[tuple[str, int, int]]]:
    """`body` stored, and a result, a label, a note and an issue link given to the conversation it made."""
    before = {c[0] for c in conversations_of(tenant)} | set(known)
    traces(tenant, body)
    [call_id] = [c[0] for c in conversations_of(tenant) if c[0] not in before]
    metric_id, issue_id = metric_of(tenant, f"Helpful {tag}"), issue_of(tenant, f"rude {tag}")
    given(tenant, call_id, tag, metric_id, issue_id)
    return call_id, [(tag, metric_id, issue_id)]


def names(tenant: Tenant) -> list[str]:
    return sorted(s[3] for s in pg_spans(tenant))


def assert_one(tenant: Tenant, external_id: str, spans: list[str], tags: list[str], made: list) -> int:
    held = conversations_of(tenant)
    assert [(source, ext) for _, source, ext in held] == [("otel", external_id)], held
    call_id = held[0][0]
    assert names(tenant) == sorted(spans)
    assert len(ch_spans(tenant)) == len(spans)
    assert_holds(tenant, call_id, tags, made)
    assert not orphans(tenant)
    return call_id


def act(tenant: Tenant, monkeypatch, how: str) -> list[str]:
    """What happens once masking is on. Returns the span names the project then has."""
    if how == "repeat":
        traces(tenant, first_export())
    elif how == "new_trace":
        traces(tenant, new_export())
        return FIRST_NAMES + NEW_NAMES
    elif how == "both":
        traces(tenant, otlp(first_spans(PLAIN_TRACE, PLAIN_SPAN, session=NUMBER) + new_trace_spans()))
        return FIRST_NAMES + NEW_NAMES
    elif how == "reparse":
        reparsed(tenant)
    elif how == "replay":
        pg("UPDATE raw_payloads SET status = 'received' WHERE project_id = :p", p=tenant.project_id)
        wait_in_the_past(tenant, minutes=10)
        assert replayed(tenant, monkeypatch)["stored"] == 1
    return FIRST_NAMES


HOW = ["repeat", "new_trace", "both", "reparse", "replay"]


# 1: the conversation under the old id is the conversation under the new one


@pytest.mark.parametrize("how", HOW)
def test_the_conversation_under_the_old_id_keeps_everything_under_the_new_one(client, tenant, monkeypatch, how):
    _, made = annotated(tenant, first_export())
    new = stand_in(client, monkeypatch)
    spans = act(tenant, monkeypatch, how)
    assert_one(tenant, new, spans, ["first"], made)


@pytest.mark.parametrize("how", ["repeat", "new_trace"])
def test_sending_it_again_changes_nothing_more_and_a_reparse_keeps_it(client, tenant, monkeypatch, how):
    _, made = annotated(tenant, first_export())
    new = stand_in(client, monkeypatch)
    spans = act(tenant, monkeypatch, how)
    call_id = assert_one(tenant, new, spans, ["first"], made)
    act(tenant, monkeypatch, how)
    assert assert_one(tenant, new, spans, ["first"], made) == call_id
    reparsed(tenant)
    assert_one(tenant, new, spans, ["first"], made)


@pytest.mark.parametrize("key", ["gen_ai.conversation.id", "langfuse.session.id", "hyprel.session_id"])
def test_every_way_of_naming_a_session_is_followed(client, tenant, monkeypatch, key):
    def keyed(body: bytes) -> bytes:
        return body.replace(b'"session.id"', f'"{key}"'.encode())

    _, made = annotated(tenant, keyed(first_export()))
    mask_on(monkeypatch)
    other = Tenant(client)
    traces(other, keyed(first_export()))
    [(_, _, new)] = conversations_of(other)
    assert new != NUMBER
    traces(tenant, keyed(new_export()))
    assert_one(tenant, new, FIRST_NAMES + NEW_NAMES, ["first"], made)


def test_a_protobuf_export_is_followed(client, tenant, monkeypatch):
    def send(body: bytes) -> None:
        answer = client.post("/v1/traces", content=protobuf_of(body), headers={**tenant.headers, "Content-Type": "application/x-protobuf"})
        assert answer.status_code == 200, answer.text

    send(first_export())
    [(call_id, _, _)] = conversations_of(tenant)
    metric_id, issue_id = metric_of(tenant, "Helpful"), issue_of(tenant, "rude")
    given(tenant, call_id, "first", metric_id, issue_id)
    new = stand_in(client, monkeypatch)
    send(first_export())
    assert_one(tenant, new, FIRST_NAMES, ["first"], [("first", metric_id, issue_id)])


@pytest.mark.parametrize("how", ["repeat", "new_trace", "reparse"])
def test_a_trace_id_that_masking_replaces_too_leaves_one_conversation_on_a_reparse(client, tenant, monkeypatch, how):
    body = first_export(trace=SUSPECT_TRACE, span_id=SUSPECT_SPAN)
    _, made = annotated(tenant, body)
    new = stand_in(client, monkeypatch)
    spans = FIRST_NAMES
    if how == "repeat":
        traces(tenant, body)
    elif how == "new_trace":
        traces(tenant, new_export())
        spans = FIRST_NAMES + NEW_NAMES
    reparsed(tenant)
    assert_one(tenant, new, spans, ["first"], made)


def test_the_reparse_command_does_the_same(client, tenant, monkeypatch):
    _, made = annotated(tenant, first_export())
    new = stand_in(client, monkeypatch)
    env = {**os.environ, "PII_MASKING": "true", "PIIMASK_TAG_KEY": settings.piimask_tag_key}
    ran = subprocess.run([sys.executable, "-m", "app.reparse", "--apply", "--project", str(tenant.project_id)], cwd=BACKEND, env=env,
                         capture_output=True, text=True, timeout=180)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert NUMBER not in ran.stdout + ran.stderr  # 7
    assert_one(tenant, new, FIRST_NAMES, ["first"], made)


# 2: a conversation under the new id exists too


def one_under_each_id(client, tenant: Tenant, monkeypatch) -> tuple[str, int, int]:
    """A conversation under the new id (a trace received masked) and then one under the old (received with masking off)."""
    new = stand_in(client, monkeypatch)
    traces(tenant, new_export())
    [(second, _, external_id)] = conversations_of(tenant)
    assert external_id == new
    mask_off(monkeypatch)
    traces(tenant, first_export())
    [first] = [c[0] for c in conversations_of(tenant) if c[0] != second]
    return new, first, second


def merge(tenant: Tenant, monkeypatch, how: str) -> list[str]:
    mask_on(monkeypatch)
    third = [tool("1f2e3d4c5b6a79880f1e2d3c4b5a6978", "0a1b2c3d4e5f6a7b", "", "third_tool", 40, NUMBER, "third-in", "third-out")]
    if how == "repeat_old":
        traces(tenant, first_export())
    elif how == "repeat_new":
        traces(tenant, new_export())
    elif how == "new_trace":
        traces(tenant, otlp(third))
        return FIRST_NAMES + NEW_NAMES + ["third_tool"]
    else:
        reparsed(tenant)
    return FIRST_NAMES + NEW_NAMES


MERGES = ["repeat_old", "repeat_new", "new_trace", "reparse"]


@pytest.mark.parametrize("how", MERGES)
def test_two_conversations_become_one_with_what_both_had(client, tenant, monkeypatch, how):
    new, first, second = one_under_each_id(client, tenant, monkeypatch)
    made = []
    for call_id, tag in ((first, "first"), (second, "second")):
        metric_id, issue_id = metric_of(tenant, f"Helpful {tag}"), issue_of(tenant, f"rude {tag}")
        given(tenant, call_id, tag, metric_id, issue_id)
        made.append((tag, metric_id, issue_id))
    spans = merge(tenant, monkeypatch, how)
    assert_one(tenant, new, spans, ["first", "second"], made)


@pytest.mark.parametrize("later_on", ["old", "new"])
@pytest.mark.parametrize("how", MERGES)
def test_of_two_results_the_later_stays_and_one_issue_cites_once(client, tenant, monkeypatch, how, later_on):
    new, first, second = one_under_each_id(client, tenant, monkeypatch)
    calls = {"old": first, "new": second}
    metric_id, issue_id = metric_of(tenant, "Helpful"), issue_of(tenant, "rude")
    scored(tenant, calls["new" if later_on == "old" else "old"], metric_id, "earlier", value=True, at=EARLIER)
    scored(tenant, calls[later_on], metric_id, "later", value=False, at=LATER)
    for call_id, tag in ((first, "first"), (second, "second")):
        cited(tenant, call_id, issue_id, tag)
    merge(tenant, monkeypatch, how)
    [(left, _, external_id)] = conversations_of(tenant)
    assert external_id == new
    [result] = [s for s in tenant.get(left)["scores"] if s["metric_id"] == metric_id]
    assert (result["explanation"], result["value"]) == ("gave-later", False)
    assert issue_page(tenant, issue_id) == ([left], 1)
    assert not orphans(tenant)


# 3: a deleted conversation stays deleted


def assert_nothing(tenant: Tenant) -> None:
    assert not conversations_of(tenant), conversations_of(tenant)
    assert not pg_spans(tenant)
    assert not orphans(tenant)


@pytest.mark.parametrize("how", ["repeat", "new_trace", "both", "reparse"])
def test_a_conversation_deleted_under_its_old_id_does_not_come_back(tenant, monkeypatch, how):
    traces(tenant, first_export())
    delete_the_only_conversation(tenant)
    mask_on(monkeypatch)
    act(tenant, monkeypatch, how)
    assert_nothing(tenant)
    again(tenant)
    assert_nothing(tenant)


@pytest.mark.parametrize("session", [NUMBER, SESSION, ""], ids=["number_session", "session", "trace_as_id"])
def test_a_trace_deleted_under_its_old_trace_id_does_not_come_back_from_a_live_export(tenant, monkeypatch, session):
    body = first_export(session, trace=SUSPECT_TRACE)
    traces(tenant, body)
    delete_the_only_conversation(tenant)
    mask_on(monkeypatch)
    traces(tenant, body)
    assert_nothing(tenant)
    again(tenant)
    assert_nothing(tenant)


# 4: deleting the result finds every payload


@pytest.mark.parametrize("how", ["repeat", "new_trace", "reparse"])
def test_deleting_the_resulting_conversation_finds_all_its_payloads(tenant, monkeypatch, how):
    traces(tenant, first_export())
    mask_on(monkeypatch)
    act(tenant, monkeypatch, how)
    delete_the_only_conversation(tenant)
    assert set(payload_statuses(tenant)) <= {"deleted"}, payload_statuses(tenant)
    again(tenant)
    assert_nothing(tenant)


# 5: two sessions never become one

PAIRS = {"numbers": (NUMBER, OTHER_NUMBER), "plus": (PLUS, OTHER_PLUS), "plus_and_bare": (PLUS, NUMBER), "emails": (MAIL, OTHER_MAIL)}


@pytest.mark.parametrize("how", ["repeat", "new_trace", "reparse"])
@pytest.mark.parametrize("pair", list(PAIRS))
def test_two_different_sessions_stay_two(tenant, monkeypatch, pair, how):
    one, two = PAIRS[pair]
    bodies = [first_export(one), new_export(two)]
    first, made_first = annotated(tenant, bodies[0], "first")
    second, made_second = annotated(tenant, bodies[1], "second")
    mask_on(monkeypatch)
    if how == "repeat":
        for body in bodies:
            traces(tenant, body)
    elif how == "new_trace":
        traces(tenant, otlp([tool("1f2e3d4c5b6a79880f1e2d3c4b5a6978", "0a1b2c3d4e5f6a7b", "", "one_more", 40, one, "a", "b")]))
        traces(tenant, otlp([tool("2f2e3d4c5b6a79880f1e2d3c4b5a6978", "1a1b2c3d4e5f6a7b", "", "two_more", 40, two, "c", "d")]))
    else:
        reparsed(tenant)
    held = conversations_of(tenant)
    assert len(held) == 2 and len({c[2] for c in held}) == 2, held
    assert not {c[2] for c in held} & {one, two}, held
    of = {tag: {r[0] for r in pg("SELECT name FROM spans WHERE call_log_id = :c", c=call_id)}
          for tag, call_id in (("first", notes_on(tenant, "note-first")), ("second", notes_on(tenant, "note-second")))}
    extra = ({"one_more"}, {"two_more"}) if how == "new_trace" else (set(), set())
    assert of == {"first": set(FIRST_NAMES) | extra[0], "second": set(NEW_NAMES) | extra[1]}
    for tag, made in (("first", made_first), ("second", made_second)):
        assert_holds(tenant, notes_on(tenant, f"note-{tag}"), [tag], made)


def notes_on(tenant: Tenant, note: str) -> int:
    [call_id] = [c[0] for c in conversations_of(tenant) if note in notes_of(tenant, c[0])]
    return call_id


# 6: only this project's OTLP conversations


@pytest.mark.parametrize("how", ["repeat", "new_trace", "reparse"])
def test_a_platform_conversation_under_the_old_id_stays_as_it_is(tenant, monkeypatch, how):
    call_id = vapi_stored(tenant, NUMBER, vapi_messages())
    noted(tenant, call_id, "platform")
    before = shape(call_id)
    mask_on(monkeypatch)
    if how == "reparse":
        mask_off(monkeypatch)
        traces(tenant, new_export("another-session"))
        mask_on(monkeypatch)
        reparsed(tenant, source="otel")
    else:
        traces(tenant, first_export() if how == "repeat" else new_export())
    assert (call_id, "vapi", NUMBER) in conversations_of(tenant)
    assert notes_of(tenant, call_id) == ["note-platform"]
    assert shape(call_id) == before


@pytest.mark.parametrize("how", ["repeat", "new_trace", "reparse"])
def test_another_projects_conversation_with_the_same_id_stays(client, tenant, monkeypatch, how):
    other = Tenant(client)
    traces(tenant, first_export())
    annotated(other, first_export())
    mask_on(monkeypatch)

    def of_other() -> tuple:
        return comparable_rows(other.project_id), {t: sorted(map(str, rows)) for t, rows in ch_rows(other.project_id, final="").items()}

    before = of_other()
    act(tenant, monkeypatch, how)
    assert of_other() == before


def ingest_headers(tenant: Tenant) -> dict:
    raw = f"cb_session-ingest-{tenant.project_id}"
    with session_scope() as db:
        db.add(ApiKey(project_id=tenant.project_id, name="ingest", prefix=raw[:7], key_hash=hash_token(raw), scope="ingest"))
    return {"X-API-Key": raw}


@pytest.mark.parametrize("how", ["repeat", "new_trace"])
def test_an_ingest_key_cannot_touch_a_conversation_it_could_not_touch_before(tenant, monkeypatch, how):
    call_id, made = annotated(tenant, first_export())
    pg("UPDATE call_logs SET intake = false WHERE id = :c", c=call_id)  # not the intake API's to change
    key = ingest_headers(tenant)

    def its() -> tuple:
        row = pg("SELECT external_id, source, intake, content_version, metadata::text FROM call_logs WHERE id = :c", c=call_id)
        spans = pg("SELECT trace_id, span_id, name, input, output, attributes::text FROM spans WHERE call_log_id = :c ORDER BY span_id", c=call_id)
        return [tuple(r) for r in row], [tuple(r) for r in spans]

    before = its()
    mask_on(monkeypatch)
    for _ in range(2):
        answer = post(tenant, first_export() if how == "repeat" else new_export(), headers=key)
        assert answer.status_code in ((409,) if how == "repeat" else (200, 409)), answer.text
        assert its() == before
    assert_holds(tenant, call_id, ["first"], made)


# 7: the old id is written nowhere new


def rows_holding(project_id: int, needle: str) -> set[tuple[str, str]]:
    """(table, id) of every row of the project that holds `needle`, without the system log, which a thread writes late."""
    found = set()
    with session_scope() as db:
        for table in Base.metadata.sorted_tables:
            if "project_id" not in table.c or table.name == "activity":
                continue
            for row in db.execute(select(table).where(table.c.project_id == project_id)):
                held = dict(row._mapping)
                if needle in str(held):
                    found.add((table.name, str(held.get("id", held))))
    return found


@pytest.mark.parametrize("fault", [None, "down"], ids=["no_fault", "clickhouse_down"])
@pytest.mark.parametrize("how", ["repeat", "new_trace", "reparse"])
def test_the_old_id_is_written_nowhere_new(tenant, monkeypatch, caplog, capsys, how, fault):
    annotated(tenant, first_export())
    [(call_id, _, _)] = conversations_of(tenant)
    before = rows_holding(tenant.project_id, NUMBER)
    mask_on(monkeypatch)
    said = []

    def run() -> None:
        if how == "reparse":
            said.append(str(again(tenant)))
        else:
            said.append(post(tenant, first_export() if how == "repeat" else new_export()).text)

    with caplog.at_level(logging.DEBUG):
        caplog.clear()
        if fault:
            with refusing(call_id, fault):
                run()
        run()
    printed = capsys.readouterr()
    logged = [r.getMessage() + str(r.exc_text or "") + str(r.exc_info[1] if r.exc_info else "") for r in caplog.records]
    assert not [line for line in [*logged, *said, printed.out, printed.err] if NUMBER in line]
    assert rows_holding(tenant.project_id, NUMBER) - before == set()
    assert NUMBER not in [c[2] for c in conversations_of(tenant)]


# 8: ClickHouse away, and two exports at once


def unchanged_by_a_refusal(tenant: Tenant) -> dict:
    """`postgres`, without the key's row: every request writes when the key was last used."""
    return {t: rows for t, rows in postgres(tenant).items() if t != "api_keys"}


@pytest.mark.parametrize("fault", ["down", "cut", "error"])
@pytest.mark.parametrize("how", ["repeat", "new_trace", "both"])
def test_an_export_without_clickhouse_is_completed_by_sending_it_again(client, tenant, monkeypatch, how, fault):
    call_id, made = annotated(tenant, first_export())
    new = stand_in(client, monkeypatch)
    body = {"repeat": first_export(), "new_trace": new_export(),
            "both": otlp(first_spans(PLAIN_TRACE, PLAIN_SPAN, session=NUMBER) + new_trace_spans())}[how]
    before = unchanged_by_a_refusal(tenant)
    with refusing(call_id, fault):
        answer = post(tenant, body)
    if fault == "down":
        assert answer.status_code == 503, answer.text
    else:  # only removals are refused
        assert answer.status_code in (200, 503), answer.text
    if answer.status_code != 200:
        assert unchanged_by_a_refusal(tenant) == before
    traces(tenant, body)
    spans = FIRST_NAMES if how == "repeat" else FIRST_NAMES + NEW_NAMES
    held = conversations_of(tenant)
    assert [c[2] for c in held] == [new], held
    assert names(tenant) == sorted(spans)
    assert_holds(tenant, held[0][0], ["first"], made)
    if fault == "down":
        assert_one(tenant, new, spans, ["first"], made)


@pytest.mark.parametrize("fault", ["down", "cut", "error"])
def test_two_conversations_becoming_one_without_clickhouse_lose_nothing(client, tenant, monkeypatch, fault):
    new, first, second = one_under_each_id(client, tenant, monkeypatch)
    made = []
    for call_id, tag in ((first, "first"), (second, "second")):
        metric_id, issue_id = metric_of(tenant, f"Helpful {tag}"), issue_of(tenant, f"rude {tag}")
        given(tenant, call_id, tag, metric_id, issue_id)
        made.append((tag, metric_id, issue_id))
    mask_on(monkeypatch)
    before = unchanged_by_a_refusal(tenant)
    with refusing(first, fault):
        answer = post(tenant, first_export())
    assert answer.status_code in ((503,) if fault == "down" else (200, 503)), answer.text
    if answer.status_code != 200:
        assert unchanged_by_a_refusal(tenant) == before
    traces(tenant, first_export())
    held = conversations_of(tenant)
    assert [c[2] for c in held] == [new], held
    assert names(tenant) == sorted(FIRST_NAMES + NEW_NAMES)
    assert_holds(tenant, held[0][0], ["first", "second"], made)


def test_a_reparse_without_clickhouse_is_finished_by_the_next(client, tenant, monkeypatch):
    call_id, made = annotated(tenant, first_export())
    new = stand_in(client, monkeypatch)
    before = postgres(tenant)
    with refusing(call_id, "down"):
        assert again(tenant)["stored"] == 0
    assert postgres(tenant) == before
    reparsed(tenant)
    assert_one(tenant, new, FIRST_NAMES, ["first"], made)


def test_exports_of_one_session_at_the_same_time_neither_deadlock_nor_lose_anything(stores):
    """Two app processes on one database, so that two exports really run side by side."""
    stores.migrate()
    project = stores.project()
    headers = {"X-API-Key": stores.api_key(project), "Content-Type": "application/json"}
    masking = {"PII_MASKING": "true", "PIIMASK_TAG_KEY": "remask-contract-key"}
    sessions = [f"98765012{n:02d}" for n in range(40, 48)]

    def bodies(n: int, session: str) -> list[bytes]:
        a, b = f"{n + 1:x}{PLAIN_TRACE[1:]}", f"{n + 1:x}{OTHER_PLAIN_TRACE[1:]}"
        old = first_spans(a, PLAIN_SPAN, session=session)
        more = [tool(b, OTHER_PLAIN_SPAN, "", "other_tool", 20, session, "other-in", "other-out")]
        return [otlp(old), otlp(more), otlp(old + more), otlp(more + old)]

    def send(http, body: bytes, gate: threading.Barrier, got: list) -> None:
        gate.wait(60)
        got.append(http.post("/v1/traces", content=body, headers=headers))

    with stores.server() as (plain, _):
        for n, session in enumerate(sessions):
            assert plain.post("/v1/traces", content=bodies(n, session)[0], headers=headers).status_code == 200
            call_id = stores.one("SELECT id FROM call_logs WHERE project_id = :p AND external_id = :e", p=project, e=session)
            assert plain.post(f"/api/v1/calls/{call_id}/sme", json={"reason": f"note-{n}"}, headers=headers).status_code == 200
    with stores.server(**masking) as (one, _), stores.server(**masking) as (two, _):
        for n, session in enumerate(sessions):
            old, more, both, reversed_ = bodies(n, session)
            for pair in ((old, more), (both, reversed_)):
                gate, got = threading.Barrier(2), []
                threads = [threading.Thread(target=send, args=(http, body, gate, got)) for http, body in zip((one, two), pair, strict=True)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(120)
                assert [a.status_code for a in got] == [200, 200], [a.text[:300] for a in got]
    held = stores.sql("SELECT c.id, c.external_id, count(s.id) FROM call_logs c LEFT JOIN spans s ON s.call_log_id = c.id "
                      "WHERE c.project_id = :p GROUP BY c.id ORDER BY c.id", p=project)
    assert [r[2] for r in held] == [4] * len(sessions), held
    assert not {r[1] for r in held} & set(sessions), held
    notes = stores.sql("SELECT call_log_id, reason FROM sme_notes WHERE project_id = :p ORDER BY reason", p=project)
    assert sorted(r[1] for r in notes) == sorted(f"note-{n}" for n in range(len(sessions))), notes
    assert {r[0] for r in notes} == {r[0] for r in held}


# 9: nothing to follow


def counted(monkeypatch) -> Counter:
    seen: Counter = Counter()
    decode = OtlpJson.decode

    def watched(self, raw: bytes):
        seen[bytes(raw)] += 1
        return decode(self, raw)

    monkeypatch.setattr(OtlpJson, "decode", watched)
    return seen


@pytest.mark.parametrize(("masking", "session"), [(False, NUMBER), (True, SESSION)], ids=["masking_off", "id_left_alone"])
@pytest.mark.parametrize("how", ["repeat", "new_trace", "reparse"])
def test_nothing_changes_and_no_body_is_decoded_twice(tenant, monkeypatch, masking, session, how):
    body = first_export(session)
    call_id, made = annotated(tenant, body)
    if masking:
        mask_on(monkeypatch)
    seen = counted(monkeypatch)
    if how == "reparse":
        reparsed(tenant)
    else:
        traces(tenant, body if how == "repeat" else new_export(session))
    assert seen and max(seen.values()) == 1, list(seen.values())
    if not masking:
        assert sum(seen.values()) == 1
    assert conversations_of(tenant) == [(call_id, "otel", session)]
    assert names(tenant) == sorted(FIRST_NAMES + (NEW_NAMES if how == "new_trace" else []))
    assert_holds(tenant, call_id, ["first"], made)


# Revision 2
# 3a: a living conversation wins over a deletion mark


def third_export(session: str = NUMBER) -> bytes:
    return otlp([tool("1f2e3d4c5b6a79880f1e2d3c4b5a6978", "0a1b2c3d4e5f6a7b", "", "third_tool", 40, session, "third-in", "third-out")])


def arrived_unstored(tenant: Tenant, body: bytes) -> None:
    """`body` received and saved, but not stored: ClickHouse does not answer."""
    proxy = Proxy(settings.clickhouse_url)
    with through(proxy):
        proxy.stop()
        answer = post(tenant, body)
        assert answer.status_code == 503, answer.text


def deleted(tenant: Tenant, by: str, *call_ids: int) -> None:
    """These conversations deleted by a person, or by the project's retention limit."""
    if by == "person":
        for call_id in call_ids:
            assert tenant.client.delete(f"/api/v1/calls/{call_id}", headers=tenant.headers).status_code == 200
    else:
        # the fixed spans are all old: the conversations that are to stay count as new while the limit runs. A doomed one
        # keeps its start, which its ClickHouse rows are filed by
        kept = [tuple(r) for r in pg("SELECT id, started_at FROM call_logs WHERE project_id = :p", p=tenant.project_id) if r[0] not in call_ids]
        for call_id, _ in kept:
            pg("UPDATE call_logs SET started_at = now() WHERE id = :c", c=call_id)
        pg("UPDATE projects SET retention_days = 30 WHERE id = :p", p=tenant.project_id)
        with session_scope() as db:
            retention.delete_expired(db)
        pg("UPDATE projects SET retention_days = NULL WHERE id = :p", p=tenant.project_id)
        for call_id, at in kept:
            pg("UPDATE call_logs SET started_at = :at WHERE id = :c", at=at, c=call_id)
    assert not {c[0] for c in conversations_of(tenant)} & set(call_ids)


BY = ["person", "retention"]


@pytest.mark.parametrize("by", BY)
@pytest.mark.parametrize("how", ["live", "reparse"])
def test_the_masked_half_of_a_split_session_lives_on_when_the_old_half_is_deleted(client, tenant, monkeypatch, how, by):
    new, first, second = one_under_each_id(client, tenant, monkeypatch)
    metric_id, issue_id = metric_of(tenant, "Helpful"), issue_of(tenant, "rude")
    given(tenant, second, "second", metric_id, issue_id)
    if how == "reparse":
        arrived_unstored(tenant, third_export())  # saved unmasked: it names the old id
    deleted(tenant, by, first)
    mask_on(monkeypatch)
    if how == "live":
        traces(tenant, third_export())
    else:
        reparsed(tenant)
    assert [c[1:] for c in conversations_of(tenant)] == [("otel", new)], conversations_of(tenant)
    assert names(tenant) == sorted(NEW_NAMES + ["third_tool"])
    assert len(ch_spans(tenant)) == 2
    assert_holds(tenant, conversations_of(tenant)[0][0], ["second"], [("second", metric_id, issue_id)])


@pytest.mark.parametrize("by", BY)
@pytest.mark.parametrize("how", ["live", "reparse"])
def test_a_living_conversation_under_the_old_id_wins_over_a_mark_for_that_id(client, tenant, monkeypatch, how, by):
    call_id, made = annotated(tenant, first_export())
    # another source's conversation under the same id. A platform's report would join the OTLP one, so it gets the id here
    platform = vapi_stored(tenant, "platform-call", vapi_messages())
    pg("UPDATE call_logs SET external_id = :e WHERE id = :c", e=NUMBER, c=platform)
    if how == "reparse":
        arrived_unstored(tenant, new_export())
    deleted(tenant, by, platform)  # leaves a mark for the old id; the OTLP conversation is alive
    assert [c[0] for c in conversations_of(tenant)] == [call_id]
    new = stand_in(client, monkeypatch)
    if how == "live":
        traces(tenant, new_export())
    else:
        reparsed(tenant)
    assert [c[1:] for c in conversations_of(tenant)] == [("otel", new)], conversations_of(tenant)
    assert names(tenant) == sorted(FIRST_NAMES + NEW_NAMES)
    assert len(ch_spans(tenant)) == 4
    assert_holds(tenant, conversations_of(tenant)[0][0], ["first"], made)


@pytest.mark.parametrize("by", BY)
@pytest.mark.parametrize("how", ["live", "reparse"])
def test_with_nothing_alive_under_either_id_the_session_stays_deleted(client, tenant, monkeypatch, how, by):
    _, first, second = one_under_each_id(client, tenant, monkeypatch)
    if how == "reparse":
        arrived_unstored(tenant, third_export())
    deleted(tenant, by, first, second)
    mask_on(monkeypatch)
    if how == "live":
        traces(tenant, third_export())
    again(tenant)
    assert_nothing(tenant)


# 8a: a live merge while another transaction holds an issue that cites both, then asks for them


def someone_waits_for_a_lock() -> bool:
    return bool(pg("SELECT 1 FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'"))


@pytest.mark.parametrize("how", ["repeat_old", "new_trace"])
def test_a_live_merge_does_not_end_in_a_500_when_an_issue_is_held(client, tenant, monkeypatch, how):
    new, first, second = one_under_each_id(client, tenant, monkeypatch)
    made = []
    for call_id, tag in ((first, "first"), (second, "second")):
        metric_id, issue_id = metric_of(tenant, f"Helpful {tag}"), issue_of(tenant, f"rude {tag}")
        given(tenant, call_id, tag, metric_id, issue_id)
        made.append((tag, metric_id, issue_id))
    shared = issue_of(tenant, "shared")
    cited(tenant, first, shared, "first")
    cited(tenant, second, shared, "second")
    mask_on(monkeypatch)
    body = first_export() if how == "repeat_old" else third_export()
    answers: list = []
    export = threading.Thread(target=lambda: answers.append(post(tenant, body)), daemon=True)
    with engine.connect() as other:
        held = other.begin()
        other.execute(text("SET LOCAL lock_timeout = '15s'"))
        other.execute(text("UPDATE issues SET updated_at = updated_at WHERE id = :i"), {"i": shared})
        export.start()
        end = time.monotonic() + 30
        while export.is_alive() and not someone_waits_for_a_lock() and time.monotonic() < end:
            time.sleep(0.02)
        try:  # what `evidence.add_evidence` does next: the conversations, as the foreign key locks them
            other.execute(text("SELECT id FROM call_logs WHERE id IN (:a, :b) ORDER BY id FOR KEY SHARE"), {"a": first, "b": second})
            held.commit()
        except OperationalError:
            held.rollback()
    export.join(60)
    assert not export.is_alive(), "the export never ended"
    [answer] = answers
    assert answer.status_code in (200, 503), answer.text
    if answer.status_code == 503:
        assert saved_payloads(tenant.project_id, "otlp_traces_json")[-1][0].status == "received"
        wait_in_the_past(tenant, minutes=10)
        replayed(tenant, monkeypatch)
    spans = FIRST_NAMES + NEW_NAMES + ([] if how == "repeat_old" else ["third_tool"])
    assert_one(tenant, new, spans, ["first", "second"], made)
    assert issue_page(tenant, shared) == ([conversations_of(tenant)[0][0]], 1)


# 11: a pull source delivers the traces


def pulled(tenant: Tenant, folder, body: bytes, hours: int = 0, source_id: int = 0):
    """One run of a pull source that delivers `body`: a new source, or `source_id` again. Returns (source id, last run)."""
    (folder / "traced.py").write_text(LISTED.replace("yield from self.build(config.rows, config)", "yield OtlpTraces(payload=config.rows[0])")
                                      .replace("import Conversation,", "import OtlpTraces, Conversation,"))
    config = {"rows": [json.loads(body)]}
    if source_id:
        with session_scope() as db:
            db.get_one(Source, source_id).config = config
    else:
        source_id = make_source(tenant.project_id, "listed", config, evaluate=False)
    pull_run(source_id, folder, now=NOW + timedelta(hours=hours), started_by=SourceRunStartedBy.MANUAL)
    return source_id, runs(source_id)[-1]


@pytest.mark.parametrize("how", ["repeat", "new_trace"])
def test_a_pulled_trace_keeps_the_old_conversations_note_score_and_label(client, tenant, monkeypatch, tmp_path, how):
    _, made = annotated(tenant, first_export())
    new = stand_in(client, monkeypatch)
    body, spans = (first_export(), FIRST_NAMES) if how == "repeat" else (new_export(), FIRST_NAMES + NEW_NAMES)
    source_id, run = pulled(tenant, tmp_path, body)
    assert (run.status, run.error) == (SourceRunStatus.DONE, "")
    call_id = assert_one(tenant, new, spans, ["first"], made)
    _, run = pulled(tenant, tmp_path, body, hours=1, source_id=source_id)
    assert (run.status, run.error) == (SourceRunStatus.DONE, "")
    assert assert_one(tenant, new, spans, ["first"], made) == call_id


@pytest.mark.parametrize("how", ["repeat", "new_trace"])
def test_a_pulled_trace_does_not_bring_back_a_conversation_deleted_under_its_old_id(tenant, monkeypatch, tmp_path, how):
    traces(tenant, first_export())
    delete_the_only_conversation(tenant)
    mask_on(monkeypatch)
    _, run = pulled(tenant, tmp_path, first_export() if how == "repeat" else new_export())
    assert run.status == SourceRunStatus.DONE, run.error
    assert_nothing(tenant)


@pytest.mark.parametrize("how", ["repeat", "new_trace"])
def test_a_pull_without_clickhouse_is_completed_by_the_next_run(client, tenant, monkeypatch, tmp_path, how):
    call_id, made = annotated(tenant, first_export())
    new = stand_in(client, monkeypatch)
    body, spans = (first_export(), FIRST_NAMES) if how == "repeat" else (new_export(), FIRST_NAMES + NEW_NAMES)
    source_id = 0

    def attempt(hours: int) -> None:
        nonlocal source_id
        try:
            source_id, _ = pulled(tenant, tmp_path, body, hours=hours, source_id=source_id)
        except PullFailed:
            source_id = pg("SELECT id FROM sources WHERE project_id = :p", p=tenant.project_id)[0][0]

    with refusing(call_id, "down"):
        attempt(0)
    assert runs(source_id)[-1].status == SourceRunStatus.FAILED
    assert conversations_of(tenant) == [(call_id, "otel", NUMBER)]
    assert_holds(tenant, call_id, ["first"], made)
    attempt(1)
    assert runs(source_id)[-1].status == SourceRunStatus.DONE, runs(source_id)[-1].error
    assert_one(tenant, new, spans, ["first"], made)
