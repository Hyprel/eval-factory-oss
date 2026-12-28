# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A late trace rebuilds an OpenTelemetry conversation's metadata from all its spans; it must not wipe the keys the
server keeps there (the loop's examined mark, the link time, a move's stash, the transcription summary)."""
from app.db import session_scope
from app.models import CallLog
from test_otel import client, conversation, export, hex_id, key, openinference_exchange, send  # noqa: F401 - fixtures

KEPT = {"loop_examined": "2026-12-16T10:00:00+00:00", "linked_at": "2026-12-16T09:00:00+00:00",
        "moved_from": {"7": {"loop_examined": "x", "linked_at": None, "evidence": []}}, "stt_debug": {"fallback": {"reason": "", "used": False}}}


def test_a_late_trace_keeps_the_servers_metadata(client, key):
    session = f"late-{hex_id(4)}"
    _, first = openinference_exchange(session, "Where is my order?", "It shipped.")
    assert send(client, key, export(first)).status_code == 200
    cid = conversation(client, session)["id"]
    with session_scope() as db:
        call = db.get(CallLog, cid)
        call.call_metadata = {**(call.call_metadata or {}), **KEPT}
    _, second = openinference_exchange(session, "Send it to my office?", "Done.", at_ms=10_000, root_io=False)
    assert send(client, key, export(second)).status_code == 200
    meta = conversation(client, session)["metadata"]
    assert meta["trace_count"] == 2  # rebuilt from the spans ...
    assert {k: meta[k] for k in KEPT} == KEPT  # ... and the server's keys survive
