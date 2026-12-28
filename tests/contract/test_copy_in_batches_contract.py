# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The first copy into ClickHouse writes in batches (contract points 1 to 7).

Black box: `services.backfill.run` and `step`, rows of Postgres and ClickHouse, and the requests as they arrive at
ClickHouse (a proxy in front of it; the lean server keeps no query log)."""
from __future__ import annotations

import contextlib
import json
import os
import random
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote_plus

import pytest
from app import analytics_store, intake_mask
from app.config import settings
from app.db import engine, session_scope
from app.models import CallLog, Score, Span
from app.services import backfill, deletion, ingest
from app.services import scores as score_store
from b2_5_versions_support import new_metric, result, score
from sqlalchemy import text
from test_results_copy import client  # noqa: F401
from test_results_copy_release import start

sys.path.insert(0, str(Path(__file__).parent))
from test_b2_1_support import BACKEND, Proxy, ch, conversation, turn, with_address  # noqa: E402
from test_b2_1_support import ingest as intake  # noqa: E402
from test_b2_5_support import TABLES, Gate, clickhouse_down, in_clickhouse, one, pg, through  # noqa: E402

BEGAN = datetime(2026, 11, 3, 9, 0, tzinfo=timezone.utc)  # every conversation starts in this month
ENDED = "customer-ended-call"
LONG = "word " * 120_000  # 600 kB in one string: masking refuses it (more than 512 KiB)


# the proxy that counts


class Tap(Proxy):
    """Takes each HTTP request whole and keeps what every INSERT weighs. `allow`: after that many INSERTs the server
    is gone for this process, as if it had stopped. `on_insert(n)` runs before the n-th is passed on."""

    def __init__(self, url: str, *, allow: int | None = None, on_insert=None):
        super().__init__(url)
        self.allow, self.on_insert = allow, on_insert
        self.inserts: list[tuple[str, int]] = []  # (request line and the start of the body, bytes of the body)
        self.cut = threading.Event()
        self._count = threading.Lock()

    def _accept(self, listener):
        while True:
            try:
                made, _ = listener.accept()
                if listener is not self._listener:
                    made.close()
                    return
                server = socket.create_connection(self.upstream)
            except OSError:
                return
            self._open += [made, server]
            threading.Thread(target=self._requests, args=(made, server), daemon=True).start()
            threading.Thread(target=self._pipe, args=(server, made), daemon=True).start()

    def _requests(self, made, server):
        with contextlib.suppress(OSError, EOFError, ValueError):
            read = made.makefile("rb")
            while True:
                head = []
                while (line := read.readline()) not in (b"\r\n", b""):
                    head.append(line)
                if not line:
                    break
                fields = {k.strip().lower(): v.strip() for k, _, v in (h.decode("latin-1").partition(":") for h in head[1:])}
                sent, body = b"", b""
                if fields.get("transfer-encoding", "").lower() == "chunked":
                    while True:
                        size = read.readline()
                        piece = read.read(int(size.split(b";")[0], 16) + 2)
                        sent += size + piece
                        body += piece[:-2]
                        if int(size.split(b";")[0], 16) == 0:
                            break
                else:
                    sent = body = read.read(int(fields.get("content-length", 0)))
                said = unquote_plus(head[0].decode("latin-1") + " " + body[:4000].decode("latin-1"))
                if "INSERT INTO" in said.upper():
                    with self._count:
                        self.inserts.append((said[:1000], len(body)))
                        n = len(self.inserts)
                    if self.allow is not None and n > self.allow:
                        self.cut.set()
                        self.stop()
                        return
                    if self.on_insert:
                        self.on_insert(n)
                server.sendall(b"".join(head) + b"\r\n" + sent)
        for s in (made, server):
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)


# conversations as the previous release left them


def said(i: int, words: str = "") -> list[dict]:
    """Three turns, a tool call and its result, each different for each conversation."""
    return [
        {"role": "caller", "content": words or f"Where is order {i}?", "start_time": 0, "end_time": 1},
        {"role": "agent", "content": f"Let me look up order {i}.", "start_time": 1, "end_time": 2},
        {"role": "tool_call", "content": f"lookup({i})", "start_time": 2, "end_time": 2,
         "data": {"id": f"tc-{i}", "name": "lookup", "arguments": {"order": i}}},
        {"role": "tool_result", "content": f"shipped-{i}", "start_time": 3, "end_time": 3,
         "data": {"id": f"tc-{i}", "name": "lookup", "result": {"status": f"shipped-{i}"}}},
        {"role": "agent", "content": f"Order {i} has shipped.", "start_time": 4, "end_time": 5},
    ]


def values(i: int) -> tuple[int, int]:
    return 1 + i % 5, 1 + (i * 2 + 1) % 5


class Old:
    """`n` conversations in Postgres only, each with turns, a tool call, a span and a result of two metrics. The first
    metric was edited after the results were made: its live version is 2, so they count as results of version 2."""

    def __init__(self, client, n: int, *, transcript=None, metadata=None, explanation=None, span_input=None):  # noqa: F811
        self.client, self.pid = client, client.pid
        edited, kept = new_metric(client), new_metric(client)
        pg("UPDATE metrics SET scoring_version = version WHERE id = :m", m=edited)
        assert client.patch(f"/api/v1/metrics/{edited}", json={"prompt": "Rate the tone."}).status_code == 200
        self.metrics, self.versions = (edited, kept), {edited: 2, kept: 1}
        made = {(m, v): result(m, v, 1) for m in self.metrics for v in range(1, 6)}
        tag = secrets.token_hex(4)
        self.ids: list[int] = []
        self.of: dict[int, dict] = {}
        with session_scope() as db:
            for i in range(n):
                at = BEGAN + timedelta(minutes=i)
                mine = {
                    "i": i, "external_id": f"old-{tag}-{i}", "at": at, "duration": 30 + i % 7,
                    "transcript": (transcript or said)(i), "metadata": (metadata or (lambda i: {"ref": f"r-{i}", "crm": {"seat": i}}))(i),
                    "tags": [f"t{i % 3}"], "span_id": f"{i + 1:016x}", "trace_id": f"{i + 1:032x}",
                    "span_input": span_input(i) if span_input else f"prompt for order {i}",
                    "explanations": [explanation(i) if explanation else f"gave {v} for order {i}" for v in values(i)],
                }
                call = CallLog(project_id=self.pid, source="api", external_id=mine["external_id"], status="completed", environment="production",
                               started_at=at, transcript=mine["transcript"], call_metadata=mine["metadata"], tags=mine["tags"],
                               duration_s=mine["duration"], ended_reason=ENDED)
                db.add(call)
                db.flush()
                db.add(Span(project_id=self.pid, call_log_id=call.id, source="otel", trace_id=mine["trace_id"], span_id=mine["span_id"],
                            name="answer", kind="LLM", status="ok", start_time=at + timedelta(seconds=1), end_time=at + timedelta(seconds=2),
                            duration_ms=1000, model="model-1", input=mine["span_input"], output=f"answer for order {i}",
                            prompt_tokens=100 + i, completion_tokens=7, attributes={"order": str(i)}))
                for m, v, why in zip(self.metrics, values(i), mine["explanations"]):
                    db.add(Score(project_id=self.pid, call_log_id=call.id, **{**made[m, v], "explanation": why}))
                db.flush()
                score_store.refresh_call_outcome(db, call)
                self.ids.append(call.id)
                self.of[call.id] = mine
        start()  # the upgrade: the app starts, and the old results are to be copied

    # what is there

    def versions_stored(self) -> dict[int, int]:
        return dict(pg("SELECT id, content_version FROM call_logs WHERE project_id = :p", p=self.pid))

    def copied(self) -> list[int]:
        return sorted(i for i, v in self.versions_stored().items() if v)

    def rows(self, table: str) -> list[dict]:
        order = {"conversations": "conversation_id, content_version", "conversation_steps": "conversation_id, content_version, idx, step_key",
                 "eval_scores": "conversation_id, metric_id, scoring_version"}[table]
        return ch(f"SELECT * EXCEPT written_at FROM {table} FINAL WHERE project_id = {self.pid} ORDER BY {order}")

    def run_row(self):
        [row] = pg("SELECT id, status, metric_versions, scope FROM eval_runs WHERE project_id = :p AND live_key = :k", p=self.pid,
                   k=backfill.RESULTS_COPY)
        return row

    def nothing_counts_that_is_not_there(self) -> None:
        """Point 4: every conversation Postgres calls copied has all its rows, at that version."""
        held = {t: self.rows(t) for t in TABLES}
        for call_id, version in self.versions_stored().items():
            if not version:
                continue
            mine = {t: [r for r in held[t] if r["conversation_id"] == call_id] for t in TABLES}
            assert [r for r in mine["conversations"] if r["content_version"] == version], f"{call_id}: no summary"
            assert len([r for r in mine["conversation_steps"] if r["content_version"] == version]) == 5, f"{call_id}: steps missing"
            assert len([r for r in mine["conversation_steps"] if r["kind"] == "span"]) == 1, f"{call_id}: span missing"
            assert sorted(r["metric_id"] for r in mine["eval_scores"] if r["content_version"] == version) == sorted(self.metrics), f"{call_id}: results missing"

    def all_as_one_clean_run_leaves_them(self, *, stray: bool = False) -> None:
        """Point 2: every row, written down from the fixture. `stray`: rows of a broken-off write may lie beside them."""
        stored, run = self.versions_stored(), self.run_row()
        assert sorted(stored) == self.ids and all(stored.values()), "not every conversation is copied"
        assert len(set(stored.values())) == len(stored), "two conversations share a content version"
        held = {t: self.rows(t) for t in TABLES}
        if stray:
            held = {t: [r for r in held[t] if r["content_version"] in (stored.get(r["conversation_id"]), 0)] for t in TABLES}

        def second(at: datetime) -> str:
            return at.strftime("%Y-%m-%d %H:%M:%S")

        summaries, steps, results = [], [], []
        scored = {(r.call_log_id, r.metric_id): r for r in pg(
            "SELECT call_log_id, metric_id, metric_version, metric_name, metric_slug, created_at FROM scores WHERE project_id = :p", p=self.pid)}
        assert len(scored) == 2 * len(self.ids)
        for call_id in self.ids:
            m, version = self.of[call_id], stored[call_id]
            i, at = m["i"], m["at"]
            flat = {"ref": f"r-{i}", "crm.seat": str(i)}
            summaries.append({
                "project_id": self.pid, "conversation_id": call_id, "started_at": second(at),
                "ended_at": second(at + timedelta(seconds=m["duration"])), "content_version": version, "external_id": m["external_id"],
                "external_id_source": "provided", "source": "api", "channel": "voice", "environment": "production", "agent_id": 0,
                "agent_version": "", "end_reason": ENDED, "duration_ms": m["duration"] * 1000, "turn_count": 3, "ai_turn_count": 2,
                "human_turn_count": 0, "tool_call_count": 1, "tool_error_count": 0, "interrupted_count": 0, "has_human_handoff": 0,
                "has_recording": 0, "tokens_in": 100 + i, "tokens_out": 7, "tokens_reasoning": 0, "tokens_cached": 0, "cost_usd": 0,
                "tags": m["tags"], "metadata": flat})
            blank = {
                "project_id": self.pid, "conversation_id": call_id, "conversation_started_at": second(at), "role": "", "speaker_name": "",
                "content": "", "interrupted": None, "heard_content": "", "attachments": "[]", "author": "", "call_id": "", "tool_name": "",
                "arguments": "", "result": "", "result_status": "", "error": "", "query": "", "documents": "", "trace_id": "",
                "span_id": "", "parent_span_id": "", "span_name": "", "span_kind": "", "span_status": "", "span_started_at": None,
                "span_ended_at": None, "model": "", "tokens_in": None, "tokens_out": None, "tokens_reasoning": None, "tokens_cached": None,
                "cost_usd": None, "input": "", "output": "", "metadata": "{}"}
            micro = "%Y-%m-%d %H:%M:%S.%f"
            steps.append({**blank, "content_version": 0, "idx": 0, "step_key": f"{m['trace_id']}:{m['span_id']}", "kind": "span",
                          "start_ms": None, "end_ms": None, "trace_id": m["trace_id"], "span_id": m["span_id"], "span_name": "answer",
                          "span_kind": "LLM", "span_status": "ok", "span_started_at": (at + timedelta(seconds=1)).strftime(micro),
                          "span_ended_at": (at + timedelta(seconds=2)).strftime(micro), "model": "model-1", "tokens_in": 100 + i,
                          "tokens_out": 7, "input": m["span_input"], "output": f"answer for order {i}",
                          "metadata": {"attributes": {"order": str(i)}, "events": [], "step_metadata": {}}})
            words = [t["content"] for t in m["transcript"]]
            for idx, (kind, more) in enumerate((
                    ("turn", {"role": "user", "content": words[0]}), ("turn", {"role": "assistant", "content": words[1]}),
                    ("tool_call", {"call_id": f"tc-{i}", "tool_name": "lookup", "arguments": {"order": i}}),
                    ("tool_result", {"call_id": f"tc-{i}", "tool_name": "lookup", "result_status": "ok", "result": {"status": f"shipped-{i}"}}),
                    ("turn", {"role": "assistant", "content": words[4]})), start=1):
                began, ended = m["transcript"][idx - 1]["start_time"], m["transcript"][idx - 1]["end_time"]
                steps.append({**blank, "content_version": version, "idx": idx, "step_key": str(idx), "kind": kind, "start_ms": began * 1000,
                              "end_ms": ended * 1000, **more})
            for metric, value, why in sorted(zip(self.metrics, values(i), m["explanations"])):
                row = scored[call_id, metric]
                assert row.metric_version == self.versions[metric], f"Postgres: result of {call_id} has version {row.metric_version}"
                results.append({
                    "project_id": self.pid, "conversation_id": call_id, "conversation_started_at": second(at), "metric_id": metric,
                    "scoring_version": self.versions[metric], "target_step_idx": 0, "target_span_id": "", "run_id": run.id,
                    # a copied Postgres result: written by a person's copy run (rescore, so it counts, no scope), made before
                    # metrics had roles (observational, whatever the metric is now), and the judge looked nothing up
                    "run_kind": "rescore", "run_scope_id": 0, "role": "observational", "tools": "[]",
                    "content_version": version,"state": "pass" if value >= 3 else "fail", "has_rule": 1, "reason_code": "",
                    "value": str(value), "value_num": value, "explanation": why, "quotes": [], "metric_slug": row.metric_slug,
                    "metric_name": row.metric_name, "metric_type": "llm_judge", "eval_type": "score",
                    "engine_version": score_store.ENGINE_VERSION, "judge_model": "", "judge_tokens_in": 0, "judge_tokens_out": 0,
                    "latency_ms": 1, "agent_id": 0, "agent_version": "", "environment": "production", "channel": "voice", "source": "api",
                    "tags": m["tags"], "metadata": flat,
                    "created_at": row.created_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:19]})

        def parsed(row: dict) -> dict:
            out = dict(row)
            for name in ("arguments", "result", "metadata"):
                if isinstance(out.get(name), str) and out[name][:1] == "{" and (name != "metadata" or out[name] != "{}"):
                    out[name] = json.loads(out[name])
            return out

        def key(r: dict):
            return r["conversation_id"], r.get("content_version", 0), r.get("metric_id", 0), r.get("idx", 0)

        def same(table: str, got: list[dict], want: list[dict]) -> None:
            got, want = sorted(got, key=key), sorted(want, key=key)
            assert len(got) == len(want), f"{table}: {len(got)} rows, not {len(want)}"
            for g, w in zip(got, want):
                differ = {k: (g.get(k), w.get(k)) for k in {*g, *w} if g.get(k) != w.get(k)}
                assert not differ, f"{table}, conversation {w['conversation_id']}: (stored, expected) {differ}"

        same("conversations", held["conversations"], summaries)
        same("conversation_steps", [parsed(r) for r in held["conversation_steps"]], steps)
        made_from: dict[int, set[str]] = {}
        for r in held["eval_scores"]:
            details = json.loads(r.pop("details"))
            assert set(details) == {"inputs_sha256"} and len(details["inputs_sha256"]) == 64, details
            made_from.setdefault(r["conversation_id"], set()).add(details["inputs_sha256"])
            r["created_at"] = r["created_at"][:19]
        assert all(len(v) == 1 for v in made_from.values()) and len({next(iter(v)) for v in made_from.values()}) == len(self.ids)
        same("eval_scores", held["eval_scores"], results)

        assert run.status == "done" and {m: run.metric_versions[str(m)] for m in self.metrics} == self.versions  # beside the seeded ones
        assert (run.scope["through"], run.scope["failed"], run.scope["last_id"]) == (True, [], self.ids[-1]), run.scope
        assert backfill.remaining(self.pid) == 0


def in_thread(work, errors: list) -> threading.Thread:
    def safely():
        try:
            work()
        except BaseException as exc:  # noqa: BLE001 - looked at by the test
            errors.append(exc)

    thread = threading.Thread(target=safely, daemon=True)
    thread.start()
    return thread


@contextlib.contextmanager
def held(statement: str, **values):
    """Another connection holds a lock. Postgres ends it after 40 seconds, so nothing waits for ever."""
    conn = engine.connect()
    try:
        conn.execute(text("SET idle_in_transaction_session_timeout = '40s'"))
        conn.execute(text(statement), values)

        def release():
            with contextlib.suppress(Exception):
                conn.rollback()

        yield release
    finally:
        with contextlib.suppress(Exception):
            conn.rollback()
        conn.invalidate()
        conn.close()


def until(check, seconds: float, what: str) -> None:
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, what
        time.sleep(0.05)


def no_rows_of(old: Old, call_id: int) -> bool:
    return not any(r["conversation_id"] == call_id for t in TABLES for r in old.rows(t))


# 1, 2 and 8: few inserts, the same rows


def test_300_conversations_are_copied_with_at_most_30_inserts(client, record_property):  # noqa: F811
    old = Old(client, 300)
    with through(Tap(settings.clickhouse_url)) as tap:
        began = time.monotonic()
        assert backfill.run(old.pid) == 300
        took = time.monotonic() - began
    record_property("seconds", took)
    record_property("inserts", len(tap.inserts))
    print(f"\nMEASURED 300 conversations: {len(tap.inserts)} INSERT statements, {took:.1f} s")
    assert old.copied() == old.ids
    assert len(tap.inserts) <= 30, f"{len(tap.inserts)} INSERT statements"


def test_every_row_is_what_the_fixture_says(client):  # noqa: F811
    old = Old(client, 30)
    assert backfill.remaining(old.pid) == 30
    assert backfill.run(old.pid) == 30
    old.all_as_one_clean_run_leaves_them()
    before = {t: old.rows(t) for t in TABLES}, old.versions_stored()
    assert backfill.run(old.pid) == 0
    assert ({t: old.rows(t) for t in TABLES}, old.versions_stored()) == before


def test_the_job_leaves_the_same_rows(client):  # noqa: F811
    old = Old(client, 30)
    backfill.step(old.pid)
    old.all_as_one_clean_run_leaves_them()


def test_everything_copied_is_masked(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "pii_masking", True)
    digits = [f"98{random.randrange(10**8):08d}" for _ in range(12)]

    def phone(i: int) -> str:
        return f"+91 {digits[i][:5]} {digits[i][5:]}"

    old = Old(client, 12, transcript=lambda i: said(i, f"Call me back on {phone(i)} please."),
              metadata=lambda i: {"note": f"phone {phone(i)}"}, explanation=lambda i: f"The caller gave {phone(i)}.",
              span_input=lambda i: f"The number is {phone(i)}.")
    assert backfill.run(old.pid) == 12
    for i in range(12):
        for part in (digits[i], f"{digits[i][:5]} {digits[i][5:]}"):
            assert in_clickhouse(part) == [], f"conversation {i}: {part} reached ClickHouse"
    assert all(phone(i) in str(pg("SELECT transcript::text FROM call_logs WHERE id = :c", c=c)) for i, c in enumerate(old.ids)), "Postgres changed"
    assert [len(old.rows(t)) for t in TABLES] == [12, 72, 24]
    assert all("Call me back on" in r["content"] for r in old.rows("conversation_steps") if r["idx"] == 1)


# 3: one bad conversation costs only itself


@pytest.mark.parametrize("where", ["transcript", "explanation", "span"])
def test_one_that_cannot_be_masked_costs_only_itself(client, monkeypatch, where):  # noqa: F811
    monkeypatch.setattr(settings, "pii_masking", True)
    bad = 7
    old = Old(client, 20,
              transcript=(lambda i: said(i, LONG if i == bad else "")) if where == "transcript" else None,
              explanation=(lambda i: LONG if i == bad else f"gave {i}") if where == "explanation" else None,
              span_input=(lambda i: LONG if i == bad else f"prompt {i}") if where == "span" else None)
    odd = old.ids[bad]
    assert backfill.run(old.pid) == 19
    assert old.copied() == [c for c in old.ids if c != odd]
    assert backfill.remaining(old.pid) == 1 and old.run_row().scope["failed"] == [odd] and old.run_row().status == "running"
    assert no_rows_of(old, odd)
    old.nothing_counts_that_is_not_there()
    if where == "transcript":
        pg("UPDATE call_logs SET transcript = CAST(:t AS json) WHERE id = :c", c=odd, t=json.dumps(said(bad)))
    elif where == "explanation":
        pg("UPDATE scores SET explanation = 'short' WHERE call_log_id = :c", c=odd)
    else:
        pg("UPDATE spans SET input = 'short' WHERE call_log_id = :c", c=odd)
    assert backfill.run(old.pid) == 1
    assert old.copied() == old.ids and backfill.remaining(old.pid) == 0 and old.run_row().status == "done"
    old.nothing_counts_that_is_not_there()


def test_one_that_intake_holds_throughout_is_left_and_tried_again(client):  # noqa: F811
    old = Old(client, 20)
    busy = old.ids[5]
    with held("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))", k=f"{old.pid}:{old.of[busy]['external_id']}"):
        done, errors = [], []
        copying = in_thread(lambda: done.append(backfill.run(old.pid)), errors)
        copying.join(35)
        assert not copying.is_alive(), "the copy waits for a conversation that someone else holds"
    assert not errors and done == [19], (errors, done)
    assert old.copied() == [c for c in old.ids if c != busy] and no_rows_of(old, busy)
    assert backfill.remaining(old.pid) == 1 and old.run_row().scope["failed"] == [busy]
    assert backfill.run(old.pid) == 1
    old.all_as_one_clean_run_leaves_them()


# 4: nothing counts as copied that is not


def test_with_clickhouse_away_nothing_counts_as_copied(client):  # noqa: F811
    old = Old(client, 20)
    with clickhouse_down(), contextlib.suppress(Exception):
        backfill.run(old.pid)
    assert old.copied() == [] and backfill.remaining(old.pid) == 20
    backfill.run(old.pid)
    old.all_as_one_clean_run_leaves_them()


@pytest.mark.parametrize("allow", [1, 2, 3, 5, 9])
def test_clickhouse_stopping_in_the_middle(client, allow):  # noqa: F811
    old = Old(client, 30)
    with through(Tap(settings.clickhouse_url, allow=allow)) as tap:
        with contextlib.suppress(Exception):
            backfill.run(old.pid)
    old.nothing_counts_that_is_not_there()
    if not tap.cut.is_set():  # fewer inserts than that: it was not cut
        assert old.copied() == old.ids
    backfill.run(old.pid)
    old.nothing_counts_that_is_not_there()
    old.all_as_one_clean_run_leaves_them(stray=True)


def test_postgres_refusing_one_conversation_in_the_middle(client):  # noqa: F811
    old = Old(client, 30)
    pg("CREATE OR REPLACE FUNCTION copy_refused() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'refused'; END $$")
    pg(f"CREATE TRIGGER copy_refused BEFORE UPDATE OF content_version ON call_logs FOR EACH ROW WHEN (NEW.id = {old.ids[13]}) "
       "EXECUTE FUNCTION copy_refused()")
    try:
        with contextlib.suppress(Exception):
            backfill.run(old.pid)
        assert old.ids[13] not in old.copied()
        old.nothing_counts_that_is_not_there()
    finally:
        pg("DROP TRIGGER copy_refused ON call_logs")
        pg("DROP FUNCTION copy_refused()")
    backfill.run(old.pid)
    old.all_as_one_clean_run_leaves_them(stray=True)


@pytest.mark.parametrize("at", [1, 3, 4])
def test_the_process_killed_in_the_middle(client, at):  # noqa: F811
    old = Old(client, 30)
    reached, forever = threading.Event(), threading.Event()

    def hold(n: int) -> None:
        if n >= at:
            reached.set()
            forever.wait(90)

    proxy = Tap(settings.clickhouse_url, on_insert=hold)
    proxy.start()
    child = None
    try:
        url = with_address(settings.clickhouse_url, "127.0.0.1", proxy.port)
        child = subprocess.Popen([sys.executable, "-c", f"from app.services import backfill; backfill.run({old.pid})"], cwd=BACKEND,
                                 env={**os.environ, "CLICKHOUSE_URL": url, "PII_MASKING": "false", "PYTHONPATH": str(BACKEND)},
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        end = time.monotonic() + 60
        while not reached.wait(0.1):
            if child.poll() is not None:
                assert child.returncode == 0, child.stdout.read().decode()[-3000:]
                break  # it was done before that many inserts
            assert time.monotonic() < end, "the child sent no insert"
        if child.poll() is None:
            child.send_signal(signal.SIGKILL)
        child.wait(20)
    finally:
        forever.set()
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(20)
        proxy.stop()
    old.nothing_counts_that_is_not_there()
    backfill.run(old.pid)
    old.nothing_counts_that_is_not_there()
    old.all_as_one_clean_run_leaves_them(stray=True)


# 5: no deadlock, no long wait


def test_a_conversation_whose_row_is_held_holds_up_no_other(client):  # noqa: F811
    old = Old(client, 20)
    busy = old.ids[5]
    others = [c for c in old.ids if c != busy]
    errors: list = []
    with held("SELECT id FROM call_logs WHERE id = :c FOR UPDATE", c=busy) as release:
        copying = in_thread(lambda: backfill.run(old.pid), errors)
        until(lambda: set(others) <= set(old.copied()), 20, f"held up: only {len(old.copied())} of 19 were copied while one row is held")
        assert busy not in old.copied()
        release()
        copying.join(40)
        assert not copying.is_alive(), "the copy did not end after the row was let go"
    assert not errors, errors
    backfill.run(old.pid)
    old.all_as_one_clean_run_leaves_them()


def test_intake_scoring_a_rescore_and_a_delete_go_on_while_a_batch_is_written(client):  # noqa: F811
    old = Old(client, 30)
    edited, kept = old.metrics
    gone, resent, scored = old.ids[1], old.ids[2], old.ids[3]
    errors: list = []

    def delete():
        with session_scope() as db:
            deletion.delete_conversation(db, gone, reason="user")

    def send_again():
        intake(old.pid, conversation([turn(1, "user", "Something new.", 0, 1)], old.of[resent]["external_id"],
                                     started_at=old.of[resent]["at"], environment="production"))

    def score_one():
        score(scored, result(kept, 5))

    def rescore():
        answer = client.patch(f"/api/v1/metrics/{kept}", json={"pass_condition": {"op": ">=", "value": 5}})
        assert answer.status_code == 200, answer.text

    with through(Gate(settings.clickhouse_url, r"INSERT INTO\s+\S*eval_scores")) as gate:
        copying = in_thread(lambda: backfill.run(old.pid), errors)
        assert gate.hit.wait(30), "nothing was copied"
        others = [in_thread(work, errors) for work in (delete, send_again, score_one, rescore)]
        time.sleep(1.5)
        gate.open()
        for thread in (copying, *others):
            thread.join(40)
            assert not thread.is_alive(), "they wait for each other"
    assert not errors, errors
    backfill.step(old.pid)
    assert gone not in old.versions_stored() and backfill.remaining(old.pid) == 0
    assert all(old.versions_stored().values())
    assert {r["conversation_id"] for r in old.rows("conversations")} == set(old.ids) - {gone}
    newest = max((r for r in old.rows("conversations") if r["conversation_id"] == resent), key=lambda r: r["content_version"])
    assert newest["content_version"] == old.versions_stored()[resent] and newest["turn_count"] == 1
    [latest] = [r for r in old.rows("eval_scores") if r["conversation_id"] == scored and r["metric_id"] == kept and r["scoring_version"] == 1]
    assert latest["value"] == "5"


def test_masking_is_done_while_nothing_is_locked(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "pii_masking", True)
    old = Old(client, 12)
    masked, locked = [], []

    def looking(real):
        def mask(project_id, *args):
            if project_id == old.pid:
                masked.append(1)
                with engine.connect() as conn:
                    try:
                        conn.execute(text("SELECT id FROM call_logs WHERE project_id = :p FOR UPDATE NOWAIT"), {"p": old.pid})
                    except Exception as exc:  # noqa: BLE001 - somebody holds one
                        locked.append(type(exc).__name__)
                    conn.rollback()
                time.sleep(0.05)
            return real(project_id, *args)

        return mask

    monkeypatch.setattr(intake_mask, "mask_record", looking(intake_mask.mask_record))
    monkeypatch.setattr(intake_mask, "mask_delivery", looking(intake_mask.mask_delivery))
    assert backfill.run(old.pid) == 12
    assert masked, "nothing was masked"
    assert not locked, f"{len(locked)} of {len(masked)} maskings ran while a conversation was locked"


# 6: bounded memory


def test_long_conversations_do_not_add_up_in_one_insert(client):  # noqa: F811
    """40 of 2 MB, 80 MB of text. The contract names no limit: no INSERT may carry half of it."""
    rng = random.Random(7)

    def long(i: int) -> list[dict]:
        steps = said(i)
        for n in (0, 1, 4):  # words no compression shrinks much
            steps[n]["content"] = f"{i} " + " ".join(secrets.token_urlsafe(48) for _ in range(10_300)) + f" {rng.random()}"
        return steps

    old = Old(client, 40, transcript=long)
    with through(Tap(settings.clickhouse_url)) as tap:
        assert backfill.run(old.pid) == 40
    largest = max(size for _, size in tap.inserts)
    print(f"\nMEASURED 40 x 2 MB: {len(tap.inserts)} INSERT statements, the largest {largest / 1e6:.1f} MB on the wire")
    assert old.copied() == old.ids
    assert largest < 40e6, f"one INSERT of {largest / 1e6:.0f} MB"
    stored = ch(f"SELECT count() AS n, sum(length(content)) AS chars FROM conversation_steps FINAL WHERE project_id = {old.pid} AND kind = 'turn'")
    assert stored[0]["n"] == 120 and stored[0]["chars"] > 75e6


# 7: run, step, halt and going on as before


def test_step_told_to_halt_or_out_of_time_copies_nothing_and_queues_itself(client, monkeypatch):  # noqa: F811
    old = Old(client, 10)
    halt = threading.Event()
    halt.set()
    queued = "SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'copy_results' AND status = 'todo' AND args->>'project_id' = :p"
    minute = backfill.STEP_S
    assert minute == 60
    for halted, step_s in ((halt, minute), (None, -1)):
        pg("DELETE FROM procrastinate_jobs")
        monkeypatch.setattr(backfill, "STEP_S", step_s)
        backfill.step(old.pid, halted)
        assert old.copied() == [] and backfill.remaining(old.pid) == 10
        assert one(queued, p=str(old.pid)) == 1 and old.run_row().scope.get("failed", []) == []
    monkeypatch.setattr(backfill, "STEP_S", minute)
    backfill.step(old.pid)
    old.all_as_one_clean_run_leaves_them()


def test_halted_in_the_middle_it_goes_on_where_it_stopped(client):  # noqa: F811
    old = Old(client, 250)
    halt = threading.Event()
    with through(Tap(settings.clickhouse_url, on_insert=lambda n: halt.set())):
        backfill.step(old.pid, halt)
    done = old.copied()
    before = old.versions_stored()
    old.nothing_counts_that_is_not_there()
    assert backfill.remaining(old.pid) >= 250 - len(done) and old.run_row().scope.get("failed", []) == []
    assert old.run_row().status == "running"
    assert backfill.run(old.pid) == 250 - len(done)
    assert {c: old.versions_stored()[c] for c in done} == {c: before[c] for c in done}, "copied a second time"
    old.all_as_one_clean_run_leaves_them()


def test_ordinary_intake_still_lets_the_server_collect_its_inserts(client):  # noqa: F811
    old = Old(client, 5)
    backfill.run(old.pid)
    analytics_store.reset()
    with through(Tap(settings.clickhouse_url)) as tap:
        with session_scope() as db:
            ingest.lock(db, old.pid, "new-one")
        intake(old.pid, conversation([turn(1, "user", "Hello.", 0, 1)], "new-one", environment="production"))
    assert tap.inserts and all("async_insert=1" in said_ and "wait_for_async_insert=1" in said_ for said_, _ in tap.inserts), tap.inserts
