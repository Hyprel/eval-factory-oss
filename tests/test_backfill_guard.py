# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
""""Re-score recent conversations" pressed twice started two paid runs over the same conversations. A second
re-score of a metric while one runs is refused (409) and the page can tell one is running. Before a re-score the page
can say how many conversations it covers and how many judge-model calls that takes (none for a code metric)."""
import asyncio
import secrets
import threading
import time

import pytest
from background import worker  # noqa: F401
from app import loop_stages
from app.db import session_scope
from app.eval import engine
from app.main import app
from app.models import CallLog, Metric
from fastapi.testclient import TestClient
from conftest import sign_in

GATE = threading.Event()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Rescore {secrets.token_hex(3)}")
        yield c


@pytest.fixture(autouse=True)
def held(monkeypatch):
    """Each re-scored conversation waits for GATE, so a run stays in flight until the test lets it go."""
    seen: list[tuple[int, int]] = []

    async def evaluate(call_id, only_ids=None):
        seen.append((call_id, only_ids[0]))
        while not GATE.is_set():
            await asyncio.sleep(0.01)

    async def follow_up(call_ids):
        return None

    GATE.clear()
    monkeypatch.setattr(engine, "evaluate_call", evaluate)
    monkeypatch.setattr(loop_stages, "follow_up", follow_up)
    yield seen
    GATE.set()


def _setup(client, n_calls: int = 3) -> tuple[int, int]:
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        judge = Metric(project_id=pid, name=f"Judge {secrets.token_hex(3)}", slug=f"j_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                       prompt="Polite?\n\n{{transcript}}", pass_condition={"op": "==", "value": True})
        code = Metric(project_id=pid, name=f"Code {secrets.token_hex(3)}", slug=f"c_{secrets.token_hex(4)}", type="custom_code", eval_type="binary",
                      code="result = True", pass_condition={"op": "==", "value": True})
        db.add_all([judge, code])
        for _ in range(n_calls):
            db.add(CallLog(project_id=pid, source="api", external_id=f"r-{secrets.token_hex(4)}", transcript=[{"role": "agent", "content": "Hi."}]))
        db.flush()
        return judge.id, code.id


def _until(check, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


def test_a_second_rescore_of_the_same_metric_is_refused_while_the_first_runs(client, held):
    judge, code = _setup(client)
    first = client.post(f"/api/v1/metrics/{judge}/backfill", json={"calls": 50})
    assert first.status_code == 200, first.text
    n = first.json()["queued"]["calls"]
    assert n >= 3

    second = client.post(f"/api/v1/metrics/{judge}/backfill", json={"calls": 50})
    assert second.status_code == 409 and "already" in second.json()["detail"].lower()
    assert client.get(f"/api/v1/metrics/{judge}/backfill").json()["running"] is True

    # another metric is a different run, and may go at the same time
    assert client.post(f"/api/v1/metrics/{code}/backfill", json={"calls": 50}).status_code == 200

    GATE.set()
    _until(lambda: not client.get(f"/api/v1/metrics/{judge}/backfill").json()["running"])
    assert sum(1 for _, m in held if m == judge) == n  # each conversation scored once, not twice
    # done: it may run again
    assert client.post(f"/api/v1/metrics/{judge}/backfill", json={"calls": 50}).status_code == 200
    _until(lambda: not client.get(f"/api/v1/metrics/{judge}/backfill").json()["running"])


def test_the_estimate_says_how_many_conversations_and_judge_calls(client):
    GATE.set()
    judge, code = _setup(client)
    e = client.get(f"/api/v1/metrics/{judge}/backfill", params={"calls": 2}).json()
    assert e == {"calls": 2, "model_calls": 2, "running": False, "code_trigger": False, "several_per_call": True, "progress": None}
    full = client.get(f"/api/v1/metrics/{judge}/backfill").json()
    assert full["calls"] >= 3 and full["model_calls"] == full["calls"]
    # a code metric runs here, with no model
    none = client.get(f"/api/v1/metrics/{code}/backfill").json()
    assert (none["model_calls"], none["several_per_call"]) == (0, False)
    assert client.get(f"/api/v1/metrics/{judge}/backfill", params={"calls": 501}).status_code == 422


def test_the_estimate_reports_progress_and_the_finished_run(client, held):
    """while a re-score runs, GET /backfill says how many of its conversations are done; after, how many it did."""
    judge, _ = _setup(client, n_calls=3)
    before = client.get(f"/api/v1/metrics/{judge}/backfill", params={"calls": 3}).json()
    assert before["progress"] is None  # never re-scored in this process
    assert client.post(f"/api/v1/metrics/{judge}/backfill", json={"calls": 3}).status_code == 200
    running = client.get(f"/api/v1/metrics/{judge}/backfill", params={"calls": 3}).json()
    assert running["running"] is True
    assert running["progress"]["total"] == 3 and running["progress"]["done"] == 0 and running["progress"]["finished_at"] is None
    GATE.set()
    _until(lambda: not client.get(f"/api/v1/metrics/{judge}/backfill").json()["running"])
    done = client.get(f"/api/v1/metrics/{judge}/backfill").json()["progress"]
    assert done["done"] == 3 and done["total"] == 3 and done["finished_at"] and done["run"] >= 1


def test_the_estimate_says_a_code_trigger_may_skip_calls(client):
    """with a code trigger, the judge-model calls are an upper bound: calls the trigger skips cost nothing."""
    GATE.set()
    judge, code = _setup(client)
    with session_scope() as db:
        db.get(Metric, judge).trigger, db.get(Metric, judge).trigger_code = "code", "_result = False"
    e = client.get(f"/api/v1/metrics/{judge}/backfill", params={"calls": 2}).json()
    assert e["model_calls"] == 2 and e["code_trigger"] is True
    assert client.get(f"/api/v1/metrics/{code}/backfill").json()["code_trigger"] is False


@pytest.mark.parametrize("kind", ["llm_judge", "extract_code"])
def test_an_estimate_never_gives_a_number_of_judge_calls_as_an_upper_bound(client, kind):
    """A judge looks things up and is asked again, and a reply that cannot be read is asked for again: what bounds a run is
    the conversations, with or without a code trigger."""
    GATE.set()
    judge, _ = _setup(client)
    with session_scope() as db:
        db.get(Metric, judge).type = kind
    e = client.get(f"/api/v1/metrics/{judge}/backfill", params={"calls": 2}).json()
    assert (e["model_calls"], e["several_per_call"], e["code_trigger"]) == (2, True, False)
    [listed] = [m for m in client.get("/api/v1/metrics").json() if m["id"] == judge]
    assert listed["scoring"]["several_per_call"] is True
    with session_scope() as db:
        db.get(Metric, judge).trigger, db.get(Metric, judge).trigger_code = "code", "_result = False"
    e = client.get(f"/api/v1/metrics/{judge}/backfill", params={"calls": 2}).json()
    assert (e["several_per_call"], e["code_trigger"]) == (True, True)
