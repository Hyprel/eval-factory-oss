# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The one-off made-up turn times backfill: ElevenLabs calls stored with made-up turn end times lose them and their latency, their
code metrics are re-scored (free, no model calls), LLM-judge scores are left alone, and the verdict is refreshed."""
import secrets

import pytest
from app.db import session_scope
from app.latency_backfill import backfill_elevenlabs_latency
from app.main import app
from app.models import CallLog, Metric, Score
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

FLAT = [  # how ElevenLabs calls were stored before the fix: every turn ends where it starts
    {"role": "agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 0.0},
    {"role": "caller", "content": "I want to check my balance for my savings account.", "start_time": 3.0, "end_time": 3.0},
    {"role": "tool_call", "content": "balance()", "start_time": 8.0, "end_time": 8.0, "data": {"name": "balance"}},
    {"role": "agent", "content": "Sure, one moment.", "start_time": 9.0, "end_time": 9.0},
]
TIMED = [
    {"role": "caller", "content": "hi", "start_time": 1.0, "end_time": 2.0},
    {"role": "agent", "content": "hello", "start_time": 2.8, "end_time": 4.0},
]
BOGUS = {"source": "caller_observed", "turn_ms": [6000], "avg_ms": 6000, "p50_ms": 6000, "p95_ms": 6000, "max_ms": 6000}


@pytest.fixture()
def project():
    with TestClient(app) as c:
        sign_in(c, f"Backfill {secrets.token_hex(3)}")
        project_id = c.get("/api/v1/auth/me").json()["project"]["id"]
        agent_id = c.post("/api/v1/agents", json={"name": "EL", "provider": "elevenlabs"}).json()["id"]
    with session_scope() as db:
        latency = db.scalars(select(Metric).where(Metric.project_id == project_id, Metric.builtin_key == "response_latency")).one()
        judge = Metric(project_id=project_id, name="Polite", slug=f"polite_{secrets.token_hex(3)}", type="llm_judge", eval_type="binary",
                       prompt="Was the agent polite?\n\n{{transcript}}", role="deciding")
        db.add(judge)
        db.flush()
        ids = {"project": project_id, "agent": agent_id, "latency_metric": latency.id, "judge": judge.id}

        def call(key, source, transcript, lat, scored=True):
            c = CallLog(project_id=project_id, agent_id=agent_id, source=source, external_id=f"{key}-{secrets.token_hex(3)}", status="completed",
                        transcript=[dict(t) for t in transcript], latency=dict(lat), duration_s=10, success=False if scored else None)
            db.add(c)
            db.flush()
            if scored:
                db.add(Score(project_id=project_id, call_log_id=c.id, metric_id=latency.id, metric_name=latency.name, metric_slug=latency.slug,
                             metric_type="custom_code", eval_type="numeric", value=6000, passed=False, explanation="Average 6000 ms"))
                db.add(Score(project_id=project_id, call_log_id=c.id, metric_id=judge.id, metric_name="Polite", metric_slug=judge.slug,
                             metric_type="llm_judge", eval_type="binary", value=True, passed=True, explanation="judge said polite"))
            return c.id

        ids["bogus"] = call("bogus", "elevenlabs", FLAT, BOGUS)
        ids["unscored"] = call("unscored", "elevenlabs", FLAT, BOGUS, scored=False)
        ids["timed"] = call("timed", "elevenlabs", TIMED, {"turn_ms": [800]})
        ids["vapi"] = call("vapi", "vapi", FLAT, BOGUS)
        ids["fixed"] = call("fixed", "elevenlabs", [{**t, "end_time": None} if t["role"] in ("agent", "caller") else t for t in FLAT], {})
    return ids


def _call(cid):
    with session_scope() as db:
        c = db.get(CallLog, cid)
        scores = {s.metric_slug: s.as_dict() for s in db.scalars(select(Score).where(Score.call_log_id == cid))}
        return c.as_dict(), scores


def _mine(report, project):
    return report.get(project["project"]) or {"calls": 0, "rescored": 0}


async def test_dry_run_reports_and_writes_nothing(project):
    report = await backfill_elevenlabs_latency(dry_run=True, project_id=project["project"])
    assert _mine(report, project)["calls"] == 2  # bogus and unscored
    call, scores = _call(project["bogus"])
    assert call["latency"] == BOGUS and call["transcript"][0]["end_time"] == 0.0 and call["success"] is False


async def test_backfill_fixes_bogus_calls_only_and_is_idempotent(project):
    report = await backfill_elevenlabs_latency(project_id=project["project"])
    assert _mine(report, project) == {"calls": 2, "rescored": 1, "verdicts_changed": 1}

    call, scores = _call(project["bogus"])
    assert call["latency"] == {}
    assert [t["end_time"] for t in call["transcript"]] == [None, None, 8.0, None]  # tool turns keep their instant
    lat = next(s for s in scores.values() if s["metric_id"] == project["latency_metric"])
    assert lat["status"] == "not_applicable" and lat["passed"] is None
    judge = next(s for s in scores.values() if s["metric_id"] == project["judge"])
    assert judge["explanation"] == "judge said polite" and judge["passed"] is True  # never re-judged
    assert call["success"] is True  # the false latency failure is gone

    unscored, unscored_scores = _call(project["unscored"])
    assert unscored["latency"] == {} and unscored_scores == {} and unscored["success"] is None  # never scored: not scored now

    for key, latency in (("timed", {"turn_ms": [800]}), ("vapi", BOGUS)):
        untouched, _ = _call(project[key])
        assert untouched["latency"] == latency

    again = await backfill_elevenlabs_latency(project_id=project["project"])
    assert _mine(again, project)["calls"] == 0


async def test_backfill_leaves_simulated_check_calls_alone(project):
    with session_scope() as db:
        db.get(CallLog, project["bogus"]).environment = "simulation"
    report = await backfill_elevenlabs_latency(project_id=project["project"])
    call, scores = _call(project["bogus"])
    assert call["latency"] == BOGUS and _mine(report, project)["calls"] == 1  # only the unscored bogus call
