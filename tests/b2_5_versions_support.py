# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Metrics, conversations and results for the tests of scoring versions and of the copy of all results."""
from __future__ import annotations

import secrets
from typing import Any, Optional

import pytest
from app import analytics_store
from app.db import session_scope
from app.enums import CallStatus
from app.models import CallLog, Metric, Score
from app.routers import metrics as metric_routes
from app.services import conversations
from app.services import scores as score_store
from sqlalchemy import select, text

WORDS = [{"role": "caller", "content": "Where is order 17?", "start_time": 0, "end_time": 1},
         {"role": "agent", "content": "It shipped.", "start_time": 1, "end_time": 2}]


def new_metric(client, **fields) -> int:
    body = {"name": f"Quality {secrets.token_hex(3)}", "type": "llm_judge", "eval_type": "score", "prompt": "Rate the answer.",
            "pass_condition": {"op": ">=", "value": 3}, "role": "deciding", **fields}
    made = client.post("/api/v1/metrics", json=body)
    assert made.status_code in (200, 201), made.text
    return made.json()["id"]


def new_call(pid: int, *, copied: bool = True, **fields) -> int:
    with session_scope() as db:
        call = CallLog(**{"project_id": pid, "source": "api", "external_id": f"c-{secrets.token_hex(5)}", "transcript": WORDS,
                          "status": CallStatus.COMPLETED, **fields})
        db.add(call)
        db.flush()
        if copied:
            conversations.publish(db, call)
        return call.id


def edit(client, mid: int, **fields) -> Optional[score_store.Restatement]:
    """The metric route, with too many old results for the save: what it leaves to the job."""
    left: list[score_store.Restatement] = []
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(score_store, "RESTATE_IN_SAVE", -1)
        real = score_store.metric_edited
        patched.setattr(score_store, "metric_edited", lambda db, metric: (left.append(todo) if (todo := real(db, metric)) else None) or todo)
        patched.setattr(metric_routes.jobs, "enqueue", lambda db, task, **_: True)
        saved = client.patch(f"/api/v1/metrics/{mid}", json=fields)
    assert saved.status_code == 200, saved.text
    return left[0] if left else None


def moved(mid: int) -> Optional[score_store.Restatement]:
    with session_scope() as db:
        return score_store.metric_edited(db, db.get_one(Metric, mid))


def result(mid: int, value: Any, version: Optional[int] = None) -> dict[str, Any]:
    """As the scorer makes it, with this version of the metric (the newest without one)."""
    with session_scope() as db:
        m = db.get_one(Metric, mid)
        version = version or m.version
        rule = score_store.histories(db, [mid])[mid].rule(version, m.eval_type)
        passed = score_store.passes(m.eval_type, value, rule[0] if rule else m.pass_condition)
        return {"metric_id": mid, "metric_name": m.name, "metric_slug": m.slug, "metric_version": version, "metric_type": m.type,
                "eval_type": m.eval_type, "status": "ok", "value": value, "passed": passed, "explanation": f"gave {value}", "evidence": [],
                "details": {}, "latency_ms": 1}


def score(call_id: int, *results: dict[str, Any]) -> None:
    with session_scope() as db:
        call = db.get_one(CallLog, call_id)
        run = score_store.live_run(db, call.project_id, [{"id": r["metric_id"], "version": r["metric_version"]} for r in results])
        score_store.save_results(db, call, results, run)
        score_store.reconcile_calls(db, [call_id])


def rows(call_id: int, mid: int) -> dict[int, tuple[Any, str]]:
    """version -> (value, state) in ClickHouse."""
    with session_scope() as db:
        ref = conversations.ref_of(db.get_one(CallLog, call_id))
    return {r.scoring_version: (r.value, r.state) for r in analytics_store.read_scores([ref])[call_id] if r.metric_id == mid}


def live(mid: int) -> int:
    with session_scope() as db:
        return score_store.histories(db, [mid])[mid].live


def view(call_id: int, mid: int) -> Optional[score_store.ScoreView]:
    with session_scope() as db:
        return next((v for v in score_store.scores_of(db, [call_id])[call_id] if v["metric_id"] == mid), None)


def verdict(call_id: int) -> Optional[bool]:
    with session_scope() as db:
        return db.get_one(CallLog, call_id).success


def mirror(call_id: int, mid: int) -> Optional[Score]:
    with session_scope() as db:
        found = db.scalars(select(Score).where(Score.call_log_id == call_id, Score.metric_id == mid)).first()
        db.expunge_all()
        return found


def sql(statement: str, **values: Any) -> None:
    with session_scope() as db:
        db.execute(text(statement), values)
