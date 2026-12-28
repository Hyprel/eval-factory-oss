# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Simulated conversations: the loop's check calls after a release, which are not customer traffic.

environment "simulation" marks them. Two kinds:
- a replayed check (metadata ``replayed_from``): no voice platform, so a model played the caller and the released prompt
  played the agent. Its clock is made up and its tools are stand-ins answered from the recording.
- a check call placed to the production agent (``purpose: confirm``): a real call with real timing and tools.

Both judge the released fix (``loop_stages.live_checks`` reads them), and no production figure counts them: Overview,
Monitor, agent stats, alerts, metric pass rates, the loop's backlog and Insights use ``production()``.

A replayed check is not scored on metrics that read timing or tool results: those are stored as not applicable,
so a made-up 3-second gap or a stand-in tool cannot fail a correct fix.
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from .services import scores as score_store
from .models import CallLog, Metric
from .enums import CallEnvironment, EvalType, ScoreMetricType, ScoreStatus

SIMULATION = CallEnvironment.SIMULATION
NOT_PRODUCTION = (CallEnvironment.UAT, SIMULATION, CallEnvironment.TEST)
REPLAY_NA = "Not applicable on a replayed check: the replay has no real timing and its tools are stand-ins, so only a live call can measure this."
# Library and starter metrics, by builtin_key, that only a live call can judge. A replay is judged on what the agent
# said and chose to do (its tool choices and arguments, turn-taking, hand-offs); not on timing, which is a made-up
# clock, nor on what its tools returned, which are stand-ins answered from the recording.
# A replay's start time is when the check ran, not when a customer called, so time-of-day rules are out too.
# LLM judges that read tool results stay: the stand-in results are labelled in the transcript, and the judge is told
# not to count them as failures (eval/judge.py, REPLAY_NOTE).
TIMING_KEYS = {"response_latency", "latency_p95", "longest_wait", "turn_timing_recorded", "no_long_silences"}
CLOCK_KEYS = {"rbi_calling_hours"}
TOOL_RESULT_KEYS = {"tool_call_success"}
LIVE_ONLY_KEYS = TIMING_KEYS | CLOCK_KEYS | TOOL_RESULT_KEYS
# a custom metric (no builtin_key) that reads timing: the latency block, its turn gaps, the call's duration or start
_TIMING_CODE = re.compile(r"""['"](latency|turn_ms|call_duration|call_started_at)['"]""")
_TIMING_PROMPT = re.compile(r"\{\{\s*(latency|call_duration|call_started_at)\b")
# what a replayed check stores for a tool call the recording could not answer
STAND_IN_RESULT = "[replay: no real tool, result not available]"
# ... or that judges tool results: reads tool calls and their result / error / status fields
_TOOLS_CODE = re.compile(r"""['"]tool_calls['"]""")
_RESULT_FIELD = re.compile(r"""['"](result|is_error|error|status|success)['"]""")


def production():
    """SQL condition: a conversation with the production agent by a real caller (not a UAT call, a simulation or a test)."""
    return CallLog.environment.is_(None) | CallLog.environment.not_in(NOT_PRODUCTION)


def is_replay(call: CallLog) -> bool:
    """A replayed check conversation: no real timing, stand-in tools."""
    return (call.call_metadata or {}).get("replayed_from") is not None and call.environment != CallEnvironment.UAT


def live_only(metric: Mapping[str, Any]) -> bool:
    """Does this metric judge timing or tool results, which a replayed conversation does not really have?

    Library metrics are decided by their builtin_key alone; a custom metric by what its code or prompt reads."""
    if metric.get("builtin_key"):
        return metric["builtin_key"] in LIVE_ONLY_KEYS
    code = (metric.get("code") or "") + "\n" + (metric.get("trigger_code") or "")
    prompt = (metric.get("prompt") or "") + "\n" + (metric.get("trigger_prompt") or "")
    if _TIMING_CODE.search(code) or _TIMING_PROMPT.search(prompt):
        return True
    return bool(_TOOLS_CODE.search(code) and _RESULT_FIELD.search(code))


def label_stand_ins(turns: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """A replayed transcript with the stand-in tools' "not available" answers spelled out as such, so neither a reader
    nor a judge mistakes them for the business system failing."""
    from .replay_tools import NOT_AVAILABLE

    out = []
    for t in turns:
        data = t.get("data") or {}
        if t.get("role") == "tool_result" and data.get("result") == NOT_AVAILABLE:
            t = {**t, "content": STAND_IN_RESULT, "data": {**data, "result": STAND_IN_RESULT, "stand_in": True}}
        out.append(t)
    return out


def not_applicable(db: Session, metric: Metric, project_id: int, call_id: int) -> None:
    score_store.add_result(db, project_id=project_id, call_log_id=call_id, metric_id=metric.id, metric_name=metric.name, metric_slug=metric.slug or "",
                 metric_version=metric.version or 1, metric_type=metric.type or ScoreMetricType.LLM_JUDGE, eval_type=metric.eval_type or EvalType.BINARY,
                 status=ScoreStatus.NOT_APPLICABLE, value=None, passed=None, explanation=REPLAY_NA, evidence=[], details={}, latency_ms=0)


async def score_replay(call_id: int, only_ids: Optional[list[int]] = None) -> Optional[bool]:
    """Score a replayed check with every metric switched on for its agent (or only `only_ids`, as Score again asks)
    except the live-only ones, which are stored as not applicable. Returns the conversation's verdict, like
    engine.evaluate_call."""
    from .db import session_scope
    from .eval import engine
    from .services.scores import refresh_call_outcome

    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None:
            return None
        call.latency = {}  # never measure the replay's made-up clock
        if only_ids is not None:
            on = list(db.scalars(select(Metric).where(Metric.project_id == call.project_id, Metric.id.in_(set(only_ids) or {0}))).all())
        else:
            on = [m for m, enabled in engine.agent_metrics(db, call.project_id, call.agent_id) if enabled]
        skipped = [m.id for m in on if live_only(m.as_dict())]
        run = [m.id for m in on if m.id not in skipped]
    await engine.evaluate_call(call_id, only_ids=run)
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None:  # deleted while it was scored
            return None
        for m in db.scalars(select(Metric).where(Metric.id.in_(skipped or [0]))).all():
            score_store.delete_results(db, metric_ids=[m.id], call_id=call_id)
            not_applicable(db, m, call.project_id, call_id)
        return refresh_call_outcome(db, call)


def _old_check(call: CallLog) -> bool:
    """A check call stored before environment "simulation" existed (environment null). A customer's own metadata may
    carry "check" (a cheque payment), so that alone is not enough: the platform also wrote simulated, replayed_from or
    the confirm purpose."""
    meta = call.call_metadata or {}
    return (meta.get("replayed_from") is not None or (meta.get("check") is True and meta.get("simulated") is True)
            or (meta.get("simulated") is True and meta.get("purpose") == "confirm"))


def mark_simulated_calls(db: Session, dry_run: bool = False) -> dict[int, dict[str, int]]:
    """Mark the loop's check calls that were stored as production (environment null) as simulations, and clear the
    timing and tool-success verdicts on the replayed ones. A person's own test call to production
    (simulated, purpose manual) stays production, as the Test calls page says it does. UAT calls are left alone.

    Returns {project id: {"calls", "replays", "scores_cleared"}} for the projects with something to change. Idempotent:
    a second run finds nothing. With dry_run, counts and writes nothing (the caller's session is rolled back here).
    """
    from .services.scores import refresh_call_outcome

    out: dict[int, dict[str, int]] = defaultdict(lambda: {"calls": 0, "replays": 0, "scores_cleared": 0})
    candidates = db.scalars(select(CallLog).where(CallLog.environment.in_((CallEnvironment.PRODUCTION, CallEnvironment.UNKNOWN))).order_by(CallLog.id)).all()
    metrics: dict[int, Metric] = {}
    for call in candidates:
        if not _old_check(call):
            continue
        counts = out[call.project_id]
        counts["calls"] += 1
        call.environment = SIMULATION
        if not is_replay(call):
            continue
        counts["replays"] += 1
        call.latency = {}
        for s in score_store.rows(db, call_ids=[call.id]):
            if s.metric_id is None or s.status == ScoreStatus.NOT_APPLICABLE:
                continue
            if s.metric_id not in metrics:
                metrics[s.metric_id] = db.get(Metric, s.metric_id)
            m = metrics[s.metric_id]
            if m is not None and live_only(m.as_dict()):  # pyright: ignore[reportUnnecessaryComparison]
                s.status, s.value, s.passed, s.explanation, s.evidence, s.details = ScoreStatus.NOT_APPLICABLE, None, None, REPLAY_NA, [], {}
                counts["scores_cleared"] += 1
        refresh_call_outcome(db, call)
    if dry_run:
        db.rollback()
    else:
        db.flush()
    return dict(out)
