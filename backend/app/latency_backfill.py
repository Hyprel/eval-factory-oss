# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""One-off backfill for ElevenLabs calls stored before the fix carry made-up turn end times.

`conversation_to_record` used to set every spoken turn's end_time to its start_time, so `latency_stats` measured the
caller's speaking time and the starter latency metric failed the call. For each such call this removes those end
times, clears call.latency, re-scores only the code metrics that already scored the call (code costs nothing; LLM-judge
scores are left as they are) and refreshes the verdict as scoring does. Running it again finds nothing to do.

With `timings` (real latency) it then times every synced ElevenLabs call that has no turn timings yet from its
audio: the audio is fetched from ElevenLabs when this server has no copy, its words are timed with Scribe
and matched to the turns, and the code metrics that scored the call are run again. A stored recording with no sound in it (a tag-only MP3) is
fetched again first, even when its words were "timed" already, and never sent to Scribe. That calls ElevenLabs (audio
download and Scribe, billed per minute of audio); a dry run calls nothing.
Run it with scripts/backfill_elevenlabs_latency.py.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from .services import conversations as conversation_store
from .services import scores as score_store
from .db import session_scope
from .eval.engine import agent_metrics, evaluate_call
from .models import CallLog
from .simulation import SIMULATION
from .enums import MetricType, ScoreMetricType

SPOKEN = ("agent", "caller")


def _needs_fix(call: CallLog) -> bool:
    """No spoken turn really ends after it starts, yet an end time or a latency is stored."""
    spoken = [t for t in (conversation_store.mirrored(call)) if isinstance(t, dict) and t.get("role") in SPOKEN]
    if not spoken:
        return False
    if any(t.get("end_time") is not None and (t.get("end_time") or 0) > (t.get("start_time") or 0) for t in spoken):
        return False  # real timings: keep them
    return bool(call.latency) or any(t.get("end_time") is not None for t in spoken)


def _strip(transcript: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**t, "end_time": None} if isinstance(t, dict) and t.get("role") in SPOKEN else t for t in transcript]


def _code_metric_ids(db: Session, call: CallLog) -> list[int]:
    """Code metrics that scored this call before and still apply to it."""
    scored = {s.metric_id for s in score_store.rows(db, call_ids=[call.id]) if s.metric_type == ScoreMetricType.CUSTOM_CODE and s.metric_id is not None}
    return [m.id for m, on in agent_metrics(db, call.project_id, call.agent_id) if on and m.type == MetricType.CUSTOM_CODE and m.id in scored]


async def backfill_elevenlabs_latency(dry_run: bool = False, project_id: Optional[int] = None, timings: bool = False) -> dict[int, dict[str, int]]:
    """{project_id: {calls, rescored, verdicts_changed}}. calls: ElevenLabs calls fixed (or, in a dry run, that would be);
    rescored: those whose code metrics were run again; verdicts_changed: those whose pass/fail outcome changed.
    With `timings` also timed (calls given real turn timings), untimed (audio here, but its words did not match the
    turns or Scribe failed) and no_audio (no audio from ElevenLabs, or no key to ask with); in a dry run to_time
    (calls that would be tried) instead."""
    report: dict[int, dict[str, int]] = defaultdict(lambda: {"calls": 0, "rescored": 0, "verdicts_changed": 0})
    todo: list[tuple[int, int, Optional[bool], list[int]]] = []
    with session_scope() as db:
        # a simulated check keeps the result it was scored with (a replay's timing is not applicable)
        q = select(CallLog).where(CallLog.source == "elevenlabs", CallLog.environment.is_distinct_from(SIMULATION)).order_by(CallLog.id)
        if project_id is not None:
            q = q.where(CallLog.project_id == project_id)
        for call in db.scalars(q):
            if not _needs_fix(call):
                continue
            report[call.project_id]["calls"] += 1
            metric_ids = _code_metric_ids(db, call)
            if dry_run:
                if metric_ids:
                    report[call.project_id]["rescored"] += 1
                continue
            conversation_store.rewrite_mirror(call, _strip(conversation_store.mirrored(call)))
            call.latency = {}
            if metric_ids:
                todo.append((call.id, call.project_id, call.success, metric_ids))
        if dry_run:
            db.rollback()
    for call_id, pid, before, metric_ids in todo:
        after = await evaluate_call(call_id, only_ids=metric_ids)  # stores the new scores and refreshes the verdict
        report[pid]["rescored"] += 1
        if after != before:
            report[pid]["verdicts_changed"] += 1
    if timings:
        await _add_timings(report, dry_run, project_id)
    if dry_run:
        for row in report.values():
            row.pop("verdicts_changed", None)
    return dict(report)


async def _stored_problem(uri: str) -> str:
    from . import recording_store

    try:
        return await recording_store.stored_problem(uri, quick=True) or ""
    except Exception:  # noqa: BLE001 - storage unreachable: left as it is
        return ""


async def _add_timings(report: dict[int, dict[str, int]], dry_run: bool, project_id: Optional[int]) -> None:
    """Time synced ElevenLabs calls without turn timings from their audio, one at a time."""
    from .elevenlabs_import import _has_timings, add_timings, fetch_audio, rescore_code_metrics

    from . import recording_store
    from .services.recording import provider_copy

    with session_scope() as db:
        where = [CallLog.source == "elevenlabs", CallLog.environment.is_distinct_from(SIMULATION), CallLog.external_id != ""]
        if project_id is not None:
            where.append(CallLog.project_id == project_id)
        rows = [(cid, pid, (meta or {}).get("timings"), path, ("elevenlabs", external_id, url, meta))
                for cid, pid, transcript, meta, path, external_id, url in conversation_store.timing_rows(db, *where)
                if not _has_timings(transcript) and any(isinstance(t, dict) and t.get("role") in SPOKEN for t in transcript or [])]
    # a call whose audio was already timed (metadata.timings) is not sent to Scribe again, whatever it found, unless
    # that "audio" was the platform's and held no sound (a tag-only MP3): it is fetched again (`fetch_audio`) and timed
    # from the real audio. Checking reads the size (and the first bytes of a small file) only.
    todo = []
    for cid, pid, timed_before, path, origin in rows:
        if timed_before:
            if not path or recording_store.elsewhere(path) or not await provider_copy(*origin, path) or not await _stored_problem(path):
                continue
        todo.append((cid, pid))
    for cid, pid in todo:
        row = report[pid]
        if dry_run:
            row["to_time"] = row.get("to_time", 0) + 1
            continue
        for key in ("timed", "untimed", "no_audio"):
            row.setdefault(key, 0)
        got, _why = await fetch_audio(cid)  # the stored copy when there is one; else from ElevenLabs
        if not got:
            row["no_audio"] += 1
            continue
        if not await add_timings(cid):
            row["untimed"] += 1  # the turns were not found in the audio, or Scribe failed (logged)
            continue
        row["timed"] += 1
        outcome = await rescore_code_metrics(cid)
        if outcome is not None:
            row["rescored"] += 1
            if outcome[0] != outcome[1]:
                row["verdicts_changed"] += 1
