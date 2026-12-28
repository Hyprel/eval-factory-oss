# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Bring projects' copies of the starter metrics up to the code that ships now.

Starter metrics are ordinary rows copied into each project (seed.py), so a fix to their code in eval/builtin.py only
reaches new projects. This replaces the code of every existing copy that is still exactly an earlier release's code
(eval/builtin.py RETIRED_STARTER_CODE), ignoring line endings and trailing whitespace. A copy a user edited is left
alone, and so is a copy upgraded before whose user restored an older version since. Each replacement is a new
metric version, as an edit in the app would be, so "Restore" on the previous version undoes it, and dashboards count only
results of the new code from then on. Running it again changes nothing.

The judge starters that read the knowledge base now (unsupported_claims, instruction_adherence) are upgraded the same
way at every start (upgrade_knowledge_metrics): prompt and uses_knowledge, while the judge definition is still as shipped.

Stored scores are re-computed only on request (rescore_starter_calls, --rescore in the script): the upgraded metric
alone, on the calls it already scored, then each call's outcome as after any scoring. It is code, so no model calls.

  python scripts/upgrade_starter_metrics.py [--dry-run] [--rescore]
"""
from __future__ import annotations

import asyncio

from sqlalchemy import select
from sqlalchemy.orm import Session

from .services import scores as score_store
from .eval import engine
from .enums import EvalType, MetricType, Trigger
from .eval.builtin import RETIRED_STARTER_CODE, RETIRED_STARTER_PROMPTS, STARTER_METRICS, STARTER_UPGRADE_NOTES
from .eval.library import replacement_prompt
from .models import CallLog, Metric, MetricVersion
from .services.scores import definition
from .simulation import SIMULATION


def _norm(code: str) -> str:
    return "\n".join(line.rstrip() for line in (code or "").replace("\r\n", "\n").replace("\r", "\n").strip().split("\n"))


def upgrade_starter_metrics(db: Session, *, dry_run: bool = False) -> dict[str, list[int]]:
    """Returns metric ids by outcome: upgraded, already_current, previously_upgraded (upgraded once, then a user
    restored older code: left as is), skipped_modified (edited by a user). The caller commits."""
    report: dict[str, list[int]] = {"upgraded": [], "already_current": [], "previously_upgraded": [], "skipped_modified": []}
    current = {s["builtin_key"]: s["code"] for s in STARTER_METRICS if s.get("code")}
    for key, retired in RETIRED_STARTER_CODE.items():
        new_code = current[key]
        note = STARTER_UPGRADE_NOTES.get(key, "Updated starter metric")
        old = {_norm(c) for c in retired}
        rows = db.scalars(select(Metric).where(Metric.builtin_key == key, Metric.archived_at.is_(None)).order_by(Metric.id).with_for_update()).all()
        for m in rows:
            have = _norm(m.code)
            if have == _norm(new_code):
                report["already_current"].append(m.id)
                continue
            versions = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == m.id)).all()
            if any(v.note == note for v in versions):
                report["previously_upgraded"].append(m.id)
                continue
            if have not in old:
                report["skipped_modified"].append(m.id)
                continue
            report["upgraded"].append(m.id)
            if dry_run:
                continue
            if not versions:  # as the editor does: keep what the metric was before its first change
                db.add(MetricVersion(metric_id=m.id, version=m.version, snapshot=definition(db, m), note="Original"))
            m.code = new_code
            m.version = max([m.version, *(v.version for v in versions)]) + 1
            db.add(MetricVersion(metric_id=m.id, version=m.version, snapshot=definition(db, m), note=note))
            score_store.metric_edited(db, m)
        db.flush()
    return report


def as_llm_judge(m: Metric) -> None:
    """Turns a metric of type "deepeval", which nothing runs any more, into the LLM judge that says the same, 0 to 1."""
    m.prompt = replacement_prompt((m.prompt or "").strip(), m.criteria or "")
    m.type = MetricType.LLM_JUDGE
    rule = m.pass_condition or {}
    if m.eval_type != EvalType.NUMERIC or isinstance(rule.get("value"), bool) or not isinstance(rule.get("value"), (int, float, list)):
        m.eval_type, m.pass_condition = EvalType.NUMERIC, {"op": ">=", "value": 0.5}


def upgrade_deepeval_metrics(db: Session) -> list[int]:
    """DeepEval is gone: every live metric of type "deepeval" becomes an LLM judge with a prompt of its own that says the
    same, scoring 0 to 1 as before, as a new version. Returns their ids. Running it again changes nothing; init_db
    runs it at every start. The caller commits."""
    rows = db.scalars(select(Metric).where(Metric.type == MetricType.DEEPEVAL, Metric.archived_at.is_(None)).order_by(Metric.id).with_for_update()).all()
    for m in rows:
        versions = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == m.id)).all()
        if not versions:
            db.add(MetricVersion(metric_id=m.id, version=m.version, snapshot=definition(db, m), note="Original"))
        as_llm_judge(m)
        m.version = max([m.version, *(v.version for v in versions)]) + 1
        db.add(MetricVersion(metric_id=m.id, version=m.version, snapshot=definition(db, m),
                             note="DeepEval was removed: an LLM judge with a prompt of its own"))
        score_store.metric_edited(db, m)  # only results made with the judge count from now on
    db.flush()
    return [m.id for m in rows]


def upgrade_knowledge_metrics(db: Session) -> list[int]:
    """Every live copy of a judge starter that reads the knowledge base now, and whose judge definition is still as shipped
    (type, eval type, pass rule, trigger, prompt), gets today's prompt and uses_knowledge, as a new version. A copy that
    has had uses_knowledge on in any version is left alone: someone turned it off, or restored the old one. Returns the
    upgraded ids; init_db runs it at every start. The caller commits."""
    upgraded: list[int] = []
    for spec in STARTER_METRICS:
        key = spec.get("builtin_key", "")
        if key not in ("unsupported_claims", "instruction_adherence"):
            continue
        shipped = {_norm(p) for p in RETIRED_STARTER_PROMPTS.get(key, [spec["prompt"]])}
        rule = (spec["type"], spec["eval_type"], spec.get("pass_condition", {}), spec.get("trigger", Trigger.ALWAYS))
        rows = db.scalars(select(Metric).where(Metric.builtin_key == key, Metric.archived_at.is_(None), Metric.uses_knowledge.is_(False))
                          .order_by(Metric.id).with_for_update()).all()
        for m in rows:
            if (m.type, m.eval_type, m.pass_condition or {}, m.trigger) != rule or _norm(m.prompt) not in shipped:
                continue
            versions = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == m.id)).all()
            if any(v.snapshot.get("uses_knowledge") for v in versions):
                continue
            if not versions:  # as the editor does: keep what the metric was before its first change
                db.add(MetricVersion(metric_id=m.id, version=m.version, snapshot=definition(db, m), note="Original"))
            m.prompt, m.uses_knowledge = spec["prompt"], True
            m.version = max([m.version, *(v.version for v in versions)]) + 1
            db.add(MetricVersion(metric_id=m.id, version=m.version, snapshot=definition(db, m), note=STARTER_UPGRADE_NOTES[key]))
            score_store.metric_edited(db, m)
            upgraded.append(m.id)
    db.flush()
    return upgraded


async def rescore_starter_calls(report: dict[str, list[int]], *, dry_run: bool = False, workers: int = 4) -> dict[str, int]:
    """Score again, with the upgraded metric only, every call it already scored; each call's outcome is then
    refreshed (engine.evaluate_call). Takes upgrade_starter_metrics' report: its upgraded and already_current metrics.
    With dry_run it only counts. Returns {metrics, calls, rescored, changed, errors}."""
    from .db import session_scope

    metric_ids = sorted(set(report.get("upgraded", [])) | set(report.get("already_current", [])))
    with session_scope() as db:
        # a simulated check keeps the result it was scored with (a replay's timing is not applicable)
        before = score_store.passed_by_metric(db, metric_ids, CallLog.environment.is_distinct_from(SIMULATION)) if metric_ids else {}
    out = {"metrics": len(metric_ids), "calls": len(before), "rescored": 0, "changed": 0, "errors": 0}
    if dry_run or not before:
        return out
    sem = asyncio.Semaphore(max(1, workers))

    async def one(cid: int, mid: int) -> None:
        async with sem:
            try:
                await engine.evaluate_call(cid, [mid])
                out["rescored"] += 1
            except Exception:  # noqa: BLE001 - one bad call must not stop the rest; counted
                out["errors"] += 1

    await asyncio.gather(*(one(cid, mid) for cid, mid in sorted(before)))
    with session_scope() as db:
        after = score_store.passed_by_metric(db, metric_ids)
    out["changed"] = sum(1 for k, v in before.items() if after.get(k) != v)
    return out
