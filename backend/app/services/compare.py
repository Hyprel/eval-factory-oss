# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Try it: a metric as saved against a draft of it, on chosen conversations (Bucket 3 contract, §12.1).

Both sides of a `draft` run are rows of eval_scores that stay inside the run, so no dashboard, alert or outcome reads
them, and they are erased with their conversation. The draft's rows have scoring version 0; the saved side's have the
version they were made with. The run itself keeps ids and the draft's definition, never what a conversation said."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, NotRequired, Optional, TypedDict

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import analytics_store
from ..analytics_store import ScoreRecord
from ..db import session_scope
from ..principal import Principal
from ..enums import EvalRunKind, EvalRunStatus, EvalState, MetricRole, MetricType
from ..eval import engine, extraction
from ..eval.judge import build_judge_messages
from ..eval.record import Record
from ..eval.sandbox import TENANT
from ..models import CallLog, EvalRun, Feedback, Metric, Project, utcnow
from . import conversations, jobs, runs
from . import scores as score_store

PARALLEL = 6
# USD per million tokens (in, out), list prices of Dec 2026 for the default judge models. Any other model: price unknown.
PRICES = {("openai", "gpt-4.1"): (2.0, 8.0), ("anthropic", "claude-sonnet-5-5"): (2.0, 10.0)}
OUTPUT_TOKENS = 500  # assumed for one verdict, in the estimate
UNKNOWN = (EvalState.ERROR, EvalState.NOT_DERIVABLE)


class Summary(TypedDict):
    total: int
    changed: int
    newly_failing: int
    newly_passing: int
    saved_unknown: int
    draft_unknown: int


class Row(TypedDict):
    call_id: int
    saved: score_store.ScoreView
    draft: score_store.ScoreView
    changed: bool  # the state or the value differs, never the wording
    human_label: NotRequired[engine.HumanLabel]


class Comparison(TypedDict):
    status: EvalRunStatus
    error: str
    summary: Summary
    rows: list[Row]


class Estimate(TypedDict):
    model_calls: int
    tokens_in: int
    cost_usd: Optional[float]  # null when the price of a model it would ask is not known
    prompt: str  # what the judge would be sent about the first conversation, for the draft


def start(db: Session, p: Principal, metric: Metric, draft: Mapping[str, Any], call_ids: Sequence[int]) -> int:
    run_id = runs.open_run(db, p.project_id, EvalRunKind.DRAFT, {metric.id: metric.version or 1})
    run = db.get_one(EvalRun, run_id)
    run.status, run.total = EvalRunStatus.RUNNING, len(call_ids)
    run.scope = {"metric_id": metric.id, "draft": dict(draft), "call_ids": list(call_ids)}
    run.requested_by = str((p.user or {}).get("email") or "")[:320]
    # the rescore's job (a run over a list of conversations), in the fast lane: somebody is waiting at the screen
    jobs.enqueue(db, "bulk_rescore", lock=f"run:{run_id}", queue="fast", run_id=run_id)
    db.commit()
    return run_id


def _stored(db: Session, call: CallLog, metric_id: int) -> Optional[ScoreRecord]:
    """The live result of the metric's present scoring version on the conversation's present content, if there is one."""
    view = next((v for v in score_store.scores_of(db, [call.id])[call.id] if v["metric_id"] == metric_id and not v["stale"]), None)
    if view is None or not call.content_version:
        return None
    rows = analytics_store.read_scores([conversations.ref_of(call)], metric_ids=[metric_id])[call.id]
    return next((r for r in rows if r.scoring_version == view["scoring_version"] and not r.target_step_idx and not r.target_span_id), None)


async def execute(run_id: int) -> None:
    """The run's job. Tried again, it keeps the sides it already wrote and pays for the rest only."""
    with session_scope() as db:
        run = db.get(EvalRun, run_id)
        if run is None or run.status != EvalRunStatus.RUNNING:
            return
        project_id, call_ids, draft = run.project_id, list(run.scope["call_ids"]), dict(run.scope["draft"])
        metric = db.get(Metric, run.scope["metric_id"])
        if metric is None:
            run.status, run.error, run.finished_at = EvalRunStatus.FAILED, "The metric was deleted.", utcnow()
            return
        saved = engine.metric_dict(metric)
        resolver = engine.llm_resolver(db, db.get_one(Project, project_id), [saved, draft])
    TENANT.set(str(project_id))
    sem = asyncio.Semaphore(PARALLEL)

    async def one(call_id: int) -> None:
        async with sem:
            await _compare(run_id, call_id, saved, draft, resolver)

    await engine.together(*(one(c) for c in call_ids))
    with session_scope() as db:
        run = db.get(EvalRun, run_id, with_for_update=True)
        if run is not None and run.status == EvalRunStatus.RUNNING:
            run.status, run.finished_at = EvalRunStatus.DONE, utcnow()


async def _compare(run_id: int, call_id: int, saved: Mapping[str, Any], draft: Mapping[str, Any], resolver: engine.Resolver) -> None:
    metric_id = int(saved["id"])
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None:
            return
        conversations.ensure_in_clickhouse(db, call)
        written = analytics_store.read_run([conversations.ref_of(call)], run_id)[call.id]
        have = {r.scoring_version == 0 for r in written}  # True: the draft's side is there, False: the saved one's
        if False not in have and (stored := _stored(db, call, metric_id)) is not None:
            copy = stored.model_copy(update={"run_kind": EvalRunKind.DRAFT, "run_id": run_id, "run_scope_id": run_id})
            score_store.write_to_run(db, call, run_id, [copy])
            have.add(False)
        sides = [(definition, version) for definition, version, done in
                 ((saved, int(saved.get("version") or 1), False in have), (draft, 0, True in have)) if not done]
        if not sides:
            return
        data, ran_on = engine.data_to_judge(db, call)  # both sides read this one
        data["metrics"] = score_store.stored_results(db, call_log_id=call_id)
    for definition, version in sides:
        llm, err = (None, "") if definition.get("type") == MetricType.CUSTOM_CODE else resolver(definition)
        result = await engine.score_one(definition, dict(data), llm, err)
        engine.judged_on(result, ran_on)
        with session_scope() as db:
            if (call := db.get(CallLog, call_id)) is None:
                return
            record = score_store.record_of(call, result, run_id, has_rule=score_store.has_rule(result, definition.get("pass_condition")),
                                           run_kind=EvalRunKind.DRAFT, role=definition.get("role") or MetricRole.OBSERVATIONAL)
            score_store.write_to_run(db, call, run_id, [record.model_copy(update={"scoring_version": version})])


def comparison(db: Session, run: EvalRun) -> Comparison:
    """The run so far: a conversation is listed once both of its sides are there."""
    call_ids, metric_id = list(run.scope["call_ids"]), run.scope["metric_id"]
    calls = db.scalars(select(CallLog).where(CallLog.id.in_(call_ids), CallLog.project_id == run.project_id)).all()
    written = analytics_store.read_run([conversations.ref_of(c) for c in calls if c.content_version], run.id)
    labels = {f.call_log_id: f for f in db.scalars(select(Feedback).where(Feedback.metric_id == metric_id, Feedback.call_log_id.in_(call_ids)))}
    rows: list[Row] = []
    summary: Summary = {"total": len(call_ids), "changed": 0, "newly_failing": 0, "newly_passing": 0, "saved_unknown": 0, "draft_unknown": 0}
    for call_id in call_ids:
        sides = {r.scoring_version == 0: r for r in written.get(call_id, [])}
        if len(sides) < 2:
            continue
        saved, draft = score_store.run_view(sides[False]), score_store.run_view(sides[True])
        changed = (saved["state"], saved["value"]) != (draft["state"], draft["value"])
        row: Row = {"call_id": call_id, "saved": saved, "draft": draft, "changed": changed}
        if f := labels.get(call_id):
            row["human_label"] = {"agrees_with_stored": f.agrees, "expected_value": f.expected_value if f.expected_value is not None else (f.judged_value if f.agrees else None),
                                  "comment": f.comment}
        rows.append(row)
        summary["changed"] += changed
        summary["newly_failing"] += saved["state"] == EvalState.PASS and draft["state"] == EvalState.FAIL
        summary["newly_passing"] += saved["state"] == EvalState.FAIL and draft["state"] == EvalState.PASS
        summary["saved_unknown"] += saved["state"] in UNKNOWN
        summary["draft_unknown"] += draft["state"] in UNKNOWN
    return {"status": run.status, "error": run.error, "summary": summary, "rows": rows}


def _prompt(definition: Mapping[str, Any], data: dict[str, Any]) -> str:
    """The text of the first request a metric makes about a conversation; "" for code, which asks no model."""
    if definition.get("type") == MetricType.CUSTOM_CODE:
        return ""
    if definition.get("type") == MetricType.EXTRACT_CODE:
        sent: Sequence[Mapping[str, Any]] = extraction.messages(definition, data, Record.of(data, look_ups=False))[0]
    else:
        sent = build_judge_messages(definition, data)
    return "\n\n".join(m["content"] if isinstance(m["content"], str) else "\n\n".join(part["text"] for part in m["content"]) for m in sent)


def estimate(db: Session, project: Project, metric: Metric, draft: Mapping[str, Any], call_ids: Sequence[int]) -> Estimate:
    """What the run would ask, without asking, at one call a prompt: a code trigger may still spare some, and a look-up or
    being asked again adds some, so neither the number nor the cost is a limit."""
    saved = engine.metric_dict(metric)
    resolver = engine.llm_resolver(db, project, [saved, draft])
    model_calls = tokens_in = 0
    cost: Optional[float] = 0.0
    prompt = ""
    for i, call_id in enumerate(call_ids):
        call = db.get_one(CallLog, call_id)
        data, _ = engine.data_to_judge(db, call)
        data["metrics"] = score_store.stored_results(db, call_log_id=call_id)
        if i == 0:
            prompt = _prompt(draft, data)
        for definition in [draft, *([] if _stored(db, call, metric.id) else [saved])]:
            if not (sent := _prompt(definition, data)):
                continue
            tokens = len(sent) // 4  # about four characters a token
            model_calls, tokens_in = model_calls + 1, tokens_in + tokens
            llm = resolver(definition)[0]
            price = PRICES.get((llm.provider, llm.model)) if llm else None
            cost = None if price is None or cost is None else cost + (tokens * price[0] + OUTPUT_TOKENS * price[1]) / 1_000_000
    return {"model_calls": model_calls, "tokens_in": tokens_in, "cost_usd": None if cost is None else round(cost, 4), "prompt": prompt}
