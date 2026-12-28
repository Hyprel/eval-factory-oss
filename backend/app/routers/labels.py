# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Label results, read agreement and improve a judge prompt from disagreements."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter
from ..services import scores as score_store
from ..declared import DeclaredRoute
from typing import Any, Optional, TypedDict

from fastapi import Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import analytics_store, generation, stack
from ..db import get_db
from ..declared import Ok
from ..deps import Principal, current, owned
from ..models import (
    CallLog,
    Metric,
)
from ..enums import MetricType
from ..eval.context import format_transcript
from ..services import conversations
from ..services import labels as label_service

router = APIRouter(route_class=DeclaredRoute)


class FeedbackIn(BaseModel):
    metric_id: int
    call_log_id: int
    agrees: bool
    expected_value: Any = None
    comment: str = ""


@router.post("/feedback")
def give_feedback(body: FeedbackIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> label_service.LabelRow:
    """Label the metric's result on one call. Each person has one label per result and metric version; a new one replaces
    only their own, which stays in `history`, with when it was given."""
    owned(db, Metric, body.metric_id, p)
    score = next(iter(score_store.rows(db, call_ids=[body.call_log_id], metric_id=body.metric_id, newest_first=True)), None)
    if not score or score.project_id != p.project_id:
        raise HTTPException(404, "No result for this metric on this call")
    label = label_service.give(db, p, score, agrees=body.agrees, expected_value=body.expected_value, comment=body.comment)
    if label is None:
        raise HTTPException(404, "No result for this metric on this call")
    db.commit()
    return label_service.label_out(db, label)


@router.delete("/feedback/{fid}")
def delete_feedback(fid: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    """Archive the caller's own label."""
    try:
        removed = label_service.remove(db, p, fid)
    except label_service.NotYours:
        raise HTTPException(403, "Someone else gave this label: only they can remove it. You can add your own.") from None
    if not removed:
        raise HTTPException(404, f"Feedback {fid} not found")
    db.commit()
    return {"ok": True}


class FeedbackResponse(TypedDict):
    labels: list[label_service.FeedbackLabel]
    total: int
    compared: int
    agreement: Optional[float]
    disagreements: int


@router.get("/metrics/{mid}/feedback")
def metric_feedback(mid: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> FeedbackResponse:
    owned(db, Metric, mid, p)
    rows = label_service.labelled(db, mid)
    agreement, compared = label_service._agreement([r["matches_now"] for r in rows])
    return {
        "labels": rows,
        "total": len(rows),
        "compared": compared,  # labels whose current result could be checked against them
        "agreement": agreement,
        "disagreements": sum(1 for r in rows if r["matches_now"] is False),
    }


def _to_improve(db: Session, p: Principal, mid: int) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    """The judge, the metric and its labelled examples, disagreements first."""
    m = owned(db, Metric, mid, p)
    if m.type != MetricType.LLM_JUDGE:
        raise HTTPException(422, "Only LLM-judged metrics can be improved this way")
    # judged against the current results: a disagreement a re-score already fixed is not one any more
    rows = [r for r in label_service.labelled(db, mid) if r["matches_now"] is not None]
    with analytics_store.page():
        texts = conversations.transcripts_of(db, list(db.scalars(select(CallLog).where(CallLog.id.in_({r["call_log_id"] for r in rows})))))
    examples: list[dict[str, Any]] = [
        {**r, "transcript": format_transcript(texts.get(r["call_log_id"] or 0, [])), "judged_value": r["current_value"], "expected_value": r["correct_value"], "agrees": r["matches_now"]}
        for r in rows
    ]
    if not examples:
        raise HTTPException(422, "No label could be compared with a current result: the labelled calls have no result now, or it errored or was not applicable. Re-score them first.")
    if not any(not r["agrees"] for r in examples):
        raise HTTPException(422, "There is no disagreement to learn from: the current results match every label. Mark a few verdicts as wrong first.")
    examples.sort(key=lambda r: r["agrees"])  # disagreements first
    try:
        return stack.judge_llm(db, p.project), dict(m.as_dict()), examples
    except stack.MissingCredential as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/metrics/{mid}/improve")
async def improve(mid: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> generation.Improvement:
    """Propose a better prompt from the calls where reviewers disagreed with the judge. Nothing is saved."""
    llm, metric, examples = await asyncio.to_thread(_to_improve, db, p, mid)  # it asks both databases
    try:
        return await generation.improve_metric(llm, metric, examples)
    except Exception as exc:
        raise HTTPException(424, f"Improvement failed: {exc}") from exc  # 424, not 502: Cloudflare hides a 502's body
