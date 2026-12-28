# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Estimate and start a re-score of a metric."""
from __future__ import annotations

from fastapi import APIRouter
from ..declared import DeclaredRoute
from typing import Optional, TypedDict

from fastapi import Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from .. import analytics_store
from ..db import get_db
from ..deps import Principal, current, owned
from ..models import Metric
from ..enums import MetricType, Trigger
from ..services import rescore as rescore_service

router = APIRouter(route_class=DeclaredRoute)


class BackfillIn(BaseModel):
    calls: int = Field(default=50, ge=0, le=500)
    others: bool = False  # "Score the others": all without a result of the live version, however many; `calls` is not read


class RescoreEstimate(TypedDict):
    calls: int
    model_calls: int
    running: bool
    code_trigger: bool
    several_per_call: bool
    progress: Optional[rescore_service.RescoreProgress]


@router.get("/metrics/{mid}/backfill")
def backfill_estimate(mid: int, calls: int = Query(default=50, ge=0, le=500), p: Principal = Depends(current), db: Session = Depends(get_db)) -> RescoreEstimate:
    """What a re-score would cover and cost, before it runs: the conversations, how many of them ask the judge model
    (`model_calls`: all, or none for a code metric, which runs here), whether one of them may take several model calls
    (`several_per_call`), and whether one is running."""
    m = owned(db, Metric, mid, p)
    progress, running = rescore_service.progress(db, m), rescore_service.running(db, m)
    if progress and running:  # asked again and again until it is done, and nothing can be started meanwhile
        n = progress["total"]
    else:
        with analytics_store.page():
            n = len(rescore_service._backfill_calls(db, p, m, calls))
    # a code trigger runs here first; the conversations it skips ask nothing, so model_calls is then the most that ask. A
    # judge looks things up and is asked again, and a reply that cannot be read is asked for again: calls have no limit
    return {"calls": n, "model_calls": 0 if m.type == MetricType.CUSTOM_CODE else n, "running": running,
            "code_trigger": m.type != MetricType.CUSTOM_CODE and m.trigger == Trigger.CODE,
            "several_per_call": m.type != MetricType.CUSTOM_CODE, "progress": progress}


class RescoreCount(TypedDict):
    calls: int


class RescoreQueued(TypedDict):
    queued: RescoreCount
    progress: rescore_service.RescoreProgress


@router.post("/metrics/{mid}/backfill")
def backfill(mid: int, body: BackfillIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> RescoreQueued:
    """After changing a metric, score up to `calls` production conversations that have no result of its live version, or,
    when all have one, the most recent ones again. With `others`: all without one, however many (the metric's `scoring`
    says how many). One run per metric at a time: a second press while one runs is
    refused, so the same conversations are never paid for twice."""

    m = owned(db, Metric, mid, p)
    if not m.enabled:
        raise HTTPException(409, "This metric is switched off. Switch it on before re-scoring conversations with it.")
    with analytics_store.page():
        queued, progress = rescore_service.start_others(db, p, m) if body.others else rescore_service.start(db, p, m, body.calls)
    return {"queued": {"calls": queued}, "progress": progress}
