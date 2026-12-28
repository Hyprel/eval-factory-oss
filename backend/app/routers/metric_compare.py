# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Try it: compare a saved metric with a draft of it, and say first what that would cost (contract §12.1)."""
from __future__ import annotations

from typing import Any, TypedDict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current, owned
from ..enums import EvalRunKind
from ..models import CallLog, EvalRun, Metric
from ..services import compare as compare_service
from .metrics import MetricIn, _validate

router = APIRouter(route_class=DeclaredRoute)


class CompareIn(BaseModel):
    metric_id: int
    draft: dict[str, Any]  # a whole metric definition, as /metrics/preview takes one
    call_ids: list[int] = Field(min_length=1, max_length=50)


class Started(TypedDict):
    run_id: int


def _asked(db: Session, body: CompareIn, p: Principal) -> tuple[Metric, dict[str, Any]]:
    """The saved metric and the draft as it would be scored; 404 for what is not this project's."""
    metric = owned(db, Metric, body.metric_id, p)
    if metric.archived_at is not None:
        raise HTTPException(404, f"Metric {body.metric_id} not found")
    for call_id in body.call_ids:
        owned(db, CallLog, call_id, p)
    draft = {**metric.as_dict(), **body.draft, "id": metric.id, "version": metric.version}
    _validate(MetricIn(**{k: v for k, v in draft.items() if k in MetricIn.model_fields}))
    return metric, draft


@router.post("/metrics/compare", status_code=202)
def compare(body: CompareIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Started:
    metric, draft = _asked(db, body, p)
    return {"run_id": compare_service.start(db, p, metric, draft, list(dict.fromkeys(body.call_ids)))}


@router.post("/metrics/compare/estimate")
def estimate(body: CompareIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> compare_service.Estimate:
    metric, draft = _asked(db, body, p)
    return compare_service.estimate(db, p.project, metric, draft, list(dict.fromkeys(body.call_ids)))


@router.get("/metrics/compare/{run_id}")
def comparison(run_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> compare_service.Comparison:
    run = db.get(EvalRun, run_id)
    if run is None or run.project_id != p.project_id or run.kind != EvalRunKind.DRAFT:
        raise HTTPException(404, f"Comparison {run_id} not found")
    return compare_service.comparison(db, run)
