# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Insights: facets, the map of each facet, and the actions that fill them."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from .. import insights
from ..db import get_db
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, current, owned
from ..insights import FacetMap, InsightJob, InsightsOverview
from ..insights_models import InsightFacet, InsightFacetRow
from ..models import Agent
from ..enums import FacetKind
from ..services import insight_jobs


router = APIRouter(route_class=DeclaredRoute)


@router.get("/insights")
def overview(p: Principal = Depends(current), db: Session = Depends(get_db)) -> InsightsOverview:
    """Every facet of the project: how many conversations it has read, its map, and any work in progress."""
    return insights.summary(db, p.project_id)


class FacetIn(BaseModel):
    name: str = Field(max_length=120)
    instruction: str = Field(max_length=1200)


@router.post("/insights/facets")
def create_facet(body: FacetIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> InsightFacetRow:
    """Add a custom facet: a named question the judge model answers about each conversation. Nothing is read yet."""
    try:
        facet = insights.create_facet(db, p.project_id, body.name, body.instruction)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    db.commit()
    return facet.as_dict()


class FacetPatch(BaseModel):
    name: Optional[str] = Field(default=None, max_length=120)
    auto: Optional[bool] = None


@router.patch("/insights/facets/{facet_id}")
def update_facet(facet_id: int, body: FacetPatch, p: Principal = Depends(current), db: Session = Depends(get_db)) -> InsightFacetRow:
    """Rename a facet, or switch on reading each new conversation as it arrives (custom facets)."""
    facet = owned(db, InsightFacet, facet_id, p)
    if facet.kind != FacetKind.CUSTOM:
        raise HTTPException(422, "The built-in question cannot be changed.")
    if body.name is not None:
        name = " ".join(body.name.split())
        if not name:
            raise HTTPException(422, "Give the question a name.")
        facet.name = name
    if body.auto is not None:
        facet.auto = body.auto
    db.commit()
    return facet.as_dict()


@router.delete("/insights/facets/{facet_id}")
def delete_facet(facet_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    facet = owned(db, InsightFacet, facet_id, p)
    if facet.kind != FacetKind.CUSTOM:
        raise HTTPException(422, "The built-in question cannot be deleted.")
    job = insights.job_for(facet.id)
    if job is not None and job.status == "running":
        raise HTTPException(409, "This question is being worked on. Try again when it has finished.")
    db.delete(facet)   # its answers and its map go with it
    db.commit()
    return {"ok": True}


class ReadIn(BaseModel):
    # Custom facets: required, at most insights.MAX_READ. Built-in facet: leave out to read everything.
    limit: Optional[int] = Field(default=None, ge=1)
    agent_id: Optional[int] = None
    rebuild: Optional[bool] = None   # default: build the map only when there is none yet
    name_groups: bool = True


@router.post("/insights/facets/{facet_id}/read")
async def read(facet_id: int, body: ReadIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> InsightJob:
    """Read conversations this facet has not seen yet, newest first, and place them on its map.

    The built-in facet reads on this machine and costs nothing. A custom facet makes one judge-model request
    per conversation, so it needs a `limit`. Returns at once; follow progress on GET /insights.
    """
    facet = owned(db, InsightFacet, facet_id, p)
    if body.agent_id:
        owned(db, Agent, body.agent_id, p)
    return insight_jobs._start(insights.start_read, db, facet, limit=body.limit, agent_id=body.agent_id, rebuild=body.rebuild, name=body.name_groups)


class RebuildIn(BaseModel):
    name_groups: bool = True   # one judge-model request for all the names, when a judge model is set up


@router.post("/insights/facets/{facet_id}/rebuild")
async def rebuild(facet_id: int, body: RebuildIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> InsightJob:
    """Group everything this facet has read again, from scratch. Returns at once; follow progress on GET /insights."""
    facet = owned(db, InsightFacet, facet_id, p)
    return insight_jobs._start(insights.start_rebuild, db, facet, name=body.name_groups)


@router.get("/insights/facets/{facet_id}/map")
def facet_map(facet_id: int, agent_id: Optional[int] = None,
              from_: Optional[datetime] = Query(default=None, alias="from"), to: Optional[datetime] = None,
              p: Principal = Depends(current), db: Session = Depends(get_db)) -> FacetMap:
    """The map: groups and sub-groups with counts, and one point per conversation with its place and fit."""
    facet = owned(db, InsightFacet, facet_id, p)
    return insights.map_payload(db, facet, agent_id=agent_id, start=from_, end=to)
