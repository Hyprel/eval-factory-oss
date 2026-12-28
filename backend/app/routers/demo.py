# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The demo project of a self-hosted server (demo_project.py): load it into an empty project, delete it again."""
from __future__ import annotations

import logging
from typing import Optional, TypedDict

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import demo_project, raw_payloads, recording_store, seed, telemetry
from ..db import get_db
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, current
from ..models import Agent, CallLog, Project
from ..services import deletion

router = APIRouter(route_class=DeclaredRoute)
log = logging.getLogger(__name__)


class DemoLoaded(TypedDict):
    calls: int
    agents: int
    start_call_id: int


def _locked(db: Session, project_id: int) -> Optional[Project]:
    """The project as it is now, locked: a second click, or a call being added, waits until this request is done."""
    return db.get(Project, project_id, with_for_update=True, populate_existing=True)


@router.post("/demo")
def load_demo(p: Principal = Depends(current), db: Session = Depends(get_db)) -> DemoLoaded:
    """Fill the open project, which must be empty, with the demo: agents, calls and their results. All or nothing, and
    no model is called."""
    if not demo_project.offered():
        raise HTTPException(404, "This server has no demo project")
    project = _locked(db, p.project_id)
    if project is None:
        raise HTTPException(409, "This project was deleted")
    if any(db.scalar(select(model.id).where(model.project_id == project.id).limit(1)) for model in (Agent, CallLog)):
        raise HTTPException(409, "The demo only loads into an empty project: this one already has agents or conversations")
    data = demo_project.read()
    try:
        start_call_id = demo_project.load(db, project, data)
    except demo_project.DemoError as exc:
        db.rollback()
        raise HTTPException(409, str(exc)) from exc
    db.commit()
    return {"calls": len(data["calls"]), "agents": len(data["agents"]), "start_call_id": start_call_id}


@router.delete("/demo")
def delete_demo(p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    """Delete the open demo project with everything in it, also what was added since. Any other project is refused."""
    project = _locked(db, p.project_id)
    if project is None or not (project.settings or {}).get("demo"):
        raise HTTPException(409, "The open project is not a demo project")
    recordings, originals = demo_project.delete_project(db, project.id)
    if db.scalar(select(Project.id).limit(1)) is None:
        # the demo was the server's only project and held the keys from .env: put back an unopened first project with
        # them, as seed.init_db makes it, for the next project created to take over (deps.project_for)
        first = Project(name="Default project", settings={})
        db.add(first)
        db.flush()
        seed.seed_project(db, first)
        seed.import_env_credentials(db, first)
        seed.adopt_env_judge(first)
    db.commit()
    log.info("demo project %s deleted by user %s", p.project_id, (p.user or {}).get("id"))
    if span := telemetry._root.get():  # no system log row for a project that is gone (telemetry._keep)
        span.set_attribute("hyprel.kind", "untracked")
    for uri in recordings:  # after the commit, best effort, as when one conversation is deleted
        recording_store.remove(uri)
    raw_payloads.discard(originals)
    deletion.hide_project(p.project_id)
    return {"ok": True}
