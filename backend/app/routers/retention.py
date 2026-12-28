# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""How long a project keeps its conversations (contract §8.4, §8.6; docs/backend/app/deletion.md). Off unless an admin sets it."""
from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Optional, TypedDict

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from ..db import get_db, page_queries
from ..declared import DeclaredRoute
from ..deps import Principal, current
from ..models import Project
from ..services import retention
from ..services.errors import Busy

router = APIRouter(route_class=DeclaredRoute)
log = logging.getLogger(__name__)

MAX_DAYS = 36_500  # a hundred years: further back there is no date to compare with
Days = Annotated[StrictInt, Field(ge=1, le=MAX_DAYS)]


class RetentionPreview(TypedDict):
    retention_days: Optional[int]
    retention_includes_labelled: bool
    would_delete: int  # conversations a run would delete if it started now
    spared_labelled: int  # as old, and kept because someone labelled them
    spared_noted: int  # as old, not labelled, and kept because an expert left a note
    archives_checks: int  # checks made from experts' notes that would be archived with them


class Retention(TypedDict):
    retention_days: Optional[int]  # None: conversations are kept
    retention_includes_labelled: bool
    preview: RetentionPreview  # of the values asked about; of the saved ones when none are given


class RetentionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    retention_days: Optional[Days] = None
    retention_includes_labelled: Optional[StrictBool] = None  # left out: as it was
    confirm_delete: Optional[Annotated[StrictInt, Field(ge=0)]] = None  # how many conversations the caller agrees to lose


def _open(project_id: int, p: Principal) -> None:
    if project_id != p.project_id:  # another project's, or none: the same answer
        raise HTTPException(404, "Project not found")


def _includes(project: Project) -> bool:
    return bool((project.settings or {}).get(retention.INCLUDES_LABELLED))


@contextmanager
def _in_time(db: Session) -> Iterator[None]:
    """As other pages: no count runs longer than theirs may. And nobody waits long for a batch of the nightly run."""
    db.execute(text("SET LOCAL lock_timeout = '5s'"))
    try:
        with page_queries(db):
            yield
    except OperationalError as exc:
        if getattr(exc.orig, "sqlstate", "") != "55P03":
            raise
        raise Busy("The settings of this project are in use right now. Try again.") from exc


def _answer(db: Session, project: Project, days: Optional[int], includes: bool) -> Retention:
    found = retention.preview(db, project.id, days, includes_labelled=includes)
    return {"retention_days": project.retention_days, "retention_includes_labelled": _includes(project),
            "preview": {"retention_days": days, "retention_includes_labelled": includes, "would_delete": found.deletes, "spared_labelled": found.spared_labelled,
                        "spared_noted": found.spared_noted, "archives_checks": found.archives_checks}}


@router.get("/projects/{project_id}/retention")
def get_retention(project_id: int, days: Annotated[Optional[int], Query(ge=1, le=MAX_DAYS)] = None, includes_labelled: Optional[bool] = None,
                  p: Principal = Depends(current), db: Session = Depends(get_db)) -> Retention:
    """The project's limit, and how many conversations `days` would delete now. Changes nothing."""
    _open(project_id, p)
    project = db.get_one(Project, project_id)
    with _in_time(db):
        return _answer(db, project, project.retention_days if days is None else days,
                       _includes(project) if includes_labelled is None else includes_labelled)


@router.patch("/projects/{project_id}/retention")
def set_retention(project_id: int, body: RetentionIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Retention:
    """Delete conversations of this project `retention_days` after they started, every night; null keeps them all.

    When that would delete conversations that are there now, `confirm_delete` has to name at least as many, and not far more:
    otherwise 409, which says how many there are."""
    _open(project_id, p)
    if "retention_days" not in body.model_fields_set and body.retention_includes_labelled is None:
        raise HTTPException(422, "Send retention_days, retention_includes_labelled or both")
    with _in_time(db):
        # under a lock, as PATCH /settings: the settings are written back whole. One that lets new conversations in while this counts
        project = db.get_one(Project, project_id, with_for_update={"key_share": True}, populate_existing=True)
        days = body.retention_days if "retention_days" in body.model_fields_set else project.retention_days
        includes = _includes(project) if body.retention_includes_labelled is None else body.retention_includes_labelled
        if (days, includes) != (project.retention_days, _includes(project)):
            n = retention.preview(db, project_id, days, includes_labelled=includes).deletes
            if n and not n <= (body.confirm_delete or 0) <= 2 * n + 100:  # some may have gone since they were counted
                db.rollback()
                raise HTTPException(409, f"This would delete {n} conversation{'s' if n != 1 else ''} of this project for good in the next nightly run. "
                                         f"Send confirm_delete: {n} to agree.")
            project.retention_days = days
            project.settings = {**(project.settings or {}), retention.INCLUDES_LABELLED: includes}
            flag_modified(project, "settings")
            log.info("project %s: conversations are kept %s, labelled ones %s", project_id, f"{days} days" if days else "without a limit",
                     "too" if includes else "always")
        answer = _answer(db, project, days, includes)
    db.commit()
    return answer
