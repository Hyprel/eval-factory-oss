# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""How far a project's older conversations and results are copied to ClickHouse (services/backfill.py does it).

A project from before the switch to ClickHouse has one `eval_runs` row for its copy. Until that row is done, and afterwards for
those it gave up on, results of the
conversations it has not reached can still be under a version that no longer counts, so pages leave those out and say how
many there are. A project made since has nothing to copy: only `content_version` counts there."""
from __future__ import annotations

from typing import NamedTuple, Optional

from sqlalchemy import ColumnElement, and_, func, not_, or_, select
from sqlalchemy.orm import Session

from ..enums import EvalRunStatus
from ..models import CallLog, EvalRun

RESULTS_COPY = "results-copy-1"  # the live_key of that row: it exists once per project


class Copy(NamedTuple):
    after: Optional[int] = None  # conversations with a higher id are not reached yet; None: all are
    failed: tuple[int, ...] = ()  # reached, and could not be copied (their text cannot be masked, say)
    counted_as: dict[int, int] = {}  # metric -> the version its results from before the switch count as; empty once all are copied

    @property
    def under_way(self) -> bool:
        return self.after is not None

    def reached(self) -> ColumnElement[bool]:
        """SQL on CallLog: its results count on dashboards."""
        return and_(CallLog.content_version > 0, *([CallLog.id <= self.after] if self.after is not None else []),
                    *([CallLog.id.not_in(self.failed)] if self.failed else []))

    def missing(self) -> ColumnElement[bool]:
        return not_(self.reached())


def of(db: Session, project_id: int) -> Copy:
    row = db.execute(select(EvalRun.status, EvalRun.scope, EvalRun.metric_versions).where(
        EvalRun.project_id == project_id, EvalRun.live_key == RESULTS_COPY)).first()
    if row is None or (row.status != EvalRunStatus.RUNNING and not row.scope.get("failed")):
        return Copy()
    return Copy(None if row.scope.get("through") else int(row.scope.get("last_id") or 0), tuple(row.scope.get("failed") or ()),
                {int(m): v for m, v in row.metric_versions.items()})


class NotCopied(NamedTuple):
    """The conversations that are left out: `up_to` and `left_out` are for analytics_store.ScoreScope."""

    total: int
    up_to: Optional[int]
    left_out: list[int]  # up to `up_to`; a write that broke off can have left rows of them in ClickHouse


def not_copied(db: Session, project_id: int, *where: ColumnElement[bool]) -> NotCopied:
    copy = of(db, project_id)
    mine = select(CallLog.id).where(CallLog.project_id == project_id, or_(CallLog.content_version == 0, CallLog.id.in_(copy.failed)), *where)
    if copy.after is None:
        ids = list(db.scalars(mine))
        return NotCopied(len(ids), None, ids)
    n = db.scalar(select(func.count()).select_from(CallLog).where(CallLog.project_id == project_id, copy.missing(), *where)) or 0
    return NotCopied(n, copy.after, list(db.scalars(mine.where(CallLog.id <= copy.after))))
