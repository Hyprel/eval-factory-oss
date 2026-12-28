# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""An evaluation run: what results are written under. Its kind says whether they count (bucket3-contract.md §5.1)."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from ..enums import EvalRunKind, EvalRunStatus
from ..models import EvalRun, utcnow

ENGINE_VERSION = "1"  # bump when the scorer changes what the same metric and conversation give
COUNTING = (EvalRunKind.LIVE, EvalRunKind.RESCORE)  # the other runs' results stay inside them (eval_scores.run_scope_id)

# the run a job writes its results under, instead of the day's: a re-score's conversation
_UNDER: ContextVar[int] = ContextVar("eval_run", default=0)


@contextmanager
def writing_under(run_id: int) -> Iterator[None]:
    token = _UNDER.set(run_id)
    try:
        yield
    finally:
        _UNDER.reset(token)


def under() -> int:
    """The run `writing_under` names; 0 for none."""
    return _UNDER.get()


def open_run(db: Session, project_id: int, kind: EvalRunKind, metric_versions: Mapping[int, int]) -> int:
    """A run of this kind to write results under; does not commit. Live runs are shared: every live scoring of one day with
    the same metrics at the same versions writes under one. A manual one (results copied or written by hand) is done."""
    versions = {str(i): v for i, v in sorted(metric_versions.items())}
    values = dict(project_id=project_id, kind=kind, engine_version=ENGINE_VERSION, metric_versions=versions, scope={},
                  status=EvalRunStatus.DONE if kind == EvalRunKind.MANUAL else EvalRunStatus.OPEN,
                  finished_at=utcnow() if kind == EvalRunKind.MANUAL else None)
    if kind != EvalRunKind.LIVE:
        run = EvalRun(**values)
        db.add(run)
        db.flush()
        return run.id
    day = datetime.now(timezone.utc).date().isoformat()
    key = hashlib.sha256(json.dumps([ENGINE_VERSION, sorted(metric_versions.items()), day]).encode()).hexdigest()
    db.execute(pg_insert(EvalRun).values(live_key=key, **values).on_conflict_do_nothing(index_elements=["project_id", "live_key"]))
    return int(db.scalar(select(EvalRun.id).where(EvalRun.project_id == project_id, EvalRun.live_key == key)) or 0)
