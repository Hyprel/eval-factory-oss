# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The demo project of a self-hosted server: calls scored in advance, loaded into an empty project in one transaction.

`demo_project.json` is written by scripts/build_demo_project.py from selfhost/examples and selfhost/demo. Loading it makes
no model call and starts no background work. Deleting removes every row of the project, whatever was added to it since.
"""
from __future__ import annotations

import json
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .services import scores as score_store
from . import features, raw_payloads, windows
from . import insights_models as _insights_models  # noqa: F401  registers its tables, for delete_project
from . import tracker_models as _tracker_models  # noqa: F401  registers its tables, for delete_project
from .config import settings
from .db import Base
from .enums import CallStatus, MetricRole
from .eval.builtin import STARTER_METRICS
from .models import Agent, CallLog, Metric, Project
from .transcript import normalize

FILE = Path(__file__).with_name("demo_project.json")
VERSION = 1
# a call is stored a moment after it ends and scored a moment later, as a live one is
STORED_AFTER = timedelta(seconds=5)
SCORED_AFTER = timedelta(seconds=30)


# The starter metrics as every project gets them, by builtin_key. The first two fields are what a metric has when its
# spec does not say.
STARTERS: dict[str, dict[str, Any]] = {str(spec["builtin_key"]): {"pass_condition": {}, "trigger": "always", **spec} for spec in STARTER_METRICS}


class DemoError(Exception):
    """The demo cannot be loaded into this project; the message is for the person who asked."""


def offered() -> bool:
    """Whether this server offers the demo: self-hosted, with the file and the pages that show it (metrics needs
    conversations, which needs agents)."""
    return settings.selfhost and FILE.is_file() and features.enabled("metrics")


def read() -> dict[str, Any]:
    return json.loads(FILE.read_text(encoding="utf-8"))


def call_start(days_ago: int, clock: str, tz: str, now: datetime) -> datetime:
    """When a call "days_ago days ago at HH:MM" in time zone `tz` started, in UTC. A time still to come moves back a day."""
    zone = windows.tz_of(tz)
    day, at = now.astimezone(zone).date() - timedelta(days=days_ago), time.fromisoformat(clock)
    start = datetime.combine(day, at, tzinfo=zone).astimezone(timezone.utc)
    if start > now:
        start = datetime.combine(day - timedelta(days=1), at, tzinfo=zone).astimezone(timezone.utc)
    return start


def starter_metrics(db: Session, project_id: int) -> dict[str, Metric]:
    """The project's starter metrics by builtin_key, as they were made: the stored results are only true for those."""
    found = {m.builtin_key: m for m in db.scalars(select(Metric).where(Metric.project_id == project_id, Metric.agent_id.is_(None)))}
    out: dict[str, Metric] = {}
    for key, spec in STARTERS.items():
        m = found.get(key)
        if m is None or not m.enabled or any(getattr(m, field) != value for field, value in spec.items()):
            state = "missing" if m is None else "changed or switched off"
            raise DemoError(f'The demo needs the starter metrics as they come, but "{spec["name"]}" is {state} in this project. Load it into a new project.')
        out[key] = m
    return out


def load(db: Session, project: Project, data: dict[str, Any], now: Optional[datetime] = None) -> int:
    """Add the demo's agents, calls and results to an empty project and mark it as a demo. Returns the id of the call to
    start with. The caller holds the lock on the project and commits."""
    from .services.ingest import _upsert  # late: it imports the modules that import this one

    now = now or datetime.now(timezone.utc)
    tz = windows.project_tz(project)
    metrics = starter_metrics(db, project.id)
    for m in metrics.values():  # made-up data: these may decide without a person having said so
        m.role = MetricRole.DECIDING
    agents = {a["group"]: Agent(project_id=project.id, name=a["name"], language=a["language"], description=a["description"])
              for a in data["agents"]}
    db.add_all(agents.values())
    db.flush()
    ids: dict[str, int] = {}
    run_id = 0
    for c in data["calls"]:
        start = call_start(c["days_ago"], c["time"], tz, now)
        call = _upsert(db, project.id, agents[c["group"]].id, "api", {
            **{k: c[k] for k in ("external_id", "duration_s", "ended_reason", "customer_number", "metadata", "dynamic_variables")},
            "transcript": normalize(c["transcript"]), "call_started_at": start,
        })
        call.status, call.success, call.unscored = CallStatus.COMPLETED, c["success"], c["unscored"]
        call.created_at = min(start + timedelta(seconds=c["duration_s"]) + STORED_AFTER, now)
        ids[c["external_id"]] = call.id
        results = []
        for s in c["scores"]:
            m = metrics[s["metric"]]
            results.append({"metric_id": m.id, "metric_name": m.name, "metric_slug": m.slug, "metric_version": m.version,
                            "metric_type": m.type, "eval_type": m.eval_type, "created_at": min(call.created_at + SCORED_AFTER, now),
                            **{k: v for k, v in s.items() if k != "metric"}})
        for result in results:
            score_store.add_result(db, project_id=project.id, call_log_id=call.id, **result)
        run_id = run_id or score_store.manual_run(db, project.id)
        score_store.publish_results(db, call, results, run_id)
    start_call_id = ids[data["start_call"]]
    project.settings = {**(project.settings or {}), "demo": {"version": data["version"], "start_call_id": start_call_id, "judge": data["judge"]}}
    db.flush()
    return start_call_id


def delete_project(db: Session, project_id: int) -> tuple[list[str], list[str]]:
    """Delete the project and every row that belongs to it: each table with a project_id, children before parents; the
    two without one go with their metric or agent. Returns the stored recordings and the saved provider payloads,
    to remove after the commit."""
    recordings = list(db.scalars(select(CallLog.recording_path).where(CallLog.project_id == project_id, CallLog.recording_path != "")))
    originals = raw_payloads.bodies(db, project_id)
    # the one way the audit ledger's entries go: with their whole project (the trigger on sor_audit_events)
    db.execute(select(func.set_config("sor.purge_project", str(project_id), True)))
    for table in reversed(Base.metadata.sorted_tables):
        if "project_id" in table.columns:
            db.execute(delete(table).where(table.c.project_id == project_id))
    db.execute(delete(Project).where(Project.id == project_id))
    return recordings, originals
