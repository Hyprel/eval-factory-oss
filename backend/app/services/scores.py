# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Scores: what a metric measured on a conversation, and the verdict they add up to. The only place outside models and
migrations that touches the Postgres `scores` table (contract §4.2); every verdict is also written to ClickHouse
`eval_scores`, under one of the project's `eval_runs`.

A result is stored under the last version that changed the measuring, so a rename starts no new one. Dashboards count the
results of `metrics.scoring_version`, the live version (contract §8.2); `metric_edited` and `restate_metric` move it.

Locks: whoever writes a result takes the metric's row first (shared), then the conversation's. `restate_metric` holds the
metric's row for one batch, and at its end the conversations' after it; a delete holds only the conversation's. So none
waits in a circle.
Rows of the `scores` table come last, after their conversation."""
from __future__ import annotations

import json
import logging
import threading
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, NamedTuple, Optional, TypedDict, cast

from sqlalchemy import (ARRAY, BigInteger, ColumnElement, CursorResult, Exists, Select, String, and_, case, delete, event, exists, func, or_, select,
                        update)
from sqlalchemy import cast as cast_
from sqlalchemy.orm import Session, aliased

from .. import analytics_store, stack
from ..analytics_store import CountRule, Quote, ScoreRecord, ScoreScope, ScoreTally
from ..enums import CallStatus, EvalRunKind, EvalState, EvalType, MetricRole, MetricType, ScoreMetricType, ScoreStatus
from ..eval.verdict import call_outcome, effective_condition, passes
from ..models import Agent, AgentMetricOff, AlertRule, CallLog, EvalRun, Issue, Metric, MetricVersion, Project, Score, ScoreRow, utcnow
from ..db import long_list, session_scope
from . import conversations, copied, runs
from .errors import AnalyticsUnavailable
from .runs import ENGINE_VERSION

log = logging.getLogger(__name__)
__all__ = ["ENGINE_VERSION", "ScoreRecord", "ScoreView", "VERSIONED"]

# what a version keeps of the metric's columns; it also keeps the judge (judge_of), which follows the project's default
VERSIONED = ("name", "description", "category", "role", "type", "eval_type", "enum_values", "prompt", "criteria", "code", "trigger",
             "trigger_prompt", "trigger_code", "uses_knowledge", "extraction", "pass_condition", "model")
# an edit of these (or of the judge) starts a new scoring version
MEASURING = tuple(k for k in VERSIONED if k not in ("name", "description", "category", "role"))
SME_TYPE = ScoreMetricType.SME  # memory.SME_METRIC_TYPE: an expert's review, a result with no metric behind it by design


class ScoreView(ScoreRow):
    state: EvalState
    scoring_version: int
    stale: bool  # made with an earlier version of the metric, or on an earlier version of the conversation
    metric_changed: bool  # the first of the two


@dataclass
class History:
    """A metric's versions, and which of them measure the same."""

    live: int = 0  # 0: no such metric
    newest: int = 0
    versions: list[int] = field(default_factory=list)  # ascending
    snapshots: list[Mapping[str, Any]] = field(default_factory=list)
    # the versions that changed the measuring, ascending; `rule_only`: those that changed nothing but the pass rule
    starts: list[int] = field(default_factory=list)
    rule_only: set[int] = field(default_factory=set)
    informational: bool = False  # the metric's role now: its results neither pass nor fail

    def start(self, version: int) -> int:
        """The last version up to this one that changed the measuring; one older than the history stands for itself."""
        at = bisect_right(self.starts, version)
        return self.starts[at - 1] if at else version

    def _name(self, start: int) -> int:
        # versions filled in by the migration can point at a rename: its results are stored there
        return self.live if self.live and self.start(self.live) == start else start

    def home(self, version: int) -> int:
        """Where a result made with this version of the metric is stored."""
        return self._name(self.start(version))

    def family(self, version: int) -> int:
        """The first version whose answers this one only judges by another rule."""
        start = self.start(version)
        while start in self.rule_only:
            start = self.starts[self.starts.index(start) - 1]
        return start

    def onward(self, version: int) -> list[int]:
        """`home`, and every later version that judges the same answers by another rule."""
        start = self.start(version)
        out = [self._name(start)]
        for later in self.starts[bisect_right(self.starts, start):]:
            if later not in self.rule_only:
                break
            out.append(self._name(later))
        return out

    def rule(self, version: int, eval_type: str) -> Optional[tuple[Optional[dict[str, Any]]]]:
        """(pass condition,) of a version for an answer of this type; None when the history does not say, or the version
        gives answers of another type."""
        at = bisect_right(self.versions, version)
        if not at or "pass_condition" not in (said := self.snapshots[at - 1]) or said.get("eval_type", eval_type) != eval_type:
            return None
        return (said["pass_condition"],)

    def pending(self) -> Optional[int]:
        """The version that becomes the live one once old results are judged by its pass rule."""
        newest = self.home(self.newest)
        return newest if newest > self.live and self.family(newest) == self.family(self.live) else None

    def judges(self, version: int, made_with: int, eval_type: str) -> bool:
        """Whether this version's pass rule applies to a stored answer: only the rule changed since, or the version it was
        made with never gave answers of this type (a repair relabelled it), so it has no verdict of its own to keep."""
        return self.family(version) == self.family(made_with) or self.rule(made_with, eval_type) is None


def _changed(before: Mapping[str, Any], after: Mapping[str, Any]) -> set[str]:
    """What differs in the measuring. A field older snapshots do not have was empty then."""
    def said(snapshot: Mapping[str, Any], key: str) -> Any:
        value = snapshot.get(key)
        return None if value in ("", [], {}) or value is False else value

    changed = {k for k in MEASURING if said(before, k) != said(after, k)}
    old, new = before.get("judge"), after.get("judge")
    if old and new and _named(old) and _named(new) and _model(old) != _model(new):
        changed.add("judge")
    return changed


def _named(judge: Optional[Mapping[str, str]]) -> bool:
    """Whether this says which model judged: a snapshot made before snapshots held it, or while no key could, does not."""
    return bool(judge and judge["provider"] and judge["model"])


def _model(judge: Mapping[str, str]) -> tuple[str, str]:
    return judge["provider"], judge["model"]


def histories(db: Session, metric_ids: Iterable[int], *, lock: bool = False) -> dict[int, History]:
    """`lock`: no edit of these metrics commits, and none is half seen, until this session ends."""
    ids = sorted(set(metric_ids))
    if not ids:
        return {}
    q = select(Metric.id, Metric.version, Metric.scoring_version, Metric.role, *(getattr(Metric, k) for k in MEASURING)).where(Metric.id.in_(ids))
    q = q.order_by(Metric.id)
    metrics = db.execute(q.with_for_update(read=True) if lock else q).all()
    out = {m.id: History(newest=m.version or 1, informational=m.role == MetricRole.INFORMATIONAL) for m in metrics}
    rows = db.execute(select(MetricVersion.metric_id, MetricVersion.version, MetricVersion.snapshot)
                      .where(MetricVersion.metric_id.in_(list(out))).order_by(MetricVersion.metric_id, MetricVersion.version)).all()
    kept = {(metric_id, version) for metric_id, version, _ in rows}
    # a metric never edited has no row: it is what it was
    now = [(m.id, m.version or 1, m._asdict()) for m in metrics if (m.id, m.version or 1) not in kept]
    judged: dict[int, Mapping[str, str]] = {}  # the last judge the versions so far name: the next one is compared with it
    for metric_id, version, snapshot in [*rows, *now]:
        h = out[metric_id]
        changed = _changed({**h.snapshots[-1], "judge": judged.get(metric_id)}, snapshot) if h.snapshots else set(MEASURING)
        if _named(snapshot.get("judge")):
            judged[metric_id] = snapshot["judge"]
        if changed:
            h.starts.append(version)
            if changed == {"pass_condition"}:
                h.rule_only.add(version)
        h.versions.append(version)
        h.snapshots.append(snapshot)
    for m in metrics:
        out[m.id].live = m.scoring_version or out[m.id].start(out[m.id].newest)
    return out


# the errors that say the question cannot be answered, not that asking failed (bucket3-contract.md §9.4)
UNDECIDABLE = ("judge_uncertain", "unverified_evidence", "budget_exceeded")


def judge_of(db: Session, metric: Metric) -> Optional[dict[str, str]]:
    """The model that judges the metric as it now is; None for one that code decides."""
    if metric.type == MetricType.CUSTOM_CODE:
        return None
    override = metric.model or {}
    provider, model = stack.judge_name(db, db.get_one(Project, metric.project_id), override)
    return {"provider": provider, "model": model, "source": "metric" if override.get("provider") else "project"}


def definition(db: Session, metric: Metric) -> dict[str, Any]:
    """What a version of the metric keeps."""
    return {**{name: getattr(metric, name) for name in VERSIONED}, "judge": judge_of(db, metric)}


def following_the_default(db: Session, project_id: int) -> dict[int, dict[str, Any]]:
    """Take before the project's default judge changes, for `judge_changed`: each metric as it is defined now."""
    q = select(Metric).where(Metric.project_id == project_id, Metric.archived_at.is_(None)).order_by(Metric.id)
    return {m.id: definition(db, m) for m in db.scalars(q.with_for_update(key_share=True))}  # who only adds rows that name one need not wait


def _kept_judge(db: Session, metric_id: int) -> Optional[dict[str, str]]:
    """The last judge a version of the metric names."""
    snapshots = db.scalars(select(MetricVersion.snapshot).where(MetricVersion.metric_id == metric_id).order_by(MetricVersion.version.desc()))
    return next((s["judge"] for s in snapshots if _named(s.get("judge"))), None)


def _judge_move(db: Session, metric_id: int, was: Optional[dict[str, str]], now: Optional[dict[str, str]]) -> tuple[Optional[dict[str, str]], bool]:
    """What the versions must take on when the judge goes from `was` to `now`: the judge until now, when no version names
    it and it is about to be lost, and whether `now` is another model. With no judge in between (no key), the last one a
    version names is what `now` is compared with."""
    kept = _kept_judge(db, metric_id)
    old = was if _named(was) else kept
    if old is None or (now and _named(now) and _model(now) == _model(old)):
        return None, False
    return (None if kept and _model(kept) == _model(old) else old), _named(now)


def judge_changed(db: Session, before: Mapping[int, Mapping[str, Any]]) -> None:
    """A new version, and so a new scoring version, of each of these metrics that another model judges now."""
    db.flush()
    for metric_id, was in before.items():
        metric = db.get_one(Metric, metric_id)
        now = definition(db, metric)
        unwritten, moved = _judge_move(db, metric_id, was["judge"], now["judge"])
        if unwritten:
            if db.scalar(select(MetricVersion.id).where(MetricVersion.metric_id == metric_id).limit(1)):
                metric.version += 1  # no version is ever rewritten
                db.add(MetricVersion(metric_id=metric_id, version=metric.version, snapshot={**was, "judge": unwritten}, note="The judge until now"))
                metric_edited(db, metric)
            else:
                db.add(MetricVersion(metric_id=metric_id, version=metric.version, snapshot={**was, "judge": unwritten}, note="Original"))
        if moved:
            metric.version += 1
            db.add(MetricVersion(metric_id=metric_id, version=metric.version, snapshot=now, note="The project's judge model changed"))
            metric_edited(db, metric)


def judges(db: Session, project_id: int) -> dict[int, tuple[Optional[dict[str, str]], int]]:
    """Take before a provider key is saved or deleted, for `key_changed`: the model that judges each metric now, and the
    metric's version. Nothing is locked: a diagnosis holds metrics, and a key change that moves no judge does not wait for it."""
    return {m.id: (judge_of(db, m), m.version) for m in db.scalars(select(Metric).where(Metric.project_id == project_id, Metric.archived_at.is_(None)))}


def key_changed(db: Session, before: Mapping[int, tuple[Optional[dict[str, str]], int]]) -> None:
    """`judge_changed`, holding only the metrics whose versions a saved or deleted key changes."""
    db.flush()
    moved = [i for i, (was, _) in before.items() if any(_judge_move(db, i, was, judge_of(db, db.get_one(Metric, i))))]
    if not moved:
        return
    q = select(Metric).where(Metric.id.in_(moved)).order_by(Metric.id).with_for_update(key_share=True).execution_options(populate_existing=True)
    held: dict[int, dict[str, Any]] = {}
    for m in db.scalars(q):
        was, version = before[m.id]
        # an edit this one waited behind wrote down who judged. Else `was` does, which a release may have moved since
        held[m.id] = {**definition(db, m), "judge": (_kept_judge(db, m.id) if m.version != version else None) or was}
    judge_changed(db, held)


def state_of(status: str, passed: Optional[bool], details: Optional[Mapping[str, Any]] = None) -> EvalState:
    if status == ScoreStatus.ERROR and (details or {}).get("reason_code") in UNDECIDABLE:
        return EvalState.NOT_DERIVABLE
    if status == ScoreStatus.OK:
        return EvalState.FAIL if passed is False else EvalState.PASS
    return EvalState.NOT_APPLICABLE if status == ScoreStatus.NOT_APPLICABLE else EvalState.ERROR


def record_of(call: CallLog, result: Mapping[str, Any], run_id: int, *, has_rule: bool, created_at: Optional[datetime] = None,
              inputs_sha256: Optional[str] = None, metadata: Optional[dict[str, str]] = None, run_kind: str = EvalRunKind.LIVE,
              role: str = MetricRole.OBSERVATIONAL) -> ScoreRecord:
    """The eval_scores row of one metric's result on the visible version of `call`. `run_kind`: the run's; `role`: the
    metric's when it was scored."""
    value = result.get("value")
    number = float(value) if isinstance(value, (int, float)) else None
    details = dict(result.get("details") or {})
    tools = details.pop("tools", None) or []
    details["inputs_sha256"] = inputs_sha256 or conversations.inputs_sha256(call)
    evidence = [e for e in result.get("evidence") or [] if isinstance(e, dict)]
    if any(set(e) - set(Quote.model_fields) for e in evidence):  # a checklist's items: `quotes` has no place for them
        details["evidence"] = evidence
    return ScoreRecord(
        project_id=call.project_id, conversation_id=call.id, conversation_started_at=conversations.ref_of(call).started_at, metric_id=int(result["metric_id"]),
        scoring_version=int(result.get("metric_version") or 1), run_kind=run_kind, run_id=run_id,
        run_scope_id=0 if run_kind in runs.COUNTING else run_id, role=role, content_version=call.content_version,
        state=state_of(result["status"], result.get("passed"), details), has_rule=has_rule, reason_code=str(details.get("reason_code") or ""),
        value=value, value_num=number, explanation=result.get("explanation") or "", quotes=[Quote.of(e) for e in evidence], tools=tools,
        details=details,
        metric_slug=result.get("metric_slug") or "", metric_name=result.get("metric_name") or "",
        metric_type=str(result.get("metric_type") or ScoreMetricType.LLM_JUDGE), eval_type=str(result.get("eval_type") or EvalType.BINARY),
        engine_version=ENGINE_VERSION, latency_ms=max(0, int(result.get("latency_ms") or 0)), agent_id=call.agent_id or 0,
        agent_version=call.agent_version or "", environment=str(call.environment), channel=str(conversations.stored_channel(call)), source=call.source,
        tags=list(call.tags or []), metadata=conversations.flat_metadata(call) if metadata is None else metadata,
        created_at=created_at or utcnow())


def scored_results(call: CallLog, run_id: int, inputs_sha256: str) -> list[dict[str, Any]]:
    """What this run already decided about the visible version, as the scorer returns it: a retried job keeps these
    and asks only for the rest (contract §4.6). An errored metric is asked again, and so is one decided from other inputs
    (`inputs_sha256`: the ones being scored now)."""
    ref = conversations.ref_of(call)
    done = analytics_store.scored_in_run(ref, run_id) if call.content_version else set()
    if not done:
        return []
    found = [r for r in analytics_store.read_scores([ref], metric_ids=sorted(done))[call.id]
             if r.run_id == run_id and r.content_version == ref.content_version and r.state not in (EvalState.ERROR, EvalState.NOT_DERIVABLE)
             and r.details.get("inputs_sha256") == inputs_sha256 and not r.target_step_idx and not r.target_span_id]
    latest = {r.metric_id: r for r in sorted(found, key=lambda r: r.scoring_version)}
    return [{"metric_id": r.metric_id, "metric_name": r.metric_name, "metric_slug": r.metric_slug, "metric_version": r.scoring_version,
             "metric_type": ScoreMetricType(r.metric_type), "eval_type": EvalType(r.eval_type),
             "status": ScoreStatus.NOT_APPLICABLE if r.state == EvalState.NOT_APPLICABLE else ScoreStatus.OK,
             "value": r.value, "passed": r.state == EvalState.PASS if r.has_rule and r.state in (EvalState.PASS, EvalState.FAIL) else None,
             "explanation": r.explanation, "evidence": _evidence(r), "details": _details(r), "latency_ms": r.latency_ms} for r in latest.values()]


def _evidence(record: ScoreRecord) -> list[Any]:
    return record.details.get("evidence") or [q.as_evidence() for q in record.quotes]


def _details(record: ScoreRecord) -> dict[str, Any]:
    out = {k: v for k, v in record.details.items() if k not in ("inputs_sha256", "evidence")}
    return {**out, "tools": record.tools} if record.tools else out


def judged(record: ScoreRecord, version: int, history: History) -> ScoreRecord:
    """The same answer as a result of `version`, by that version's pass rule."""
    changes: dict[str, Any] = {"scoring_version": version}
    if (rule := history.rule(version, record.eval_type)) is not None:
        if record.state in (EvalState.PASS, EvalState.FAIL):
            passed = passes(record.eval_type, record.value, rule[0])
            changes.update(state=EvalState.FAIL if passed is False else EvalState.PASS, has_rule=passed is not None)
        else:
            changes["has_rule"] = effective_condition(record.eval_type, rule[0]) is not None
    return record.model_copy(update=changes)


def unruled(record: ScoreRecord, history: History) -> ScoreRecord:
    """A stored result as it is shown: one of an informational metric neither passes nor fails. The row keeps what the pass
    rule said, so that a change of role writes nothing."""
    if not history.informational:
        return record
    # without a pass rule, "pass" only says an answer was given
    return record.model_copy(update={"has_rule": False, "state": EvalState.PASS if record.state == EvalState.FAIL else record.state})


def write_scores(db: Session, call: CallLog, run_id: int, verdicts: Sequence[ScoreRecord]) -> None:
    analytics_store.write_scores(list(verdicts))


def write_to_run(db: Session, call: CallLog, run_id: int, records: Sequence[ScoreRecord]) -> None:
    """Rows of a run that keeps them to itself (a comparison). Nothing for a conversation deleted meanwhile."""
    if _still_there(db, call.id):
        write_scores(db, call, run_id, records)


def run_view(record: ScoreRecord) -> ScoreView:
    """A run's own row, shown as a conversation's page shows a result."""
    return _view(record, 0, False, False)


def _still_there(db: Session, call_id: int) -> bool:
    """Whether the conversation exists, and if so it does until this session ends: a delete waits, and then removes what
    was written meanwhile. A key-share lock: only a delete or an explicit row lock waits for it, no ordinary update."""
    return db.scalar(select(CallLog.id).where(CallLog.id == call_id).with_for_update(read=True, key_share=True)) is not None


def live_run(db: Session, project_id: int, metrics: Iterable[Mapping[str, Any]]) -> int:
    """The run a scoring of now writes under: the one `runs.writing_under` names, else the day's live run for this set of
    metrics."""
    if under := runs.under():
        return under
    made = {int(m["id"]): int(m.get("version") or 1) for m in metrics if m.get("id")}
    known = histories(db, made)
    return runs.open_run(db, project_id, EvalRunKind.LIVE, {i: known[i].home(v) if i in known else v for i, v in made.items()})


def manual_run(db: Session, project_id: int) -> int:
    """A run of its own for results that are copied or written by hand (the backfill, the demo)."""
    return runs.open_run(db, project_id, EvalRunKind.MANUAL, {})


def has_rule(result: Mapping[str, Any], condition: Optional[dict[str, Any]]) -> bool:
    return effective_condition(str(result.get("eval_type") or EvalType.BINARY), condition) is not None


def publish_results(db: Session, call: CallLog, results: Sequence[Mapping[str, Any]], run_id: int, content_version: Optional[int] = None,
                    inputs_sha256: Optional[str] = None) -> None:
    """Write these results to ClickHouse under the visible version of the conversation (an expert's note has no metric
    and stays in Postgres). Nothing is written for a conversation deleted meanwhile."""
    with_metric = [r for r in results if r.get("metric_id")]
    if not with_metric:
        return
    known = histories(db, (r["metric_id"] for r in with_metric), lock=True)
    db.flush()  # a conversation this session adds has its row
    if not _still_there(db, call.id):
        return
    conversations.ensure_in_clickhouse(db, call)
    metrics = {i: (rule, role) for i, rule, role in db.execute(
        select(Metric.id, Metric.pass_condition, Metric.role).where(Metric.id.in_({r["metric_id"] for r in with_metric})))}
    kind = db.scalar(select(EvalRun.kind).where(EvalRun.id == run_id)) or EvalRunKind.LIVE
    run_kind = EvalRunKind.RESCORE if kind == EvalRunKind.MANUAL else kind  # what is written by hand counts as a re-score
    records: list[ScoreRecord] = []
    for r in with_metric:
        rule, role = metrics.get(r["metric_id"], (None, MetricRole.OBSERVATIONAL))
        records.append(record_of(call, r, run_id, has_rule=has_rule(r, rule), created_at=r.get("created_at"), inputs_sha256=inputs_sha256,
                                 run_kind=run_kind, role=role))
    if content_version:
        records = [r.model_copy(update={"content_version": content_version}) for r in records]
    write_scores(db, call, run_id, [r for made in records for r in under_its_versions(made, known.get(made.metric_id))])


def under_its_versions(record: ScoreRecord, history: Optional[History]) -> list[ScoreRecord]:
    """The rows a result is stored as: under its version and, by their rules, under the later ones that changed only the
    pass rule, so one that arrives after such an edit is not missed. While old results wait to be judged by a new rule, one
    made with it is also stored by the rule that still counts."""
    if history is None:
        return [record]
    versions = set(history.onward(record.scoring_version))
    if history.pending() is not None and history.family(record.scoring_version) == history.family(history.live):
        versions.add(history.live)
    return [judged(record, v, history) for v in sorted(versions)]


def scores_of(db: Session, call_ids: Sequence[int]) -> dict[int, list[ScoreView]]:
    """What a conversation's page shows: each metric's newest result up to its live version, and experts' reviews.
    `stale`: made with an earlier version of the metric or on an earlier version of the conversation.

    Results come from ClickHouse. The Postgres rows are read for a conversation not copied there yet (content_version 0),
    and for what is only stored there: experts' reviews, and results a replay marks as not applicable."""
    out: dict[int, list[ScoreView]] = {i: [] for i in call_ids}
    calls = {c.id: c for c in db.scalars(select(CallLog).where(CallLog.id.in_(list(call_ids))).options(conversations.defer_mirror()))}
    stored = analytics_store.read_scores([conversations.ref_of(c) for c in calls.values() if c.content_version])
    mirror: dict[int, dict[Optional[int], Score]] = {i: {} for i in calls}
    reviews: dict[int, list[Score]] = {i: [] for i in calls}
    for s in db.scalars(select(Score).where(Score.call_log_id.in_(list(calls))).order_by(Score.id)):
        if s.metric_id is None:
            reviews[s.call_log_id or 0].append(s)
        else:
            mirror[s.call_log_id or 0][s.metric_id] = s
    known = histories(db, {r.metric_id for found in stored.values() for r in found} | {m for rows_ in mirror.values() for m in rows_ if m})
    copies = {pid: copied.of(db, pid) for pid in {c.project_id for c in calls.values()}}
    for call_id, call in calls.items():
        copy = copies[call.project_id]
        # not reached by the copy yet: results from before the switch count as the version that was live then
        least = {} if copy.after is not None and call_id <= copy.after else copy.counted_as
        outdated = bool((call.call_metadata or {}).get("scores_stale"))
        newest: dict[int, ScoreRecord] = {}
        for r in stored.get(call_id, []):
            h = known.get(r.metric_id)  # None: a metric deleted for good, whose results are removed
            if h and r.scoring_version <= h.live and not r.target_step_idx and not r.target_span_id:
                if r.metric_id not in newest or r.scoring_version > newest[r.metric_id].scoring_version:
                    newest[r.metric_id] = r
        views: list[tuple[int, ScoreView]] = []
        for metric_id, r in newest.items():
            row = mirror[call_id].pop(metric_id, None)
            changed = max(r.scoring_version, least.get(metric_id, 0)) < known[metric_id].live
            views.append((row.id if row else 0, _view(unruled(r, known[metric_id]), row.id if row else 0, outdated or changed or r.content_version != call.content_version, changed)))
        for s in [*mirror[call_id].values(), *reviews[call_id]]:
            h = known.get(s.metric_id or 0)
            version = h.home(s.metric_version) if h else s.metric_version
            changed = bool(h and max(version, least.get(s.metric_id or 0, 0)) < h.live)
            views.append((s.id, {**s.as_dict(), "state": state_of(s.status, s.passed, s.details), "scoring_version": version, "stale": outdated or changed,
                                 "metric_changed": changed}))
        out[call_id] = [v for _, v in sorted(views, key=lambda pair: (pair[0] == 0, pair[0], pair[1]["metric_id"] or 0))]
    return out


def _view(r: ScoreRecord, row_id: int, stale: bool, metric_changed: bool) -> ScoreView:
    """`row_id`: the Postgres row's id, 0 without one; such a result is shown under a negative number of its own."""
    status = {EvalState.PASS: ScoreStatus.OK, EvalState.FAIL: ScoreStatus.OK,
              EvalState.NOT_APPLICABLE: ScoreStatus.NOT_APPLICABLE}.get(EvalState(r.state), ScoreStatus.ERROR)
    return {"id": row_id or -r.metric_id, "project_id": r.project_id, "call_log_id": r.conversation_id, "metric_id": r.metric_id, "metric_name": r.metric_name,
            "metric_slug": r.metric_slug, "metric_version": r.scoring_version, "metric_type": ScoreMetricType(r.metric_type),
            "eval_type": EvalType(r.eval_type), "status": status, "value": r.value,
            "passed": r.state == EvalState.PASS if r.has_rule and status == ScoreStatus.OK else None, "explanation": r.explanation,
            "evidence": _evidence(r), "details": _details(r), "latency_ms": r.latency_ms, "created_at": r.created_at.isoformat(),
            "state": EvalState(r.state), "scoring_version": r.scoring_version, "stale": stale, "metric_changed": metric_changed}


class Counting(NamedTuple):
    """Which rows of eval_scores count on dashboards, for analytics_store's queries. The same rule as `score_counts`."""

    live: list[tuple[int, int]]  # (metric id, scoring version)
    excluded: list[tuple[int, int]]  # (metric id, agent id) that do not count; agent 0: no agent
    agents: list[int]  # the project's agents: any other number in ClickHouse is a deleted agent and reads as 0
    deciding: list[int]  # the metrics of `live` that decide whether a conversation passed
    informational: list[int]  # those of `live` whose results neither pass nor fail

    def rule(self, metric_id: Optional[int] = None) -> CountRule:
        """For analytics_store; with `metric_id`, of that metric alone, whose own pass or fail is then the verdict."""
        mine = metric_id is None
        return CountRule([v for v in self.live if mine or v[0] == metric_id], self.agents, [e for e in self.excluded if mine or e[0] == metric_id],
                         self.deciding if mine else None, self.informational)

    def on(self, agent_id: Optional[int]) -> set[int]:
        """The metrics whose results count on a conversation of this agent."""
        agent = agent_id if agent_id in self.agents else 0
        return {m for m, _ in self.live} - {m for m, a in self.excluded if a == agent}


def counting(db: Session, project_id: int) -> Counting:
    metrics = db.execute(select(Metric.id, Metric.agent_id, Metric.role).where(
        Metric.project_id == project_id, Metric.enabled.is_(True), Metric.archived_at.is_(None)).order_by(Metric.id)).all()
    known = histories(db, (m.id for m in metrics))
    # The scope is read here, not with ->> in SQL: Postgres refuses a config that holds a \u0000 anywhere, which another provider's may.
    agents = {a.id: (a.provider_config or {}).get("eval_scope") == "agent" for a in db.execute(
        select(Agent.id, Agent.provider_config).where(Agent.project_id == project_id).order_by(Agent.id))}
    off = {(m, a) for m, a in db.execute(select(AgentMetricOff.metric_id, AgentMetricOff.agent_id).where(AgentMetricOff.agent_id.in_(list(agents))))}
    excluded = [(m.id, a) for m in metrics for a in [0, *agents]
                if (m.id, a) in off or (m.agent_id != a if m.agent_id else agents.get(a, False))]
    return Counting([(m.id, known[m.id].live) for m in metrics], excluded, list(agents), [m.id for m in metrics if m.role == MetricRole.DECIDING],
                    [m.id for m in metrics if m.role == MetricRole.INFORMATIONAL])


class Coverage(TypedDict):
    scored: int
    eligible: int


def listed(call_ids: Sequence[int]) -> ColumnElement[bool]:
    """SQL on CallLog: one of these conversations, however many: as one parameter. Ask inside db.long_list."""
    return CallLog.id.in_(select(func.unnest(cast_(list(call_ids), ARRAY(BigInteger)))))


def coverage(db: Session, project_id: int, scored: Mapping[int, int], *where: ColumnElement[bool],
             silent: Callable[[], Sequence[int]] = tuple) -> dict[int, Coverage]:
    """Per counting metric: on how many of the conversations it applies to there is a result of its live version.
    `where` selects the conversations; `scored`: distinct conversations with such a result, from ClickHouse; `silent`: those
    in which nobody spoke, which no metric applies to."""
    counts = counting(db, project_id)
    of_agent = select(CallLog.agent_id, func.count()).where(CallLog.project_id == project_id, copied.of(db, project_id).reached(), *where).group_by(CallLog.agent_id)
    per_agent = {a or 0: n for a, n in db.execute(of_agent)}
    if left_out := silent():
        with long_list(db):
            for agent_id, n in db.execute(of_agent.where(listed(left_out))):
                per_agent[agent_id or 0] -= n
    total, out = sum(per_agent.values()), {}
    without: dict[int, int] = {}
    for metric_id, agent_id in counts.excluded:
        without[metric_id] = without.get(metric_id, 0) + per_agent.get(agent_id, 0)
    for metric_id, _ in counts.live:
        eligible = total - without.get(metric_id, 0)
        out[metric_id] = Coverage(scored=min(scored.get(metric_id, 0), eligible), eligible=eligible)
    return out


class Standing(NamedTuple):
    tally: ScoreTally
    coverage: Coverage


def standings(db: Session, project_id: int, *where: ColumnElement[bool]) -> dict[int, Standing]:
    """Per counting metric: its results of all time, and on how many conversations it has one. `where` selects customers'
    conversations in Postgres. Results of conversations not copied yet are in the tally, and not in the coverage."""
    found: dict[int, list[ScoreTally]] = {}
    rule, copy, without = counting(db, project_id).rule(), copied.of(db, project_id), copied.not_copied(db, project_id)
    scope = ScoreScope(project_id, rule, left_out=without.left_out, up_to=without.up_to)
    for day in analytics_store.count_scores(scope):
        found.setdefault(day.metric_id, []).append(day.tally)
    of = coverage(db, project_id, {m: sum(t.errored + t.not_applicable + t.not_derivable + t.measured for t in days) for m, days in found.items()}, *where,
                  silent=lambda: analytics_store.without_words(project_id))
    if not without.total:
        return _standings(of, found)
    since = counts_since(db, [m for m, _ in rule.live], copy)
    old = (select(Score.metric_id, Score.metric_version, Score.status, Score.passed, func.count()).join(CallLog, CallLog.id == Score.call_log_id)
           .where(CallLog.project_id == project_id, copy.missing(), Score.metric_id.is_not(None), score_counts(), *where))
    for metric_id, version, status, passed, n in db.execute(old.group_by(Score.metric_id, Score.metric_version, Score.status, Score.passed)):
        if version < since.get(metric_id or 0, 0):
            continue
        ok = status == ScoreStatus.OK
        found.setdefault(metric_id or 0, []).append(ScoreTally(
            passed=n * (ok and passed is True), failed=n * (ok and passed is False), errored=n * (status == ScoreStatus.ERROR),
            not_applicable=n * (status == ScoreStatus.NOT_APPLICABLE), not_derivable=0, measured=n * ok, value_sum=0, value_count=0))
    return _standings(of, found)


OVERDUE_AFTER = timedelta(minutes=30)


class Counts(NamedTuple):
    """One metric's conversations of a period, for health (bucket3-contract.md §5.4, §11)."""

    passed: int
    failed: int
    error: int
    not_derivable: int
    not_applicable: int
    overdue: int  # received since the scoring version began, over OVERDUE_AFTER ago, and without a result
    eligible: int  # those the metric should score


def counts(db: Session, project_id: int, metric_ids: Iterable[int], start: datetime, end: datetime, agent_id: Optional[int] = None) -> dict[int, Counts]:
    """Customers' conversations that started in the period, counted as the dashboards count them (`counting`). A metric that
    counts nowhere is left out. `agent_id` 0: conversations of no agent."""
    on, wanted = counting(db, project_id), set(metric_ids)
    mine = [m for m, _ in on.live if m in wanted]
    if not mine:
        return {}
    without, silent = copied.not_copied(db, project_id), set(analytics_store.without_words(project_id))
    scope = ScoreScope(project_id, on.rule(), start, end, agent_id=agent_id, left_out=without.left_out, up_to=without.up_to)
    where = [CallLog.environment.in_(scope.environments or ()), CallLog.started_at >= start, CallLog.started_at < end]
    if agent_id is not None:  # as `counting`: a deleted agent's number reads as no agent
        where.append(CallLog.agent_id == agent_id if agent_id else CallLog.agent_id.is_(None) | CallLog.agent_id.not_in(on.agents))
    tallies: dict[int, list[ScoreTally]] = {}
    for day in analytics_store.count_scores(scope):
        tallies.setdefault(day.metric_id, []).append(day.tally)
    covered = coverage(db, project_id, {}, *where, silent=lambda: list(silent))
    began = _began(db, mine)
    on_for = _on_for_agents(db, project_id)
    waiting_long = db.execute(select(CallLog.id, CallLog.agent_id, CallLog.created_at).where(
        CallLog.project_id == project_id, copied.of(db, project_id).reached(), *where,
        CallLog.created_at > min(began.values()), CallLog.created_at < utcnow() - OVERDUE_AFTER)).all()
    out: dict[int, Counts] = {}
    for metric_id in mine:
        late = [c.id for c in waiting_long if c.created_at > max(began[metric_id], on_for.get((c.agent_id, metric_id), began[metric_id]))
                and c.id not in silent and metric_id in on.on(c.agent_id)]
        have = set(analytics_store.conversations_with(scope, metric_id)) if late else set()
        t = ScoreTally(*(sum(column) for column in zip(*tallies.get(metric_id, [ScoreTally(0, 0, 0, 0, 0, 0, 0, 0)]))))
        out[metric_id] = Counts(t.passed, t.failed, t.errored, t.not_derivable, t.not_applicable, sum(i not in have for i in late),
                                covered[metric_id]["eligible"])
    return out


def _began(db: Session, metric_ids: Sequence[int]) -> dict[int, datetime]:
    """Since when a conversation without a result of each metric is waiting for one: when its scoring version began (the
    first version was saved whose answers the live one counts), or when the metric was last switched on, if later."""
    known = histories(db, metric_ids)
    saved = {(m, v): at for m, v, at in db.execute(select(MetricVersion.metric_id, MetricVersion.version, MetricVersion.created_at)
                                                  .where(MetricVersion.metric_id.in_(list(metric_ids))))}
    out: dict[int, datetime] = {}
    for metric_id, created, on in db.execute(select(Metric.id, Metric.created_at, Metric.switched_on_at).where(Metric.id.in_(list(metric_ids)))):
        h = known[metric_id]
        family = h.family(h.live)
        # the first version on record may have been written at the first edit, long after the metric began to score
        began = saved.get((metric_id, family), created) if h.versions and family > h.versions[0] else created
        out[metric_id] = max(began, on) if on else began
    return out


def _on_for_agents(db: Session, project_id: int) -> dict[tuple[Optional[int], int], datetime]:
    """When a project-wide metric was last switched on for one agent alone."""
    rows = db.execute(select(Agent.id, Agent.metrics_on_at).where(Agent.project_id == project_id, Agent.metrics_on_at.is_not(None)))
    return {(agent_id, int(metric_id)): datetime.fromisoformat(at) for agent_id, on in rows for metric_id, at in (on or {}).items()}


def counts_since(db: Session, metric_ids: Iterable[int], copy: copied.Copy) -> dict[int, int]:
    """Per metric, the lowest version of a stored Postgres result that counts now: the last one that changed more than the pass
    rule. 0, any: while the copy of older results goes on and nobody edited the metric since the switch, as all results
    from before it count."""
    return {i: 0 if family <= copy.counted_as.get(i, 0) else family
            for i, h in histories(db, metric_ids).items() for family in (h.family(h.live),)}


def _standings(of: Mapping[int, Coverage], found: Mapping[int, Sequence[ScoreTally]]) -> dict[int, Standing]:
    return {m: Standing(ScoreTally(*(sum(column) for column in zip(*found.get(m, [ScoreTally(0, 0, 0, 0, 0, 0, 0, 0)])))), c) for m, c in of.items()}


def without_result(db: Session, metric: Metric, *where: ColumnElement[bool], limit: Optional[int] = None) -> list[int]:
    """The conversations `Score the others` is about, newest first: the metric counts on them and has no result of its live
    version there. As many as `coverage` says are missing."""
    counts = counting(db, metric.project_id)
    if metric.id not in dict(counts.live):
        return []
    without = copied.not_copied(db, metric.project_id)
    scope = ScoreScope(metric.project_id, counts.rule(metric.id), left_out=without.left_out, up_to=without.up_to)
    have = set(analytics_store.conversations_with(scope, metric.id))
    have.update(analytics_store.without_words(metric.project_id))
    not_on = {a for m, a in counts.excluded if m == metric.id}
    q = select(CallLog.id).where(CallLog.project_id == metric.project_id, copied.of(db, metric.project_id).reached(), func.coalesce(CallLog.agent_id, 0).not_in(not_on), *where)
    left = [i for i in db.scalars(q.order_by(CallLog.id.desc())) if i not in have]
    return left[:limit]


# moving the live version

RESTATE_IN_SAVE = 20_000  # up to this many results are judged again while the edit is saved, more by the job
RESTATE_BATCH = 2_000  # results judged again per lock of the metric: scoring waits that long


class Restatement(NamedTuple):
    """Old results to judge by a new pass rule: the arguments of `restate_metric`, and how many there are at most."""

    metric_id: int
    from_version: int
    to_version: int
    results: int


def metric_edited(db: Session, metric: Metric) -> Optional[Restatement]:
    """Call after an edit raised `metric.version` and added its metric_versions row, before the commit: moves the live
    version as contract §8.2 says. When only the pass rule changed it stays until the old results are judged by the new
    one, and that is returned: once committed, `restate_metric` does it (in the save up to RESTATE_IN_SAVE results)."""
    db.flush()
    db.execute(select(Metric.id).where(Metric.id == metric.id).with_for_update(key_share=True))
    h = histories(db, [metric.id])[metric.id]
    if metric.scoring_version is None:  # never edited before: live was the version before this one
        before = h.versions[bisect_right(h.versions, metric.version - 1) - 1] if h.versions and h.versions[0] < metric.version else metric.version
        metric.scoring_version = h.live = h.start(before)
    target = h.home(metric.version)
    if h.start(h.live) < h.family(target):  # more than the rule changed: the old results leave the charts
        metric.scoring_version = h.live = h.family(target)
        target = h.home(metric.version)
    db.flush()
    return waiting(db, [metric.id]).get(metric.id)


def live_versions(db: Session, metric_ids: Iterable[int]) -> dict[int, int]:
    return {i: h.live for i, h in histories(db, metric_ids).items()}


def reworded_at(db: Session, metric_ids: Iterable[int]) -> dict[int, datetime]:
    """When the edit was made that took the results before it out of the charts. Not there: a metric without such an edit."""
    since = {(i, h.family(h.live)) for i, h in histories(db, metric_ids).items() if h.starts and h.family(h.live) > h.starts[0]}
    rows = db.execute(select(MetricVersion.metric_id, MetricVersion.version, MetricVersion.created_at).where(MetricVersion.metric_id.in_([i for i, _ in since])))
    return {i: at for i, version, at in rows if (i, version) in since}


def waiting(db: Session, metric_ids: Iterable[int]) -> dict[int, Restatement]:
    """The metrics whose old results are not judged by the newest pass rule yet. Until they are, the old rule counts."""
    found = {i: (h.live, to) for i, h in histories(db, metric_ids).items() if (to := h.pending()) is not None}
    return {i: Restatement(i, live, to, len(calls_scored_by(db, [i]))) for i, (live, to) in found.items()}


def restate_metric(metric_id: int, from_version: int, to_version: int, halt: Optional[threading.Event] = None) -> int:
    """Judge the answers of earlier versions by the pass rule of `to_version`, without a model, then make it the live
    version and bring the conversations' verdicts in line, in one commit: no page shows a part of it. Safe to stop and run again, and beside scoring. Returns how many results were written.
    Once `halt` is set it stops between two batches and the live version stays.

    It starts from the live version, whatever `from_version` says, and never moves the live version back. When a later
    edit of the prompt has moved on already, the results are still judged, for their conversations' pages."""
    started, seen, written = utcnow(), set[int](), 0
    with session_scope() as db:
        ids = _with_results(db, metric_id)
    for batch in (ids[i:i + RESTATE_BATCH] for i in range(0, len(ids), RESTATE_BATCH)):
        if halt and halt.is_set():
            return written
        with session_scope() as db:
            if (span := _to_restate(db, metric_id, to_version)) is None:
                return written
            written += _restate(db, metric_id, batch, *span)
        seen.update(batch)
    if halt and halt.is_set():
        return written
    with session_scope() as db:
        if (span := _to_restate(db, metric_id, to_version)) is None:
            return written
        # A second safety net: whoever stores a result meanwhile stores it under both versions (under_its_versions). This finds
        # one that a release without that rule, or a write that broke off, left only under the old version.
        late = [i for i in _with_results(db, metric_id, since=started)] + [i for i in _with_results(db, metric_id) if i not in seen]
        written += _restate(db, metric_id, sorted(set(late)), *span)
        history, _, to = span
        reconcile_calls(db, calls_scored_by(db, [metric_id]))
        if to > history.live:
            db.execute(update(Metric).where(Metric.id == metric_id).values(scoring_version=to, updated_at=Metric.updated_at))
    return written


def _to_restate(db: Session, metric_id: int, to_version: int) -> Optional[tuple[History, int, int]]:
    """(history, first version to read, version to write), with the metric locked; None when there is nothing to do."""
    if db.scalar(select(Metric.id).where(Metric.id == metric_id).with_for_update(key_share=True)) is None:
        return None
    h = histories(db, [metric_id])[metric_id]
    if to_version > h.newest:
        return None
    to = h.home(to_version)
    same = h.family(to) == h.family(h.live)
    if (same and to <= h.live) or h.family(to) == h.start(to):
        return None
    return h, h.live if same else h.family(to), to


def _with_results(db: Session, metric_id: int, *, since: Optional[datetime] = None) -> list[int]:
    """Conversations that may hold a result of the metric: those with a stored one, and those whose scoring runs or broke
    off, which have results only in ClickHouse."""
    stored = select(Score.call_log_id).where(Score.metric_id == metric_id, Score.call_log_id.is_not(None))
    if since is not None:
        stored = stored.where(Score.created_at >= since)
    project = select(Metric.project_id).where(Metric.id == metric_id).scalar_subquery()
    q = select(CallLog.id).where(CallLog.project_id == project, CallLog.content_version > 0,
                                 or_(CallLog.id.in_(stored), CallLog.status.in_((CallStatus.EVALUATING, CallStatus.FAILED))))
    return list(db.scalars(q.order_by(CallLog.id)))


def _refs(db: Session, call_ids: Sequence[int]) -> list[analytics_store.ConversationRef]:
    q = select(CallLog.id, CallLog.project_id, CallLog.started_at, CallLog.content_version)
    return [conversations.ref_of(cast(CallLog, row)) for row in db.execute(q.where(CallLog.id.in_(list(call_ids)), CallLog.content_version > 0))]


def _restate(db: Session, metric_id: int, call_ids: Sequence[int], history: History, first: int, to: int) -> int:
    """Conversations are not locked, which could wait in a circle with an edit; what a delete crossed is removed again."""
    refs = _refs(db, call_ids)
    changed: list[ScoreRecord] = []
    for found in analytics_store.read_scores(refs, metric_ids=[metric_id]).values():
        answers: dict[tuple[int, str], ScoreRecord] = {}
        at: dict[tuple[int, str], ScoreRecord] = {}
        for r in found:
            if not first <= r.scoring_version <= to:
                continue
            key = (r.target_step_idx, r.target_span_id)
            if key not in answers or (r.created_at, r.scoring_version) > (answers[key].created_at, answers[key].scoring_version):
                answers[key] = r
            if r.scoring_version == to:
                at[key] = r
        changed += [now for key, r in answers.items() if (now := judged(r, to, history)) != at.get(key)]
    _write_unless_deleted(db, refs, changed)
    return len(changed)


def _write_unless_deleted(db: Session, refs: Sequence[analytics_store.ConversationRef], changed: Sequence[ScoreRecord]) -> None:
    if not changed:
        return
    with analytics_store.bulk():
        analytics_store.write_scores(changed)
    left = {r.id for r in _refs(db, [r.id for r in refs])}
    if gone := [r for r in refs if r.id not in left]:
        analytics_store.delete_conversations(gone)


def archive_metric(db: Session, metric: Metric) -> None:
    """What deleting a metric does (contract §8.2): it stops scoring and counting and gives its name back; its versions
    and results stay. The caller then brings the verdicts in line (`reconcile_calls`) and commits."""
    if metric.archived_at is None:
        tail = f"~{metric.id}"
        metric.archived_at, metric.enabled, metric.slug = utcnow(), False, metric.slug[:200 - len(tail)] + tail
        # as when the row was deleted: nothing watches it any more, and its issues live on without it
        db.execute(delete(AlertRule).where(AlertRule.metric_id == metric.id))
        db.execute(update(Issue).where(Issue.metric_id == metric.id).values(metric_id=None))


_NOT_ARCHIVED = ~exists(select(Metric.id).where(Metric.id == Score.metric_id, Metric.archived_at.is_not(None)))


def rows(db: Session, *, call_ids: Optional[Iterable[int]] = None, metric_id: Optional[int] = None,
         metric_ids: Optional[Iterable[int]] = None, passed: Optional[bool] = None, status: Optional[ScoreStatus] = None,
         counting: bool = False, newest_first: bool = False, archived: bool = False) -> list[Score]:
    """Stored results that match, oldest first. `counting`: only those that count in their verdict now. `archived`: also
    those of deleted metrics, which only their conversation's page still shows."""
    q = select(Score)
    if not archived:
        q = q.where(_NOT_ARCHIVED)
    if call_ids is not None:
        ids = list(call_ids)
        if not ids:
            return []
        q = q.where(Score.call_log_id.in_(ids))
    if metric_id is not None:
        q = q.where(Score.metric_id == metric_id)
    if metric_ids is not None:
        q = q.where(Score.metric_id.in_(list(metric_ids)))
    if passed is not None:
        q = q.where(Score.passed.is_(passed))
    if status is not None:
        q = q.where(Score.status == status)
    if counting:
        q = q.where(score_counts())
    return list(db.scalars(q.order_by(Score.id.desc() if newest_first else Score.id)))


def stored_results(db: Session, *, call_log_id: int) -> dict[str, dict[str, Any]]:
    """Scores already saved for one conversation, in the shape metric code and prompts read them."""
    q = select(Score).where(Score.call_log_id == call_log_id, _NOT_ARCHIVED)  # a new metric may have a deleted one's slug
    return {s.metric_slug: {"value": s.value, "passed": s.passed, "status": s.status, "explanation": s.explanation} for s in db.scalars(q)}


def save_results(db: Session, call: CallLog, results: Sequence[Mapping[str, Any]], run_id: int) -> None:
    """Keep these results: in ClickHouse, and (until B2-5) in the scores table, replacing the metric's earlier ones."""
    publish_results(db, call, results, run_id)
    mirror_results(db, call, results)


def mirror_results(db: Session, call: CallLog, results: Sequence[Mapping[str, Any]]) -> None:
    db.flush()
    if not _lock_calls(db, [call.id]):
        return  # deleted meanwhile
    ids = [r["metric_id"] for r in results if r["metric_id"]]
    known = histories(db, ids)
    held = {m: v for m, v in db.execute(select(Score.metric_id, Score.metric_version).where(Score.metric_id.in_(ids), Score.call_log_id == call.id))} if ids else {}
    # scored with the metric's old wording, and meanwhile "Score the others" scored it with the new one: that result stays
    late = {i for i, h in known.items() if i in held and any(
        h.family(held[i]) > h.family(int(r.get("metric_version") or 1)) for r in results if r["metric_id"] == i)}
    if ids:
        db.execute(delete(Score).where(Score.metric_id.in_(set(ids) - late), Score.call_log_id == call.id))
    for r in results:
        if r["metric_id"] in late:
            continue
        made = int(r.get("metric_version") or 1)
        h = known.get(r["metric_id"])
        db.add(Score(project_id=call.project_id, call_log_id=call.id, **{**r, "metric_version": h.home(made) if h else made}))


def _lock_calls(db: Session, call_ids: Iterable[int]) -> list[int]:
    """Those that exist. Before their rows in `scores` are changed, and in id order, as a delete does: the other way round,
    the two can wait for each other."""
    q = select(CallLog.id).where(CallLog.id.in_(set(call_ids))).order_by(CallLog.id)
    return list(db.scalars(q.with_for_update(key_share=True)))


def score_counts():
    """SQL condition on Score: whether the result counts for its conversation now. The one rule for verdicts, stats
    and failure lists; the same rule as engine.agent_metrics, written so it can go in any query on Score.

    An expert (SME) review always counts. A metric's result counts while the metric exists, is switched on for the
    project, is not switched off for the conversation's agent, and is that agent's own metric or a project-wide one
    while the agent is not scored on its own metrics only. Results that stop counting are kept, so switching a metric
    back on brings its history and verdicts back without re-scoring.
    """
    m, c, a = aliased(Metric), aliased(CallLog), aliased(Agent)
    switched_off = exists(select(AgentMetricOff.id).where(AgentMetricOff.metric_id == m.id, AgentMetricOff.agent_id == c.agent_id))
    applies = exists(
        select(m.id).select_from(c).join(m, m.id == Score.metric_id).outerjoin(a, a.id == c.agent_id).where(
            c.id == Score.call_log_id,
            m.enabled.is_(True),
            m.archived_at.is_(None),
            or_(
                m.agent_id == c.agent_id,
                and_(m.agent_id.is_(None), or_(a.id.is_(None), a.provider_config["eval_scope"].as_string().is_distinct_from("agent"))),
            ),
            ~switched_off,
        )
    )
    return or_(and_(Score.metric_id.is_(None), Score.metric_type == SME_TYPE), applies)


def refresh_call_outcome(db: Session, call: Any) -> Optional[bool]:
    """Set call.success and call.unscored from the conversation's results that count (score_counts).

    `reconcile_calls` is the other writer: it also re-applies the current pass rules and drops results left
    by deleted metrics, then derives the verdict with the same `call_outcome` and `score_counts`."""
    db.flush()
    scores = [s.as_dict() for s in db.scalars(select(Score).where(Score.call_log_id == call.id, score_counts()))]
    call.success, call.unscored = call_outcome(scores, deciding_by_agent(db, call.project_id)(call.agent_id))
    return call.success


def deciding_by_agent(db: Session, project_id: int) -> Callable[[Optional[int]], set[int]]:
    """For each agent, the Deciding metrics that apply to its conversations."""
    counts = counting(db, project_id)
    return lambda agent_id: set(counts.deciding) & counts.on(agent_id)


def deciding_count(db: Session, project_id: int, agent_id: Optional[int] = None) -> int:
    """How many Deciding metrics are on, or how many apply to one agent's conversations. 0: they get no outcome from a
    metric, so a page gives no rate of them (experts' fails alone would read 0 %) and can say why."""
    if agent_id is not None:
        return len(deciding_by_agent(db, project_id)(agent_id))
    return db.scalar(select(func.count()).select_from(Metric).where(
        Metric.project_id == project_id, Metric.role == MetricRole.DECIDING, Metric.enabled.is_(True), Metric.archived_at.is_(None))) or 0


def with_results(db: Session, project_id: int, *, agent_id: Optional[int] = None) -> list[int]:
    """Conversations holding any result (only this agent's, when given): what a change of which metrics decide touches."""
    q = select(Score.call_log_id).where(Score.project_id == project_id, Score.call_log_id.is_not(None)).distinct()
    if agent_id is not None:
        q = q.where(Score.call_log_id.in_(select(CallLog.id).where(CallLog.agent_id == agent_id)))
    return [i for i in db.scalars(q) if i is not None]


def recompute_errored_outcomes(db: Session) -> int:
    """Re-derive the stored outcome of every scored conversation that has an errored result.

    Conversations scored before errored results stopped counting as passes stored success=True; this corrects them.
    Idempotent and limited to conversations with an errored result (or a stored unscored count), so it is cheap to
    run at every start. Returns how many conversations changed.
    """
    ids = {i or 0 for i in db.scalars(select(Score.call_log_id).where(Score.status == ScoreStatus.ERROR, Score.call_log_id.is_not(None)).distinct())}
    ids |= set(db.scalars(select(CallLog.id).where(CallLog.unscored > 0)))
    changed = 0
    ordered = sorted(ids)
    deciding: dict[int, Callable[[Optional[int]], set[int]]] = {}
    for chunk in (ordered[i:i + 500] for i in range(0, len(ordered), 500)):
        calls = {c.id: c for c in db.scalars(select(CallLog).where(CallLog.id.in_(chunk), CallLog.status == CallStatus.COMPLETED))}
        if not calls:
            continue
        by_call: dict[int, list[dict]] = {}
        for s in db.scalars(select(Score).where(Score.call_log_id.in_(list(calls)), score_counts())):
            by_call.setdefault(s.call_log_id or 0, []).append({"metric_id": s.metric_id, "status": s.status, "passed": s.passed})
        for cid, call in calls.items():
            if call.project_id not in deciding:
                deciding[call.project_id] = deciding_by_agent(db, call.project_id)
            success, unscored = call_outcome(by_call.get(cid, []), deciding[call.project_id](call.agent_id))
            if (call.success, call.unscored or 0) != (success, unscored):
                call.success, call.unscored = success, unscored
                changed += 1
    return changed


refresh_outcome = refresh_call_outcome


# keeping stored results in step with the metrics

_CHUNK = 500
REMOVED = "metric deleted: result removed"
RERULED = "pass rule changed: pass/fail recomputed"
OUT_OF_DATE = "stored verdict out of date: recomputed"
NOT_COUNTED = {
    "deleted": "metric deleted: kept, not counted",
    "project": "switched off for the project: kept, not counted",
    "agent": "switched off for this agent: kept, not counted",
    "own_only": "agent scored on its own metrics only: kept, not counted",
    "other_agent": "written for another agent: kept, not counted",
}
_TOTALS = ("calls", "scores_removed", "passed_changed", "verdicts_changed")


def _is_sme(metric_id: Optional[int], metric_type: Optional[str]) -> bool:
    """An expert's "SME review" result: it has no metric by design and always stays."""
    return metric_id is None and metric_type == SME_TYPE


# the same reasons, as a short label on a result card of the call page
NOT_COUNTED_SHORT = {
    "deleted": "metric deleted: not counted",
    "project": "switched off: not counted",
    "agent": "switched off for this agent: not counted",
    "own_only": "agent uses its own metrics only: not counted",
    "other_agent": "applies to another agent: not counted",
}


def _not_counted_key(metric: Optional[Metric], agent: Optional[Agent], off: set[int]) -> str:
    """Why a result does not count. For explaining only; whether it counts is decided by verdict.score_counts."""
    if metric is None or metric.archived_at is not None:
        return "deleted"
    if not metric.enabled:
        return "project"
    if metric.agent_id and metric.agent_id != (agent.id if agent else None):
        return "other_agent"
    if metric.id in off:
        return "agent"
    return "own_only"


def _why_not_counted(metric: Metric, agent: Optional[Agent], off: set[int]) -> str:
    return NOT_COUNTED[_not_counted_key(metric, agent, off)]


def not_counted_labels(db: Session, call: CallLog, metric_ids: Iterable[Optional[int]]) -> dict[Optional[int], str]:
    """Short label per metric id (None: a deleted metric) for results on this call that do not count."""
    ids = set(metric_ids)
    if not ids:
        return {}
    agent = db.get(Agent, call.agent_id) if call.agent_id else None
    off = set(db.scalars(select(AgentMetricOff.metric_id).where(AgentMetricOff.agent_id == call.agent_id))) if call.agent_id else set()
    metrics = {m.id: m for m in db.scalars(select(Metric).where(Metric.id.in_([i for i in ids if i is not None])))}
    return {i: NOT_COUNTED_SHORT[_not_counted_key(metrics.get(i) if i is not None else None, agent, off)] for i in ids}


def _rule_now(history: History, metric: Metric, made_with: int, eval_type: str) -> Optional[tuple[Optional[dict[str, Any]]]]:
    """(pass condition,) that a stored answer is judged by: the metric's current rule while it measures the same, else the
    last one its own wording had. None when the history does not say."""
    if eval_type == (metric.eval_type or EvalType.BINARY) and history.judges(metric.version, made_with, eval_type):
        return (metric.pass_condition,)
    return history.rule(history.onward(made_with)[-1], eval_type)


def reconcile_calls(db: Session, call_ids: Iterable[int], *, dry_run: bool = False) -> dict[int, dict[str, Any]]:
    """Bring conversations' stored results and verdicts in line with the metrics as they are now. No model calls.

    For each conversation: delete results left by deleted metrics (metric_id gone; expert SME reviews are kept),
    recompute each remaining result's pass/fail from its metric's current pass rule (one made before more than the rule
    changed keeps its verdict until the conversation is scored again: see _rule_now), then recompute the verdict
    (success, unscored) from the results that count now (verdict.score_counts). Results of metrics switched off or no
    longer applying to the conversation's agent are kept but not counted, so switching back restores them.

    Set-based queries, 500 conversations at a time. Idempotent. With dry_run nothing is written. Returns
    {project_id: {calls, scores_removed, passed_changed, verdicts_changed, by_metric}} for projects with something
    to change; calls counts conversations with any change. by_metric lists {metric_id, name, reason, rows,
    verdict_changes}: rows removed or recomputed, or (for "kept, not counted") rows on conversations whose verdict
    changes; verdict_changes is how many of those conversations' verdicts change.
    """
    db.flush()  # sessions here do not autoflush: results just added must be seen
    report: dict[int, dict[str, Any]] = {}
    metric_cache: dict[int, dict[int, Metric]] = {}
    known: dict[int, History] = {}
    agents: dict[int, Optional[Agent]] = {}
    offs: dict[int, set[int]] = {}
    deciding: dict[int, Callable[[Optional[int]], set[int]]] = {}
    ordered = sorted({int(i) for i in call_ids if i is not None})  # pyright: ignore[reportUnnecessaryComparison]
    for chunk in (ordered[i:i + _CHUNK] for i in range(0, len(ordered), _CHUNK)):
        calls = db.execute(select(CallLog.id, CallLog.project_id, CallLog.agent_id, CallLog.success, CallLog.unscored).where(CallLog.id.in_(chunk))).all()
        if not calls:
            continue
        for c in calls:
            if c.project_id not in metric_cache:
                metric_cache[c.project_id] = {m.id: m for m in db.scalars(select(Metric).where(Metric.project_id == c.project_id))}
                known.update(histories(db, metric_cache[c.project_id]))
                deciding[c.project_id] = deciding_by_agent(db, c.project_id)
        by_call: dict[int, list[dict]] = {}
        rows = db.execute(select(Score.id, Score.call_log_id, Score.metric_id, Score.metric_name, Score.metric_type, Score.eval_type, Score.status,
                                 Score.metric_version, Score.value, Score.passed, score_counts().label("counts"))
                          .where(Score.call_log_id.in_([c.id for c in calls])))
        for s in rows:
            by_call.setdefault(s.call_log_id or 0, []).append(s._asdict())
        drop: list[int] = []
        repass: dict[Optional[bool], list[int]] = {}
        outcomes: dict[tuple[Optional[bool], int], list[int]] = {}
        to_write: set[int] = set()
        for c in calls:
            metrics = metric_cache[c.project_id]
            row = report.setdefault(c.project_id, {**{k: 0 for k in _TOTALS}, "by_metric": {}})
            touched: list[tuple] = []   # (metric_id, name, reason) rows written on this call
            ignored: list[tuple] = []   # kept, not counted
            counted: list[dict] = []
            for s in by_call.get(c.id, []):
                if s["metric_id"] is None and not _is_sme(s["metric_id"], s["metric_type"]):
                    drop.append(s["id"])
                    row["scores_removed"] += 1
                    touched.append((None, s["metric_name"], REMOVED))
                    continue
                m = metrics.get(s["metric_id"]) if s["metric_id"] is not None else None
                kind = s["eval_type"] or EvalType.BINARY
                if m is not None and s["status"] == ScoreStatus.OK:
                    now = s["passed"]
                    if m.role == MetricRole.INFORMATIONAL:
                        now = None
                    elif (rule := _rule_now(known[m.id], m, s["metric_version"], kind)) is not None:
                        now = passes(kind, s["value"], rule[0])
                    if now is not s["passed"]:
                        repass.setdefault(now, []).append(s["id"])
                        row["passed_changed"] += 1
                        touched.append((m.id, m.name, RERULED))
                        s = {**s, "passed": now}
                if s["counts"]:
                    counted.append(s)
                elif m is not None:
                    if c.agent_id not in agents:
                        agents[c.agent_id] = db.get(Agent, c.agent_id) if c.agent_id else None
                        offs[c.agent_id] = set(db.scalars(select(AgentMetricOff.metric_id).where(AgentMetricOff.agent_id == c.agent_id))) if c.agent_id else set()
                    ignored.append((m.id, m.name, _why_not_counted(m, agents[c.agent_id], offs[c.agent_id])))
            success, unscored = call_outcome(counted, deciding[c.project_id](c.agent_id))
            changed = (c.success, c.unscored or 0) != (success, unscored)
            if changed:
                outcomes.setdefault((success, unscored), []).append(c.id)
                row["verdicts_changed"] += 1
            if touched or changed:
                row["calls"] += 1
                to_write.add(c.id)
            if changed and not touched and not ignored:
                touched.append((None, "", OUT_OF_DATE))
            for key in set(touched) | (set(ignored) if changed else set()):
                n = touched.count(key) + (ignored.count(key) if changed else 0)
                entry = row["by_metric"].setdefault(key, {"metric_id": key[0], "name": key[1], "reason": key[2], "rows": 0, "verdict_changes": 0})
                entry["rows"] += n
                entry["verdict_changes"] += int(changed)
        if dry_run:
            continue
        if to_write:
            _lock_calls(db, to_write)
        if drop:
            db.execute(delete(Score).where(Score.id.in_(drop)))
        for value, ids in repass.items():
            db.execute(update(Score).where(Score.id.in_(ids)).values(passed=value))
        for (success, unscored), ids in outcomes.items():
            db.execute(update(CallLog).where(CallLog.id.in_(ids)).values(success=success, unscored=unscored))
    out = {}
    for pid, row in report.items():
        if row["calls"]:
            row["by_metric"] = sorted(row["by_metric"].values(), key=lambda e: (e["metric_id"] is None, e["metric_id"] or 0, e["reason"]))
            out[pid] = row
    return out


def calls_scored_by(db: Session, metric_ids: Iterable[int], *, agent_id: Optional[int] = None) -> list[int]:
    """Conversations holding a result of any of these metrics (only this agent's, when given)."""
    ids = list(metric_ids)
    if not ids:
        return []
    q = select(Score.call_log_id).where(Score.metric_id.in_(ids), Score.call_log_id.is_not(None)).distinct()
    if agent_id is not None:
        q = q.where(Score.call_log_id.in_(select(CallLog.id).where(CallLog.agent_id == agent_id)))
    return [i for i in db.scalars(q) if i is not None]


def reconcile_project(db: Session, project_id: int, *, dry_run: bool = False) -> dict[str, Any]:
    """reconcile_calls on every conversation of a project that has a stored result. For the one-off clean-up script."""
    ids = db.scalars(select(Score.call_log_id).where(Score.project_id == project_id, Score.call_log_id.is_not(None)).distinct())
    return reconcile_calls(db, [i for i in ids if i is not None], dry_run=dry_run).get(project_id, {**{k: 0 for k in _TOTALS}, "by_metric": []})


# What the screens and the loop ask of the stored results (the Postgres rows, until B2-5).

def add_result(db: Session, **fields: Any) -> Score:
    row = Score(**fields)
    db.add(row)
    return row


def delete_results(db: Session, *, metric_ids: Iterable[int], call_id: Optional[int] = None) -> int:
    q = delete(Score).where(Score.metric_id.in_(list(metric_ids)))
    if call_id is not None:
        q = q.where(Score.call_log_id == call_id)
    return cast("CursorResult[Any]", db.execute(q)).rowcount or 0


def metric_ids_on(db: Session, call_id: int) -> set[int]:
    return {m for m in db.scalars(select(Score.metric_id).where(Score.call_log_id == call_id, Score.metric_id.is_not(None))) if m}


def with_counts(db: Session, call: CallLog) -> list[tuple[ScoreView, bool, bool]]:
    """Each result the conversation's page shows, whether it counts now, and whether it decides the outcome (`call_outcome`):
    an expert's review or a Deciding metric's."""
    counts = counting(db, call.project_id)
    on = counts.on(call.agent_id)
    deciding = on & set(counts.deciding)
    return [(v, v["metric_id"] in on or sme, v["metric_id"] in deciding or sme)
            for v in scores_of(db, [call.id])[call.id] for sme in [_is_sme(v["metric_id"], v["metric_type"])]]


class Outcome(NamedTuple):
    failed: list[str]  # the metrics that missed their pass rule and "SME review": those that decide the outcome first
    scored: int  # metrics with a completed result that counts
    have: set[int]  # metrics with any result


def outcomes(db: Session, project_id: int, calls: Sequence[CallLog]) -> dict[int, Outcome]:
    """What the conversations list says of each row's results: the same ones `scores_of` shows on its page."""
    counts = counting(db, project_id)
    stored = analytics_store.newest_scores([conversations.ref_of(c) for c in calls if c.content_version], counts.live)
    q = select(Score.call_log_id, Score.metric_id, Score.metric_name, Score.metric_slug, Score.metric_type, Score.status, Score.passed)
    rest: dict[int, list[Any]] = {c.id: [] for c in calls}
    for s in db.execute(q.where(Score.call_log_id.in_(list(rest))).order_by(Score.id)):
        rest[s.call_log_id or 0].append(s)
    on = {agent: counts.on(agent) for agent in {c.agent_id for c in calls}}
    out: dict[int, Outcome] = {}
    for call in calls:
        found = sorted(stored.get(call.id, []), key=lambda r: (r.created_at, r.metric_id))
        counted = [r for r in found if r.metric_id in on[call.agent_id]]
        have = {r.metric_id for r in found}
        deciding = on[call.agent_id] & set(counts.deciding)
        failed = [(r.metric_id in deciding, r.metric_name) for r in counted if r.state == EvalState.FAIL and r.has_rule and r.metric_id not in counts.informational]
        scored = {r.metric_id for r in counted if r.state in (EvalState.PASS, EvalState.FAIL)}
        reviews: set[str] = set()
        for s in rest[call.id]:  # not copied yet, or only stored here: an expert's review, what a replay marks as not applicable
            if s.metric_id in have or not (_is_sme(s.metric_id, s.metric_type) or s.metric_id in on[call.agent_id]):
                continue
            if s.status == ScoreStatus.OK and s.metric_id is None:
                reviews.add(s.metric_slug)
            elif s.status == ScoreStatus.OK:
                scored.add(s.metric_id)
            if s.passed is False:
                failed.append((s.metric_id is None or s.metric_id in deciding, s.metric_name))
        have |= {s.metric_id for s in rest[call.id] if s.metric_id is not None}
        out[call.id] = Outcome([name for _, name in sorted(failed, key=lambda f: not f[0])], len(scored) + len(reviews), have)
    return out


def reasons(db: Session, project_id: int, calls: Sequence[CallLog]) -> dict[int, list[str]]:
    """What failed each conversation: its Deciding metrics and "SME review", from the rows its outcome is worked out from."""
    decides, agent_of = deciding_by_agent(db, project_id), {c.id: c.agent_id for c in calls}
    out: dict[int, list[str]] = {}
    for s in rows(db, call_ids=agent_of, passed=False, status=ScoreStatus.OK, counting=True):
        if s.call_log_id in agent_of and (_is_sme(s.metric_id, s.metric_type) or s.metric_id in decides(agent_of[s.call_log_id])):
            out.setdefault(s.call_log_id, []).append(s.metric_name)
    return out


def failures(db: Session, call_ids: Iterable[int], *, counting: bool = False, completed: bool = False,
             metric_only: bool = False) -> dict[int, list[tuple[str, str]]]:
    """(metric name, explanation) of each failed result, per conversation, oldest first."""
    ids = list(call_ids)
    out: dict[int, list[tuple[str, str]]] = {}
    if not ids:
        return out
    q = select(Score.call_log_id, Score.metric_name, Score.explanation).where(Score.call_log_id.in_(ids), Score.passed.is_(False), _NOT_ARCHIVED)
    if counting:
        q = q.where(score_counts())
    if completed:
        q = q.where(Score.status == ScoreStatus.OK)
    if metric_only:
        q = q.where(Score.metric_id.is_not(None))
    for cid, name, explanation in db.execute(q.order_by(Score.id)):
        out.setdefault(cid or 0, []).append((name, explanation or ""))
    return out


def calls_with_result(db: Session, project_id: int, metric_id: int, *, passed: Optional[bool] = None, status: Optional[str] = None,
                      value: Optional[str] = None, has_value: bool = False, start: Optional[datetime] = None,
                      end: Optional[datetime] = None) -> ColumnElement[bool]:
    """SQL on CallLog: this metric has a result here that a dashboard counts. `status`: ok, not_applicable, not_derivable or
    error. `value` is the text a page shows (a label, a number, yes or no); `has_value`: any. `start` and `end` only save work."""
    within = [CallLog.started_at >= start] if start is not None else []
    within += [CallLog.started_at < end] if end is not None else []
    copy, without = copied.of(db, project_id), copied.not_copied(db, project_id, *within)
    scope = ScoreScope(project_id, counting(db, project_id).rule(metric_id), start, end, environments=None, left_out=without.left_out, up_to=without.up_to)
    ids = analytics_store.conversations_with(scope, metric_id, passed=passed, state=status, value=value, has_value=has_value)
    q = select(Score.call_log_id).where(Score.metric_id == metric_id, Score.call_log_id.is_not(None), score_counts(),
                                        Score.metric_version >= counts_since(db, [metric_id], copy).get(metric_id, 0))
    if passed is not None:  # a pass or a fail is a completed result, as /monitor counts it
        q = q.where(Score.passed.is_(passed), Score.status == ScoreStatus.OK)
    if status is not None:
        q = q.where(Score.status == status)
    if value is not None:  # the value's stored JSON text: "Negative" is quoted, 3 and true are bare
        q = q.where(Score.status == ScoreStatus.OK, cast_(Score.value, String).in_({json.dumps(value), value, *_BOOL_TEXT.get(value.lower(), ())}))
    if has_value:
        q = q.where(Score.status == ScoreStatus.OK, Score.value.is_not(None), cast_(Score.value, String) != "null")
    # an OR also when nothing is missing: Postgres then looks each conversation up in the list, which for a long one is faster
    # than its join (0.4 against 1.0 s with 225,000 ids)
    return listed(ids) | (copy.missing() & CallLog.id.in_(q))


_BOOL_TEXT = {"yes": ("true",), "true": ("true",), "no": ("false",), "false": ("false",)}  # a JSON true reads as yes


def scored_calls() -> Select[Optional[int]]:
    """Conversations with a completed result that counts."""
    return select(Score.call_log_id).where(Score.call_log_id.is_not(None), Score.status == ScoreStatus.OK, score_counts())


def has_counting_result() -> Exists:
    """Correlated to CallLog."""
    return select(Score.id).where(Score.call_log_id == CallLog.id, Score.status == ScoreStatus.OK, score_counts()).exists()


def verdicts_on(db: Session, metric_id: int, when: Any, *where: ColumnElement[bool]) -> Sequence[Any]:
    """(conversation id, external id, when, passed) of the metric's counting pass/fail results, by conversation."""
    q = (select(CallLog.id, CallLog.external_id, when, Score.passed).join(Score, Score.call_log_id == CallLog.id)
         .where(Score.metric_id == metric_id, Score.status == ScoreStatus.OK, Score.passed.is_not(None), score_counts(), *where))
    return db.execute(q.order_by(CallLog.id)).all()


def latest_failures(db: Session, call_ids: Sequence[int], metric_id: Optional[int]) -> dict[int, datetime]:
    q = (select(Score.call_log_id, func.max(Score.created_at))
         .where(Score.call_log_id.in_(list(call_ids)), Score.metric_id == metric_id, Score.passed.is_(False), Score.status == ScoreStatus.OK)
         .group_by(Score.call_log_id))
    return {int(cid): at for cid, at in db.execute(q) if cid is not None}


def passed_by_metric(db: Session, metric_ids: Sequence[int], *where: ColumnElement[bool]) -> dict[tuple[int, int], Optional[bool]]:
    """(conversation id, metric id) -> passed. `where` narrows by conversation."""
    q = select(Score.call_log_id, Score.metric_id, Score.passed).where(Score.metric_id.in_(list(metric_ids)), Score.call_log_id.is_not(None))
    if where:
        q = q.join(CallLog, CallLog.id == Score.call_log_id).where(*where)
    return {(cast(int, c), cast(int, m)): p for c, m, p in db.execute(q)}


def screen_rows(db: Session, call_ids: Sequence[int], reason_chars: int) -> Sequence[Any]:
    """The columns the monitor adds up, for results that count; `na_reason` is the start of a not-applicable explanation."""
    na_reason = case((Score.status == ScoreStatus.NOT_APPLICABLE, func.left(Score.explanation, reason_chars + 1)), else_=None)
    return db.execute(select(Score.call_log_id, Score.metric_id, Score.metric_name, Score.metric_type, Score.eval_type, Score.status,
                             Score.value, Score.passed, na_reason.label("na_reason"))
                      .where(Score.call_log_id.in_(list(call_ids)), score_counts())).all()


def count_results(db: Session, *where: ColumnElement[bool]) -> int:
    return db.scalar(select(func.count()).select_from(Score).where(*where)) or 0


def count_on(db: Session, calls: Select[Any]) -> int:
    return count_results(db, Score.call_log_id.in_(calls))


def count_outside(db: Session, metrics: Select[Any], calls: Select[Any]) -> int:
    """Results of these metrics that hang off no conversation in `calls`."""
    return count_results(db, Score.metric_id.in_(metrics), Score.call_log_id.is_(None) | Score.call_log_id.not_in(calls))


def not_numeric_metrics() -> Select[Optional[int]]:
    return select(Score.metric_id).where(Score.eval_type != EvalType.NUMERIC)


def numeric_results_typed_otherwise(db: Session, metric_id: int) -> list[int]:
    found = db.scalars(select(Score).where(Score.metric_id == metric_id, Score.eval_type != EvalType.NUMERIC))
    return [s.id for s in found if isinstance(s.value, (int, float)) and not isinstance(s.value, bool)]


def mark_numeric(db: Session, ids: Sequence[int]) -> None:
    """These answers always were numbers: they stay the metric's results, as numeric ones. ClickHouse follows the commit."""
    if not ids:
        return
    of: dict[int, list[int]] = {}
    for metric_id, call_id in db.execute(select(Score.metric_id, Score.call_log_id).where(Score.id.in_(list(ids)))):
        if metric_id and call_id:
            of.setdefault(metric_id, []).append(call_id)
    db.execute(update(Score).where(Score.id.in_(list(ids))).values(eval_type=EvalType.NUMERIC))

    def committed(_: Session) -> None:
        try:
            for metric_id, call_ids in of.items():
                _relabel(metric_id, sorted(call_ids))
        except AnalyticsUnavailable:  # the commit stands: these results read as made with an earlier version
            log.warning("results were marked numeric in Postgres only", exc_info=True)

    event.listen(db, "after_commit", committed, once=True)


def _relabel(metric_id: int, call_ids: Sequence[int]) -> None:
    for batch in (call_ids[i:i + RESTATE_BATCH] for i in range(0, len(call_ids), RESTATE_BATCH)):
        with session_scope() as db:
            if (history := histories(db, [metric_id], lock=True).get(metric_id)) is None:
                return
            refs = _refs(db, batch)
            changed = []
            for found in analytics_store.read_scores(refs, metric_ids=[metric_id]).values():
                mine = [r for r in found if not r.target_step_idx and not r.target_span_id]
                newest = max(mine, key=lambda r: (r.created_at, r.scoring_version), default=None)
                if newest and newest.eval_type != EvalType.NUMERIC and newest.value_num is not None and not isinstance(newest.value, bool):
                    changed.append(judged(newest.model_copy(update={"eval_type": EvalType.NUMERIC.value}), history.live, history))
            _write_unless_deleted(db, refs, changed)
