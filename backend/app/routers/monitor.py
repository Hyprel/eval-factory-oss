# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Online evals: how production conversations score over time, and alerts on drops.

Postgres counts the conversations (by day, agent, verdict and metadata), ClickHouse their results, at the same time. Both go
by the conversation's first start time. A conversation that is not in ClickHouse yet is in neither count but in
`backfill_pending`."""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from typing import Annotated, Any, Literal, NamedTuple, Optional, TypedDict, cast

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import ColumnElement, Date, case, func, literal_column, select, true
from sqlalchemy import cast as cast_
from sqlalchemy.orm import Session

from ..services import conversations as conversation_store
from ..services import copied
from ..services import scores as score_store
from .. import analytics_store, windows
from ..analytics_store import ScoreScope, ScoreTally, ValueCount
from ..db import get_db, page_queries
from ..declared import DeclaredRoute
from ..deps import Principal, current, owned
from ..memory import SME_METRIC_NAME
from ..models import Agent, AlertRule, CallLog, Issue, Metric, SmeNote
from ..simulation import production
from ..eval.verdict import effective_condition
from ..enums import AlertStatus, CallEnvironment, EvalType, IssueStatus, MetricRole, ScoreMetricType
from ..services import alerts as alert_service
from ..services.health import DEFAULT_TARGET, Health


router = APIRouter(route_class=DeclaredRoute)


# metadata keys worth breaking traffic down by, in display order; others qualify by cardinality
_PREFERRED_KEYS = ("intent", "tier", "sentiment", "channel", "campaign", "language")


# One rule on both pages: under MIN_SCORED passed + failed a rate is "too few to judge";
# a metric's target is the strictest enabled alert on it in scope, else DEFAULT_TARGET (also the overall pass rate's).
MIN_SCORED = 10


NO_LABEL = "(no label)"


_MAX_BREAKDOWNS = 6
MAX_LABELS = 60  # a key with more values than this is no breakdown; also the longest label
_KEY_SAMPLE = 2000
RECENT_FAILURES = 12
SLICE_DAYS = 30  # of a slice that names no period
FIRST_DAY, LAST_DAY = date(1970, 1, 2), date(2105, 12, 31)  # ClickHouse has no conversations outside them


# a metadata key /calls can filter on (`meta_key`); a breakdown is only offered for such a key, so its rows' links
# always narrow the list (one rule, shared with routers/calls_read.py)
META_KEY_RE = re.compile(r"[A-Za-z0-9_.\- ]{1,80}")


def usable_meta_key(key: str) -> bool:
    return bool(META_KEY_RE.fullmatch(key or ""))


class ApiLink(TypedDict):
    """A link the API built to open exactly what a number counts: a frontend route and its query (every value a string)."""

    path: str
    query: dict[str, str]


class MonitorTally(TypedDict):
    calls: int
    share: float  # of all calls in the period
    scored: int
    failed: int
    pass_rate: Optional[float]


class MonitorDay(TypedDict):
    date: str  # in the project's time zone
    calls: int
    passed: int
    failed: int
    incomplete: int
    pass_rate: Optional[float]


class PreviousPeriod(TypedDict):
    calls: int
    pass_rate: Optional[float]


class MonitorMetricDay(TypedDict):
    date: str
    evaluations: int
    pass_rate: Optional[float]
    avg_value: Optional[float]


class MonitorAlertRef(TypedDict):
    id: int
    name: str
    agent_id: Optional[int]
    window_hours: int
    threshold: float
    status: AlertStatus
    applies: bool  # it watches exactly the calls this view counts; only these mark the row breached


class MonitorMetricAlerts(TypedDict):
    breached: bool
    alerts: list[MonitorAlertRef]


class MetricDistribution(TypedDict):
    value: str  # a label, or yes / no for a binary metric
    count: int
    share: float


class MonitorMetricLinks(TypedDict):
    failed: ApiLink
    passed: ApiLink
    evaluated: ApiLink
    not_applicable: ApiLink
    errors: ApiLink


class MonitorMetric(TypedDict):
    metric_id: Optional[int]  # null only for results left by a deleted metric
    name: str
    slug: str  # the metric's current slug; empty when it is gone
    type: ScoreMetricType
    eval_type: EvalType
    evaluations: int  # results with status ok (includes measured-only results with no pass rule)
    scored: int  # passed + failed: the pass rate's denominator
    pass_rate: Optional[float]
    has_rule: bool  # its results pass or fail (a pass rule, and not informational): only then do its judge errors leave its colour undecided
    rate_low: Optional[float]  # pass rate if every errored result had failed; for the colour only; null when informational
    rate_high: Optional[float]  # pass rate if every errored result had passed
    passed: int
    failed: int
    threshold: Optional[float]  # the strictest enabled alert threshold on this metric
    target: float  # what the rate is judged against: the strictest alert in scope, else the default
    target_source: Literal["alert", "default"]
    too_few: bool
    not_measured: bool  # nothing was measured in the period (only N/A or errors)
    not_measured_reason: Optional[str]
    alert: MonitorMetricAlerts
    avg_value: Optional[float]
    errors: int
    not_applicable: int
    not_derivable: int  # the conversation did not hold what the metric needs
    scoring_version: int  # the version whose results are counted
    coverage: score_store.Coverage  # on how many of the conversations it applies to there is a result of that version
    edited_on: Optional[str]  # the day in this period when an edit took the results before it out of these numbers
    judging: int  # old results that are being judged by a new pass rule; until all are, the numbers are the old rule's
    category: str
    distribution: list[MetricDistribution]
    daily: list[MonitorMetricDay]
    link: Optional[ApiLink]
    links: Optional[MonitorMetricLinks]
    health: Optional[Health]  # the same object /metrics, /alerts and the Overview give; null for an informational metric


class MonitorBreakdownValue(MonitorTally):
    value: str
    no_label: bool  # the "(no label)" row: calls with no usable value for this key
    link: ApiLink


class MonitorBreakdown(TypedDict):
    key: str
    source: Literal["metadata", "metric"]  # grouped by a metadata key, or by the label an enum metric gave
    metric_id: Optional[int]
    total: int  # calls in the period
    labelled: int  # how many of them carry a label
    values: list[MonitorBreakdownValue]


class MonitorAgentLinks(TypedDict):
    failed: ApiLink


class MonitorAgentRow(MonitorTally):
    agent_id: Optional[int]  # null: calls linked to no agent
    name: str
    passed: int
    incomplete: int
    previous: PreviousPeriod
    open_issues: Optional[int]  # root causes not closed, all time; null on the no-agent row
    link: ApiLink
    links: MonitorAgentLinks
    monitor_link: Optional[ApiLink]  # Online evals for this agent, same period; null on the no-agent row


class MonitorScope(TypedDict):
    agent_id: Optional[int]
    agent_name: Optional[str]
    environment: Literal["production"]


class MonitorRules(TypedDict):
    min_scored: int
    default_target: float


class MeasuredMetrics(TypedDict):
    metrics: int
    not_measured: int
    not_measured_names: list[str]


class MonitorTotalsLinks(TypedDict):
    calls: ApiLink
    scored: ApiLink
    passed: ApiLink
    failed: ApiLink
    incomplete: ApiLink


class MonitorTotals(TypedDict):
    calls: int
    scored: int
    passed: int
    failed: int
    pass_rate: Optional[float]
    rate_low: Optional[float]  # pass rate if every incomplete conversation had failed; for the colour only
    rate_high: Optional[float]  # pass rate if every incomplete conversation had passed
    incomplete: int  # conversations a metric with a pass rule could not score (judge error) and none failed
    judge_errors: int
    avg_duration_s: Optional[float]
    target: float
    too_few: bool
    measured: MeasuredMetrics  # what "Scored" rests on
    links: MonitorTotalsLinks


class MonitorRecentFailure(TypedDict):
    id: int
    external_id: str
    started_at: str
    agent_name: str
    failed_metrics: list[str]


class Monitor(TypedDict):
    range: windows.WindowRange
    latest_call_at: Optional[str]  # the newest production conversation in scope, in or before this period
    scope: MonitorScope
    rules: MonitorRules
    totals: MonitorTotals
    previous: PreviousPeriod
    daily: list[MonitorDay]
    metrics: list[MonitorMetric]
    expert_failed: int
    breakdowns: list[MonitorBreakdown]
    by_agent: list[MonitorAgentRow]
    recent_failures: list[MonitorRecentFailure]
    unknown_environment: int  # counted conversations whose sender did not say that they are production ones
    backfill_pending: int  # older conversations of this view whose results are not copied to ClickHouse yet, so not counted
    deciding_metrics: int  # of the project, or of the agent filtered to. 0: no pass rate of conversations; expert notes can still fail one


def _rate(passed: int, failed: int) -> Optional[float]:
    return alert_service.rate4(passed, failed)


def _link(base: Mapping[str, Any], **extra: Any) -> ApiLink:
    """A link to the Conversations list: the frontend route and its query (every value a string)."""
    return {"path": "/calls", "query": {k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in {**base, **extra}.items()}}


class MetadataCount(TypedDict):
    """How many of the period's calls carry one value of a metadata key, and how many of them passed or failed."""

    value: str
    calls: int
    passed: int
    failed: int


def _diversity(values: dict[str, MetadataCount], total: int) -> float:
    """How well a key splits the period's calls: coverage x Gini impurity of its values, damped past 12 values (a
    customer id splits everything and says little)."""
    labelled = sum(v["calls"] for v in values.values())
    if not labelled or not total:
        return 0.0
    gini = 1 - sum((v["calls"] / labelled) ** 2 for v in values.values())
    return (labelled / total) * gini * min(1.0, 12 / len(values))


def _breakdown_keys(counts: dict[str, dict[str, MetadataCount]], total: int) -> list[str]:
    """The metadata keys worth a breakdown, most useful first: 2 to 60 values covering at least 20% of calls,
    the preferred keys first when they split anything, then by `_diversity`, at most six. A near-constant import label
    ranks last instead of pushing out a useful key because of its name."""
    keys = [k for k, values in counts.items()
            if usable_meta_key(k) and 2 <= len(values) <= 60 and sum(v["calls"] for v in values.values()) >= total * 0.2]
    score = {k: _diversity(counts[k], total) for k in keys}
    preferred = {k: i for i, k in enumerate(_PREFERRED_KEYS)}
    keys.sort(key=lambda k: (0, preferred[k]) if k in preferred and score[k] >= 0.05 else (1, -score[k], k))
    return keys[:_MAX_BREAKDOWNS]


class Outcomes(NamedTuple):
    """How many conversations there are, and how many of them passed or failed as a whole."""

    calls: int = 0
    passed: int = 0
    failed: int = 0
    incomplete: int = 0  # not decided because a metric with a pass rule errored: left out of pass rates

    def plus(self, other: Outcomes) -> Outcomes:
        return Outcomes(*(a + b for a, b in zip(self, other)))

    def without(self, other: Outcomes) -> Outcomes:
        """The two can come from different stores, a moment apart: never below 0."""
        return Outcomes(*(max(0, a - b) for a, b in zip(self, other)))


def _breakdown_rows(groups: Mapping[str, Outcomes], total: Outcomes, link_of: Callable[[Optional[str]], ApiLink]) -> list[MonitorBreakdownValue]:
    """Rows for one breakdown: each label with its calls, then "(no label)" for the rest, so shares of all calls in the
    period add to 100%. Pass rate = call verdicts."""
    rest = total
    rows: list[MonitorBreakdownValue] = []
    for label, found in sorted(groups.items(), key=lambda kv: -kv[1].calls):
        rest = rest.without(found)
        rows.append({"value": label, "no_label": False, **_tally(found, total.calls), "link": link_of(label)})
    if rest.calls:
        rows.append({"value": NO_LABEL, "no_label": True, **_tally(rest, total.calls), "link": link_of(None)})
    return rows


def _any_of(n: int) -> str:
    """"the one conversation" / "any of the 1,234 conversations": grammatical for a count of 1."""
    return "the one conversation" if n == 1 else f"any of the {n:,} conversations"


REASON_CHARS = 300


def _clip(text: str, limit: int = REASON_CHARS) -> str:
    """A long reason cut at a word with an ellipsis, never mid-word."""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.")
    return f"{cut}…"


# "for this call", "in this conversation": a per-call reason's words for the one call it was written about
_ONE_CALL = re.compile(r"\b(for|in|on|of|during|from) this (?:call|conversation)\b", re.IGNORECASE)


def _period_wording(reason: str, total: int) -> str:
    """A metric's per-call reason, quoted under a period heading: "No timing was recorded for this call." becomes
    "... for these conversations." ("that conversation" when the period holds one)."""
    return _ONE_CALL.sub(lambda mt: f"{mt.group(1)} {'that conversation' if total == 1 else 'these conversations'}", reason)


def _not_measured_reason(sums: ScoreTally, common: Optional[str]) -> str:
    """Why a metric measured nothing in the period: it never applied, or never could be scored, here. One
    sentence, counts with thousands separators; the page shows it as it is, with no prefix of its own."""
    total = sums.not_applicable + sums.errored + sums.not_derivable
    if not total:  # only results of an earlier version
        return "It was edited, and no conversation in this period has been scored with the new version yet."
    if common:  # the metric's own reason speaks of one call; say it covers the whole period
        return f"Not measured on {_any_of(total)} in this period. Most common reason: {_period_wording(_clip(common), total)}"
    if sums.not_applicable:
        return f"Not applicable on {_any_of(sums.not_applicable)} in this period."
    if sums.errored:
        return f"The judge could not score it on {_any_of(sums.errored)} in this period."
    return f"Not measured on {_any_of(sums.not_derivable)} in this period: they do not hold what it needs."


def _latest_call_at(db: Session, project_id: int, agent_id: Optional[int]) -> Optional[str]:
    """The newest production conversation in scope, whatever the period (ISO, UTC), or None: lets a page say how fresh
    its data is when the window holds little or nothing."""
    stmt = select(func.max(CallLog.started_at)).where(CallLog.project_id == project_id, production())
    if agent_id:
        stmt = stmt.where(CallLog.agent_id == agent_id)
    latest = db.execute(stmt).scalar()
    if latest is None:
        return None
    if latest.tzinfo is None:
        latest = latest.replace(tzinfo=timezone.utc)
    return latest.astimezone(timezone.utc).isoformat()


def _tally(found: Outcomes, total: int) -> MonitorTally:
    return {"calls": found.calls, "share": round(found.calls / total, 4) if total else 0.0, "scored": found.passed + found.failed, "failed": found.failed,
            "pass_rate": _rate(found.passed, found.failed)}


# conversations, from Postgres

_OUTCOMES = (func.count(), func.count().filter(CallLog.success.is_(True)), func.count().filter(CallLog.success.is_(False)),
             func.count().filter(CallLog.success.is_(None), CallLog.unscored > 0))


class _Counted(NamedTuple):
    """The period's conversations, counted in one pass."""

    by_day: dict[str, Outcomes]
    by_agent: dict[Optional[int], Outcomes]
    total: Outcomes
    unknown: int
    avg_duration_s: Optional[float]


def _count_conversations(db: Session, win: windows.Window, where: Sequence[ColumnElement[bool]]) -> _Counted:
    # AT TIME ZONE gives the project's local time, so this is its local day
    day = cast_(func.timezone(win.tz, CallLog.started_at), Date)
    timed = CallLog.duration_s != 0
    rows = db.execute(select(day, CallLog.agent_id, *_OUTCOMES, func.count().filter(CallLog.environment == CallEnvironment.UNKNOWN),
                             func.coalesce(func.sum(CallLog.duration_s).filter(timed), 0.0), func.count().filter(timed))
                      .where(*where).group_by(day, CallLog.agent_id)).all()
    by_day: defaultdict[str, Outcomes] = defaultdict(Outcomes)
    by_agent: defaultdict[Optional[int], Outcomes] = defaultdict(Outcomes)
    total, unknown, seconds, with_length = Outcomes(), 0, 0.0, 0
    for on, agent, calls, passed, failed, incomplete, unsaid, length, n in rows:
        found = Outcomes(calls, passed, failed, incomplete)
        by_day[on.isoformat()] = by_day[on.isoformat()].plus(found)
        by_agent[agent] = by_agent[agent].plus(found)
        total, unknown, seconds, with_length = total.plus(found), unknown + unsaid, seconds + length, with_length + n
    return _Counted(dict(by_day), dict(by_agent), total, unknown, round(seconds / with_length, 1) if with_length else None)


def _count_labels(db: Session, where: Sequence[ColumnElement[bool]]) -> dict[str, dict[str, Outcomes]]:
    """Conversations by metadata key and label: a string of 1 to 60 characters, or true/false read as yes/no. Only keys of at
    most 60 labels: one with more in a sample has more in all, and is left out before everything is counted."""
    data = CallLog.call_metadata
    entry = func.json_each(case((func.json_typeof(data) == "object", data), else_=literal_column("'{}'::json"))).table_valued("key", "value").lateral("entry")
    kind, said = func.json_typeof(entry.c.value), entry.c.value.op("#>>")(literal_column("'{}'"))
    label = case((kind == "boolean", case((said == "true", "yes"), else_="no")), else_=said)
    usable = (kind.in_(("string", "boolean")), func.length(said).between(1, MAX_LABELS))
    sample = select(CallLog.id).where(*where).limit(_KEY_SAMPLE).scalar_subquery()
    wide = list(db.scalars(select(entry.c.key).select_from(CallLog).join(entry, true()).where(CallLog.id.in_(sample), *usable)
                           .group_by(entry.c.key).having(func.count(label.distinct()) > MAX_LABELS)))
    counted = (select(entry.c.key.label("key"), label.label("label"), *(n.label(name) for n, name in zip(_OUTCOMES, Outcomes._fields)),
                      func.count().over(partition_by=entry.c.key).label("labels"))
               .select_from(CallLog).join(entry, true()).where(*where, *usable, entry.c.key.not_in(wide)).group_by(entry.c.key, label).subquery())
    out: dict[str, dict[str, Outcomes]] = {}
    for row in db.execute(select(counted).where(counted.c.labels <= MAX_LABELS).order_by(counted.c.key, counted.c.label)):
        out.setdefault(row.key, {})[row.label] = Outcomes(row.calls, row.passed, row.failed, row.incomplete)
    return out


class _Alerts(NamedTuple):
    thresholds: dict[int, float]
    of: Mapping[int, list[MonitorAlertRef]]


def _alerts(db: Session, project_id: int, only_agent: Optional[int]) -> _Alerts:
    """A metric's target is the strictest enabled alert watching it in scope, else DEFAULT_TARGET. In scope: a project-wide
    alert, or the picked agent's own; one agent's alert never sets the all-agents target."""
    alerts_of: dict[int, list[MonitorAlertRef]] = defaultdict(list)
    for rule in db.scalars(select(AlertRule).where(AlertRule.project_id == project_id, AlertRule.enabled.is_(True)).order_by(AlertRule.id)):
        if only_agent and rule.agent_id not in (None, only_agent):
            continue
        # each alert keeps its own window and agent; listed so a breached one shows on its metric, never hides it.
        # `applies`: it watches exactly the calls this view counts (all agents: a project-wide alert; one agent: that
        # agent's alert), so only those mark the row breached; a project-wide alert breached by other agents' calls doesn't.
        alerts_of[rule.metric_id].append({"id": rule.id, "name": rule.name, "agent_id": rule.agent_id, "window_hours": rule.window_hours,
                                          "threshold": rule.threshold, "status": alert_service._alert_state(db, rule)["status"],
                                          "applies": rule.agent_id == (only_agent or None)})
    return _Alerts(alert_service.targets(db, project_id, only_agent), alerts_of)


# results, from ClickHouse


class _Results(NamedTuple):
    by_day: dict[int, dict[str, ScoreTally]]  # metric -> day
    values: dict[int, list[ValueCount]]
    reasons: dict[int, str]  # of the metrics that measured nothing: why, most often
    silent: list[int]  # conversations in which nobody spoke


def _add_up(tallies: Sequence[ScoreTally]) -> ScoreTally:
    return ScoreTally(*(sum(column) for column in zip(*tallies))) if tallies else ScoreTally(0, 0, 0, 0, 0, 0, 0.0, 0)


def _count_results(scope: ScoreScope, expert_failed: Sequence[int]) -> _Results:
    by_day: dict[int, dict[str, ScoreTally]] = {}
    for row in analytics_store.count_scores(scope):
        by_day.setdefault(row.metric_id, {})[row.day.isoformat()] = row.tally
    values: dict[int, list[ValueCount]] = {}
    for value in analytics_store.count_values(scope, expert_failed):
        values.setdefault(value.metric_id, []).append(value)
    silent = [m for m, days in by_day.items() if not any(t.measured for t in days.values()) and any(t.not_applicable for t in days.values())]
    reasons = analytics_store.common_reasons(scope, silent, REASON_CHARS + 1) if silent else {}
    if any(m not in by_day for m, _ in scope.rule.live):  # edited, and nothing scored since: shown, not gone from the page
        for metric_id in analytics_store.edited_since(scope):
            by_day.setdefault(metric_id, {})
    return _Results(by_day, values, reasons, analytics_store.without_words(scope.project_id, scope.start, scope.end))


def _shown(value: Any) -> str:
    return ("yes" if value else "no") if isinstance(value, bool) else str(value)


def _average(tally: ScoreTally) -> Optional[float]:
    return round(tally.value_sum / tally.value_count, 2) if tally.value_count else None


@router.get("/monitor")
def monitor(agent_id: Optional[str] = None, days: int = Query(default=30, ge=1, le=windows.MAX_DAYS), p: Principal = Depends(current), db: Session = Depends(get_db)) -> Monitor:
    only_agent = windows.agent_scope(agent_id)
    win = windows.for_project(p.project, days)
    asked = [CallLog.project_id == p.project_id, production(), *([CallLog.agent_id == only_agent] if only_agent else [])]
    in_window = [*asked, win.current(CallLog.started_at.expression)]

    with analytics_store.page(), page_queries(db):
        reached, pending = copied.of(db, p.project_id).reached(), copied.not_copied(db, p.project_id, *in_window)
        where = [*in_window, reached]
        expert_failed = list(db.scalars(select(SmeNote.call_log_id).join(CallLog, CallLog.id == SmeNote.call_log_id)
                                        .where(SmeNote.project_id == p.project_id, *where).distinct()))
        rule = score_store.counting(db, p.project_id).rule()
        scope = ScoreScope(p.project_id, rule, start=win.start, tz=win.tz, agent_id=only_agent, left_out=pending.left_out, up_to=pending.up_to)
        # the two databases work at the same time: one after the other takes twice as long (contract §8.8 no. 19)
        asking = analytics_store.beside(lambda: _count_results(scope, expert_failed))
        counted = _count_conversations(db, win, where)
        labels = _count_labels(db, where)
        edited, judging = score_store.reworded_at(db, [m for m, _ in rule.live]), score_store.waiting(db, [m for m, _ in rule.live])
        before = _previous(db, win, [*asked, reached])
        alerts = _alerts(db, p.project_id, only_agent)
        names = {a.id: a.name for a in db.scalars(select(Agent).where(Agent.project_id == p.project_id).order_by(Agent.id))}
        current_metrics = {m.id: m for m in db.scalars(select(Metric).where(Metric.project_id == p.project_id))}
        shown_at = windows.stamp()  # a corrected start is shown, and counted on the day of the first
        recent = db.execute(select(CallLog.id, CallLog.project_id, CallLog.external_id, CallLog.agent_id, CallLog.started_at, CallLog.content_version,
                                   shown_at.label("shown_at")).where(*where, CallLog.success.is_(False))
                            .order_by(shown_at.desc(), CallLog.id).limit(RECENT_FAILURES)).all()
        eligible = score_store.coverage(db, p.project_id, {}, *in_window, silent=lambda: asking.result().silent)
        results = asking.result()
        health_of = alert_service.metric_health(db, p.project_id, [current_metrics[m] for m in results.by_day if m in current_metrics],
                                                win.start, agent_id=only_agent)
        failed_of = analytics_store.failed_metrics([conversation_store.ref_of(cast(CallLog, c)) for c in recent], rule) if recent else {}

    # every link carries this view's period, production and agent scope ("all" clears the nav's agent pick)
    base = {"environment": "production", "days": win.days, "agent_id": only_agent or "all"}
    total = counted.total
    dates = sorted({*win.dates(), *counted.by_day})
    versions = dict(rule.live)
    distributions = {m: _distribution(found) for m, found in results.values.items()}

    metrics: list[MonitorMetric] = []
    judge_errors = 0
    for metric_id, by_day in sorted(results.by_day.items()):
        if (metric := current_metrics.get(metric_id)) is None:
            continue  # deleted while this was counted
        sums = _add_up(list(by_day.values()))
        judge_errors += sums.errored
        scored = sums.passed + sums.failed
        on_it = {"metric_id": metric_id}
        links: MonitorMetricLinks = {
            "failed": _link(base, **on_it, metric_passed=False), "passed": _link(base, **on_it, metric_passed=True),
            "evaluated": _link(base, **on_it, metric_status="ok"), "not_applicable": _link(base, **on_it, metric_status="not_applicable"),
            "errors": _link(base, **on_it, metric_status="error"),
        }
        not_measured = sums.measured == 0
        ruled = metric.role != MetricRole.INFORMATIONAL  # an informational metric's errors leave nothing undecided
        low, high = alert_service.rate_bounds(sums.passed, sums.failed, sums.errored) if ruled else (None, None)
        threshold, watching = alerts.thresholds.get(metric_id), alerts.of.get(metric_id, [])
        of_metric: list[MonitorMetricDay] = []
        for d in dates:
            tally = by_day.get(d) or _add_up([])
            of_metric.append({"date": d, "evaluations": tally.measured, "pass_rate": _rate(tally.passed, tally.failed), "avg_value": _average(tally)})
        on = edited[metric_id].astimezone(windows.tz_of(win.tz)).date().isoformat() if metric_id in edited else None
        with_result = sums.measured + sums.errored + sums.not_applicable + sums.not_derivable
        reach = eligible.get(metric_id, {"scored": 0, "eligible": 0})["eligible"]
        metrics.append({
            "metric_id": metric_id, "name": metric.name, "slug": metric.slug, "type": ScoreMetricType(metric.type), "eval_type": metric.eval_type,
            "evaluations": sums.measured, "scored": scored,
            "pass_rate": _rate(sums.passed, sums.failed), "passed": sums.passed, "failed": sums.failed,
            "has_rule": ruled and effective_condition(metric.eval_type, metric.pass_condition) is not None,
            "rate_low": low, "rate_high": high,
            "health": health_of[metric_id],
            "threshold": threshold,
            "target": threshold if threshold is not None else DEFAULT_TARGET, "target_source": "alert" if threshold is not None else "default",
            "too_few": scored < MIN_SCORED,
            "not_measured": not_measured, "not_measured_reason": _not_measured_reason(sums, results.reasons.get(metric_id)) if not_measured else None,
            "alert": {"breached": any(a["status"] == AlertStatus.BREACHED and a["applies"] for a in watching), "alerts": watching},
            "avg_value": _average(sums),
            "errors": sums.errored, "not_applicable": sums.not_applicable, "not_derivable": sums.not_derivable,
            "scoring_version": versions[metric_id], "coverage": {"scored": min(with_result, reach), "eligible": reach},
            "edited_on": on if on in dates else None, "judging": judging[metric_id].results if metric_id in judging else 0,
            "category": metric.category,
            "distribution": [{"value": label, "count": found.calls, "share": round(found.calls / sums.measured, 4)}
                             for label, found in distributions.get(metric_id, {}).items()] if sums.measured else [],
            "daily": of_metric,
            # the row opens its failures; a metric with no pass rule its results; one that measured nothing its N/A list
            "link": links["failed"] if scored else links["evaluated"] if sums.measured else links["not_applicable"] if sums.not_applicable else links["errors"],
            "links": links,
        })
    metrics.sort(key=lambda m: (m["not_measured"], m["pass_rate"] is None, m["pass_rate"] if m["pass_rate"] is not None else 1, -m["evaluations"]))
    measured = [m for m in metrics if not m["not_measured"]]
    unmeasured = [m["name"] for m in metrics if m["not_measured"]]

    breakdowns: list[MonitorBreakdown] = []
    as_counts: dict[str, dict[str, MetadataCount]] = {
        key: {label: {"value": label, "calls": n.calls, "passed": n.passed, "failed": n.failed} for label, n in found.items()} for key, found in labels.items()}
    for key in _breakdown_keys(as_counts, total.calls):
        breakdowns.append({
            "key": key, "source": "metadata", "metric_id": None, "total": total.calls, "labelled": sum(n.calls for n in labels[key].values()),
            "values": _breakdown_rows(labels[key], total, lambda label, key=key: _link(base, meta_key=key, **({"meta_value": label} if label is not None else {"no_label": True}))),
        })
    # the same view grouped by what a label metric found: pass rate by detected intent, sentiment, drop-off point...
    for metric_id in sorted(distributions):
        metric, groups = current_metrics.get(metric_id), distributions[metric_id]
        if metric is None or metric.eval_type != EvalType.ENUM or not 2 <= len(groups) <= MAX_LABELS:
            continue
        breakdowns.append({
            "key": metric.name, "source": "metric", "metric_id": metric_id, "total": total.calls, "labelled": sum(n.calls for n in groups.values()),
            "values": _breakdown_rows(groups, total, lambda label, mid=metric_id: _link(base, metric_id=mid, **({"metric_value": label} if label is not None else {"no_label": True}))),
        })

    by_agent = _by_agent(db, p.project_id, only_agent, win, counted, before, names, base)
    noted = set(expert_failed)
    total_low, total_high = alert_service.rate_bounds(total.passed, total.failed, total.incomplete)
    overall = _rate(total.passed, total.failed)
    daily = [_day(d, counted.by_day.get(d, Outcomes())) for d in dates]
    previous = _previous_period(before.values())
    deciding = score_store.deciding_count(db, p.project_id, only_agent)
    applies = score_store.deciding_by_agent(db, p.project_id)
    for row in by_agent:
        if not applies(row["agent_id"]):
            row["pass_rate"] = row["previous"]["pass_rate"] = None
    if not deciding:  # the only verdicts are experts' fails: a rate of them would read 0 % whatever the metrics found
        overall = total_low = total_high = None
        for row in [previous, *daily, *by_agent, *[a["previous"] for a in by_agent], *[v for b in breakdowns for v in b["values"]]]:
            row["pass_rate"] = None
    return {
        "range": win.describe(),
        # the newest production conversation in scope, in or before this period (null: none ever)
        "latest_call_at": _latest_call_at(db, p.project_id, only_agent),
        "scope": {"agent_id": only_agent, "agent_name": names.get(only_agent) if only_agent else None, "environment": "production"},
        "rules": {"min_scored": MIN_SCORED, "default_target": DEFAULT_TARGET},
        "totals": {"calls": total.calls, "scored": total.passed + total.failed, "passed": total.passed, "failed": total.failed,
                   "pass_rate": overall, "rate_low": total_low, "rate_high": total_high, "incomplete": total.incomplete, "judge_errors": judge_errors,
                   "avg_duration_s": counted.avg_duration_s, "target": DEFAULT_TARGET, "too_few": total.passed + total.failed < MIN_SCORED,
                   # what "Scored" rests on: the metrics that produced a result in this period, and the ones that never did
                   "measured": {"metrics": len(measured), "not_measured": len(unmeasured), "not_measured_names": unmeasured},
                   "links": {"calls": _link(base), "scored": _link(base, success="scored"), "passed": _link(base, success="true"),
                             "failed": _link(base, success="false"), "incomplete": _link(base, success="incomplete")}},
        "previous": previous,
        "daily": daily,
        "metrics": metrics,
        "expert_failed": len(expert_failed),
        "breakdowns": breakdowns,
        # one row per agent in scope (every agent with agent_id=all), busiest first: Overview's Agents card
        "by_agent": by_agent,
        "recent_failures": [{"id": c.id, "external_id": c.external_id, "started_at": c.shown_at.isoformat(), "agent_name": names.get(c.agent_id, ""),
                             "failed_metrics": [*failed_of.get(c.id, []), *([SME_METRIC_NAME] if c.id in noted else [])]} for c in recent],
        "unknown_environment": counted.unknown,
        "backfill_pending": pending.total,
        "deciding_metrics": deciding,
    }


def _day(on: str, found: Outcomes) -> MonitorDay:
    return {"date": on, **found._asdict(), "pass_rate": _rate(found.passed, found.failed)}  # pyright: ignore[reportReturnType]


def _distribution(found: Sequence[ValueCount]) -> dict[str, Outcomes]:
    """By the text the page shows, the most frequent first."""
    out: defaultdict[str, Outcomes] = defaultdict(Outcomes)
    for v in found:
        out[_shown(v.value)] = out[_shown(v.value)].plus(Outcomes(v.conversations, v.passed, v.failed))
    return dict(sorted(out.items(), key=lambda kv: -kv[1].calls))


def _previous(db: Session, win: windows.Window, asked: Sequence[ColumnElement[bool]]) -> dict[Optional[int], Outcomes]:
    """Per agent, the same-length window just before this one, so the numbers have something to be compared to."""
    rows = db.execute(select(CallLog.agent_id, *_OUTCOMES).where(*asked, win.previous(CallLog.started_at.expression)).group_by(CallLog.agent_id))
    return {agent: Outcomes(*found) for agent, *found in rows}


def _previous_period(found: Iterable[Outcomes]) -> PreviousPeriod:
    total = Outcomes()
    for one in found:
        total = total.plus(one)
    return {"calls": total.calls, "pass_rate": _rate(total.passed, total.failed)}


def _by_agent(db: Session, project_id: int, agent_id: Optional[int], win: windows.Window, counted: _Counted, before: Mapping[Optional[int], Outcomes],
              names: dict[int, str], base: Mapping[str, Any]) -> list[MonitorAgentRow]:
    """Per agent in scope: the window's counts, the previous period's pass rate and open issues, with links. Every agent
    of the project when no agent is picked (including ones with no calls), and "(no agent)" for calls linked to none."""
    groups: dict[Optional[int], Outcomes] = {aid: Outcomes() for aid in ([agent_id] if agent_id else names)} | counted.by_agent
    # open = not closed: open, fixed (released, being confirmed) and escalated; verified and resolved are closed
    open_issues = dict(db.execute(select(Issue.agent_id, func.count(Issue.id))
                                  .where(Issue.project_id == project_id, Issue.status.not_in((IssueStatus.VERIFIED, IssueStatus.RESOLVED))).group_by(Issue.agent_id)).all())
    rows: list[MonitorAgentRow] = []
    for aid, found in groups.items():
        scope = aid if aid is not None else "none"
        rows.append({
            "agent_id": aid, "name": names.get(aid, "(unknown agent)") if aid is not None else "(no agent)",
            **_tally(found, counted.total.calls), "passed": found.passed, "incomplete": found.incomplete,
            "previous": _previous_period([before.get(aid, Outcomes())]),
            "open_issues": open_issues.get(aid, 0) if aid is not None else None,
            "link": _link(base, agent_id=scope), "links": {"failed": _link(base, agent_id=scope, success="false")},
            # the agent's own Online evals view, same period
            "monitor_link": {"path": "/monitor", "query": {"days": str(win.days), "agent_id": str(aid)}} if aid is not None else None,
        })
    rows.sort(key=lambda r: (-r["calls"], r["agent_id"] is None, r["name"]))
    return rows


def _midnight(day: date, zone: tzinfo) -> datetime:
    return datetime.combine(day, time(0), tzinfo=zone).astimezone(timezone.utc)


class ScoreSlice(TypedDict):
    # each with the names asked for in group_by (null: no agent, or the metadata key is missing) and evaluations, passed,
    # failed, pass_rate, avg_value, errors, not_applicable, not_derivable; the largest first
    groups: list[Annotated[dict[str, Any], "keyed by the names the request asked for"]]
    truncated: bool  # there are more than the 1,000 groups listed
    backfill_pending: int  # older conversations of this period whose results are not copied to ClickHouse yet, so not counted


@router.get("/scores/slice")
def scores_slice(group_by: str = "day", metric_id: Optional[int] = None, from_: Optional[date] = Query(default=None, alias="from"), to: Optional[date] = None,
                 agent_id: Optional[str] = None, environment: Optional[Literal["production", "unknown"]] = None,
                 p: Principal = Depends(current), db: Session = Depends(get_db)) -> ScoreSlice:
    """The results of one metric, or of all that count, by up to three of day, agent_id, agent_version, environment, channel,
    source, metric_id and metadata.<key>, separated by commas. `from` and `to` are days in the project's time zone, both
    included; without them the last 30 days. `environment`: production and unknown count together unless one is picked.
    `agent_id` is an agent's id, `all`, or `none`."""
    if metric_id is not None:
        owned(db, Metric, metric_id, p)
    no_agent = agent_id is not None and agent_id.strip().lower() == "none"
    only_agent = None if no_agent else windows.agent_scope(agent_id)
    if only_agent is not None:
        owned(db, Agent, only_agent, p)
    tz = windows.project_tz(p.project)
    zone = windows.tz_of(tz)
    last = to or datetime.now(zone).date()
    first = from_ or max(FIRST_DAY, last - timedelta(days=SLICE_DAYS - 1))
    if not FIRST_DAY <= first <= last <= LAST_DAY or (last - first).days >= windows.MAX_DAYS:
        raise HTTPException(422, f"from must not be after to, and a period is at most {windows.MAX_DAYS} days.")
    start, end = _midnight(first, zone), _midnight(last + timedelta(days=1), zone)
    rule = score_store.counting(db, p.project_id).rule()
    if metric_id is not None:  # a metric that is switched off has no results that count
        rule = rule._replace(live=[(m, v) for m, v in rule.live if m == metric_id])
    where = [CallLog.project_id == p.project_id, CallLog.started_at >= start, CallLog.started_at < end,
             CallLog.environment == environment if environment else production()]
    if no_agent or only_agent is not None:
        where.append(CallLog.agent_id == only_agent if only_agent is not None else CallLog.agent_id.is_(None))
    with analytics_store.page(), page_queries(db):
        pending = copied.not_copied(db, p.project_id, *where)
        found = analytics_store.slice_scores(
            ScoreScope(p.project_id, rule, start=start, end=end, tz=tz, environments=[environment] if environment else ("production", "unknown"),
                       agent_id=0 if no_agent else only_agent, left_out=pending.left_out, up_to=pending.up_to), [name.strip() for name in group_by.split(",")])
    return {"groups": [_group(row) for row in found.rows], "truncated": found.truncated, "backfill_pending": pending.total}


def _group(row: analytics_store.SliceRow) -> dict[str, Any]:
    t = row.tally
    return {**{name: value.isoformat() if isinstance(value, date) else value for name, value in row.group.items()},
            "evaluations": t.measured, "passed": t.passed, "failed": t.failed, "pass_rate": _rate(t.passed, t.failed), "avg_value": _average(t),
            "errors": t.errored, "not_applicable": t.not_applicable, "not_derivable": t.not_derivable}
