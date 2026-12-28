# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Alert rules: the health of what each one watches, what a check of it tells its webhook, and sending that (contract
§11, §12). The health a metric's pages show is made here too, from the same counts."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Collection, Sequence
from datetime import datetime, timedelta
from typing import Literal, NotRequired, Optional, TypedDict

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import session_scope
from ..models import AlertDelivery, AlertRule, CallLog, Metric, Score, utcnow
from ..enums import AlertEvent, AlertStatus, DeliveryStatus, HealthState, MetricRole, ScoreStatus
from ..simulation import production
from . import alert_checks, copied, jobs
from . import scores as score_store
from .health import DEFAULT_TARGET, Health, health, of_counts

log = logging.getLogger(__name__)

SHOWN_DELIVERIES = 5
NOTHING = score_store.Counts(0, 0, 0, 0, 0, 0, 0)


def _metric_off(db: Session, metric_id: Optional[int], agent_id: Optional[int]) -> Optional[str]:
    """Why an alert on this metric (for this agent, or all) has nothing to watch: it is switched off, or informational.
    None when it has."""
    from ..eval.engine import agent_metrics

    metric = db.get(Metric, metric_id) if metric_id else None
    if metric is None or metric.archived_at is not None:
        return "The metric was deleted."
    if not metric.enabled:
        return "The metric is switched off, so its results don't count. Switch it on to watch it again."
    if metric.role == MetricRole.INFORMATIONAL:
        return "The metric is informational, so it has no pass or fail to watch."
    if agent_id and not any(m.id == metric.id and on for m, on in agent_metrics(db, metric.project_id, agent_id)):
        return "The metric is switched off for this agent (or isn't one of its metrics), so its results don't count there."
    return None


def rate4(passed: int, failed: int) -> Optional[float]:
    """passed / (passed + failed) to 4 places, never rounded to 1 while anything failed or to 0 while anything passed:
    2 failures in 571 is 0.9965, and 1 in 100,000 is 0.9999, not a perfect score. The counts go out alongside."""
    if not passed + failed:
        return None
    rate = round(passed / (passed + failed), 4)
    if failed and rate >= 1:
        return 0.9999
    if passed and rate <= 0:
        return 0.0001
    return rate


def rate_bounds(passed: int, failed: int, unknown: int) -> tuple[Optional[float], Optional[float]]:
    """The lowest and highest pass rate the unknown (judge-errored) results could still make it: all of them fail, or all
    pass. Both None when nothing was counted. Only for deciding a colour: with no unknown results both equal `rate4`."""
    if not passed + failed + unknown:
        return None, None
    return rate4(passed, failed + unknown), rate4(passed + unknown, failed)


class AlertCurrent(TypedDict):
    pass_rate: Optional[float]
    rate_low: Optional[float]  # pass rate if every errored result had failed; null when metric off or nothing counted
    rate_high: Optional[float]  # pass rate if every errored result had passed
    evaluations: int
    errors: int  # results in the window the judge could not score; never counted as evaluations


class AlertState(TypedDict):
    status: AlertStatus  # metric_off: the metric is switched off (for the project or this agent) or informational
    reason: NotRequired[str]  # only with metric_off
    current: AlertCurrent
    health: Optional[Health]  # what decides the notices; null for an informational metric, which has no pass or fail


def _counts(db: Session, project_id: int, metric_ids: Collection[int], start: datetime, end: datetime,
            agent_id: Optional[int]) -> dict[int, score_store.Counts]:
    found = score_store.counts(db, project_id, metric_ids, start, end, agent_id=agent_id)
    return {i: found.get(i, NOTHING) for i in metric_ids}


def _window(rule: AlertRule, back: int = 0) -> tuple[datetime, datetime]:
    """The rule's present window, or the one `back` windows before it. The present one has no end: a platform's clock
    may be ahead of this one."""
    now, size = utcnow(), timedelta(hours=rule.window_hours)
    return now - (back + 1) * size, now - back * size if back else now + timedelta(days=1)


def _rule_counts(db: Session, rule: AlertRule, back: int = 0) -> score_store.Counts:
    start, end = _window(rule, back)
    found = _counts(db, rule.project_id, [rule.metric_id], start, end, rule.agent_id)[rule.metric_id]
    copy = copied.of(db, rule.project_id)
    if not copy.under_way:
        return found
    # an alert does not wait for the copy of older results: the conversations it has not reached are counted from Postgres
    current = score_store.counts_since(db, [rule.metric_id], copy).get(rule.metric_id, 0)
    q = (select(Score.status, Score.passed, func.count(Score.id)).join(CallLog, CallLog.id == Score.call_log_id)
         .where(Score.metric_id == rule.metric_id, Score.metric_version >= current, score_store.score_counts(), production(),
                copy.missing(), CallLog.started_at >= start, CallLog.started_at < end).group_by(Score.status, Score.passed))
    if rule.agent_id:
        q = q.where(CallLog.agent_id == rule.agent_id)
    tally = {(status, passed): n for status, passed, n in db.execute(q)}
    return found._replace(passed=found.passed + tally.get((ScoreStatus.OK, True), 0), failed=found.failed + tally.get((ScoreStatus.OK, False), 0),
                          error=found.error + sum(n for (status, _), n in tally.items() if status == ScoreStatus.ERROR))


def targets(db: Session, project_id: int, agent_id: Optional[int] = None) -> dict[int, float]:
    """A metric's target is the strictest enabled alert watching it in scope. In scope: a project-wide alert, or the picked
    agent's own; one agent's alert never sets the all-agents target."""
    out: dict[int, float] = {}
    for metric_id, agent, threshold in db.execute(select(AlertRule.metric_id, AlertRule.agent_id, AlertRule.threshold)
                                                  .where(AlertRule.project_id == project_id, AlertRule.enabled.is_(True))):
        if agent is None or agent == agent_id:
            out[metric_id] = max(threshold, out.get(metric_id, 0))
    return out


def metric_health(db: Session, project_id: int, metrics: Sequence[Metric], start: datetime, *, agent_id: Optional[int] = None) -> dict[int, Optional[Health]]:
    """Each metric's health on the conversations since `start`, as /metrics, /monitor and the Overview show it. None for an
    informational metric."""
    ruled = [m for m in metrics if m.role != MetricRole.INFORMATIONAL]
    found = _counts(db, project_id, [m.id for m in ruled], start, utcnow() + timedelta(days=1), agent_id) if ruled else {}
    of = targets(db, project_id, agent_id)
    return {m.id: of_counts(bool(m.enabled) and m.archived_at is None, found[m.id], of.get(m.id, DEFAULT_TARGET)) if m.id in found else None
            for m in metrics}


def _alert_state(db: Session, rule: AlertRule) -> AlertState:
    off = _metric_off(db, rule.metric_id, rule.agent_id)
    if off:  # not "no data": nothing is measured on purpose, and a breached alert must not quietly look calm
        metric = db.get(Metric, rule.metric_id) if rule.metric_id else None
        silent = metric is not None and metric.role == MetricRole.INFORMATIONAL
        return {"status": AlertStatus.METRIC_OFF, "reason": off, "current": {"pass_rate": None, "rate_low": None, "rate_high": None, "evaluations": 0, "errors": 0},
                "health": None if silent else health(False, 0, 0, 0, rule.threshold, rule.min_evaluations)}
    counts = _rule_counts(db, rule)
    now = of_counts(True, counts, rule.threshold, rule.min_evaluations)
    passed, failed, errors = counts.passed, counts.failed, counts.error + counts.not_derivable
    total = passed + failed
    # errored results are neither passes nor fails: out of the rate and the evaluation count, reported on their own so
    # a judge outage reads as "N errors" instead of a quiet "no data" or a healthy rate. Breached only when no answer to
    # the unknown ones could bring the rate back: a broken judge turns nothing red.
    rate = round(passed / total, 4) if total else None
    # A fired alert stays breached until a check passes: too few or unknown results in between are no recovery (§12).
    breached = now["state"] == "failing" or (
        rule.enabled and rule.last_status == AlertStatus.BREACHED and now["state"] in ("insufficient_data", "cannot_measure"))
    status = AlertStatus.BREACHED if breached else AlertStatus.NO_DATA if total < rule.min_evaluations else AlertStatus.OK
    low, high = rate_bounds(passed, failed, errors)
    if not rule.enabled:
        now["state"] = "off"
    return {"status": status, "current": {"pass_rate": rate, "rate_low": low, "rate_high": high, "evaluations": total, "errors": errors}, "health": now}


class Preview(TypedDict):
    health: Optional[Health]
    would_fire: bool


def preview(db: Session, rule: AlertRule) -> Preview:
    """An unsaved rule over its present window. Stores and sends nothing."""
    now = _alert_state(db, rule)["health"]
    return {"health": now, "would_fire": bool(now) and now["state"] == "failing"}


class Delivery(TypedDict):
    id: int
    event: AlertEvent
    at: datetime
    status: DeliveryStatus
    attempts: int
    last_error: str


def deliveries(db: Session, alert_id: int) -> list[Delivery]:
    """The last notices of a rule, newest first."""
    rows = db.scalars(select(AlertDelivery).where(AlertDelivery.alert_id == alert_id).order_by(AlertDelivery.id.desc()).limit(SHOWN_DELIVERIES))
    return [{"id": d.id, "event": d.event, "at": d.at, "status": d.status, "attempts": d.attempts, "last_error": d.last_error} for d in rows]


def _tell(db: Session, rule: AlertRule, event: str, now: Health) -> None:
    """Keep the notice, with its message, and ask for it to be sent, in the caller's transaction."""
    row = AlertDelivery(alert_id=rule.id, event=AlertEvent(event), at=utcnow(), status=DeliveryStatus.RETRYING, body=_payload(db, rule, event, now))
    db.add(row)
    db.flush()
    jobs.enqueue(db, "deliver_alert", alert_id=rule.id, fired_at=row.at.isoformat(), delivery_id=row.id)


def send_again(db: Session, rule: AlertRule, row: AlertDelivery) -> None:
    row.status = DeliveryStatus.RETRYING
    jobs.enqueue(db, "deliver_alert", alert_id=rule.id, fired_at=row.at.isoformat(), delivery_id=row.id)


def _check(db: Session, rule: AlertRule, periodic: bool) -> None:
    state = _alert_state(db, rule)
    if state["status"] == AlertStatus.METRIC_OFF or (now := state["health"]) is None:
        return
    had = has = False
    if periodic:
        had, has = _rule_counts(db, rule, back=1).eligible > 0, _rule_counts(db, rule).eligible > 0
    seen = alert_checks.check(now["state"], breached=rule.last_status == AlertStatus.BREACHED, last_state=rule.last_state,  # pyright: ignore[reportArgumentType]
                              noticed=rule.noticed_state, had=had, has=has, periodic=periodic)  # pyright: ignore[reportArgumentType]
    if rule.webhook_url:
        for event in seen.events:
            _tell(db, rule, event, now)
    if seen.breached:  # until a later check is passing
        rule.last_status = AlertStatus.BREACHED
    elif rule.last_status == AlertStatus.BREACHED or state["status"] != AlertStatus.NO_DATA:  # recovered, even under the minimum
        rule.last_status = AlertStatus.OK
    rule.last_state = HealthState(seen.last_state) if seen.last_state else None
    rule.noticed_state = HealthState(seen.noticed) if seen.noticed else None
    rule.last_checked_at = utcnow()


def evaluate(project_id: int, *, periodic: bool = False) -> None:
    """The `evaluate_alerts` job, after conversations are scored: what each rule's health calls for is told to its webhook.
    The change and the job that tells it are one commit, so neither is ever without the other. `periodic`: the 5-minute
    task, which alone notices silence and counts how long the judge has been broken."""
    with session_scope() as db:
        live = select(Metric.id).where(Metric.id == AlertRule.metric_id, Metric.archived_at.is_(None)).exists()
        for rule in db.scalars(select(AlertRule).where(AlertRule.project_id == project_id, AlertRule.enabled.is_(True), live).with_for_update()):
            _check(db, rule, periodic)


def check_all() -> int:
    """Every enabled rule, every 5 minutes (the `sweep` task): silence and overdue results are noticed when nothing
    arrives. Answers how many projects could not be checked."""
    with session_scope() as db:
        projects = list(db.scalars(select(AlertRule.project_id).where(AlertRule.enabled.is_(True)).distinct()))
    failed = 0
    for project_id in projects:
        try:
            evaluate(project_id, periodic=True)
        except Exception:  # noqa: BLE001 - the other projects are still checked
            log.exception("alerts of project %s could not be checked", project_id)
            failed += 1
    return failed


INTERRUPTED = "Not delivered: interrupted by a server restart, and no tries are left"


def _payload(db: Session, rule: AlertRule, event: str, now: Health) -> dict[str, object]:
    metric = db.get(Metric, rule.metric_id)
    return alert_checks.payload(event, alert=rule.name, metric=metric.name if metric else "", window_hours=rule.window_hours, now=now)  # pyright: ignore[reportArgumentType]


def _message(db: Session, rule: AlertRule, event: str) -> dict[str, object]:
    """The message of a notice as things stand: a test, or one queued before notices kept theirs."""
    return _payload(db, rule, event, _alert_state(db, rule)["health"] or health(False, 0, 0, 0, rule.threshold, rule.min_evaluations))


class Tested(TypedDict):
    status: Literal["sent", "failed"]
    last_error: str


async def send_test(alert_id: int) -> Tested:
    """One message marked as a test, kept as a delivery. The rule's state and `last_fired_at` stay as they are."""

    def composed() -> tuple[str, dict[str, object]]:
        with session_scope() as db:
            rule = db.get_one(AlertRule, alert_id)
            return rule.webhook_url, _message(db, rule, "test")

    url, body = await asyncio.to_thread(composed)  # it asks ClickHouse
    sent = await alert_checks.send(url, body)
    status = DeliveryStatus.FAILED if sent.error else DeliveryStatus.SENT
    with session_scope() as db:
        if db.get(AlertRule, alert_id) is not None:
            db.add(AlertDelivery(alert_id=alert_id, event=AlertEvent.TEST, at=utcnow(), status=status, attempts=1, last_error=sent.error))
    return {"status": "failed" if sent.error else "sent", "last_error": sent.error}


def _row(db: Session, rule: AlertRule, fired: datetime, delivery_id: int) -> AlertDelivery:
    """The delivery a job is about. A job queued before deliveries were kept names none: it gets one here."""
    if delivery_id:
        row = db.get(AlertDelivery, delivery_id)
    else:
        row = db.scalar(select(AlertDelivery).where(AlertDelivery.alert_id == rule.id, AlertDelivery.at == fired))
    if row is None:
        row = AlertDelivery(alert_id=rule.id, event=AlertEvent.BREACHED, at=fired, attempts=0, last_error="",
                            status=DeliveryStatus.SENT if _delivered(rule, fired) else DeliveryStatus.RETRYING)
        db.add(row)
        db.flush()
    return row


async def deliver(alert_id: int, fired_at: str, delivery_id: int = 0) -> None:
    """The `deliver_alert` job. An attempt that failed or was cut off is made again, until one is recorded as delivered: a
    webhook may hear of an alert twice, but never not at all because a worker died."""
    fired = datetime.fromisoformat(fired_at)
    with session_scope() as db:
        rule = db.get(AlertRule, alert_id)
        if rule is None or not rule.webhook_url or (not delivery_id and _delivered(rule, fired)):
            return
        row = _row(db, rule, fired, delivery_id)
        if row.status == DeliveryStatus.SENT:
            return
        url, payload, row_id = rule.webhook_url, row.body or _message(db, rule, row.event), row.id
    sent = await alert_checks.send(url, payload)
    with session_scope() as db:
        if (rule := db.get(AlertRule, alert_id)) is None or (row := db.get(AlertDelivery, row_id)) is None:
            return
        row.attempts, row.last_error = row.attempts + 1, sent.error
        row.status = DeliveryStatus.SENT if not sent.error else DeliveryStatus.RETRYING if sent.retry else DeliveryStatus.FAILED
        rule.last_error = sent.error
        if not sent.error and row.event == AlertEvent.BREACHED:
            rule.last_fired_at = utcnow()
    if sent.error and sent.retry:
        raise NotDelivered(sent.error)


def _delivered(rule: AlertRule, fired: datetime) -> bool:
    return rule.last_fired_at is not None and rule.last_fired_at >= fired


def delivery_stopped(alert_id: int, fired_at: str, reason: str, again: bool, delivery_id: int = 0) -> None:
    """An attempt ended early. Without another one, the alert and the delivery say that it was not delivered."""
    if again:
        return
    fired = datetime.fromisoformat(fired_at)
    with session_scope() as db:
        rule = db.get(AlertRule, alert_id)
        if rule is None:
            return
        row = db.get(AlertDelivery, delivery_id) if delivery_id else None
        if row is not None and row.status != DeliveryStatus.SENT:
            row.status, row.last_error, rule.last_error = DeliveryStatus.FAILED, reason, reason
        elif row is None and not _delivered(rule, fired):
            rule.last_error = reason


class NotDelivered(RuntimeError):
    """The webhook did not take the alert."""
