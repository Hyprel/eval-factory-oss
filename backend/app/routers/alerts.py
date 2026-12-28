# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Alert rules: when a metric's pass rate drops, post to a webhook."""
from __future__ import annotations

from fastapi import APIRouter
from ..declared import DeclaredRoute
from typing import Optional
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import netguard
from ..db import get_db
from ..declared import Ok
from ..deps import Principal, current, owned
from ..models import Agent, AlertDelivery, AlertRule, AlertRuleRow, Metric
from ..enums import AlertStatus, DeliveryStatus, Role
from ..services import alerts as alert_service

router = APIRouter(route_class=DeclaredRoute)


class AlertIn(BaseModel):
    name: Optional[str] = Field(default=None, max_length=200)
    metric_id: Optional[int] = None
    agent_id: Optional[int] = None
    window_hours: Optional[int] = Field(default=None, ge=1, le=24 * 90)
    threshold: Optional[float] = Field(default=None, ge=0, le=1)
    min_evaluations: Optional[int] = Field(default=None, ge=1, le=100000)
    enabled: Optional[bool] = None
    webhook_url: Optional[str] = Field(default=None, max_length=1000)


class AlertOut(AlertRuleRow, alert_service.AlertState):
    metric_name: str
    deliveries: list[alert_service.Delivery]  # the last five notices, newest first


class AlertSaved(AlertOut):
    warning: Optional[str]  # set on save when the metric is switched off: the alert stays quiet until it is on


def _alert_out(db: Session, rule: AlertRule, names: dict[int, str]) -> AlertOut:
    return {**rule.as_dict(), "metric_name": names.get(rule.metric_id, ""), **alert_service._alert_state(db, rule),
            "deliveries": alert_service.deliveries(db, rule.id)}


def _check_alert(body: AlertIn, db: Session, p: Principal) -> None:
    if body.metric_id is not None:
        if owned(db, Metric, body.metric_id, p).archived_at is not None:
            raise HTTPException(404, f"Metric {body.metric_id} not found")
    if body.agent_id:
        owned(db, Agent, body.agent_id, p)
    if body.webhook_url:
        try:  # an http(s) URL on the internet, never one of the server's neighbours (netguard)
            netguard.check(body.webhook_url)
        except netguard.UnsafeURL as exc:
            raise HTTPException(422, f"The webhook URL is refused: {exc}") from exc


@router.get("/alerts")
def list_alerts(p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[AlertOut]:
    names = {m.id: m.name for m in db.scalars(select(Metric).where(Metric.project_id == p.project_id))}
    rows = [_alert_out(db, r, names) for r in db.scalars(select(AlertRule).where(AlertRule.project_id == p.project_id).order_by(AlertRule.id))]
    if p.role == Role.VIEWER:  # a chat tool's webhook address is a secret: whoever has it can post there
        for row in rows:
            row["webhook_url"] = _host_only(row["webhook_url"])
    return rows


def _host_only(url: str) -> str:
    """https://hooks.slack.com/services/T0/B0/x -> https://hooks.slack.com/…"""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.hostname}/…" if parts.hostname else ""


@router.post("/alerts")
def create_alert(body: AlertIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AlertSaved:
    if not body.metric_id:
        raise HTTPException(422, "Pick the metric to watch")
    _check_alert(body, db, p)
    metric = db.get(Metric, body.metric_id)
    rule = AlertRule(project_id=p.project_id, metric_id=metric.id, name=body.name or f"{metric.name} below {round((body.threshold or 0.9) * 100)}%")  # pyright: ignore[reportOptionalMemberAccess]
    for key, value in body.model_dump(exclude_unset=True, exclude={"name", "metric_id"}).items():
        if value is not None or key == "agent_id":
            setattr(rule, key, value)
    db.add(rule)
    db.commit()
    return _with_warning(db, rule, _alert_out(db, rule, {metric.id: metric.name}))  # pyright: ignore[reportOptionalMemberAccess]


def _with_warning(db: Session, rule: AlertRule, out: AlertOut) -> AlertSaved:
    """Saved, but say so when the metric it watches is switched off: the alert can't fire until it is on."""
    off = alert_service._metric_off(db, rule.metric_id, rule.agent_id)
    return {**out, "warning": f"{off} The alert stays quiet until then." if off else None}


@router.patch("/alerts/{alert_id}")
def update_alert(alert_id: int, body: AlertIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AlertSaved:
    rule = owned(db, AlertRule, alert_id, p)
    _check_alert(body, db, p)

    def watched() -> tuple[Optional[int], Optional[int], float, int]:
        return rule.metric_id, rule.agent_id, rule.threshold, rule.window_hours

    before = watched()
    for key, value in body.model_dump(exclude_unset=True).items():
        if value is not None or key in ("agent_id",):
            setattr(rule, key, value)
    if watched() != before:  # what the last checks saw was about something else
        rule.last_status, rule.last_state, rule.noticed_state = AlertStatus.UNCHECKED, None, None
    db.commit()
    metric = db.get(Metric, rule.metric_id)
    return _with_warning(db, rule, _alert_out(db, rule, {rule.metric_id: metric.name if metric else ""}))


@router.delete("/alerts/{alert_id}")
def delete_alert(alert_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    db.delete(owned(db, AlertRule, alert_id, p))
    db.commit()
    return {"ok": True}


class AlertDraft(BaseModel):
    metric_id: int
    agent_id: Optional[int] = None
    window_hours: int = Field(default=24, ge=1, le=24 * 90)
    threshold: float = Field(default=0.9, ge=0, le=1)
    min_evaluations: int = Field(default=10, ge=1, le=100000)


@router.post("/alerts/preview")
def preview_alert(body: AlertDraft, p: Principal = Depends(current), db: Session = Depends(get_db)) -> alert_service.Preview:
    """What this rule would see now. Stores and sends nothing."""
    _check_alert(AlertIn(metric_id=body.metric_id, agent_id=body.agent_id), db, p)
    rule = AlertRule(project_id=p.project_id, enabled=True, **body.model_dump())
    return alert_service.preview(db, rule)


def _with_hook(db: Session, p: Principal, alert_id: int) -> AlertRule:
    rule = owned(db, AlertRule, alert_id, p)
    if not rule.webhook_url:
        raise HTTPException(422, "This alert has no webhook to send to.")
    return rule


@router.post("/alerts/{alert_id}/test")
async def test_alert(alert_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> alert_service.Tested:
    _with_hook(db, p, alert_id)
    db.close()  # no database handle is held while the webhook answers
    return await alert_service.send_test(alert_id)


@router.post("/alerts/{alert_id}/deliveries/{delivery_id}/retry")
def retry_delivery(alert_id: int, delivery_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    rule = _with_hook(db, p, alert_id)
    row = db.get(AlertDelivery, delivery_id, with_for_update=True)
    if row is None or row.alert_id != rule.id:
        raise HTTPException(404, f"Delivery {delivery_id} not found")
    if row.status != DeliveryStatus.FAILED:
        raise HTTPException(409, "Only a delivery that failed can be sent again.")
    alert_service.send_again(db, rule, row)
    db.commit()
    return {"ok": True}
