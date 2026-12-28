# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Seed data for the Overview / Online evals tests: one project with production calls spread over more than 90 days,
some right at the window's midnight in India time (and so on the other side of midnight UTC), UAT calls (one newer than
every production call), a call with no agent, an incomplete call, a metric that never applies, and metadata labels for
the breakdowns."""
from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone

from app import windows
from app.db import session_scope
from app.services.scores import refresh_call_outcome
from app.models import Agent, CallLog, Metric, Score
from both_stores import copy_to_clickhouse


def _metric(db, pid, name, eval_type="binary", role="observational"):
    tag = secrets.token_hex(3)
    m = Metric(project_id=pid, name=f"{name} {tag}", slug=f"{name.lower().replace(' ', '_')}_{tag}", type="custom_code", eval_type=eval_type,
               code="result = True", enabled=True, role=role)
    db.add(m)
    db.flush()
    return m


def _score(db, pid, call, m, status="ok", passed=None, value=None, explanation=""):
    db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_slug=m.slug, metric_type="custom_code",
                 eval_type=m.eval_type, status=status, value=value if value is not None else passed, passed=passed, explanation=explanation))


def seed(pid: int, now: datetime | None = None) -> dict:
    """Calls for project `pid`. Returns ids and the moments used, so a test can count what each window should hold."""
    now = now or datetime.now(timezone.utc)
    w7, w30, w90 = (windows.window(d, "Asia/Kolkata", now) for d in (7, 30, 90))
    out: dict = {"now": now}
    with session_scope() as db:
        asha = Agent(project_id=pid, name="Asha", provider="mock")
        meera = Agent(project_id=pid, name="Meera", provider="mock")
        db.add_all([asha, meera])
        db.flush()
        rule, timing = _metric(db, pid, "Disclosure", role="deciding"), _metric(db, pid, "Response latency")
        intent = _metric(db, pid, "Detected intent", eval_type="enum")
        out.update(asha=asha.id, meera=meera.id, rule=rule.id, timing=timing.id, intent=intent.id)

        def call(at, passed, agent=asha, env=None, meta=None, incomplete=False, label=None):
            c = CallLog(project_id=pid, agent_id=agent.id if agent else None, source="api", external_id=f"ovr-{secrets.token_hex(4)}",
                        status="completed", transcript=[{"role": "agent", "content": "Hello"}], environment=env, call_started_at=at,
                        call_metadata=meta if meta is not None else {}, duration_s=30.0)
            db.add(c)
            db.flush()
            if incomplete:
                _score(db, pid, c, rule, status="error")
            else:
                _score(db, pid, c, rule, passed=passed)
            _score(db, pid, c, timing, status="not_applicable", explanation="No timing data in this conversation.")
            if label:
                _score(db, pid, c, intent, value=label)
            db.flush()
            refresh_call_outcome(db, c)
            return c

        calls = [
            call(now - timedelta(hours=1), True, meta={"tier": "gold", "source_dataset": "import", "transferred": True}, label="balance"),
            call(now - timedelta(days=2), False, meta={"tier": "silver", "source_dataset": "import", "transferred": False}, label="payment"),
            call(now - timedelta(days=3), False, agent=meera, meta={"tier": "gold", "source_dataset": "import", "transferred": False}, label="payment"),
            # the window's first minute in India time: the previous date in UTC
            call(w30.start + timedelta(minutes=1), False, meta={"tier": "gold", "source_dataset": "import"}),
            # the last minute before the 30-day window: the previous period
            call(w30.start - timedelta(minutes=1), True, meta={"tier": "gold", "source_dataset": "import"}),
            # after midnight UTC on the window's first day: inside either way
            call(w30.start + timedelta(hours=6), True, meta={"source_dataset": "import", "tier": 7}),
            call(w7.start + timedelta(minutes=1), True, agent=meera, meta={"source_dataset": "import", "tier": "x" * 61}),
            call(w7.start - timedelta(minutes=1), False, meta={"source_dataset": "other"}),
            call(now - timedelta(days=40), False),
            call(now - timedelta(days=100), True),
            call(w90.start + timedelta(minutes=1), False),
            call(now - timedelta(days=5), None, incomplete=True, meta={"tier": "silver", "source_dataset": "import"}),
            call(now - timedelta(days=1), False, env="uat"),                 # a UAT call: never production
            call(now - timedelta(days=1), False, agent=None),                # production, no agent
            call(now - timedelta(days=1), True, agent=None, env="simulation"),
            # Meera's newest conversation, newer than every production call, is a UAT call: never the data's freshness
            call(now - timedelta(minutes=30), True, agent=meera, env="uat"),
        ]
        out["calls"] = [c.id for c in calls]
        out["w30_first_minute"] = calls[3].id
    copy_to_clickhouse(pid)
    return out
