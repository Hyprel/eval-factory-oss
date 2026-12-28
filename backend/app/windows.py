# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The one "last N days" window, in the project's time zone.

Overview, Online evals (/monitor), the Conversations list (/calls?days=N), the voice band and the loop summary all
count a period through `window()`, so a tile and the list its link opens hold the same conversations. A conversation's
time is its start time, else when it was stored (`stamp()`).

"Last N days" is today so far plus the N-1 whole days before it, where a day runs midnight to midnight in the project's
time zone (Asia/Kolkata unless an admin picks another). The window has no upper bound: a conversation stamped a little
in the future (a provider clock ahead of ours) is counted today, as it always was. The previous period is the N whole
days just before the window.
"""
from __future__ import annotations

import logging
import zoneinfo
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from functools import lru_cache
from typing import Any, Optional, TypedDict, Union

from sqlalchemy import ColumnElement, func

from .config import settings
from .services.errors import Invalid

# "from" is a keyword, so the class form cannot name it
WindowRange = TypedDict("WindowRange", {"days": int, "tz": str, "from": str, "to": str, "previous_from": str, "previous_to": str})

DEFAULT_TZ = settings.timezone_default  # DEFAULT_TIMEZONE; UTC with ENV=selfhost, else Asia/Kolkata
MAX_DAYS = 365
log = logging.getLogger("app")


@lru_cache(maxsize=None)
def known_zones() -> frozenset[str]:
    return frozenset(zoneinfo.available_timezones())


def valid_tz(name: Any) -> bool:
    return isinstance(name, str) and name in known_zones()


@lru_cache(maxsize=256)
def tz_of(name: Optional[str]) -> tzinfo:
    """The zone for an IANA name. A missing or unknown name is the default; India time never changes offset, so if the
    server has no time zone database it is still exact as a fixed +05:30."""
    for key in (name, DEFAULT_TZ):
        if not key:
            continue
        try:
            return zoneinfo.ZoneInfo(key)
        except (zoneinfo.ZoneInfoNotFoundError, ValueError):
            log.warning("time zone %r not found; using the default", key)
    return timezone(timedelta(hours=5, minutes=30), "IST") if DEFAULT_TZ == "Asia/Kolkata" else timezone.utc


def project_tz(project: Any) -> str:
    return getattr(project, "timezone", None) or DEFAULT_TZ


def stamp():
    """SQL: a conversation's time (start time, else when it was stored)."""
    from .models import CallLog

    return func.coalesce(CallLog.call_started_at, CallLog.created_at)


def when(call: Any) -> datetime:
    return call.call_started_at or call.created_at


@dataclass(frozen=True)
class Window:
    days: int
    tz: str
    start: datetime          # UTC, inclusive: midnight in `tz`, days-1 days before today
    end: datetime            # UTC, now (informational: nothing later is left out)
    previous_start: datetime  # UTC, inclusive: the same number of days before `start`

    @property
    def zone(self) -> tzinfo:
        return tz_of(self.tz)

    def local_date(self, moment: datetime) -> str:
        """The day a moment falls on in the project's time zone, as YYYY-MM-DD: the daily chart's bucket."""
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(self.zone).date().isoformat()

    def dates(self) -> list[str]:
        first = self.start.astimezone(self.zone).date()
        return [(first + timedelta(days=i)).isoformat() for i in range(self.days)]

    def current(self, column: Optional[ColumnElement[datetime]] = None) -> ColumnElement[bool]:
        """SQL condition: in this window."""
        return (column if column is not None else stamp()) >= self.start

    def previous(self, column: Optional[ColumnElement[datetime]] = None) -> ColumnElement[bool]:
        """SQL condition: in the period of the same length just before this one."""
        col = column if column is not None else stamp()
        return (col >= self.previous_start) & (col < self.start)

    def describe(self) -> WindowRange:
        return {"days": self.days, "tz": self.tz, "from": self.start.isoformat(), "to": self.end.isoformat(),
                "previous_from": self.previous_start.isoformat(), "previous_to": self.start.isoformat()}


def _midnight(day: date, zone: tzinfo) -> datetime:
    return datetime.combine(day, time(0), tzinfo=zone).astimezone(timezone.utc)


def window(days: int, tz: Union[str, None] = None, now: Optional[datetime] = None) -> Window:
    """The last `days` days (1 to 365) in time zone `tz`, ending `now`; start and ends are UTC."""
    days = max(1, min(int(days), MAX_DAYS))
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    name = tz if valid_tz(tz) else DEFAULT_TZ
    zone = tz_of(name)
    today = now.astimezone(zone).date()
    first = today - timedelta(days=days - 1)
    return Window(days=days, tz=name, start=_midnight(first, zone), end=now, previous_start=_midnight(first - timedelta(days=days), zone))


def for_project(project: Any, days: int, now: Optional[datetime] = None) -> Window:
    return window(days, project_tz(project), now)


def agent_scope(value: Union[str, int, None]) -> Optional[int]:
    """An `agent_id` query parameter: an agent's id, or nothing / "all" / 0 for every agent. "all" says so explicitly,
    so a link can clear the agent picked in the nav."""
    if value is None or value == "" or (isinstance(value, str) and value.strip().lower() == "all"):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise Invalid("agent_id must be an agent's id or 'all'") from None
    return n or None
