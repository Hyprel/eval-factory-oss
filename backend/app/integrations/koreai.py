# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Kore.ai Agent Platform: read a project's finished voice sessions and their messages.

Analytics API (docs: https://docs.kore.ai/agent-platform/api-reference), authenticated with a project-bound key
(`abl_...`) in the `x-api-key` header; an Authorization header must not be sent.
  GET /api/public/analytics/projects/{projectId}/sessions              (scope session:read)
  GET /api/public/analytics/projects/{projectId}/conversation-history  (scope analytics:read)
The host is chosen per credential (regions and on-premise installs differ) and is user-supplied, so every request
goes through netguard. The docs name a "Read Agents" scope but no endpoint, so there is no prompt sync, and the
recording API issues short-lived signed links, so recordings are not imported.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional
from urllib.parse import urlsplit

import httpx

from .. import netguard

DEFAULT_HOST = "https://agents.kore.ai"
MAX_RETRY_WAIT = 30.0
SESSION_PAGE = 500
MAX_SESSIONS = 5000  # sessions read per sync (newest are kept); a guard against an account with a huge window
MESSAGE_PAGE = 1000
SESSION_CHUNK = 50  # session ids per messages request (the ids travel in the query string)

# a session is over, and its messages final, when it has an end time and is no longer active
ONGOING = {"active", "idle"}


class KoreAIError(RuntimeError):
    pass


async def _sleep(seconds: float) -> None:  # a seam for tests
    await asyncio.sleep(seconds)


def normalize_host(value: Optional[str]) -> str:
    """The origin (https://host[:port]) of a Kore.ai host as typed by a person; the default when blank.
    Raises ValueError for anything that is not an https address."""
    raw = (value or "").strip()
    if not raw:
        return DEFAULT_HOST
    if "://" not in raw:
        raw = "https://" + raw
    parts = urlsplit(raw)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("The Kore.ai host must be an https address, like https://agents.kore.ai")
    if parts.username or parts.password:
        raise ValueError("The Kore.ai host must not contain a user name or password")
    port = f":{parts.port}" if parts.port else ""
    return f"https://{parts.hostname}{port}"


def _error_text(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            return f"{err.get('code') or ''} {err.get('message') or ''}".strip()
    except Exception:  # noqa: BLE001 - not JSON
        pass
    return (resp.text or "")[:300]


class KoreAIClient:
    def __init__(self, api_key: str, host: Optional[str] = None):
        self._key = api_key
        self.host = normalize_host(host)

    async def _get(self, project_id: str, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.host}/api/public/analytics/projects/{project_id}/{path}"
        query = {k: ",".join(map(str, v)) if isinstance(v, (list, tuple)) else v for k, v in params.items() if v is not None}
        resp = None
        for attempt in (0, 1):
            try:
                resp = await netguard.request("GET", url, headers={"x-api-key": self._key, "accept": "application/json"}, params=query, timeout=60.0)
            except netguard.UnsafeURL as exc:
                raise KoreAIError(f"Kore.ai host not used: {exc}") from exc
            if resp.status_code != 429:
                break
            if attempt == 0:  # back off once, as the server asks, then give up
                try:
                    wait = float(resp.headers.get("retry-after", ""))
                except ValueError:
                    wait = 5.0
                await _sleep(min(max(wait, 0.0), MAX_RETRY_WAIT))
        assert resp is not None
        code = resp.status_code
        if code == 401:
            raise KoreAIError("Kore.ai rejected the API key. Use a project-bound key (abl_...) for this project and check the host.")
        if code == 403:
            raise KoreAIError(f"The Kore.ai key is not allowed to read {path}: give it the session:read and analytics:read scopes. ({_error_text(resp)})")
        if code == 404:
            raise KoreAIError("Kore.ai did not find this project id for the key. Check the project id and that the key is bound to that project.")
        if code == 429:
            raise KoreAIError("Kore.ai is rate-limiting this key (429, still limited after waiting). Try the sync again in a few minutes.")
        if code >= 400:
            raise KoreAIError(f"Kore.ai GET {path} returned {code}: {_error_text(resp)}")
        data = resp.json() if resp.content else {}
        return data if isinstance(data, dict) else {}

    async def list_sessions(self, project_id: str, days: int = 30, environment: Optional[str] = None) -> list[dict[str, Any]]:
        """Voice sessions that started in the last `days` days, newest first (offset pages; hasMore says when to stop)."""
        now = datetime.now(timezone.utc)
        out: list[dict[str, Any]] = []
        offset = 0
        while len(out) < MAX_SESSIONS:
            data = await self._get(project_id, "sessions", {
                "fromDate": _iso(now - timedelta(days=days)), "toDate": _iso(now + timedelta(minutes=1)),
                "channelType": ["voice"], "environment": [environment] if environment else None,
                "limit": SESSION_PAGE, "offset": offset,
            })
            rows = [s for s in data.get("sessions") or [] if isinstance(s, dict)]
            out.extend(rows)
            if not data.get("hasMore") or not rows:  # a short page is not the last one: only hasMore says so
                break
            offset += len(rows)
        out = [s for s in out if str(s.get("channelType") or "").lower() == "voice"]  # whatever the filter let through
        out.sort(key=lambda s: _ts(s.get("createdAt")) or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
        return out

    async def ping(self, project_id: str) -> None:
        """One-row read, to check the key, host and project id together."""
        now = datetime.now(timezone.utc)
        await self._get(project_id, "sessions", {"fromDate": _iso(now - timedelta(days=1)), "toDate": _iso(now), "limit": 1})

    async def list_messages(self, project_id: str, session_ids: Iterable[str]) -> list[dict[str, Any]]:
        """Every message of the given sessions, oldest first, following nextCursor."""
        ids = [str(i) for i in session_ids]
        out: list[dict[str, Any]] = []
        for start in range(0, len(ids), SESSION_CHUNK):
            cursor: Optional[str] = None
            while True:
                data = await self._get(project_id, "conversation-history", {
                    "sessionIds": ids[start:start + SESSION_CHUNK], "limit": MESSAGE_PAGE, "direction": "asc", "cursor": cursor,
                })
                out.extend(m for m in data.get("messages") or [] if isinstance(m, dict))
                cursor = data.get("nextCursor")
                if not data.get("hasMore") or not cursor:
                    break
        return out


def _iso(d: datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _ts(value: Any) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    try:
        d = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def is_final(session: dict[str, Any]) -> bool:
    return bool(session.get("endedAt")) and str(session.get("status") or "").lower() not in ONGOING


def agent_names(messages: Iterable[dict[str, Any]]) -> set[str]:
    return {str(m["agentName"]).strip().lower() for m in messages if m.get("agentName")}


def session_to_record(session: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any]:
    """The record ingest() stores. Content is stored as Kore.ai returns it: its PII policy may have masked it.

    A message's timestamp is when it was sent, not when the speech started or ended, so turns carry a start (seconds
    since the session began) and no end: that keeps the loose message gaps from being read as response latency."""
    created = _ts(session.get("createdAt"))
    spoken = sorted(
        (m for m in messages if m.get("role") in ("user", "assistant") and str(m.get("content") or "").strip()),
        key=lambda m: (_ts(m.get("timestamp")) or _ts(m.get("createdAt")) or datetime.min.replace(tzinfo=timezone.utc), m.get("sequence") or 0),
    )
    first = _ts(spoken[0].get("timestamp")) if spoken else None
    origin = created or first
    transcript = []
    for m in spoken:
        when = _ts(m.get("timestamp")) or _ts(m.get("createdAt"))
        start = max(0.0, (when - origin).total_seconds()) if when and origin else 0.0
        transcript.append({"role": "caller" if m["role"] == "user" else "agent", "content": str(m["content"]).strip(), "start_time": round(start, 3), "end_time": None})
    try:
        duration = max(0.0, float(session.get("durationMs") or 0) / 1000)
    except (TypeError, ValueError):
        duration = 0.0
    voice = session.get("voice") if isinstance(session.get("voice"), dict) else {}
    meta = {
        "status": session.get("status"),
        "containment_type": session.get("containmentType"),
        "disposition_code": session.get("dispositionCode"),
        "channel": session.get("channel"),
        "environment": session.get("environment"),
        "agent_names": sorted({str(m["agentName"]) for m in messages if m.get("agentName")}) or None,
        "estimated_cost": session.get("estimatedCost"),
        "voice_quality": {k: v for k, v in voice.items() if v is not None} or None,
        "has_pii": any(m.get("hasPII") for m in messages) or None,
    }
    return {
        "external_id": str(session.get("id") or ""),
        "transcript": transcript,
        "duration_s": duration,
        "ended_reason": str(session.get("containmentType") or session.get("status") or "")[:80],
        "customer_number": str(session.get("channelUId") or "")[:100],
        "call_started_at": created,
        "latency": {},
        "metadata": {k: v for k, v in meta.items() if v not in (None, "", {}, [])},
        "dynamic_variables": session.get("traceDimensions") if isinstance(session.get("traceDimensions"), dict) else {},
    }
