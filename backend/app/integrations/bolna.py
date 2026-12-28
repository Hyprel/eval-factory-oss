# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Bolna: read an agent's finished calls (transcript, recording link, outcome).

Bolna calls a finished call an "execution". The same JSON arrives two ways: pulled from
GET /v2/agent/{agent_id}/executions, or pushed to the agent's webhook URL each time the
call's status changes. Only terminal statuses carry the final transcript and recording.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import urlsplit

from ..config import settings
from ..providers.llm import http
from ..transcript import normalize

BASE = "https://api.bolna.ai"
HOSTS = ("api.bolna.ai", "api.bolna.dev")


def base() -> str:
    """The API base address: BASE, or BOLNA_API_BASE outside production (a test stub)."""
    return settings.provider_base("bolna", BASE)


def sends_key(url: str) -> bool:
    """Whether a recording link gets the Bolna key: a link on one of HOSTS (matched by host; recordings.download()
    sends the key only over https), or one under BOLNA_API_BASE outside production (whole origin and path prefix)."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return False
    return host in HOSTS or settings.is_provider_stub_url(url, "bolna")

# A call is finished, and its fields final, only in one of these states.
TERMINAL = {"completed", "no-answer", "busy", "failed", "canceled", "stopped", "error", "balance-low"}


class BolnaError(RuntimeError):
    pass


class BolnaClient:
    def __init__(self, api_key: str):
        self._headers = {"Authorization": f"Bearer {api_key}"}

    @property
    def auth_headers(self) -> dict[str, str]:
        return dict(self._headers)

    async def _get(self, path: str, **params: str | int | None) -> Any:
        resp = await http().get(base() + path, headers=self._headers, params={k: v for k, v in params.items() if v is not None})
        if resp.status_code in (401, 403):
            raise BolnaError("Bolna rejected the API key")
        if resp.status_code >= 400:
            raise BolnaError(f"Bolna GET {path} returned {resp.status_code}: {resp.text[:400]}")
        return resp.json() if resp.content else None

    async def list_executions(self, agent_id: str, limit: int = 50, days: int = 28) -> list[dict[str, Any]]:
        """Newest finished calls first. Bolna allows a window of at most 7 days per request, so walk back week by week."""
        out: list[dict] = []
        end = datetime.now(timezone.utc)
        for _week in range(max(1, days // 7)):
            start = end - timedelta(days=7)
            page = 1
            while len(out) < limit:
                data = await self._get(
                    f"/v2/agent/{agent_id}/executions", page_number=page, page_size=50,
                    **{"from": _iso(start), "to": _iso(end)},
                )
                rows = data.get("data") if isinstance(data, dict) else data
                out.extend(r for r in rows or [] if isinstance(r, dict))
                if not (isinstance(data, dict) and data.get("has_more")) or not rows:
                    break
                page += 1
            if len(out) >= limit:
                break
            end = start
        return out[:limit]

    async def get_execution(self, execution_id: str) -> dict[str, Any]:
        return await self._get(f"/executions/{execution_id}")


def _iso(d: datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def recording_link(execution: dict[str, Any]) -> str:
    url = str(((execution.get("telephony_data") or {}).get("recording_url")) or "").strip()
    if url and "://" not in url:
        url = "https://" + url  # Bolna-hosted recordings come without a scheme
    return url


def is_final(execution: dict[str, Any]) -> bool:
    return str(execution.get("status") or "").lower() in TERMINAL


def execution_to_record(execution: dict[str, Any]) -> dict[str, Any]:
    tel = execution.get("telephony_data") or {}
    inbound = str(tel.get("call_type") or "").lower() == "inbound"
    duration = execution.get("conversation_duration") or tel.get("duration") or 0
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        duration = 0.0
    context = execution.get("context_details") or {}
    variables = context.get("recipient_data") if isinstance(context, dict) and isinstance(context.get("recipient_data"), dict) else {}
    meta = {
        "status": execution.get("status"),
        "smart_status": execution.get("smart_status"),
        "call_type": tel.get("call_type"),
        "telephony_provider": tel.get("provider") or execution.get("provider"),
        "hangup_by": tel.get("hangup_by"),
        "cost_cents": execution.get("total_cost"),
        "summary": execution.get("summary"),
        "extracted_data": execution.get("extracted_data") or None,
        "latency_data": execution.get("latency_data") or None,
        "batch_id": execution.get("batch_id"),
        "answered_by_voice_mail": execution.get("answered_by_voice_mail"),
        "agent_id": execution.get("agent_id"),
    }
    return {
        "external_id": str(execution.get("id") or ""),
        "transcript": normalize(str(execution.get("transcript") or "")),  # `assistant: …` / `user: …` lines, no timings
        "duration_s": max(0.0, duration),
        "ended_reason": str(execution.get("termination_reason") or tel.get("hangup_reason") or execution.get("status") or "")[:80],
        "recording_url": recording_link(execution),
        "customer_number": str(execution.get("user_number") or (tel.get("from_number") if inbound else tel.get("to_number")) or ""),
        "call_started_at": _ts(execution.get("initiated_at")) or _ts(execution.get("created_at")),
        "latency": {},
        "metadata": {k: v for k, v in meta.items() if v not in (None, "", {})},
        "dynamic_variables": variables,
    }


def _ts(value: Any) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    try:
        d = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
