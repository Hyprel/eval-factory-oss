# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Sarvam Voice Agents: read an agent's finished conversations, and map them (and webhook deliveries) to records.

Analytics API (docs: https://docs.sarvam.ai/voice-agents/api/analytics/overview), authenticated with a workspace API key
in the `X-API-Key` header (Settings -> API Key in the Sarvam dashboard; not the key of the speech APIs):
  GET /api/analytics/v1/{org_id}/{workspace_id}/{app_id}/interactions            (start_datetime and end_datetime required)
  GET /api/analytics/v1/{org_id}/{workspace_id}/{app_id}/transcripts/{interaction_id}
  GET /api/analytics/v1/{org_id}/{workspace_id}/{app_id}/recordings/{interaction_id}   (a WAV file)
`app_id` is the agent's id. An interaction id looks like `<YYYYMMDD>/<id>`; the slash may be sent as %2F. The docs name
no endpoint that reads an agent's prompt or settings, so there is no prompt sync. The host is fixed, but requests still
go through netguard like every other outbound call.

Webhook (docs: .../deployments/webhooks/webhook-payload): `webhook_to_record` maps the payload; the signature check is in
routers/sarvam_webhook.py.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import quote, urlsplit

import httpx

from .. import netguard

BASE = "https://apps.sarvam.ai/api/analytics/v1"
HOST = "apps.sarvam.ai"
MAX_RETRY_WAIT = 30.0
PAGE = 200  # interactions per request (the API allows 1000)
MAX_INTERACTIONS = 5000  # read per sync (newest first); a guard against a huge window


class SarvamError(RuntimeError):
    pass


async def _sleep(seconds: float) -> None:  # a seam for tests
    await asyncio.sleep(seconds)


def bare_id(interaction_id: Any) -> str:
    """The id without its `<YYYYMMDD>/` prefix. This is what Eval Factory stores as the conversation's external id, so a
    delivery that names the interaction either way lands on the same row."""
    return str(interaction_id or "").strip().rsplit("/", 1)[-1]


def recording_url(org_id: str, workspace_id: str, app_id: str, interaction_id: str) -> str:
    """The recordings endpoint for an interaction, as the link a conversation keeps (it needs the key to be read)."""
    return f"{BASE}/{org_id}/{workspace_id}/{app_id}/recordings/{quote(str(interaction_id), safe='')}"


def sends_key(url: str) -> bool:
    """Whether a recording link gets the Sarvam key: only the analytics API's recordings path, on its own host."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme == "https" and (parts.hostname or "").lower() == HOST and parts.path.startswith("/api/analytics/v1/") and "/recordings/" in parts.path


def _error_text(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            detail = body.get("detail")
            if isinstance(detail, str):
                return detail[:300]
            if isinstance(detail, dict):
                return str(detail.get("message") or detail.get("error") or "")[:300]
    except Exception:  # noqa: BLE001 - not JSON
        pass
    return (resp.text or "")[:300]


class SarvamClient:
    def __init__(self, api_key: str, org_id: str, workspace_id: str):
        self._key = api_key
        self.org_id, self.workspace_id = str(org_id or "").strip(), str(workspace_id or "").strip()
        if not self.org_id or not self.workspace_id:
            raise SarvamError("The Sarvam credential needs its organization id and workspace id. Add them under Settings → Credentials.")

    def _url(self, app_id: str, path: str) -> str:
        return f"{BASE}/{quote(self.org_id, safe='')}/{quote(self.workspace_id, safe='')}/{quote(str(app_id), safe='')}/{path}"

    async def _get(self, app_id: str, path: str, params: Optional[dict[str, str | int]] = None) -> dict[str, Any]:
        url = self._url(app_id, path)
        resp = None
        for attempt in (0, 1):
            try:
                resp = await netguard.request("GET", url, headers={"X-API-Key": self._key, "accept": "application/json"}, params=params or None, timeout=60.0)
            except netguard.UnsafeURL as exc:
                raise SarvamError(f"Sarvam host not used: {exc}") from exc
            if resp.status_code != 429:
                break
            if attempt == 0:  # back off once, as Retry-After asks, then give up
                try:
                    wait = float(resp.headers.get("retry-after", ""))
                except ValueError:
                    wait = 5.0
                await _sleep(min(max(wait, 0.0), MAX_RETRY_WAIT))
        assert resp is not None
        code = resp.status_code
        what = path.split("/")[0]
        if code == 401:
            raise SarvamError("Sarvam rejected the API key. Use a workspace API key (Sarvam dashboard → Settings → API Key) that belongs to this organization.")
        if code == 403:
            raise SarvamError("This Sarvam key is not allowed to read that organization or workspace. Check the org id and workspace id on the credential.")
        if code == 429:
            raise SarvamError("Sarvam is rate-limiting this key (429, still limited after waiting). Try the sync again in a few minutes.")
        if code in (400, 404, 422):
            raise SarvamError(f"Sarvam did not accept the request for {what} ({code}): {_error_text(resp)}. Check the org id, workspace id and the agent's app id.")
        if code >= 400:
            raise SarvamError(f"Sarvam GET {what} returned {code}: {_error_text(resp)}")
        try:
            data = resp.json() if resp.content else {}
        except ValueError as exc:
            raise SarvamError(f"Sarvam GET {what} did not return JSON") from exc
        return data if isinstance(data, dict) else {}

    async def list_interactions(self, app_id: str, days: int = 30) -> list[dict[str, Any]]:
        """The agent's interactions that started in the last `days` days, newest first (offset pages; an empty
        next_page_uri says when to stop). Responses are cached by Sarvam for 60 seconds."""
        now = datetime.now(timezone.utc)
        out: list[dict[str, Any]] = []
        offset = 0
        while len(out) < MAX_INTERACTIONS:
            data = await self._get(app_id, "interactions", {
                "start_datetime": _iso(now - timedelta(days=days)), "end_datetime": _iso(now + timedelta(minutes=1)),
                "limit": PAGE, "offset": offset, "sort_by": "start_datetime", "sort_order": "desc",
            })
            rows = [r for r in data.get("items") or [] if isinstance(r, dict)]
            out.extend(rows)
            if not data.get("next_page_uri") or not rows:
                break
            offset += len(rows)
        out.sort(key=lambda r: _ts(r.get("start_datetime")) or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
        return out

    async def ping(self, app_id: str) -> None:
        """A one-row read, to check the key, org, workspace and agent id together."""
        now = datetime.now(timezone.utc)
        await self._get(app_id, "interactions", {"start_datetime": _iso(now - timedelta(days=1)), "end_datetime": _iso(now), "limit": 1})

    async def get_transcript(self, app_id: str, interaction_id: str) -> list[dict[str, Any]]:
        """The turns of one interaction, in order. An unknown id is not an error: Sarvam answers with no turns."""
        data = await self._get(app_id, f"transcripts/{quote(str(interaction_id), safe='')}")
        msgs = [m for m in data.get("messages") or [] if isinstance(m, dict)]
        return sorted(msgs, key=lambda m: m.get("turn_id") if isinstance(m.get("turn_id"), int) else 0)


def _iso(d: datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def _ts(value: Any) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    try:
        d = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)  # no offset means UTC


def is_final(item: dict[str, Any]) -> bool:
    return bool(item.get("interaction_id")) and bool(item.get("end_datetime"))


def _num(value: Any) -> float:
    try:
        return max(0.0, float(value or 0))
    except (TypeError, ValueError):
        return 0.0


def _clean(meta: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in meta.items() if v not in (None, "", {}, [])}


def _ended_reason(item: dict[str, Any]) -> str:
    """A real failure reason when there was one, else who ended the call. Sarvam fills failure_reason with the literal
    "NO_FAILURE_REASON" on calls that went fine, which is not a reason."""
    failure = str(item.get("failure_reason") or "").strip()
    if failure.upper() in ("NO_FAILURE_REASON", "NONE", "NULL"):
        failure = ""
    return (failure or str(item.get("ended_by") or ""))[:80]


def interaction_to_record(item: dict[str, Any], messages: list[dict[str, Any]], recording: str = "") -> dict[str, Any]:
    """The record ingest() stores. Turns come from the transcript endpoint (assistant -> agent, user -> caller) with the
    language Sarvam names for each. Sarvam gives no per-turn times, so turns carry none (no response latency is derived)."""
    transcript = []
    for m in messages:
        who = str(m.get("role") or "").lower()
        text = str(m.get("content") or "").strip()
        if who not in ("assistant", "agent", "user") or not text:
            continue
        turn = {"role": "caller" if who == "user" else "agent", "content": text, "start_time": None, "end_time": None}
        if m.get("language_name"):
            turn["language"] = str(m["language_name"])
        transcript.append(turn)
    meta = {
        "interaction_id": item.get("interaction_id"),  # with its date prefix: the transcript and recording endpoints need it
        "ended_by": item.get("ended_by"),
        "failure_reason": item.get("failure_reason"),
        "channel_direction": item.get("channel_direction"),
        "channel_type": item.get("channel_type"),
        "is_debug_call": bool(item.get("is_debug_call")) if item.get("is_debug_call") is not None else None,  # 0/1 in the API: kept, never filtered
        "deployment_id": item.get("deployment_id"),
        "app_version": item.get("app_version"),
        "language": item.get("language_name"),
        "goal_overall_status": item.get("goal_overall_status"),
        "goal_criteria": item.get("goal_criteria"),
        "avg_agent_response_s": item.get("average_agent_response_time_in_seconds"),
        "avg_user_response_s": item.get("average_user_response_time_in_seconds"),
        "has_log_issues": bool(item.get("has_log_issues")) if item.get("has_log_issues") is not None else None,
        "agent_phone_number": item.get("bot_contact_identifier"),
    }
    variables = item.get("agent_variables")
    return {
        "external_id": bare_id(item.get("interaction_id")),
        "transcript": transcript,
        "duration_s": _num(item.get("duration_in_seconds")),
        "ended_reason": _ended_reason(item),
        "customer_number": str(item.get("user_contact") or "")[:100],
        "call_started_at": _ts(item.get("start_datetime")),
        "latency": {},
        "metadata": _clean(meta),
        "dynamic_variables": variables if isinstance(variables, dict) else {},
        **({"recording_url": recording} if recording else {}),
    }


def webhook_to_record(payload: dict[str, Any], recording: str = "") -> dict[str, Any]:
    """The record for a webhook delivery (docs: voice-agents/api/deployments/webhooks/webhook-payload). Turn text is
    `en_text`; the Indic-language text, when the delivery has it, rides along as `indic_text`."""
    transcript = []
    for m in payload.get("interaction_transcript") or []:
        if not isinstance(m, dict):
            continue
        who = str(m.get("role") or "").lower()
        text = str(m.get("en_text") or m.get("indic_text") or "").strip()
        if who not in ("agent", "assistant", "user") or not text:
            continue
        turn = {"role": "caller" if who == "user" else "agent", "content": text, "start_time": None, "end_time": None}
        if m.get("indic_text"):
            turn["indic_text"] = str(m["indic_text"])
        transcript.append(turn)
    variables = payload.get("final_agent_variables")
    meta = {
        "interaction_id": payload.get("interaction_id"),
        "channel_direction": "inbound",  # Sarvam posts this webhook after an inbound call ends
        "deployment_id": payload.get("deployment_id"),
        "app_version": payload.get("app_version"),
        "agent_phone_number": payload.get("agent_phone_number"),
        "output_agent_variables": payload.get("output_agent_variables"),
        "webhook_metadata": payload.get("metadata"),
        "via": "webhook",
    }
    return {
        "external_id": bare_id(payload.get("interaction_id")),
        "transcript": transcript,
        "duration_s": _num(payload.get("duration")),
        "ended_reason": "",
        "customer_number": str(payload.get("user_phone_number") or "")[:100],
        "call_started_at": _ts(payload.get("start_datetime")),
        "latency": {},
        "metadata": _clean(meta),
        "dynamic_variables": variables if isinstance(variables, dict) else {},
        **({"recording_url": recording} if recording else {}),
    }
