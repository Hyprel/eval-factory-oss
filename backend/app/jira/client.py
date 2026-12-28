# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A small Jira client for filing tickets. Cloud signs in with Basic (the account's email and an API token), Data Center
with Bearer (a personal access token).

The address is the one an admin typed, so every request goes through netguard: no redirect is followed, and plain http only
reaches a private address. The token goes into the Authorization header, nowhere else. An httpx error carries its request
and so the token, which is why every JiraError is raised after the `except` block has ended (as in github_sync/client.py)."""
from __future__ import annotations

import base64
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Optional
from urllib.parse import quote, urlsplit

import httpx

from .. import netguard
from ..trackers import RemoteTicket, Ticket, TrackerCapabilities
from . import wiki

log = logging.getLogger(__name__)

Mode = Literal["cloud", "datacenter"]
Reason = Literal["bad_token", "bad_request", "no_access", "not_found", "rate_limited", "unreachable", "bad_answer"]

TIMEOUT_S = 15
PER_PAGE = 100
MAX_PAGES = 10
PROJECT_KEY = r"[A-Za-z][A-Za-z0-9_]{0,99}"
ID = r"[0-9]{1,18}"
ISSUE_KEY = re.compile(PROJECT_KEY + "-" + ID)
MARKER = re.compile(r"vb[0-9a-f]{24}")
UNREADABLE = "Jira's answer could not be read."


class JiraError(RuntimeError):
    """`str()` is a sentence for the admin."""

    def __init__(self, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.reason: Reason = reason


@dataclass(frozen=True)
class JiraProject:
    id: str
    key: str
    name: str


@dataclass(frozen=True)
class JiraChoice:
    """An issue type or a board."""

    id: str
    name: str


def clean_base_url(url: str) -> str:
    """The address without a final slash; JiraError when it is not the address of a site."""
    url = (url or "").strip().rstrip("/")
    try:
        parts = urlsplit(url)
        usable = (parts.scheme.lower() in ("http", "https") and bool(parts.hostname) and parts.port != 0
                  and not (parts.query or parts.fragment or parts.username or parts.password))
    except ValueError:
        usable = False
    if not usable:
        raise JiraError("bad_request", "Enter the address of your Jira site, such as https://jira.example.com.")
    return url


def _rows(body: Any, *names: str) -> list[Any]:
    """The list in an answer: the answer itself, or what it holds under one of these names."""
    if isinstance(body, list):
        return body
    if isinstance(body, dict):
        for name in names:
            if isinstance(found := body.get(name), list):
                return found
    raise JiraError("bad_answer", UNREADABLE)


def _text(row: Any, key: str) -> str:
    if isinstance(row, dict) and isinstance(value := row.get(key), (str, int)) and not isinstance(value, bool):
        return str(value)
    raise JiraError("bad_answer", UNREADABLE)


def _said(resp: httpx.Response) -> str:
    """What Jira says was wrong with a request: which field is missing, say."""
    try:
        body = resp.json()
    except (ValueError, RecursionError):
        return ""
    if not isinstance(body, dict):
        return ""
    messages, errors = body.get("errorMessages"), body.get("errors")
    said = [str(m) for m in messages] if isinstance(messages, list) else []
    said += [f"{k}: {v}" for k, v in errors.items()] if isinstance(errors, dict) else []
    return "; ".join(said)[:300]


class JiraClient:
    def __init__(self, base_url: str, mode: Mode, email: str, token: str) -> None:
        self.base_url = clean_base_url(base_url)
        self.mode: Mode = mode
        token = token.strip()
        if not token.isascii() or not token.isprintable() or not token:
            raise JiraError("bad_token", "Enter the API token as Jira shows it.")
        if mode == "cloud":
            if not email.strip():
                raise JiraError("bad_request", "Jira Cloud needs the email of the account that made the token.")
            self._authorization = "Basic " + base64.b64encode(f"{email.strip()}:{token}".encode()).decode()
        else:
            self._authorization = f"Bearer {token}"
        self._token = token

    async def _call(self, method: str, path: str, *, params: Optional[dict[str, str | int]] = None, body: Any = None) -> Any:
        headers = {"Authorization": self._authorization, "Accept": "application/json", "User-Agent": "voice-bench"}
        extra: dict[str, Any] = {}
        if params is not None:
            extra["params"] = params
        if body is not None:
            extra["json"] = body
        resp, problem = None, "Jira could not be reached. Try again later."
        try:
            resp = await netguard.request(method, self.base_url + path, headers=headers, timeout=TIMEOUT_S, https_unless_private=True, **extra)
        except netguard.UnsafeURL as exc:
            problem = f"Jira was not called: {exc}"
        except (httpx.HTTPError, httpx.InvalidURL):
            pass
        if resp is None:
            raise JiraError("unreachable", problem)
        if 200 <= resp.status_code < 300:
            if resp.status_code == 204 or not resp.content:
                return None
            try:
                return resp.json()
            except (ValueError, RecursionError):
                pass
            raise JiraError("bad_answer", UNREADABLE)
        log.warning("Jira answered %s %s with HTTP %s", method, path, resp.status_code)
        raise self._refusal(resp)

    def _refusal(self, resp: httpx.Response) -> JiraError:
        status = resp.status_code
        said = _said(resp).replace(self._token, "…")
        why = f" Jira says: {said}" if said else ""
        if status == 401:
            return JiraError("bad_token", "Jira rejected the sign-in. Check the token" + (" and the email." if self.mode == "cloud" else "."))
        if status == 403:
            return JiraError("no_access", f"Jira does not let this account do that.{why}")
        if status == 404:
            return JiraError("not_found", f"Jira can't find that. Check the address and what the account may see.{why}")
        if status == 429:
            return JiraError("rate_limited", "Jira is limiting requests. Try again in a few minutes.")
        if 300 <= status < 400:
            return JiraError("bad_answer", "Jira answered with a redirect. Check the address of your site.")
        if status >= 500:
            return JiraError("unreachable", f"Jira could not answer (HTTP {status}). Try again later.")
        return JiraError("bad_request", f"Jira refused the request (HTTP {status}).{why}")

    async def myself(self) -> str:
        """The name of the account the token belongs to."""
        body = await self._call("GET", "/rest/api/2/myself")
        if not isinstance(body, dict):
            raise JiraError("bad_answer", UNREADABLE)
        return str(body.get("displayName") or body.get("name") or body.get("emailAddress") or "")

    async def _pages(self, path: str, params: dict[str, str | int], *names: str) -> list[Any]:
        found: list[Any] = []
        for _ in range(MAX_PAGES):
            body = await self._call("GET", path, params={**params, "startAt": len(found), "maxResults": PER_PAGE})
            rows = _rows(body, *names)
            found += rows
            total = body.get("total") if isinstance(body, dict) else None
            last = not isinstance(body, dict) or body.get("isLast") is True or (body.get("isLast") is None and (not isinstance(total, int) or len(found) >= total))
            if last or not rows:
                break
        return found

    async def projects(self) -> list[JiraProject]:
        if self.mode == "cloud":
            rows = await self._pages("/rest/api/3/project/search", {}, "values")
        else:
            rows = _rows(await self._call("GET", "/rest/api/2/project"))
        return [JiraProject(id=_text(r, "id"), key=_text(r, "key"), name=_text(r, "name")) for r in rows]

    async def issue_types(self, project_key: str) -> list[JiraChoice]:
        """The types a ticket can be created as; a subtask needs a parent, so none is offered."""
        _check(PROJECT_KEY, project_key, "project")
        rows = await self._pages(f"/rest/api/2/issue/createmeta/{project_key}/issuetypes", {}, "issueTypes", "values")
        return [JiraChoice(id=_text(r, "id"), name=_text(r, "name")) for r in rows if not (isinstance(r, dict) and r.get("subtask") is True)]

    async def boards(self, project_key: str) -> list[JiraChoice]:
        """The project's boards; none when this Jira has no boards or the account may not see them."""
        _check(PROJECT_KEY, project_key, "project")
        try:
            rows = await self._pages("/rest/agile/1.0/board", {"projectKeyOrId": project_key}, "values")
        except JiraError as exc:
            if exc.reason in ("not_found", "no_access", "bad_request"):
                return []
            raise
        return [JiraChoice(id=_text(r, "id"), name=_text(r, "name")) for r in rows]

    async def create_issue(self, project_key: str, issue_type_id: str, summary: str, description: str) -> str:
        body = await self._call("POST", "/rest/api/2/issue", body={"fields": {
            "project": {"key": project_key}, "issuetype": {"id": issue_type_id}, "summary": summary, "description": description}})
        return _key(body)

    async def comment(self, key: str, text: str) -> None:
        await self._call("POST", f"/rest/api/2/issue/{_issue_path(key)}/comment", body={"body": text})

    async def search(self, marker: str) -> Optional[str]:
        """The key of the oldest ticket whose text holds the marker."""
        _check(MARKER.pattern, marker, "marker")
        path = "/rest/api/3/search/jql" if self.mode == "cloud" else "/rest/api/2/search"
        body = await self._call("GET", path, params={"jql": f'text ~ "{marker}" ORDER BY created ASC', "maxResults": 1, "fields": "summary"})
        rows = _rows(body, "issues")
        return _key(rows[0]) if rows else None

    async def move_to_board(self, board_id: str, key: str) -> None:
        _check(ID, board_id, "board")
        await self._call("POST", f"/rest/agile/1.0/board/{board_id}/issue", body={"issues": [key]})

    async def issue(self, key: str) -> RemoteTicket:
        body = await self._call("GET", f"/rest/api/2/issue/{_issue_path(key)}", params={"fields": "status,updated"})
        match body:
            case {"fields": {"status": {"name": str(status)}, "updated": str(updated)}}:
                try:
                    return RemoteTicket(key=key, status=status, updated_at=datetime.fromisoformat(updated))
                except ValueError:
                    pass
        raise JiraError("bad_answer", UNREADABLE)

    def browse(self, key: str) -> str:
        return f"{self.base_url}/browse/{quote(key, safe='')}"


def _check(pattern: str, value: str, what: str) -> None:
    if not re.fullmatch(pattern, value):
        raise JiraError("bad_request", f"That is not a Jira {what}.")


def _key(row: Any) -> str:
    key = _text(row, "key")
    if not ISSUE_KEY.fullmatch(key):
        raise JiraError("bad_answer", UNREADABLE)
    return key


def _issue_path(key: str) -> str:
    _check(ISSUE_KEY.pattern, key, "ticket key")
    return key


class JiraTracker:
    """app.trackers.Tracker for one project and issue type. No webhooks are received yet."""

    capabilities = TrackerCapabilities(find=True, comment=True, webhooks=False)

    def __init__(self, client: JiraClient, project_key: str, issue_type_id: str) -> None:
        self.client, self.project_key, self.issue_type_id = client, project_key, issue_type_id

    async def create(self, ticket: Ticket) -> str:
        return await self.client.create_issue(self.project_key, self.issue_type_id, ticket.title, wiki.description(ticket))

    async def find(self, marker: str) -> Optional[str]:
        return await self.client.search(marker)

    async def comment(self, key: str, text: str) -> None:
        await self.client.comment(key, wiki.escape(text))

    async def fetch(self, key: str) -> RemoteTicket:
        return await self.client.issue(key)

    async def parse_webhook(self, headers: Mapping[str, str], body: bytes) -> str:
        try:
            return _key(json.loads(body).get("issue"))
        except (ValueError, AttributeError, RecursionError):
            pass
        raise JiraError("bad_answer", "The message names no ticket.")
