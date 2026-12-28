# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A read-only GitHub client: check a token, list its repositories and their branches, turn a branch or tag into its commit
SHA, and read the tree and files of a commit.

It sends GET requests to one host, each through netguard, so no redirect is followed. The host is api.github.com; on a
developer machine GITHUB_API_BASE may name a test stub instead (never with ENV=production or selfhost). An address that GitHub sends
(a Link or Location header, a field of an answer) is never requested: a Link header only says whether there is a next page.

Any GitHub access token works: a fine-grained one, a user's (a classic or OAuth token, or a GitHub App user token) or a
GitHub App installation token, which stops working after an hour and is not renewed here. It is kept in memory and goes into the Authorization header, nowhere else. An httpx error carries its request and so
the token, which is why every GitHubError is raised after the `except` block has ended: `from None` inside it would still
leave the httpx error in `__context__`. GitHub's own error text is neither shown nor logged.

A rate-limited request is repeated once when GitHub asks for a wait of at most a minute, and one call of a method waits a
minute in total. Nothing else is tried again, and a list is complete up to MAX_PAGES or the call fails.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Optional
from urllib.parse import quote

import httpx

from .. import netguard
from ..config import provider_base_problem, settings

log = logging.getLogger(__name__)

BASE = "https://api.github.com"
JSON = "application/vnd.github+json"
BARE_SHA = "application/vnd.github.sha"
TIMEOUT_S = 15
PER_PAGE = 100
MAX_PAGES = 10
MAX_WAIT_S = 60  # in one call of a method, all its requests together
MAX_BLOB_BYTES = 200_000  # a larger file is not read

FINE_GRAINED = re.compile(r"github_pat_[A-Za-z0-9_]{20,500}")
APP_INSTALLATION = re.compile(r"ghs_[A-Za-z0-9_.-]{20,2000}")
USER_TOKEN = re.compile(r"[A-Za-z0-9_.-]{20,2000}")  # any other; a damaged github_pat_ or ghs_ token is not one
REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}/(?!\.{1,2}\Z)[A-Za-z0-9._-]{1,100}")
SHA = re.compile(r"[0-9A-Fa-f]{40}")
# No whitespace, control characters or lone surrogates (they have no UTF-8 form), nor what Git forbids in a name
REF = re.compile(r"(?:heads|tags)/(?!/)(?!.*(?:\.\.|//|/\Z))[^\s\x00-\x1f\x7f-\x9f\ud800-\udfff~^:?*\[\\]{1,255}")
WHOLE_NUMBER = re.compile(r"[0-9]{1,15}")

UNREADABLE = "GitHub's answer could not be read."

Kind = Literal["fine_grained", "user", "app_installation"]
Reason = Literal["bad_token", "bad_request", "no_access", "not_found", "moved", "rate_limited", "unreachable", "bad_answer"]
Meanings = Mapping[int, tuple[Reason, str]]  # what a status means for one request, where that differs from _refusal


class GitHubError(RuntimeError):
    """`str()` is a sentence for the admin. `retry_after_s` is only for `rate_limited`, and None when GitHub gave no time."""

    def __init__(self, reason: Reason, message: str, retry_after_s: Optional[int] = None) -> None:
        super().__init__(message)
        self.reason: Reason = reason
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class Repository:
    name: str  # owner/repo
    default_branch: str
    private: bool


@dataclass(frozen=True)
class Branch:
    name: str
    commit_sha: str


@dataclass(frozen=True)
class TreeEntry:
    path: str  # from the top of the repository
    kind: Literal["blob", "tree"]
    sha: str
    size: int  # bytes of a file; 0 for a folder


@dataclass(frozen=True)
class Tree:
    entries: list[TreeEntry]  # symlinks and submodules are left out
    truncated: bool  # GitHub has more than it sent


@dataclass(frozen=True)
class Listing[T: (Repository, Branch)]:
    items: list[T]
    truncated: bool  # GitHub has more than was read


@dataclass(frozen=True)
class TokenCheck:
    kind: Kind
    repository: str  # the one that was read
    private_checked: bool
    detail: str  # a sentence for the admin
    repositories: tuple[Repository, ...] = ()  # the first page of what the token can see, by name
    truncated: bool = False  # it can see more than that page


@dataclass
class _Waiting:
    """The seconds that one call of a method may still wait."""
    left: int = MAX_WAIT_S


async def _sleep(seconds: float) -> None:  # a seam for tests
    await asyncio.sleep(seconds)


def search[T: (Repository, Branch)](listing: Listing[T], text: str) -> Listing[T]:
    """The entries whose name contains the text. Asks GitHub nothing, so one listing can be kept while somebody types."""
    wanted = text.strip().casefold()
    return Listing(items=[item for item in listing.items if wanted in item.name.casefold()], truncated=listing.truncated)


class GitHubClient:
    def __init__(self, token: str, api_base: Optional[str] = None) -> None:
        base = (api_base or settings.github_api_base or BASE).strip().rstrip("/")
        self._base = BASE if settings.hardened or provider_base_problem(base) else base
        token = token.strip()
        if FINE_GRAINED.fullmatch(token):
            self._kind: Kind = "fine_grained"
        elif APP_INSTALLATION.fullmatch(token):
            self._kind = "app_installation"
        elif not token.startswith(("github_pat_", "ghs_")) and USER_TOKEN.fullmatch(token):
            self._kind = "user"
        else:
            raise GitHubError("bad_token", "Enter a valid GitHub access token (no spaces, control characters, or URLs).")
        self._token = token

    async def check(self) -> TokenCheck:
        """Proves that reading works, on a private repository when the first page has one."""
        waiting = _Waiting()
        repositories, more = await self._repositories(1, waiting)
        if not repositories:
            raise GitHubError("no_access", "The token works, but it can't see any repository. Give it access to at least one.")
        chosen = next((r for r in repositories if r.private), repositories[0])
        unread: tuple[Reason, str] = ("no_access", f"The token can list {chosen.name} but not read it. Give it read-only access to Contents.")
        resp = await self._get(f"/repos/{chosen.name}/branches", waiting, params={"per_page": 1}, meanings={403: unread, 404: unread})
        _rows(_json(resp))
        if chosen.private:
            detail = f"Reading works: {chosen.name} and its branches can be read."
        else:
            detail = f"Reading works for {chosen.name}, which is public. Access to private repositories was not checked."
        return TokenCheck(kind=self._kind, repository=chosen.name, private_checked=chosen.private,
                          detail=f"{detail} GitHub does not say whether a token can also write, so give it read-only permissions.",
                          repositories=tuple(sorted(repositories, key=lambda item: (item.name.casefold(), item.name))), truncated=more)

    async def list_repositories(self) -> Listing[Repository]:
        waiting = _Waiting()
        return await _every_page(lambda page: self._repositories(page, waiting))

    async def list_branches(self, repository: str) -> Listing[Branch]:
        _check_repository(repository)
        waiting = _Waiting()

        async def read(page: int) -> tuple[list[Branch], bool]:
            resp = await self._get(f"/repos/{repository}/branches", waiting, params={"per_page": PER_PAGE, "page": page},
                                   meanings={404: _not_found(repository)})
            return [_branch(row) for row in _rows(_json(resp))], "next" in resp.links

        return await _every_page(read)

    async def resolve_commit(self, repository: str, ref: str) -> str:
        """The full SHA of `heads/<branch>`, `tags/<tag>` (the commit an annotated tag points to) or a full SHA, which
        confirms that GitHub finds it there. Never a guess: a bare name could be a branch or a tag."""
        _check_repository(repository)
        by_sha = SHA.fullmatch(ref) is not None
        if not by_sha and not REF.fullmatch(ref):
            raise GitHubError("bad_request", "A ref is written as heads/<branch>, tags/<tag> or a full commit SHA.")
        sent = ref.lower() if by_sha else quote(ref, safe="")
        resp = await self._get(f"/repos/{repository}/commits/{sent}", _Waiting(), accept=BARE_SHA, meanings={
            404: _not_found(repository),
            409: ("not_found", f"{repository} has no commits yet."),
            422: ("not_found", f"{repository} has no {ref}."),
        })
        sha = resp.content.decode("ascii", "replace").lower()
        if not SHA.fullmatch(sha) or (by_sha and sha != sent):
            raise GitHubError("bad_answer", UNREADABLE)
        return sha

    async def tree(self, repository: str, sha: str) -> Tree:
        """Every folder and file of one commit, by its full SHA."""
        _check_repository(repository)
        _check_sha(sha)
        resp = await self._get(f"/repos/{repository}/git/trees/{sha}", _Waiting(), params={"recursive": 1}, meanings={404: _not_found(repository)})
        match _json(resp):
            case {"tree": list(rows), "truncated": bool(truncated)}:
                return Tree(entries=[entry for row in rows if (entry := _tree_entry(row)) is not None], truncated=truncated)
        raise GitHubError("bad_answer", UNREADABLE)

    async def blob(self, repository: str, sha: str) -> Optional[str]:
        """A file's text; None for one that is binary, not UTF-8 or over MAX_BLOB_BYTES."""
        _check_repository(repository)
        _check_sha(sha)
        resp = await self._get(f"/repos/{repository}/git/blobs/{sha}", _Waiting(), meanings={404: _not_found(repository)})
        match _json(resp):
            case {"encoding": "base64", "content": str(content), "size": int(size)}:
                if size > MAX_BLOB_BYTES:
                    return None
                try:
                    data = base64.b64decode(content)
                    return None if b"\x00" in data or len(data) > MAX_BLOB_BYTES else data.decode("utf-8")
                except UnicodeDecodeError:
                    return None
                except (binascii.Error, ValueError):
                    pass
        raise GitHubError("bad_answer", UNREADABLE)

    async def _repositories(self, page: int, waiting: _Waiting) -> tuple[list[Repository], bool]:
        """One page in GitHub's order, and whether there is another."""
        params: dict[str, str | int] = {"per_page": PER_PAGE, "page": page}
        if self._kind == "app_installation":
            resp = await self._get("/installation/repositories", waiting, params=params)
            body = _json(resp)
            rows = _rows(body.get("repositories") if isinstance(body, dict) else None)
        else:
            resp = await self._get("/user/repos", waiting, params={"sort": "full_name", "direction": "asc", **params})
            rows = _rows(_json(resp))
        return [_repository(row) for row in rows], "next" in resp.links

    async def _get(self, path: str, waiting: _Waiting, *, params: Optional[dict[str, str | int]] = None, accept: str = JSON,
                   meanings: Optional[Meanings] = None) -> httpx.Response:
        """The answer with status 200. Any other raises, after one repeat when it is a rate limit with a short wait."""
        resp = await self._send(path, params, accept)
        if _limited(resp):
            wait = _whole_number(resp.headers.get("Retry-After"))
            if wait is not None and wait <= waiting.left:
                waiting.left -= wait
                await _sleep(wait)
                resp = await self._send(path, params, accept)
        if resp.status_code == 200:
            return resp
        raise _rate_limit(resp) if _limited(resp) else _refusal(resp.status_code, meanings or {})

    async def _send(self, path: str, params: Optional[dict[str, str | int]], accept: str) -> httpx.Response:
        headers = {"Authorization": f"Bearer {self._token}", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "voice-bench", "Accept": accept}
        resp, problem = None, "GitHub could not be reached. Try again later."
        try:
            resp = await netguard.request("GET", self._base + path, headers=headers, params=params, timeout=TIMEOUT_S)
        except netguard.UnsafeURL as exc:
            problem = f"GitHub was not called: {exc}"
        except httpx.HTTPError:
            pass
        if resp is None:
            raise GitHubError("unreachable", problem)
        if resp.status_code != 200:
            log.warning("GitHub answered %s with HTTP %s (request id %s)", path, resp.status_code, resp.headers.get("X-GitHub-Request-Id"))
        return resp


def _check_repository(repository: str) -> None:
    if not REPOSITORY.fullmatch(repository):
        raise GitHubError("bad_request", "A repository is written as owner/repo.")


def _check_sha(sha: str) -> None:
    if not SHA.fullmatch(sha):
        raise GitHubError("bad_request", "A commit or file is named by its full SHA.")


def _tree_entry(row: Any) -> Optional[TreeEntry]:
    match row:
        case {"mode": "120000" | "160000"}:  # a symlink, a submodule
            return None
        case {"path": str(path), "type": "tree", "sha": str(sha)}:
            return TreeEntry(path=path, kind="tree", sha=sha, size=0)
        case {"path": str(path), "type": "blob", "sha": str(sha), "size": int(size)}:
            return TreeEntry(path=path, kind="blob", sha=sha, size=size)
        case {"type": "commit"}:
            return None
    raise GitHubError("bad_answer", UNREADABLE)


async def _every_page[T: (Repository, Branch)](read: Callable[[int], Awaitable[tuple[list[T], bool]]]) -> Listing[T]:
    found: dict[str, T] = {}
    page, more = 0, True
    while more and page < MAX_PAGES:
        page += 1
        items, more = await read(page)
        for item in items:
            found.setdefault(item.name, item)  # the list can move between two pages: the first one stays
    return Listing(items=sorted(found.values(), key=lambda item: (item.name.casefold(), item.name)), truncated=more)


# answers


def _json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except (ValueError, RecursionError):  # RecursionError: nested too deep
        pass
    raise GitHubError("bad_answer", UNREADABLE)


def _rows(body: Any) -> list[Any]:
    if not isinstance(body, list):
        raise GitHubError("bad_answer", UNREADABLE)
    return body


def _repository(row: Any) -> Repository:
    match row:
        case {"full_name": str(name), "default_branch": str(default_branch), "private": bool(private)} if REPOSITORY.fullmatch(name):
            return Repository(name=name, default_branch=default_branch, private=private)
    raise GitHubError("bad_answer", UNREADABLE)


def _branch(row: Any) -> Branch:
    match row:
        case {"name": str(name), "commit": {"sha": str(sha)}}:
            return Branch(name=name, commit_sha=sha)
    raise GitHubError("bad_answer", UNREADABLE)


# refusals


def _whole_number(text: Optional[str]) -> Optional[int]:
    return int(text) if text is not None and WHOLE_NUMBER.fullmatch(text) else None


def _limited(resp: httpx.Response) -> bool:
    return resp.status_code == 429 or (
        resp.status_code == 403 and ("Retry-After" in resp.headers or resp.headers.get("X-RateLimit-Remaining") == "0"))


def _rate_limit(resp: httpx.Response) -> GitHubError:
    seconds = _whole_number(resp.headers.get("Retry-After"))
    if seconds is None:
        reset = _whole_number(resp.headers.get("X-RateLimit-Reset"))
        seconds = None if reset is None else max(0, math.ceil(reset - time.time()))
    if seconds is None:
        when = "a few minutes"
    elif seconds < 120:
        when = f"{seconds} seconds"
    else:
        when = f"{math.ceil(seconds / 60)} minutes"
    return GitHubError("rate_limited", f"GitHub is limiting requests. Try again in {when}.", seconds)


def _not_found(repository: str) -> tuple[Reason, str]:
    return "not_found", f"GitHub can't find {repository}, or the token has no access to it."


def _refusal(status: int, meanings: Meanings) -> GitHubError:
    if status in meanings:
        return GitHubError(*meanings[status])
    if status == 401:
        return GitHubError("bad_token", "GitHub rejected the token. It may have expired or been revoked. Create a new one and test again.")
    if status == 403:
        return GitHubError("no_access", "GitHub does not let this token read that. Give it read-only access to Metadata and Contents. "
                                        "An organization may have to approve the token first.")
    if status in (301, 302, 307, 308):
        return GitHubError("moved", "GitHub says this has moved, probably because the repository was renamed or transferred. Pick it again from the list.")
    if 500 <= status < 600:
        return GitHubError("unreachable", f"GitHub could not answer (HTTP {status}). Try again later.")
    return GitHubError("bad_answer", f"GitHub gave an unexpected answer (HTTP {status}).")
