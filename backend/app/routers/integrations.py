# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""GitHub and Jira: the project's connections, an agent's repository and a root cause's ticket. A token goes into the vault
and into the requests to its service; no answer ever holds it."""
from __future__ import annotations

import asyncio
import os
import re
import stat
from collections.abc import Coroutine
from pathlib import Path, PurePosixPath
from typing import Any, Optional, TypedDict, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import AliasChoices, BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .. import prompt_versions, trackers
from ..config import settings
from ..db import get_db
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, current, owned
from ..enums import RepoSourceKind, SorCategory
from ..github_sync import client as github
from ..github_sync.source import skipped_dir
from ..jira import wiki
from ..jira.client import ID, PROJECT_KEY, JiraClient, JiraError, Mode, clean_base_url
from ..models import Agent, Credential, Issue
from ..security import decrypt_secret
from ..seed import upsert_credential
from ..services import tickets
from ..services import sor_ledger
from ..tracker_models import AgentRepository, TrackerLink

router = APIRouter(route_class=DeclaredRoute)

MAX_FOLDERS = 500
LOCAL_DEPTH = 3
_DIRECTORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
_T = TypeVar("_T")


class GitHubConnection(TypedDict):
    connected: bool
    hint: str
    account: str
    repository: str  # the one that was read to check the token
    detail: str


class JiraConnection(TypedDict):
    connected: bool
    mode: str  # cloud or datacenter; "" when not connected
    base_url: str
    email: str
    hint: str
    account: str
    default_project_key: str
    default_issue_type_id: str
    default_board_id: str


class Connections(TypedDict):
    github: GitHubConnection
    jira: JiraConnection


class ConnectionCheck(TypedDict):
    ok: bool
    detail: str
    account: str


class GitHubRepoRow(TypedDict):
    name: str
    default_branch: str
    private: bool


class GitHubRepoList(TypedDict):
    items: list[GitHubRepoRow]
    truncated: bool


class GitHubConnectionCheck(ConnectionCheck):
    repositories: list[GitHubRepoRow]  # the first page of what the token can read
    truncated: bool


class GitHubBranchRow(TypedDict):
    name: str
    commit_sha: str


class GitHubBranchList(TypedDict):
    items: list[GitHubBranchRow]
    truncated: bool


class FolderList(TypedDict):
    items: list[str]
    truncated: bool


class LocalRepoList(TypedDict):
    items: list[str]


class JiraProjectRow(TypedDict):
    id: str
    key: str
    name: str


class JiraProjectList(TypedDict):
    items: list[JiraProjectRow]


class JiraChoiceRow(TypedDict):
    id: str
    name: str


class JiraChoiceList(TypedDict):
    items: list[JiraChoiceRow]


class AgentRepositoryView(TypedDict):
    configured: bool
    source: RepoSourceKind
    repository: str
    branch: str
    path: str
    send_code: bool


class TicketLinkRow(TypedDict):
    key: Optional[str]  # None while the ticket is a draft that was not filed
    url: Optional[str]
    state: str
    project_key: str
    issue_type_id: str
    board_id: Optional[str]
    created_by: Optional[str]
    created_at: str


class TicketPreview(TypedDict):
    title: str
    description: str
    marker: str


class TicketView(TypedDict):
    connected: bool  # Jira is set up, so a ticket can be filed there
    blocked: str  # why no ticket can be made yet; "" when one can
    ticket: Optional[TicketLinkRow]
    preview: Optional[TicketPreview]


class TicketFiled(TypedDict):
    ticket: TicketLinkRow
    warning: str


class GitHubIn(BaseModel):
    token: str = Field(default="", max_length=3000)  # empty: the saved one


class JiraIn(BaseModel):
    mode: Mode = "cloud"
    base_url: str = Field(default="", max_length=500)
    email: str = Field(default="", max_length=320)
    token: str = Field(default="", max_length=3000, validation_alias=AliasChoices("token", "api_token"))  # empty: the saved one
    default_project_key: Optional[str] = Field(default=None, pattern=f"^({PROJECT_KEY})?$")  # None: leave as it is
    default_issue_type_id: Optional[str] = Field(default=None, pattern=f"^({ID})?$")
    default_board_id: Optional[str] = Field(default=None, pattern=f"^({ID})?$")


class RepositoryIn(BaseModel):
    source: RepoSourceKind
    repository: str = Field(min_length=1, max_length=200)
    branch: str = Field(default="", max_length=250)
    path: str = Field(default="", max_length=500)
    send_code: bool = False


class TicketIn(BaseModel):
    project_key: str = Field(pattern=f"^{PROJECT_KEY}$")
    issue_type_id: str = Field(pattern=f"^{ID}$")
    board_id: Optional[str] = Field(default=None, pattern=f"^({ID})?$")


def _saved(db: Session, project_id: int, provider: str) -> Optional[Credential]:
    return db.scalars(select(Credential).where(Credential.project_id == project_id, Credential.provider == provider, Credential.name == "default")).first()


def _record_integration(db: Session, p: Principal, name: str, summary: str, *, before: Any = None, after: Any = None) -> None:
    sor_ledger.record(db, p, action="integration.update", category=SorCategory.CONFIGURATION, entity_type="integration",
                      entity_id=name, entity_name=name, summary=summary, before=before, after=after)


def _required(db: Session, project_id: int, provider: str, label: str) -> Credential:
    if (cred := _saved(db, project_id, provider)) is None:
        raise HTTPException(409, f"Connect {label} under Settings → Integrations first.")
    return cred


def _ask(call: Coroutine[Any, Any, _T]) -> _T:
    """A call to GitHub or Jira from a route that runs on a thread. Its failure is 424 with a sentence for the admin (not
    502, whose body Cloudflare replaces)."""
    try:
        return asyncio.run(call)
    except (github.GitHubError, JiraError) as exc:
        raise HTTPException(424, str(exc)) from None


def _token(cred: Credential, label: str) -> str:
    try:
        return decrypt_secret(cred.secret_enc)
    except RuntimeError:  # saved under another vault key
        raise HTTPException(409, f"Your saved {label} token could not be read. Connect {label} again.") from None


def _github(db: Session, project_id: int) -> github.GitHubClient:
    cred = _required(db, project_id, "github", "GitHub")
    return github.GitHubClient(_token(cred, "GitHub"))


def _jira(db: Session, project_id: int) -> JiraClient:
    cred = _required(db, project_id, "jira", "Jira")
    meta = cred.meta
    return JiraClient(meta["base_url"], meta["mode"], meta["email"], _token(cred, "Jira"))


# connections


@router.get("/integrations")
def connections(p: Principal = Depends(current), db: Session = Depends(get_db)) -> Connections:
    hub, jira = _saved(db, p.project_id, "github"), _saved(db, p.project_id, "jira")
    said, meta = (hub.meta if hub else {}), (jira.meta if jira else {})
    return {
        "github": {"connected": hub is not None, "hint": hub.hint if hub else "", "account": said.get("account", ""),
                   "repository": said.get("repository", ""), "detail": said.get("detail", "")},
        "jira": {"connected": jira is not None, "mode": meta.get("mode", ""), "base_url": meta.get("base_url", ""), "email": meta.get("email", ""),
                 "hint": jira.hint if jira else "", "account": meta.get("account", ""), "default_project_key": meta.get("default_project_key", ""),
                 "default_issue_type_id": meta.get("default_issue_type_id", ""), "default_board_id": meta.get("default_board_id", "")},
    }


def _github_token(db: Session, project_id: int, body: GitHubIn) -> str:
    if body.token.strip():
        return body.token.strip()
    if (cred := _saved(db, project_id, "github")) is None:
        raise HTTPException(422, "Enter a GitHub token.")
    return _token(cred, "GitHub")


async def _check_github(token: str) -> github.TokenCheck:
    return await github.GitHubClient(token).check()


@router.post("/integrations/github/test")
def test_github(body: GitHubIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> GitHubConnectionCheck:
    token = _github_token(db, p.project_id, body)
    db.commit()  # nothing is pending: it gives the connection back while GitHub is asked
    try:
        found = asyncio.run(_check_github(token))
    except github.GitHubError as exc:
        return {"ok": False, "detail": str(exc), "account": "", "repositories": [], "truncated": False}
    return {"ok": True, "detail": found.detail, "account": found.repository.partition("/")[0],
            "repositories": [{"name": r.name, "default_branch": r.default_branch, "private": r.private} for r in found.repositories],
            "truncated": found.truncated}


@router.put("/integrations/github")
def save_github(body: GitHubIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Connections:
    token = _github_token(db, p.project_id, body)
    db.commit()
    try:
        found = asyncio.run(_check_github(token))
    except github.GitHubError as exc:
        raise HTTPException(422, str(exc)) from None
    had = _saved(db, p.project_id, "github")
    before = dict(had.meta) if had else None
    meta = {"account": found.repository.partition("/")[0], "repository": found.repository, "detail": found.detail}
    upsert_credential(db, p.project_id, "github", token, meta=meta)
    _record_integration(db, p, "github", "Connected GitHub", before=before, after=meta)
    db.commit()
    return connections(p, db)


@router.delete("/integrations/github")
def disconnect_github(p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    db.execute(delete(Credential).where(Credential.project_id == p.project_id, Credential.provider == "github"))
    _record_integration(db, p, "github", "Disconnected GitHub")
    db.commit()
    return {"ok": True}


def _jira_target(db: Session, project_id: int, body: JiraIn) -> tuple[dict[str, str], str]:
    """(mode, base_url, email) and the token to use. The saved token is only ever sent to the address and account it was
    saved for: a new one of either needs the token typed again."""
    cred = _saved(db, project_id, "jira")
    meta = cred.meta if cred else {}
    try:
        base_url = clean_base_url(body.base_url) if body.base_url.strip() else ""
    except JiraError as exc:
        raise HTTPException(422, str(exc)) from None
    email = body.email.strip() if body.mode == "cloud" else ""
    if body.token.strip():
        if not base_url:
            raise HTTPException(422, "Enter the address of your Jira site.")
        return {"mode": body.mode, "base_url": base_url, "email": email}, body.token.strip()
    if cred is None:
        raise HTTPException(422, "Enter the API token.")
    saved = {"mode": meta["mode"], "base_url": meta["base_url"], "email": meta["email"]}
    if base_url and {"mode": body.mode, "base_url": base_url, "email": email} != saved:
        raise HTTPException(422, "Enter the token again for a different address or account.")
    return saved, _token(cred, "Jira")


async def _who(target: dict[str, str], token: str) -> str:
    return await JiraClient(target["base_url"], target["mode"], target["email"], token).myself()  # type: ignore[arg-type]


@router.post("/integrations/jira/test")
def test_jira(body: JiraIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> ConnectionCheck:
    target, token = _jira_target(db, p.project_id, body)
    db.commit()
    try:
        account = asyncio.run(_who(target, token))
    except JiraError as exc:
        return {"ok": False, "detail": str(exc), "account": ""}
    return {"ok": True, "detail": f"Signed in as {account}." if account else "Signed in.", "account": account}


@router.put("/integrations/jira")
def save_jira(body: JiraIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Connections:
    target, token = _jira_target(db, p.project_id, body)
    cred = _saved(db, p.project_id, "jira")
    old = dict(cred.meta) if cred else {}
    db.commit()
    try:
        account = asyncio.run(_who(target, token))
    except JiraError as exc:
        raise HTTPException(422, str(exc)) from None
    # defaults are names in one site: a new address starts without them
    kept = old if old.get("base_url") == target["base_url"] else {}
    defaults = {"default_project_key": body.default_project_key, "default_issue_type_id": body.default_issue_type_id,
                "default_board_id": body.default_board_id}
    meta = {**target, "account": account, **{k: kept.get(k, "") if v is None else v for k, v in defaults.items()}}
    upsert_credential(db, p.project_id, "jira", token, meta=meta)
    _record_integration(db, p, "jira", "Saved the Jira connection", before=old or None, after=meta)
    db.commit()
    return connections(p, db)


@router.delete("/integrations/jira")
def disconnect_jira(p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    db.execute(delete(Credential).where(Credential.project_id == p.project_id, Credential.provider == "jira"))
    _record_integration(db, p, "jira", "Disconnected Jira")
    db.commit()
    return {"ok": True}


# repositories to pick from


@router.get("/integrations/github/repos")
def github_repos(p: Principal = Depends(current), db: Session = Depends(get_db)) -> GitHubRepoList:
    client = _github(db, p.project_id)
    db.commit()
    found = _ask(client.list_repositories())
    return {"items": [{"name": r.name, "default_branch": r.default_branch, "private": r.private} for r in found.items], "truncated": found.truncated}


@router.get("/integrations/github/repos/{owner}/{repo}/branches")
def github_branches(owner: str, repo: str, p: Principal = Depends(current), db: Session = Depends(get_db)) -> GitHubBranchList:
    client = _github(db, p.project_id)
    db.commit()
    found = _ask(client.list_branches(f"{owner}/{repo}"))
    return {"items": [{"name": b.name, "commit_sha": b.commit_sha} for b in found.items], "truncated": found.truncated}


async def _github_tree(client: github.GitHubClient, repository: str, branch: str) -> github.Tree:
    return await client.tree(repository, await client.resolve_commit(repository, f"heads/{branch}"))


@router.get("/integrations/github/repos/{owner}/{repo}/folders")
def github_folders(owner: str, repo: str, branch: str = Query(min_length=1, max_length=250), p: Principal = Depends(current),
                   db: Session = Depends(get_db)) -> FolderList:
    client = _github(db, p.project_id)
    db.commit()
    tree = _ask(_github_tree(client, f"{owner}/{repo}", branch))
    folders = sorted(e.path for e in tree.entries if e.kind == "tree" and not skipped_dir(e.path))
    return {"items": folders[:MAX_FOLDERS], "truncated": tree.truncated or len(folders) > MAX_FOLDERS}


def _local_root(project_id: int) -> Optional[Path]:
    """<RCA_LOCAL_REPOS_DIR>/<project id>; None when the setting is empty."""
    base = settings.rca_local_repos_dir.strip()
    return Path(base).expanduser() / str(project_id) if base else None


def _local_names(project_id: int) -> list[str]:
    """The directories that may be read: plain names, no symlinks."""
    root = _local_root(project_id)
    try:
        if root is None or not stat.S_ISDIR(os.lstat(root).st_mode):  # lstat: a symlink to a folder is not one
            return []
    except OSError:
        return []
    return sorted(e.name for e in os.scandir(root) if _DIRECTORY.fullmatch(e.name) and e.is_dir(follow_symlinks=False))


def _local_folders(root: Path) -> tuple[list[str], bool]:
    found: list[str] = []
    for here, dirs, _ in os.walk(root):  # does not go into a symlinked folder
        at = Path(here).relative_to(root)
        dirs[:] = sorted(d for d in dirs if not skipped_dir(d) and not (Path(here) / d).is_symlink())
        found += [(at / d).as_posix() for d in dirs]
        if len(at.parts) >= LOCAL_DEPTH - 1:
            dirs.clear()
        if len(found) > MAX_FOLDERS:
            break
    return sorted(found[:MAX_FOLDERS]), len(found) > MAX_FOLDERS


@router.get("/integrations/local/repos")
def local_repos(p: Principal = Depends(current)) -> LocalRepoList:
    return {"items": _local_names(p.project_id)}


@router.get("/integrations/local/repos/{name}/folders")
def local_folders(name: str, p: Principal = Depends(current)) -> FolderList:
    root = _local_root(p.project_id)
    if root is None or name not in _local_names(p.project_id):
        raise HTTPException(404, "Repository not found")
    folders, truncated = _local_folders(root / name)
    return {"items": folders, "truncated": truncated}


@router.get("/integrations/jira/projects")
def jira_projects(p: Principal = Depends(current), db: Session = Depends(get_db)) -> JiraProjectList:
    client = _jira(db, p.project_id)
    db.commit()
    return {"items": [{"id": x.id, "key": x.key, "name": x.name} for x in _ask(client.projects())]}


@router.get("/integrations/jira/projects/{key}/issue-types")
def jira_issue_types(key: str, p: Principal = Depends(current), db: Session = Depends(get_db)) -> JiraChoiceList:
    client = _jira(db, p.project_id)
    db.commit()
    return {"items": [{"id": x.id, "name": x.name} for x in _ask(client.issue_types(key))]}


@router.get("/integrations/jira/projects/{key}/boards")
def jira_boards(key: str, p: Principal = Depends(current), db: Session = Depends(get_db)) -> JiraChoiceList:
    client = _jira(db, p.project_id)
    db.commit()
    return {"items": [{"id": x.id, "name": x.name} for x in _ask(client.boards(key))]}


# an agent's repository


def _repository_view(row: Optional[AgentRepository]) -> AgentRepositoryView:
    if row is None:
        return {"configured": False, "source": RepoSourceKind.GITHUB, "repository": "", "branch": "", "path": "", "send_code": False}
    return {"configured": True, "source": row.source, "repository": row.repository, "branch": row.branch, "path": row.path, "send_code": row.send_code}


@router.get("/agents/{agent_id}/repository")
def agent_repository(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AgentRepositoryView:
    owned(db, Agent, agent_id, p)
    return _repository_view(db.get(AgentRepository, agent_id))


def _folder(path: str) -> str:
    """The part of the repository to read, as a relative path; "" is all of it."""
    path = path.strip().strip("/")
    if path and (any(part in ("", ".", "..") for part in path.split("/")) or "\\" in path or not path.isprintable() or PurePosixPath(path).is_absolute()):
        raise HTTPException(422, "path: give a folder inside the repository, such as src/agent")
    return path


@router.put("/agents/{agent_id}/repository")
def save_repository(agent_id: int, body: RepositoryIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AgentRepositoryView:
    owned(db, Agent, agent_id, p)
    repository, branch = body.repository.strip(), body.branch.strip()
    if body.source == RepoSourceKind.GITHUB:
        if not github.REPOSITORY.fullmatch(repository):
            raise HTTPException(422, "repository: write it as owner/repo")
        if not github.REF.fullmatch(f"heads/{branch}"):
            raise HTTPException(422, "branch: pick the branch to read")
    else:
        if repository not in _local_names(p.project_id):
            raise HTTPException(422, "repository: pick one of the repositories on this server")
        if body.path.strip().startswith("/"):  # _folder would read it as a folder inside the repository
            raise HTTPException(422, "path: give a folder inside the repository, such as src/agent")
        branch = ""
    row = db.get(AgentRepository, agent_id)
    if row is None:
        row = AgentRepository(agent_id=agent_id, project_id=p.project_id)
        db.add(row)
    row.source, row.repository, row.branch, row.path, row.send_code = body.source, repository, branch, _folder(body.path), body.send_code
    db.commit()
    return _repository_view(row)


@router.delete("/agents/{agent_id}/repository")
def delete_repository(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    owned(db, Agent, agent_id, p)
    db.execute(delete(AgentRepository).where(AgentRepository.agent_id == agent_id))
    db.commit()
    return {"ok": True}


# a root cause's ticket


def _root_cause(db: Session, agent_id: int, issue_id: int, p: Principal) -> tuple[Agent, Issue]:
    agent = owned(db, Agent, agent_id, p)
    issue = db.get(Issue, issue_id)
    if issue is None or issue.agent_id != agent.id or issue.project_id != p.project_id:
        raise HTTPException(404, "Root cause not found")
    return agent, issue


def _link_row(link: TrackerLink) -> TicketLinkRow:
    return {"key": link.external_key, "url": link.url, "state": link.state.value, "project_key": link.project_key,
            "issue_type_id": link.issue_type_id, "board_id": link.board_id, "created_by": link.created_by, "created_at": link.created_at.isoformat()}


@router.get("/agents/{agent_id}/issues/{issue_id}/ticket")
def issue_ticket(agent_id: int, issue_id: int, preview: bool = True, p: Principal = Depends(current), db: Session = Depends(get_db)) -> TicketView:
    """The root cause's ticket, and what a new one would say. `preview=false` leaves the second out, which costs masking."""
    agent, issue = _root_cause(db, agent_id, issue_id, p)
    link = tickets.link_of(db, issue)
    why = tickets.blocked(issue)
    shown: Optional[TicketPreview] = None
    if preview and not why and (link is None or link.external_key is None):
        ticket = tickets.ticket_of(db, agent, issue)
        shown = {"title": ticket.title, "description": wiki.description(ticket, markup=False), "marker": ticket.marker}
    return {"connected": _saved(db, p.project_id, "jira") is not None, "blocked": why,
            "ticket": _link_row(link) if link else None, "preview": shown}


@router.post("/agents/{agent_id}/issues/{issue_id}/ticket")
def file_ticket(agent_id: int, issue_id: int, body: TicketIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> TicketFiled:
    agent, issue = _root_cause(db, agent_id, issue_id, p)
    client = _jira(db, p.project_id)
    try:
        link, warning = tickets.file(db, agent, issue, client, body.project_key, body.issue_type_id, body.board_id or None,
                                     prompt_versions.who(p) or "a person")
    except JiraError as exc:
        raise HTTPException(424, str(exc)) from None
    return {"ticket": _link_row(link), "warning": warning}


@router.get("/agents/{agent_id}/issues/{issue_id}/ticket/export", response_class=Response, responses={200: {"content": {"text/markdown": {}}}})
def export_ticket(agent_id: int, issue_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Response:
    """The ticket as a masked Markdown file, for a team without Jira."""
    agent, issue = _root_cause(db, agent_id, issue_id, p)
    found = trackers.export(tickets.ticket_of(db, agent, issue))
    return Response(found.content, media_type="text/markdown", headers={"Content-Disposition": f'attachment; filename="{found.name}"'})
