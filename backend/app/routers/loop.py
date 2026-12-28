# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The fix loop: failing calls become issues, issues become a patched draft, the draft is replayed and tested
in UAT, a passing draft is released, and live conversations decide whether the issue closes or comes back."""
from __future__ import annotations

import logging
import re
from typing import Any, Optional, TypedDict

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from ..services import scores as score_store
from .. import fixer, intake_mask, issue_merge, loop_ledger, loop_stages, platform_ids, prompt_versions, root_cause, stack
from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current, owned
from ..models import (
    Agent,
    AgentVersion,
    Credential,
    Issue,
    IssueRow,
    Project,
    utcnow,
)
from .calls_read import CallBrief, list_calls
from ..enums import Cause, IssueStatus, SorCategory, VersionSource, VersionStatus
from ..services import loop_jobs, releases
from ..services import sor_ledger


log = logging.getLogger(__name__)


router = APIRouter(route_class=DeclaredRoute)


class LoopDataIssue(IssueRow, loop_stages.Placed):
    """An issue and where it sits in the loop."""


class LoopCounts(TypedDict):
    failing: int
    issues: int  # open issues only


class LoopJobs(TypedDict):
    diagnose: Optional[loop_jobs.LoopJob]
    fix: Optional[loop_jobs.LoopJob]
    root_cause: Optional[loop_jobs.LoopJob]


class LoopData(TypedDict):
    agent_id: int
    versions: list[loop_jobs.AgentVersionOut]
    issues: list[LoopDataIssue]
    failing: list[CallBrief]  # the agent's failing conversations, as GET /calls lists them
    counts: LoopCounts
    stages: list[loop_stages.LoopStage]
    closed: int
    escalated: list[loop_stages.EscalatedIssue]
    reopened: int
    verify_min: int
    voice: bool
    no_uat: str
    uat_agent: str
    auto: Optional[loop_jobs.AutoState]
    auto_on: bool
    root_cause_on: bool
    causes: list[root_cause.CauseInfo]
    root_cause_reviews: root_cause.ReviewCounts
    jobs: LoopJobs
    prompt_drift: bool
    publish_block: str


class LoopMerged(LoopData):
    merged: int  # open issues folded into another


class LoopFixed(LoopData):
    version: Optional[loop_jobs.AgentVersionOut]  # the new draft; null while the job runs


class ModelCalls(TypedDict):
    min: int
    max: int


class DiagnoseEstimate(TypedDict):
    conversations: int
    failing: int
    batch: int
    model_calls: ModelCalls
    auto: bool
    root_cause: bool  # each issue found or updated then costs up to root_cause.CONVERSATIONS model calls more


class AutoRun(TypedDict):
    started: bool
    auto: Optional[loop_jobs.AutoState]


class Deployed(loop_jobs.VersionAnswer):
    versions: list[loop_jobs.AgentVersionOut]
    pushed: bool
    reopened: list[int]  # the issues a rollback put back to open
    platform_check: str


class LoopSettingsIn(BaseModel):
    """The switches to change; one left out stays as it is."""

    auto: Optional[bool] = Field(default=None, strict=True)
    root_cause: Optional[bool] = Field(default=None, strict=True)

    @model_validator(mode="after")
    def _something(self) -> "LoopSettingsIn":
        if self.auto is None and self.root_cause is None:
            raise ValueError("Give auto or root_cause, true or false")
        return self


@router.get("/loop/settings")
def get_loop_settings(p: Principal = Depends(current), db: Session = Depends(get_db)) -> loop_jobs.LoopSettings:
    return loop_jobs._auto_settings(db.get(Project, p.project_id))  # pyright: ignore[reportArgumentType]


@router.patch("/loop/settings")
def patch_loop_settings(body: LoopSettingsIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> loop_jobs.LoopSettings:
    """Switch the automatic chain, or the root cause analysis after Find issues, on or off for the whole project. Every
    step stays available by hand either way, and release is always a person's decision."""
    project = db.get_one(Project, p.project_id, with_for_update=True, populate_existing=True)  # written back whole
    chosen = {"loop_auto": body.auto, "loop_root_cause": body.root_cause}
    project.settings = {**(project.settings or {}), **{k: v for k, v in chosen.items() if v is not None}}
    flag_modified(project, "settings")
    db.commit()
    return loop_jobs._auto_settings(project)  # pyright: ignore[reportArgumentType]


def publish_block(db: Session, agent: Agent) -> str:
    """Why "Publish to <platform>" cannot work for this agent, or "" when it can: only Vapi and ElevenLabs agents, with a
    well-formed id and a key for the platform. Read without decrypting anything or calling the platform."""
    if agent.provider not in ("vapi", "elevenlabs"):
        return "Only Vapi and ElevenLabs agents can be published automatically. Copy the prompt instead."
    key = platform_ids.ID_KEY[agent.provider]
    value = (agent.provider_config or {}).get(key)
    if not value:
        return f"This agent has no {platform_ids.ID_LABEL[agent.provider]}, so there is nothing to publish to. Add it under Setup to publish from here."
    problem = platform_ids.format_error(agent.provider, value)
    if problem:
        return f"{problem} Correct it under Setup to publish from here."
    q = select(Credential.id).where(Credential.project_id == agent.project_id)
    q = q.where(Credential.id == agent.credential_id) if agent.credential_id else q.where(Credential.provider == agent.provider)
    if db.scalars(q.limit(1)).first() is None:
        return f"No {platform_ids.PLATFORM[agent.provider]} credential. Add one under Settings → Credentials to publish from here."
    return ""


def _moved_on(agent_id: int, p: Principal, db: Session) -> LoopData:
    """What an action on the loop answers: the loop, after moving on what live conversations have closed or reopened."""
    if loop_stages.advance(db, owned(db, Agent, agent_id, p).id):
        db.commit()
    return get_loop(agent_id, p, db)


@router.get("/agents/{agent_id}/loop")
def get_loop(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> LoopData:
    """Reads only, since viewers open it too: scoring, the periodic sweep (loop_stages.sweep) and the actions here move
    issues on, and a job cut off long ago is shown as failed without being saved so (_job_now)."""
    agent = owned(db, Agent, agent_id, p)
    db.expire_all()  # read jobs as they are now, not as they were when this request began
    issues = db.scalars(select(Issue).where(Issue.agent_id == agent.id).order_by(Issue.id)).all()
    failing = list_calls(agent_id=agent.id, success="false", limit=50, environment="production", from_=None, days=None, p=p, db=db)
    assert isinstance(failing, list)  # not paged: the list, not a page of it
    versions = loop_jobs._versions(db, agent)
    summary = loop_stages.summarize(db, list(issues), list(versions), [c["id"] for c in failing])
    cfg = agent.provider_config or {}
    return {
        "agent_id": agent.id,
        "versions": [loop_jobs._version_now(agent, v) for v in versions],
        "issues": [{**i.as_dict(), **summary["placed"][i.id]} for i in issues],
        "failing": failing,
        # the badge and the header count what you can act on: open issues only
        "counts": {"failing": len(failing), "issues": sum(1 for i in issues if i.status == IssueStatus.OPEN)},
        "stages": summary["stages"],
        "closed": summary["closed"],
        # set aside for a person: they count against the fix rate and are never closed by the loop
        "escalated": [loop_stages.escalated_out(i, list(versions)) for i in issues if i.status == IssueStatus.ESCALATED],
        "reopened": summary["reopened"],
        "verify_min": summary["verify_min"],
        # voice: the agent can be phoned, so UAT and the production checks are real calls
        "voice": agent.provider == "elevenlabs" and bool(cfg.get("agent_id")),
        # the platform's name when the loop cannot place UAT calls on it, else ""
        "no_uat": platform_ids.no_uat(agent.provider, cfg),
        "uat_agent": (cfg.get("uat") or {}).get("agent_id") or "",
        # the automatic chain (fix, replay, UAT) for this agent: what it is doing or where it stopped
        "auto": loop_jobs._auto_now(agent, list(versions)),
        # whether a new root cause goes on to the chain by itself: the project's setting
        "auto_on": loop_jobs.auto_on(db.get(Project, agent.project_id)),
        # whether Find issues goes on to a root cause analysis, the causes it may name, and how often people agreed with it
        "root_cause_on": loop_jobs.root_cause_on(db.get(Project, agent.project_id)),
        "causes": root_cause.CAUSES,
        "root_cause_reviews": root_cause.review_counts(issues),
        # Find issues, Draft fix and root cause analysis as background jobs; a replay's job is on its draft (test.replay)
        "jobs": {"diagnose": loop_jobs._job_out(agent, "diagnose"), "fix": loop_jobs._job_out(agent, "fix"), "root_cause": loop_jobs._job_out(agent, "root_cause")},
        # the agent's prompt is not its live version's: changed before every change was versioned
        "prompt_drift": prompt_versions.drifted(agent, list(versions)),
        # why Publish to the platform cannot work ("" when it can): the page disables it and says why
        "publish_block": publish_block(db, agent),
    }


class DiagnoseIn(BaseModel):
    call_ids: Optional[list[int]] = Field(default=None, max_length=50)
    # read at most this many of the failing conversations, the backlog first then the newest; None: a full batch
    limit: Optional[int] = Field(default=None, ge=1, le=loop_jobs.DIAGNOSE_BATCH)
    # read only the failing conversations no issue cites and diagnosis has not read, never a batch filled up with the others
    only_new: bool = False


@router.get("/agents/{agent_id}/loop/diagnose/estimate")
def diagnose_estimate(agent_id: int, limit: Optional[int] = Query(default=None, ge=1, le=loop_jobs.DIAGNOSE_BATCH), only_new: bool = Query(default=False),
                      p: Principal = Depends(current), db: Session = Depends(get_db)) -> DiagnoseEstimate:
    """What one Find issues press would read and roughly what it costs, before anything is spent: the failing
    conversations it picks (the same pick as the run), at most one diagnosis model call each (none for a conversation
    whose failures are already explained by a released fix), plus at most one call grouping the findings with the open
    root causes. `auto`: a new root cause then goes on to a fix, a replay and UAT by itself, which costs more."""
    agent = owned(db, Agent, agent_id, p)
    picked = loop_jobs._diagnose_calls(db, agent, p.project_id, None, limit, only_new)
    failing = int(db.scalar(select(func.count()).select_from(loop_jobs._failing_query(p.project_id, agent).subquery())) or 0)
    n = len(picked)
    return {
        "conversations": n,
        "failing": failing,
        "batch": loop_jobs.DIAGNOSE_BATCH,
        "model_calls": {"min": 0, "max": n + 1 if n else 0},
        "auto": loop_jobs.auto_on(db.get(Project, p.project_id)),
        "root_cause": loop_jobs.root_cause_on(db.get(Project, p.project_id)),
    }


@router.post("/agents/{agent_id}/loop/diagnose")
async def diagnose(agent_id: int, body: DiagnoseIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> LoopData:
    """Find issues in the failing conversations, as a background job: the answer is the loop with the job
    running, and the page polls GET /loop until it is done."""
    agent = owned(db, Agent, agent_id, p)
    loop_jobs._llm(db, p)  # no model configured: say so now, not in the job
    if not loop_jobs._diagnose_calls(db, agent, p.project_id, body.call_ids, body.limit, body.only_new):
        raise HTTPException(404, "No failing conversations to diagnose")
    # a note's conversation that arrives while Find issues runs waits for it instead of being turned away
    if loop_jobs._start_job(db, agent, "diagnose", queue=body.call_ids):
        await loop_jobs._launch(lambda reraise: loop_jobs.run_diagnose(agent.id, p.project_id, body.call_ids, reraise, body.limit, body.only_new), agent.id, "diagnose",
                                call_ids=[*body.call_ids] if body.call_ids is not None else None, limit=body.limit, only_new=body.only_new)
    db.expire_all()
    return await run_in_threadpool(_moved_on, agent_id, p, db)  # advance() off the event loop


@router.post("/agents/{agent_id}/issues/{issue_id}/root-cause")
async def analyse_root_cause(agent_id: int, issue_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> LoopData:
    """Analyse why this issue happens, as a background job: the answer is the loop with the job running. While another
    issue of the agent is being analysed, this one waits its turn."""
    agent = owned(db, Agent, agent_id, p)
    issue = _issue(db, agent, issue_id)
    loop_jobs._llm(db, p)  # no model configured: say so now, not in the job
    if not root_cause.newest(db, issue):
        raise HTTPException(409, "None of this issue's conversations exist any more, so there is nothing to analyse")
    if loop_jobs._being_analysed(db, agent, issue.id):
        raise HTTPException(409, loop_jobs.BUSY["root_cause"])
    if loop_jobs._start_job(db, agent, "root_cause", queue=[issue_id]):
        await loop_jobs._launch(lambda reraise: loop_jobs.run_root_cause(agent_id, p.project_id, [issue_id], reraise), agent_id, "root_cause", issue_ids=[issue_id])
    db.expire_all()
    return await run_in_threadpool(_moved_on, agent_id, p, db)  # advance() off the event loop


class RootCauseReviewIn(BaseModel):
    correct: bool = Field(strict=True)
    actual_cause: Optional[Cause] = None  # when it was wrong, and the person knows


@router.post("/agents/{agent_id}/issues/{issue_id}/root-cause/review")
def review_root_cause(agent_id: int, issue_id: int, body: RootCauseReviewIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> LoopData:
    """A person says whether the analysis named the right cause. Reviewing the same analysis again replaces the review."""
    agent = owned(db, Agent, agent_id, p)
    _issue(db, agent, issue_id)
    if loop_jobs._being_analysed(db, agent, issue_id):
        raise HTTPException(409, loop_jobs.BUSY["root_cause"])
    issue = root_cause.locked(db, issue_id)
    if issue is None or issue.root_cause is None or all(r["error"] for r in issue.root_cause["results"]):
        raise HTTPException(409, "This issue has no root cause analysis to review")
    if body.actual_cause is not None and body.correct != (body.actual_cause == issue.root_cause["cause"]):
        raise HTTPException(422, "The cause given does not fit the verdict: a wrong analysis needs a different cause, a right one the same")
    root_cause.review(db, issue, body.correct, None if body.correct else body.actual_cause, prompt_versions.who(p) or "a person")
    db.commit()
    return _moved_on(agent_id, p, db)


@router.post("/agents/{agent_id}/loop/auto")
async def run_auto(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AutoRun:
    """Run the chain now for this agent's open root causes that have no draft."""
    agent = owned(db, Agent, agent_id, p)
    started = loop_jobs.start_auto(agent.id, p.project_id)
    db.refresh(agent)
    return {"started": started, "auto": loop_jobs.auto_of(agent)}


@router.post("/agents/{agent_id}/loop/consolidate")
async def consolidate(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> LoopMerged:
    """Merge open issues that share one root cause. Fixed, closed and escalated issues are left alone."""
    agent = owned(db, Agent, agent_id, p)
    try:
        llm = stack.judge_llm(db, p.project)
    except stack.MissingCredential:
        llm = None  # no model: merge by the same cause slug or the same title
    merged = await issue_merge.consolidate(db, agent, llm)
    db.commit()
    return {**await run_in_threadpool(_moved_on, agent_id, p, db), "merged": merged}


@router.post("/agents/{agent_id}/loop/fix")
async def fix(agent_id: int, body: loop_jobs.FixIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> LoopFixed | JSONResponse:
    """Draft a fix, as a background job. The answer is the loop with the job running and `version` null; the
    page polls GET /loop. (Run inline, as the tests do, `version` is the new draft, and a fix whose every edit was set
    aside is a 422 carrying them.)"""
    agent = owned(db, Agent, agent_id, p)
    platform_ids.require_prompt(agent)
    issues = loop_jobs._fix_issues(db, agent, body)
    loop_jobs._llm(db, p)
    by = prompt_versions.who(p)
    issue_ids = [i.id for i in issues] if body.fresh else body.issue_ids
    loop_jobs._start_job(db, agent, "fix", by=by, ids=[*issue_ids])
    try:
        number = await loop_jobs._launch(lambda reraise: loop_jobs.run_fix(agent.id, p.project_id, issue_ids, body.base_version, reraise, by, body.fresh), agent.id, "fix",
                                         issue_ids=[*issue_ids], base_version=body.base_version, fresh=body.fresh)
    except loop_jobs.NothingApplied as exc:  # the set-aside edits go back with the 422, so they can be read
        return JSONResponse(status_code=422, content={"detail": exc.detail, "set_aside": exc.set_aside})
    db.expire_all()
    version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent.id, AgentVersion.number == number)).first() if number else None
    await run_in_threadpool(_record_fix, db, p, agent, "loop.fix_draft",
                            f"Drafted fix version {number} for agent '{agent.name}'" if number else f"Asked for a fix draft for agent '{agent.name}'",
                            {"version": number, "issue_ids": [*issue_ids]})
    return {**await run_in_threadpool(_moved_on, agent_id, p, db), "version": loop_jobs._version_out(version) if version is not None else None}


def _record_fix(db: Session, p: Principal, agent: Agent, action: str, summary: str, after: dict[str, Any]) -> None:
    """For work that has committed already: a ledger failure must not report it as failed."""
    sor_ledger.record_safe(db, project_id=p.project_id, actor=sor_ledger.actor_of(p), action=action, category=SorCategory.GOVERNANCE,
                           entity_type="agent", entity_id=agent.id, entity_name=agent.name, summary=summary, after=after,
                           client_ip=p.client_ip, request_id=p.request_id)
    db.commit()


def _two_sentences(text: str) -> str:
    text = " ".join((text or "").split())
    parts = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(parts[:2])[:400].strip()


def _default_reason(db: Session, issue: Issue, draft: Optional[AgentVersion], versions: list[AgentVersion]) -> str:
    """What the judge said on the latest failed UAT call for this issue on the draft, else its replay result."""
    if draft is not None and issue.id in (draft.issue_ids or []):
        uat = loop_stages.uat_of(draft)
        row = loop_stages.row_for(uat.get("rows"), issue.id)
        if row and row.get("failing") and issue.metric_id:
            score = next(iter(score_store.rows(db, call_ids=row["failing"], metric_id=issue.metric_id, passed=False, newest_first=True)), None)
            if score is not None and (score.explanation or "").strip():
                return _two_sentences(score.explanation)
    # else the newest replay that failed it
    for v in sorted((v for v in versions if v.source == VersionSource.FIX and issue.id in (v.issue_ids or [])), key=lambda v: v.number, reverse=True):
        row = loop_stages.row_for((v.test or {}).get("rows"), issue.id)
        if row and (row.get("passed") or 0) < (row.get("total") or 0):
            return f"Still failed {loop_ledger.check_name(issue.metric_name) or 'its check'} on replay of v{v.number}: {row.get('passed') or 0} of {row.get('total')} conversations passed."
    return loop_stages.ESCALATED_DEFAULT


class EscalateIn(BaseModel):
    reason: Optional[str] = Field(default=None, max_length=2000)


def _issue(db: Session, agent: Agent, issue_id: int) -> Issue:
    issue = db.scalars(select(Issue).where(Issue.id == issue_id, Issue.agent_id == agent.id)).first()
    if issue is None:
        raise HTTPException(404, f"Issue {issue_id} not found")
    return issue


@router.post("/agents/{agent_id}/issues/{issue_id}/escalate")
def escalate(agent_id: int, issue_id: int, body: EscalateIn = EscalateIn(), p: Principal = Depends(current), db: Session = Depends(get_db)) -> LoopData:
    """Hand an open issue to a person. If the current draft carries it, the next draft is the same fix without it,
    so the rest can be replayed, tested in UAT and released. No model is asked."""
    agent = owned(db, Agent, agent_id, p)
    issue = _issue(db, agent, issue_id)
    if issue.status != IssueStatus.OPEN:
        raise HTTPException(409, "Only an open issue can be handed to a person")
    versions = list(loop_jobs._versions(db, agent))
    draft = loop_stages.current_draft(versions)
    if draft is not None and issue.id not in (draft.issue_ids or []):
        draft = None
    if draft is not None and loop_stages.uat_of(draft).get("status") == "running":
        raise HTTPException(409, "UAT is running on this draft. Wait for it to finish.")
    reason = (body.reason or "").strip() or _default_reason(db, issue, draft, versions)
    if draft is not None:
        # the same machinery a revision uses: the other issues and their changes travel on, on the draft's own base
        kept = db.scalars(select(Issue).where(Issue.id.in_([i for i in draft.issue_ids or [] if i != issue.id]), Issue.agent_id == agent.id, Issue.status == IssueStatus.OPEN)).all()
        kept_ids = {i.id for i in kept}
        if kept:
            root = loop_stages.built_on(versions, draft)
            # a change that edited a line the removed change wrote no longer applies: set aside, with a note
            root_prompt = loop_jobs._base_prompt(versions, draft) or ""
            prompt, hunks, aside = fixer.rebuild(root_prompt, [h for h in draft.hunks or [] if h.get("issue_id") in kept_ids])
            rebuilt = loop_jobs._new_draft(db, p, agent, versions, list(kept), hunks, prompt, draft.rationale or "",
                                 note=f"Fix for {', '.join('#%d' % i.id for i in kept)} (v{draft.number} without #{issue.id}, handed to a person)",
                                 first_message=root.first_message if root else None, base_prompt=root_prompt)
            rebuilt.set_aside = aside
    issue.status = IssueStatus.ESCALATED
    issue.escalated_reason = intake_mask.mask_text(p.project_id, reason)
    issue.escalated_at = utcnow()
    issue.escalated_version = draft.number if draft is not None else None
    issue.escalated_by = prompt_versions.who(p) or None
    db.commit()
    return _moved_on(agent_id, p, db)


@router.post("/agents/{agent_id}/issues/{issue_id}/reopen")
def reopen(agent_id: int, issue_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> LoopData:
    """Put an issue handed to a person back in the loop, as an open issue with no fix. A resolved issue can be put back
    too ("Reopen"), recording who and when.

    A draft that still carries it (one made before it was handed over, now behind the live version) would hold it:
    the page would show that old fix, and nothing would draft a new one on the current prompt. It leaves
    those drafts; what their replays and UAT showed still counts as an attempt."""
    agent = owned(db, Agent, agent_id, p)
    issue = _issue(db, agent, issue_id)
    if issue.status == IssueStatus.RESOLVED:
        # a person marked it resolved and now takes that back: open again, with who and when (not counted as returning);
        # the same clean-up as Try again follows, so no old draft holds it
        issue.resolved_at, issue.resolved_by, issue.resolved_note = None, None, None
        issue.reopened_manually_at, issue.reopened_manually_by = utcnow(), prompt_versions.who(p) or "a person"
    elif issue.status != IssueStatus.ESCALATED:
        raise HTTPException(409, "Only an issue with a person, or one marked resolved, can be put back in the loop")
    for v in loop_jobs._versions(db, agent):
        if v.source == VersionSource.FIX and v.status == VersionStatus.DRAFT and issue.id in (v.issue_ids or []):
            v.issue_ids = [i for i in v.issue_ids if i != issue.id]  # JSON column: reassign, never mutate in place
            loop_stages.refresh_note(v)  # "Fix for #169, #167, #168" no longer names #168
            if not v.issue_ids:
                # nothing left for it to fix, yet its prompt still holds this issue's change: set aside, never releasable
                v.status = VersionStatus.SET_ASIDE  # its own status: never "retired", which means it was live once
                v.note = (f"{v.note} · set aside: its issues left it" if v.note else "Set aside: its issues left it")[:300]
    issue.status = IssueStatus.OPEN
    issue.escalated_reason = None
    issue.escalated_at = None
    issue.escalated_version = None
    issue.escalated_by = None
    db.commit()
    return _moved_on(agent_id, p, db)


class ResolveIn(BaseModel):
    note: Optional[str] = Field(default=None, max_length=2000)


@router.post("/agents/{agent_id}/issues/{issue_id}/resolve")
def resolve(agent_id: int, issue_id: int, body: ResolveIn = ResolveIn(), p: Principal = Depends(current), db: Session = Depends(get_db)) -> LoopData:
    """A person resolved an issue they had been handed (a tool, a platform setting, a process change): it closes, with
    who, when and their note. It is not a permanent test, since no prompt fix was confirmed; if the same cause
    fails again on a later conversation, diagnosis opens it again as returning."""
    agent = owned(db, Agent, agent_id, p)
    issue = _issue(db, agent, issue_id)
    if issue.status != IssueStatus.ESCALATED:
        raise HTTPException(409, "Only an issue with a person can be marked resolved")
    issue.status = IssueStatus.RESOLVED
    issue.resolved_at = utcnow()
    issue.resolved_by = prompt_versions.who(p) or "a person"
    issue.resolved_note = intake_mask.mask_text(p.project_id, (body.note or "").strip()) or None
    db.commit()
    return _moved_on(agent_id, p, db)


@router.post("/agents/{agent_id}/versions/{number}/test")
async def test_version(agent_id: int, number: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> loop_jobs.VersionAnswer:
    """Replay a draft, as a background job: the answer is the draft with `test.replay` running."""
    agent = owned(db, Agent, agent_id, p)
    version = loop_jobs._replayable(db, agent, number)
    loop_jobs._llm(db, p)
    db.refresh(version, with_for_update={"key_share": True})
    if loop_jobs._job_running(db, agent, "replay", version):
        db.rollback()
        raise HTTPException(409, loop_jobs.BUSY["replay"])
    # a new replay voids the earlier scorecard and UAT run: only the frozen conversations stay
    frozen = {k: v for k, v in (version.test or {}).items() if k in ("call_ids", "control_ids", "locked_ids")}
    version.test = {**frozen, "replay": {"status": "running", "started_at": utcnow().isoformat()}}
    db.commit()
    await loop_jobs._launch(lambda reraise: loop_jobs.run_replay(agent.id, p.project_id, number, reraise), agent.id, "replay", number)
    db.expire_all()
    return {"version": loop_jobs._version_out(loop_jobs._replayable(db, agent, number))}


class DeployIn(BaseModel):
    push: bool = False
    # publish even though the platform's prompt was edited there since it was last synced or published
    overwrite: bool = False
    # release a fix that nothing tested on the agent's platform (uat_status "untested")
    accept_untested: bool = False
    # the press was made on a draft: refuse when it is no longer one (released, retired or set aside since the page was read), so a
    # question left open on a screen cannot roll the prompt back. A rollback of an older version leaves this off
    draft_only: bool = False


@router.post("/agents/{agent_id}/versions/{number}/deploy")
async def deploy(agent_id: int, number: int, body: DeployIn = DeployIn(), p: Principal = Depends(current), db: Session = Depends(get_db)) -> Deployed:
    """Make a version current; with push, also write its prompt to Vapi or ElevenLabs first."""
    agent = owned(db, Agent, agent_id, p)
    if body.push:
        platform_ids.require_hosted(agent, "publish")
    version = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent.id, AgentVersion.number == number)).first()
    if version is None:
        raise HTTPException(404, f"Version {number} not found")
    if body.draft_only and version.status != VersionStatus.DRAFT:
        raise HTTPException(409, f"Version {number} is no longer a draft: it was released or set aside since this page was read. Reload to see how it stands.")
    if version.status == VersionStatus.SET_ASIDE or (version.source == VersionSource.FIX and version.status == VersionStatus.DRAFT and not version.issue_ids):
        # a loop draft whose issues all left it (handed to a person, tried again): it fixes nothing on record
        raise HTTPException(409, "This fix carries no open issue any more, so it cannot be released. Draft a new fix instead.")
    if version.source == VersionSource.FIX and not loop_jobs._version_out(version)["green"]:
        missed = sum(len(v) for v in loop_stages.unreplayed(db, version).values())
        if missed:
            raise HTTPException(409, f"This version was not replayed on {missed} conversation{'s' if missed != 1 else ''} its issues cite now. Replay it first.")
        raise HTTPException(409, "An issue or a control call is still failing on this version")
    untested = version.source == VersionSource.FIX and version.status == VersionStatus.DRAFT and loop_stages.uat_untested(version)
    if untested and not body.accept_untested:
        name = platform_ids.no_uat(agent.provider, agent.provider_config) or "the agent's platform"
        raise HTTPException(409, f"This version passed a text replay but was not tested on {name}. Try it there yourself, then confirm the release (accept_untested).")
    if version.source == VersionSource.FIX and version.status == VersionStatus.DRAFT and not untested and not loop_stages.uat_passed(version):
        raise HTTPException(409, "This version has not passed UAT. Run UAT before releasing it to production.")
    if loop_jobs._stale(version):
        live = prompt_versions.live_of(loop_jobs._versions(db, agent))
        raise HTTPException(409, f"This draft was made on an older prompt; the agent's prompt has changed since{f' (v{live.number})' if live else ''}. "
                                 "Releasing it would undo that change. Revise the fix to rebuild it on the current prompt.")
    # did someone edit the prompt on the platform since we last synced from it or published to it? Only that warns; a
    # local edit not yet published is what publishing is for
    platform_check = ""
    if body.push and not body.overwrite and agent.provider in ("vapi", "elevenlabs"):
        remote = await releases.platform_prompt(db, agent)
        label = "Vapi" if agent.provider == "vapi" else "ElevenLabs"
        if remote is None:
            platform_check = f"The prompt on {label} could not be read, so whether it was edited there was not checked."
        elif releases.ours(db, agent, remote):
            # a prompt this app made (e.g. a release copied and pasted by hand): not an edit made there; remember it
            agent.platform_prompt = remote
        elif agent.platform_prompt is None:
            platform_check = f"Nothing was synced from or published to {label} before, so whether it was edited there could not be checked."
        elif not prompt_versions.same(remote, agent.platform_prompt):
            raise HTTPException(412, f"The prompt was edited on {label} since it was last synced or published here, and publishing would overwrite "
                                     f"that edit. Sync from {label} first to keep it as a version, or publish anyway.")
    by = prompt_versions.who(p)
    released = {"version": number, "pushed": body.push, "accept_untested": body.accept_untested}
    summary = f"Released version {number} of agent '{agent.name}'"
    if body.push:  # publish commits by itself
        current, reopened = await releases.publish(db, agent, version, by, untested)
        await run_in_threadpool(_record_fix, db, p, agent, "loop.fix_release", summary, released)
    else:
        current, reopened = releases.release(db, agent, version, by, untested)
        sor_ledger.record(db, p, action="loop.fix_release", category=SorCategory.GOVERNANCE, entity_type="agent", entity_id=agent.id,
                          entity_name=agent.name, summary=summary, after=released)
        db.commit()
    return {
        "version": loop_jobs._version_out(current),
        "versions": [loop_jobs._version_out(v) for v in loop_jobs._versions(db, agent)],
        "pushed": body.push,
        "reopened": reopened,
        "platform_check": platform_check,
    }
