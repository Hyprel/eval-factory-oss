# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Where everything in the loop stands: detect, diagnose, fix, test in UAT, release, verify.

The loop closes in production, not at release. A released fix is watched by the same online eval that
flagged the problem, and only by that eval: enough passing live conversations close the issue. A failing one
reopens it only when diagnosis finds the same cause in it (`recheck`); a different mistake on the same eval
becomes an issue of its own and leaves the released fix alone.

Live conversations here include the loop's own check calls after a release (environment "simulation"): they
judge the fix, though no production figure counts them.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Iterable, Literal, Optional, TypedDict

from sqlalchemy import func, select
from sqlalchemy.orm import Session, object_session

from .services import conversations as conversation_store
from .services import evidence as evidence_store
from .services import scores as score_store
from . import platform_ids
from .models import Agent, AgentVersion, CallLog, Issue, Metric, Project, utcnow
from .enums import Audience, CallEnvironment, IssueKind, IssueStatus, ScoreStatus, VersionSource, VersionStatus

if TYPE_CHECKING:  # annotations only: fixer is imported inside the functions that call it
    from .fixer import FailedMetric
    from .memory import Finding

class StageDef(TypedDict):
    key: str
    label: str
    hint: str


class LoopStage(StageDef):
    count: int


# where one issue sits (issue_status), and so the stage a Placed issue names; STAGES also lists "detect", which no issue is in
IssueStage = Literal["diagnose", "fix", "uat", "release", "verify", "closed", "escalated"]


class LiveCall(TypedDict):
    id: int
    external_id: str
    passed: bool
    verdict: str  # passed | failed | unrelated | pending
    at: Optional[str]


class LiveChecks(TypedDict):
    """Verdicts of an issue's metric on live conversations since its release (live_checks)."""

    passed: int
    failed: int
    failing: list[int]
    unrelated: list[int]
    pending: list[int]
    calls: list[LiveCall]
    needed: int
    since: Optional[str]


class PlacedAlways(TypedDict):
    stage: IssueStage
    note: str


class Placed(PlacedAlways, total=False):
    """The stage one issue sits in and a line that says why (place); the rest depends on the stage. (Not NotRequired[...]:
    this module's annotations are strings, which TypedDict reads as required.)"""

    version: Optional[int]
    attempts: int
    live: LiveChecks
    check_removed: bool
    newer: int
    unreplayed: list[int]


class EscalatedIssue(TypedDict):
    """One issue set aside for a person, as the loop payload lists it."""

    id: int
    title: str
    metric_name: str
    reason: str
    at: Optional[str]
    attempts: int
    version: Optional[int]  # the draft it was taken out of
    by: Optional[str]


class StageSummary(TypedDict):
    placed: dict[int, Placed]
    stages: list[LoopStage]
    closed: int
    reopened: int
    verify_min: int


STAGES: list[StageDef] = [
    {"key": "detect", "label": "Detect", "hint": "An online eval fails on a live conversation"},
    {"key": "diagnose", "label": "Diagnose", "hint": "Root cause found, waiting for a fix"},
    {"key": "fix", "label": "Fix and replay", "hint": "Patch drafted, same conversations replayed"},
    {"key": "uat", "label": "UAT", "hint": "Replay passed, being tested on the UAT copy of the agent"},
    {"key": "release", "label": "Release", "hint": "UAT passed, waiting to go live"},
    {"key": "verify", "label": "Verify", "hint": "Live, watched by the same online eval"},
    {"key": "escalated", "label": "Needs a person", "hint": "A prompt change has not fixed it; set aside for a person"},
]
ESCALATED_DEFAULT = "Set aside for a person to look at."
log = logging.getLogger(__name__)
# conversations a recheck in this process is diagnosing right now: never settled as stale meanwhile
_IN_FLIGHT: set[int] = set()
RECHECK_LIMIT = 10  # diagnoses per press of the loop's "Diagnose waiting failures"
# passing live conversations, judged by the issue's metric, that close an issue
VERIFY_MIN = 3
# what diagnosis said about a failing live conversation, per released issue (call metadata "loop_recheck")
SAME, OTHER, UNDIAGNOSED = "same", "other", "undiagnosed"  # undiagnosed: written by an older version, read as same
# a failure still not diagnosed this long after it arrived (recheck crashed, the server restarted) counts against the issue
PENDING_STALE_MINUTES = 10
RECHECK_PARALLEL = 3
EVIDENCE_CAP = 20


def _green(version: AgentVersion) -> bool:
    test = version.test or {}
    rows, controls = test.get("rows") or [], test.get("controls") or {}
    return bool(rows) and all(r.get("passed") == r.get("total") for r in rows) and controls.get("passed") == controls.get("total")


def uat_of(version: AgentVersion) -> dict[str, Any]:
    """The draft's UAT run. A replay is not a UAT run of an agent on a platform the loop cannot phone: `untested`, also
    for a draft whose record still says the replay passed as its UAT (written by an older version)."""
    uat = (version.test or {}).get("uat") or {}
    if uat.get("mode") == "replay" and uat.get("status") == "passed" and version.source == VersionSource.FIX and version.status == VersionStatus.DRAFT:
        db = object_session(version)
        agent = db.get(Agent, version.agent_id) if db is not None else None
        if agent is not None and platform_ids.no_uat(agent.provider, agent.provider_config):
            return {**uat, "status": "untested"}
    return uat


def uat_untested(version: AgentVersion) -> bool:
    """It passed replay and nothing could test it on the agent's platform: releasing it is a person's decision."""
    return uat_of(version).get("status") == "untested"


def uat_passed(version: AgentVersion) -> bool:
    return uat_of(version).get("status") == "passed"


def release_of(issue: Issue, versions: Sequence[AgentVersion]) -> Optional[AgentVersion]:
    """The most recent released version whose fix covered this issue."""
    for v in sorted(versions, key=lambda v: v.number, reverse=True):
        if v.source == VersionSource.FIX and v.status in (VersionStatus.LIVE, VersionStatus.RETIRED) and issue.id in (v.issue_ids or []):
            return v
    return None


def current_draft(versions: list[AgentVersion]) -> Optional[AgentVersion]:
    """The newest draft from the loop, if any."""
    drafts = [v for v in versions if v.source == VersionSource.FIX and v.status == VersionStatus.DRAFT]
    return max(drafts, key=lambda v: v.number) if drafts else None


def built_on(versions: list[AgentVersion], draft: AgentVersion) -> Optional[AgentVersion]:
    """The version a draft's changes sit on: the newest earlier version that is not itself a loop draft. A revision
    carries its predecessor's changes, so a chain of drafts shares one base."""
    # a loop draft set aside unreleased (its issues left it) never was the agent's prompt either
    earlier = [v for v in versions if v.number < draft.number and not (v.source == VersionSource.FIX and v.status == VersionStatus.DRAFT) and v.status != VersionStatus.SET_ASIDE]
    return max(earlier, key=lambda v: v.number) if earlier else None


_FIX_FOR = re.compile(r"^Fix for #\d+(?:, #\d+)*")


def refresh_note(version: AgentVersion) -> None:
    """A loop draft's "Fix for #a, #b" note names the issues it carries now (an issue taken out, or merged into
    another, leaves it). The rest of the note stays; a draft left with none keeps its note."""
    if version.issue_ids and version.note and _FIX_FOR.match(version.note):
        version.note = _FIX_FOR.sub("Fix for " + ", ".join(f"#{i}" for i in version.issue_ids), version.note, count=1)[:300]


class NoteChange(TypedDict):
    agent_id: int
    number: int
    status: VersionStatus
    before: str
    after: str


class NoteRefresh(TypedDict):
    versions: int
    changes: list[NoteChange]


def refresh_all_notes(db: Session, *, dry_run: bool = False, project_id: Optional[int] = None) -> dict[int, NoteRefresh]:
    """One-off (scripts/refresh_draft_notes.py): every loop version's "Fix for #…" names the issues it carries now.
    Notes written before `refresh_note` ran on reopen and merge still name issues that left the draft.

    Drafts, set-aside drafts and released or retired fix versions alike: a version's issue_ids never change once it
    is released, so a released note that disagrees was already wrong when it went out; the label is corrected, the
    issue_ids (what the release covered, what verification counts) are not touched. A version with no issues keeps
    its note (a set-aside draft names the issues that left it). Returns {project_id: {versions, changes}}, only
    projects with a change; running it again finds nothing."""
    q = select(AgentVersion).where(AgentVersion.source == VersionSource.FIX).order_by(AgentVersion.project_id, AgentVersion.agent_id, AgentVersion.number)
    if project_id is not None:
        q = q.where(AgentVersion.project_id == project_id)
    report: dict[int, NoteRefresh] = {}
    for v in db.scalars(q).all():
        before = v.note
        refresh_note(v)
        if v.note == before:
            continue
        row = report.setdefault(v.project_id, {"versions": 0, "changes": []})
        row["versions"] += 1
        row["changes"].append({"agent_id": v.agent_id, "number": v.number, "status": v.status, "before": before, "after": v.note})
        if dry_run:
            v.note = before
    if not dry_run:
        db.flush()
    return report


def row_for(rows: Optional[list[dict[str, Any]]], issue_id: int) -> Optional[dict[str, Any]]:
    """This issue's row in a replay or UAT result."""
    return next((r for r in rows or [] if r.get("issue_id") == issue_id), None)


def unreplayed(db: Optional[Session], version: AgentVersion) -> dict[int, list[int]]:
    """Per open issue a replayed loop draft targets: the conversations the issue cites now that the replay did not cover
    (a merge folded another issue into it, or diagnosis added evidence since). While any is left the draft is not green:
    releasing it would close conversations it was never tested on. Empty for a version that is not a replayed draft.

    A replay row records the conversations it was asked to cover (`covers`); a row written before that covered the
    draft's frozen set at most. A conversation that no longer exists cannot be replayed and holds nothing back."""
    test = version.test or {}
    rows = test.get("rows") or []
    if db is None or version.source != VersionSource.FIX or version.status != VersionStatus.DRAFT or not rows or not version.issue_ids:
        return {}
    frozen = {_cid(c) for c in test.get("call_ids") or []}
    out: dict[int, list[int]] = {}
    for issue in db.scalars(select(Issue).where(Issue.id.in_(version.issue_ids), Issue.status == IssueStatus.OPEN)).all():
        row = row_for(rows, issue.id)
        covered = {_cid(c) for c in row["covers"]} if row is not None and "covers" in row else frozen
        missing = {c for c in (_cid(e.get("call_id")) for e in evidence_store.entries(issue)) if c is not None and c not in covered}
        if missing:
            out[issue.id] = sorted(missing)
    if out:
        exist = set(db.scalars(select(CallLog.id).where(CallLog.id.in_({c for ids in out.values() for c in ids}))).all())
        out = {i: kept for i, ids in out.items() if (kept := [c for c in ids if c in exist])}
    return out


def tried(issue_id: int, version: AgentVersion) -> bool:
    """Did this loop version try a fix for the issue? It carries the issue, or its replay or UAT judged it (Try again
    takes an issue out of the older drafts that carried it; what they showed still counts)."""
    if version.source != VersionSource.FIX:
        return False
    return issue_id in (version.issue_ids or []) or row_for((version.test or {}).get("rows"), issue_id) is not None \
        or row_for(uat_of(version).get("rows"), issue_id) is not None


def attempts(issue: Issue, versions: list[AgentVersion]) -> int:
    """How many fix versions tried this issue and did not fix it: its UAT row failed or was never judged, or its
    replay row failed. Derived each time, never stored."""
    n = 0
    for v in versions:
        if not tried(issue.id, v):
            continue
        uat = uat_of(v)
        uat_row = row_for(uat.get("rows"), issue.id) if uat.get("status") not in (None, "", "running") else None
        replay_row = row_for((v.test or {}).get("rows"), issue.id)
        if uat_row is not None and (not uat_row.get("total") or (uat_row.get("passed") or 0) < uat_row["total"]):
            n += 1
        elif replay_row is not None and (replay_row.get("passed") or 0) < (replay_row.get("total") or 0):
            n += 1
    return n


def escalated_out(issue: Issue, versions: list[AgentVersion]) -> EscalatedIssue:
    """One issue set aside for a person, as the loop payload lists it."""
    return {
        "id": issue.id, "title": issue.title, "metric_name": issue.metric_name, "reason": issue.escalated_reason or ESCALATED_DEFAULT,
        "at": issue.escalated_at.isoformat() if issue.escalated_at else None, "attempts": attempts(issue, versions), "version": issue.escalated_version,
        "by": issue.escalated_by,
    }


def _verdicts(meta: object) -> dict[str, dict[str, Any]]:
    return dict((meta or {}).get("loop_recheck") or {}) if isinstance(meta, dict) else {}


def live_checks(db: Session, issue: Issue, since: Optional[datetime]) -> LiveChecks:
    """Verdicts of the issue's metric on this agent's conversations that happened after the release.

    A failing conversation counts against the issue (`failing`) unless diagnosis confidently put it down to another
    cause (`unrelated`). One not diagnosed yet is `pending`, and holds the issue back from closing until it is."""
    out: LiveChecks = {"passed": 0, "failed": 0, "failing": [], "unrelated": [], "pending": [], "calls": [], "needed": VERIFY_MIN,
                       "since": since.isoformat() if since else None}
    if since is None or issue.metric_id is None:
        return out
    when = func.coalesce(CallLog.call_started_at, CallLog.created_at)
    rows = score_store.verdicts_on(
        db, issue.metric_id, when,  # a result of a metric switched off for this agent neither closes nor reopens the issue
        CallLog.agent_id == issue.agent_id,
        CallLog.environment.is_distinct_from(CallEnvironment.UAT),  # only conversations with the production agent count
        CallLog.environment.is_distinct_from(CallEnvironment.TEST),
        when > since,
    )
    failed_ids = [r[0] for r in rows if not r[3]]
    verdicts, own, elsewhere, examined = {}, set(), set(), set()
    if failed_ids:
        verdicts = {cid: _verdicts(meta).get(str(issue.id)) for cid, meta in db.execute(select(CallLog.id, CallLog.call_metadata).where(CallLog.id.in_(failed_ids))).all()}
        for other in db.scalars(select(Issue).where(Issue.agent_id == issue.agent_id)).all():
            cited = {_cid(e.get("call_id")) for e in other.evidence or []}
            (own if other.id == issue.id else elsewhere).update(cited)
        examined = _examined(db, failed_ids)
    for call_id, external_id, at, passed in rows:
        verdict = "passed"
        if passed:
            out["passed"] += 1
        else:
            said = (verdicts.get(call_id) or {}).get("verdict")
            # read by Diagnose with nothing found (examined): no other cause, so it counts against the issue
            if said in (SAME, UNDIAGNOSED) or (said is None and (call_id in own or call_id in examined)):
                verdict = "failed"
                out["failed"] += 1
                out["failing"].append(call_id)
            elif said == OTHER or call_id in elsewhere:
                verdict = "unrelated"
                out["unrelated"].append(call_id)
            else:
                verdict = "pending"
                out["pending"].append(call_id)
        out["calls"].append({"id": call_id, "external_id": external_id, "passed": bool(passed), "verdict": verdict, "at": at.isoformat() if at else None})
    return out


def _cid(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _since(issue: Issue, version: Optional[AgentVersion]) -> Optional[datetime]:
    if version is None:
        return None
    return version.released_at or issue.updated_at


def after_release(issue: Issue, versions: list[AgentVersion], call: CallLog) -> bool:
    """Did this conversation happen after the release that carried the issue's fix? True when no release is known."""
    since = _since(issue, release_of(issue, versions))
    if since is None:
        return True
    at = call.call_started_at or call.created_at
    return at is None or at > since  # pyright: ignore[reportUnnecessaryComparison]


def comes_back(issue: Issue, versions: list[AgentVersion], call: CallLog) -> bool:
    """Does this failing conversation reopen the issue? A released or closed one: when it happened after the release. One
    a person marked resolved: when it happened after that. An older conversation is evidence, not a return."""
    if issue.status in (IssueStatus.FIXED, IssueStatus.VERIFIED):
        return after_release(issue, versions, call)
    if issue.status == IssueStatus.RESOLVED:
        # only when it happened after the resolve. An import time says nothing about when a conversation happened (an
        # old one can be imported after): with no start time it is evidence, and diagnosis leaves the issue resolved
        if call.call_started_at is None:
            return False
        return issue.resolved_at is None or call.call_started_at > issue.resolved_at
    return False


def reopen_returning(issue: Issue) -> None:
    """The cause came back: open again, counted as returning."""
    issue.status, issue.reopened = IssueStatus.OPEN, (issue.reopened or 0) + 1
    issue.resolved_at, issue.resolved_by, issue.resolved_note = None, None, None


def _failed_keys(db: Session, call_ids: list[int]) -> dict[int, set[int | str]]:
    """What each conversation fails on right now: metric ids, or the slug for a score with no metric (an expert's review)."""
    out: dict[int, set] = {}
    if call_ids:
        for r in score_store.rows(db, call_ids=call_ids, passed=False, status=ScoreStatus.OK, counting=True):
            out.setdefault(r.call_log_id or 0, set()).add(r.metric_id if r.metric_id is not None else r.metric_slug)
    return out


def mark_examined(db: Session, call: CallLog) -> None:
    """Diagnosis read this failing conversation and found nothing to quote. Remember what it failed on then, so it stops
    counting as a new failure until it fails on something else."""
    keys = sorted(_failed_keys(db, [call.id]).get(call.id, set()), key=str)
    call.call_metadata = {**(call.call_metadata or {}), "loop_examined": {"at": utcnow().isoformat(), "failed": keys}}


def _examined(db: Session, call_ids: list[int]) -> set[int]:
    """Of these failing conversations, the ones diagnosis already read without finding anything, and that fail on nothing new since."""
    if not call_ids:
        return set()
    seen = {cid: set((meta or {}).get("loop_examined", {}).get("failed") or []) for cid, meta in db.execute(select(CallLog.id, CallLog.call_metadata).where(CallLog.id.in_(call_ids))).all()
            if isinstance(meta, dict) and meta.get("loop_examined")}
    now = _failed_keys(db, list(seen))
    return {cid for cid, keys in seen.items() if now.get(cid, set()) <= keys}


def _parse_at(value: object) -> Optional[datetime]:
    try:
        at = datetime.fromisoformat(str(value)) if value else None
    except ValueError:
        return None
    return at if at is None or at.tzinfo is not None else at.replace(tzinfo=timezone.utc)


def _settle_stale(db: Session, issue: Issue, pending: list[int]) -> bool:
    """Failures left undiagnosed too long count against the issue, as they did before diagnosis was asked. True when any did.

    The age is measured from when the failing result was stored (a Score again or a backfill stores a fresh one), or
    from when the conversation was linked to this agent if that is later (call_link.agent_changed: an old failure
    linked now has only just arrived), and a conversation a recheck is diagnosing right now is never settled."""
    cutoff = utcnow() - timedelta(minutes=PENDING_STALE_MINUTES)
    waiting = [c for c in pending if c not in _IN_FLIGHT]
    if not waiting:
        return False
    scored = score_store.latest_failures(db, waiting, issue.metric_id)
    for cid, meta in db.execute(select(CallLog.id, CallLog.call_metadata).where(CallLog.id.in_(list(scored)))).all() if scored else []:
        linked = _parse_at((meta or {}).get("linked_at") if isinstance(meta, dict) else None)
        if linked is not None and linked > scored[cid]:
            scored[cid] = linked
    old = [c for c in waiting if scored.get(c) is not None and scored[c] < cutoff]
    stale = db.scalars(select(CallLog).where(CallLog.id.in_(old))).all() if old else []
    for call in stale:
        verdicts = _verdicts(call.call_metadata)
        verdicts[str(issue.id)] = {"verdict": SAME, "reason": f"Not diagnosed within {PENDING_STALE_MINUTES} minutes", "causes": [], "at": utcnow().isoformat()}
        call.call_metadata = {**(call.call_metadata or {}), "loop_recheck": verdicts}
    if stale:
        db.flush()
    return bool(stale)


def advance(db: Session, agent_id: int) -> bool:
    """Move released issues on: close the ones live conversations have proven, reopen the ones that failed again.

    An issue whose eval was removed has no live verdicts, so it stays released; `place` says why.
    """
    issues = db.scalars(select(Issue).where(Issue.agent_id == agent_id, Issue.status == IssueStatus.FIXED)).all()
    if not issues:
        return False
    versions = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id)).all()
    changed = False
    for issue in issues:
        version = release_of(issue, versions)
        checks = live_checks(db, issue, _since(issue, version))
        if checks["pending"] and _settle_stale(db, issue, checks["pending"]):
            checks = live_checks(db, issue, _since(issue, version))
        if checks["failed"]:  # failed on the issue's own metric, and diagnosis found the same cause (or could not run)
            known = {e.get("call_id") for e in evidence_store.entries(issue)}
            note = f"Failed again on a live conversation after v{version.number} was released." if version else "Failed again on a live conversation."
            evidence_store.set_entries(issue, ([*evidence_store.entries(issue), *({"call_id": c, "quote": "", "span": "", "note": note} for c in checks["failing"] if c not in known)])[-20:])
            issue.status, issue.reopened = IssueStatus.OPEN, (issue.reopened or 0) + 1
            changed = True
        elif checks["passed"] >= VERIFY_MIN and not checks["pending"]:  # a failure still being diagnosed holds it back
            issue.status, issue.verified_at = IssueStatus.VERIFIED, utcnow()
            changed = True
    if changed:
        db.flush()
    return changed


SWEEP_SECONDS = 300


def sweep() -> int:
    """advance() for every agent with a released (fixed) issue, each in its own transaction: what a page view used to
    do on the side. Scoring a conversation already advances its agent; this catches what only time settles (a
    failure left undiagnosed past PENDING_STALE_MINUTES). Database only, no model calls. Returns the agents moved on."""
    from .db import session_scope

    with session_scope() as db:
        agent_ids = list(db.scalars(select(Issue.agent_id).where(Issue.status == IssueStatus.FIXED, Issue.agent_id.is_not(None)).distinct()))
    moved = 0
    for agent_id in agent_ids:
        try:
            with session_scope() as db:
                moved += bool(advance(db, agent_id))
        except Exception:  # noqa: BLE001 - one agent's failure must not stop the others; the next sweep tries again
            log.exception("loop sweep: advancing agent %s failed", agent_id)
    return moved


def _add_evidence(issue: Issue, call_id: int, finding: Mapping[str, Any]) -> None:
    evidence = [e for e in (evidence_store.entries(issue)) if _cid(e.get("call_id")) != call_id]
    evidence.append({"call_id": call_id, "quote": finding.get("quote") or "", "span": finding.get("span") or "", "note": finding.get("note") or "",
                     "metrics": list(finding.get("metric_names") or [finding.get("metric_name")])})
    evidence_store.set_entries(issue, evidence[-EVIDENCE_CAP:])


def _file_finding(db: Session, agent: Agent, versions: list[AgentVersion], call: CallLog, finding: Finding) -> bool:
    """A cause diagnosis found that is not the released issue's: the issue with that cause gets the conversation, or a
    new open issue is made for it, as the loop's Diagnose does. True when an issue was made or reopened."""
    from .issue_merge import find_issue, refill_title

    opened = False
    # the same root cause restated under another slug is the same issue
    issue = find_issue(list(db.scalars(select(Issue).where(Issue.agent_id == agent.id).order_by(Issue.id)).all()), finding["cause"], finding.get("title") or "", finding.get("metric_id"))
    if issue is None:
        issue = Issue(project_id=agent.project_id, agent_id=agent.id, title=finding.get("title") or finding["cause"], kind=finding.get("kind") or IssueKind.BUSINESS,
                      cause=finding["cause"], metric_id=finding.get("metric_id"), metric_name=finding.get("metric_name") or "", status=IssueStatus.OPEN)
        db.add(issue)
        db.flush()
        opened = True
    else:
        refill_title(issue, finding.get("title"))
        if comes_back(issue, versions, call):
            reopen_returning(issue)
            opened = True
    _add_evidence(issue, call.id, finding)
    return opened


def waiting(db: Session, agent_id: int) -> dict[int, list[Issue]]:
    """Failing live conversations released issues are waiting on (not diagnosed yet), by conversation, oldest first."""
    issues = db.scalars(select(Issue).where(Issue.agent_id == agent_id, Issue.status == IssueStatus.FIXED, Issue.metric_id.is_not(None))).all()
    if not issues:
        return {}
    versions = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id)).all()
    out: dict[int, list[Issue]] = {}
    for issue in issues:
        for cid in live_checks(db, issue, _since(issue, release_of(issue, versions)))["pending"]:
            out.setdefault(cid, []).append(issue)
    return dict(sorted(out.items()))


async def follow_up(call_ids: Iterable[int]) -> None:
    """After conversations were scored outside ingest (a metric backfill): diagnose their failures against released
    issues and move the issues on, agent by agent. Never raises."""
    from .db import session_scope

    ids = list(call_ids)
    if not ids:
        return
    with session_scope() as db:
        by_agent: dict[int, list[int]] = {}
        for cid, aid in db.execute(select(CallLog.id, CallLog.agent_id).where(CallLog.id.in_(ids), CallLog.agent_id.is_not(None))).all():
            by_agent.setdefault(aid, []).append(cid)
    for aid, mine in by_agent.items():
        try:
            await recheck(aid, call_ids=mine)
        except Exception:  # noqa: BLE001 - the issues still move on; an undiagnosed failure settles later
            log.exception("Diagnosing backfilled conversations failed for agent %s", aid)
        with session_scope() as db:
            advance(db, aid)


async def recheck(agent_id: int, call_ids: Optional[Iterable[int]] = None, limit: Optional[int] = None) -> int:
    """Diagnose the failing live conversations of released issues that have not been diagnosed yet (only `call_ids`,
    when given). The issue reopens only when a finding has its cause; other findings are filed as their own issues.
    When diagnosis finds nothing, or cannot run (no model, an error), the failure counts against the issue, as it did
    before: only a confident different cause moves it elsewhere.

    At most `limit` conversations, oldest first. Model calls use the project's judge model, as Diagnose does.
    Returns how many conversations were diagnosed."""
    from . import fixer, issue_merge, stack
    from .db import session_scope

    wanted = set(call_ids) if call_ids is not None else None
    with session_scope() as db:
        pending = {cid: mine for cid, mine in waiting(db, agent_id).items() if (wanted is None or cid in wanted) and cid not in _IN_FLIGHT}
        if limit is not None:
            pending = dict(list(pending.items())[:limit])
        if not pending:
            return 0
        agent = db.get(Agent, agent_id)
        try:
            llm = stack.judge_llm(db, db.get(Project, agent.project_id))
        except Exception:  # noqa: BLE001 - no model: the failures count against their issues
            llm = None
        causes = {i.cause: i.title for i in db.scalars(select(Issue).where(Issue.agent_id == agent_id).order_by(Issue.id)).all()}
        prompts = {m.id: (m.prompt or m.description or "") for m in db.scalars(select(Metric).where(Metric.project_id == agent.project_id)).all()}
        guidance = sme_guidance(db, agent.project_id, agent_id)
        jobs = []
        for cid, mine in pending.items():
            call = db.get(CallLog, cid)
            metric_ids = {i.metric_id for i in mine}
            failed: list[FailedMetric]
            failed = [{"metric_id": sc.metric_id, "metric_name": sc.metric_name, "explanation": sc.explanation or "", "judge_prompt": prompts.get(sc.metric_id, "")}
                      for sc in score_store.rows(db, call_ids=[cid], passed=False, status=ScoreStatus.OK, counting=True)
                      if sc.metric_id in metric_ids]
            # read outside this session by the model call
            jobs.append((SimpleNamespace(id=cid, transcript=conversation_store.mirrored(call)), failed, [i.id for i in mine]))
    sem = asyncio.Semaphore(RECHECK_PARALLEL)

    async def one(call: SimpleNamespace, failed: list[FailedMetric]) -> Optional[list[Finding]]:
        if llm is None or not failed:
            return None
        try:
            async with sem:
                return await fixer.diagnose(call, failed, llm, causes, guidance)
        except Exception:  # noqa: BLE001 - a diagnosis that fails leaves the failure counting against the issue
            return None

    ids = {ref.id for ref, _, _ in jobs}
    _IN_FLIGHT.update(ids)
    try:
        results = await asyncio.gather(*(one(c, f) for c, f, _ in jobs))
        with session_scope() as db:
            agent = db.get(Agent, agent_id)
            if agent is None:  # deleted while the diagnosis ran, its issues with it
                log.info("Agent %s was deleted while its conversations were diagnosed", agent_id)
                return len(jobs)
            versions = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent_id)).all()
            at = utcnow().isoformat()
            opened = False
            there = evidence_store.still_there(db, ids, agent_id=agent_id, metric_ids=[f["metric_id"] for _, failed, _ in jobs for f in failed if f["metric_id"]])
            for (ref, _, issue_ids), findings in zip(jobs, results):
                call = db.get(CallLog, ref.id) if ref.id in there else None
                if call is None:  # deleted while the diagnosis ran: the other conversations keep their results
                    log.info("Conversation %s was deleted while it was diagnosed", ref.id)
                    continue
                verdicts = _verdicts(call.call_metadata)
                matched = set()
                for iid in issue_ids:
                    issue = db.get(Issue, iid)
                    if issue is None or issue.status != IssueStatus.FIXED or str(iid) in verdicts:
                        continue
                    # the same root cause, restated under another slug, is the same
                    same = next((f for f in findings or [] if issue_merge.same_cause(issue, f["cause"], f.get("title") or "", f.get("metric_id"))), None)
                    if findings and not same:  # a confident, different cause: filed under that cause below, not a regression
                        verdict, reason = OTHER, "Diagnosis found another cause"
                    else:  # the same cause, or nothing that points anywhere else: the fix did not hold, as before
                        verdict = SAME
                        reason = ("Diagnosis found the same cause" if same else "Diagnosis could not run" if findings is None
                                  else "Diagnosis found no other cause")
                        _add_evidence(issue, call.id, same or {"note": f"{reason}; failed {issue.metric_name} again after the release.", "metric_name": issue.metric_name})
                        matched.add(issue.cause)
                        if same is not None:
                            matched.add(same["cause"])
                    verdicts[str(iid)] = {"verdict": verdict, "reason": reason, "causes": [f["cause"] for f in findings or []], "at": at}
                for f in findings or []:
                    if f["cause"] not in matched:
                        opened = _file_finding(db, agent, list(versions), call, f) or opened
                call.call_metadata = {**(call.call_metadata or {}), "loop_recheck": verdicts}
            db.flush()
            advance(db, agent_id)
            if opened:
                # new findings may duplicate an open issue under another slug: fold them in now, as Diagnose does. The
                # automatic chain (fix, replay, UAT) is not started from here; it lives in routers/loop.py.
                try:
                    await issue_merge.consolidate(db, agent, llm)
                except Exception:  # noqa: BLE001 - merging is tidying; the findings are already filed
                    log.exception("Merging issues after a recheck failed for agent %s", agent_id)
    finally:
        _IN_FLIGHT.difference_update(ids)
    return len(jobs)


def issue_status(db: Session, issue: Issue, versions: list[AgentVersion], checks: Optional[LiveChecks] = None) -> dict:
    """Where one issue stands, worked out once. Every view of an issue (its stage, its milestones, its fix) reads this.

    stage    escalated | closed | verify | diagnose | fix | uat | release
    draft    the newest loop draft carrying the issue (open issues only), with its replay `row`, `green` and `uat` status;
             when that one is not ready to release but an older draft carrying it is, the older one, and `newer` is
             the newest
    release  the released version that carried its fix (fixed and verified issues), with its live `checks`
    Live checks are read for a released issue; pass `checks` to reuse ones already read.
    """
    out = {"stage": "diagnose", "draft": None, "row": None, "green": False, "uat": "", "release": None, "checks": checks}
    if issue.status == IssueStatus.ESCALATED:
        return {**out, "stage": "escalated"}
    if issue.status == IssueStatus.RESOLVED:  # a person marked it resolved: closed, though no release confirmed it
        return {**out, "stage": "closed", "resolved": True}
    if issue.status in (IssueStatus.FIXED, IssueStatus.VERIFIED):
        release = release_of(issue, versions)
        if issue.status == IssueStatus.FIXED and checks is None:
            out["checks"] = live_checks(db, issue, _since(issue, release))
        return {**out, "stage": "verify" if issue.status == IssueStatus.FIXED else "closed", "release": release}
    drafts = sorted((v for v in versions if v.source == VersionSource.FIX and v.status == VersionStatus.DRAFT and issue.id in (v.issue_ids or [])), key=lambda v: v.number, reverse=True)
    if not drafts:
        return out
    from .services.loop_jobs import _stale  # late: that module imports this one

    def judge(draft: AgentVersion) -> dict:
        # conversations the issues gained since the replay (a merge, new evidence) were never replayed: not green until they are
        missing = unreplayed(db, draft)
        green, uat = _green(draft) and not missing, uat_of(draft).get("status") or ""
        stale = _stale(draft)  # built on a prompt the agent no longer has: it must be revised, whatever its replay or UAT said
        stage = "fix" if stale else "release" if green and uat == "passed" else "uat" if green else "fix"
        return {"stage": stage, "draft": draft, "row": row_for((draft.test or {}).get("rows"), issue.id), "green": green, "uat": uat,
                "stale": stale, "unreplayed": missing.get(issue.id, [])}

    newest = judge(drafts[0])
    if newest["stage"] != "release":
        # a newer draft that is not ready (a redraft for every issue whose replay broke something) never hides an older
        # one that passed replay and UAT and still sits on the agent's prompt: that fix stays on offer until it is
        # released or a newer draft for the issue passes too
        for older in drafts[1:]:
            st = judge(older)
            if st["stage"] == "release" or (st["stage"] == "uat" and st["uat"] == "untested"):
                return {**out, **st, "newer": drafts[0]}
    return {**out, **newest}


def place(db: Session, issue: Issue, versions: list[AgentVersion], status: Optional[dict] = None) -> Placed:
    """The stage one issue sits in, and a line that says why."""
    st = status or issue_status(db, issue, versions)
    stage, draft = st["stage"], st["draft"]
    if stage == "escalated":  # settled until a person looks: not waiting for a fix, not watched, never closed here
        return {"stage": stage, "note": f"Needs a person: {issue.escalated_reason or ESCALATED_DEFAULT}", "version": issue.escalated_version,
                "attempts": attempts(issue, versions)}
    if stage == "closed" and issue.status == IssueStatus.RESOLVED:
        when = f"{issue.resolved_at.day} {issue.resolved_at:%b %Y}" if issue.resolved_at else ""
        note = f"Resolved by {issue.resolved_by or 'a person'}{f' on {when}' if when else ''}"
        return {"stage": stage, "note": f"{note}: {issue.resolved_note}" if issue.resolved_note else note}
    if stage == "closed":
        return {"stage": stage, "note": "Closed: live conversations passed, and its calls are replayed on every future fix."}
    if stage == "verify":
        version = st["release"]
        checks: LiveChecks = st["checks"]
        where = f"v{version.number} is live" if version else "Released"
        number = version.number if version else None
        if issue.metric_id is None:  # the eval that caught it was deleted (an expert note removed): nothing can close it
            nothing_needed: LiveChecks = checks.copy()
            nothing_needed["needed"] = 0
            return {"stage": stage, "note": f"{where} · its check was removed, so live conversations cannot confirm it", "live": nothing_needed,
                    "version": number, "check_removed": True}
        note = f"{where} · {checks['passed']} of {checks['needed']} live conversations passed"
        if checks.get("pending"):
            n = len(checks["pending"])
            note += f" · {n} failing conversation{'s' if n != 1 else ''} waiting for diagnosis"
        if checks.get("unrelated"):
            n = len(checks["unrelated"])
            note += f" · {n} failed for another cause"
        return {"stage": stage, "note": note, "live": checks, "version": number}
    again = f" · failed again in production {issue.reopened}×" if issue.reopened else ""
    if stage == "diagnose":
        return {"stage": stage, "note": f"Root cause found, no fix drafted yet{again}"}
    if stage == "release":
        newer = st.get("newer")
        if newer is not None:  # a newer draft carries it too and is not ready: this one still is
            return {"stage": stage, "note": f"Draft v{draft.number} passed UAT, ready to release · newer draft v{newer.number} is not ready{again}",
                    "version": draft.number, "newer": newer.number}
        return {"stage": stage, "note": f"Draft v{draft.number} passed UAT, ready to release{again}", "version": draft.number}
    if stage == "uat":
        note = {"running": ": UAT is running", "failed": ": UAT failed; fix it again",
                "untested": " passed replay, not tested on the agent's platform; a person decides whether to release it"}.get(st["uat"], " passed replay, UAT not run yet")
        newer = st.get("newer")
        if newer is not None:
            return {"stage": stage, "note": f"Draft v{draft.number}{note} · newer draft v{newer.number} is not ready{again}", "version": draft.number,
                    "newer": newer.number}
        return {"stage": stage, "note": f"Draft v{draft.number}{note}{again}", "version": draft.number}
    if st.get("stale"):
        return {"stage": stage, "note": f"Draft v{draft.number} was drafted on an older prompt; revise it{again}", "version": draft.number}
    row = st["row"]
    if row is None:
        return {"stage": stage, "note": f"Draft v{draft.number} not replayed yet{again}", "version": draft.number}
    if st.get("unreplayed"):
        n = len(st["unreplayed"])
        return {"stage": stage, "note": f"Draft v{draft.number} not replayed on {n} new conversation{'s' if n != 1 else ''}; replay it{again}",
                "version": draft.number, "unreplayed": st["unreplayed"]}
    return {"stage": stage, "note": f"Draft v{draft.number} · {row.get('passed')} of {row.get('total')} conversations pass on replay{again}", "version": draft.number}


def summarize(db: Session, issues: list[Issue], versions: list[AgentVersion], failing_ids: list[int]) -> StageSummary:
    """Per-issue placement plus the count sitting in each stage."""
    placed = {i.id: place(db, i, versions) for i in issues}
    for i in issues:
        if i.status == IssueStatus.OPEN:
            placed[i.id]["attempts"] = attempts(i, versions)
    diagnosed = {e.get("call_id") for i in issues for e in evidence_store.entries(i)}
    undiagnosed = [c for c in failing_ids if c not in diagnosed]
    examined = _examined(db, undiagnosed)
    counts = {s["key"]: 0 for s in STAGES}
    counts["detect"] = sum(1 for c in undiagnosed if c not in examined)
    for p in placed.values():
        if p["stage"] in counts:
            counts[p["stage"]] += 1
    return {
        "placed": placed,
        "stages": [{**s, "count": counts[s["key"]]} for s in STAGES],
        "closed": sum(1 for p in placed.values() if p["stage"] == "closed"),
        "reopened": sum(i.reopened or 0 for i in issues),
        "verify_min": VERIFY_MIN,
    }


def locked_issues(db: Session, agent_id: int) -> list[Issue]:
    """Closed issues: their calls are a permanent test, replayed with every later fix."""
    return list(db.scalars(select(Issue).where(Issue.agent_id == agent_id, Issue.status == IssueStatus.VERIFIED).order_by(Issue.id)).all())


def sme_guidance(db: Session, project_id: int, agent_id: int) -> str:
    """What subject-matter experts have taught the platform about this agent, for the fixer to read."""
    try:
        from . import memory

        return memory.guidance(db, project_id, agent_id, Audience.AGENT) or ""
    except Exception:  # noqa: BLE001 - guidance is extra context, never a reason to fail a diagnosis
        return ""
