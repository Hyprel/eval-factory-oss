# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The loop, one conversation at a time.

An observation is a production conversation that an online eval, or a subject-matter expert, failed. Each one
carries five milestones: flagged, root cause, fix tested in UAT, released, confirmed in production. Nothing here is stored. Every status
is computed from facts the rest of the app already keeps (scores, issues, versions, live verdicts), so the
ledger cannot drift from them.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable, Literal, NotRequired, Optional, TypedDict

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from .services import conversations as conversation_store
from .services import evidence as evidence_store
from .services import scores as score_store
from . import loop_stages, windows
from .issue_merge import shown_title
from .memory import SME_METRIC_NAME
from .models import Agent, AgentVersion, CallLog, FixHunk, Issue, Project
from .simulation import production
from .enums import IssueKind, IssueStatus, ScoreMetricType, ScoreStatus, VersionStatus


class LedgerMilestone(TypedDict):
    key: str
    label: str
    short: str
    hint: str


class LedgerStep(LedgerMilestone):
    """One milestone of one observation (or issue), and where it stands."""

    status: str  # complete | passed | failed | in_progress | pending | blocked | skipped
    detail: str


class LedgerMilestoneCount(LedgerMilestone):
    count: int


class LedgerIssueRef(TypedDict):
    id: int
    title: str


class LedgerItem(TypedDict):
    """A production conversation an online eval (or an expert) failed, and how far its fix has come."""

    id: int
    external_id: str
    agent_id: Optional[int]
    agent_name: str
    at: Optional[str]
    failed_metrics: list[str]
    issues: list[LedgerIssueRef]
    progress: list[LedgerStep]
    position: str  # the first milestone not reached yet, closed or escalated
    resolved: bool


class LedgerSummary(TypedDict):
    milestones: list[LedgerMilestoneCount]
    total: int
    closed: int
    resolved: int
    escalated: int
    back: int
    verify_min: int


class LedgerEvent(TypedDict):
    at: Optional[str]
    type: str
    text: str
    call_id: NotRequired[int]


class LedgerFailedScore(TypedDict):
    metric_id: Optional[int]
    metric_name: str
    explanation: str


class LedgerDetailIssue(TypedDict):
    id: int
    title: str
    kind: IssueKind
    cause: str
    metric_name: str
    status: IssueStatus
    quote: str
    span: str
    note: str
    calls: int
    reopened: int


class LedgerDetailLive(TypedDict):
    """An issue's live checks on the conversations after its release (loop_stages.live_checks), and the version."""

    issue_id: int
    metric_name: str
    passed: int
    failed: int
    failing: list[int]
    unrelated: list[int]
    pending: list[int]
    calls: list[loop_stages.LiveCall]
    needed: int
    since: Optional[str]
    version: Optional[int]


class LedgerFixRow(TypedDict):
    passed: Optional[int]
    total: Optional[int]


class LedgerFixUat(TypedDict):
    status: Optional[str]
    mode: Optional[str]
    call_ids: Optional[list[int]]
    finished_at: Optional[str]
    error: Optional[str]


class LedgerHunk(FixHunk):
    set_aside: NotRequired[str]


class LedgerDetailFix(TypedDict):
    issue_id: int
    version: int
    status: VersionStatus
    released_at: Optional[str]
    rationale: str
    hunks: list[LedgerHunk]
    replay: Literal["passed", "failed", "not_run"]
    row: Optional[LedgerFixRow]
    uat: Optional[LedgerFixUat]


class LedgerDetail(LedgerItem):
    """One observation in full."""

    duration_s: float
    failed_scores: list[LedgerFailedScore]
    issue_rows: list[LedgerDetailIssue]
    fixes: list[LedgerDetailFix]
    live: list[LedgerDetailLive]
    events: list[LedgerEvent]


# where an issue stands, in one word, and a station it can reach on the loop
LedgerIssueState = Literal["escalated", "back", "open", "fix", "uat", "ready", "confirming", "resolved", "closed"]
LedgerStation = Literal["rca", "fix", "uat", "released", "closed"]


class LedgerIssueCall(TypedDict):
    id: int
    external_id: str


class LedgerIssueLive(TypedDict):
    passed: int
    needed: int


class LedgerIssue(TypedDict):
    """One issue as the Loop page lists it."""

    id: int
    title: str
    agent_id: int
    agent_name: str
    metric_name: str
    conversations: int
    calls: list[LedgerIssueCall]
    stage: str  # loop_stages.place: diagnose | fix | uat | release | verify | closed | escalated
    state: LedgerIssueState
    note: str
    reached: list[LedgerStation]
    progress: list[LedgerStep]
    fixed_in: Optional[int]
    live: Optional[LedgerIssueLive]
    reopened: int
    reason: Optional[str]
    updated_at: Optional[str]


class DossierQuote(TypedDict):
    text: str
    at: str


class DossierMember(TypedDict):
    call_id: int
    quotes: list[DossierQuote]
    why: str
    metrics: list[str]
    external_id: str
    at: Optional[str]
    check: NotRequired[bool]  # absent for a conversation that was deleted


class DossierCallName(TypedDict):
    external_id: str
    at: Optional[str]
    check: bool


class DossierEdit(TypedDict):
    target: str
    before: str
    after: str
    why: str


class DossierReplay(TypedDict):
    passed: int
    total: int
    failing: list[int]
    sampled_from: Optional[int]


class DossierUatTally(TypedDict):
    passed: int
    total: int
    failing: list[int]


class DossierRegression(TypedDict):
    call_id: int
    metric_name: str


class DossierControls(TypedDict):
    passed: int
    total: int
    regressions: list[int]
    unjudged: NotRequired[list[int]]  # not kept by a replay tested before it was


class DossierUat(TypedDict):
    status: Optional[str]
    mode: Optional[str]
    error: str
    started_at: Optional[str]
    finished_at: Optional[str]
    row: Optional[DossierUatTally]
    regressions: list[DossierRegression]
    call_ids: list[int]


class DossierConfirm(TypedDict):
    status: Optional[str]
    call_ids: list[int]
    finished_at: Optional[str]
    error: str


class DossierOutcome(TypedDict):
    state: str  # passed | failed | blocked | running | pending
    text: str


class DossierAttempt(TypedDict):
    version: int
    status: VersionStatus
    created_at: Optional[str]
    released_at: Optional[str]
    rationale: str
    together_with: list[int]
    edits: list[DossierEdit]
    opening_line: Optional[str]
    replay: Optional[DossierReplay]
    other_failed: list[str]
    controls: Optional[DossierControls]
    uat: Optional[DossierUat]
    confirm: Optional[DossierConfirm]
    outcome: DossierOutcome


class DossierLive(TypedDict):
    version: Optional[int]
    since: Optional[str]
    passed: int
    failed: int
    needed: int
    calls: list[loop_stages.LiveCall]


class LedgerDossier(LedgerIssue):
    """One root cause in full."""

    kind: IssueKind
    cause: str
    found_at: Optional[str]
    verified_at: Optional[str]
    escalated_at: Optional[str]
    escalated_version: Optional[int]
    resolved_at: Optional[str]
    resolved_by: Optional[str]
    resolved_note: Optional[str]
    reopened_manually_by: Optional[str]
    reopened_manually_at: Optional[str]
    members: list[DossierMember]
    evidence_total: int
    attempts: list[DossierAttempt]
    live_checks: Optional[DossierLive]
    call_names: dict[str, DossierCallName]


class LedgerLeftOut(TypedDict):
    no_agent: int
    no_score: int
    failed_no_agent: int


class LedgerScored(TypedDict):
    scored: int
    flagged: int
    left_out: LedgerLeftOut


class LedgerIssueSummary(LedgerScored):
    """The Loop page's headline: issues by where they stand, and the conversations feeding the loop."""

    total: int
    closed: int
    resolved: int
    confirmed: int
    released: int
    ready: int
    in_uat: int
    fix: int
    open: int
    escalated: int
    reopened: int
    in_progress: int
    reached: dict[str, int]
    unanalyzed: int
    analyzed: int
    explained: int
    days: int
    window: Literal["all_time"]


MILESTONES: list[LedgerMilestone] = [
    {"key": "flagged", "label": "Flagged", "short": "Flag", "hint": "An online eval or an expert failed this conversation"},
    {"key": "rca", "label": "Root cause", "short": "RCA", "hint": "Why it happened, with the line that shows it"},
    {"key": "replay", "label": "Fix tested", "short": "Test", "hint": "A patched version replayed this conversation and passed UAT"},
    {"key": "released", "label": "Released", "short": "Release", "hint": "The patched version is live"},
    {"key": "confirmed", "label": "Confirmed", "short": "Prod", "hint": "Live conversations pass the same eval"},
]
DONE = ("complete", "passed")
# the loop pages (items, issues, one issue, SME journeys) read the newest LIMIT failing conversations; only the loop
# summary counts every one, and one conversation's page loads just that conversation
LIMIT = 300
_DEFAULT = object()
# when a conversation has several issues, a milestone is only as far along as its least advanced issue
# skipped: does not apply (an issue a person resolved had no fix to test or release); not a milestone reached
_RANK = {"failed": 0, "blocked": 1, "pending": 2, "in_progress": 3, "skipped": 4, "passed": 4, "complete": 4}


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def _when(call: CallLog) -> Optional[datetime]:
    return call.call_started_at or call.created_at


def cid(value: Any) -> Optional[int]:
    """An evidence call_id as an int (it may be stored as a string); None when it is not a number."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class LedgerChecks(loop_stages.LiveChecks):
    """An issue's live checks, with the version they follow (Facts.checks)."""

    version: Optional[int]


class Facts:
    """Everything the ledger reads for one project, loaded once."""

    def __init__(self, db: Session, project_id: int, agent_id: Optional[int] = None, *, window: Optional[windows.Window] = None,
                 limit: Any = _DEFAULT, call_id: Optional[int] = None):
        """`window`: count only failing conversations of that period (the Overview's tiles), else of any date.
        `limit`: read the newest `limit` failing conversations (default LIMIT); None reads every one, for the loop
        summary's counts. `call_id`: read only that conversation (one conversation's page). It only
        reads: scoring and the periodic sweep move released issues on (loop_stages.advance)."""
        if limit is _DEFAULT:
            limit = LIMIT
        self.db = db
        self.project_id = project_id
        self.agent_id = agent_id  # None: the whole project
        self.window = window
        q = select(Agent).where(Agent.project_id == project_id)
        if agent_id is not None:
            q = q.where(Agent.id == agent_id)
        self.agents = {a.id: a for a in db.scalars(q).all()}
        ids = list(self.agents)
        self.issues = list(db.scalars(select(Issue).where(Issue.agent_id.in_(ids)).order_by(Issue.id)).all()) if ids else []
        self.versions: dict[int, list[AgentVersion]] = {}
        for v in db.scalars(select(AgentVersion).where(AgentVersion.agent_id.in_(ids)).order_by(AgentVersion.number)).all() if ids else []:
            self.versions.setdefault(v.agent_id, []).append(v)
        self.by_call: dict[int, list[Issue]] = {}
        for issue in self.issues:
            for e in evidence_store.entries(issue):
                if e.get("call_id") is not None:
                    self.by_call.setdefault(e["call_id"], []).append(issue)
        self._checks: dict[int, LedgerChecks] = {}
        self._status: dict[int, dict] = {}
        when = windows.stamp()  # shown and sorted by; the window goes by the first start, as Overview's tiles do
        failing_now = (CallLog.project_id == project_id, CallLog.agent_id.in_(ids), CallLog.success.is_(False), production(),
                       *((window.current(CallLog.started_at.expression),) if window else ()))
        only = (CallLog.id == call_id,) if call_id is not None else ()
        listed = (select(CallLog).options(conversation_store.defer_mirror())  # a ledger row never reads the transcript
                  .where(*failing_now, *only).order_by(when.desc(), CallLog.id.desc()))
        if limit is not None and call_id is None:
            listed = listed.limit(limit)
        self.calls = list(db.scalars(listed).all()) if ids else []
        # a conversation an issue cites but that does not fail now (re-scored, or its failing metric was switched off,
        # narrowed or deleted) is not counted: the loop counts the conversations that fail now, the set /monitor counts.
        # It can still be opened from its issue (`cited`), as can a failing one outside the window.
        have = {c.id for c in self.calls}
        extra = [i for i in {cid(k) for k in self.by_call} if i is not None and i not in have and (call_id is None or i == call_id)]
        self.cited: list[CallLog] = []
        if extra:
            q = select(CallLog).where(CallLog.id.in_(extra), CallLog.project_id == project_id)
            failing = set(db.scalars(q.with_only_columns(CallLog.id).where(*failing_now)))
            for c in db.scalars(q.order_by(CallLog.id)).all():
                (self.calls if c.id in failing else self.cited).append(c)
        self.decides = score_store.deciding_by_agent(db, project_id)
        self.failed: dict[int, list[Any]] = {}
        call_ids = [c.id for c in self.calls + self.cited]
        for s in score_store.rows(db, call_ids=call_ids, passed=False, status=ScoreStatus.OK, counting=True):
            self.failed.setdefault(s.call_log_id, []).append(s)

    def failed_names(self, call: CallLog) -> list[str]:
        """What failed the conversation: its Deciding metrics and an expert's review. One that is only cited by an issue
        may no longer fail; then every metric it missed."""
        failed, deciding = self.failed.get(call.id, []), self.decides(call.agent_id)
        decided = [s for s in failed if s.metric_type == ScoreMetricType.SME or s.metric_id in deciding]
        return list(dict.fromkeys(s.metric_name for s in decided or failed))

    def checks(self, issue: Issue) -> LedgerChecks:
        if issue.id not in self._checks:
            version = loop_stages.release_of(issue, self.versions.get(issue.agent_id, []))
            self._checks[issue.id] = {**loop_stages.live_checks(self.db, issue, loop_stages._since(issue, version)), "version": version.number if version else None}
        return self._checks[issue.id]

    def status(self, issue: Issue) -> dict:
        """`loop_stages.issue_status`, with the live checks read once per issue."""
        if issue.id not in self._status:
            checks = self.checks(issue) if issue.status in (IssueStatus.FIXED, IssueStatus.VERIFIED) else None
            self._status[issue.id] = loop_stages.issue_status(self.db, issue, self.versions.get(issue.agent_id, []), checks)
        return self._status[issue.id]

    def fix_for(self, issue: Issue) -> Optional[AgentVersion]:
        """The version that carries this issue's fix right now: the released one, else the newest draft."""
        st = self.status(issue)
        return st["release"] or st["draft"]


def _before_release(facts: Facts, issue: Issue) -> str:
    if _released_untested(facts, issue):
        return "Passed replay; released without a test on the agent's platform"
    return "Passed replay and UAT before release"


def _one_issue(facts: Facts, call: Optional[CallLog], issue: Issue) -> dict[str, tuple[str, str]]:
    """Replay, release and confirmation for one conversation under one of its issues. With no conversation, the issue as a
    whole: its replay fails while any of its conversations still fails."""
    if issue.status == IssueStatus.ESCALATED:
        reason = issue.escalated_reason or loop_stages.ESCALATED_DEFAULT
        return {
            "replay": ("failed", f"Needs a person: {reason}" if issue.escalated_version is not None else f"Set aside before a fix: {reason}"),
            "released": ("blocked", "Waits for a person"),
            "confirmed": ("blocked", "Waits for a person"),
        }
    if issue.status == IssueStatus.RESOLVED:  # a person resolved it outside the loop: done, without a release
        by = f"Resolved by {issue.resolved_by or 'a person'}" + (f": {issue.resolved_note}" if issue.resolved_note else "")
        # no fix was tested or released, and production did not confirm anything: only the person's word closes it
        return {"replay": ("skipped", "Not applicable: resolved by a person outside the prompt"), "released": ("skipped", "Not applicable: resolved outside the prompt"),
                "confirmed": ("complete", by)}
    if issue.status == IssueStatus.VERIFIED:
        c = facts.checks(issue)
        return {
            "replay": ("passed", _before_release(facts, issue)),
            "released": ("complete", f"Released in v{c['version']}" if c["version"] else "Released"),
            "confirmed": ("passed", f"{c['passed']} live conversations passed {check_name(issue.metric_name)}; kept as a permanent test"),
        }
    if issue.status == IssueStatus.FIXED:
        c = facts.checks(issue)
        return {
            "replay": ("passed", _before_release(facts, issue)),
            "released": ("complete", f"Released in v{c['version']}" if c["version"] else "Released"),
            "confirmed": ("in_progress", f"{c['passed']} of {c['needed']} live conversations passed {check_name(issue.metric_name)}" if issue.metric_id is not None
                          else f"Cannot be confirmed: its check ({check_name(issue.metric_name)}) was removed"),
        }
    back = f"Failed again on a live conversation ({issue.reopened}×)" if issue.reopened else ""
    st = facts.status(issue)
    draft, row, green, uat = st["draft"], st["row"], st["green"], st["uat"]
    if draft is None:
        return {
            "replay": ("pending", "Needs a new fix" if back else "No fix drafted yet"),
            "released": ("blocked", "Waits for a fix that passes UAT"),
            "confirmed": ("failed", back) if back else ("blocked", "Waits for the release"),
        }
    missing = st.get("unreplayed") or []
    if row is None:
        replay = ("in_progress", f"Draft v{draft.number} is ready to replay")
    elif missing and (call is None or call.id in missing):
        # gained since the replay (a merge, new evidence): never replayed on this draft
        replay = ("in_progress", f"Draft v{draft.number} not replayed on this conversation yet" if call is not None
                  else f"Draft v{draft.number} not replayed on {len(missing)} new conversation{'' if len(missing) == 1 else 's'}; replay it")
    elif (row.get("failing") or []) and (call is None or call.id in row["failing"]):
        replay = ("failed", f"Still failing on draft v{draft.number}")
    else:
        replay = ("passed", f"Passed on draft v{draft.number}")
    if replay[0] == "passed" and not green:
        # replay is the first half of the test, and a draft goes to UAT only when all of it passes replay
        replay = ("in_progress", f"Passed replay on draft v{draft.number}; the rest of the draft does not pass yet")
    elif replay[0] == "passed" and uat != "passed":
        # the milestone is reached when UAT passes too
        replay = {
            "running": ("in_progress", f"Replay passed; UAT is running on draft v{draft.number}"),
            "failed": ("failed", f"Replay passed but UAT failed on draft v{draft.number}"),
            "untested": ("in_progress", f"Replay passed on draft v{draft.number}; not tested on the agent's platform"),
        }.get(uat, ("in_progress", f"Replay passed on draft v{draft.number}; UAT not run yet"))
    elif replay[0] == "passed" and uat == "passed":
        replay = ("passed", f"Passed replay and UAT on draft v{draft.number}")
    ready = green and uat == "passed"
    return {
        "replay": replay,
        "released": ("pending", f"Draft v{draft.number} passed UAT; release it") if ready else ("blocked", "Waits for a fix that passes UAT"),
        "confirmed": ("blocked", "Waits for the release"),
    }


def progress(facts: Facts, call: CallLog) -> list[LedgerStep]:
    """The five milestones of one observation, each with a status and a line that says why."""
    issues = facts.by_call.get(call.id, [])
    names = ", ".join(dict.fromkeys(check_name(name) for name in facts.failed_names(call)))
    missed = names and call.success is not False  # only cited by an issue: it missed a pass rule, and that did not fail it
    out = {"flagged": ("complete", f"{'Missed' if missed else 'Failed'} {names or 'the conversation verdict'}")}
    if not issues:
        out["rca"] = ("pending", "Not diagnosed yet")
        out["replay"] = ("blocked", "Waits for a root cause")
        out["released"] = ("blocked", "Waits for a fix that passes UAT")
        out["confirmed"] = ("blocked", "Waits for the release")
    else:
        out["rca"] = ("complete", "; ".join(shown_title(i) for i in issues))
        # an issue a person resolved is finished: it never holds back the steps of the conversation's other issues
        # (its own row reads "Resolved by a person"); only when every issue was resolved do its steps show
        mine = [i for i in issues if i.status != IssueStatus.RESOLVED] or issues
        per = [_one_issue(facts, call, i) for i in mine]
        for key in ("replay", "released", "confirmed"):
            out[key] = min((p[key] for p in per), key=lambda sd: _RANK[sd[0]])
    return [{**m, "status": out[m["key"]][0], "detail": out[m["key"]][1]} for m in MILESTONES]


def position(steps: list[LedgerStep], issues: Iterable[Issue] = ()) -> str:
    """The first milestone not reached yet, or `closed`. An issue handed to a person decides it for the whole
    conversation, whatever its other issues have reached: `escalated`."""
    issues = list(issues)
    if any(i.status == IssueStatus.ESCALATED for i in issues):
        return "escalated"
    if issues and all(i.status in (IssueStatus.VERIFIED, IssueStatus.RESOLVED) for i in issues) and any(i.status == IssueStatus.RESOLVED for i in issues):
        return "closed"  # a person resolved it: closed, though no fix was tested or released
    return next((s["key"] for s in steps if s["status"] not in DONE), "closed")


def item(facts: Facts, call: CallLog) -> LedgerItem:
    steps = progress(facts, call)
    agent = facts.agents.get(call.agent_id)
    return {
        "id": call.id,
        "external_id": call.external_id,
        "agent_id": call.agent_id,
        "agent_name": agent.name if agent else "",
        "at": _iso(_when(call)),
        "failed_metrics": facts.failed_names(call),
        "issues": [{"id": i.id, "title": i.title} for i in facts.by_call.get(call.id, [])],
        "progress": steps,
        "position": position(steps, facts.by_call.get(call.id, [])),
        # closed because a person resolved an issue of it, not confirmed in production
        "resolved": any(i.status == IssueStatus.RESOLVED for i in facts.by_call.get(call.id, [])),
    }


def summary(items: list[LedgerItem]) -> LedgerSummary:
    """How many observations have reached each milestone."""
    reached = {m["key"]: 0 for m in MILESTONES}
    for it in items:
        for step in it["progress"]:
            # a conversation closed by a person's resolution is not confirmed in production (counted as `resolved`)
            if step["status"] in DONE and not (step["key"] == "confirmed" and it.get("resolved")):
                reached[step["key"]] += 1
    return {
        "milestones": [{**m, "count": reached[m["key"]]} for m in MILESTONES],
        "total": len(items),
        "closed": sum(1 for it in items if it["position"] == "closed"),
        "resolved": sum(1 for it in items if it["position"] == "closed" and it.get("resolved")),
        "escalated": sum(1 for it in items if it["position"] == "escalated"),
        "back": sum(1 for it in items if any(s["key"] == "confirmed" and s["status"] == "failed" for s in it["progress"])),
        "verify_min": loop_stages.VERIFY_MIN,
    }


def detail(facts: Facts, call: CallLog) -> LedgerDetail:
    """One observation in full: what failed, why, the fix and its replay, the live checks and a timeline."""
    base = item(facts, call)
    failed = facts.failed.get(call.id, [])
    issues = facts.by_call.get(call.id, [])
    events: list[LedgerEvent] = [{"at": _iso(_when(call)), "type": "received", "text": "Conversation received"}]
    for s in failed:
        text = "Expert marked it as gone wrong" if s.metric_type == ScoreMetricType.SME else f"Eval failed: {s.metric_name}"
        events.append({"at": _iso(s.created_at), "type": "flagged", "text": text})

    issue_rows: list[LedgerDetailIssue] = []
    fixes: list[LedgerDetailFix] = []
    live: list[LedgerDetailLive] = []
    for issue in issues:
        ev = next((e for e in evidence_store.entries(issue) if e.get("call_id") == call.id), {})
        issue_rows.append(
            {"id": issue.id, "title": issue.title, "kind": issue.kind, "cause": issue.cause, "metric_name": issue.metric_name, "status": issue.status,
             "quote": ev.get("quote") or "", "span": ev.get("span") or "", "note": ev.get("note") or "", "calls": len(evidence_store.entries(issue)), "reopened": issue.reopened or 0}
        )
        events.append({"at": _iso(issue.created_at), "type": "rca", "text": f"Root cause logged: {shown_title(issue)}"})
        version = facts.fix_for(issue)
        if version is not None:
            row = loop_stages.row_for((version.test or {}).get("rows"), issue.id)
            # a conversation the issue gained since the replay (a merge, new evidence) was never replayed on this draft
            unplayed = row is None or call.id in (facts.status(issue).get("unreplayed") or [])
            uat = loop_stages.uat_of(version)
            replay = "not_run" if unplayed else ("failed" if call.id in (row.get("failing") or []) else "passed")
            fixes.append(
                {"issue_id": issue.id, "version": version.number, "status": version.status, "released_at": _iso(version.released_at), "rationale": version.rationale,
                 "hunks": [h for h in version.hunks or [] if h.get("issue_id") == issue.id], "replay": replay,
                 "row": {"passed": row.get("passed"), "total": row.get("total")} if row else None,
                 "uat": {"status": uat.get("status"), "mode": uat.get("mode"), "call_ids": uat.get("call_ids"), "finished_at": uat.get("finished_at"), "error": uat.get("error")} if uat else None}
            )
            events.append({"at": _iso(version.created_at), "type": "fix", "text": f"Fix drafted in v{version.number}"})
            if row is not None:
                events.append({"at": None, "type": "replay_pass" if replay == "passed" else "replay_fail", "text": f"Replayed on v{version.number}: {'passed' if replay == 'passed' else 'still failing'}"})
            if uat.get("status") in ("passed", "failed"):
                how = "voice calls to the UAT copy of the agent" if uat.get("mode") == "voice" else "replay"
                events.append({"at": uat.get("finished_at"), "type": "uat_pass" if uat["status"] == "passed" else "uat_fail", "text": f"UAT {uat['status']} on v{version.number} ({how})"})
            if version.status in (VersionStatus.LIVE, VersionStatus.RETIRED):
                events.append({"at": _iso(version.released_at), "type": "released",
                               "text": f"v{version.number} released" + (f" without a test on the agent's platform, accepted by {uat.get('accepted_by') or 'a person'}" if uat.get("status") == "untested" else "")})
        if issue.status in (IssueStatus.FIXED, IssueStatus.VERIFIED):
            c = facts.checks(issue)
            live.append({"issue_id": issue.id, "metric_name": issue.metric_name, "passed": c["passed"], "failed": c["failed"], "failing": c["failing"],
                         "unrelated": c["unrelated"], "pending": c["pending"], "calls": c["calls"], "needed": c["needed"], "since": c["since"], "version": c["version"]})
            for lc in c["calls"][:12]:
                events.append({"at": lc["at"], "type": "live_pass" if lc["passed"] else "live_fail", "text": f"Live conversation {lc['external_id'] or lc['id']} {'passed' if lc['passed'] else 'failed'} {check_name(issue.metric_name)}", "call_id": lc["id"]})
            if issue.status == IssueStatus.VERIFIED:
                events.append({"at": _iso(issue.verified_at), "type": "confirmed", "text": "Confirmed in production and kept as a permanent test"})
        elif issue.status == IssueStatus.ESCALATED:
            events.append({"at": _iso(issue.escalated_at), "type": "escalated", "text": f"Handed to a person: {issue.escalated_reason or loop_stages.ESCALATED_DEFAULT}"})
        elif issue.status == IssueStatus.RESOLVED:
            events.append({"at": _iso(issue.escalated_at), "type": "escalated", "text": f"Handed to a person: {issue.escalated_reason or loop_stages.ESCALATED_DEFAULT}"})
            events.append({"at": _iso(issue.resolved_at), "type": "confirmed",
                           "text": f"Marked resolved by {issue.resolved_by or 'a person'}" + (f": {issue.resolved_note}" if issue.resolved_note else "")})
        elif issue.reopened:
            events.append({"at": _iso(issue.updated_at), "type": "live_fail", "text": f"Failed again on a live conversation; reopened ({issue.reopened}×)"})
    # one line per fact, in the order the loop runs
    order = {"received": 0, "flagged": 1, "rca": 2, "fix": 3, "replay_pass": 4, "replay_fail": 4, "uat_pass": 5, "uat_fail": 5, "released": 6, "escalated": 6, "live_pass": 7, "live_fail": 7, "confirmed": 8}
    seen: set[tuple] = set()
    events = [e for e in events if not ((e["type"], e["text"]) in seen or seen.add((e["type"], e["text"])))]
    events.sort(key=lambda e: order.get(e["type"], 9))
    return {
        **base,
        "duration_s": call.duration_s,
        "failed_scores": [{"metric_id": s.metric_id, "metric_name": s.metric_name, "explanation": s.explanation or ""} for s in failed],
        "issue_rows": issue_rows,
        "fixes": fixes,
        "live": live,
        "events": events,
    }


# An issue is a confirmed observation: a root cause behind one or more failed production conversations. The Loop page
# counts issues, not conversations, so ten conversations with the same cause are one thing to fix.

# stations an issue can reach, in loop order; `escalated` leaves the track at UAT
STATIONS: tuple[LedgerStation, ...] = ("rca", "fix", "uat", "released", "closed")
# where an issue sits (loop_stages.place) -> the stations it has reached
_REACHED: dict[str, tuple[LedgerStation, ...]] = {
    "diagnose": ("rca",),
    "fix": ("rca", "fix"),
    "uat": ("rca", "fix"),
    "release": ("rca", "fix", "uat"),
    "verify": ("rca", "fix", "uat", "released"),
    "closed": STATIONS,
}
SCORED_DAYS = 30


_WAITING_STATE: dict[str, LedgerIssueState] = {"diagnose": "open", "fix": "fix", "uat": "uat", "release": "ready"}


def _state(issue: Issue, stage: str) -> LedgerIssueState:
    """One word for where an issue stands: escalated, back, open, fix, uat, ready, confirming, resolved or closed."""
    if stage == "escalated":
        return "escalated"
    if issue.status == IssueStatus.RESOLVED:  # closed by a person, not confirmed in production
        return "resolved"
    if stage == "closed":
        return "closed"
    if stage == "verify":
        return "confirming"
    if (issue.reopened or 0) > 0:
        return "back"
    return _WAITING_STATE.get(stage, "open")


def check_name(name: str) -> str:
    """A check in a sentence for a person: an expert's own verdict is stored as "SME review"."""
    return "Expert review" if name == SME_METRIC_NAME else name


def issue_progress(facts: Facts, issue: Issue) -> list[LedgerStep]:
    """The five milestones of one issue, by the same rules as a conversation's (so the two views never disagree)."""
    n = len({e.get("call_id") for e in evidence_store.entries(issue) if e.get("call_id") is not None})
    out = {
        "flagged": ("complete", f"Failed {check_name(issue.metric_name) or 'its eval'} on {n} conversation{'' if n == 1 else 's'}"),
        "rca": ("complete", shown_title(issue)),
        **_one_issue(facts, None, issue),
    }
    return [{**m, "status": out[m["key"]][0], "detail": out[m["key"]][1]} for m in MILESTONES]


def _released_untested(facts: Facts, issue: Issue) -> bool:
    """Its fix went live without a test on the agent's platform (uat status "untested")."""
    if issue.status not in (IssueStatus.FIXED, IssueStatus.VERIFIED):
        return False
    release = loop_stages.release_of(issue, facts.versions.get(issue.agent_id, []))
    return release is not None and loop_stages.uat_untested(release)


def issue_row(facts: Facts, issue: Issue) -> LedgerIssue:
    """One issue as the Loop page lists it."""
    placed = loop_stages.place(facts.db, issue, facts.versions.get(issue.agent_id, []), facts.status(issue))
    stage = placed["stage"]
    agent = facts.agents.get(issue.agent_id)
    call_ids = [c for c in dict.fromkeys(cid(e.get("call_id")) for e in evidence_store.entries(issue)) if c is not None]
    names = dict(facts.db.execute(select(CallLog.id, CallLog.external_id).where(CallLog.id.in_(call_ids))).all()) if call_ids else {}
    live: Optional[LedgerIssueLive] = None
    fixed_in = None
    if issue.status in (IssueStatus.FIXED, IssueStatus.VERIFIED):
        c = facts.checks(issue)
        fixed_in = c["version"]
        needed = c["needed"] if issue.metric_id is not None else 0
        live = {"passed": min(c["passed"], needed) if issue.status == IssueStatus.VERIFIED and needed else c["passed"], "needed": needed}
    reached: list[LedgerStation] = list(_REACHED.get(stage, ()))
    if _released_untested(facts, issue):  # released on a person's word: it never passed UAT
        reached = [s for s in reached if s != "uat"]
    if stage == "escalated":
        reached = ["rca", "fix"] if issue.escalated_version is not None else ["rca"]
    if issue.status == IssueStatus.RESOLVED:  # a person resolved it: no fix, UAT or release was reached on the way, and
        # production confirmed nothing: "Confirmed in production" counts confirmations only, a resolution apart (QA 17 Dec)
        reached = ["rca"]
    return {
        "id": issue.id,
        "title": issue.title,
        "agent_id": issue.agent_id,
        "agent_name": agent.name if agent else "",
        "metric_name": issue.metric_name,
        "conversations": len(call_ids),
        "calls": [{"id": i, "external_id": names.get(i) or ""} for i in call_ids[:20]],
        "stage": stage,
        "state": _state(issue, stage),
        "note": placed.get("note", ""),
        "reached": reached,
        "progress": issue_progress(facts, issue),
        "fixed_in": fixed_in,
        "live": live,
        "reopened": issue.reopened or 0,
        "reason": (issue.escalated_reason or loop_stages.ESCALATED_DEFAULT) if issue.status == IssueStatus.ESCALATED else None,
        "updated_at": _iso(issue.updated_at),
    }


def _attempt_outcome(v: AgentVersion, issue: Issue, replay: Optional[dict[str, Any]], other_failed: list[str], uat: dict[str, Any], confirm: dict[str, Any]) -> tuple[str, str]:
    """Where one fix attempt ended for this issue, as (state, sentence)."""
    if v.status == VersionStatus.SET_ASIDE:  # a draft set aside unreleased: its issues left it
        return "blocked", "Set aside: the issue was handed to a person and tried again"
    if v.released_at is not None or v.status in (VersionStatus.LIVE, VersionStatus.RETIRED):
        if issue.status == IssueStatus.VERIFIED:
            return "passed", "Released, and the live checks after the release passed"
        if confirm.get("status") == "running":
            return "running", "Released; check conversations are running"
        return "passed", "Released; waiting for enough live conversations to pass its check"
    status = uat.get("status")
    if status == "running":
        return "running", "UAT is running"
    if status == "failed":
        regressions = uat.get("regressions") or []
        row = loop_stages.row_for(uat.get("rows"), issue.id)
        if row and row.get("total") and row.get("passed", 0) < row.get("total", 0):
            return "failed", f"Stopped at UAT: its own check failed on {row['total'] - row['passed']} of {row['total']} UAT conversations"
        if regressions:
            names = ", ".join(sorted({check_name(r.get("metric_name") or "") or "a check" for r in regressions}))
            return "failed", f"Stopped at UAT: this root cause passed, but another check that passed before failed on the draft ({names})"
        return "failed", f"Stopped at UAT: {uat.get('error') or 'the run did not pass'}"
    if status == "passed":
        return "passed", "Passed replay and UAT; not released"
    if status == "untested":
        return "pending", "Passed replay; not tested on the agent's platform, and not released"
    if replay is None:
        return "pending", "Drafted; not replayed yet"
    if replay.get("total") and replay.get("passed", 0) >= replay["total"]:
        if other_failed:
            return "blocked", "Passed replay for this root cause, but the draft could not go to UAT: another root cause in it still failed replay (" + "; ".join(other_failed[:3]) + ")"
        return "passed", "Passed replay; UAT not run"
    if replay.get("total"):
        return "failed", f"Failed replay on {replay['total'] - replay.get('passed', 0)} of {replay['total']} conversations"
    return "pending", "Replayed, but its check did not apply to any conversation"


def issue_dossier(facts: Facts, issue: Issue, limit: int = 60) -> LedgerDossier:
    """One root cause in full: which conversations were grouped under it and why, every fix attempt with its edits,
    replay and UAT results and where it stopped, and the live checks after a release."""
    db = facts.db
    row = issue_row(facts, issue)
    refs: set[int] = set()
    members: dict[int, DossierMember] = {}
    for e in evidence_store.entries(issue):
        call_id = cid(e.get("call_id"))
        if call_id is None:
            continue
        refs.add(call_id)
        m = members.setdefault(call_id, {"call_id": call_id, "quotes": [], "why": "", "metrics": [], "external_id": "", "at": None})
        if e.get("quote") and len(m["quotes"]) < 2:
            m["quotes"].append({"text": e["quote"], "at": e.get("span") or ""})
        m["why"] = m["why"] or e.get("explanation") or e.get("note") or ""
        for name in e.get("metrics") or []:
            if name not in m["metrics"]:
                m["metrics"].append(name)

    attempts: list[DossierAttempt] = []
    for v in facts.versions.get(issue.agent_id, []):
        if not loop_stages.tried(issue.id, v):
            continue
        test = v.test or {}
        rows = test.get("rows") or []
        replay = loop_stages.row_for(rows, issue.id)
        other_failed = [r.get("title") or f"#{r.get('issue_id')}" for r in rows if r.get("issue_id") != issue.id and r.get("passed", 0) < r.get("total", 0)]
        uat, confirm = loop_stages.uat_of(v), test.get("confirm") or {}
        uat_row = loop_stages.row_for(uat.get("rows"), issue.id)
        state, sentence = _attempt_outcome(v, issue, replay, other_failed, uat, confirm)
        for group in ((replay or {}).get("failing") or [], (uat_row or {}).get("failing") or [], uat.get("call_ids") or [], confirm.get("call_ids") or [],
                      [r.get("call_id") for r in uat.get("regressions") or []], [r.get("call_id") if isinstance(r, dict) else r for r in (test.get("controls") or {}).get("regressions") or []]):
            refs.update(c for c in (cid(x) for x in group) if c is not None)
        attempts.append({
            "version": v.number,
            "status": v.status,
            "created_at": _iso(v.created_at),
            "released_at": _iso(v.released_at),
            "rationale": v.rationale or "",
            "together_with": [i for i in v.issue_ids or [] if i != issue.id],
            "edits": [{"target": h.get("target") or "prompt", "before": h.get("before") or "", "after": h.get("after") or "", "why": h.get("why") or ""}
                      for h in v.hunks or [] if h.get("issue_id") == issue.id],
            "opening_line": v.first_message,
            "replay": {"passed": replay.get("passed", 0), "total": replay.get("total", 0), "failing": replay.get("failing") or [], "sampled_from": replay.get("sampled_from")} if replay else None,
            "other_failed": other_failed,
            "controls": test.get("controls"),
            "uat": {
                "status": uat.get("status"), "mode": uat.get("mode"), "error": uat.get("error") or "", "started_at": uat.get("started_at"), "finished_at": uat.get("finished_at"),
                "row": {"passed": uat_row.get("passed", 0), "total": uat_row.get("total", 0), "failing": uat_row.get("failing") or []} if uat_row else None,
                "regressions": uat.get("regressions") or [], "call_ids": uat.get("call_ids") or [],
            } if uat else None,
            "confirm": {"status": confirm.get("status"), "call_ids": confirm.get("call_ids") or [], "finished_at": confirm.get("finished_at"), "error": confirm.get("error") or ""} if confirm else None,
            "outcome": {"state": state, "text": sentence},
        })

    live: Optional[DossierLive] = None
    if issue.status in (IssueStatus.FIXED, IssueStatus.VERIFIED):
        c = facts.checks(issue)
        live = {"version": c["version"], "since": c["since"], "passed": c["passed"], "failed": c["failed"], "needed": c["needed"], "calls": c["calls"]}
        refs.update(x["id"] for x in c["calls"])

    names: dict[int, DossierCallName] = {}
    if refs:
        for call_id, external_id, started, created, meta in db.execute(
            select(CallLog.id, CallLog.external_id, CallLog.call_started_at, CallLog.created_at, CallLog.call_metadata).where(CallLog.id.in_(refs))
        ).all():
            names[call_id] = {"external_id": external_id or "", "at": _iso(started or created), "check": bool((meta or {}).get("check"))}
    newest = dict.fromkeys(c for e in reversed(evidence_store.entries(issue)) if (c := cid(e.get("call_id"))) is not None)
    grouped = [members[c] for c in list(newest)[:limit]]
    for m in grouped:
        if known := names.get(m["call_id"]):
            m["external_id"], m["at"], m["check"] = known["external_id"], known["at"], known["check"]
    return {
        **row,
        "kind": issue.kind,
        "cause": issue.cause,
        "found_at": _iso(issue.created_at),
        "verified_at": _iso(issue.verified_at),
        "escalated_at": _iso(issue.escalated_at),
        "escalated_version": issue.escalated_version,
        "resolved_at": _iso(issue.resolved_at),
        "resolved_by": issue.resolved_by,
        "resolved_note": issue.resolved_note,
        # a person put it back in the loop after resolving it (Reopen): who and when
        "reopened_manually_by": issue.reopened_manually_by,
        "reopened_manually_at": _iso(issue.reopened_manually_at),
        "members": grouped,
        "evidence_total": len(members),
        "attempts": attempts,
        "live_checks": live,
        "call_names": {str(k): v for k, v in names.items()},
    }


def issue_rows(facts: Facts) -> list[LedgerIssue]:
    """Every issue in scope: needs a person first, then the ones in progress, then closed; newest first in each."""
    rows = [issue_row(facts, i) for i in facts.issues]
    rows.sort(key=lambda r: r["updated_at"] or "", reverse=True)
    rows.sort(key=lambda r: 0 if r["state"] == "escalated" else 2 if r["state"] in ("closed", "resolved") else 1)
    return rows


def unanalyzed(facts: Facts) -> int:
    """Failed production conversations no issue cites and diagnosis has not already read: the agent page's detect count,
    summed over agents."""
    when = func.coalesce(CallLog.call_started_at, CallLog.created_at)
    cited = set(facts.by_call)
    total = 0
    for aid, agent in facts.agents.items():
        ids = facts.db.scalars(
            select(CallLog.id)
            .where(CallLog.project_id == agent.project_id, CallLog.agent_id == aid, CallLog.success.is_(False), production(),
                   *((facts.window.current(CallLog.started_at.expression),) if facts.window else ()))  # the summary's window, when it has one
            .order_by(when.desc(), CallLog.id.desc())
            .limit(50)  # the agent page reads its newest 50 failing conversations
        ).all()
        fresh = [c for c in ids if c not in cited]
        total += len(fresh) - len(loop_stages._examined(facts.db, fresh))
    return total


def scored(facts: Facts, days: int = SCORED_DAYS) -> LedgerScored:
    """Production conversations linked to an agent with a completed (ok) score in the last `days` days, and how many of
    them failed. `left_out` says what the loop does not count, so its numbers can be squared with the Overview's:
    production conversations of the same window with no agent (`no_agent`) or linked but with no completed score
    (`no_score`), and failing production conversations of any date with no agent (`failed_no_agent`, the ones missing
    from the loop's total). With one agent in scope a conversation with no agent belongs to none, so those are 0."""
    when = CallLog.started_at
    # the window Overview's tiles count (windows.py), not a rolling days x 24 h; a result counts as /monitor counts it
    since = windows.for_project(facts.db.get(Project, facts.project_id), days).start
    has_score = score_store.scored_calls()
    count = lambda *where: int(facts.db.scalar(select(func.count(CallLog.id)).where(CallLog.project_id == facts.project_id, production(), *where)) or 0)  # noqa: E731
    left_out: LedgerLeftOut = {"no_agent": 0, "no_score": 0, "failed_no_agent": 0}
    if facts.agent_id is None:
        left_out["no_agent"] = count(CallLog.agent_id.is_(None), when >= since)
        left_out["failed_no_agent"] = count(CallLog.agent_id.is_(None), CallLog.success.is_(False))
    if not facts.agents:
        return {"scored": 0, "flagged": 0, "left_out": left_out}
    agents = CallLog.agent_id.in_(list(facts.agents))
    # correlated NOT EXISTS, not NOT IN over every score in the database: Postgres can plan it as an anti-join
    scored_ok = score_store.has_counting_result()
    left_out["no_score"] = count(agents, when >= since, ~scored_ok)
    base = (
        select(func.count(CallLog.id), func.sum(case((CallLog.success.is_(False), 1), else_=0)))
        .where(agents, production(), when >= since, CallLog.id.in_(has_score))
    )
    n, failed = facts.db.execute(base).one()
    return {"scored": int(n or 0), "flagged": int(failed or 0), "left_out": left_out}


def issue_summary(facts: Facts, rows: Optional[list[LedgerIssue]] = None) -> LedgerIssueSummary:
    """The Loop page's headline: issues by where they stand, and the conversations feeding the loop."""
    rows = issue_rows(facts) if rows is None else rows
    explained = sum(1 for c in facts.calls if c.id in facts.by_call)
    count = lambda *states: sum(1 for r in rows if r["state"] in states)  # noqa: E731
    reached = {k: sum(1 for r in rows if k in r["reached"]) for k in STATIONS}
    return {
        "total": len(rows),
        "closed": count("closed", "resolved"),
        # of those, resolved by a person rather than confirmed in production
        "resolved": count("resolved"),
        # confirmed in production by live conversations: what the fix rate counts (a person's resolution is not one)
        "confirmed": count("closed"),
        "released": count("confirming"),
        "ready": count("ready"),
        "in_uat": count("uat"),
        "fix": count("fix"),
        "open": count("open", "back"),
        "escalated": count("escalated"),
        # came back after a release and not closed since
        "reopened": sum(1 for r in rows if r["reopened"] and r["state"] not in ("closed", "resolved")),
        "in_progress": count("back", "open", "fix", "uat", "ready", "confirming"),
        "reached": reached,
        "unanalyzed": unanalyzed(facts),
        # "Root causes … from N conversations": the conversations the root causes were read from that the loop still
        # counts as failing. A cited one that passes now (re-scored, or its only failing metric switched off) leaves this
        # count as it leaves Flagged, so analyzed + unanalyzed never exceeds what is flagged
        "analyzed": explained,
        # of the failing conversations the loop counts (summary total), how many a root cause in scope explains
        "explained": explained,
        **scored(facts, facts.window.days if facts.window else SCORED_DAYS),
        "days": facts.window.days if facts.window else SCORED_DAYS,
        # root causes have no date: the issue counts above are all time, whatever window the conversations use
        "window": "all_time",
    }
