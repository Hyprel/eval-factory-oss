# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Database models.

Object model:

  Project ─┬─ Credential            encrypted provider keys (BYOK)
           ├─ Agent                 the voice agent under test + how to reach it
           │   ├─ AgentVersion      prompt snapshots; one is live, a fix draft carries its round
           │   └─ Issue             a flaw found in failed calls, with evidence
           ├─ Metric                llm_judge | custom_code | deepeval
           ├─ CallLog               production calls (observability)
           ├─ HarvesterRun          intent-harvester pipeline run and the intents it exported
           ├─ Span                  agent traces: OTLP intake and the platform's replays (agent Traces tab)
           ├─ RawPayload            provider payloads as they arrived (PII masked), kept 30 days to parse again
           ├─ PiiPolicy             what intake masks, one per project
           └─ Activity              system logs: traced actions, jobs, warnings and errors (Observability page)
  Score      one metric's verdict on a CallLog
  Feedback   human label on a Score (drives agreement and prompt improvement)

Every table except metric_versions and agent_metric_off has project_id → projects, which is NO ACTION: a project cannot
be deleted while anything points at it. JSON columns are `json`, not `jsonb`, so metadata filters cannot use an index,
except the webhook token expression indexes below.
An integer that names a row without a ForeignKey (and any id inside a JSON column) can point at a deleted one. Accounts,
sessions, organizations and members are the auth server's tables, not these. After changing a
model, add a migration (docs/backend/app/db.md, "Changing the schema").
"""
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, Generic, Literal, NotRequired, Optional, TypedDict, overload

from pydantic import JsonValue
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    FetchedValue,
    ForeignKey,
    Identity,
    Index,
    Integer,
    Sequence,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
    literal_column,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column
from typing_extensions import TypeVar

from .config import settings as app_settings
from .db import Base
from .rca.types import Category, Citation
from .enums import (
    ActivityKind,
    ActivityLevel,
    ActivityStatus,
    AlertEvent,
    AlertStatus,
    ApiKeyScope,
    ArchivedReason,
    Audience,
    CallEnvironment,
    CallStatus,
    Cause,
    Channel,
    CredentialSource,
    DeletionReason,
    DeliveryStatus,
    EnumString,
    EvalRunKind,
    EvalRunStatus,
    EvalState,
    EvalType,
    ExternalIdSource,
    HealthState,
    IssueKind,
    IssueStatus,
    KnowledgeKind,
    MetricRole,
    MetricType,
    PayloadStatus,
    ReopenedBy,
    RunStatus,
    ScoreMetricType,
    ScoreStatus,
    SorActorType,
    SorCategory,
    SimEnvironment,
    SimPurpose,
    SimStatus,
    SourceRunStartedBy,
    SourceRunStatus,
    SpanStatus,
    StartedAtSource,
    TestCaseMode,
    TestExecutionMode,
    TestResultStatus,
    TestRunStatus,
    Trigger,
    VersionSource,
    VersionStatus,
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


RowT = TypeVar("RowT", default=dict[str, Any])


class Dictable(Generic[RowT]):
    """`as_dict()` is the row as the API shows it. A model whose rows routes return names a TypedDict for them,
    `class Agent(Base, Dictable[AgentRow])`, and tests/test_row_types.py checks it against the table's columns. A model
    without one gives a plain dict. With `exclude` the row has fewer keys than its TypedDict, so that is a plain dict."""

    _hidden: tuple[str, ...] = ()

    @overload
    def as_dict(self) -> RowT: ...
    @overload
    def as_dict(self, exclude: tuple[str, ...]) -> dict[str, Any]: ...
    def as_dict(self, exclude: tuple[str, ...] = ()) -> Any:
        out = {}
        for attr in self.__mapper__.column_attrs:  # type: ignore[attr-defined]
            name = attr.columns[0].name  # API name; differs from the attribute for `metadata`
            if name in self._hidden or name in exclude:
                continue
            val = getattr(self, attr.key)
            if isinstance(val, datetime):
                val = val.isoformat()
            out[name] = val
        return out


def pk() -> Mapped[int]:
    return mapped_column(Integer, primary_key=True, autoincrement=True)


def created() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), default=utcnow)


class ProjectRow(TypedDict):
    id: int
    name: str
    org_id: Optional[str]
    settings: dict[str, Any]
    timezone: str
    created_at: str


class Project(Base, Dictable[ProjectRow]):
    """Everything else hangs off a project. Who may open it is Better Auth's organization `org_id` and its members."""

    __tablename__ = "projects"
    _hidden = ("retention_days",)
    __table_args__ = (Index("ix_projects_org_id", "org_id", unique=True),)
    id: Mapped[int] = pk()
    name: Mapped[str] = mapped_column(String(200))
    # Better Auth organization id; set the first time a member opens the project
    org_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    # {judge_llm:{provider,model}}
    settings: Mapped[dict] = mapped_column(JSON, default=dict)
    # IANA time zone the project's days are counted in (windows.py): where "today" starts on Overview, Online evals and
    # Conversations. Existing projects get the default when the column is added (a migration).
    timezone: Mapped[str] = mapped_column(String(64), default=app_settings.timezone_default, server_default=app_settings.timezone_default, nullable=False)
    retention_days: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # None: conversations are kept
    created_at: Mapped[datetime] = created()


class ApiKeyRow(TypedDict):
    id: int
    project_id: int
    name: str
    prefix: str
    scope: ApiKeyScope
    last_used_at: Optional[str]
    created_at: str


class ApiKey(Base, Dictable[ApiKeyRow]):
    __tablename__ = "api_keys"
    _hidden = ("key_hash",)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    prefix: Mapped[str] = mapped_column(String(16))
    scope: Mapped[ApiKeyScope] = mapped_column(EnumString(ApiKeyScope, 20), default=ApiKeyScope.INGEST, server_default="ingest")
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = created()


class CredentialRow(TypedDict):
    id: int
    project_id: int
    provider: str
    name: str
    hint: str
    meta: dict[str, Any]
    source: CredentialSource
    created_at: str


class Credential(Base, Dictable[CredentialRow]):
    __tablename__ = "credentials"
    _hidden = ("secret_enc",)
    __table_args__ = (UniqueConstraint("project_id", "provider", "name"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    provider: Mapped[str] = mapped_column(String(40), index=True)
    name: Mapped[str] = mapped_column(String(200), default="default")
    secret_enc: Mapped[str] = mapped_column(Text)
    hint: Mapped[str] = mapped_column(String(40), default="")
    meta: Mapped[dict] = mapped_column(JSON, default=dict)  # base_url, account_sid, phone_number ...
    source: Mapped[CredentialSource] = mapped_column(EnumString(CredentialSource, 20), default=CredentialSource.UI)  # ui | env
    created_at: Mapped[datetime] = created()


# An ElevenLabs or Sarvam webhook address carries a token that is kept in `meta` of the project's `elevenlabs_webhook` or
# `sarvam_webhook` row, and the route finds the row from it. The lookup repeats the index's expression and provider as
# literals (a bound parameter would not let Postgres match the index in a plan that is reused): the two webhook routers
# import these.
CREDENTIAL_HOOK_TOKEN = Credential.meta.op("->>", return_type=String)(literal_column("'token'"))
IS_ELEVENLABS_HOOK = Credential.provider == literal_column("'elevenlabs_webhook'")
IS_SARVAM_HOOK = Credential.provider == literal_column("'sarvam_webhook'")
Index("ix_credentials_elevenlabs_webhook_token", CREDENTIAL_HOOK_TOKEN, postgresql_where=IS_ELEVENLABS_HOOK)
Index("ix_credentials_sarvam_webhook_token", CREDENTIAL_HOOK_TOKEN, postgresql_where=IS_SARVAM_HOOK)


class AgentRow(TypedDict):
    id: int
    project_id: int
    name: str
    description: str
    language: str
    provider: str
    provider_config: dict[str, Any]
    credential_id: Optional[int]
    loop_jobs: dict[str, Any]
    platform_prompt: Optional[str]
    created_at: str
    updated_at: str


class Agent(Base, Dictable[AgentRow]):
    __tablename__ = "agents"
    _hidden = ("channel", "metrics_on_at")
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    # What the agent is supposed to do: its prompt or a plain description. Judges and generators read this.
    description: Mapped[str] = mapped_column(Text, default="")
    language: Mapped[str] = mapped_column(String(20), default="en")
    # vapi | elevenlabs | bolna | phone | openai_chat | mock
    provider: Mapped[str] = mapped_column(String(40), default="vapi")
    channel: Mapped[Channel] = mapped_column(EnumString(Channel, 10), default=Channel.VOICE, server_default="voice")
    # vapi: {assistant_id}; elevenlabs: {agent_id}; bolna: {agent_id, webhook_token}
    provider_config: Mapped[dict] = mapped_column(JSON, default=dict)
    credential_id: Mapped[Optional[int]] = mapped_column(ForeignKey("credentials.id", ondelete="SET NULL"), nullable=True)
    # the loop's background jobs: {"diagnose" | "fix": {status, started_at, finished_at, text, error}}
    loop_jobs: Mapped[dict] = mapped_column(JSON, default=dict)
    # {metric id: when this project-wide metric was last switched on for this agent}; for the project: Metric.switched_on_at
    metrics_on_at: Mapped[Optional[dict[str, str]]] = mapped_column(JSON, nullable=True)
    # the prompt on the platform as of our last Sync from it or publish to it; a different prompt there now means it was
    # edited on the platform, and publishing warns (None: never synced or published, nothing to compare with)
    platform_prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default=None)
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


# The same for a Bolna agent's webhook token, kept in `provider_config` (routers/calls_intake.py imports these two).
BOLNA_HOOK_TOKEN = Agent.provider_config.op("->>", return_type=String)(literal_column("'webhook_token'"))
IS_BOLNA = Agent.provider == literal_column("'bolna'")
Index("ix_agents_bolna_webhook_token", BOLNA_HOOK_TOKEN, postgresql_where=IS_BOLNA)


class FixHunk(TypedDict):
    """One edit of a fix round's patch (fixer.propose). Older rows have no target, why or moved_from."""

    issue_id: int
    before: str
    after: str
    target: NotRequired[Literal["prompt", "first_message"]]  # prompt when left out
    why: NotRequired[str]
    moved_from: NotRequired[int]  # the issue the drafter filed it under, when its evidence belongs to another selected issue


class SetAsideHunk(TypedDict):
    """A proposed edit that was not applied: outside the chosen issues, a line not in the prompt, or a suggestion (no issue)."""

    issue_id: Optional[int]
    before: str
    after: str
    set_aside: str  # why
    target: NotRequired[Literal["prompt", "first_message"]]
    why: NotRequired[str]
    moved_from: NotRequired[int]


class AgentVersionRow(TypedDict):
    id: int
    project_id: int
    agent_id: int
    number: int
    prompt: str
    status: VersionStatus
    source: VersionSource
    note: str
    issue_ids: list[int]
    hunks: list[FixHunk]
    rationale: str
    set_aside: list[SetAsideHunk]
    first_message: Optional[str]
    test: dict[str, Any]
    released_at: Optional[str]
    created_by: str
    released_by: str
    base_prompt: Optional[str]
    created_at: str


class AgentVersion(Base, Dictable[AgentVersionRow]):
    """A snapshot of the agent's prompt. A fix round records its patch and scorecard on the draft it produced."""

    __tablename__ = "agent_versions"
    __table_args__ = (UniqueConstraint("agent_id", "number"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    number: Mapped[int] = mapped_column(Integer)
    prompt: Mapped[str] = mapped_column(Text, default="")
    # draft | live | retired (was live once) | set_aside (a loop draft whose issues all left it; never released)
    status: Mapped[VersionStatus] = mapped_column(EnumString(VersionStatus, 20), default=VersionStatus.DRAFT)
    # manual | fix
    source: Mapped[VersionSource] = mapped_column(EnumString(VersionSource, 20), default=VersionSource.MANUAL)
    note: Mapped[str] = mapped_column(String(300), default="")
    # The loop's round, only on source="fix": the issues it targets (ids, no foreign key), the patch and the scorecard.
    issue_ids: Mapped[list] = mapped_column(JSON, default=list)
    # [{issue_id, before, after}]
    hunks: Mapped[list] = mapped_column(JSON, default=list)
    rationale: Mapped[str] = mapped_column(Text, default="")
    # edits the drafter proposed that were not applied: [{issue_id, before, after, why, set_aside: reason}]
    set_aside: Mapped[list] = mapped_column(JSON, default=list)
    # the agent's opening line (ElevenLabs first_message) this version sets; None leaves the platform's line alone
    first_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default=None)
    # {call_ids, control_ids, rows: [{issue_id, title, passed, total, failing}], controls: {passed, total, regressions}}
    test: Mapped[dict] = mapped_column(JSON, default=dict)
    # when this version went to production; the live checks that close an issue count from here
    released_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    # who made this version (drafted the fix, edited or synced the prompt, rolled back) and who made it current
    created_by: Mapped[str] = mapped_column(String(200), default="")
    released_by: Mapped[str] = mapped_column(String(200), default="")
    # a loop draft: the prompt its changes were made on (the agent's prompt when it was drafted); stale once that changes
    base_prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default=None)
    created_at: Mapped[datetime] = created()


class IssueEvidence(TypedDict):
    """A conversation that shows the problem, and where. Rows written before the loop listed every metric a conversation failed have no metrics."""

    call_id: int
    quote: str
    span: str
    note: str
    metrics: NotRequired[list[str]]  # every metric the conversation failed for this cause


class RootCauseResult(TypedDict):
    """What the analysis found on one conversation. With `error` set the model gave no answer, and nothing else is."""

    call_id: int
    metric: str
    check_really_failed: Optional[bool]
    cause: Optional[Cause]
    runner_up: Optional[Cause]
    evidence: str
    evidence_verified: bool  # the quote is in the record or the instructions, word for word
    reason: str
    next_step: str
    error: str


class RootCauseReview(TypedDict):
    """A person's verdict on one analysis."""

    cause: Cause  # what the analysis said
    correct: bool
    actual_cause: Optional[Cause]
    by: str
    at: str


class RootCause(TypedDict):
    """Why an issue happens, for a person to read: nothing in the loop acts on it (root_cause.py)."""

    cause: Cause
    runner_up: Optional[Cause]
    reason: str
    evidence: str
    evidence_verified: bool
    next_step: str
    results: list[RootCauseResult]  # one per conversation, newest first
    model: str
    analysed_at: str
    review: Optional[RootCauseReview]  # of this analysis
    past_reviews: list[RootCauseReview]  # of the analyses before it
    # from an analysis that read the agent's code; absent from the others
    category: NotRequired[Category]
    citations: NotRequired[list[Citation]]
    repository: NotRequired[str]


class IssueRow(TypedDict):
    id: int
    project_id: int
    agent_id: int
    title: str
    kind: IssueKind
    cause: str
    metric_id: Optional[int]
    metric_name: str
    status: IssueStatus
    evidence: list[IssueEvidence]
    verified_at: Optional[str]
    reopened: Optional[int]
    escalated_reason: Optional[str]
    escalated_at: Optional[str]
    escalated_version: Optional[int]
    escalated_by: Optional[str]
    reopened_by: Optional[ReopenedBy]
    resolved_at: Optional[str]
    resolved_by: Optional[str]
    resolved_note: Optional[str]
    reopened_manually_at: Optional[str]
    reopened_manually_by: Optional[str]
    root_cause: Optional[RootCause]
    created_at: str
    updated_at: str


class Issue(Base, Dictable[IssueRow]):
    """A problem found in one or more failed calls. This is what the loop fixes."""

    __tablename__ = "issues"
    __table_args__ = (UniqueConstraint("agent_id", "cause", "metric_name"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(200))
    # business | technical
    kind: Mapped[IssueKind] = mapped_column(EnumString(IssueKind, 20), default=IssueKind.BUSINESS)
    cause: Mapped[str] = mapped_column(String(80))
    metric_id: Mapped[Optional[int]] = mapped_column(ForeignKey("metrics.id", ondelete="SET NULL"), nullable=True)
    metric_name: Mapped[str] = mapped_column(String(200), default="")
    # open | fixed (released, being watched on live conversations) | verified (closed) | escalated (needs a person) |
    # resolved (a person resolved it outside the loop; closed without a release)
    status: Mapped[IssueStatus] = mapped_column(EnumString(IssueStatus, 20), default=IssueStatus.OPEN)
    # [{call_id, quote, span}] — the calls that show this problem and where (call_id: no foreign key)
    evidence: Mapped[list] = mapped_column(JSON, default=list)
    verified_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    # how many times a released fix failed on a live conversation and the issue came back
    reopened: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, default=0)
    # set aside for a person (status escalated): why, when, and the draft it was taken out of (none if no draft had it)
    escalated_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    escalated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    escalated_version: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    # who handed it to a person ("automatic chain" or a member's email); None before this was recorded
    escalated_by: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, default=None)
    # "prompt" when a prompt change (Setup edit, Sync, rollback) took its released fix out and so reopened it; a later
    # prompt change that brings the fix back puts it under watch again. None otherwise.
    reopened_by: Mapped[Optional[ReopenedBy]] = mapped_column(EnumString(ReopenedBy, 20), nullable=True, default=None)
    # status resolved: a person marked an issue they had been handed as resolved: who, when, and their note
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, default=None)
    resolved_by: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, default=None)
    resolved_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default=None)
    # a person put a resolved issue back in the loop by hand ("Reopen"): who and when
    reopened_manually_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, default=None)
    reopened_manually_by: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, default=None)
    # why it happens and who should fix it: advice for a person, which nothing in the loop reads (root_cause.py)
    root_cause: Mapped[Optional[RootCause]] = mapped_column(JSON(none_as_null=True), nullable=True, default=None)
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class SimLogLine(TypedDict):
    at: str
    text: str


class SimRunRow(TypedDict):
    id: int
    project_id: int
    agent_id: int
    environment: SimEnvironment
    purpose: SimPurpose
    version_number: Optional[int]
    scenario: str
    script: list[str]
    variables: dict[str, Any]
    source_call_id: Optional[int]
    status: SimStatus
    log: list[SimLogLine]
    external_id: str
    call_log_id: Optional[int]
    error: str
    created_at: str
    finished_at: Optional[str]


class SimRun(Base, Dictable[SimRunRow]):
    """One simulated voice call: a caller we voice phones the agent, and the call comes back as a conversation."""

    __tablename__ = "sim_runs"
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    # production: the agent customers reach | uat: its test copy, carrying a draft prompt
    environment: Mapped[SimEnvironment] = mapped_column(EnumString(SimEnvironment, 20), default=SimEnvironment.PRODUCTION)
    # manual | uat (part of a draft's UAT run) | confirm (a live check after a release)
    purpose: Mapped[SimPurpose] = mapped_column(EnumString(SimPurpose, 20), default=SimPurpose.MANUAL)
    version_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    scenario: Mapped[str] = mapped_column(Text, default="")
    script: Mapped[list] = mapped_column(JSON, default=list)  # caller lines to say word for word, when given
    variables: Mapped[dict] = mapped_column(JSON, default=dict)  # values the agent's platform expects with a call
    source_call_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # the conversation being replayed (no foreign key)
    # queued | calling | importing | scoring | done | failed
    status: Mapped[SimStatus] = mapped_column(EnumString(SimStatus, 20), default=SimStatus.QUEUED)
    log: Mapped[list] = mapped_column(JSON, default=list)
    external_id: Mapped[str] = mapped_column(String(200), default="")
    call_log_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # the conversation this run produced (no foreign key)
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = created()
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class AlertRuleRow(TypedDict):
    id: int
    project_id: int
    name: str
    metric_id: int
    agent_id: Optional[int]
    window_hours: int
    threshold: float
    min_evaluations: int
    enabled: bool
    webhook_url: str
    last_fired_at: Optional[str]
    last_error: str
    created_at: str


class AlertRule(Base, Dictable[AlertRuleRow]):
    """Online-eval alert: a metric's pass rate on production calls drops below a threshold."""

    __tablename__ = "alert_rules"
    # the stored states are only what the last check saw; an answer reports the current one
    _hidden = ("last_status", "last_state", "last_checked_at", "noticed_state")
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    metric_id: Mapped[int] = mapped_column(ForeignKey("metrics.id", ondelete="CASCADE"), index=True)
    agent_id: Mapped[Optional[int]] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=True)
    window_hours: Mapped[int] = mapped_column(Integer, default=24)
    threshold: Mapped[float] = mapped_column(Float, default=0.9)
    min_evaluations: Mapped[int] = mapped_column(Integer, default=10)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    webhook_url: Mapped[str] = mapped_column(String(1000), default="")
    last_status: Mapped[AlertStatus] = mapped_column(EnumString(AlertStatus, 20), default=AlertStatus.UNCHECKED)
    last_fired_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = created()
    last_state: Mapped[Optional[HealthState]] = mapped_column(EnumString(HealthState, 20), nullable=True)  # at the last check
    last_checked_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    noticed_state: Mapped[Optional[HealthState]] = mapped_column(EnumString(HealthState, 20), nullable=True)  # a notice was sent for it


class AlertDelivery(Base):
    """One notice an alert sent, or tried to (services/alerts.py)."""

    __tablename__ = "alert_deliveries"
    __table_args__ = (Index("ix_alert_deliveries_alert", "alert_id", "id"),)
    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    alert_id: Mapped[int] = mapped_column(ForeignKey("alert_rules.id", ondelete="CASCADE"))
    event: Mapped[AlertEvent] = mapped_column(EnumString(AlertEvent, 20))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, server_default=func.now())
    status: Mapped[DeliveryStatus] = mapped_column(EnumString(DeliveryStatus, 20))
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    last_error: Mapped[str] = mapped_column(Text, default="", server_default="")
    # the message as it was when the alert called for it, so a later try says the same
    body: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)


class AgentMetricOff(Base):
    """A project-wide metric switched off for one agent. Without a row here it runs on every agent's conversations."""

    __tablename__ = "agent_metric_off"
    __table_args__ = (UniqueConstraint("agent_id", "metric_id"),)
    id: Mapped[int] = pk()
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    metric_id: Mapped[int] = mapped_column(ForeignKey("metrics.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = created()


METRIC_TYPES = tuple(MetricType)  # our judge prompt, sandboxed code, a DeepEval metric, a model's fields judged by code


class ExtractionField(TypedDict):
    """One field an extract_code metric has a model fill before its code decides."""

    name: str
    type: Literal["string", "number", "boolean", "date", "enum", "list"]
    description: str
    enum_values: NotRequired[list[str]]


class MetricRow(TypedDict):
    id: int
    project_id: int
    agent_id: Optional[int]
    name: str
    slug: str
    description: str
    type: MetricType
    eval_type: EvalType
    enum_values: list[str]
    prompt: str
    code: str
    trigger: Trigger
    trigger_prompt: str
    trigger_code: str
    pass_condition: dict[str, Any]
    model: dict[str, Any]
    enabled: bool
    version: int
    builtin_key: Optional[str]
    category: str
    criteria: str
    role: MetricRole
    uses_knowledge: bool
    extraction: list[ExtractionField]
    created_at: str
    updated_at: str


class Metric(Base, Dictable[MetricRow]):
    __tablename__ = "metrics"
    _hidden = ("scoring_version", "archived_at", "switched_on_at")
    __table_args__ = (UniqueConstraint("project_id", "slug"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    agent_id: Mapped[Optional[int]] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=True)
    name: Mapped[str] = mapped_column(String(200))
    slug: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    type: Mapped[MetricType] = mapped_column(EnumString(MetricType, 20), default=MetricType.LLM_JUDGE)  # one of METRIC_TYPES
    eval_type: Mapped[EvalType] = mapped_column(EnumString(EvalType, 20), default=EvalType.BINARY)  # binary | score | numeric | enum
    enum_values: Mapped[list] = mapped_column(JSON, default=list)
    prompt: Mapped[str] = mapped_column(Text, default="")
    code: Mapped[str] = mapped_column(Text, default="")
    # always | automatic (judge decides relevance) | custom (trigger_prompt) | code (trigger_code)
    trigger: Mapped[Trigger] = mapped_column(EnumString(Trigger, 20), default=Trigger.ALWAYS)
    trigger_prompt: Mapped[str] = mapped_column(Text, default="")
    trigger_code: Mapped[str] = mapped_column(Text, default="")
    pass_condition: Mapped[dict] = mapped_column(JSON, default=dict)  # {op, value}
    model: Mapped[dict] = mapped_column(JSON, default=dict)  # optional judge override {provider, model}
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # when it last began to score conversations it had not: switched on, or applied to more agents
    switched_on_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    builtin_key: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    category: Mapped[str] = mapped_column(String(60), default="")
    # custom criteria in plain English, for DeepEval's ConversationalGEval (`type = "deepeval"`, prompt names it)
    criteria: Mapped[str] = mapped_column(Text, default="")
    role: Mapped[MetricRole] = mapped_column(EnumString(MetricRole, 20), default=MetricRole.OBSERVATIONAL, server_default="observational")
    uses_knowledge: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))  # judged with the knowledge base
    extraction: Mapped[list] = mapped_column(JSON, default=list, server_default=FetchedValue())  # extract_code: list[ExtractionField]
    # the version whose results dashboards count; None reads as `version`
    scoring_version: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    archived_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class MetricVersionRow(TypedDict):
    id: int
    metric_id: int
    version: int
    snapshot: dict[str, Any]
    note: str
    created_at: str


class MetricVersion(Base, Dictable[MetricVersionRow]):
    __tablename__ = "metric_versions"
    __table_args__ = (Index("uq_metric_versions_metric_version", "metric_id", "version", unique=True),)
    id: Mapped[int] = pk()
    metric_id: Mapped[int] = mapped_column(ForeignKey("metrics.id", ondelete="CASCADE"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    snapshot: Mapped[dict] = mapped_column(JSON)
    note: Mapped[str] = mapped_column(String(300), default="")
    created_at: Mapped[datetime] = created()


class TranscriptTurn(TypedDict):
    """One turn of a conversation, as every intake path writes it (transcript.py). A turn of another source may lack a time."""

    role: str  # agent | caller | human_agent | system | tool_call | tool_result
    content: str
    start_time: NotRequired[Optional[float]]  # seconds from the start of the call
    end_time: NotRequired[Optional[float]]  # None: the turn's end is not known (ElevenLabs gives only its start)
    data: NotRequired[Annotated[dict[str, Any], "a tool turn's own data: {id, name, arguments}, or {id, name, result, is_error?}; a forwarder's own tool turns keep what they sent"]]
    language: NotRequired[str]  # Sarvam: the language the turn was spoken in
    indic_text: NotRequired[str]  # Sarvam's webhook: the turn in its own script; `content` is then the English text


class PiiPolicy(Base):
    """A project's PII masking choices (routers/pii_policy.py). No row: preset "default", version 0."""

    __tablename__ = "pii_policies"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), unique=True)
    policy: Mapped[dict[str, Any]] = mapped_column(JSON)  # the knobs as saved
    version: Mapped[int] = mapped_column(Integer)  # starts at 1, +1 on every PUT
    updated_at: Mapped[datetime] = created()


class CallLogRow(TypedDict):
    id: int
    project_id: int
    agent_id: Optional[int]
    source: str
    external_id: str
    status: CallStatus
    success: Optional[bool]
    unscored: int
    transcript: list[TranscriptTurn]
    duration_s: float
    ended_reason: str
    recording_url: str
    customer_number: str
    latency: dict[str, Any]
    metadata: dict[str, Any]
    dynamic_variables: dict[str, Any]
    error: str
    environment: CallEnvironment
    call_started_at: Optional[str]
    created_at: str


class CallLog(Base, Dictable[CallLogRow]):
    """A production call sent in for evaluation."""

    __tablename__ = "call_logs"
    _hidden = ("recording_path", "intake", "agent_snapshot", "started_at", "started_at_source", "agent_version", "channel", "capabilities",
               "content_version", "last_ingested_at", "external_id_source", "tags", "context_snapshot_id")
    __table_args__ = (UniqueConstraint("project_id", "source", "external_id"), Index("ix_call_logs_project_external", "project_id", "external_id"),
                      Index("ix_call_logs_context_snapshot", "context_snapshot_id"))
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    agent_id: Mapped[Optional[int]] = mapped_column(ForeignKey("agents.id", ondelete="SET NULL"), nullable=True, index=True)
    source: Mapped[str] = mapped_column(String(30), default="api")  # api | vapi | elevenlabs | bolna | otel
    external_id: Mapped[str] = mapped_column(String(200), default=lambda: f"call-{uuid.uuid4()}")  # the platform's id; a repeat overwrites the row
    external_id_source: Mapped[ExternalIdSource] = mapped_column(EnumString(ExternalIdSource, 20), default=ExternalIdSource.PROVIDED,
                                                               server_default="provided")
    tags: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list, server_default="{}")
    status: Mapped[CallStatus] = mapped_column(EnumString(CallStatus, 20), default=CallStatus.RECEIVED)  # transcribing | received | evaluating | completed | failed | stored (not scored)
    # True passed | False failed | None: incomplete when unscored > 0, else not scored (eval/verdict.py)
    success: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    # metrics with a pass rule whose result errored (judge or code failure): neither a pass nor a fail
    unscored: Mapped[int] = mapped_column(Integer, default=0)
    transcript: Mapped[list] = mapped_column(JSON, default=list)  # [{role, content, start_time, end_time}]
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    ended_reason: Mapped[str] = mapped_column(String(80), default="")
    recording_url: Mapped[str] = mapped_column(String(1000), default="")
    # our own copy, once fetched or uploaded: a gs:// or s3:// URI with RECORDINGS_BUCKET, else a path under data/recordings/
    recording_path: Mapped[str] = mapped_column(String(500), default="")
    customer_number: Mapped[str] = mapped_column(String(60), default="")  # personal data, in plain text
    latency: Mapped[dict] = mapped_column(JSON, default=dict)
    call_metadata: Mapped[dict] = mapped_column("metadata", JSON, default=dict)  # drives the Monitor breakdowns and filters
    dynamic_variables: Mapped[dict] = mapped_column(JSON, default=dict)
    # what the agent ran on during this call, as its platform reported it: {system_prompt, model, assistant_version, tools}
    # (vapi.agent_snapshot); None when it did not say. Long, so it is read only when asked for, and routes never return it
    agent_snapshot: Mapped[Optional[dict]] = mapped_column(JSON(none_as_null=True), nullable=True, default=None, deferred=True)
    error: Mapped[str] = mapped_column(Text, default="")
    # "production" or "unknown": a customer conversation | "uat": a test call against the agent's UAT copy | "simulation": a
    # check call or replay of the loop (simulation.py), never counted as customer traffic
    environment: Mapped[CallEnvironment] = mapped_column(EnumString(CallEnvironment, 20), nullable=False, server_default="unknown")
    # the time shown and filtered on is coalesce(call_started_at, created_at); no index covers it
    call_started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    # sent through the intake API (/calls/add, observe, OTLP), so an Ingest key may send it again; False once a sync, a
    # platform's webhook, the loop or the demo wrote it; None: stored before this was recorded (calls.from_intake)
    intake: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = created()
    # when the conversation began, frozen at the first write: it is the ClickHouse partition and the date filter
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False,
                                                 default=lambda context: context.get_current_parameters().get("call_started_at") or utcnow())
    started_at_source: Mapped[StartedAtSource] = mapped_column(
        EnumString(StartedAtSource, 10), nullable=False,
        default=lambda context: StartedAtSource.PROVIDED if context.get_current_parameters().get("call_started_at") else StartedAtSource.RECEIVED)
    agent_version: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    channel: Mapped[Channel] = mapped_column(EnumString(Channel, 10), default=Channel.VOICE, server_default="voice")
    capabilities: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list, server_default="{}")
    # the version of the steps in ClickHouse that readers see; 0: not copied there yet
    content_version: Mapped[int] = mapped_column(BigInteger, default=0, server_default=text("0"))
    last_ingested_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    # the prompt and knowledge in force when it was first stored: every later scoring reads them (services/context.py)
    context_snapshot_id: Mapped[Optional[int]] = mapped_column(BigInteger, ForeignKey("context_snapshots.id", ondelete="SET NULL"), nullable=True)


# A conversation's time per project (windows.stamp()): the newest one (monitor._latest_call_at) and the period filters
# read it from the index instead of scanning the project's calls.
Index("ix_call_logs_project_stamp", CallLog.project_id, func.coalesce(CallLog.call_started_at, CallLog.created_at))
Index("ix_call_logs_project_started", CallLog.project_id, CallLog.started_at.desc(), CallLog.id.desc())
CONTENT_VERSION = Sequence("content_version_seq", data_type=BigInteger, metadata=Base.metadata)


def identity() -> Mapped[int]:
    return mapped_column(BigInteger, Identity(always=True), primary_key=True)


def now_default() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), default=utcnow, server_default=func.now())


class KnowledgeText(TypedDict):
    """A knowledge document as a judge reads it."""

    doc_id: int
    name: str
    text: str


class ContextSnapshot(Base):
    """What an agent ran on: its prompt and knowledge, as they were. Rows are never changed. `agent_id` has no foreign
    key: a deleted agent's snapshot stays while a conversation points at it."""

    __tablename__ = "context_snapshots"
    __table_args__ = (UniqueConstraint("project_id", "agent_id", "sha256", name="uq_context_snapshots_agent_sha256", postgresql_nulls_not_distinct=True),)
    id: Mapped[int] = identity()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    agent_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    sha256: Mapped[str] = mapped_column(String(64))
    agent_prompt: Mapped[str] = mapped_column(Text, default="", server_default="")
    knowledge: Mapped[list] = mapped_column(JSON, default=list, server_default=FetchedValue())  # list[KnowledgeText]
    created_at: Mapped[datetime] = now_default()


class KnowledgeDocument(Base):
    """A document of an agent's knowledge base: its extracted, masked text. The file itself is not kept."""

    __tablename__ = "knowledge_documents"
    __table_args__ = (Index("ix_knowledge_documents_agent", "agent_id", "id"),)
    id: Mapped[int] = identity()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(200))
    kind: Mapped[KnowledgeKind] = mapped_column(EnumString(KnowledgeKind, 10))
    text: Mapped[str] = mapped_column(Text)
    bytes: Mapped[int] = mapped_column(Integer)  # of the text, in UTF-8
    sha256: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = now_default()


class ConversationSource(Base):
    """Every way one conversation reached us (webhook, API, OpenTelemetry, a pull)."""

    __tablename__ = "conversation_sources"
    conversation_id: Mapped[int] = mapped_column(ForeignKey("call_logs.id", ondelete="CASCADE"), primary_key=True)
    source: Mapped[str] = mapped_column(String(30), primary_key=True)
    first_seen_at: Mapped[datetime] = now_default()
    last_seen_at: Mapped[datetime] = now_default()


class DeletedConversation(Base):
    """A conversation that was deleted, so it is not recreated by a resend. Holds a hash of its external id, never the id."""

    __tablename__ = "deleted_conversations"
    __table_args__ = (Index("ix_deleted_conversations_ref", "project_id", "source", "external_id_sha256"),
                      Index("ix_deleted_conversations_unpurged", "deleted_at", postgresql_where=text("purged_at IS NULL")))
    id: Mapped[int] = identity()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    source: Mapped[str] = mapped_column(String(30), default="", server_default="")
    external_id_sha256: Mapped[str] = mapped_column(String(64))
    conversation_id: Mapped[int] = mapped_column(Integer)  # no foreign key: the row is gone
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    reason: Mapped[DeletionReason] = mapped_column(EnumString(DeletionReason, 20))
    deleted_at: Mapped[datetime] = now_default()
    files_removed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    purged_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class EvalRun(Base):
    """One run of the metrics: the day's live run, or one bulk rescore."""

    __tablename__ = "eval_runs"
    __table_args__ = (UniqueConstraint("project_id", "live_key"),)
    id: Mapped[int] = identity()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    kind: Mapped[EvalRunKind] = mapped_column(EnumString(EvalRunKind, 20))
    status: Mapped[EvalRunStatus] = mapped_column(EnumString(EvalRunStatus, 20))
    live_key: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    engine_version: Mapped[str] = mapped_column(String(40))
    metric_versions: Mapped[Any] = mapped_column(JSON)
    scope: Mapped[dict] = mapped_column(JSON, default=dict, server_default=FetchedValue())
    total: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    requested_by: Mapped[str] = mapped_column(String(320), default="", server_default="")
    error: Mapped[str] = mapped_column(Text, default="", server_default="")
    created_at: Mapped[datetime] = now_default()
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class HumanLabel(Base):
    __tablename__ = "human_labels"
    __table_args__ = (Index("uq_human_labels_active", "conversation_id", "metric_id", "metric_version", "reviewer_key", unique=True,
                            postgresql_where=text("archived_at IS NULL")),
                      Index("ix_human_labels_metric", "metric_id", postgresql_where=text("archived_at IS NULL")))
    id: Mapped[int] = identity()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    conversation_id: Mapped[Optional[int]] = mapped_column(ForeignKey("call_logs.id", ondelete="SET NULL"), nullable=True)
    metric_id: Mapped[int] = mapped_column(ForeignKey("metrics.id", ondelete="CASCADE"))
    metric_version: Mapped[int] = mapped_column(Integer)
    reviewer_key: Mapped[str] = mapped_column(String(320))
    reviewer: Mapped[str] = mapped_column(String(320), default="", server_default="")
    reviewer_email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True)
    agrees: Mapped[bool] = mapped_column(Boolean)
    judged_state: Mapped[Optional[EvalState]] = mapped_column(EnumString(EvalState, 20), nullable=True)
    judged_value: Mapped[Any] = mapped_column(JSON, nullable=True)
    expected_value: Mapped[Any] = mapped_column(JSON, nullable=True)
    comment: Mapped[str] = mapped_column(Text, default="", server_default="")
    pinned_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    pinned_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = now_default()
    archived_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    archived_reason: Mapped[Optional[ArchivedReason]] = mapped_column(EnumString(ArchivedReason, 20), nullable=True)


class IssueConversation(Base):
    __tablename__ = "issue_conversations"
    __table_args__ = (Index("ix_issue_conversations_conversation", "conversation_id"),)
    issue_id: Mapped[int] = mapped_column(ForeignKey("issues.id", ondelete="CASCADE"), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("call_logs.id", ondelete="CASCADE"), primary_key=True)
    quote: Mapped[str] = mapped_column(Text, default="", server_default="")
    span: Mapped[str] = mapped_column(String(200), default="", server_default="")
    note: Mapped[str] = mapped_column(Text, default="", server_default="")
    metrics: Mapped[list] = mapped_column(JSON, default=list, server_default=FetchedValue())
    added_at: Mapped[datetime] = now_default()
    detached_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class Source(Base):
    """A pull connector a project set up."""

    __tablename__ = "sources"
    __table_args__ = (UniqueConstraint("project_id", "name"),)
    id: Mapped[int] = mapped_column(Integer, Identity(always=True), primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    agent_id: Mapped[Optional[int]] = mapped_column(ForeignKey("agents.id", ondelete="SET NULL"), nullable=True)
    name: Mapped[str] = mapped_column(String(200))
    connector: Mapped[str] = mapped_column(String(30))
    config: Mapped[dict] = mapped_column(JSON, default=dict, server_default=FetchedValue())  # never a secret
    credential_id: Mapped[Optional[int]] = mapped_column(ForeignKey("credentials.id", ondelete="SET NULL"), nullable=True)
    poll_interval_minutes: Mapped[int] = mapped_column(Integer, default=120, server_default=text("120"))
    quiet_window_minutes: Mapped[int] = mapped_column(Integer, default=20, server_default=text("20"))
    cursor: Mapped[dict] = mapped_column(JSONB)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))
    evaluate: Mapped[bool] = mapped_column(Boolean, default=True, server_default=text("true"))
    created_at: Mapped[datetime] = now_default()


class SourceRun(Base):
    __tablename__ = "source_runs"
    id: Mapped[int] = identity()
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"))
    started_by: Mapped[SourceRunStartedBy] = mapped_column(EnumString(SourceRunStartedBy, 10))
    status: Mapped[SourceRunStatus] = mapped_column(EnumString(SourceRunStatus, 10))
    last_cutoff: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    cutoff: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    accepted: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    updated: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    skipped: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    rejected: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    rejections: Mapped[list] = mapped_column(JSON, default=list, server_default=FetchedValue())
    warnings: Mapped[list] = mapped_column(JSON, default=list, server_default=FetchedValue())
    error: Mapped[str] = mapped_column(Text, default="", server_default="")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    duration_ms: Mapped[int] = mapped_column(Integer)


Index("ix_source_runs_source", SourceRun.source_id, SourceRun.started_at.desc())


class ScoreEvidence(TypedDict):
    """A quote a result rests on: `_evidence` of a metric's code, or `evidence` of the judge's reply. A key left out reads
    as: supporting, a step, no step number, not proven (analytics_store.Quote)."""

    timestamp: NotRequired[str]  # mm:ss
    quote: NotRequired[str]
    role: NotRequired[str]  # violating | supporting | source
    source: NotRequired[str]  # step | prompt | knowledge:<doc_id>
    step_idx: NotRequired[Optional[int]]
    match: NotRequired[str]  # exact | normalized | none
    field: NotRequired[str]  # the extracted field the quote belongs to


class ScoreRow(TypedDict):
    id: int
    project_id: int
    call_log_id: Optional[int]
    metric_id: Optional[int]
    metric_name: str
    metric_slug: str
    metric_version: int
    metric_type: ScoreMetricType
    eval_type: EvalType
    status: ScoreStatus
    value: Optional[JsonValue]
    passed: Optional[bool]
    explanation: str
    evidence: list[ScoreEvidence]
    details: dict[str, Any]
    latency_ms: int
    created_at: str


class Score(Base, Dictable[ScoreRow]):
    """One metric's verdict on one conversation: the biggest table, about 30 rows per conversation."""

    __tablename__ = "scores"
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    call_log_id: Mapped[Optional[int]] = mapped_column(ForeignKey("call_logs.id", ondelete="CASCADE"), nullable=True, index=True)
    metric_id: Mapped[Optional[int]] = mapped_column(ForeignKey("metrics.id", ondelete="SET NULL"), nullable=True, index=True)
    # a copy of the metric as it was, so history stays readable after the metric changes or is deleted
    metric_name: Mapped[str] = mapped_column(String(200))
    metric_slug: Mapped[str] = mapped_column(String(200), default="")
    metric_version: Mapped[int] = mapped_column(Integer, default=1)
    # llm_judge | custom_code | deepeval, or sme: an expert's note on the conversation (no metric)
    metric_type: Mapped[ScoreMetricType] = mapped_column(EnumString(ScoreMetricType, 20), default=ScoreMetricType.LLM_JUDGE)
    eval_type: Mapped[EvalType] = mapped_column(EnumString(EvalType, 20), default=EvalType.BINARY)
    # ok | not_applicable | error
    status: Mapped[ScoreStatus] = mapped_column(EnumString(ScoreStatus, 20), default=ScoreStatus.OK)
    value: Mapped[Any] = mapped_column(JSON, nullable=True)
    passed: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    explanation: Mapped[str] = mapped_column(Text, default="")
    # [{timestamp:"mm:ss", quote:"..."}] and, for checklists, items:[{item, verdict, reason}]
    evidence: Mapped[list] = mapped_column(JSON, default=list)
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = created()


class FeedbackHistoryEntry(TypedDict):
    """A label a newer one replaced (routers/metrics.py, give_feedback)."""

    agrees: bool
    judged_value: Optional[JsonValue]
    expected_value: Optional[JsonValue]
    comment: str
    reviewer: str
    reviewer_email: Optional[str]
    at: Optional[str]  # when it was given


class FeedbackRow(TypedDict):
    id: int
    project_id: int
    metric_id: int
    call_log_id: Optional[int]
    agrees: bool
    judged_value: Optional[JsonValue]
    expected_value: Optional[JsonValue]
    comment: str
    reviewer: str
    reviewer_email: Optional[str]
    history: list[FeedbackHistoryEntry]
    created_at: str
    updated_at: Optional[str]


class Feedback(Base, Dictable[FeedbackRow]):
    """A human label on one metric verdict."""

    __tablename__ = "feedback"
    __table_args__ = (UniqueConstraint("metric_id", "call_log_id"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    metric_id: Mapped[int] = mapped_column(ForeignKey("metrics.id", ondelete="CASCADE"), index=True)
    call_log_id: Mapped[Optional[int]] = mapped_column(ForeignKey("call_logs.id", ondelete="CASCADE"), nullable=True)
    agrees: Mapped[bool] = mapped_column(Boolean)  # thumbs up / down on the judge's verdict
    judged_value: Mapped[Any] = mapped_column(JSON, nullable=True)  # what the judge said at label time
    expected_value: Mapped[Any] = mapped_column(JSON, nullable=True)  # what the human says is right
    comment: Mapped[str] = mapped_column(Text, default="")
    # who gave the label: a member's name (else email) or "API key: <name>"; empty on labels from before
    reviewer: Mapped[str] = mapped_column(String(320), default="")
    reviewer_email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True)
    # the labels this one replaced, oldest first: [{agrees, judged_value, expected_value, comment, reviewer, reviewer_email, at}]
    history: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, default=utcnow)


IntentRow = Annotated[dict[str, Any], "a row of the export's intents.csv: its columns differ by industry, and so does the name of its relevance flag"]


class HarvesterStats(TypedDict, total=False):
    """What `harvester_runs.stats` holds: read from the harvester's output while it runs (routers/harvester.py read_stats),
    set when the run starts, or written with a list that was loaded from a file."""

    sources: int
    fetched: int
    extracted: int
    records: int
    llm_calls: int
    max_llm_calls: int
    stages: list[str]  # the run's own steps
    stage_started: dict[str, str]  # step -> when it started
    quick: bool  # a quick check, never the industry's list
    map_error: str  # why the map step did not update the map
    web_search: str  # discover's web search: running | skipped (why) | N hit(s)
    origin: str  # "import" for a list loaded from a file
    file: str


class HarvesterRunRow(TypedDict):
    id: int
    project_id: int
    industry: str
    status: RunStatus
    stage: str
    log: str
    error: str
    intents: list[IntentRow]
    stats: HarvesterStats
    created_at: str
    finished_at: Optional[str]


class HarvesterRun(Base, Dictable[HarvesterRunRow]):
    """One intent-harvester pipeline run started from the Intent harvester page, with the intents it exported."""

    __tablename__ = "harvester_runs"
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    industry: Mapped[str] = mapped_column(String(80))
    # running | completed | failed | stopped
    status: Mapped[RunStatus] = mapped_column(EnumString(RunStatus, 20), default=RunStatus.RUNNING)
    stage: Mapped[str] = mapped_column(String(40), default="")
    log: Mapped[str] = mapped_column(Text, default="")  # last lines of the harvester's output
    error: Mapped[str] = mapped_column(Text, default="")
    # rows of the exported intents.csv, list columns split
    intents: Mapped[list[IntentRow]] = mapped_column(JSON, default=list)
    stats: Mapped[HarvesterStats] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = created()
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class SpanRow(TypedDict):
    id: int
    project_id: int
    call_log_id: Optional[int]
    agent_id: Optional[int]
    source: str
    source_call_id: Optional[int]
    trace_id: str
    span_id: str
    parent_span_id: str
    name: str
    kind: str
    start_time: str
    end_time: str
    duration_ms: float
    status: SpanStatus
    status_message: str
    model: str
    input: str
    output: str
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    attributes: dict[str, Any]
    created_at: str


class Span(Base, Dictable[SpanRow]):
    """One agent span: received over OTLP (source "otel", hanging off a CallLog) or recorded by the platform's own AI
    work (source eval, loop, simulate, insights, harvester, replay or platform; no CallLog; `source_call_id` = the
    conversation the work was about). `agent_id` is the agent it belongs to, if any."""

    __tablename__ = "spans"
    __table_args__ = (UniqueConstraint("project_id", "trace_id", "span_id"),
                      Index("ix_spans_project_agent_start", "project_id", "agent_id", "start_time"))
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    call_log_id: Mapped[Optional[int]] = mapped_column(ForeignKey("call_logs.id", ondelete="CASCADE"), nullable=True, index=True)
    agent_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)  # no foreign key
    source: Mapped[str] = mapped_column(String(20), default="otel")  # otel | eval | loop | simulate | insights | ...
    source_call_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)  # the conversation worked on (no foreign key)
    trace_id: Mapped[str] = mapped_column(String(32), index=True)  # hex
    span_id: Mapped[str] = mapped_column(String(16))  # hex
    parent_span_id: Mapped[str] = mapped_column(String(16), default="")  # hex, "" for a root span
    name: Mapped[str] = mapped_column(String(300), default="")
    # LLM | TOOL | AGENT | CHAIN | RETRIEVER | EMBEDDING | GUARDRAIL | EVALUATOR | OTHER
    kind: Mapped[str] = mapped_column(String(20), default="OTHER")
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[SpanStatus] = mapped_column(EnumString(SpanStatus, 10), default=SpanStatus.UNSET)  # ok | error | unset
    status_message: Mapped[str] = mapped_column(Text, default="")
    model: Mapped[str] = mapped_column(String(200), default="")
    input: Mapped[str] = mapped_column(Text, default="")
    output: Mapped[str] = mapped_column(Text, default="")
    prompt_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    # the span's own attributes (resource attributes under "resource."), every string value capped
    attributes: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = created()


class ModelUse(TypedDict):
    calls: int
    errors: int
    tokens: int


class ActivityRow(TypedDict):
    id: int
    project_id: int
    trace_id: str
    parent_trace_id: Optional[str]
    kind: ActivityKind
    level: ActivityLevel
    message: Optional[str]
    agent_id: Optional[int]
    name: str
    user: Optional[str]
    started_at: str
    duration_ms: float
    status: ActivityStatus
    http_status: Optional[int]
    spans: int
    errors: int
    llm_calls: int
    llm_errors: int
    tokens: int
    models: dict[str, ModelUse]
    error: Optional[str]


class Activity(Base, Dictable[ActivityRow]):
    """One system log row: a kept platform trace (an action someone took or a background job), summarised from its
    spans by activity.py, or a warning/error log record from an app logger (kind "log")."""

    __tablename__ = "activity"
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(Integer, index=True)
    trace_id: Mapped[str] = mapped_column(String(32), index=True)  # hex; "" for a log record outside any trace
    parent_trace_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)  # the action that started a job
    # action | job | log
    kind: Mapped[ActivityKind] = mapped_column(EnumString(ActivityKind, 20))
    level: Mapped[ActivityLevel] = mapped_column(EnumString(ActivityLevel, 10), default=ActivityLevel.INFO)  # info | warning | error
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    agent_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # set when the run has agent traces
    name: Mapped[str] = mapped_column(String(300))
    user: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    # ok | refused | error
    status: Mapped[ActivityStatus] = mapped_column(EnumString(ActivityStatus, 10), default=ActivityStatus.OK)
    http_status: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    spans: Mapped[int] = mapped_column(Integer, default=0)
    errors: Mapped[int] = mapped_column(Integer, default=0)
    llm_calls: Mapped[int] = mapped_column(Integer, default=0)
    llm_errors: Mapped[int] = mapped_column(Integer, default=0)
    tokens: Mapped[int] = mapped_column(Integer, default=0)
    # {request_model: {calls, errors, tokens}}
    models: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)


class RawPayload(Base):
    """A provider payload as it arrived (secrets removed), kept 30 days so it can be parsed again (raw_payloads.py).
    `uri` is "" when the body could not be saved; `agent_id` has no foreign key, so a deleted agent leaves it dangling."""

    __tablename__ = "raw_payloads"
    __table_args__ = (Index("ix_raw_payloads_refs", "refs", postgresql_using="gin"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    agent_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    source: Mapped[str] = mapped_column(String(30))  # the call_logs.source it becomes
    format: Mapped[str] = mapped_column(String(50))  # a key of payload_formats.FORMATS, or a platform's own name
    refs: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list, server_default="{}")  # external id, or the trace ids
    status: Mapped[PayloadStatus] = mapped_column(EnumString(PayloadStatus, 20), default=PayloadStatus.RECEIVED)
    note: Mapped[str] = mapped_column(Text, default="")
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    size: Mapped[int] = mapped_column(Integer, default=0)
    uri: Mapped[str] = mapped_column(String(500), default="")
    # the right it was sent with through the intake API (a signed-in admin counts as an admin key), so a re-parse changes no more
    # than the sender could; None for a webhook or a sync, and for one saved before this was recorded
    sent_with: Mapped[Optional[ApiKeyScope]] = mapped_column(EnumString(ApiKeyScope, 20), nullable=True, default=None)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class SmeNoteRow(TypedDict):
    id: int
    project_id: int
    agent_id: Optional[int]
    call_log_id: int
    reason: str
    author: str
    created_at: str


class SmeNote(Base, Dictable[SmeNoteRow]):
    """A subject-matter expert saying a conversation did not go well, and why."""

    __tablename__ = "sme_notes"
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    agent_id: Mapped[Optional[int]] = mapped_column(ForeignKey("agents.id", ondelete="SET NULL"), nullable=True, index=True)
    call_log_id: Mapped[int] = mapped_column(ForeignKey("call_logs.id", ondelete="CASCADE"), index=True)
    reason: Mapped[str] = mapped_column(Text, default="")
    author: Mapped[str] = mapped_column(String(200), default="")  # the writer's name when the note was made
    created_at: Mapped[datetime] = created()


class MemoryRow(TypedDict):
    id: int
    project_id: int
    agent_id: Optional[int]
    text: str
    applies_to: Audience
    note_ids: list[int]
    enabled: bool
    batch: int
    created_at: str


class Memory(Base, Dictable[MemoryRow]):
    """One rule distilled from SME notes. Enabled memories are read by the judge and by fix drafting."""

    __tablename__ = "memories"
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    # None: learned from conversations that are not linked to an agent; applies project-wide
    agent_id: Mapped[Optional[int]] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=True, index=True)
    text: Mapped[str] = mapped_column(Text, default="")
    # judge | agent | both
    applies_to: Mapped[Audience] = mapped_column(EnumString(Audience, 10), default=Audience.BOTH)
    note_ids: Mapped[list] = mapped_column(JSON, default=list)  # the SME notes it came from (ids, no foreign key)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # each "Optimize memory" run writes a new batch and switches the previous one off
    batch: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = created()


# Test suites: simulated customers talk to an agent before release.
# The class names start with "Suite" so that pytest does not collect them.


class ScriptLine(TypedDict):
    when: str
    say: str
    mode: Literal["fixed", "intent"]


class ScriptTurn(ScriptLine):
    then: list[ScriptLine]


class Script(TypedDict):
    role: str
    first_message: str
    turns: list[ScriptTurn]


class TestCheck(TypedDict):
    """One check of a result: a statement has text, quote, turn and speaker; a metric has metric_id and name. Every check
    of a voice call has layer and verdict_role; its tool, timing and audio checks have check, name, measured and threshold."""

    kind: Literal["statement", "metric", "tool", "timing", "audio"]
    status: Literal["pass", "fail", "error", "not_applicable"]
    explanation: str
    text: NotRequired[str]
    quote: NotRequired[str]
    turn: NotRequired[Optional[int]]  # an index into the stored transcript
    speaker: NotRequired[Optional[Literal["customer", "agent", "tool"]]]  # who said the quoted turn; None without a quote
    metric_id: NotRequired[int]
    name: NotRequired[str]
    layer: NotRequired[Literal[1, 2, 3, 4]]
    verdict_role: NotRequired[Literal["deciding", "observational"]]
    check: NotRequired[str]
    measured: NotRequired[JsonValue]
    threshold: NotRequired[JsonValue]  # for an end state, the expected value


class VoiceTurnRecord(TypedDict):
    speaker: Literal["caller", "agent"]
    start_ms: int
    end_ms: int
    text: str
    heard_text: Optional[str]  # None for the caller
    interrupted: bool


class VoiceMarker(TypedDict):
    kind: Literal["latency", "barge_in", "dead_air", "dtmf"]
    at_ms: int
    duration_ms: Optional[int]
    label: str


class VoiceRecord(TypedDict):
    """What a voice conversation was like, on the recording's clock."""

    mode: str
    offline: bool
    duration_ms: int
    audio_url: Optional[str]
    turns: list[VoiceTurnRecord]
    markers: list[VoiceMarker]
    dtmf_digits: str
    response_ms: list[int]
    providers: dict[str, dict[str, str]]


class TestMetrics(TypedDict):
    """What one conversation of a run measured; empty until it ran."""

    turns: NotRequired[int]  # customer turns sent
    ended_reason: NotRequired[str]
    avg_latency_ms: NotRequired[Optional[int]]  # of the chat target; None for a prompt simulation
    voice: NotRequired[VoiceRecord]


def updated() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


def project_of() -> Mapped[int]:
    return mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)


class VoiceConfig(TypedDict):
    """How a simulated caller sounds on a voice run."""

    provider: Literal["cartesia", "deepgram", "local_indian"]
    voice: Literal["kavita", "vikas", "thalia", "local"]
    pace: float
    noise: Literal["clean", "cafe_20db", "mumbai_traffic_12db"]
    phone_line_8khz: bool


class VoiceTriggers(TypedDict):
    """What the caller does in one case, on a voice run."""

    barge_in: bool
    dtmf: str
    silence_ms: Optional[int]


class VoiceChecks(TypedDict):
    assertions: NotRequired[list[Annotated[dict[str, Any], "an assertion as voice_eval.evaluate_voice reads it: its keys depend on its kind"]]]
    thresholds: NotRequired[Optional[dict[str, Optional[float]]]]


class SuitePersonaRow(TypedDict):
    id: int
    project_id: int
    name: str
    behavior: str
    language: str
    is_starter: bool
    voice_config: Optional[VoiceConfig]
    created_at: str
    updated_at: str


class SuitePersona(Base, Dictable[SuitePersonaRow]):
    __tablename__ = "test_personas"
    __table_args__ = (UniqueConstraint("project_id", "name"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = project_of()
    name: Mapped[str] = mapped_column(String(200))
    behavior: Mapped[str] = mapped_column(Text, default="")
    language: Mapped[str] = mapped_column(String(20), default="en", server_default="en")
    is_starter: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))
    voice_config: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON(none_as_null=True), nullable=True)  # a VoiceConfig
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = updated()


class SuiteProfileRow(TypedDict):
    id: int
    project_id: int
    name: str
    main_agent_variables: dict[str, str]
    testing_agent_variables: dict[str, str]
    created_at: str
    updated_at: str


class SuiteProfile(Base, Dictable[SuiteProfileRow]):
    __tablename__ = "test_profiles"
    __table_args__ = (UniqueConstraint("project_id", "name"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = project_of()
    name: Mapped[str] = mapped_column(String(200))
    main_agent_variables: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)
    testing_agent_variables: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = updated()


class SuiteRow(TypedDict):
    id: int
    project_id: int
    agent_id: int
    name: str
    description: str
    created_at: str
    updated_at: str


class Suite(Base, Dictable[SuiteRow]):
    __tablename__ = "test_suites"
    id: Mapped[int] = pk()
    project_id: Mapped[int] = project_of()
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = updated()


class SuiteCaseRow(TypedDict):
    id: int
    project_id: int
    suite_id: int
    name: str
    mode: TestCaseMode
    goal: str
    script: Script
    expected_outcome: list[str]
    metric_ids: list[int]
    persona_id: Optional[int]
    profile_id: Optional[int]
    language: str
    max_turns: int
    exit_phrases: list[str]
    stop_on_transfer: bool
    position: int
    created_at: str
    updated_at: str


class SuiteCase(Base, Dictable[SuiteCaseRow]):
    __tablename__ = "test_cases"
    id: Mapped[int] = pk()
    project_id: Mapped[int] = project_of()
    suite_id: Mapped[int] = mapped_column(ForeignKey("test_suites.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    mode: Mapped[TestCaseMode] = mapped_column(EnumString(TestCaseMode, 20), default=TestCaseMode.GOAL)
    goal: Mapped[str] = mapped_column(Text, default="")
    # also holds voice_triggers and voice_checks, which the API shows as fields of their own (services.test_suites.case_row)
    script: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    expected_outcome: Mapped[list[str]] = mapped_column(JSON, default=list)
    metric_ids: Mapped[list[int]] = mapped_column(JSON, default=list)
    persona_id: Mapped[Optional[int]] = mapped_column(ForeignKey("test_personas.id", ondelete="SET NULL"), nullable=True, index=True)
    profile_id: Mapped[Optional[int]] = mapped_column(ForeignKey("test_profiles.id", ondelete="SET NULL"), nullable=True, index=True)
    language: Mapped[str] = mapped_column(String(20), default="en", server_default="en")
    max_turns: Mapped[int] = mapped_column(Integer, default=15, server_default=text("15"))
    exit_phrases: Mapped[list[str]] = mapped_column(JSON, default=list)
    stop_on_transfer: Mapped[bool] = mapped_column(Boolean, default=True, server_default=text("true"))
    position: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = updated()


class SuiteRunRow(TypedDict):
    id: int
    project_id: int
    suite_id: int
    agent_id: int
    status: TestRunStatus
    execution_mode: TestExecutionMode
    channel: Channel
    total: int
    error: str
    started_at: Optional[str]
    finished_at: Optional[str]
    created_at: str


class SuiteRun(Base, Dictable[SuiteRunRow]):
    __tablename__ = "test_suite_runs"
    _hidden = ("snapshot",)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = project_of()
    suite_id: Mapped[int] = mapped_column(ForeignKey("test_suites.id", ondelete="CASCADE"), index=True)
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    status: Mapped[TestRunStatus] = mapped_column(EnumString(TestRunStatus, 20), default=TestRunStatus.QUEUED)
    execution_mode: Mapped[TestExecutionMode] = mapped_column(EnumString(TestExecutionMode, 20))
    channel: Mapped[Channel] = mapped_column(EnumString(Channel, 10), default=Channel.CHAT, server_default="chat")
    snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # all a run reads: later edits never change it
    total: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str] = mapped_column(Text, default="")
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = created()


class SuiteResultRow(TypedDict):
    id: int
    project_id: int
    run_id: int
    case_id: Optional[int]
    position: int
    repeat: int
    status: TestResultStatus
    call_log_id: Optional[int]
    checks: list[TestCheck]
    metrics: TestMetrics
    error: str
    persona_name: str
    profile_name: str
    started_at: Optional[str]
    finished_at: Optional[str]
    created_at: str


class SuiteResult(Base, Dictable[SuiteResultRow]):
    __tablename__ = "test_run_results"
    __table_args__ = (UniqueConstraint("run_id", "position"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = project_of()
    run_id: Mapped[int] = mapped_column(ForeignKey("test_suite_runs.id", ondelete="CASCADE"))  # the unique key indexes it
    case_id: Mapped[Optional[int]] = mapped_column(ForeignKey("test_cases.id", ondelete="SET NULL"), nullable=True, index=True)
    position: Mapped[int] = mapped_column(Integer)  # the order in the run, from 0
    repeat: Mapped[int] = mapped_column(Integer, default=1)  # from 1
    status: Mapped[TestResultStatus] = mapped_column(EnumString(TestResultStatus, 20), default=TestResultStatus.QUEUED)
    call_log_id: Mapped[Optional[int]] = mapped_column(ForeignKey("call_logs.id", ondelete="SET NULL"), nullable=True, index=True)
    checks: Mapped[list[Any]] = mapped_column(JSON, default=list)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[str] = mapped_column(Text, default="")
    persona_name: Mapped[str] = mapped_column(String(200), default="", server_default="")  # at launch; "" for none
    profile_name: Mapped[str] = mapped_column(String(200), default="", server_default="")
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = created()


class SorAuditEventRow(TypedDict):
    id: int
    project_id: int
    seq: int
    occurred_at: str
    actor_type: SorActorType
    actor_id: Optional[str]
    actor_email: Optional[str]
    actor_role: Optional[str]
    action: str
    category: SorCategory
    entity_type: str
    entity_id: Optional[str]
    entity_name: Optional[str]
    summary: str
    before_state: Optional[dict[str, Any]]
    after_state: Optional[dict[str, Any]]
    client_ip: Optional[str]
    request_id: Optional[str]
    prev_hash: str
    entry_hash: str


class SorAuditEvent(Base, Dictable[SorAuditEventRow]):
    """One entry of a project's audit ledger (services/sor_ledger.py). Append-only: a trigger refuses UPDATE and DELETE,
    except when the whole project is deleted (demo_project.delete_project). Each entry's hash covers the one before it."""

    __tablename__ = "sor_audit_events"
    __table_args__ = (
        UniqueConstraint("project_id", "seq", name="uq_sor_audit_events_project_id_seq"),
        Index("ix_sor_audit_events_project_occurred", "project_id", "occurred_at"),
        Index("ix_sor_audit_events_project_category", "project_id", "category"),
    )
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    seq: Mapped[int] = mapped_column(BigInteger)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    actor_type: Mapped[SorActorType] = mapped_column(EnumString(SorActorType, 16))
    actor_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    actor_email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True)
    actor_role: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    action: Mapped[str] = mapped_column(String(64))
    category: Mapped[SorCategory] = mapped_column(EnumString(SorCategory, 20))
    entity_type: Mapped[str] = mapped_column(String(64))
    entity_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    entity_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary: Mapped[str] = mapped_column(Text)
    before_state: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON(none_as_null=True), nullable=True)
    after_state: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON(none_as_null=True), nullable=True)
    client_ip: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    request_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    prev_hash: Mapped[str] = mapped_column(String(64))
    entry_hash: Mapped[str] = mapped_column(String(64))
