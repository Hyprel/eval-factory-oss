# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The values a String column may hold when its set is fixed (docs/backend/app/db.md, "A column with a fixed set of values").

An enum here is a `StrEnum`: a member is a plain string (`IssueStatus.OPEN == "open"`, and JSON, f-strings, sorting, dict
keys and SQL parameters all give "open"), so nothing that reads or sends the value changes. A column that holds one is
declared `mapped_column(EnumString(IssueStatus, 20), ...)`. It stays `VARCHAR(20)`; a CHECK constraint in a migration
makes the database refuse anything else, and tests/test_enums.py fails when the two disagree.

The columns that are not enums are listed in NOT_AN_ENUM, each with why.
"""
import logging
from enum import StrEnum
from typing import Any, Generic, Optional, TypeVar

from sqlalchemy import String
from sqlalchemy.types import TypeDecorator

log = logging.getLogger("app.enums")


class ActivityKind(StrEnum):
    ACTION = "action"  # a request someone made
    JOB = "job"  # a background job
    LOG = "log"  # a warning or error log record


class ActivityLevel(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ActivityStatus(StrEnum):
    OK = "ok"
    REFUSED = "refused"
    ERROR = "error"


class SorActorType(StrEnum):
    """Who did what the audit ledger records (services/sor_ledger.py)."""

    USER = "user"
    API_KEY = "api_key"
    SYSTEM = "system"


class SorCategory(StrEnum):
    AUTH = "auth"
    CONFIGURATION = "configuration"
    EVALUATION = "evaluation"
    GOVERNANCE = "governance"
    INGESTION = "ingestion"


class Role(StrEnum):
    """A person's role in a project. The sign-in service stores it (Better Auth `member.role`), not a column of ours; any
    other value there gives no access (permissions.py)."""

    ADMIN = "admin"
    VIEWER = "viewer"  # looks, changes nothing


class ApiKeyScope(StrEnum):
    INGEST = "ingest"  # sends conversations and traces, nothing else
    ADMIN = "admin"  # reads and changes what an admin can, except keys, credentials, webhook secrets and the demo


class PayloadStatus(StrEnum):
    RECEIVED = "received"  # saved, parsing not finished
    STORED = "stored"  # became a conversation
    NOT_STORED = "not_stored"  # read correctly, nothing to keep
    FAILED = "failed"  # parsing raised
    DELETED = "deleted"  # its conversation was deleted; the object still has to go


class VersionStatus(StrEnum):
    DRAFT = "draft"
    LIVE = "live"
    RETIRED = "retired"  # was live once
    SET_ASIDE = "set_aside"  # a loop draft whose issues all left it; never released


class VersionSource(StrEnum):
    MANUAL = "manual"
    FIX = "fix"


class AlertStatus(StrEnum):
    """What an alert rule's metric is doing now; `alert_rules.last_status` keeps the last "ok" or "breached"."""

    UNCHECKED = ""  # a rule that has not been checked yet
    OK = "ok"
    BREACHED = "breached"
    NO_DATA = "no_data"
    METRIC_OFF = "metric_off"


class CallStatus(StrEnum):
    TRANSCRIBING = "transcribing"
    RECEIVED = "received"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    FAILED = "failed"
    STORED = "stored"  # not scored


class CallEnvironment(StrEnum):
    """`call_logs.environment`; UNKNOWN (the sender did not say) is a customer's conversation, the same as PRODUCTION."""

    PRODUCTION = "production"
    UAT = "uat"
    SIMULATION = "simulation"  # a check call or replay of the loop; never counted as customer traffic
    TEST = "test"  # a test suite run's conversation; never counted as customer traffic, and no sender can claim it
    UNKNOWN = "unknown"


class StartedAtSource(StrEnum):
    PROVIDED = "provided"  # the sender gave the conversation's time
    RECEIVED = "received"  # it did not: the time is when we first stored it


class ExternalIdSource(StrEnum):
    PROVIDED = "provided"  # the sender named the conversation
    TRACE_FALLBACK = "trace_fallback"  # OpenTelemetry without a session id: its trace id
    GENERATED = "generated"  # we made one up


class Channel(StrEnum):
    VOICE = "voice"
    CHAT = "chat"


class DeletionReason(StrEnum):
    USER = "user"
    RETENTION = "retention"
    AGENT = "agent"
    MERGED = "merged"


class EvalRunKind(StrEnum):
    """`eval_runs.kind` and `eval_scores.run_kind`. Live and rescore results count on dashboards, in alerts and in a
    conversation's outcome; calibration, draft and replay results live beside them and never do."""

    LIVE = "live"
    RESCORE = "rescore"
    CALIBRATION = "calibration"
    DRAFT = "draft"
    REPLAY = "replay"
    MANUAL = "manual"  # results copied or written by hand (the backfill, the demo); in ClickHouse they are a rescore


class EvalRunStatus(StrEnum):
    OPEN = "open"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class EvalState(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NOT_APPLICABLE = "not_applicable"
    NOT_DERIVABLE = "not_derivable"
    ERROR = "error"


class ArchivedReason(StrEnum):
    REPLACED = "replaced"
    REMOVED = "removed"
    CONVERSATION_DELETED = "conversation_deleted"


class SourceRunStartedBy(StrEnum):
    SCHEDULE = "schedule"
    MANUAL = "manual"


class SourceRunStatus(StrEnum):
    DONE = "done"
    FAILED = "failed"


class CredentialSource(StrEnum):
    UI = "ui"
    ENV = "env"


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"


class FacetKind(StrEnum):
    BUILTIN = "builtin"
    CUSTOM = "custom"


class Fit(StrEnum):
    FIT = "fit"
    LOOSE = "loose"
    NONE = "none"


class IssueKind(StrEnum):
    BUSINESS = "business"
    TECHNICAL = "technical"


class IssueStatus(StrEnum):
    OPEN = "open"
    FIXED = "fixed"  # released, being watched on live conversations
    VERIFIED = "verified"  # closed
    ESCALATED = "escalated"  # needs a person
    RESOLVED = "resolved"  # a person resolved it outside the loop


class Cause(StrEnum):
    """Why a conversation failed, inside `issues.root_cause` (root_cause.py, which also says who fixes each)."""

    WRONG_CHECK = "wrong_check"
    CALLER = "caller"
    PLATFORM = "platform"
    SPEECH_RECOGNITION = "speech_recognition"
    TURN_TAKING = "turn_taking"
    TOOL = "tool"
    KNOWLEDGE = "knowledge"
    INSTRUCTION_MISSING = "instruction_missing"
    INSTRUCTION_WRONG = "instruction_wrong"  # conflicting or wrong
    NOT_FOLLOWED = "not_followed"
    CODE = "code"  # the agent's own code, only when it was read
    NO_FAILURE = "no_failure"  # the conversation does not break the check
    UNKNOWN = "unknown"  # the record cannot tell, or the conversations disagree


class RepoSourceKind(StrEnum):
    """Where an agent's code is read from."""

    GITHUB = "github"
    LOCAL = "local"


class ReopenedBy(StrEnum):
    PROMPT = "prompt"


class Audience(StrEnum):
    JUDGE = "judge"
    AGENT = "agent"
    BOTH = "both"


class MetricType(StrEnum):
    LLM_JUDGE = "llm_judge"
    CUSTOM_CODE = "custom_code"
    DEEPEVAL = "deepeval"
    EXTRACT_CODE = "extract_code"  # a model fills fields, the metric's code decides


class MetricRole(StrEnum):
    """What a metric's verdict is for. Only a person makes a metric deciding."""

    DECIDING = "deciding"  # part of a conversation's outcome
    OBSERVATIONAL = "observational"  # a pass rule, a rate and alerts; never part of an outcome
    INFORMATIONAL = "informational"  # a value only


class KnowledgeKind(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MD = "md"
    TEXT = "text"  # typed or pasted, not a file


class DeliveryStatus(StrEnum):
    SENT = "sent"
    RETRYING = "retrying"
    FAILED = "failed"


class AlertEvent(StrEnum):
    BREACHED = "breached"
    RECOVERED = "recovered"
    CANNOT_MEASURE = "cannot_measure"
    NO_DATA = "no_data"
    TEST = "test"


class HealthState(StrEnum):
    OFF = "off"
    INSUFFICIENT_DATA = "insufficient_data"
    FAILING = "failing"
    PASSING = "passing"
    CANNOT_MEASURE = "cannot_measure"
    NO_DATA = "no_data"  # only an alert says it: conversations in its previous window, none in this one


class TestCaseMode(StrEnum):
    GOAL = "goal"
    SCRIPT = "script"


class TestRunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TestExecutionMode(StrEnum):
    LIVE_HTTP = "live_http"
    PROMPT_SIMULATION = "prompt_simulation"  # the project's model plays the agent: not a test of the customer's bot


class TestResultStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"
    NO_VERDICT = "no_verdict"  # nothing was checked: never shown as a pass


class ScoreMetricType(StrEnum):
    """`scores.metric_type`: a metric's type as it was when scored, or SME for an expert's note (no metric)."""

    LLM_JUDGE = "llm_judge"
    CUSTOM_CODE = "custom_code"
    DEEPEVAL = "deepeval"
    EXTRACT_CODE = "extract_code"
    SME = "sme"


class EvalType(StrEnum):
    BINARY = "binary"
    SCORE = "score"
    NUMERIC = "numeric"
    ENUM = "enum"


class Trigger(StrEnum):
    ALWAYS = "always"
    AUTOMATIC = "automatic"  # the judge decides relevance
    CUSTOM = "custom"  # trigger_prompt
    CODE = "code"  # trigger_code


class ScoreStatus(StrEnum):
    OK = "ok"
    NOT_APPLICABLE = "not_applicable"
    ERROR = "error"


class SimEnvironment(StrEnum):
    PRODUCTION = "production"
    UAT = "uat"


class SimPurpose(StrEnum):
    MANUAL = "manual"
    UAT = "uat"
    CONFIRM = "confirm"


class SimStatus(StrEnum):
    QUEUED = "queued"
    CALLING = "calling"
    IMPORTING = "importing"
    SCORING = "scoring"
    DONE = "done"
    FAILED = "failed"


class SpanStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    UNSET = "unset"


E = TypeVar("E", bound=StrEnum)
_warned: set[tuple[str, str]] = set()


class FromNewerRelease(str):
    """A value read from an enum column that this release does not know. It may be written back or copied."""


class EnumString(TypeDecorator[E], Generic[E]):
    """A VARCHAR(length) that holds the members of `enum`.

    Writing something that is not a member raises (ValueError, wrapped by SQLAlchemy) before the statement is sent.
    Reading a value the code does not know never raises: after a rollback this release meets what a newer one wrote, and
    one unknown status must not take a whole list page down. It comes back as plain text (`FromNewerRelease`), is logged
    once, and can be saved again, so scoring with a metric of a newer type still stores its results.
    Comparing the column with a value in a query (`where(Issue.status == x)`) checks nothing either: a filter on an
    unknown value finds no rows, as it always did, which keeps `?status=anything` on a list endpoint working."""

    impl = String
    cache_ok = True

    def __init__(self, enum: type[E], length: int) -> None:
        super().__init__(length)
        self.enum = enum

    def process_bind_param(self, value: Optional[Any], dialect: Any) -> Optional[str]:
        return value if value is None or isinstance(value, FromNewerRelease) else self.enum(value).value

    def process_result_value(self, value: Optional[str], dialect: Any) -> Optional[E]:
        if value is None:
            return None
        try:
            return self.enum(value)
        except ValueError:
            if (key := (self.enum.__name__, value)) not in _warned:
                _warned.add(key)
                log.warning("%s has no member %r (a newer release wrote it); reading it as plain text", self.enum.__name__, value)
            return FromNewerRelease(value)  # type: ignore[return-value]

    def coerce_compared_value(self, op: Any, value: Any) -> Any:
        return String()


# String columns that are not enums, "table.column": why. tests/test_enums.py fails for a String column that is in neither
# place, and for an entry here that no longer exists or has since become an enum.
FREE_TEXT = "free text, a name, an id or a URL that a person or another system makes up"
OPEN_SET = "an open set: "
NOT_AN_ENUM: dict[str, str] = {
    "sor_audit_events.action": OPEN_SET + "audited actions; a new one is added with the route that makes it",
    "sor_audit_events.actor_email": FREE_TEXT,
    "sor_audit_events.actor_id": FREE_TEXT,
    "sor_audit_events.actor_role": OPEN_SET + "a person's role or an API key's scope",
    "sor_audit_events.client_ip": FREE_TEXT,
    "sor_audit_events.entity_id": FREE_TEXT,
    "sor_audit_events.entity_type": OPEN_SET + "the kind of thing acted on",
    "sor_audit_events.entry_hash": FREE_TEXT,
    "sor_audit_events.prev_hash": FREE_TEXT,
    "sor_audit_events.request_id": FREE_TEXT,
    "call_logs.agent_version": FREE_TEXT,
    "conversation_sources.source": OPEN_SET + "call_logs.source",
    "deleted_conversations.external_id_sha256": FREE_TEXT,
    "deleted_conversations.source": OPEN_SET + "call_logs.source",
    "eval_runs.engine_version": FREE_TEXT,
    "eval_runs.live_key": FREE_TEXT,
    "eval_runs.requested_by": FREE_TEXT,
    "human_labels.reviewer": FREE_TEXT,
    "human_labels.reviewer_email": FREE_TEXT,
    "human_labels.reviewer_key": FREE_TEXT,
    "human_labels.pinned_sha256": FREE_TEXT,
    "issue_conversations.span": FREE_TEXT,
    "context_snapshots.sha256": FREE_TEXT,
    "knowledge_documents.name": FREE_TEXT,
    "knowledge_documents.sha256": FREE_TEXT,
    "sources.name": FREE_TEXT,
    "sources.connector": OPEN_SET + "pull connector names; a new connector adds one",
    "activity.error": FREE_TEXT,
    "activity.name": FREE_TEXT,
    "activity.parent_trace_id": FREE_TEXT,
    "activity.trace_id": FREE_TEXT,
    "activity.user": FREE_TEXT,
    "agent_versions.created_by": FREE_TEXT,
    "agent_versions.note": FREE_TEXT,
    "agent_versions.released_by": FREE_TEXT,
    "agents.language": OPEN_SET + "language codes of the customers' agents",
    "agents.name": FREE_TEXT,
    "agents.provider": OPEN_SET + "voice platforms; a new integration adds one, and older rows hold phone, openai_chat and mock",
    "alert_rules.name": FREE_TEXT,
    "alert_rules.webhook_url": FREE_TEXT,
    "api_keys.key_hash": FREE_TEXT,
    "api_keys.name": FREE_TEXT,
    "api_keys.prefix": FREE_TEXT,
    "call_logs.customer_number": FREE_TEXT,
    "call_logs.ended_reason": OPEN_SET + "the reason the voice platform gives for the end of a call",
    "call_logs.external_id": FREE_TEXT,
    "call_logs.recording_path": FREE_TEXT,
    "call_logs.recording_url": FREE_TEXT,
    "call_logs.source": OPEN_SET + "the name of the platform a conversation came from (agents.provider, otel, api, seed)",
    "credentials.hint": FREE_TEXT,
    "credentials.name": FREE_TEXT,
    "credentials.provider": OPEN_SET + "providers of keys: the LLM and voice platforms, and one internal row, elevenlabs_webhook",
    "feedback.reviewer": FREE_TEXT,
    "feedback.reviewer_email": FREE_TEXT,
    "harvester_runs.industry": FREE_TEXT,
    "harvester_runs.stage": OPEN_SET + "stage names printed by the harvester subprocess",
    "insight_facets.key": FREE_TEXT,
    "insight_facets.name": FREE_TEXT,
    "insight_items.model": FREE_TEXT + " (a model name)",
    "insight_items.source_hash": FREE_TEXT,
    "insight_maps.model": FREE_TEXT + " (a model name)",
    "insight_maps.named_by": FREE_TEXT + " (provider/model)",
    "issues.cause": FREE_TEXT + " (a short label the diagnosing model writes)",
    "issues.escalated_by": FREE_TEXT,
    "issues.metric_name": FREE_TEXT,
    "issues.reopened_manually_by": FREE_TEXT,
    "issues.resolved_by": FREE_TEXT,
    "issues.title": FREE_TEXT,
    "metric_versions.note": FREE_TEXT,
    "metrics.builtin_key": OPEN_SET + "the keys of the starter and library metrics; every new starter adds one",
    "metrics.category": OPEN_SET + "a project's own metric categories",
    "metrics.name": FREE_TEXT,
    "metrics.slug": FREE_TEXT,
    "projects.name": FREE_TEXT,
    "projects.org_id": FREE_TEXT,
    "projects.timezone": OPEN_SET + "IANA time zone names",
    "raw_payloads.format": OPEN_SET + "the name of what a payload is, one per platform payload shape (app/payload_formats.py); a platform without an entry there is saved all the same",
    "raw_payloads.sha256": FREE_TEXT,
    "raw_payloads.source": OPEN_SET + "the name of the platform a payload came from (call_logs.source)",
    "raw_payloads.uri": FREE_TEXT,
    "scores.metric_name": FREE_TEXT,
    "scores.metric_slug": FREE_TEXT,
    "sim_runs.external_id": FREE_TEXT,
    "sme_notes.author": FREE_TEXT,
    "test_cases.language": OPEN_SET + "language codes a person types",
    "test_cases.name": FREE_TEXT,
    "test_personas.language": OPEN_SET + "language codes a person types",
    "test_personas.name": FREE_TEXT,
    "test_profiles.name": FREE_TEXT,
    "test_run_results.persona_name": FREE_TEXT,
    "test_run_results.profile_name": FREE_TEXT,
    "test_suites.name": FREE_TEXT,
    "spans.kind": OPEN_SET + "span kinds read from customers' traces (OpenInference, GenAI, Langfuse and Traceloop vocabularies)",
    "spans.model": FREE_TEXT + " (a model name)",
    "spans.name": FREE_TEXT,
    "spans.parent_span_id": FREE_TEXT,
    "spans.source": OPEN_SET + "otel for customers' traces, and a name for each kind of platform job that records its own",
    "spans.span_id": FREE_TEXT,
    "spans.trace_id": FREE_TEXT,
}
