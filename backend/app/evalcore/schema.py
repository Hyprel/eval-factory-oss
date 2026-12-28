# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The shapes every conversation takes, from intake to the judge. Standard library and pydantic only: nothing here may
import the database, the web app or app.eval."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Capability = Literal["turn_text", "turn_timestamps", "tool_calls", "tool_results", "system_prompt", "llm_spans",
                     "retrieval_spans", "audio", "end_reason", "agent_version"]
Environment = Literal["production", "uat", "simulation", "test", "unknown"]
VerdictState = Literal["pass", "fail", "not_applicable", "not_derivable", "error"]
ReasonCode = Literal["missing_capability", "unparseable_value", "judge_uncertain", "budget_exceeded", "masking_blocked", "runner_error",
                     "no_ai_turns", "unverified_evidence", "context_too_long"]
TriLabel = Literal["yes", "no", "maybe"]
Role = Literal["system", "user", "assistant", "human_agent", "tool"]
ExternalIdSource = Literal["provided", "trace_fallback", "generated"]


class UnknownRole(ValueError):
    """A speaker we cannot place. It is never dropped and never joined to the turn before it."""

    def __init__(self, role: str, idx: int) -> None:
        super().__init__(f"turn {idx}: unknown speaker role {role[:40]!r}")
        self.role = role
        self.idx = idx


class _Step(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idx: int = 0  # 1-based position; 0 for a Span
    start_ms: Optional[float] = None  # from started_at
    end_ms: Optional[float] = None
    span_id: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Turn(_Step):
    kind: Literal["turn"] = "turn"
    role: Literal["system", "user", "assistant", "human_agent"]  # assistant: the AI; human_agent: a person, after a handoff
    content: str
    speaker_name: Optional[str] = None
    interrupted: Optional[bool] = None
    heard_content: Optional[str] = None  # what the listener heard of an interrupted turn
    attachments: list[dict[str, Any]] = Field(default_factory=list)


class ToolCall(_Step):
    kind: Literal["tool_call"] = "tool_call"
    call_id: str = ""
    name: str
    arguments: Any = None


class ToolResult(_Step):
    kind: Literal["tool_result"] = "tool_result"
    call_id: str = ""
    name: str = ""
    status: Literal["ok", "error", "not_recorded"]
    result: Any = None  # None when not_recorded
    error: Optional[str] = None  # set only when status == "error"


class Retrieval(_Step):
    kind: Literal["retrieval"] = "retrieval"
    query: str = ""
    documents: list[dict[str, Any]] = Field(default_factory=list)


class InternalNote(_Step):
    kind: Literal["note"] = "note"
    author: str  # "planner", "reasoning", "router", ...; not speech, so never a human_agent message
    content: str


class Span(_Step):
    kind: Literal["span"] = "span"
    trace_id: str
    span_id: str  # pyright: ignore[reportIncompatibleVariableOverride, reportGeneralTypeIssues]
    parent_span_id: Optional[str] = None
    name: str = ""
    span_kind: str = "OTHER"
    status: str = "unset"
    started_at: datetime
    ended_at: Optional[datetime] = None
    model: Optional[str] = None
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    tokens_reasoning: Optional[int] = None
    tokens_cached: Optional[int] = None
    cost_usd: Optional[float] = None
    input: str = ""
    output: str = ""
    events: list[dict[str, Any]] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


Step = Annotated[Turn | ToolCall | ToolResult | Retrieval | InternalNote | Span, Field(discriminator="kind")]


class ToolCallView(BaseModel):
    """A tool call with what came back, as a judge reads it."""

    call_id: str = ""
    name: str = ""
    arguments: Any = None
    result: Any = None
    error: Optional[str] = None


class TurnView(BaseModel):
    """One turn as judges and `infer_capabilities` read it: the steps of a conversation without notes."""

    idx: int  # 1-based
    role: Role
    content: str = ""
    tool_calls: list[ToolCallView] = Field(default_factory=list)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None  # of the tool, on a tool turn
    start_ms: Optional[float] = None
    end_ms: Optional[float] = None
    span_id: Optional[str] = None
    interrupted: Optional[bool] = None
    heard_content: Optional[str] = None  # what the listener heard of an interrupted turn


class Conversation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    id: Optional[int] = None  # call_logs.id, None before the first write
    source_type: str  # "vapi", "otel", or a pull connector's name
    external_id: str = Field(min_length=1, max_length=200)
    external_id_source: ExternalIdSource = "provided"
    channel: Literal["voice", "chat"] = "voice"
    environment: Environment = "unknown"
    agent_id: Optional[int] = None
    agent_version: Optional[str] = None
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    end_reason: Optional[str] = None
    recording_url: str = ""
    customer_number: str = ""
    tags: list[str] = Field(default_factory=list)
    dynamic_variables: dict[str, Any] = Field(default_factory=dict)
    latency: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    steps: list[Step] = Field(default_factory=list)
    capabilities: frozenset[Capability] = frozenset()

    @property
    def turns(self) -> list[TurnView]:
        """One view per turn, in order; a tool call sits on the assistant view before it."""
        views: list[TurnView] = []
        calls: dict[str, ToolCallView] = {}
        unanswered: list[ToolCallView] = []

        def add(**fields: Any) -> TurnView:
            views.append(TurnView(idx=len(views) + 1, **fields))
            return views[-1]

        for s in self.steps:
            if isinstance(s, Turn):
                add(role=s.role, content=s.content, start_ms=s.start_ms, end_ms=s.end_ms, span_id=s.span_id,
                    interrupted=s.interrupted, heard_content=s.heard_content)
            elif isinstance(s, ToolCall):
                call = ToolCallView(call_id=s.call_id, name=s.name, arguments=s.arguments)
                host = views[-1] if views and views[-1].role == "assistant" else add(role="assistant", start_ms=s.start_ms, end_ms=s.end_ms, span_id=s.span_id)
                host.tool_calls.append(call)
                unanswered.append(call)
                if s.call_id:
                    calls[s.call_id] = call
            elif isinstance(s, ToolResult) and s.status != "not_recorded":
                content = s.error if s.status == "error" and s.error else s.result
                text = content if isinstance(content, str) else "" if content is None else str(content)
                call = calls.get(s.call_id) if s.call_id else next((c for c in unanswered if c.name == s.name), None)
                if call is not None:
                    call.result = s.result if s.result is not None else text
                    if s.status == "error":
                        call.error = s.error or "tool call failed"
                add(role="tool", content=text, tool_call_id=s.call_id or None, name=s.name or None, start_ms=s.start_ms,
                    end_ms=s.end_ms, span_id=s.span_id)
        return views

    @property
    def spans(self) -> list[Span]:
        return [s for s in self.steps if isinstance(s, Span)]


def normalize_steps(conv: Conversation) -> Conversation:
    """`conv` with its steps numbered (spans 0) and a `not_recorded` result directly after every call that has none."""
    results = [s for s in conv.steps if isinstance(s, ToolResult)]
    by_id = {r.call_id for r in results if r.call_id}
    steps: list[Step] = []
    spans: list[Step] = []
    for i, step in enumerate(conv.steps):
        if isinstance(step, Span):
            spans.append(step.model_copy(update={"idx": 0}))
            continue
        steps.append(step)
        if not isinstance(step, ToolCall) or (step.call_id and step.call_id in by_id):
            continue
        after = conv.steps[i + 1] if i + 1 < len(conv.steps) else None
        if not step.call_id and isinstance(after, ToolResult) and after.name in ("", step.name):
            continue
        steps.append(ToolResult(call_id=step.call_id, name=step.name, status="not_recorded", start_ms=step.start_ms, end_ms=step.end_ms))
    numbered = [s.model_copy(update={"idx": i + 1}) for i, s in enumerate(steps)]
    return conv.model_copy(update={"steps": numbered + spans})


class MetricSpec(BaseModel):
    id: int | str
    version: int = 1
    kind: str
    requires: frozenset[Capability] = frozenset()
    pass_on: Literal["yes", "no"] = "yes"  # which answer passes
    is_ruled: bool = False
    judge_model: Optional[str] = None
    prompt_hash: Optional[str] = None


class Verdict(BaseModel):
    metric_id: int | str
    state: VerdictState
    reason_code: Optional[ReasonCode] = None
    label: Optional[str] = None
    value: Any = None
    explanation: str = ""
    evidence: list[Any] = Field(default_factory=list)
    judge_model: Optional[str] = None
    prompt_hash: Optional[str] = None
