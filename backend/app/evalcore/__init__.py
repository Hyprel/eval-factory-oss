# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The evaluation kernel: no database, no web app, no configuration. Standard library and pydantic only."""
from .merge import merge
from .normalize import infer_capabilities, normalize_turns
from .schema import (
    Capability,
    Conversation,
    Environment,
    ExternalIdSource,
    InternalNote,
    MetricSpec,
    ReasonCode,
    Retrieval,
    Role,
    Span,
    Step,
    ToolCall,
    ToolCallView,
    ToolResult,
    TriLabel,
    Turn,
    TurnView,
    UnknownRole,
    Verdict,
    VerdictState,
    normalize_steps,
)
from .verdict import Runner, conversation_outcome, parse_tristate_answer, score_conversation

__all__ = [
    "Capability", "Conversation", "Environment", "ExternalIdSource", "InternalNote", "MetricSpec", "ReasonCode", "Retrieval", "Role", "Runner", "Span", "Step",
    "ToolCall", "ToolCallView", "ToolResult", "TriLabel", "Turn", "TurnView", "UnknownRole", "Verdict", "VerdictState",
    "conversation_outcome", "infer_capabilities", "merge", "normalize_steps", "normalize_turns", "parse_tristate_answer",
    "score_conversation",
]
