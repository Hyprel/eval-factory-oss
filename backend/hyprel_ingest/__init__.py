# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What a connector is written against: the conversation and step types, the connector base class and its helpers."""
from app.evalcore.schema import (  # before connectors.base, which the kernel and it import from each other
    Capability,
    Conversation,
    Environment,
    ExternalIdSource,
    InternalNote,
    Retrieval,
    Span,
    Step,
    ToolCall,
    ToolResult,
    Turn,
    UnknownRole,
)
from app.connectors.base import IntakeReport, Rejection

from .discover import discover
from .helpers import group_rows, parse_timestamp, turns_from_pairs, window_params
from .sdk import Cursor, OtlpTraces, PairColumns, PullConnector
from .validate import validate

__all__ = ["Capability", "Conversation", "Cursor", "Environment", "ExternalIdSource", "IntakeReport", "InternalNote", "OtlpTraces", "PairColumns",
           "PullConnector", "Rejection", "Retrieval", "Span", "Step", "ToolCall", "ToolResult", "Turn", "UnknownRole", "discover", "group_rows",
           "parse_timestamp", "turns_from_pairs", "validate", "window_params"]
