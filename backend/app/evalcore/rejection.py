# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Why a conversation, or part of one, was refused. In the kernel because `merge` says it too; connectors/base.py re-exports."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

RejectionReason = Literal["unparseable", "missing_external_id", "unknown_role", "invalid_conversation", "outside_window",
                          "too_large", "unmergeable_steps", "deleted", "masking_blocked"]


class Rejection(BaseModel):
    ref: str  # external id after masking, or "conversation 12" by position
    reason_code: RejectionReason
    detail: str  # field path and rule; never contains conversation text
