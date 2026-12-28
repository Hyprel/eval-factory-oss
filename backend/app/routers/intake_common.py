# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What every intake route does with a saved payload: parse it with its connector, and refuse what the connector refuses."""
from __future__ import annotations

import json
from typing import Any, Optional

from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from ..connectors import registry
from ..connectors.base import ParsedConversation, PayloadUnreadable, Rejection, SourceConfig
from ..raw_payloads import Original
from ..services.errors import Conflict, Invalid

DELETED = "This conversation was deleted"


def parse(name: str, original: Original, config: SourceConfig) -> tuple[Optional[ParsedConversation], Optional[Rejection], str]:
    """The saved (masked) body through the `name` plugin: (the conversation, why it was refused, why there is none). A
    refusal is noted on `original`."""
    body: Any = original.body
    raw = bytes(body) if isinstance(body, (bytes, bytearray)) else json.dumps(body, default=str).encode()
    try:
        result = registry.PLUGINS[name].parse(raw, config)
    except PayloadUnreadable as exc:
        raise Invalid(str(exc)) from exc
    if result.report.rejected:
        rejection = result.report.rejected[0]
        original.rejected(rejection)
        return None, rejection, ""
    conv = result.conversations[0] if result.conversations else None
    assert conv is None or isinstance(conv, ParsedConversation)
    if conv is None:
        return None, None, next(iter(result.report.warnings), "no transcript")
    original.add_ref(conv.external_id)
    return conv, None, ""


def refusal(db: Session, rejection: Rejection) -> JSONResponse:
    """422 with the Rejection, for the routes a sender reads the answer of. A deleted conversation is a conflict."""
    db.rollback()
    if rejection.reason_code == "deleted":
        raise Conflict(DELETED)
    return JSONResponse(rejection.model_dump(), status_code=422)
