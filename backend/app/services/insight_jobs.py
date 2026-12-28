# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Start an Insights read or rebuild, saying why it cannot."""
from __future__ import annotations

from typing import Any, Callable


from .. import insights, stack
from ..insights import InsightJob
from .errors import Conflict, Invalid


def _start(fn: Callable[..., insights.Job], *args: Any, **kwargs: Any) -> InsightJob:
    try:
        return fn(*args, **kwargs).as_dict()
    except insights.Busy as exc:
        raise Conflict(str(exc)) from exc
    except (ValueError, stack.MissingCredential) as exc:
        raise Invalid(str(exc)) from exc
