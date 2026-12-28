# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What kind of failure a model provider's error is, read from its text, so the app can say what to do about it
. The text is the stored judge error or the provider's own error sentence."""
from __future__ import annotations

import re
from typing import Optional

from .enums import ScoreMetricType

KINDS = ("billing", "auth", "model", "rate_limit", "network", "code", "other")

# Checked in this order: an OpenAI "insufficient_quota" comes as a 429 but is billing, not a rate limit.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("billing", re.compile(r"credit balance|insufficient[_ ]quota|insufficient credits|exceeded your current quota|billing|"
                           r"payment required|out of credit|\b402\b", re.I)),
    ("auth", re.compile(r"\b401\b|authentication|unauthori[sz]ed|invalid[ _-]?(x-)?api[ _-]?key|incorrect api key|"
                        r"api key (is )?(invalid|not valid)|no llm key found|^no .+ credential\b", re.I)),
    # only when the text is about the model: a bare 404 / "Not Found" is a wrong address, not a missing model
    ("model", re.compile(r"model_not_found|\bmodel: |\bmodel\b[^.]{0,80}(does not exist|not found|not exist|not available|"
                         r"do(es)? not have access|no access)|permission_error|does not have permission|no such model|"
                         r"unknown model|invalid model|choose the judge model|no judge model", re.I)),
    ("rate_limit", re.compile(r"\b429\b|rate[ _-]?limit|too many requests|overloaded|\b529\b", re.I)),
    ("network", re.compile(r"connection|connect(ion)? ?error|timed out|timeout|unreachable|name resolution|"
                           r"could not reach|base_url is refused|refused|\b50[234]\b", re.I)),
]


def classify(text: Optional[str], status: Optional[int] = None) -> str:
    """One of KINDS for an error text and, when known, the HTTP status the provider answered with."""
    text = text or ""
    if status is not None:
        text = f"{status} {text}"
    for kind, pattern in _PATTERNS:
        if pattern.search(text):
            return kind
    return "other"


def score_error_kind(metric_type: Optional[str], explanation: Optional[str]) -> str:
    """The kind of an errored score's failure. Metric code and trigger code (sandbox errors, timeouts, unusable values)
    are "code": no judge model was involved. Everything else is a judge failure, read by classify."""
    text = explanation or ""
    if metric_type == ScoreMetricType.CUSTOM_CODE or text.startswith("Trigger code failed:"):
        return "code"
    return classify(text)
