# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Scoring one conversation with one metric, and what the verdicts add up to."""
from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from typing import Any, Literal, Optional

from .schema import Conversation, MetricSpec, ReasonCode, Verdict, VerdictState

Runner = Callable[[Conversation, MetricSpec], "Verdict | str"]
_UNJUDGED: frozenset[ReasonCode] = frozenset({"judge_uncertain", "budget_exceeded", "masking_blocked", "unparseable_value",
                                          "unverified_evidence"})


def parse_tristate_answer(raw: Any, pass_on: Literal["yes", "no"] = "yes") -> tuple[VerdictState, Optional[ReasonCode], Optional[str]]:
    """(state, reason, label) of a yes / no / maybe answer. `pass_on` is the answer that passes."""
    label = raw.strip().lower() if isinstance(raw, str) else None
    if label == "maybe":
        return "not_derivable", "judge_uncertain", label
    if label in ("yes", "no"):
        return ("pass" if label == pass_on else "fail"), None, label
    return "error", "runner_error", None


def score_conversation(conv: Conversation, metric: MetricSpec, runner: Runner) -> Verdict:
    """`runner` returns a whole Verdict or a yes / no / maybe answer. It is not called when the conversation lacks
    something the metric requires, and what it raises becomes an error verdict."""
    if missing := metric.requires - conv.capabilities:
        return Verdict(metric_id=metric.id, state="not_derivable", reason_code="missing_capability",
                       explanation=f"The conversation lacks: {', '.join(sorted(missing))}")
    try:
        answer = runner(conv, metric)
    except Exception as exc:
        return Verdict(metric_id=metric.id, state="error", reason_code="runner_error", explanation=f"{type(exc).__name__}: {exc}",
                       judge_model=metric.judge_model, prompt_hash=metric.prompt_hash)
    if isinstance(answer, Verdict):
        return answer
    state, reason, label = parse_tristate_answer(answer, metric.pass_on)
    return Verdict(metric_id=metric.id, state=state, reason_code=reason, label=label, value=label,
                   judge_model=metric.judge_model, prompt_hash=metric.prompt_hash)


def conversation_outcome(verdicts: Iterable[Verdict], ruled_ids: Optional[Collection[int | str]] = None) -> Literal["pass", "fail", "incomplete"]:
    """Only ruled metrics count (every verdict when `ruled_ids` is None). One that errored or could not be judged makes the
    outcome incomplete, even beside a failure; one whose capability the conversation lacks does not count."""
    ruled = [v for v in verdicts if ruled_ids is None or v.metric_id in ruled_ids]
    states = {v.state for v in ruled}
    if "error" in states or any(v.reason_code in _UNJUDGED for v in ruled):
        return "incomplete"
    return "fail" if "fail" in states else "pass"
