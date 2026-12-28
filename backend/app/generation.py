# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""LLM-assisted authoring: metric drafts and prompt improvements from human feedback."""
from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional, TypedDict

from pydantic import JsonValue

from .services import conversations as conversation_store
from .providers.llm import LLMConfig, chat_json
from .enums import CallEnvironment, EvalType, MetricType, Trigger

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


# A draft is a metric definition the Metrics page loads into its form; nothing is saved. The drafter picks how the
# metric is evaluated: code (`custom_code`) for mechanical checks the call data answers exactly (timings, counts,
# tool use, keywords, calling hours), an LLM judge for anything that needs reading the conversation. Drafted code is
# run in the metric sandbox on a few of the project's calls before it is returned; code that fails is sent back once
# with the error, and if it fails again the drafter writes an LLM judge instead and says why.

DRAFT_TYPES = (MetricType.LLM_JUDGE, MetricType.CUSTOM_CODE)


class DraftedMetric(TypedDict):
    """A metric as the model wrote it, made to fit what a metric can be (_normalise)."""

    name: str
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
    draft_reason: str


class DryRunResult(TypedDict):
    value: Optional[JsonValue]
    applicable: bool
    explanation: str


class DryRun(TypedDict):
    """The drafted code (or trigger code) run on a few recent calls, or on an empty one when there are none."""

    calls: int
    synthetic: bool
    errors: int
    tested: str  # "code" or "trigger"
    results: list[DryRunResult]


class MetricDraft(DraftedMetric):
    draft_notes: list[str]
    dry_run: Optional[DryRun]
    agent_id: Optional[int]  # the agent it is drafted for; null: every agent


class Improvement(TypedDict):
    diagnosis: str
    prompt: str
    changes: list[str]


class DraftError(ValueError):
    """No usable draft could be made (out of time, or nothing usable came back); the message is for the user."""

EVAL_TYPES = tuple(EvalType)
TRIGGERS = tuple(Trigger)
SAMPLE_CALLS = 3
# The whole draft request stays well inside Cloudflare's ~100 s: one deadline covers every model call and test run.
BUDGET_S = 60.0
# A fix or fallback model call is only started with at least this much of the budget left.
MODEL_RESERVE_S = 20.0

_JUDGE_GUIDE = (
    "LLM judge (type llm_judge): an LLM reads the call transcript and answers your prompt. Use it for anything that "
    "needs understanding the conversation: tone, correctness, whether something was explained, followed or resolved.\n"
    "Guidelines for a judge prompt:\n"
    "- State precisely what counts as pass and what counts as fail, with the borderline cases called out.\n"
    "- Say when the metric does not apply at all.\n"
    "- Refer only to things visible in a transcript. The transcript shows [mm:ss] timestamps, so a judge cannot "
    "measure anything finer than a second.\n"
    "- You may use these placeholders: {{agent_description}}, {{call_end_reason}}, {{call_duration}}, "
    "{{dynamic_variables}}, {{metadata}}, {{tool_calls}}, {{latency}}. The transcript is added automatically.\n"
)

# a drafted rupee check stopped at the first comma ("₹12,500" read as 12). The guide hands the model this reader
# for Indian amounts: comma groups in both styles (12,500 and 1,25,000), decimals, and lakh/crore. tests run it as is
INDIAN_AMOUNT_CODE = r"""import re
AMOUNT = re.compile(r"(?:₹|\brs\.?|\binr)\s*(\d+(?:,\d{2,3})*(?:\.\d+)?)(?:\s*(lakhs?|lacs?|crores?|cr)\b)?|\b(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?)\b", re.I)
UNIT = {'lakh': 100000, 'lac': 100000, 'crore': 10000000, 'cr': 10000000}

def amounts(text):
    out = []
    for m in AMOUNT.finditer(text or ''):
        number = (m.group(1) or m.group(3)).replace(',', '')
        unit = (m.group(2) or m.group(4) or '').lower().rstrip('s')
        value = float(number) * UNIT.get(unit, 1)
        out.append(int(value) if value.is_integer() else value)
    return out
"""

_MONEY_GUIDE = (
    "Money in Indian calls: amounts are written with comma groups in the Indian style (₹1,25,000) or the Western one "
    "(₹12,500), with or without decimals, after ₹, Rs, Rs. or INR, or spoken as lakh (100,000) and crore (10,000,000), "
    "e.g. \"2.5 lakh\" is 250000. Never stop a number at its first comma: \"₹12,500\" is 12500, not 12.\n"
)

_CODE_GUIDE = """Code (type custom_code): Python run once per call, with no LLM. Use it for mechanical checks the call data answers exactly: timings and latency in milliseconds, durations, counts of turns or words, whether a tool was called or failed, keywords or phrases, calling hours, how the call ended. Code is free, fast and exact; prefer it whenever the check is mechanical.

The code reads one variable, `data`, a dict with these keys:
- data['transcript'] (str): the call as text, one line per turn: "[mm:ss] Agent: ...".
- data['transcript_json'] (list): the turns in order, each {'role': 'agent'|'caller'|'tool_call'|'tool_result', 'content': str, 'start_time': float, 'end_time': float, 'data': dict (tool turns only)}. Times are seconds from the start of the call. A tool_call turn's data is {'id', 'name', 'arguments'}; a tool_result turn's data is {'id', 'name', 'result', 'is_error'?} with the id of its call.
- data['tool_calls'] (list): tool calls paired with their results: {'id', 'name', 'arguments', 'result', 'is_error'? (True when it failed), 'time' (seconds from call start when the call was made)}. A tool's response time is the start_time of the tool_result turn with the same data['id'] minus the call's 'time', times 1000 for milliseconds. Some platforms stamp a call and its result with the same time; then that difference is 0.
- data['latency'] (dict, may be empty): the agent's response times: {'turn_ms': [int, ...], 'avg_ms', 'p50_ms', 'p95_ms', 'max_ms', 'source'}; any key may be missing.
- data['call_duration'] (float): seconds. data['call_end_reason'] (str): e.g. caller_hangup, agent_hangup, max_duration.
- data['call_started_at'] (str): UTC start time "YYYY-MM-DDTHH:MM:SS", or "" when unknown.
- data['stats'] (dict): agent_talk_s, caller_talk_s, agent_turns, caller_turns, agent_words, caller_words, talk_ratio (may be None).
- data['agent_name'], data['agent_description'] (str). data['dynamic_variables'], data['metadata'] (dict, per call, may be empty).
- data['source'] (str), data['mode'] ('voice' or 'text').
Do not read data['metrics'].

The code reports by assigning variables:
- `_result` (required): the value: True/False for binary, 0-5 for score, a number for numeric, one of enum_values for enum. Assign `_result = None` when the metric does not apply to this call (for example the tool was never called); the call is shown as N/A.
- `_explanation` (str, optional): one sentence a person reads next to the value, e.g. f"get_customer answered in {ms} ms".
- `_evidence` (optional): [{'timestamp': 'mm:ss', 'quote': '...'}].

To read rupee amounts, copy this reader and call amounts(text); it returns the amounts in a text as numbers:
{amount_code}
Sandbox limits: no network, no files, no subprocesses, at most 5 s of CPU; only these imports: {imports}. Use .get() for keys that may be missing and handle calls without the turns you need. Keep code short and readable, with no functions defined unless needed.
"""

_TRIGGER_GUIDE = (
    "Choose trigger: always; automatic (LLM judge only: the judge first decides whether the situation came up); "
    "custom with a trigger_prompt describing the calls where the metric applies (LLM judge only); or code with "
    "trigger_code, Python that reads the same `data` and sets `_result` truthy when the metric applies to the call, "
    "falsy to skip it (shown as N/A). Prefer a code trigger when the condition is mechanical (a tool was called, "
    "the call lasted over 30 s, a metadata value), for either metric type.\n"
)

_PASS_GUIDE = (
    "Always propose pass_condition {\"op\", \"value\"} with op one of ==, !=, >, >=, <, <=, in, not_in: binary "
    "{\"op\": \"==\", \"value\": true}; score usually {\"op\": \">=\", \"value\": 3 or 4}; numeric a threshold from the "
    "request, e.g. \"under 250 ms\" is {\"op\": \"<=\", \"value\": 250}; enum {\"op\": \"in\", \"value\": [the passing labels]}.\n"
)


def _draft_system(code_allowed: bool) -> str:
    from .eval.sandbox_runner import ALLOWED

    head = "You write evaluation metrics for AI voice agent calls. Given what the user wants to measure, produce a metric definition.\n\n"
    value_types = (
        "Choose eval_type: binary (true/false), score (0-5 quality scale; a judge prompt defines each level), numeric "
        "(a count, duration or amount, e.g. milliseconds), or enum (a fixed set of labels; list them in enum_values).\n"
    )
    if code_allowed:
        return (
            head + "Choose how it is evaluated (type): code or an LLM judge.\n\n" + _CODE_GUIDE.replace("{imports}", ", ".join(sorted(ALLOWED))).replace("{amount_code}", INDIAN_AMOUNT_CODE)
            + "\n" + _JUDGE_GUIDE + _MONEY_GUIDE + "\n" + value_types + _TRIGGER_GUIDE + _PASS_GUIDE
            + 'Reply with JSON: {"type": "custom_code" or "llm_judge", "reason": "one sentence: why this type", "name", '
            '"description", "eval_type", "enum_values", "prompt" (LLM judge only, else ""), "code" (custom_code only, else ""), '
            '"trigger", "trigger_prompt", "trigger_code", "pass_condition"}'
        )
    return (
        head + "Every metric on this server is an LLM judge.\n\n" + _JUDGE_GUIDE + _MONEY_GUIDE + "\n" + value_types
        + "Choose trigger: always; automatic (the judge first decides whether the situation came up); or custom with a "
        "trigger_prompt describing the calls where the metric applies.\n" + _PASS_GUIDE
        + 'Reply with JSON: {"type": "llm_judge", "reason": "one sentence: what the judge looks for", "name", "description", '
        '"eval_type", "enum_values", "prompt", "trigger", "trigger_prompt", "pass_condition", "better_as_code": true when '
        "the check is mechanical (timings, counts, tool use, keywords) and code would measure it more exactly than a judge}"
    )


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return int(num) if num.is_integer() else num


def _pass_condition(eval_type: str, enum_values: list[str], raw: Any) -> dict[str, Any]:
    """The model's pass rule, made to fit the value type; {} when it doesn't and there is no sensible default."""
    from .eval.verdict import DEFAULT_CONDITIONS, OPS

    cond = raw if isinstance(raw, dict) else {}
    op, value = cond.get("op"), cond.get("value")
    out: Optional[dict] = None
    if op in OPS and "value" in cond:
        if eval_type == EvalType.BINARY and op in ("==", "!=") and value is not None:
            truth = value if isinstance(value, bool) else str(value).strip().lower() in ("true", "yes", "pass", "1")
            out = {"op": "==", "value": truth if op == "==" else not truth}
        elif eval_type in (EvalType.SCORE, EvalType.NUMERIC):
            if op in ("in", "not_in"):
                nums = [n for n in (_number(v) for v in (value if isinstance(value, list) else [value])) if n is not None]
                out = {"op": op, "value": nums} if nums else None
            else:
                num = _number(value)
                if num is not None and (eval_type == EvalType.NUMERIC or 0 <= num <= 5):
                    out = {"op": op, "value": num}
        elif eval_type == EvalType.ENUM and op in ("==", "!=", "in", "not_in"):
            labels = {v.lower(): v for v in enum_values}
            if op in ("in", "not_in"):
                picked = [labels[str(v).strip().lower()] for v in (value if isinstance(value, list) else [value]) if str(v).strip().lower() in labels]
                out = {"op": op, "value": picked} if picked else None
            elif str(value).strip().lower() in labels:
                out = {"op": op, "value": labels[str(value).strip().lower()]}
    if out is None:
        out = dict(DEFAULT_CONDITIONS.get(eval_type) or {})
    return out


def _normalise(out: dict[str, Any], description: str, code_allowed: bool) -> DraftedMetric:
    kind = MetricType(out["type"]) if out.get("type") in DRAFT_TYPES else MetricType.LLM_JUDGE
    if kind == MetricType.CUSTOM_CODE and not code_allowed:
        kind = MetricType.LLM_JUDGE
    eval_type = EvalType(out["eval_type"]) if out.get("eval_type") in EVAL_TYPES else EvalType.BINARY
    labels = out.get("enum_values") or []
    if isinstance(labels, str):
        labels = labels.split(",")
    enum_values = [str(v).strip() for v in labels if str(v).strip()] if eval_type == EvalType.ENUM and isinstance(labels, list) else []
    trigger = Trigger(out["trigger"]) if out.get("trigger") in TRIGGERS else Trigger.ALWAYS
    trigger_code = str(out.get("trigger_code") or "")
    if trigger == Trigger.CODE and not (code_allowed and trigger_code.strip()):
        trigger = Trigger.ALWAYS
    if kind == MetricType.CUSTOM_CODE and trigger in (Trigger.AUTOMATIC, Trigger.CUSTOM):
        trigger = Trigger.ALWAYS  # LLM-judge-only triggers
    return {
        "name": str(out.get("name") or "New metric")[:180],
        "description": str(out.get("description") or description),
        "type": kind,
        "eval_type": eval_type,
        "enum_values": enum_values,
        "prompt": str(out.get("prompt") or "") if kind == MetricType.LLM_JUDGE else "",
        "code": str(out.get("code") or "") if kind == MetricType.CUSTOM_CODE else "",
        "trigger": trigger,
        "trigger_prompt": str(out.get("trigger_prompt") or "") if trigger == Trigger.CUSTOM else "",
        "trigger_code": trigger_code if trigger == Trigger.CODE else "",
        "pass_condition": _pass_condition(eval_type, enum_values, out.get("pass_condition")),
        "draft_reason": str(out.get("reason") or "").strip()[:400],
    }


def _blank_call() -> dict[str, Any]:
    from .eval.context import build_data

    return build_data(source="production", mode="voice", transcript=[], duration_s=0, ended_reason="")


class _SandboxDown(Exception):
    """The sandbox could not run the code at all: not the code's fault."""


class _OutOfTime(Exception):
    """The draft's deadline came before the test run finished: not the code's fault. Carries the results so far."""

    def __init__(self, results: list[DryRunResult], total: int):
        super().__init__("out of time")
        self.results, self.total = results, total


def _infra(out: dict[str, Any]) -> bool:
    """The sandbox could not run the code: not the code's fault. A result the app built says so with `unavailable`. The
    service's answer has a fixed shape with no room for it (contract §3.2), so for its own failures only the message says so."""
    if out.get("unavailable"):
        return True
    return str(out.get("error") or "").startswith(("The metric sandbox", "Not run: "))


async def _dry_run(draft: DraftedMetric, samples: list[dict[str, Any]], deadline: float) -> tuple[str, Optional[DryRun]]:
    """Runs the draft's code (and code trigger) on each sample call, stopping at the first failure or at the
    deadline. Returns (first error or "", summary); raises _SandboxDown when the sandbox itself failed and
    _OutOfTime when the deadline comes first (checked before every run, and every run is cut at the deadline)."""
    from .eval import sandbox
    from .eval.judge import coerce_value

    synthetic = not samples
    calls = samples[:SAMPLE_CALLS] if samples else [_blank_call()]
    results: list[DryRunResult] = []
    async def run_code(code: str, data: dict[str, Any]) -> dict[str, Any]:
        left = deadline - time.monotonic()
        if left <= 0:
            raise _OutOfTime(results, len(calls))
        try:
            return await asyncio.wait_for(sandbox.run_code(code, data), timeout=left)
        except asyncio.TimeoutError:
            raise _OutOfTime(results, len(calls)) from None

    for i, data in enumerate(calls, 1):
        where = "an empty sample call" if synthetic else f"sample call {i} of {len(calls)}"
        if draft["trigger"] == Trigger.CODE:
            gate = await run_code(draft["trigger_code"], data)
            if gate.get("error") and _infra(gate):
                raise _SandboxDown(gate["error"])
            if gate.get("error"):
                return f"The trigger code failed on {where}: {gate['error']}", None
            if not (gate.get("applicable", True) and gate.get("result")):
                results.append({"value": None, "applicable": False, "explanation": str(gate.get("explanation") or "Skipped by the trigger code.")[:300]})
                continue
        if draft["type"] != MetricType.CUSTOM_CODE:
            results.append({"value": None, "applicable": True, "explanation": "The trigger code lets the metric run on this call."})
            continue
        out = await run_code(draft["code"], data)
        if out.get("error") and _infra(out):
            raise _SandboxDown(out["error"])
        if out.get("error"):
            return f"The code failed on {where}: {out['error']}", None
        if not out.get("applicable", True) or out.get("result") is None:
            results.append({"value": None, "applicable": False, "explanation": str(out.get("explanation") or "")})
            continue
        try:
            value = coerce_value(draft["eval_type"], out["result"], draft["enum_values"])
        except (TypeError, ValueError) as exc:
            return f"The code returned an unusable {draft['eval_type']} value on {where}: {exc}", None
        results.append({"value": value, "applicable": True, "explanation": str(out.get("explanation") or "")[:300]})
    return "", {"calls": len(results), "synthetic": synthetic, "errors": 0, "tested": _tested(draft), "results": results}


def _tested(draft: DraftedMetric) -> str:
    """What a test run exercises: "code" for a code metric; "trigger" for a judge, whose trigger code alone is run
    (the judge is a model call and is not made)."""
    return "code" if draft["type"] == MetricType.CUSTOM_CODE else "trigger"


def _uses_code(draft: DraftedMetric) -> bool:
    return draft["type"] == MetricType.CUSTOM_CODE or draft["trigger"] == Trigger.CODE


async def draft_metric(llm: LLMConfig, description: str, agent: Optional[Mapping[str, Any]], *, samples: Optional[list[dict[str, Any]]] = None,
                       code_allowed: Optional[bool] = None, budget_s: float = BUDGET_S) -> MetricDraft:
    """A metric definition for `description`. `samples` are `data` dicts of the project's recent calls (for `agent`
    when one was chosen) that drafted code is tested on; `code_allowed` defaults to the server's code policy.

    At most three model calls: the draft; one fix when its code fails a test run (or a judge comes back without a
    prompt); and, when the fixed code still fails, an LLM-judge draft. All of it within `budget_s`: a fix or fallback
    starts only with MODEL_RESERVE_S left, otherwise the draft comes back as it is, with a note.
    Raises DraftError when no usable draft came back in time."""
    if code_allowed is None:
        from .eval.code_policy import custom_code_allowed

        code_allowed = custom_code_allowed()
    deadline = time.monotonic() + budget_s
    samples = samples or []
    user = f"What I want to measure: {description}\n\n" + (f"The agent:\n{agent.get('description', '')[:6000]}" if agent else "")
    messages = [{"role": "system", "content": _draft_system(code_allowed)}, {"role": "user", "content": user}]
    notes: list[str] = []

    async def ask(msgs: list[dict[str, str]], name: str) -> dict[str, Any]:
        try:
            return await asyncio.wait_for(chat_json(llm, msgs, max_tokens=3000, name=name, data_class="masked"), timeout=max(0.1, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            raise DraftError(f"Drafting took too long (over {budget_s:.0f} s). Try again, or describe the metric more briefly.") from None

    def time_for_another_call() -> bool:
        return deadline - time.monotonic() >= MODEL_RESERVE_S

    raw = await ask(messages, "metric: draft")
    if not code_allowed and (raw.get("better_as_code") or raw.get("type") == "custom_code" or raw.get("trigger") == "code"):
        notes.append("Custom code metrics are turned off on this server, so this is an LLM judge. A judge reads the "
                     "transcript, whose timestamps are whole seconds, so it can only estimate timings and counts.")
    draft = _normalise(raw, description, code_allowed)
    error, dry, down = await _check(draft, samples, deadline)
    if error and time_for_another_call():
        fix = messages + [
            {"role": "assistant", "content": json.dumps(raw)},
            {"role": "user", "content": f"{error}\nFix it and reply with the whole JSON again."},
        ]
        raw = await ask(fix, "metric: draft (fix)")
        draft = _normalise(raw, description, code_allowed)
        error, dry, down = await _check(draft, samples, deadline)
    if error and _uses_code(draft) and _has_body(draft) and not time_for_another_call():
        # no time for a judge draft: hand back the code as it is and say what failed
        notes.append(f"The drafted code failed its test run and there was no time left to fix it; check it before saving. {error}")
        error = ""
    if error:
        if not time_for_another_call() and _has_body(draft):
            notes.append(f"This draft needs checking: {error}")
        else:
            raw = await ask([{"role": "system", "content": _draft_system(False)}, {"role": "user", "content": user}], "metric: draft (judge)")
            draft = _normalise(raw, description, False)
            if not draft["prompt"].strip():
                raise DraftError("The model returned no usable metric (no code that runs and no judge prompt). Try describing it differently.")
            dry = None
            notes.append(f"The drafted code did not pass a test run, so this is an LLM judge instead. {error}")
    if down:
        notes.append(down)
    if draft["pass_condition"] == {}:
        notes.append("No usable pass rule was proposed for this value type: set one under Pass rule, or the metric is "
                     "informational and never fails a call.")
    # "Applies to": the chosen agent, or every agent (null), so a redraft for All agents drops an earlier scope
    return {**draft, "draft_notes": notes, "dry_run": dry, "agent_id": agent.get("id") if agent else None}


def _has_body(draft: DraftedMetric) -> bool:
    return bool(draft["code"].strip() if draft["type"] == MetricType.CUSTOM_CODE else draft["prompt"].strip())


async def _check(draft: DraftedMetric, samples: list[dict[str, Any]], deadline: float) -> tuple[str, Optional[DryRun], str]:
    """(problem, test-run summary, untested note): ("", summary or None, "") for a usable draft; (what is wrong,
    None, "") when the model must fix it; ("", partial summary or None, note) when the test run could not happen
    or finish (sandbox unavailable, out of time): the code is kept and the model is not asked again."""
    if draft["type"] == MetricType.CUSTOM_CODE and not draft["code"].strip():
        return "The reply chose code but had no code.", None, ""
    if draft["type"] == MetricType.LLM_JUDGE and not draft["prompt"].strip():
        return "The reply had no judge prompt. Write an LLM judge with a prompt.", None, ""
    if not _uses_code(draft):
        return "", None, ""
    try:
        error, dry = await _dry_run(draft, samples, deadline)
    except _SandboxDown as exc:
        return "", None, f"The code could not be test-run because the metric sandbox is unavailable ({exc}). Try it on a few calls before saving."
    except _OutOfTime as exc:
        done = len(exc.results)
        partial: Optional[DryRun] = {"calls": done, "synthetic": not samples, "errors": 0, "tested": _tested(draft), "results": exc.results} if done else None
        return "", partial, (f"Test run incomplete: out of time after {done} of {exc.total} calls. "
                             "Try the code on a few calls before saving.")
    if error:
        return error + "\nThe code must work on every call, including calls without the turns or tools it looks for.", None, ""
    return "", dry, ""


def sample_calls(db: Session, project_id: int, agent_id: Optional[int], n: int = SAMPLE_CALLS) -> list[dict[str, Any]]:
    """The `data` of up to `n` recent production calls (of `agent_id` when given), calls with tool use first, so
    drafted code is tried on the kind of calls it will score."""
    from sqlalchemy import select

    from .eval import engine
    from .models import Agent, CallLog

    q = select(CallLog).where(CallLog.project_id == project_id, CallLog.environment.in_((CallEnvironment.PRODUCTION, CallEnvironment.UNKNOWN)))
    if agent_id is not None:
        q = q.where(CallLog.agent_id == agent_id)
    calls = list(db.scalars(q.order_by(CallLog.id.desc()).limit(n * 4)))
    calls.sort(key=lambda c: not any((t or {}).get("role") == "tool_call" for t in (conversation_store.mirrored(c))))
    agents: dict[int, Any] = {}
    out = []
    for c in calls[:n]:
        if c.agent_id is not None and c.agent_id not in agents:
            agents[c.agent_id] = db.get(Agent, c.agent_id)
        data = engine.data_for_call(c, agents.get(c.agent_id or 0))
        engine.add_context(db, data, c)
        out.append(data)
    return out


async def improve_metric(llm: LLMConfig, metric: Mapping[str, Any], examples: list[dict[str, Any]]) -> Improvement:
    """examples: [{transcript, judged_value, expected_value, agrees, comment, explanation}]"""
    system = (
        "You improve the prompt of an LLM-judged metric for voice agent calls using human review. Each example shows "
        "a call, what the judge decided, and whether the reviewer agreed. Work out why the judge got the disagreements "
        "wrong, then rewrite the prompt so it gets them right without breaking the cases the reviewer agreed with. "
        "Prefer adding a precise rule or a clarified definition over adding the examples themselves. Keep any "
        "{{placeholders}} that are in use.\n"
        'Reply with JSON: {"diagnosis": "what the current prompt gets wrong", "prompt": "the full rewritten prompt", "changes": ["..."]}'
    )
    blocks = []
    for i, ex in enumerate(examples[:12], 1):
        blocks.append(
            f"### Example {i}\nJudge said: {json.dumps(ex.get('judged_value'))}\nReviewer: {'agreed' if ex.get('agrees') else 'DISAGREED'}"
            + (f"; correct value: {json.dumps(ex.get('expected_value'))}" if ex.get("expected_value") is not None else "")
            + (f"\nReviewer comment: {ex['comment']}" if ex.get("comment") else "")
            + (f"\nJudge's reasoning: {ex['explanation']}" if ex.get("explanation") else "")
            + f"\nTranscript:\n{(ex.get('transcript') or '')[:5000]}"
        )
    user = (
        f"Metric: {metric.get('name')}\nType: {metric.get('eval_type')}\n\nCurrent prompt:\n{metric.get('prompt')}\n\n"
        + "\n\n".join(blocks)
    )
    out = await chat_json(llm, [{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=4000, name="metric: improve", data_class="masked")
    return {
        "diagnosis": str(out.get("diagnosis") or ""),
        "prompt": str(out.get("prompt") or metric.get("prompt") or ""),
        "changes": [str(c) for c in (out.get("changes") or [])][:8],
    }
