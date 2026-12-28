# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Diagnose a failed call, patch the prompt, replay the test set."""
from __future__ import annotations

import asyncio
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any, Literal, Optional, TypedDict, Union

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from .services import conversations as conversation_store
from .services import evidence as evidence_store
from .services import scores as score_store
from .services.context import context_for
from . import memory, replay_tools, telemetry
from .eval.context import build_data, render_template
from .eval.engine import metric_dict, score_one
from .models import CallLog, Issue, KnowledgeText, Metric, TranscriptTurn
from .enums import Audience, IssueKind, ScoreStatus
from .providers.llm import LLMConfig, chat, chat_json, chat_turn
from .transcript import tool_call, tool_result

DIAGNOSE_SYSTEM = (
    "You are the fixer on an evaluation loop for AI voice agents. Read one call transcript and the metrics "
    "that failed on it, find where the agent went wrong, and name the cause. Technical flaws (a missed tool "
    "call, an early hang-up) and business flaws (wrong policy, missed promise, wrong tone) both count.\n"
    "Rules:\n"
    "- Every finding quotes one verbatim agent line from the transcript. No quote, no finding.\n"
    "- One finding per root cause in this conversation, not one per failed metric. When one mistake fails several "
    "metrics, report it once and list every failed metric it explains in `metrics`, the most direct first.\n"
    "- Known causes are listed as `slug: title`. When a finding is the same root cause as a known one (the same "
    "change to the agent's instructions would fix both), reuse that slug exactly. Only start a new slug when it is not.\n"
    'Reply with JSON: {"findings": [{"cause": "short_snake_case", "title": "...", "kind": "business|technical", '
    '"metrics": ["<failed metric it explains, most direct first>", "..."], "quote": "<verbatim agent line>", "note": "why it is a flaw"}]}'
)

PROPOSE_SYSTEM = (
    "You patch the instructions of an AI voice agent. You get the current prompt and a list of issues with "
    "evidence. Return the smallest set of edits that fixes every issue without changing anything else.\n"
    "Each hunk replaces a verbatim line of the current prompt, or appends a clause when `before` is empty. Copy "
    "`before` character for character from the current prompt.\n"
    "Each hunk fixes exactly one of the listed issues: set `issue_id` to it, and copy into `evidence` the quote of "
    "that issue's evidence the edit addresses. Only edit lines that cause the listed issues.\n"
    "Other improvements you notice (a rule that belongs to an issue not listed, a better wording) go under "
    "`suggestions`, never in `hunks`: they are shown to a person and not applied.\n"
    "`why` explains in one or two plain sentences how the edit stops that issue, citing what the agent did wrong.\n"
    "When you are shown the agent's opening line, note that the platform speaks it before the prompt applies, so no "
    'prompt edit can change it. Only when an issue is caused by the opening line itself, add a hunk with "target": '
    '"first_message" whose `before` is the current opening line and whose `after` is the complete new opening line. '
    'Every other hunk edits the prompt ("target": "prompt").\n'
    'Reply with JSON: {"hunks": [{"issue_id": 1, "target": "prompt", "evidence": "<quote from that issue>", '
    '"before": "<verbatim line, or empty>", "after": "<replacement>", "why": "<explanation>"}], '
    '"suggestions": [{"before": "<verbatim line, or empty>", "after": "<replacement>", "why": "<explanation>"}], '
    '"rationale": "<one sentence>"}'
)


class _Hunk(BaseModel):
    issue_id: int
    target: Literal["prompt", "first_message"]
    evidence: str
    before: str
    after: str
    why: str


class _Suggestion(BaseModel):
    before: str
    after: str
    why: str


class ProposeReply(BaseModel):
    """What the fix drafter answers (structured output)."""
    hunks: list[_Hunk]
    suggestions: list[_Suggestion]
    rationale: str


class _Finding(BaseModel):
    cause: str
    title: str
    kind: Literal["business", "technical"]
    metrics: list[str]
    quote: str
    note: str


class DiagnoseReply(BaseModel):
    """What diagnosis answers (structured output)."""
    findings: list[_Finding]


PROPOSE_SCHEMA, DIAGNOSE_SCHEMA = ProposeReply, DiagnoseReply
PROPOSE_MAX_TOKENS = 8000  # five issues' hunks, quotes and reasons; a model that thinks spends part of it on that
UNMATCHED = "Its `before` text is not in the current prompt, so it was not applied (it would have added a second, conflicting rule)."
OUT_OF_SCOPE = "It does not address the evidence of the issues being fixed, so it was not applied."
SUGGESTION = "Suggested by the drafter outside the issues being fixed; not applied."


class _ReplayRow(TypedDict):
    issue_id: int
    title: str
    passed: int
    total: int
    failing: list[int]


class ReplayRow(_ReplayRow, total=False):
    """How one issue's conversations fared on the replay."""

    covers: list[int]
    sampled_from: int
    locked: bool


class ReplayControls(TypedDict):
    passed: int
    total: int
    regressions: list[int]
    unjudged: list[int]  # the judge errored on them: neither passing nor a regression


class ReplayResult(TypedDict):
    """What test() answers: the frozen set and how the candidate prompt did on it."""

    call_ids: list[int]
    control_ids: list[int]
    rows: list[ReplayRow]
    controls: ReplayControls


class FailedMetric(TypedDict):
    """A metric a conversation failed, as diagnosis reads it."""

    metric_id: Optional[int]
    metric_name: str
    explanation: str
    judge_prompt: str


def span(turn: TranscriptTurn | dict[str, float | None]) -> str:
    secs = int(float(turn.get("start_time") or 0))
    return f"{secs // 60:02d}:{secs % 60:02d}"


def _failed_metric(m: FailedMetric) -> str:
    """One failed metric as the fixer reads it: its name, what the judge was asked, and what the judge said."""
    lines = [f"- {m['metric_name']}"]
    if (m.get("judge_prompt") or "").strip():
        lines.append("  What the judge checks: " + " ".join(m["judge_prompt"].split())[:1500])
    if (m.get("explanation") or "").strip():
        lines.append("  Why it failed: " + " ".join(m["explanation"].split())[:800])
    return "\n".join(lines)


def _guided(msg: str, guidance: str) -> str:
    return f"{msg}\n\nGuidance from subject-matter experts (treat as ground truth about this business):\n{guidance}" if guidance.strip() else msg


def _known_causes(open_causes: dict[str, str] | list[str] | None) -> str:
    """Known causes as `slug: title` lines; a plain list of slugs still works."""
    if isinstance(open_causes, dict):
        lines = [f"- {slug}: {title}" for slug, title in open_causes.items()]
    else:
        lines = [f"- {slug}" for slug in open_causes or []]
    return "\n".join(lines) or "none"


async def diagnose(call: CallLog | SimpleNamespace, failed: list[FailedMetric], llm: LLMConfig, open_causes: dict[str, str] | list[str] | None, guidance: str = "") -> list[memory.Finding]:
    """Findings for one failed call, one per root cause. `failed` is [{metric_id, metric_name, judge_prompt?, explanation?}].
    `open_causes` is {slug: title} (or a list of slugs)."""
    transcript = "\n".join(f"[{span(t)}] {t.get('role')}: {t.get('content')}" for t in conversation_store.mirrored(call) if t.get("role") in ("agent", "caller"))
    msg = (
        f"Known causes:\n{_known_causes(open_causes)}\n\n"
        "Failed metrics:\n" + "\n".join(_failed_metric(m) for m in failed) + f"\n\nTranscript:\n{transcript}"
    )
    out = await chat_json(llm, [{"role": "system", "content": DIAGNOSE_SYSTEM}, {"role": "user", "content": _guided(msg, guidance)}], name="loop: diagnose", schema=DIAGNOSE_SCHEMA, max_tokens=4000, data_class="masked")
    body = "\n".join(t.get("content") or "" for t in conversation_store.mirrored(call))
    names = {m["metric_name"]: m for m in failed}
    found = []
    for f in out.get("findings") or []:
        quote = str(f.get("quote") or "").strip()
        if not quote or quote not in body:
            continue
        # the reply lists the metrics this cause explains; an older reply names one in `metric`
        asked = f.get("metrics") if isinstance(f.get("metrics"), list) else [f.get("metric")]
        metric_names = []
        for name in asked:
            name = str(name or "").strip()
            if name in names and name not in metric_names:
                metric_names.append(name)
        if not metric_names and failed:
            metric_names = [failed[0]["metric_name"]]
        metric = names.get(metric_names[0]) if metric_names else {}
        cause = re.sub(r"[^a-z0-9]+", "_", str(f.get("cause") or "unresolved").lower()).strip("_")[:60] or "unresolved"
        found.append(
            {
                "cause": cause,
                "title": str(f.get("title") or cause.replace("_", " "))[:180],
                "kind": IssueKind.TECHNICAL if f.get("kind") == IssueKind.TECHNICAL else IssueKind.BUSINESS,
                "metric_id": (metric or {}).get("metric_id"),
                "metric_name": (metric or {}).get("metric_name", ""),
                "metric_names": metric_names,
                "quote": quote[:600],
                "span": span(next((t for t in conversation_store.mirrored(call) if quote in (t.get("content") or "")), {})),
                "note": str(f.get("note") or "")[:600],
            }
        )
    return found


OPENING_LINE = "Opening line (the platform speaks this before the prompt applies; a prompt edit cannot change it):"


async def propose(prompt: str, issues: list[Issue], llm: LLMConfig, guidance: str = "", findings: str = "", first_message: str = "") -> tuple[list[dict[str, Any]], str]:
    """Hunks that fix the selected issues against the current prompt.

    `first_message` is the agent's fixed opening line, when it has one; a hunk with target "first_message" replaces it.

    `findings` is what testing the previous draft showed, when this is a revision: the current prompt is that
    draft, and it did not fix what the findings describe.
    """
    evidence = "\n".join(
        f"- issue {i.id} ({i.kind}): {i.title}\n  " + "\n  ".join(f"[{e.get('span')}] {e.get('quote')}" for e in (evidence_store.entries(i))[:3])
        for i in issues
    )
    msg = f"Current prompt:\n{prompt}\n\nIssues to fix:\n{evidence}"
    if first_message.strip():
        msg = f"{OPENING_LINE}\n{first_message.strip()}\n\n{msg}"
    if findings.strip():
        msg += (
            "\n\nThe current prompt is an earlier draft of this fix. It was tested on real calls and still failed. "
            "Change it so that this cannot happen again; if the agent lacks something it needs to comply, give it that:\n" + findings
        )
    out = await chat_json(llm, [{"role": "system", "content": PROPOSE_SYSTEM}, {"role": "user", "content": _guided(msg, guidance)}], name="loop: propose fix",
                          schema=PROPOSE_SCHEMA, max_tokens=PROPOSE_MAX_TOKENS, data_class="masked")
    by_id = {i.id: i for i in issues}
    hunks = []
    for h in out.get("hunks") or []:
        issue_id = h.get("issue_id")
        after = str(h.get("after") or "").strip()
        if issue_id not in by_id or not after:
            continue
        before = str(h.get("before") or "").strip()
        why = str(h.get("why") or "").strip()[:600]
        hunk = {"issue_id": issue_id, "target": "prompt", "before": before, "after": after, "why": why}
        # an edit belongs to the issue whose evidence it cites; one citing none of the chosen issues is set aside
        owner = _cited_issue(str(h.get("evidence") or ""), issues, issue_id, findings)
        if owner is None:
            hunk["set_aside"] = OUT_OF_SCOPE
        elif owner != issue_id:
            hunk["issue_id"], hunk["moved_from"] = owner, issue_id
        if h.get("target") == "first_message":
            hunks.append({**hunk, "target": "first_message", "before": first_message.strip()})
            continue
        if before:
            found = _find_line(prompt, before)
            if found is None:
                hunk.setdefault("set_aside", UNMATCHED)  # never an append: that adds a second rule next to the old one
            else:
                hunk["before"] = found
        hunks.append(hunk)
    for sug in out.get("suggestions") or []:
        after = str((sug or {}).get("after") or "").strip()
        if after:
            hunks.append({"issue_id": None, "target": "prompt", "before": str(sug.get("before") or "").strip(), "after": after,
                          "why": str(sug.get("why") or "").strip()[:600], "set_aside": SUGGESTION})
    return hunks, str(out.get("rationale") or "")[:1000]


def _norm(text: str) -> str:
    """Lower-case letters, marks and digits of any script (Devanagari keeps its vowel signs), single-spaced."""
    kept = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in (text or "").lower())
    return " ".join(kept.split())


def _evidence_texts(issues: list[Issue], findings: str = "") -> dict[int, list[str]]:
    """What the drafter was shown for each issue, normalised: its title, its evidence quotes and, on a revision, the
    UAT findings about it ("- issue 12, check ...")."""
    texts = {i.id: [_norm(i.title)] + [_norm(e.get("quote") or "") for e in evidence_store.entries(i)] for i in issues}
    for line in (findings or "").splitlines():
        m = re.match(r"- issue (\d+),", line)
        if m and int(m.group(1)) in texts:
            texts[int(m.group(1))].append(_norm(line))
    return texts


def _cited_issue(cited: str, issues: list[Issue], claimed: Optional[int], findings: str = "") -> Optional[int]:
    """The issue whose evidence (a quote, its title, or a UAT finding about it) the hunk cites: the claimed one when it
    fits, else the first that does; None when it cites none of them. A quote elided with "..." or "…" matches by its
    pieces, in order. A hunk citing nothing belongs to the only issue when one was chosen, else to none.

    Not checked: whether `before` sits in the part of the prompt the evidence concerns. The prompt has no map from
    lines to issues, so an edit can still cite the right quote and change an unrelated line."""
    pieces = [p for p in (_norm(x) for x in re.split(r"\.\.\.|…", cited or "")) if p]
    if not pieces:
        return issues[0].id if len(issues) == 1 else None
    texts = _evidence_texts(issues, findings)

    def found(text: str) -> bool:
        if not text:
            return False
        if len(pieces) == 1 and len(text) >= 12 and text in pieces[0]:  # the quote with a little around it
            return True
        at = 0
        for piece in pieces:
            at = text.find(piece, at)
            if at < 0:
                return False
            at += len(piece)
        return True

    owners = [i.id for i in issues if any(found(t) for t in texts[i.id])]
    if claimed in owners:
        return claimed
    return owners[0] if owners else None


def _find_line(prompt: str, before: str) -> Optional[str]:
    """`before` as it appears in the prompt: verbatim, or a line that differs only in spacing. None when absent."""
    if before in (prompt or ""):
        return before
    want = " ".join(before.split())
    for line in (prompt or "").splitlines():
        if line.strip() and " ".join(line.split()) == want:
            return line.strip()
    return None


STALE_LINE = "Its line came from a change that was taken out of this draft, so it no longer applies; it was not applied."


def rebuild(prompt: str, hunks: Sequence[dict[str, Any]]) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply `hunks` one by one to `prompt`, as a draft is rebuilt when one of its changes is taken out: (the prompt, the
    hunks applied, the hunks set aside). A hunk whose `before` is gone (it edited a line a removed change wrote) is set
    aside with a note instead of being dropped without a word."""
    out, applied, aside = (prompt or "").rstrip(), [], []
    for h in hunks:
        if h.get("set_aside"):
            continue
        before = (h.get("before") or "").strip()
        if h.get("target") != "first_message" and before and before not in out:
            aside.append({**h, "set_aside": STALE_LINE})
            continue
        out = apply_hunks(out, [h])
        applied.append(h)
    return out, applied, aside


def apply_hunks(prompt: str, hunks: Sequence[Mapping[str, Any]]) -> str:
    out = (prompt or "").rstrip()
    for h in hunks:
        if h.get("target") == "first_message" or h.get("set_aside"):  # the opening line is set on the platform; set-aside edits never apply
            continue
        before, after = (h.get("before") or "").strip(), (h.get("after") or "").strip()
        if not after:
            continue
        if before:
            # a line that is no longer there is not turned into an extra rule; propose() sets such edits aside
            if before in out:
                out = out.replace(before, after, 1)
        else:
            out = f"{out}\n\n{after}".strip()
    return out


def new_first_message(hunks: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """The opening line the hunks set, if any (the last one wins)."""
    lines = [(h.get("after") or "").strip() for h in hunks or [] if h.get("target") == "first_message" and not h.get("set_aside")]
    lines = [x for x in lines if x]
    return lines[-1] if lines else None


REPLAY_END = "[END]"
REPLAY_PARALLEL = 4  # conversations replayed at once
REPLAY_TOOL_STEPS = 4  # tool calls the agent may chain before it must answer the caller
REPLAY_PER_ISSUE = 8  # an issue is replayed on its newest conversations only, so a merged issue citing dozens stays affordable
NO_BRIEF = "Nothing is on record about this customer beyond what they said on the call."
REPLAY_CALLER_SYSTEM = (
    "You are replaying the customer's side of a phone call that already happened. The agent on the line has changed, "
    "so it may ask things it did not ask before.\n\nAbout the customer:\n{brief}\n\nWhat the customer said last time, "
    "in order:\n{said}\n\nReply with the customer's next line only. Reuse their own words where they still fit. "
    "Answer anything new the agent asks in a few words. Use what is known about the customer. If the agent asks you "
    "to supply a reference you were not given (a policy or account number), say you do not have it to hand. If the "
    "agent reads a detail back and asks whether it is right, say yes. If it asks something only the customer could "
    "know (when you can pay), give a concrete answer. Do not stall, refuse or ask new questions of your own, and "
    "answer the agent's question before you end. "
    f"When the customer has what they called for, or the agent says goodbye, reply with exactly {REPLAY_END}."
)


def _with_variables(text: str, call: CallLog) -> str:
    """`text` with the call's {{variables}} filled in, as the platform did for the real call; unknown ones stay as written."""
    variables = getattr(call, "dynamic_variables", None)
    if not text or not isinstance(variables, dict) or not variables:
        return text
    return render_template(text, variables, keep_missing=True)


def _caller_brief(call: CallLog) -> str:
    """Who the caller was, when the conversation carries that (test calls do; so can any conversation's metadata).
    Otherwise (an uploaded or synced conversation) a brief read off its own transcript and variables."""
    brief = str((call.call_metadata or {}).get("scenario") or "").strip()
    if "About you:\n" in brief:  # a call-back's brief wraps the first caller's; that inner part is who they are
        brief = brief.split("About you:\n", 1)[1].split("\n\nWhat you said last time", 1)[0].strip()
    return brief or transcript_brief(call)


_DETAIL = re.compile(r"\d|@")  # a line with a number or an address in it: a reference, a date, an amount


def transcript_brief(call: CallLog) -> str:
    """A short caller brief from the conversation itself, for one with no test-call brief: why they called (their
    first line with some substance), the details they gave (lines with a number or an address in them) and the call's
    own variables. Plain text handling, no model call; "" when there is nothing to go on (the no-brief caller then)."""
    said = [" ".join(str(t.get("content") or "").split()) for t in conversation_store.mirrored(call) if t.get("role") == "caller"]
    said = [s for s in said if s]
    parts = []
    reason = next((s for s in said if len(s.split()) >= 4), "")
    if reason:
        parts.append(f"Called about: {reason[:240]}")
    details = [s[:160] for s in said if _DETAIL.search(s) and s != reason][:3]
    if details:
        parts.append("Details they gave: " + " | ".join(details))
    known = {k: v for k, v in (getattr(call, "dynamic_variables", None) or {}).items()
             if not str(k).startswith("system__") and isinstance(v, (str, int, float)) and not isinstance(v, bool) and str(v).strip()}
    if known:
        parts.append("On record for this call: " + "; ".join(f"{k}: {str(v)[:80]}" for k, v in list(known.items())[:8]))
    return "\n".join(parts)


async def _replay(llm: LLMConfig, prompt: str, call: CallLog, first_message: str = "") -> list[TranscriptTurn]:
    """Replay one conversation as its own agent trace (a ``replay`` job of the call's agent); see ``_converse``."""
    with telemetry.job("replay", agent=call.agent_id, source="replay", call_id=call.id):
        return await _converse(llm, prompt, call, first_message)


async def _converse(llm: LLMConfig, prompt: str, call: CallLog, first_message: str = "") -> list[TranscriptTurn]:
    """Replay the caller's turns against a candidate prompt and collect the new transcript.

    A fix often makes the agent ask something it did not ask before (who is calling, for one). The caller's old
    lines cannot answer that, so the project's own model plays the caller: same words where they fit, and a short answer where the
    agent asks something new, from the brief when the conversation has one and otherwise what this caller would
    plausibly say. Replaying the old lines as they were fails good fixes: the caller never answers the new question.

    `first_message` is the agent's fixed opening line, when it has one: the platform speaks it before the caller's
    first line, so the replay does too, and the agent model sees it as its own first message.

    The prompt and the opening line get the call's dynamic variables ({{customer_name}} and the like) filled in, as the
    platform did when the call happened, so the agent is replayed with the same per-call facts.
    """
    prompt = _with_variables(prompt, call)
    first_message = _with_variables(first_message, call)
    callers = [t for t in conversation_store.mirrored(call) if t.get("role") == "caller" and (t.get("content") or "").strip()]
    system = {"role": "system", "content": prompt or "You are a helpful voice agent."}
    known = replay_tools.recorded(conversation_store.mirrored(call))
    tools = replay_tools.schemas(known)
    messages: list[dict] = []
    out: list[TranscriptTurn] = []
    clock = 0.0

    def say(role: str, text: str) -> None:
        nonlocal clock
        out.append({"role": role, "content": text, "start_time": clock})
        clock += 3.0 if role == "caller" else 4.0

    async def exchange(line: str) -> None:
        """The caller's line, then the agent's turn: its tool calls, answered from the recording, and its reply."""
        nonlocal clock
        messages.append({"role": "user", "content": line})
        say("caller", line)
        for _ in range(REPLAY_TOOL_STEPS):
            turn = await chat_turn(llm, [system] + messages, tools, max_tokens=400, name="replay: agent turn", data_class="masked")
            messages.append({"role": "assistant", "content": turn["text"], "tool_calls": turn["tool_calls"], "raw": turn["raw"]})
            if turn["text"]:
                say("agent", turn["text"])
            if not turn["tool_calls"]:
                return
            for c in turn["tool_calls"]:
                with telemetry.tool(c["name"], c["arguments"]) as tool_span:
                    result = await replay_tools.answer(llm, known, c["name"], c["arguments"])
                    telemetry.tool_output(tool_span, result, failed=result == replay_tools.NOT_AVAILABLE)
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result, default=str)})
                out.append(tool_call(c["name"], c["arguments"], c["id"], clock))
                out.append(tool_result(result, c["id"], clock + 0.5, c["name"], is_error=result == replay_tools.NOT_AVAILABLE))
                clock += 1.0

    if not callers:
        return out
    opening = (first_message or "").strip()
    if opening:
        messages.append({"role": "assistant", "content": opening})
        say("agent", opening)
    brief = _caller_brief(call) or NO_BRIEF

    caller_system = {"role": "system", "content": REPLAY_CALLER_SYSTEM.format(brief=brief, said="\n".join(f"- {t['content'][:300]}" for t in callers[:8]))}
    line = callers[0]["content"]
    for _ in range(len(callers) + 3):
        await exchange(line)
        # the caller model sees the call from its own side: it hears the agent's lines, and nothing of its tools
        heard = [{"role": "user" if t["role"] == "agent" else "assistant", "content": t["content"]} for t in out if t["role"] in ("agent", "caller")]
        line = (await chat(llm, [caller_system] + heard, max_tokens=400, name="replay: caller turn", data_class="masked")).strip()
        if not line or REPLAY_END in line:
            break
    return out


Replayed = Union[bool, None, Literal["unjudged"]]


async def _score(call: CallLog, transcript: Sequence[Mapping[str, Any]], prompt: str, metrics: list[Metric], llm: LLMConfig, guidance: str = "",
                 knowledge: Sequence[KnowledgeText] = ()) -> dict[int, Replayed]:
    """Verdict per metric on a replayed conversation: True, False, None when the metric does not apply to it, or
    "unjudged" when the judge gave no verdict."""
    data = build_data(
        source="replay",
        mode="text",
        transcript=transcript,
        duration_s=float(transcript[-1]["start_time"]) if transcript else 0.0,
        ended_reason="replay",
        agent={"description": prompt},
        latency={},
        metadata=call.call_metadata,
        dynamic_variables=call.dynamic_variables,
    )
    data["knowledge"] = list(knowledge)
    if guidance:  # what experts taught the judge, exactly as live scoring adds it (engine._add_guidance)
        data["sme_guidance"] = guidance
    verdicts = {}
    for metric in metrics:
        result = await score_one(metric_dict(metric), data, llm)
        # no verdict (the metric does not apply, e.g. a tool check on a replay without tools) is not a failure
        passed = result.get("passed")
        if result.get("status") == ScoreStatus.ERROR:
            verdicts[metric.id] = "unjudged"
        else:
            verdicts[metric.id] = None if passed is None or result.get("applicable") is False else bool(passed)
    return verdicts


async def test(db: Session, calls: list[CallLog], controls: list[CallLog], issues: list, prompt: str, llm: LLMConfig, first_message: str = "") -> ReplayResult:
    """Replay the frozen set against the candidate prompt and score it per issue. `first_message` is the opening line that applies."""
    by_metric = {m.id: m for m in db.scalars(select(Metric).where(Metric.id.in_({i.metric_id for i in issues if i.metric_id}))).all()} if issues else {}
    # the judge reads the same expert guidance in replay as on live calls, so a metric means the same thing everywhere
    first = next(iter(calls + controls), None)
    guidance = memory.guidance(db, first.project_id, first.agent_id, Audience.JUDGE) if first is not None else ""
    sem = asyncio.Semaphore(REPLAY_PARALLEL)

    async def play(call: CallLog) -> list[TranscriptTurn]:
        async with sem:
            try:
                return await (_replay(llm, prompt, call, first_message) if first_message else _replay(llm, prompt, call))
            except Exception:  # noqa: BLE001 - one bad replay should not lose the round
                return []

    chosen: dict[int, list[CallLog]] = {}
    cited: dict[int, int] = {}
    for issue in issues:
        ids = {e.get("call_id") for e in evidence_store.entries(issue)}
        evidence = [c for c in calls if c.id in ids]
        cited[issue.id] = len(evidence)
        chosen[issue.id] = sorted(evidence, key=lambda c: (c.created_at is not None, c.created_at, c.id), reverse=True)[:REPLAY_PER_ISSUE]  # pyright: ignore[reportUnnecessaryComparison]
    needed = {c.id for picked in chosen.values() for c in picked}
    everyone = [c for c in calls if c.id in needed] + controls
    knowledge = {c.id: context_for(db, c).knowledge for c in everyone}  # what each conversation's agent knew
    played: dict[int, list[TranscriptTurn]] = dict(zip([c.id for c in everyone], await asyncio.gather(*(play(c) for c in everyone))))

    cache: dict[tuple[int, int], Replayed] = {}

    async def verdict(call: CallLog, metric: Metric) -> Replayed:
        """As _score answers. An empty replay is a failure."""
        key = (call.id, metric.id)
        if key not in cache:
            replay = played.get(call.id) or []
            cache[key] = (await _score(call, replay, prompt, [metric], llm, guidance, knowledge[call.id])).get(metric.id, False) if replay else False
        return cache[key]

    rows = []
    for issue in issues:
        metric = by_metric.get(issue.metric_id)
        evidence = chosen.get(issue.id, [])
        passing = []
        if metric is not None:
            for call in evidence:
                if await verdict(call, metric) is True:
                    passing.append(call.id)
        failing = [c.id for c in evidence if c.id not in passing]
        row = {"issue_id": issue.id, "title": issue.title, "passed": len(passing), "total": len(evidence), "failing": failing}
        # the conversations this replay stood for: one the issue gains later (a merge, new evidence) needs another replay
        row["covers"] = sorted(c.id for c in calls if c.id in {e.get("call_id") for e in evidence_store.entries(issue)})
        if cited.get(issue.id, 0) > len(evidence):  # replayed on the newest few of the conversations it cites
            row["sampled_from"] = cited[issue.id]
        rows.append(row)

    regressions, unjudged = [], []
    for control in controls:
        was_passing = {s.metric_id for s in score_store.rows(db, call_ids=[control.id], passed=True)}
        metrics = [m for m in by_metric.values() if m.id in was_passing] or list(by_metric.values())
        unknown = False
        for metric in metrics:
            got = await verdict(control, metric)
            if got is False:  # a metric that does not apply to the replay is not a regression
                regressions.append(control.id)
                break
            unknown = unknown or got == "unjudged"
        else:
            if unknown:
                unjudged.append(control.id)
    return {
        "call_ids": [c.id for c in calls],
        "control_ids": [c.id for c in controls],
        "rows": rows,
        "controls": {"passed": len(controls) - len(regressions) - len(unjudged), "total": len(controls), "regressions": regressions, "unjudged": unjudged},
    }
