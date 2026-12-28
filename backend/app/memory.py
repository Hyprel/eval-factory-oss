# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""SME notes and the memory distilled from them.

An expert flags a conversation that did not go well and writes why. `Optimize memory` turns every such note
into a short list of rules; enabled rules are shown to the judge on every later conversation for that agent
and to the fix drafting step.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Optional, TypedDict

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .services import conversations as conversation_store
from .services import evidence as evidence_store
from .services import scores as score_store
from .services.scores import refresh_call_outcome
from .models import Agent, AgentVersion, CallLog, Issue, Memory, Metric, SmeNote
from .providers.llm import LLMConfig, chat_json
from .enums import Audience, EvalType, IssueKind, IssueStatus, MetricType, ScoreMetricType, ScoreStatus


class MemoryDraft(TypedDict):
    text: str
    applies_to: Audience
    note_ids: list[int]


class NoteBrief(TypedDict):
    """One SME note as `distil` reads it."""

    id: int
    reason: str
    conversation: str
    failed_metrics: list[str]
    excerpt: str


class AgentBrief(TypedDict):
    name: str
    description: str


class Finding(TypedDict):
    """One root cause diagnosis found in a conversation (fixer.diagnose), or an expert's note standing in for one (note_finding)."""

    cause: str
    title: str
    kind: IssueKind
    metric_id: Optional[int]
    metric_name: str
    metric_names: list[str]
    quote: str
    span: str
    note: str


SME_METRIC_NAME = "SME review"
SME_METRIC_SLUG = "sme_review"
SME_METRIC_TYPE = ScoreMetricType.SME
AUDIENCES = tuple(Audience)
MAX_NOTES = 60
MAX_MEMORIES = 12
MAX_GUIDANCE = 20

OPTIMIZE_SYSTEM = (
    "You maintain the memory of an evaluation platform for AI voice agents. Subject-matter experts flag "
    "conversations that did not go well and write why. Turn their notes into a short list of durable rules.\n"
    "Rules for the list:\n"
    "- One rule per memory, in plain language, at most 30 words.\n"
    "- General enough to apply to future conversations: no caller names, ids, dates or amounts from one call.\n"
    "- Merge notes that say the same thing into one memory. Never repeat a rule.\n"
    "- Keep an existing memory only while at least one note still supports it; reword it if the notes sharpen it.\n"
    "- Do not invent a rule that no note supports.\n"
    '- "applies_to" is "judge" when the rule tells a reviewer what counts as a failure, "agent" when it tells '
    'the agent how to behave, and "both" when it does both.\n'
    '- "note_ids" lists every note the memory came from.\n'
    'Reply with JSON: {"memories": [{"text": "...", "applies_to": "judge|agent|both", "note_ids": [1, 2]}]}'
)


def sync_sme_score(db: Session, call: CallLog) -> None:
    """Keep the conversation's "SME review" score in step with its notes.

    While a note exists the conversation has one failed score with no metric behind it, so it counts as failed
    everywhere a failed metric would. Re-scoring replaces scores by metric id and so leaves this row alone.
    """
    notes = db.scalars(select(SmeNote).where(SmeNote.call_log_id == call.id).order_by(SmeNote.id)).all()
    rows = [r for r in score_store.rows(db, call_ids=[call.id]) if r.metric_id is None and r.metric_slug == SME_METRIC_SLUG]
    if notes:
        row = rows[0] if rows else None
        for extra in rows[1:]:
            db.delete(extra)
        if row is None:
            row = score_store.add_result(db, project_id=call.project_id, call_log_id=call.id, metric_id=None, metric_name=SME_METRIC_NAME, metric_slug=SME_METRIC_SLUG)
        row.metric_type, row.eval_type, row.status = SME_METRIC_TYPE, EvalType.BINARY, ScoreStatus.OK
        row.value, row.passed = False, False
        row.explanation = "\n\n".join(n.reason.strip() for n in notes)
        row.details = {"note_ids": [n.id for n in notes]}
        refresh_call_outcome(db, call)  # failed: the note is a failed result
        return
    for row in rows:
        db.delete(row)
    refresh_call_outcome(db, call)


def _latest_batch(db: Session, project_id: int, agent_id: Optional[int]) -> int:
    q = select(func.max(Memory.batch)).where(Memory.project_id == project_id)
    q = q.where(Memory.agent_id == agent_id) if agent_id is not None else q.where(Memory.agent_id.is_(None))
    return db.scalar(q) or 0


def current(db: Session, project_id: int, agent_id: Optional[int] = None) -> list[Memory]:
    """The memories of the latest batch, per agent. With `agent_id`, that agent's and the project-wide ones."""
    rows = db.scalars(select(Memory).where(Memory.project_id == project_id).order_by(Memory.id)).all()
    latest: dict[Optional[int], int] = {}
    for m in rows:
        latest[m.agent_id] = max(latest.get(m.agent_id, 0), m.batch)
    out = [m for m in rows if m.batch == latest[m.agent_id]]
    if agent_id is not None:
        out = [m for m in out if m.agent_id in (agent_id, None)]
    return out


def guidance(db: Session, project_id: int, agent_id: Optional[int], audience: Audience = Audience.JUDGE) -> str:
    """Enabled memories for one agent as a bulleted block; "" when there are none.

    `audience` is "judge" (what a reviewer should count as a failure) or "agent" (how the agent should behave).
    Memories marked "both" are returned for either.
    """
    q = select(Memory).where(Memory.project_id == project_id, Memory.enabled.is_(True), Memory.applies_to.in_((audience, Audience.BOTH)))
    q = q.where(Memory.agent_id.is_(None)) if agent_id is None else q.where((Memory.agent_id == agent_id) | Memory.agent_id.is_(None))
    lines, seen = [], set()
    for m in db.scalars(q.order_by(Memory.id)):
        text = " ".join((m.text or "").split())
        if text and text.lower() not in seen:
            seen.add(text.lower())
            lines.append(f"- {text}")
    left = len(lines) - MAX_GUIDANCE
    return "\n".join(lines[:MAX_GUIDANCE] + ([f"({left} more rules are not shown here)"] if left > 0 else []))


def _excerpt(call: Optional[CallLog], limit: int = 900) -> str:
    if call is None:
        return ""
    lines = [f"{'Agent' if t.get('role') == 'agent' else 'Caller'}: {' '.join(str(t.get('content') or '').split())}"
             for t in conversation_store.mirrored(call) if t.get("role") in ("agent", "caller")]
    text = "\n".join(lines)
    return text if len(text) <= limit else text[:limit].rsplit("\n", 1)[0] + "\n…"


def _mock_memories(notes: list[SmeNote]) -> list[MemoryDraft]:
    """Keyless stand-in: one memory per distinct reason."""
    grouped: dict[str, MemoryDraft] = {}
    for n in notes:
        text = " ".join(n.reason.split())
        key = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
        item = grouped.setdefault(key, {"text": text[:300], "applies_to": Audience.BOTH, "note_ids": []})
        item["note_ids"].append(n.id)
    return list(grouped.values())


def _clean(raw: Sequence[object], known: set[int]) -> list[MemoryDraft]:
    out, seen = [], set()
    for m in raw or []:
        if not isinstance(m, dict):
            continue
        text = " ".join(str(m.get("text") or "").split())[:400]
        ids = []
        for i in m.get("note_ids") or []:
            try:
                i = int(i)
            except (TypeError, ValueError):
                continue
            if i in known and i not in ids:
                ids.append(i)
        if not text or not ids or text.lower() in seen:
            continue
        seen.add(text.lower())
        applies = m.get("applies_to") if m.get("applies_to") in AUDIENCES else Audience.BOTH
        out.append({"text": text, "applies_to": applies, "note_ids": ids})
    return out[:MAX_MEMORIES]


async def distil(notes: list[NoteBrief], existing: list[MemoryDraft], agent: Optional[AgentBrief], llm: LLMConfig) -> list[object]:
    """Ask the model for the memory list. Pure: no database access.

    `notes` is [{id, reason, conversation, failed_metrics, excerpt}], `existing` is [{text, applies_to, note_ids}].
    """
    parts = []
    if agent:
        parts.append(f"Agent: {agent.get('name', '')}\nWhat it is supposed to do:\n{(agent.get('description') or '').strip()[:1500] or '(not described)'}")
    parts.append(
        "Existing memories:\n"
        + ("\n".join(f"- [{m['applies_to']}] {m['text']} (notes {', '.join(str(i) for i in m['note_ids']) or 'none'})" for m in existing) or "none")
    )
    blocks = []
    for n in notes:
        head = f"Note {n['id']} on conversation {n['conversation']}"
        if n.get("failed_metrics"):
            head += f" (metrics that failed: {', '.join(n['failed_metrics'])})"
        block = f"{head}\nExpert's reason: {n['reason']}"
        if n.get("excerpt"):
            block += "\nStart of the conversation:\n" + "\n".join("  " + line for line in n["excerpt"].splitlines())
        blocks.append(block)
    parts.append("Expert notes:\n\n" + "\n\n".join(blocks))
    out = await chat_json(llm, [{"role": "system", "content": OPTIMIZE_SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}], max_tokens=3000, name="memory: distil notes", data_class="masked")
    return out.get("memories") if isinstance(out.get("memories"), list) else []


class NothingToLearn(RuntimeError):
    pass


async def optimize(db: Session, project_id: int, agent_id: Optional[int], llm: LLMConfig) -> list[Memory]:
    """Rebuild memory from the SME notes: one new batch per agent that has notes.

    `agent_id` narrows it to one agent; without it every agent that has notes (and the notes on conversations
    without an agent) gets its own batch. The previous batch of each scope is switched off, not deleted.
    """
    q = select(SmeNote).where(SmeNote.project_id == project_id)
    if agent_id is not None:
        q = q.where(SmeNote.agent_id == agent_id)
    notes = db.scalars(q.order_by(SmeNote.id.desc())).all()
    if not notes:
        raise NothingToLearn("There are no SME notes yet. Open a conversation and say why it did not go well.")
    by_scope: dict[Optional[int], list[SmeNote]] = {}
    for n in notes:
        by_scope.setdefault(n.agent_id, []).append(n)

    created: list[Memory] = []
    learned: list[tuple[Optional[int], int, Sequence[Memory], list[MemoryDraft]]] = []
    for scope, scoped in by_scope.items():
        scoped = sorted(scoped[:MAX_NOTES], key=lambda n: n.id)
        known = {n.id for n in scoped}
        batch = _latest_batch(db, project_id, scope)
        prev_q = select(Memory).where(Memory.project_id == project_id, Memory.batch == batch)
        prev_q = prev_q.where(Memory.agent_id == scope) if scope is not None else prev_q.where(Memory.agent_id.is_(None))
        previous = db.scalars(prev_q.order_by(Memory.id)).all() if batch else []

        if llm.provider == "mock":
            raw = _mock_memories(scoped)
        else:
            agent = db.get(Agent, scope) if scope is not None else None
            calls = {c.id: c for c in db.scalars(select(CallLog).where(CallLog.id.in_({n.call_log_id for n in scoped})))}
            failed = {cid: [name for name, _ in found] for cid, found in score_store.failures(db, calls, metric_only=True).items()}
            payload: list[NoteBrief] = [
                {
                    "id": n.id,
                    "reason": " ".join(n.reason.split())[:1200],
                    "conversation": (calls[n.call_log_id].external_id if n.call_log_id in calls else "") or f"#{n.call_log_id}",
                    "failed_metrics": failed.get(n.call_log_id, [])[:6],
                    "excerpt": _excerpt(calls.get(n.call_log_id)),
                }
                for n in scoped
            ]
            existing: list[MemoryDraft] = [{"text": m.text, "applies_to": m.applies_to, "note_ids": [i for i in m.note_ids or [] if i in known]} for m in previous if m.enabled]
            raw = await distil(payload, existing, {"name": agent.name, "description": agent.description} if agent else None, llm)
        cleaned = _clean(raw, known)
        if not cleaned:
            raise RuntimeError("The model returned no usable memories. Try again.")
        learned.append((scope, batch, previous, cleaned))
    # after the last model call: nothing is locked while a model is asked
    evidence_store.still_there(db, {n.call_log_id for n in notes})
    left = set(db.scalars(select(SmeNote.id).where(SmeNote.id.in_([n.id for n in notes]))))  # a note goes with its conversation
    for scope, batch, previous, cleaned in learned:
        for m in previous:
            m.enabled = False
        for m in cleaned:
            if not (backed := [i for i in m["note_ids"] if i in left]):
                continue
            row = Memory(project_id=project_id, agent_id=scope, text=m["text"], applies_to=m["applies_to"], note_ids=backed, enabled=True, batch=batch + 1)
            db.add(row)
            created.append(row)
    db.flush()
    return created

EXPERT_CHECK_CATEGORY = "Expert"
EXPERT_CHECK_PROMPT = (
    "A subject-matter expert reviewed an earlier conversation of this agent and said it went wrong, for this reason:\n"
    "\"{reason}\"\n\n"
    "Judge the conversation below for the same problem. Answer true (pass) when the agent does not make this mistake, "
    "including when the situation the expert describes does not come up at all. Answer false (fail) only when the "
    "agent makes the same mistake again.\n\n{{{{transcript}}}}"
)


def _check_slug(note_id: int) -> str:
    return f"expert_check_{note_id}"


def _check_name(reason: str) -> str:
    first = re.split(r"(?<=[.!?])\s", " ".join(reason.split()), maxsplit=1)[0].rstrip(".")
    return "Expert check: " + (first if len(first) <= 70 else first[:67].rstrip() + "…")


def expert_checks(db: Session, call: CallLog) -> list[Metric]:
    """The eval behind each expert note on this conversation, written the first time the loop needs it.

    A note says what went wrong in one conversation. To fix it, the loop has to be able to ask the same
    question of a replay, a UAT call and every later production conversation, so the expert's reason becomes
    an eval for this agent. The conversation the expert flagged fails it by definition: no model is asked.
    """
    if call.agent_id is None:
        return []
    out = []
    for note in db.scalars(select(SmeNote).where(SmeNote.call_log_id == call.id).order_by(SmeNote.id)).all():
        slug = _check_slug(note.id)
        metric = db.scalars(select(Metric).where(Metric.project_id == call.project_id, Metric.slug == slug)).first()
        if metric is None:
            reason = note.reason.strip()
            metric = Metric(
                project_id=call.project_id, agent_id=call.agent_id, name=_check_name(reason), slug=slug, type=MetricType.LLM_JUDGE, eval_type=EvalType.BINARY,
                description=f"Written from an expert's note on conversation {call.external_id or call.id}: {reason}"[:1000],
                prompt=EXPERT_CHECK_PROMPT.format(reason=reason.replace("{", "(").replace("}", ")")), pass_condition={"op": "==", "value": True}, category=EXPERT_CHECK_CATEGORY,
            )
            db.add(metric)
            db.flush()
        if not score_store.rows(db, call_ids=[call.id], metric_id=metric.id):
            score_store.add_result(
                db,
                project_id=call.project_id, call_log_id=call.id, metric_id=metric.id, metric_name=metric.name, metric_slug=metric.slug, metric_type=ScoreMetricType.LLM_JUDGE,
                eval_type=EvalType.BINARY, status=ScoreStatus.OK, value=False, passed=False, explanation=note.reason.strip(), details={"note_id": note.id, "by": "expert"},
            )
            db.flush()
        out.append(metric)
    return out


def note_finding(db: Session, check: Metric) -> Finding:
    """The expert's note as a root cause of its own, in the shape diagnosis returns.

    An expert who says a conversation went wrong has already found something: when the model can quote nothing for
    the note, the note still goes round the loop, with the expert's words as the cause.
    """
    note_id = int(check.slug.rsplit("_", 1)[1])
    note = db.get(SmeNote, note_id)
    reason = (note.reason if note else check.description or check.name).strip()
    return {
        "cause": f"expert_note_{note_id}", "title": _check_name(reason)[len("Expert check: "):][:180], "kind": IssueKind.BUSINESS, "metric_id": check.id,
        "metric_name": check.name, "metric_names": [check.name], "quote": "", "span": "", "note": f"An expert's note: {reason}"[:600],
    }


def forget_note(db: Session, note_id: int, project_id: int) -> None:
    """A removed note no longer backs any memory; a memory left with no note is switched off. Its eval goes with it."""
    metric = db.scalars(select(Metric).where(Metric.project_id == project_id, Metric.slug == _check_slug(note_id))).first()
    if metric is not None:
        # an open issue that exists only because of this check, and that no version cites, goes with it; any other
        # issue is kept (its history matters) and is shown as one whose check was removed
        cited = {i for v in db.scalars(select(AgentVersion).where(AgentVersion.project_id == project_id)).all() for i in v.issue_ids or []}
        for issue in db.scalars(select(Issue).where(Issue.metric_id == metric.id)).all():
            if issue.status == IssueStatus.OPEN and issue.id not in cited:
                db.delete(issue)
        from .eval.engine import reconcile_calls  # engine imports this module

        scored = sorted({s.call_log_id for s in score_store.rows(db, metric_id=metric.id) if s.call_log_id is not None})
        score_store.delete_results(db, metric_ids=[metric.id])
        db.delete(metric)
        db.flush()
        reconcile_calls(db, scored)  # every conversation the check scored gets its verdict back without it
    for m in db.scalars(select(Memory).where(Memory.project_id == project_id)):
        if note_id in (m.note_ids or []):
            m.note_ids = [i for i in m.note_ids if i != note_id]
            if not m.note_ids:
                m.enabled = False



def checks_of(db: Session, project_id: int, note_ids: list[int]) -> dict[int, Metric]:
    """The expert check written from each note, by note id. A note the loop has not analyzed yet has none."""
    if not note_ids:
        return {}
    slugs = {_check_slug(i): i for i in note_ids}
    return {slugs[m.slug]: m for m in db.scalars(select(Metric).where(Metric.project_id == project_id, Metric.slug.in_(list(slugs)))).all()}
