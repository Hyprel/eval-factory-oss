# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""SME review: an expert flags a conversation that did not go well; the notes are distilled into memory."""
from __future__ import annotations

from typing import Optional, TypedDict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..services import evidence as evidence_store
from ..services import scores as score_store
from ..services import sor_ledger
from .. import intake_mask, loop_ledger, memory, stack
from ..db import get_db
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, current, owned
from ..models import Agent, CallLog, Memory, MemoryRow, SmeNote, SmeNoteRow
from ..enums import Audience, IssueStatus, ScoreStatus, SorCategory

router = APIRouter(route_class=DeclaredRoute)


class NoteCheck(TypedDict):
    metric_id: int
    name: str


class NoteIssue(TypedDict):
    id: int
    title: str
    status: IssueStatus


class NoteJourney(TypedDict):
    """Where a note has got to in the loop; all null for a note without an agent or one the ledger does not hold."""

    check: Optional[NoteCheck]
    issue: Optional[NoteIssue]
    progress: Optional[list[loop_ledger.LedgerStep]]
    position: Optional[str]


NO_JOURNEY: NoteJourney = {"check": None, "issue": None, "progress": None, "position": None}


def _journeys(db: Session, project_id: int, notes: list[SmeNote], agent_id: Optional[int] = None) -> dict[int, NoteJourney]:
    """Where each note has got to in the loop: the expert check written from it, the issue on that check, and the
    ledger's five milestones for its conversation. One ledger read for all of them. Notes without an agent have none."""
    notes = [n for n in notes if n.agent_id]
    if not notes:
        return {}
    facts = loop_ledger.Facts(db, project_id, agent_id)
    calls = {c.id: c for c in facts.calls}
    missing = {n.call_log_id for n in notes} - set(calls)
    if missing:  # older than the ledger's window, or a UAT conversation: still show how far it got
        calls.update({c.id: c for c in db.scalars(select(CallLog).where(CallLog.id.in_(missing), CallLog.project_id == project_id))})
        for s in score_store.rows(db, call_ids=missing, passed=False, status=ScoreStatus.OK):
            facts.failed.setdefault(s.call_log_id, []).append(s)
    checks = memory.checks_of(db, project_id, [n.id for n in notes])
    out: dict[int, NoteJourney] = {}
    for n in notes:
        call = calls.get(n.call_log_id)
        if call is None or call.agent_id not in facts.agents:
            continue
        check = checks.get(n.id)
        cited = facts.by_call.get(call.id, [])
        issue = next((i for i in cited if check is not None and i.metric_id == check.id), None)
        if issue is None and check is not None:
            # two notes about the same fault are one root cause: the later note's finding was folded into the issue
            # the first one opened, which keeps the first note's check. It is still this note's root cause.
            named = [i for i in cited if any(e.get("call_id") == call.id and check.name in (e.get("metrics") or []) for e in evidence_store.entries(i))]
            issue = (named or cited or [None])[0]
        if issue is None:
            # no issue linked to this note yet: its own state, not the conversation's other issues (whose "Fix failed"
            # or "Root cause complete" said nothing about this note)
            steps, position = _not_analyzed(), "rca"
        else:
            steps = loop_ledger.progress(facts, call)
            position = loop_ledger.position(steps, facts.by_call.get(call.id, []))
        out[n.id] = {
            "check": {"metric_id": check.id, "name": check.name} if check else None,
            "issue": {"id": issue.id, "title": issue.title, "status": issue.status} if issue else None,
            "progress": steps,
            "position": position,
        }
    return out


def _not_analyzed() -> list[loop_ledger.LedgerStep]:
    """A note's milestones before a root cause is linked to it: flagged by the expert, root cause next."""
    own = {"flagged": ("complete", "Flagged by an expert"), "rca": ("pending", "Not diagnosed yet"),
           "replay": ("blocked", "Waits for a root cause"), "released": ("blocked", "Waits for a fix that passes UAT"),
           "confirmed": ("blocked", "Waits for the release")}
    return [{**m, "status": own[m["key"]][0], "detail": own[m["key"]][1]} for m in loop_ledger.MILESTONES]


class SmeJourneySummary(TypedDict):
    notes: int
    checks: int
    released: int
    closed: int


def _journey_summary(notes: list[SmeNote], journeys: dict[int, NoteJourney]) -> SmeJourneySummary:
    """How far the notes have travelled: turned into a check, released with a fix, closed in production."""
    mine = [j for j in (journeys.get(n.id) for n in notes) if j and j["issue"]]
    return {
        "notes": len(notes),
        "checks": sum(1 for n in notes if (journeys.get(n.id) or NO_JOURNEY)["check"]),
        "released": sum(1 for j in mine if any(s["key"] == "released" and s["status"] in loop_ledger.DONE for s in j["progress"] or [])),
        "closed": sum(1 for j in mine if j["position"] == "closed"),
    }


class SmeNoteOut(SmeNoteRow, NoteJourney):
    external_id: str
    agent_name: str


def _notes_out(db: Session, notes: list[SmeNote], journeys: Optional[dict[int, NoteJourney]] = None) -> list[SmeNoteOut]:
    calls = {c.id: c for c in db.scalars(select(CallLog).where(CallLog.id.in_({n.call_log_id for n in notes})))} if notes else {}
    agents = {a.id: a.name for a in db.scalars(select(Agent).where(Agent.id.in_({n.agent_id for n in notes if n.agent_id})))} if notes else {}
    out = []
    for n in notes:
        call = calls.get(n.call_log_id)
        out.append({
            **n.as_dict(),
            "external_id": (call.external_id if call else "") or f"call {n.call_log_id}",
            "agent_name": agents.get(n.agent_id, ""),
            "author": n.author or "A teammate",
            **((journeys or {}).get(n.id) or NO_JOURNEY),
        })
    return out


class MemoryOut(MemoryRow):
    agent_name: str
    notes: int  # how many expert notes it came from


def _memory_out(m: Memory, agents: dict[int, str]) -> MemoryOut:
    return {**m.as_dict(), "agent_name": agents.get(m.agent_id, "") if m.agent_id else "", "notes": len(m.note_ids or [])}


class CallNotes(TypedDict):
    notes: list[SmeNoteOut]


@router.get("/calls/{call_id}/sme")
def call_notes(call_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> CallNotes:
    call = owned(db, CallLog, call_id, p)
    notes = list(db.scalars(select(SmeNote).where(SmeNote.call_log_id == call.id).order_by(SmeNote.id)).all())
    journeys = _journeys(db, p.project_id, notes, call.agent_id) if call.agent_id else {}
    return {"notes": _notes_out(db, notes, journeys)}


class NoteIn(BaseModel):
    reason: str = Field(max_length=4000)


class NoteAdded(TypedDict):
    note: SmeNoteOut
    success: Optional[bool]  # the conversation's verdict now


@router.post("/calls/{call_id}/sme")
def add_note(call_id: int, body: NoteIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> NoteAdded:
    """Record that this conversation did not go well. It counts as failed from now on, whatever the metrics say."""
    call = owned(db, CallLog, call_id, p)
    reason = body.reason.strip()
    if not reason:
        raise HTTPException(422, "Write why the conversation did not go well")
    reason = intake_mask.mask_text(p.project_id, reason)
    note = SmeNote(project_id=p.project_id, agent_id=call.agent_id, call_log_id=call.id, reason=reason,
                   author=((p.user or {}).get("name") or (p.user or {}).get("email") or "").strip() or "API key")
    db.add(note)
    db.flush()
    memory.sync_sme_score(db, call)
    # never the note's words: they go when the conversation does, and the ledger cannot be blanked
    sor_ledger.record(db, p, action="sme.review", category=SorCategory.GOVERNANCE, entity_type="conversation", entity_id=call.id,
                      entity_name=f"Conversation {call.id}", summary=f"Expert review marked conversation {call.id} as failed",
                      after={"note_id": note.id, "conversation_id": call.id})
    db.commit()
    return {"note": _notes_out(db, [note])[0], "success": call.success}


class NoteDeleted(Ok):
    success: Optional[bool]  # the conversation's verdict now; null when the conversation is gone


@router.delete("/sme/{note_id}")
def delete_note(note_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> NoteDeleted:
    note = owned(db, SmeNote, note_id, p)
    call = db.get(CallLog, note.call_log_id)
    db.delete(note)
    db.flush()
    memory.forget_note(db, note_id, p.project_id)
    if call is not None:
        memory.sync_sme_score(db, call)
    sor_ledger.record(db, p, action="sme.review_delete", category=SorCategory.GOVERNANCE, entity_type="sme_note", entity_id=note_id,
                      entity_name=f"Review note {note_id}", summary=f"Removed an expert review note from conversation {note.call_log_id}",
                      before={"note_id": note_id, "conversation_id": note.call_log_id})
    db.commit()
    return {"ok": True, "success": call.success if call is not None else None}


class SmeNoteList(TypedDict):
    items: list[SmeNoteOut]
    total: int
    summary: SmeJourneySummary


@router.get("/sme/notes")
def list_notes(agent_id: Optional[int] = None, limit: int = 200, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SmeNoteList:
    q = select(SmeNote).where(SmeNote.project_id == p.project_id)
    if agent_id:
        q = q.where(SmeNote.agent_id == agent_id)
    every = list(db.scalars(q.order_by(SmeNote.id.desc())).all())
    journeys = _journeys(db, p.project_id, every, agent_id or None)
    notes = every[: max(1, min(limit, 500))]
    return {"items": _notes_out(db, notes, journeys), "total": len(every), "summary": _journey_summary(every, journeys)}


class MemoryList(TypedDict):
    items: list[MemoryOut]
    notes: int  # expert notes in scope
    new_notes: int
    generated_at: Optional[str]


def _memories(db: Session, p: Principal, agent_id: Optional[int]) -> MemoryList:
    rows = memory.current(db, p.project_id, agent_id)
    agents = {a.id: a.name for a in db.scalars(select(Agent).where(Agent.project_id == p.project_id))}
    q = select(SmeNote).where(SmeNote.project_id == p.project_id)
    if agent_id:
        q = q.where(SmeNote.agent_id == agent_id)
    notes = db.scalars(q).all()
    used = {i for m in rows for i in m.note_ids or []}
    newest = max(rows, key=lambda m: m.created_at) if rows else None
    return {
        "items": [_memory_out(m, agents) for m in rows],
        "notes": len(notes),
        # notes written since memory was last generated: the reason to press the button again
        "new_notes": sum(1 for n in notes if n.id not in used),
        "generated_at": newest.as_dict()["created_at"] if newest else None,
    }


@router.get("/memories")
def list_memories(agent_id: Optional[int] = None, p: Principal = Depends(current), db: Session = Depends(get_db)) -> MemoryList:
    """The current memory: the latest batch for each agent, switched on or off."""
    return _memories(db, p, agent_id)


class OptimizeIn(BaseModel):
    agent_id: Optional[int] = None


class MemoryOptimized(MemoryList):
    created: int


@router.post("/memories/optimize")
async def optimize(body: OptimizeIn = OptimizeIn(), p: Principal = Depends(current), db: Session = Depends(get_db)) -> MemoryOptimized:
    """Read every SME note and write a fresh, deduplicated set of memories. The previous set is switched off."""
    if body.agent_id:
        owned(db, Agent, body.agent_id, p)
    try:
        llm = stack.judge_llm(db, p.project)
    except stack.MissingCredential as exc:
        raise HTTPException(422, str(exc)) from exc
    try:
        created = await memory.optimize(db, p.project_id, body.agent_id or None, llm)
    except memory.NothingToLearn as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - the model call failed or returned nothing usable; nothing was changed
        db.rollback()
        raise HTTPException(424, str(exc)) from exc  # 424, not 502: Cloudflare replaces a 502's body with its own page
    db.commit()
    return {**_memories(db, p, body.agent_id or None), "created": len(created)}


class MemoryPatch(BaseModel):
    enabled: Optional[bool] = None
    text: Optional[str] = Field(default=None, max_length=400)
    applies_to: Optional[str] = None


@router.patch("/memories/{memory_id}")
def update_memory(memory_id: int, body: MemoryPatch, p: Principal = Depends(current), db: Session = Depends(get_db)) -> MemoryOut:
    row = owned(db, Memory, memory_id, p)
    if body.enabled is not None:
        row.enabled = body.enabled
    if body.text is not None:
        text = " ".join(body.text.split())
        if not text:
            raise HTTPException(422, "A memory needs some text")
        row.text = intake_mask.mask_text(p.project_id, text)
    if body.applies_to is not None:
        if body.applies_to not in memory.AUDIENCES:
            raise HTTPException(422, "applies_to must be judge, agent or both")
        row.applies_to = Audience(body.applies_to)
    db.commit()
    agents = {a.id: a.name for a in db.scalars(select(Agent).where(Agent.project_id == p.project_id))}
    return _memory_out(row, agents)


@router.delete("/memories/{memory_id}")
def delete_memory(memory_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    row = owned(db, Memory, memory_id, p)
    db.delete(row)
    db.commit()
    return {"ok": True}
