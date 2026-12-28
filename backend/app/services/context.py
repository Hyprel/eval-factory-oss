# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What a conversation's agent ran on, its prompt and knowledge: kept as it was when the conversation was first stored,
so that a later scoring judges by the rules of the day (contract §7)."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Literal, NamedTuple, Optional

from sqlalchemy import ColumnElement, delete, exists, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from ..models import Agent, CallLog, ContextSnapshot, KnowledgeDocument, KnowledgeText

LIMIT_BYTES = 40_960  # of extracted text per agent, what judges read


class CallContext(NamedTuple):
    agent_prompt: str
    knowledge: list[KnowledgeText]
    sha256: str
    pinned: Literal["call_time", "current"]


class Settled(NamedTuple):
    document: KnowledgeDocument
    reason: str  # "" when judges read it


def settle(documents: Sequence[KnowledgeDocument]) -> list[Settled]:
    """Which documents judges read: oldest first, whole or not at all; a later, smaller one may still fit."""
    free, out = LIMIT_BYTES, []
    for document in sorted(documents, key=lambda d: (d.created_at, d.id)):
        fits = document.bytes <= free
        free -= document.bytes if fits else 0
        out.append(Settled(document, "" if fits else
                           f"Too long: {math.ceil(document.bytes / 1024)} KB of text, and {free // 1024} KB is free. Judges do not read it."))
    return out


def documents_of(db: Session, project_id: int, agent_id: int) -> list[KnowledgeDocument]:
    return list(db.scalars(select(KnowledgeDocument).where(KnowledgeDocument.project_id == project_id, KnowledgeDocument.agent_id == agent_id)))


def _sent_prompt(call: CallLog) -> str:
    """The prompt the platform sent with the call."""
    return str((call.agent_snapshot or {}).get("system_prompt") or "")


def _present(db: Session, call: CallLog) -> tuple[str, list[KnowledgeText]]:
    agent = db.get(Agent, call.agent_id) if call.agent_id else None
    if agent is None or agent.project_id != call.project_id:
        return _sent_prompt(call), []
    knowledge = [KnowledgeText(doc_id=d.id, name=d.name, text=d.text)
                 for d, reason in settle(documents_of(db, call.project_id, agent.id)) if not reason]
    return _sent_prompt(call) or agent.description or "", knowledge


def _hashed(prompt: str, knowledge: Sequence[KnowledgeText]) -> str:
    return hashlib.sha256(json.dumps([prompt, list(knowledge)], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def pin(db: Session, call: CallLog, *, first: bool) -> None:
    """Keep what `call`'s agent ran on, when the conversation is first stored. Later, only a new prompt the platform sends
    replaces the kept one, beside the knowledge already kept."""
    kept = None
    if first:
        prompt, knowledge = _present(db, call)
        agent_id = call.agent_id
        if not agent_id and not prompt:
            return
    else:
        kept = db.get(ContextSnapshot, call.context_snapshot_id) if call.context_snapshot_id else None
        # one of a conversation moved since is read as the present anyway (`context_for`)
        if kept is None or call.agent_id not in (kept.agent_id, None) or not (prompt := _sent_prompt(call)) or prompt == kept.agent_prompt:
            return
        agent_id, knowledge = kept.agent_id, kept.knowledge
    sha256 = _hashed(prompt, knowledge)
    db.execute(pg_insert(ContextSnapshot)
               .values(project_id=call.project_id, agent_id=agent_id, sha256=sha256, agent_prompt=prompt, knowledge=knowledge)
               .on_conflict_do_nothing(constraint="uq_context_snapshots_agent_sha256"))
    agent = ContextSnapshot.agent_id.is_(None) if agent_id is None else ContextSnapshot.agent_id == agent_id
    call.context_snapshot_id = db.scalar(select(ContextSnapshot.id)
                                         .where(ContextSnapshot.project_id == call.project_id, agent, ContextSnapshot.sha256 == sha256)
                                         .with_for_update(read=True, key_share=True))
    if kept is not None:
        db.flush()  # the conversation points at the new one before the old is looked at
        drop_unused(db, call.project_id, ContextSnapshot.id == kept.id)


def drop_unused(db: Session, project_id: int, which: ColumnElement[bool]) -> None:
    """Delete those of these context snapshots that no conversation points at."""
    # locked first, in a statement of its own: whoever is pinning one holds it, and the delete then sees their pointer
    ids = db.scalars(select(ContextSnapshot.id).where(ContextSnapshot.project_id == project_id, which)
                     .order_by(ContextSnapshot.id).with_for_update()).all()
    db.execute(delete(ContextSnapshot).where(ContextSnapshot.id.in_(ids),
                                             ~exists().where(CallLog.context_snapshot_id == ContextSnapshot.id))
               .execution_options(synchronize_session=False))


def context_for(db: Session, call: CallLog) -> CallContext:
    """The snapshot pinned to the conversation. Without one, or with one of an agent or project it has since been moved
    from, the present prompt and knowledge, marked `current`. A deleted agent's conversations keep theirs."""
    kept: Optional[ContextSnapshot] = db.get(ContextSnapshot, call.context_snapshot_id) if call.context_snapshot_id else None
    if kept is not None and kept.project_id == call.project_id and call.agent_id in (kept.agent_id, None):
        return CallContext(kept.agent_prompt, list(kept.knowledge or []), kept.sha256, "call_time")
    prompt, knowledge = _present(db, call)
    return CallContext(prompt, knowledge, _hashed(prompt, knowledge), "current")
