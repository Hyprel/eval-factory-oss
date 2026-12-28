# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""An agent's knowledge base (contract §7): documents whose text judges read. The file is read once and not kept; only
its masked text is."""
from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile
from starlette.types import Message

from .. import intake_mask, knowledge_text
from ..config import settings
from ..db import get_db
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, current, owned
from ..enums import KnowledgeKind
from ..intake_body import json_object, read_body
from ..models import Agent, KnowledgeDocument
from ..services import context

router = APIRouter(route_class=DeclaredRoute)

MAX_FILE = 10 * 1024 * 1024
_KINDS = (KnowledgeKind.PDF, KnowledgeKind.DOCX, KnowledgeKind.TXT, KnowledgeKind.MD)


class KnowledgeDoc(TypedDict):
    id: int
    name: str
    kind: KnowledgeKind
    bytes: int  # of its text
    status: Literal["used", "not_used"]
    reason: str  # why judges do not read it
    created_at: datetime


class Knowledge(TypedDict):
    documents: list[KnowledgeDoc]
    used_bytes: int
    limit_bytes: int


def _doc(settled: context.Settled) -> KnowledgeDoc:
    d = settled.document
    return {"id": d.id, "name": d.name, "kind": d.kind, "bytes": d.bytes, "status": "not_used" if settled.reason else "used",
            "reason": settled.reason, "created_at": d.created_at}


@router.get("/agents/{agent_id}/knowledge")
def list_knowledge(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Knowledge:
    owned(db, Agent, agent_id, p)
    documents = [_doc(s) for s in context.settle(context.documents_of(db, p.project_id, agent_id))]
    return {"documents": documents, "used_bytes": sum(d["bytes"] for d in documents if d["status"] == "used"), "limit_bytes": context.LIMIT_BYTES}


async def _sent(request: Request) -> tuple[str, KnowledgeKind, str]:
    """(name, kind, text) of what was sent: a `file` part, or JSON {name, text}."""
    raw = await read_body(request, MAX_FILE + 64 * 1024)
    if "application/json" in request.headers.get("content-type", ""):
        body = json_object(raw, "a document")
        name, text = body.get("name"), body.get("text")
        if not isinstance(name, str) or not isinstance(text, str) or not name.strip():
            raise HTTPException(422, "Send a name and a text.")
        return name, KnowledgeKind.TEXT, text

    async def received() -> Message:
        return {"type": "http.request", "body": raw, "more_body": False}

    async with Request(request.scope, received).form() as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(422, "Send a file in the field `file`, or JSON {name, text}.")
        name, data = Path(file.filename or "").name, await file.read()
    kind = next((k for k in _KINDS if name.lower().endswith(f".{k}")), None)
    if kind is None:
        raise HTTPException(422, "Add a PDF, DOCX, TXT or Markdown file.")
    if len(data) > MAX_FILE:
        raise HTTPException(413, "The file is over 10 MB.")
    try:
        return name, kind, await asyncio.to_thread(knowledge_text.read, kind, data)
    except knowledge_text.Unreadable as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/agents/{agent_id}/knowledge", status_code=201)
async def add_knowledge(agent_id: int, request: Request, p: Principal = Depends(current), db: Session = Depends(get_db)) -> KnowledgeDoc:
    owned(db, Agent, agent_id, p)
    db.commit()  # reading the body and the file waits on the sender: no connection is held meanwhile
    name, kind, text = await _sent(request)
    name = (await asyncio.to_thread(intake_mask.mask_text, p.project_id, name.strip()))[:200]
    text = text.replace("\x00", "").strip()
    size = len(text.encode("utf-8", "replace"))
    if settings.pii_masking and size > intake_mask.MAX_STRING_BYTES:
        text = ""  # too large to mask, and far over what judges read: listed as such, and none of its text is kept
    else:
        text = (await asyncio.to_thread(intake_mask.mask_text, p.project_id, text)).strip()
        size = len(text.encode("utf-8", "replace"))
        if not text:
            raise HTTPException(422, "This document has no text in it.")
    if db.get(Agent, agent_id, populate_existing=True, with_for_update={"read": True, "key_share": True}) is None:
        raise HTTPException(404, f"Agent {agent_id} not found")  # deleted while the file was read
    encoded = text.encode("utf-8", "replace")
    document = KnowledgeDocument(project_id=p.project_id, agent_id=agent_id, name=name, kind=kind, text=encoded.decode(), bytes=size,
                                 sha256=hashlib.sha256(encoded).hexdigest())
    db.add(document)
    db.commit()
    return next(_doc(s) for s in context.settle(context.documents_of(db, p.project_id, agent_id)) if s.document.id == document.id)


@router.delete("/agents/{agent_id}/knowledge/{doc_id}")
def delete_knowledge(agent_id: int, doc_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    document = owned(db, KnowledgeDocument, doc_id, p)
    if document.agent_id != agent_id:
        raise HTTPException(404, f"Knowledge document {doc_id} not found")
    db.delete(document)
    db.commit()
    return {"ok": True}
