# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The system of record: each project's append-only, hash-chained audit ledger.

`record` adds an entry in the caller's own transaction, so a change and its entry are saved together or not at all.
`record_safe` and `record_detached` are for places an audit failure must not break (sign-in, background scoring)."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, TypedDict

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ..db import SessionLocal
from ..enums import SorActorType, SorCategory
from ..models import SorAuditEvent
from ..principal import Principal

log = logging.getLogger(__name__)

GENESIS_HASH = "0" * 64
REDACTED = "[redacted]"
MAX_TEXT = 20_000  # a longer value in a before/after state is cut: the ledger is not a second copy of the data
MAX_DEPTH = 12
SCAN_PAST_CUT = 1_000  # searched beyond MAX_TEXT, so a credential that starts before the cut is still seen whole
LOCK_TIMEOUT = "500ms"  # how long `record_safe` waits for the project's ledger before it gives up

_SECRET_KEY = re.compile(r"secret|passw|passphrase|token(?!s)|^tokens$|api_?key|access_?key|private_?key|authorization|cookie|dsn|key_hash")
# every repeat is bounded or cannot overlap what follows it: this runs on text anyone can send
_CREDENTIAL = re.compile(
    r"(?<![A-Za-z0-9])(sk-[A-Za-z0-9_\-]{4,}|sk_(?:live_|test_)?[A-Za-z0-9]{12,}|gsk_[A-Za-z0-9]{12,}|AKIA[0-9A-Z]{16}|xoxb-[A-Za-z0-9\-]{8,}"
    r"|gh[opsu]_[A-Za-z0-9]{4,}|github_pat_\w{4,}|AIza[A-Za-z0-9_\-]{4,}|cb_[A-Za-z0-9_\-]{20,})"
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/=\-]{16,}|(?i:basic)\s+[A-Za-z0-9+/=]{16,}|BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY|://[^/\s:@]+:[^/\s@]+@")


@dataclass(frozen=True)
class Actor:
    type: SorActorType
    id: Optional[str] = None
    email: Optional[str] = None
    role: Optional[str] = None


SYSTEM = Actor(SorActorType.SYSTEM)


def actor_of(p: Principal) -> Actor:
    if p.api_key is not None:
        return Actor(SorActorType.API_KEY, str(p.api_key.id), None, str(p.api_key.scope))
    if p.user:
        return Actor(SorActorType.USER, p.user.get("id"), p.user.get("email"), p.role or None)
    return SYSTEM


def _storable(value: str) -> str:
    return value.encode("utf-8", "replace").decode("utf-8").replace("\x00", "")


def _text(value: str) -> str:
    """Text Postgres can store and no credential in it."""
    value = _storable(value[:MAX_TEXT + SCAN_PAST_CUT])
    if _CREDENTIAL.search(value):
        return REDACTED
    return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + "…"


def sanitize_state(value: Any, _depth: int = 0) -> Any:
    """`value` as plain JSON with secrets replaced: any value under a secret-looking key, and any text that looks like a
    credential."""
    if _depth > MAX_DEPTH:
        return "…"
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            name = _text(str(key))
            secret = _SECRET_KEY.search(str(key).lower().replace("-", "_"))
            out[name] = REDACTED if secret and item not in (None, "", False, True) else sanitize_state(item, _depth + 1)
        return out
    if isinstance(value, (list, tuple, set)):
        return [sanitize_state(item, _depth + 1) for item in value]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, datetime):
        return _iso(value)
    return _text(str(value))


def _iso(at: datetime) -> str:
    """UTC with microseconds, the same however the database session shows the time."""
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    return at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def compute_entry_hash(*, project_id: int, seq: int, occurred_at: datetime, actor_type: str, actor_id: Optional[str],
                       actor_email: Optional[str], actor_role: Optional[str], action: str, category: str, entity_type: str,
                       entity_id: Optional[str], entity_name: Optional[str], summary: str, before_state: Any, after_state: Any,
                       client_ip: Optional[str], request_id: Optional[str], prev_hash: str) -> str:
    """SHA-256 of the entry's canonical JSON (sorted keys, no spaces), the hash before it included."""
    body = {
        "project_id": project_id, "seq": seq, "occurred_at": _iso(occurred_at), "actor_type": str(actor_type), "actor_id": actor_id,
        "actor_email": actor_email, "actor_role": actor_role, "action": action, "category": str(category), "entity_type": entity_type,
        "entity_id": entity_id, "entity_name": entity_name, "summary": summary, "before_state": before_state,
        "after_state": after_state, "client_ip": client_ip, "request_id": request_id, "prev_hash": prev_hash,
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def head(db: Session, project_id: int) -> tuple[int, str]:
    """(seq, hash) of the newest entry; (0, GENESIS_HASH) for an empty ledger."""
    row = db.execute(select(SorAuditEvent.seq, SorAuditEvent.entry_hash).where(SorAuditEvent.project_id == project_id)
                     .order_by(SorAuditEvent.seq.desc()).limit(1)).first()
    return (row.seq, row.entry_hash) if row else (0, GENESIS_HASH)


def _short(value: Optional[str], length: int) -> Optional[str]:
    return None if value is None else _text(value)[:length]


def append_event(db: Session, *, project_id: int, actor: Actor, action: str, category: SorCategory, entity_type: str,
                 entity_id: object = None, entity_name: Optional[str] = None, summary: str, before: Any = None, after: Any = None,
                 client_ip: Optional[str] = None, request_id: Optional[str] = None) -> SorAuditEvent:
    """Add the next entry of the project's chain to the caller's transaction, which must be READ COMMITTED (the default).
    Call it last, right before the commit: it holds the project's ledger lock until then."""
    fields: dict[str, Any] = {  # prepared before the lock, which other writers of the project wait on
        "project_id": project_id, "actor_type": actor.type,
        # an address is not searched for credentials: `sk-name@example.com` is a person
        "actor_id": _short(actor.id, 128), "actor_email": None if actor.email is None else _storable(actor.email[:320]),
        "actor_role": _short(actor.role, 32),
        "action": action, "category": category, "entity_type": entity_type,
        "entity_id": _short(None if entity_id is None else str(entity_id), 128), "entity_name": _short(entity_name, 500),
        "summary": _text(summary)[:1000], "before_state": sanitize_state(before), "after_state": sanitize_state(after),
        "client_ip": _short(client_ip or None, 64), "request_id": _short(request_id or None, 128),
    }
    db.flush()  # the caller's row locks first, the ledger's lock after them
    db.execute(text("SELECT pg_advisory_xact_lock(hashtext('sor_audit:' || :pid))"), {"pid": str(project_id)})
    seq, prev_hash = head(db, project_id)
    fields.update(seq=seq + 1, occurred_at=datetime.now(timezone.utc), prev_hash=prev_hash)
    event = SorAuditEvent(**fields, entry_hash=compute_entry_hash(**fields))
    db.add(event)
    db.flush()
    return event


def record(db: Session, p: Principal, *, action: str, category: SorCategory, entity_type: str, entity_id: object = None,
           entity_name: Optional[str] = None, summary: str, before: Any = None, after: Any = None) -> None:
    """`append_event` for what the caller of a request did, in the request's transaction."""
    append_event(db, project_id=p.project_id, actor=actor_of(p), action=action, category=category, entity_type=entity_type,
                 entity_id=entity_id, entity_name=entity_name, summary=summary, before=before, after=after,
                 client_ip=p.client_ip, request_id=p.request_id)


def record_safe(db: Session, **event: Any) -> None:
    """`append_event` that never raises and does not wait long for the ledger: a failure is logged and rolled back to a
    savepoint. The caller commits."""
    try:
        with db.begin_nested():  # flushes the caller's changes first, so the timeout is not on them
            before = db.execute(text("SELECT current_setting('lock_timeout')")).scalar()
            set_timeout = text("SELECT set_config('lock_timeout', :value, true)")
            db.execute(set_timeout, {"value": LOCK_TIMEOUT})
            append_event(db, **event)
            db.execute(set_timeout, {"value": before})  # a failure above is undone by the savepoint
    except Exception:  # noqa: BLE001 - the audit entry must not break what it describes
        log.error("audit entry %s of project %s was not written", event.get("action"), event.get("project_id"), exc_info=True)


def record_detached(**event: Any) -> None:
    """`record_safe` in a transaction of its own."""
    try:
        with SessionLocal() as db:
            record_safe(db, **event)
            db.commit()
    except Exception:  # noqa: BLE001
        log.error("audit entry %s of project %s was not saved", event.get("action"), event.get("project_id"), exc_info=True)


class Verification(TypedDict):
    valid: bool
    checked: int
    head_seq: int
    head_hash: str
    broken_at_seq: Optional[int]
    reason: str
    verified_at: str


def verify_chain(db: Session, project_id: int) -> Verification:
    """Walk the project's chain from the start: numbers without a gap, each entry's link to the one before, each hash
    recomputed. It cannot tell that entries were cut off the end; compare the head hash with one written down earlier."""
    checked, last_seq, last_hash = 0, 0, GENESIS_HASH
    broken: Optional[int] = None
    reason = ""
    query = (select(SorAuditEvent).where(SorAuditEvent.project_id == project_id).order_by(SorAuditEvent.seq)
             .execution_options(yield_per=500, populate_existing=True))
    for e in db.scalars(query):
        if e.seq != last_seq + 1:
            broken, reason = last_seq + 1, f"Entry {last_seq + 1} is missing"
        elif e.prev_hash != last_hash:
            broken, reason = e.seq, f"Entry {e.seq} does not link to the entry before it"
        else:
            fields = {c: getattr(e, c) for c in (
                "project_id", "seq", "occurred_at", "actor_type", "actor_id", "actor_email", "actor_role", "action", "category",
                "entity_type", "entity_id", "entity_name", "summary", "before_state", "after_state", "client_ip", "request_id", "prev_hash")}
            if compute_entry_hash(**fields) != e.entry_hash:
                broken, reason = e.seq, f"Entry {e.seq} was changed after it was written"
        if broken is not None:
            break
        checked, last_seq, last_hash = checked + 1, e.seq, e.entry_hash
    seq, newest = head(db, project_id)
    return {"valid": broken is None, "checked": checked, "head_seq": seq, "head_hash": newest, "broken_at_seq": broken,
            "reason": reason, "verified_at": _iso(datetime.now(timezone.utc))}
