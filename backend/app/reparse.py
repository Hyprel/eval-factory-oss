# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Parse the saved provider payloads again, after a parser fix.

    cd backend && uv run python -m app.reparse [--source NAME] [--project 3] [--status failed] [--since 2026-12-20] [--score] [--apply]

Without --apply nothing is written: each payload is read again and what would happen is printed. With --apply the
conversation is stored again (a payload that fails again is marked failed and the rest go on). Nothing is scored, and no
model is called, unless --score: it then also times a changed conversation again where its format says how (a paid call) and
scores every changed conversation, awaiting each. A stored conversation never gets worse: its agent stays, with masking off a
"[removed]" value does not replace a real one, times measured from audio stay while the words are the same, and the newest
payload of a conversation wins. A format with no plugin in connectors/registry.py is left as it is, counted unavailable. A deleted conversation is never brought back. See docs/backend/app/raw_payloads.md.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from typing import Any, Iterable, Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .services import conversations as conversation_store
from . import intake_mask, raw_payloads, recording_store
from .connectors import registry
from .connectors.base import ConnectorPlugin, ParsedConversation, Rejection, SourceConfig
from .config import settings
from .db import session_scope
from .enums import PayloadStatus
from .models import Agent, CallLog, RawPayload, utcnow
from .connectors.registry import scrub_call
from .raw_payloads import keep_real
from .services import ingest as ingestion
from .services import recording as recording_service
from .services import scoring
from .services.errors import AnalyticsUnavailable, Busy
from .services.ingest import replay_unstored
from .transcript import has_speech

log = logging.getLogger(__name__)

__all__ = ["main", "replay_unstored", "run"]

DEFAULT_STATUSES = (PayloadStatus.FAILED, PayloadStatus.RECEIVED, PayloadStatus.NOT_STORED, PayloadStatus.STORED)


class Rejected(ValueError):
    """The plugin refused the payload; the message names the reason and never holds text."""


class Unavailable(Exception):
    """The body was not saved, or cannot be read from this machine."""


@dataclass
class Read:
    """What a saved payload holds: nothing to keep (`note` says why), or a conversation record and its agent."""

    note: str = ""
    rec: Optional[dict[str, Any]] = None
    agent_id: Optional[int] = None


def read_saved(db: Session, row: RawPayload, plugin: ConnectorPlugin, body: bytes) -> Read:
    """Parse a saved body with the plugin that parsed it live. ValueError when it is rejected."""
    saved = db.get(Agent, row.agent_id) if row.agent_id else None
    agent = saved if saved is not None and saved.project_id == row.project_id else None
    data = {} if plugin.message is not None else plugin.decode_json(body)
    config = SourceConfig(environment="production" if row.sent_with is None else "unknown",
                          options={**registry.options(db, plugin.name, agent, data), "generated_id": next(iter(row.refs or ()), "")})
    result = plugin.parse(body, config)
    if result.report.rejected:
        rejection = result.report.rejected[0]
        raise Rejected(f"{rejection.reason_code}: {rejection.detail}")
    conv = result.conversations[0] if result.conversations else None
    if not isinstance(conv, ParsedConversation):
        return Read(next(iter(result.report.warnings), "no transcript"))
    if agent is None and conv.agent_ref and registry.needs_agent(plugin.name):
        agent = registry.linked_agent(db, row.project_id, plugin.name, conv.agent_ref)
    if registry.needs_agent(plugin.name):
        if agent is None:
            return Read(f"no agent linked to {conv.agent_ref or 'an unknown agent'}")
        if agent.id != row.agent_id:  # found just now: the recording link needs the agent's settings
            conv = plugin.parse(body, config.model_copy(update={"options": {**config.options, **registry.options(db, plugin.name, agent, data)}})).conversations[0]
            assert isinstance(conv, ParsedConversation)
    agent_id = agent.id if agent else None
    return Read("", conv.record, agent_id) if has_speech(conv.record["transcript"]) else Read("no transcript", None, agent_id)


def _words(transcript: Iterable[Any]) -> list[tuple[Any, Any]]:
    return [(t.get("role"), t.get("content")) for t in transcript or [] if isinstance(t, dict) and t.get("role") in ("agent", "caller", "human_agent")]


def _superseded(db: Session, row: RawPayload, external_id: str) -> bool:
    """A newer payload of this conversation became it already."""
    return db.scalar(select(RawPayload.id).where(RawPayload.project_id == row.project_id, RawPayload.source == row.source, RawPayload.status == PayloadStatus.STORED,
                                                 RawPayload.received_at > row.received_at, RawPayload.refs.contains([external_id])).limit(1)) is not None


def _rename(db: Session, known: CallLog, external_id: str) -> None:
    """Give the conversation its masked id, here and on the payloads that name it, so deleting it still finds them."""
    old, known.external_id = known.external_id, external_id
    db.flush()
    _repoint(db, known, old, external_id)


def _repoint(db: Session, known: CallLog, old: str, new: str) -> None:
    for payload in db.scalars(select(RawPayload).where(RawPayload.project_id == known.project_id, RawPayload.source == known.source,
                                                       RawPayload.refs.contains([old]))):
        payload.refs = list(dict.fromkeys(new if ref == old else ref for ref in payload.refs))


def _scrub_copy(db: Session, row: RawPayload, known: CallLog, external_id: str) -> None:
    """A conversation sent again after masking was turned on is stored twice. Mask the earlier copy where it is, under an id
    of its own, and point the payloads that name its unmasked id at `known`."""
    stale = next((c for ref in row.refs or () if ref != external_id and (c := ingestion._existing(db, row.project_id, row.source, ref, agent_id=known.agent_id)) is not None), None)
    if stale is None or stale.id == known.id:
        return
    old = stale.external_id
    scrub_call(row.project_id, stale)
    stale.external_id = intake_mask._id_tag(f"dup:{stale.id}:{old}")
    db.flush()
    _repoint(db, stale, old, external_id)


def _store(db: Session, row: RawPayload, read: Read, score: bool) -> Optional[tuple[CallLog, bool]]:
    """Store the record as `ingestion.ingest` does, without starting any background work. None when it must not be stored: the
    conversation was deleted, or a newer payload is it. Otherwise the conversation and whether to score it."""
    rec = dict(read.rec or {})
    external_id = rec.get("external_id")
    known = ingestion._existing(db, row.project_id, row.source, external_id, agent_id=read.agent_id)
    if known is None and external_id and settings.pii_masking:  # stored under its unmasked id, which the payload's refs hold
        known = next((c for ref in row.refs or () if (c := ingestion._existing(db, row.project_id, row.source, ref, agent_id=read.agent_id)) is not None), None)
    if known is None and external_id and ingestion._deleted(db, row.project_id, row.source, external_id):
        raw_payloads.ends(db, row, PayloadStatus.DELETED, "its conversation was deleted")  # also for one an admin sent
        return None
    if known is None and row.status == PayloadStatus.STORED:
        raw_payloads.ends(db, row, PayloadStatus.DELETED, "its conversation is gone")
        return None
    # read before the scrub below, so a conversation the scrub or the payload changes is marked stale
    inputs = ingestion._scoring_inputs(known) if known is not None else None
    before = inputs if known is not None and ingestion._scored_already(known) and not (known.call_metadata or {}).get("scores_stale") else None
    previous: list[Any] = []  # the stored transcript, as it may be stored now
    if known is not None:
        if settings.pii_masking:  # before the checks below: a newer payload may be why a copy, or an unmasked field, is left
            if external_id:
                _scrub_copy(db, row, known, external_id)
            scrub_call(row.project_id, known)  # what this payload does not send again is merged over and kept
        if _superseded(db, row, rec["external_id"]) or (known.external_id != external_id and _superseded(db, row, known.external_id)):
            ingestion._mark_stale(db, known, inputs, rescoring=False)
            return None
        previous = conversation_store.mirrored(known)
        timed = bool((known.call_metadata or {}).get("timings"))
        if not settings.pii_masking:  # with it on, "[removed]" stands: the stored value may predate masking
            stored = {"transcript": conversation_store.mirrored(known), "metadata": known.call_metadata, "dynamic_variables": known.dynamic_variables,
                      "customer_number": known.customer_number, "ended_reason": known.ended_reason, "recording_url": known.recording_url,
                      "agent_snapshot": known.agent_snapshot}
            for key, old in stored.items():
                if key in rec:
                    rec[key] = keep_real(old, rec[key])
        if timed and _words(rec["transcript"]) == _words(previous):
            rec["transcript"], rec["latency"] = previous, known.latency
        if external_id and known.external_id != external_id:
            _rename(db, known, external_id)
    audio = raw_payloads.audio_of(row)
    try:
        audio = audio if audio and recording_store.exists(audio) else ""
    except Exception as exc:  # noqa: BLE001 - the bucket does not answer: the payload waits for the next replay
        raise Unavailable(f"its audio cannot be looked up ({type(exc).__name__})") from exc
    words_changed = known is not None and bool((known.call_metadata or {}).get("timings")) and rec["transcript"] != previous
    call = ingestion._upsert(db, row.project_id, (known.agent_id if known is not None else None) or read.agent_id, row.source, rec, by=raw_payloads.sender(db, row))
    if words_changed:
        call.call_metadata = {k: v for k, v in (call.call_metadata or {}).items() if k != "timings"}
    if audio and not call.recording_path:  # it was stored, and the server stopped or was backed up before the conversation was written
        call.recording_path = audio
        recording_service._set_recording_source(call, "upload")
    unchanged = before is not None and before == ingestion._scoring_inputs(call)
    ingestion._mark_stale(db, call, inputs, rescoring=score and bool(conversation_store.mirrored(call)))
    scoring = score and bool(conversation_store.mirrored(call)) and not unchanged
    ingestion._settle(call, scoring)
    return call, scoring


def _process(db: Session, row: RawPayload, counts: dict[str, int], score: bool, apply: bool) -> Optional[tuple[PayloadStatus, str, list[int]]]:
    """Read one payload again; with `apply`, store it. The status it ends with, why, and the conversations to score; None
    when a newer payload of the conversation is stored already. Unavailable when the body is not there or the format has no reader."""
    plugin = registry.get(row.format)
    if plugin is None:
        raise Unavailable(f"{row.format} has no re-parse reader")
    try:
        saved = raw_payloads.load(row)
    except Exception as exc:  # noqa: BLE001 - not saved, gone, or on another machine
        raise Unavailable(str(exc)) from exc
    counts["read"] += 1
    body = saved
    policy_version: Optional[int] = None
    if settings.pii_masking:  # saved before masking was on, a body is still unmasked
        body, policy_version = intake_mask.mask_delivery(row.project_id, row.format, saved)
    if plugin.enriches_existing:
        if not apply:
            return PayloadStatus.STORED, "", []
        problems: list[Rejection] = []
        with ingestion._busy():  # it updates other payloads' rows: a replay that loses a deadlock over one waits
            try:
                touched = registry.store_enrichment(db, row, plugin.name, saved, body, score, policy_version, problems)
            except IntegrityError:  # an export merged its conversations meanwhile: go again with where the spans are now
                db.rollback()
                db.refresh(row, with_for_update=True)
                if row.status == PayloadStatus.DELETED:
                    return PayloadStatus.DELETED, row.note, []
                problems.clear()
                touched = registry.store_enrichment(db, row, plugin.name, saved, body, score, policy_version, problems)
        if touched is None:
            return PayloadStatus.NOT_STORED, "no spans", []
        if problems:
            return PayloadStatus.FAILED, f"{problems[0].reason_code}: {problems[0].detail}", touched
        return PayloadStatus.STORED, "", touched
    read = read_saved(db, row, plugin, body)
    if read.rec is None:
        return PayloadStatus.NOT_STORED, read.note, []
    if not apply:
        return PayloadStatus.STORED, "", []
    stored = _store(db, row, read, score)
    if stored is None:
        return (PayloadStatus.DELETED, row.note, []) if row.status == PayloadStatus.DELETED else None
    call, scoring = stored
    return PayloadStatus.STORED, "", [call.id] if scoring else []


def _await(coro: Coroutine[Any, Any, None]) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return
    with ThreadPoolExecutor(1) as pool:
        pool.submit(asyncio.run, coro).result()


async def _score(call_ids: list[tuple[int, str]]) -> None:
    for call_id, format in call_ids:
        try:
            await registry.retime(format, call_id)
            await scoring._score_and_alert(call_id)
        except Exception:  # noqa: BLE001 - the others still go
            log.exception("could not score conversation %s", call_id)


def _ids(source: Optional[str], project: Optional[int], statuses: Iterable[PayloadStatus], since: Optional[datetime]) -> list[int]:
    query = select(RawPayload.id).where(RawPayload.status.in_(statuses)).order_by(RawPayload.received_at, RawPayload.id)
    if source:
        query = query.where(RawPayload.source == source)
    if project:
        query = query.where(RawPayload.project_id == project)
    if since:
        query = query.where(RawPayload.received_at >= since)
    with session_scope() as db:
        return list(db.scalars(query))


def run(*, source: Optional[str] = None, project: Optional[int] = None, status: str | Iterable[str] | None = None,
        since: date | datetime | str | None = None, score: bool = False, apply: bool = False) -> dict[str, int]:
    """Parse the saved payloads again, oldest first, and return how many were read, stored, not stored, failed, and
    unavailable (no body). `status` is one status or several (default: failed, received, not_stored, stored). Prints a
    line for each; without `apply` nothing is written."""
    wanted = [PayloadStatus(s) for s in ([status] if isinstance(status, str) else status or DEFAULT_STATUSES)]
    if isinstance(since, str):
        since = datetime.fromisoformat(since)
    if isinstance(since, date) and not isinstance(since, datetime):
        since = datetime.combine(since, time.min)
    if since is not None and since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    counts = {"read": 0, "stored": 0, "not_stored": 0, "failed": 0, "unavailable": 0}
    to_score: list[tuple[int, str]] = []
    verb = "" if apply else "would be "
    for row_id in _ids(source, project, [s for s in wanted if s != PayloadStatus.DELETED], since):
        label = f"payload {row_id}"
        try:
            with session_scope() as db:
                row = db.get(RawPayload, row_id)
                if row is None or row.status == PayloadStatus.DELETED:
                    continue
                label = f"payload {row_id} ({row.source} {row.format})"
                done = _process(db, row, counts, score, apply)
                if done is None:
                    print(f"{label}: left as it is, a newer payload of this conversation is stored")
                    continue
                status_now, note, ids = done
                if apply:
                    raw_payloads.ends(db, row, status_now, note)
                to_score += [(i, row.format) for i in ids]
            key = "stored" if status_now == PayloadStatus.STORED else "failed" if status_now == PayloadStatus.FAILED else "not_stored"
            counts[key] += 1
            print(f"{label}: {verb}{status_now}{': ' + note if note else ''}")
        except Unavailable as exc:
            counts["unavailable"] += 1
            print(f"{label}: unavailable ({exc})")
        except Exception as exc:  # noqa: BLE001 - this payload fails again; the rest go on
            counts["failed"] += 1
            # with masking on, the message may quote what was sent: only its type is kept
            safe = isinstance(exc, (intake_mask.MaskingQuarantinedError, Rejected))
            reason = type(exc).__name__ if settings.pii_masking and not safe else str(exc) or type(exc).__name__
            print(f"{label}: {verb}failed: {reason}")
            if apply:
                with session_scope() as db:
                    if (row := db.get(RawPayload, row_id)) is not None and row.status != PayloadStatus.DELETED:
                        if not isinstance(exc, (AnalyticsUnavailable, Busy)):
                            raw_payloads.ends(db, row, PayloadStatus.FAILED, reason[:2000])
                        elif row.status != PayloadStatus.RECEIVED or (score and row.note.startswith(ingestion.PUT_BACK)):
                            # not stored for now: the worker's replay takes it up. A live delivery that waits for it already
                            # stays as it is, and is still scored
                            at = utcnow().isoformat() + (ingestion.TO_SCORE if score else "")
                            raw_payloads.ends(db, row, PayloadStatus.RECEIVED, f"{ingestion.PUT_BACK}{at}; {reason}"[:2000])
    if apply and score and to_score:
        _await(_score(list(dict.fromkeys(to_score))))
    print(", ".join(f"{k} {v}" for k, v in counts.items()) + ("" if apply else " (nothing was written; add --apply)"))
    return counts


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reparse", description="Parse the saved provider payloads again.")
    parser.add_argument("--source", help="only this source, as saved in raw_payloads.source")
    parser.add_argument("--project", type=int, help="only this project id")
    parser.add_argument("--status", action="append", choices=[s.value for s in PayloadStatus if s != PayloadStatus.DELETED],
                        help="only payloads in this status (repeat for several); default: failed, received, not_stored, stored")
    parser.add_argument("--since", help="only payloads received on or after this date (UTC), like 2026-12-20")
    parser.add_argument("--score", action="store_true", help="also time changed conversations again from audio where the format does (a paid call) and score them")
    parser.add_argument("--apply", action="store_true", help="write the result; without it nothing is written")
    args = parser.parse_args(argv)
    counts = run(source=args.source, project=args.project, status=args.status, since=args.since, score=args.score, apply=args.apply)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
