# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""One-off check for stored recordings with no sound in them.

Before the fetch checked the bytes, ElevenLabs could hand back a file that looks like an MP3 but is only a tag
(one real call: 45 bytes, an ID3 tag naming the encoder, for a 72 s call). It was stored, the player offered it, and it
could be sent to Scribe. This finds such stored recordings and reports them per project.

- dry run: reads the start of every stored recording this server can read and counts; writes and downloads nothing.
- real run: an empty recording that came from the platform (`recording_service.provider_copy`: metadata.recording_source is
  "provider", or, stored before that existed, an ElevenLabs conversation marked has_audio whose file is empty or
  almost, as one real call's 45 bytes) is deleted and the call says why
  (`metadata.has_audio` false, `metadata.audio_error`); nothing is downloaded.
- `refetch`: also asks the platform again for those calls, and for calls an earlier run cleared. This downloads from
  ElevenLabs (billed as an audio download, no Scribe). A call with real audio now is stored as usual; the timings
  backfill (scripts/backfill_elevenlabs_latency.py --timings) times it afterwards.

A user's upload (recording_source "upload", or any other legacy call, even one with a recording link) is never
deleted or fetched again: one with no audio is counted (`uploads_no_audio`) and left alone. Reads are byte ranges
straight from the store (a bucket object is never downloaded whole or cached for this). Running it twice
is safe: a cleared call has no stored recording to find, and only `refetch` downloads.
Run it with scripts/check_recordings.py.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Optional

from sqlalchemy import select

from . import recording_store, recordings
from .db import session_scope
from .models import CallLog

log = logging.getLogger(__name__)

CLEARED = "The stored recording held no audio"  # audio_error of a call this check cleared: refetch tries it again


def _mark(call_id: int, has_audio: bool, error: str = "") -> None:
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None:
            return
        meta = dict(call.call_metadata or {})
        meta["has_audio"] = has_audio
        if error:
            meta["audio_error"] = error
        else:
            meta.pop("audio_error", None)
        call.call_metadata = meta


async def check_recordings(dry_run: bool = False, project_id: Optional[int] = None, refetch: bool = False) -> dict[int, dict[str, int]]:
    """{project_id: counts}. checked: stored recordings read; no_audio: platform calls among them with no audio;
    uploads_no_audio: uploads with none (left alone; shown when any). A dry run adds to_refetch (calls an earlier run
    cleared, which `refetch` would download again; shown when any). A real run adds cleared, or with `refetch`
    refetched (real audio now stored) and still_no_audio (the platform still has none, or the download failed)."""
    from .services import recording as recording_service

    report: dict[int, dict[str, int]] = defaultdict(lambda: {"checked": 0, "no_audio": 0})
    found: list[tuple[int, int, str, str]] = []  # (call, project, uri, why)
    earlier: list[tuple[int, int]] = []
    with session_scope() as db:
        q = select(CallLog.id, CallLog.project_id, CallLog.recording_path, CallLog.source, CallLog.external_id,
                   CallLog.recording_url, CallLog.call_metadata).order_by(CallLog.id)
        if project_id is not None:
            q = q.where(CallLog.project_id == project_id)
        rows = db.execute(q).all()
    for cid, pid, path, source, external_id, url, meta in rows:
        refetchable = (source == "elevenlabs" and bool(external_id)) or bool(url)
        if not path:
            if refetchable and str((meta or {}).get("audio_error") or "").startswith(CLEARED):
                earlier.append((cid, pid))
            continue
        if recording_store.elsewhere(path):
            continue
        try:
            why = await recording_store.stored_problem(path)
        except Exception:  # noqa: BLE001 - storage unreachable: reported, not guessed
            log.warning("could not read the stored recording of call %s", cid, exc_info=True)
            report[pid]["unreadable"] = report[pid].get("unreadable", 0) + 1
            continue
        if why is None:  # the row points at nothing: the player fetches it again when played
            continue
        report[pid]["checked"] += 1
        if not why:
            continue
        if not await recording_service.provider_copy(source, external_id, url, meta, path):
            report[pid]["uploads_no_audio"] = report[pid].get("uploads_no_audio", 0) + 1
            continue
        report[pid]["no_audio"] += 1
        found.append((cid, pid, path, why))
    if dry_run:
        for _cid, pid in earlier:
            report[pid]["to_refetch"] = report[pid].get("to_refetch", 0) + 1
        return dict(report)
    retry: list[tuple[int, int]] = list(earlier)
    for cid, pid, path, why in found:
        if await recording_service._discard_recording(cid, path):
            _mark(cid, False, f"{CLEARED} ({why})")
            if refetch:
                retry.append((cid, pid))
            else:
                report[pid]["cleared"] = report[pid].get("cleared", 0) + 1
    if refetch:
        for cid, pid in retry:
            row = report[pid]
            row.setdefault("refetched", 0)
            row.setdefault("still_no_audio", 0)
            try:
                await recording_service._fetch_recording(cid)
            except recordings.RecordingError as exc:
                row["still_no_audio"] += 1
                _mark(cid, False, f"{CLEARED} ({exc})")
                continue
            except Exception as exc:  # noqa: BLE001 - network or storage: counted, tried again on the next run
                row["still_no_audio"] += 1
                _mark(cid, False, f"{CLEARED} ({type(exc).__name__}: {exc})")
                continue
            row["refetched"] += 1
            _mark(cid, True)
    return dict(report)
