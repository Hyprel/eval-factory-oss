# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A conversation's recording, its transcription and scoring it again."""
from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from typing import Any, BinaryIO, Optional, TypedDict, Unpack

import anyio
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask
from starlette.concurrency import iterate_in_threadpool
from starlette.types import Receive, Scope, Send

from ..services import conversations as conversation_store
from .. import (
    audio_channels,
    recording_store,
    recordings,
    waveform,
)
from ..db import get_db, session_scope
from ..declared import DeclaredRoute
from ..deps import Principal, current, owned
from ..enums import CallStatus
from ..eval.engine import select_metrics
from ..models import CallLog, Metric
from ..transcript import has_speech
from . import calls_read
from ..services import recording as recording_service
from ..services import scoring

router = APIRouter(route_class=DeclaredRoute)


class Peaks(TypedDict):
    duration: float
    channels: list[list[float]]  # one list of peaks (0..1) per audio channel, all the same length


def _agent_channel_choice(raw: Optional[str]) -> str:
    choice = (raw or "auto").strip().lower()
    if choice not in recording_service.AGENT_CHANNELS:
        raise HTTPException(422, "agent_channel must be auto, left or right")
    return choice


def _byte_range(header: Optional[str], size: int) -> Optional[tuple[int, int]]:
    """The single range asked for, as inclusive (start, end); None for the whole file (no header, several ranges, or
    one we cannot read, which HTTP says to ignore). HTTPException 416 when it lies past the end."""
    m = re.fullmatch(r"\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*", header or "", re.IGNORECASE)
    if not m or not (m[1] or m[2]) or (m[1] and m[2] and int(m[2]) < int(m[1])):
        return None
    unsatisfiable = HTTPException(416, "Range Not Satisfiable", headers={"Content-Range": f"bytes */{size}"})
    if not m[1]:  # the last N bytes
        if int(m[2]) == 0 or size == 0:
            raise unsatisfiable
        return max(size - int(m[2]), 0), size - 1
    start = int(m[1])
    if start >= size:
        raise unsatisfiable
    return start, min(int(m[2]), size - 1) if m[2] else size - 1


class FileResponseOptions(TypedDict, total=False):
    """What `FileResponse` takes besides the path and the stat result."""

    status_code: int
    headers: Optional[Mapping[str, str]]
    media_type: Optional[str]
    background: Optional[BackgroundTask]
    filename: Optional[str]
    content_disposition_type: str


class _HeldFileResponse(FileResponse):
    """A FileResponse on a file opened before the route returns. A replace or a cache eviction may unlink the path
    while the bytes are being sent; the open handle still reads them (POSIX), so the reader never sees a 500."""

    def __init__(self, handle: BinaryIO, **kwargs: Unpack[FileResponseOptions]):
        self._handle = handle
        super().__init__(handle.name, stat_result=os.fstat(handle.fileno()), **kwargs)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._handle.close()

    @asynccontextmanager
    async def _open_file(self) -> AsyncIterator[anyio.AsyncFile[bytes]]:  # Starlette opens self.path here; hand it the handle we hold instead
        self._handle.seek(0)
        yield anyio.wrap_file(self._handle)


async def _find_recording(call_id: int, uri: str) -> tuple[str, Optional[str], int]:
    """(uri, local file or None, size) for the row's recording, fetching it from the platform when missing.
    HTTPException 409 for a bucket this server is not set up for, 404 for nothing to play, 424 for storage or platform errors
    (not 502, whose body Cloudflare replaces)."""
    try:
        path, size = await recording_service._locate(uri)
        # a small file is read to see that it holds audio; one with none is treated as missing (fetched again)
        if await recording_store.stored_problem(uri, quick=True) == "":
            return uri, path, size
    except FileNotFoundError:
        pass
    except Exception as exc:  # noqa: BLE001 - storage unreachable or credentials refused
        raise HTTPException(424, f"Could not read the recording: {exc}") from exc
    try:
        uri = await recording_service._fetch_recording(call_id)
        path, size = await recording_service._locate(uri)
    except recording_store.ElsewhereError as exc:
        # 409, not 404: the recording exists, but this server's configuration cannot read it
        raise HTTPException(409, str(exc)) from exc
    except (recordings.RecordingError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc) if isinstance(exc, recordings.RecordingError) else "This conversation has no recording") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(424, f"Could not fetch the recording: {exc}") from exc
    return uri, path, size


RECORDING_CACHE = "private, no-store"


_AUDIO = {"schema": {"type": "string", "format": "binary"}}


_PLAYED: dict[int | str, dict[str, Any]] = {code: {"content": {media: _AUDIO for media in recordings.MEDIA_TYPES.values()}} for code in (200, 206)}


# /audio is the address a voice test result plays: the same route
@router.get("/calls/{call_id}/audio", response_class=Response, responses=_PLAYED)
@router.get("/calls/{call_id}/recording", response_class=Response, responses=_PLAYED)
async def call_recording(call_id: int, request: Request, p: Principal = Depends(current), db: Session = Depends(get_db)) -> FileResponse | StreamingResponse | Response:
    """Serve the stored recording, with byte ranges (the player seeks). A missing one (never stored, or a path from
    another machine) is fetched from the platform first, when the platform has it."""
    call = owned(db, CallLog, call_id, p)
    uri = call.recording_path
    db.close()
    handle = None
    for attempt in range(2):
        uri, path, size = await _find_recording(call_id, uri)
        if path is None:
            break
        try:
            handle = await asyncio.to_thread(open, path, "rb")
            break
        except OSError:  # replaced (old file unlinked) or evicted since it was located: read the row again, once
            if attempt:
                raise HTTPException(404, "This conversation has no recording") from None
            with session_scope() as fresh:
                row = fresh.get(CallLog, call_id)
                if row is None:
                    raise HTTPException(404, "This conversation no longer exists") from None
                uri = row.recording_path
    ext = os.path.splitext(uri)[1]
    filename, media_type = f"conversation-{call_id}{ext}", recording_store.media_type(uri)
    # never kept by the browser: a cached full copy was replayed instead of a 206, and a replaced recording must show
    no_store = {"Cache-Control": RECORDING_CACHE}
    if handle is not None:  # Starlette answers Range (206, 416) from the file
        return _HeldFileResponse(handle, media_type=media_type, filename=filename, headers=no_store)
    # the bucket without a cache: ask it for just the range wanted
    headers = {"Content-Disposition": f'attachment; filename="{filename}"', "Accept-Ranges": "bytes", **no_store}
    span = _byte_range(request.headers.get("range"), size)  # pyright: ignore[reportPossiblyUnboundVariable]
    if span is None:
        start, end, status = 0, None, 200
    else:
        (start, end), status = span, 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"  # pyright: ignore[reportPossiblyUnboundVariable]
    headers["Content-Length"] = str(size if end is None else end - start + 1)  # pyright: ignore[reportPossiblyUnboundVariable]
    if size == 0:  # pyright: ignore[reportPossiblyUnboundVariable]
        return Response(b"", media_type=media_type, headers=headers)
    body = recording_store.store_for(uri).open(uri, start, end)  # pyright: ignore[reportOptionalMemberAccess]
    return StreamingResponse(_relay(body), status_code=status, media_type=media_type, headers=headers)


PEAKS_SLOTS = asyncio.Semaphore(2)  # recordings decoded for a waveform at once (each up to the upload cap)


@router.get("/calls/{call_id}/recording/peaks")
async def call_recording_peaks(call_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Peaks | Response:
    """The recording's waveform as a small JSON ({duration, channels: [[0..1] * 420]}), computed once per recording
    and kept in memory, so the player never downloads the whole file to draw it. 422 when it cannot be
    drawn (unreadable, too large or too long); the player then shows the transcript's turns and still plays."""
    call = owned(db, CallLog, call_id, p)
    uri = call.recording_path
    db.close()
    if not uri:
        raise HTTPException(404, "This conversation has no recording")
    hit = waveform.cached(uri)
    if hit is None:
        async with PEAKS_SLOTS:
            hit = waveform.cached(uri)
            if hit is None:
                uri, _path, size = await _find_recording(call_id, uri)
                hit = waveform.cached(uri)
                if hit is None:
                    try:
                        if size and size > waveform.MAX_INPUT_BYTES:
                            raise waveform.Skip(f"the recording is over {waveform.MAX_INPUT_BYTES // (1024 * 1024)} MB")
                        try:
                            audio = await recording_store.read(uri)
                        except FileNotFoundError:
                            raise HTTPException(404, "This conversation has no recording") from None
                        except Exception as exc:  # noqa: BLE001 - storage unreachable: not remembered, try again later
                            raise HTTPException(424, f"Could not read the recording: {exc}") from exc
                        hit = await asyncio.to_thread(waveform.peaks, audio)
                    except waveform.Skip as why:
                        hit = str(why)
                    waveform.remember(uri, hit)
    if isinstance(hit, str):
        raise HTTPException(422, f"The waveform could not be drawn: {hit}")
    return Response(json.dumps(hit, separators=(",", ":")), media_type="application/json",
                    headers={"Cache-Control": RECORDING_CACHE})


async def _relay(body: Iterator[bytes]) -> AsyncIterator[bytes]:
    """Hand a blocking byte iterator on from a thread; however the response ends (done, client gone), close it, so a
    bucket download stops."""
    try:
        async for chunk in iterate_in_threadpool(body):
            yield chunk
    finally:
        close = getattr(body, "close", None)
        if close is not None:
            close()


@router.post("/calls/{call_id}/recording")
async def upload_recording(call_id: int, file: UploadFile = File(...), agent_channel: str = Form("auto"),
                           p: Principal = Depends(current), db: Session = Depends(get_db)) -> calls_read.CallDetail:
    """Attach the audio of a conversation: WAV, MP3, OGG, FLAC, M4A or WebM, up to 80 MB. A file with no audio in it is refused (422).

    For a stereo recording, `agent_channel` (left or right) says which channel is the agent, for the player's lanes;
    the transcript is not redone. Without one (auto), a stereo file keeps the channel already recorded; a mono file
    clears it.
    """
    channel_choice = _agent_channel_choice(agent_channel)
    call = owned(db, CallLog, call_id, p)
    data = await file.read(recordings.MAX_BYTES + 1)
    if recordings.empty_problem(data):  # stored, it would be a player with nothing to play and hide Attach recording
        raise HTTPException(422, f"This file has no audio in it ({len(data)} bytes). Attach a WAV, MP3, OGG, FLAC, M4A or WebM recording.")
    stereo = audio_channels.distinct_channels(data) >= 2  # before the row lock: nothing slow while it is held
    try:
        new_uri = await recording_store.put(p.project_id, call_id, data)
    except recordings.RecordingError as exc:
        raise HTTPException(422, str(exc)) from exc
    try:
        old_uri, call.recording_path = recording_service._lock_recording(db, call_id), new_uri
        if not stereo:  # mono or unreadable: no channel to map
            recording_service._set_agent_channel(call, None)
        elif channel_choice != "auto":
            recording_service._set_agent_channel(call, recording_service.AGENT_CHANNELS[channel_choice], "user")
        # stereo with no choice sent: keep the channel already recorded (e.g. chosen when it was transcribed)
        recording_service._set_recording_source(call, "upload")
    except BaseException:
        db.rollback()  # the row is let go before anything is awaited
        await recording_store.aremove(new_uri)
        raise
    await recording_service._commit_recording(db, call, new_uri, old_uri)
    return await asyncio.to_thread(calls_read.detail, db, call)


class EvalIn(BaseModel):
    metric_ids: Optional[list[int]] = None


@router.post("/calls/{call_id}/evaluate", status_code=202)
def evaluate(call_id: int, body: EvalIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> calls_read.CallDetail:
    """Score it again, with every metric or only `metric_ids`. Answers at once; the conversation is `evaluating` until it is done."""
    call = owned(db, CallLog, call_id, p)
    if not has_speech(conversation_store.mirrored(call)):
        # nothing to score (e.g. transcription failed): each judge request would be paid for and read an empty call
        raise HTTPException(422, "This conversation has no transcript to score. Send a transcript with the same conversation id "
                                 "(external_id), or upload the recording again to transcribe it.")
    if body.metric_ids:
        on = {m.id for m in select_metrics(db, call.project_id, agent_id=call.agent_id)}
        off = [i for i in body.metric_ids if i not in on]
        if off:
            names = [m.name for m in db.scalars(select(Metric).where(Metric.project_id == p.project_id, Metric.id.in_(off)))] or [str(i) for i in off]
            raise HTTPException(409, f"Not run: {', '.join(names)} {'is' if len(names) == 1 else 'are'} switched off for this conversation's agent "
                                     "(or not one of its metrics). Switch it on first.")
    call.status, call.error = CallStatus.EVALUATING, ""
    scoring.ask(db, call_id, body.metric_ids)
    db.commit()
    return calls_read.detail(db, call)
