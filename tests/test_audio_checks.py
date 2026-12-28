# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A provider "recording" with no sound in it.

ElevenLabs answered the audio request for one real call (a 72 s call) with 45 bytes: an ID3v2.4 tag naming the encoder
and padding, no MPEG frames. It was stored, GET /recording served it as audio/mpeg and the player showed audio that
does not exist. Such a body is now treated as "audio not ready": retried, then has_audio false with a reason; a stored
one is fetched again by Sync and the --timings backfill, and never sent to Scribe. ElevenLabs is never called.
"""
import asyncio
import time

import httpx
import pytest
from background import worker  # noqa: F401
from app.services import recording as recording_service
from app import stack
from app import elevenlabs_import, recording_check, recording_store, recordings
from app.db import session_scope
from app.integrations import elevenlabs
from app.latency_backfill import backfill_elevenlabs_latency
from app.models import CallLog
from real_audio import FRAME, ID3_ONLY, id3, mp3, text_frame, wav
from test_elevenlabs_sync import EL_ID, client, conversation, platform, stored, sync, until  # noqa: F401 - fixtures

GOOD = mp3()


def test_the_tag_only_file_of_call_1179_is_not_audio():
    assert recordings.sniff(ID3_ONLY) == ".mp3"  # it looks like an MP3 ...
    assert "no audio" in recordings.audio_problem(ID3_ONLY)  # ... but holds none


@pytest.mark.parametrize("data", [
    id3(text_frame(b"TSSE", "Lavf60.16.101"), padding=4096),  # a big tag, still no frame after it
    id3(padding=10) + bytes(4096),  # zeros after the tag
    wav(samples=0),  # a WAV header with no samples
    b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(64),  # a broken WAV header
    b"OggS" + bytes(200),  # too short to be a call
    b"<html>Not found</html>" * 100,  # not audio at all
])
def test_files_without_sound_are_refused(data):
    assert recordings.audio_problem(data)


@pytest.mark.parametrize("data", [
    GOOD,
    FRAME * 4,  # MPEG frames with no tag
    mp3(tag=id3(text_frame(b"TSSE", "Lavf"), padding=200_000)),  # a long tag (cover art) before the frames
    wav(),
    b"OggS" + bytes(4000),
])
def test_files_with_sound_pass(data):
    assert recordings.audio_problem(data) == ""


def test_a_stored_recording_is_checked_from_its_first_bytes():
    store = recording_store.get_store()
    good, empty = store.put(1, 1, GOOD), store.put(1, 1, ID3_ONLY)
    art = store.put(1, 1, mp3(tag=id3(padding=200_000)))  # the frames lie past the first bytes read
    bare = store.put(1, 1, id3(padding=200_000))
    try:
        assert asyncio.run(recording_store.stored_problem(good)) == ""
        assert asyncio.run(recording_store.stored_problem(art)) == ""
        assert asyncio.run(recording_store.stored_problem(empty))
        assert asyncio.run(recording_store.stored_problem(bare))
        assert asyncio.run(recording_store.stored_problem(good + ".gone")) is None
    finally:
        for uri in (good, empty, art, bare):
            recording_store.remove(uri)


def _store_bad(cid: int, timings: bool = False) -> str:
    """Give a call the stored 45-byte "recording" production has for one real call."""
    with session_scope() as db:
        call = db.get(CallLog, cid)
        uri = recording_store.get_store().put(call.project_id, cid, ID3_ONLY)
        meta = {k: v for k, v in (call.call_metadata or {}).items() if k != "audio_error"}
        meta["has_audio"] = True
        if timings:  # Scribe heard nothing in it
            meta["timings"] = {"source": "audio", "aligned_turns": 0, "spoken_turns": 2}
        call.recording_path, call.call_metadata = uri, meta
    return uri


def test_a_tag_only_body_counts_as_no_audio_and_is_retried(client, platform):
    platform.conversations["conv_e"] = conversation("conv_e", has_audio=True)
    platform.audio["conv_e"] = ID3_ONLY
    (cid,) = sync(client)["ids"]
    until(lambda: (stored(cid).call_metadata or {}).get("audio_error"), "the reason")
    assert platform.downloads.count("conv_e") == 1 + len(elevenlabs_import.RETRY_DELAYS_S)
    call = client.get(f"/api/v1/calls/{cid}").json()
    assert call["has_recording"] is False and call["metadata"]["has_audio"] is False
    assert "no audio" in call["metadata"]["audio_error"]
    assert not stored(cid).recording_path


def test_a_tag_only_body_then_real_audio_on_retry(client, platform):
    platform.conversations["conv_f"] = conversation("conv_f", has_audio=True)
    platform.audio["conv_f"] = ID3_ONLY
    (cid,) = sync(client)["ids"]
    until(lambda: platform.downloads.count("conv_f") >= 1, "the first attempt")
    platform.audio["conv_f"] = GOOD
    until(lambda: stored(cid).recording_path, "the retried recording")
    assert client.get(f"/api/v1/calls/{cid}/recording").content == GOOD


def test_a_later_sync_fetches_again_a_stored_recording_with_no_audio(client, platform, monkeypatch):
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    platform.conversations["conv_g"] = conversation("conv_g", has_audio=True)
    (cid,) = sync(client)["ids"]
    until(lambda: (stored(cid).call_metadata or {}).get("audio_error"), "the first sync to give up")
    bad = _store_bad(cid, timings=True)
    platform.audio["conv_g"] = GOOD
    again = sync(client)
    assert again["imported"] == 0 and again["refreshed"] == 1
    until(lambda: stored(cid).recording_path not in ("", bad), "the replaced recording")
    assert client.get(f"/api/v1/calls/{cid}/recording").content == GOOD
    assert not recording_store.exists(bad)
    # timed again from the real audio, not left with what the empty file gave
    until(lambda: (stored(cid).call_metadata or {}).get("timings"), "the new timings")
    # a recording with sound is not fetched again
    before = len(platform.downloads)
    assert "refreshed" not in sync(client)
    time.sleep(0.2)
    assert len(platform.downloads) == before


def test_playing_a_stored_recording_with_no_audio_fetches_it_again(client, platform, monkeypatch):
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    platform.conversations["conv_h"] = conversation("conv_h", has_audio=True)
    platform.audio["conv_h"] = GOOD
    (cid,) = sync(client)["ids"]
    until(lambda: stored(cid).recording_path, "the recording")
    bad = _store_bad(cid)
    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 200 and got.content == GOOD
    assert stored(cid).recording_path != bad and not recording_store.exists(bad)

    _store_bad(cid)
    platform.audio["conv_h"] = ID3_ONLY  # ElevenLabs still has nothing better: no audio is played
    got = client.get(f"/api/v1/calls/{cid}/recording")
    assert got.status_code == 404 and "no audio" in got.json()["detail"]
    assert not stored(cid).recording_path


class ScribeLog:
    def __init__(self):
        self.audio: list[bytes] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.audio.append(request.content)
        return httpx.Response(200, json={"words": []})


@pytest.fixture()
def scribe_log(monkeypatch):
    log = ScribeLog()
    http = httpx.AsyncClient(transport=httpx.MockTransport(log))
    monkeypatch.setattr(elevenlabs, "http", lambda: http)
    return log


def test_a_stored_recording_with_no_audio_is_never_sent_to_scribe(client, platform, scribe_log, monkeypatch):
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    platform.conversations["conv_i"] = conversation("conv_i", has_audio=True)
    (cid,) = sync(client)["ids"]
    until(lambda: (stored(cid).call_metadata or {}).get("audio_error"), "the first sync to give up")
    _store_bad(cid)
    assert asyncio.run(elevenlabs_import.add_timings(cid)) is False
    assert scribe_log.audio == []


def test_the_timings_backfill_fetches_again_a_stored_recording_with_no_audio(client, platform, scribe_log, monkeypatch):
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    platform.conversations["conv_j"] = conversation("conv_j", has_audio=True)
    (cid,) = sync(client)["ids"]
    until(lambda: (stored(cid).call_metadata or {}).get("audio_error"), "the first sync to give up")
    bad = _store_bad(cid, timings=True)
    pid = stored(cid).project_id
    dry = asyncio.run(backfill_elevenlabs_latency(dry_run=True, project_id=pid, timings=True))
    assert dry[pid]["to_time"] == 1 and scribe_log.audio == []
    platform.audio["conv_j"] = GOOD
    report = asyncio.run(backfill_elevenlabs_latency(project_id=pid, timings=True))
    assert report[pid]["untimed"] == 1  # Scribe heard nothing in the test audio, but it was asked with real audio
    assert stored(cid).recording_path not in ("", bad)
    assert len(scribe_log.audio) == 1 and GOOD in scribe_log.audio[0]


def test_the_check_script_finds_stored_recordings_with_no_audio(client, platform, monkeypatch):
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    for cid_ in ("conv_k", "conv_l", "conv_m"):
        platform.conversations[cid_] = conversation(cid_, has_audio=True)
        platform.audio[cid_] = GOOD
    ids = sync(client)["ids"]
    for cid in ids:
        until(lambda: stored(cid).recording_path, "the recordings")
    bad_k, bad_l = _store_bad(ids[0]), _store_bad(ids[1])
    pid = stored(ids[0]).project_id
    downloads = len(platform.downloads)

    dry = asyncio.run(recording_check.check_recordings(dry_run=True, project_id=pid))
    assert dry == {pid: {"checked": 3, "no_audio": 2}}
    assert stored(ids[0]).recording_path == bad_k and recording_store.exists(bad_k)  # a dry run changes nothing

    # without --refetch: no download; the empty files are dropped and the calls say why
    report = asyncio.run(recording_check.check_recordings(project_id=pid))
    assert report == {pid: {"checked": 3, "no_audio": 2, "cleared": 2}}
    assert len(platform.downloads) == downloads
    for cid, bad in ((ids[0], bad_k), (ids[1], bad_l)):
        call = client.get(f"/api/v1/calls/{cid}").json()
        assert call["has_recording"] is False and call["metadata"]["has_audio"] is False
        assert "no audio" in call["metadata"]["audio_error"] and not recording_store.exists(bad)
    assert asyncio.run(recording_check.check_recordings(dry_run=True, project_id=pid)) == {pid: {"checked": 1, "no_audio": 0, "to_refetch": 2}}

    # --refetch downloads them again (ElevenLabs now has real audio for one of them)
    platform.audio["conv_l"] = ID3_ONLY
    report = asyncio.run(recording_check.check_recordings(project_id=pid, refetch=True))
    assert report == {pid: {"checked": 1, "no_audio": 0, "refetched": 1, "still_no_audio": 1}}
    assert client.get(f"/api/v1/calls/{ids[0]}/recording").content == GOOD
    assert stored(ids[0]).call_metadata["has_audio"] is True and "audio_error" not in stored(ids[0]).call_metadata
    assert stored(ids[1]).call_metadata["has_audio"] is False
    # running it again finds nothing new to download for the call that now has audio
    again = asyncio.run(recording_check.check_recordings(dry_run=True, project_id=pid))
    assert again == {pid: {"checked": 2, "no_audio": 0, "to_refetch": 1}}


def test_an_upload_with_no_audio_is_not_sent_to_scribe(client, monkeypatch):
    sent = []

    async def scribe(*args, **kwargs):
        sent.append(args)
        return []

    monkeypatch.setattr(recording_service, "speech_to_text", scribe)
    monkeypatch.setattr(recording_service, "_can_transcribe", lambda db, pid: True)
    monkeypatch.setattr(stack, "get_secret", lambda *a, **k: type("S", (), {"value": "sk_test"})())
    made = client.post("/api/v1/calls/add", data={"evaluate": "false"}, files={"file": ("call.mp3", ID3_ONLY, "audio/mpeg")}).json()
    call = until(lambda: (c := client.get(f"/api/v1/calls/{made['id']}").json())["status"] != "transcribing" and c, "transcription")
    assert call["status"] == "failed" and "no audio" in call["error"] and sent == []

import struct  # noqa: E402

from app.recordings import empty_problem  # noqa: E402


def _riff(*chunks: tuple[bytes, bytes, int]) -> bytes:
    """A WAV from (id, body, declared size) chunks; an odd body gets its pad byte unless the size says otherwise."""
    out = b""
    for cid, body, declared in chunks:
        out += cid + struct.pack("<I", declared) + body
    return b"RIFF" + struct.pack("<I", 4 + len(out)) + b"WAVE" + out


FMT = (b"fmt ", struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16), 16)
SAMPLES = bytes(16000)


@pytest.mark.parametrize("data", [
    _riff(FMT, (b"data", SAMPLES, 0)),  # a streaming writer never filled in the size
    _riff(FMT, (b"data", SAMPLES, 0xFFFFFFFF)),
    _riff((b"LIST", bytes(100_000), 100_000), FMT, (b"data", SAMPLES, len(SAMPLES))),  # a large LIST chunk first
    _riff((b"bext", bytes(70_001) + b"\0", 70_001), FMT, (b"data", SAMPLES, len(SAMPLES))),  # odd size, padded
    _riff((b"bext", bytes(70_001), 70_001), FMT, (b"data", SAMPLES, len(SAMPLES))),  # odd size, pad byte missing
])
def test_real_wavs_are_audio(data):
    assert recordings.audio_problem(data) == ""
    uri = recording_store.get_store().put(1, 1, data)
    try:
        assert asyncio.run(recording_store.stored_problem(uri)) == ""
    finally:
        recording_store.remove(uri)


def test_an_upload_is_only_refused_when_it_is_empty():
    odd = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(4096)  # the strict check finds no data chunk: still sent to Scribe
    assert recordings.audio_problem(odd) and empty_problem(odd) == ""
    assert empty_problem(ID3_ONLY) and empty_problem(b"RIFF" + bytes(500))


@pytest.mark.parametrize("empty", [wav(samples=0), ID3_ONLY, b""])
def test_attaching_a_file_with_no_audio_is_refused(client, monkeypatch, empty):
    made = client.post("/api/v1/calls/add", data={"evaluate": "false", "transcript": "Agent: Hello.\nCaller: Hi."}).json()
    cid, puts, put = made["id"], [], recording_store.put

    async def counted(*args):
        puts.append(args)
        return await put(*args)

    monkeypatch.setattr(recording_store, "put", counted)

    def attach(data):
        return client.post(f"/api/v1/calls/{cid}/recording", files={"file": ("call.wav", data, "audio/wav")})

    refused = attach(empty)
    assert refused.status_code == 422 and "no audio" in refused.json()["detail"]
    assert puts == [] and not stored(cid).recording_path  # nothing stored: a recording can still be attached
    assert client.get(f"/api/v1/calls/{cid}/recording").status_code == 404
    assert attach(wav()).status_code == 200
    kept = stored(cid).recording_path
    assert attach(empty).status_code == 422  # nor does it replace one that is there
    assert stored(cid).recording_path == kept and client.get(f"/api/v1/calls/{cid}/recording").content == wav()


def _wait(client, cid):
    return until(lambda: (c := client.get(f"/api/v1/calls/{cid}").json())["status"] != "transcribing" and c, "transcription")


def test_an_upload_the_strict_check_would_refuse_still_goes_to_scribe(client, monkeypatch):
    sent = []

    async def scribe(api_key, audio, filename, **kwargs):
        sent.append(audio)
        return [{"role": "agent", "content": "Hello.", "start_time": 0.0, "end_time": 1.0}]

    monkeypatch.setattr(recording_service, "speech_to_text", scribe)
    monkeypatch.setattr(recording_service, "_can_transcribe", lambda db, pid: True)
    monkeypatch.setattr(stack, "get_secret", lambda *a, **k: type("S", (), {"value": "sk_test"})())
    odd = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(4096)
    made = client.post("/api/v1/calls/add", data={"evaluate": "false"}, files={"file": ("call.wav", odd, "audio/wav")}).json()
    call = _wait(client, made["id"])
    assert call["status"] == "stored", call["error"]
    assert sent == [odd] and call["metadata"]["recording_source"] == "upload"


@pytest.mark.parametrize("upload", [_riff(FMT, (b"data", SAMPLES, 0)), b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(4096), ID3_ONLY])
@pytest.mark.parametrize("legacy", [False, True])
def test_an_upload_on_a_call_with_a_recording_link_is_never_replaced(client, monkeypatch, upload, legacy):
    downloads = []

    async def download(url, headers=None):
        downloads.append(url)
        return mp3()

    monkeypatch.setattr(recordings, "download", download)
    made = client.post("/api/v1/calls/add", data={"external_id": f"vapi-{len(upload)}-{legacy}", "evaluate": "false",
                                                  "transcript": "Agent: Hello.\nCaller: Hi."}).json()
    cid = made["id"]
    with session_scope() as db:
        call = db.get(CallLog, cid)
        call.source, call.recording_url = "vapi", "https://storage.example.com/call.mp3"
    with monkeypatch.context() as before:  # the empty one: attached before the route refused files with no audio
        before.setattr(recordings, "empty_problem", lambda data: "")
        assert client.post(f"/api/v1/calls/{cid}/recording", files={"file": ("call.wav", upload, "audio/wav")}).status_code == 200
    path = stored(cid).recording_path
    if legacy:  # stored before the origin was recorded: taken for an upload
        with session_scope() as db:
            call = db.get(CallLog, cid)
            call.call_metadata = {k: v for k, v in (call.call_metadata or {}).items() if k != "recording_source"}
    assert client.get(f"/api/v1/calls/{cid}/recording").content == upload  # playback
    assert asyncio.run(recording_service._fetch_recording(cid)) == path  # what a webhook repeat runs
    pid = stored(cid).project_id
    report = asyncio.run(recording_check.check_recordings(project_id=pid, refetch=True))
    assert report[pid]["no_audio"] == 0 and report[pid].get("refetched", 0) == 0
    assert stored(cid).recording_path == path and recording_store.exists(path) and downloads == []


# checks read byte ranges from the bucket, never whole objects or the cache


def _bucket_store(tmp_path, monkeypatch):
    from test_recording_store import gcs

    store = gcs(cache_dir=tmp_path / "cache")
    monkeypatch.setattr(recording_store, "_store", store)
    return store


def _put_uncached(store, name: bytes | str, data: bytes) -> str:
    key = f"recordings/p1/{name}"
    store.client.bucket("test-bucket").objects[key] = {"data": data, "content_type": "audio/mpeg"}
    return f"gs://test-bucket/{key}"


def test_checking_a_bucket_recording_reads_ranges_only(tmp_path, monkeypatch):
    store = _bucket_store(tmp_path, monkeypatch)
    big = mp3(frames=5520, tag=id3(padding=100_000))  # 2.4 MB, its frames after a 100 KB tag
    uris = {"big": _put_uncached(store, "big.mp3", big), "empty": _put_uncached(store, "empty.mp3", ID3_ONLY),
            "wav": _put_uncached(store, "w.wav", _riff((b"LIST", bytes(100_000), 100_000), FMT, (b"data", SAMPLES * 50, 0)))}
    assert asyncio.run(recording_store.stored_problem(uris["big"])) == ""
    assert asyncio.run(recording_store.stored_problem(uris["empty"]))
    assert asyncio.run(recording_store.stored_problem(uris["wav"])) == ""
    assert asyncio.run(recording_store.stored_problem(uris["big"], quick=True)) == ""
    client = store.client
    assert client.downloads == []  # no whole-object download ...
    assert not any(store.cache.hit(u.removeprefix("gs://test-bucket/")) for u in uris.values())  # ... and nothing cached
    read = sum(end - start + 1 for start, end in client.ranges)
    assert read < 3 * 64 * 1024 + 1000  # a few ranges, not 3.3 MB


def test_the_check_script_and_a_dry_run_backfill_download_nothing_whole(client, platform, tmp_path, monkeypatch):
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    store = _bucket_store(tmp_path, monkeypatch)
    platform.conversations["conv_n"] = conversation("conv_n", has_audio=True)
    (cid,) = sync(client)["ids"]
    until(lambda: (stored(cid).call_metadata or {}).get("audio_error"), "the first sync to give up")
    uri = _put_uncached(store, "n.mp3", mp3(frames=5520))
    with session_scope() as db:
        call = db.get(CallLog, cid)
        call.recording_path = uri
        call.call_metadata = {**call.call_metadata, "has_audio": True, "recording_source": "provider",
                              "timings": {"source": "audio", "aligned_turns": 2, "spoken_turns": 2}}
    pid, before = stored(cid).project_id, len(platform.downloads)
    asyncio.run(recording_check.check_recordings(dry_run=True, project_id=pid))
    asyncio.run(backfill_elevenlabs_latency(dry_run=True, project_id=pid, timings=True))
    asyncio.run(recording_service._fetch_recording(cid))  # a repeat delivery: the size says it is audio
    assert store.client.downloads == [] and len(platform.downloads) == before
    assert sum(end - start + 1 for start, end in store.client.ranges) < 2 * 64 * 1024


# a crafted file of chained empty ID3 tags is "can't tell", read with a bounded number of reads

CHAINED = (b"ID3\x04\x00\x00\x00\x00\x00\x00") * 6000  # 60 KB of empty tags, one after another


def test_chained_tags_are_followed_a_few_times_only(tmp_path, monkeypatch):
    store = _bucket_store(tmp_path, monkeypatch)
    uri = _put_uncached(store, "chained.mp3", CHAINED)
    assert asyncio.run(recording_store.stored_problem(uri, quick=True)) == ""  # can't tell: accepted, never deleted
    assert len(store.client.ranges) <= 12
    assert recordings.audio_problem(CHAINED) == "" and empty_problem(CHAINED) == ""


def test_a_wav_with_endless_chunks_is_read_a_bounded_number_of_times(tmp_path, monkeypatch):
    store = _bucket_store(tmp_path, monkeypatch)
    many = _riff(FMT, *[(b"junk", bytes(16), 16)] * 2000)
    uri = _put_uncached(store, "many.wav", many)
    assert asyncio.run(recording_store.stored_problem(uri)) == ""  # can't tell: accepted
    assert len(store.client.ranges) <= 60


def test_an_old_upload_on_a_synced_elevenlabs_call_is_kept(client, platform, monkeypatch):
    """POST /calls/{id}/recording could attach audio to an ElevenLabs call before recording_source existed: such a
    legacy file is only taken for the platform's when it is empty (one real call's 45 bytes), never when it has content."""
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    platform.conversations["conv_o"] = conversation("conv_o", has_audio=True)
    platform.audio["conv_o"] = GOOD
    (cid,) = sync(client)["ids"]
    until(lambda: stored(cid).recording_path and cid not in elevenlabs_import._in_flight, "the recording, and the end of the sync")
    odd = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(4096)  # the user's old upload: the strict check finds no samples
    with session_scope() as db:
        call = db.get(CallLog, cid)
        old = call.recording_path
        call.recording_path = recording_store.get_store().put(call.project_id, cid, odd)
        call.call_metadata = {k: v for k, v in call.call_metadata.items() if k != "recording_source"}  # legacy
    recording_store.remove(old)
    path, before = stored(cid).recording_path, len(platform.downloads)
    assert asyncio.run(recording_service._fetch_recording(cid)) == path
    assert "refreshed" not in sync(client)
    pid = stored(cid).project_id
    report = asyncio.run(recording_check.check_recordings(project_id=pid, refetch=True))
    assert report[pid].get("uploads_no_audio") == 1 and report[pid]["no_audio"] == 0
    time.sleep(0.2)
    assert stored(cid).recording_path == path and recording_store.exists(path) and len(platform.downloads) == before


def test_transcribing_a_conversation_deleted_right_after_upload_ends_quietly(client, scribe_log):
    asyncio.run(recording_service._transcribe_and_score(999_999_999, True))
    assert scribe_log.audio == []
