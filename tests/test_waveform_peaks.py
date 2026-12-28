# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The call page's waveform comes from a small JSON of peaks computed once on the server, so playing a call
no longer downloads the whole recording a second time beside the stream. Nothing here calls a model or the network."""
import io
import json
import secrets
import wave

import numpy as np
import pytest
from app.services import recording as recording_service
from app.services import scoring
from app import waveform
from app.main import app
from fastapi.testclient import TestClient

from conftest import sign_in

RATE = 8000
TURNS = [{"role": "agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 1.0},
         {"role": "caller", "content": "My balance please.", "start_time": 1.0, "end_time": 2.0}]


def wav_bytes(channels: list[np.ndarray]) -> bytes:
    """PCM16 WAV of float channels in [-1, 1] at 8 kHz."""
    data = np.stack(channels, axis=1) if len(channels) > 1 else channels[0][:, None]
    pcm = np.rint(np.clip(data, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def tone(seconds: float, amp: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * RATE), np.float32)


# a two-channel call: the left speaks the first second, the right the second
STEREO = wav_bytes([np.concatenate([tone(1, 0.5), silence(1)]), np.concatenate([silence(1), tone(1, 0.25)])])
MONO = wav_bytes([np.concatenate([tone(1, 0.5), silence(1)])])


def test_stereo_peaks_follow_each_channel():
    got = waveform.peaks(STEREO)
    assert abs(got["duration"] - 2.0) < 0.05
    left, right = got["channels"]
    assert len(left) == len(right) == waveform.BUCKETS
    half = waveform.BUCKETS // 2
    assert min(left[5:half - 5]) > 0.8 and max(left[half + 5:]) < 0.01
    assert max(right[5:half - 5]) < 0.01 and 0.4 < min(right[half + 5:-5]) < 0.6  # scaled by the loudest peak overall
    assert max(left + right) == pytest.approx(1.0, abs=0.01)


def test_mono_peaks_have_one_channel():
    got = waveform.peaks(MONO)
    assert len(got["channels"]) == 1 and len(got["channels"][0]) == waveform.BUCKETS


def test_a_very_short_recording_still_fills_every_bucket():
    got = waveform.peaks(wav_bytes([tone(0.05, 0.5)]))
    assert len(got["channels"][0]) == waveform.BUCKETS and min(got["channels"][0]) > 0.5


def test_unreadable_and_oversized_recordings_are_skipped(monkeypatch):
    with pytest.raises(waveform.Skip):
        waveform.peaks(b"not audio at all" * 100)
    monkeypatch.setattr(waveform, "MAX_INPUT_BYTES", 100)
    with pytest.raises(waveform.Skip, match="over"):
        waveform.peaks(STEREO)


def test_a_long_recording_is_skipped(monkeypatch):
    monkeypatch.setattr(waveform, "MAX_SECONDS", 1)
    with pytest.raises(waveform.Skip, match="longer"):
        waveform.peaks(STEREO)


@pytest.fixture()
def client(monkeypatch):
    waveform.CACHE.clear()
    with TestClient(app) as c:
        sign_in(c, f"Peaks {secrets.token_hex(3)}")
        monkeypatch.setattr(scoring, "_spawn_eval", lambda call_id: None)
        monkeypatch.setattr(recording_service, "_spawn_recording_fetch", lambda call_id: None)
        yield c


def add(client, audio: bytes) -> int:
    r = client.post("/api/v1/calls/add", data={"transcript": json.dumps(TURNS), "evaluate": "false"},
                    files={"file": ("call.wav", audio, "audio/wav")})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_peaks_endpoint_serves_small_json_computed_once(client, monkeypatch):
    cid = add(client, STEREO)
    runs = []
    real = waveform.peaks
    monkeypatch.setattr(waveform, "peaks", lambda audio: runs.append(1) or real(audio))
    first = client.get(f"/api/v1/calls/{cid}/recording/peaks")
    assert first.status_code == 200, first.text
    body = first.json()
    assert len(body["channels"]) == 2 and abs(body["duration"] - 2.0) < 0.05
    assert len(first.content) < 20_000  # small next to the recording
    again = client.get(f"/api/v1/calls/{cid}/recording/peaks")
    assert again.json() == body and runs == [1]  # cached: decoded once


def test_peaks_for_an_unreadable_recording_is_a_422_and_not_retried(client, monkeypatch):
    cid = add(client, STEREO)  # the upload refuses files it can't read; one PyAV can't decode is simulated
    runs = []

    def unreadable(audio):
        runs.append(1)
        raise waveform.Skip("the recording could not be decoded: InvalidDataError")

    monkeypatch.setattr(waveform, "peaks", unreadable)
    for _ in range(2):
        r = client.get(f"/api/v1/calls/{cid}/recording/peaks")
        assert r.status_code == 422, r.text
        assert "waveform" in r.json()["detail"]
    assert runs == [1]


def test_peaks_of_another_projects_call_is_a_404(client):
    cid = add(client, MONO)
    sign_in(client, f"Other {secrets.token_hex(3)}")
    assert client.get(f"/api/v1/calls/{cid}/recording/peaks").status_code == 404
