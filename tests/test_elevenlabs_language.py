# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Scribe detects the language unless one is named."""
from urllib.parse import parse_qs

import httpx
import pytest
from app.integrations import elevenlabs


@pytest.fixture()
def forms(monkeypatch):
    seen: list[str] = []

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(request.read().decode("latin-1"))
        return httpx.Response(200, json={"words": []})

    client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    monkeypatch.setattr(elevenlabs, "http", lambda: client)
    return seen


def language(body: str) -> str | None:
    if 'name="language_code"' not in body:
        return parse_qs(body).get("language_code", [None])[0]
    return body.split('name="language_code"')[1].split("\r\n")[2]


@pytest.mark.parametrize("asked, sent", [(None, None), ("", None), ("auto", None), ("multi", None), ("en", "en"), ("hi", "hi")])
async def test_mono_and_stereo_send_only_a_named_language(forms, asked, sent):
    await elevenlabs.speech_to_text("sk_test", b"audio", "call.wav", language_code=asked)
    await elevenlabs.speech_to_text_stereo("sk_test", b"audio", "call.wav", None, language_code=asked)
    assert forms and [language(body) for body in forms] == [sent] * len(forms)


@pytest.mark.parametrize("asked, sent", [("AUTO", None), ("Auto", None), (" auto ", None), ("Multi", None), ("  ", None), (" hi ", "hi")])
async def test_automatic_values_are_recognised_whatever_their_case_and_spacing(forms, asked, sent):
    await elevenlabs.speech_to_text("sk_test", b"audio", "call.wav", language_code=asked)
    await elevenlabs.speech_to_text_stereo("sk_test", b"audio", "call.wav", None, language_code=asked)
    assert forms and [language(body) for body in forms] == [sent] * len(forms)
