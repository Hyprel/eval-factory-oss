# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Speech providers: what is sent, what is refused, and a stub voice whose audio really carries its text."""
import shutil

import httpx
import numpy as np
import pytest

from app import netguard
from app.voice_sim import audio, speech

KEY = "test-key-123456"
TEXT = "Your order 4821 is confirmed. आपका ऑर्डर पक्का है।"
WAV = audio.write_wav((8000 * np.sin(np.arange(16000) / 3)).astype(np.int16))


@pytest.fixture
def sent(monkeypatch):
    calls: list[dict] = []
    answers: list[httpx.Response] = []

    async def request(method, url, **kwargs):
        calls.append({"method": method, "url": url, **kwargs})
        return answers.pop(0) if answers else httpx.Response(200, content=WAV)

    monkeypatch.setattr(netguard, "request", request)
    return calls, answers


async def test_stub_carries_text_through_the_line_the_noise_and_silence():
    spoken = await speech.LocalTTS(engine="stub").synthesize(TEXT)
    pcm = audio.read_wav(spoken.wav)
    assert spoken.provider == "local-stub"
    padded = np.concatenate([np.zeros(12345, np.int16), pcm, np.zeros(999, np.int16)])
    for heard in (pcm, audio.trim_silence(padded), audio.phone_line(padded), audio.phone_line(audio.mix_noise(padded, 10, "cafe")),
                  audio.mix_noise(pcm, 10, "ambient"), audio.mix_noise(pcm, 10, "traffic")):
        said = await speech.LocalSTT().transcribe(audio.write_wav(heard))
        assert said.text == TEXT
        assert [w.text for w in said.words] == TEXT.split()
    words = said.words
    assert all(a.end_ms <= b.start_ms for a, b in zip(words, words[1:])) and words[-1].end_ms <= len(pcm) // 16


async def test_stub_reader_never_invents():
    stt = speech.LocalSTT()
    assert (await stt.transcribe(audio.write_wav(np.zeros(1600, np.int16)))).text == ""
    spoken = audio.read_wav((await speech.LocalTTS(engine="stub").synthesize("hello there")).wav)
    noise = (np.random.default_rng(0).standard_normal(16000) * 3000).astype(np.int16)
    for unreadable in (audio.read_wav(WAV), noise, spoken[:len(spoken) // 2]):
        with pytest.raises(speech.SpeechError):
            await stt.transcribe(audio.write_wav(unreadable))
    with pytest.raises(speech.SpeechError):
        await stt.transcribe(b"not a wav")


async def test_deepgram_listen(sent):
    calls, answers = sent
    body = {"metadata": {"model_info": {"abc": {"version": "served-1"}}}, "results": {"channels": [{"alternatives": [
        {"transcript": "Hi there.", "words": [{"word": "hi", "punctuated_word": "Hi", "start": 0.1, "end": 0.4}]}]}]}}
    answers.extend([httpx.Response(200, json=body), httpx.Response(200, json=body)])
    said = await speech.DeepgramSTT(KEY).transcribe(WAV, "multi")
    assert (said.text, said.model_version, said.words[0].text, said.words[0].start_ms) == ("Hi there.", "served-1", "Hi", 100)
    assert "model=nova-3" in calls[0]["url"] and "version=2026-01-27.9107" in calls[0]["url"]
    assert calls[0]["headers"]["Authorization"] == f"Token {KEY}" and calls[0]["content"] == WAV
    await speech.DeepgramSTT(KEY).transcribe(WAV, "en-IN")
    assert "version" not in calls[1]["url"]


async def test_deepgram_speaks_long_text_in_pieces_and_no_indian_language(sent):
    calls, _ = sent
    text = ("This is a sentence. " * 150).strip()
    spoken = await speech.DeepgramTTS(KEY).synthesize(text)
    pieces = [c["json"]["text"] for c in calls]
    assert len(pieces) > 1 and all(len(p) <= 2000 and p.endswith(".") for p in pieces)
    assert " ".join(pieces) == text
    assert len(audio.read_wav(spoken.wav)) == len(pieces) * 16000
    before = len(calls)
    for words, language in (("नमस्ते", "en-IN"), ("hello", "hi")):
        with pytest.raises(speech.SpeechError):
            await speech.DeepgramTTS(KEY).synthesize(words, language)
    assert len(calls) == before


async def test_cartesia_request_voices_and_mixed_scripts(sent):
    calls, _ = sent
    tts = speech.CartesiaTTS(KEY)
    english = await tts.synthesize("hello")
    hindi = await tts.synthesize("आपका order confirm हो गया है", "hi-IN")
    assert english.voice == hindi.voice == tts.KAVITA == "56e35e2d-6eb6-4226-ab8b-9776515a7094"
    assert "generation_config" not in calls[0]["json"]
    assert calls[0]["json"]["normalization"] == "en-IN" and calls[1]["json"]["normalization"] == "hi-IN"
    assert calls[1]["json"]["locale"] == "hi-IN" and calls[1]["headers"]["Cartesia-Version"] == "2026-08-14"
    with pytest.raises(speech.SpeechError):
        await tts.synthesize("आपका order aa gaya hai")
    assert len(calls) == 2
    await tts.synthesize("aapka order aa gaya hai")


@pytest.mark.parametrize("language,listened,spoken", [("en", "en-IN", "en-IN"), ("hi-IN", "hi", "hi-IN"), ("hi", "hi", "hi-IN"),
                                                      ("hi-Latn", "multi", "hi-IN"), ("ta-IN", "ta-IN", "ta-IN")])
async def test_each_provider_maps_the_cases_language(sent, language, listened, spoken):
    calls, answers = sent
    answers.append(httpx.Response(200, json={"results": {"channels": [{"alternatives": [{"transcript": "ok"}]}]}}))
    said = await speech.DeepgramSTT(KEY).transcribe(WAV, language)
    assert said.language == listened and f"language={listened}&" in calls[0]["url"]
    await speech.CartesiaTTS(KEY).synthesize("hello", language)
    assert calls[1]["json"]["locale"] == spoken


async def test_the_pace_goes_to_the_provider_that_speaks(sent):
    calls, _ = sent
    await speech.CartesiaTTS(KEY, voice=speech.CartesiaTTS.VIKAS, speed=0.7).synthesize("hello")
    await speech.DeepgramTTS(KEY, voice="aura-2-arcas-en", speed=1.3).synthesize("hello")
    await speech.DeepgramTTS(KEY).synthesize("hello")
    assert calls[0]["json"]["generation_config"] == {"speed": 0.7} and calls[0]["json"]["voice"] == speech.CartesiaTTS.VIKAS
    assert "model=aura-2-arcas-en" in calls[1]["url"] and "speed=1.3" in calls[1]["url"]
    assert "speed" not in calls[2]["url"]


@pytest.mark.parametrize("provider", [speech.DeepgramTTS, speech.CartesiaTTS, speech.DeepgramSTT])
async def test_failures_name_the_status_or_type_and_never_the_key_or_body(monkeypatch, provider):
    async def refused(*args, **kwargs):
        return httpx.Response(401, text=f"bad key {KEY}")

    async def broken(*args, **kwargs):
        raise httpx.ConnectError(f"header Token {KEY}")

    for request, named in ((refused, "401"), (broken, "ConnectError")):
        monkeypatch.setattr(netguard, "request", request)
        with pytest.raises(speech.SpeechError) as caught:
            one = provider(KEY)
            await (one.transcribe(WAV) if isinstance(one, speech.DeepgramSTT) else one.synthesize("hello"))
        assert named in str(caught.value) and KEY not in str(caught.value) + repr(one)
        assert caught.value.__context__ is None or caught.value.__suppress_context__


async def test_nothing_is_requested_without_a_key_or_text(sent):
    calls, _ = sent
    for use in (speech.DeepgramSTT("").transcribe(WAV), speech.CartesiaTTS("").synthesize("hi"),
                speech.DeepgramTTS(KEY).synthesize("  "), speech.DeepgramSTT(KEY).transcribe(b"junk")):
        with pytest.raises(speech.SpeechError):
            await use
    assert not calls


async def test_local_endpoint_is_converted(sent):
    calls, answers = sent
    eight_khz = bytearray(audio.write_wav(np.zeros(8000, np.int16)))
    eight_khz[24:28], eight_khz[28:32] = (8000).to_bytes(4, "little"), (16000).to_bytes(4, "little")
    answers.append(httpx.Response(200, content=bytes(eight_khz)))
    spoken = await speech.LocalTTS(endpoint="http://127.0.0.1:9/").synthesize("hello")
    assert spoken.provider == "local-endpoint" and calls[0]["url"] == "http://127.0.0.1:9/v1/audio/speech"
    assert calls[0]["json"]["response_format"] == "wav" and abs(len(audio.read_wav(spoken.wav)) - 16000) < 100


async def test_an_engine_asked_for_is_never_replaced(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    for engine in ("macos", "endpoint"):
        with pytest.raises(speech.SpeechError):
            await speech.LocalTTS(engine=engine).synthesize("hello")
    assert (await speech.LocalTTS().synthesize("hello")).provider == "local-stub"


async def test_say_takes_the_text_on_stdin_with_no_speech_commands(monkeypatch):
    ran = []

    async def run(command, stdin=None):
        ran.append((command, stdin))
        if command[-1] == "?":
            return b"Rishi               en_IN    # Hello\nBad News            en_US    # Hi\n"
        with open(command[command.index("-o") + 1], "wb") as f:
            f.write(WAV)
        return b""

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/say")
    monkeypatch.setattr(speech, "_run", run)
    spoken = await speech.LocalTTS().synthesize("-v x [[[rate 1]] end")
    assert (spoken.provider, spoken.voice) == ("local-macos", "Rishi")
    assert ran[1][1] == b"-v x [ [ [rate 1]] end" and ran[1][0][-2:] == ["-f", "-"]
    assert (await speech.LocalTTS().synthesize("नमस्ते", "hi")).provider == "local-stub"  # no Hindi voice installed


@pytest.mark.skipif(not shutil.which("say"), reason="macOS say only")
async def test_say_really_speaks():
    spoken = await speech.LocalTTS().synthesize("hello")
    if spoken.provider != "local-macos":
        pytest.skip("no Indian English voice installed")
    assert audio.active_rms(audio.read_wav(spoken.wav)) > 0


async def test_an_endpoint_cannot_make_the_decoder_open_a_file(sent, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "call.wav").write_bytes(WAV)
    sent[1].append(httpx.Response(200, content=b"ffconcat version 1.0\nfile call.wav\n"))
    with pytest.raises(speech.SpeechError, match="did not send a WAV"):
        await speech.LocalTTS(endpoint="http://127.0.0.1:9").synthesize("hello")


async def test_names_in_capitals_are_not_romanised_hindi(sent):
    for text in ("आपका AA battery order", "आपकी Kal Airways ticket"):
        await speech.CartesiaTTS(KEY).synthesize(text, "hi")
    with pytest.raises(speech.SpeechError):
        await speech.CartesiaTTS(KEY).synthesize("आपका Order aa gaya hai", "hi")


async def test_a_voice_listed_with_its_language_is_found(monkeypatch):
    async def run(command, stdin=None):
        return b"Tara (English (India)) en_IN    # Hello\n"

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/say")
    monkeypatch.setattr(speech, "_run", run)
    assert await speech.LocalTTS(voice="Tara")._macos_voice("en-IN") == "Tara"
