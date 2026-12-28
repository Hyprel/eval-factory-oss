# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Mono uploads of a two-speaker call: Scribe is asked for two speakers, a role detection that puts nearly
every word on one side is checked against plain diarization, and a pause between speakers never stretches the turn
before it. ElevenLabs is never called: its HTTP client is a MockTransport answering with recorded-style responses."""
import httpx
import pytest
from app.integrations import elevenlabs
from app.latency import latency_stats

# A 13-turn, two-speaker card-block call (agent opens), as Scribe's word list lays it out.
SCRIPT = [
    ("A", "Thank you for calling Kaveri Bank, this is Asha from card services, how may I help you today?"),
    ("C", "Hi, I lost my credit card this morning and I need it blocked right away please."),
    ("A", "I am sorry to hear that. I can block it for you. Could you tell me the last four digits of the card?"),
    ("C", "Yes, it ends in four four one seven."),
    ("A", "Thank you. For security, could you please confirm your date of birth?"),
    ("C", "Twelfth of March, nineteen eighty eight."),
    ("A", "Thank you, that matches our records. I am blocking the card ending four four one seven now."),
    ("C", "Okay, how long will that take?"),
    ("A", "It is done. The card is blocked and no new transactions can be made on it."),
    ("C", "Great. And when will I get the replacement card?"),
    ("A", "A replacement card will be dispatched today and should reach your registered address in five to seven working days."),
    ("C", "Perfect, thank you so much for your help."),
    ("A", "You are welcome. Is there anything else I can help you with today?"),
]
WORD_S, PAUSE_S = 0.3, 1.2


def recorded(labels: dict) -> dict:
    """Scribe's response for SCRIPT: words with spacing between them, and the pause before the other side speaks
    labelled with the side that just stopped (as Scribe does), each speaker named through `labels`."""
    words, t = [], 0.5
    for i, (side, text) in enumerate(SCRIPT):
        speaker = labels[side] if isinstance(labels[side], str) else labels[side](i)
        for j, token in enumerate(text.split()):
            if j:
                words.append({"text": " ", "start": t, "end": t + 0.05, "type": "spacing", "speaker_id": speaker, "logprob": 0.0})
                t += 0.05
            words.append({"text": token, "start": round(t, 2), "end": round(t + WORD_S, 2), "type": "word", "speaker_id": speaker, "logprob": -0.1})
            t += WORD_S
        if i + 1 < len(SCRIPT):  # the gap to the next speaker is a spacing token of this speaker
            words.append({"text": " ", "start": round(t, 2), "end": round(t + PAUSE_S, 2), "type": "spacing", "speaker_id": speaker, "logprob": 0.0})
            t += PAUSE_S
    return {"language_code": "en", "text": " ".join(s for _, s in SCRIPT), "words": words}


ROLES = recorded({"A": "agent", "C": "customer"})
# the original bug's failure mode: role detection files nearly everything under one role, so the agent's turns vanish into
# the caller's (production: 3 turns, one 70 s "caller" turn, instead of 13)
COLLAPSED = recorded({"A": "customer", "C": "customer"})
DIARIZED = recorded({"A": "speaker_0", "C": "speaker_1"})


class FakeScribe:
    """Answers /v1/speech-to-text: a request with detect_speaker_roles gets `roles`, one without gets `plain`."""

    def __init__(self, roles: dict, plain: dict | None = None):
        self.roles, self.plain, self.forms = roles, plain, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        boundary = request.headers["content-type"].split("boundary=", 1)[1]
        form = {}
        for part in request.content.decode("latin-1").split("--" + boundary)[1:]:
            if 'name="' in part and "filename=" not in part:
                name = part.split('name="', 1)[1].split('"', 1)[0]
                form[name] = part.split("\r\n\r\n", 1)[1].removesuffix("\r\n")
        self.forms.append(form)
        if form.get("detect_speaker_roles") == "true":
            return httpx.Response(200, json=self.roles)
        assert self.plain is not None, "no second request expected"
        return httpx.Response(200, json=self.plain)


@pytest.fixture()
def scribe(monkeypatch):
    def install(fake: FakeScribe) -> FakeScribe:
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
        monkeypatch.setattr(elevenlabs, "http", lambda: client)
        return fake
    return install


def words_in(turns):
    return sum(len(t["content"].split()) for t in turns)


async def test_mono_request_asks_for_two_speakers_and_word_timestamps(scribe):
    fake = scribe(FakeScribe(ROLES))
    turns = await elevenlabs.speech_to_text("sk_test", b"audio", "call.mp3")
    (form,) = fake.forms  # a healthy result needs no second request
    assert form["diarize"] == "true" and form["detect_speaker_roles"] == "true"
    assert form["num_speakers"] == "2" and form["timestamps_granularity"] == "word"
    assert [t["role"] for t in turns] == ["agent", "caller"] * 6 + ["agent"]


async def test_roles_collapsed_onto_one_side_fall_back_to_plain_diarization(scribe):
    fake = scribe(FakeScribe(COLLAPSED, DIARIZED))
    turns = await elevenlabs.speech_to_text("sk_test", b"audio", "call.mp3")
    assert len(fake.forms) == 2
    second = fake.forms[1]
    assert second["diarize"] == "true" and second["num_speakers"] == "2" and "detect_speaker_roles" not in second
    assert len(turns) == 13 and words_in(turns) == sum(len(s.split()) for _, s in SCRIPT)
    assert [t["role"] for t in turns] == ["agent", "caller"] * 6 + ["agent"]  # the side that speaks first is the agent


async def test_a_collapsed_result_is_kept_when_plain_diarization_also_hears_one_speaker(scribe):
    one = recorded({"A": "speaker_0", "C": "speaker_0"})
    scribe(FakeScribe(COLLAPSED, one))
    turns = await elevenlabs.speech_to_text("sk_test", b"audio", "call.mp3")
    assert [t["role"] for t in turns] == ["caller"]  # nothing better: the role-labelled result stands


def script_of(agent_words: int, customer_words: int, labels=("agent", "customer")) -> dict:
    """An agent monologue (a disclosure, a collections script) with the customer's short answers in between."""
    words, t = [], 0.0
    replies = [customer_words // 4 + (1 if i < customer_words % 4 else 0) for i in range(4)]
    chunk = agent_words // 4
    for i in range(4):
        for k in range(chunk + (agent_words % 4 if i == 3 else 0)):
            words.append({"text": f"term{k}", "start": t, "end": t + 0.25, "type": "word", "speaker_id": labels[0]})
            t += 0.3
        t += 1.0
        for _ in range(replies[i]):
            words.append({"text": "yes", "start": t, "end": t + 0.25, "type": "word", "speaker_id": labels[1]})
            t += 0.3
        t += 1.0
    return {"words": words}


async def test_a_correctly_labelled_monologue_is_not_taken_for_a_collapse(scribe):
    labelled = script_of(100, 8)
    assert not elevenlabs.roles_collapsed(labelled)
    fake = scribe(FakeScribe(labelled))
    turns = await elevenlabs.speech_to_text("sk_test", b"audio", "call.mp3")
    assert len(fake.forms) == 1  # no second, paid pass
    assert [t["role"] for t in turns] == ["agent", "caller"] * 4


def test_missing_role_labels_count_as_collapsed():
    unlabelled = {"words": [{**w, "speaker_id": None} for w in ROLES["words"]]}
    assert elevenlabs.roles_collapsed(unlabelled)


def test_the_labelled_result_stands_unless_the_fallback_clearly_finds_a_second_speaker():
    one_sided = recorded({"A": "customer", "C": "customer"})
    barely = script_of(200, 2, labels=("speaker_0", "speaker_1"))  # 2 stray words on a second speaker
    assert not elevenlabs._better_split(barely, one_sided)
    assert elevenlabs._better_split(DIARIZED, one_sided)
    assert not elevenlabs._better_split(DIARIZED, ROLES)  # a usable labelled result is never swapped


def test_collapse_needs_enough_words_to_judge():
    short = {"words": [{"text": "Hello?", "start": 0.0, "end": 0.4, "type": "word", "speaker_id": "customer"}]}
    assert not elevenlabs.roles_collapsed(short)
    assert elevenlabs.roles_collapsed(COLLAPSED)
    assert not elevenlabs.roles_collapsed(ROLES)


def test_the_pause_before_the_other_side_does_not_stretch_the_turn():
    turns = elevenlabs.scribe_turns(ROLES)
    first, reply = turns[0], turns[1]
    assert reply["start_time"] - first["end_time"] == pytest.approx(PAUSE_S, abs=0.01)
    assert latency_stats(turns)["turn_ms"] == [1200] * 6


def test_a_backchannel_inside_the_other_sides_turn_does_not_split_it():
    w = lambda text, s, e, sp, kind="word": {"text": text, "start": s, "end": e, "type": kind, "speaker_id": sp}
    result = {"words": [
        w("I", 0.0, 0.2, "agent"), w(" ", 0.2, 0.25, "agent", "spacing"), w("can", 0.25, 0.5, "agent"),
        w(" ", 0.5, 0.55, "agent", "spacing"),
        w("mm-hm", 0.6, 0.8, "customer"),
        w("help", 0.9, 1.2, "agent"), w(" ", 1.2, 1.25, "agent", "spacing"), w("you.", 1.25, 1.5, "agent"),
        w("Thanks.", 2.5, 2.9, "customer"),
    ]}
    assert [(t["role"], t["content"]) for t in elevenlabs.scribe_turns(result)] == [("agent", "I can help you."), ("caller", "Thanks.")]


def _labelled(*runs):
    out, t = [], 0.0
    for speaker, n in runs:
        for _ in range(n):
            out.append({"text": "w", "start": t, "end": t + 0.2, "type": "word", "speaker_id": speaker})
            t += 0.3
    return {"words": out}


def test_a_collapse_that_leaks_a_few_agent_words_is_still_caught():
    """the reported upload (one long "caller" turn) had a few agent words at each end."""
    assert elevenlabs.roles_collapsed(_labelled(("agent", 6), ("customer", 70), ("agent", 4)))
    assert elevenlabs.roles_collapsed(_labelled(("agent", 3), ("customer", 77)))


def test_an_agent_monologue_with_short_replies_is_not_a_collapse():
    assert not elevenlabs.roles_collapsed(_labelled(("agent", 50), ("customer", 4), ("agent", 50), ("customer", 4)))
