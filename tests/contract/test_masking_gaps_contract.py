# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract: a letters-and-digits reference recognised in one turn is replaced whole, with one tag, wherever a
turn repeats it. Held by the shared masker (`Masker`) and by the app's intake (`intake_mask`)."""
from __future__ import annotations

import re

import pytest
from piimask import Config, Masker
from test_suites_support import Clinic, client

from app import intake_mask
from app.config import settings

__all__ = ["client"]

TAG = r"\[[A-Z_]+_\w+\]"
BOT = "Is there anything else on {} today?"

FORMS = [  # (cue, reference)
    ("policy number", "ABX7781234"),
    ("policy number", "abx7781234"),
    ("policy number", "ABX-7781234"),
    ("policy number", "ABX7781234K"),
    ("claim number", "ABX7781234"),
    ("customer id", "ABX7781234"),
    ("agent code", "ABX7781234"),
]


@pytest.fixture(autouse=True)
def masking(monkeypatch):
    monkeypatch.setenv("PIIMASK_TAG_KEY", "unit-test-key")
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")


def turns_of(*said: str) -> list[dict]:
    return [{"role": "user" if i % 2 == 0 else "agent", "content": text} for i, text in enumerate(said)]


def shared(*said: str, masker: Masker | None = None) -> dict[str, list[str]]:
    """What each shared-masker entry point makes of the conversation; neither may report a leak suspect."""
    masker = masker or Masker()
    conversation = masker.mask_conversation(turns_of(*said))
    record = masker.mask_record({"transcript": turns_of(*said)})
    assert not conversation["leak_suspects"] and not record["leak_suspects"], (conversation["leak_suspects"], record["leak_suspects"])
    return {"mask_conversation": [t["content"] for t in conversation["turns"]],
            "mask_record": [t["content"] for t in record["data"]["transcript"]]}


@pytest.fixture()
def app_masked(client):
    """The same for the app's intake, in a project of its own. It refuses a leak suspect by raising."""
    project = Clinic(client, None).pid

    def masked(*said: str) -> dict[str, list[str]]:
        record = intake_mask.mask_record(project, {"transcript": turns_of(*said)})
        return {"intake_mask.mask_record": [t["content"] for t in record["transcript"]],
                "intake_mask.mask_turns": [t["content"] for t in intake_mask.mask_turns(project, turns_of(*said))]}

    return masked


def assert_whole_and_same(found: dict[str, list[str]], cue: str, bye: bool) -> None:
    for name, out in found.items():
        first = re.fullmatch(f"My {cue} is ({TAG})\\. Please cancel it\\.", out[0])
        assert first, (name, out)
        assert out[1] == BOT.format(first[1]), (name, out)
        if bye:
            assert out[2] == "Bye", (name, out)


def said_about(cue: str, reference: str, bye: bool) -> list[str]:
    return [f"My {cue} is {reference}. Please cancel it.", BOT.format(reference), *(["Bye"] if bye else [])]


@pytest.mark.parametrize("bye", [False, True], ids=["last", "then-bye"])
@pytest.mark.parametrize("cue,reference", FORMS)
def test_a_repeated_reference_is_replaced_whole_with_the_same_tag(cue, reference, bye):
    assert_whole_and_same(shared(*said_about(cue, reference, bye)), cue, bye)


@pytest.mark.parametrize("bye", [False, True], ids=["last", "then-bye"])
@pytest.mark.parametrize("cue,reference", FORMS[:4] + FORMS[-1:])
def test_the_app_intake_replaces_a_repeated_reference_whole(app_masked, cue, reference, bye):
    assert_whole_and_same(app_masked(*said_about(cue, reference, bye)), cue, bye)


def test_repeats_within_one_text_share_one_tag():
    said = "My policy number is ABX7781234. Yes, ABX7781234. I repeat ABX7781234 and again ABX7781234."
    for name, [out] in shared(said).items():
        tag = re.search(TAG, out)
        assert tag and out == said.replace("ABX7781234", tag[0]), (name, out)


def assert_two_references(found: dict[str, list[str]]) -> None:
    for name, (first, second) in found.items():
        said = re.fullmatch(f"My policy number is ({TAG}) and my claim number is ({TAG})\\. Please cancel it\\.", first)
        assert said and said[1] != said[2], (name, first)
        assert second == f"So {said[1]} and {said[2]}, anything else on {said[2]} or {said[1]}?", (name, second)


TWO = ("My policy number is ABX7781234 and my claim number is CLM5590871. Please cancel it.",
       "So ABX7781234 and CLM5590871, anything else on CLM5590871 or ABX7781234?")


def test_two_references_each_keep_their_own_tag():
    assert_two_references(shared(*TWO))


def test_the_app_intake_keeps_two_references_apart(app_masked):
    assert_two_references(app_masked(*TWO))


def test_two_cued_references_with_the_same_digits_keep_their_own_tags():
    found = shared("My policy number is ABX7781234.", "My policy number is ABY7781234.", "So ABY7781234 or ABX7781234?")
    for name, (x, y, both) in found.items():
        x_tag, y_tag = re.search(TAG, x), re.search(TAG, y)
        assert x_tag and y_tag and x_tag[0] != y_tag[0], (name, x, y)
        assert (x, y) == (f"My policy number is {x_tag[0]}.", f"My policy number is {y_tag[0]}."), (name, x, y)
        assert both == f"So {y_tag[0]} or {x_tag[0]}?", (name, both)


def assert_other_reference(found: dict[str, list[str]]) -> None:
    for name, out in found.items():
        x_tag = re.search(TAG, out[0])
        other = re.fullmatch(BOT.format(f"({TAG})").replace("?", "\\?"), out[1])
        assert x_tag and other and other[1] != x_tag[0], (name, out)


@pytest.mark.parametrize("bye", [False, True], ids=["last", "then-bye"])
def test_another_reference_with_the_same_digits_shows_no_letters_and_gets_its_own_tag(bye):
    said = ["My policy number is ABX7781234. Please cancel it.", BOT.format("ABY7781234"), *(["Bye"] if bye else [])]
    assert_other_reference(shared(*said))


def test_the_app_intake_shows_no_letters_of_another_reference(app_masked):
    assert_other_reference(app_masked("My policy number is ABX7781234. Please cancel it.", BOT.format("ABY7781234")))


# unchanged

@pytest.mark.parametrize("number", ["7781234", "77812345"])
def test_a_digits_only_reference_keeps_one_tag(app_masked, number):
    said = (f"My policy number is {number}. Please cancel it.", BOT.format(number), f"Yes, {number}.")
    for name, out in {**shared(*said), **app_masked(*said)}.items():
        tag = re.search(TAG, out[0])
        assert tag and out == [text.replace(number, tag[0]) for text in said], (name, out)


def test_a_reference_said_before_its_cue_has_the_same_tag():
    for name, (first, second) in shared("Is that ABX7781234?", "Yes, my policy number is ABX7781234.").items():
        tag = re.search(TAG, first)
        assert tag and (first, second) == (f"Is that {tag[0]}?", f"Yes, my policy number is {tag[0]}."), (name, first, second)


def test_a_word_glued_to_a_phone_number_still_leaves_no_digits():
    for name, out in shared("My phone number is 9876543210.", "hello9876543210").items():
        assert "9876543210" not in "".join(out), (name, out)


@pytest.mark.parametrize("config", [{"allowlist": {"terms": ["ABX7781234"]}}, {"types": {"POLICY_NO": {"action": "keep"}}}],
                         ids=["allow-listed", "type-kept"])
def test_an_allowed_or_kept_reference_stays_readable(config):
    said = said_about("policy number", "ABX7781234", True)
    for name, out in shared(*said, masker=Masker(Config.from_dict(config))).items():
        assert out == said, (name, out)
