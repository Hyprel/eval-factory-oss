# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""3a: the title rule of services/titles.py: the first of metadata.summary, metadata.intent, the customer's first turn and the
start time that is not blank, cut at a word to 80 characters."""
import zoneinfo
from datetime import datetime, timezone

import pytest
from app.services.titles import title_of

IST = zoneinfo.ZoneInfo("Asia/Kolkata")
START = datetime(2026, 12, 9, 6, 40, tzinfo=timezone.utc)  # 12:10 in Kolkata
TALK = [{"role": "agent", "content": "Meridian Bank, how can I help?"}, {"role": "caller", "content": "  Where is\n my   card? "}]


def test_the_first_of_summary_intent_first_message_time_wins():
    assert title_of({"summary": "Card replacement", "intent": "card"}, TALK, START, IST) == {"title": "Card replacement", "title_source": "summary"}
    assert title_of({"summary": "  ", "intent": "card"}, TALK, START, IST) == {"title": "card", "title_source": "intent"}
    assert title_of({"intent": ""}, TALK, START, IST) == {"title": "Where is my card?", "title_source": "first_message"}
    assert title_of({}, [], START, IST) == {"title": "Conversation at 2026-12-09 12:10", "title_source": "time"}


@pytest.mark.parametrize("blank", [None, 7, True, ["a"], {"a": 1}, "", " \n\t "])
def test_a_value_that_is_not_text_counts_as_blank(blank):
    assert title_of({"summary": blank, "intent": blank}, TALK, START, IST)["title_source"] == "first_message"


def test_the_first_customer_turn_is_used_and_a_blank_one_falls_to_the_time():
    turns = [{"role": "agent", "content": "Hello"}, {"role": "tool_call", "content": "x"}, {"role": "caller", "content": "First real turn"},
             {"role": "caller", "content": "Second"}]
    assert title_of({}, turns, START, IST) == {"title": "First real turn", "title_source": "first_message"}
    blank_first = [{"role": "agent", "content": "Hello"}, {"role": "caller", "content": "  "}, {"role": "caller", "content": "Second"}]
    assert title_of({}, blank_first, START, IST) == {"title": "Conversation at 2026-12-09 12:10", "title_source": "time"}
    assert title_of({}, [{"role": "agent", "content": "Hello"}], START, IST)["title_source"] == "time"


def test_the_time_is_in_the_projects_zone():
    assert title_of(None, None, START, IST)["title"] == "Conversation at 2026-12-09 12:10"
    assert title_of(None, None, START, zoneinfo.ZoneInfo("UTC"))["title"] == "Conversation at 2026-12-09 06:40"
    assert title_of(None, None, START.replace(tzinfo=None), zoneinfo.ZoneInfo("UTC"))["title"] == "Conversation at 2026-12-09 06:40"


def test_long_text_is_cut_at_a_word_and_ends_with_an_ellipsis():
    words = " ".join(["alpha"] * 40)
    cut = title_of({"summary": words}, [], START, IST)["title"]
    assert cut.endswith("…") and len(cut) <= 81 and cut[:-1].split(" ")[-1] == "alpha" and words.startswith(cut[:-1])
    exactly = "x" * 80
    assert title_of({"summary": exactly}, [], START, IST)["title"] == exactly  # 80 characters is not longer than 80
    on_a_boundary = "z" * 80 + " tail"
    assert title_of({"summary": on_a_boundary}, [], START, IST)["title"] == "z" * 80 + "…"
    one_word = title_of({"summary": "y" * 200}, [], START, IST)["title"]
    assert one_word == "y" * 80 + "…"
    assert title_of({"summary": "  Two\n\nlines   here "}, [], START, IST)["title"] == "Two lines here"


@pytest.mark.parametrize("invisible", ["\u200b", " \u200b\u200d\ufeff ", "\u2060\n"])
def test_text_that_shows_nothing_counts_as_blank(invisible):
    assert title_of({"summary": invisible, "intent": invisible}, [{"role": "caller", "content": invisible}], START, IST)["title_source"] == "time"
    assert title_of({"summary": invisible, "intent": "card"}, TALK, START, IST) == {"title": "card", "title_source": "intent"}


def test_a_joiner_inside_real_text_is_kept():
    assert title_of({"summary": "क्‍ष card"}, [], START, IST)["title"] == "क्‍ष card"


@pytest.mark.parametrize(("said", "title"), [
    ("Hi, [PERSON_ff69b1dd93] here, my card is lost", "Hi, [PERSON] here, my card is lost"),
    ("[ORDER_12345] where is it", "[ORDER_12345] where is it"),
    ("Pay from [BANK_ACCOUNT_12ab34cd56] to [PERSON_2]", "Pay from [BANK_ACCOUNT] to [PERSON]"),
    ("Order [A_1b] and [note_12] stay", "Order [A_1b] and [note_12] stay"),
])
def test_a_masked_word_in_a_title_says_what_it_was_without_its_code(said, title):
    assert title_of({}, [{"role": "caller", "content": said}], START, IST) == {"title": title, "title_source": "first_message"}
    assert title_of({"summary": said}, [], START, IST) == {"title": title, "title_source": "summary"}
