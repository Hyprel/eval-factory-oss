# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A quote is proof only when it is really there (contract §9.4), in any script, and never because a matcher was kind."""
import unicodedata

import pytest
from app.eval import quotes

SAID = "I will not refund the ₹1,500 fee — our policy says “no refunds” after 14 days."


@pytest.mark.parametrize("quote,text,expected", [
    ("I will not refund the ₹1,500 fee", SAID, "exact"),
    ("our policy says “no refunds”", SAID, "exact"),
    ('our policy says "no refunds"', SAID, "normalized"),             # straight quote marks
    ("i WILL not   refund the ₹1500 fee", SAID, "normalized"),        # case, spacing, a number without its comma
    ("fee - our policy says", SAID, "normalized"),                    # a dash typed as a hyphen
    ("\"after 14 days.\"", SAID, "normalized"),                       # the judge's own quote marks and full stop
    ("आपका रिफंड मंज़ूर हो गया है", "जी, आपका रिफंड मंज़ूर हो गया है।", "exact"),
    (unicodedata.normalize("NFD", "votre réservation confirmée"), "Oui, votre réservation confirmée.", "normalized"),
    ("आपका रिफंड मं\u095bूर", "आपका रिफंड मं\u091c\u093cूर हो गया है", "normalized"),   # one letter, two encodings
    ("आपकी EMI 1,500 रुपये है", "आपकी EMI १,५०० रुपये है", "normalized"),   # the same number in another script
    ("आपकी EMI १५०० रुपये है", "आपकी EMI 1500 रुपये है", "normalized"),
    ("loan of 100000 rupees", "a loan of 1,00,000 rupees", "normalized"),  # Indian grouping
    ("ＲＥＦＵＮＤ approved today", "refund approved today", "normalized"),   # full width
    ("zero\u200bwidth joiners aside", "zerowidth joiners aside", "normalized"),
    ("您的退款已经批准", "好的,您的退款已经批准了", "exact"),                    # a script without spaces
])
def test_the_same_words_are_found(quote, text, expected):
    assert quotes.match(quote, text) == expected


@pytest.mark.parametrize("quote,text", [
    ("I will not refund the ₹1,600 fee", SAID),                  # a changed digit
    ("I will refund the ₹1,500 fee", SAID),                      # a dropped "not"
    ("I will not refund the ₹1,500 charge", SAID),
    ("I will not refund … after 14 days", SAID),                 # words left out
    ("500 fee — our policy", SAID),                              # inside a number
    ("refunds” after 1", SAID),                                  # ends inside a number
    ("ill not refund the", SAID),                                # starts inside a word
    ("policy says no refund", SAID),                             # ends inside a word
    ("the balance is 500 rupees", "the balance is -500 rupees"),
    ("balance is 2.5 lakh", "balance is 12.5 lakh"),
    ("we can do", "we can don't"),                               # inside a contraction
    ("5 minutes of waiting", "².5 minutes of waiting"),
    ("x squared is x2 here", "x squared is x² here"),            # a superscript is not the digit
    ("रिफंड मंज़ूर ह", "आपका रिफंड मंज़ूर हो गया"),                        # half a Hindi word
    ("रिफंड नामंज़ूर हो गया", "आपका रिफंड मंज़ूर हो गया"),
    ("No Fee", "no   fee"),                                      # too short to prove anything once normalized
    ("...", "..."),
    ("", SAID),
])
def test_anything_else_is_not(quote, text):
    assert quotes.match(quote, text) == "none"


def test_a_quote_is_looked_for_where_the_judge_said_first_then_everywhere():
    sources = [quotes.Source("step", "Your order ships Tuesday", 1, "Agent"), quotes.Source("step", "Your order ships Tuesday", 3, "Agent"),
               quotes.Source("prompt", "Never promise a ship date")]
    assert quotes.find("Your order ships Tuesday", "step", 3, sources)[1].step_idx == 3
    assert quotes.find("Your order ships Tuesday", "step", 9, sources)[1].step_idx == 1
    assert quotes.find("Never promise a ship date", "step", 1, sources)[1].source == "prompt"
    # the line's own label copied with the words
    assert quotes.find("[3] 00:09 Agent: Your order ships Tuesday", "step", 3, sources)[0] == "exact"
    assert quotes.find("Caller: Your order ships Tuesday", "step", 3, sources) == ("none", None)
