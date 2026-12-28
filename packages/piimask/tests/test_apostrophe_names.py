"""Contractions are not names, and names keep their apostrophes, typed ' or ’."""
import time

import pytest

from piimask.config import Config
from piimask.detectors.cues import CueNameDetector
from piimask.engine import Masker

CONTRACTIONS = """I'd I'm I've I'll You're You've You'll You'd We're We've We'll We'd They're They've They'll They'd
He's He'll He'd She's She'll She'd It's It'll It'd That's That'll That'd There's There'll There'd Here's What's What're
What'll Who's Who'd Who'll Where's Where'd When's Why's How's How'd Let's Isn't Aren't Wasn't Weren't Don't Doesn't
Didn't Can't Couldn't Won't Wouldn't Shouldn't Haven't Hasn't Hadn't Mustn't Ain't Could've Would've Should've Might've
I'd've Shouldn't've Y'all Everyone's Today's""".split()

CUES = ["Hi, {} ", "Hello, {} ", "Namaste, {} ", "My name is {} ", "This is {} ", "Call me {} ", "Dr {} ", "Mrs. {} ",
        "My wife {} ", "agent {} ", "mera naam {} ", "श्री {} ", "{} ji ", "Hello, Priya {} "]


def names(text):
    return [text[s.start:s.end] for s in CueNameDetector().detect(text)]


@pytest.mark.parametrize("apostrophe", ["'", "’"])
@pytest.mark.parametrize("cue", CUES)
def test_contractions_are_never_names(cue, apostrophe):
    expected = ["Priya"] if "Priya" in cue else []
    for word in CONTRACTIONS:
        word = word.replace("'", apostrophe)
        for w in (word, word.lower()):
            text = cue.format(w) + f"here. {w} fine."
            assert names(text) == expected, text


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_a_contraction_after_a_greeting_does_not_spread(apostrophe):
    text = "Hi, I'd like to book. I'd prefer Monday, I'd say.".replace("'", apostrophe)
    assert Masker(Config()).mask_text(text).masked == text


@pytest.mark.parametrize("apostrophe", ["'", "’"])
@pytest.mark.parametrize("name", ["O'Brien", "D'Souza", "D'Angelo", "Sean O'Connor"])
@pytest.mark.parametrize("cue", ["Hi, ", "My name is ", "This is ", "Dr ", "agent "])
def test_apostrophe_names_are_masked_whole(cue, name, apostrophe):
    name = name.replace("'", apostrophe)
    assert names(cue + name + ".") == [name]


def test_a_name_before_is_my_nominee_is_masked_whole():
    assert names("O’Brien is my nominee.") == ["O’Brien"]


@pytest.mark.parametrize("first,again", [("'", "’"), ("’", "'")])
def test_a_name_repeated_with_the_other_apostrophe_gets_the_same_tag(first, again):
    text = f"My name is Sean O{first}Connor. Later O{again}Connor called."
    assert Masker(Config()).mask_text(text).masked == "My name is [PERSON_1]. Later [PERSON_1] called."


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_a_possessive_name_is_still_propagated_and_keeps_its_tag(apostrophe):
    text = f"Hi, Priya{apostrophe}s phone is off. Priya will call."
    assert Masker(Config()).mask_text(text).masked == "Hi, [PERSON_1] phone is off. [PERSON_1] will call."


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_a_possessive_surname_still_pairs(apostrophe):
    assert names(f"rahul sharma{apostrophe}s file") == [f"rahul sharma{apostrophe}s"]


def test_a_name_that_is_also_a_stop_word_keeps_its_possessive():
    assert names("Hi, Will's here") == ["Will's"]


def test_a_closing_quote_is_not_part_of_a_name():
    assert names("‘Hi, Priya’ she said") == ["Priya"]


@pytest.mark.parametrize("held,said", [("'", "’"), ("’", "'")])
def test_a_name_field_masks_both_spellings_in_free_text(held, said):
    record = {"customer_name": f"Sean O{held}Connor", "note": f"o{said}connor wants a refund"}
    note = Masker(Config()).mask_record(record)["data"]["note"]
    assert "connor" not in note


@pytest.mark.parametrize("first,again", [("'", "’"), ("’", "'")])
def test_a_name_found_in_one_turn_is_masked_in_the_next_with_the_other_apostrophe(first, again):
    turns = [{"role": "user", "content": f"my name is Sean O{first}Connor"},
             {"role": "assistant", "content": f"noted, o{again}connor."}]
    out = Masker(Config()).mask_record({"messages": turns})["data"]["messages"]
    assert "connor" not in out[1]["content"]


@pytest.mark.parametrize("apostrophe", ["'", "’"])
@pytest.mark.parametrize("cue", ["I'm ", "it's ", "My name's "])
def test_a_cue_with_an_apostrophe_works_either_way(cue, apostrophe):
    assert names(cue.replace("'", apostrophe) + "Priya.") == ["Priya"]
    assert names(cue.replace("'", apostrophe) + "calling") == []


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_it_is_fine_is_not_a_name(apostrophe):
    assert names(f"it{apostrophe}s fine, I{apostrophe}m calling") == []


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_a_possessive_does_not_hide_a_name_without_a_cue(apostrophe):
    assert names(f"Rahul Sharma{apostrophe}s claim") == [f"Rahul Sharma{apostrophe}s"]


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_a_whole_apostrophe_name_repeated_is_one_mask(apostrophe):
    name = f"Sean O{apostrophe}Connor"
    assert names(f"Hi, {name}. We will see {name} on Friday.") == [name, name]


def test_a_closing_quote_does_not_make_a_name_an_apostrophe_name():
    assert sorted(names("Hi, Zorin Quelm'. Then Zorin Quelm' left.")[1:]) == ["Quelm'", "Zorin"]


BUSINESS = ["Bank", "Clinic", "Dental", "Hospital", "Pharmacy", "Hotel", "Store", "Services", "Centre"]


@pytest.mark.parametrize("owned", ["", "'s", "’s"])
@pytest.mark.parametrize("word", BUSINESS)
def test_a_business_word_never_spreads(word, owned):
    text = f"Thanks, Bright {word}{owned} front desk here. The {word.lower()} opens. {word} hours vary."
    later = f"The {word.lower()} opens. {word} hours vary."
    assert Masker(Config()).mask_text(text).masked.endswith(later)
    turns = [{"role": "assistant", "content": text}, {"role": "user", "content": later}]
    assert Masker(Config()).mask_record({"messages": turns})["data"]["messages"][1]["content"] == later
    record = {"customer_name": f"Bright {word}{owned}", "note": later}
    assert Masker(Config()).mask_record(record)["data"]["note"] == later


@pytest.mark.parametrize("apostrophe", ["'", "’"])
@pytest.mark.parametrize("cue", ["Dr ", "My wife ", "My name is "])
def test_a_possessive_ends_a_name(cue, apostrophe):
    text = f"{cue}Shah{apostrophe}s next slot is Monday. Slot times change. Shah is away."
    out = Masker(Config()).mask_text(text).masked
    assert "next slot is Monday. Slot times change." in out and "Shah" not in out


def turns(*said):
    """The masked turns of a call."""
    record = {"messages": [{"role": "user", "content": s} for s in said]}
    return [t["content"] for t in Masker(Config()).mask_record(record)["data"]["messages"]]


@pytest.mark.parametrize("apostrophe", ["'", "’"])
@pytest.mark.parametrize("role", ["assistant", "hygienist", "patient", "secretary", "kid", "baby", "neighbour"])
def test_a_person_named_after_a_possessive_is_still_masked(role, apostrophe):
    first, then = turns(f"Hi, this is Dr Shah{apostrophe}s {role} Emma.", "One moment. Emma is next.")
    assert "Shah" not in first and "Emma" not in first and role in first
    assert "Emma" not in then


def test_a_listed_lower_case_name_after_a_possessive_is_masked():
    first, then = turns("this is dr shah's assistant priya", "one moment priya is next")
    assert "priya" not in first and "assistant" in first and "priya" not in then


@pytest.mark.parametrize("apostrophe", ["'", "’"])
@pytest.mark.parametrize("first,word", [("Hey, Mom{a}s birthday is Friday.", "mom"), ("Hi, Doctor{a}s note please.", "doctor"),
                                        ("Hi, Delivery{a}s late.", "delivery"), ("This is Bright Smile{a}s front desk.", "smile")])
def test_a_short_form_nothing_says_is_a_name_spreads_only_as_written(first, word, apostrophe):
    later = f"What does your {word} like? The {word} is here."
    opening = first.format(a=apostrophe)
    assert turns(opening, later)[1] == later
    assert turns(f"{opening} {later}")[0].endswith(later)


@pytest.mark.parametrize("cue", ["Dr ", "My name is "])
def test_a_short_form_introduced_as_a_name_spreads_in_any_case(cue):
    assert "quelm" not in turns(f"{cue}Quelm's file is open.", "is quelm there?")[1]


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_one_person_keeps_one_placeholder_with_any_ending(apostrophe):
    names_ = ["Priya", "Priya's", "Priya'd", "Priya'll"]
    text = " ".join(f"Hi, {n.replace(chr(39), apostrophe)}." for n in names_)
    assert Masker(Config()).mask_text(text).masked == " ".join(["Hi, [PERSON_1]."] * 4)


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_a_run_of_endings_takes_linear_time(apostrophe):
    text = "Hi, Priya" + f"{apostrophe}s" * 6_000 + "x"         # the endings never reach the end of the word
    start = time.perf_counter()
    Masker(Config()).mask_text(text)
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize("name", ["August", "Kar", "More", "Agra"])
def test_a_possessive_surname_that_is_also_a_word_is_masked(name):
    assert names(f"Dr {name}'s patient is in.") == [f"{name}'s"]


@pytest.mark.parametrize("ending", ["'d", "'ll"])
@pytest.mark.parametrize("name", ["April", "August", "Will", "Kar", "More"])
def test_a_surname_that_is_also_a_word_takes_any_ending(name, ending):
    first, then = turns(f"Dr {name}{ending} Emma.", "One moment. Emma is next.")
    assert name not in first and "Emma" not in first and "Emma" not in then


def test_a_name_that_is_an_ordinary_word_is_masked_after_a_possessive():
    assert "hope" not in turns("shri priya's baby hope.", "one moment.")[0]


@pytest.mark.parametrize("apostrophe", ["'", "’"])
@pytest.mark.parametrize("name", ["jessica", "quelm", "o'brien"])
def test_a_lower_case_name_after_a_possessive_is_masked_later_with_a_capital(name, apostrophe):
    name = name.replace("'", apostrophe)
    later = name[0].upper() + name[1:]
    intro = f"hi this is dr shah{apostrophe}s assistant {name}"
    assert later not in turns(intro, "One moment.", f"I see {later} is next.")[2]
    assert later not in Masker(Config()).mask_text(f"{intro}. One moment. {later} is next.").masked


def test_an_unlisted_name_stays_readable_in_lower_case_only():
    first, then = turns("dr shah's assistant quelm", "one moment quelm is next")
    assert "quelm" in first and "quelm" in then


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_a_common_english_first_name_counts_as_listed_after_a_possessive(apostrophe):
    first, then = turns(f"dr shah{apostrophe}s assistant jessica", "one moment jessica is next")
    assert "jessica" not in first and "jessica" not in then


@pytest.mark.parametrize("word", ["assistant", "nurse", "hygienist", "patient", "secretary", "kid", "sister", "son"])
def test_a_role_word_after_a_possessive_is_never_a_name(word):
    later = f"{word.title()} is next."
    assert turns(f"dr shah's new {word}", "Okay.", later)[2] == later


@pytest.mark.parametrize("word", ["next", "slot", "lunch", "order", "report", "prescription"])
def test_an_ordinary_word_after_a_possessive_stays_readable(word):
    later = f"{word.title()} one."
    assert turns("dr shah's next slot is monday", later)[1] == later


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_office_is_a_business_word(apostrophe):
    later = "The office opens. Office hours vary."
    assert turns(f"This is Dr Shah{apostrophe}s Office speaking.", later)[1] == later


@pytest.mark.parametrize("first,name", [("my wife grace’s appointment is at 3", "Grace"), ("my wife lily’s appointment is at 3", "Lily"),
                                        ("my wife sunny’s appointment is at 3", "Sunny"), ("agent grace’s neighbour", "Grace"),
                                        ("mera naam zoltan’s hai", "Zoltan")])
def test_a_lower_case_possessive_name_is_masked_later_with_only_a_capital(first, name):
    assert name not in turns(first, "One moment.", f"I see {name} is booked.")[2]


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_what_is_booked_after_a_possessive_stays_readable(apostrophe):
    later = "Teeth Whitening is available."
    assert turns(f"dr shah{apostrophe}s teeth whitening", later)[1] == later


@pytest.mark.parametrize("first,second", [("'", "'"), ("’", "’"), ("'", "’"), ("’", "'")])
@pytest.mark.parametrize("name", ["zoltan", "penny", "frank", "mark", "o'brien", "quelm"])
def test_a_skipped_name_with_its_own_ending_is_remembered_without_it(name, first, second):
    name = name.replace("'", second)
    later = name[0].upper() + name[1:]
    intro = f"hi this is dr shah{first}s patient {name}{second}s mother"
    assert later not in turns(intro, "One moment.", f"I see {later} is booked.")[2]
    assert later not in Masker(Config()).mask_text(f"{intro}. I see {later} is booked.").masked
