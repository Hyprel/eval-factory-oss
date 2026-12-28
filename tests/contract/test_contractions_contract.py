# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract: an English contraction is never a PERSON, and a name with an apostrophe is masked whole,
with ' and with ’. Offsets and unmasked text stay those of the original. Every name is made up."""
import os
import re
import time

import pytest

# Importing the app checks these are set. Nothing here connects, and under tests/conftest.py they already are.
os.environ.setdefault("CLICKHOUSE_URL", "http://127.0.0.1:8123/unused_test")
from app import intake_mask  # noqa: E402
from app.config import settings  # noqa: E402
from piimask import Config, Masker  # noqa: E402
from piimask.detectors.cues import CueNameDetector  # noqa: E402

APOSTROPHES = {"straight": "'", "curly": "’"}

CONTRACTIONS = (
    # pronouns
    "I'd I'm I've I'll you'd you're you've you'll he'd he's he'll she'd she's she'll it'd it's it'll "
    "we'd we're we've we'll they'd they're they've they'll "
    # that, there, here, question words, let's
    "that's that'd that'll there's there'd there'll there're here's what's what'd what'll what're what've "
    "who's who'd who'll who're who've where's where'd where'll where're how's how'd how'll how're "
    "when's when'd when'll let's "
    # negations
    "don't doesn't didn't can't couldn't won't wouldn't shouldn't isn't aren't wasn't weren't "
    "haven't hasn't hadn't mustn't needn't mightn't shan't ain't"
).split()

# {w} is where the contraction goes. No other word here is a name.
CUES = (
    # greeting
    "Hello, {w}", "Hi, {w}", "Hi {w}", "Hey {w}", "Dear {w}", "Thanks, {w}", "Thank you, {w}", "Namaste, {w}", "Welcome, {w}",
    # self
    "My name is {w}", "My name's {w}", "Myself {w}", "Call me {w}", "This is {w}", "I am {w}", "I'm {w}", "It is {w}",
    "I am speaking with {w}", "I was talking to {w}", "Calling on behalf of {w}", "Please ask for {w}", "Connect me to {w}",
    # title, role
    "Dr {w}", "Mr. {w}", "Mrs {w}", "Shri {w}", "Prof {w}", "agent {w}", "advisor {w}", "manager {w}", "doctor {w}",
    # relation
    "My wife {w}", "My husband, {w}", "My nominee is {w}", "My friend named {w}", "my brother called {w}",
    # Hindi and Hinglish
    "mera naam {w}", "Namaste, mera naam hai {w}", "main {w} bol rahi hoon,", "श्री {w}", "नमस्ते, {w}", "मेरा नाम {w}",
    "mere pati ka naam {w}", "Beta {w}", "Haan {w} ji,",
)

TAG = re.compile(r"\[[A-Z_]+_(?:\d+|[0-9a-f]{10})\]")
SURNAME_PIECE = re.compile("brien|souza|connor|angelo", re.I)


def cases(word: str) -> list[str]:
    """i'd, I'd, I'D and i'D for one contraction."""
    low = word.lower()
    return list(dict.fromkeys((low, low[0].upper() + low[1:], low.upper(), low[:-1] + low[-1].upper())))


def cue_spans(text: str) -> list[str]:
    spans = CueNameDetector().detect(text)
    return [text[s.start:s.end] for s in spans if s.type == "PERSON"]


@pytest.fixture(scope="module")
def masker() -> Masker:
    return Masker(Config())


def shape(masked: str) -> str:
    """Every tag as "@", so the rest of the text can be compared byte for byte."""
    return TAG.sub("@", masked)


@pytest.fixture
def app_mask(monkeypatch):
    """The app's own masking of a conversation, `intake_mask.mask_turns`, with the rules detectors. The one stand-in is
    the project's saved policy (there is none), so no database is needed."""
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_config", "")
    monkeypatch.setattr(settings, "piimask_tag_key", "made-up-test-tag-key")
    monkeypatch.setenv("PIIMASK_TAG_KEY", "made-up-test-tag-key")
    monkeypatch.setattr(intake_mask, "_stored", lambda project_id: ({}, 0))
    monkeypatch.setattr(intake_mask, "_maskers", {})

    def mask(*texts: str) -> list[str]:
        turns = [{"role": "agent" if i % 2 == 0 else "user", "text": t} for i, t in enumerate(texts)]
        out = intake_mask.mask_turns(1, turns)
        assert [t["role"] for t in out] == [t["role"] for t in turns]
        return [t["text"] for t in out]

    return mask


# 1. contractions are never a PERSON


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("contraction", CONTRACTIONS)
def test_a_contraction_after_any_cue_is_not_a_person(contraction, style):
    wrong = {}
    for word in cases(contraction.replace("'", APOSTROPHES[style])):
        for cue in CUES:
            text = cue.format(w=word) + " like to book."
            if found := cue_spans(text):
                wrong[text] = found
    assert not wrong, f"{len(wrong)} texts, e.g. {list(wrong.items())[:5]}"


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("contraction", CONTRACTIONS)
def test_the_masker_leaves_a_contraction_readable(masker, contraction, style):
    word = contraction.replace("'", APOSTROPHES[style])
    word = word[0].upper() + word[1:]
    wrong = {}
    for cue in CUES:
        text = cue.format(w=word) + f" like to book. {word} like to pay."
        if (masked := masker.mask_text(text).masked) != text:
            wrong[text] = masked
    assert not wrong, f"{len(wrong)} texts, e.g. {list(wrong.items())[:5]}"


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("cue", ["Hello, ", "Hi, ", "My name is ", "Dr. ", "agent ", "My wife ", "mera naam "])
def test_a_contraction_after_a_name_is_not_part_of_it(masker, cue, style):
    wrong = {}
    for contraction in CONTRACTIONS:
        for word in cases(contraction.replace("'", APOSTROPHES[style])):
            text = f"{cue}Priya {word} late."
            spans, masked = cue_spans(text), masker.mask_text(text).masked
            if set(spans) != {"Priya"} or shape(masked) != f"{cue}@ {word} late.":
                wrong[text] = (spans, masked)
    assert not wrong, f"{len(wrong)} texts, e.g. {list(wrong.items())[:5]}"


# 2. no spreading

SPREAD = ("Hi, I'd like it. I'd pay. I'd go.", "Hello, Don't wait. I don't mind. Don't call.",
          "This is What's left. what's next? What's done?")


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("text", SPREAD)
def test_nothing_spreads_from_a_contraction(masker, app_mask, text, style):
    text = text.replace("'", APOSTROPHES[style])
    assert cue_spans(text) == []
    assert masker.mask_text(text).masked == text
    assert app_mask(text, "I'd like that too.", "I’d say so.") == [text, "I'd like that too.", "I’d say so."]


# 3. names with an apostrophe are masked whole

NAMES = ("O'Brien", "D'Souza", "O'Connor", "D'Angelo", "Sean O'Connor", "Priya D'Souza")
NAME_CUES = (
    "Hi, {n}.", "Hello, {n}, welcome.", "My name is {n}.", "This is {n}.", "I am {n}.", "Dr. {n} will see you.",
    "Please hold for agent {n}.", "My wife {n} will come.", "Namaste, mera naam {n} hai.", "main {n} bol rahi hoon.",
    "श्री {n} से बात करनी है।",
)


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("cue", NAME_CUES)
@pytest.mark.parametrize("name", NAMES)
def test_an_apostrophe_name_is_masked_whole(masker, name, cue, style):
    name = name.replace("'", APOSTROPHES[style])
    text = cue.format(n=name)
    spans = CueNameDetector().detect(text)
    start = text.index(name)
    assert (start, start + len(name)) in {(s.start, s.end) for s in spans}, cue_spans(text)
    assert all(start <= s.start and s.end <= start + len(name) for s in spans), cue_spans(text)
    masked = masker.mask_text(text).masked
    assert shape(masked) == cue.format(n="@")
    assert not SURNAME_PIECE.search(masked)


@pytest.mark.parametrize("second", APOSTROPHES)
@pytest.mark.parametrize("first", APOSTROPHES)
@pytest.mark.parametrize("name", NAMES)
def test_an_apostrophe_name_is_masked_again_with_either_apostrophe(masker, app_mask, name, first, second):
    a, b = name.replace("'", APOSTROPHES[first]), name.replace("'", APOSTROPHES[second])
    text = f"Hi, {a}. Your slot is ready. We will see {b} on Friday."
    expected = "Hi, @. Your slot is ready. We will see @ on Friday."
    assert set(cue_spans(text)) == {a, b}
    assert shape(masker.mask_text(text).masked) == expected
    turns = app_mask(f"Hi, {a}.", "Yes, speaking.", f"We will see {b} on Friday.")
    assert [shape(t) for t in turns] == ["Hi, @.", "Yes, speaking.", "We will see @ on Friday."]


@pytest.mark.parametrize("second", APOSTROPHES)
@pytest.mark.parametrize("first", APOSTROPHES)
def test_the_surname_alone_is_masked_after_the_full_name(masker, app_mask, first, second):
    full, surname = f"Sean O{APOSTROPHES[first]}Connor", f"O{APOSTROPHES[second]}Connor"
    text = f"My name is {full}. Please note {surname} is waiting."
    assert shape(masker.mask_text(text).masked) == "My name is @. Please note @ is waiting."
    turns = app_mask(f"My name is {full}.", f"Please note {surname} is waiting.")
    assert [shape(t) for t in turns] == ["My name is @.", "Please note @ is waiting."]


@pytest.mark.parametrize("second", APOSTROPHES)
@pytest.mark.parametrize("first", APOSTROPHES)
def test_a_name_in_a_record_field_is_masked_in_the_text(masker, first, second):
    record = {"customer_name": f"Sean O{APOSTROPHES[first]}Connor",
              "note": f"Sean O{APOSTROPHES[second]}Connor called. O{APOSTROPHES[second]}Connor agreed."}
    data = masker.mask_record(record)["data"]
    assert shape(data["customer_name"]) == "@"
    assert not SURNAME_PIECE.search(data["note"]), data["note"]
    assert shape(data["note"]).endswith(" called. @ agreed.") or shape(data["note"]).endswith(" called. O" + APOSTROPHES[second] + "@ agreed.")


# 4. plain names are as before


@pytest.mark.parametrize("text,names,expected", [
    ("Hi, Rahul", ["Rahul"], "Hi, @"),
    ("Hello, Priya Sharma", ["Priya Sharma"], "Hello, @"),
    ("My name is Will", [], "My name is Will"),
])
def test_plain_names_are_as_before(masker, text, names, expected):
    assert cue_spans(text) == names
    assert shape(masker.mask_text(text).masked) == expected


@pytest.mark.parametrize("style", APOSTROPHES)
def test_a_possessive_after_a_greeting_still_masks_the_name(masker, style):
    a = APOSTROPHES[style]
    assert shape(masker.mask_text(f"Hi, Rahul{a}s here").masked) in (f"Hi, @{a}s here", "Hi, @ here")


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("text,expected", [
    ("Rahul Sharma's claim is open.", "@'s claim is open."),
    ("The file says Priya Sharma's slot is free.", "The file says @'s slot is free."),
    ("राकेश शर्मा's slot", "@'s slot"),
])
def test_a_possessive_does_not_hide_a_known_name_pair(masker, app_mask, text, expected, style):
    """No cue: the given name and surname pair is all that masks these. The possessive may go into the tag."""
    a = APOSTROPHES[style]
    text, expected = text.replace("'", a), expected.replace("'", a)
    allowed = (expected, expected.replace(f"@{a}s", "@"))
    assert shape(masker.mask_text(text).masked) in allowed
    assert shape(app_mask(text)[0]) in allowed


# a cue that itself holds an apostrophe works the same with either


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("text,name", [
    ("I'm Priya.", "Priya"),
    ("Hi, I'm Priya Sharma.", "Priya Sharma"),
    ("i'm Priya, calling about my bill.", "Priya"),
    ("I'm O'Brien.", "O'Brien"),
    ("it's Rahul", "Rahul"),
    ("Yes, It's Rahul here.", "Rahul"),
    ("My name's Priya", "Priya"),
    ("my name's priya", "priya"),
    ("My name's Sean O'Connor.", "Sean O'Connor"),
    ("My wife's name is Priya.", "Priya"),
    ("My husband's name is Rahul.", "Rahul"),
])
def test_a_cue_with_an_apostrophe_masks_the_name(masker, app_mask, text, name, style):
    text, name = text.replace("'", APOSTROPHES[style]), name.replace("'", APOSTROPHES[style])
    expected = text.replace(name, "@")
    assert set(cue_spans(text)) == {name}
    assert shape(masker.mask_text(text).masked) == expected
    assert shape(app_mask(text)[0]) == expected


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("text", [
    "I'm calling about my bill", "it's fine", "It's Monday", "I'm late", "it's not working", "My name's not on the list.",
])
def test_a_cue_with_an_apostrophe_and_no_name_masks_nothing(masker, app_mask, text, style):
    text = text.replace("'", APOSTROPHES[style])
    assert cue_spans(text) == []
    assert masker.mask_text(text).masked == text
    assert app_mask(text) == [text]


# 5. a name, then a contraction


@pytest.mark.parametrize("style", APOSTROPHES)
def test_a_name_then_im_late(masker, app_mask, style):
    text = f"Hello, Priya I{APOSTROPHES[style]}m late"
    assert cue_spans(text) == ["Priya"]
    assert shape(masker.mask_text(text).masked) == f"Hello, @ I{APOSTROPHES[style]}m late"
    assert [shape(t) for t in app_mask(text)] == [f"Hello, @ I{APOSTROPHES[style]}m late"]


# 6. offsets and untouched text


def test_offsets_are_into_the_original_text(masker):
    text = "“Don’t worry” 🙂 — नमस्ते… Hi, O’Brien,  I’d say it’s fine.\r\n\tMy name is Sean O'Connor; we’ll call ‘soon’."
    expected = [(text.index(n), text.index(n) + len(n)) for n in ("O’Brien", "Sean O'Connor")]
    assert sorted({(s.start, s.end) for s in CueNameDetector().detect(text)}) == expected
    result = masker.mask_text(text)
    assert [(e.start, e.end) for e in result.entities] == expected
    rebuilt, cursor = "", 0
    for e in result.entities:
        assert result.masked[e.masked_start:e.masked_end] == e.tag
        rebuilt += text[cursor:e.start] + e.tag
        cursor = e.end
    assert result.masked == rebuilt + text[cursor:]


# 7. Hindi and Hinglish, as measured on 17f21136


@pytest.mark.parametrize("text,spans,expected", [
    ("नमस्ते, मेरा नाम प्रिया है, मुझे अपॉइंटमेंट बुक करना है।", [(17, 23)], "नमस्ते, मेरा नाम @ है, मुझे अपॉइंटमेंट बुक करना है।"),
    ("Namaste, mera naam Rahul Sharma hai aur mujhe cleaning book karni hai.", [(19, 31)],
     "Namaste, mera naam @ hai aur mujhe cleaning book karni hai."),
    ("Haan ji, main Priya bol rahi hoon, kal ka slot mil sakta hai?", [(14, 19)],
     "Haan ji, main @ bol rahi hoon, kal ka slot mil sakta hai?"),
    ("Mere pati ka naam Suresh hai, unka appointment Friday ko rakhiye.", [(18, 24)],
     "Mere pati ka naam @ hai, unka appointment Friday ko rakhiye."),
    ("श्री राकेश शर्मा जी से बात करनी है।", [(5, 16), (11, 16)], "श्री @ जी से बात करनी है।"),
    ("Arre Kavita ji, aapka booking confirm ho gaya hai.", [(5, 11)], "Arre @ ji, aapka booking confirm ho gaya hai."),
    ("Hi, mujhe kal aana hai, koi slot khali hai kya?", [], "Hi, mujhe kal aana hai, koi slot khali hai kya?"),
])
def test_hindi_and_hinglish_are_as_before(masker, text, spans, expected):
    assert [(s.start, s.end) for s in CueNameDetector().detect(text)] == spans
    assert shape(masker.mask_text(text).masked) == expected


# 8. one whole conversation through the app's masking

CONVERSATION = (
    ("Hello, thank you for calling the dental clinic. How can I help?", None),
    ("Hi, I'd like to book a cleaning for next week.", None),
    ("Sure, I'd be happy to help. What's your name?", None),
    ("My name is Sean O’Connor.", "My name is @."),
    ("Thanks, O'Connor. We've got Tuesday or Thursday, which one don't you mind?", "Thanks, @. We've got Tuesday or Thursday, which one don't you mind?"),
    ("I’d take Thursday. I can’t do mornings, and I’m not free Tuesday.", None),
    ("That's fine. Dr. D'Souza will see you, she's in after lunch.", "That's fine. Dr. @ will see you, she's in after lunch."),
    ("Great. It’s my first visit, so I'd like to know the cost.", None),
    ("Hi, I'd check that for you. You'll pay at the desk, and O’Connor is on our list now.",
     "Hi, I'd check that for you. You'll pay at the desk, and @ is on our list now."),
    ("Thanks, that’s all. I'd better go. D’Souza, right?", "Thanks, that’s all. I'd better go. @, right?"),
)


def test_a_whole_booking_conversation(app_mask):
    masked = app_mask(*(said for said, _ in CONVERSATION))
    assert [shape(t) for t in masked] == [expected or said for said, expected in CONVERSATION]
    assert not SURNAME_PIECE.search(" ".join(masked))


# 10. a business word never spreads by itself

BUSINESS_WORDS = ("Bank Clinic Dental Hospital Pharmacy Hotel Store Shop School Salon Restaurant Company Insurance Services "
                  "Support Group Center Centre").split()


def later(word: str) -> str:
    # no "shop." before a capital: the address detector reads that as an address, a different matter
    return f"Is the {word.lower()} open today? {word} hours are long, so we like the {word.lower()}"


def either_side(expected: str) -> tuple[str, str]:
    """A possessive right after a tag may be inside the mask or outside it."""
    return expected, expected.replace("@'s", "@").replace("@’s", "@")


# (first mention, how main masks it, the business words said again later)
INTRODUCTIONS = (
    ("Thanks, Bright Clinic's front desk here.", "Thanks, @'s front desk here.", ("Clinic",)),
    ("Welcome, Bright Clinic's front desk.", "Welcome, @'s front desk.", ("Clinic",)),
    ("Thank you, Meridian Bank's support line.", "Thank you, @'s support line.", ("Bank", "Support")),
    ("Meridian Bank's support line.", "Meridian Bank's support line.", ("Bank", "Support")),
    ("Smile Dental's booking line.", "Smile Dental's booking line.", ("Dental",)),
    ("Thanks for calling Bright Smile Dental.", "Thanks for calling Bright Smile Dental.", ("Dental",)),
    ("Hi, Bright Clinic here.", "Hi, @ here.", ("Clinic",)),
    ("This is Bright Dental Clinic.", "This is @.", ("Dental", "Clinic")),
    *((f"This is Meridian {w}.", f"This is @ {w}." if w in ("Insurance", "Support") else "This is @.", (w,))
      for w in BUSINESS_WORDS),
)


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("intro,masked_intro,words", INTRODUCTIONS)
def test_a_business_word_does_not_spread(masker, intro, masked_intro, words, style):
    a = APOSTROPHES[style]
    intro, masked_intro = intro.replace("'", a), masked_intro.replace("'", a)
    rest = " ".join(later(w) for w in words)
    text = f"{intro} {rest}"
    assert [text[s.start:s.end] for s in CueNameDetector().detect(text) if s.end > len(intro)] == []
    assert shape(masker.mask_text(text).masked) in [f"{first} {rest}" for first in either_side(masked_intro)]


# 11. a possessive ends a name


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("text,names,expected", [
    ("Dr Shah's next slot is Monday. Shah will confirm.", ["Shah"], "Dr @'s next slot is Monday. @ will confirm."),
    ("Dr Mehta's next slot is free. Mehta will confirm.", ["Mehta"], "Dr @'s next slot is free. @ will confirm."),
    ("Hi, Rahul's next visit is Monday.", ["Rahul"], "Hi, @'s next visit is Monday."),
    ("My wife Priya's next appointment is Monday.", ["Priya"], "My wife @'s next appointment is Monday."),
    ("agent Sean O'Connor's desk is closed.", ["Sean O'Connor"], "agent @'s desk is closed."),
    ("Dr D'Souza's next slot is Monday.", ["D'Souza"], "Dr @'s next slot is Monday."),
])
def test_a_possessive_ends_a_name(masker, text, names, expected, style):
    a = APOSTROPHES[style]
    text, expected = text.replace("'", a), expected.replace("'", a)
    names = [n.replace("'", a) for n in names]
    found = cue_spans(text)
    assert {f.removesuffix(f"{a}s") for f in found} == set(names), found
    assert shape(masker.mask_text(text).masked) in either_side(expected)


@pytest.mark.parametrize("text,expected", [
    ("My name is Rahul Mehta. Mehta will pay.", "My name is @. @ will pay."),
    ("This is Priya Shah. Shah is here.", "This is @. @ is here."),
    ("Dr Shah will see you. Shah is in at nine.", "Dr @ will see you. @ is in at nine."),
])
def test_a_surname_said_again_alone_is_still_masked(masker, app_mask, text, expected):
    assert shape(masker.mask_text(text).masked) == expected
    assert shape(app_mask(text)[0]) == expected


# one whole call to a dental clinic


@pytest.mark.parametrize("style", APOSTROPHES)
def test_a_whole_call_to_a_dental_clinic(app_mask, style):
    a = APOSTROPHES[style]
    call = (  # (said, masked)
        ("Thanks, Bright Clinic's front desk here, this is Priya. Clinic hours are long today.",
         "Thanks, @'s front desk here, this is @. Clinic hours are long today."),
        ("Hi, I'd like to book a cleaning for next week.", None),
        ("Sure, I'd be happy to help. What's your name?", None),
        ("My name is Rahul Mehta. Is Dr Shah's next slot free?", "My name is @. Is Dr @'s next slot free?"),
        ("Dr Shah's next slot is Monday. The clinic opens at nine.", "Dr @'s next slot is Monday. The clinic opens at nine."),
        ("Good, the clinic is close to my home. Is clinic parking free?", None),
        ("Yes, the clinic has parking. Clinic hours are nine to five.", None),
        ("Then I'll take the next slot. Don't cancel it.", None),
        ("Done, Mehta. Shah will see you at the clinic. Priya here if you need the front desk.",
         "Done, @. @ will see you at the clinic. @ here if you need the front desk."),
    )
    said = [s.replace("'", a) for s, _ in call]
    masked = [shape(t) for t in app_mask(*said)]
    for (original, expected), got in zip(call, masked):
        assert got in either_side((expected or original).replace("'", a))


# 11, corrected: a possessive ends one name, but a person named within the old three-word reach is still masked

# (first turn, with {name}; how it reads masked). The role word sits between the two people.
SECOND_PERSON = (
    ("Hi, this is Dr Shah's assistant {name}.", "Hi, this is Dr @'s assistant @."),
    ("Dr. Shah's kid {name} is here.", "Dr. @'s kid @ is here."),
    ("Please hold, Mr Mehta's patient {name} is here.", "Please hold, Mr @'s patient @ is here."),
    ("Mrs Shah's baby {name} is here.", "Mrs @'s baby @ is here."),
    ("Prof Mehta's secretary {name}.", "Prof @'s secretary @."),
    ("Dr Shah's hygienist {name} will call.", "Dr @'s hygienist @ will call."),
    ("Dr Shah's neighbour {name} is waiting.", "Dr @'s neighbour @ is waiting."),
    ("My name is Shah's assistant {name}.", "My name is @'s assistant @."),
    ("mera naam Shah's assistant {name}.", "mera naam @'s assistant @."),
    ("My wife named Priya's kid {name}.", "My wife named @'s kid @."),
)


@pytest.fixture
def both_ways(masker, app_mask):
    """A conversation through `Masker` over turns and through the app's `mask_turns`."""
    def mask(*texts: str) -> list[list[str]]:
        turns = [{"role": "agent" if i % 2 == 0 else "user", "text": t} for i, t in enumerate(texts)]
        direct = [t["text"] for t in masker.mask_conversation(turns)["turns"]]
        return [direct, app_mask(*texts)]

    return mask


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("name", ["Emma", "Zyanna"])  # one in the name lists, one not
@pytest.mark.parametrize("first,expected", SECOND_PERSON)
def test_a_person_named_after_a_possessive_is_masked_there_and_later(both_ways, first, expected, name, style):
    a = APOSTROPHES[style]
    # the later turn has no cue of its own, so only the first turn can get the name masked there
    said = (first.format(name=name).replace("'", a), f"One moment. {name} is next.")
    for got in both_ways(*said):
        assert shape(got[0]) in either_side(expected.replace("'", a))
        assert shape(got[1]) == "One moment. @ is next."


@pytest.mark.parametrize("style", APOSTROPHES)
def test_the_words_after_a_possessive_stay_readable_in_later_turns(both_ways, style):
    a = APOSTROPHES[style]
    for got in both_ways(f"Hi, Dr Shah{a}s next slot is Monday.", "Is the next slot on Monday? The slot is fine."):
        assert shape(got[0]) in either_side(f"Hi, Dr @{a}s next slot is Monday.")
        assert got[1] == "Is the next slot on Monday? The slot is fine."


# 12. from a possessive, an unlisted word does not spread to lower case


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("intro,word", [
    ("Hey, Mom's birthday is Friday.", "mom"),
    ("Hi, Doctor's note please.", "doctor"),
    ("Hi, Delivery's late.", "delivery"),
    ("This is Bright Smile's front desk.", "smile"),
    ("Hi, Zyanna's late.", "zyanna"),
])
def test_a_possessive_does_not_spread_to_lower_case(masker, both_ways, intro, word, style):
    intro = intro.replace("'", APOSTROPHES[style])
    same_turn, next_turn = f"Tell {word} about the {word} today.", f"Is {word} there? We asked {word} twice."
    assert masker.mask_text(f"{intro} {same_turn}").masked.endswith(same_turn)
    for got in both_ways(f"{intro} {same_turn}", next_turn):
        assert got[0].endswith(same_turn), got[0]
        assert got[1] == next_turn


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("intro,name,any_case", [
    ("Hey, Priya's birthday is Friday.", "Priya", True),     # a listed name
    ("Dr Zyanna's note is here.", "Zyanna", True),           # introduced by a title
    ("My name is Zyanna's.", "Zyanna", True),                # introduced by "my name is"
    ("Hi, Zyanna's late.", "Zyanna", False),                 # neither: the same capital only
])
def test_a_real_name_from_a_possessive_still_spreads(both_ways, intro, name, any_case, style):
    later_text = f"Please tell {name} now." + (f" We asked {name.lower()} twice." if any_case else "")
    expected = "Please tell @ now." + (" We asked @ twice." if any_case else "")
    for got in both_ways(intro.replace("'", APOSTROPHES[style]), later_text):
        assert shape(got[1]) == expected


# 13. one person, one placeholder, whatever the ending


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("first", ["Hi, Priya.", "Hi, Priya's here."])
def test_one_person_keeps_one_placeholder_with_any_ending(masker, both_ways, first, style):
    a = APOSTROPHES[style]
    said = (first.replace("'", a), f"Priya{a}s slot is ready.", f"Hi, Priya{a}d like Monday.", f"Priya{a}ll call.")
    one_string = masker.mask_text(" ".join(said)).masked
    for masked in (one_string, *(" ".join(got) for got in both_ways(*said))):
        tags = TAG.findall(masked)
        assert len(tags) == 4 and len(set(tags)) == 1, masked
        assert "Priya" not in masked


# 14. repeated endings take linear time


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("before,after", [
    ("Hi, Priya", ""), ("Priya", ""), ("Dr Shah", " assistant Emma"), ("My name is Priya", "x"),
])
def test_repeated_endings_take_linear_time(masker, before, after, style):
    text = before + f"{APOSTROPHES[style]}s" * 2000 + after
    started = time.process_time()      # processor time: a busy machine does not count against it
    CueNameDetector().detect(text)
    masker.mask_text(text)
    # 17f21136 takes under 0.1 s for both
    assert time.process_time() - started < 1.0


# 15. a lower-case first turn: a later mention with a capital is masked

# (first turn, with {name}; how it reads once the name is masked too; the possessive's owner; the role word)
LOWER_FIRST = (
    ("hi this is dr shah's assistant {name}", "hi this is dr @'s assistant @", "shah", "assistant"),
    ("mrs patel's kid {name}", "mrs @'s kid @", "patel", "kid"),
    ("mr. lee's patient {name}", "mr. @'s patient @", "lee", "patient"),
    ("my name is priya's sister {name}", "my name is @'s sister @", "priya", "sister"),
)


def readable_first_turn(masked: str, owner: str, role: str) -> None:
    assert not re.search(rf"\b{owner}\b", masked), masked
    assert re.search(rf"\b{role}\b", masked), masked


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("name", ["Zorin", "Quelm", "Jessica", "Brandon"])
@pytest.mark.parametrize("first,_,owner,role", LOWER_FIRST)
def test_a_later_capital_mention_is_masked_after_a_lower_case_turn(both_ways, first, _, owner, role, name, style):
    said = first.format(name=name.lower()).replace("'", APOSTROPHES[style])
    for got in both_ways(said, f"One moment. I see {name} is next, and the {role} agrees."):
        readable_first_turn(got[0], owner, role)
        assert shape(got[1]) == f"One moment. I see @ is next, and the {role} agrees."


# 16. common English first names are masked in the lower-case turn itself


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("name", ["jessica", "william", "emily", "daniel"])
@pytest.mark.parametrize("first,expected,_,role", LOWER_FIRST)
def test_a_common_first_name_is_masked_in_the_lower_case_turn(both_ways, first, expected, _, role, name, style):
    a = APOSTROPHES[style]
    said = first.format(name=name).replace("'", a)
    for got in both_ways(said, f"One moment. I see {name} is next. {name.title()} agrees with the {role}."):
        assert shape(got[0]) in either_side(expected.replace("'", a))
        assert shape(got[1]) == f"One moment. I see @ is next. @ agrees with the {role}."


@pytest.mark.parametrize("style", APOSTROPHES)
@pytest.mark.parametrize("first,_,owner,role", LOWER_FIRST)
def test_an_everyday_word_name_is_masked_at_its_later_capital_mention(both_ways, first, _, owner, role, style):
    said = first.format(name="mark").replace("'", APOSTROPHES[style])
    for got in both_ways(said, f"One moment. I see Mark is next, and the {role} agrees."):
        readable_first_turn(got[0], owner, role)
        assert shape(got[1]) == f"One moment. I see @ is next, and the {role} agrees."


# 17. "office" is a business word


@pytest.mark.parametrize("style", APOSTROPHES)
def test_office_stays_readable(both_ways, style):
    later_turns = ("Is the office open?", "The Office opens at nine")
    for got in both_ways(f"This is Dr Shah{APOSTROPHES[style]}s Office", *later_turns):
        assert "Shah" not in got[0]
        assert tuple(got[1:]) == later_turns


@pytest.mark.parametrize("style", APOSTROPHES)
def test_next_slot_stays_readable_after_a_lower_case_turn(both_ways, style):
    for got in both_ways(f"dr shah{APOSTROPHES[style]}s next slot is monday", "Your next slot is Monday."):
        assert "shah" not in got[0]
        assert got[1] == "Your next slot is Monday."
