# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A reference recognised anywhere in a delivery gets the same tag everywhere else in it."""
import json
import re

import pytest

from piimask import Config, Masker

SAID = "Your refund reference is RF-3288"


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("PIIMASK_TAG_KEY", "unit-test-key")


def tag_of(text):
    [tag] = re.findall(r"\[CLAIM_NO_\w+\]", text)
    return tag


@pytest.mark.parametrize("tool_first", [False, True])
def test_a_reference_known_by_its_cue_is_masked_wherever_else_it_stands(tool_first):
    turns = [{"role": "agent", "content": SAID}, {"role": "tool", "content": "rf-3288 refunded, not RF-32881 or XRF-3288"}]
    out = Masker().mask_conversation(turns[::-1] if tool_first else turns)["turns"]
    reply, tool = (out[::-1] if tool_first else out)
    tag = tag_of(reply["content"])
    assert tool["content"] == f"{tag} refunded, not RF-32881 or XRF-3288"


def test_it_is_masked_in_tool_results_arguments_metadata_and_span_attributes():
    record = {
        "transcript": [{"role": "agent", "content": SAID}],
        "tool_calls": [{"arguments": {"q": "status of RF-3288"}, "result": json.dumps({"ref": "RF-3288"})}],
        "metadata": {"note": "see RF-3288"},
        "attributes": [{"key": "output.value", "value": {"stringValue": "RF-3288 done"}}],
    }
    masker = Masker()
    once = masker.mask_record(record)["data"]
    assert "3288" not in json.dumps(once)
    tag = tag_of(once["transcript"][0]["content"])
    assert once["tool_calls"][0]["arguments"]["q"] == f"status of {tag}"
    assert json.loads(once["tool_calls"][0]["result"]) == {"ref": tag}
    assert once["metadata"]["note"] == f"see {tag}" and once["attributes"][0]["value"]["stringValue"] == f"{tag} done"
    assert masker.mask_record(once)["data"] == once


def test_a_long_number_is_followed_into_a_number_field():
    out = Masker().mask_record({"transcript": [{"role": "agent", "content": "Your claim number is 40021877"}],
                                "result": {"value": 40021877}})["data"]
    assert out["result"]["value"] == tag_of(out["transcript"][0]["content"])


@pytest.mark.parametrize("second", ["Please quote CLM-4471A", "Your customer id is CLM-4471A", "claim number CLM-4471A"])
@pytest.mark.parametrize("speaker", ["agent", "user"])
def test_one_value_has_one_tag_whatever_cue_and_speaker_say_it(speaker, second):
    for said in (["My claim CLM-4471A is pending", second], [second, "My claim CLM-4471A is pending"]):
        turns = [{"role": role, "content": text} for role, text in zip(("agent", speaker), said)]
        record = {"transcript": turns, "result": {"claim_id": "CLM-4471A"}, "metadata": {"customer_id": "clm-4471a"}}
        for out in (Masker().mask_conversation(turns)["turns"], Masker().mask_record(record)["data"]):
            text = json.dumps(out)
            assert len(set(re.findall(r"\[[A-Z_]+_\d+\]", text))) == 1 and "4471" not in text, text


def test_a_reference_beside_the_rest_of_a_split_number_is_still_followed():
    turns = [{"role": "agent", "content": "Your claim number is RF-3005"}, {"role": "agent", "content": "45678"},
             {"role": "tool", "content": "RF-3005 refunded"}]
    out = Masker().mask_conversation(turns)["turns"]
    assert "3005" not in json.dumps(out) and "45678" not in json.dumps(out)


@pytest.mark.parametrize("again", ["ABX7781234", "abx7781234", "ABX-7781234", "A B X 7 7 8 1 2 3 4"])
@pytest.mark.parametrize("after", [[], ["Bye"]])
def test_a_reference_repeated_in_the_next_turn_is_replaced_with_its_letters(again, after):
    said = ["My policy number is ABX7781234. Please cancel it.", f"Is there anything else on {again} today?", *after]
    out = Masker().mask_conversation([{"role": ("user", "agent")[i % 2], "content": text} for i, text in enumerate(said)])["turns"]
    assert [t["content"] for t in out] == ["My policy number is [POLICY_NO_1]. Please cancel it.", "Is there anything else on [POLICY_NO_1] today?", *after]


def test_another_reference_with_the_same_digits_has_its_own_tag_and_digits_alone_keep_theirs():
    masked = lambda *said: [t["content"] for t in Masker().mask_conversation([{"role": "user", "content": text} for text in said])["turns"]]
    assert masked("My policy number is ABX7781234.", "Not ABY7781234?") == ["My policy number is [POLICY_NO_1].", "Not [POLICY_NO_2]?"]
    assert masked("My policy number is 7781234.", "no7781234 then") == ["My policy number is [POLICY_NO_1].", "no[POLICY_NO_1] then"]


def test_an_allow_listed_reference_stays_readable_even_after_its_cue():
    allowed = Masker(Config.from_dict({"allowlist": {"terms": ["RF-3288"]}}))
    turns = [{"role": "agent", "content": SAID + ". Your claim number is CLM-4471A"}, {"role": "tool", "content": "RF-3288 and CLM-4471A"}]
    out = allowed.mask_conversation(turns)
    reply, tool = (t["content"] for t in out["turns"])
    assert not out["leak_suspects"] and not allowed.mask_record({"transcript": turns})["leak_suspects"]
    assert reply.startswith(SAID + ".") and tool == f"RF-3288 and {tag_of(reply)}"


def test_what_nothing_recognises_and_what_the_policy_keeps_stay_readable():
    assert Masker().mask_record({"metadata": {"note": "parcel RF-3288"}})["data"]["metadata"]["note"] == "parcel RF-3288"
    kept = Masker(Config.from_dict({"types": {"CLAIM_NO": {"action": "keep"}}}))
    record = {"transcript": [{"role": "agent", "content": SAID}], "metadata": {"note": "RF-3288"}}
    assert kept.mask_record(record)["data"] == record


SPLIT_NUMBERS = [("nine 8 seven 65", "43 two 10"), ("card 4111 double 1 11", "11 double 1 1 1111"), ("UID-234567", "UID-890123"),
                 ("98765hai", "43210hai"), ("the otp is 4 double 5", "8 double 2"), ("ph-98765", "num-43210"), ("no98765", "then43210"),
                 ("card-41111111", "rest-11111111"), ("acct-12345678", "contd-90123"), ("4 triple 1 1111", "1111 1 triple 1")]
QUESTIONS = ["Sure, go on.", "Okay, and the rest?", "What is your phone number?", "Can you share the card number?",
             "Please tell me the OTP.", "May I have your Aadhaar number?", "What is your account number?", "Your claim number please?"]
_NUMBERISH = re.compile(r"\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|double|triple)\b", re.I)


def readable(text):
    return _NUMBERISH.findall(re.sub(r"\[[A-Z_]+_\w+\]", "", text))


def split_turns(question, first, second):
    return [{"role": "agent", "content": question}, {"role": "user", "content": first}, {"role": "agent", "content": "Okay."},
            {"role": "user", "content": second}]


@pytest.mark.parametrize("question", QUESTIONS)
@pytest.mark.parametrize("first, second", SPLIT_NUMBERS)
def test_a_number_split_over_two_turns_leaves_no_digits_whatever_stands_beside_them(question, first, second):
    out = Masker().mask_conversation(split_turns(question, first, second))["turns"]
    assert not readable(out[1]["content"]) and not readable(out[3]["content"]), out


def test_a_fragment_read_back_is_still_masked_when_both_halves_are_references():
    turns = [{"role": "agent", "content": "Your claim number please?"}, {"role": "user", "content": "UID-27507019hai"},
             {"role": "agent", "content": "7019?"}, {"role": "agent", "content": "Go on."}, {"role": "user", "content": "ref 9695only"}]
    out = Masker().mask_conversation(turns)["turns"]
    assert not any(readable(t["content"]) for t in out), out


LONG_SPLITS = [[("Your phone number please?", "23"), ("Your claim number please?", "45678"), ("Your claim number please?", "90124")],
               [("Your card number please?", "then 5555555"), ("Okay.", "ref 555 55 ok"), ("Go on.", "customer id CU444 4")]]


@pytest.mark.parametrize("said", LONG_SPLITS)
def test_a_reference_in_the_middle_of_a_long_split_does_not_free_the_pieces_beside_it(said):
    turns = [{"role": role, "content": text} for ask, answer in said for role, text in (("agent", ask), ("user", answer))]
    out = Masker().mask_conversation(turns)["turns"]
    assert not any(readable(t["content"]) for t in out[1::2]), out


@pytest.mark.parametrize("number", ["50231398779686", "4111111111111111"])      # both pass the card checksum
@pytest.mark.parametrize("cue", ["Your account number is {}", "Your claim number is {}", "Your customer id is {}"])
def test_a_reference_that_passes_a_checksum_keeps_one_tag(cue, number):
    record = {"transcript": [{"role": "agent", "content": cue.format(number)}],
              "metadata": {"note": number, "paid": f"card {number}", "number": int(number), "other": f"paid from {number}"}}
    text = json.dumps(Masker().mask_record(record)["data"])
    assert len(set(re.findall(r"\[[A-Z_]+_\d+\]", text))) == 1 and number not in text, text


@pytest.mark.parametrize("letters, digits", [("ZX", "12345678"), ("ZX", "123456789"), ("CLM", "12345678901")])
def test_the_digits_of_a_repeated_reference_stay_masked_when_they_are_said_alone(letters, digits):
    said = [f"My policy number is {letters}{digits}. Please cancel it.", f"Is there anything else on {letters}{digits} today?", "No, thank you.",
            f"Done, {digits} is cancelled."]
    out = Masker().mask_conversation([{"role": ("user", "agent")[i % 2], "content": text} for i, text in enumerate(said)])
    first, again, _, alone = (t["content"] for t in out["turns"])
    assert (first, again) == ("My policy number is [POLICY_NO_1]. Please cancel it.", "Is there anything else on [POLICY_NO_1] today?")
    assert re.fullmatch(r"Done, \[POLICY_NO_\d\] is cancelled\.", alone) and not out["leak_suspects"]


@pytest.mark.parametrize("cue, again", [
    ("My policy number is ABX7781234.", "I see 7781234-MH12AB1234 on it"), ("My policy number is ABX7781234.", "I see MH12AB1234-KA7781234 on it"),
    ("My policy number is ABX7781234.", "I see 7781234-SBIN0001234 on it"), ("My policy number is ABX7781234.", "I see 4111111111111111K7781234 on it"),
    ("My policy number is ABX7781234.", "I see ABX7781234-MH12AB1234 on it"), ("My OTP is A4829.", "I see MH12AB1234-X4829 on it")])
def test_a_repeat_joined_to_another_identifier_leaves_no_digits(cue, again):
    out = Masker().mask_conversation([{"role": "user", "content": cue}, {"role": "agent", "content": again}])
    assert not readable(out["turns"][1]["content"]) and "ABX" not in out["turns"][1]["content"], out


@pytest.mark.parametrize("said, name", [
    ("my policy number is abx7781234 my name is ravi kumar abx7781234", "ravi kumar"), ("My policy number is K55667. This is Anil Mehta K55667.", "Anil Mehta"),
    ("My policy number is ABX7781234. My name is Ravi Kumar-7781234.", "Ravi"), ("my policy number is abx7781234 my name is raj abx7781234", "raj")])
def test_a_name_beside_a_repeated_reference_stays_masked(said, name):
    masked = Masker().mask_text(said).masked
    assert name not in masked and "[PERSON_1]" in masked and not readable(masked), masked


def test_a_name_joined_to_a_known_reference_stays_masked():
    turns = [{"role": "user", "content": text} for text in ("My name is Priya-ABX873036343536", "My policy number is ABX873036343536")]
    assert "Priya" not in str(Masker().mask_conversation(turns)["turns"])


def test_every_repeat_in_a_merged_span_is_known_by_its_digits():
    turns = [{"role": "user", "content": text} for text in ("My policy number is K77812345 or K77812399.", "K77812345K77812399", "So 77812345 and 77812399")]
    assert not readable(Masker().mask_conversation(turns)["turns"][2]["content"])


def test_a_repeated_reference_beside_a_known_name_stays_masked():
    turns = [{"role": "user", "content": text} for text in ("My name is Ravi Kumar.", "My policy number is ABX1329315723.", "I am Ravi Kumar-1329315723")]
    out = Masker().mask_conversation(turns)
    assert not readable(out["turns"][2]["content"]) and "umar" not in str(out["turns"]) and not out["leak_suspects"], out


@pytest.mark.parametrize("said, hidden", [
    (["my policy number is k55667", "my name is anil mehta k55667", "ok", "anil please hold"], ["anil", "mehta", "55667"]),
    (["Meera, agent code K55667", "this is Meera K55667"], ["Meera", "55667"]),
    (["claim number is AB4829", "claim number of Mr Anil Mehta-4829 is open"], ["4829", "Mehta"])])
def test_letters_added_to_a_repeat_take_nothing_from_a_name_in_any_turn(said, hidden):
    out = str(Masker().mask_conversation([{"role": "user", "content": text} for text in said])["turns"])
    assert not [value for value in hidden if value in out], out
