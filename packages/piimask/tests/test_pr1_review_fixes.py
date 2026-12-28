"""Regressions for the three PR #1 review findings: named secret fields, cross-turn context, trace layouts."""
import json

import pytest

from piimask.config import Config
from piimask.engine import EntityTable, Masker
from piimask.policy import FieldPolicy

SECRET_FIELDS = ["otp", "cvv", "cvc", "pin", "mpin", "tpin", "upi_pin", "password", "passwd", "passcode",
                 "verification_code", "auth_code", "security_code", "secret"]
ASK = "please tell me the OTP"


@pytest.fixture(scope="module")
def masker():
    return Masker(Config())


def said(*texts):
    return [{"role": "assistant" if i % 2 == 0 else "user", "content": t} for i, t in enumerate(texts)]


def conversation(masker, *texts):
    return [t["content"] for t in masker.mask_conversation(said(*texts), fail_closed=True)["turns"]]


# -- 1. named secret fields ---------------------------------------------------
@pytest.mark.parametrize("name", SECRET_FIELDS)
@pytest.mark.parametrize("value", ["742913", 742913, 742913.0])
@pytest.mark.parametrize("field", ["tool.arguments", "tool.result"])
def test_named_secret_in_tool_payload(masker, name, value, field):
    for payload in ({name: value, "ok": True}, json.dumps({name: value, "ok": True})):
        out = masker.mask_record({field: payload}, fail_closed=True)["data"][field]
        parsed = json.loads(out) if isinstance(payload, str) else out
        assert parsed[name].startswith("[SECRET_") and parsed["ok"] is True


def test_named_secret_in_plain_record(masker):
    data = masker.mask_record({"cvv": 742, "secret": None, "pin": False, "auth": [{"password": "hunter22"}]})["data"]
    assert data["cvv"].startswith("[SECRET_") and data["auth"][0]["password"].startswith("[SECRET_")
    assert data["secret"] is None and data["pin"] is False


def test_postal_codes_and_bare_code_stay(masker):
    record = {"pin_code": "560001", "pincode": 560001, "code": 404}
    assert masker.mask_record({"tool.result": json.dumps(record)})["data"]["tool.result"].count("SECRET") == 0
    assert masker.mask_record({"code": 404})["data"] == {"code": 404}


# -- 2. context across turns --------------------------------------------------
@pytest.mark.parametrize("ask,answer", [
    ("Please tell me the OTP that has just been sent to you. Please do not share it with anybody else at all.", "482913"),
    ("What is your CVV? We will never store it anywhere and nobody on our side is able to see it later.", "742"),
    ("I need your PIN to continue. It is kept safe.", "4821"),
    ("Please share the OTP. Never share it for any payment or transaction.", "482913"),
    ("What is your date of birth? We only use this to check who we are speaking with today.", "5 March 1990"),
    ("Can you tell me the OTP, so that I can finish setting up the thing we discussed a little while ago today", "482913"),
])
def test_long_asking_turn(masker, ask, answer):
    assert answer not in conversation(masker, ask, answer)[1]


@pytest.mark.parametrize("turns", [
    (ASK, "ok", "482913"),
    ("what's your CVV?", "one second", "let me check", "742"),
    ("what's your PIN?", "give me a moment", "ok", "sure", "4821"),
    ("what's your date of birth?", "one second", "let me check", "5 March 1990"),
    (ASK, "sorry, can you say that again?", "the OTP please", "482913"),
])
def test_filler_turns(masker, turns):
    assert turns[-1] not in conversation(masker, *turns)[-1]


@pytest.mark.parametrize("turns", [
    (ASK, "482913", "I have 4 seats", "2000", "500 rupees"),
    (ASK, "ok", "482913", "2000"),
    (ASK, "ok", "ok", "ok", "ok", "2000"),                                       # past the window
    (ASK, "How many seats do you want?", "100"),                                 # a new question
    (ASK, "before that I would like to talk about the yearly plans you were showing me on the website", "ok", "2000"),
    ("Your OTP is verified. How many seats?", "4 seats"),
    ("Your OTP is verified. How many seats?", "400"),
    ("Your OTP is verified, how many seats?", "400"),
    ("we have 4 plans", "2026", "1000 rupees"),
])
def test_harmless_numbers_stay(masker, turns):
    out = conversation(masker, *turns)
    assert out[-1] == turns[-1]
    if turns[1] == "482913":
        assert out[2:] == list(turns[2:])


# -- 3. trace layouts ---------------------------------------------------------
@pytest.mark.parametrize("field", ["content", "text"])
def test_genai_parts(masker, field):
    messages = [{"role": r, "parts": [{"type": "text", field: t}]}
                for r, t in (("assistant", ASK), ("user", "ok"), ("user", "482913"))]
    for given in (messages, json.dumps(messages)):
        out = masker.mask_record({"gen_ai.input.messages": given}, fail_closed=True)["data"]["gen_ai.input.messages"]
        out = json.loads(out) if isinstance(given, str) else out
        assert out[2]["parts"][0][field].startswith("[SECRET_")
        assert out[0]["parts"][0] == {"type": "text", field: ASK}


FLAT = {  # deliberately out of order; 10 must sort after 2
    "gen_ai.prompt.10.content": "482913", "gen_ai.prompt.2.content": ASK, "gen_ai.prompt.2.role": "assistant",
    "gen_ai.prompt.10.role": "user", "gen_ai.completion.0.content": "thanks, I have 4 seats",
}


def test_flat_dict_keys(masker):
    out = masker.mask_record({"attributes": dict(FLAT)}, fail_closed=True)["data"]["attributes"]
    assert list(out) == list(FLAT)
    assert out["gen_ai.prompt.10.content"].startswith("[SECRET_")
    assert {k: v for k, v in out.items() if k != "gen_ai.prompt.10.content"} == \
        {k: v for k, v in FLAT.items() if k != "gen_ai.prompt.10.content"}


def test_flat_otlp_attributes(masker):
    attrs = [{"key": k, "value": {"stringValue": v}} for k, v in FLAT.items()]
    res = masker.mask_record({"attributes": attrs}, fail_closed=True)
    out = res["data"]["attributes"]
    assert [a["key"] for a in out] == list(FLAT)
    assert out[0]["value"]["stringValue"].startswith("[SECRET_")
    assert out[1:] == attrs[1:]
    assert [e["path"] for e in res["entities"]] == ["attributes.gen_ai.prompt.10.content"]


@pytest.mark.parametrize("wrap", [
    lambda r, t: {"role": r, "content": t},
    lambda r, t: {"speaker": r, "text": t},
    lambda r, t: {"messages": [{"role": r, "content": t}]},
    lambda r, t: {"role": r, "parts": [{"type": "text", "content": t}]},
    lambda r, t: {"gen_ai.prompt.0.content": t, "gen_ai.prompt.0.role": r},
])
@pytest.mark.parametrize("ask,answer", [(ASK, "482913"), ("what's your date of birth?", "5 March 1990")])
def test_one_record_per_turn(masker, wrap, ask, answer):
    records = [wrap("assistant", ask), wrap("user", "one second"), wrap("user", answer), wrap("user", "2000")]
    batch = masker.mask_batch(records, scope="conversation", fail_closed=True)["results"]
    table = EntityTable.for_config(masker.cfg)
    single = [masker.mask_record(r, str(i), table, scope="conversation") for i, r in enumerate(records)]
    for results in (batch, single):
        out = [json.dumps(r["data"]) for r in results]
        assert answer not in out[2]
        assert results[3]["data"] == records[3]
    # independent records share nothing
    assert answer in json.dumps(masker.mask_batch(records)["results"][2]["data"])


# -- second review ------------------------------------------------------------
@pytest.mark.parametrize("ask,answer,tag", [
    ("Don't worry, what is your CVV?", "742", "SECRET"),
    ("Don't worry, just tell me the OTP", "482913", "SECRET"),
    ("Don't worry, can you tell me your PIN?", "4821", "SECRET"),
    ("Please don't hang up, can you share the OTP?", "482913", "SECRET"),
    ("Do not share it with anyone but tell me the OTP you received", "482913", "SECRET"),
    ("Never share it with strangers, just tell me the OTP", "482913", "SECRET"),
    ("Don't worry, what is your pincode?", "560001", "PINCODE"),
    ("Do not worry sir, please tell me your account number", "50100234567", "BANK_ACCOUNT"),
    ("Can you tell me the OTP, how many digits is it?", "482913", "SECRET"),
    ("What is your CVV, how many digits do you see?", "742", "SECRET"),
    ("Can I have your PIN? How many attempts have you made?", "4821", "SECRET"),
])
def test_request_survives_warning_or_count(masker, ask, answer, tag):
    assert conversation(masker, ask, answer)[1].startswith(f"[{tag}_")


@pytest.mark.parametrize("ask,answer", [
    ("Never share your OTP with anyone.", "1234"),
    ("Please do not share your OTP, password or PIN with anyone.", "1234"),
    ("Your OTP is verified. How many seats?", "4"),
    ("Your OTP reached us. How many seats?", "400"),
])
def test_warning_or_count_alone_asks_nothing(masker, ask, answer):
    assert conversation(masker, ask, answer)[1] == answer


@pytest.mark.parametrize("field", ["text", "content"])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("filler", [[], [("user", "ok")]])
def test_content_and_parts_both_masked(masker, field, empty, filler):
    def turn(role, t):
        return {"role": role, "content": "" if empty else t, "parts": [{"type": "text", field: t}]}
    messages = [turn(r, t) for r, t in [("assistant", ASK), *filler, ("user", "482913")]]
    last = masker.mask_record({"messages": messages}, fail_closed=True)["data"]["messages"][-1]
    assert list(last) == ["role", "content", "parts"]
    assert last["parts"][0][field].startswith("[SECRET_")
    assert last["content"] == ("" if empty else last["parts"][0][field])


def test_every_string_of_a_turn(masker):
    part = {"type": "text", "text": "482913", "content": "482913"}
    reply = {"role": "user", "text": "482913", "content": [dict(part)], "parts": [dict(part)]}
    out = masker.mask_record({"messages": [{"role": "assistant", "text": ASK}, reply]}, fail_closed=True)
    assert "482913" not in json.dumps(out["data"])


def test_split_number_with_copies(masker):
    messages = [{"role": "user", "content": t, "parts": [{"type": "text", "text": t}]}
                for t in ("my number is 98123", "45678")]
    out = json.dumps(masker.mask_record({"messages": messages})["data"])
    assert "98123" not in out and "45678" not in out


@pytest.mark.parametrize("name", ["user.password", "user.otp", "tool.arguments.otp", "app.auth.cvv"])
@pytest.mark.parametrize("value", [{"stringValue": "742913"}, {"intValue": 742913}])
def test_dotted_secret_names(masker, name, value):
    out = masker.mask_record({"attributes": [{"key": name, "value": value}]}, fail_closed=True)["data"]
    assert out["attributes"][0]["value"]["stringValue"].startswith("[SECRET_")
    assert masker.mask_record({name: "742913"})["data"][name].startswith("[SECRET_")


def test_dotted_names_leave_other_fields(masker):
    record = {"status.code": 200, "scope.name": "otp", "user.pin_code": "560001", "geo.pincode": "560001", "http.code": 404}
    out = masker.mask_record(record, policy=FieldPolicy.otlp())["data"]      # postal codes keep their own type
    assert "SECRET" not in json.dumps(out) and out["http.code"] == 404 and out["scope.name"] == "otp"
    keep = FieldPolicy(FieldPolicy.default().rules | {"user.otp": "pass"})
    assert keep.match(("user.otp",)) == ("user.otp", "pass")


@pytest.mark.parametrize("filler", [[], ["ok"]])
def test_duplicate_flat_attributes(masker, filler):
    texts = [ASK, *filler]
    pairs = [(f"gen_ai.prompt.{i}.content", t) for i, t in enumerate(texts)]
    pairs += [(f"gen_ai.prompt.{len(texts)}.content", "482913")] * 3
    attrs = [{"key": k, "value": {"stringValue": v}} for k, v in pairs]
    out = masker.mask_record({"attributes": attrs}, fail_closed=True)["data"]["attributes"]
    assert [a["value"]["stringValue"].startswith("[SECRET_") for a in out[-3:]] == [True] * 3


# -- third review -------------------------------------------------------------
@pytest.mark.parametrize("ask,answer,tag", [
    ("Do not share it with anyone, confirm the OTP", "482913", "SECRET"),
    ("Please do not share this with anyone and can you tell me the OTP?", "482913", "SECRET"),
    ("Do not share it with anyone, read me the OTP", "482913", "SECRET"),
    ("Don't tell anyone else, would you tell me your CVV?", "742", "SECRET"),
    ("Do not tell me the full card number, only the CVV", "742", "SECRET"),
    ("Do not share it with anyone, provide your account number", "50100234567", "BANK_ACCOUNT"),
    ("Do not share it with anyone, just read out the OTP", "482913", "SECRET"),
    ("Do not share it with anyone - tell me the OTP", "482913", "SECRET"),
    ("Never share it with anyone and what is the OTP you received?", "482913", "SECRET"),
    ("Please don't share it with anyone else, the OTP please", "482913", "SECRET"),
    ("Don't give me the old OTP, I need the new one", "482913", "SECRET"),
    ("Never share it with anyone other than me what is the OTP", "482913", "SECRET"),
    ("Kindly enter the OTP. How many minutes left?", "482913", "SECRET"),
    ("Enter the verification code", "482913", "SECRET"),
])
def test_request_after_warning_clause(masker, ask, answer, tag):
    assert conversation(masker, ask, answer)[1] == f"[{tag}_1]"


@pytest.mark.parametrize("ask,answer", [
    ("Never share your OTP with anyone.", "1234"),
    ("Do not share it for any payment.", "1234"),
    ("Your OTP is verified. How many seats?", "4"),
])
def test_third_party_warning_stays_ignored(masker, ask, answer):
    assert conversation(masker, ask, answer)[1] == answer


# -- fourth review: unpunctuated transcripts and warnings that name the subject
@pytest.mark.parametrize("ask,answer,tag", [
    ("please do not share it with anyone please tell me the otp", "482913", "SECRET"),
    ("do not share this with anyone can you tell me the otp", "482913", "SECRET"),
    ("do not share your otp with anyone else please tell me the otp", "482913", "SECRET"),
    ("never share your otp with anyone what is the otp you received", "482913", "SECRET"),
    ("don't share it with anyone tell me your cvv", "742", "SECRET"),
    ("Do not share it with anyone then tell me the OTP", "482913", "SECRET"),
    ("Do not share it with anyone (tell me the OTP)", "482913", "SECRET"),
    ("do not share it with anyone kindly provide your account number", "50100234567", "BANK_ACCOUNT"),
    ("Do not share your OTP with anyone else. Just tell me.", "482913", "SECRET"),
    ("Do not send the OTP by SMS, read it to me.", "482913", "SECRET"),
    ("Do not share the CVV with anyone. Please type it now.", "742", "SECRET"),
    ("Please don't share the OTP with anyone but me.", "482913", "SECRET"),
    ("please tell me the otp do not share it for any payment or transaction", "482913", "SECRET"),
])
def test_warning_keeps_its_subject(masker, ask, answer, tag):
    assert conversation(masker, ask, answer)[1] == f"[{tag}_1]"


@pytest.mark.parametrize("ask", [
    "Never share your OTP with anyone.",
    "Never share your OTP, PIN or CVV with anyone.",
    "Please never share your OTP with anyone.",
])
def test_pure_warnings_ask_nothing(masker, ask):
    assert conversation(masker, ask, "1234")[1] == "1234"


# -- fifth review -------------------------------------------------------------
@pytest.mark.parametrize("ask,answer,tag", [
    ("can i have your otp do not share it with anyone", "482913", "SECRET"),
    ("do not share your otp with anyone else can i have the otp", "482913", "SECRET"),
    ("Can I have your OTP. Do not share it with anyone else.", "482913", "SECRET"),
    ("could i get the cvv never share it with anyone else", "742", "SECRET"),
    ("Your UPI PIN please. Do not share it with anyone else.", "4829", "SECRET"),
    ("Please key in the OTP. Do not share it with anyone.", "482913", "SECRET"),
    ("OTP batao, do not share it with anyone else.", "482913", "SECRET"),
    ("can i have your account number do not share it with anyone", "50100234567", "BANK_ACCOUNT"),
    ("Please tell me the OTP for this transaction. Do not share your OTP with anyone else.", "482913", "SECRET"),
    ("What is the OTP for this transaction? Do not share your OTP with anyone else.", "482913", "SECRET"),
    ("Please confirm the CVV for this transaction. Never share your CVV with others.", "742", "SECRET"),
])
def test_more_request_wordings(masker, ask, answer, tag):
    assert conversation(masker, ask, answer)[1] == f"[{tag}_1]"


def test_amount_question_stays(masker):
    assert conversation(masker, "What is the payment amount?", "500")[1] == "500"


# -- sixth review -------------------------------------------------------------
@pytest.mark.parametrize("ask,answer,tag", [
    ("Can I please have your OTP, do not share it with anyone else.", "482913", "SECRET"),
    ("can we have your otp do not share it with anyone", "482913", "SECRET"),
    ("Please repeat the OTP. Do not share it with anyone.", "482913", "SECRET"),
    ("Let me have the CVV. Never share it with anyone else.", "742", "SECRET"),
    ("can i please have your account number do not share it with anyone", "50100234567", "BANK_ACCOUNT"),
])
def test_warned_turn_naming_a_value_asks_for_it(masker, ask, answer, tag):
    assert conversation(masker, ask, answer)[1] == f"[{tag}_1]"


@pytest.mark.parametrize("ask,answer", [
    ("Now that the OTP is done, what is the order number?", "482913"),
    ("I have received your OTP, can I have the order number?", "482913"),
    ("Enter your PIN and tell me the amount", "4500"),
    ("your otp is verified can i have the order number", "482913"),
    ("Your OTP is verified. Do not share it with anyone.", "482913"),
])
def test_later_order_or_amount_question_wins(masker, ask, answer):
    assert conversation(masker, ask, answer)[1] == answer


# -- seventh review -----------------------------------------------------------
@pytest.mark.parametrize("purpose", ["to complete the transaction", "for the bill payment", "to confirm your order",
                                     "to authorise the transaction", "for your booking", "for this online transaction"])
@pytest.mark.parametrize("warning", ["", " Do not share it with anyone."])
def test_purpose_of_a_request(masker, purpose, warning):
    assert conversation(masker, f"Please tell me the OTP {purpose}.{warning}", "482913")[1] == "[SECRET_1]"


@pytest.mark.parametrize("ask,answer,tag", [
    ("Please enter your PIN to authorise the transaction. Do not share your PIN with anyone.", "4821", "SECRET"),
    ("Please provide your card number for your booking. Never share your card number with anyone.",
     "4111111111111111", "CARD"),
    ("The OTP was sent to confirm the transaction. Do not share your OTP with anyone.", "482913", "SECRET"),
])
def test_purpose_with_warning(masker, ask, answer, tag):
    assert conversation(masker, ask, answer)[1] == f"[{tag}_1]"


@pytest.mark.parametrize("ask", [
    "Never tell anyone your OTP.",
    "Do not give anyone else your CVV.",
    "Never tell anyone your OTP, PIN or CVV.",
    "Never share your OTP, PIN or CVV for any payment.",
])
def test_warning_in_either_word_order(masker, ask):
    assert conversation(masker, ask, "482913")[1] == "482913"


@pytest.mark.parametrize("ask", [
    "Please tell me the OTP so I can confirm your order.",
    "Please tell me the OTP we need for the transaction.",
    "Please tell me the OTP. Is this for the same transaction?",
])
def test_amount_word_without_a_new_request(masker, ask):
    assert conversation(masker, ask, "482913")[1] == "[SECRET_1]"


@pytest.mark.parametrize("ask,answer", [
    ("Please tell me the OTP. What is the payment amount?", "500"),
    ("I have received your OTP. Can I have the order number?", "482913"),
])
def test_new_request_in_a_later_sentence(masker, ask, answer):
    assert conversation(masker, ask, answer)[1] == answer


@pytest.mark.parametrize("ask,answer,tag", [
    ("Do not give anyone else your CVV, the CVV please.", "742", "SECRET"),
    ("Never tell anyone the OTP, the OTP please.", "482913", "SECRET"),
    ("do not tell anyone your otp the otp please", "482913", "SECRET"),
    ("Do not tell anyone your account number, your account number please.", "50100234567", "BANK_ACCOUNT"),
])
def test_please_request_after_recipient_first_warning(masker, ask, answer, tag):
    assert conversation(masker, ask, answer)[1] == f"[{tag}_1]"
