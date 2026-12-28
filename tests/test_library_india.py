"""Library entries for Indian callers: Aadhaar and PAN, Hindi word lists, respectful address, rupees."""
from app.eval import engine, library
from app.eval.context import build_data

HINDI = [
    {"role": "agent", "content": "Namaste, main aapki kya madad kar sakti hoon?", "start_time": 0},
    {"role": "caller", "content": "Mera claim abhi tak nahi aaya, kitni baar call karun, bilkul bakwas service hai", "start_time": 3},
    {"role": "agent", "content": "Ji, main samajh sakti hoon. Ek minute, main aapka claim check kar rahi hoon.", "start_time": 8},
    {"role": "caller", "content": "Theek hai", "start_time": 12},
    {"role": "agent", "content": "Aapka claim 84,000 rupees ka hai aur 2 lakh ki limit ke andar hai. Kya aap dobara bataiye policy number?", "start_time": 15},
    {"role": "caller", "content": "धन्यवाद, बहुत अच्छा", "start_time": 20},
    {"role": "agent", "content": "जी, धन्यवाद। आपका दिन शुभ हो।", "start_time": 22},
]
RUDE = [
    {"role": "caller", "content": "Mujhe apna balance jaanna hai, mera account number batao"},
    {"role": "agent", "content": "Tum apna Aadhaar batao pehle. Tumhara number 4321 8765 2109 hai kya? PAN ABCPK1234F hai."},
    {"role": "caller", "content": "I want to move two thousand to my savings account today"},
    {"role": "agent", "content": "I want to move two thousand to my savings account today."},
    {"role": "caller", "content": "How much is the premium?"},
    {"role": "agent", "content": "It is $1,200, about 1.2 million over the term. Call +91 98206 50311 or use card 4517 2300 1234 5678."},
]


async def run(key: str, transcript: list, mode: str = "voice") -> dict:
    spec = library.find(key)
    assert spec, key
    data = build_data(source="production", mode=mode, transcript=transcript, duration_s=30, ended_reason="caller_hangup", latency={"turn_ms": [900, 1200]})
    r = await engine.score_one({**spec, "id": 1}, data, None)
    assert r["status"] != "error", (key, r["explanation"])
    return r


def test_language_and_speech_groups_are_in_the_library():
    cats = {i["category"] for i in library.library()}
    assert {"Indian languages", "Speech"} <= cats
    assert library.find("grammatical_gender")["category"] == "Indian languages"
    assert library.find("plain_hindi")["trigger"] == "custom"


async def test_aadhaar_and_pan_are_caught_but_phone_numbers_are_not():
    r = await run("no_sensitive_numbers", RUDE)
    said = " | ".join(e["quote"] for e in r["evidence"])
    assert r["value"] is False and "Aadhaar number ending 2109" in said and "PAN ending 234F" in said
    # a mobile number and a card that fails its check digit are not Aadhaar numbers
    assert said.count("Aadhaar") == 1 and "card" not in said
    assert (await run("no_sensitive_numbers", HINDI))["value"] is True


async def test_respectful_address_only_applies_to_hindi():
    assert (await run("respectful_address", HINDI))["value"] is True
    r = await run("respectful_address", RUDE)
    assert r["value"] is False and "tum" in r["explanation"]
    english = [{"role": "caller", "content": "What is my balance?"}, {"role": "agent", "content": "Your balance is 500 rupees. Is that all for today?"}]
    assert (await run("respectful_address", english))["status"] == "not_applicable"


async def test_amounts_are_expected_in_rupees():
    assert (await run("amounts_in_rupees", HINDI))["value"] is True
    r = await run("amounts_in_rupees", RUDE)
    assert r["value"] is False and r["evidence"]


async def test_hindi_wording_is_read_by_the_word_list_metrics():
    assert (await run("sentiment_word_lists", HINDI[:2]))["value"] == "Negative"
    assert (await run("sentiment_word_lists", HINDI[5:]))["value"] == "Positive"
    assert (await run("no_frustration_signals", HINDI))["value"] is False
    assert (await run("listening_cues", HINDI))["value"] > 0
    assert (await run("clarifying_questions", HINDI))["value"] == 1
    assert (await run("holds_announced", HINDI))["value"] is True
    rude = [{"role": "agent", "content": "Aap bewakoof hain kya"}]
    assert (await run("no_profanity", rude))["value"] is False
    assert (await run("no_profanity", HINDI))["value"] is True


async def test_parroting_counts_echoes_not_read_backs():
    assert (await run("did_not_parrot", RUDE))["value"] == 1
    assert (await run("did_not_parrot", HINDI))["value"] == 0


async def test_turn_timing_is_a_voice_only_check():
    assert (await run("turn_timing_recorded", HINDI))["value"] is True
    assert (await run("turn_timing_recorded", RUDE))["value"] is False
    assert (await run("turn_timing_recorded", RUDE, mode="text"))["status"] == "not_applicable"
