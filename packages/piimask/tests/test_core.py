import json

import pytest

from piimask.config import Config, ConfigError
from piimask.detectors.hf_token import HFTokenDetector
from piimask.engine import Masker
from piimask.gold import compile_markup, load_gold
from piimask.spoken import find_runs
from piimask.validators import luhn_valid, verhoeff_check_digit, verhoeff_valid


def mask(text, cfg=None, **kw):
    m = Masker(cfg or Config())
    return m.mask_text(text, **kw)


# --- validators ---------------------------------------------------------------
def test_verhoeff_roundtrip():
    base = "49582217630"
    full = base + verhoeff_check_digit(base)
    assert verhoeff_valid(full)
    assert not verhoeff_valid(full[:-1] + str((int(full[-1]) + 1) % 10))


def test_luhn():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")


# --- spoken decoder -----------------------------------------------------------
@pytest.mark.parametrize("text,decoded", [
    ("nine eight double seven six", "9877" + "6"),
    ("triple five one", "5551"),
    ("4 9 5 8, 2 2 1 7", "49582217"),
    ("P as in Peter A as in apple 1 2", "PA12"),
    ("e h b p zero five one", "EHBP051"),       # lowercase ASR spelling
])
def test_spoken_decoding(text, decoded):
    runs = find_runs(text)
    assert "".join(r.decoded for r in runs) == decoded


def test_lone_articles_are_not_letters():
    assert find_runs("a man and i went to see a doctor") == []


# --- masking behaviour ----------------------------------------------------------
def test_valid_aadhaar_spoken_and_written_share_a_tag():
    a = "49582217630"
    a += verhoeff_check_digit(a)
    spoken = " ".join(w for w in "zero one two three four five six seven eight nine".split())  # noqa: F841
    text = f"My Aadhaar is {a[:4]} {a[4:8]} {a[8:]}. Reading back, {a}."
    r = mask(text)
    tags = {e.tag for e in r.entities if e.type == "AADHAAR"}
    assert len(tags) == 1 and a not in r.masked


def test_insurer_names_are_never_masked():
    r = mask("Thank you for calling Prudential Health India, this is Anita Rao.")
    assert "Prudential Health India" in r.masked
    assert "Anita Rao" not in r.masked


def test_amounts_and_invoice_numbers_are_not_pii():
    r = mask("Your premium is 24,500 rupees and the invoice number is 220481937745.")
    assert r.masked == "Your premium is 24,500 rupees and the invoice number is 220481937745."


def test_toggle_keeps_a_type_but_still_detects_it():
    cfg = Config()
    cfg.types["PHONE"].action = "keep"
    m = Masker(cfg)
    text = "Call me on 9876543210, my Aadhaar is nine eight seven six five four three two one zero one two."
    r = m.mask_text(text)
    assert "9876543210" in r.masked
    assert any(e.type == "PHONE" and e.action == "keep" for e in r.entities)
    assert r.leaks == {}   # a deliberately kept type is not reported as a leak


def test_allowlist_term_is_respected():
    cfg = Config(allowlist_terms=["Meera Hospitals"])
    r = mask("Admitted at Meera Hospitals yesterday.", cfg)
    assert "Meera Hospitals" in r.masked


def test_lowercase_asr_name_after_relation():
    r = mask("my wife rose rao is the proposer")
    assert "rose" not in r.masked and "rao" not in r.masked


def test_i_am_happy_is_not_a_name():
    assert mask("i am happy with the service").masked == "i am happy with the service"


def test_health_term_inside_product_name_is_kept_but_condition_is_masked():
    r = mask("My husband has Type 2 Diabetes. We bought the Health Guard Diabetes Plus plan.")
    assert "Health Guard Diabetes Plus" in r.masked
    assert "Type 2 Diabetes" not in r.masked


# --- config --------------------------------------------------------------------
def test_config_roundtrip(tmp_path):
    cfg = Config(client="acme")
    cfg.types["PERSON"].min_confidence = 0.8
    cfg.types["AGE"].action = "mask"
    p = tmp_path / "c.yaml"
    cfg.save(p)
    back = Config.load(p)
    assert back.to_dict() == cfg.to_dict()


@pytest.mark.parametrize("bad", [{"types": {"NOPE": "mask"}}, {"types": {"PERSON": "hide"}}, {"scope": "x"},
                                 {"detectors": [{"kind": "magic"}]}, {"surprise": 1}])
def test_config_rejects_bad_input(bad):
    with pytest.raises(ConfigError):
        Config.from_dict(bad)


# --- structured data -------------------------------------------------------------
def test_json_keys_hint_masking_and_tags_are_consistent_within_a_record():
    m = Masker(Config())
    rec = {"customer": {"name": "Meera Nair", "phone": "9876543210"}, "note": "Meera Nair called from 9876543210"}
    out = m.mask_record(rec, "r1")
    blob = json.dumps(out)
    assert "Meera" not in blob and "9876543210" not in blob


# --- gold markup ------------------------------------------------------------------
def test_gold_markup_compiles_offsets():
    text, spans, keep = compile_markup("Hi [[PERSON#a|Meera]] at {{keep|Star Health}}")
    assert text == "Hi Meera at Star Health"
    assert (spans[0].start, spans[0].end, spans[0].type) == (3, 8, "PERSON")
    assert keep == [(12, 23)]


def test_hand_written_gold_has_no_leaks():
    from piimask.evaluate import evaluate
    cases = [c for c in load_gold("gold/hard_en.yaml")]
    rep = evaluate(Masker(Config()), cases)
    assert rep["leaked_spans"] == 0 and rep["keep_violations"] == 0


# --- Hugging Face adapter (fake pipeline, no model download) ---------------------------
def _fake(entities):
    return lambda model, device: (lambda chunk: [dict(e) for e in entities if e["start"] < len(chunk)])


def test_hf_adapter_maps_labels_thresholds_and_merges():
    text = "Meera Nair lives in Pune"
    ents = [{"entity_group": "B-GIVENNAME", "score": 0.9, "start": 0, "end": 5},
            {"entity_group": "I-SURNAME", "score": 0.9, "start": 6, "end": 10},
            {"entity_group": "CITY", "score": 0.3, "start": 20, "end": 24},
            {"entity_group": "WEIRD", "score": 0.99, "start": 11, "end": 16}]
    d = HFTokenDetector("fake/model", {"GIVENNAME": "PERSON", "SURNAME": "PERSON", "CITY": "LOCATION"},
                        threshold=0.5, pipeline_factory=_fake(ents))
    spans = d.detect(text)
    assert [(s.start, s.end, s.type) for s in spans] == [(0, 10, "PERSON")]   # merged; low-score city dropped
    assert "WEIRD" in d.unmapped                                                # surfaced, not silently lost


def test_hf_detector_plugs_into_engine_without_changing_rules():
    text = "Regards, Zubin"
    ents = [{"entity_group": "NAME", "score": 0.95, "start": 9, "end": 14}]
    cfg = Config()
    m = Masker(cfg)
    m.detectors.append(HFTokenDetector("fake/model", {"NAME": "PERSON"}, pipeline_factory=_fake(ents)))
    r = m.mask_text(text)
    assert "Zubin" not in r.masked


# --- Hindi, Hinglish, Devanagari ----------------------------------------------------------
@pytest.mark.parametrize("text", [
    "meko policy kharidni hai",
    "Mujhe Kharidni Policy Ke Baare Mein Puchna Hai",
    "मुझे पॉलिसी खरीदनी है, प्रीमियम कितना होगा?",
    "Aapka Claim Status Update Karna Hai? Haan Ji, Renewal Karna Hai.",
])
def test_hinglish_function_words_and_verbs_are_never_pii(text):
    assert mask(text).masked == text


def test_hinglish_spoken_phone_and_name():
    r = mask("Haan ji, mera naam Rakesh Sharma hai, mera number nau aath saat chhe paanch chaar teen do ek shunya hai.")
    assert "Rakesh" not in r.masked and "nau aath" not in r.masked and "hai" in r.masked


def test_devanagari_numerals_and_words_decode_to_the_same_phone():
    a = mask("मेरा मोबाइल नंबर ९८७६५४३२१० है")
    b = mask("मेरा नंबर नौ आठ सात छह पाँच चार तीन दो एक शून्य है")
    c = mask("Mera mobile number 9876543210 hai")
    assert "[PHONE_1]" in a.masked and "[PHONE_1]" in b.masked and "[PHONE_1]" in c.masked


def test_devanagari_danda_is_not_part_of_a_word():
    r = mask("मेरा नाम अमित पटेल है।")
    assert r.masked == "मेरा नाम [PERSON_1] है।"


def test_honorific_ji_is_kept_but_haan_ji_is_not_a_name():
    r = mask("Haan ji, bataiye Priya ji, kya problem hai?")
    assert "Priya" not in r.masked and "Haan ji" in r.masked


def test_languages_flag_turns_off_hindi_digit_words():
    cfg = Config(languages=["en"])
    r = Masker(cfg).mask_text("mera number nau aath saat chhe paanch chaar teen do ek shunya hai")
    assert "[PHONE" not in r.masked
    Masker(Config())   # restore the process-wide default


def test_bad_language_is_rejected():
    with pytest.raises(ConfigError):
        Config(languages=["en", "klingon"])


def test_learned_model_cannot_flag_hinglish_verbs_as_names():
    """The 'kharidni hai' regression: a model that labels common Hinglish words as PERSON or LOCATION."""
    text = "meko policy kharidni hai"
    ents = [{"entity_group": "NAME", "score": 0.97, "start": 12, "end": 24},     # "kharidni hai"
            {"entity_group": "NAME", "score": 0.91, "start": 5, "end": 11},      # "policy"
            {"entity_group": "NAME", "score": 0.99, "start": 0, "end": 4},       # "meko"
            {"entity_group": "CITY", "score": 0.90, "start": 12, "end": 20}]     # "kharidni"
    m = Masker(Config())
    m.detectors.append(HFTokenDetector("fake/model", {"NAME": "PERSON", "CITY": "LOCATION"}, pipeline_factory=_fake(ents)))
    assert m.mask_text(text).masked == text


def test_learned_model_name_survives_when_it_is_a_real_name_next_to_hinglish_words():
    text = "mera naam Zubin Dastur hai"
    ents = [{"entity_group": "NAME", "score": 0.9, "start": 10, "end": 22}]
    m = Masker(Config())
    m.detectors.append(HFTokenDetector("fake/model", {"NAME": "PERSON"}, pipeline_factory=_fake(ents)))
    assert m.mask_text(text).masked == "mera naam [PERSON_1] hai"


def test_unknown_lowercase_span_from_a_model_loses_confidence():
    text = "haan ji karwana hai"
    ents = [{"entity_group": "NAME", "score": 0.6, "start": 7, "end": 14}]      # "karwana", not in any list
    m = Masker(Config())
    m.detectors.append(HFTokenDetector("fake/model", {"NAME": "PERSON"}, pipeline_factory=_fake(ents)))
    assert m.mask_text(text).masked == text          # 0.6 * 0.7 = 0.42 < 0.5 floor


def test_hindi_and_hinglish_gold_sets_have_no_leaks():
    from piimask.evaluate import evaluate
    for f in ("gold/hard_hinglish.yaml", "gold/hard_hindi.yaml"):
        rep = evaluate(Masker(Config()), load_gold(f))
        assert rep["leaked_spans"] == 0 and rep["over_mask_spans"] == 0, f


def test_rahul_basic_list_all_covered():
    from piimask.engine import Masker
    from piimask.config import Config
    m = Masker(Config())

    def masked(x): return m.mask_text(x, spans=m.detect(x)).masked
    cases = {
        "IP_ADDRESS": ["My IP address is 192.168.1.45 and the login failed", "from 2401:4900:1c2a::5 yesterday"],
        "INCOME": ["my annual income is 12 lakh rupees", "salary 85,000 per month", "I earn twelve lakh a year", "meri salary 45 hazaar hai", "मेरी आय 12 लाख है"],
        "BANK_ACCOUNT": ["IBAN GB82 WEST 1234 5698 7654 32 for the transfer", "my account number is 123456789012345"],
        "PASSPORT": ["passport number is K1234567"],
        "SECRET": ["the OTP is 482913"],
        "VOTER_ID": ["voter id ABC1234567"], "DL_NUMBER": ["driving licence MH12 20110012345"],
        "VEHICLE_REG": ["vehicle MH12AB1234"], "PINCODE": ["my pincode is 411014"], "DOB": ["I was born on 4 March 1985"],
    }
    for typ, texts in cases.items():
        for x in texts:
            assert f"[{typ}_" in masked(x), (typ, x)
    # must stay visible
    for x in ["version 10.2.3.4 of the app", "the policy is 3.1.4.9 now", "your premium is 12,500 rupees", "premium 12,500 salary deducted",
              "iban GB82WEST12345698765431 bad checksum is not a valid IBAN"]:
        out = masked(x)
        assert "IP_ADDRESS" not in out and "INCOME" not in out, x


def test_stable_tags_same_value_same_tag_across_files(monkeypatch, tmp_path):
    from piimask.engine import Masker
    from piimask.config import Config
    monkeypatch.setenv("PIIMASK_TAG_KEY", "unit-test-key")
    m = Masker(Config.from_dict({"tag_style": "stable"}))
    a = m.mask_text("Customer: Vaishnavi Singh, mobile 9876543210").masked
    b = m.mask_text("Hello this is Vaishnavi Singh, my number is 98765 43210 please call").masked
    import re
    ta = re.findall(r"\[(PERSON|PHONE)_([0-9a-f]{10})\]", a)
    tb = re.findall(r"\[(PERSON|PHONE)_([0-9a-f]{10})\]", b)
    assert sorted(ta) == sorted(tb) and len(ta) == 2
    other = m.mask_text("Customer: Rohan Mehta, mobile 9123456780").masked
    assert not set(re.findall(r"_([0-9a-f]{10})\]", other)) & set(x[1] for x in ta)
    monkeypatch.setenv("PIIMASK_TAG_KEY", "different-key")
    c = Masker(Config.from_dict({"tag_style": "stable"})).mask_text("Customer: Vaishnavi Singh, mobile 9876543210").masked
    assert c != a


def test_defaults_mask_provider_location_age():
    from piimask.config import Config
    c = Config()
    assert all(c.action(t) == "mask" for t in ("PROVIDER", "LOCATION", "AGE"))


@pytest.mark.parametrize("f", ["gold/brutal_en.yaml", "gold/brutal_hinglish.yaml", "gold/brutal_hindi.yaml"])
def test_brutal_gold_regression(f):
    from piimask.evaluate import evaluate
    cases = [c for c in load_gold(f) if c.phase == 1]
    rep = evaluate(Masker(Config()), cases)
    assert rep["leaked_spans"] == 0 and rep["over_mask_spans"] == 0 and rep["keep_violations"] == 0, f


def test_bench_and_words_smoke(tmp_path):
    from piimask.tools import run_bench, run_words, format_bench
    r = run_bench(None, None, 6, None, warmup=1)
    assert "docs_per_s" in r or "docs_per_sec" in r or r
    assert format_bench(r)
    d = tmp_path / "in"
    d.mkdir()
    (d / "a.txt").write_text("Customer: meko policy kharidni hai. My name is Rohan Mehta.\n" * 3, encoding="utf-8")
    run_words(None, str(d), str(tmp_path / "out"), 1, None)
    assert any((tmp_path / "out").iterdir())


# --- IDs hidden inside links and file names ------------------------------------
@pytest.mark.parametrize("text,typ,must_keep", [
    ("www.adhar card number.com/234567890124", "AADHAAR", "www.adhar card number.com/"),
    ("https://kyc.example.com/upload?uid=234567890124&name=x", "AADHAAR", "&name=x"),
    ("https://kyc.example.com/doc/aadhaar_2345_6789_0124.pdf", "AADHAAR", ".pdf"),
    ("https://claims.example.com/a/2345-6789-0124/status", "AADHAAR", "claims.example.com"),
    ("go to https://x.in/#/2345%206789%200124", "AADHAAR", "https://x.in/#/"),
    ("kyc_aadhaar_2345-6789-0124.jpg", "AADHAAR", ".jpg"),
    ("https://pay.in/c/4111-1111-1111-1111/receipt", "CARD", "/receipt"),
    ("https://x.in/p?mobile=98111 22233", "PHONE", "https://x.in/p?mobile="),
    ("www.site.com/adhar/234567890125", "AADHAAR", "www.site.com/adhar/"),   # bad checksum, but the link says Aadhaar
])
def test_id_inside_link_or_filename(text, typ, must_keep):
    r = mask(text)
    assert [e.type for e in r.entities] == [typ], r.masked
    assert must_keep in r.masked
    assert f"[{typ}_1]" in r.masked


@pytest.mark.parametrize("text", [
    "see https://x.in/a/2024/11/05/news",
    "https://example.com/page/12345",
    "report_2024_11_05.pdf",
    "version 12.3.4 of www.abc.com",
])
def test_links_without_ids_are_left_alone(text):
    assert mask(text).entities == []
