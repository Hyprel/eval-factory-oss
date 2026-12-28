"""Slice 1b hardening: cross-turn context, split-number read-back, Unicode names, model adapters, ISO dates,
false quarantines, per-record batches and the customer policy layer."""
import http.client
import json
import random
import re
import time
import tracemalloc

import pytest

from piimask import Config, FieldPolicy, Masker, QuarantineError
from piimask.config import ConfigError
from piimask.detectors import custom
from piimask.resolve import Allowlist, resolve
from piimask.types import Span
from piimask.detectors.custom import VALUE_SHAPES, compile_safe
from piimask.detectors.agnost_det import AgnostPiiDetector
from piimask.detectors.gliner_det import GlinerDetector

PHONE = "9812345678"


@pytest.fixture(autouse=True)
def _key(monkeypatch, tmp_path):
    monkeypatch.setenv("PIIMASK_TAG_KEY", "unit-test-key")
    monkeypatch.setenv("PIIMASK_TAG_KEY_FILE", str(tmp_path / "tag.key"))


def turns(*texts):
    return [{"role": "assistant" if i % 2 == 0 else "user", "content": t} for i, t in enumerate(texts)]


def reply(question, answer, config=None):
    return Masker(config).mask_conversation(turns(question, answer))["turns"][1]["content"]


# -- 1. two-turn window ------------------------------------------------------
@pytest.mark.parametrize("question,answer", [
    ("What is the OTP?", "482913"), ("What is your CVV?", "482"), ("What is your date of birth?", "18/07/1986"),
    ("What is your date of birth?", "1986-07-18"), ("What is your PIN code?", "560034"),
    ("What is your policy number?", "74156462"), ("What is your account number?", "9073301859371"),
    ("Account number please.", "9073301859371"),
])
def test_bare_reply_takes_the_cue_of_the_question(question, answer):
    assert answer not in reply(question, answer)


def test_uncued_and_stale_cue_numbers_are_left_alone():
    assert reply("How many items?", "482") == "482"
    out = Masker().mask_conversation(turns("What is your CVV?", "later", "a", "b", "c", "How many items?", "482"))
    assert out["turns"][-1]["content"] == "482"


@pytest.mark.parametrize("wrap", [False, True], ids=["list", "json-string"])
def test_message_lists_inside_records_are_masked_as_conversations(wrap):
    messages = turns("What is the OTP?", "482913")
    messages[1]["id"] = "m-1"
    prompt = {"messages": messages}
    record = {"gen_ai.prompt": json.dumps(prompt) if wrap else prompt, "tool.name": "lookup"}
    out = Masker().mask_record(record, fail_closed=True)["data"]
    got = out["gen_ai.prompt"]
    got = (json.loads(got) if wrap else got)["messages"]
    assert "482913" not in got[1]["content"] and got[1]["id"] == "m-1" and got[1]["role"] == "user"
    assert list(got[1]) == ["role", "content", "id"] and out["tool.name"] == "lookup"


# -- 2. read-back ------------------------------------------------------------
def split(echo):
    return [t["text"] for t in Masker().mask_conversation(
        [{"speaker": "c", "text": "98765"}, {"speaker": "a", "text": echo}, {"speaker": "c", "text": "43210"}])["turns"]]


def test_read_back_does_not_break_a_split_number():
    first, echo, last = split("Got 98765, go on")
    assert "98765" not in first + echo and "43210" not in last


def test_an_unrelated_number_still_breaks_the_chain():
    assert split("Got 11111, go on") == ["98765", "Got 11111, go on", "43210"]


# -- 3. Unicode names --------------------------------------------------------
@pytest.mark.parametrize("name", ["Nguyễn", "Åkesson", "Adébáyọ̀", "પ્રકાશ", "முருகன்", "రాజేష్", "রহিম", "ರಮೇಶ್", "രാജൻ"])
def test_whole_name_is_masked_in_any_script(name):
    assert Masker().mask_text(f"My name is {name}.").masked == "My name is [PERSON_1]."


# -- 4. model adapters -------------------------------------------------------
def test_gliner_asks_for_person():
    class Model:
        def predict_entities(self, text, labels, threshold):
            assert "person" in labels
            return [{"start": 0, "end": 4, "label": "person", "score": 0.9}]

    assert [s.type for s in GlinerDetector("m", model_factory=lambda _: Model()).detect("Ravi")] == ["PERSON"]


def test_agnost_labels_map_to_piimask_types():
    text = "Ravi 10.0.0.1 4111111111111111 x9"

    class Model:
        def redact(self, t, return_scores):
            return t, [(0, 4, "NAME", 0.9), (5, 13, "ONLINE_ID", 0.9), (14, 30, "ID_NUMBER", 1.0), (31, 33, "SECRET", 0.1)]

    spans = AgnostPiiDetector(model_factory=lambda _: Model()).detect(text)
    assert [s.type for s in spans] == ["PERSON", "IP_ADDRESS", "CARD"]
    assert Config(detectors=[{"kind": "agnost"}]).detectors[0]["kind"] == "agnost"


# -- 5. ISO dates and "number please" ---------------------------------------
@pytest.mark.parametrize("date", ["1986-07-18", "1986/07/18", "1986-07-18T00:00:00Z"])
def test_year_first_date_of_birth(date):
    assert date not in Masker().mask_text(f"my date of birth is {date}").masked


@pytest.mark.parametrize("sep", [" ", "\n"])
def test_number_please_cues_the_value(sep):
    assert "9073301859371" not in Masker().mask_text(f"Account number please.{sep}9073301859371").masked


# -- 6. false quarantines ----------------------------------------------------
@pytest.mark.parametrize("value", [
    "claude-haiku-4-5-20251001", "claude-sonnet-4-5-20250929", "gpt-4o-2024-08-06", "gemini-2.5-pro-2025-05-06",
    "1234567890abcdef1234567890abcdef12345678",
])
def test_model_ids_and_commit_shas_are_not_quarantined(value):
    record = {"note": f"ran {value} today"}
    assert Masker().mask_record(record, fail_closed=True)["data"] == record


@pytest.mark.parametrize("value", [
    "claude-haiku-9812345678-20251001", "0000000000000000000000000000009812345678", "ab4111111111111111cdefabcdefabcdefabcdef",
])
def test_numbers_dressed_as_ids_are_still_caught(value):
    try:
        out = Masker().mask_record({"note": value}, fail_closed=True)["data"]["note"]
    except QuarantineError:
        return
    assert out != value


def test_batch_quarantines_only_the_doubtful_record():
    out = Masker().mask_batch([{"a": f"call me at {PHONE}"}, {"a": "invoice number 220481937745"}], fail_closed=True)
    assert [r["id"] for r in out["results"]] == ["0"]
    assert out["quarantined"][0]["index"] == 1 and out["quarantined"][0]["suspects"] == [{"type": "LONG_NUMBER", "count": 1}]
    assert "220481937745" not in json.dumps(out) and PHONE not in json.dumps(out)


# -- 7. customer policy layer ------------------------------------------------
RULES = {
    "custom_patterns": [{"name": "employee", "type": "EMP_ID", "pattern": r"EMP-\d{5}"}],
    "context_rules": [{"name": "mrn", "type": "MRN", "cues": ["medical record"], "value_shape": "alphanumeric"}],
}


def test_custom_pattern_and_context_rule_across_turns():
    got = reply("What is your medical record?", "AB12345 for EMP-12345, thanks", Config.from_dict(RULES))
    assert got == "[MRN_1] for [EMP_ID_1], thanks"
    assert Masker(Config.from_dict(RULES)).mask_text("medical record unknown").masked == "medical record unknown"
    assert Masker().mask_text("EMP-12345").masked == "EMP-12345"           # another masker is unaffected


def test_custom_types_can_be_kept_allowlisted_and_hinted():
    kept = Config.from_dict(RULES | {"types": {"EMP_ID": "keep"}})
    assert Masker(kept).mask_record({"a": "EMP-12345"}, fail_closed=True)["data"]["a"] == "EMP-12345"
    allowed = Config.from_dict(RULES | {"allowlist": {"terms": ["EMP-12345"]}})
    assert Masker(allowed).mask_text("EMP-12345").masked == "EMP-12345"
    hinted = Config.from_dict({"key_hints": {"badge": "BADGE"}})
    assert Masker(hinted).mask_record({"badge": "q7"})["data"]["badge"] == "[BADGE_1]"


def test_a_narrow_rule_never_exposes_the_rest_of_a_longer_value():
    cfg = Config.from_dict({"custom_patterns": [{"name": "tail", "type": "TAIL", "pattern": r"5678"}]})
    assert "98123" not in Masker(cfg).mask_text(f"my phone number is {PHONE}").masked


def test_rules_round_trip():
    cfg = Config.from_dict(RULES)
    assert Config.from_dict(json.loads(json.dumps(cfg.to_dict()))).to_dict() == cfg.to_dict()


@pytest.mark.parametrize("pattern", ["(a+)+", "(.*)*", r"(\w+)+", "([a-z]+)*", "x*", "(", "a" * 501])
def test_unsafe_patterns_are_rejected(pattern):
    with pytest.raises(ConfigError):
        Config.from_dict({"custom_patterns": [{"name": "p", "type": "PP", "pattern": pattern}]})


def test_bad_type_names_are_rejected():
    for bad in ({"custom_patterns": [{"name": "p", "type": "lower", "pattern": "a1"}]}, {"types": {"UNDECLARED": "keep"}}):
        with pytest.raises(ConfigError):
            Config.from_dict(bad)


def test_http_per_record_quarantine_and_per_request_rules(start_server):
    port = start_server("detectors: []\n")
    body = {"records": [{"a": "hello"}, {"a": f"call me at {PHONE}"}], "quarantine_mode": "per_record"}
    status, text = _http(port, "POST", "/v1/mask/records", body, API_TOKEN)
    assert status == 200 and PHONE not in text
    assert [q["index"] for q in json.loads(text)["quarantined"]] == [1]


    def post(path, payload, cookie=""):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json", "Cookie": cookie})
        r = conn.getresponse()
        return r.status, r.getheader("Set-Cookie", ""), json.loads(r.read())

    cookie = post("/api/login", {"username": "admin", "password": "correct-horse-battery"})[1].split(";")[0]
    masked = post("/api/mask", {"text": "EMP-12345", "config": RULES}, cookie)[2]["masked"]
    assert masked == "[EMP_ID_1]"
    assert post("/api/mask", {"text": "EMP-12345"}, cookie)[2]["masked"] == "EMP-12345"     # nothing carried over


# -- 8. review regressions ----------------------------------------------------
def survives(record, *secrets):
    """True when strict masking returns any of ``secrets``; a quarantine counts as safe."""
    try:
        out = json.dumps(Masker().mask_record(record, fail_closed=True)["data"])
    except QuarantineError:
        return False
    return any(s in out for s in secrets)


@pytest.mark.parametrize("record,secret", [
    ({"note": "my phone is gpt-98-76-54-32-10-20240101"}, "98-76-54-32-10"),
    ({"note": "my phone is gpt-41-11-11-11-11-11-20240101"}, "41-11-11-11-11-11"),
    ({"note": "my phone is 9812345678abcdefabcdefabcdefabcdefabcdef"}, "9812345678"),
    ({"note": "234123412346abcdefabcdefabcdefabcdefabcd"}, "234123412346"),
    ({"note": "abcdef2223003122003222abcdefabcdefabcdef"}, "2223003122003222"),
    ({"note": "a123456789bcdefabcdefabcdefabcdefabcdefa"}, "123456789"),
    ({"gen_ai.request.model": "gpt-98-76-54-32-10-20240101"}, "98-76-54-32-10"),
])
def test_numbers_smuggled_through_the_id_allowlist(record, secret):
    assert not survives(record, secret)


@pytest.mark.parametrize("value", [
    "33826c9a5d7e001ea25e90fd2927e72ffc0f27d5", "fe3e215da2b0ccea8721e3d6b9a94a7861e16764",
    "claude-haiku-4-5-20251001", "gpt-4o-2024-08-06",
])
def test_real_shas_and_dated_models_stay_clean(value):
    for key in ("note", "gen_ai.request.model"):
        assert Masker().mask_record({key: value}, fail_closed=True)["data"] == {key: value}


@pytest.mark.parametrize("pattern", [
    "(a|a)+$", "(a|aa)+$", r"(?:\d|\d\d)+X", r"(?:\d\d?)+X", r"(?:EMP|EMP-?)+\d{5}$", r"(\d+){10}X", r"(\d+){1,10}X",
    r"(x)?(?(1)y|(a+)+$)", r"\d*\d*\d*\d*\d*X", "([", r"(a)\1", "(a+)+$", r"(\d*)(\d*)X", "(?P<9812345678>x)",
])
def test_backtracking_patterns_are_rejected_without_quoting_them(pattern):
    with pytest.raises(ConfigError) as e:
        Config.from_dict({"custom_patterns": [{"name": "p", "type": "PP", "pattern": pattern}]})
    assert "9812345678" not in str(e.value) and e.value.__cause__ is None


@pytest.mark.parametrize("pattern", [
    r"\bEMP-\d{5}\b", r"(?:\d{4}-){3}\d{4}", r"\bQHI/\d{4}/\d{7}\b", r"LN-?\d+", r"[A-Z]{2,4}-\d{3,8}",
    r"\b(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9\-]{5,20}\b", r"\b\d{4,16}\b",
])
def test_ordinary_patterns_still_compile(pattern):
    Config.from_dict({"custom_patterns": [{"name": "p", "type": "PP", "pattern": pattern}]})


def test_context_rules_scale_with_many_cues():
    cfg = Config.from_dict({"context_rules": [{"name": "c", "type": "CRN", "cues": ["crn"], "value_shape": "digits"}]})
    detector = Masker(cfg).custom

    def seconds(n):
        text = "crn " * n + "x" * 200 + " 12345" * n     # no value is near a cue: the old scan was cues x values
        start = time.perf_counter()
        assert detector.detect(text) == []
        return time.perf_counter() - start

    assert seconds(20000) < 2


@pytest.mark.parametrize("pattern,text", [
    (r"is \d{5}", "my phone number is 98123 45678"), (r"\d{5} thanks", "my phone number is 98123 45678 thanks"),
])
def test_partly_overlapping_rule_never_cuts_a_masked_value(pattern, text):
    cfg = Config.from_dict({"custom_patterns": [{"name": "p", "type": "PP", "pattern": pattern}]})
    assert not re.search(r"\d", re.sub(r"\[[A-Z_]+_\d+\]", "", Masker(cfg).mask_text(text).masked))


@pytest.mark.parametrize("lines", [
    ["My phone is 98765", "Got 98765, and 5 more digits?", "43210"],
    ["My phone is 98765", "Got 98765", "43210", "Got 43210"],
])
def test_read_back_fragments_are_masked(lines):
    speakers = ["c", "a", "c", "a"]
    out = Masker().mask_conversation([{"speaker": s, "text": t} for s, t in zip(speakers, lines)], fail_closed=True)
    assert not any(part in t["text"] for t in out["turns"] for part in ("98765", "43210"))


@pytest.mark.parametrize("qmode", ["per-record", "PER_RECORD", "bogus", 5, ["x"], None])
def test_http_unknown_quarantine_mode_is_400(start_server, qmode):
    port = start_server("detectors: []\n")
    status, text = _http(port, "POST", "/v1/mask/records", {"records": [], "quarantine_mode": qmode}, API_TOKEN)
    assert status == 400 and "quarantine_mode" in text


@pytest.mark.parametrize("record,masked", [
    ({"text": "dob job ran\n2024-03-05T10:11:12Z INFO started"}, False),
    ({"text": "Customer DOB verified\n2024-03-05T10:11:12Z INFO next"}, False),
    ({"text": "dob job ran\n2024-03-05T10:11:12Z level=info started"}, False),
    ({"text": "Date of birth\n1990-05-14T18:30:00.000Z"}, True),
    ({"text": "DOB\n1990-05-14T18:30:00Z"}, True),
    ({"text": "dob 1990-05-14T10:11:12Z INFO"}, True),
    ({"text": "What is your date of birth?\n1990-05-14T10:11:12Z"}, True),
    ({"text": "dob 1990-05-14T10:11:12Z"}, True),
    ({"text": "dob field checked\n1990-05-14T00:00:00Z"}, True),
    ({"text": "dob field checked\n1990-05-14"}, True),
])
def test_log_timestamps_near_a_birth_cue(record, masked):
    out = Masker().mask_record(record)["data"]["text"]
    assert bool(re.search(r"(1990|2024)-\d\d-\d\d", out)) is not masked


def test_list_style_content_gets_cross_turn_context():
    messages = [{"role": "assistant", "content": [{"type": "text", "text": "What is the OTP?"}]},
                {"role": "user", "content": [{"type": "image", "url": "a.png"}, {"type": "text", "text": "482913"}]}]
    for got in (Masker().mask_record({"messages": messages}, fail_closed=True)["data"]["messages"],
                Masker().mask_conversation(messages, fail_closed=True)["turns"]):
        assert "482913" not in json.dumps(got)
        assert got[1]["content"][0] == {"type": "image", "url": "a.png"}
        assert list(got[1]["content"][1]) == ["type", "text"] and list(got[1]) == ["role", "content"]


def test_key_hints_add_to_the_defaults():
    hints = Config.from_dict({"key_hints": {"nominee_ref": "NOMINEE_REF"}}).key_hints
    assert hints["nominee_ref"] == "NOMINEE_REF" and {hints["name"], hints["phone"], hints["dob"]} == {"PERSON", "PHONE", "DOB"}


BAD_CONFIGS = [
    {"key_hints": []}, {"key_hints": {"a": ["x"]}}, {"types": []}, {"types": {"PHONE": 5}},
    {"types": {"PHONE": {"min_confidence": "x"}}}, {"allowlist": {"terms": 5}}, {"detectors": 5}, {"detectors": ["x"]},
    {"detectors": [{"kind": []}]}, {"languages": [["en"]]}, {"languages": 5}, {"skip_keys": 5}, {"only_keys": [1]},
    {"common_words": "x"}, {"default_min_confidence": True}, {"custom_patterns": 5},
    {"custom_patterns": [{"name": "p", "type": ["PP"], "pattern": "a1"}]},
    {"custom_patterns": [{"name": "p", "type": "PP", "pattern": "a1", "confidence": True}]},
    {"context_rules": [{"name": "c", "type": "CRN", "cues": ["crn"], "value_shape": []}]},
]


@pytest.mark.parametrize("bad", BAD_CONFIGS)
def test_wrongly_typed_config_fields_raise_config_error(bad):
    with pytest.raises(ConfigError):
        Config.from_dict(bad)


def test_http_wrongly_typed_config_is_400(start_server):
    port = start_server("detectors: []\n")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    conn.request("POST", "/api/login", json.dumps({"username": "admin", "password": "correct-horse-battery"}))
    r = conn.getresponse()
    r.read()
    cookie = r.getheader("Set-Cookie").split(";")[0]
    for bad in [*BAD_CONFIGS, {"key_hints": {"a": ["x"]}}, [1], "x"]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", "/api/mask", json.dumps({"text": "hi", "config": bad}), {"Cookie": cookie})
        r = conn.getresponse()
        assert r.status == 400, bad
        r.read()


@pytest.mark.parametrize("question", ["Please share your date of birth.", "Date of birth please"])
def test_utc_midnight_in_india_reply_is_a_birth_date(question):
    assert reply(question, "1990-05-14T18:30:00.000Z") == "[DOB_1]"


ROUND_TWO = [
    r"\d?" * 40 + r"\dX", r"\d{0,2}" * 30 + "X", r"(?:\d|\d\d|\d\d\d)" * 20 + "X", r"\d{1,10}\d" * 12 + "X",
    r"(?:\d+|x)" * 5 + "X", r"\d+\d\d+\d\d+X", r"\d+(?:\d|x)\d+(?:\d|x)\d+X",
]


@pytest.mark.parametrize("pattern", ROUND_TWO)
def test_repeats_that_add_up_are_rejected(pattern):
    with pytest.raises(ConfigError):
        Config.from_dict({"custom_patterns": [{"name": "p", "type": "PP", "pattern": pattern}]})


@pytest.mark.parametrize("pattern", [
    r"LN-\d{6}", r"POL-[A-Z]{2}-\d{6,10}", r"CLM-\d{4}-\d{6}", r"ACCT-\d{8,12}", r"[A-Z]{2,4}-\d{4,8}-[A-Z]{1,3}",
    *VALUE_SHAPES.values(),
])
def test_banking_patterns_still_compile(pattern):
    compile_safe(pattern)


def test_a_slow_pattern_times_out_and_quarantines(monkeypatch):
    monkeypatch.setattr(custom, "_backtracks", lambda tree: False)     # as if the load-time check had missed it
    cfg = Config.from_dict({"custom_patterns": [{"name": "p", "type": "PP", "pattern": r"(a|aa)+$"}]})
    text = "a" * 5000 + "!"
    start = time.perf_counter()
    with pytest.raises(RuntimeError, match="^custom pattern timed out$"):
        custom.CustomDetector(cfg.custom_patterns, [], timeout=0.05).detect(text)
    with pytest.raises(QuarantineError) as e:
        Masker(cfg).mask_record({"a": text}, fail_closed=True)
    assert time.perf_counter() - start < 2 and "aaaa" not in str(e.value)


@pytest.mark.parametrize("pattern,text,leaked", [
    (r"[A-Z][a-z]+-\d{4}", "my name is Rahul Sharma-4432", ["Rahul", "Sharma", "4432"]),
    (r"is \d{5}", "my phone number is 98123 45678", ["98123", "45678"]),
    (r"\d{5} thanks", "my phone number is 98123 45678 thanks", ["98123", "45678"]),
])
def test_crossing_rule_masks_the_union(pattern, text, leaked):
    cfg = Config.from_dict({"custom_patterns": [{"name": "p", "type": "PP", "pattern": pattern}]})
    out = Masker(cfg).mask_text(text).masked
    assert not any(part in out for part in leaked), out


def test_crossing_rule_of_a_built_in_type_and_a_keep_rule():
    rule = {"name": "p", "type": "PHONE", "pattern": r"45678 ext \d{3}"}
    out = Masker(Config.from_dict({"custom_patterns": [rule]})).mask_text("my phone number is 98123 45678 ext 204").masked
    assert not re.search(r"\d", re.sub(r"\[[A-Z_]+_\d+\]", "", out)), out
    keep = Config.from_dict({"custom_patterns": [{"name": "p", "type": "PP", "pattern": r"is \d{5} \d{5} ok"}],
                             "types": {"PP": "keep"}})
    assert "98123" not in Masker(keep).mask_text("my phone number is 98123 45678 ok").masked


@pytest.mark.parametrize("kind", ["input_text", "output_text"])
def test_responses_api_text_blocks_are_masked(kind):
    messages = [{"role": "assistant", "content": [{"type": kind, "text": "What is the OTP?"}]},
                {"role": "user", "content": [{"type": kind, "text": "482913"}]}]
    assert "482913" not in json.dumps(Masker().mask_conversation(messages, fail_closed=True)["turns"])


def test_read_back_in_a_later_block_of_a_reply_is_masked():
    block = lambda t: {"type": "text", "text": t}
    messages = [{"role": "user", "content": "My phone is 98765"}, {"role": "assistant", "content": "Go on"},
                {"role": "user", "content": "43210"},
                {"role": "assistant", "content": [block("Sure"), block("Got"), block("43210")]}]
    out = Masker().mask_conversation(messages, fail_closed=True)["turns"]
    assert "43210" not in json.dumps(out) and "98765" not in json.dumps(out)


def test_http_wrongly_typed_body_is_400(start_server):
    port = start_server("detectors: []\n")

    def post(path, raw, cookie=""):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", path, raw, {"Cookie": cookie})
        r = conn.getresponse()
        r.read()
        return r

    cookie = post("/api/login", json.dumps({"username": "admin", "password": "correct-horse-battery"})
                  ).getheader("Set-Cookie").split(";")[0]
    for bad in ([], 5, None):
        for path in ("/api/mask", "/api/eval"):
            assert post(path, json.dumps(bad), cookie).status == 400, (path, bad)
    for text in (5, None, ["a"], {"a": 1}):
        assert post("/api/mask", json.dumps({"text": text}), cookie).status == 400, text
    for config in ([], "", 0):
        assert post("/api/mask", json.dumps({"text": "hi", "config": config}), cookie).status == 400, config


# -- 9. overlapping rules, pattern size, eval input ----------------------------
EMP = {"name": "emp", "type": "EMP_ID", "pattern": r"[A-Z][a-z]+-\d{4}"}
BRANCH = {"name": "branch", "type": "BRANCH_REF", "pattern": r"\d{4}/[A-Z]{3}/\d{4}/\d{6}/[A-Z]{4}"}
CASE = "my name is Rahul Sharma-4432/PUN/2024/123123/ABCD"
NAME = ("Rahul", "Sharma")


def rules(*patterns, **extra):
    return {"custom_patterns": list(patterns), **extra}


@pytest.mark.parametrize("fail_closed", [False, True])
@pytest.mark.parametrize("config,text,secrets", [
    (rules(EMP, BRANCH), CASE, NAME + ("4432", "123123")),
    (rules(BRANCH, EMP), CASE, NAME + ("4432", "123123")),
    (rules(BRANCH, context_rules=[{"name": "emp", "type": "EMP_ID", "cues": ["my name is"], "value_shape": "custom",
                                   "pattern": EMP["pattern"]}]), CASE, NAME + ("4432", "123123")),
    (rules(EMP, BRANCH, types={"BRANCH_REF": "keep"}), CASE, NAME + ("4432",)),
    (rules({"name": "b", "type": "BANK_REF", "pattern": r"[A-Z][a-z]+ HDFC"}, types={"IFSC": "keep"}),
     "my name is Rahul Sharma HDFC0001234", NAME),
    (rules({"name": "a", "type": "AA", "pattern": r"is \d{5}"}, {"name": "b", "type": "BB", "pattern": "phone number is"}),
     "my phone number is 98123 45678", ("98123", "45678")),
])
def test_overlapping_rules_and_keeps_never_expose_masked_values(config, text, secrets, fail_closed):
    out = json.dumps(Masker(Config.from_dict(config)).mask_record({"t": text}, fail_closed=fail_closed)["data"])
    assert not any(s in out for s in secrets), out


@pytest.mark.parametrize("pattern,text,secrets", [
    ("Apollo Hospital", "vehicle MH12AB1234 Apollo Hospital", ("MH12AB1234", "Apollo", "Hospital")),
    ("Apollo Hospital", "PAN ABCPE1234F Apollo Hospital", ("ABCPE1234F", "Apollo", "Hospital")),
    (r"\+91 \d{5}", "reach me on +91 98123 45678@paytm", ("98123", "45678", "paytm")),
])
def test_rule_inside_a_built_in_span_that_crosses_another_leaks_nothing(pattern, text, secrets):
    cfg = Config.from_dict(rules({"name": "p", "type": "PP", "pattern": pattern}))
    out = json.dumps(Masker(cfg).mask_record({"t": text}, fail_closed=True)["data"])
    assert not any(s in out for s in secrets), out


def test_every_built_in_masked_character_stays_masked_beside_random_rules():
    cfg = Config.from_dict({"custom_patterns": [{"name": "m", "type": "CM", "pattern": "zz1"},
                                                {"name": "k", "type": "CK", "pattern": "zz2"}],
                            "types": {"CK": "keep", "IFSC": "keep"}})
    text, allow, rng = "q" * 80, Allowlist([], use_default=False), random.Random(7)

    def span(type_, source, priority):
        a = rng.randrange(0, 70)
        return Span(a, a + rng.randrange(1, 11), type_, 0.95, source, priority)

    chars = lambda spans: {i for s in spans for i in range(s.start, s.end)}
    for trial in range(3000):
        built_in, at = [], rng.randrange(0, 8)
        while at < 70:                      # everything may overlap everything
            end = at + rng.randrange(1, 11)
            built_in.append(Span(at, end, rng.choice(["PHONE", "EMAIL", "PAN", "ADDRESS"]), 0.95, "pattern",
                                 rng.choice([50, 80, 100])))
            at = max(0, end + rng.randrange(-6, 12))
        spans = built_in + [span("IFSC", "pattern", 100) for _ in range(rng.randrange(3))]
        spans += [span("CM", rng.choice(["custom-pattern", "context-rule"]), rng.choice([90, 95])) for _ in range(rng.randrange(5))]
        spans += [span("CK", "custom-pattern", 95) for _ in range(rng.randrange(3))]
        rng.shuffle(spans)
        got = resolve(text, spans, cfg, allow)
        masked = {i for s in got if cfg.action(s.type) == "mask" for i in range(s.start, s.end)}
        components = []                     # connected overlap groups of the masked inputs
        for s in sorted((s for s in spans if cfg.action(s.type) == "mask"), key=lambda s: s.start):
            if components and s.start < max(o.end for o in components[-1]):
                components[-1].append(s)
            else:
                components.append([s])
        required = chars(s for group in components if any(s.type == "CM" for s in group) for s in group)
        # built-in values that neither cross nor touch another built-in value are kept too, rule or no rule
        required |= chars(s for s in built_in
                          if not any(o is not s and o.start <= s.end and s.start <= o.end for o in built_in))
        missing = required - masked
        assert not missing, (trial, sorted(missing), spans)


HUGE = [r"\d{100000000}", r"\d{0,100000000}", r"(?:(?:a{300}){300}){300}", r"(?:a{1000}){1000}", r"(?:a|b{100000000})",
        # empty groups must not multiply the count down to zero, and nested groups count too
        r"(?:(?:(?:(?:(){1000}){10}){10}){10}){10}a", r"(?:(?:(?:(){1000}){10}){10}){10}a",
        r"(?:(?:(?:(?:(?P<n>){1000}){10}){10}){10}){10}a", "(" * 240 + "a" + ")" * 240 + "{1000}"]
# read as literals by ``re`` and as repeats by ``regex``
DISGUISED = [(r"(?:a{ 300 }){ 300 }", "x"), (r"(?x)(?:a{300 }){300 }", ""), ("(?:a{3#\n00}){3#\n00}", "x"),
             ("(?:a{300})\u00a0{300}", "x"), (r"[[:alpha:][](?:a{300}){300}]", "")]


@pytest.mark.parametrize("pattern,flags", [(p, "") for p in HUGE] + DISGUISED)
def test_patterns_that_unroll_too_far_are_rejected_before_compiling(pattern, flags):
    rule = {"name": "p", "type": "PP", "pattern": pattern, "flags": flags}
    tracemalloc.start()
    started = time.monotonic()
    try:
        with pytest.raises(ConfigError):
            Config.from_dict(rules(rule))
        elapsed, peak = time.monotonic() - started, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert elapsed < 0.2 and peak < 2_000_000, (elapsed, peak)


@pytest.mark.parametrize("pattern,flags", [(r"a{1000}", ""), (r"EMP - \d{4,8}  # id", "x"), (r"ID[:\s]\d{6}", ""),
                                           (r"\{\d{4}\}", "x")])
def test_large_but_bounded_patterns_still_compile(pattern, flags):
    compile_safe(pattern, flags)


def test_http_oversized_patterns_and_bad_gold_are_400(start_server):
    port = start_server("detectors: []\n")

    def post(path, payload, cookie=""):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", path, json.dumps(payload), {"Cookie": cookie})
        r = conn.getresponse()
        return r.status, r.getheader("Set-Cookie", ""), r.read()

    cookie = post("/api/login", {"username": "admin", "password": "correct-horse-battery"})[1].split(";")[0]
    for pattern in HUGE:
        config = rules({"name": "p", "type": "PP", "pattern": pattern})
        assert post("/api/mask", {"text": "hi", "config": config}, cookie)[0] == 400, pattern
    for gold in (5, [[1]], "x", None):
        status, _, body = post("/api/eval", {"gold": gold}, cookie)
        assert status == 400 and json.loads(body) == {"error": "gold must be a list of strings"}, gold


# -- 10. values that cross the turn boundary, and record keys -------------------
ACCT = {"name": "acct", "type": "ACCT", "pattern": r"\b\d{4}[\s-]?\d{4}\b"}


def masked_chars(messages, config, turn):
    """Letters and digits of one turn that end up masked."""
    out = Masker(Config.from_dict(config)).mask_conversation(messages)
    text = messages[turn]["content"]
    return {i for e in out["entities"] if e["path"] == f"turns[{turn}].content" and e["action"] == "mask"
            for i in range(e["start"], e["end"]) if text[i].isalnum()}


def test_rule_match_that_starts_in_the_question_masks_the_whole_reply():
    messages = turns("Please share the account number linked to card ending 1234", "5678 9012 3456")
    got = Masker(Config.from_dict(rules(ACCT))).mask_conversation(messages, fail_closed=True)["turns"][1]["content"]
    assert not any(d in got for d in ("5678", "9012", "3456")), got


def test_window_match_never_exposes_what_the_reply_alone_masks():
    rule = {"name": "a", "type": "ACCT", "pattern": r"\d{4}[\s-]?\d{4}"}
    messages = turns("Is your code 1234", "567890123456")
    alone = masked_chars(messages[1:], rules(rule), 0)
    assert alone and alone <= masked_chars(messages, rules(rule), 1)
    assert "5678" not in reply("Is your code 1234", "567890123456", Config.from_dict(rules(rule)))


def test_a_custom_rule_never_unmasks_anything_across_turns():
    rng = random.Random(11)
    words = ["account number", "card ending", "Is your code", "OTP", "my phone is", "pin code", "and", "ok", "-"]
    number = lambda: "".join(rng.choice("0123456789") for _ in range(rng.choice([3, 4, 4, 5, 6, 8, 10, 12])))

    def say():
        return " ".join(number() if rng.random() < 0.55 else rng.choice(words) for _ in range(rng.randrange(1, 5)))

    for trial in range(400):
        messages = turns(*[say() for _ in range(rng.choice([2, 2, 3]))])
        last = len(messages) - 1
        required = masked_chars(messages[last:], rules(ACCT), 0) | masked_chars(messages, {}, last)
        missing = required - masked_chars(messages, rules(ACCT), last)
        assert not missing, (trial, sorted(missing), messages)


def test_rule_match_that_overlaps_a_split_number_keeps_the_rest_of_the_match():
    rule = {"name": "r", "type": "REF", "pattern": "43210 ref KQZ"}
    out = Masker(Config.from_dict(rules(rule))).mask_conversation(
        [{"speaker": "c", "text": "98765"}, {"speaker": "a", "text": "go on"}, {"speaker": "c", "text": "43210 ref KQZ"}],
        fail_closed=True)["turns"]
    assert not any(x in out[2]["text"] for x in ("43210", "ref", "KQZ")), out


KEPT_PHONE = {"types": {"PHONE": "keep"}}


@pytest.mark.parametrize("config,first,middle,last,tag", [
    (KEPT_PHONE, "9876", "Please tell me the OTP", "OTP 543210", "[SECRET_1]"),
    (KEPT_PHONE, "9876", "Please tell me the OTP", "543210", "[SECRET_1]"),
    (rules({"name": "r", "type": "REF", "pattern": r"\b\d{6}\b"}, **KEPT_PHONE), "9876", "go on", "543210", "[REF_1]"),
    (rules({"name": "r", "type": "REF", "pattern": "43210 ref KQZ"}, **KEPT_PHONE), "98765", "go on", "43210 ref KQZ",
     "[REF_1]"),
])
def test_a_kept_split_number_never_beats_a_masked_span(config, first, middle, last, tag):
    out = Masker(Config.from_dict(config)).mask_conversation(turns(first, middle, last), fail_closed=True)["turns"]
    assert tag in out[2]["content"] and last.split("OTP ")[-1] not in out[2]["content"], out


def test_a_kept_split_number_never_unmasks_anything_the_turn_alone_masks():
    rng = random.Random(23)
    six = {"name": "six", "type": "REF", "pattern": r"\b\d{6}\b"}
    tail = {"name": "tail", "type": "TAIL", "pattern": r"\d{4} ref"}
    digits = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    exercised = 0
    for trial in range(300):
        config = rules(*rng.choice([(), (six,), (tail,), (six, tail)]), **KEPT_PHONE)
        head = rng.choice([4, 5])
        first = rng.choice(["", "my number is "]) + rng.choice("6789") + digits(head - 1)
        middle = rng.choice(["Please tell me the OTP", "go on", "What is your CVV?", "account number please"])
        answer = rng.choice(["", "OTP ", "pin code ", "account number "]) + digits(10 - head) + rng.choice(["", " ref KQZ"])
        messages = turns(first, middle, answer)
        required = masked_chars(messages[2:], config, 0)
        missing = required - masked_chars(messages, config, 2)
        assert not missing, (trial, sorted(missing), config, messages)
        exercised += bool(required)
    assert exercised >= 100, exercised


@pytest.mark.parametrize("key,config,secret", [
    ("note 1: Apollo Hospital", rules({"name": "a", "type": "ORG", "pattern": "Apollo"}), "Apollo"),
    ("mobile 9812345678", {"context_rules": [{"name": "m", "type": "MOB", "cues": ["mobile"], "value_shape": "digits"}]},
     PHONE),
])
def test_rule_matches_in_record_keys_are_masked_not_dropped(key, config, secret):
    data = Masker(Config.from_dict(config)).mask_record({key: "x"}, fail_closed=True)["data"]
    assert len(data) == 1 and secret not in json.dumps(data), data


from test_trace_safe_contract import API_TOKEN, _http, start_server  # noqa: E402,F401  (server fixture)


@pytest.mark.parametrize("unit,size", [
    ("a", 100_000),       # spoken-email local part and the file-name pattern
    ("1", 100_000),       # the amount-before-income-word pattern
    ("a-", 40_000),       # the honorific name pattern
    ("a-", 100_000),      # the schemeless link pattern
    ("\u0967", 40_000),   # Devanagari digits in the git-SHA lookahead
])
def test_long_unbroken_input_is_scanned_in_linear_time(unit, size):
    text = (unit * size)[:size]
    masker = Masker()
    start = time.perf_counter()
    masker.mask_text(text)
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize("host", ["my_app.example.com", "my_shop-store.in", "\u00e9a-shop.com"])
@pytest.mark.parametrize("path,kind", [
    ("4111%201111%201111%201111", "CARD"),
    ("2345_6789_0124", "AADHAAR"),
    ("mobile/98123_45678", "PHONE"),
])
def test_ids_in_schemeless_links_on_underscore_and_unicode_hosts_are_masked(host, path, kind):
    number = path.removeprefix("mobile/")
    masked = Masker().mask_text(f"open {host}/{path} today").masked
    assert number not in masked and kind in masked, masked


@pytest.mark.parametrize("text,number,kind", [
    ("Please open claims_portal.in/claim/2345_6789_0124.pdf today", "2345_6789_0124", "AADHAAR"),
    ("see claims_portal.in/policy/scan_2345_6789_0124.jpg", "2345_6789_0124", "AADHAAR"),
    ("see \u0926\u0941\u0915\u093e\u0928.in/claim/2345_6789_0124.pdf", "2345_6789_0124", "AADHAAR"),
    ("see 4111_1111_1111_1111.pdf.com/x", "4111_1111_1111_1111", "CARD"),
])
def test_ids_in_links_that_also_look_like_file_names_are_masked(text, number, kind):
    masked = Masker().mask_text(text).masked
    assert number not in masked and kind in masked, masked
