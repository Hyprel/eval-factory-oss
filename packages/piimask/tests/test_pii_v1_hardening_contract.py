"""Black-box contract tests for Slice 1b (PII v1 hardening).

``piimask`` is imported inside each test, so a missing feature shows up as one failure per requirement.
Spoken ASR typos are deferred by the contract and are not tested.

Shapes the contract does not freeze, assumed here:
  * a turn is ``{"role": str, "content": str}``
  * the Agnost ``model_factory`` stub answers the published ``agnost_pii`` call ``redact(text) -> (masked, spans)``
    with ``(start, end, LABEL)`` tuples, and also the Hugging Face / GLiNER call styles with dicts
  * ``mask_batch`` may name its second list ``quarantined`` or ``quarined`` (the contract spells it both ways);
    the HTTP API must say ``quarantined``
"""
from __future__ import annotations

import http.client
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PHONE = "9812345678"
CARD = "4111111111111111"
API_TOKEN = "slice1b-api-token"


@pytest.fixture(autouse=True)
def _isolated_tag_key(monkeypatch, tmp_path):
    monkeypatch.setenv("PIIMASK_TAG_KEY", "slice1b-contract-test-key")
    monkeypatch.setenv("PIIMASK_TAG_KEY_FILE", str(tmp_path / "tag.key"))


def _api():
    from piimask import FieldPolicy, Masker, QuarantineError
    from piimask.config import Config, ConfigError
    return Masker, Config, ConfigError, FieldPolicy, QuarantineError


def _turns(*pairs):
    roles = {"a": "assistant", "u": "user"}
    return [{"role": roles[r], "content": c} for r, c in pairs]


def _surfaces(masker, turns, fail_closed):
    """The masked contents of one conversation, through every entry point that takes a message list."""
    out = {"mask_conversation": masker.mask_conversation([dict(t) for t in turns], fail_closed=fail_closed)["turns"]}
    out["messages"] = masker.mask_record({"messages": [dict(t) for t in turns]}, fail_closed=fail_closed)["data"]["messages"]
    for key in ("gen_ai.prompt", "input.value"):
        data = masker.mask_record({key: json.dumps(turns)}, fail_closed=fail_closed)["data"]
        out[key] = json.loads(data[key])
    return {name: [t["content"] for t in ts] for name, ts in out.items()}


# 1. sliding-window cross-turn context
CROSS_TURN = [
    ("Please tell me the OTP", "482913"),
    ("Please tell me the CVV", "482"),
    ("What is your date of birth?", "18/07/1986"),
    ("What is your date of birth?", "1986-07-18"),
    ("What is your PIN code?", "560034"),
    ("What is your policy number?", "74156462"),
    ("What is your account number?", "9073301859371"),
    ("Account number please.", "9073301859371"),
]


@pytest.mark.parametrize("prompt,value", CROSS_TURN)
def test_answer_is_masked_because_of_the_previous_turn(prompt, value):
    Masker = _api()[0]
    turns = _turns(("a", prompt), ("u", value))
    leaked = {(name, fail_closed): texts[1] for fail_closed in (False, True)
              for name, texts in _surfaces(Masker(), turns, fail_closed).items() if value in texts[1]}
    assert not leaked, f"{value!r} survived after {prompt!r}: {leaked}"


def test_item_count_answer_is_not_masked():
    Masker = _api()[0]
    got = _surfaces(Masker(), _turns(("a", "How many items did you order?"), ("u", "482")), True)
    assert {name: texts[1] for name, texts in got.items()} == dict.fromkeys(got, "482")


def test_cue_six_turns_back_is_outside_the_window():
    Masker = _api()[0]
    turns = _turns(("a", "Please tell me the OTP"), ("u", "one moment"), ("a", "Sure, take your time"),
                   ("u", "the delivery was late this week"), ("a", "Sorry to hear that"),
                   ("a", "How many orders have you placed in total?"), ("u", "482913"))
    got = _surfaces(Masker(), turns, False)
    assert {name: texts[6] for name, texts in got.items()} == dict.fromkeys(got, "482913")


# 2. agent read-back split-number linking
def test_split_number_read_back_by_the_agent_is_masked_everywhere():
    Masker = _api()[0]
    turns = _turns(("u", "My phone is 98765"), ("a", "Got 98765, go on"), ("u", "43210"))
    for fail_closed in (False, True):
        for name, texts in _surfaces(Masker(), turns, fail_closed).items():
            for i, part in enumerate(("98765", "98765", "43210")):
                assert part not in texts[i], f"{name} turn {i} fail_closed={fail_closed}: {texts[i]!r}"


def test_unrelated_agent_number_is_not_linked():
    Masker = _api()[0]
    turns = _turns(("u", "My phone is 98765"), ("a", "Ticket 11223, go on"), ("u", "43210"))
    for name, texts in _surfaces(Masker(), turns, False).items():
        assert texts[1] == "Ticket 11223, go on", f"{name}: {texts[1]!r}"


# 3. Unicode-safe word guard and cue rules
GUJARATI = "ધ્રુવી કાપડિયા"
UNICODE_NAMES = [GUJARATI, "தமிழ்ச்செல்வி முருகன்", "Nguyễn Thị Lan", "Åkesson", "Adébáyọ̀ Ogunleye"]


class _NameStub:
    """A learned detector that reports each occurrence of the given names."""
    name = "hf:stub"

    def __init__(self, *names):
        self.names = names

    def detect(self, text):
        from piimask.types import PRIORITY_MODEL, Span
        return [Span(m.start(), m.end(), "PERSON", 0.95, self.name, PRIORITY_MODEL)
                for n in self.names for m in re.finditer(re.escape(n), text)]


def test_word_guard_keeps_a_gujarati_span():
    from piimask.lang import trim_common
    text = f"The nominee is {GUJARATI}"
    got = trim_common(text, text.index(GUJARATI), len(text))
    assert got is not None and text[got[0]:got[1]] == GUJARATI


@pytest.mark.parametrize("name", UNICODE_NAMES)
def test_learned_non_ascii_name_is_not_dropped(name):
    Masker = _api()[0]
    out = Masker(detectors=[_NameStub(name)]).mask_text(f"Records list {name} today").masked
    assert out == "Records list [PERSON_1] today"


@pytest.mark.parametrize("text,expected", [
    ("My name is Nguyễn Thị Lan", "My name is [PERSON_1]"),
    ("I am Åkesson", "I am [PERSON_1]"),
])
def test_cue_rules_mask_the_whole_accented_name(text, expected):
    Masker = _api()[0]
    assert Masker().mask_text(text).masked == expected


@pytest.mark.parametrize("words", ["hai", "karna hai"])
def test_function_word_span_is_still_dropped(words):
    from piimask.lang import trim_common
    assert trim_common(words, 0, len(words)) is None


# 4. GLiNER label and the Agnost adapter
def test_gliner_uses_the_person_label():
    from piimask.detectors.gliner_det import DEFAULT_LABELS
    assert DEFAULT_LABELS.get("person") == "PERSON"
    assert "person name" not in DEFAULT_LABELS


class _AgnostStub:
    def __init__(self, found: dict[str, str]):
        self.found = found          # surface string -> Agnost category

    def _spans(self, text):
        return [(m.start(), m.end(), label) for s, label in self.found.items() for m in re.finditer(re.escape(s), text)]

    def _dicts(self, text):
        return [{"start": a, "end": b, "label": lab, "entity_group": lab, "entity": lab, "score": 0.99,
                 "word": text[a:b], "text": text[a:b]} for a, b, lab in self._spans(text)]

    def redact(self, text, *a, **k):
        spans = sorted(self._spans(text))
        masked = text
        for a_, b, lab in reversed(spans):
            masked = masked[:a_] + f"[{lab}]" + masked[b:]
        return masked, spans

    def __call__(self, text, *a, **k):
        return [self._dicts(t) for t in text] if isinstance(text, list) else self._dicts(text)

    def predict_entities(self, text, *a, **k):
        return self._dicts(text)


def _agnost(found):
    from piimask.detectors.agnost_det import AgnostPiiDetector
    return AgnostPiiDetector(model_factory=lambda *a, **k: _AgnostStub(found))


def test_config_accepts_the_agnost_detector_kind():
    Config = _api()[1]
    cfg = Config(detectors=[{"kind": "rules"}, {"kind": "agnost"}])
    assert [d["kind"] for d in cfg.detectors] == ["rules", "agnost"]


@pytest.mark.parametrize("label,type_,value", [
    ("NAME", "PERSON", "Zorvath Quillby"),
    ("EMAIL", "EMAIL", "zq(at)example"),
    ("SECRET", "SECRET", "hunter-two-xyz"),
])
def test_agnost_labels_map_to_piimask_types(label, type_, value):
    text = f"Record shows {value} here"
    spans = _agnost({value: label}).detect(text)
    assert [(s.type, text[s.start:s.end]) for s in spans] == [(type_, value)]


def test_agnost_detector_masks_through_masker():
    Masker = _api()[0]
    masker = Masker(detectors=[_agnost({"Zorvath Quillby": "NAME"})])
    assert masker.mask_text("Record shows Zorvath Quillby here").masked == "Record shows [PERSON_1] here"


def test_agnost_detector_works_with_the_cross_turn_window():
    Masker = _api()[0]
    from piimask.detectors.patterns import PatternDetector
    masker = Masker(detectors=[PatternDetector(), _agnost({"Zorvath Quillby": "NAME"})])
    turns = _turns(("a", "Thanks Zorvath Quillby. Please tell me the OTP"), ("u", "482913"))
    for name, texts in _surfaces(masker, turns, True).items():
        assert "Zorvath" not in texts[0] and "482913" not in texts[1], f"{name}: {texts}"


# 5. ISO dates of birth and "Account number please."
@pytest.mark.parametrize("text,value", [
    ("My date of birth is 1986-07-18.", "1986-07-18"),
    ("DOB: 1986/07/18", "1986/07/18"),
    ("dob 1986-07-18T00:00:00Z", "1986-07-18"),
    ("Agent: Account number please.\nCustomer: 9073301859371", "9073301859371"),
])
def test_cued_iso_dob_and_account_number_are_masked(text, value):
    Masker = _api()[0]
    out = Masker().mask_record({"text": text}, fail_closed=True)["data"]["text"]
    assert value not in out, out


# 6. strict mode allowlist and per-record quarantine
MODEL_IDS = ["claude-haiku-4-5-20251001", "claude-sonnet-4-5-20250929", "gpt-4o-2024-08-06", "gemini-2.5-pro-2025-05-06"]
COMMIT_SHAS = ["a91d4f7c2e58901234567890abcdef1234567890", "33826c9a5d7e001ea25e90fd2927e72ffc0f27d5"]


@pytest.mark.parametrize("values", [MODEL_IDS, COMMIT_SHAS], ids=["model-ids", "commit-shas"])
def test_model_ids_and_commit_shas_pass_strict_mode_in_any_attribute(values):
    Masker, _, _, FieldPolicy, QuarantineError = _api()
    keys = ["commit_sha", "deployed_ref", "llm.model_name", "metadata.build", "log.message"]
    wrong = {}
    for value in values:
        record = {"resourceSpans": [{"scopeSpans": [{"spans": [
            {"attributes": [{"key": k, "value": {"stringValue": value}} for k in keys]}]}]}]}
        try:
            out = Masker().mask_record(record, policy=FieldPolicy.otlp(), fail_closed=True)["data"]
        except QuarantineError as e:
            wrong[value] = f"quarantined: {e.reason}"
            continue
        attrs = out["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
        changed = {a["key"]: a["value"]["stringValue"] for a in attrs if a["value"]["stringValue"] != value}
        if changed:
            wrong[value] = changed
    assert not wrong, wrong


@pytest.mark.parametrize("secret", [PHONE, CARD])
def test_real_numbers_next_to_model_ids_never_come_back(secret):
    """The model-id allowlist must not open a hole: the number is masked, or the record is quarantined."""
    Masker, _, _, FieldPolicy, QuarantineError = _api()
    model = "claude-haiku-4-5-20251001"
    record = {"attributes": [{"key": "llm.model_name", "value": {"stringValue": model}},
                             {"key": "custom.blob", "value": {"stringValue": f"{model} then {secret}"}}]}
    try:
        out = Masker().mask_record(record, policy=FieldPolicy.otlp(), fail_closed=True)["data"]
    except QuarantineError as e:
        assert secret not in f"{e.reason} {e.suspects}"
        return
    assert secret not in json.dumps(out)
    assert out["attributes"][0]["value"]["stringValue"] == model


def test_mask_batch_quarantines_only_the_poisoned_record():
    Masker, _, _, FieldPolicy, _ = _api()
    records = [{"text": "the parcel arrived on time"} for _ in range(10)]
    records.insert(4, {"note": f"Zebulon Quark says call me at {PHONE}"})
    out = Masker(detectors=[]).mask_batch(records, policy=FieldPolicy.default(), fail_closed=True)
    held = out.get("quarantined", out.get("quarined"))
    assert len(out["results"]) == 10
    assert held is not None and len(held) == 1
    assert held[0]["index"] == 4
    assert {"id", "reason", "suspects"} <= set(held[0])
    echoed = json.dumps([held[0]["reason"], held[0]["suspects"]])
    assert PHONE not in echoed and "Zebulon" not in echoed


# HTTP server helpers
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def start_server(tmp_path):
    procs = []

    def start(config: str = "detectors:\n- kind: rules\n") -> int:
        from piimask.auth import Users
        users, cfg, log = tmp_path / "users.json", tmp_path / "cfg.yaml", tmp_path / "server.log"
        Users(users).set("admin", "correct-horse-battery")
        cfg.write_text(config, encoding="utf-8")
        port = _free_port()
        env = dict(os.environ, PIIMASK_API_TOKEN=API_TOKEN, PIIMASK_USERS=str(users), HOME=str(tmp_path))
        with open(log, "w") as out:
            proc = subprocess.Popen(
                [sys.executable, "-m", "piimask", "ui", "--config", str(cfg), "--host", "127.0.0.1", "--port", str(port),
                 "--users", str(users), "--workdir", str(tmp_path / "jobs")],
                cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT)
        procs.append(proc)
        deadline = time.time() + 30
        while True:
            assert proc.poll() is None, "server exited: " + log.read_text()[-2000:]
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                return port
            except OSError:
                assert time.time() < deadline, "server did not start"
                time.sleep(0.1)

    yield start
    for proc in procs:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _post(port, path, body, headers):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **headers})
        r = conn.getresponse()
        return r.status, r.read().decode("utf-8", "replace"), r.getheader("Set-Cookie")
    finally:
        conn.close()


def _v1(port, body):
    return _post(port, "/v1/mask/records", body, {"Authorization": f"Bearer {API_TOKEN}"})[:2]


BATCH = [{"text": "the parcel arrived on time"}, {"note": f"Zebulon Quark says call me at {PHONE}"},
         {"text": "thank you"}]


def test_per_record_quarantine_mode_returns_200_with_both_lists(start_server):
    status, body = _v1(start_server("detectors: []\n"),
                       {"records": BATCH, "fail_closed": True, "quarantine_mode": "per_record"})
    assert status == 200, body
    out = json.loads(body)
    assert len(out["results"]) == 2
    assert [q["index"] for q in out["quarantined"]] == [1]
    assert PHONE not in body and "Zebulon" not in body


def test_without_quarantine_mode_the_whole_batch_is_still_422(start_server):
    status, body = _v1(start_server("detectors: []\n"), {"records": BATCH, "fail_closed": True})
    assert status == 422, body
    out = json.loads(body)
    assert set(out) == {"error", "reason", "suspect_count"} and out["error"] == "quarantined"
    assert PHONE not in body and "Zebulon" not in body


# 7. declarative customer policy layer
LOAN = {"name": "loan_ref", "type": "LOAN_REF", "pattern": r"\bLN-\d{4}-[A-Z]{2}\b", "confidence": 0.95}
POLICY = {"name": "policy_no", "type": "POLICY_NO", "pattern": r"\bQHI/\d{4}/\d{7}\b", "confidence": 0.95}
LOAN_TEXT = "Please see LN-4821-QZ today"


def _rule(shape="alphanumeric", **extra):
    return {"name": "crn", "type": "CRN", "cues": ["folio number", "crn"], "value_shape": shape, **extra}


def _masker(**cfg):
    Masker, Config = _api()[:2]
    return Masker(Config.from_dict(cfg))


@pytest.mark.parametrize("action,expected", [("keep", "IFSC code HDFC0001234"), ("mask", "IFSC code [IFSC_1]")])
def test_builtin_type_toggle(action, expected):
    assert _masker(types={"IFSC": action}).mask_text("IFSC code HDFC0001234").masked == expected


@pytest.mark.parametrize("action,expected", [("keep", LOAN_TEXT), ("mask", "Please see [LOAN_REF_1] today")])
def test_custom_type_toggle(action, expected):
    assert _masker(custom_patterns=[LOAN], types={"LOAN_REF": action}).mask_text(LOAN_TEXT).masked == expected


@pytest.mark.parametrize("pattern,text,expected", [
    (POLICY, "See QHI/2024/0012345 attached", "See [POLICY_NO_1] attached"),
    (LOAN, LOAN_TEXT, "Please see [LOAN_REF_1] today"),
])
def test_custom_pattern_round_trips_through_dict_and_yaml(pattern, text, expected, tmp_path):
    Masker, Config = _api()[:2]
    cfg = Config.from_dict({"custom_patterns": [pattern]})
    cfg.save(tmp_path / "policy.yaml")
    for c in (cfg, Config.from_dict(cfg.to_dict()), Config.load(tmp_path / "policy.yaml")):
        assert Masker(c).mask_text(text).masked == expected


@pytest.mark.parametrize("change", [
    {"pattern": "(["}, {"pattern": "a" * 501}, {"pattern": ""}, {"pattern": "a*"}, {"type": "bad type!"},
    {"pattern": "(a+)+"}, {"pattern": "(.*)*"}, {"pattern": r"(\w+)+"},
], ids=["syntax", "too-long", "empty", "matches-empty", "type-name", "nested-a", "nested-dot", "nested-word"])
def test_unsafe_custom_pattern_is_rejected(change):
    _, Config, ConfigError = _api()[:3]
    Config.from_dict({"custom_patterns": [LOAN]})                  # the valid form must be accepted first
    with pytest.raises(ConfigError):
        Config.from_dict({"custom_patterns": [{**LOAN, **change}]})


def test_context_rule_with_unsafe_custom_shape_is_rejected():
    _, Config, ConfigError = _api()[:3]
    Config.from_dict({"context_rules": [_rule("custom", pattern=r"ZX-\d{4}")]})
    with pytest.raises(ConfigError):
        Config.from_dict({"context_rules": [_rule("custom", pattern="(a+)+")]})


@pytest.mark.parametrize("shape,extra,value", [
    ("alphanumeric", {}, "A94821"),
    ("digits", {}, "55821"),
    ("custom", {"pattern": r"ZX-\d{4}"}, "ZX-4821"),
])
def test_context_rule_masks_a_cued_value(shape, extra, value):
    masker = _masker(context_rules=[_rule(shape, **extra)])
    assert masker.mask_text(f"My folio number is {value}").masked == "My folio number is [CRN_1]"


def test_context_rule_applies_across_turns():
    masker = _masker(context_rules=[_rule()])
    turns = _turns(("a", "What is your folio number?"), ("u", "A94821"))
    for name, texts in _surfaces(masker, turns, True).items():
        assert texts[1] == "[CRN_1]", f"{name}: {texts[1]!r}"


def test_context_rule_needs_the_cue():
    masker = _masker(context_rules=[_rule()])
    assert masker.mask_text("My folio number is A94821").masked == "My folio number is [CRN_1]"
    assert masker.mask_text("My order A94821 is delayed").masked == "My order A94821 is delayed"


def test_alphanumeric_shape_does_not_take_a_plain_word():
    masker = _masker(context_rules=[_rule()])
    assert masker.mask_text("My folio number is A94821").masked == "My folio number is [CRN_1]"
    turns = _turns(("a", "What is your folio number?"), ("u", "please"))
    got = masker.mask_conversation(turns)["turns"]
    assert [t["content"] for t in got] == [t["content"] for t in turns]


@pytest.mark.parametrize("cfg,term,text", [
    ({"custom_patterns": [LOAN]}, "LN-4821-QZ", LOAN_TEXT),
    ({"context_rules": [_rule()]}, "A94821", "My folio number is A94821"),
], ids=["custom-pattern", "context-rule"])
def test_allowlist_beats_customer_rules(cfg, term, text):
    assert _masker(**cfg).mask_text(text).masked != text
    assert _masker(**cfg, allowlist={"terms": [term]}).mask_text(text).masked == text


def test_key_hint_can_name_a_custom_type():
    masker = _masker(key_hints={"nominee_ref": "NOMINEE_REF"})
    out = masker.mask_record({"nominee_ref": "NR-XKQW"}, fail_closed=True)["data"]
    assert out == {"nominee_ref": "[NOMINEE_REF_1]"}


def test_customer_rules_do_not_leak_between_masker_instances():
    custom = _masker(custom_patterns=[LOAN], context_rules=[_rule()])
    plain = _masker()
    text = "Please see LN-4821-QZ, my folio number is A94821"
    assert custom.mask_text(text).masked == "Please see [LOAN_REF_1], my folio number is [CRN_1]"
    assert plain.mask_text(text).masked == text


def test_api_mask_rules_do_not_leak_into_the_records_api(start_server):
    port = start_server()
    status, body, cookie = _post(port, "/api/login", {"username": "admin", "password": "correct-horse-battery"}, {})
    assert status == 200 and cookie, body
    status, body, _ = _post(port, "/api/mask", {"text": LOAN_TEXT, "config": {"custom_patterns": [LOAN]}},
                            {"Cookie": cookie.split(";")[0]})
    assert status == 200, body
    assert json.loads(body)["masked"] == "Please see [LOAN_REF_1] today"
    status, body = _v1(port, {"records": [{"text": LOAN_TEXT}]})
    assert status == 200, body
    assert json.loads(body)["results"][0]["data"]["text"] == LOAN_TEXT
