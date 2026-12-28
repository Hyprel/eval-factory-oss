"""Field-aware, fail-closed masking of traces and records."""
import hashlib
import hmac
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile

import pytest

from piimask import Config, FieldPolicy, Masker, QuarantineError
from piimask.types import Span

CARD = "4111111111111111"


def attr(key, **value):
    return {"key": key, "value": value}


def span():
    return {"traceId": "5b8efff798038103d269b633813fc60c", "spanId": "eee19b7ec3c1b174", "parentSpanId": "00f067aa0ba902b7",
            "name": "llm.chat", "kind": 3, "startTimeUnixNano": "1700000000123456789", "endTimeUnixNano": "1700000000999456789",
            "status": {"code": 1},
            "attributes": [attr("gen_ai.request.model", stringValue="claude-3-5-sonnet-20241022"),
                           attr("gen_ai.usage.input_tokens", intValue="1200"), attr("tool.name", stringValue="lookup_policy")]}


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("PIIMASK_TAG_KEY", "unit-test-key")


def test_clean_otlp_span_is_untouched_and_not_suspect():
    s = span()
    out = Masker().mask_record(s, policy=FieldPolicy.otlp(), fail_closed=True)
    assert out["data"] == s and out["leak_suspects"] == {}
    assert Masker().verify(json.dumps(out["data"]), FieldPolicy.otlp()) == {}


@pytest.mark.parametrize("field,value", [("trace_id", "9876543210"), ("span_id", CARD), ("tokens_in", "9876543210"),
                                         ("startTimeUnixNano", "9876543210"), ("gen_ai.request.model", "9876543210")])
def test_pass_field_without_its_format_is_masked(field, value):
    assert value not in json.dumps(Masker().mask_record({field: value})["data"])


def test_field_actions_on_flat_and_otlp_shapes():
    rec = {"session.id": "call-77", "customer.name": 12345, "score": 0.5, "ref": 123456789,
           "tool.arguments": json.dumps({"mobile": 9876543210}),
           "attributes": [attr("phone_number", intValue="9876543210"),
                          attr("address", kvlistValue={"values": [attr("line1", stringValue="Rose Villa")]})],
           "9876501234": "x"}
    data = Masker().mask_record(rec, fail_closed=True)["data"]
    assert data["session.id"] == hmac.new(b"unit-test-key", b"call-77", hashlib.sha256).hexdigest()[:10]
    assert data["score"] == 0.5 and data["customer.name"].startswith("[PERSON_") and data["ref"].startswith("[NUMBER_")
    assert json.loads(data["tool.arguments"])["mobile"].startswith("[PHONE_")
    blob = json.dumps(data)
    for secret in ("9876543210", "Rose Villa", "9876501234", "123456789", "call-77"):
        assert secret not in blob


def test_protected_spans_survive_free_text():
    text = ("trace 5b8efff798038103d269b633813fc60c span 1234567890123456 "
            "id 550e8400-e29b-41d4-a716-446655440000 at 2024-03-01T10:22:33.123456Z")
    assert Masker().mask_text(text).masked == text
    assert "1234567890123456" not in Masker().mask_text("my account number is 1234567890123456").masked
    assert CARD not in Masker().mask_text(f"use {CARD}").masked
    assert CARD not in Masker().mask_text(f"[REF_{CARD}]").masked


def test_stable_tags_are_not_leak_suspects():
    m = Masker(Config(tag_style="stable"))
    text = "[PERSON_3fa9c2b7d1] on [PHONE_9876543210], account [BANK_ACCOUNT_0123456789]"
    assert m.verify(text) == {} and m.mask_record({"text": text}, fail_closed=True)["data"]["text"] == text


def test_fail_closed_quarantines_without_values():
    with pytest.raises(QuarantineError) as e:
        Masker().mask_record({"text": "invoice number 220481937745"}, fail_closed=True)
    assert e.value.suspects == [{"type": "LONG_NUMBER", "count": 1}] and "220481937745" not in e.value.reason
    deep: dict = {"a": "x"}
    for _ in range(3000):
        deep = {"a": deep}
    with pytest.raises(QuarantineError):
        Masker().mask_record(deep, fail_closed=True)


def test_number_split_across_turns_and_one_tag_per_person():
    out = Masker().mask_conversation([
        {"speaker": "customer", "text": "My name is Ravi Kumar, the number is 98123"},
        {"speaker": "agent", "text": "Okay Ravi."},
        {"speaker": "customer", "text": "45678"}], fail_closed=True)
    blob = json.dumps(out["turns"])
    assert "98123" not in blob and "45678" not in blob and "Ravi" not in blob
    assert {e["tag"] for e in out["entities"] if e["type"] == "PERSON"} == {"[PERSON_1]"}


def test_devanagari_names_get_different_tags():
    r = Masker().mask_record({"a": {"name": "राहुल"}, "b": {"name": "सुनीता"}})["data"]
    assert r["a"]["name"] != r["b"]["name"]


def test_same_key_same_tag_across_processes():
    code = ("import json;from piimask import Masker,Config;"
            "print(json.dumps(Masker(Config(tag_style='stable')).mask_record({'user.id':'u1','phone':'9876543210'})['data']))")
    run = lambda key: subprocess.run([sys.executable, "-c", code], env={**os.environ, "PIIMASK_TAG_KEY": key},
                                     capture_output=True, text=True, check=True).stdout
    assert run("a") == run("a") != run("b")


def test_service_endpoints(tmp_path, monkeypatch):
    from piimask.auth import Users
    from piimask.ui.server import serve
    Users(tmp_path / "u.json").set("asha", "correct-horse-1")          # cookie login is on; the API must not need it
    monkeypatch.delenv("PIIMASK_API_TOKEN", raising=False)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    threading.Thread(target=serve, args=(None, "127.0.0.1", port, None, str(tmp_path / "w"), None, str(tmp_path / "u.json")),
                     daemon=True).start()
    time.sleep(1.5)

    def call(path, body=None, token=None):
        hdr = {"Authorization": f"Bearer {token}"} if token else {}
        data = json.dumps(body).encode() if body is not None else None
        try:
            with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, hdr)) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    st, body = call("/healthz")
    assert st == 200 and json.loads(body) == {"status": "ok", "lists": "seed", "mode": "rules"}
    req = {"records": [{"text": "call 9876543210"}], "policy": "otlp", "fail_closed": True, "scope": "conversation"}
    assert call("/v1/mask/records", req, "secret")[0] == 401           # no token configured
    monkeypatch.setenv("PIIMASK_API_TOKEN", "secret")
    assert call("/v1/mask/records", req)[0] == 401
    assert call("/v1/mask/records", req, "wrong")[0] == 401
    st, body = call("/v1/mask/records", req, "secret")
    assert st == 200 and "9876543210" not in body and json.loads(body)["results"][0]["data"]["text"].startswith("call [PHONE_")
    st, body = call("/v1/mask/records", {"records": [{"text": "invoice 220481937745"}]}, "secret")
    assert st == 422 and "220481937745" not in body
    assert json.loads(body) == {"error": "quarantined", "reason": "leak suspects remain after masking", "suspect_count": 1}


def test_failed_file_original_is_not_kept(tmp_path):
    from piimask.bulk import JobManager, Limits
    mgr = JobManager(tmp_path / "j", Limits())
    job = mgr.create({"detectors": [{"kind": "rules"}]})
    mgr.add_upload(job.id, "bad.json", io.BytesIO(b'{"a": "9876543210"'), 18)
    mgr.start(job.id, 1)
    t = time.time()
    while mgr.get(job.id).status != "done" and time.time() - t < 60:
        time.sleep(0.2)
    assert not any((job.dir / "in").iterdir())


def test_csv_export_does_not_repeat_a_pii_header(tmp_path):
    from piimask.bulk import JobManager, Limits
    mgr = JobManager(tmp_path / "j", Limits())
    job = mgr.create({"detectors": [{"kind": "rules"}]})
    data = b"9876543210,note\n9123456780,ok\n"                          # headerless file: row one looks like a header
    mgr.add_upload(job.id, "a.csv", io.BytesIO(data), len(data))
    mgr.start(job.id, 1)
    t = time.time()
    while mgr.get(job.id).status != "done" and time.time() - t < 60:
        time.sleep(0.2)
    mgr.export(job.id, "zip")
    while mgr.get(job.id).exports["zip"]["state"] == "building":
        time.sleep(0.1)
    out = zipfile.ZipFile(mgr.export_path(job.id, "zip")[0]).read("masked/a.csv").decode("utf-8-sig")
    assert "9876543210" not in out and "9123456780" not in out and "ok" in out


def _start_server(tmp_path, monkeypatch):
    """A loopback server with no UI login, so /api/mask and the bearer-token API can both be called."""
    from piimask.ui.server import serve
    for var in ("PIIMASK_TOKEN", "PIIMASK_ADMIN_USER", "PIIMASK_ADMIN_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PIIMASK_API_TOKEN", "secret")
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    threading.Thread(target=serve, args=(None, "127.0.0.1", port, None, str(tmp_path / "w"), None, str(tmp_path / "none.json")),
                     daemon=True).start()
    deadline = time.time() + 30
    while True:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return port
        except OSError:
            assert time.time() < deadline
            time.sleep(0.05)


def _post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Authorization": "Bearer secret"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def test_ui_config_does_not_leak_into_other_requests(tmp_path, monkeypatch):
    from piimask.detectors.patterns import PatternDetector
    inside, release = threading.Event(), threading.Event()
    real = PatternDetector.detect

    def held(self, text):
        if "HOLD" in text:                      # keeps the /api/mask request open while the service API is called
            inside.set()
            release.wait(20)
        return real(self, text)

    monkeypatch.setattr(PatternDetector, "detect", held)
    port = _start_server(tmp_path, monkeypatch)
    records = {"records": [{"text": "मेरा फोन नंबर नौ आठ सात छह पांच चार तीन दो एक शून्य है"},
                           {"text": "mera number nau aath saat chhe paanch chaar teen do ek shunya hai"},
                           {"text": "My name is Zorblat Quimby"}]}
    ui = {"text": "HOLD My name is Zorblat Quimby", "config": {"languages": ["en"], "common_words": ["zorblat", "quimby"]}}

    before = _post(port, "/v1/mask/records", records)
    blob = json.dumps(before, ensure_ascii=False)
    for raw in ("नौ आठ सात", "nau aath saat", "Zorblat", "Quimby"):
        assert raw not in blob

    answer = {}
    ui_call = threading.Thread(target=lambda: answer.update(_post(port, "/api/mask", ui)), daemon=True)
    ui_call.start()
    try:
        assert inside.wait(20)
        during = _post(port, "/v1/mask/records", records)
    finally:
        release.set()
    ui_call.join(30)
    assert "Zorblat Quimby" in answer["masked"]          # the UI request did get its own config
    assert during == before and _post(port, "/v1/mask/records", records) == before


def test_each_masker_keeps_its_own_vocabulary():
    text = "mera number nau aath saat chhe paanch chaar teen do ek shunya hai"
    default = Masker()
    english = Masker(Config(languages=["en"], common_words=["zorblat"]))
    assert "nau aath" not in default.mask_text(text).masked
    assert "nau aath" in english.mask_text(text).masked
    assert "nau aath" not in default.mask_text(text).masked
    assert "Zorblat" not in default.mask_text("My name is Zorblat").masked
    assert "Zorblat" in english.mask_text("My name is Zorblat").masked


@pytest.mark.parametrize("text,name", [
    ("My name is Anita Rao Health insurance renewal chahiye", "Anita"),
    ("This is Rahul Sharma Life Insurance ke liye call kar raha hoon", "Rahul"),
    ("Mr. Suresh Kumar Life cover", "Suresh"),
    ("मेरा नाम अमित पटेल हेल्थ पॉलिसी", "अमित"),
])
def test_a_name_followed_by_an_insurance_word_is_masked(text, name):
    assert name not in Masker().mask_record({"text": text}, fail_closed=True)["data"]["text"]


def test_follow_up_mention_of_a_name_before_an_insurance_word():
    out = Masker().mask_conversation([{"speaker": "customer", "text": "My name is Anita Rao Health insurance renewal chahiye"},
                                      {"speaker": "agent", "text": "ok Anita"}], fail_closed=True)
    assert "Anita" not in json.dumps(out["turns"])


@pytest.mark.parametrize("model", ["claude-opus-4-20250514", "claude-sonnet-4-5-20250929", "gpt-4.1-2025-04-14",
                                   "us.anthropic.claude-sonnet-4-20250514-v1:0"])
def test_dated_model_ids_pass(model):
    rec = {"attributes": [attr("gen_ai.request.model", stringValue=model)]}
    out = Masker().mask_record(rec, policy=FieldPolicy.otlp(), fail_closed=True)
    assert out["data"] == rec and out["leak_suspects"] == {}


@pytest.mark.parametrize("value", ["1700000000123456789", 1700000000123456789], ids=["str", "int"])
def test_observed_time_passes(value):
    rec = {"observedTimeUnixNano": value}
    out = Masker().mask_record(rec, policy=FieldPolicy.otlp(), fail_closed=True)
    assert out["data"] == rec and out["leak_suspects"] == {}


@pytest.mark.parametrize("fail_closed", [False, True])
@pytest.mark.parametrize("record,secret", [({"name": ("Rahul Sharma",)}, "Rahul"),
                                           ({"gen_ai.prompt": ("My PAN is ABCDE1234F",)}, "ABCDE1234F")])
def test_tuples_are_masked_like_lists(record, secret, fail_closed):
    data = Masker().mask_record(record, fail_closed=fail_closed)["data"]
    assert secret not in repr(data) and isinstance(next(iter(data.values())), list)


@pytest.mark.parametrize("value", [b"9876543210", bytearray(b"9876543210"), {"9876543210"}, frozenset({"9876543210"})],
                         ids=["bytes", "bytearray", "set", "frozenset"])
@pytest.mark.parametrize("field", ["payload", "name", "trace_id"])
def test_opaque_values_never_pass_through(field, value):
    for record in ({field: value}, value, {field: (value,)}):
        with pytest.raises(QuarantineError) as e:
            Masker().mask_record(record, fail_closed=True)
        assert e.value.suspects == [{"type": "OPAQUE", "count": 1}] and "9876543210" not in e.value.reason
        out = Masker().mask_record(record, fail_closed=False)
        assert "9876543210" not in repr(out) and "[VALUE_1]" in repr(out["data"])


def test_opaque_dict_keys_and_turn_text_never_pass_through():
    assert "9876543210" not in repr(Masker().mask_record({b"9876543210": "x"}))
    turns = [{"speaker": "customer", "text": b"9876543210"}]
    assert "9876543210" not in repr(Masker().mask_conversation(turns))
    for bad in (lambda: Masker().mask_record({b"9876543210": "x"}, fail_closed=True),
                lambda: Masker().mask_conversation(turns, fail_closed=True)):
        with pytest.raises(QuarantineError):
            bad()


@pytest.mark.parametrize("text,name", [
    ("My name is Sunita. ... Customer: Sunita Health insurance renew karna hai", "Sunita"),
    ("My name is Fatima. ... Fatima Life insurance lena hai", "Fatima"),
    ("My name is Anita. ... Anita Health insurance chahiye", "Anita"),
    ("मेरा नाम कविता है। कविता हेल्थ इंश्योरेंस चाहिए", "कविता"),
])
def test_a_repeated_listed_name_before_an_insurance_word_is_masked(text, name):
    assert name not in Masker().mask_record({"text": text}, fail_closed=True)["data"]["text"]


@pytest.mark.parametrize("name", ["Fatima", "Zorblat"])   # Zorblat is on no name list
def test_a_learned_detection_on_a_repeated_name_is_not_dropped(name):
    class Learned:
        def detect(self, text):
            i = text.rindex(name)
            return [Span(i, i + len(name), "PERSON", 0.98, "hf:stub", 50)]

    m = Masker()
    m.detectors.append(Learned())
    text = f"My name is {name}. ... {name} Health insurance chahiye"
    assert name not in m.mask_record({"text": text}, fail_closed=True)["data"]["text"]


@pytest.mark.parametrize("field,value", [("service.name", "98765-20250514-43210"), ("tool.name", "919876-20250514-543210"),
                                         ("service.name", "2012-1231-5678"), ("service.name", "1987-0512-345")])
def test_a_release_date_does_not_hide_a_long_number(field, value):
    rec = {"attributes": [attr(field, stringValue=value)]}
    try:
        out = Masker().mask_record(rec, policy=FieldPolicy.otlp(), fail_closed=True)
    except QuarantineError:
        return
    assert value not in json.dumps(out["data"])


@pytest.mark.parametrize("kind", ["kvlistValue", "arrayValue"])
def test_a_malformed_otlp_container_is_still_masked(kind):
    out = Masker().mask_record({kind: {"phone": "9876543210"}}, policy=FieldPolicy.otlp(), fail_closed=True)
    assert "9876543210" not in json.dumps(out["data"]) and "[PHONE_1]" in json.dumps(out["data"])


def _raw_status(port, method, path, length, body=b""):
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:      # the timeout catches a read to EOF
        s.sendall(f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret\r\n"
                  f"Content-Length: {length}\r\n\r\n".encode() + body)
        return int(s.recv(4096).split()[1])


def test_bad_content_length_is_refused(tmp_path, monkeypatch):
    port = _start_server(tmp_path, monkeypatch)
    for method, path in (("POST", "/v1/mask/records"), ("POST", "/api/mask"), ("POST", "/api/login"),
                         ("PUT", "/api/config"), ("PUT", "/api/jobs/000000000000/files")):
        assert _raw_status(port, method, path, "-1") == 400
        assert _raw_status(port, method, path, "abc") == 400
        assert _raw_status(port, method, path, "9" * 5000) == 400
    assert _raw_status(port, "POST", "/v1/mask/records", str(4 * 1024 * 1024 + 1)) == 413


def test_deeply_nested_body_is_400_without_a_traceback(tmp_path, monkeypatch, capsys):
    port = _start_server(tmp_path, monkeypatch)
    body = b'{"records": ' + b"[" * 100_000 + b"]" * 100_000 + b"}"
    for path in ("/v1/mask/records", "/api/mask", "/api/login"):
        assert _raw_status(port, "POST", path, str(len(body)), body) == 400
    deep = b'{"fail_closed": false, "records": [' + b"[" * 3000 + b"]" * 3000 + b"]}"   # parses, too deep to walk (700 is not, on 3.12)
    assert _raw_status(port, "POST", "/v1/mask/records", str(len(deep)), deep) == 400
    assert "Traceback" not in capsys.readouterr().err


def test_job_metadata_does_not_keep_a_csv_header(tmp_path):
    from piimask.bulk import JobManager, Limits
    mgr = JobManager(tmp_path / "j", Limits())
    job = mgr.create({"detectors": [{"kind": "rules"}]})
    data = b"9876543210,Rahul Sharma\n9123456780,ok\n"                  # headerless file: the "header" is a customer
    mgr.add_upload(job.id, "a.csv", io.BytesIO(data), len(data))
    mgr.start(job.id, 1)
    t = time.time()
    while mgr.get(job.id).status != "done" and time.time() - t < 60:
        time.sleep(0.2)
    metas = list((job.dir / "out").glob("*.meta.json"))
    assert metas
    for meta in metas:
        text = meta.read_text(encoding="utf-8")
        assert "9876543210" not in text and "Rahul" not in text
