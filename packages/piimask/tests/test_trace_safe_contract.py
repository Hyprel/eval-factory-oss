"""Black-box contract tests for Slice 1 (trace-safe masking).

``piimask`` is imported inside each test, so a broken install shows up as one failure
per requirement instead of a single collection error.

Shapes the contract does not freeze, assumed here:
  * a turn is ``{"speaker": str, "text": str}``
  * ``POST /v1/mask/records`` takes ``{"records": [...], "fail_closed": bool}``
  * "``leak_suspects == []``" means empty (the engine has so far returned a dict)
"""
from __future__ import annotations

import http.client
import io
import json
import os
import random
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TAG_KEY = "slice1-contract-test-key"
PHONE = "9812345678"
CARD = "4111111111111111"
STABLE_TAG = re.compile(r"\[[A-Z_]+_[0-9a-f]{10}\]")


@pytest.fixture(autouse=True)
def _isolated_tag_key(monkeypatch, tmp_path):
    monkeypatch.setenv("PIIMASK_TAG_KEY", TAG_KEY)
    monkeypatch.setenv("PIIMASK_TAG_KEY_FILE", str(tmp_path / "tag.key"))


def _api():
    from piimask import FieldPolicy, Masker, QuarantineError
    from piimask.config import Config
    return Masker, Config, FieldPolicy, QuarantineError


def _blob(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _attr(key, **value):
    return {"key": key, "value": value}


def _otlp(spans):
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


def _span_attrs(result):
    span = result["data"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    return span["attributes"]


def _mask_attrs(*attrs):
    Masker, _, FieldPolicy, _ = _api()
    return _span_attrs(Masker().mask_record(_otlp([{"attributes": list(attrs)}]),
                                            policy=FieldPolicy.otlp(), fail_closed=True))


# 1. clean-clone offline packaging
def test_import_works_offline_and_exports_policy_and_error():
    code = (
        "import socket\n"
        "def no(*a, **k): raise RuntimeError('network access attempted')\n"
        "socket.socket.connect = socket.socket.connect_ex = no\n"
        "socket.create_connection = socket.getaddrinfo = no\n"
        "import piimask\n"
        "from piimask import FieldPolicy, QuarantineError\n"
        "assert issubclass(QuarantineError, Exception)\n"
        "piimask.Masker().mask_text('call me at 9812345678')\n"
        "print(piimask.__file__)\n"
    )
    p = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    assert Path(p.stdout.strip()).resolve() == REPO / "piimask" / "__init__.py"


def _git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)


def test_license_is_apache_2():
    assert _git("ls-files", "LICENSE").stdout.strip() == "LICENSE", "LICENSE is not tracked"
    text = (REPO / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in text and "Version 2.0" in text


def test_gitignore_anchors_root_data_only():
    ignored = lambda path: _git("check-ignore", "--no-index", "-q", path).returncode == 0
    assert ignored("data/private.jsonl"), "root /data/ must stay ignored"
    assert not ignored("piimask/data/new_list.txt"), ".gitignore swallows piimask/data/"


def test_package_data_is_tracked_and_complete():
    wanted = {"__init__.py"} | {f"selfcheck_hard_{k}.yaml" for k in ("en", "hinglish", "hindi")}
    for src in (REPO / "piimask").rglob("*.py"):
        wanted |= set(re.findall(r"load_list\(\s*[\"']([^\"']+)[\"']", src.read_text(encoding="utf-8")))
    tracked = {Path(p).name for p in _git("ls-files", "piimask/data").stdout.split()}
    assert not (wanted - tracked), f"not tracked in piimask/data/: {sorted(wanted - tracked)}"


# 2. trace/span id protection
def _luhn(d: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(d)):
        n = int(ch) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def _card_shaped(hex_id: str) -> bool:
    return any(13 <= len(run) <= 19 and _luhn(run) for run in re.findall(r"\d+", hex_id))


def _hex_ids(width: int, count: int, seed: int) -> list[str]:
    """Random ids plus ids that embed phone- and Aadhaar-shaped digit runs."""
    rng = random.Random(seed)
    out: list[str] = []
    while len(out) < count:
        out.append("".join(rng.choices("0123456789abcdef", k=width)))
    for digits in ("9812345678", "919812345678", "234567890124", "7000012345"):
        for _ in range(10):
            pad = width - len(digits)
            left = rng.randint(1, pad - 1)
            out.append("".join(rng.choices("abcdef", k=left)) + digits + "".join(rng.choices("abcdef", k=pad - left)))
    return [i for i in out if not _card_shaped(i)]


ID_KEYS = ("traceId", "trace_id", "spanId", "span_id", "parentSpanId")


def _ids_in(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ID_KEYS:
                out.append((k, v))
            else:
                _ids_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _ids_in(v, out)
    return out


@pytest.mark.parametrize("trace_key,span_key,wrap", [
    ("traceId", "spanId", True),
    ("trace_id", "span_id", False),
])
def test_random_trace_and_span_ids_survive_byte_identical(trace_key, span_key, wrap):
    Masker, _, FieldPolicy, _ = _api()
    traces = _hex_ids(32, 3000, seed=1)
    spans_ = _hex_ids(16, len(traces), seed=2)
    parents = _hex_ids(16, len(traces), seed=3)
    n = min(len(traces), len(spans_), len(parents))
    assert n >= 3000
    spans = [{trace_key: traces[i], span_key: spans_[i], "parentSpanId": parents[i],
              "attributes": [_attr("gen_ai.request.model", stringValue="test-model")]} for i in range(n)]
    masker, policy = Masker(), FieldPolicy.otlp()
    changed = []
    for start in range(0, n, 100):
        batch = spans[start:start + 100]
        records = [_otlp(batch)] if wrap else batch
        for record in records:
            out = masker.mask_record(record, policy=policy, fail_closed=True)["data"]
            before, after = _ids_in(record, []), _ids_in(out, [])
            assert len(before) == len(after)
            changed += [(b, a) for b, a in zip(before, after) if b != a]
    assert not changed, f"{len(changed)} ids mutated, e.g. {changed[:5]}"


def test_trace_ids_inside_free_text_survive_byte_identical():
    Masker, _, FieldPolicy, _ = _api()
    masker, policy = Masker(), FieldPolicy.otlp()
    changed = []
    for tid in _hex_ids(32, 500, seed=4):
        text = f"upstream call failed, see trace {tid} for details"
        rec = _otlp([{"attributes": [_attr("log.message", stringValue=text)]}])
        got = _span_attrs(masker.mask_record(rec, policy=policy, fail_closed=True))[0]["value"]["stringValue"]
        if got != text:
            changed.append((tid, got))
    assert not changed, f"{len(changed)} texts mutated, e.g. {changed[:3]}"


# 3. pass fields are format-validated, Luhn overrides the pass
@pytest.mark.parametrize("fail_closed", [False, True])
@pytest.mark.parametrize("field,value,canary", [
    ("trace_id", PHONE, PHONE),
    ("traceId", "+91 " + PHONE, PHONE),
    ("trace_id", "call me at " + PHONE, PHONE),
    ("span_id", CARD, CARD),                      # valid 16-hex shape and a valid card
    ("spanId", CARD, CARD),
    ("parentSpanId", CARD, CARD),
])
def test_pii_planted_in_id_field_does_not_survive(field, value, canary, fail_closed):
    Masker, _, FieldPolicy, QuarantineError = _api()
    try:
        out = Masker().mask_record(_otlp([{field: value}]), policy=FieldPolicy.otlp(), fail_closed=fail_closed)
    except QuarantineError as exc:
        assert fail_closed, "quarantine raised with fail_closed=False"
        assert canary not in str(exc)
        return
    assert canary not in _blob(out)


# 4. OTLP attribute key-awareness and value types
def test_otlp_attribute_key_marks_an_uncued_name_as_pii():
    attrs = _mask_attrs(_attr("customer.name", stringValue="Zebulon Quark"))
    assert "Zebulon" not in _blob(attrs) and "Quark" not in _blob(attrs)
    assert attrs[0]["key"] == "customer.name"


@pytest.mark.parametrize("value", [PHONE, int(PHONE)], ids=["string", "int"])
def test_otlp_int_value_phone_is_masked(value):
    attrs = _mask_attrs(_attr("phone", intValue=value))
    assert PHONE not in _blob(attrs)
    assert attrs[0]["key"] == "phone"


# 5. scalar ints and dict keys
@pytest.mark.parametrize("key", ["caller_id", "x"])
def test_long_scalar_int_is_masked(key):
    Masker, _, FieldPolicy, _ = _api()
    out = Masker().mask_record({key: int(PHONE), "flag": True, "count": 42},
                               policy=FieldPolicy.default(), fail_closed=True)["data"]
    assert PHONE not in _blob(out)
    assert out["flag"] is True and out["count"] == 42


@pytest.mark.parametrize("pii_key", [PHONE, "zebulon.quark@example.com", "+91 " + PHONE])
def test_pii_in_dict_key_is_masked(pii_key):
    Masker, _, FieldPolicy, _ = _api()
    out = Masker().mask_record({pii_key: "hello"}, policy=FieldPolicy.default(), fail_closed=True)["data"]
    assert pii_key not in _blob(out)
    assert list(out.values()) == ["hello"]


def test_masked_dict_keys_do_not_collide():
    Masker, _, FieldPolicy, _ = _api()
    out = Masker().mask_record({PHONE: "first", "9812345679": "second"},
                               policy=FieldPolicy.default(), fail_closed=True)["data"]
    assert PHONE not in _blob(out) and "9812345679" not in _blob(out)
    assert sorted(out.values()) == ["first", "second"]


# 6. JSON-in-string
def test_json_inside_string_value_is_masked_and_stays_valid_json():
    inner = json.dumps({"user": "call me at " + PHONE})
    got = _mask_attrs(_attr("gen_ai.prompt", stringValue=inner))[0]["value"]["stringValue"]
    assert PHONE not in got
    parsed = json.loads(got)
    assert set(parsed) == {"user"} and parsed["user"].startswith("call me at ")


# 7. conversations
def _turn_texts(out) -> list[str]:
    if isinstance(out, dict):
        out = next(out[k] for k in ("turns", "data", "records", "results") if k in out)
    out = getattr(out, "turns", out)
    texts = []
    for t in out:
        if isinstance(t, str):
            texts.append(t)
        elif isinstance(t, dict):
            data = t.get("data", t)
            texts.append(data if isinstance(data, str) else data.get("text", data.get("masked")))
        else:
            texts.append(t.masked)
    assert all(isinstance(x, str) for x in texts), f"unrecognised turn result: {out!r}"
    return texts


def _mask_conversation(turns):
    Masker, Config, FieldPolicy, _ = _api()
    masker = Masker(Config(tag_style="stable"))
    out = masker.mask_conversation(turns, policy=FieldPolicy.default(), fail_closed=False, scope="conversation")
    texts = _turn_texts(out)
    assert len(texts) == len(turns)
    return texts


@pytest.mark.parametrize("first,second", [
    ("my phone number is 98123", "45678"),
    ("my account number is 50100", "234567891"),
])
def test_number_split_across_same_speaker_turns_is_masked(first, second):
    texts = _mask_conversation([{"speaker": "customer", "text": first},
                                {"speaker": "customer", "text": second}])
    bare = [STABLE_TAG.sub("", t) for t in texts]
    assert first.split()[-1] not in bare[0], texts
    assert second not in bare[1], texts


def test_full_and_first_name_share_one_tag_in_a_conversation():
    texts = _mask_conversation([
        {"speaker": "customer", "text": "Hello, my name is Ravi Kumar."},
        {"speaker": "agent", "text": "Noted. What should I call you?"},
        {"speaker": "customer", "text": "You can call me Ravi."},
    ])
    assert "Ravi" not in _blob(texts) and "Kumar" not in _blob(texts)
    tags = [re.findall(r"\[PERSON_[0-9a-f]+\]", t) for t in (texts[0], texts[2])]
    assert tags[0] and tags[1] and set(tags[0]) == set(tags[1]), texts


# 8. no false alarms
def test_clean_otlp_batch_with_nanosecond_timestamps_passes_fail_closed():
    Masker, _, FieldPolicy, _ = _api()
    rng = random.Random(5)
    stamp = lambda: str(rng.randrange(1_700_000_000_000_000_000, 1_900_000_000_000_000_000))
    spans = [{"traceId": f"{rng.getrandbits(128):032x}", "spanId": f"{rng.getrandbits(64):016x}",
              "startTimeUnixNano": stamp(), "endTimeUnixNano": stamp(),
              "events": [{"timeUnixNano": stamp() if i % 2 else int(stamp())}],
              "attributes": [_attr("http.status_code", intValue="200")]} for i in range(200)]
    record = _otlp(spans)
    assert any(_luhn(s["startTimeUnixNano"]) for s in spans), "fixture must include card-like timestamps"
    out = Masker().mask_record(record, policy=FieldPolicy.otlp(), fail_closed=True)
    assert not out["leak_suspects"]
    got = out["data"]["resourceSpans"][0]["scopeSpans"][0]["spans"]
    times = lambda ss: [(s["startTimeUnixNano"], s["endTimeUnixNano"], s["events"][0]["timeUnixNano"]) for s in ss]
    assert times(got) == times(spans)


def test_stable_tags_cause_no_false_alarms_in_verify():
    Masker, Config, _, _ = _api()
    masker = Masker(Config(tag_style="stable"))
    rng = random.Random(6)
    types = ["PERSON", "PHONE", "EMAIL", "AADHAAR", "CARD", "BANK_ACCOUNT", "POLICY_NO", "IP_ADDRESS"]
    templates = ["call me at {a} please", "my card is {a} and account {b}", "Aadhaar {a}, phone {b}",
                 "{a} {b}", "otp {a} sent to {b}"]
    alarms = []
    for i in range(3000):
        alphabet = "0123456789" if i % 3 == 0 else "0123456789abcdef"   # a third are all-digit tags
        a, b = (f"[{rng.choice(types)}_{''.join(rng.choices(alphabet, k=10))}]" for _ in range(2))
        text = templates[i % len(templates)].format(a=a, b=b)
        found = masker.verify(text)
        if found:
            alarms.append((text, found))
    assert not alarms, f"{len(alarms)} false alarms, e.g. {alarms[:5]}"


def test_masked_clean_inputs_with_stable_tags_pass_fail_closed():
    Masker, Config, FieldPolicy, _ = _api()
    masker, policy = Masker(Config(tag_style="stable")), FieldPolicy.default()
    for i in range(300):
        phone = f"98{i:08d}"
        out = masker.mask_record({"text": f"call me at {phone} please"}, policy=policy, fail_closed=True)
        assert phone not in out["data"]["text"]
        assert STABLE_TAG.search(out["data"]["text"]), out["data"]["text"]
        assert not out["leak_suspects"]


# 9. fail closed, deterministic tags
def test_undetected_pii_is_quarantined():
    Masker, _, FieldPolicy, QuarantineError = _api()
    masker = Masker(detectors=[])                 # nothing gets masked, the leak check must catch it
    with pytest.raises(QuarantineError) as exc:
        masker.mask_record({"text": "call me at " + PHONE}, policy=FieldPolicy.default(), fail_closed=True)
    assert PHONE not in str(exc.value)


def test_suspect_from_verify_is_quarantined(monkeypatch):
    Masker, _, FieldPolicy, QuarantineError = _api()
    masker = Masker()
    monkeypatch.setattr(masker, "verify", lambda *a, **k: {"PHONE": 1})
    with pytest.raises(QuarantineError):
        masker.mask_record({"text": "hello there"}, policy=FieldPolicy.default(), fail_closed=True)


def test_detector_error_is_quarantined():
    Masker, _, FieldPolicy, QuarantineError = _api()

    class Broken:
        name = "broken"

        def detect(self, text):
            raise RuntimeError("detector crashed on: " + text)

    with pytest.raises(QuarantineError) as exc:
        Masker(detectors=[Broken()]).mask_record({"text": "call me at " + PHONE},
                                                 policy=FieldPolicy.default(), fail_closed=True)
    assert PHONE not in str(exc.value)


def _tags_in_subprocess(tmp_path, key: str, hashseed: str) -> str:
    code = (
        "import json\n"
        "from piimask import Masker\n"
        "from piimask.config import Config\n"
        "r = Masker(Config(tag_style='stable')).mask_record("
        "{'text': 'my name is Ravi Kumar, call me at 9812345678 or mail ravi@example.com'})\n"
        "print(json.dumps(r['data']))\n"
    )
    env = dict(os.environ, PIIMASK_TAG_KEY=key, PYTHONHASHSEED=hashseed,
               PIIMASK_TAG_KEY_FILE=str(tmp_path / f"{hashseed}.key"))
    p = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)["text"]


def test_stable_tags_are_identical_across_processes(tmp_path):
    a = _tags_in_subprocess(tmp_path, TAG_KEY, "1")
    b = _tags_in_subprocess(tmp_path, TAG_KEY, "2")
    assert a == b
    assert len(STABLE_TAG.findall(a)) >= 3, a
    assert _tags_in_subprocess(tmp_path, "another-key", "1") != a


# 10. raw originals are not kept by default
def _run_bulk(tmp_path, opts):
    from piimask.bulk import JobManager, Limits
    mgr = JobManager(tmp_path / "jobs", Limits(retention_hours=24))
    job = mgr.create({"detectors": [{"kind": "rules"}]}, opts)
    data = ("call me at " + PHONE).encode()
    mgr.add_upload(job.id, "a.txt", io.BytesIO(data), len(data))
    mgr.start(job.id, 1)
    deadline = time.time() + 90
    while mgr.get(job.id).status not in ("done", "cancelled"):
        assert time.time() < deadline, "bulk job did not finish"
        time.sleep(0.1)
    done = mgr.get(job.id)
    assert done.totals["records"] == 1 and done.totals["failed"] == 0, done.files
    return done


def test_bulk_deletes_raw_originals_by_default(tmp_path):
    job = _run_bulk(tmp_path, None)
    assert job.summary()["keep_inputs"] is False
    assert not list((job.dir / "in").iterdir()), "raw original still on disk"


def test_bulk_keeps_originals_only_when_asked(tmp_path):
    job = _run_bulk(tmp_path, {"keep_inputs": True})
    assert job.summary()["keep_inputs"] is True
    assert len(list((job.dir / "in").iterdir())) == 1


# 11. machine HTTP API
API_TOKEN = "slice1-api-token"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def start_server(tmp_path):
    """Run ``piimask ui`` with a UI user already in the auth store."""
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


def _http(port, method, path, body=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request(method, path, None if body is None else json.dumps(body), headers)
        r = conn.getresponse()
        return r.status, r.read().decode("utf-8", "replace")
    finally:
        conn.close()


def test_healthz_needs_no_auth(start_server):
    status, body = _http(start_server(), "GET", "/healthz")
    assert status == 200, body
    assert json.loads(body)["status"] == "ok"


def test_bearer_token_masks_records_even_with_ui_users(start_server):
    records = [{"text": "call me at " + PHONE}, {"phone": PHONE}]
    status, body = _http(start_server(), "POST", "/v1/mask/records",
                         {"records": records, "fail_closed": True}, API_TOKEN)
    assert status == 200, body
    assert len(json.loads(body)["results"]) == len(records)
    assert PHONE not in body


@pytest.mark.parametrize("token", [None, "wrong-token"], ids=["missing", "wrong"])
def test_bad_bearer_token_is_401(start_server, token):
    status, body = _http(start_server(), "POST", "/v1/mask/records",
                         {"records": [{"text": "call me at " + PHONE}]}, token)
    assert status == 401, body
    assert PHONE not in body


def test_quarantine_is_422_and_echoes_nothing(start_server):
    port = start_server("detectors: []\n")        # nothing gets masked, so the leak check must fire
    canary_name = "Zebulon Quark"
    status, body = _http(port, "POST", "/v1/mask/records",
                         {"records": [{"note": f"{canary_name} says call me at {PHONE}"}], "fail_closed": True}, API_TOKEN)
    assert status == 422, body
    assert json.loads(body)["error"] == "quarantined"
    assert PHONE not in body and canary_name not in body
