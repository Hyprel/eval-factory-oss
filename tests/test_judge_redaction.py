# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Call metadata and variables shown to a judge model (LLM judge {{metadata}}/{{dynamic_variables}})
leave out server-only bookkeeping, secret-looking keys and values, and passwords in URLs."""
from app.eval import redact
from app.eval.context import build_data
from app.eval.judge import build_judge_messages

META = {
    "branch": "Pune",
    "auth_token": "sk-xyz",
    "cb": "https://u:p@x.com/hook?q=1",
    "moved_from": {"agent_id": 3}, "stt_debug": {"x": 1}, "loop_examined": {"at": "t"}, "loop_recheck": {}, "recording_source": "upload",
    "linked_at": "2026-12-01", "timings": {"source": "audio"}, "audio_error": "", "has_audio": True,
    "check": True, "simulated": True, "replayed_from": 7, "prompt_version": 2,
    "nested": {"session_id": "abc", "note": "call back after 5", "hash": "0123456789abcdef0123456789abcdef01234567"},
    "tags": ["vip", "ghp_abcdefghijklmnopqrstuvwxyz0123456789"],
}
VARS = {"customer_name": "Asha", "api_key": "k", "authorUrl": "https://example.com", "Authorization": "Bearer abc.def", "plan": "gold",
        "blob": "QWxhZGRpbjpvcGVuIHNlc2FtZQQWxhZGRpbjpvcGVuIHNlc2FtZQ==", "password": "hunter2"}


H = redact.HIDDEN


def test_helper_drops_server_keys_secret_keys_and_secret_values():
    meta = redact.judge_view(META)
    assert meta["branch"] == "Pune" and meta["cb"] == "https://x.com/hook?q=1"
    for gone in ("auth_token", "moved_from", "stt_debug", "loop_examined", "loop_recheck", "recording_source", "linked_at", "timings",
                 "audio_error", "has_audio", "check", "simulated", "replayed_from", "prompt_version"):
        assert gone not in meta, gone
    assert meta["nested"] == {"session_id": "abc", "note": "call back after 5", "hash": H}
    assert meta["tags"] == ["vip", H]
    vars_ = redact.judge_view(VARS)
    assert vars_ == {"customer_name": "Asha", "authorUrl": "https://example.com", "plan": "gold", "blob": H}
    text = str(meta) + str(vars_)
    for secret in ("sk-xyz", "u:p@", "hunter2", "Bearer", "ghp_", "abc.def"):
        assert secret not in text


# precise: secrets caught, ordinary values kept

JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"


def _one(value):
    return redact.judge_view({"v": value})["v"]


def test_secret_query_parameters_lose_their_value_and_keep_the_url():
    for param in ("token", "api_key", "sig", "signature", "access_token", "secret", "password", "auth", "key"):
        url = f"https://cdn.example.com/rec.mp3?id=42&{param}=S3cr3tVal&lang=hi"
        assert _one(url) == f"https://cdn.example.com/rec.mp3?id=42&{param}={H}&lang=hi", param
    assert _one("see https://x.com/a?token=abc#frag") == f"see https://x.com/a?token={H}#frag"
    assert _one("https://x.com/?page=2&sort=asc") == "https://x.com/?page=2&sort=asc"


def test_pem_bearer_in_text_and_credential_patterns_are_hidden():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA1x\nabc==\n-----END RSA PRIVATE KEY-----"
    out = _one(f"key file:\n{pem}\nthanks")
    assert "MIIEow" not in out and "PRIVATE KEY" not in out and out.startswith("key file:") and out.endswith("thanks")
    out = _one(f"headers were Authorization: Bearer {JWT} and nothing else")
    assert "eyJ" not in out and out.startswith("headers were") and out.endswith("and nothing else")
    assert "eyJ" not in _one(f"token is {JWT}")
    assert "dXNlcjpwYXNzd29yZA" not in _one("sent Basic dXNlcjpwYXNzd29yZA== to the API")
    for value in ("sk-proj-abcdefghijklmnop1234", "ghp_abcdefghijklmnopqrstuvwxyz0123456789", "xoxb-1234567890-abcdefghij",
                  "AKIAIOSFODNN7EXAMPLE", "AIzaSyA1234567890abcdefghijklmnopqrstuv"):
        assert _one(f"value {value} end") == f"value {H} end", value


def test_pass_pin_cvv_keys_and_card_numbers():
    out = redact.judge_view({"pass": "x", "card_pin": "1234", "pin": "9999", "cvv": "123", "db_pass": "y", "card": "4111 1111 1111 1111",
                             "note": "card 5500-0000-0000-0004 on file", "pin_code": "411001", "pass_rate": 0.7})
    assert out == {"card": "•••• 1111", "note": "card •••• 0004 on file", "pin_code": "411001", "pass_rate": 0.7}
    assert _one("4111111111111112") == "4111111111111112"  # fails Luhn: not a card


def test_ordinary_values_and_keys_are_kept():
    plain = {
        "customer_id": "3f2b8c1e-9a4d-4e7b-b1c2-0d9e8f7a6b5c",
        "outcome": "customer_requested_callback_later",
        "reason": "thecallerwantedtospeaktoamanageraboutrefunds",
        "token_count": 1234, "session_id": "s-889", "session_language": "hi", "otp_verified": True, "signature_dish": "biryani",
        "auth_status": "ok", "monkey_key": "banana", "phone": "+91 98765 43210", "name": "Asha Rao", "amount": "₹12,500",
        "date": "2026-12-17", "order": "ORD-7781", "started_ms": 1734412345678, "started_text": "1734412345678",
        "plan": "Basic plan", "note": "the bearer of this card called",
    }
    assert redact.judge_view(plain) == plain


def test_key_names_are_matched_by_whole_words():
    secret = ("token", "accessToken", "api-key", "apiKey", "ApiKey", "client_secret", "privateKey", "private_key", "signing_key", "key",
              "auth", "basic_auth", "x-signature", "Authorization", "cookie", "session_cookie", "credentials", "pwd", "passwd")
    kept = ("token_count", "session_id", "session_language", "otp_verified", "signature_dish", "auth_status", "monkey_key",
            "key_points", "password_length", "token_expires", "keyboard", "author")
    assert [k for k in secret if not redact.secret_key(k)] == []
    assert [k for k in kept if redact.secret_key(k)] == []


def _data():
    return build_data(source="production", mode="voice", transcript=[{"role": "agent", "content": "Hi"}], duration_s=5,
                      ended_reason="caller_hangup", metadata=dict(META), dynamic_variables=dict(VARS))


def test_llm_judge_prompt_renders_the_filtered_view():
    metric = {"name": "m", "prompt": "Meta: {{metadata}}\nVars: {{dynamic_variables}}\nOne: {{dynamic_variables.customer_name}} {{metadata.auth_token}}",
              "trigger": "custom", "trigger_prompt": "When {{metadata.cb}}"}
    text = build_judge_messages(metric, _data())[1]["content"]
    assert "Pune" in text and "Asha" in text and "https://x.com/hook" in text
    for secret in ("sk-xyz", "u:p@", "hunter2", "stt_debug", "loop_examined", "Bearer"):
        assert secret not in text, secret


def test_dates_and_times_are_not_card_numbers():
    # these pairs' 16 digits pass the Luhn check, so only their date grouping keeps them from being masked
    for a, b in (("2026-12-01", "2026-12-03"), ("2026-12-01", "2026-12-11")):
        assert _one(f"{a} {b}") == f"{a} {b}"
        assert _one(f"date {a}, {b}") == f"date {a}, {b}"
        assert _one(f"from {a} to {b}") == f"from {a} to {b}"
    assert _one("date 2026-12-17, 2026-12-18") == "date 2026-12-17, 2026-12-18"
    assert _one("17-12-2026 01-12-2026") == "17-12-2026 01-12-2026"
    assert _one("20261201 20261203") == "20261201 20261203"
    assert _one("2026-12-01 10:15 2026-12-03") == "2026-12-01 10:15 2026-12-03"


def test_card_groupings_are_still_masked():
    for card in ("4111 1111 1111 1111", "4111-1111-1111-1111", "4111111111111111"):
        assert _one(f"card {card} ok") == "card •••• 1111 ok", card
    assert _one("amex 3782 822463 10005") == "amex •••• 0005"
    assert _one("3782-822463-10005") == "•••• 0005"
    assert _one("4111 1111 1111 1111 128") == "•••• 1128"  # 4-4-4-4-3 (19 digits)
    assert _one("4111 1111 1111 1111 2026") == "•••• 1111 2026"  # a card, then a year: the card is masked
    assert _one("4111 1111-1111 1111") == "4111 1111-1111 1111"  # mixed separators: not a card


# final round: JSON strings, key: value text, more keys, Aadhaar
import json  # noqa: E402


def test_json_encoded_strings_are_parsed_and_cleaned():
    assert json.loads(redact.judge_view({"note": '{"token": "zzzzzzzz"}'})["note"]) == {}
    assert json.loads(_one('{"password": "hunter2pass"}')) == {}
    assert json.loads(_one('{"api_key": "q1w2e3r4t5y6", "plan": "gold"}')) == {"plan": "gold"}
    assert json.loads(_one('{"headers": {"Authorization": "abc123def456ghi", "Accept": "json"}}')) == {"headers": {"Accept": "json"}}
    assert json.loads(_one('[{"secret": "s"}, "ok"]')) == [{}, "ok"]
    # ordinary JSON text is left exactly as written; not-JSON stays text
    assert _one('{"a":1,  "b": [2, 3]}') == '{"a":1,  "b": [2, 3]}'
    assert _one("{not json}") == "{not json}"
    for text in ("hunter2pass", "zzzzzzzz", "q1w2e3r4t5y6", "abc123def456ghi"):
        assert text not in json.dumps(redact.judge_view({"a": '{"password": "hunter2pass"}', "b": '{"token": "zzzzzzzz"}',
                                                         "c": '{"api_key": "q1w2e3r4t5y6"}', "d": '{"headers": {"Authorization": "abc123def456ghi"}}'}))


def test_json_strings_over_the_caps_are_not_parsed():
    big = '{"password": "hunter2pass", "pad": "' + "x" * (redact.JSON_MAX + 10) + '"}'
    assert "hunter2pass" not in _one(big)
    deep = "[" * (redact.JSON_DEPTH + 5) + '{"token": "zzzzzzzz"}' + "]" * (redact.JSON_DEPTH + 5)
    assert "zzzzzzzz" not in _one(deep)


def test_key_value_pairs_in_free_text():
    cases = {
        "password: hunter2": f"password: {H}",
        "password=hunter2&x=1": f"password={H}&x=1",
        "api-key: 9f8e7d6c5b4a": f"api-key: {H}",
        "X-API-Key: abc-123": f"X-API-Key: {H}",
        "api_key: abcd1234, then ok": f"api_key: {H}, then ok",
        "the wifi password is set; password = 'open sesame'; done": f"the wifi password is set; password = {H}; done",
        'creds {"pwd" : "x1"}': f'creds {{"pwd" : {H}}}',
        "session_token=abc;path=/": f"session_token={H};path=/",
    }
    for text, want in cases.items():
        assert _one(text) == want, text
    for text in ("Status: confirmed", "Amount: 500", "pass rate: 80%", "pin code: 560001", "Time 10:15:30", "see https://x.com/a",
                 "token count: 1234", "session_id=abc", "auth status: ok", "Note: call back"):
        assert _one(text) == text, text


def test_more_secret_key_names():
    secret = ("session", "sessionKey", "session_key", "session_token", "auth_key", "x_auth_key", "auth_code", "hmac_key", "encryption_key",
              "ssh_key", "account_key", "storage_key", "webhook_key", "cvc", "cvv2", "passcode", "passkey", "aadhaar", "aadhar",
              "customer_aadhaar")
    kept = ("session_id", "session_language", "auth_status", "aadhaar_verified", "pin_code", "pass_rate", "uid", "user_uid", "customer_uid")
    assert [k for k in secret if not redact.secret_key(k)] == []
    assert [k for k in kept if redact.secret_key(k)] == []


def _aadhaar(prefix: str) -> str:
    """A Verhoeff-valid 12-digit number: `prefix` (11 digits) and its check digit."""
    return next(prefix + d for d in "0123456789" if redact.verhoeff(prefix + d))


def test_aadhaar_numbers_are_masked_and_phone_numbers_kept():
    assert redact.verhoeff("2363") and not redact.verhoeff("2364")  # the textbook example
    num = _aadhaar("23412341234")
    spaced, dashed = f"{num[:4]} {num[4:8]} {num[8:]}", f"{num[:4]}-{num[4:8]}-{num[8:]}"
    assert _one(f"id {spaced} given") == f"id •••• {num[-4:]} given"
    assert _one(dashed) == f"•••• {num[-4:]}"
    assert _one(f"Aadhaar no. {num}") == f"Aadhaar no. •••• {num[-4:]}"
    assert _one(f"caller's UID is {num}.") == f"caller's UID is •••• {num[-4:]}."
    assert _one(f"aadhar: {spaced}") == f"aadhar: •••• {num[-4:]}"
    # no keyword and no 4-4-4 grouping: never masked (phone numbers, ids)
    assert _one(num) == num
    assert _one("call 919876543210 back") == "call 919876543210 back"
    assert _one("+91 98765 43210") == "+91 98765 43210"
    bad = num[:-1] + str((int(num[-1]) + 1) % 10)
    assert _one(f"{bad[:4]} {bad[4:8]} {bad[8:]}") == f"{bad[:4]} {bad[4:8]} {bad[8:]}"  # fails Verhoeff
    assert redact.judge_view({"aadhaar": num, "uid": "u-1", "name": "Asha"}) == {"uid": "u-1", "name": "Asha"}  # a user id stays


def test_url_credentials_scan_stays_linear_on_long_text():
    """A pathological value (no "://" for 80 KB) must not take seconds (review: the scheme pattern was quadratic)."""
    import time
    start = time.perf_counter()
    redact.judge_view({"note": "a-" * 40000 + ":"})
    assert time.perf_counter() - start < 1.0
    assert redact.judge_view({"cb": "https://u:p@x.com/"}) == {"cb": "https://x.com/"}
