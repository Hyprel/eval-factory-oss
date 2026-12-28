# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What of a call's metadata and variables a judge model may read.

Our own LLM judges ({{metadata}}, {{dynamic_variables}}, a custom trigger) send these
to the project's judge model. Senders put anything in them, and the server adds its own bookkeeping, so the judge
gets a filtered copy:

- no server-only keys;
- no key whose name is a secret's (matched by whole words, so `token_count` or `auth_status` stay);
- credentials inside values replaced by HIDDEN, matched by strong patterns only (provider key formats, JWTs, PEM
  blocks, Bearer/Basic credentials, secret URL parameters, user:password in URLs), so ordinary values such as
  UUIDs, long words, phone numbers and amounts reach the judge unchanged;
- payment card numbers (Luhn-valid) and Aadhaar numbers (Verhoeff-valid, grouped 4-4-4 or after "Aadhaar"/"UID")
  masked to their last 4 digits;
- "<secret key>: value" pairs in free text, and JSON written inside a string, cleaned like the values themselves.

Metric code (which runs here, not at a model) still reads the call's values as stored.
"""
from __future__ import annotations

import json
import re
from typing import Any

HIDDEN = "[hidden]"

# keys the server writes into call metadata for itself (call_link.py, loop_stages.py, recording_check.py,
# elevenlabs_import.py, services/ingest.py, routers/simulate.py): never part of what the caller or agent did
SERVER_KEYS = frozenset({
    "moved_from", "stt_debug", "loop_examined", "loop_recheck", "recording_source", "linked_at", "timings", "audio_error",
    "has_audio", "check", "simulated", "replayed_from", "prompt_version", "scores_stale", "audio_delivery",
})

_ALWAYS = frozenset({"token", "secret", "password", "passwd", "pwd", "cvv", "cvv2", "cvc", "passcode", "passkey", "apikey",
                     "credential", "credentials", "cookie", "cookies", "bearer", "authorization", "privatekey", "accesskey",
                     "clientsecret", "otp", "aadhaar", "aadhar"})
_LAST_ONLY = frozenset({"auth", "signature", "pass", "pin"})       # secret as the whole key or its last word
_KEY_AFTER = frozenset({"api", "access", "secret", "private", "client", "signing", "auth", "hmac", "encryption", "ssh", "account",
                        "storage", "session", "webhook"})
# a last word that says the key describes a secret rather than holds one: token_count, otp_verified, password_length
_DESCRIPTORS = frozenset({"count", "id", "type", "status", "language", "verified", "enabled", "length", "name", "dish", "at",
                          "ttl", "expires", "expiry", "used", "required", "set", "present"})


def _words(key: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", key))
    return [w for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if w]


def secret_key(key: Any) -> bool:
    """Whether a metadata or variable key names a secret, by its whole words."""
    words = _words(str(key))
    if not words or (len(words) > 1 and words[-1] in _DESCRIPTORS):
        return False
    if any(w in _ALWAYS for w in words):
        return True
    if words[-1] in _LAST_ONLY:
        return True
    if words in (["key"], ["session"]) or any(w == "key" and i > 0 and words[i - 1] in _KEY_AFTER for i, w in enumerate(words)):
        return True
    if any(w == "code" and i > 0 and words[i - 1] == "auth" for i, w in enumerate(words)):  # auth_code, not pin_code
        return True
    return False

_PEM = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)", re.S)
_AUTH_HEADER = re.compile(r"(?i)\b((?:proxy-)?authorization\s*[:=]\s*)(?:(?:bearer|basic|token|digest)\s+)?[^\s,;]+")
_BEARER = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{12,}=*")
# "Basic <base64>": the credential must look like base64 (a digit, '+', '/', '=' or several capitals), not a word
_BASIC = re.compile(r"\bBasic\s+(?=[A-Za-z0-9+/]*(?:[0-9+/=]|[A-Z][a-z0-9+/]*[A-Z]))[A-Za-z0-9+/]{8,}=*")
_TOKENS = re.compile(
    r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_\-]{10,}"                       # sk-..., sk_live_..., pk_test_..., sk-proj-...
    r"|\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}"
    r"|\bxox[abposr]-[A-Za-z0-9\-]{10,}"
    r"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    r"|\bAIza[0-9A-Za-z_\-]{35}"
    r"|\beyJ[A-Za-z0-9_\-]{4,}\.[A-Za-z0-9_\-]{4,}\.[A-Za-z0-9_\-]*"  # a JWT
)
# 40+ characters of pure hex or base64 with letters and digits (a hash, a raw key); never a UUID or a word
_LONG = re.compile(r"(?<![A-Za-z0-9+/_\-])[A-Za-z0-9+/]{40,}={0,2}(?![A-Za-z0-9+/_\-])")
_URL_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]{0,31}://)[^/@\s?#]{1,256}@")  # bounded: linear on long text
_URL_PARAM = re.compile(r"([?&;])([^=&#\s]+)=([^&#\s]*)")
_SECRET_PARAMS = frozenset({"sig", "key", "code_verifier", "x-amz-signature", "x-amz-credential", "x-amz-security-token", "x-goog-signature"})
_CARD = re.compile(r"(?<![\d-])[2-6]\d(?:[ -]?\d){11,17}(?![\d-])")


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


# how card numbers are grouped when written with separators (Visa/Mastercard 4-4-4-4, Amex 4-6-5, 19-digit 4-4-4-4-3).
# Anything else with separators (dates like 2026-12-01 2026-12-03, times) is not a card, whatever Luhn says
CARD_GROUPS = ((4, 4, 4, 4, 3), (4, 4, 4, 4), (4, 6, 5))


def _card(m: re.Match[str]) -> str:
    text = m.group(0)
    groups = re.split(r"[ -]", text)
    if len(groups) == 1:  # no separators: 13 to 19 digits
        return f"•••• {text[-4:]}" if 13 <= len(text) <= 19 and _luhn(text) else text
    if len(set(re.findall(r"[ -]", text))) > 1:  # one kind of separator in a card number
        return text
    sizes = tuple(len(g) for g in groups)
    for pattern in CARD_GROUPS:
        if sizes[: len(pattern)] == pattern:
            sep = text[4]
            card = "".join(groups[: len(pattern)])
            if _luhn(card):
                rest = groups[len(pattern):]
                return f"•••• {card[-4:]}" + ("".join(sep + g for g in rest) if rest else "")
    return text


def _param(m: re.Match[str]) -> str:
    name = m.group(2)
    if name.lower() in _SECRET_PARAMS or secret_key(name):
        return f"{m.group(1)}{name}={HIDDEN}"
    return m.group(0)


def _long(m: re.Match[str]) -> str:
    text = m.group(0)
    return HIDDEN if re.search(r"[A-Za-z]", text) and re.search(r"\d", text) else text


# "<key>: <value>" or "<key>=<value>" in free text, the key of up to three words ("wifi password", "X-API-Key") and
# maybe quoted; the value runs to the next whitespace, &, comma or semicolon, or is a quoted string
_PAIR = re.compile(
    r"""(?<![A-Za-z0-9_\-])([A-Za-z][A-Za-z0-9_\-]*(?: [A-Za-z][A-Za-z0-9_\-]*){0,2})(["']?\s*[:=]\s*)("[^"]*"|'[^']*'|[^\s&,;"'}\]]+)"""
)


def _pair(m: re.Match[str]) -> str:
    if m.group(3).startswith((HIDDEN[:-1], "••••")):  # already hidden or masked by a rule above
        return m.group(0)
    words = m.group(1).split(" ")
    # "the wifi password": the key is the last words of the phrase, so try each ending
    if any(secret_key(" ".join(words[i:])) for i in range(len(words))):
        return m.group(1) + m.group(2) + HIDDEN
    return m.group(0)


# Aadhaar: 12 digits with a Verhoeff check digit, masked when grouped 4-4-4 or written just after "Aadhaar"/"UID"
_VERHOEFF_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
               [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
               [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
               [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VERHOEFF_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
               [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
               [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


_AADHAAR_GROUPED = re.compile(r"(?<![\d-])(?<!\d )\d{4}([ -])\d{4}\1\d{4}(?![\d-])(?! \d)")
_AADHAAR_NEAR = re.compile(r"(?i)(\b(?:aadhaar|aadhar|uid)\b[^\d]{0,20}?)(\d{4}[ -]?\d{4}[ -]?\d{4})(?![\d])")


def _aadhaar(digits_text: str) -> str:
    digits = re.sub(r"\D", "", digits_text)
    return f"•••• {digits[-4:]}" if len(digits) == 12 and verhoeff(digits) else digits_text


def clean_text(text: str) -> str:
    """`text` with credentials replaced by HIDDEN and card and Aadhaar numbers masked; everything else as it was."""
    text = _PEM.sub(HIDDEN, text)
    text = _AUTH_HEADER.sub(lambda m: m.group(1) + HIDDEN, text)
    text = _BEARER.sub(HIDDEN, text)
    text = _BASIC.sub(HIDDEN, text)
    text = _TOKENS.sub(HIDDEN, text)
    text = _URL_USERINFO.sub(r"\1", text)
    text = _URL_PARAM.sub(_param, text)
    text = _CARD.sub(_card, text)
    text = _AADHAAR_NEAR.sub(lambda m: m.group(1) + _aadhaar(m.group(2)), text)
    text = _AADHAAR_GROUPED.sub(lambda m: _aadhaar(m.group(0)), text)
    text = _PAIR.sub(_pair, text)  # after the masks: "aadhaar: 2341 2341 2346" keeps its last 4 digits
    return _LONG.sub(_long, text)


JSON_MAX = 100_000  # characters: a JSON-encoded string longer than this is cleaned as text only
JSON_DEPTH = 32     # nesting levels cleaned; anything deeper is hidden


def _json_text(text: str, depth: int) -> Any:
    """A string holding JSON: its structure cleaned and written back, or as it was when nothing in it changed.
    None when it is not JSON (or too big to parse)."""
    stripped = text.strip()
    if not stripped or stripped[0] not in "[{" or len(stripped) > JSON_MAX:
        return None
    try:
        parsed = json.loads(stripped)
    except (ValueError, RecursionError):
        return None
    if not isinstance(parsed, (dict, list)):
        return None
    cleaned = _clean(parsed, depth + 1)
    return text if cleaned == parsed else json.dumps(cleaned, ensure_ascii=False)


def _clean(value: Any, depth: int = 0) -> Any:
    if depth > JSON_DEPTH:
        return HIDDEN
    if isinstance(value, dict):
        return {k: _clean(v, depth + 1) for k, v in value.items() if not secret_key(k)}
    if isinstance(value, (list, tuple)):
        return [_clean(v, depth + 1) for v in value]
    if isinstance(value, str):
        as_json = _json_text(value, depth)
        return as_json if as_json is not None else clean_text(value)
    return value


def judge_view(values: Any) -> dict[str, Any]:
    """A copy of call metadata or variables that is safe to show a judge model."""
    if not isinstance(values, dict):
        return {}
    return _clean({k: v for k, v in values.items() if k not in SERVER_KEYS})


def judge_data(data: dict[str, Any]) -> dict[str, Any]:
    """`data` with its metadata and variables replaced by their judge views, for rendering a judge's prompt."""
    return {**data, "metadata": judge_view(data.get("metadata")), "dynamic_variables": judge_view(data.get("dynamic_variables"))}
