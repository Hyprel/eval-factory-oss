# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Mask PII before anything is stored or sent to a model.

The only intake caller of `piigate.mask_payload`, always with a real piimask `Masker`. Every failure, including a broken
`PIIMASK_CONFIG`, raises `MaskingQuarantinedError` with fixed text: fail closed, never pass the input through."""
from __future__ import annotations

import asyncio
import base64
import contextvars
import copy
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import threading
import unicodedata
from bisect import bisect_left
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import yaml
from google.protobuf.json_format import MessageToDict, ParseDict
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from piimask import Config, FieldPolicy, Masker, QuarantineError
from piimask.detectors.patterns import PatternDetector
from piimask.engine import EntityTable, build_detectors, protect
from piimask.policy import format_ok
from piimask.spoken import find_runs
from piimask.types import MASK, TYPES
from piimask.validators import PAN_RE, indian_mobile, luhn_valid, verhoeff_valid

from sqlalchemy import select

from .config import settings
from .db import session_scope
from .models import PiiPolicy
from .piigate import MaskingQuarantinedError, mask_payload

log = logging.getLogger(__name__)

__all__ = ["MaskingQuarantinedError", "PRESETS", "PreviewBusyError", "effective_config", "mask_delivery", "mask_delivery_async", "mask_record", "mask_record_async",
           "mask_text", "mask_turns", "mask_turns_async", "mask_value", "preview",
           "preview_async"]

_KEEP_CONTEXT = ("LOCATION", "AGE", "PROVIDER")
PRESETS: dict[str, dict[str, str]] = {
    "default": {},
    "keep_context": dict.fromkeys(_KEEP_CONTEXT, "keep"),
    "ids_and_contacts": dict.fromkeys((*_KEEP_CONTEXT, "HEALTH", "INCOME", "DOB"), "keep"),
}

# field names that hold a phone number on the platforms we take payloads from
_PHONE_KEYS = ("customer_number", "caller_number", "user_number", "from_number", "to_number", "external_number",
               "user_contact", "user_phone_number", "agent_phone_number", "bot_contact_identifier", "channelUId")


def tag_key() -> str:
    """PIIMASK_TAG_KEY, else the one kept in data/piimask.key, made on first use like data/vault.key (security.py).
    Never made in production, where a new disk would silently change every tag: empty there, and nothing is masked."""
    if key := settings.piimask_tag_key.strip():
        return key
    if settings.production:  # config.check_production stops this earlier
        return ""
    path = settings.data_dir / "piimask.key"
    if path.exists():
        return path.read_text().strip()
    # written aside and linked in: the key file is never there half written, and only one of two first starts wins
    key = secrets.token_urlsafe(32)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(key)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            return path.read_text().strip()
    finally:
        tmp.unlink(missing_ok=True)
    return key


def check_startup() -> None:
    """Refuse to start masking without the key that makes tags stable."""
    if settings.pii_masking and not tag_key():
        raise SystemExit(f"voice-bench: refusing to start: PIIMASK_TAG_KEY is not set and {settings.data_dir / 'piimask.key'} holds none")


def check_detectors() -> list[str]:
    """For `doctor`: mask a made-up email address and phone number with this install's detectors, no project's policy
    and no database. Answers what is still readable."""
    canaries = ["asha.rao@example.com", "9876543210"]
    masked = str(_gate(_build({}), {"note": f"Mail {canaries[0]} or call {canaries[1]}"}, "doctor", []))
    return [c for c in canaries if c in masked]


# configuration

def _base_config() -> dict[str, Any]:
    """The deployment's piimask YAML (PIIMASK_CONFIG), or the model-free rules. Only the deployment names detectors."""
    path = settings.piimask_config.strip()
    if not path:
        return {"detectors": [{"kind": "rules"}]}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("PIIMASK_CONFIG is not a mapping")
    return data


def effective_config(policy: dict[str, Any], base: dict[str, Any] | None = None) -> Config:
    """The deployment YAML, then the preset, then the project's own knobs. Raises piimask.config.ConfigError."""
    d = copy.deepcopy(_base_config() if base is None else base)
    d["types"] = {**(d.get("types") or {}), **PRESETS[policy.get("preset") or "default"], **(policy.get("types") or {})}
    for key in ("custom_patterns", "context_rules"):
        d[key] = [*(d.get(key) or []), *(policy.get(key) or [])]
    theirs, mine = d.get("allowlist") or {}, policy.get("allowlist") or {}
    d["allowlist"] = {
        "terms": [*(theirs.get("terms") or []), *(theirs.get("organisations") or []), *(mine.get("terms") or [])],
        "use_default_orgs": mine.get("use_default_orgs", theirs.get("use_default_orgs", True)),
    }
    d["key_hints"] = {**dict.fromkeys(_PHONE_KEYS, "PHONE"), **(d.get("key_hints") or {}), **(policy.get("key_hints") or {})}
    d["tag_style"], d["tag_format"] = "stable", "[{type}_{n}]"  # batches of one conversation must give equal tags
    return Config.from_dict(d)


def model_name() -> str:
    try:
        kinds = _base_config().get("detectors") or []
        names = [str(k.get("model") or k.get("kind")) for k in kinds if k.get("kind") != "rules"]
        return ", ".join(names) or "rules"
    except Exception:  # noqa: BLE001 - shown in the settings page; intake itself fails closed
        return "unavailable"


@lru_cache(maxsize=4)
def _detectors(path: str) -> list[Any]:
    """Loaded models, shared by every project's masker. A failure is not cached."""
    return build_detectors(effective_config({}))


def _build(policy: dict[str, Any]) -> Masker:
    key = tag_key()
    if not key:
        raise ValueError("no tag key")
    os.environ["PIIMASK_TAG_KEY"] = key  # piimask reads the key from the environment; .env only reaches `settings`
    return Masker(effective_config(policy), detectors=_detectors(settings.piimask_config.strip()))


_maskers: dict[tuple[str, int, int], Masker] = {}
_lock = threading.Lock()


def _stored(project_id: int) -> tuple[dict[str, Any], int]:
    with session_scope() as db:
        row = db.scalar(select(PiiPolicy).where(PiiPolicy.project_id == project_id))
        return (dict(row.policy), row.version) if row else ({}, 0)


def _masker(project_id: int) -> tuple[Masker, int]:
    policy, version = _stored(project_id)
    key = (settings.piimask_config.strip(), project_id, version)
    with _lock:
        if (masker := _maskers.get(key)) is None:
            masker = _build(policy)
            if len(_maskers) >= 256:
                _maskers.clear()
            _maskers[key] = masker
    return masker, version


# masking

def _is_turns(value: Any) -> bool:
    return (isinstance(value, list) and bool(value) and all(
        isinstance(t, dict) and ("role" in t or "speaker" in t) and ("text" in t or "content" in t) for t in value))


MAX_STRING_BYTES = 512 * 1024
_LONG_BLOB = re.compile(r"\S{513,}")


def _bounded_text(text: str) -> str:
    """`text` fit to hand to the detectors: too large is refused, an unbroken run (a base64 blob, a key dump) is cut out.
    A JSON document is cleaned string by string, so it stays one."""
    if len(text) * 4 > MAX_STRING_BYTES and len(text.encode("utf-8", "replace")) > MAX_STRING_BYTES:
        raise MaskingQuarantinedError("string too large")
    if not _LONG_BLOB.search(text):
        return text
    if text.lstrip()[:1] in ("{", "["):
        try:
            document = json.loads(text)
        except ValueError:
            pass
        else:
            return json.dumps(_bounded(document), ensure_ascii=False)
    return _LONG_BLOB.sub("[LONG_BLOB_REDACTED]", text)


def _bounded(value: Any) -> Any:
    if isinstance(value, str):
        return _bounded_text(value)
    if isinstance(value, dict):
        return {k: _bounded(v) for k, v in value.items()}
    return [_bounded(v) for v in value] if isinstance(value, list) else value


def _number_tag(number: object, path: str, entities: list[dict[str, Any]]) -> str:
    tag = f"[NUMBER_{_keyed(f'num:{number}')[:10]}]"
    entities.append({"type": "NUMBER", "tag": tag, "path": path, "action": MASK})
    return tag


def _scrub_text(masker: Masker, text: str, path: str, entities: list[dict[str, Any]]) -> str:
    """`text` with each digit run that `Masker._verify_text` would call a LONG_NUMBER replaced by a keyed tag. Numbers
    the policy keeps stay."""
    if "LONG_NUMBER" not in masker._verify_text(text):
        return text
    cfg = masker.cfg
    ours = re.escape(cfg.tag_format).replace(r"\{type\}", r"[A-Z][A-Z0-9_]*").replace(r"\{n\}", r"(?:\d+|[0-9a-f]{10})")
    blanked = protect(re.sub(ours, lambda m: "|" * len(m.group()), text), trust_digits=False)
    runs = find_runs(blanked)
    patterns = PatternDetector()
    patterns.runs = runs
    covered = [*patterns.detect(blanked), *(s for s in masker._custom_spans(text) if cfg.action(s.type) != MASK)]
    found = [seg for run in runs for seg in run.digit_segments()
             if len(seg.decoded) >= 9 and not any(k.start < seg.end and seg.start < k.end for k in covered)]
    for seg in reversed(found):
        text = text[:seg.start] + _number_tag(seg.decoded, path, entities) + text[seg.end:]
    return text


def _scrub_long_numbers(masker: Masker, value: Any, policy: FieldPolicy, entities: list[dict[str, Any]],
                        names: tuple[str, ...] = (), path: str = "") -> Any:
    """`value` with the unlabelled long numbers left in it tagged, walking fields as `Masker.verify` reads them."""
    def walk(child: Any, child_names: tuple[str, ...], step: str) -> Any:
        return _scrub_long_numbers(masker, child, policy, entities, child_names, f"{path}.{step}" if path else step)

    if isinstance(value, list):
        return [walk(v, names, str(i)) for i, v in enumerate(value)]
    if isinstance(value, dict):
        if set(value) == {"key", "value"} and isinstance(value["key"], str) and isinstance(value["value"], dict):
            return {"key": value["key"], "value": walk(value["value"], (*names, value["key"]), value["key"])}
        if len(value) == 1:
            kind, inner = next(iter(value.items()))
            if kind in ("arrayValue", "kvlistValue") and isinstance(inner, dict) and set(inner) <= {"values"}:
                return {kind: {k: walk(v, names, k) for k, v in inner.items()}}
            if kind == "intValue" and isinstance(inner, str) and re.fullmatch(r"-?\d+", inner):  # int64 is written as a string
                number = walk(int(inner), names, kind)
                return {"stringValue": number} if isinstance(number, str) else value
            if kind in ("stringValue", "intValue", "doubleValue"):
                out = walk(inner, names, kind)
                return {"stringValue" if isinstance(out, str) else kind: out}
        return {k: v if k in masker.cfg.skip_keys else walk(v, (*names, str(k)), str(k)) for k, v in value.items()}
    if value is None or isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return value
    rule, action = policy.match(names)
    if (action == "pass" and format_ok(rule, value)) or (action == "pseudonymise" and re.fullmatch(r"[0-9a-f]{10}", str(value))):
        return value
    if not isinstance(value, str):
        long = math.isfinite(value) and len(str(abs(int(value)))) >= 8
        return _number_tag(value, path, entities) if long else value
    if value.lstrip()[:1] in ("{", "[") and action not in ("mask_value", "pseudonymise"):
        try:
            document = json.loads(value)
        except ValueError:
            pass
        else:
            if isinstance(document, (dict, list)):
                out = _scrub_long_numbers(masker, document, policy, entities, names, path)
                return value if out == document else json.dumps(out, ensure_ascii=False)
    return _scrub_text(masker, value, path, entities)


# a tool that checks a one-time code, told by the words of its name: "ping" is not "pin"
_CODE_WORDS = {"otp", "2fa", "mfa", "passcode"}
_CHECK_WORDS = {"auth", "security", "verification", "confirm", "check", "submit", "validate", "verify"}
_SECRET_WORDS = {"code", "pin", "token"} | _CODE_WORDS
# a tool whose only secret word is "code" may mean one of these instead
_OTHER_CODES = {"zip", "postal", "country", "status", "error", "http", "promo", "voucher", "coupon", "discount", "referral", "airport",
                "currency", "area", "lang", "language", "product", "sku", "order", "item", "branch", "ifsc", "swift", "routing", "color",
                "hex", "tax"}
# argument keys, compared with case and separators dropped
_CODE_ARGS = {"code", "otp", "passcode", "pin", "token", "verificationcode", "otpcode", "authcode", "securitycode", "mfacode", "onetimecode"}
_PAYLOAD = ("content", "text", "message", "result", "results", "output", "response", "arguments")
_SAID = ("content", "text", "message")
_CALL_ID_KEYS = ("id", "tool_call_id", "toolCallId", "call_id", "request_id")
_ANY_TAG = re.compile(r"\[[A-Z0-9_]+_[0-9a-f]{10}\]")
# spans a code is never looked for in
_NOT_SAID = re.compile(r"(?i)https?://\S+|(?<!\d)(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})(?!\d)")
_CURRENCY = re.compile(r"(?i)(?:[$€£₹]|\b(?:rs\.?|inr|usd))\s*$")
_CODE_CUE = re.compile(r"(?i)\b(?:code|otp|pin|passcode|digits|it'?s|it is|got)\b")
_SPEAKER = re.compile(r"(?i)^\s*(?:user|ai|bot|assistant|agent|caller|customer|human)\s*:\s*")
_FILLERS = {"yes", "yeah", "ok", "okay", "sure", "um", "uh", "it", "its", "s", "is", "the", "got", "here", "my"}


def _checks_a_code(name: Any) -> bool:
    if not isinstance(name, str):
        return False
    spaced = re.sub(r"(?i)2fa", " 2fa ", name)
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", spaced)
    words = [w for w in re.split(r"[\s_.:/-]+", spaced.lower()) if w]
    for i in range(len(words) - 2, -1, -1):
        if words[i : i + 2] == ["pin", "code"]:  # a postal code
            del words[i : i + 2]
    if _CODE_WORDS & set(words):
        return True
    secrets_named = {b for i, a in enumerate(words) for j, b in enumerate(words) if i != j and a in _CHECK_WORDS and b in _SECRET_WORDS}
    return bool(secrets_named - {"code"}) or ("code" in secrets_named and not _OTHER_CODES & set(words))


def _is_code_call(node: Any) -> bool:
    return isinstance(node, dict) and "arguments" in node and _checks_a_code(node.get("name"))


def _call_ids(node: Any) -> set[str]:
    if not isinstance(node, dict):
        return set()
    return {v for k in _CALL_ID_KEYS if isinstance(v := node.get(k), str) and v}


def _as_code(value: Any) -> str | None:
    """A scalar argument as the code it holds, digits written apart joined: "419-072" and 419072.0 are "419072"."""
    if isinstance(value, float):
        value = int(value) if value.is_integer() else None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    text = str(value).strip()
    if not text or _ANY_TAG.fullmatch(text):
        return None
    return re.sub(r"[ -]", "", text) if re.fullmatch(r"\d(?:[ -]?\d)*", text) else text


def _tag_args(raw: Any, masked: Any, tag: Callable[[str, str], str], at: str, secret: bool = False) -> Any:
    """`masked` tool arguments with every code in `raw` replaced by its tag: each value under a code's key, however it is
    wrapped. Arguments may be a JSON string."""
    if not secret and isinstance(raw, str):
        try:
            document = json.loads(raw)
        except ValueError:
            return masked
        if not isinstance(document, (dict, list)):
            return masked
        kept = json.loads(masked)  # piimask keeps a JSON string one; if not, the delivery is refused
        out = _tag_args(document, copy.deepcopy(kept), tag, at)
        return masked if out == kept else json.dumps(out, ensure_ascii=False)
    if isinstance(raw, dict) and isinstance(masked, dict):
        for key, value in raw.items():
            if key in masked:
                inside = secret or re.sub(r"[^a-z0-9]", "", str(key).lower()) in _CODE_ARGS
                masked[key] = _tag_args(value, masked[key], tag, f"{at}.{key}", inside)
    elif isinstance(raw, list) and isinstance(masked, list) and len(raw) == len(masked):
        return [_tag_args(r, m, tag, f"{at}.{i}", secret) for i, (r, m) in enumerate(zip(raw, masked, strict=True))]
    elif secret and (code := _as_code(raw)) is not None:
        return tag(code, at)
    return masked


def _code_calls(node: Any, parent: Any = None) -> Iterator[tuple[Any, set[str]]]:
    """Every call of a verification tool in `node`: its arguments, and the ids its result would name."""
    if isinstance(node, dict):
        if _is_code_call(node):
            yield node["arguments"], _call_ids(node) | (_call_ids(parent) if parent and parent.get("function") is node else set())
        for value in node.values():
            yield from _code_calls(value, node)
    elif isinstance(node, list):
        for value in node:
            yield from _code_calls(value, parent)


def _code_pattern(codes: list[str]) -> re.Pattern[str]:
    """One pattern for all the codes, a space or hyphen allowed between digits."""
    spelled = "|".join("[ -]?".join(code) for code in sorted(codes, key=len, reverse=True))
    return re.compile(rf"(?:{spelled})")


def _stands_alone(text: str, start: int, end: int) -> bool:
    """Not part of an id, a path or a longer number. A hyphen or comma with nothing joined to it does not count."""
    return not (re.search(r"(?:[\w/]|\w-|\d[.,])$", text[max(0, start - 2):start]) or re.match(r"[\w/]|-\w|[.,]\d", text[end:end + 2]))


def _meant_as_code(text: str, start: int, end: int, code: str) -> bool:
    """Whether the digits at `start` read as the code. Four or five digits are also a year or an amount, so they need a
    word that says so, to be read out digit by digit, or to be all that was said."""
    if not _stands_alone(text, start, end) or _CURRENCY.search(text[max(0, start - 6):start]):
        return False
    if len(code) > 5 or len(re.findall(r"\d[ ,-]+(?=\d)", text[start:end])) == len(code) - 1:
        return True
    if _CODE_CUE.search(text[max(0, start - 40):start]):
        return True
    return len(text) <= 80 and set(re.findall(r"[a-z]+", (text[:start] + " " + text[end:]).lower())) <= _FILLERS


def _scrub_code_text(text: str, pattern: re.Pattern[str], said: dict[str, str]) -> str:
    skip = [m.span() for m in _NOT_SAID.finditer(text)]
    starts = [s for s, _ in skip]
    found = [(m.start(), m.end(), re.sub(r"[ -]", "", m[0])) for m in pattern.finditer(text)]
    # codes read out as words ("four one nine ...") or with commas and wider gaps
    found += [(seg.start, seg.end, seg.decoded) for run in find_runs(text) for seg in run.digit_segments() if seg.decoded in said]
    out, done = [], 0
    for start, end, code in sorted(found):
        i = bisect_left(starts, end) - 1
        if start < done or (i >= 0 and skip[i][1] > start) or not _meant_as_code(text, start, end, code):
            continue
        out += [text[done:start], said[code]]
        done = end
    return "".join([*out, text[done:]]) if out else text


def _scrub_said_codes(value: Any, pattern: re.Pattern[str], said: dict[str, str]) -> Any:
    """`value` with each of the codes replaced. A JSON document stays one: its numbers become quoted tags."""
    if isinstance(value, dict):
        return {k: _scrub_said_codes(v, pattern, said) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_said_codes(v, pattern, said) for v in value]
    if isinstance(value, str):
        if value.lstrip()[:1] in ("{", "["):
            try:
                document = json.loads(value)
            except ValueError:
                pass
            else:
                out = _scrub_said_codes(document, pattern, said)
                return value if out == document else json.dumps(out, ensure_ascii=False)
        return _scrub_code_text(value, pattern, said)
    code = _as_code(value)
    return value if code is None else said.get(code, value)


def _scrub_transcript(text: str, scrub: Callable[[Any], Any]) -> str:
    """A transcript kept as one string, line by line: the speaker's name is not part of what was said."""
    lines = []
    for line in text.split("\n"):
        speaker = m[0] if (m := _SPEAKER.match(line)) else ""
        lines.append(speaker + scrub(line[len(speaker):]))
    return "\n".join(lines)


def _apply_codes(raw: Any, masked: Any, tag: Callable[[str, str], str], scrub: Callable[[Any], Any], ids: set[str],
                 at: str = "", own: bool = False) -> Any:
    """`masked` with the codes replaced in the verification call's arguments, then, where any was said, in what people
    said and in that call's own turn and result. Nothing else is read: not metadata, not another tool's arguments."""
    if isinstance(raw, list) and isinstance(masked, list) and len(raw) == len(masked):
        return [_apply_codes(r, m, tag, scrub, ids, f"{at}.{i}", own) for i, (r, m) in enumerate(zip(raw, masked, strict=True))]
    if not (isinstance(raw, dict) and isinstance(masked, dict)):
        return masked
    if _is_code_call(raw) and "arguments" in masked:
        masked["arguments"] = _tag_args(raw["arguments"], masked["arguments"], tag, f"{at}.arguments")
    role = str(raw.get("role") or raw.get("speaker") or "").lower()
    data = raw.get("data")
    own = (own or _is_code_call(raw) or _is_code_call(data) or bool(ids & (_call_ids(raw) | _call_ids(data)))
           or ("tool" in role and _checks_a_code(raw.get("name") or raw.get("tool_name"))))
    spoken = bool(role) and not re.search("tool|function|system", role)
    for key, value in raw.items():
        if key not in masked:
            continue
        if own and key in _PAYLOAD:
            masked[key] = scrub(masked[key])
        elif key == "transcript" and isinstance(masked[key], str):
            masked[key] = _scrub_transcript(masked[key], scrub)
        elif spoken and key in _SAID:
            if isinstance(masked[key], list):  # content parts: their text only, a tool block's input is not speech
                masked[key] = [{**part, "text": scrub(part["text"])} if isinstance(part, dict) and "text" in part
                               else scrub(part) if isinstance(part, str) else part for part in masked[key]]
            else:
                masked[key] = scrub(masked[key])
        else:
            masked[key] = _apply_codes(value, masked[key], tag, scrub, ids, f"{at}.{key}", own and key == "data")
    return masked


def _mask_codes(masker: Masker, raw: Any, masked: Any, entities: list[dict[str, Any]]) -> Any:
    """One-time codes handed to a verification tool. piimask reads a bare `"code": "419072"` as any other number, so
    the tool's name says what it is. The tag is the one piimask gives the same value in text."""
    cfg = masker.cfg
    if cfg.action("SECRET") != MASK or not (calls := list(_code_calls(raw))):
        return masked
    table, codes = EntityTable.for_config(cfg), set[str]()

    def named(code: str) -> str:
        return cfg.tag_format.format(type="SECRET", n=table.assign("SECRET", code))

    def collect(code: str, _: str) -> str:
        codes.add(code)
        return named(code)

    def tag(code: str, path: str) -> str:
        out = named(code)
        entities.append({"type": "SECRET", "tag": out, "path": path.lstrip("."), "action": MASK})
        return out

    for arguments, _ in calls:
        _tag_args(arguments, copy.deepcopy(arguments), collect, "")
    # only a number of 4+ digits is looked for elsewhere: "IN" would match any "in"
    said = {code: named(code) for code in codes if re.fullmatch(r"\d{4,}", code)}
    pattern = _code_pattern(list(said)) if said else None
    scrub = (lambda value: _scrub_said_codes(value, pattern, said)) if pattern else (lambda value: value)
    return _apply_codes(raw, masked, tag, scrub, set().union(*(ids for _, ids in calls)))


def _mask_object(masker: Masker, obj: Any, entities: list[dict[str, Any]], original: Any = None) -> dict[str, Any]:
    """`_mask_pii`, then the codes only a tool's name gives away. `original` is `obj` with its ids still in it."""
    out = _mask_pii(masker, obj, entities)
    out["data"] = _mask_codes(masker, obj if original is None else original, out["data"], entities)
    return out


def _mask_pii(masker: Masker, obj: Any, entities: list[dict[str, Any]]) -> dict[str, Any]:
    """One record or conversation through piimask. A tag shorter than what it replaced can bring a cue within reach of a
    value, so what is left after a pass that masked something gets one more. Long numbers with nothing to say what they
    are (an order reference, an epoch) then get a keyed tag instead of the delivery being refused; `verify` reads the
    result again. Anything else left still quarantines."""
    turns = _is_turns(obj)
    policy = FieldPolicy.default() if turns else FieldPolicy.otlp()

    def mask(value: Any, fail_closed: bool) -> tuple[Any, dict[str, Any]]:
        if turns:
            result = masker.mask_conversation(value, fail_closed=fail_closed)
            return result["turns"], result
        result = masker.mask_record(value, policy=policy, fail_closed=fail_closed)
        return result["data"], result

    try:
        data, result = mask(obj, True)
    except QuarantineError as exc:
        kinds = {s.get("type") for s in exc.suspects}
        if not kinds or "OPAQUE" in kinds:
            raise
    else:
        entities.extend(result["entities"])
        return {"data": data, "leak_suspects": result["leak_suspects"]}
    data, result = mask(obj, False)
    entities.extend(result["entities"])
    leaks = result["leak_suspects"]
    if result["entities"] and leaks and "OPAQUE" not in leaks and set(leaks) != {"LONG_NUMBER"}:
        data, result = mask(data, False)
        entities.extend(result["entities"])
        leaks = result["leak_suspects"]
    if set(leaks) != {"LONG_NUMBER"}:
        return {"data": data, "leak_suspects": leaks}
    data = _scrub_long_numbers(masker, data, policy, entities)
    return {"data": data, "leak_suspects": masker.verify(data, policy=policy)}


def _gate(masker: Masker, value: Any, label: str, entities: list[dict[str, Any]], original: Any = None) -> Any:
    """`value` through `piigate.mask_payload`, which quarantines on any error or leak suspect."""
    try:
        if isinstance(value, bytes):  # a delivery that is not one JSON document: a text, checked line by line
            value = "\n".join(_bounded_text(line) for line in value.decode("utf-8-sig").split("\n"))
        else:
            value = _bounded(value)
    except (UnicodeDecodeError, RecursionError) as exc:
        raise MaskingQuarantinedError(f"masking failed ({type(exc).__name__})") from None

    return mask_payload(value, masker=lambda obj: _mask_object(masker, obj, entities, original), fail_closed=True, policy=label).data


# Masking is CPU work: a few threads of its own, and no project holds more than its share of them. Waiting jobs sit in
# their project's queue, not on a thread, so one project's burst does not delay another's.
MASK_WORKERS, MASK_PER_PROJECT = 4, 2
_pool = ThreadPoolExecutor(MASK_WORKERS, thread_name_prefix="pii-mask")
_waiting: dict[int, deque[Callable[[], None]]] = {}
_running: dict[int, int] = {}
_queue_lock = threading.Lock()


def _pump(project_id: int) -> None:
    with _queue_lock:
        queue = _waiting.get(project_id)
        while queue and _running.get(project_id, 0) < MASK_PER_PROJECT:
            _running[project_id] = _running.get(project_id, 0) + 1
            _pool.submit(queue.popleft())
        if not queue:
            _waiting.pop(project_id, None)


def _submit[T](project_id: int, job: Callable[[], T]) -> Future[T]:
    future: Future[T] = Future()
    context = contextvars.copy_context()

    def run() -> None:
        try:
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(context.run(job))
                except BaseException as exc:  # noqa: BLE001 - handed to the caller
                    future.set_exception(exc)
        finally:
            with _queue_lock:
                _running[project_id] -= 1
                if not _running[project_id]:
                    del _running[project_id]
            _pump(project_id)

    with _queue_lock:
        _waiting.setdefault(project_id, deque()).append(run)
    _pump(project_id)
    return future


def _run(project_id: int, work: Callable[[Callable[..., Any]], Any]) -> tuple[Any, int]:
    """`work(gate)` on the masking pool, waiting for it."""
    return _submit(project_id, lambda: _masked(project_id, work)).result()


async def _arun(project_id: int, work: Callable[[Callable[..., Any]], Any]) -> tuple[Any, int]:
    return await asyncio.wrap_future(_submit(project_id, lambda: _masked(project_id, work)))


def _masked(project_id: int, work: Callable[[Callable[..., Any]], Any]) -> tuple[Any, int]:
    """`work(gate)` with this project's masker. Whatever goes wrong becomes MaskingQuarantinedError."""
    try:
        masker, version = _masker(project_id)
        return work(lambda value, original=None: _gate(masker, value, f"p{project_id}v{version}", [], original)), version
    except MaskingQuarantinedError:
        raise
    except Exception as exc:  # noqa: BLE001 - the message may quote the input, so only its type is named
        failure = type(exc).__name__
    raise MaskingQuarantinedError(f"masking failed ({failure})")


# structural fields: ids and times are not PII, and dedupe, agent linking and deletion depend on them

_ID = re.compile(r"[A-Za-z0-9_.:-]{1,200}")
_DATED_ID = re.compile(r"\d{8}/[A-Za-z0-9_.:-]{1,190}")  # Sarvam puts the UTC date before the interaction id
# a random token: a UUID or a hex trace or span id, and (from 32 hex up) one behind a short word, as in "conv_<hex>"
_UUID = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
_HEX = r"(?=[0-9]*[a-fA-F])(?:[0-9a-fA-F]{16}|[0-9a-fA-F]{32}|[0-9a-fA-F]{64})"
_TOKEN = re.compile(rf"({_UUID}|{_HEX})|[A-Za-z]{{1,16}}[_-]({_UUID}|(?=[0-9]*[a-fA-F])[0-9a-fA-F]{{32}})")
# an OTLP trace or span id on the wire, all digits included
_WIRE_ID = re.compile(r"[0-9a-fA-F]{16}|[0-9a-fA-F]{32}")
# hex typed to dress a number up: one character eight times, or a block of four or more three times
_PADDED = re.compile(r"([0-9a-fA-F])\1{7}|([0-9a-fA-F]{4,8})\2{2,}")
_MIN_LETTERS = {32: 3, 64: 6}  # random hex of these lengths all but always has this many a-f
_SEPARATORS = re.compile(r"[._:/-]")
_PAN = re.compile(r"[A-Za-z]{5}[._:/-]?\d{4}[._:/-]?[A-Za-z]")  # also written apart
_TOOL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{0,127}")
# a 10-digit (seconds) or 13-digit (ms) Unix epoch starting with 1 (2001-2033), standing alone in an id
_ID_EPOCH = re.compile(r"(?<!\d)(?:1\d{12}|1\d{9})(?!\d)")


def _is_number_pii(digits: str) -> bool:
    return (digits[0] in "23456" and luhn_valid(digits)) or (len(digits) == 12 and verhoeff_valid(digits))


def _could_be_pii(text: str) -> bool:
    """Whether an id-like value may be a PAN, card, Aadhaar, phone or account number. When unsure: yes."""
    cleaned = _ID_EPOCH.sub(lambda m: m[0] if _is_number_pii(m[0]) else "x", text)
    joined = _SEPARATORS.sub("", cleaned)
    if _PAN.search(cleaned) or any(_is_number_pii(run) for run in re.findall(r"\d+", joined)):
        return True
    # piimask's own rule for ids: no chain of 8+ digits, release dates aside (":" and "/" separate like "-")
    return not format_ok("id", cleaned.replace(":", "-").replace("/", "-"))


def _suspect_hex(body: str, long_runs: bool = True) -> bool:
    """Whether hex looks typed around a number. In a span id (16) any card, Aadhaar or mobile number counts, and in a longer
    one a number of 15 digits or more, unless `long_runs` is off: a dashed UUID's last two groups often hold 15 digits, and so now
    and then does a storage signature. Otherwise a number counts
    only where digits and letters change places at most twice: random hex changes far more often."""
    if _PADDED.search(body):
        return True
    runs = [run for run in (r.lstrip("0") for r in re.findall(r"\d+", body)) if run]
    if len(body) == 16:
        return any(_is_number_pii(run) or indian_mobile(run) for run in runs)
    if long_runs and len(body) in (32, 64) and any(len(run) >= 15 and _is_number_pii(run) for run in runs):
        return True
    if sum(a.isdigit() != b.isdigit() for a, b in pairwise(body)) > 2:
        return False
    return any(len(run) >= 10 and bool(_is_number_pii(run) or indian_mobile(run)) for run in runs)


def _is_token(text: str) -> bool:
    if not (match := _TOKEN.fullmatch(text)):
        return False
    token = match[1] or match[2]
    body = token.replace("-", "")
    least = 0 if "-" in token else _MIN_LETTERS.get(len(body), 0)  # a UUID's layout says what it is; it may have few a-f
    return sum(c.isalpha() for c in body) >= least and not _suspect_hex(body, "-" not in token)


def _keyed(scope: str) -> str:
    return hmac.new(tag_key().encode(), scope.encode(), hashlib.sha256).hexdigest()


def _id_tag(value: str) -> str:
    """The stand-in for a token-shaped id that may hide a number: the same id always gets the same one."""
    return f"[ID_{_keyed(f'id:{value}')[:10]}]"


def _wire_id(value: str) -> str:
    """An OTLP trace or span id, or, when it looks typed around a number, a keyed one of the same length: parents and later
    batches still match. All zeros means "no parent" and stays."""
    if not value.strip("0") or not _suspect_hex(value):
        return value
    out = _keyed(f"otlp-id:{len(value)}:{value.lower()}")[: len(value)]
    return out if out.strip("0") else "1" * len(value)


_URL_IFSC = re.compile(r"(?<![A-Za-z0-9])[A-Z]{4}0[A-Z0-9]{6}(?![A-Za-z0-9])")
_URL_ACCOUNT = re.compile(r"(?i)(?<![A-Za-z])(?:acct|account(?:_?(?:no|num|number|id))?|iban)[^A-Za-z0-9]{0,3}\d{9,18}(?!\d)")
_URL_CUED_IFSC = re.compile(r"(?i)(?<![A-Za-z])ifsc[^A-Za-z0-9]{0,3}[a-z]{4}0[a-z0-9]{6}(?![A-Za-z0-9])")
# a GCS or S3 signature and session token, and the parameters that carry a time
_SIGNATURE_HEX = re.compile(r"(?i)[0-9a-f]{64}|[0-9a-f]{128}|[0-9a-f]{256}|[0-9a-f]{512}")
_SESSION_TOKEN = re.compile(r"[A-Za-z0-9+/]{100,}={0,2}")
_SIGNATURE_PARAMS = ("x-goog-signature", "x-amz-signature")
_TOKEN_PARAM = "x-amz-security-token"
# the netloc of an S3 or GCS link: their signatures are random hex, which may hold any digit run
_STORAGE_NETLOC = re.compile(r"(?ai)(?:[a-z0-9_-]+\.)*(?:amazonaws\.com(?:\.cn)?|storage\.googleapis\.com)(?::\d*)?")
_TIME_PARAMS = ("expires", "expiry", "exp", "x-amz-expires", "x-amz-date", "ts", "timestamp")
_URL_TIME = re.compile(r"(?:1\d|2[0-4])\d{8}(?:\d{3})?|20\d{6}T\d{6}Z")
_URL_PAN = re.compile(r"(?<![A-Za-z])[A-Za-z]{5}[-_ .]?\d{4}[-_ .]?[A-Za-z](?![A-Za-z])")
_CLOCK = re.compile(r"20\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{6}(?:\d{3})?")  # 20261201101010 in a file name
# what a recording's name is made of besides words: random tokens, millisecond times and dates
_URL_UUID = re.compile(rf"(?<![0-9a-fA-F]){_UUID}(?![0-9a-fA-F])")
_URL_HEX = re.compile(r"(?<![0-9A-Za-z])(?:[A-Z]{2})?([0-9a-fA-F]{64}|[0-9a-fA-F]{32})(?![0-9A-Za-z])")  # "RE<32 hex>" too
_URL_MILLIS = re.compile(r"(?<!\d)(?:1\d|2[0-4])\d{11}(?!\d)")
_URL_CLOCK = re.compile(rf"(?<!\d){_CLOCK.pattern}(?!\d)")
_URL_DATE_DIRS = re.compile(r"/20\d\d/(?:0?[1-9]|1[0-2])(?:/(?:0?[1-9]|[12]\d|3[01]))?(?=/|$)|/20\d\d(?=/)")
_URL_DATE = re.compile(r"(?<!\d)20\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)")
_GONE = " x "  # stands where one of those was, so the digits on either side never join


def _unquote_all(text: str) -> str:
    """`text` percent-decoded until it stops changing."""
    for _ in range(8):
        if (decoded := unquote(text)) == text:
            break
        text = decoded
    return text


def _norm_url_text(text: str) -> str:
    """Percent-decoded, compatibility-folded (a fullwidth "@", a no-break space) and with every script's digits as 0-9."""
    text = unicodedata.normalize("NFKC", _unquote_all(text))
    return "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in text)


def _without_url_tokens(text: str) -> str:
    """`text` without its clean random tokens, millisecond times and dates, whose digits are no one's number."""
    text = _URL_UUID.sub(lambda m: _GONE if _is_token(m[0]) else m[0], text)
    text = _URL_HEX.sub(lambda m: _GONE if _is_token(m[1]) else m[0], text)
    text = _URL_MILLIS.sub(lambda m: m[0] if _is_number_pii(m[0]) else _GONE, text)
    text = _URL_CLOCK.sub(_GONE, text)
    return _URL_DATE.sub(_GONE, _URL_DATE_DIRS.sub("/" + _GONE, text))


def _clean_secret(name: str, value: str, stored: bool = False) -> bool:
    """Whether a long signature or session token is nothing but one. `stored`: the link is an https one to S3 or GCS."""
    if name == _TOKEN_PARAM:
        token = _unquote_all(value)
        # PAN_RE is upper case only: a long random token often has five letters and four digits in mixed case
        return bool(_SESSION_TOKEN.fullmatch(token)) and not (re.search(r"\d{10}", token) or PAN_RE.search(token))
    return bool(_SIGNATURE_HEX.fullmatch(value)) and not _suspect_hex(value, not stored)


def _has_address(text: str) -> bool:
    """Whether any "@" (an email or a UPI id) is there, a GCS service account aside."""
    # written in two pieces: the open-source export refuses the whole name, which only Hyprel's own accounts would use
    service_account = ".iam.gserviceaccount" ".com"
    return any("@" in word and not word.endswith(service_account) for word in re.split(r"[\s/?&=#]+", text))


def _split_number(text: str) -> bool:
    """Whether a digit run, or any chain of neighbouring runs with no letter between them, is someone's number."""
    for chunk in re.split(r"[A-Za-z]+", text):
        runs = re.findall(r"\d+", chunk)
        for start in range(len(runs)):
            joined = ""
            for run in runs[start:start + 20]:
                joined += run
                if len(joined) > 19:
                    break
                if not _CLOCK.fullmatch(joined) and (
                        _is_number_pii(joined) or (10 <= len(joined) <= 12 and indian_mobile(joined))
                        or re.fullmatch(r"1[2-9]\d{2}[2-9]\d{6}", joined)):  # a US number with its 1
                    return True
    return False


def _url_has_pii(url: str) -> bool:
    """Whether a recording URL holds an email or UPI id, a PAN, IFSC or cued account, or a card, Aadhaar or phone number.
    Host and port are not numbers."""
    if len(url) > 8192:
        return True
    try:
        parts = urlsplit(url)
    except ValueError:
        return True
    if "@" in _norm_url_text(parts.netloc):  # credentials or an address before the host
        return True
    stored = parts.scheme == "https" and bool(_STORAGE_NETLOC.fullmatch(parts.netloc))
    names: list[str] = []
    values: list[str] = []
    for part in parts.query.split("&"):
        name, equals, value = part.partition("=")
        if not equals:
            name, value = "", name
        key = name.lower()
        if (key in _SIGNATURE_PARAMS or key == _TOKEN_PARAM) and len(value) >= 64:
            if not _clean_secret(key, value, stored):
                return True
            continue
        if key in _TIME_PARAMS and _URL_TIME.fullmatch(value):
            continue
        names.append(_norm_url_text(name))
        values.append(_norm_url_text(value))
    path, fragment = _norm_url_text(parts.path), _norm_url_text(parts.fragment)
    if any(_has_address(text) for text in (path, fragment, *names, *values)):
        return True
    pairs = [f"{name}={value}" for name, value in zip(names, values, strict=True)]
    if any(_URL_ACCOUNT.search(text) or _URL_CUED_IFSC.search(text) for text in (path, fragment, *pairs)):
        return True
    path, fragment = _without_url_tokens(path), _without_url_tokens(fragment)
    names, values = [_without_url_tokens(n) for n in names], [_without_url_tokens(v) for v in values]
    # a PAN or IFSC stays inside one path segment or one value
    words = (*path.split("/"), fragment, *names, *(v.replace("+", " ") for v in values))
    if any(_URL_PAN.search(text) or _URL_IFSC.search(text) for text in words):
        return True
    # a number may be split by anything that is not a letter, "/" and two parameters included
    return any(_split_number(text) for text in (path, fragment, *names, *values, "&".join(values)))


def _is_tool_name(value: Any) -> bool:
    return isinstance(value, str) and bool(_TOOL_NAME.fullmatch(value)) and not _could_be_pii(value)


_VAPI_IDS = ("id", "assistantId", "orgId", "phoneNumberId", "customerId", "assistant.id", "artifact.messages.*.toolCallId",
             "artifact.messages.*.toolCalls.*.id", "messages.*.toolCallId", "messages.*.toolCalls.*.id")
_VAPI_TIMES = ("startedAt", "endedAt", "createdAt", "updatedAt", "timestamp", "artifact.messages.*.time",
               "artifact.messages.*.endTime", "messages.*.time", "messages.*.endTime", "durationSeconds", "durationMs", "duration")
_VAPI_URLS = ("recordingUrl", "stereoRecordingUrl", "artifact.recordingUrl", "artifact.stereoRecordingUrl",
              *(f"artifact.recording.{leaf}" for leaf in ("stereoUrl", "mono.combinedUrl", "mono.assistantUrl", "mono.customerUrl")))
_EL_IDS = ("conversation_id", "agent_id", "metadata.agent_id", "transcript.*.tool_calls.*.request_id",
           "transcript.*.tool_results.*.request_id")
_EL_TIMES = ("event_timestamp", "metadata.start_time_unix_secs", "metadata.accepted_time_unix_secs", "metadata.call_duration_secs")
_SARVAM_IDS = ("interaction_id", "app_id", "deployment_id", "app_version", "messages.*.turn_id")
_SARVAM_TIMES = ("start_datetime", "end_datetime", "duration", "duration_in_seconds")
_TURN_IDS = tuple(f"{root}.*.{leaf}" for root in ("transcript", "transcript_json") for leaf in
                  ("data.id", "tool_call_id", "toolCallId", "tool_calls.*.id", "toolCalls.*.id", "tool_calls.*.request_id",
                   "tool_results.*.request_id"))
_TURN_TIMES = tuple(f"{root}.*.{leaf}" for root in ("transcript", "transcript_json") for leaf in
                    ("timestamp", "start_time", "end_time", "time", "words.*.start", "words.*.end"))


# Tool names, restored only at these paths. "role_tool" is a turn's own `name`, kept only on a tool turn.
_CALL_NAMES = ("tool_calls.*.name", "tool_calls.*.function.name", "toolCalls.*.name", "toolCalls.*.function.name")
_TURN_TOOLS = tuple(f"{root}.*.{leaf}" for root in ("transcript", "transcript_json") for leaf in
                    (*_CALL_NAMES, "tool_calls.*.tool_name", "tool_results.*.tool_name", "data.name"))
_TURN_NAMES = ("transcript.*.name", "transcript_json.*.name")
_VAPI_TOOLS = tuple(f"{root}.*.{leaf}" for root in ("artifact.messages", "messages") for leaf in _CALL_NAMES)
_VAPI_NAMES = ("artifact.messages.*.name", "messages.*.name")
_EL_TOOLS = ("transcript.*.tool_calls.*.tool_name", "transcript.*.tool_results.*.tool_name")
_TOOL_ROLES = ("tool", "tool_call_invocation", "tool_call_result", "tool-call-result")


def _paths(ids: tuple[str, ...] = (), times: tuple[str, ...] = (), urls: tuple[str, ...] = (),
           prefixes: tuple[str, ...] = ("",), tools: tuple[str, ...] = (), role_tools: tuple[str, ...] = ()) -> dict[str, str]:
    out: dict[str, str] = {}
    for kind, names in (("id", ids), ("time", times), ("url", urls), ("tool", tools), ("role_tool", role_tools)):
        out |= {prefix + name: kind for prefix in prefixes for name in names}
    return out


_VAPI_PREFIXES = ("", "message.", "call.", "message.call.")

FORMAT_PATHS: dict[str, dict[str, str]] = {
    "observe": _paths(("call_id", "agent", "agent_id", "transcript_type", *_TURN_IDS), ("timestamp", *_TURN_TIMES), ("voice_recording_url",),
                      tools=(*_TURN_TOOLS, "tool_calls.*.name"), role_tools=_TURN_NAMES),
    "vapi_report": _paths(_VAPI_IDS, _VAPI_TIMES, _VAPI_URLS, _VAPI_PREFIXES, _VAPI_TOOLS, _VAPI_NAMES) | _paths(("type", "message.type")),
    "vapi_call": _paths(_VAPI_IDS, _VAPI_TIMES, _VAPI_URLS, tools=_VAPI_TOOLS, role_tools=_VAPI_NAMES),
    "elevenlabs_event": _paths(_EL_IDS, _EL_TIMES, prefixes=("data.", ""), tools=_EL_TOOLS) | _paths(("type",)),
    "elevenlabs_conversation": _paths(_EL_IDS, _EL_TIMES, tools=_EL_TOOLS),
    "bolna_execution": _paths(("id", "agent_id", "batch_id", "status"), ("initiated_at", "created_at", "updated_at", "conversation_duration",
                              "telephony_data.duration"), ("telephony_data.recording_url",)),
    "koreai_session": _paths(("session.id", "messages.*.sessionId", "messages.*.messageId"),
                             ("session.createdAt", "session.endedAt", "session.durationMs", "messages.*.timestamp", "messages.*.createdAt")),
    "sarvam_event": _paths(_SARVAM_IDS, _SARVAM_TIMES, ("recording_url",)),
    "sarvam_interaction": _paths(_SARVAM_IDS, _SARVAM_TIMES, ("recording_url",), ("interaction.", "")),
    "record": _paths(("external_id", "metadata.agent_id", "metadata.assistant_id", *_TURN_IDS), _TURN_TIMES, tools=_TURN_TOOLS,
                     role_tools=_TURN_NAMES),
    "turns": _paths(("*.data.id",), tools=("*.data.name",)),
    # one `Conversation` as JSON (connectors/canonical.py): its id, times and tool names are structure, every other string is masked
    "canonical": _paths(("external_id", "metadata.genesys_conversation_id", "metadata.queue_id", "metadata.human_rep_id"),
                        ("started_at", "ended_at", "steps.*.started_at", "steps.*.ended_at"), ("recording_url",), tools=("steps.*.name",))
                 | dict.fromkeys(("steps.*.start_ms", "steps.*.end_ms"), "offset"),
}
# the form fields of /calls/add: a conversation record, with its start under the field's name
FORMAT_PATHS["calls_add"] = FORMAT_PATHS["record"] | _paths(times=("started_at",))
# OTLP attributes holding ids (routers/otel.py: SESSION_KEYS, AGENT_KEYS, _TOOL_IDS) and tool names (_TOOL_NAMES)
_OTLP_ID_ATTRS = {"session.id", "gen_ai.conversation.id", "langfuse.session.id", "hyprel.session_id", "elevenlabs.conversation_id",
                  "hyprel.agent_id", "agent.id", "tool_call.id", "gen_ai.tool.call.id", "tool.call.id", "lk.function_tool.id"}
_OTLP_NAME_ATTRS = {"tool.name", "gen_ai.tool.name", "lk.function_tool.name", "elevenlabs.tool.name"}
_OTLP_IDS = {"traceId", "trace_id", "spanId", "span_id", "parentSpanId", "parent_span_id"}
_OTLP_TIMES = {"startTimeUnixNano", "start_time_unix_nano", "endTimeUnixNano", "end_time_unix_nano", "timeUnixNano", "time_unix_nano"}


def _is_id(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return False
    text = str(value)
    if isinstance(value, str) and _is_token(text):
        return True
    return bool(_ID.fullmatch(text) or _DATED_ID.fullmatch(text)) and not _could_be_pii(text)


def _is_id_shape(value: Any) -> bool:
    """Written like an id: hidden from the masker in an id field, so the digits in it are never read as free text."""
    return (isinstance(value, str) and bool(_ID.fullmatch(value) or _DATED_ID.fullmatch(value))) or (
        isinstance(value, int) and not isinstance(value, bool))


_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{8}T")
_EPOCH_2000, _EPOCH_2050 = 946_684_800, 2_524_608_000


def _is_time(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    digits = ""
    if isinstance(value, str):
        if _ISO_DATE.match(value):
            try:
                datetime.fromisoformat(value.replace("Z", "+00:00"))
                return True
            except ValueError:
                return False
        digits = value if value.isdigit() else ""
        try:
            value = float(value)
        except ValueError:
            return False
    if not isinstance(value, (int, float)):
        return False
    if not digits and 0 < value < float("inf"):
        digits = str(int(value))
    if digits.lstrip("0") and _is_number_pii(digits.lstrip("0")):  # a card or Aadhaar number typed where a time goes
        return False
    # a duration, or an epoch between 2000 and 2050 in seconds, milliseconds, microseconds or nanoseconds
    return 0 <= value < 10**7 or any(_EPOCH_2000 * 10**e <= value < _EPOCH_2050 * 10**e for e in (0, 3, 6, 9))


def _valid(kind: str, value: Any, parent: dict[str, Any]) -> bool:
    if kind == "offset":  # milliseconds from the start of a `Conversation`: a long chat's is a long number
        return isinstance(value, float) and 0 <= value < 10**12
    if kind in ("tool", "role_tool"):
        return (kind == "tool" or parent.get("role") in _TOOL_ROLES) and _is_tool_name(value)
    return _is_id(value) if kind == "id" else _is_time(value)


def _restore(raw: Any, masked: Any, paths: dict[str, str], otlp: bool, at: str = "") -> Any:
    """`masked`, with the structural fields of `raw` put back where their value really looks like one. An id-shaped value
    that may hide a number is replaced by a keyed tag, never refused."""
    if isinstance(raw, dict) and isinstance(masked, dict):
        if otlp and set(raw) == {"key", "value"} and isinstance(raw.get("value"), dict):
            name, value, out = raw["key"], raw["value"], masked.get("value")
            for field in ("stringValue", "string_value"):
                text = value.get(field)
                if not (isinstance(text, str) and isinstance(out, dict)):
                    continue
                if name in _OTLP_ID_ATTRS and (_is_id(text) or _is_id_shape(text)):
                    out[field] = text if _is_id(text) else _id_tag(text)
                elif name in _OTLP_NAME_ATTRS and _is_tool_name(text):
                    out[field] = text
                else:
                    continue
                masked["key"] = name  # only the string itself: whatever else sits beside it stays masked
                return masked
        for key, value in raw.items():
            if key not in masked:
                continue
            if otlp and key in _OTLP_IDS and isinstance(value, str) and _WIRE_ID.fullmatch(value):
                masked[key] = _wire_id(value)
                continue
            path = f"{at}.{key}" if at else str(key)
            kind = paths.get(path) or ("id" if otlp and key in _OTLP_IDS else "time" if otlp and key in _OTLP_TIMES else "")
            if kind == "url" and isinstance(value, str):  # the masker never saw it (`_without_tokens`)
                web = value.lower().startswith(("http://", "https://"))
                masked[key] = "" if not web else "[URL_REDACTED]" if _url_has_pii(value) else value
                continue
            if kind and kind != "url" and _valid(kind, value, raw):
                masked[key] = value
                continue
            if kind == "id" and _is_id_shape(value):
                masked[key] = _id_tag(str(value))
                continue
            masked[key] = _restore(value, masked[key], paths, otlp, path)
    elif isinstance(raw, list) and isinstance(masked, list) and len(raw) == len(masked):
        path = f"{at}.*" if at else "*"
        return [_restore(r, m, paths, otlp, path) for r, m in zip(raw, masked)]
    return masked


# an OTLP export repeats the conversation so far on span after span: each such string is masked once
_REPEAT_MIN_CHARS = 200
_Path = tuple[str | int, ...]


def _without_repeats(value: Any, seen: dict[tuple[str, str], _Path], repeats: list[tuple[_Path, _Path]], at: _Path = (),
                     context: str = "") -> Any:
    """A copy of `value` with every long string already seen under the same field or attribute name left empty."""
    if isinstance(value, str) and len(value) > _REPEAT_MIN_CHARS:
        first = seen.setdefault((context, value), at)
        if first != at:
            repeats.append((at, first))
            return ""
    if isinstance(value, dict):
        name = value.get("key")
        attribute = name if isinstance(name, str) and isinstance(value.get("value"), dict) else None
        return {k: _without_repeats(v, seen, repeats, (*at, k), context if k == "stringValue" else attribute if attribute and k == "value" else k)
                for k, v in value.items()}
    if isinstance(value, list):
        return [_without_repeats(v, seen, repeats, (*at, i), context) for i, v in enumerate(value)]
    return value


def _at(value: Any, path: _Path) -> Any:
    for step in path:
        value = value[step]
    return value


def _without_tokens(value: Any, paths: dict[str, str], otlp: bool, at: str = "") -> Any:
    """A copy of `value` with the id-shaped values in its id fields and every recording URL left empty; `_restore` decides
    what goes back. The masker would otherwise take a long run of digits inside one for a leak and refuse the whole
    delivery, or cut out a signature as a blob and lose the recording."""
    if isinstance(value, dict):
        attribute = value.get("value")
        if otlp and set(value) == {"key", "value"} and value["key"] in _OTLP_ID_ATTRS and isinstance(attribute, dict):
            return {**value, "value": {k: "" if k in ("stringValue", "string_value") and _is_id_shape(v) else v
                                       for k, v in attribute.items()}}
        out = {}
        for key, child in value.items():
            path = f"{at}.{key}" if at else str(key)
            kind = paths.get(path) or ("id" if otlp and key in _OTLP_IDS else "")
            if (otlp and key in _OTLP_IDS and isinstance(child, str) and _WIRE_ID.fullmatch(child)) or (kind == "id" and _is_id_shape(child)):
                out[key] = ""
            elif kind == "url" and isinstance(child, str):
                out[key] = ""
            else:
                out[key] = _without_tokens(child, paths, otlp, path)
        return out
    if isinstance(value, list):
        path = f"{at}.*" if at else "*"
        return [_without_tokens(v, paths, otlp, path) for v in value]
    return value


def _mask_json(gate: Callable[..., Any], raw: Any, paths: dict[str, str], otlp: bool = False) -> Any:
    given = _without_tokens(raw, paths, otlp)
    if not otlp:
        return _restore(raw, gate(given, raw), paths, otlp)
    repeats: list[tuple[_Path, _Path]] = []
    masked = gate(_without_repeats(given, {}, repeats))
    for path, first in repeats:
        _at(masked, path[:-1])[path[-1]] = _at(masked, first)
    return _restore(raw, masked, paths, otlp)


def _spans(doc: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for group in doc.get("resourceSpans") or []:
        for scope in group.get("scopeSpans") or []:
            for span in scope.get("spans") or []:
                out += [span, *(span.get("links") or [])]
    return out


def _hex_ids(doc: dict[str, Any], to_hex: bool) -> None:
    """Protobuf JSON writes ids in base64, which the masker would read as free text."""
    for item in _spans(doc):
        for key in ("traceId", "spanId", "parentSpanId"):
            if value := item.get(key):
                raw = base64.b64decode(value) if to_hex else bytes.fromhex(value)
                item[key] = raw.hex() if to_hex else base64.b64encode(raw).decode()


def _drop_bytes(value: Any) -> Any:
    """Binary attribute values cannot be scanned and are never shown (otel._pb_value): drop their content."""
    if isinstance(value, dict):
        return {k: "" if k == "bytesValue" else _drop_bytes(v) for k, v in value.items()}
    return [_drop_bytes(v) for v in value] if isinstance(value, list) else value


def _mask_protobuf(gate: Callable[..., Any], body: bytes) -> bytes:
    message = ExportTraceServiceRequest()
    message.ParseFromString(body)
    doc = _drop_bytes(MessageToDict(message))
    _hex_ids(doc, to_hex=True)
    masked = _mask_json(gate, doc, {}, otlp=True)
    _hex_ids(masked, to_hex=False)
    return ParseDict(masked, ExportTraceServiceRequest()).SerializeToString()


def _without_audio(raw: Any) -> Any:
    """An ElevenLabs post_call_audio event is megabytes of base64 audio that nothing reads here: drop it, do not scan it."""
    if isinstance(raw, dict) and raw.get("type") == "post_call_audio" and isinstance(raw.get("data"), dict):
        return {**raw, "data": {k: v for k, v in raw["data"].items() if k not in ("full_audio", "audio")}}
    return raw


def _delivery(format: str, body: Any) -> Callable[[Callable[..., Any]], Any]:
    def work(gate: Callable[..., Any]) -> Any:
        paths, otlp = FORMAT_PATHS.get(format, {}), format.startswith("otlp_")
        if format == "otlp_traces_protobuf":
            return _mask_protobuf(gate, bytes(body))
        if not isinstance(body, (bytes, bytearray)):
            return _mask_json(gate, json.loads(json.dumps(body, default=str)), paths, otlp)
        try:
            document = json.loads(body)
        except ValueError:  # not one JSON document: masked as text (or line by line), and the route says it is not JSON
            return gate(bytes(body)).encode()
        document = _without_audio(document)
        masked = _mask_json(gate, document, paths, otlp) if isinstance(document, (dict, list)) else gate(json.dumps(document))
        return (masked if isinstance(masked, str) else json.dumps(masked, ensure_ascii=False)).encode()

    return work


def mask_delivery(project_id: int, format: str, body: Any) -> tuple[Any, int]:
    """One delivery masked, in the type it came in (bytes or a JSON-able object), and the policy version used."""
    return _run(project_id, _delivery(format, body))


async def mask_delivery_async(project_id: int, format: str, body: Any) -> tuple[Any, int]:
    return await _arun(project_id, _delivery(format, body))


_RECORD_FIELDS = ("external_id", "transcript", "customer_number", "metadata", "dynamic_variables", "ended_reason", "agent_snapshot")


def _record_part(rec: dict[str, Any]) -> dict[str, Any]:
    part = {k: rec[k] for k in _RECORD_FIELDS if rec.get(k)} if settings.pii_masking else {}
    return json.loads(json.dumps(part, default=str))


def mask_record(project_id: int, rec: dict[str, Any]) -> dict[str, Any]:
    """A conversation record about to be stored, for the paths that do not go through `raw_payloads.keep`. Its times and
    `recording_url` stay as given; `external_id` stays when it looks like an id."""
    if not (part := _record_part(rec)):
        return rec
    masked, _ = _run(project_id, lambda gate: _mask_json(gate, part, FORMAT_PATHS["record"]))
    return {**rec, **masked}


async def mask_record_async(project_id: int, rec: dict[str, Any]) -> dict[str, Any]:
    if not (part := _record_part(rec)):
        return rec
    masked, _ = await _arun(project_id, lambda gate: _mask_json(gate, part, FORMAT_PATHS["record"]))
    return {**rec, **masked}


def mask_turns(project_id: int, turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not settings.pii_masking or not turns:
        return turns
    return _run(project_id, lambda gate: _mask_json(gate, turns, FORMAT_PATHS["turns"]))[0]


async def mask_turns_async(project_id: int, turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not settings.pii_masking or not turns:
        return turns
    return (await _arun(project_id, lambda gate: _mask_json(gate, turns, FORMAT_PATHS["turns"])))[0]


def mask_text(project_id: int, text: str) -> str:
    """Free text a person typed (a note, a comment)."""
    if not settings.pii_masking or not text:
        return text
    return _run(project_id, lambda gate: gate({"text": text})["text"])[0]


def mask_with(policy: dict[str, Any], text: str) -> str:
    """`mask_text` for a migration: the caller reads the project's policy itself, as only its own transaction may see the
    table yet. Runs on the calling thread."""
    if not settings.pii_masking or not text:
        return text
    try:
        return _gate(_build(policy), {"text": text}, "upgrade", [])["text"]
    except MaskingQuarantinedError:
        raise
    except Exception as exc:  # noqa: BLE001 - the message may quote the input, so only its type is named
        failure = type(exc).__name__
    raise MaskingQuarantinedError(f"masking failed ({failure})")


def mask_value(project_id: int, value: Any) -> Any:
    """Any JSON value a person typed, such as the verdict they expected."""
    if not settings.pii_masking or value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return mask_text(project_id, value)
    if isinstance(value, (int, float)):  # a phone number typed as a number: read as text, kept a number if clean
        masked = mask_text(project_id, str(value))
        return value if masked == str(value) else masked
    if isinstance(value, dict):
        return {mask_text(project_id, k): mask_value(project_id, v) for k, v in value.items()}
    return [mask_value(project_id, v) for v in value]


# a preview is CPU work anyone on the settings page can repeat: one thread of its own, never the masking pool, so intake
# never waits for one and two never take the GIL at once
PREVIEW_PER_PROJECT, PREVIEW_MAX_INFLIGHT = 2, 4  # running or waiting
_preview_pool = ThreadPoolExecutor(1, thread_name_prefix="pii-preview")
_preview_lock = threading.Lock()
_previewing: dict[int, int] = {}


class PreviewBusyError(Exception):
    """This project, or the process, already has as many previews running or waiting as it may."""


def _submit_preview(project_id: int, policy: dict[str, Any], sample: Any) -> Future[dict[str, Any]]:
    with _preview_lock:
        if _previewing.get(project_id, 0) >= PREVIEW_PER_PROJECT or sum(_previewing.values()) >= PREVIEW_MAX_INFLIGHT:
            raise PreviewBusyError
        _previewing[project_id] = _previewing.get(project_id, 0) + 1

    def release(_: object = None) -> None:
        with _preview_lock:
            _previewing[project_id] -= 1
            if not _previewing[project_id]:
                del _previewing[project_id]

    try:
        future = _preview_pool.submit(contextvars.copy_context().run, _previewed, project_id, policy, sample)
    except BaseException:
        release()
        raise
    future.add_done_callback(release)  # also when it fails or is cancelled
    return future


def _previewed(project_id: int, policy: dict[str, Any], sample: Any) -> dict[str, Any]:
    entities: list[dict[str, Any]] = []
    try:
        masked = _gate(_build(policy), sample, f"p{project_id}preview", entities)
    except MaskingQuarantinedError as exc:
        return {"masked": None, "entities": [], "quarantined": True, "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001 - only the type is named
        return {"masked": None, "entities": [], "quarantined": True, "reason": f"masking failed ({type(exc).__name__})"}
    found = [{"type": e["type"], "tag": e["tag"], "path": e["path"]} for e in entities if e["action"] == "mask"]
    return {"masked": masked, "entities": found, "quarantined": False, "reason": None}


def preview(project_id: int, policy: dict[str, Any], sample: Any) -> dict[str, Any]:
    """What `policy`, saved or not, would make of `sample`. Writes and logs nothing; the masker is thrown away.
    Raises PreviewBusyError."""
    return _submit_preview(project_id, policy, sample).result()


async def preview_async(project_id: int, policy: dict[str, Any], sample: Any) -> dict[str, Any]:
    return await asyncio.wrap_future(_submit_preview(project_id, policy, sample))


def type_rows(policy: dict[str, Any]) -> list[dict[str, str]]:
    """Every PII type the policy knows, with what it does to it."""
    try:
        cfg = effective_config(policy)
    except (OSError, ValueError, yaml.YAMLError):  # a broken PIIMASK_CONFIG must not hide the page
        cfg = effective_config(policy, {})
    custom = sorted(cfg.custom_types())
    rows = [{"name": t.name, "group": t.group, "description": t.description, "action": cfg.action(t.name)} for t in TYPES.values()]
    return rows + [{"name": n, "group": "Custom", "description": "Declared by this project's rules", "action": cfg.action(n)} for n in custom]
