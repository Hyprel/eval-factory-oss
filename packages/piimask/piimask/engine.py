"""The masking engine: detect, resolve, tag, mask, verify."""
from __future__ import annotations

import contextvars
import csv
import functools
import hashlib
import hmac
import os
import io
import json
import math
import re
import secrets
from dataclasses import dataclass, field, replace
import unicodedata
from pathlib import Path
from collections.abc import Callable
from typing import Any

from . import __version__, lang, spoken
from .config import HINT_EXCLUDE, Config
from .detectors.base import detect_many
from .detectors.custom import CustomDetector
from .detectors.patterns import DOB_CUE, PatternDetector, asked_about, cue_for
from .lang import WORD_RE
from .policy import ID_FIELDS, MASK_FIELDS, NUMBER_FIELDS, PSEUDONYM_FIELDS, FieldPolicy, QuarantineError, format_ok
from .resolve import REFERENCE_TYPES, Allowlist, resolve
from .spoken import find_runs
from .detectors.cues import ENDINGS_IN_TEXT, any_apostrophe, capitalised, name_words, same_case_only, stands_alone, with_capital
from .types import KEEP, MASK, PRIORITY_PATTERN, TYPES, Span
from .validators import luhn_valid, verhoeff_valid


# Spans no detector may cut into
_TAG_TYPE = r"[A-Z](?:[A-Z_]|(?<!\d)\d{1,3}(?!\d))*"    # custom types may hold a few digits, never a long number
_TAG = r"\[" + _TAG_TYPE + r"_(?:\d{1,6}|[0-9a-f]{10})\]"     # bounded: "[REF_4111111111111111]" is not a tag
_TAG_RE = re.compile(_TAG)
_PROTECTED_RE = re.compile(
    r"(?P<tag>" + _TAG + r")"
    r"|(?<![A-Za-z0-9])(?P<uuid>[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})(?![A-Za-z0-9])"
    # a dated model id: words and short version numbers only, then the release date
    r"|(?<![A-Za-z0-9_@])(?P<model>(?:claude|chatgpt|gpt|gemini|llama|mistral|deepseek|qwen|grok|command|o[134])"
    r"(?:-(?:[a-z]+|\d{1,2}(?:\.\d{1,2})?[a-z]{0,2})){0,6}"
    r"-20\d{2}(?:-(?:0[1-9]|1[0-2])-|(?:0[1-9]|1[0-2]))(?:0[1-9]|[12]\d|3[01]))(?![A-Za-z0-9_@])"
    # a git commit SHA; at least six a-f letters, so a padded number is not taken for one
    r"|(?<![A-Za-z0-9_@.+%])(?P<sha>(?=(?:[0-9]*[a-fA-F]){6})(?![0-9a-fA-F]{0,34}(?P<pad>[0-9a-fA-F])(?P=pad){5})[0-9a-fA-F]{40})(?![A-Za-z0-9_@]|\.[A-Za-z0-9])"
    r"|(?<!\w)(?P<iso>\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?| \d{2}:\d{2}:\d{2}(?:\.\d+)?)(?:Z|[+\-]\d{2}:?\d{2})?)(?!\d)"
    # not next to "@" or ".x": a hex run that is part of an e-mail or file name is left for the detectors
    r"|(?<![A-Za-z0-9_@.+%])(?P<hex>[0-9a-fA-F]{64}|[0-9a-fA-F]{32}|[0-9a-fA-F]{16})(?![A-Za-z0-9_@]|\.[A-Za-z0-9])"
)
_RELEASE_SUFFIX = re.compile(r"-20\d{2}(?:-(?:0[1-9]|1[0-2])-|(?:0[1-9]|1[0-2]))(?:0[1-9]|[12]\d|3[01])$")
_PADDING = re.compile(r"([0-9a-fA-F]{2,8})\1{2,}")        # a repeating block: hex typed to dress a number up
_LOG_LEVEL = re.compile(r"\s+(?:DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|TRACE)\b")
_LOG_FRAME = re.compile(r"(?<![A-Za-z0-9_])(?:level|lvl|ts|timestamp)=|\[(?:DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|TRACE)\]")


def _cued(text: str, m: re.Match) -> bool:
    cues = cue_for(text, m.start(), m.end())[0]
    return bool(cues) and cues[0] != "NEG"


def _id_like_number(d: str) -> bool:
    """A card, an Aadhaar or an Indian mobile."""
    return ((13 <= len(d) <= 19 and d[0] in "23456" and luhn_valid(d))
            or (len(d) == 12 and d[0] in "23456789" and verhoeff_valid(d))
            or (len(d) == 10 and d[0] in "6789"))


def _date_of_birth(text: str, m: re.Match) -> bool:
    """An ISO timestamp near a birth cue, unless the cue is on an earlier line and its own line reads like a log."""
    if not DOB_CUE.search(text[max(0, m.start() - 60):m.start()].lower()):
        return False
    start = text.rfind("\n", 0, m.start()) + 1
    end = text.find("\n", m.end())
    before, after = text[start:m.start()], text[m.end():end if end >= 0 else len(text)]
    if DOB_CUE.search(before.lower()):
        return True
    return not (_LOG_LEVEL.match(after) or _LOG_FRAME.search(before + " " + after))


def protect(text: str, trust_digits: bool = True) -> str:
    """``text`` with tags, trace/span ids, UUIDs and ISO-8601 timestamps blanked (same length, so offsets hold).
    A 16-digit Luhn number is a card, and digits that follow a PII cue ("account", "born") are not treated as ids.
    ``trust_digits=False`` (the leak check) leaves all-digit runs visible: with no cue, one can be an account number."""
    def blank(m: re.Match) -> str:
        v = m.group()
        if m.lastgroup == "model" and (len(re.sub(r"\D", "", _RELEASE_SUFFIX.sub("", v))) >= 8 or _cued(text, m)):
            return v                                     # a number spelled as a model id
        if m.lastgroup == "sha" and (_cued(text, m) or any(map(_id_like_number, re.findall(r"\d+", v)))
                                     or _PADDING.search(v)):
            return v                                     # a number padded with letters
        if m.lastgroup == "iso" and _date_of_birth(text, m):
            return v
        if m.lastgroup == "hex" and v.isdigit():
            if not trust_digits or (len(v) == 16 and luhn_valid(v)):
                return v
            cues = cue_for(text, m.start(), m.end())[0]
            if cues and cues[0] != "NEG":
                return v
        return "|" * len(v)
    return _PROTECTED_RE.sub(blank, text)


# Walking structured records
_ANY_VALUE = {"stringValue", "intValue", "doubleValue", "boolValue", "arrayValue", "kvlistValue", "bytesValue"}
_PLAIN_KEY = re.compile(r"[A-Za-z_.\-$]*")   # an ordinary field name: nothing to detect
_DROP = object()


def _is_attribute(d: dict) -> bool:
    """An OTLP ``{"key": ..., "value": {"stringValue": ...}}`` pair."""
    return (d.keys() == {"key", "value"} and isinstance(d["key"], str) and isinstance(d["value"], dict)
            and d["value"].keys() <= _ANY_VALUE)


def _wrapper(d: dict) -> str | None:
    """The type key when ``d`` is an OTLP AnyValue."""
    return next(iter(d)) if len(d) == 1 and next(iter(d)) in _ANY_VALUE else None


def _any_number(kind: str, v: Any) -> Any:
    """OTLP JSON writes int64 as a string."""
    return int(v) if kind == "intValue" and isinstance(v, str) and re.fullmatch(r"-?\d+", v) else v


def _child_name(d: dict, k: Any, policy: FieldPolicy) -> str:
    """The key used to look up rules and hints for ``d[k]``."""
    if policy.otlp_names and k == "name" and ("timeUnixNano" in d or (
            ("spanId" in d or "span_id" in d) and ("traceId" in d or "trace_id" in d))):
        return "otlp_operation"
    return str(k)


def _json_container(s: Any) -> Any:
    """The parsed object or array when ``s`` is a JSON string holding one, else None."""
    if not isinstance(s, str):
        return None
    t = s.strip()
    if t[:1] + t[-1:] not in ("{}", "[]"):
        return None
    try:
        return json.loads(t)
    except ValueError:
        return None


def _long_number(v: Any) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            and len(str(abs(int(v)))) >= 8)


def _name_like(s: str) -> bool:
    return not re.search(r"[\d_/@:|\[\]{}]|\w\.\w", s)


_PROCESS_SECRET = secrets.token_bytes(32)


def _pseudonym(value: str) -> str:
    """10 hex characters of HMAC-SHA256, keyed by $PIIMASK_TAG_KEY (else the key file, else a per-process secret)."""
    try:
        key = tag_key()
    except OSError:
        key = _PROCESS_SECRET
    return hmac.new(key, value.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()[:10]


@dataclass
class _Ctx:
    table: "EntityTable"
    policy: FieldPolicy
    ents: list = field(default_factory=list)
    leaks: dict = field(default_factory=dict)
    opaque: int = 0     # values of a type that cannot be scanned (bytes, sets, objects)
    carry: bool = False # one record per turn: an unanswered request is remembered on the table for the next record

    def add_leaks(self, leaks: dict[str, int]):
        for k, v in leaks.items():
            self.leaks[k] = self.leaks.get(k, 0) + v

    def result(self, fail_closed: bool) -> dict[str, int]:
        if fail_closed and self.opaque:
            raise QuarantineError("unsupported value type", [{"type": "OPAQUE", "count": self.opaque}])
        if fail_closed and self.leaks:
            raise QuarantineError("leak suspects remain after masking",
                                  [{"type": k, "count": v} for k, v in sorted(self.leaks.items())])
        return dict(self.leaks)


# One value, one treatment: a reference recognised somewhere (by its cue, say) is the same value wherever else it stands
# what the detectors found in each string during one masking call, so a second look at the same strings costs little
_DETECTED: contextvars.ContextVar[dict | None] = contextvars.ContextVar("piimask_detected", default=None)


def _spreadable(value: str) -> bool:
    """Distinctive enough to look for without a cue: a letter and a digit in 5+ characters, or 8+ digits."""
    digits = sum(c.isdigit() for c in value)
    return digits >= 8 or (digits > 0 and len(value) >= 5 and any(c.isalpha() for c in value))


def _squeezed(text: str) -> str:
    return re.sub(r"\\[nrt]|\s", "", text).lower()


# Conversation context
_TEXT_TYPES = ("text", "input_text", "output_text")
_SENSITIVE_ASKS = {"SECRET", "PINCODE", "AADHAAR", "PAN", "CARD", "BANK_ACCOUNT", "DOB"}
_ASK_WINDOW = 4            # an unanswered request reaches this many turns on: up to 3 turns in between
_ASIDE_WORDS = 12          # a longer turn has moved on to something else
_FILLER_TURN = re.compile(
    r"\W*(?:(?:ok(?:ay)?|sure|yes|yeah|haan|ji|hmm+|um+|uh+|alright|right|please|checking|hold on|wait|ruko"
    r"|let me (?:check|see|find|look)|(?:give me |just )?(?:a|one|ek) (?:sec(?:ond)?|moment|minute))\b[\s,.!…-]*)+", re.I)
_REFERS_BACK = re.compile(r"\b(?:again|repeat|it|that|same|pardon|sorry)\b", re.I)
_CLOSED = re.compile(r"\b(?:verified|confirmed|validated|authenticated|successful(?:ly)?)\b", re.I)
_FLAT_KEY = re.compile(r"(?P<stem>(?:.*\.)?gen_ai\.(?P<side>prompt|completion))\.(?P<n>\d{1,6})\.content")


def _aside(text: str) -> bool:
    """Can this turn still belong to an earlier request: filler, or short and not a new question or a confirmation."""
    if _FILLER_TURN.fullmatch(text):
        return True
    return (len(text.split()) <= _ASIDE_WORDS and not _CLOSED.search(text)
            and ("?" not in text or bool(_REFERS_BACK.search(text))))


# Detector factory
def build_detectors(cfg: Config) -> list:
    out = []
    for d in cfg.detectors:
        kind, opts = d["kind"], {k: v for k, v in d.items() if k != "kind"}
        if kind in ("patterns", "rules"):
            from .detectors.patterns import PatternDetector
            out.append(PatternDetector())
        if kind in ("cue_names", "rules"):
            from .detectors.cues import CueNameDetector
            out.append(CueNameDetector())
        if kind in ("lexicon", "rules"):
            from .detectors.cues import LexiconDetector
            out.append(LexiconDetector())
        if kind in ("address", "rules"):
            from .detectors.cues import AddressDetector
            out.append(AddressDetector())
        if kind == "spacy":
            from .detectors.spacy_ner import SpacyDetector
            out.append(SpacyDetector(**opts))
        if kind == "hf":
            from .detectors.hf_token import HFTokenDetector
            from .models import REGISTRY
            model = opts.pop("model")
            base = opts.pop("base_model", None)
            reg = REGISTRY.get(base or model) or next(
                (v for k, v in REGISTRY.items() if os.path.isdir(model) and os.path.basename(model.rstrip("/")) == k.split("/")[-1]), {})
            label_map = opts.pop("label_map", None) or reg.get("label_map")
            if not label_map:
                raise ValueError(f"no label_map for {model!r}: add one to the detector config")
            opts.setdefault("threshold", reg.get("threshold", 0.5))
            out.append(HFTokenDetector(model=model, label_map=label_map, **opts))
        if kind == "gliner":
            from .detectors.gliner_det import GlinerDetector
            out.append(GlinerDetector(**opts))
        if kind == "agnost":
            from .detectors.agnost_det import AgnostPiiDetector
            out.append(AgnostPiiDetector(**opts))
    return out


# Entity table: stable tags per document
_TITLES = re.compile(r"^(?:mr|mrs|ms|miss|mister|shri|smt|sri|dr|prof|kumari)\.?\s+", re.I)


_NUMW = {"zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def _norm_email(t: str) -> str:
    t = re.sub(r"\b(?:um+|uh+|erm?|hmm+)\b", " ", t.lower()).strip()
    words = t.split()
    if "@" in t or " at " not in f" {t} ":
        return re.sub(r"\s+", "", t)
    out, i = [], 0
    while i < len(words):
        w = words[i]
        if w in _NUMW and _NUMW[w] >= 20 and i + 1 < len(words) and words[i + 1] in _NUMW and _NUMW[words[i + 1]] < 10:
            out.append(str(_NUMW[w] + _NUMW[words[i + 1]])); i += 2; continue
        out.append({"dot": ".", "underscore": "_", "dash": "-", "hyphen": "-", "plus": "+", "at": "@"}.get(w, str(_NUMW[w]) if w in _NUMW else w))
        i += 1
    return "".join(out)


def norm_value(type_: str, text: str) -> str:
    t = text.strip()
    if type_ == "EMAIL":
        return _norm_email(t)
    if type_ in {"PERSON"}:       # one person however the apostrophe is typed, possessive or not
        return "".join(c for c in _TITLES.sub("", ENDINGS_IN_TEXT.sub("", t.lower().replace("’", "'")))
                       if c.isalpha() or c in "' -" or unicodedata.category(c).startswith("M")).strip()
    runs = find_runs(t)
    if runs and type_ in {"PHONE", "AADHAAR", "BANK_ACCOUNT", "CARD", "PINCODE", "SECRET", "CKYC", "POLICY_NO",
                          "CLAIM_NO", "CUSTOMER_ID", "AGENT_ID", "PAN", "IFSC", "VEHICLE_REG", "VEHICLE_ID", "PASSPORT",
                          "VOTER_ID", "DL_NUMBER", "GSTIN"}:
        d = "".join(r.decoded for r in runs)
        if type_ == "PHONE" and len(d) in (11, 12):
            d = d[-10:]
        return d.upper()
    return re.sub(r"\s+", " ", t.lower())


def tag_key() -> bytes:
    """Secret for stable tags. $PIIMASK_TAG_KEY wins; otherwise a random key is created once in ~/.piimask/tag.key.
    The same key on every machine gives the same tag for the same value everywhere. Anyone holding the key can test
    guesses against the tags, so treat it like a password."""
    env = os.environ.get("PIIMASK_TAG_KEY")
    if env:
        return env.encode()
    path = os.path.expanduser(os.environ.get("PIIMASK_TAG_KEY_FILE") or "~/.piimask/tag.key")
    try:
        with open(path, "rb") as f:
            return f.read().strip()
    except OSError:
        import secrets
        os.makedirs(os.path.dirname(path), exist_ok=True)
        key = secrets.token_hex(32).encode()
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(key)
        except FileExistsError:                       # another worker won the race
            with open(path, "rb") as f:
                return f.read().strip()
        return key


class EntityTable:
    """Assigns tags and links repeated mentions of the same entity. Numbered by default; with a key, tags are a keyed hash."""

    @classmethod
    def for_config(cls, cfg) -> "EntityTable":
        return cls(cfg.link_person_mentions, tag_key() if cfg.tag_style == "stable" else None)

    def _stable(self, type_: str, key: str) -> str:
        return hmac.new(self.key, f"{type_}\x00{key}".encode("utf-8"), hashlib.sha256).hexdigest()[:10]

    def __init__(self, link_persons: bool = True, key: bytes | None = None):
        self.key = key
        self.link_persons = link_persons
        self.next_n: dict[str, int] = {}
        self.by_key: dict[tuple[str, str], int] = {}
        self.persons: list[dict] = []   # {"n": int, "tokens": set, "last": int}
        self.tick = 0
        self.turns = 0                  # conversation scope: turns seen in earlier records, the last one, and
        self.last_turn: str | None = None      # the request still waiting for an answer (text, cues, turn number)
        self.asked: tuple | None = None
        self.seen: list[tuple[str, str]] = []  # (type, value) of everything a tag was asked for
        self.references: dict[str, str] = {}   # lower-case value -> type, for a second look at the same delivery

    def _new(self, type_: str, key: str = ""):
        if self.key:
            return self._stable(type_, key)
        n = self.next_n.get(type_, 0) + 1
        self.next_n[type_] = n
        return n

    def assign(self, type_: str, text: str):
        self.tick += 1
        self.seen.append((type_, text))
        key = norm_value(type_, text) or text.strip().lower()     # Devanagari names normalise to ""
        if type_ == "PERSON" and self.link_persons:
            toks = set(key.split())
            if toks:
                cands = [p for p in self.persons if toks <= p["tokens"] or (p["tokens"] <= toks and len(p["tokens"]) == 1)]
                if cands:
                    best = max(cands, key=lambda p: (len(toks & p["tokens"]), p["last"]))
                    best["tokens"] |= toks
                    best["last"] = self.tick
                    return best["n"]
                n = self._new(type_, " ".join(sorted(toks)))
                self.persons.append({"n": n, "tokens": toks, "last": self.tick})
                return n
        k = (type_, key)
        if k not in self.by_key:
            self.by_key[k] = self._new(type_, key)
        return self.by_key[k]


# Results
@dataclass
class Entity:
    start: int
    end: int
    type: str
    score: float
    source: str
    action: str
    tag: str | None
    path: str = ""
    masked_start: int | None = None
    masked_end: int | None = None

    def public(self, with_offsets: bool = True) -> dict:
        d = {"path": self.path, "type": self.type, "tag": self.tag, "action": self.action, "score": round(self.score, 3)}
        if with_offsets:
            d["start"], d["end"] = self.start, self.end
        return d


@dataclass
class MaskResult:
    masked: str
    entities: list[Entity]
    leaks: dict[str, int] = field(default_factory=dict)


def _scoped(fn):
    """Run a ``Masker`` method under that masker's spoken languages and common words, then restore the caller's.
    The values are context-local, so concurrent requests with different configs cannot see each other's."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        vocab = spoken.VOCAB.set(self._vocab)
        common = lang.EXTRA_COMMON.set(self._common)
        try:
            return fn(self, *args, **kwargs)
        finally:
            lang.EXTRA_COMMON.reset(common)
            spoken.VOCAB.reset(vocab)
    return wrapper


class Masker:
    def __init__(self, config: Config | None = None, detectors: list | None = None):
        self.cfg = config or Config()
        self._vocab = spoken.vocabulary(hinglish="hinglish" in self.cfg.languages, hindi="hi" in self.cfg.languages)
        self._common = lang.extra_common(self.cfg.common_words)
        self.detectors = detectors if detectors is not None else build_detectors(self.cfg)
        self.allow = Allowlist(self.cfg.allowlist_terms, self.cfg.use_default_allowlist)
        # built from this config alone, never part of ``detectors`` (which maskers may share)
        self.custom = CustomDetector(self.cfg.custom_patterns, self.cfg.context_rules)

    # -- core ---------------------------------------------------------------
    @_scoped
    def detect(self, text: str, cfg: Config | None = None, extra: list[Span] | None = None) -> list[Span]:
        """Resolved spans for one string, independent of the mask/keep actions."""
        cfg = cfg or self.cfg
        scan = protect(text)
        cache = _DETECTED.get()
        found = None if cache is None else cache.get(text)
        if found is None:
            found = [s for d in self.detectors for s in d.detect(scan)] + self._custom_spans(text)
            if cache is not None:
                cache[text] = found
        return resolve(scan, [*(extra or []), *found], cfg, self.allow)   # resolve copies what it changes

    def _custom_spans(self, text: str) -> list[Span]:
        """Customer rules see the raw text (their ids may look like UUIDs or timestamps), except existing tags."""
        return self.custom.detect(_TAG_RE.sub(lambda m: "|" * len(m.group()), text)) if self.custom else []

    # -- values known from structured fields ------------------------------------
    def _leaves(self, obj: Any, policy: FieldPolicy, names: tuple = ()):
        """(names, value) for every scalar, reading OTLP attributes and JSON strings; (None, key) for every key."""
        if isinstance(obj, dict):
            if _is_attribute(obj):
                yield None, obj["key"]
                yield from self._leaves(obj["value"], policy, names + (obj["key"],))
                return
            kind = _wrapper(obj)
            if kind:
                v = obj[kind]
                if kind in ("arrayValue", "kvlistValue") and isinstance(v, dict) and v.keys() <= {"values"}:
                    v = v.get("values", [])
                yield from self._leaves(_any_number(kind, v), policy, names)
                return
            for k, v in obj.items():
                if k not in self.cfg.skip_keys:
                    yield None, k
                    yield from self._leaves(v, policy, names + (_child_name(obj, k, policy),))
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from self._leaves(v, policy, names)
        else:
            parsed = _json_container(obj)
            if parsed is not None and policy.match(names)[1] not in ("mask_value", "pseudonymise"):
                yield from self._leaves(parsed, policy, names)
            else:
                yield names, obj

    @_scoped
    def known_values(self, obj: Any, policy: FieldPolicy | None = None) -> list[tuple[str, str]]:
        """(type, value) pairs held in PII fields, so their other mentions in free text get masked too."""
        policy = policy or FieldPolicy.default()
        out: list[tuple[str, str]] = []
        for names, v in self._leaves(obj, policy):
            if not names or not isinstance(v, (str, int)) or isinstance(v, bool):
                continue
            rule, action = policy.match(names)
            if action == "mask_value":
                hint = MASK_FIELDS.get(rule) or self._hint(names[-1])
            elif action == "pseudonymise":
                hint = PSEUDONYM_FIELDS.get(rule) if PSEUDONYM_FIELDS.get(rule) == "PHONE" else None
            else:
                hint = self._hint(names[-1]) if action in ("scan", "parse_json") else None
            sval = str(v).strip()
            if (hint and self.cfg.action(hint) == MASK and 4 <= len(sval) <= 120 and not _TAG_RE.fullmatch(sval)
                    and (hint != "PERSON" or _name_like(sval))):
                out.append((hint, sval))
                if hint == "PERSON":
                    out += [("PERSON", w) for w in name_words(sval) if len(w) >= 4]
        return list(dict.fromkeys(out))

    def _known_spans(self, text: str, known: list[tuple[str, str]]) -> list[Span]:
        out = []
        lowered = text.lower() if text.isascii() else None
        for t, v, *as_written in known:      # as written: only with its capital, so "mom" is not "Mom"
            if lowered is not None and t in REFERENCE_TYPES and " " not in v and "'" not in v and v.lower() not in lowered:
                continue    # a long chat can hold hundreds of references, and few stand in any one string
            value = with_capital(v) if as_written else "(?i:" + any_apostrophe(re.escape(v)) + ")"
            for m in re.finditer(r"(?<![A-Za-z0-9])" + value.replace(r"\ ", r"\s+") + r"(?![A-Za-z0-9])", text):
                out.append(Span(m.start(), m.end(), t, 0.92, "record-known", PRIORITY_PATTERN, {"note": "value from a structured field"}))
        return out

    @_scoped
    def detect_batch(self, texts: list[str]) -> list[list[Span]]:
        per_text = [self._custom_spans(t) for t in texts]
        texts = [protect(t) for t in texts]
        for d in self.detectors:
            for i, spans in enumerate(detect_many(d, texts)):
                per_text[i] += spans
        return [resolve(t, s, self.cfg, self.allow) for t, s in zip(texts, per_text)]

    @_scoped
    def mask_text(self, text: str, table: EntityTable | None = None, path: str = "",
                  actions: dict[str, str] | None = None, spans: list[Span] | None = None,
                  verify: bool = True) -> MaskResult:
        table = table or EntityTable.for_config(self.cfg)
        spans = spans if spans is not None else self.detect(text)
        ents: list[Entity] = []
        pieces, cursor, out_len = [], 0, 0
        for i, s in enumerate(spans):
            digits = text[s.start:s.end]
            s = self._with_letters(text, s, cursor, spans[i + 1].start if i + 1 < len(spans) else len(text))
            value = s.meta.get("value") or text[s.start:s.end]   # value: the whole of a split number
            if (kind := table.references.get(value.strip().lower())) and kind != s.type:
                s = replace(s, type=kind)       # a card checksum does not make a known account number a second value
            action = (actions or {}).get(s.type) or self.cfg.action(s.type)
            n = table.assign(s.type, value)
            if s.meta.get("whole"):
                table.seen[-1] = (s.type, digits)       # only what a detector found is looked for elsewhere
            tag = self.cfg.tag_format.format(type=s.type, n=n)
            ent = Entity(s.start, s.end, s.type, s.score, s.source, action, tag if action == MASK else None, path)
            pieces.append(text[cursor:s.start])
            out_len += s.start - cursor
            ent.masked_start = out_len
            if action == MASK:
                pieces.append(tag)
                out_len += len(tag)
            else:
                pieces.append(text[s.start:s.end])
                out_len += s.end - s.start
            ent.masked_end = out_len
            cursor = s.end
            ents.append(ent)
        pieces.append(text[cursor:])
        masked = "".join(pieces)
        leaks = self.verify(masked) if verify else {}
        return MaskResult(masked, ents, leaks)

    def _with_letters(self, text: str, s: Span, after: int, before: int) -> Span:
        """A repeated reference's digits with the letters written with them (``meta["whole"]``), as far as no other span has
        them: by now every value has its span, so none is lost to the letters."""
        lead, whole = s.meta.get("whole") or (0, "")
        start = s.start - lead
        if not whole or self.cfg.action(s.type) != MASK or start < 0 or not text.startswith(whole, start):
            return s
        a, b = max(start, after), min(start + len(whole), before)
        while a < s.start and not text[a].isalnum():
            a += 1
        while b > s.end and not text[b - 1].isalnum():
            b -= 1
        return replace(s, start=min(a, s.start), end=max(b, s.end))

    # -- second-pass leak check ----------------------------------------------
    @_scoped
    def verify(self, masked: Any, policy: FieldPolicy | None = None) -> dict[str, int]:
        """Re-scan masked output (text, a record, or a JSON string) with the strict detectors. Counts only, never
        values. Format-valid "pass" fields, pseudonyms and tags are not suspects."""
        obj = masked if isinstance(masked, (dict, list, tuple)) else _json_container(masked)
        if obj is None:
            return self._verify_text(masked)
        policy = policy or FieldPolicy.default()
        counts: dict[str, int] = {}
        for names, v in self._leaves(obj, policy):
            found: dict[str, int] = {}
            if names is None:
                if isinstance(v, str) and not _PLAIN_KEY.fullmatch(v):
                    found = self._verify_text(v)
            else:
                rule, action = policy.match(names)
                if action == "pass" and v is not None and format_ok(rule, v):
                    continue
                if action == "pseudonymise" and re.fullmatch(r"[0-9a-f]{10}", str(v)):
                    continue
                if isinstance(v, str):
                    found = self._verify_text(v)
                elif _long_number(v):
                    found = {"LONG_NUMBER": 1}
            for k, n in found.items():
                counts[k] = counts.get(k, 0) + n
        return counts

    def _verify_text(self, masked: str) -> dict[str, int]:
        custom = re.escape(self.cfg.tag_format).replace(r"\{type\}", _TAG_TYPE).replace(r"\{n\}", r"(?:\d+|[0-9a-f]{10})")
        scrub = protect(re.sub(custom, lambda m: "|" * len(m.group()), masked), trust_digits=False)
        counts: dict[str, int] = {}
        runs = find_runs(scrub)
        patterns = PatternDetector()
        patterns.runs = runs
        found = patterns.detect(scrub)
        allowed = self.allow.matches(scrub)
        for s in found:
            if s.type in REFERENCE_TYPES and any(a <= s.start and s.end <= b for a, b in allowed):
                continue    # left readable on purpose
            if self.cfg.action(s.type) == MASK and s.score >= 0.7 and s.type not in {"AGE"}:
                counts[s.type] = counts.get(s.type, 0) + 1
        kept = [s for s in found if self.cfg.action(s.type) != MASK]
        kept += [s for s in self._custom_spans(masked) if self.cfg.action(s.type) != MASK]
        found = found + [s for s in kept if s not in found]
        for r in runs:
            for seg in r.digit_segments():
                if len(seg.decoded) >= 9 and not any(k.start < seg.end and seg.start < k.end for k in found if k in kept or self.cfg.action(k.type) == MASK):
                    counts["LONG_NUMBER"] = counts.get("LONG_NUMBER", 0) + 1
        return counts

    # -- structured data ------------------------------------------------------
    def _hint(self, key: str) -> str | None:
        snake = re.sub(r"([a-z])([A-Z])", r"\1_\2", key).lower()
        for whole in (key, key.lower(), snake):          # a hint that names the whole field beats its parts
            if whole in self.cfg.key_hints:
                return self.cfg.key_hints[whole]
        toks = re.findall(r"[a-z]+", snake)
        if not toks or set(toks) & HINT_EXCLUDE:
            return None
        for t in toks:
            if t in self.cfg.key_hints:
                return self.cfg.key_hints[t]
        return None

    def _walk(self, ctx: _Ctx, obj: Any, names: tuple, path: str, forced: str | None = None) -> Any:
        """Masked copy of ``obj``. ``forced`` is the tag type inherited from a mask_value or pseudonymise container."""
        if isinstance(obj, (list, tuple)):
            if forced is None and ctx.policy.match(names)[1] in ("scan", "parse_json") and self._is_turns(obj):
                return self._mask_turns(ctx, list(obj), names, path, record=True)
            flat = self._flat_turns(ctx, obj, names, path) if forced is None else {}
            out = [{"key": v["key"], "value": {"stringValue": flat[i]}} if i in flat
                   else self._walk(ctx, v, names, f"{path}[{i}]", forced) for i, v in enumerate(obj)]
            return [v for v in out if v is not _DROP]
        if not isinstance(obj, dict):
            return self._leaf(ctx, obj, names, path, forced)
        if _is_attribute(obj):
            name = obj["key"]
            if ctx.policy.match(names + (name,))[1] == "drop":
                return _DROP
            new = self._mask_key(ctx, name, path)
            sub = f"{path}.{new}" if path else new
            return {"key": new, "value": self._walk(ctx, obj["value"], names + (name,), sub, forced)}
        rule, action = ctx.policy.match(names)
        kind = _wrapper(obj)
        # a container under a mask_value field is masked leaf by leaf, whatever its own keys are called
        if forced is None and action in ("mask_value", "pseudonymise") and kind in (None, "arrayValue", "kvlistValue"):
            forced = MASK_FIELDS.get(rule) or PSEUDONYM_FIELDS.get(rule) or "VALUE"
        if kind:
            v = obj[kind]
            if kind in ("arrayValue", "kvlistValue") and isinstance(v, dict) and v.keys() <= {"values"}:
                return {kind: {**v, "values": self._walk(ctx, v.get("values", []), names, path, forced)}}
            given = _any_number(kind, v)
            res = self._walk(ctx, given, names, path, forced)
            if res is given or res == given:
                return {kind: v}
            return {"stringValue" if isinstance(res, str) else kind: res}     # a tag is a string whatever it replaced
        res = {}
        flat = self._flat_turns(ctx, obj, names, path) if forced is None else {}
        for k, v in obj.items():
            if k in flat:
                res[self._mask_key(ctx, k, path)] = flat[k]
                continue
            if k in self.cfg.skip_keys:
                res[k] = v
                continue
            child = names + (_child_name(obj, k, ctx.policy),)
            if ctx.policy.match(child)[1] == "drop":
                continue
            new = self._mask_key(ctx, k, path)
            n = 2
            while new in res:                         # two keys masked to the same tag must not overwrite each other
                new, n = f"{new}#{n}", n + 1
            value = self._walk(ctx, v, child, f"{path}.{new}" if path else str(new), forced)
            if value is not _DROP:
                res[new] = value
        return res

    # -- message lists ----------------------------------------------------------
    @staticmethod
    def _text_blocks(turn: dict) -> list[tuple[str, int, str]]:
        """(list key, position, text field) of the text blocks in list-style content or OpenTelemetry GenAI parts."""
        out = []
        for key in ("content", "parts"):
            blocks = turn.get(key)
            for j, b in enumerate(blocks if isinstance(blocks, list) else []):
                if isinstance(b, dict) and (b.get("type") in _TEXT_TYPES or (key == "parts" and "type" not in b)):
                    out += [(key, j, f) for f in ("text", "content") if isinstance(b.get(f), str)]
        return out

    def _fields(self, turn: dict) -> list[tuple]:
        """(key, block position or None, block field) of every string a turn says: ``text``, ``content`` and the text
        blocks of list ``content`` and ``parts``. A turn may hold the same words in several of them."""
        return [(k, None, None) for k in ("text", "content") if isinstance(turn.get(k), str)] + self._text_blocks(turn)

    def _is_turns(self, items, least: int = 2) -> bool:
        """A conversation: a list of objects, at least ``least`` of them a speaker saying something."""
        return (all(isinstance(t, dict) for t in items)
                and sum(("role" in t or "speaker" in t)
                        and bool(self._fields(t)) for t in items) >= least)

    def _flat_turns(self, ctx: _Ctx, obj, names: tuple, path: str) -> dict:
        """Flattened OpenTelemetry messages (``gen_ai.prompt.<n>.content``), as dict keys or OTLP attributes, masked
        as one conversation: prompts then completions, each in numeric order. Returns {key or list position: text}."""
        if isinstance(obj, dict):
            fields = [(k, k, v) for k, v in obj.items() if isinstance(k, str)]
        else:
            fields = [(a["key"], i, a["value"].get("stringValue")) for i, a in enumerate(obj)
                      if isinstance(a, dict) and _is_attribute(a) and isinstance(a["key"], str)
                      and isinstance(a["value"], dict)]
        values = {name: text for name, _, text in reversed(fields)}
        found: dict[tuple, list] = {}       # one turn per message; an attribute repeated under one key stays in it
        roles = {}
        for name, at, text in fields:
            m = _FLAT_KEY.fullmatch(name)
            if (m and isinstance(text, str) and text and name not in self.cfg.skip_keys and _json_container(text) is None
                    and ctx.policy.match(names + (name,))[1] == "scan"):
                order = (m["stem"].rsplit(".", 1)[0], m["side"] == "completion", int(m["n"]))
                found.setdefault(order, []).append((at, name, text))
                role = values.get(f"{m['stem']}.{m['n']}.role")
                roles[order] = role if isinstance(role, str) else ("user" if m["side"] == "prompt" else "assistant")
        if sum(map(len, found.values())) < (1 if ctx.carry else 2):
            return {}
        order = sorted(found)
        labels = [[(name, f"{path}.{name}" if path else name) for _, name, _ in found[o]] for o in order]
        turns = self._mask_turns(ctx, [{"role": roles[o], "content": [t for *_, t in found[o]]} for o in order],
                                 names, path, record=True, labels=labels)
        return {at: new for o, t in zip(order, turns) for (at, name, old), new in zip(found[o], t["content"])
                if new != old or self._scanned_key(name)}

    def _scanned_key(self, name: str) -> bool:
        return (not self.cfg.only_keys or name in self.cfg.only_keys) and not self._hint(name)

    def _turn_spans(self, previous: str | None, text: str, known: list) -> list[Span]:
        """Spans of one turn, read after the tail of the turn before it, so a bare reply gets the question's cue."""
        solo = self.detect(text, extra=self._known_spans(text, known))
        if not previous or not previous.strip():
            return solo
        prefix = previous[-400:].replace("\n", " ") + "\n"        # one line: the whole turn is the question
        window = prefix + text
        lo = len(prefix)
        masks = lambda s: self.cfg.action(s.type) == MASK
        spans = [replace(s, start=max(0, s.start - lo), end=s.end - lo)     # a value may start in the turn before
                 for s in self.detect(window, extra=self._known_spans(window, known))
                 if (s.end > lo if masks(s) else s.start >= lo)]
        for s in solo:                  # context only adds: nothing masked in the turn on its own is given up
            if not masks(s):
                if not any(w.overlaps(s) for w in spans):
                    spans.append(s)
            elif not any(masks(w) and w.start <= s.start and s.end <= w.end for w in spans):
                group = [s]             # masked window spans never overlap each other, so one pass finds them all
                group += [w for w in spans if masks(w) and w.overlaps(s)]
                best = max(group, key=lambda x: (x.priority, x.score, len(x)))
                union = replace(best, start=min(x.start for x in group), end=max(x.end for x in group))
                spans = [w for w in spans if not (masks(w) and w.overlaps(s))] + [union]
        kept = [s for s in spans if masks(s)]
        spans = [s for s in spans if masks(s) or not any(s.overlaps(m) for m in kept)]
        return sorted(spans, key=lambda s: s.start)

    def _mask_turns(self, ctx: _Ctx, turns: list, names: tuple, path: str, record: bool,
                    labels: list | None = None, single: bool = False) -> list:
        """Mask the turns of one conversation together. ``record``: the list sits inside a record, so the text field
        also obeys the field policy, ``skip_keys`` and ``only_keys``. ``labels`` gives each turn's (field name, path)
        when the turns were gathered from flat keys. ``single``: the one turn is itself the record."""
        units = []                  # (turn, block or None, key, text, field): one per string the conversation is read through
        for i, t in enumerate(turns):
            if labels:              # flat keys: ``content`` lists the strings of one message, ``key`` is the occurrence
                units += [(i, None, d, text, None) for d, text in enumerate(t["content"])]
            else:
                units += [(i, j, k, t[k] if j is None else t[k][j][f], f) for k, j, f in self._fields(t)]
        raw = [u[3] for u in units]
        of_turn = [[n for n, u in enumerate(units) if u[0] == i] for i in range(len(turns))]
        said = [" ".join(dict.fromkeys(raw[n] for n in mine if raw[n])) for mine in of_turn]

        def scanned(i, j, k, text, f) -> bool:
            if k is None or _json_container(text) is not None:
                return False
            if not record:
                return True
            chain = (labels[i][k][0],) if labels else (k,) if j is None else (k, f)
            return (not set(chain) & set(self.cfg.skip_keys)
                    and (not self.cfg.only_keys or bool(set(chain) & set(self.cfg.only_keys)))
                    and ctx.policy.match(names + chain)[1] in ("scan", "parse_json") and not any(map(self._hint, chain)))

        texts = [u[3] if scanned(*u) else None for u in units]
        base, last, asked = (ctx.table.turns, ctx.table.last_turn, ctx.table.asked) if ctx.carry else (0, None, None)
        previous: list = [None] * len(units)
        recognised: list = []                           # the references any turn names, as (type, value)
        for i, mine in enumerate(of_turn):              # a name found in one turn is a name in all of them
            now = base + i
            before = said[i - 1] if i else last
            if asked and now - asked[2] > _ASK_WINDOW:
                asked = None
            if (asked and said[i] and not _SENSITIVE_ASKS & set(asked_about(before or "")) and _aside(said[i])):
                before = asked[0]
            found = []
            for n in mine:                  # a later block of one list follows on from the block before it
                follows = n and units[n - 1][0] == i and units[n][1] is not None and units[n - 1][2::2] == units[n][2::2]
                previous[n] = raw[n - 1] if follows else before
                text = texts[n]
                spans = self._turn_spans(previous[n], text, []) if text else []
                found += spans
                recognised += [(s.type, text[s.start:s.end]) for s in spans if s.type in REFERENCE_TYPES
                               and self.cfg.action(s.type) == MASK and _spreadable(text[s.start:s.end])]
                if text and self.cfg.action("PERSON") == MASK:      # "shah's assistant jessica", then "Jessica is next."
                    ctx.table.known = getattr(ctx.table, "known", []) + [
                        ("PERSON", w, True) for d in self.detectors if hasattr(d, "lower_owned")
                        for w in d.lower_owned(protect(text))]
                for s in spans:
                    if s.type == "PERSON" and self.cfg.action(s.type) == MASK:
                        name = text[s.start:s.end]
                        ctx.table.known = getattr(ctx.table, "known", []) + [
                            k for w in [name, *name_words(name)] if len(w) >= 3 and stands_alone(w)
                            for k in ([("PERSON", w, True), ("PERSON", capitalised(w), True)]     # "grace’s", then "Grace"
                                      if same_case_only(w, name, s.meta.get("note")) else [("PERSON", w)])]
            cues = asked_about(said[i])
            if asked and any(s.type in {*asked[1], "SECRET", "PINCODE", "DOB"} for s in found):
                asked = None                            # answered
            elif _SENSITIVE_ASKS & set(cues) and cues[0] != "NEG":
                asked = (said[i], cues, now)
            elif said[i] and not _aside(said[i]):
                asked = None
        if ctx.carry:
            ctx.table.turns = base + len(turns)
            ctx.table.last_turn, ctx.table.asked = (said[-1] if said else last), asked
        ctx.table.known = list(dict.fromkeys(getattr(ctx.table, "known", [])))
        speakers = [str(turns[u[0]].get("speaker", turns[u[0]].get("role", ""))) for u in units]
        # split numbers are followed through one copy of each turn at a time, so a copy never continues its twin
        copies = [list(dict.fromkeys(units[n][2::2] for n in mine)) for mine in of_turn]
        def referenced(n: int, piece: Any) -> bool:
            return any(s.type in REFERENCE_TYPES and self.cfg.action(s.type) == MASK and s.start <= piece.start and piece.end <= s.end
                       for s in self._turn_spans(previous[n], texts[n], ctx.table.known + recognised))

        split: dict[int, list[Span]] = {}
        for c in range(max(map(len, copies), default=0)):
            line = [n for i, mine in enumerate(of_turn) for n in mine
                    if units[n][2::2] == copies[i][c if c < len(copies[i]) else 0]]
            found_split = self._split_numbers([texts[n] for n in line], [speakers[n] for n in line],
                                              [units[n][0] for n in line], lambda i, piece: referenced(line[i], piece))
            for at_, spans in found_split.items():
                have = split.setdefault(line[at_], [])
                have += [s for s in spans if not any(s.overlaps(o) for o in have)]

        def mask_unit(n: int, at: str) -> str:
            found = self._turn_spans(previous[n], texts[n], ctx.table.known)
            masked = [s for s in found if self.cfg.action(s.type) == MASK]
            cross = [c for c in split.get(n, [])          # a kept split number never beats or carves a masked span
                     if self.cfg.action(c.type) == MASK or not any(c.overlaps(s) for s in masked)]
            spans = []
            for s in found:
                if not any(s.overlaps(c) for c in cross):
                    spans.append(s)
                elif self.cfg.action(s.type) == MASK:       # keep what sticks out of the split number
                    ctx.table.seen.append((s.type, texts[n][s.start:s.end]))  # replaced whole, if by more than one tag
                    at_ = s.start
                    for c in sorted((c for c in cross if s.overlaps(c)), key=lambda c: c.start) + [Span(s.end, s.end, s.type)]:
                        if any(ch.isalnum() for ch in texts[n][at_:c.start]):
                            spans.append(replace(s, start=at_, end=c.start))
                        at_ = max(at_, c.end)
            r = self.mask_text(texts[n], ctx.table, at, spans=sorted(spans + cross, key=lambda s: s.start))
            ctx.ents.extend(r.entities)
            ctx.add_leaks(r.leaks)
            return r.masked

        def put_back(masked: dict, source: dict, key: str, value: Any) -> dict:
            items = list(masked.items())
            items.insert(list(source).index(key), (key, value))
            return dict(items)

        out = []
        for i, turn in enumerate(turns):
            tpath = path if single else f"{path}[{i}]"
            dot = f"{tpath}." if tpath else ""
            mine = {(units[n][2], units[n][1], units[n][4]): n for n in of_turn[i] if texts[n] is not None}
            if labels:                                  # flat keys: only the text is rewritten
                out.append({"content": [mask_unit(mine[d, None, None], labels[i][d][1]) if (d, None, None) in mine else text
                                        for d, text in enumerate(turn["content"])]})
                continue
            keys = list(dict.fromkeys(k for k, _, _ in mine))
            masked = self._walk(ctx, {k: v for k, v in turn.items() if k not in keys}, names, tpath)
            for key in sorted(keys, key=list(turn).index):
                if (key, None, None) in mine:
                    masked = put_back(masked, turn, key, mask_unit(mine[key, None, None], f"{dot}{key}"))
                    continue
                blocks = []
                for j, block in enumerate(turn[key]):
                    at = f"{dot}{key}[{j}]"
                    fields = {f: n for (k, b, f), n in mine.items() if k == key and b == j}
                    rest = {k: v for k, v in block.items() if k not in fields} if fields else block
                    new = self._walk(ctx, rest, names + (key,), at)
                    for f in sorted(fields, key=list(block).index) if fields else ():
                        new = put_back(new, block, f, mask_unit(fields[f], f"{at}.{f}"))
                    if new is not _DROP:
                        blocks.append(new)
                masked = put_back(masked, turn, key, blocks)
            out.append(masked)
        return out

    def _mask_key(self, ctx: _Ctx, k: Any, path: str) -> Any:
        if k is not None and not isinstance(k, (str, int, float)):
            return self._opaque(ctx, k, path)
        if _long_number(k):
            return self._replace(ctx, "NUMBER", k, path)
        if not isinstance(k, str) or _PLAIN_KEY.fullmatch(k):
            return k
        if k.isdigit() and len(k) >= 8:
            return self._mask_number(ctx, int(k), path)
        # keys are field names, so only high-precision evidence counts ("Agent Name" is not an agent called Name)
        known = self._known_spans(k, getattr(ctx.table, "known", []))
        custom = self._custom_spans(k)
        precise = {"patterns", "record-known", "custom-pattern", "context-rule"}
        spans = [s for s in self.detect(k, extra=known)
                 if set(s.source.split("+")) & precise or s.meta.get("note") == "name-pair"
                 or (self.cfg.action(s.type) == MASK and any(s.overlaps(c) for c in custom))]
        r = self.mask_text(k, ctx.table, path, spans=spans)
        ctx.ents.extend(r.entities)
        ctx.add_leaks(r.leaks)
        return r.masked

    def _replace(self, ctx: _Ctx, type_: str, value: Any, path: str, source: str = "key-hint") -> Any:
        """The whole value becomes one tag (unless the client keeps this type)."""
        if self.cfg.action(type_) == KEEP:
            return value
        sval = str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
        type_ = ctx.table.references.get(sval.strip().lower(), type_)   # the tag its other mentions got
        if _TAG_RE.fullmatch(sval):
            return value
        tag = self.cfg.tag_format.format(type=type_, n=ctx.table.assign(type_, sval))
        ctx.ents.append(Entity(0, len(sval), type_, 1.0, source, MASK, tag, path))
        return tag

    def _mask_number(self, ctx: _Ctx, value: Any, path: str) -> Any:
        found = self.detect(str(abs(int(value))))
        return self._replace(ctx, found[0].type if found else "NUMBER", value, path, "number")

    def _opaque(self, ctx: _Ctx, value: Any, path: str) -> str:
        """A tag in place of a value that cannot be scanned, whatever the policy or config says about the field."""
        ctx.opaque += 1
        tag = self.cfg.tag_format.format(type="VALUE", n=ctx.table.assign("VALUE", f"opaque {type(value).__name__}"))
        ctx.ents.append(Entity(0, 0, "VALUE", 1.0, "opaque", MASK, tag, path))
        return tag

    def _leaf(self, ctx: _Ctx, obj: Any, names: tuple, path: str, forced: str | None) -> Any:
        if obj is None or isinstance(obj, bool):
            return obj
        if not isinstance(obj, (str, int, float)):
            return self._opaque(ctx, obj, path)
        if obj == "":
            return obj
        rule, action = ctx.policy.match(names)
        key = names[-1] if names else ""
        if forced or action == "mask_value":
            return self._replace(ctx, forced or MASK_FIELDS.get(rule) or self._hint(key) or "VALUE", obj, path)
        if action == "pseudonymise":
            sval = str(obj).strip()
            if _TAG_RE.fullmatch(sval):
                return obj
            out = _pseudonym(sval)
            ctx.ents.append(Entity(0, len(sval), PSEUDONYM_FIELDS.get(rule, "ID"), 1.0, "policy", MASK, out, path))
            return out
        if action == "pass":
            if format_ok(rule, obj):
                return obj
            sval = str(obj)
            if rule in ID_FIELDS:                        # anything else in an id field is replaced, keyed so joins still work
                if _TAG_RE.fullmatch(sval):
                    return obj
                type_ = "CARD" if len(sval) == 16 and luhn_valid(sval) else "ID"
                tag = self.cfg.tag_format.format(type=type_, n=_pseudonym(sval))
                ctx.ents.append(Entity(0, len(sval), type_, 1.0, "policy", MASK, tag, path))
                return tag
            if rule in NUMBER_FIELDS and len(re.sub(r"\D", "", sval)) >= 8:
                return self._mask_number(ctx, int(re.sub(r"\D", "", sval)), path)
        parsed = _json_container(obj)
        if parsed is not None:
            return json.dumps(self._walk(ctx, parsed, names, path), ensure_ascii=False)
        is_str = isinstance(obj, str)
        if self.cfg.only_keys and key not in self.cfg.only_keys and (is_str or isinstance(obj, float)):
            return obj
        hint = self._hint(key) if key else None
        sval = str(obj)
        if hint and len(sval) <= 120 and not (hint == "PERSON" and any(c.isdigit() for c in sval)):
            return self._replace(ctx, hint, obj, path)
        if not is_str:
            return self._mask_number(ctx, obj, path) if _long_number(obj) else obj
        known = getattr(ctx.table, "known", None)
        spans = self.detect(obj, extra=self._known_spans(obj, known)) if known else None
        r = self.mask_text(obj, ctx.table, path, spans=spans)
        ctx.ents.extend(r.entities)
        ctx.add_leaks(r.leaks)
        return r.masked

    def _context(self, table: EntityTable | None, policy: FieldPolicy | None, obj: Any) -> _Ctx:
        ctx = _Ctx(table or EntityTable.for_config(self.cfg), policy or FieldPolicy.default())
        ctx.table.known = list(dict.fromkeys(getattr(ctx.table, "known", []) + self.known_values(obj, ctx.policy)))
        return ctx

    def _references(self, table: EntityTable) -> dict[str, str]:
        """The replaced values that every other mention must follow. An allow-listed one is left alone."""
        out: dict[str, str] = {}
        for type_, text in table.seen:
            value = text.strip()
            if (type_ in REFERENCE_TYPES and self.cfg.action(type_) == MASK and _spreadable(value)
                    and (0, len(value)) not in self.allow.matches(value)):
                out.setdefault(value.lower(), type_)
        return out

    def _consistently(self, table: EntityTable | None, policy: FieldPolicy | None, obj: Any, carry: bool, run) -> tuple[_Ctx, Any]:
        """``run(ctx)``, and once more when a reference it replaced is still readable somewhere else, or got another
        type's tag there: the mention with the cue may come after the one without. With a shared ``table`` earlier records are gone, so there is one look."""
        token = _DETECTED.set({})
        try:
            ctx = self._context(table, policy, obj)
            ctx.carry = carry
            out = run(ctx)
            if table is None and (references := self._references(ctx.table)):
                left = _squeezed(json.dumps(out, ensure_ascii=False, default=str))
                retagged = any(references.get(v.strip().lower(), t) != t for t, v in ctx.table.seen)
                if retagged or any(_squeezed(value) in left for value in references):
                    ctx = self._context(None, policy, obj)
                    ctx.table.references = references
                    ctx.table.known = list(dict.fromkeys(ctx.table.known + [(t, v) for v, t in references.items()]))
                    out = run(ctx)
            return ctx, out
        finally:
            _DETECTED.reset(token)

    def _walk_record(self, ctx: _Ctx, obj: Any) -> Any:
        """``_walk``, except that in conversation scope a record that is one turn reads the turns before it."""
        if ctx.carry and isinstance(obj, dict) and not _is_attribute(obj) and not _wrapper(obj):
            if self._fields(obj):
                return self._mask_turns(ctx, [obj], (), "", record=True, single=True)[0]
            key = next((k for k in ("messages", "turns") if isinstance(obj.get(k), list) and len(obj[k]) == 1
                        and self._is_turns(obj[k], 1)), None)
            if key:
                rest = self._walk(ctx, {k: v for k, v in obj.items() if k != key}, (), "")
                rest[key] = self._mask_turns(ctx, obj[key], (key,), key, record=True)
                return {k: rest[k] for k in obj if k in rest}
        return self._walk(ctx, obj, (), "")

    @_scoped
    def mask_record(self, obj: Any, record_id: str = "", table: EntityTable | None = None, *,
                    policy: FieldPolicy | None = None, fail_closed: bool = False, scope: str = "default") -> dict:
        """Mask one record. ``fail_closed`` raises QuarantineError instead of returning anything doubtful.
        Tags are consistent within the record; pass the same ``table`` to share them across a ``scope``. With
        ``scope="conversation"`` and a shared ``table``, records are read as successive turns."""
        try:
            ctx, data = self._consistently(table, policy, obj, scope == "conversation" and table is not None,
                                           lambda c: self._walk_record(c, obj))
        except Exception as e:
            if not fail_closed:
                raise
            raise QuarantineError(f"masking failed ({type(e).__name__})") from None   # messages can quote the input
        leaks = ctx.result(fail_closed)
        return {"id": record_id, "data": data, "entities": [e.public() for e in ctx.ents], "leak_suspects": leaks}

    @_scoped
    def mask_batch(self, records: list, *, policy: FieldPolicy | None = None, fail_closed: bool = False,
                   scope: str = "default") -> dict:
        """``mask_record`` over many records, where a doubtful one is set aside instead of failing the batch.
        ``quarantined`` entries carry the index, a reason and suspect types and counts, never values."""
        table = None
        if scope == "conversation":          # one tag per person and value across the whole batch
            table = EntityTable.for_config(self.cfg)
            table.known = []
            for r in records:
                try:
                    table.known += self.known_values(r, policy)
                except Exception:
                    if not fail_closed:
                        raise
        results, quarantined = [], []
        for i, r in enumerate(records):
            try:
                results.append(self.mask_record(r, str(i), table, policy=policy, fail_closed=fail_closed, scope=scope))
            except QuarantineError as e:
                quarantined.append({"index": i, "id": str(i), "reason": e.reason, "suspects": e.suspects})
        return {"results": results, "quarantined": quarantined}

    # -- conversations ----------------------------------------------------------
    def _split_numbers(self, texts: list[str | None], speakers: list, turn_of: list[int],
                       referenced: Callable[[int, Any], bool]) -> dict[int, list[Span]]:
        """Numbers one speaker gives in pieces ("98123" ... "45678"). ``texts`` are text blocks and ``turn_of`` the turn
        each belongs to. ``referenced(i, piece)`` says whether the digits are already masked as part of a reference. Returns extra
        spans per block."""
        runs = [[seg for r in find_runs(protect(t)) for seg in r.digit_segments()] if t else [] for t in texts]
        edge = lambda s: len(WORD_RE.findall(s.replace("’", " "))) <= 3     # "that’s" stays two words here
        lead = [r[0] if r and edge(t[:r[0].start]) else None for t, r in zip(texts, runs)]
        trail = [r[-1] if r and edge(t[r[-1].end:]) else None for t, r in zip(texts, runs)]
        chains: list[list] = []
        whole: set[tuple[int, int]] = set()         # links whose two halves are each a reference already
        echoes: dict[tuple[int, int], list] = {}    # another speaker reading a fragment back, between two pieces
        for who in dict.fromkeys(speakers):
            mine = [i for i, s in enumerate(speakers) if s == who and texts[i]]
            chain: list = []
            for i, j in zip(mine, mine[1:]):
                if trail[i] is None or lead[j] is None:
                    continue
                if referenced(i, trail[i]) and referenced(j, lead[j]):
                    halves = trail[i].decoded + lead[j].decoded
                    if not any(speakers[k] != who and turn_of[k] - turn_of[j] <= 2 and len(seg.decoded) >= 3 and seg.decoded in halves
                               and not referenced(k, seg) for k in range(i + 1, len(texts)) for seg in runs[k]):
                        whole.add((i, j))       # perhaps not one number, unless a piece before or after makes it one
                between = [(k, seg) for k in range(i + 1, j) for seg in runs[k]]
                between = [(k, seg) for k, seg in between if len(seg.decoded) >= 3]   # "5 more digits?" is a count
                if any(seg.decoded not in trail[i].decoded for _, seg in between):
                    continue
                echoes[i, j] = between
                if chain and chain[-1][0] == i and chain[-1][1].start == trail[i].start:
                    chain.append((j, lead[j]))
                else:
                    chain = [(i, trail[i]), (j, lead[j])]
                    chains.append(chain)
        out: dict[int, list[Span]] = {}
        for chain in chains:
            used: set[int] = set()
            for size in range(len(chain), 1, -1):
                for a in range(len(chain) - size + 1):
                    part = chain[a:a + size]
                    if used & set(range(a, a + size)):
                        continue
                    if all((x, y) in whole for (x, _), (y, _) in zip(part, part[1:])):
                        continue        # whole references only, and nothing of them read back
                    digits = "".join(seg.decoded for _, seg in part)
                    i, seg = part[0]
                    before = (texts[i - 1] + "\n" if i and texts[i - 1] else "") + texts[i][:seg.start]
                    hits = [h for h in PatternDetector().detect(before + digits)
                            if h.start <= len(before) and h.end >= len(before) + len(digits)
                            and h.type not in ("AGE", "DOB") and h.score >= self.cfg.min_conf(h.type)]
                    if not hits:
                        continue
                    best = max(hits, key=lambda h: (h.priority, h.score))
                    used |= set(range(a, a + size))
                    read_back = [e for (i0, _), (j0, _) in zip(part, part[1:]) for e in echoes.get((i0, j0), [])]
                    last, last_piece = part[-1]              # read back after the final piece
                    later: set[int] = set()              # up to two turns, however many blocks each has
                    for k in range(last + 1, len(texts)):
                        if turn_of[k] != turn_of[last]:
                            later.add(turn_of[k])
                            if speakers[k] == speakers[last] or len(later) > 2:
                                break
                        read_back += [(k, s) for s in runs[k] if len(s.decoded) >= 3 and
                                      (s.decoded in last_piece.decoded or (len(s.decoded) >= 4 and s.decoded in digits))]
                    for k, piece in part + read_back:
                        span = Span(piece.start, piece.end, best.type, best.score, "cross-turn",
                                    PRIORITY_PATTERN, {"value": digits})
                        if not any(span.overlaps(o) for o in out.get(k, [])):
                            out.setdefault(k, []).append(span)
        return out

    @_scoped
    def mask_conversation(self, turns: list[dict], *, policy: FieldPolicy | None = None, fail_closed: bool = False,
                          scope: str = "conversation") -> dict:
        """Mask the turns of one conversation together: a number split across turns is masked, and a person keeps
        one tag. A turn is a dict with ``speaker`` (or ``role``) and ``text`` (or ``content``)."""
        try:
            ctx, out = self._consistently(None, policy, turns, False,
                                          lambda c: self._mask_turns(c, turns, ("turns",), "turns", record=False))
        except Exception as e:
            if not fail_closed:
                raise
            raise QuarantineError(f"masking failed ({type(e).__name__})") from None
        leaks = ctx.result(fail_closed)
        return {"turns": out, "entities": [e.public() for e in ctx.ents], "leak_suspects": leaks}

    def mask_document(self, doc: Any, source: str = "", mode: str = "envelope") -> Any:
        records_in = doc if isinstance(doc, list) else [doc]
        shared = EntityTable.for_config(self.cfg) if self.cfg.scope == "file" else None
        recs = [self.mask_record(r, f"{i}", shared) for i, r in enumerate(records_in)]
        if mode == "masked":
            out = [r["data"] for r in recs]
            return out if isinstance(doc, list) else out[0]
        summary: dict[str, int] = {}
        leaks: dict[str, int] = {}
        for r in recs:
            for e in r["entities"]:
                if e["action"] == MASK:
                    summary[e["type"]] = summary.get(e["type"], 0) + 1
            for k, v in r["leak_suspects"].items():
                leaks[k] = leaks.get(k, 0) + v
        return {
            "source": source,
            "config": {"client": self.cfg.client, "version": self.cfg.version},
            "engine": {"version": __version__, "detectors": [getattr(d, "name", type(d).__name__) for d in self.detectors]},
            "records": recs,
            "summary": {"masked_by_type": summary, "leak_suspects": leaks, "records": len(recs)},
        }

    # -- files ------------------------------------------------------------------
    def mask_file(self, path: str | Path, out: str | Path | None = None, mode: str = "envelope") -> Any:
        p = Path(path)
        suffix = p.suffix.lower()
        raw = p.read_text(encoding="utf-8")
        if suffix == ".jsonl":
            doc = [json.loads(l) for l in raw.splitlines() if l.strip()]
        elif suffix == ".json":
            doc = json.loads(raw)
        elif suffix == ".csv":
            doc = list(csv.DictReader(io.StringIO(raw)))
        else:
            doc = raw
        if isinstance(doc, str):
            doc = {"text": doc}
        result = self.mask_document(doc, p.name, mode)
        if out:
            Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
