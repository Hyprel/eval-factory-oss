"""Client configuration: the single source of truth shared by CLI, engine and UI."""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .detectors.custom import VALUE_SHAPES, compile_safe
from .types import KEEP, MASK, TYPES

DEFAULT_KEY_HINTS = {
    "phone": "PHONE", "mobile": "PHONE", "msisdn": "PHONE", "email": "EMAIL", "mail": "EMAIL",
    "aadhaar": "AADHAAR", "aadhar": "AADHAAR", "pan": "PAN", "dob": "DOB", "birth": "DOB",
    "name": "PERSON", "fullname": "PERSON", "address": "ADDRESS", "pincode": "PINCODE", "zip": "PINCODE",
    "account": "BANK_ACCOUNT", "ifsc": "IFSC", "passport": "PASSPORT", "upi": "UPI", "card": "CARD",
}
HINT_EXCLUDE = {"file", "filename", "product", "plan", "company", "org", "organisation", "organization", "insurer",
                "bank", "type", "status", "role", "model", "tool", "agent_type", "event", "channel", "city"}

LANGUAGES = {"en", "hinglish", "hi"}   # English, romanised Hindi, Devanagari Hindi
DETECTOR_KINDS = {"patterns", "cue_names", "lexicon", "address", "rules", "spacy", "hf", "gliner", "agnost"}

_TYPE_NAME = re.compile(r"[A-Z][A-Z0-9_]{1,31}")
_PATTERN_KEYS = {"name", "type", "pattern", "confidence", "flags"}
_RULE_KEYS = {"name", "type", "cues", "value_shape", "pattern", "max_gap_chars", "confidence"}


class ConfigError(ValueError):
    pass


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _strings(v) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


@dataclass
class TypeRule:
    action: str = MASK
    min_confidence: float | None = None


@dataclass
class Config:
    client: str = "default"
    version: int = 1
    types: dict[str, TypeRule] = field(default_factory=dict)
    default_min_confidence: float = 0.5
    detectors: list[dict] = field(default_factory=lambda: [{"kind": "rules"}])
    allowlist_terms: list[str] = field(default_factory=list)
    use_default_allowlist: bool = True
    tag_format: str = "[{type}_{n}]"
    scope: str = "record"                     # record | file
    link_person_mentions: bool = True
    key_hints: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_KEY_HINTS))
    skip_keys: list[str] = field(default_factory=list)
    only_keys: list[str] = field(default_factory=list)   # if set, scan only these keys
    languages: list[str] = field(default_factory=lambda: ["en", "hinglish", "hi"])
    tag_style: str = "numbered"               # numbered: [PERSON_1] per record/file | stable: [PERSON_3fa9c2b7d1] same value, same tag, in every file
    common_words: list[str] = field(default_factory=list)   # extra Hindi/Hinglish words the name guard must never treat as names
    custom_patterns: list[dict] = field(default_factory=list)   # {name, type, pattern, confidence, flags}
    context_rules: list[dict] = field(default_factory=list)     # {name, type, cues, value_shape, pattern, max_gap_chars, confidence}

    def __post_init__(self):
        for name, t in TYPES.items():
            self.types.setdefault(name, TypeRule(action=t.default_action))
        self.validate()

    # -- helpers ------------------------------------------------------------
    def action(self, type_: str) -> str:
        r = self.types.get(type_)
        return r.action if r else MASK

    def custom_types(self) -> set[str]:
        """Types declared by custom patterns, context rules or key hints that are not built in."""
        named = [r.get("type") for r in [*self.custom_patterns, *self.context_rules] if isinstance(r, dict)]
        return {t for t in [*named, *self.key_hints.values()]
                if isinstance(t, str) and t not in TYPES and _TYPE_NAME.fullmatch(t)}

    def min_conf(self, type_: str) -> float:
        r = self.types.get(type_)
        return r.min_confidence if r and r.min_confidence is not None else self.default_min_confidence

    def _validate_rules(self, key: str, rules, allowed: set[str], required: tuple[str, ...]):
        if not isinstance(rules, list):
            raise ConfigError(f"{key} must be a list")
        for i, r in enumerate(rules):
            where = f"{key}[{i}]"
            if not isinstance(r, dict) or set(r) - allowed or any(k not in r for k in required):
                raise ConfigError(f"{where}: needs {', '.join(required)}; allowed keys are {', '.join(sorted(allowed))}")
            if not isinstance(r["name"], str) or not r["name"]:
                raise ConfigError(f"{where}: name must be a non-empty string")
            if not isinstance(r["type"], str) or not _TYPE_NAME.fullmatch(r["type"]):
                raise ConfigError(f"{where}: type must match {_TYPE_NAME.pattern}")
            conf = r.get("confidence", 0.9)
            if not _number(conf) or not 0 <= conf <= 1:
                raise ConfigError(f"{where}: confidence must be within 0..1")

    def _validate_fields(self):
        for key in ("skip_keys", "only_keys", "common_words", "languages", "allowlist_terms"):
            if not _strings(getattr(self, key)):
                raise ConfigError(f"{key} must be a list of strings")
        for key in ("client", "scope", "tag_style", "tag_format"):
            if not isinstance(getattr(self, key), str):
                raise ConfigError(f"{key} must be a string")
        for key in ("link_person_mentions", "use_default_allowlist"):
            if not isinstance(getattr(self, key), bool):
                raise ConfigError(f"{key} must be true or false")
        if not _number(self.default_min_confidence) or not 0 <= self.default_min_confidence <= 1:
            raise ConfigError("default_min_confidence must be within 0..1")
        if not isinstance(self.key_hints, dict) or not all(isinstance(x, str) for kv in self.key_hints.items() for x in kv):
            raise ConfigError("key_hints must map field names to PII types")
        if not isinstance(self.detectors, list) or not all(
                isinstance(d, dict) and isinstance(d.get("kind"), str) for d in self.detectors):
            raise ConfigError("detectors must be a list of objects with a kind")

    def validate(self):
        self._validate_fields()
        self._validate_rules("custom_patterns", self.custom_patterns, _PATTERN_KEYS, ("name", "type", "pattern"))
        self._validate_rules("context_rules", self.context_rules, _RULE_KEYS, ("name", "type", "cues", "value_shape"))
        for i, p in enumerate(self.custom_patterns):
            try:
                compile_safe(p["pattern"], p.get("flags", ""))
            except ValueError as e:
                raise ConfigError(f"custom_patterns[{i}]: {e}") from None
        for i, r in enumerate(self.context_rules):
            where = f"context_rules[{i}]"
            cues, gap = r["cues"], r.get("max_gap_chars", 80)
            if not isinstance(cues, list) or not cues or not all(isinstance(c, str) and c.strip() for c in cues):
                raise ConfigError(f"{where}: cues must be a non-empty list of phrases")
            if not isinstance(gap, int) or isinstance(gap, bool) or gap < 0:
                raise ConfigError(f"{where}: max_gap_chars must be a non-negative integer")
            if r["value_shape"] == "custom":
                try:
                    compile_safe(r.get("pattern"))
                except ValueError as e:
                    raise ConfigError(f"{where}: {e}") from None
            elif not isinstance(r["value_shape"], str) or r["value_shape"] not in VALUE_SHAPES:
                raise ConfigError(f"{where}: value_shape must be digits, alphanumeric or custom")
        declared = self.custom_types()
        for name, r in self.types.items():
            if name not in TYPES and name not in declared:
                raise ConfigError(f"unknown PII type {name!r}; known: {', '.join(TYPES)}")
            if r.action not in (MASK, KEEP):
                raise ConfigError(f"type {name}: action must be 'mask' or 'keep', got {r.action!r}")
            if r.min_confidence is not None and (not _number(r.min_confidence) or not 0 <= r.min_confidence <= 1):
                raise ConfigError(f"type {name}: min_confidence must be within 0..1")
        for d in self.detectors:
            if d.get("kind") not in DETECTOR_KINDS:
                raise ConfigError(f"unknown detector kind {d.get('kind')!r}; known: {sorted(DETECTOR_KINDS)}")
        bad = set(self.languages) - LANGUAGES
        if bad or not self.languages:
            raise ConfigError(f"languages must be a non-empty subset of {sorted(LANGUAGES)}, got {self.languages}")
        if self.scope not in ("record", "file"):
            raise ConfigError("scope must be 'record' or 'file'")
        if self.tag_style not in ("numbered", "stable"):
            raise ConfigError("tag_style must be 'numbered' or 'stable'")
        if "{type}" not in self.tag_format:
            raise ConfigError("tag_format must contain {type}")
        for k, t in self.key_hints.items():
            if t not in TYPES and not (isinstance(t, str) and _TYPE_NAME.fullmatch(t)):
                raise ConfigError(f"key_hints[{k!r}]: unknown PII type {t!r}")

    # -- (de)serialisation --------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        d = copy.deepcopy(d or {})
        if not isinstance(d, dict):
            raise ConfigError("config must be an object")
        raw_types = d.pop("types", None)
        raw_types = {} if raw_types is None else raw_types
        if not isinstance(raw_types, dict):
            raise ConfigError("types must be an object")
        types = {}
        for name, r in raw_types.items():
            if isinstance(r, str):
                r = {"action": r}
            if not isinstance(name, str) or not isinstance(r, dict):
                raise ConfigError("types must map a PII type to an action or an object")
            types[name] = TypeRule(action=r.get("action", MASK), min_confidence=r.get("min_confidence"))
        allow = d.pop("allowlist", None) or {}
        if not isinstance(allow, dict) or not all(_strings(allow.get(k, [])) for k in ("terms", "organisations")):
            raise ConfigError("allowlist must be an object holding lists of strings")
        terms = allow.get("terms", []) + allow.get("organisations", [])
        use_default = allow.get("use_default_orgs", True)
        known = {"client", "version", "default_min_confidence", "detectors", "tag_format", "scope",
                 "link_person_mentions", "key_hints", "skip_keys", "only_keys", "languages", "tag_style", "common_words",
                 "custom_patterns", "context_rules"}
        extra = set(d) - known
        if extra:
            raise ConfigError(f"unknown config keys: {sorted(map(str, extra))}")
        if "key_hints" in d:          # added to the defaults, so declaring one hint does not switch the others off
            if not isinstance(d["key_hints"], dict):
                raise ConfigError("key_hints must map field names to PII types")
            d["key_hints"] = {**DEFAULT_KEY_HINTS, **d["key_hints"]}
        return cls(types=types, allowlist_terms=terms, use_default_allowlist=use_default, **d)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        data = json.loads(raw) if p.suffix == ".json" else yaml.safe_load(raw)
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        return {
            "client": self.client, "version": self.version,
            "default_min_confidence": self.default_min_confidence,
            "detectors": copy.deepcopy(self.detectors),
            "types": {n: ({"action": r.action} | ({"min_confidence": r.min_confidence} if r.min_confidence is not None else {}))
                      for n, r in self.types.items()},
            "allowlist": {"terms": list(self.allowlist_terms), "use_default_orgs": self.use_default_allowlist},
            "tag_format": self.tag_format, "scope": self.scope, "link_person_mentions": self.link_person_mentions,
            "key_hints": dict(self.key_hints), "skip_keys": list(self.skip_keys), "only_keys": list(self.only_keys), "languages": list(self.languages),
            "tag_style": self.tag_style, "common_words": list(self.common_words),
            "custom_patterns": copy.deepcopy(self.custom_patterns), "context_rules": copy.deepcopy(self.context_rules),
        }

    def save(self, path: str | Path):
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")

    def copy_with(self, **type_actions) -> "Config":
        c = Config.from_dict(self.to_dict())
        for t, a in type_actions.items():
            c.types[t].action = a
        c.validate()
        return c
