"""Field-aware masking policy for structured records and OTLP traces.

A policy maps field names (flat JSON keys, dotted path suffixes, or OTLP attribute keys) to an action.
Names that are not listed are scanned.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .validators import luhn_valid

ACTIONS = ("pass", "pseudonymise", "mask_value", "parse_json", "scan", "drop")


class QuarantineError(Exception):
    """Fail-closed masking refused to return a record. Carries types and counts only, never values."""

    def __init__(self, reason: str, suspects: list[dict] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.suspects = list(suspects or [])


# "pass" fields. A value is only left alone when it has the field's format.
ID_FIELDS = {"trace_id": 32, "traceid": 32, "span_id": 16, "spanid": 16, "parent_span_id": 16, "parentspanid": 16}
NUMBER_FIELDS = {  # nanosecond timestamps are 0 or 16-20 digits; token counts never reach phone-number length
    "starttimeunixnano": r"\d{1,6}|\d{16,20}", "endtimeunixnano": r"\d{1,6}|\d{16,20}", "timeunixnano": r"\d{1,6}|\d{16,20}",
    "observedtimeunixnano": r"\d{1,6}|\d{16,20}",
    "gen_ai.usage.input_tokens": r"\d{1,9}", "gen_ai.usage.output_tokens": r"\d{1,9}", "tokens_in": r"\d{1,9}", "tokens_out": r"\d{1,9}",
}
_ENUM_FIELDS = {
    "status.code": r"\d{1,3}|STATUS_CODE_[A-Z]+|OK|ERROR|UNSET",
    "kind": r"\d{1,2}|SPAN_KIND_[A-Z]+|(?i:internal|server|client|producer|consumer|unspecified)",
}
_IDENTIFIER_FIELDS = ("gen_ai.request.model", "gen_ai.response.model", "gen_ai.system", "gen_ai.operation.name", "tool.name",
                      "service.name", "service.version")

# a model release date (20250514, 2025-04-14) standing on its own, not inside a longer digit run
_RELEASE_DATE = re.compile(r"(?<!\d)(?:19|20)\d\d([-._]?)(?:0[1-9]|1[0-2])\1(?:0[1-9]|[12]\d|3[01])(?!\d)")

PSEUDONYM_FIELDS = {"session.id": "SESSION", "gen_ai.conversation.id": "SESSION", "user.id": "USER", "caller_number": "PHONE"}
MASK_FIELDS = {
    "customer.name": "PERSON", "customer_name": "PERSON", "name": "PERSON", "full_name": "PERSON", "email": "EMAIL",
    "phone": "PHONE", "phone_number": "PHONE", "mobile": "PHONE", "caller_id": "PHONE", "account_number": "BANK_ACCOUNT",
    "pan": "PAN", "aadhaar": "AADHAAR", "card_number": "CARD", "ssn": "SECRET", "address": "ADDRESS", "dob": "DOB",
    # "pin_code"/"pincode" are postal codes and a bare "code" is an HTTP, country or error code: neither is listed
    **dict.fromkeys(("otp", "cvv", "cvc", "pin", "mpin", "tpin", "upi_pin", "password", "passwd", "passcode",
                     "verification_code", "auth_code", "security_code", "secret"), "SECRET"),
}
_JSON_FIELDS = ("gen_ai.prompt", "gen_ai.completion", "input.value", "output.value", "tool.arguments", "tool.result")


def format_ok(name: str, value) -> bool:
    """Does ``value`` have the format of the "pass" field ``name``? A 16-digit Luhn number is a card, never an id."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    s = str(value)
    if len(s) == 16 and s.isdigit() and luhn_valid(s):
        return False
    if name in ID_FIELDS:
        return bool(re.fullmatch(r"[0-9a-fA-F]{%d}" % ID_FIELDS[name], s))
    rx = NUMBER_FIELDS.get(name) or _ENUM_FIELDS.get(name)
    if rx:
        return bool(re.fullmatch(rx, s))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/+\-]{0,127}", s):
        return False
    # release dates are cut out first, joining the digits around them; a chain of 8+ digits could be a phone or account number
    return all(len(re.sub(r"\D", "", chain)) < 8
               for chain in re.findall(r"\d(?:[\d._\-]*\d)?", _RELEASE_DATE.sub("", s)))


@dataclass(frozen=True)
class FieldPolicy:
    rules: dict[str, str] = field(default_factory=dict)   # field name or dotted path suffix -> action
    otlp_names: bool = False      # the ``name`` of an OTLP span or event is an operation name: scan it, do not replace it

    def __post_init__(self):
        rules = {k.lower(): v for k, v in self.rules.items()}
        bad = set(rules.values()) - set(ACTIONS)
        if bad:
            raise ValueError(f"unknown policy action(s) {sorted(bad)}; known: {', '.join(ACTIONS)}")
        object.__setattr__(self, "rules", rules)

    @classmethod
    def default(cls) -> "FieldPolicy":
        rules = dict.fromkeys([*ID_FIELDS, *NUMBER_FIELDS, *_ENUM_FIELDS, *_IDENTIFIER_FIELDS], "pass")
        rules |= dict.fromkeys(PSEUDONYM_FIELDS, "pseudonymise")
        rules |= dict.fromkeys(MASK_FIELDS, "mask_value")
        rules |= dict.fromkeys(_JSON_FIELDS, "parse_json")
        return cls(rules)

    @classmethod
    def otlp(cls) -> "FieldPolicy":
        rules = cls.default().rules | {"scope.name": "pass", "scope.version": "pass"}
        return cls(rules, otlp_names=True)

    def match(self, names: tuple[str, ...]) -> tuple[str, str]:
        """(rule name, action) for a field reached through the keys ``names``; the longest dotted suffix wins."""
        for i in range(max(0, len(names) - 4), len(names)):
            n = ".".join(names[i:]).lower()
            if n in self.rules:
                return n, self.rules[n]
        if names:           # a secret keeps its meaning under a dotted attribute name: "user.password", "x.otp"
            tail = names[-1].lower().rsplit(".", 1)[-1]
            if MASK_FIELDS.get(tail) == "SECRET" and self.rules.get(tail) == "mask_value":
                return tail, "mask_value"
        return (names[-1].lower() if names else ""), "scan"
