# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Takes secrets and personal data out of an agent's source code before a model reads it, and names the files that hold
secrets, which are never read at all.

Line numbers are what a citation points at, so a redaction never adds or removes a line: what spans several lines becomes
the marker on each of them.
"""
from __future__ import annotations

import re
from dataclasses import replace
from pathlib import PurePosixPath

from .types import RepoSnapshot

SECRET = "[REDACTED]"
EMAIL = "[EMAIL]"
PHONE = "[PHONE]"
SSN = "[SSN]"
CARD = "[CARD]"

_SECRET_NAMES = frozenset({"secrets.yaml", "secrets.yml", "secrets.json", "secrets.toml", "service-account.json", "credentials",
                           "credentials.json", ".htpasswd", ".npmrc", ".netrc", ".pypirc"})
# copies of state, variables and per-stage secrets: terraform.tfstate.backup, prod.tfvars.json, secrets.prod.yaml
_SECRET_PATTERN = re.compile(r".*\.tfstate\..*|.*\.tfvars\.json|secrets\..*\.(?:yaml|yml|json|toml)")
_SECRET_STARTS = (".env", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519")
_SECRET_ENDINGS = (".env", ".tfvars", ".tfstate", ".pem", ".key", ".p12", ".pfx", ".ppk", ".jks", ".keystore", ".der", ".crt", ".cer")
# files where an unquoted value is data, never a reference to another variable
_CONFIG_ENDINGS = (".yaml", ".yml", ".ini", ".cfg", ".conf", ".toml", ".properties", ".envrc", ".sh", ".dockerfile")


def secret_file(name: str) -> bool:
    """Whether a file of this name holds keys or secrets, whichever repository it is in."""
    low = name.casefold()
    return low in _SECRET_NAMES or low.startswith(_SECRET_STARTS) or low.endswith(_SECRET_ENDINGS) or bool(_SECRET_PATTERN.fullmatch(low))

_WHOLE: list[tuple[str, re.Pattern[str]]] = [(marker, re.compile(pattern)) for marker, pattern in [
    # private keys, also one cut off before its END line
    (SECRET, r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|\Z)"),
    (SECRET, r"\b(?:sk|rk|pk)-(?:ant-|proj-|svcacct-|or-v1-)?[A-Za-z0-9_-]{16,}"),  # OpenAI, Anthropic, OpenRouter
    (SECRET, r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"),  # Stripe
    (SECRET, r"\bwhsec_[A-Za-z0-9]{16,}"),
    (SECRET, r"\b(?:gh[pousr]_[A-Za-z0-9_.-]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    (SECRET, r"\bglpat-[A-Za-z0-9_-]{16,}"),
    (SECRET, r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),  # AWS access key id
    (SECRET, r"\bAIza[0-9A-Za-z_-]{30,}"),  # Google
    (SECRET, r"\bya29\.[0-9A-Za-z_-]{20,}"),
    (SECRET, r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),  # Slack
    (SECRET, r"https://hooks\.slack\.com/services/[A-Za-z0-9/_-]+"),
    (SECRET, r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"),  # SendGrid
    (SECRET, r"\b(?:AC|SK)[0-9a-f]{32}\b"),  # Twilio
    (SECRET, r"\b(?:gsk|hf|npm|xai)_[A-Za-z0-9]{20,}"),
    (SECRET, r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),  # JWT
]]

# `name = value` where only the value goes, so that the code around it still reads. Every repetition here and below is
# bounded: a minified or generated file must not take minutes
_VALUE_AFTER: list[re.Pattern[str]] = [re.compile(pattern, re.I) for pattern in [
    r"(\bbearer[ \t]{1,4})(?!\[)(?=[A-Za-z0-9._~+/-]{0,200}[0-9])[A-Za-z0-9._~+/-]{12,}=*",
    r"(\bauthorization[\"']?[ \t]{0,4}[:=][ \t]{0,4}[\"']?(?:basic|token|apikey)[ \t]{1,4})[A-Za-z0-9._~+/=-]{8,}",
    r"(\b[a-z][a-z0-9+.-]{0,30}://[^\s/:@\"'`]{0,200}:)[^\s/@\"'`]{1,200}(?=@)",  # the password of a connection string
    r"(\b(?:AccountKey|SharedAccessKey|Password|Pwd)=)[^;\"'\s]{6,200}(?=;)",
]]

_NAME = r"(?:password|passwd|pwd|secret|token|api[_-]?key|apikey|access[_-]?key|private[_-]?key|client[_-]?secret|auth[_-]?key|credential|passphrase|(?<![a-z])pass(?![a-z])|(?-i:(?<=[a-z])Pass(?![a-z])))"
# a quoted value given to (or compared with) a name that says it is a secret; a string over several lines too, with a
# prefix such as b or rf, or in brackets
_QUOTED = re.compile(rf"""(?is)({_NAME}[\w.-]{{0,40}}["'\]]{{0,2}}\s{{0,20}}(?::[ \t]{{0,4}}[\w\[\]| ]{{1,40}}?=|[=!]==?|=>|[:=])\s{{0,20}}(?:\(\s{{0,20}})?(?:[rbfu]{{1,2}})?)("{{3}}|'{{3}}|["'`])(?!\[REDACTED\])((?:(?!\2)[\s\S]){{6,4000}}?)(\2)""")
# the fallback given when a secret is read from the environment or a settings helper
_ENV_NAME = rf"""["'][\w.-]{{0,60}}?{_NAME}[\w.-]{{0,60}}["']"""
_DEFAULT = re.compile(rf"""(?isx)((?:
    \b(?:getenv|environ\.get)\(\s{{0,20}}{_ENV_NAME}\s{{0,20}},\s{{0,20}}(?:default\s{{0,4}}=\s{{0,4}})?
  | \bconfig\(\s{{0,20}}{_ENV_NAME}\s{{0,20}},\s{{0,20}}(?:\w{{1,20}}\s{{0,4}}=\s{{0,4}}[\w.]{{1,40}}\s{{0,4}},\s{{0,20}}){{0,3}}default\s{{0,4}}=\s{{0,4}}
  | (?:\b(?:getenv|environ\.get)\(\s{{0,20}}{_ENV_NAME}\s{{0,20}}\)
     | \benviron\[\s{{0,20}}{_ENV_NAME}\s{{0,20}}\]
     | \bprocess\.env(?:\.\w{{0,60}}?{_NAME}\w{{0,60}}|\[\s{{0,20}}{_ENV_NAME}\s{{0,20}}\]))
    \s{{0,20}}(?:\|\||\?\?|\bor\b)\s{{0,20}}
  )(?:[rbfu]{{1,2}})?)("{{3}}|'{{3}}|["'`])(?!\[REDACTED\])((?:(?!\2)[\s\S]){{1,4000}}?)(\2)""")


def _bare_pattern(also_excluded: str) -> re.Pattern[str]:
    """An unquoted value, as in YAML, ini, an env file or a shell script. It may hold `=` but not start with it, which
    would be a comparison."""
    excluded = rf"""\s"'`#(){{}}\[\]<>{also_excluded}"""
    return re.compile(rf"""(?im)^([ \t]{{0,40}}(?:-[ \t]{{1,4}})?(?:(?:export|env|arg)[ \t]{{1,4}})?[\w.-]{{0,60}}?{_NAME}[\w.-]{{0,40}}[ \t]{{0,8}}[:=][ \t]{{0,8}})((?!=)[^{excluded}]{{4,200}})(?=[ \t\r]{{0,8}}(?:#.*)?$)""")


# in code a `,` or `;` ends a value; in a config file it is part of it
_BARE, _BARE_CONFIG = _bare_pattern(",;"), _bare_pattern("")
# what such a value holds when it is no secret: nothing, a number, a variable or an address without a password
_NO_SECRET = re.compile(r"(?i:none|null|nil|true|false|undefined)|[\d._-]+|\$\w+|https?://[^@]+")
# and in code, also a type or the name of another variable
_REFERENCE = re.compile(r"[A-Za-z_]+(?:\.[A-Za-z_]+)*")

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@(?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24}\b")
_SSN = re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])")
_PHONE = re.compile(r"(?<![\w.+-])(?:\+\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d{2,5}(?:[ .-]?\d{2,5}){1,3}|(?:\(\d{3}\)[ .-]?|\d{3}[.-])\d{3}[.-]\d{4})(?![\w-])")
_CARD = re.compile(r"(?<![\w.-])(?:\d[ -]?){12,18}\d(?![\w.-])")


def _spread(marker: str, found: str) -> str:
    """The marker on every line `found` covered."""
    return "\n".join([marker] * (found.count("\n") + 1))


def _luhn(digits: str) -> bool:
    total = sum(sum(divmod(int(d) * (2 if i % 2 else 1), 10)) for i, d in enumerate(reversed(digits)))
    return total % 10 == 0


def _card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group())
    return CARD if digits[0] in "23456" and _luhn(digits) else match.group()


def redact(text: str, path: str = "") -> str:
    """`text`, the file at `path`, without its secrets and personal data, on the same lines."""
    file = PurePosixPath(path)
    name = file.name.casefold()
    config = file.suffix.casefold() in _CONFIG_ENDINGS or name == "dockerfile" or name.startswith("dockerfile.")

    def bare(match: re.Match[str]) -> str:
        value = match.group(2)
        kept = _NO_SECRET.fullmatch(value) or (not config and _REFERENCE.fullmatch(value))
        return match.group() if kept else match.group(1) + SECRET

    for marker, pattern in _WHOLE:
        text = pattern.sub(lambda m, marker=marker: _spread(marker, m.group()), text)
    for pattern in _VALUE_AFTER:
        text = pattern.sub(lambda m: m.group(1) + SECRET, text)
    for pattern in (_DEFAULT, _QUOTED):
        text = pattern.sub(lambda m: m.group(1) + m.group(2) + _spread(SECRET, m.group(3)) + m.group(4), text)
    text = (_BARE_CONFIG if config else _BARE).sub(bare, text)
    text = _EMAIL.sub(EMAIL, text)
    text = _SSN.sub(SSN, text)
    text = _PHONE.sub(PHONE, text)
    return _CARD.sub(_card, text)


def redact_snapshot(snapshot: RepoSnapshot) -> RepoSnapshot:
    return replace(snapshot, files=tuple(replace(f, content=redact(f.content, f.path)) for f in snapshot.files))
