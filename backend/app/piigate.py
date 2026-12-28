# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The one way to make a `MaskedPayload`, which is what a connector's `normalize` takes: customer data is masked before
it becomes a Conversation. `mask_payload` takes any masker with piimask's `mask_record(obj)`, or a plain function of
the same shape, answering `{"data": ..., "leak_suspects": {category: count}}` (a list of suspects is counted, never
named). Without one, a regex fallback masks emails, PANs and numbers of nine
digits or more only: not names, addresses or spoken digits, so its payload says `fallback`.

No error raised here quotes the input.
"""
import copy
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping
from datetime import date
from typing import Any, NoReturn, Protocol, SupportsIndex, final

__all__ = ["MaskedPayload", "MaskingQuarantinedError", "RecordMasker", "mask_payload"]

_SEAL = object()
# the only category names an error may quote: a masker's own keys can be the values it found
_CATEGORIES = frozenset({"PERSON", "PHONE", "EMAIL", "PAN", "CARD", "SSN", "AADHAAR", "IBAN", "ADDRESS", "DOB",
                         "ACCOUNT", "PASSPORT", "GOV_ID", "IP", "LONG_NUMBER", "OTHER"})


class MaskingQuarantinedError(Exception):
    """The payload is not let through. The message is fixed text, leak categories and counts, never a value."""


@final
class MaskedPayload:
    __slots__ = ("_data", "_fallback", "_policy", "_suspect_count")

    def __init__(self, data: Any = None, policy: str = "default", suspect_count: int = 0, *, fallback: bool = False,
                 seal: object = None) -> None:
        if seal is not _SEAL:
            raise TypeError("MaskedPayload can only be created via mask_payload()")
        self._data = data
        self._policy = policy
        self._suspect_count = suspect_count
        self._fallback = fallback

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("MaskedPayload cannot be subclassed")

    def __reduce_ex__(self, protocol: SupportsIndex) -> NoReturn:
        raise TypeError("MaskedPayload cannot be pickled or copied")

    def __reduce__(self) -> NoReturn:
        raise TypeError("MaskedPayload cannot be pickled or copied")

    @property
    def data(self) -> Any:
        """A copy: changing it does not change what was sealed."""
        return copy.deepcopy(self._data)

    @property
    def fallback(self) -> bool:
        """Masked by the regex fallback only."""
        return self._fallback

    @property
    def policy(self) -> str:
        return self._policy

    @property
    def suspect_count(self) -> int:
        return self._suspect_count


class RecordMasker(Protocol):
    def mask_record(self, obj: Any) -> Mapping[str, Any]: ...


# Each pattern starts only at the start of a token, so a long blob is read once.
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)
_NUMBER = re.compile(
    r"(?P<keep>[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"  # a UUID
    r"|\d{4}-\d{2}-\d{2}(?:[T ]\d{2}(?::\d{2}){1,2}(?:\.\d+)?)?)"  # a date or date and time
    r"|(?<!\d)\+?\d(?:[ ().-]{0,2}\d){8,}"
)
_TIME_KEY = re.compile(r"(?i:time|timestamp|_at|_ms)$|[a-z]At$|^(?:start|end|ts)$")


class _RegexMasker:
    def mask_record(self, obj: Any) -> dict[str, Any]:
        return {"data": self._walk(obj, ""), "leak_suspects": {}}

    def _text(self, text: str) -> str:
        text = _PAN.sub("<PAN>", _EMAIL.sub("<EMAIL>", text))
        return _NUMBER.sub(lambda m: m["keep"] or "<NUMBER>", text)

    def _walk(self, value: Any, key: str) -> Any:
        if isinstance(value, str):
            return self._text(value)
        if isinstance(value, bytes):
            return self._text(value.decode("utf-8"))
        if isinstance(value, Mapping):
            return {self._text(str(k)): self._walk(v, str(k)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._walk(v, key) for v in value]
        if isinstance(value, int) and not isinstance(value, bool):
            return "<NUMBER>" if abs(value) >= 10**8 and not _TIME_KEY.search(key) else value
        if isinstance(value, float):
            large = math.isfinite(value) and abs(value) >= 10**8
            return "<NUMBER>" if large and not _TIME_KEY.search(key) else value
        if value is None or isinstance(value, (bool, date)):
            return value
        raise TypeError("unsupported value type")


def _parsed(text: str) -> Any:
    """The JSON object or array `text` is, else None."""
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, (dict, list)) else None


def _apply(raw: Any, mask: Callable[[Any], Mapping[str, Any]]) -> tuple[Any, Counter[Any]]:
    """The masked data and the leak suspects. JSON text is masked parsed, one record at a time for JSONL, so the masker
    sees each field's name; it comes back as text."""
    suspects: Counter[Any] = Counter()

    def one(obj: Any) -> Any:
        result = mask(obj)
        found = result["leak_suspects"]  # an answer without a report is a failure, not a clean one
        # a list may hold the suspect values themselves, so it is only counted
        for name, count in (found if isinstance(found, Mapping) else {"OTHER": len(found)}).items():
            if not count >= 0:
                raise ValueError("negative suspect count")
            if count:
                suspects[name] += count
        return result["data"]

    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig")
    if isinstance(raw, str):
        if (document := _parsed(raw)) is not None:
            return json.dumps(one(document), ensure_ascii=False), suspects
        # split on "\n" only: a JSON string may hold U+2028, which splitlines() would cut
        records = [_parsed(line) for line in raw.split("\n") if line.strip()]
        if records and all(r is not None for r in records):
            return "\n".join(json.dumps(one(r), ensure_ascii=False) for r in records), suspects
    return one(raw), suspects


def mask_payload(raw: dict[Any, Any] | list[Any] | str | bytes, *, masker: RecordMasker | Callable[[Any], Mapping[str, Any]] | None = None,
                 fail_closed: bool = True, policy: str = "default") -> MaskedPayload:
    """Mask `raw`. A masker that raises always quarantines, since there is no masked data to pass on; `fail_closed`
    decides whether leak suspects do too."""
    if not isinstance(raw, (dict, list, str, bytes)):
        raise TypeError(f"mask_payload takes a dict, list, str or bytes, not {type(raw).__name__}")
    given = _RegexMasker() if masker is None else masker
    mask = given if callable(given) else given.mask_record
    try:
        data, suspects = _apply(raw, mask)
        total = sum(suspects.values())
        data = copy.deepcopy(data)
    except Exception as exc:
        failure = type(exc).__name__
    else:
        if fail_closed and suspects:
            names = sorted({k if k in _CATEGORIES else "OTHER" for k in suspects})
            raise MaskingQuarantinedError(f"masking left {total} leak suspect(s): {', '.join(names)}")
        return MaskedPayload(data, policy, total, fallback=masker is None, seal=_SEAL)
    # outside the except block, so the masker's own error (which may quote the input) is not attached
    raise MaskingQuarantinedError(f"masking failed ({failure})")
