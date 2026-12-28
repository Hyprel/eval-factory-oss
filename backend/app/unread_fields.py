# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Which fields of a provider payload its parser does not read.

The format's parser runs on a copy of the parsed JSON whose dicts and lists record every key read. A key nobody read,
whose value does not reach the parser's output either, is a field the parser missed: a provider added it, or renamed
one. `warn` logs the new paths once per process, never values. See docs/backend/app/raw_payloads.md.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Iterator

from .connectors import registry
from .connectors.base import ConnectorPlugin

log = logging.getLogger(__name__)

MAX_NAMED = 30
_named: set[tuple[str, str]] = set()


class _Seen:
    def __init__(self) -> None:
        self.read: set[str] = set()


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


class _Dict(dict):
    def __init__(self, source: dict[Any, Any], path: str, seen: _Seen):
        super().__init__()
        self.path, self.seen = path, seen
        for k, v in source.items():
            dict.__setitem__(self, k, _wrap(v, _join(path, str(k)), seen))

    def _read(self, key: Any) -> None:
        self.seen.read.add(_join(self.path, str(key)))

    def _read_all(self) -> None:
        for key in dict.keys(self):
            self._read(key)

    def __getitem__(self, key: Any) -> Any:
        self._read(key)
        return dict.__getitem__(self, key)

    def get(self, key: Any, default: Any = None) -> Any:
        self._read(key)
        return dict.get(self, key, default)

    def __contains__(self, key: object) -> bool:
        self._read(key)
        return dict.__contains__(self, key)

    def pop(self, key: Any, *default: Any) -> Any:
        self._read(key)
        return dict.pop(self, key, *default)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        self._read(key)
        return dict.setdefault(self, key, default)

    def __iter__(self) -> Iterator[Any]:
        self._read_all()
        return dict.__iter__(self)

    def keys(self) -> Any:
        self._read_all()
        return dict.keys(self)

    def values(self) -> Any:
        self._read_all()
        return dict.values(self)

    def items(self) -> Any:
        self._read_all()
        return dict.items(self)


class _List(list):
    def __init__(self, source: list[Any], path: str, seen: _Seen):
        super().__init__(_wrap(v, path + "[]", seen) for v in source)
        self.path = path


def _wrap(value: Any, path: str, seen: _Seen) -> Any:
    if isinstance(value, dict):
        return _Dict(value, path, seen)
    if isinstance(value, list):
        return _List(value, path, seen)
    return value


def _paths(value: Any, path: str = "") -> Iterator[str]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield _join(path, str(k))
            yield from _paths(v, _join(path, str(k)))
    elif isinstance(value, list):
        for v in value:
            yield from _paths(v, path + "[]")


def _reached(value: Any, seen: _Seen, done: set[int]) -> None:
    """Everything the parser put into its output as it was (a dict stored whole) counts as read, with what is inside it."""
    if id(value) in done:
        return
    if isinstance(value, _Dict):
        done.add(id(value))
        for k, v in dict.items(value):
            seen.read.add(_join(value.path, str(k)))
            _reached(v, seen, done)
    elif isinstance(value, _List):
        done.add(id(value))
        for v in list.__iter__(value):
            _reached(v, seen, done)
    elif isinstance(value, dict):
        done.add(id(value))
        for v in dict.values(value):
            _reached(v, seen, done)
    elif isinstance(value, (list, tuple, set)):
        done.add(id(value))
        for v in value:
            _reached(v, seen, done)


def _parent(path: str) -> str:
    return path.rpartition(".")[0].removesuffix("[]")


def unread(format: str, data: dict[str, Any]) -> list[str]:
    """The top-most paths of `data` the format's parser does not read; list items are `[]`. Raises what the parser raises."""
    entry = registry.get(format)
    if entry is None:
        return []
    seen = _Seen()
    out = entry.inspect(_Dict(data, "", seen))
    if out is None:
        return []
    _reached(out, seen, set())
    gone = {p for p in _paths(data) if p not in seen.read}
    return sorted(p for p in gone if _parent(p) not in gone)


def warn(format: str, body: bytes) -> None:
    """One warning naming the paths of this body not named before in this process. Never raises."""
    entry = registry.get(format)
    if entry is None or type(entry).inspect is ConnectorPlugin.inspect:  # nothing to compare with: do not read a large body for it
        return
    try:
        try:
            data = json.loads(body)
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        try:
            paths = unread(format, data)
        except Exception as exc:  # noqa: BLE001 - the route's own parse reports a payload it cannot read
            log.info("could not check a %s payload for unread fields: %s", format, type(exc).__name__)
            return
        new = [p for p in paths if (format, p) not in _named]
        _named.update((format, p) for p in new)
        if new:
            more = f" (and {len(new) - MAX_NAMED} more)" if len(new) > MAX_NAMED else ""
            log.warning("a %s payload has fields the parser does not read: %s%s", format, ", ".join(new[:MAX_NAMED]), more)
    except Exception:  # noqa: BLE001 - the check never costs the request
        log.exception("unread fields check failed")
