# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Load the connector files of a folder (contract §7.1). One that cannot be used is listed with why, and stops no other."""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import re
import sys
import traceback
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .sdk import PullConnector, readable

_NAME = re.compile(r"[a-z][a-z0-9_]{0,29}")
# `call_logs.source` of what is pushed to us, and the plugin that parses a pulled conversation
RESERVED = frozenset({"api", "vapi", "elevenlabs", "bolna", "koreai", "sarvam", "otel", "retell", "observe", "seed", "canonical"})


# What HypRel ships beside the SDK; every other connector is the deployment's own.
SHIPPED = frozenset({"genesys_cloud", "turn_pairs"})
LABEL_MAX = 60
# Letters and symbols that show nothing; their category does not say so.
_BLANK = frozenset("\u115f\u1160\u3164\uffa0\u2800")


@dataclass
class Discovered:
    name: str
    file: str
    connector: type[PullConnector[Any]] | None = None
    description: str = ""
    config_schema: dict[str, Any] = field(default_factory=dict)
    secret_names: list[str] = field(default_factory=list)
    error: str = ""
    display_name: str = ""  # never blank after init
    secret_labels: dict[str, str] = field(default_factory=dict)  # every secret name after init

    def __post_init__(self) -> None:
        self.display_name = self.display_name or readable(self.name)
        self.secret_labels = {s: self.secret_labels.get(s) or readable(str(s)) for s in self.secret_names}

    @property
    def custom(self) -> bool:
        return self.name not in SHIPPED


def describe(exc: BaseException, folder: Path) -> str:
    """An exception's class and the connector's file and line. Never its message, which may quote a row or a password."""
    kind = type(exc).__name__
    folder = folder.resolve()
    if isinstance(exc, SyntaxError) and exc.filename and Path(exc.filename).resolve().parent == folder:
        return f"{kind} at {Path(exc.filename).name}:{exc.lineno}"
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename).resolve().parent == folder]
    return f"{kind} at {Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else kind


def load(file: Path) -> list[type[PullConnector[Any]]]:
    """The connectors `file` defines. Raises whatever running it raises."""
    name = f"hyprel_connector_{file.stem}_{hashlib.sha256(str(file.resolve()).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(name, file)
    if spec is None or spec.loader is None:
        raise ImportError("not a Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # pydantic looks a model's module up here
    code = compile(file.read_bytes(), str(file), "exec")  # not exec_module: it would write a bytecode cache beside the file
    exec(code, module.__dict__)  # noqa: S102 - connector files are the deployment's own code
    return [c for c in vars(module).values()
            if isinstance(c, type) and issubclass(c, PullConnector) and c.__module__ == name and not inspect.isabstract(c)]


def _text(value: Any) -> str | None:
    """`value` trimmed, "" when it shows nothing, or None when it is not one line of text of at most LABEL_MAX characters."""
    if not isinstance(value, str) or any("\ud800" <= c <= "\udfff" for c in value):  # half a surrogate pair cannot be sent
        return None
    # spaces, controls, format characters and marks (a variation selector, for one)
    if all(c in _BLANK or unicodedata.category(c) in ("Cc", "Cf", "Mn", "Me", "Zs", "Zl", "Zp") for c in value):
        return ""
    value = value.strip()
    return value if len(value.splitlines()) == 1 and len(value) <= LABEL_MAX else None


def _labels(cls: type[PullConnector[Any]]) -> tuple[str, dict[str, str]]:
    """The connector's display name and secret labels, trimmed. Raises ValueError naming the attribute that is wrong."""
    shown = _text(getattr(cls, "display_name", ""))
    if shown is None:
        raise ValueError(f"bad display_name: use one line of text, at most {LABEL_MAX} characters")
    given = getattr(cls, "secret_labels", {})
    if not isinstance(given, dict):
        raise ValueError("bad secret_labels: use a dict of secret name to label")
    labels: dict[str, str] = {}
    for key, value in given.items():
        if key not in cls.secret_names:
            raise ValueError("bad secret_labels: every key must be one of secret_names")
        if (label := _text(value)) is None:
            raise ValueError(f"bad secret_labels: the label of {key} must be one line of text, at most {LABEL_MAX} characters")
        labels[key] = label
    return shown, labels


def _entry(cls: type[PullConnector[Any]], file: Path) -> Discovered:
    name = getattr(cls, "name", "")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        shown = str(name)[:30].encode(errors="replace").decode() or cls.__name__
        return Discovered(shown, file.name, error="bad name: use a-z, 0-9 and _, starting with a letter, at most 30")
    if name in RESERVED:
        return Discovered(name, file.name, error=f"bad name: {name} is taken by a built-in source")
    try:
        shown, labels = _labels(cls)
    except ValueError as exc:
        return Discovered(name, file.name, error=str(exc).encode(errors="replace").decode())  # it may quote a secret's name
    try:
        entry = Discovered(name, file.name, cls, str(cls.description), cls.Config.model_json_schema(), list(cls.secret_names), "", shown, labels)
        # half a surrogate pair anywhere in it would fail the whole answer of GET /connectors
        json.dumps([entry.description, entry.config_schema, entry.secret_names, entry.secret_labels], ensure_ascii=False).encode()
        return entry
    except Exception as exc:  # noqa: BLE001 - one broken Config must not hide the others
        return Discovered(name, file.name, error=describe(exc, file.parent))


def discover(path: Path | str) -> list[Discovered]:
    """Every connector in `path`'s *.py files whose name does not start with "_"."""
    found: list[Discovered] = []
    for file in sorted(Path(path).glob("*.py")):
        if file.name.startswith("_"):
            continue
        try:
            found += [_entry(cls, file) for cls in load(file)]
        except (Exception, SystemExit) as exc:
            found.append(Discovered(file.stem, file.name, error=describe(exc, file.parent)))
    names = [d.name for d in found]
    for entry in found:
        if names.count(entry.name) > 1:
            entry.connector, entry.error = None, entry.error or "this name is used more than once"
    return found
