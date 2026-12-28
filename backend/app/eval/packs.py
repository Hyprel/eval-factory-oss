# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Metric packs (contract §10): metric definitions as a YAML file, to carry to another project. A pack never holds ids,
agents, keys, judges or roles."""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import yaml

from .dependencies import reads

FORMAT = "hyprel.metric-pack/1"
MAX_BYTES = 1_000_000
MAX_METRICS = 200
FIELDS = ("name", "description", "category", "type", "eval_type", "enum_values", "prompt", "pass_condition", "trigger",
          "trigger_prompt", "trigger_code", "code", "extraction", "uses_knowledge")
# beside those, the slug other metrics of the pack read it by, where its name does not make it (the metric was renamed)
KEYS = (*FIELDS, "slug")
_SLUG = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")  # as seed.slugify makes them, which would otherwise change one


class PackError(ValueError):
    pass


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def _text(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    return dumper.represent_scalar("tag:yaml.org,2002:str", str(value), style="|" if "\n" in value else None)


_Dumper.add_multi_representer(str, _text)  # the columns' StrEnums too
_Dumper.add_representer(str, _text)


class _Loader(yaml.SafeLoader):
    """safe_load's loader, refusing aliases: a few lines of them can name gigabytes."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise PackError("A metric pack cannot use YAML aliases (*name).")
        return super().compose_node(parent, index)


def dump(metrics: Sequence[Mapping[str, Any]]) -> str:
    """The pack of these metrics; empty values are left out."""
    entries = [{f: m[f] for f in KEYS if m.get(f) not in (None, "", [], {}, False)} for m in metrics]
    body = yaml.dump({"metrics": entries}, Dumper=_Dumper, allow_unicode=True, sort_keys=False, width=100)
    return f"format: {FORMAT}\n{body}"


def _storable(value: Any) -> bool:
    """Whether the database and a JSON answer can hold `value`. YAML can say much they cannot."""
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, int):
        return -2 ** 63 <= value < 2 ** 63
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, str):
        return "\x00" not in value and not any("\ud800" <= c <= "\udfff" for c in value)
    if isinstance(value, list):
        return all(map(_storable, value))
    if isinstance(value, dict):
        return all(isinstance(k, str) and _storable(k) and _storable(v) for k, v in value.items())
    return False  # a date, a set, bytes


def load(content: bytes) -> list[dict[str, Any]]:
    """The metric definitions of a pack. PackError, naming what is wrong, unless all of it is a pack."""
    if len(content) > MAX_BYTES:
        raise PackError("A metric pack is at most 1 MB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise PackError("A metric pack is a UTF-8 text file.") from None
    if text.split("\n", 1)[0].strip() != f"format: {FORMAT}":
        raise PackError(f"This is not a metric pack: its first line must be \"format: {FORMAT}\".")
    try:
        pack = yaml.load(text, Loader=_Loader)  # a SafeLoader: no tag builds an object
    except PackError:
        raise
    except Exception as exc:  # PyYAML raises more than its own errors: "!!bool x" is a KeyError, "!!int x" a ValueError
        raise PackError(f"The file is not readable YAML: {' '.join(str(exc).split())[:300]}") from None
    if not isinstance(pack, dict) or pack.get("format") != FORMAT:
        raise PackError(f"This is not a metric pack of format {FORMAT}.")
    if extra := sorted(str(k) for k in pack if k not in ("format", "metrics")):
        raise PackError(f"Unknown fields in the pack: {', '.join(extra)}.")
    metrics = pack.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        raise PackError("The pack has no metrics.")
    if len(metrics) > MAX_METRICS:
        raise PackError(f"A metric pack holds at most {MAX_METRICS} metrics, not {len(metrics)}.")
    for number, metric in enumerate(metrics, 1):
        if not isinstance(metric, dict):
            raise PackError(f"Metric {number} is not a set of fields.")
        name = str(metric.get("name") or "").strip()
        if not name:
            raise PackError(f"Metric {number} has no name.")
        if extra := sorted(str(k) for k in metric if k not in KEYS):
            raise PackError(f"Unknown fields in \"{name}\": {', '.join(extra)}.")
        try:
            bad = sorted(k for k, v in metric.items() if not _storable(v))
        except RecursionError:
            raise PackError("The file is nested too deeply.") from None
        if bad:
            raise PackError(f"\"{name[:80]}\": {', '.join(bad)} cannot be stored: a date, a number that is not finite or too large, "
                            "or text with a character a database cannot hold.")
        if "slug" in metric and not (isinstance(metric["slug"], str) and len(metric["slug"]) <= 90 and _SLUG.fullmatch(metric["slug"])):
            raise PackError(f"\"{name[:80]}\": slug holds small letters and digits joined by single _ (at most 90).")
    return metrics


_TEXT = ("prompt", "trigger_prompt", "code", "trigger_code")


def _rewrite(metric: dict[str, Any], old: str, new: str) -> None:
    """`metric`'s {{metrics.old…}}, data["metrics"]["old"] and call.metric("old") now name `new`."""
    name = re.escape(old)
    for field in _TEXT:
        text = str(metric.get(field) or "")
        text = re.sub(rf"(\{{\{{\s*metrics\.){name}(?![\w\-])", rf"\g<1>{new}", text)
        text = re.sub(rf"""((?:\[\s*['"]metrics['"]\s*\]|\.get\(\s*['"]metrics['"](?:\s*,\s*\{{\}})?\s*\))\s*(?:\[\s*|\.get\(\s*)['"]){name}(?=['"])""",
                      rf"\g<1>{new}", text)
        text = re.sub(rf"""(\.metric\s*\(\s*(?:slug\s*=\s*)?['"]){name}(?=['"])""", rf"\g<1>{new}", text)
        if text != str(metric.get(field) or ""):
            metric[field] = text


def renamed(metric: Mapping[str, Any], slugs: Mapping[str, str]) -> dict[str, Any]:
    """`metric` reading `slugs[old]` wherever it read the metric `old`: an imported metric may get another slug, and one
    that reads it must follow it, never a metric the project already had. PackError where the text cannot be followed."""
    moves = {old: new for old, new in slugs.items() if old != new and old in reads(metric, [old])}
    out = dict(metric)
    between = {old: f"renaming_{i}" for i, old in enumerate(moves)}
    # in two steps, so that a name one metric leaves and another takes is not rewritten twice
    for steps in (between, {between[old]: new for old, new in moves.items()}):
        for old, new in steps.items():
            _rewrite(out, old, new)
    for old, new in moves.items():
        if old in reads(out, [old]) and old not in moves.values():
            raise PackError(f"\"{out.get('name')}\" reads the metric \"{old}\", which would be added as \"{new}\" because that name is taken, "
                            "and its code cannot be rewritten safely. Rename the metric that already has it, then import again.")
    return out
