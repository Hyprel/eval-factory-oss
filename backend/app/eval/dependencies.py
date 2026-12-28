# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Which metrics read which (contract §10): a metric may read metrics, but not one that itself reads metrics, so a
conversation is always scored in at most two waves."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_DEPENDS = re.compile(r"\{\{\s*metrics\.|data\s*\[\s*['\"]metrics['\"]\s*\]|data\.get\(\s*['\"]metrics['\"]|\.metric\s*\(")
_PLACEHOLDER = re.compile(r"\{\{\s*metrics\.([\w\-]+)")
_TEXT_FIELDS = ("prompt", "trigger_prompt", "code", "trigger_code")


def depends_on_metrics(metric: Mapping[str, Any]) -> bool:
    return bool(_DEPENDS.search("".join(metric.get(f) or "" for f in _TEXT_FIELDS)))


def reads(metric: Mapping[str, Any], slugs: Sequence[str]) -> set[str]:
    """Which of `slugs` this metric reads: named in a {{metrics.…}} placeholder, or quoted in code that reads
    data["metrics"] or calls call.metric(…). A name the code builds at run time cannot be seen."""
    if not depends_on_metrics(metric):
        return set()
    text = "\n".join(metric.get(f) or "" for f in _TEXT_FIELDS)
    named = set(_PLACEHOLDER.findall(text))
    quoted = {s for s in slugs if re.search(rf"""['"]{re.escape(s)}['"]|data\[['"]metrics['"]\]\.{re.escape(s)}\b""", text)}
    return (named | quoted) & set(slugs)


def third_wave(metric: Mapping[str, Any], others: Sequence[Mapping[str, Any]]) -> str:
    """Why saving `metric` next to `others` would need a third wave or close a circle, naming the chain; "" when it
    would not. `others` are the project's metrics without this one."""
    every = [*others, metric]
    slugs = [m["slug"] for m in every]
    by_slug = {m["slug"]: m for m in every}

    def chain(*names: str) -> str:
        return " reads ".join(f'"{by_slug[n].get("name") or n}"' for n in names)

    for one in every:
        for read in sorted(reads(one, slugs)):
            for further in sorted(reads(by_slug[read], slugs)):
                if metric["slug"] in (one["slug"], read, further):
                    what = "That is a circle" if one["slug"] == further else "A metric cannot read one that itself reads metrics"
                    return f"{what}: {chain(one['slug'], read, further)}."
            if read == one["slug"] == metric["slug"]:
                return f"That is a circle: {chain(read, read)}."
    return ""


def readers(slug: str, metrics: Sequence[Mapping[str, Any]]) -> list[str]:
    """Names of the metrics that read this one."""
    slugs = [m["slug"] for m in metrics]
    return [str(m.get("name") or m["slug"]) for m in metrics if m["slug"] != slug and slug in reads(m, slugs)]
