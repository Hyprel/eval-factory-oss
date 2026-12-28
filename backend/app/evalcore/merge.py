# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Two deliveries of one conversation made into one, keeping the best of each. Pure: no database, no clock."""
from __future__ import annotations

from typing import Any

from .rejection import Rejection
from .schema import Capability, Conversation, InternalNote, Retrieval, Span, Step, ToolCall, ToolResult, Turn

_SINGLE = ("channel", "environment", "agent_id", "agent_version", "ended_at", "end_reason", "recording_url", "customer_number", "latency")
_GROUPS: tuple[tuple[type, ...], ...] = ((Turn,), (ToolCall, ToolResult), (Retrieval,), (InternalNote,))


def _empty(value: Any) -> bool:
    return value is None or value == "" or value == {} or value == "unknown"


def _capabilities(steps: list[Step]) -> set[Capability]:
    """What a group of steps carries. An untimed transcript's zeros are not times."""
    found: set[Capability] = set()
    for s in steps:
        if isinstance(s, Turn):
            if s.content.strip():
                found.add("system_prompt" if s.role == "system" else "turn_text")
            if (s.start_ms or 0) > 0 or (s.end_ms or 0) > 0:
                found.add("turn_timestamps")
        elif isinstance(s, ToolCall):
            found.add("tool_calls")
        elif isinstance(s, ToolResult) and s.status != "not_recorded":
            found.add("tool_results")
        elif isinstance(s, Retrieval):
            found.add("retrieval_spans")
    return found


def _timed(steps: list[Step]) -> bool:
    return any((s.start_ms or 0) > 0 or (s.end_ms or 0) > 0 for s in steps) and all(s.start_ms is not None for s in steps)


def _choose(stored: list[Step], incoming: list[Step], same_source: bool) -> bool:
    """Whether the incoming group replaces the stored one."""
    if not incoming:
        return False
    if not stored:
        return True
    have, new = _capabilities(stored), _capabilities(incoming)
    if same_source or all(s.span_id is not None for s in [*stored, *incoming]):
        return have <= new  # also what traces built, rebuilt from all of a conversation's spans
    return len(new) > len(have)


def _recorded(chosen: list[Step], other: list[Step]) -> list[Step]:
    """A `not_recorded` result takes what the other side recorded for the same call."""
    known = {s.call_id: s for s in other if isinstance(s, ToolResult) and s.call_id and s.status != "not_recorded"}
    return [known[s.call_id] if isinstance(s, ToolResult) and s.status == "not_recorded" and s.call_id in known else s for s in chosen]


def _interleave(base: list[Step], extra: list[Step]) -> list[Step]:
    """`extra` (steps kept from the stored copy, where neither side can be ordered by time) put after as many turns as
    came before them in it."""
    out = list(base)
    for step in sorted(extra, key=lambda s: s.idx):
        before = step.idx
        turns, at = 0, len(out)
        for i, s in enumerate(out):
            turns += isinstance(s, Turn)
            if turns >= before:
                at = i + 1
                break
        out.insert(at, step)
    return out


def merge(stored: Conversation, incoming: Conversation, *, same_source: bool) -> tuple[Conversation, list[Rejection]]:
    fields: dict[str, Any] = {}
    for name in _SINGLE:
        old, new = getattr(stored, name), getattr(incoming, name)
        take = not _empty(new) if same_source else _empty(old) and not _empty(new)
        fields[name] = new if take else old
    for name in ("metadata", "dynamic_variables"):
        old, new = getattr(stored, name), getattr(incoming, name)
        fields[name] = {**old, **new} if same_source else {**new, **old}
    fields["started_at"] = stored.started_at or incoming.started_at
    fields["tags"] = list(dict.fromkeys([*stored.tags, *incoming.tags]))

    spans = {(s.trace_id, s.span_id): s for s in stored.spans}
    spans.update({(s.trace_id, s.span_id): s for s in incoming.spans})

    rejections: list[Rejection] = []
    picked: list[tuple[list[Step], list[Step], bool]] = []  # (stored group, incoming group, take incoming)
    for kinds in _GROUPS:
        old_group = [s for s in stored.steps if isinstance(s, kinds)]
        new_group = [s for s in incoming.steps if isinstance(s, kinds)]
        picked.append((old_group, new_group, _choose(old_group, new_group, same_source)))

    mixed = any(take for _, _, take in picked) and any(old and not take for old, _, take in picked)
    if mixed and not same_source:
        kept_old = [s for old, _, take in picked if not take for s in old]
        taken_new = [s for _, new, take in picked if take for s in new]
        if not (_timed(kept_old) and _timed(taken_new)):
            rejections.append(Rejection(ref=stored.external_id, reason_code="unmergeable_steps",
                                        detail="steps: two sources, and one has no times to order them by"))
            picked = [(old, new, take and not old and not any(o for o, _, t in picked if not t)) for old, new, take in picked]
            mixed = False

    steps: list[Step] = []
    from_incoming: list[Step] = []
    from_stored: list[Step] = []
    for old, new, take in picked:
        (from_incoming if take else from_stored).extend(_recorded(new, old) if take else _recorded(old, new))
    if not from_incoming:
        steps = [s for s in stored.steps if not isinstance(s, Span)]
        steps = _recorded(steps, incoming.steps)
    elif not from_stored:
        steps = [s for s in incoming.steps if not isinstance(s, Span)]
        steps = _recorded(steps, stored.steps)
    elif _timed(from_stored) and _timed(from_incoming):
        steps = sorted([*from_stored, *from_incoming], key=lambda s: s.start_ms or 0.0)
    else:
        order = {id(s): i for i, s in enumerate(incoming.steps)}
        turns_before: list[Step] = []
        seen = 0
        for s in stored.steps:
            seen += isinstance(s, Turn)
            if any(s is kept for kept in from_stored):
                turns_before.append(s.model_copy(update={"idx": seen}))
        steps = _interleave(sorted(from_incoming, key=lambda s: order.get(id(s), s.idx)), turns_before)

    capabilities = stored.capabilities | incoming.capabilities
    merged = stored.model_copy(update={**fields, "steps": [*steps, *spans.values()], "capabilities": capabilities})
    return merged, rejections
