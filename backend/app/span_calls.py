# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Which spans of a trace are model calls, and which spans each call's token usage comes from.

One request to a model often leaves several model spans: our ``chat`` span (``telemetry.generation``) and, nested
in it, the provider SDK's own (``anthropic.messages.create``), sometimes with a retry or HTTP span in between.

- A **model call** is an outermost model span: climbing its ancestors past spans that are neither model nor tool
  spans, the first model-or-tool ancestor is not a model span. A tool span in between makes a call of its own.
- A call's **tokens** come from the call's span when it has usage, else from the nearest nested model spans that
  have usage (our span may have none, and the SDK's span has it). A model span's usage is counted
  only when no model span between it and its call has usage, so no usage is counted twice.

Both the stored spans (``routers/otel.py``) and the live ones (``activity.py``) use this, through small adapters.
"""
from __future__ import annotations

from typing import Callable, Hashable, Optional, Sequence, TypeVar

S = TypeVar("S")
MODEL, TOOL = "model", "tool"


def calls(spans: Sequence[S], *, ident: Callable[[S], Hashable], parent: Callable[[S], Optional[Hashable]],
          kind: Callable[[S], Optional[str]], has_usage: Callable[[S], bool]) -> list[tuple[S, list[S]]]:
    """Each model call with the spans its usage is read from, in span order. ``kind`` is ``"model"``, ``"tool"``
    or None (any other span); ``parent`` is the parent's ident or None; idents are unique within ``spans``.

    Linear in the number of spans and without recursion: spans come from customers, and a deep chain must not tie
    up a worker. A parent cycle ends a climb where it would first revisit a span: within a cycle of model spans,
    each one's call is the model span just below it in the cycle, and its usage counts only when no other model
    span of the cycle has usage."""
    by_id = {ident(s): s for s in spans}
    mt = {i for i, s in by_id.items() if kind(s) in (MODEL, TOOL)}

    # 1. first[i]: the first model-or-tool span met climbing from span i, i included (None: none before the top, a
    # missing parent or a cycle). Each span is walked once; a walk stops at a span already answered.
    first: dict[Hashable, Optional[Hashable]] = {}
    for start in by_id:
        path: list[Hashable] = []
        on_path: set[Hashable] = set()
        i: Optional[Hashable] = start
        while i is not None and i not in first and i in by_id and i not in on_path and i not in mt:
            path.append(i)
            on_path.add(i)
            i = parent(by_id[i])
        found = i if i is not None and i in mt else first.get(i) if i is not None and i not in on_path else None
        for j in path:
            first[j] = found
        if start in mt:
            first[start] = start

    # 2. up[m]: the model span above model span m, when its nearest model-or-tool ancestor is one (else None).
    # A climb that comes back to m itself finds nothing.
    def up(m: Hashable) -> Optional[Hashable]:
        p = parent(by_id[m])
        a = first.get(p) if p is not None and p in by_id else None
        return a if a is not None and a != m and kind(by_id[a]) == MODEL else None

    models = [ident(s) for s in spans if kind(s) == MODEL]
    nxt = {m: up(m) for m in models}
    used = {m: bool(has_usage(by_id[m])) for m in models}

    # 3. Along up-links (each model span has at most one): call[m] is the call m belongs to; above[m] whether a
    # model span above m on its way to the call has usage. ``via`` holds what a span just below m takes from m.
    call: dict[Hashable, Hashable] = {}
    above: dict[Hashable, bool] = {}
    via: dict[Hashable, tuple[Hashable, bool]] = {}
    for start in models:
        path, at = [], {}
        m: Optional[Hashable] = start
        while m is not None and m not in via and m not in at:
            at[m] = len(path)
            path.append(m)
            m = nxt[m]
        if m is not None and m in at:  # a cycle: path[at[m]:], each one's up-link the next
            ring = path[at[m]:]
            path = path[:at[m]]
            with_usage = sum(used[r] for r in ring)
            for k, r in enumerate(ring):
                call[r] = ring[k - 1]  # the climb from r stops just before coming back to r
                above[r] = with_usage - used[r] > 0
                via[r] = (ring[k - 1], with_usage > 0)  # a span below the ring climbs the whole ring
        for j in reversed(path):
            u = nxt[j]
            call[j], above[j] = via[u] if u is not None else (j, False)
            via[j] = (call[j], used[j] or above[j])

    out: dict[Hashable, list[S]] = {}
    for m in models:
        bucket = out.setdefault(call[m], [])
        if used[m] and not above[m]:
            bucket.append(by_id[m])
    pos = {m: i for i, m in enumerate(models)}
    return [(by_id[c], out[c]) for c in sorted(out, key=lambda c: pos[c])]
