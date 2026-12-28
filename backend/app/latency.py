# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Response-time statistics shared by ingested calls and OTel traces."""
from typing import Any


def latency_stats(transcript: list[dict[str, Any]]) -> dict[str, Any]:
    """Agent response times (agent start minus the end of the preceding caller turn), talk-overs (the agent starting
    before that end) and caller turns that got no reply. {} when there is none of the three."""
    values, overlaps, unanswered, prev_caller_end = [], [], 0, None
    for t in transcript:
        if t["role"] == "caller":
            # an untimed caller turn may only continue the one before, so it does not make that one unanswered
            unanswered += prev_caller_end is not None and t.get("end_time") is not None
            # a caller turn without an end time leaves the wait unknown: measuring from an earlier turn's end would
            # count this turn's speaking time as the agent's latency
            prev_caller_end = t.get("end_time")
        elif t["role"] == "human_agent":
            prev_caller_end = None  # a person answered: the wait for the AI's next turn is not its latency
        elif t["role"] == "agent" and prev_caller_end is not None:
            # an agent turn without a time: no reply to measure
            if t.get("start_time") is not None:
                # rounded before the sign is read: float noise is not a talk-over
                ms = round((t["start_time"] - prev_caller_end) * 1000)
                if ms >= 0:
                    values.append(ms)
                else:
                    overlaps.append(-ms)
            prev_caller_end = None
    unanswered += prev_caller_end is not None
    if not (values or overlaps or unanswered):
        return {}
    stats: dict[str, Any] = {"source": "caller_observed", "unanswered_turns": unanswered}
    if values:
        ordered = sorted(values)

        def pct(p: float) -> int:
            return ordered[min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))]

        stats.update(turn_ms=values, avg_ms=round(sum(values) / len(values)), p50_ms=pct(0.5), p95_ms=pct(0.95),
                     max_ms=ordered[-1])
    if overlaps:
        stats.update(overlap_count=len(overlaps), overlap_ms=overlaps, max_overlap_ms=max(overlaps))
    return stats


def measured_latency(transcript: list[dict[str, Any]]) -> dict[str, Any]:
    """`latency_stats` over measured turns only: a spoken turn without an end time (not found in the audio)
    has no measured start either, so neither its reply nor its own response time is counted."""
    return latency_stats([
        {**t, "start_time": None} if t.get("role") in ("agent", "caller") and t.get("end_time") is None else t
        for t in transcript
    ])
