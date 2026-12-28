# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-3 tests that need `routers/monitor.py` or `services/alerts.py`, which wait for PR A (bucket3-contract.md §2.8, §5.1,
§6 and §13 items 1 and 13)."""
from datetime import datetime, timedelta, timezone

from background import worker  # noqa: F401
from test_b2_1_support import client  # noqa: F401
from test_b3_3_support import Project, counted, draft_beside, sql, turns


def entry(monitor: dict, metric_id: int) -> dict:
    [found] = [m for m in monitor["metrics"] if m["metric_id"] == metric_id]
    return found


def groups_of(t: Project, metric_id: int, group_by: str) -> list[dict]:
    """The groups of a /scores/slice answer, the only list in it."""
    today = datetime.now(timezone.utc).date()
    answer = t.get("/scores/slice", metric_id=metric_id, group_by=group_by, **{"from": str(today - timedelta(days=2)), "to": str(today + timedelta(days=1))})
    [found] = [v for v in answer.values() if isinstance(v, list)]
    return found


def an_alert(t: Project, metric_id: int, **accepted) -> dict:
    return t.ok("POST", "/alerts", json={"name": f"Below {metric_id}", "metric_id": metric_id, "threshold": 0.9, "min_evaluations": 1,
                                        "window_hours": 24}, **accepted)


def test_03b_monitor_shows_the_rate_and_the_eight_others(client, monkeypatch):
    t = Project(client)
    mid, info = counted(t, monkeypatch)
    monitor = t.get("/monitor", days=2)
    shown = entry(monitor, mid)
    assert (shown["passed"], shown["failed"], shown["pass_rate"], shown["errors"], shown["not_derivable"]) == (8, 2, 0.8, 5, 3), shown
    assert entry(monitor, info)["pass_rate"] is None and not entry(monitor, info)["failed"], "an informational metric has a rate"
    totals = monitor["totals"]
    assert (totals["calls"], totals["passed"], totals["failed"], totals["incomplete"], totals["pass_rate"]) == (18, 8, 2, 8, 0.8), totals


def test_06b_a_draft_row_reaches_neither_monitor_nor_an_alert(client):
    t = Project(client)
    mid = t.code_metric("Greets", "A")
    t.deciding(mid)
    call_id = t.scored(turns("All good."))
    alert = an_alert(t, mid, status=(200, 201))["id"]
    draft_beside(t, call_id, mid, "fail")
    shown = entry(t.get("/monitor", days=2), mid)
    assert (shown["passed"], shown["failed"], shown["evaluations"]) == (1, 0, 1), shown
    assert [(g["passed"], g["failed"]) for g in groups_of(t, mid, "metric_id")] == [(1, 0)]
    [listed] = [a for a in t.get("/alerts") if a["id"] == alert]
    assert (listed["current"]["pass_rate"], listed["current"]["evaluations"]) == (1.0, 1), listed


def test_07b_an_informational_metric_has_no_alert(client):
    t = Project(client)
    mid = t.code_metric("Mood", "B")  # it has a pass rule, which Informational does not use
    t.patch_metric(mid, role="informational")
    answer = t.request("POST", "/alerts", json={"name": "Mood", "metric_id": mid, "threshold": 0.9, "min_evaluations": 1, "window_hours": 24})
    assert answer.status_code in (200, 201, 409, 422), answer.text
    for _ in range(2):
        t.scored(turns("FAIL-B"))
    for listed in t.get("/alerts"):
        assert listed["status"] != "breached", listed


def test_16b_monitor_says_when_nothing_is_deciding(client):
    t, other = Project(client), Project(client, "other")
    mid = t.code_metric("Greets", "A")
    other.deciding(other.code_metric("Greets", "A"))
    t.scored(turns("All good."))
    assert t.get("/monitor", days=2)["deciding_metrics"] == 0
    t.deciding(mid)
    assert t.get("/monitor", days=2)["deciding_metrics"] == 1


def test_20_monitor_slice_shows_the_channel_as_text_or_voice(client):
    t = Project(client)
    mid = t.code_metric("Greets", "A")
    t.deciding(mid)
    voice_agent = t.agent("Desk", channel="voice")
    for name in ("chat", "text", "sms", "email", "whatsapp"):
        t.scored(turns("All good."), agent_id=voice_agent, metadata={"channel": name})
    old = t.scored(turns("FAIL-A"), agent_id=voice_agent, metadata={"channel": "chat"})
    sql("UPDATE call_logs SET channel = 'voice', source = 'koreai' WHERE id = :i", i=old)
    t.rescore(old)
    t.scored(turns("All good."), agent_id=voice_agent)
    chat_agent = t.agent("Web", channel="chat")  # its channel counts when a conversation names none
    t.scored(turns("All good."), agent_id=chat_agent)
    t.scored(turns("All good."), agent_id=chat_agent, metadata={"channel": "voice"})
    found = {g["channel"]: (g["passed"], g["failed"]) for g in groups_of(t, mid, "channel")}
    assert found == {"text": (6, 1), "voice": (2, 0)}, found
