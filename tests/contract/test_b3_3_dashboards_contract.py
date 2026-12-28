# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-3 counts, `deciding_metrics` and the channel on reads outside `/monitor` (bucket3-contract.md §2.8, §5.4, §6 and §13
item 13). What needs `routers/monitor.py` or `services/alerts.py` is in the monitor file."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from background import worker  # noqa: F401
from test_b2_1_support import client  # noqa: F401
from test_b3_3_support import Project, counted, result_of, sql, stand_in_judge, turns


def test_03_errors_and_undecidable_results_are_counted_beside_the_rate(client, monkeypatch):
    from app.db import session_scope
    from app.services import scores

    t = Project(client)
    mid, info = counted(t, monkeypatch)
    now = datetime.now(timezone.utc)
    window = (now - timedelta(days=1), now + timedelta(days=1))

    def found(project_id: int, **more) -> tuple:
        with session_scope() as db:
            c = scores.counts(db, project_id, [mid], *window, **more).get(mid)
        return (c.passed, c.failed, c.error, c.not_derivable, c.not_applicable, c.overdue, c.eligible) if c else (0,) * 7

    assert found(t.project_id) == (8, 2, 5, 3, 0, 0, 18)
    assert found(t.project_id, agent_id=t.agent("Empty")) == (0,) * 7
    assert found(Project(client, "other").project_id) == (0,) * 7, "another project's metric id"
    stats = t.get_metric(mid)["stats"]
    assert (stats["pass_rate"], stats["errors"], stats["not_derivable"]) == (0.8, 5, 3), stats
    assert t.get_metric(info)["stats"]["pass_rate"] is None
    voice = t.get("/overview/voice", days=1)
    assert voice["failed"] == 0 and voice["passed"] == 0, "these conversations have no recording"


def test_16_the_overview_says_when_nothing_is_deciding(client):
    t, other = Project(client), Project(client, "other")
    mid = t.code_metric("Greets", "A")
    other.deciding(other.code_metric("Greets", "A"))
    t.scored(turns("All good."))
    assert t.get("/overview/voice", days=2)["deciding_metrics"] == 0
    t.deciding(mid)
    assert t.get("/overview/voice", days=2)["deciding_metrics"] == 1


def test_18_one_function_says_whether_a_conversation_is_text(client):
    from app.services import conversations

    def said(channel, metadata):
        return conversations.channel_of(SimpleNamespace(channel=channel, call_metadata=metadata))

    for name in ("chat", "text", "sms", "email", "whatsapp"):
        assert said("voice", {"channel": name}) == "text", name
    assert [said("chat", {}), said("chat", None), said("chat", {"channel": "voice"})] == ["text"] * 3
    assert [said("voice", {}), said("voice", None), said("voice", {"channel": "voice"}), said("voice", {"channel": "phone"})] == ["voice"] * 4


def test_19_an_old_koreai_chat_is_text_for_the_judge_and_for_code(client, monkeypatch):
    """Passes on PR #113 and has to go on passing."""
    fake = stand_in_judge(monkeypatch)
    t = Project(client)
    judged = t.judge_metric("Helpful", "Was the agent helpful?")
    code = t.metric("Mode", type="custom_code", code="_result = True\n_explanation = data['mode']\n", pass_condition={"op": "==", "value": True})
    call_id = t.scored(turns("All good."), metadata={"channel": "chat"})
    sql("UPDATE call_logs SET channel = 'voice', source = 'koreai' WHERE id = :i", i=call_id)
    fake.prompts.clear()
    shown = t.rescore(call_id)
    assert result_of(shown, code)["explanation"] == "text"
    assert "(text)" in fake.prompts[-1] and "(voice)" not in fake.prompts[-1], fake.prompts[-1][:800]
    assert result_of(shown, judged)["status"] == "ok"
