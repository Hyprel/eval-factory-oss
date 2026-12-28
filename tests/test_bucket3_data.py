# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Bucket 3, B3-3: what is stored and counted for a result (bucket3-contract.md §4.5 to §7)."""
from __future__ import annotations

import asyncio
import json
import secrets
from datetime import timedelta

import pytest
from app import analytics_store, stack, tasks
from app.db import engine as engine_
from app.db import session_scope
from app.enums import CallStatus, Channel, EvalRunKind, EvalRunStatus
from app.eval import engine
from app.eval import judge as judge_module
from app.main import app
from app.models import Agent, AlertRule, CallLog, EvalRun, Issue, Metric, MetricVersion, SimRun, utcnow
from app.providers import llm
from app.services import alerts as alert_service
from app.services import conversations, copied, rescore, runs
from app.services import scores as score_store
from app.services.errors import AnalyticsUnavailable
from background import idle, worker  # noqa: F401  (worker is a fixture)
from fastapi.testclient import TestClient
from held import Work, after_statement
from model_server import judged, told
from real_audio import mp3
from sqlalchemy import event, select, text, update
from test_b2_1_review_fixes import STARTED, add, agent, client, conversation, deliver, stored, summary  # noqa: F401  (client is a fixture)

DAY = STARTED.date().isoformat()


def metric(client, name: str, **fields) -> int:  # noqa: F811
    body = {"name": f"{name} {secrets.token_hex(3)}", "type": "llm_judge", "eval_type": "binary", "prompt": "Did the agent help?", "category": "Test",
            **fields}
    made = client.post("/api/v1/metrics", json=body)
    assert made.status_code == 200, made.text
    return made.json()["id"]


def publish(pid: int, call_id: int, **result) -> None:
    with session_scope() as db:
        run_id = score_store.manual_run(db, pid)
        score_store.publish_results(db, db.get_one(CallLog, call_id), [{"status": "ok", "passed": True, "value": True, "metric_version": 1, **result}], run_id)


def test_a_call_page_answers_with_what_each_quote_is(client):  # noqa: F811
    """Contract §4.5 item 2: the declared answer of a result lets the new keys of its evidence through."""
    mid = metric(client, "Quoted")
    call_id = deliver(client.pid, conversation("api", f"quoted-{secrets.token_hex(3)}"), via="api")
    evidence = [{"role": "violating", "source": "step", "step_idx": 2, "quote": "no", "match": "exact", "timestamp": "00:04", "field": "reply"},
                {"quote": "yes", "timestamp": ""}]
    publish(client.pid, call_id, metric_id=mid, metric_name="Quoted", evidence=evidence, details={"tools": [{"tool": "read", "args": {}}]})

    [result] = [s for s in client.get(f"/api/v1/calls/{call_id}").json()["scores"] if s["metric_id"] == mid]
    assert result["evidence"] == evidence
    assert result["details"]["tools"] == [{"tool": "read", "args": {}}]


def channels(call_id: int) -> set[str]:
    """What the results of a conversation say its channel is, as stored."""
    ref = conversations.ref_of(stored(call_id))
    return {r.channel for r in analytics_store.read_scores([ref])[call_id]}


def by_channel(client, mid: int) -> dict[str, int]:  # noqa: F811
    groups = client.get("/api/v1/scores/slice", params={"group_by": "channel", "metric_id": mid, "from": DAY, "to": DAY})
    assert groups.status_code == 200, groups.text
    return {g["channel"]: g["passed"] for g in groups.json()["groups"]}


def test_a_chat_the_column_calls_voice_is_stored_as_chat_and_grouped_as_text(client):  # noqa: F811
    """Contract §2.8: the column defaults to voice, so a pulled chat was judged as a chat and counted as voice."""
    mid = metric(client, "Channelled")
    call_id = deliver(client.pid, conversation("vapi", f"chat-{secrets.token_hex(3)}", channel="voice", metadata={"channel": "chat"}))
    assert stored(call_id).channel == Channel.CHAT and summary(call_id).channel == "chat"
    with session_scope() as db:  # a row written before the rule, or by another path: both writers go by the rule, not the column
        call = db.get_one(CallLog, call_id)
        call.channel = Channel.VOICE
        conversations.write_fact(db, call)
    publish(client.pid, call_id, metric_id=mid)
    assert summary(call_id).channel == "chat" and channels(call_id) == {"chat"}
    assert by_channel(client, mid) == {"text": 1}


def test_rows_the_previous_release_wrote_are_corrected_though_the_copy_is_done(client):  # noqa: F811
    """Contract §4.5 item 8: nothing writes a copied conversation again, so its ClickHouse rows are corrected themselves."""
    mid = metric(client, "Corrected")
    chat = deliver(client.pid, conversation("api", f"old-{secrets.token_hex(3)}", metadata={"channel": "sms"}), via="api")
    spoken = deliver(client.pid, conversation("api", f"old-{secrets.token_hex(3)}", metadata={"channel": "phone"}), via="api")
    for call_id in (chat, spoken):
        publish(client.pid, call_id, metric_id=mid)
    for table in ("conversations", "eval_scores"):  # as the previous release left them: the column, which said voice
        analytics_store._command(f"ALTER TABLE {table} UPDATE channel = 'voice' WHERE project_id = {client.pid} SETTINGS mutations_sync = 1")
    with session_scope() as db:
        db.execute(update(CallLog).where(CallLog.id == chat).values(channel=Channel.VOICE))
        db.add(EvalRun(project_id=client.pid, kind=EvalRunKind.MANUAL, status=EvalRunStatus.DONE, engine_version="1", metric_versions={},
                       scope={}, live_key=copied.RESULTS_COPY))
        assert not copied.of(db, client.pid).under_way
    assert by_channel(client, mid) == {"voice": 2}

    analytics_store.init_schema()  # the start after the upgrade
    assert (summary(chat).channel, channels(chat)) == ("chat", {"chat"})
    assert (summary(spoken).channel, channels(spoken)) == ("voice", {"voice"})
    assert by_channel(client, mid) == {"text": 1, "voice": 1}


def own_agent(client, channel: str) -> int:  # noqa: F811
    return agent(client, "Own", provider="custom", channel=channel)


def test_a_conversation_that_names_no_channel_takes_its_agents(client):  # noqa: F811
    """Contract §2.8. One that says voice stays voice, and a later change of the agent's channel moves no stored conversation."""
    mid = metric(client, "Agented")
    chats, speaks = own_agent(client, "chat"), own_agent(client, "voice")
    sent = [conversation("api", f"agent-{secrets.token_hex(3)}", agent_id=chats),
            conversation("api", f"agent-{secrets.token_hex(3)}", agent_id=chats, metadata={"channel": "voice"}),
            conversation("api", f"agent-{secrets.token_hex(3)}", agent_id=speaks)]
    unnamed, says_voice, spoken = calls = [deliver(client.pid, conv, via="api") for conv in sent]
    for call_id in calls:
        publish(client.pid, call_id, metric_id=mid)
    assert [(stored(c).channel, summary(c).channel, channels(c)) for c in calls] == [
        (Channel.CHAT, "chat", {"chat"}), (Channel.VOICE, "voice", {"voice"}), (Channel.VOICE, "voice", {"voice"})]
    assert by_channel(client, mid) == {"text": 1, "voice": 2}

    assert client.patch(f"/api/v1/agents/{speaks}", json={"channel": "chat"}).status_code == 200
    assert deliver(client.pid, sent[2], via="api") == spoken
    assert stored(spoken).channel == Channel.VOICE

    renamed = sent[2].model_copy(update={"metadata": {"channel": "chat"}})  # a later delivery that names one counts
    for conv, expected in ((renamed, Channel.CHAT), (renamed.model_copy(update={"metadata": {"channel": "voice"}}), Channel.VOICE)):
        assert deliver(client.pid, conv, via="api") == spoken
        assert (stored(spoken).channel, summary(spoken).channel) == (expected, expected.value)

    words = json.dumps([{"role": "user", "content": "hello"}, {"role": "agent", "content": "hi"}])
    posted = add(client, external_id=f"agent-{secrets.token_hex(3)}", transcript=words, agent_id=str(chats))
    assert posted.status_code in (200, 201), posted.text
    assert stored(posted.json()["id"]).channel == Channel.CHAT


def test_a_conversation_takes_the_channel_of_its_first_agent_however_late_it_comes(client):  # noqa: F811
    """Linked by hand or by an upload that names the agent: its stored results follow. A move to another agent changes nothing."""
    mid = metric(client, "Late")
    chats, speaks = own_agent(client, "chat"), own_agent(client, "voice")
    words = json.dumps([{"role": "user", "content": "hello"}, {"role": "agent", "content": "hi"}])
    external_id = f"late-{secrets.token_hex(3)}"
    uploaded = add(client, external_id=external_id, transcript=words).json()["id"]
    linked = deliver(client.pid, conversation("api", f"late-{secrets.token_hex(3)}"), via="api")
    for call_id in (uploaded, linked):
        publish(client.pid, call_id, metric_id=mid)
        assert stored(call_id).channel == Channel.VOICE

    again = add(client, external_id=external_id, agent_id=str(chats), files={"file": ("a.mp3", mp3(), "audio/mpeg")})
    assert again.status_code in (200, 201), again.text
    assert client.patch(f"/api/v1/calls/{linked}", json={"agent_id": chats}).status_code == 200
    for call_id in (uploaded, linked):
        assert (stored(call_id).channel, summary(call_id).channel, channels(call_id)) == (Channel.CHAT, "chat", {"chat"})

    assert client.patch(f"/api/v1/calls/{linked}", json={"agent_id": speaks}).status_code == 200
    assert (stored(linked).channel, channels(linked)) == (Channel.CHAT, {"chat"})


def span(session: str, *, agent_id: int | None = None, channel: str = "") -> dict:
    """One trace export of a conversation: its own span, naming an agent and a channel or neither."""
    values = {"session.id": session, "openinference.span.kind": "LLM", "llm.token_count.prompt": "3", **({"metadata.channel": channel} if channel else {})}
    named = [{"key": "hyprel.agent_id", "value": {"stringValue": str(agent_id)}}] if agent_id else []
    one = {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": "llm", "kind": 1, "startTimeUnixNano": "1778000000000000000",
           "endTimeUnixNano": "1778000001000000000", "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in values.items()]}
    return {"resourceSpans": [{"resource": {"attributes": named}, "scopeSpans": [{"spans": [one]}]}]}


def traced(client, body: dict) -> None:  # noqa: F811
    key = client.post("/api/v1/api-keys", json={"name": "traces", "scope": "admin"}).json()["key"]
    sent = client.post("/v1/traces", json=body, headers={"X-API-Key": key})
    assert sent.status_code == 200, sent.text


def call_of(pid: int, external_id: str) -> int:
    with session_scope() as db:
        return db.scalars(select(CallLog.id).where(CallLog.project_id == pid, CallLog.external_id == external_id)).one()


def test_a_traced_conversation_takes_its_agents_channel_in_whichever_batch_the_agent_comes(client):  # noqa: F811
    chats = own_agent(client, "chat")
    session = f"trace-{secrets.token_hex(4)}"
    traced(client, span(session))
    call_id = call_of(client.pid, session)
    assert (stored(call_id).channel, summary(call_id).channel) == (Channel.VOICE, "voice")

    traced(client, span(session, agent_id=chats))
    assert (stored(call_id).channel, summary(call_id).channel) == (Channel.CHAT, "chat")

    traced(client, span(session, channel="voice"))  # the root span ends last, and says so
    assert (stored(call_id).channel, summary(call_id).channel) == (Channel.VOICE, "voice")

    for said, expected in (("voice", Channel.VOICE), ("", Channel.CHAT)):  # one batch: settled once agent and metadata are known
        session = f"trace-{secrets.token_hex(4)}"
        traced(client, span(session, agent_id=chats, channel=said))
        assert stored(call_of(client.pid, session)).channel == expected


def test_a_trace_that_names_a_platform_conversations_first_agent_settles_its_channel(client):  # noqa: F811
    """Nothing scores it again here, so its stored results are moved to the channel too."""
    mid = metric(client, "Platform")
    chats = own_agent(client, "chat")
    external_id = f"vapi-{secrets.token_hex(4)}"
    call_id = deliver(client.pid, conversation("vapi", external_id))
    publish(client.pid, call_id, metric_id=mid)

    traced(client, span(external_id, agent_id=chats))
    assert (stored(call_id).agent_id, stored(call_id).channel, summary(call_id).channel) == (chats, Channel.CHAT, "chat")
    assert channels(call_id) == {"chat"}


def test_a_re_score_has_its_own_run_and_a_draft_counts_nowhere(client, worker):  # noqa: F811
    """Contract §5.1: each conversation of a re-score is a job under that conversation's lock, its results are the run's and
    count; a draft run's row stays inside the run."""
    mid = metric(client, "Coded", type="custom_code", code="_result = True", prompt="")
    calls = [deliver(client.pid, conversation("api", f"run-{secrets.token_hex(3)}", environment="production"), via="api") for _ in range(2)]
    started = client.post(f"/api/v1/metrics/{mid}/backfill", json={})
    assert started.status_code == 200, started.text
    idle()
    run_id = started.json()["progress"]["run"]
    assert client.get(f"/api/v1/metrics/{mid}/backfill").json()["progress"]["done"] == 2
    ref = conversations.ref_of(stored(calls[0]))
    [row] = [r for r in analytics_store.read_scores([ref])[calls[0]] if r.metric_id == mid]
    assert (row.run_kind, row.run_id, row.run_scope_id, row.role, row.state) == ("rescore", run_id, 0, "observational", "pass")
    with session_scope() as db:
        jobs = db.execute(text("SELECT args ->> 'call_id', lock, queue_name FROM procrastinate_jobs WHERE task_name = 'score_conversation' "
                               "AND (args ->> 'run_id')::int = :run"), {"run": run_id}).all()
    assert sorted(tuple(j) for j in jobs) == sorted((str(c), f"conv:{c}", "slow") for c in calls)

    with session_scope() as db:  # a draft of the same metric says no
        draft = runs.open_run(db, client.pid, EvalRunKind.DRAFT, {mid: 1})
        score_store.publish_results(db, db.get_one(CallLog, calls[0]),
                                    [{"metric_id": mid, "status": "ok", "passed": False, "value": False, "metric_version": 1}], draft)
        assert draft != db.scalar(select(EvalRun.id).where(EvalRun.kind == EvalRunKind.RESCORE, EvalRun.project_id == client.pid))
    assert [r.state for r in analytics_store.read_scores([ref])[calls[0]] if r.metric_id == mid] == ["pass"]
    assert by_channel(client, mid) == {"voice": 2}
    [shown] = [s for s in client.get(f"/api/v1/calls/{calls[0]}").json()["scores"] if s["metric_id"] == mid]
    assert shown["passed"] is True
    stored_rows = analytics_store._query(f"SELECT run_kind, run_scope_id FROM eval_scores FINAL WHERE project_id = {client.pid} "
                                         f"AND metric_id = {mid} AND conversation_id = {calls[0]} ORDER BY run_scope_id")
    assert [(r["run_kind"], r["run_scope_id"]) for r in stored_rows] == [("rescore", 0), ("draft", draft)]


def test_a_re_score_ends_though_a_conversations_job_died_for_good(client):  # noqa: F811
    """A job nobody will run again counts its conversation as failed, or the run would answer 409 to the metric for ever."""
    mid = metric(client, "Lost", type="custom_code", code="_result = True", prompt="")
    call_id = deliver(client.pid, conversation("api", f"lost-{secrets.token_hex(3)}", environment="production"), via="api")
    run_id = client.post(f"/api/v1/metrics/{mid}/backfill", json={}).json()["progress"]["run"]
    asyncio.run(rescore.step(run_id))  # no worker runs here: it gives the conversation to a job that stays waiting
    tasks.STOPPED["score_conversation"]({"run_id": run_id, "call_id": call_id, "metric_ids": [mid]}, "lost", False)
    asyncio.run(rescore.step(run_id))
    progress = client.get(f"/api/v1/metrics/{mid}/backfill").json()["progress"]
    assert (progress["done"], progress["failed"], bool(progress["finished_at"])) == (1, 1, True)


def test_only_a_person_makes_a_metric_deciding(client):  # noqa: F811
    mid = metric(client, "Done")
    assert client.get(f"/api/v1/metrics/{mid}").json()["role"] == "observational"
    key = client.post("/api/v1/api-keys", json={"name": "ci", "scope": "admin"}).json()["key"]
    with TestClient(app) as machine:
        headers = {"X-API-Key": key}
        assert machine.patch(f"/api/v1/metrics/{mid}", json={"role": "deciding"}, headers=headers).status_code == 403
        assert machine.post("/api/v1/metrics", json={"name": "x", "prompt": "y", "role": "deciding"}, headers=headers).status_code == 403
        installed = machine.post("/api/v1/metrics/library/install", json={"keys": ["call_ended_cleanly"], "roles": {"call_ended_cleanly": "deciding"}},
                                 headers=headers).json()
        assert [m["role"] for m in installed["installed"]] in ([], ["observational"])
    assert client.patch(f"/api/v1/metrics/{mid}", json={"role": "deciding"}).json()["role"] == "deciding"
    assert client.post(f"/api/v1/metrics/{mid}/duplicate").json()["role"] == "observational"
    client.patch(f"/api/v1/metrics/{mid}", json={"role": "observational"})


def answered(client, *results: tuple[int, dict], **changes) -> int:  # noqa: F811
    """A completed conversation with these results, stored as scoring stores them: in Postgres, then in ClickHouse."""
    call_id = deliver(client.pid, conversation("api", f"outcome-{secrets.token_hex(3)}").model_copy(update=changes), via="api")
    with session_scope() as db:
        call = db.get_one(CallLog, call_id)
        call.status = CallStatus.COMPLETED
        rows = []
        for mid, result in results:
            row = {"metric_id": mid, "metric_name": str(mid), "eval_type": "binary", "status": "ok", "value": result.get("passed"), **result}
            score_store.add_result(db, project_id=client.pid, call_log_id=call_id, **row)
            rows.append({"metric_version": 1, **row})
        score_store.publish_results(db, call, rows, score_store.manual_run(db, client.pid))
        score_store.refresh_call_outcome(db, call)
    return call_id


def outcome(call_id: int) -> tuple:
    call = stored(call_id)
    return call.success, call.unscored


def verdicts(client, mid: int, call_id: int) -> tuple[int, int]:  # noqa: F811
    """(passed, failed) conversations a dashboard counts for this metric's answers, among the project's."""
    with session_scope() as db:
        counts = score_store.counting(db, client.pid)
    scope = analytics_store.ScoreScope(client.pid, counts.rule(), environments=None)
    found = [v for v in analytics_store.count_values(scope) if v.metric_id == mid]
    return sum(v.passed for v in found), sum(v.failed for v in found)


def test_only_deciding_metrics_make_an_outcome_and_a_role_change_recomputes_it(client):  # noqa: F811
    """Contract §6: no result of an Observational metric passes or fails a conversation; a Deciding one without a result
    leaves it incomplete."""
    first, second, third = metric(client, "A"), metric(client, "B"), metric(client, "C")
    call_id = answered(client, (first, {"passed": True}), (second, {"passed": False}))
    role = lambda mid, value: client.patch(f"/api/v1/metrics/{mid}", json={"role": value}).json()["role"]  # noqa: E731
    assert outcome(call_id) == (None, 0)
    role(first, "deciding")
    assert outcome(call_id) == (True, 0)
    role(third, "deciding")  # no result of it here
    assert outcome(call_id) == (None, 1)
    role(second, "deciding")  # a fail wins over the one without a result
    assert outcome(call_id) == (False, 1)
    role(second, "observational")
    assert outcome(call_id) == (None, 1)
    role(third, "observational")
    assert outcome(call_id) == (True, 0)
    client.delete(f"/api/v1/metrics/{first}")
    assert outcome(call_id) == (None, 0)


def test_a_dashboard_verdict_counts_deciding_metrics_only(client):  # noqa: F811
    first, second = metric(client, "D"), metric(client, "E")
    answered(client, (first, {"passed": True}), (second, {"passed": False}))
    client.patch(f"/api/v1/metrics/{first}", json={"role": "deciding"})
    assert verdicts(client, first, 0) == (1, 0)
    client.patch(f"/api/v1/metrics/{second}", json={"role": "deciding"})
    assert verdicts(client, first, 0) == (0, 1)
    client.patch(f"/api/v1/metrics/{second}", json={"role": "observational"})
    third = metric(client, "F", role="deciding")  # no result of it: not passed
    assert verdicts(client, first, 0) == (0, 0)
    for mid in (first, second, third):
        client.delete(f"/api/v1/metrics/{mid}")


def test_a_conversation_says_which_results_decide_it_and_recent_failures_name_only_those(client):  # noqa: F811
    decides, observes, off = metric(client, "Decides", role="deciding"), metric(client, "Observes"), metric(client, "Off", role="deciding")
    call_id = answered(client, *[(mid, {"passed": False, "metric_type": "llm_judge"}) for mid in (decides, observes, off)], started_at=utcnow() - timedelta(minutes=5))
    assert client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "Synthetic: the agent was rude."}).status_code == 200
    assert client.patch(f"/api/v1/metrics/{off}", json={"enabled": False}).status_code == 200

    def read() -> tuple:
        found = {s["metric_id"]: (s["counts"], s["decides"]) for s in client.get(f"/api/v1/calls/{call_id}").json()["scores"]}
        [row] = [f for f in client.get("/api/v1/monitor", params={"days": 7}).json()["recent_failures"] if f["id"] == call_id]
        return found, row["failed_metrics"]

    # an expert's review (no metric) decides too; a metric that is switched off does not
    assert read() == ({decides: (True, True), observes: (True, False), off: (False, False), None: (True, True)}, [str(decides), "SME review"])
    client.patch(f"/api/v1/metrics/{decides}", json={"role": "observational"})
    client.patch(f"/api/v1/metrics/{observes}", json={"role": "deciding"})
    found, named = read()
    assert (found[decides], found[observes], named) == ((True, False), (True, True), [str(observes), "SME review"])
    for mid in (decides, observes, off):
        client.delete(f"/api/v1/metrics/{mid}")


def test_the_list_the_loop_and_a_test_call_give_the_deciding_metric_as_the_reason(client):  # noqa: F811
    first, second, decides, off = metric(client, "First"), metric(client, "Second"), metric(client, "Decides", role="deciding"), metric(client, "Off", role="deciding")
    aid = own_agent(client, "voice")
    call_id = answered(client, *[(mid, {"passed": False, "metric_type": "llm_judge"}) for mid in (first, second, decides, off)], agent_id=aid, started_at=utcnow() - timedelta(minutes=5))
    assert client.patch(f"/api/v1/metrics/{off}", json={"enabled": False}).status_code == 200
    with session_scope() as db:
        db.add(SimRun(project_id=db.get(CallLog, call_id).project_id, agent_id=aid, environment="production", purpose="manual", scenario="", script=["Hello"], variables={},
                      status="done", call_log_id=call_id))

    def read() -> tuple:
        [listed] = [c for c in client.get("/api/v1/calls", params={"agent_id": aid}).json() if c["id"] == call_id]
        [looped] = [c for c in client.get("/api/v1/loop/items", params={"agent_id": aid}).json()["items"] if c["id"] == call_id]
        [sim] = client.get(f"/api/v1/agents/{aid}/simulations").json()
        return listed["failed_metrics"], looped["failed_metrics"], looped["progress"][0]["detail"], sim["call"]["failed_metrics"]

    # the list also names the metrics that only observe, after the one that failed the conversation
    assert read() == ([str(decides), str(first), str(second)], [str(decides)], f"Failed {decides}", [str(decides)])

    def asked() -> int:
        """How many questions one reading of the agent's test calls puts to Postgres."""
        sent: list[str] = []

        def look(conn, cursor, statement, *_rest) -> None:
            sent.append(statement)

        event.listen(engine_, "before_cursor_execute", look)
        try:
            assert client.get(f"/api/v1/agents/{aid}/simulations").status_code == 200
        finally:
            event.remove(engine_, "before_cursor_execute", look)
        return len(sent)

    one = asked()
    more = [answered(client, (decides, {"passed": False}), agent_id=aid, started_at=utcnow()) for _ in range(3)]
    with session_scope() as db:
        for cid in more:
            db.add(SimRun(project_id=db.get(CallLog, cid).project_id, agent_id=aid, environment="production", purpose="manual", scenario="", script=["Hello"], variables={},
                          status="done", call_log_id=cid))
    assert asked() == one  # not some for each test call: the page asks every 1.5 s while one runs
    for mid in (first, second, decides, off):
        client.delete(f"/api/v1/metrics/{mid}")


def test_a_conversation_an_issue_cites_that_nothing_failed_missed_its_metrics(client):  # noqa: F811
    observes, aid = metric(client, "Observes"), own_agent(client, "voice")
    call_id = answered(client, (observes, {"passed": False}), agent_id=aid, started_at=utcnow() - timedelta(minutes=5))
    with session_scope() as db:
        db.add(Issue(project_id=db.get(CallLog, call_id).project_id, agent_id=aid, title="t", cause="c", metric_id=observes, metric_name="m", status="open", evidence=[{"call_id": call_id}]))
    seen = client.get(f"/api/v1/loop/items/{call_id}").json()
    assert (seen["progress"][0]["detail"], seen["failed_metrics"]) == (f"Missed {observes}", [str(observes)])
    client.delete(f"/api/v1/metrics/{observes}")


def test_with_no_deciding_metric_expert_notes_are_counted_as_failed_and_no_pass_rate_is_given(client):  # noqa: F811
    mid = metric(client, "Told", role="informational")
    for days, intent, noted in ((0, "order", True), (0, "refund", False), (40, "order", True)):
        call_id = answered(client, (mid, {"passed": True}), started_at=utcnow() - timedelta(days=days, minutes=5), metadata={"intent": intent})
        if noted:
            assert client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "Synthetic: the agent was rude."}).status_code == 200

    def read() -> tuple:
        page = client.get("/api/v1/monitor", params={"days": 30}).json()
        rows = [*page["daily"], *page["by_agent"], *[a["previous"] for a in page["by_agent"]], *[v for b in page["breakdowns"] for v in b["values"]]]
        assert page["breakdowns"] and page["by_agent"]
        totals = page["totals"]
        return totals["failed"], (totals["pass_rate"], totals["rate_low"], totals["rate_high"]), page["previous"]["pass_rate"], {r["pass_rate"] for r in rows}

    assert read() == (1, (None, None, None), None, {None})
    assert client.patch(f"/api/v1/metrics/{mid}", json={"role": "deciding"}).status_code == 200
    failed, totals, previous, rows = read()
    assert (failed, totals, previous) == (1, (0.5, 0.5, 0.5), 0.0) and {0.0, 0.5, 1.0} <= rows
    client.delete(f"/api/v1/metrics/{mid}")


def six_passed_one_noted(client, role: str) -> int:  # noqa: F811
    """An agent with six conversations its metric passes, one of which an expert then fails; the agent."""
    mid, aid = metric(client, "Told", role=role), own_agent(client, "voice")
    calls = [answered(client, (mid, {"passed": True}), agent_id=aid, started_at=utcnow() - timedelta(minutes=5)) for _ in range(6)]
    assert client.post(f"/api/v1/calls/{calls[0]}/sme", json={"reason": "Synthetic: the agent was rude."}).status_code == 200
    return aid


def agent_rates(client, aid: int) -> list[tuple]:  # noqa: F811
    """What the list of agents and the agent's own page give: the two rates, and the counts beside them."""
    [listed] = [a for a in client.get("/api/v1/agents").json() if a["id"] == aid]
    fields = ("conversation_pass_rate", "recent_pass_rate", "scored_count", "recent_scored", "failed_count")
    return [tuple(a[f] for f in fields) for a in (listed, client.get(f"/api/v1/agents/{aid}").json())]


def test_with_no_deciding_metric_the_agents_pages_give_no_pass_rate(client):  # noqa: F811
    aid = six_passed_one_noted(client, "informational")
    assert agent_rates(client, aid) == [(None, None, 1, 1, 1)] * 2


def test_with_a_deciding_metric_the_agents_pages_give_the_pass_rate(client):  # noqa: F811
    aid = six_passed_one_noted(client, "deciding")
    assert agent_rates(client, aid) == [(5 / 6, 5 / 6, 6, 6, 1)] * 2


def two_agents(client) -> tuple[int, int]:  # noqa: F811
    """(A, B). The only Deciding metric is A's own, and passes A's conversation. None applies to B, whose conversations an
    informational metric scores: six now and one 40 days ago, of which an expert fails one of each."""
    a, b = own_agent(client, "voice"), own_agent(client, "voice")
    decides = metric(client, "Mine", role="deciding", agent_id=a)
    told = metric(client, "Told", role="informational")
    now, before = utcnow() - timedelta(minutes=5), utcnow() - timedelta(days=40)
    answered(client, (decides, {"passed": True}), agent_id=a, started_at=now, metadata={"intent": "order"})
    calls = [answered(client, (told, {"passed": True}), agent_id=b, started_at=at, metadata={"intent": intent})  # two values: a breakdown
             for at, intent in zip([now] * 6 + [before], ["order", "refund"] * 4)]
    for call_id in (calls[0], calls[-1]):
        assert client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "Synthetic: the agent was rude."}).status_code == 200
    return a, b


def monitor_page(client, **params) -> dict:  # noqa: F811
    return client.get("/api/v1/monitor", params={"days": 30, **params}).json()


def rates_of(page: dict) -> tuple[set, set]:
    """(the totals' rate and its bounds, every other rate of conversations on the page)."""
    totals = page["totals"]
    rows = [page["previous"], *page["daily"], *page["by_agent"], *[a["previous"] for a in page["by_agent"]], *[v for b in page["breakdowns"] for v in b["values"]]]
    assert page["daily"] and page["by_agent"]
    return {totals["pass_rate"], totals["rate_low"], totals["rate_high"]}, {r["pass_rate"] for r in rows}


def test_an_agent_no_deciding_metric_applies_to_has_no_pass_rate_on_the_agents_pages(client):  # noqa: F811
    a, b = two_agents(client)
    assert agent_rates(client, b) == [(None, None, 2, 1, 2)] * 2
    assert agent_rates(client, a) == [(1.0, 1.0, 1, 1, 0)] * 2

    metric(client, "Everyone's", role="deciding")  # one for all agents counts for every agent
    assert [r[:2] for r in agent_rates(client, b)] == [(0.0, 0.0)] * 2


def test_monitor_gives_no_pass_rate_in_the_row_of_an_agent_no_deciding_metric_applies_to(client):  # noqa: F811
    a, b = two_agents(client)
    page = monitor_page(client)
    rows = {r["agent_id"]: (r["pass_rate"], r["previous"]["pass_rate"], r["failed"]) for r in page["by_agent"]}
    assert rows[b] == (None, None, 1) and rows[a] == (1.0, None, 0)
    assert (page["totals"]["pass_rate"], page["totals"]["failed"], page["deciding_metrics"]) == (0.5, 1, 1)  # the project's, as they were


def test_monitor_filtered_to_an_agent_no_deciding_metric_applies_to_gives_no_pass_rate_anywhere(client):  # noqa: F811
    a, b = two_agents(client)
    page = monitor_page(client, agent_id=b)
    assert page["breakdowns"] and rates_of(page) == ({None}, {None})
    assert (page["totals"]["failed"], page["deciding_metrics"]) == (1, 0)

    page = monitor_page(client, agent_id=a)
    totals, rows = rates_of(page)
    assert page["totals"]["pass_rate"] == 1.0 and None not in totals and 1.0 in rows and page["deciding_metrics"] == 1


def test_a_role_chosen_in_the_editor_keeps_the_scoring_version(client):  # noqa: F811
    """The editor saves the whole definition with the role, for every metric a new project starts with."""
    metric(client, "Edited")
    listed = client.get("/api/v1/metrics").json()
    assert len(listed) > 1
    sent = ("name", "description", "category", "agent_id", "type", "eval_type", "enum_values", "prompt", "criteria", "code", "trigger",
            "trigger_prompt", "trigger_code", "pass_condition", "model", "enabled")
    for m in listed:
        for role in ("deciding", "observational"):
            saved = client.patch(f"/api/v1/metrics/{m['id']}", json={**{k: m[k] for k in sent}, "role": role})
            assert saved.status_code == 200, saved.text
            assert (saved.json()["role"], saved.json()["scoring"]["version"]) == (role, m["scoring"]["version"]), m["name"]


def test_an_informational_metric_gives_values_and_no_pass_or_fail(client):  # noqa: F811
    mid = metric(client, "Info")
    call_id = answered(client, (mid, {"passed": False, "value": False}))

    def shown() -> tuple:
        [result] = [s for s in client.get(f"/api/v1/calls/{call_id}").json()["scores"] if s["metric_id"] == mid]
        return result["value"], result["passed"], result["state"]

    assert shown() == (False, False, "fail")
    assert client.patch(f"/api/v1/metrics/{mid}", json={"role": "informational"}).json()["pass_rule"] == "informational"
    assert shown() == (False, None, "pass")
    client.patch(f"/api/v1/metrics/{mid}", json={"role": "observational"})
    assert shown() == (False, False, "fail")


def test_a_role_change_writes_no_result_and_what_was_scored_as_informational_still_fails_later(client):  # noqa: F811
    """A row keeps what the pass rule said; the metric's role now says whether that is shown, counted and decides."""
    mid = metric(client, "Kept", role="informational")
    call_id = answered(client, (mid, {"passed": False, "value": False}))
    ref = conversations.ref_of(stored(call_id))

    def rows() -> list:
        return [(r.state, r.has_rule, r.created_at) for r in analytics_store.read_scores([ref], metric_ids=[mid])[call_id]]

    def listed() -> list:
        [item] = [i for i in client.get("/api/v1/calls", params={"paged": True, "limit": 200}).json()["items"] if i["id"] == call_id]
        return item["failed_metrics"]

    kept = rows()
    assert verdicts(client, mid, call_id) == (0, 0) and listed() == [] and outcome(call_id) == (None, 0)
    client.patch(f"/api/v1/metrics/{mid}", json={"role": "deciding"})
    assert verdicts(client, mid, call_id) == (0, 1) and listed() == [str(mid)] and outcome(call_id) == (False, 0)
    client.patch(f"/api/v1/metrics/{mid}", json={"role": "informational"})
    assert verdicts(client, mid, call_id) == (0, 0) and listed() == [] and rows() == kept
    client.delete(f"/api/v1/metrics/{mid}")


def test_a_conversation_without_a_result_is_overdue_half_an_hour_after_it_came(client):  # noqa: F811
    """Contract §11: one from before the metric is missing coverage, and is not overdue."""
    mid = metric(client, "Late")
    waited, older, fresh = (deliver(client.pid, conversation("api", f"late-{secrets.token_hex(3)}"), via="api") for _ in range(3))
    now = utcnow()
    with session_scope() as db:
        db.execute(update(Metric).where(Metric.id == mid).values(created_at=now - timedelta(hours=2)))
        for call_id, came in ((waited, now - timedelta(hours=1)), (older, now - timedelta(hours=3)), (fresh, now - timedelta(minutes=5))):
            db.execute(update(CallLog).where(CallLog.id == call_id).values(created_at=came))

    def found():
        with session_scope() as db:
            return score_store.counts(db, client.pid, [mid], STARTED - timedelta(days=1), STARTED + timedelta(days=1))[mid]

    assert (found().overdue, found().passed) == (1, 0) and found().eligible >= 3
    publish(client.pid, waited, metric_id=mid, metric_name="Late")
    assert (found().overdue, found().passed) == (0, 1)
    client.delete(f"/api/v1/metrics/{mid}")


def test_a_conversation_from_before_the_metric_was_switched_on_is_not_overdue(client):  # noqa: F811
    mid = metric(client, "Back on")
    earlier, later = (deliver(client.pid, conversation("api", f"on-{secrets.token_hex(3)}"), via="api") for _ in range(2))
    now = utcnow()
    with session_scope() as db:
        db.execute(update(Metric).where(Metric.id == mid).values(created_at=now - timedelta(hours=5), enabled=False))
        for call_id, came in ((earlier, now - timedelta(hours=3)), (later, now - timedelta(hours=1))):
            db.execute(update(CallLog).where(CallLog.id == call_id).values(created_at=came))

    def overdue() -> int:
        with session_scope() as db:
            return score_store.counts(db, client.pid, [mid], STARTED - timedelta(days=1), STARTED + timedelta(days=1))[mid].overdue

    assert client.patch(f"/api/v1/metrics/{mid}", json={"enabled": True}).status_code == 200
    assert overdue() == 0  # neither conversation was waiting for a result: it was off when they came
    with session_scope() as db:  # time passes: it was switched on two hours ago, between the two
        db.execute(update(Metric).where(Metric.id == mid).values(switched_on_at=now - timedelta(hours=2)))
    assert overdue() == 1
    client.delete(f"/api/v1/metrics/{mid}")


def test_switching_a_metric_on_for_one_agent_leaves_the_others_late(client):  # noqa: F811
    ours, other = (client.post("/api/v1/agents", json={"name": f"On {secrets.token_hex(3)}"}).json()["id"] for _ in range(2))
    mid = metric(client, "Per agent")
    now = utcnow()
    with session_scope() as db:
        db.execute(update(Metric).where(Metric.id == mid).values(created_at=now - timedelta(hours=5)))
    for agent_id in (ours, other):
        call_id = deliver(client.pid, conversation("api", f"per-{secrets.token_hex(3)}"), via="api")
        with session_scope() as db:
            db.execute(update(CallLog).where(CallLog.id == call_id).values(created_at=now - timedelta(hours=1), agent_id=agent_id))

    def overdue() -> int:
        with session_scope() as db:
            return score_store.counts(db, client.pid, [mid], STARTED - timedelta(days=1), STARTED + timedelta(days=1))[mid].overdue

    assert overdue() == 2
    for on in (False, True):
        assert client.put(f"/api/v1/agents/{other}/metrics/{mid}", json={"on": on}).status_code == 200
    assert overdue() == 1  # the other agent's older conversation was not waiting; ours still is
    for own_only in (True, False):
        assert client.put(f"/api/v1/agents/{other}/metrics-scope", json={"own_only": own_only}).status_code == 200
    assert overdue() == 1
    client.delete(f"/api/v1/metrics/{mid}")


def test_an_answer_the_judge_could_not_give_is_not_derivable(client):  # noqa: F811
    mid = metric(client, "Unsure", role="deciding")
    for reason, state in (("judge_uncertain", "not_derivable"), ("unverified_evidence", "not_derivable"), ("budget_exceeded", "not_derivable"),
                          ("runner_error", "error")):
        call_id = answered(client, (mid, {"status": "error", "passed": None, "details": {"reason_code": reason}}))
        [result] = [s for s in client.get(f"/api/v1/calls/{call_id}").json()["scores"] if s["metric_id"] == mid]
        assert result["state"] == state, reason
        assert outcome(call_id) == (None, 1)
    client.delete(f"/api/v1/metrics/{mid}")


def judge(client, model: str) -> None:  # noqa: F811
    changed = client.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "openai", "model": model}}})
    assert changed.status_code == 200, changed.text


def scoring_version(client, mid: int) -> int:  # noqa: F811
    return client.get(f"/api/v1/metrics/{mid}").json()["scoring"]["version"]


def test_labels_keep_the_scoring_version_and_a_change_of_measuring_starts_one(client):  # noqa: F811
    """Contract §5.2."""
    judge(client, "gpt-a")
    mid = metric(client, "Versioned")

    def after(**body) -> int:
        saved = client.patch(f"/api/v1/metrics/{mid}", json=body)
        assert saved.status_code == 200, saved.text
        return scoring_version(client, mid)

    first = scoring_version(client, mid)
    assert [after(name=f"Renamed {secrets.token_hex(3)}"), after(description="d"), after(category="Other"), after(role="deciding")] == [first] * 4
    second = after(uses_knowledge=True)
    third = after(type="extract_code", extraction=[{"name": "promised", "type": "date", "description": "the day"}], code="_result = True")
    assert first < second < third
    newest = client.get(f"/api/v1/metrics/{mid}/versions").json()[0]["snapshot"]
    assert (newest["category"], newest["role"], newest["uses_knowledge"]) == ("Other", "deciding", True)
    assert newest["judge"] == {"provider": "openai", "model": "gpt-a", "source": "project"}
    assert newest["extraction"] == [{"name": "promised", "type": "date", "description": "the day"}]
    client.patch(f"/api/v1/metrics/{mid}", json={"role": "observational"})


def test_a_new_default_judge_starts_a_new_version_of_the_metrics_that_follow_it(client):  # noqa: F811
    judge(client, "gpt-a")
    follows = metric(client, "Follows")
    own = metric(client, "Own", model={"provider": "openai", "model": "gpt-own"})
    code = metric(client, "Code", type="custom_code", code="_result = True")
    mids = (follows, own, code)
    before = [scoring_version(client, m) for m in mids]
    judge(client, "gpt-b")
    now = [scoring_version(client, m) for m in mids]
    assert now[0] > before[0] and now[1:] == before[1:]
    assert client.get(f"/api/v1/metrics/{follows}/versions").json()[0]["snapshot"]["judge"]["model"] == "gpt-b"
    judge(client, "gpt-b")  # nothing changed
    assert scoring_version(client, follows) == now[0]


def test_a_re_score_started_while_the_default_judge_changes_does_not_deadlock(client):  # noqa: F811
    """The re-score holds the metric and then adds a row naming the project; the judge change holds the project's row and then
    takes the metric."""
    judge(client, "gpt-a")
    mid = metric(client, "Rescored")
    with after_statement(r"FROM metrics\b.*FOR NO KEY UPDATE") as hold:
        starting = Work(lambda: client.post(f"/api/v1/metrics/{mid}/backfill", json={"calls": 5}))
        starting.reaches(hold)
        changing = Work(lambda: judge(client, "gpt-b"))
        assert changing.waits_or_ends()
        hold.go.set()
        assert starting.end().status_code == 200
        changing.end()
    assert client.get(f"/api/v1/metrics/{mid}/versions").json()[0]["snapshot"]["judge"]["model"] == "gpt-b"


@pytest.mark.parametrize("body", [{"prompt": "Did the agent help at all?"}, {"name": "Renamed"}], ids=["prompt", "rename"])
def test_an_edit_that_waited_behind_a_change_of_the_default_judge_records_the_new_judge(client, body):  # noqa: F811
    judge(client, "gpt-a")
    mid = metric(client, "Raced")
    with after_statement(r"FROM metrics\b.*FOR (NO KEY )?UPDATE") as hold:
        changing = Work(lambda: judge(client, "gpt-b"))
        changing.reaches(hold)
        editing = Work(lambda: client.patch(f"/api/v1/metrics/{mid}", json=body).raise_for_status())
        assert editing.waits_or_ends()
        hold.go.set()
        changing.end(), editing.end()
    assert client.get(f"/api/v1/metrics/{mid}/versions").json()[0]["snapshot"]["judge"]["model"] == "gpt-b"


def test_a_key_change_that_waited_behind_an_edit_giving_the_metric_its_own_model_writes_one_version(client):  # noqa: F811
    model_key(client, "openrouter", "router-a")
    mid = metric(client, "Raced")
    with after_statement(r"FROM metrics\b.*FOR (NO KEY )?UPDATE") as hold:
        editing = Work(lambda: client.patch(f"/api/v1/metrics/{mid}", json={"model": {"provider": "openrouter", "model": "own"}}).raise_for_status())
        editing.reaches(hold)
        saving = Work(lambda: model_key(client, "anthropic", "claude-a"))
        assert saving.waits_or_ends()
        hold.go.set()
        editing.end(), saving.end()
    with session_scope() as db:
        kept = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == mid).order_by(MetricVersion.version)).all()
        assert [v.snapshot["judge"]["model"] for v in kept] == ["router-a", "own"]


def test_a_key_change_after_a_release_moved_the_default_model_writes_the_new_default_down_too(client, monkeypatch):  # noqa: F811
    saved = client.post("/api/v1/credentials", json={"provider": "openrouter", "secret": "sk-synthetic"})  # no model chosen
    assert saved.status_code == 200, saved.text
    mid = metric(client, "Released")
    was = llm.DEFAULT_MODELS["judge"]["openrouter"]
    monkeypatch.setitem(llm.DEFAULT_MODELS["judge"], "openrouter", "released-default")
    model_key(client, "anthropic", "claude-a")
    with session_scope() as db:
        kept = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == mid).order_by(MetricVersion.version)).all()
        assert [v.snapshot["judge"]["model"] for v in kept] == [was, "released-default", "claude-a"]


@pytest.mark.parametrize("first", ["one metric", "back to the project's"])
def test_two_switches_of_metrics_on_for_one_agent_at_once_keep_both_switch_on_times(client, first):  # noqa: F811
    """The second case: the agent goes back to the project's metrics, all of them, while one is switched on for it."""
    aid = agent(client, "Switched")
    one, two = metric(client, "One"), metric(client, "Two")

    def switch(mid: int, on: bool) -> None:
        client.put(f"/api/v1/agents/{aid}/metrics/{mid}", json={"on": on}).raise_for_status()

    def scope(own_only: bool) -> None:
        client.put(f"/api/v1/agents/{aid}/metrics-scope", json={"own_only": own_only}).raise_for_status()

    switch(one, False), switch(two, False)
    if first != "one metric":
        scope(True)
    with after_statement(r"UPDATE agents SET") as hold:
        a = Work(lambda: switch(two, True) if first == "one metric" else scope(False))
        a.reaches(hold)
        b = Work(lambda: switch(one, True))
        assert b.waits_or_ends()
        hold.go.set()
        a.end(), b.end()
    with session_scope() as db:
        assert {str(one), str(two)} <= set(db.get_one(Agent, aid).metrics_on_at or {})


@pytest.mark.parametrize("first, second", [("key", "edit"), ("edit", "key"), ("key", "other key")])
def test_two_changes_of_a_metrics_versions_at_once_write_each_version_once(client, first, second):  # noqa: F811
    model_key(client, "openrouter", "router-a")
    mid = metric(client, "Raced")
    changes = {"key": lambda: model_key(client, "anthropic", "claude-a"), "other key": lambda: model_key(client, "anthropic", "claude-b"),
               "edit": lambda: client.patch(f"/api/v1/metrics/{mid}", json={"prompt": "Did the agent help at all?"}).raise_for_status()}
    with after_statement(r"FROM metrics\b.*FOR (NO KEY )?UPDATE") as hold:
        one = Work(changes[first])
        one.reaches(hold)
        two = Work(changes[second])
        assert two.waits_or_ends()
        hold.go.set()
        one.end(), two.end()
    with session_scope() as db:
        kept = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == mid).order_by(MetricVersion.version)).all()
        assert [v.version for v in kept] == list(range(1, len(kept) + 1)) and len(kept) == 3
        newest = kept[-1].snapshot  # and neither change was lost
        assert newest["judge"]["model"] == ("claude-b" if second == "other key" else "claude-a")
        assert newest["prompt"] == ("Did the agent help at all?" if "edit" in (first, second) else "Did the agent help?")


def test_restoring_a_version_from_before_a_field_was_kept_gives_the_field_its_default(client):  # noqa: F811
    mid = metric(client, "Restored")
    assert client.patch(f"/api/v1/metrics/{mid}", json={"prompt": "Did the agent help at all?"}).status_code == 200
    with session_scope() as db:
        oldest = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == mid).order_by(MetricVersion.version)).first()
        oldest.snapshot = {k: v for k, v in oldest.snapshot.items() if k not in ("uses_knowledge", "extraction", "category")}
        version = oldest.version
    assert client.patch(f"/api/v1/metrics/{mid}", json={"uses_knowledge": True}).status_code == 200
    restored = client.post(f"/api/v1/metrics/{mid}/versions/{version}/restore")
    assert restored.status_code == 200, restored.text
    assert (restored.json()["uses_knowledge"], restored.json()["category"]) == (False, "")


def test_a_provider_key_that_changes_the_default_judge_starts_a_new_version(client):  # noqa: F811
    """Contract §5.2: the default judge is read from the project's keys, so saving or removing one can change it."""
    def key(provider: str, name: str, model: str) -> int:
        saved = client.post("/api/v1/credentials", json={"provider": provider, "name": name, "secret": "sk-synthetic", "meta": {"model": model}})
        assert saved.status_code == 200, saved.text
        return saved.json()["id"]

    key("openrouter", "default", "router-a")
    mid = metric(client, "Keyed")
    seen = [scoring_version(client, mid)]

    def judged_by() -> str:
        seen.append(scoring_version(client, mid))
        return client.get(f"/api/v1/metrics/{mid}/versions").json()[0]["snapshot"]["judge"]["model"]

    added = key("anthropic", "default", "claude-a")  # earlier in LLM_PROVIDERS, so it judges now
    assert judged_by() == "claude-a" and seen[-1] > seen[-2]
    key("anthropic", "default", "claude-b")  # edited
    assert judged_by() == "claude-b" and seen[-1] > seen[-2]
    key("anthropic", "second", "claude-c")  # not the one that judges
    assert judged_by() == "claude-b" and seen[-1] == seen[-2]
    assert client.delete(f"/api/v1/credentials/{added}").status_code == 200
    assert judged_by() == "claude-c" and seen[-1] > seen[-2]


def model_key(client, provider: str, model: str) -> int:  # noqa: F811
    saved = client.post("/api/v1/credentials", json={"provider": provider, "secret": "sk-synthetic", "meta": {"model": model}})
    assert saved.status_code == 200, saved.text
    return saved.json()["id"]


@pytest.mark.parametrize("start", ["never edited", "made with the key", "made with no key", "provider chosen, no model"])
def test_a_time_without_a_model_key_starts_no_scoring_version_and_hides_no_change_of_judge(client, start):  # noqa: F811
    mid = metric(client, "Keyless") if start == "made with no key" else 0
    key = model_key(client, "anthropic", "claude-a")
    if start == "provider chosen, no model":
        assert client.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "anthropic"}}}).status_code == 200
    mid = mid or metric(client, "Keyed")
    if start == "never edited":  # as a starter metric: no version row
        with session_scope() as db:
            db.execute(text("DELETE FROM metric_versions WHERE metric_id = :m"), {"m": mid})
    first = scoring_version(client, mid)

    def versions() -> int:
        return len(client.get(f"/api/v1/metrics/{mid}/versions").json())

    def renamed() -> int:
        assert client.patch(f"/api/v1/metrics/{mid}", json={"name": f"Renamed {secrets.token_hex(3)}"}).status_code == 200
        return scoring_version(client, mid)

    assert client.delete(f"/api/v1/credentials/{key}").status_code == 200
    assert (scoring_version(client, mid), renamed()) == (first, first), "no key: nothing judges, so nothing changed"
    kept = versions()
    key = model_key(client, "anthropic", "claude-a")
    assert (scoring_version(client, mid), versions(), renamed()) == (first, kept, first), "the same judge is back"

    assert client.delete(f"/api/v1/credentials/{key}").status_code == 200
    if start == "provider chosen, no model":
        model_key(client, "anthropic", "claude-z")
    else:
        model_key(client, "openai", "gpt-b")
    second = scoring_version(client, mid)
    assert second > first, "another model judges than the one before the key went"
    assert renamed() == second


def test_a_metric_made_before_the_first_key_still_keeps_two_judges_apart(client):  # noqa: F811
    mid = metric(client, "Early")
    model_key(client, "anthropic", "claude-a")
    first = scoring_version(client, mid)
    model_key(client, "anthropic", "claude-b")  # the key is edited: no version names claude-a yet
    assert scoring_version(client, mid) > first


def rescoring(pid: int, **scope) -> int:
    """A re-score's row as its jobs find it."""
    with session_scope() as db:
        run = EvalRun(project_id=pid, kind=EvalRunKind.RESCORE, status=EvalRunStatus.RUNNING, engine_version="1", metric_versions={},
                      scope={"metric_id": 0, "given": [], "finished": [], "failed": 0, **scope})
        db.add(run)
        db.flush()
        return run.id


def scope_of(run_id: int) -> tuple[str, dict]:
    with session_scope() as db:
        run = db.get_one(EvalRun, run_id)
        return run.status, dict(run.scope)


def test_a_finished_job_that_runs_again_after_its_step_neither_pays_nor_moves_the_run_on(client, monkeypatch):  # noqa: F811
    call_id = deliver(client.pid, conversation("api", f"again-{secrets.token_hex(3)}"), via="api")
    run_id = rescoring(client.pid, call_ids=[call_id, call_id + 1], done=1)  # its step is over
    asked = []

    async def judged(*args):
        asked.append(args)

    monkeypatch.setattr(rescore.engine, "evaluate_call", judged)
    asyncio.run(rescore.score(run_id, call_id, []))
    rescore.score_stopped(run_id, call_id, False)
    status, scope = scope_of(run_id)
    assert (asked, status, scope["done"], scope["finished"]) == ([], "running", 1, [])


def test_a_store_that_was_away_once_is_not_blamed_for_a_later_failure(client, monkeypatch):  # noqa: F811
    call_id = deliver(client.pid, conversation("api", f"away-{secrets.token_hex(3)}"), via="api")
    run_id = rescoring(client.pid, call_ids=[call_id, call_id + 1], given=[call_id, call_id + 1])
    failures = [AnalyticsUnavailable("away"), RuntimeError("the judge said nothing")]

    async def judged(*args):
        raise failures.pop(0)

    monkeypatch.setattr(rescore.engine, "evaluate_call", judged)
    with pytest.raises(AnalyticsUnavailable):
        asyncio.run(rescore.score(run_id, call_id, []))
    asyncio.run(rescore.score(run_id, call_id, []))
    status, scope = scope_of(run_id)
    assert (status, scope["failed"], scope["finished"], scope["away"]) == ("running", 1, [call_id], [])


def counting_judge(monkeypatch) -> list[str]:
    """Stands in for the judge model: every prompt it is asked is kept."""
    asked: list[str] = []

    async def said(cfg, messages, tools=None, **kwargs):
        asked.append(told(messages))
        return judged(True, "Synthetic verdict.")

    monkeypatch.setattr(judge_module, "chat_turn", said)
    monkeypatch.setattr(stack, "judge_llm", lambda db, project, override=None: llm.LLMConfig("mock", "mock"))
    return asked


def test_a_re_score_that_is_tried_again_does_not_ask_the_judge_twice(client, monkeypatch):  # noqa: F811
    """The store goes away after the judge answered and before the job is done: the job is tried again."""
    mid = metric(client, "Once")
    call_id = deliver(client.pid, conversation("api", f"once-{secrets.token_hex(3)}"), via="api")
    run_id = rescoring(client.pid, call_ids=[call_id, call_id + 1], given=[call_id, call_id + 1])
    asked = counting_judge(monkeypatch)
    mirror, away = engine.mirror_results, [AnalyticsUnavailable("away")]

    def mirrored(*args):
        if away:
            raise away.pop()
        mirror(*args)

    monkeypatch.setattr(engine, "mirror_results", mirrored)
    with pytest.raises(AnalyticsUnavailable):
        asyncio.run(rescore.score(run_id, call_id, [mid]))
    asyncio.run(rescore.score(run_id, call_id, [mid]))
    assert len(asked) == 1, "the retried job paid the judge again"
    [shown] = [r for r in client.get(f"/api/v1/calls/{call_id}").json()["scores"] if r["metric_id"] == mid]
    assert shown["passed"] is True and shown["details"]["context_sha256"]
    assert scope_of(run_id)[1]["finished"] == [call_id]


def test_a_trial_of_a_metric_is_judged_on_what_the_conversation_ran_on(client, monkeypatch):  # noqa: F811
    mine = agent(client, "Ran", provider="custom", channel="chat", description="PROMPT-OF-THE-DAY")
    call_id = deliver(client.pid, conversation("api", f"trial-{secrets.token_hex(3)}", agent_id=mine), via="api")
    assert client.patch(f"/api/v1/agents/{mine}", json={"description": "PROMPT-OF-TODAY"}).status_code == 200
    asked = counting_judge(monkeypatch)

    draft = {"name": "Trial", "slug": "trial", "type": "llm_judge", "eval_type": "binary", "prompt": "Did the agent help?"}
    [result] = asyncio.run(engine.preview(client.pid, draft, [call_id]))
    assert result["details"]["context"] == "call_time" and result["details"]["context_sha256"]
    assert "PROMPT-OF-THE-DAY" in asked[0] and "PROMPT-OF-TODAY" not in asked[0]


def test_an_informational_metrics_errors_leave_nothing_undecided_and_fire_no_alert(client):  # noqa: F811
    """Contract §6: no pass or fail and no alert. A rate's bounds are for its colour, and it has none."""
    mid = metric(client, "Mood")
    for result in ({"status": "ok", "passed": False, "value": False}, {"status": "error", "passed": None, "value": None}):
        call_id = deliver(client.pid, conversation("api", f"mood-{secrets.token_hex(3)}").model_copy(update={"started_at": utcnow()}), via="api")
        with session_scope() as db:
            call = db.get_one(CallLog, call_id)
            call.status = CallStatus.COMPLETED
            row = {"metric_id": mid, "metric_name": "Mood", "eval_type": "binary", **result}
            score_store.add_result(db, project_id=client.pid, call_log_id=call_id, **row)
            score_store.publish_results(db, call, [{"metric_version": 1, **row}], score_store.manual_run(db, client.pid))
    made = client.post("/api/v1/alerts", json={"metric_id": mid, "threshold": 0.9, "min_evaluations": 1})
    assert made.json()["status"] == "breached", made.text
    with session_scope() as db:
        db.get_one(AlertRule, made.json()["id"]).webhook_url = "https://hooks.example.test/alert"

    def row_and_alert() -> tuple[dict, dict]:
        shown = client.get("/api/v1/monitor", params={"agent_id": "all"}).json()
        [row] = [m for m in shown["metrics"] if m["metric_id"] == mid]
        [alert] = [a for a in client.get("/api/v1/alerts").json() if a["id"] == made.json()["id"]]
        return row, alert

    row, _ = row_and_alert()
    assert (row["has_rule"], row["rate_low"], row["rate_high"]) == (True, 0.0, 0.5)

    assert client.patch(f"/api/v1/metrics/{mid}", json={"role": "informational"}).status_code == 200
    row, alert = row_and_alert()
    assert (row["has_rule"], row["rate_low"], row["rate_high"], row["passed"], row["failed"], row["errors"]) == (False, None, None, 0, 0, 1)
    assert (alert["status"], alert["current"]["pass_rate"]) == ("metric_off", None) and "informational" in alert["reason"]
    alert_service.evaluate(client.pid)
    with session_scope() as db:
        assert not db.scalar(text("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'deliver_alert' AND (args->>'alert_id')::int = :id")
                             .bindparams(id=made.json()["id"]))
    client.delete(f"/api/v1/metrics/{mid}")
