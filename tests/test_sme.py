# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""SME review: an expert's note fails a conversation, notes become memory, memory reaches the judge."""
import secrets

import pytest
from background import score_again, worker  # noqa: F401
from app import fixer, loop_stages, memory
from app.db import session_scope
from app.eval import judge
from app.main import app
from app.models import CallLog, Issue, Memory, Metric, Score
from fastapi.testclient import TestClient
from both_stores import copy_to_clickhouse
from conftest import sign_in
from model_server import judged, told

TRANSCRIPT = [
    {"role": "agent", "content": "Hello, this is Acme Collections.", "start_time": 0, "end_time": 4},
    {"role": "caller", "content": "I lost my job last month.", "start_time": 5, "end_time": 7},
    {"role": "agent", "content": "Policy is full payment before the due date.", "start_time": 9, "end_time": 13},
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, name="Asha")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def make_call(client, agent_id=None):
    """A conversation whose only metric passed, inserted straight into the database. Returns (call id, metric id)."""
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        metric = Metric(project_id=project_id, agent_id=agent_id, name=f"Polite {secrets.token_hex(3)}", slug=f"sme_{secrets.token_hex(3)}",
                        type="llm_judge", eval_type="binary", prompt="Was the agent polite?", pass_condition={"op": "==", "value": True}, role="deciding")
        db.add(metric)
        db.flush()
        call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"sme-{secrets.token_hex(4)}", status="completed",
                       success=True, transcript=TRANSCRIPT, duration_s=13)
        db.add(call)
        db.flush()
        db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=metric.id, metric_name=metric.name, metric_slug=metric.slug,
                     metric_type="llm_judge", eval_type="binary", status="ok", value=True, passed=True))
        return call.id, metric.id


def make_agent(client, name):
    return client.post("/api/v1/agents", json={"name": name, "provider": "vapi", "description": "Collections agent."}).json()["id"]


def sme_scores(client, call_id):
    return [s for s in client.get(f"/api/v1/calls/{call_id}").json()["scores"] if s["metric_slug"] == "sme_review"]


def test_note_fails_the_conversation_and_survives_rescoring(client):
    agent_id = make_agent(client, "SME agent one")
    call_id, metric_id = make_call(client, agent_id)
    assert client.get(f"/api/v1/calls/{call_id}").json()["success"] is True
    assert client.get(f"/api/v1/calls/{call_id}/sme").json() == {"notes": []}

    assert client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "   "}).status_code == 422
    made = client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "The caller said they lost their job and the agent quoted policy."})
    assert made.status_code == 200, made.text
    note = made.json()["note"]
    assert made.json()["success"] is False and note["author"] == "Asha" and note["agent_name"] == "SME agent one"

    call = client.get(f"/api/v1/calls/{call_id}").json()
    assert call["success"] is False
    [score] = sme_scores(client, call_id)
    assert (score["metric_id"], score["metric_name"], score["metric_type"], score["passed"], score["value"]) == (None, "SME review", "sme", False, False)
    assert "lost their job" in score["explanation"]
    assert "SME review" in next(c for c in client.get("/api/v1/calls").json() if c["id"] == call_id)["failed_metrics"]

    # scoring again replaces the metric's verdict (the mock judge passes it) but not the expert's
    rescored = score_again(client, call_id, metric_ids=[metric_id])
    assert rescored["status"] == "completed" and rescored["success"] is False
    assert len(sme_scores(client, call_id)) == 1

    # with only the expert's verdict removed, the conversation would pass again
    quick = make_call(client, make_agent(client, "SME quick"))[0]  # an agent with no other Deciding metric
    only = client.post(f"/api/v1/calls/{quick}/sme", json={"reason": "Wrong tone."}).json()["note"]
    assert client.get(f"/api/v1/calls/{quick}").json()["success"] is False
    assert client.delete(f"/api/v1/sme/{only['id']}").json() == {"ok": True, "success": True}

    # a full re-score (every project metric) keeps the expert's verdict too
    assert score_again(client, call_id)["success"] is False
    assert len(sme_scores(client, call_id)) == 1

    # a second note is folded into the same score
    second = client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "No hardship plan was offered."}).json()["note"]
    [score] = sme_scores(client, call_id)
    assert "lost their job" in score["explanation"] and "hardship plan" in score["explanation"]
    assert [n["id"] for n in client.get(f"/api/v1/calls/{call_id}/sme").json()["notes"]] == [note["id"], second["id"]]
    assert client.get(f"/api/v1/sme/notes?agent_id={agent_id}").json()["total"] == 2

    # removing one keeps the verdict, removing the last restores what the metrics said
    assert client.delete(f"/api/v1/sme/{second['id']}").json() == {"ok": True, "success": False}
    decided = [s["passed"] for s in client.get(f"/api/v1/calls/{call_id}").json()["scores"] if s["metric_id"] == metric_id and s["status"] == "ok" and s["passed"] is not None]  # the Deciding one
    assert decided and client.delete(f"/api/v1/sme/{note['id']}").json() == {"ok": True, "success": all(decided)}
    assert sme_scores(client, call_id) == [] and client.get(f"/api/v1/calls/{call_id}").json()["success"] is all(decided)
    assert client.delete(f"/api/v1/sme/{note['id']}").status_code == 404


def test_optimize_writes_a_batch_and_switches_the_previous_one_off(client):
    agent_id = make_agent(client, "SME agent two")
    assert client.post("/api/v1/memories/optimize", json={"agent_id": agent_id}).status_code == 422  # no notes yet
    assert client.get(f"/api/v1/memories?agent_id={agent_id}").json() == {"items": [], "notes": 0, "new_notes": 0, "generated_at": None}

    first, _ = make_call(client, agent_id)
    second, _ = make_call(client, agent_id)
    a = client.post(f"/api/v1/calls/{first}/sme", json={"reason": "Never quote policy to a caller in hardship."}).json()["note"]
    b = client.post(f"/api/v1/calls/{second}/sme", json={"reason": "never quote policy to a caller in hardship"}).json()["note"]
    assert client.get(f"/api/v1/memories?agent_id={agent_id}").json()["new_notes"] == 2

    out = client.post("/api/v1/memories/optimize", json={"agent_id": agent_id})
    assert out.status_code == 200, out.text
    body = out.json()
    assert body["created"] == 1 and body["new_notes"] == 0 and body["generated_at"]
    [mem] = body["items"]
    assert mem["batch"] == 1 and mem["enabled"] is True and mem["agent_id"] == agent_id and mem["agent_name"] == "SME agent two"
    assert sorted(mem["note_ids"]) == [a["id"], b["id"]] and mem["notes"] == 2

    third, _ = make_call(client, agent_id)
    c = client.post(f"/api/v1/calls/{third}/sme", json={"reason": "Offer a payment plan before ending the call."}).json()["note"]
    assert client.get(f"/api/v1/memories?agent_id={agent_id}").json()["new_notes"] == 1
    again = client.post("/api/v1/memories/optimize", json={"agent_id": agent_id}).json()
    assert again["created"] == 2 and {m["batch"] for m in again["items"]} == {2} and all(m["enabled"] for m in again["items"])
    with session_scope() as db:
        old = db.get(Memory, mem["id"])
        assert old is not None and old.enabled is False and old.batch == 1

    # switching one off takes it out of the guidance; editing keeps it
    plan = next(m for m in again["items"] if c["id"] in m["note_ids"])
    with session_scope() as db:
        project_id = db.get(Memory, plan["id"]).project_id
        assert "payment plan" in memory.guidance(db, project_id, agent_id, "judge")
        assert "payment plan" in memory.guidance(db, project_id, agent_id, "agent")
    assert client.patch(f"/api/v1/memories/{plan['id']}", json={"enabled": False}).json()["enabled"] is False
    with session_scope() as db:
        text = memory.guidance(db, project_id, agent_id, "judge")
        assert "payment plan" not in text and text.startswith("- ")
        assert memory.guidance(db, project_id, None, "judge") == ""  # another scope sees nothing
    edited = client.patch(f"/api/v1/memories/{plan['id']}", json={"enabled": True, "text": "Offer a plan first.", "applies_to": "agent"}).json()
    assert (edited["text"], edited["applies_to"]) == ("Offer a plan first.", "agent")
    with session_scope() as db:
        assert "Offer a plan first." not in memory.guidance(db, project_id, agent_id, "judge")
        assert "Offer a plan first." in memory.guidance(db, project_id, agent_id, "agent")
    assert client.patch(f"/api/v1/memories/{plan['id']}", json={"applies_to": "everyone"}).status_code == 422

    # a memory whose only note is removed is switched off
    assert client.delete(f"/api/v1/sme/{c['id']}").status_code == 200
    with session_scope() as db:
        assert db.get(Memory, plan["id"]).enabled is False
    assert client.delete(f"/api/v1/memories/{plan['id']}").json() == {"ok": True}


def test_model_output_is_checked_against_the_notes(client, monkeypatch):
    """With a real model the reply is trusted only as far as it cites notes that exist."""
    agent_id = make_agent(client, "SME agent three")
    call_id, _ = make_call(client, agent_id)
    note = client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "The agent hung up while the caller was talking."}).json()["note"]
    seen = {}

    async def fake_distil(notes, existing, agent, llm):
        seen["notes"], seen["agent"] = notes, agent
        return [
            {"text": "Do not end a call while the caller is speaking.", "applies_to": "judge", "note_ids": [note["id"], 999999]},
            {"text": "Made up, cites nothing real.", "applies_to": "both", "note_ids": [999999]},
            {"text": "", "note_ids": [note["id"]]},
        ]

    monkeypatch.setattr(memory, "distil", fake_distil)
    monkeypatch.setattr(memory, "_mock_memories", lambda notes: (_ for _ in ()).throw(AssertionError("the mock path must not run")))
    with session_scope() as db:
        project_id = db.get(CallLog, call_id).project_id

        class Real:
            provider = "anthropic"

        import asyncio

        created = asyncio.run(memory.optimize(db, project_id, agent_id, Real()))
        assert [(m.text, m.applies_to, m.note_ids) for m in created] == [("Do not end a call while the caller is speaking.", "judge", [note["id"]])]
    assert seen["agent"]["name"] == "SME agent three"
    assert seen["notes"][0]["id"] == note["id"] and "Caller: I lost my job" in seen["notes"][0]["excerpt"]
    assert seen["notes"][0]["failed_metrics"] == []  # the expert's own verdict is not listed as a failed metric
    with session_scope() as db:
        assert "caller is speaking" in memory.guidance(db, project_id, agent_id, "judge")
        assert memory.guidance(db, project_id, agent_id, "agent") == ""


def test_judge_sees_the_guidance_only_when_there_is_memory(client, monkeypatch):
    prompts = []

    async def spy(llm, messages, tools=None, **kw):
        prompts.append(told(messages[1:]))
        return judged()

    monkeypatch.setattr(judge, "chat_turn", spy)
    agent_id = make_agent(client, "SME agent four")
    call_id, metric_id = make_call(client, agent_id)

    score_again(client, call_id, metric_ids=[metric_id])
    assert len(prompts) == 1 and "subject-matter experts" not in prompts[0]

    client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "Quoting policy to someone in hardship is a failure."})
    assert client.post("/api/v1/memories/optimize", json={"agent_id": agent_id}).status_code == 200
    score_again(client, call_id, metric_ids=[metric_id])
    assert "## Guidance from subject-matter experts" in prompts[1] and "Quoting policy to someone in hardship is a failure." in prompts[1]

    # another agent's conversations are judged without it
    other_call, other_metric = make_call(client, make_agent(client, "SME agent five"))
    score_again(client, other_call, metric_ids=[other_metric])
    assert "subject-matter experts" not in prompts[2]

    # a metric draft tried on the conversation gets the same guidance
    tried = client.post("/api/v1/metrics/preview", json={"metric": {"name": "Draft", "type": "llm_judge", "eval_type": "binary", "prompt": "Was it kind?"}, "call_ids": [call_id]})
    if tried.status_code == 200:
        assert "## Guidance from subject-matter experts" in prompts[-1]


def test_notes_and_memory_stay_inside_their_project(client):
    start = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent_id = make_agent(client, "SME agent six")
    call_id, _ = make_call(client, agent_id)
    note = client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "Wrong amount quoted."}).json()["note"]
    mem = client.post("/api/v1/memories/optimize", json={"agent_id": agent_id}).json()["items"][0]

    back = client.headers["cookie"]  # the home project's session
    sign_in(client, f"SME other {secrets.token_hex(3)}")
    try:
        assert client.get(f"/api/v1/calls/{call_id}/sme").status_code == 404
        assert client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "x"}).status_code == 404
        assert client.delete(f"/api/v1/sme/{note['id']}").status_code == 404
        assert client.get("/api/v1/sme/notes").json() == {"items": [], "total": 0, "summary": {"notes": 0, "checks": 0, "released": 0, "closed": 0}}
        assert client.get("/api/v1/memories").json()["items"] == []
        assert client.patch(f"/api/v1/memories/{mem['id']}", json={"enabled": False}).status_code == 404
        assert client.delete(f"/api/v1/memories/{mem['id']}").status_code == 404
        assert client.post("/api/v1/memories/optimize", json={"agent_id": agent_id}).status_code == 404
        assert client.post("/api/v1/memories/optimize", json={}).status_code == 422  # nothing to learn from here
    finally:
        client.headers["cookie"] = back
    assert client.get(f"/api/v1/sme/notes?agent_id={agent_id}").json()["total"] == 1
    assert client.get(f"/api/v1/memories?agent_id={agent_id}").json()["items"][0]["enabled"] is True


@pytest.fixture
def stub_fixer(monkeypatch):
    """The fixer is an LLM; stubbed as in test_loop_stages so the note can be driven through every milestone."""

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        return [{"cause": "no_hardship_plan", "title": "No hardship plan offered", "kind": "business", "metric_id": failed[0]["metric_id"],
                 "metric_name": failed[0]["metric_name"], "quote": TRANSCRIPT[2]["content"], "span": "00:09", "note": "Quoted policy."}]

    async def propose(prompt, issues, llm, guidance=""):
        return [{"issue_id": issues[0].id, "before": "", "after": "Offer a hardship plan when the caller cannot pay."}], "One clause."

    async def test(db, calls, controls, issues, prompt, llm):
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in issues]
        return {"call_ids": [c.id for c in calls], "control_ids": [c.id for c in controls], "rows": rows,
                "controls": {"passed": len(controls), "total": len(controls), "regressions": []}}

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", test)


def live_pass(client, agent_id, metric_id):
    """A production conversation after the release that passes the expert check."""
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        call = CallLog(project_id=project_id, agent_id=agent_id, source="seed", external_id=f"live-{secrets.token_hex(4)}", status="completed",
                       success=True, transcript=TRANSCRIPT, duration_s=13)
        db.add(call)
        db.flush()
        db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=metric_id, metric_name="check", metric_type="llm_judge", eval_type="binary",
                     status="ok", value=True, passed=True))


def test_a_note_shows_its_way_round_the_loop_until_it_is_closed(client, stub_fixer):
    agent_id = make_agent(client, "SME agent journey")
    call_id, _ = make_call(client, agent_id)
    reason = "The caller lost their job and the agent quoted policy. It must offer a hardship plan."
    note_id = client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": reason}).json()["note"]["id"]
    loose_call, _ = make_call(client)  # no agent: nothing to follow
    loose = client.post(f"/api/v1/calls/{loose_call}/sme", json={"reason": "Rude."}).json()["note"]

    def mine():
        body = client.get(f"/api/v1/sme/notes?agent_id={agent_id}").json()
        [note] = [n for n in body["items"] if n["id"] == note_id]
        return note, body["summary"]

    # written, not analyzed yet: flagged, waiting for a root cause, no check
    note, summary = mine()
    assert (note["check"], note["issue"], note["position"]) == (None, None, "rca")
    assert [s["key"] for s in note["progress"]] == ["flagged", "rca", "replay", "released", "confirmed"] and note["progress"][0]["status"] == "complete"
    assert summary == {"notes": 1, "checks": 0, "released": 0, "closed": 0}
    everyone = {n["id"]: n for n in client.get("/api/v1/sme/notes").json()["items"]}
    assert {k: everyone[loose["id"]][k] for k in ("check", "issue", "progress", "position")} == {"check": None, "issue": None, "progress": None, "position": None}
    assert client.get(f"/api/v1/calls/{loose_call}/sme").json()["notes"][0]["position"] is None

    # analyzed: the note became an expert check and an issue on it
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    note, summary = mine()
    assert note["check"]["name"] == "Expert check: The caller lost their job and the agent quoted policy"
    assert note["issue"] == {"id": note["issue"]["id"], "title": "No hardship plan offered", "status": "open"} and note["position"] == "replay"
    assert summary == {"notes": 1, "checks": 1, "released": 0, "closed": 0}

    # a fix drafted, replayed and through UAT: waiting for release
    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [note["issue"]["id"]]})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={})
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat", json={})
    note, summary = mine()
    assert note["position"] == "released" and summary["released"] == 0

    # released: watching live conversations
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 200
    note, summary = mine()
    assert note["position"] == "confirmed" and note["issue"]["status"] == "fixed"
    assert summary == {"notes": 1, "checks": 1, "released": 1, "closed": 0}

    # three live conversations pass the expert's check: closed
    for _ in range(3):
        live_pass(client, agent_id, note["check"]["metric_id"])
    loop_stages.sweep()  # what scoring does
    note, summary = mine()
    assert note["position"] == "closed" and note["issue"]["status"] == "verified" and all(s["status"] in ("complete", "passed") for s in note["progress"])
    assert summary == {"notes": 1, "checks": 1, "released": 1, "closed": 1}
    [on_call] = client.get(f"/api/v1/calls/{call_id}/sme").json()["notes"]
    assert {k: on_call[k] for k in ("check", "issue", "position")} == {k: note[k] for k in ("check", "issue", "position")}

    # online evals: the expert's verdict is counted as a failure but not listed as a metric at 0%
    copy_to_clickhouse(client.get("/api/v1/auth/me").json()["project"]["id"])
    mon = client.get(f"/api/v1/monitor?agent_id={agent_id}").json()
    assert "SME review" not in [m["name"] for m in mon["metrics"]] and mon["expert_failed"] == 1
    assert note["check"]["name"] in [m["name"] for m in mon["metrics"]] and mon["totals"]["failed"] >= 1
    assert any("SME review" in f["failed_metrics"] for f in mon["recent_failures"])

    # another project sees none of it
    start = client.get("/api/v1/auth/me").json()["project"]["id"]
    back = client.headers["cookie"]  # the home project's session
    sign_in(client, f"SME journey other {secrets.token_hex(3)}")
    try:
        assert client.get(f"/api/v1/sme/notes?agent_id={agent_id}").json() == {"items": [], "total": 0, "summary": {"notes": 0, "checks": 0, "released": 0, "closed": 0}}
        assert client.get(f"/api/v1/calls/{call_id}/sme").status_code == 404
    finally:
        client.headers["cookie"] = back


def test_a_new_note_shows_its_own_state_not_the_conversations_issues(client):
    """a conversation already cited by an issue of its agent got a new note; the note's card read "Fix failed",
    Root cause complete, while it said no root cause was found for the note. Until an issue is linked to the note,
    its card shows the note's own state: flagged, root cause next."""
    agent_id = make_agent(client, f"SME own state {secrets.token_hex(3)}")
    call_id, _ = make_call(client, agent_id)
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        db.add(Issue(project_id=project_id, agent_id=agent_id, title="Another fault", cause=f"c{secrets.token_hex(3)}", metric_name="Polite",
                     status="open", reopened=2, evidence=[{"call_id": call_id, "quote": "Policy is full payment", "span": "", "note": ""}]))
    note_id = client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "It ignored the hardship."}).json()["note"]["id"]
    for note in (next(n for n in client.get(f"/api/v1/sme/notes?agent_id={agent_id}").json()["items"] if n["id"] == note_id),
                 client.get(f"/api/v1/calls/{call_id}/sme").json()["notes"][0]):
        assert note["issue"] is None and note["position"] == "rca"
        assert [s["status"] for s in note["progress"]] == ["complete", "pending", "blocked", "blocked", "blocked"]
