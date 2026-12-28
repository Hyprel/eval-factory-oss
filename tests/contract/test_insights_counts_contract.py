# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Track 5b contract: the API answers the Insights list relies on, for the numbers it shows. Every answer pinned here exists on
main today; the screen (e2e/tests/x11-insights-list.spec.ts) is what changes. That the 3D cost view is gone from the source is
checked in tests/test_page_source.py.

The world has three questions' worth of callers: 12 who asked about a balance, 9 about a card, 6 about a transfer, 3 who said
nothing, one UAT call, and 5 conversations nobody has read yet. Their verdicts are made by real scores (`refresh_call_outcome`),
so a judge error is stored as an error and never as a pass or a fail."""
import hashlib
import json
import os
import secrets
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from app import insights
from app.db import session_scope
from app.main import app
from app.enums import Fit
from app.insights_models import InsightItem
from app.models import CallLog, Score, utcnow
from app.services.scores import refresh_call_outcome
from background import worker  # noqa: F401
from conftest import sign_in
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "e2e" / "fixtures" / "insights-list" / "world.json"

TOPICS = {
    "balance": "I would like to know the balance on my account, number {n}",
    "card": "My card was taken at a shop and I need it stopped, reference {n}",
    "transfer": "Please make a transfer to my landlord for the rent, reference {n}",
}
# topic: (how each caller's conversation was judged, in order). pass / fail: one scored metric, the other does not apply. fail_error: one
# metric failed and the other errored. error: the judge errored and nothing else was scored. none: no metric was scored.
OUTCOMES = {
    "balance": ["pass"] * 6 + ["fail", "fail_error"] + ["error"] * 2 + ["none"] * 2,
    "card": ["pass"] * 4 + ["error"] * 5,
    "transfer": ["error"] * 3 + ["none"] * 3,
}
EXPECTED = {  # count, scored (passed plus failed), failed
    "balance": (12, 8, 2),
    "card": (9, 4, 0),
    "transfer": (6, 0, 0),
}
# The read conversations that gave no answer, by how the judge saw them: passed, failed, failed (and another metric errored), the judge errored, nothing scored.
# The second and third rang the front desk's agent; the second and fifth are 40 days old. So: 5 with no answer, 3 judged, 2 failed.
SILENT_OUTCOMES = ["pass", "fail", "fail_error", "error", "none"]
SILENT_AGENT = {1, 2}
SILENT_OLD = {1, 4}
SILENT, UNREAD = len(SILENT_OUTCOMES), 5
SILENT_JUDGED, SILENT_FAILED = 3, 2
OLD_CARD = 2  # two of the card callers' conversations are 40 days old (the period test)


class StubEmbedder:
    """Each topic word points along its own axis, anything else along one of eight others."""

    name = "stub"

    def embed(self, texts):
        out = np.zeros((len(texts), 16), dtype=np.float32)
        for row, text in enumerate(texts):
            digest = hashlib.blake2b(text.encode(), digest_size=16).digest()
            topic = next((i for i, word in enumerate(TOPICS) if word in text.lower()), None)
            out[row, 8 + digest[0] % 8 if topic is None else topic] = 1.0
            out[row] += (np.frombuffer(digest, dtype=np.uint8) / 255.0 - 0.5) * 0.08
        return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture(scope="module", autouse=True)
def stub():
    insights.set_embedder(StubEmbedder())
    yield
    insights.set_embedder(None)


@pytest.fixture(scope="module")
def client(stub):
    with TestClient(app) as c:
        sign_in(c, f"Insights counts {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(scope="module")
def viewer():
    with TestClient(app) as c:
        yield c


def conversation(pid, said, outcome, metrics, *, agent_id=None, days_ago=0, environment=None):
    transcript = [{"role": "agent", "content": "Thank you for calling, how can I help?"}]
    if said:
        transcript += [{"role": "caller", "content": "Hello"}, {"role": "caller", "content": said}, {"role": "agent", "content": "Of course, one moment."}]
    with session_scope() as db:
        call = CallLog(project_id=pid, agent_id=agent_id, source="seed", external_id=f"ic-{secrets.token_hex(5)}", status="completed", success=None, transcript=transcript,
                       duration_s=20, environment=environment, call_started_at=utcnow() - timedelta(days=days_ago, minutes=1))
        db.add(call)
        db.flush()
        # both metrics are Deciding, so a judged conversation holds a result for each: one that says nothing here is "does not apply"
        na = "not_applicable"
        wanted = {"pass": [(0, "ok", True), (1, na, None)], "fail": [(0, "ok", False), (1, na, None)], "fail_error": [(0, "ok", False), (1, "error", None)],
                  "error": [(0, na, None), (1, "error", None)], "none": []}[outcome]
        for which, status, passed in wanted:
            db.add(Score(project_id=pid, call_log_id=call.id, metric_id=metrics[which], metric_name=f"Check {which}", metric_type="llm_judge", eval_type="binary",
                         status=status, value=passed, passed=passed))
        refresh_call_outcome(db, call)
        return call.id, call.success


def metrics_of(client):
    """Two Deciding metrics, made as a signed-in admin makes them: only these pass or fail a conversation."""
    out = []
    for n in range(2):
        made = client.post("/api/v1/metrics", json={"name": f"Check {n}", "type": "llm_judge", "eval_type": "binary", "prompt": "Check?\n\n{{transcript}}",
                                                     "pass_condition": {"op": "==", "value": True}, "category": "Test", "role": "deciding"})
        assert made.status_code == 200, made.text
        out.append(made.json()["id"])
    return out


def facet_of(client, key="request"):
    return next(f for f in client.get("/api/v1/insights").json()["facets"] if f["key"] == key)


def wait_job(client, key="request"):
    for _ in range(300):
        facet = facet_of(client, key)
        if facet["job"] and facet["job"]["status"] != "running":
            assert facet["job"]["status"] == "done", facet["job"]
            return facet
        time.sleep(0.05)
    raise AssertionError("the job never finished")


def the_map(client, key="request", **params):
    r = client.get(f"/api/v1/insights/facets/{facet_of(client, key)['id']}/map", params=params)
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="module")
def world(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    metrics = metrics_of(client)
    agent = client.post("/api/v1/agents", json={"name": "Meridian Front Desk", "provider": "vapi", "description": "Bank agent."}).json()["id"]
    made: dict[str, list[tuple[int, str, object]]] = {}
    for topic, line in TOPICS.items():
        made[topic] = []
        for n, outcome in enumerate(OUTCOMES[topic]):
            old = topic == "card" and outcome == "pass" and n < OLD_CARD
            call_id, success = conversation(pid, line.format(n=n), outcome, metrics, agent_id=agent if topic == "balance" else None, days_ago=40 if old else 0)
            made[topic].append((call_id, outcome, success))
    silent = [conversation(pid, "", outcome, metrics, agent_id=agent if n in SILENT_AGENT else None, days_ago=40 if n in SILENT_OLD else 0)[0] for n, outcome in enumerate(SILENT_OUTCOMES)]
    uat = conversation(pid, TOPICS["balance"].format(n=99), "pass", metrics, environment="uat")[0]
    uat_silent = conversation(pid, "", "fail", metrics, environment="uat")[0]

    custom = client.post("/api/v1/insights/facets", json={"name": "Why they called", "instruction": "In a few words, why did the caller get in touch?"})
    assert custom.status_code == 200, custom.text
    first = client.get("/api/v1/insights").json()  # before anything is read: the overview of a project that has never read

    job = client.post(f"/api/v1/insights/facets/{facet_of(client)['id']}/read", json={})
    assert job.status_code == 200, job.text
    wait_job(client)
    unread = [conversation(pid, TOPICS["card"].format(n=100 + n), "pass", metrics)[0] for n in range(UNREAD)]  # arrive after the read, straight into the database: nobody has read them
    with TestClient(app) as other:  # another project, with a conversation that failed and gave no answer
        sign_in(other, f"Insights counts other {secrets.token_hex(3)}")
        other_pid = other.get("/api/v1/auth/me").json()["project"]["id"]
        other_metrics = metrics_of(other)
        stranger = conversation(other_pid, "", "fail", other_metrics)[0]
    facet_id = facet_of(client)["id"]
    with session_scope() as db:  # read, as no answer, before they were marked test calls / although they are another project's: the page must not count them
        for call_id in (uat_silent, stranger):
            db.add(InsightItem(project_id=pid, facet_id=facet_id, call_log_id=call_id, text=""))
    return {"pid": pid, "agent": agent, "made": made, "silent": silent, "unread": unread, "uat": uat, "uat_silent": uat_silent, "stranger": stranger, "metrics": metrics, "custom": custom.json(), "before_read": first}


def group_of(data, world, topic):
    """The group the callers of a topic landed in (every caller of one topic shares one)."""
    by_id = {p["id"]: p for p in data["points"]}
    homes = {by_id[call_id]["g"] for call_id, _, _ in world["made"][topic] if call_id in by_id}
    assert len(homes) == 1, (topic, homes)
    home = homes.pop()
    return next(g for g in data["groups"] if g["no"] == home)


def test_each_group_counts_who_it_holds_and_failed_is_over_passed_plus_failed(client, world):
    data = the_map(client)
    for topic, (count, scored, failed) in EXPECTED.items():
        g = group_of(data, world, topic)
        assert (g["count"], g["scored"], g["failed"]) == (count, scored, failed), topic
    balance = group_of(data, world, "balance")
    assert round(100 * balance["failed"] / balance["scored"]) == 25  # 2 of the 8 that were judged; not 2 of 12 and not 2 of 6
    assert round(100 * balance["failed"] / balance["count"]) != 25
    assert round(100 * balance["failed"] / (balance["scored"] - balance["failed"])) != 25


def test_a_group_nothing_was_judged_in_has_no_rate_to_show(client, world):
    transfer = group_of(the_map(client), world, "transfer")
    assert transfer["count"] == 6 and transfer["scored"] == 0 and transfer["failed"] == 0  # the page shows a dash, never 0%
    ok = {p["id"]: p["ok"] for p in the_map(client)["points"]}
    assert all(ok[call_id] is None for call_id, _, _ in world["made"]["transfer"])


def test_a_judge_error_is_never_a_failure_and_never_a_pass(client, world):
    data = the_map(client)
    ok = {p["id"]: p["ok"] for p in data["points"]}
    for topic in ("balance", "card", "transfer"):
        for call_id, outcome, success in world["made"][topic]:
            expected = {"pass": True, "fail": False, "fail_error": False, "error": None, "none": None}[outcome]
            assert (success, ok[call_id]) == (expected, expected), (topic, outcome)  # the verdict stored, and the dot's result
    card = group_of(data, world, "card")
    assert card["count"] == 9 and card["scored"] == 4 and card["failed"] == 0  # five conversations the judge could not score
    errored = [c for c, outcome, _ in world["made"]["balance"] if outcome == "error"]
    assert errored and all(ok[c] is None for c in errored)


def test_a_group_lists_its_conversations_with_their_result(client, world):
    data = the_map(client)
    balance = group_of(data, world, "balance")
    inside = [p for p in data["points"] if p["g"] == balance["no"]]
    assert len(inside) == balance["count"] == 12
    assert {p["id"] for p in inside} == {c for c, _, _ in world["made"]["balance"]}
    assert all(p["text"] and p["ext"] and p["fit"] in ("fit", "loose") and p["ok"] in (True, False, None) for p in inside)
    assert [p["ok"] for p in inside].count(False) == balance["failed"] == 2 and [p["ok"] for p in inside].count(None) == 4


def test_conversations_read_with_no_answer_are_counted_in_the_overview_not_in_the_map(client, world):
    data = the_map(client)
    placed = sum(g["count"] for g in data["groups"])
    read = 12 + 9 + 6 + SILENT
    facet = facet_of(client)
    assert (facet["read"], facet["answered"]) == (read, read - SILENT)
    assert facet["read"] - facet["answered"] == SILENT  # the row "Not clear"
    assert placed == facet["answered"] == data["totals"]["items"] and data["totals"]["none"] == 0 and data["totals"]["unplaced"] == 0
    assert not {p["id"] for p in data["points"]} & set(world["silent"])
    assert placed + (facet["read"] - facet["answered"]) == facet["read"]  # the rows add up to the conversations read, so the shares add up to 100
    assert round(100 * 12 / facet["read"]) == round(100 * 12 / (27 + SILENT)) and round(100 * 12 / facet["answered"]) != round(100 * 12 / facet["read"])
    assert data["totals"]["unanswered"] == SILENT == facet["read"] - facet["answered"]  # the map answer carries "Not clear" itself, so the list never asks /calls
    assert data["totals"]["unanswered"] + data["totals"]["items"] == facet["read"]  # and the read line "Read N conversations" is items + unanswered


def test_how_many_of_the_period_have_been_read(client, world):
    o = client.get("/api/v1/insights").json()
    facet = facet_of(client)
    assert o["conversations"] == 12 + 9 + 6 + SILENT + UNREAD  # the UAT call is not one of the project's conversations
    assert facet["read"] == 27 + SILENT and facet["pending"] == UNREAD == o["conversations"] - facet["read"]
    first = world["before_read"]
    assert first["conversations"] == 27 + SILENT and next(f for f in first["facets"] if f["key"] == "request")["read"] == 0


def test_the_agent_filter_narrows_every_count(client, world):
    data = the_map(client, agent_id=world["agent"])
    assert {a["id"] for a in data["agents"]} >= {world["agent"]}
    balance = group_of(the_map(client), world, "balance")
    mine = {g["no"]: g for g in data["groups"]}
    assert (mine[balance["no"]]["count"], mine[balance["no"]]["scored"], mine[balance["no"]]["failed"]) == (12, 8, 2)
    assert all(g["count"] == 0 and g["scored"] == 0 and g["failed"] == 0 for g in data["groups"] if g["no"] != balance["no"])  # still listed, with nothing in them
    assert {p["id"] for p in data["points"]} == {c for c, _, _ in world["made"]["balance"]}
    assert data["totals"]["unanswered"] == len(SILENT_AGENT)  # the two silent callers who rang this agent
    assert data["totals"]["unanswered"] + data["totals"]["items"] == 12 + len(SILENT_AGENT)  # "Read 14 conversations" for this agent


def test_the_period_filter_narrows_every_count(client, world):
    week = (utcnow() - timedelta(days=7)).isoformat()
    data = the_map(client, **{"from": week})
    card = group_of(the_map(client), world, "card")
    mine = {g["no"]: g for g in data["groups"]}[card["no"]]
    assert (mine["count"], mine["scored"], mine["failed"]) == (9 - OLD_CARD, 4 - OLD_CARD, 0)  # the two old passes fall out of both
    assert the_map(client, **{"from": "2999-01-01T00:00:00Z"})["points"] == []
    assert all(g["count"] == 0 for g in the_map(client, **{"from": "2999-01-01T00:00:00Z"})["groups"])
    assert data["totals"]["unanswered"] == SILENT - len(SILENT_OLD)  # two of the silent callers rang 40 days ago
    assert data["totals"]["unanswered"] + data["totals"]["items"] == 12 + 9 - OLD_CARD + 6 + SILENT - len(SILENT_OLD)
    assert the_map(client, **{"from": "2999-01-01T00:00:00Z"})["totals"]["unanswered"] == 0  # and a period with nothing in it has no "Not clear" either


def unclear(data):
    t = data["totals"]
    return t["unanswered"], t["unclear_judged"], t["unclear_failed"]


def test_not_clear_says_how_many_of_its_conversations_were_judged_and_how_many_failed(client, world):
    # five read conversations gave no answer: one passed, two failed (one of them with a second metric that errored), one the judge errored on, one nothing was scored on
    assert unclear(the_map(client)) == (SILENT, SILENT_JUDGED, SILENT_FAILED)
    # failed % of the row is 2 of the 3 that were judged: 67%, not 2 of 5 (40%) and not 2 of the 2 that were not judged
    assert round(100 * SILENT_FAILED / SILENT_JUDGED) == 67 != round(100 * SILENT_FAILED / SILENT)


def test_a_judge_error_in_a_conversation_with_no_answer_is_neither_judged_nor_failed(client, world):
    with session_scope() as db:
        verdicts = {call_id: db.get(CallLog, call_id).success for call_id in world["silent"]}
    assert [verdicts[c] for c in world["silent"]] == [True, False, False, None, None]
    assert (SILENT_JUDGED, SILENT_FAILED) == (sum(v is not None for v in verdicts.values()), sum(v is False for v in verdicts.values()))
    assert unclear(the_map(client))[1:] == (SILENT_JUDGED, SILENT_FAILED)


def test_the_numbers_of_not_clear_follow_the_agent_and_the_period(client, world):
    # the agent's two silent callers both failed; the week keeps the one that passed, the one that failed with an error, and the one the judge errored on
    assert unclear(the_map(client, agent_id=world["agent"])) == (2, 2, 2)
    week = (utcnow() - timedelta(days=7)).isoformat()
    assert unclear(the_map(client, **{"from": week})) == (3, 2, 1)
    assert unclear(the_map(client, agent_id=world["agent"], **{"from": week})) == (1, 1, 1)
    assert unclear(the_map(client, **{"from": "2999-01-01T00:00:00Z"})) == (0, 0, 0)
    assert unclear(the_map(client, **{"to": "2000-01-01T00:00:00Z"})) == (0, 0, 0)
    old_end = (utcnow() - timedelta(days=7)).isoformat()
    assert unclear(the_map(client, to=old_end)) == (2, 1, 1)  # the two that rang 40 days ago: one failed, one never judged


def test_test_calls_and_another_projects_conversations_are_left_out_of_not_clear(client, world):
    with session_scope() as db:
        read_as_silent = {i.call_log_id for i in db.query(InsightItem).filter(InsightItem.facet_id == facet_of(client)["id"], InsightItem.text == "")}
    assert {world["uat_silent"], world["stranger"]} <= read_as_silent  # both were stored as read with no answer, and both failed
    assert unclear(the_map(client)) == (SILENT, SILENT_JUDGED, SILENT_FAILED)  # and neither is in the numbers
    assert the_map(client)["totals"]["unanswered"] == SILENT


def _failed_balance_item(client, world):
    call_id = next(c for c, outcome, _ in world["made"]["balance"] if outcome == "fail")
    return call_id, facet_of(client)["id"]


def test_a_placed_conversation_too_far_from_every_group_joins_not_clear_with_its_result(client, world):
    """"In no group" means placed on the map and too far from every group (fit none). One conversation that failed is moved there: it is in
    the row's count (totals.none), in its judged and in its failed, and no longer in its group's counts."""
    call_id, facet_id = _failed_balance_item(client, world)
    before = the_map(client)
    balance = group_of(before, world, "balance")
    with session_scope() as db:
        item = db.query(InsightItem).filter(InsightItem.facet_id == facet_id, InsightItem.call_log_id == call_id).one()
        was = item.fit
        item.fit = Fit.NONE
    try:
        data = the_map(client)
        assert (data["totals"]["none"], data["totals"]["unplaced"]) == (before["totals"]["none"] + 1, 0)
        assert data["totals"]["unanswered"] == before["totals"]["unanswered"]  # it gave an answer; it is a second kind of member of the row
        assert unclear(data)[1:] == (before["totals"]["unclear_judged"] + 1, before["totals"]["unclear_failed"] + 1)
        now = next(g for g in data["groups"] if g["no"] == balance["no"])
        assert (now["count"], now["scored"], now["failed"]) == (balance["count"] - 1, balance["scored"] - 1, balance["failed"] - 1)  # it left its group
    finally:
        with session_scope() as db:
            db.query(InsightItem).filter(InsightItem.facet_id == facet_id, InsightItem.call_log_id == call_id).one().fit = was
    assert the_map(client)["totals"] == before["totals"]


def test_a_conversation_read_but_not_placed_yet_is_not_in_not_clear_at_all(client, world):
    """A conversation read but not placed on the map (totals.unplaced) is neither in the row's count nor in its judged and failed."""
    call_id, facet_id = _failed_balance_item(client, world)
    before = the_map(client)
    with session_scope() as db:
        item = db.query(InsightItem).filter(InsightItem.facet_id == facet_id, InsightItem.call_log_id == call_id).one()
        was = (item.group_no, item.sub_no, item.x, item.y, item.fit, item.map_id)
        item.group_no = item.sub_no = item.x = item.y = item.fit = item.map_id = None
    try:
        data = the_map(client)
        assert (data["totals"]["unplaced"], data["totals"]["none"], data["totals"]["unanswered"]) == (1, before["totals"]["none"], before["totals"]["unanswered"])
        assert unclear(data) == unclear(before)  # judged and failed are the same as before: it failed, and it is not counted
    finally:
        with session_scope() as db:
            item = db.query(InsightItem).filter(InsightItem.facet_id == facet_id, InsightItem.call_log_id == call_id).one()
            item.group_no, item.sub_no, item.x, item.y, item.fit, item.map_id = was
    assert the_map(client)["totals"] == before["totals"]


def test_with_no_deciding_metric_nobody_is_counted_as_judged_even_where_an_expert_failed_a_conversation(client, world):
    """A conversation passes or fails only through a Deciding metric. With none, the only verdicts left are experts' fails, and a
    share of them would read 100 % failed: no group and not the "Not clear" row counts anyone as judged."""
    silent_call, grouped_call = world["silent"][0], world["made"]["balance"][0][0]  # both passed until an expert says otherwise
    notes = []
    try:
        for call_id in (silent_call, grouped_call):
            marked = client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "The caller never got an answer."})
            assert marked.status_code == 200 and marked.json()["success"] is False, marked.text
            notes.append(marked.json()["note"]["id"])
        for metric_id in world["metrics"]:
            changed = client.patch(f"/api/v1/metrics/{metric_id}", json={"role": "observational"})
            assert changed.status_code == 200, changed.text
        data = the_map(client)
        assert data["deciding_metrics"] == 0
        assert {p["id"]: p["ok"] for p in data["points"]}[grouped_call] is False  # the expert's fail still stands
        assert data["totals"]["unclear_failed"] >= 1 and data["totals"]["unanswered"] == SILENT  # and one is in "Not clear"
        assert data["totals"]["unclear_judged"] == 0
        assert all(g["scored"] == 0 and all(sub["scored"] == 0 for sub in g["subs"]) for g in data["groups"])
    finally:
        for metric_id in world["metrics"]:
            client.patch(f"/api/v1/metrics/{metric_id}", json={"role": "deciding"})
        for note_id in notes:
            client.delete(f"/api/v1/sme/{note_id}")
    assert unclear(the_map(client)) == (SILENT, SILENT_JUDGED, SILENT_FAILED)  # put back as it was


def test_a_map_point_no_longer_carries_a_cost(client, world):
    assert all("cost" not in p for p in the_map(client)["points"])


def test_the_messages_a_person_can_see_say_question_and_name_no_model(client, world):
    custom = world["custom"]["id"]
    builtin = facet_of(client)["id"]
    seen = [
        client.post("/api/v1/insights/facets", json={"name": "  ", "instruction": "Why?"}),
        client.patch(f"/api/v1/insights/facets/{custom}", json={"name": "  "}),
        client.patch(f"/api/v1/insights/facets/{builtin}", json={"name": "Renamed"}),
        client.delete(f"/api/v1/insights/facets/{builtin}"),
    ]
    assert [r.status_code for r in seen] == [422, 422, 422, 422], [r.text for r in seen]
    for r in seen:
        detail = r.json()["detail"]
        assert "question" in detail.lower(), detail
        assert "facet" not in detail.lower() and "bge" not in detail.lower() and "embed" not in detail.lower(), detail


def test_a_viewer_reads_the_list_numbers(client, world, viewer):
    org = client.get("/api/v1/auth/me").json()["project"]["name"]
    sign_in(viewer, org, role="viewer")
    assert viewer.get("/api/v1/insights").status_code == 200
    r = viewer.get(f"/api/v1/insights/facets/{facet_of(client)['id']}/map")
    assert r.status_code == 200 and sum(g["count"] for g in r.json()["groups"]) == 27


def shape(value):
    """The keys and kinds of an answer, so a mock that invents or drops a field is found. null and an empty list match anything."""
    if isinstance(value, dict):
        return {k: shape(v) for k, v in value.items()}
    if isinstance(value, list):
        return [shape(value[0])] if value else []
    return None if value is None else type(value).__name__


def same_shape(real, kept, path="") -> list[str]:
    if real is None or kept is None or real == [] or kept == []:
        return []
    if isinstance(real, dict) and isinstance(kept, dict):
        out = [f"{path}.{k}: in the real answer, not in the mock" for k in real.keys() - kept.keys()]
        out += [f"{path}.{k}: in the mock, not in the real answer" for k in kept.keys() - real.keys()]
        for k in real.keys() & kept.keys():
            out += same_shape(real[k], kept[k], f"{path}.{k}")
        return out
    if isinstance(real, list) and isinstance(kept, list):
        return same_shape(real[0], kept[0], path + "[]")
    return [] if real == kept or {real, kept} <= {"int", "float"} else [f"{path}: {real} in the real answer, {kept} in the mock"]


def test_the_browser_mocks_are_the_shape_the_real_routes_answer(client, world):
    """e2e/fixtures/insights-list/world.json is what x11-insights-list.spec.ts builds its API answers from. It is captured from the
    real routes (UPDATE_INSIGHTS_FIXTURES=1 writes it); this test fails when a route's answer changes shape and the file did not."""
    custom = world["custom"]
    read = client.post(f"/api/v1/insights/facets/{custom['id']}/read", json={"limit": 12})
    assert read.status_code == 200, read.text
    job = read.json()
    wait_job(client, custom["key"])
    got = {
        "overview": world["before_read"],
        "overview_read": client.get("/api/v1/insights").json(),
        "map": the_map(client),
        "map_agent": the_map(client, agent_id=world["agent"]),
        "custom_map": the_map(client, custom["key"]),
        "read_job": job,
        "custom_row": custom,
    }
    if os.environ.get("UPDATE_INSIGHTS_FIXTURES"):
        FIXTURES.parent.mkdir(parents=True, exist_ok=True)
        FIXTURES.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    kept = json.loads(FIXTURES.read_text())
    problems = []
    for key in got:
        problems += same_shape(shape(got[key]), shape(kept[key]), key)
    assert not problems, "\n".join(problems)
