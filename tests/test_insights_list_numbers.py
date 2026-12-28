# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The Insights list shows numbers it takes straight from the API's answers: failed over passed plus failed per group and for the
Not clear row, and the conversations read and the ones that gave no answer, in the same agent and period. This checks each
against a count made from the database.
With INSIGHTS_CAPTURE=<folder> it also writes the answers there: they are the fixtures of e2e/tests/x11-insights-list-impl.spec.ts."""
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from app import insights
from app.db import session_scope
from app.main import app
from app.insights_models import InsightItem
from app.models import CallLog, Project
from app.enums import Fit
from conftest import sign_in
from fastapi.testclient import TestClient
from test_insights import TOPICS, StubEmbedder, facet_of, insert, project_id, the_map, wait_job

NOW = datetime.now(timezone.utc)
CAPTURE = os.environ.get("INSIGHTS_CAPTURE")


@pytest.fixture(scope="module")
def client():
    insights.set_embedder(StubEmbedder())
    with TestClient(app) as c:
        sign_in(c, "Insights numbers")
        # while no metric decides, no conversation counts as judged (the last test)
        made = c.post("/api/v1/metrics", json={"name": "Done", "type": "llm_judge", "eval_type": "binary", "prompt": "Did the agent help?", "category": "Test", "role": "deciding"})
        assert made.status_code == 200, made.text
        yield c
    insights.set_embedder(None)


def settle(client, call_id, *, success, agent=None, days_ago=0):
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        started = NOW - timedelta(days=days_ago, hours=1)
        # a conversation's first start and its start as shown agree unless the start was corrected afterwards: /calls?from goes by the first, Insights by the second
        call.success, call.agent_id, call.call_started_at, call.started_at = success, agent, started, started


def keep(name, body):
    if CAPTURE:
        Path(CAPTURE).mkdir(parents=True, exist_ok=True)
        Path(CAPTURE, f"{name}.json").write_text(json.dumps(body, indent=2, sort_keys=True))


def test_the_lists_numbers_are_the_databases(client):
    asha = client.post("/api/v1/agents", json={"name": "Asha, card services", "provider": "vapi", "description": "Cards."}).json()["id"]
    ravi = client.post("/api/v1/agents", json={"name": "Ravi, payments", "provider": "vapi", "description": "Payments."}).json()["id"]
    # topic -> (agent, [(success, days ago)]): balance 10 judged in part, card 6 none judged, transfer 8 old and new
    plan = {
        "balance": (asha, [(True, 1)] * 6 + [(False, 1)] * 2 + [(None, 1)] * 2),
        "card": (ravi, [(None, 2)] * 6),
        "transfer": (asha, [(True, 40)] * 3 + [(False, 40)] * 2 + [(False, 3)] * 3),
    }
    made: dict[str, list[int]] = {}
    for topic, (agent, rows) in plan.items():
        made[topic] = []
        for n, (ok, days) in enumerate(rows):
            call = insert(client, TOPICS[topic].format(n=n))
            settle(client, call, success=ok, agent=agent, days_ago=days)
            made[topic].append(call)
    silent = insert(client, "")  # a caller who said nothing: read, no answer, and judged a failure
    settle(client, silent, success=False, agent=asha)
    # another one, whose start was corrected to 40 days ago after it arrived: its first start (what /calls filters on) is still today
    corrected = insert(client, "")
    settle(client, corrected, success=True, agent=asha, days_ago=40)
    with session_scope() as db:
        db.get(CallLog, corrected).started_at = NOW

    fid = facet_of(client)["id"]
    assert client.post(f"/api/v1/insights/facets/{fid}/read", json={}).status_code == 200
    wait_job(client)

    overview = client.get("/api/v1/insights").json()
    data = the_map(client)
    keep("overview", overview)
    keep("map", data)

    # every conversation of the project is production here: the page's "of N conversations" with nothing filtered
    assert overview["conversations"] == 26
    read = data["totals"]["items"] + data["totals"]["unplaced"]
    assert read == 24  # the two silent callers have no answer and are not on the map
    assert data["totals"]["unanswered"] == 2
    assert (data["totals"]["unclear_judged"], data["totals"]["unclear_failed"]) == (2, 1)  # the two silent callers: one failed, one passed
    assert (overview["facets"][0]["read"], overview["facets"][0]["answered"]) == (26, 24)
    assert shares_add_up(data)

    # per group: failed and judged are the database's, and judged is passed plus failed
    for topic, ids in made.items():
        group = next(g for g in data["groups"] if {p["g"] for p in data["points"] if p["id"] in ids} == {g["no"]})
        rows = plan[topic][1]
        assert group["count"] == len(ids)
        assert group["failed"] == sum(1 for ok, _ in rows if ok is False)
        assert group["scored"] == sum(1 for ok, _ in rows if ok is not None)
        assert group["scored"] == sum(1 for p in data["points"] if p["id"] in ids and p["ok"] is not None)
    card = next(g for g in data["groups"] if g["count"] == 6)
    assert card["scored"] == 0 and card["failed"] == 0  # nothing judged: the page shows "–", never 0%

    # an agent narrows the groups, the read count and the unanswered ones
    by_agent = the_map_with(client, fid, agent_id=asha)
    assert by_agent["totals"]["items"] == 18 and by_agent["totals"]["unanswered"] == 2 and shares_add_up(by_agent)
    assert unclear(by_agent) == (2, 1)
    by_ravi = the_map_with(client, fid, agent_id=ravi)
    assert by_ravi["totals"]["items"] == 6 and by_ravi["totals"]["unanswered"] == 0 and shares_add_up(by_ravi)
    assert unclear(by_ravi) == (0, 0)

    # a period goes by the start as shown (call_started_at), so the corrected one is 40 days old and out of the week
    week = (NOW - timedelta(days=7)).isoformat()
    in_week = the_map_with(client, fid, agent_id=asha, **{"from": week})
    assert in_week["totals"]["items"] == 10 + 3 and in_week["totals"]["unanswered"] == 1 and shares_add_up(in_week)
    assert unclear(in_week) == (1, 1)  # the failed silent one; the corrected one passed and is 40 days old
    keep("map-agent-week", in_week)
    all_week = the_map_with(client, fid, **{"from": week})
    assert all_week["totals"]["items"] == 10 + 3 + 6 and all_week["totals"]["unanswered"] == 1 and shares_add_up(all_week)
    assert unclear(all_week) == (1, 1)
    old = the_map_with(client, fid, **{"to": week})
    assert old["totals"]["items"] == 5 and old["totals"]["unanswered"] == 1 and shares_add_up(old)  # the five old transfers, and the corrected silent one
    assert unclear(old) == (1, 0)
    # a period with nothing in it: the server still sends every group, each with no conversations, and zero totals
    nothing = the_map_with(client, fid, **{"from": (NOW + timedelta(days=30)).isoformat()})
    assert len(nothing["groups"]) == 3 and all(g["count"] == 0 for g in nothing["groups"]) and nothing["points"] == []
    assert nothing["totals"]["items"] == nothing["totals"]["unanswered"] == nothing["totals"]["unclear_judged"] == nothing["totals"]["unclear_failed"] == 0
    keep("map-empty", nothing)
    # /calls filters on the first start, so it counts the corrected one in the week: the page no longer uses it for a total
    assert client.get("/api/v1/calls", params={"paged": True, "limit": 1, "environment": "production", "agent_id": asha, "from": week}).json()["total"] == 10 + 3 + 1 + 1

    # a conversation that fits no group is counted apart
    odd = insert(client, "Do you sell tickets for the concert on Saturday")
    settle(client, odd, success=False, agent=asha)
    assert insights._ingest(odd)[0] is not None
    after = the_map(client)
    assert after["totals"]["none"] == 1 and sum(g["count"] for g in after["groups"]) + after["totals"]["none"] == after["totals"]["items"]
    assert after["totals"]["unanswered"] == 2 and shares_add_up(after)
    assert unclear(after) == (3, 2)  # the two silent callers and the one that fits no group: judged three, failed two
    keep("map-with-unclear", after)


def the_map_with(client, fid, **params):
    r = client.get(f"/api/v1/insights/facets/{fid}/map", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def unclear(data) -> tuple[int, int]:
    return data["totals"]["unclear_judged"], data["totals"]["unclear_failed"]


def shares_add_up(data) -> bool:
    """Every conversation the list counts is in exactly one row (a group, or Not clear: fits no group or gave no answer), so shares of it make 100%."""
    t = data["totals"]
    rows = [g["count"] for g in data["groups"]] + [t["none"] + t["unanswered"]]
    return t["items"] + t["unanswered"] > 0 and sum(rows) == t["items"] + t["unanswered"]


def test_messages_the_page_shows_say_question_and_name_no_model(client):
    fid = facet_of(client)["id"]
    said = [
        client.patch(f"/api/v1/insights/facets/{fid}", json={"name": "x"}).json()["detail"],
        client.delete(f"/api/v1/insights/facets/{fid}").json()["detail"],
        client.post("/api/v1/insights/facets", json={"name": " ", "instruction": "x"}).json()["detail"],
    ]
    assert said == ["The built-in question cannot be changed.", "The built-in question cannot be deleted.", "Give the question a name and say what to look for in each conversation."]
    assert not any("facet" in text.lower() or "embedding" in text.lower() for text in said + [insights.embedder_status()["error"]])


def test_test_calls_and_other_projects_stay_out_of_the_not_clear_numbers(client):
    """Not clear's counts and judged and failed numbers come from the same eligible conversations as the groups: a UAT call or
    another project's call that has a row for this question changes none of them. Follows the test above, which builds the map."""
    fid = facet_of(client)["id"]
    before = the_map(client)
    assert unclear(before)[0] > 0 and before["totals"]["unanswered"] > 0  # there is something for a leak to add to

    with session_scope() as db:
        project = project_id(client)
        other = Project(name="Someone else", settings={})
        db.add(other)
        db.flush()
        map_id = insights._current_map(db, fid).id
        strangers = [
            CallLog(project_id=project, source="seed", external_id="uat-a", status="completed", success=False, environment="uat", transcript=[]),
            CallLog(project_id=project, source="seed", external_id="sim-a", status="completed", success=False, environment="simulation", transcript=[]),
            CallLog(project_id=other.id, source="seed", external_id="other-a", status="completed", success=False, transcript=[]),
        ]
        db.add_all(strangers)
        db.flush()
        for call in strangers:
            # one that gave no answer, and one placed on the map as fitting no group, each judged failed
            db.add(InsightItem(project_id=project, facet_id=fid, call_log_id=call.id, text=""))
        for n, call in enumerate(strangers):
            twin = CallLog(project_id=call.project_id, source="seed", external_id=f"twin-{n}", status="completed", success=False, environment=call.environment, transcript=[])
            db.add(twin)
            db.flush()
            db.add(InsightItem(project_id=project, facet_id=fid, call_log_id=twin.id, text="Something unrelated", map_id=map_id, x=0.0, y=0.0, group_no=0, sub_no=0, fit=Fit.NONE))
    after = the_map(client)
    assert after["totals"] == before["totals"]
    assert after["groups"] == before["groups"]


def test_not_clear_counts_no_one_as_judged_while_no_metric_decides(client):
    """The only verdicts left are experts' fails, so Not clear would read 100 % failed, in red. Same rule as the groups above it."""
    before = unclear(the_map(client))
    assert before[0] > 0 and before[1] > 0
    metric = next(m for m in client.get("/api/v1/metrics").json() if m["name"] == "Done")
    fails = [p["id"] for p in the_map(client)["points"] if p["ok"] is False]
    assert client.delete(f"/api/v1/metrics/{metric['id']}").status_code == 200
    data = the_map(client)
    assert data["deciding_metrics"] == 0 and fails
    assert unclear(data)[0] == 0
    assert all(g["scored"] == 0 for g in data["groups"])
