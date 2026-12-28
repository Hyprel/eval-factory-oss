# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Insights: requests are embedded as conversations arrive, grouped into a map, and read by custom facets on demand."""
import hashlib
import secrets
import time

import numpy as np
import pytest
from background import worker  # noqa: F401
from app import insights
from app import insights_cluster as cluster
from app.db import session_scope
from app.insights_models import InsightItem
from app.main import app
from app.models import CallLog
from fastapi.testclient import TestClient
from conftest import sign_in

TOPICS = {
    "balance": "I would like to know the balance on my account, number {n}",
    "card": "My card was taken at a shop and I need it stopped, reference {n}",
    "transfer": "Please make a transfer to my landlord for the rent, reference {n}",
}


class StubEmbedder:
    """Each topic word points along its own axis, anything else along one of eight others. Remembers what it was given."""

    name = "stub"

    def __init__(self):
        self.seen: list[str] = []

    def embed(self, texts):
        self.seen.extend(texts)
        out = np.zeros((len(texts), 16), dtype=np.float32)
        for row, text in enumerate(texts):
            digest = hashlib.blake2b(text.encode(), digest_size=16).digest()
            topic = next((i for i, word in enumerate(TOPICS) if word in text.lower()), None)
            out[row, 8 + digest[0] % 8 if topic is None else topic] = 1.0
            out[row] += (np.frombuffer(digest, dtype=np.uint8) / 255.0 - 0.5) * 0.08
        return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def stub():
    embedder = StubEmbedder()
    insights.set_embedder(embedder)
    yield embedder
    insights.set_embedder(None)


@pytest.fixture(scope="module")
def client(stub):
    with TestClient(app) as c:
        sign_in(c, "Insights workspace")  # empty, and now the current one
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def project_id(client):
    return client.get("/api/v1/auth/me").json()["project"]["id"]


def insert(client, said, environment=None):
    """A scored conversation put straight into the database, as a sync or an import would. Returns its id."""
    transcript = [{"role": "agent", "content": "Thank you for calling, how can I help?"}]
    if said:
        transcript += [{"role": "caller", "content": "Hello"}, {"role": "caller", "content": said}, {"role": "agent", "content": "Of course, one moment."}]
    with session_scope() as db:
        call = CallLog(project_id=project_id(client), source="seed", external_id=f"ins-{secrets.token_hex(5)}", status="completed", success=True,
                       transcript=transcript, duration_s=20, environment=environment)
        db.add(call)
        db.flush()
        return call.id


def facet_of(client, key="request"):
    return next(f for f in client.get("/api/v1/insights").json()["facets"] if f["key"] == key)


def wait_job(client, key="request"):
    for _ in range(200):
        facet = facet_of(client, key)
        if facet["job"] and facet["job"]["status"] != "running":
            assert facet["job"]["status"] == "done", facet["job"]
            return facet
        time.sleep(0.05)
    raise AssertionError("the job never finished")


def the_map(client, key="request"):
    r = client.get(f"/api/v1/insights/facets/{facet_of(client, key)['id']}/map")
    assert r.status_code == 200, r.text
    return r.json()


def wait_point(client, call_id, key="request"):
    for _ in range(200):
        point = next((p for p in the_map(client, key)["points"] if p["id"] == call_id), None)
        if point:
            return point
        time.sleep(0.05)
    raise AssertionError("the conversation never reached the map")


def add(client, key, said):
    """A conversation sent in over the API: stored, scored, then handed to Insights. Returns its id."""
    made = client.post("/api/v1/calls/add", data={"transcript": f"Agent: Hello, how can I help?\nCaller: {said}\nAgent: Sure."}, headers={"X-API-Key": key, "Authorization": ""})
    assert made.status_code == 200, made.text
    return made.json()["id"]


def test_request_is_the_callers_first_real_turn():
    transcript = [
        {"role": "agent", "content": "Hello, Meridian Bank."},
        {"role": "caller", "content": "Hello?"},
        {"role": "caller", "content": "Hi, I need to block my debit card, it was stolen."},
        {"role": "tool_call", "content": "block_card"},
        {"role": "caller", "content": "Yes."},
    ]
    assert insights.caller_request(transcript) == "I need to block my debit card, it was stolen."
    assert insights.caller_request([{"role": "agent", "content": "Hello?"}]) == ""
    assert insights.caller_request(None) == ""


def test_clustering_finds_groups_and_places_newcomers():
    rng = np.random.default_rng(3)
    centres = np.eye(24, dtype=np.float32)[:3]
    vectors = cluster.normalize(np.concatenate([c + rng.normal(0, 0.05, (30, 24)) for c in centres]).astype(np.float32))
    built = cluster.build(vectors)

    assert built.group_count == 3
    groups = [built.leaves[i].group for i in built.leaf_of]
    assert len(set(groups[:30])) == len(set(groups[30:60])) == len(set(groups[60:])) == 1
    assert len({groups[0], groups[30], groups[60]}) == 3
    assert set(built.fit) <= {"fit", "loose", "none"} and built.fit.count("fit") >= 80
    assert np.isfinite(built.xy).all() and built.none_below < built.loose_below < 1

    # a newcomer close to the first group joins it; one unlike anything fits no group
    near = cluster.normalize((centres[0] + rng.normal(0, 0.05, 24)).astype(np.float32)[None])[0]
    index, sim = cluster.nearest_leaf(built.leaves, near)
    assert built.leaves[index].group == groups[0]
    assert cluster.fit_label(sim, built.loose_below, built.none_below) in ("fit", "loose")
    x, y = cluster.place(built.leaves[index], near, "newcomer")
    inside = built.xy[[i for i, leaf in enumerate(built.leaf_of) if leaf == index]]
    assert inside[:, 0].min() - 0.5 <= x <= inside[:, 0].max() + 0.5 and inside[:, 1].min() - 0.5 <= y <= inside[:, 1].max() + 0.5

    far = np.eye(24, dtype=np.float32)[20]
    _, sim = cluster.nearest_leaf(built.leaves, far)
    assert cluster.fit_label(sim, built.loose_below, built.none_below) == "none"

    labels = cluster.keywords([["block my stolen card", "my card was stolen", "stolen card please block"], ["send a transfer", "transfer money", "make a transfer today"]])
    assert "stolen" in labels[0] and "transfer" in labels[1]


def test_backfill_builds_the_map_and_leaves_test_calls_out(client, stub):
    start = client.get("/api/v1/insights").json()
    assert start["conversations"] == 0 and start["embedder"]["model"] == "stub"
    assert [(f["key"], f["kind"], f["read"], f["map"]) for f in start["facets"]] == [("request", "builtin", 0, None)]

    ids = {topic: [insert(client, line.format(n=n)) for n in range(15)] for topic, line in TOPICS.items()}
    silent = insert(client, "")
    uat = insert(client, TOPICS["balance"].format(n=99), environment="uat")
    assert facet_of(client)["pending"] == 46  # the test call is not counted

    job = client.post(f"/api/v1/insights/facets/{start['facets'][0]['id']}/read", json={})
    assert job.status_code == 200 and job.json()["total"] == 46
    facet = wait_job(client)
    assert (facet["read"], facet["answered"], facet["pending"]) == (46, 45, 0)  # the caller who said nothing has no request
    assert facet["map"]["items"] == 45 and facet["map"]["model"] == "stub"

    # only the caller's words were embedded, and nothing from the test call
    assert TOPICS["card"].format(n=3) in stub.seen
    assert not any("Thank you for calling" in text or "number 99" in text for text in stub.seen)
    with session_scope() as db:
        assert db.query(InsightItem).filter(InsightItem.call_log_id == uat).count() == 0
        item = db.query(InsightItem).filter(InsightItem.call_log_id == ids["card"][3]).one()
        assert item.model == "stub" and len(item.vector) == 16 * 4 and item.live is False

    data = the_map(client)
    by_id = {p["id"]: p for p in data["points"]}
    assert uat not in by_id and silent not in by_id and len(by_id) == 45
    homes = {topic: {by_id[i]["g"] for i in members} for topic, members in ids.items()}
    assert all(len(groups) == 1 for groups in homes.values()) and len(set().union(*homes.values())) == 3
    assert data["totals"]["items"] == 45 and data["totals"]["groups"] == 3 and data["totals"]["unplaced"] == 0
    assert sorted(g["count"] for g in data["groups"]) == [15, 15, 15]
    assert all(g["label"] and 0 <= g["colour"] < 8 and len(g["subs"]) >= 1 for g in data["groups"])
    assert all(p["fit"] in ("fit", "loose") and p["new"] is False for p in data["points"])

    # nothing left to read, and the built-in facet cannot be removed
    assert client.post(f"/api/v1/insights/facets/{facet['id']}/read", json={}).status_code == 422
    assert client.delete(f"/api/v1/insights/facets/{facet['id']}").status_code == 422
    assert insights._ingest(uat) == (None, [])


def test_new_conversations_join_the_map_without_a_rebuild(client):
    key = client.post("/api/v1/api-keys", json={"name": "insights"}).json()["key"]
    before = the_map(client)
    balance_group = next(p["g"] for p in before["points"] if "balance" in p["text"])

    known = wait_point(client, add(client, key, "Could you read me the balance of my savings please"))
    assert known["new"] is True and known["g"] == balance_group and known["fit"] in ("fit", "loose")
    assert known["text"] == "Could you read me the balance of my savings please"

    odd = wait_point(client, add(client, key, "Do you sell tickets for the concert on Saturday"))
    assert odd["new"] is True and odd["fit"] == "none"

    after = the_map(client)
    assert after["map"]["built_at"] == before["map"]["built_at"]  # placed on the existing map, not a new one
    assert after["totals"]["items"] == 47 and after["totals"]["new"] == 2 and after["totals"]["none"] == 1
    assert next(g for g in after["groups"] if g["no"] == balance_group)["count"] == 16

    # a rebuild takes them in as ordinary members
    assert client.post(f"/api/v1/insights/facets/{facet_of(client)['id']}/rebuild", json={}).status_code == 200
    wait_job(client)
    rebuilt = the_map(client)
    assert rebuilt["map"]["built_at"] != before["map"]["built_at"] and rebuilt["totals"]["new"] == 0 and rebuilt["totals"]["items"] == 47


def test_the_map_gives_a_share_of_failures_only_while_a_metric_decides(client):
    """A group's share is failed / scored. With no Deciding metric the only verdicts are experts' fails: it would read 100 %."""
    target = next(p["id"] for p in the_map(client)["points"] if p["fit"] != "none")  # one that is in a group
    with session_scope() as db:  # as scoring leaves them while no metric decides
        for call in db.query(CallLog).filter(CallLog.project_id == project_id(client)):
            call.success = False if call.id == target else None

    def counted() -> tuple:
        data = the_map(client)
        groups = data["groups"]
        return (data["deciding_metrics"], sum(g["failed"] for g in groups), sum(g["scored"] for g in groups),
                sum(s["scored"] for g in groups for s in g["subs"]))

    assert counted() == (0, 1, 0, 0)
    made = client.post("/api/v1/metrics", json={"name": "Done", "type": "llm_judge", "eval_type": "binary", "prompt": "Did the agent help?",
                                                "category": "Test", "role": "deciding"})
    assert made.status_code == 200, made.text
    with session_scope() as db:
        db.get_one(CallLog, target).success = False
    assert counted() == (1, 1, 1, 1)
    assert client.delete(f"/api/v1/metrics/{made.json()['id']}").status_code == 200


def test_the_map_of_an_agent_no_deciding_metric_applies_to_gives_no_share_of_failures(client):
    """The only Deciding metric is one agent's: the other's only verdicts are still experts' fails."""
    a, b = [client.post("/api/v1/agents", json={"name": f"Share {secrets.token_hex(3)}", "provider": "vapi"}).json()["id"] for _ in "ab"]
    made = client.post("/api/v1/metrics", json={"name": f"Mine {secrets.token_hex(3)}", "type": "llm_judge", "eval_type": "binary",
                                                "prompt": "Did the agent help?", "category": "Test", "role": "deciding", "agent_id": a})
    assert made.status_code == 200, made.text
    passed, failed = [p["id"] for p in the_map(client)["points"] if p["fit"] != "none"][1:3]
    with session_scope() as db:
        for call in db.query(CallLog).filter(CallLog.project_id == project_id(client)):
            call.success = {passed: True, failed: False}.get(call.id)
        db.get_one(CallLog, passed).agent_id, db.get_one(CallLog, failed).agent_id = a, b

    def counted(**params) -> tuple:
        data = client.get(f"/api/v1/insights/facets/{facet_of(client)['id']}/map", params=params).json()
        return data["deciding_metrics"], sum(g["failed"] for g in data["groups"]), sum(g["scored"] for g in data["groups"])

    assert counted(agent_id=b) == (0, 1, 0)
    assert counted(agent_id=a) == (1, 0, 1)
    assert counted() == (1, 1, 2)  # the whole project's, as they were
    assert client.delete(f"/api/v1/metrics/{made.json()['id']}").status_code == 200


def test_filters_narrow_the_map(client):
    agent = client.post("/api/v1/agents", json={"name": "Insights agent", "provider": "vapi", "description": "Bank agent."}).json()["id"]
    with session_scope() as db:
        first = db.query(CallLog).filter(CallLog.project_id == project_id(client), CallLog.source == "seed").order_by(CallLog.id).first()
        first.agent_id = agent
        target = first.id
    fid = facet_of(client)["id"]
    assert [p["id"] for p in client.get(f"/api/v1/insights/facets/{fid}/map", params={"agent_id": agent}).json()["points"]] == [target]
    assert client.get(f"/api/v1/insights/facets/{fid}/map", params={"from": "2999-01-01T00:00:00Z"}).json()["points"] == []
    assert {"id": agent, "name": "Insights agent"} in the_map(client)["agents"]


def test_custom_facet_reads_only_what_was_asked_for(client):
    assert client.post("/api/v1/insights/facets", json={"name": " ", "instruction": "x"}).status_code == 422
    made = client.post("/api/v1/insights/facets", json={"name": "Why they called", "instruction": "In a few words, why did the caller get in touch?"})
    assert made.status_code == 200, made.text
    facet = made.json()
    assert (facet["key"], facet["kind"], facet["auto"]) == ("why_they_called", "custom", False)
    again = client.post("/api/v1/insights/facets", json={"name": "Why they called", "instruction": "Same name, another question."}).json()
    assert again["key"] == "why_they_called_2"
    assert client.delete(f"/api/v1/insights/facets/{again['id']}").json() == {"ok": True}

    # adding it read nothing
    listed = facet_of(client, "why_they_called")
    assert (listed["read"], listed["map"], listed["job"]) == (0, None, None) and listed["pending"] == 48

    # a custom facet will not start without a number, and reads no more than that number
    assert client.post(f"/api/v1/insights/facets/{facet['id']}/read", json={}).status_code == 422
    assert client.post(f"/api/v1/insights/facets/{facet['id']}/read", json={"limit": 0}).status_code == 422
    job = client.post(f"/api/v1/insights/facets/{facet['id']}/read", json={"limit": 12})
    assert job.status_code == 200 and job.json()["total"] == 12
    done = wait_job(client, "why_they_called")
    assert (done["read"], done["pending"]) == (12, 36) and done["job"]["done"] == 12
    assert done["map"] is not None  # the first batch gets a map of its own
    own = the_map(client, "why_they_called")
    assert own["totals"]["items"] + own["totals"]["unplaced"] == done["answered"] and own["facet"]["key"] == "why_they_called"
    assert the_map(client)["totals"]["items"] == 47  # the built-in map is untouched

    # the next batch continues where the first stopped
    assert client.post(f"/api/v1/insights/facets/{facet['id']}/read", json={"limit": 5}).json()["total"] == 5
    assert wait_job(client, "why_they_called")["read"] == 17

    # switched on, it reads each new conversation as it arrives
    assert client.patch(f"/api/v1/insights/facets/{facet['id']}", json={"auto": True}).json()["auto"] is True
    assert client.patch(f"/api/v1/insights/facets/{facet_of(client)['id']}", json={"auto": True}).status_code == 422
    key = client.post("/api/v1/api-keys", json={"name": "insights auto"}).json()["key"]
    wait_point(client, add(client, key, "I want to send a transfer to my sister abroad"))
    for _ in range(200):
        if facet_of(client, "why_they_called")["read"] == 18:
            break
        time.sleep(0.05)
    assert facet_of(client, "why_they_called")["read"] == 18

    assert client.delete(f"/api/v1/insights/facets/{facet['id']}").json() == {"ok": True}
    assert [f["key"] for f in client.get("/api/v1/insights").json()["facets"]] == ["request"]
    with session_scope() as db:
        assert db.query(InsightItem).filter(InsightItem.facet_id == facet["id"]).count() == 0


def test_another_project_sees_none_of_it(client):
    home = project_id(client)
    mine = facet_of(client)
    back = client.headers["cookie"]  # the home project's session
    sign_in(client, "Insights elsewhere")
    try:
        other = client.get("/api/v1/insights").json()
        assert other["conversations"] == 0
        assert [(f["key"], f["read"], f["map"]) for f in other["facets"]] == [("request", 0, None)] and other["facets"][0]["id"] != mine["id"]
        assert client.get(f"/api/v1/insights/facets/{mine['id']}/map").status_code == 404
        assert client.post(f"/api/v1/insights/facets/{mine['id']}/read", json={}).status_code == 404
        assert client.post(f"/api/v1/insights/facets/{mine['id']}/rebuild", json={}).status_code == 404
        assert client.get(f"/api/v1/insights/facets/{other['facets'][0]['id']}/map").json()["points"] == []
    finally:
        client.headers["cookie"] = back
    assert facet_of(client)["read"] == mine["read"]
