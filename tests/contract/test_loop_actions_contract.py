# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Track 5a contract: the API answers the Production loop screen relies on. Every answer pinned here exists on main today;
the screen (e2e/tests/x10-production-loop.spec.ts) is what changes. No test here calls a model or an agent platform: the
routes that would are only asked as a viewer (refused before any work), or for their estimate."""
import json
import os
import secrets
from datetime import timedelta
from pathlib import Path

import pytest
from app import loop_stages
from app.db import session_scope
from app.main import app
from app.models import Agent, AgentVersion, CallLog, Issue, Metric, Score, utcnow
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

BASE = "Greet the caller. Answer claim questions."


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Loop actions {secrets.token_hex(3)}")
        yield c


@pytest.fixture()
def own():
    """A project of its own, so a captured answer holds only what build_world made."""
    with TestClient(app) as c:
        sign_in(c, f"Loop actions fixtures {secrets.token_hex(3)}")
        yield c


@pytest.fixture(scope="module")
def viewer():
    with TestClient(app) as c:
        yield c


def world(client, name=None):
    """A project with one agent (prompt BASE, live v1) and one metric."""
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": name or f"Actions {secrets.token_hex(3)}", "provider": "vapi", "description": BASE}).json()
    with session_scope() as db:
        m = Metric(project_id=pid, agent_id=agent["id"], name="Check", slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                   prompt="Check?\n\n{{transcript}}", pass_condition={"op": "==", "value": True})
        db.add(m)
        db.flush()
        mid = m.id
        db.add(AgentVersion(project_id=pid, agent_id=agent["id"], number=1, prompt=BASE, status="live", source="manual", released_at=utcnow() - timedelta(days=3)))
    return pid, agent["id"], mid


def add_call(pid, aid, mid, passed, *, started=None):
    with session_scope() as db:
        call = CallLog(project_id=pid, agent_id=aid, source="seed", external_id=f"la-{secrets.token_hex(4)}", status="completed", success=passed, transcript=[],
                       duration_s=8, call_started_at=started or utcnow() - timedelta(days=2))
        db.add(call)
        db.flush()
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=mid, metric_name="Check", metric_type="llm_judge", eval_type="binary", status="ok", value=passed, passed=passed))
        return call.id


def add_issue(pid, aid, mid, calls, *, title="Issue", status="open", **extra):
    with session_scope() as db:
        issue = Issue(project_id=pid, agent_id=aid, title=title, kind="business", cause=f"c_{secrets.token_hex(3)}", metric_id=mid, metric_name="Check",
                      evidence=[{"call_id": c, "quote": "q", "span": "", "note": ""} for c in calls], status=status, **extra)
        db.add(issue)
        db.flush()
        return issue.id


def row(issue_id, passed, total, failing=(), covers=None):
    out = {"issue_id": issue_id, "title": "t", "passed": passed, "total": total, "failing": list(failing)}
    return {**out, "covers": covers} if covers is not None else out


def add_draft(pid, aid, number, issue_id, call_ids, *, replay=None, uat=None):
    """A fix draft for one issue. replay: "passed" or "failed" or None (not replayed). uat: a status or None."""
    test: dict = {"call_ids": list(call_ids), "control_ids": [], "locked_ids": []}
    if replay:
        ok = replay == "passed"
        r = row(issue_id, len(call_ids) if ok else 0, len(call_ids), () if ok else call_ids, covers=list(call_ids))
        test.update(rows=[r], controls={"passed": 0, "total": 0, "regressions": []})
        if uat:
            test["uat"] = {"status": uat, "mode": "replay", "rows": [r], "regressions": [], "call_ids": []}
    with session_scope() as db:
        db.add(AgentVersion(project_id=pid, agent_id=aid, number=number, prompt=BASE + " Fixed.", status="draft", source="fix", issue_ids=[issue_id],
                            hunks=[{"issue_id": issue_id, "before": "", "after": "Fixed.", "why": "w"}], base_prompt=BASE, test=test))


def issue_row(client, issue_id):
    return next(i for i in client.get("/api/v1/loop/issues").json()["items"] if i["id"] == issue_id)


def draft_of(client, agent_id, number):
    return next(v for v in client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"] if v["number"] == number)


def test_the_rate_is_confirmed_over_all_root_causes_and_a_persons_resolution_is_not_confirmation(client):
    """4 confirmed of 21 is 19%; the 2 a person resolved are closed but are not in the numerator."""
    pid, aid, mid = world(client)
    calls = [add_call(pid, aid, mid, False) for _ in range(21)]
    ids = [add_issue(pid, aid, mid, [c], title=f"Cause {n}") for n, c in enumerate(calls)]
    with session_scope() as db:
        db.add(AgentVersion(project_id=pid, agent_id=aid, number=2, prompt=BASE + " Fixed.", status="live", source="fix", issue_ids=ids[:4],
                            released_at=utcnow() - timedelta(days=1)))
        for i in ids[:4]:
            db.get(Issue, i).status = "fixed"
        for i in ids[4:6]:
            issue = db.get(Issue, i)
            issue.status, issue.resolved_at, issue.resolved_by = "resolved", utcnow(), "Asha Rao"
    for _ in range(3):
        add_call(pid, aid, mid, True, started=utcnow() - timedelta(hours=1))
    loop_stages.sweep()

    s = client.get("/api/v1/loop/summary", params={"agent_id": aid}).json()["issues"]
    assert (s["total"], s["confirmed"], s["resolved"], s["closed"]) == (21, 4, 2, 6)
    assert round(100 * s["confirmed"] / s["total"]) == 19
    assert round(100 * s["closed"] / s["total"]) != 19
    states = [i["state"] for i in client.get("/api/v1/loop/issues", params={"agent_id": aid}).json()["items"]]
    assert (states.count("closed"), states.count("resolved"), states.count("open")) == (4, 2, 15)


def test_the_next_step_is_decided_by_the_state_and_the_draft_the_api_reports(client):
    pid, aid, mid = world(client)
    # no fix yet
    open_calls = [add_call(pid, aid, mid, False)]
    open_id = add_issue(pid, aid, mid, open_calls, title="No fix yet")
    # a draft that was not tested
    c2 = [add_call(pid, aid, mid, False)]
    untested = add_issue(pid, aid, mid, c2, title="Draft not tested")
    add_draft(pid, aid, 2, untested, c2)
    # a draft that passed replay and UAT
    c3 = [add_call(pid, aid, mid, False)]
    ready = add_issue(pid, aid, mid, c3, title="Draft passed")
    add_draft(pid, aid, 3, ready, c3, replay="passed", uat="passed")
    # a draft that failed UAT
    c4 = [add_call(pid, aid, mid, False)]
    failed = add_issue(pid, aid, mid, c4, title="Draft failed")
    add_draft(pid, aid, 4, failed, c4, replay="passed", uat="failed")
    # a person has to look
    c5 = [add_call(pid, aid, mid, False)]
    person = add_issue(pid, aid, mid, c5, title="Needs a tool", status="escalated", escalated_reason="It needs a refund tool.", escalated_at=utcnow(), escalated_version=1)

    assert issue_row(client, open_id)["state"] == "open"
    assert issue_row(client, untested)["state"] == "fix"
    assert issue_row(client, ready)["state"] == "ready"
    failed_row = issue_row(client, failed)
    assert failed_row["state"] == "uat" and any(s["key"] == "replay" and s["status"] == "failed" for s in failed_row["progress"])
    person_row = issue_row(client, person)
    assert person_row["state"] == "escalated" and person_row["reason"] == "It needs a refund tool."
    assert issue_row(client, open_id)["reason"] is None

    # the versions the agent answers with say which action the draft can take
    assert (draft_of(client, aid, 2)["releasable"], draft_of(client, aid, 2)["uat_status"], draft_of(client, aid, 2)["status"]) == (False, "", "draft")
    assert (draft_of(client, aid, 3)["releasable"], draft_of(client, aid, 3)["uat_status"]) == (True, "passed")
    assert (draft_of(client, aid, 4)["releasable"], draft_of(client, aid, 4)["uat_status"]) == (False, "failed")
    # an issue row names its agent, its metric and how many conversations it was read from
    assert {k: issue_row(client, ready)[k] for k in ("agent_id", "metric_name", "conversations")} == {"agent_id": aid, "metric_name": "Check", "conversations": 1}


def test_a_row_opens_to_its_conversations_what_was_tried_and_why_it_needs_a_person(client):
    pid, aid, mid = world(client)
    calls = [add_call(pid, aid, mid, False) for _ in range(2)]
    issue = add_issue(pid, aid, mid, calls, title="Needs a person", status="escalated", escalated_reason="Two drafts failed UAT.", escalated_at=utcnow(), escalated_version=2)
    add_draft(pid, aid, 2, issue, calls, replay="passed", uat="failed")

    d = client.get(f"/api/v1/loop/issues/{issue}").json()
    assert d["state"] == "escalated" and d["reason"] == "Two drafts failed UAT."
    assert {m["call_id"] for m in d["members"]} == set(calls)
    assert all(m["external_id"] and d["call_names"][str(m["call_id"])]["external_id"] == m["external_id"] for m in d["members"])
    assert [a["version"] for a in d["attempts"]] == [2] and d["attempts"][0]["outcome"]["state"] == "failed" and d["attempts"][0]["edits"]
    assert client.get("/api/v1/loop/issues/99999999").status_code == 404


def test_flagged_conversations_not_yet_analysed_are_counted_and_priced_by_the_diagnose_estimate(client):
    pid, aid, mid = world(client)
    for _ in range(3):
        add_call(pid, aid, mid, False)
    analysed = add_call(pid, aid, mid, False)
    add_issue(pid, aid, mid, [analysed])

    assert client.get("/api/v1/loop/summary", params={"agent_id": aid}).json()["issues"]["unanalyzed"] == 3
    e = client.get(f"/api/v1/agents/{aid}/loop/diagnose/estimate")
    assert e.status_code == 200
    est = e.json()
    assert est["failing"] >= 3 and est["conversations"] >= 3 and est["batch"] >= 1
    assert 0 <= est["model_calls"]["min"] <= est["model_calls"]["max"]
    assert isinstance(est["auto"], bool) and isinstance(est["root_cause"], bool)
    assert client.get("/api/v1/agents/99999999/loop/diagnose/estimate").status_code == 404


def test_a_viewer_reads_the_loop_and_every_action_is_refused(client, viewer):
    """The screen shows viewers no action button; the API refuses them as well, before it spends anything."""
    pid, aid, mid = world(client)
    calls = [add_call(pid, aid, mid, False)]
    issue = add_issue(pid, aid, mid, calls)
    add_draft(pid, aid, 2, issue, calls, replay="passed", uat="passed")
    org = client.get("/api/v1/auth/me").json()["project"]["name"]
    sign_in(viewer, org, role="viewer")

    for path in ("/loop/summary", "/loop/issues", f"/loop/issues/{issue}", f"/agents/{aid}/loop", f"/agents/{aid}/loop/diagnose/estimate"):
        assert viewer.get(f"/api/v1{path}").status_code == 200, path
    actions = [
        ("post", f"/agents/{aid}/versions/2/deploy", {}),
        ("post", f"/agents/{aid}/versions/2/test", None),
        ("post", f"/agents/{aid}/loop/fix", {"issue_ids": [issue]}),
        ("post", f"/agents/{aid}/loop/diagnose", {}),
        ("post", f"/agents/{aid}/issues/{issue}/root-cause", None),
    ]
    for method, path, body in actions:
        r = getattr(viewer, method)(f"/api/v1{path}", **({"json": body} if body is not None else {}))
        assert r.status_code == 403, (path, r.status_code)
    assert draft_of(client, aid, 2)["status"] == "draft"


FIXTURES = Path(__file__).resolve().parents[2] / "e2e" / "fixtures" / "loop-actions" / "world.json"
REFUND = "It needs a refund tool the agent does not have."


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
        if real and kept and all(k.isdigit() for k in (*real, *kept)):  # a map by id: its ids differ from run to run
            return same_shape(next(iter(real.values())), next(iter(kept.values())), path + "{}")
        out = [f"{path}.{k}: in the real answer, not in the mock" for k in real.keys() - kept.keys()]
        out += [f"{path}.{k}: in the mock, not in the real answer" for k in kept.keys() - real.keys()]
        for k in real.keys() & kept.keys():
            out += same_shape(real[k], kept[k], f"{path}.{k}")
        return out
    if isinstance(real, list) and isinstance(kept, list):
        return same_shape(real[0], kept[0], path + "[]")
    return [] if real == kept or {real, kept} <= {"int", "float"} else [f"{path}: {real} in the real answer, {kept} in the mock"]


def build_world(client):
    """Two agents and every state the Production loop page tells apart, made the way the loop makes them. Returns the answers
    the page reads, as the real routes give them now."""
    pid, a, mid = world(client, "Maple Dental Desk")  # names without digits: the browser tests read numbers off the page
    c = lambda n=1: [add_call(pid, a, mid, False) for _ in range(n)]  # noqa: E731
    rows: dict[str, int] = {}

    def issue(key, title, calls, **kw):
        # analysed the way the cause analysis stores it (root_cause.py): a missing tool is not a prompt's to fix
        cause = "tool" if key == "person" else "instruction_missing"
        result = lambda call: {"call_id": call, "metric": "Check", "check_really_failed": True, "cause": cause, "runner_up": None, "evidence": "q", "evidence_verified": True,  # noqa: E731
                               "reason": "Nothing the agent can say fixes this." if cause == "tool" else "Nothing in the prompt covers it.", "next_step": "A person looks.", "error": ""}
        root = {"cause": cause, "runner_up": None, "reason": result(calls[0])["reason"], "evidence": "q", "evidence_verified": True, "next_step": "A person looks.",
                "results": [result(x) for x in calls], "model": "claude-haiku", "analysed_at": utcnow().isoformat(), "review": None, "past_reviews": []}
        rows[key] = add_issue(pid, a, mid, calls, title=title, root_cause=root, **kw)
        return rows[key]

    calls = {k: c(2 if k in ("ready", "second") else 1) for k in ("ready", "second", "untested", "replayfail", "nofix", "person", "confirming", "replayed", "control", "backready", "backnofix", "backreplayed")}
    issue("ready", "Never repeats the appointment time back", calls["ready"])
    issue("second", "Confuses two patients with one name", calls["second"])
    issue("untested", "Quotes the wrong Saturday hours", calls["untested"])
    issue("replayfail", "Skips the insurance question", calls["replayfail"])
    issue("nofix", "Hangs up when a caller asks for a person", calls["nofix"])
    issue("person", "Needs a refund tool", calls["person"], status="escalated", escalated_reason=REFUND, escalated_at=utcnow(), escalated_version=7)
    issue("confirming", "Forgets the callback number", calls["confirming"])
    issue("replayed", "Offers a discount nobody approved", calls["replayed"])
    issue("control", "Misses the cancellation fee", calls["control"])
    issue("backready", "Drops the second caller", calls["backready"], reopened=1)
    issue("backnofix", "Mixes up two doctors", calls["backnofix"], reopened=1)
    issue("backreplayed", "Skips the allergy question", calls["backreplayed"], reopened=1)

    def put(number, keys, *, replay=None, uat=None, controls=None, status="draft"):
        ids = [rows[k] for k in keys]
        every = [x for k in keys for x in calls[k]]
        test: dict = {"call_ids": every, "control_ids": [], "locked_ids": []}
        if replay:
            ok = replay == "passed"
            rs = [{"issue_id": rows[k], "title": "t", "passed": len(calls[k]) if ok else 1, "total": len(calls[k]) if ok else 3, "failing": [] if ok else calls[k], "covers": calls[k]} for k in keys]
            test.update(rows=rs, controls=controls or {"passed": 0, "total": 0, "regressions": []})
            if uat:
                test["uat"] = {"status": uat, "mode": "replay", "rows": rs, "regressions": [], "call_ids": []}
        with session_scope() as db:
            db.add(AgentVersion(project_id=pid, agent_id=a, number=number, prompt=BASE + f" Rule {number}.", status=status, source="fix", issue_ids=ids,
                                hunks=[{"issue_id": i, "before": "", "after": f"Rule {number}.", "why": "w"} for i in ids], base_prompt=BASE, test=test,
                                released_at=utcnow() - timedelta(days=1) if status == "live" else None))

    put(3, ["ready", "second"], replay="passed", uat="passed")
    put(2, ["untested"])
    put(4, ["replayfail"], replay="failed")
    put(7, ["person"], replay="failed")
    put(8, ["replayed"], replay="passed")
    put(9, ["control"], replay="passed", controls={"passed": 1, "total": 2, "regressions": [calls["control"][0]]})
    put(10, ["backready"], replay="passed", uat="passed")
    put(11, ["backreplayed"], replay="passed")
    with session_scope() as db:
        db.get(AgentVersion, db.scalars(select(AgentVersion.id).where(AgentVersion.agent_id == a, AgentVersion.number == 1)).first()).status = "retired"
    put(5, ["confirming"], status="live")
    with session_scope() as db:
        db.get(Issue, rows["confirming"]).status = "fixed"
    for _ in range(2):
        add_call(pid, a, mid, True, started=utcnow() - timedelta(hours=1))

    # a second agent, on a platform the loop cannot place a live test on
    b = client.post("/api/v1/agents", json={"name": "Harbor Vapi Line", "provider": "vapi", "description": BASE}).json()["id"]
    with session_scope() as db:
        db.get(Agent, b).provider_config = {"assistant_id": "00000000-0000-4000-8000-000000000000"}
        m = Metric(project_id=pid, agent_id=b, name="Check", slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary", prompt="Check?\n\n{{transcript}}",
                   pass_condition={"op": "==", "value": True})
        db.add(m)
        db.flush()
        bm = m.id
        db.add(AgentVersion(project_id=pid, agent_id=b, number=1, prompt=BASE, status="live", source="manual", released_at=utcnow() - timedelta(days=3)))
    bc = [add_call(pid, b, bm, False)]
    bi = add_issue(pid, b, bm, bc, title="Reads the policy number wrong")
    rs = [{"issue_id": bi, "title": "t", "passed": 1, "total": 1, "failing": [], "covers": bc}]
    with session_scope() as db:
        db.add(AgentVersion(project_id=pid, agent_id=b, number=2, prompt=BASE + " Rule 2.", status="draft", source="fix", issue_ids=[bi], base_prompt=BASE,
                            hunks=[{"issue_id": bi, "before": "", "after": "Rule 2.", "why": "w"}],
                            test={"call_ids": bc, "control_ids": [], "locked_ids": [], "rows": rs, "controls": {"passed": 0, "total": 0, "regressions": []},
                                  "uat": {"status": "passed", "mode": "replay", "rows": rs, "regressions": [], "call_ids": []}}))

    get = lambda path, **q: client.get(f"/api/v1{path}", params=q).json()  # noqa: E731
    out = {
        "agents": {"A": {"id": a}, "B": {"id": b}},
        "summary": get("/loop/summary"),
        "issues": get("/loop/issues"),
        "dossier": get(f"/loop/issues/{rows['person']}"),
        "loops": {"A": get(f"/agents/{a}/loop"), "B": get(f"/agents/{b}/loop")},
        "estimate": get(f"/agents/{a}/loop/diagnose/estimate"),
    }
    # the jobs a page can meet, as the loop records them (loop_jobs._put_job): a fix running, a fix failed, a replay failed
    with session_scope() as db:
        db.get(Agent, a).loop_jobs = {"fix": {"status": "running", "started_at": utcnow().isoformat()}}
    out["fix_running"] = get(f"/agents/{a}/loop")["jobs"]
    with session_scope() as db:
        db.get(Agent, a).loop_jobs = {"fix": {"status": "failed", "started_at": utcnow().isoformat(), "finished_at": utcnow().isoformat(), "error": "The model refused to draft a fix."}}
    out["fix_failed"] = get(f"/agents/{a}/loop")["jobs"]
    with session_scope() as db:
        db.get(Agent, a).loop_jobs = {}
        v = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == a, AgentVersion.number == 2)).first()
        v.test = {**(v.test or {}), "replay": {"status": "failed", "started_at": utcnow().isoformat(), "finished_at": utcnow().isoformat(), "error": "The replay stopped: the judge model did not answer."}}
    out["replay_failed"] = next(x for x in get(f"/agents/{a}/loop")["versions"] if x["number"] == 2)["test"]["replay"]
    out["rows"] = rows
    return out


def test_the_browser_mocks_are_the_shape_the_real_routes_answer(own):
    """e2e/fixtures/loop-actions/world.json is what x10-production-loop.spec.ts serves as the API. It is captured from the real routes
    (UPDATE_LOOP_FIXTURES=1 writes it); this test fails when a route's answer changes shape and the file did not."""
    got = build_world(own)
    states = {i["title"]: i["state"] for i in got["issues"]["items"]}
    assert states["Never repeats the appointment time back"] == "ready" and states["Quotes the wrong Saturday hours"] == "fix"
    assert states["Offers a discount nobody approved"] == "uat" and states["Drops the second caller"] == "back" and states["Needs a refund tool"] == "escalated"
    assert states["Forgets the callback number"] == "confirming"
    if os.environ.get("UPDATE_LOOP_FIXTURES"):
        FIXTURES.parent.mkdir(parents=True, exist_ok=True)
        FIXTURES.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    kept = json.loads(FIXTURES.read_text())
    problems = []
    for key in ("summary", "issues", "dossier", "loops", "estimate", "fix_running", "fix_failed", "replay_failed"):
        problems += same_shape(shape(got[key]), shape(kept[key]), key)
    assert not problems, "\n".join(problems)


def test_a_release_that_asks_for_a_draft_only_is_refused_for_a_version_that_is_not_one(client):
    """Release is pressed on a dialog that may have been open a while: with draft_only the server answers 409 for a retired or live
    version and changes nothing; without the flag a release of an old version still rolls the prompt back, as it does today."""
    pid, aid, _ = world(client)
    with session_scope() as db:
        db.add(AgentVersion(project_id=pid, agent_id=aid, number=2, prompt=BASE + " Newer.", status="live", source="manual", released_at=utcnow()))
        old = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == aid, AgentVersion.number == 1)).first()
        old.status = "retired"
    before = client.get(f"/api/v1/agents/{aid}").json()["description"]

    for number in (1, 2):  # retired, then live
        r = client.post(f"/api/v1/agents/{aid}/versions/{number}/deploy", json={"draft_only": True})
        assert r.status_code == 409, (number, r.status_code, r.text)
    assert client.get(f"/api/v1/agents/{aid}").json()["description"] == before
    assert [(v["number"], v["status"]) for v in client.get(f"/api/v1/agents/{aid}/loop").json()["versions"]] == [(1, "retired"), (2, "live")]

    r = client.post(f"/api/v1/agents/{aid}/versions/1/deploy", json={})
    assert r.status_code == 200, r.text
    live = [v for v in r.json()["versions"] if v["status"] == "live"]
    assert len(live) == 1 and live[0]["prompt"] == BASE  # rolled back to the old prompt
