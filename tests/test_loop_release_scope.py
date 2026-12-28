# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A newer draft never hides a fix that is ready to release. Ravi in production: v11 passed replay and UAT
for #169; "redraft for all" then made v14 for #168, #169 and #176, whose replay broke a control. v11 must still be
offered for release. tests/test_fix_chosen_issues.py drafts a fix for chosen issues on the same set-up."""
import secrets

import pytest
from app.db import session_scope
from app.main import app
from app.models import AgentVersion, CallLog, Issue, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in

PROMPT = "Answer fee questions."
QUOTE = "I cannot tell you the fee."
TRANSCRIPT = [{"role": "caller", "content": "What is the fee?", "start_time": 0}, {"role": "agent", "content": QUOTE, "start_time": 2}]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Release scope {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def _passing(issue_ids, call_ids, uat=True, control_ok=True):
    test = {"call_ids": call_ids, "control_ids": [], "rows": [{"issue_id": i, "title": "t", "passed": 1, "total": 1, "failing": []} for i in issue_ids],
            "controls": {"passed": 1 if control_ok else 0, "total": 1, "regressions": [] if control_ok else [call_ids[0]]}}
    if uat:
        test["uat"] = {"status": "passed", "rows": [{"issue_id": i, "passed": 1, "total": 1} for i in issue_ids]}
    return test


def setup(client, newer_passes=False):
    """Live v(n+1) on PROMPT; v(n+2) a releasable draft for A; v(n+3) a redraft for A, B and C whose replay broke a
    control (or, with newer_passes, one that passed replay and UAT too); D a new open issue no draft carries."""
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Ravi {secrets.token_hex(2)}", "provider": "vapi", "description": PROMPT}).json()
    with session_scope() as db:
        m = Metric(project_id=pid, agent_id=agent["id"], name="Exact fees", slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                   prompt="Exact fees?", pass_condition={"op": "==", "value": True})
        db.add(m)
        db.flush()
        calls = []
        for _ in range(4):
            c = CallLog(project_id=pid, agent_id=agent["id"], source="seed", external_id=f"r-{secrets.token_hex(4)}", status="completed", success=False,
                        transcript=TRANSCRIPT, duration_s=5)
            db.add(c)
            db.flush()
            db.add(Score(project_id=pid, call_log_id=c.id, metric_id=m.id, metric_name=m.name, metric_type="llm_judge", eval_type="binary", status="ok",
                         value=False, passed=False))
            calls.append(c.id)
        issues = []
        for k in range(4):
            i = Issue(project_id=pid, agent_id=agent["id"], title=f"Fee problem {k}", kind="business", cause=f"fee_{k}_{secrets.token_hex(2)}",
                      metric_id=m.id, metric_name=m.name, evidence=[{"call_id": calls[k], "quote": QUOTE, "span": "", "note": ""}], status="open")
            db.add(i)
            issues.append(i)
        db.flush()
        a, b, c_, d = (i.id for i in issues)
        n = db.query(AgentVersion).filter(AgentVersion.agent_id == agent["id"]).count()
        for v in db.query(AgentVersion).filter(AgentVersion.agent_id == agent["id"]).all():
            v.status = "retired" if v.status == "live" else v.status
        live = AgentVersion(project_id=pid, agent_id=agent["id"], number=n + 1, prompt=PROMPT, status="live", source="manual", issue_ids=[], hunks=[], test={})
        ready = AgentVersion(project_id=pid, agent_id=agent["id"], number=n + 2, prompt=PROMPT + " Rule A.", status="draft", source="fix", issue_ids=[a],
                             hunks=[{"issue_id": a, "before": "", "after": "Rule A."}], base_prompt=PROMPT, note=f"Fix for #{a}",
                             test=_passing([a], [calls[0]]))
        redraft = AgentVersion(project_id=pid, agent_id=agent["id"], number=n + 3, prompt=PROMPT + " Rule A2. Rule B. Rule C.", status="draft", source="fix",
                               issue_ids=[a, b, c_], hunks=[{"issue_id": x, "before": "", "after": f"Rule {x}."} for x in (a, b, c_)], base_prompt=PROMPT,
                               note=f"Fix for #{a}, #{b}, #{c_}",
                               test=_passing([a, b, c_], calls[:3], uat=newer_passes, control_ok=newer_passes))
        db.add_all([live, ready, redraft])
        db.flush()
        return {"agent": agent["id"], "a": a, "b": b, "c": c_, "d": d, "live": live.number, "ready": ready.number, "redraft": redraft.number, "calls": calls}


def _loop(client, agent_id):
    return client.get(f"/api/v1/agents/{agent_id}/loop").json()


def _issue(data, issue_id):
    return next(i for i in data["issues"] if i["id"] == issue_id)


def _version(data, number):
    return next(v for v in data["versions"] if v["number"] == number)




def test_a_newer_draft_that_fails_replay_does_not_hide_the_release_of_a_ready_fix(client):
    s = setup(client)
    data = _loop(client, s["agent"])
    assert _version(data, s["ready"])["releasable"] and not _version(data, s["redraft"])["releasable"]
    issue = _issue(data, s["a"])
    assert issue["stage"] == "release" and issue["version"] == s["ready"]
    assert issue["note"].startswith(f"Draft v{s['ready']} passed UAT, ready to release")
    assert f"v{s['redraft']}" in issue["note"] and issue["newer"] == s["redraft"]
    # the issues only the redraft carries stay on it
    assert _issue(data, s["b"])["stage"] == "fix" and _issue(data, s["b"])["version"] == s["redraft"]
    assert next(st for st in data["stages"] if st["key"] == "release")["count"] == 1

    # the /loop page says the same
    rows = client.get("/api/v1/loop/issues", params={"agent_id": s["agent"]}).json()["items"]
    row = next(r for r in rows if r["id"] == s["a"])
    assert row["state"] == "ready"
    assert {st["key"]: st for st in row["progress"]}["released"]["status"] == "pending"

    # and it can be released: the safeguards that apply still pass
    r = client.post(f"/api/v1/agents/{s['agent']}/versions/{s['ready']}/deploy", json={})
    assert r.status_code == 200, r.text
    data = _loop(client, s["agent"])
    assert _issue(data, s["a"])["stage"] == "verify"
    # the redraft now sits on an older prompt: it has to be revised, never released over the fix
    assert _version(data, s["redraft"])["stale"] and not _version(data, s["redraft"])["releasable"]


def test_a_newer_draft_that_passes_supersedes_the_older_ready_fix(client):
    s = setup(client, newer_passes=True)
    data = _loop(client, s["agent"])
    issue = _issue(data, s["a"])
    assert issue["stage"] == "release" and issue["version"] == s["redraft"] and not issue.get("newer")


def test_a_ready_fix_made_stale_is_not_offered(client):
    s = setup(client)
    # a Setup edit changed the prompt since: the ready draft would undo it, so the issue goes back to its newest draft
    assert client.patch(f"/api/v1/agents/{s['agent']}", json={"description": PROMPT + " Be polite."}).status_code == 200
    data = _loop(client, s["agent"])
    assert not _version(data, s["ready"])["releasable"]
    issue = _issue(data, s["a"])
    assert issue["stage"] == "fix" and issue["version"] == s["redraft"]
