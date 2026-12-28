# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Details of the loop, conversations and metrics: old draft notes, the loop milestone tile, the DeepEval
re-score estimate, stale scores after a changed re-send and duration from a plain-text transcript. No network."""
import importlib.util
import secrets
from pathlib import Path

import pytest
from background import Asked
from app.services import recording as recording_service
from app.db import session_scope
from app.main import app
from app.models import AgentVersion
from fastapi.testclient import TestClient
from conftest import needs_script, sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"P3c polish {secrets.token_hex(3)}", name="Asha Rao")
        yield c


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# old draft notes name the issues they carry now


@needs_script("refresh_draft_notes.py")
def test_refresh_draft_notes_rewrites_fix_for_from_current_issue_ids(client):
    from app import loop_stages
    from test_escalate import new_agent

    project_id, agent_id, _ = new_agent(client)
    rows = [  # number, status, issue_ids, note, expected note after
        (2, "draft", [169], "Fix for #169, #167, #168", "Fix for #169"),
        (3, "draft", [169], "Fix for #169, #167, #168 (v2 without #170, handed to a person)", "Fix for #169 (v2 without #170, handed to a person)"),
        (4, "draft", [169], "Fix for #167", "Fix for #169"),
        (5, "retired", [169, 171], "Fix for #167", "Fix for #169, #171"),
        (6, "set_aside", [], "Fix for #168 · set aside: its issues left it", "Fix for #168 · set aside: its issues left it"),
        (7, "draft", [169], "Fix for #169", "Fix for #169"),
        (8, "draft", [169], "Edited by hand", "Edited by hand"),
    ]
    with session_scope() as db:
        for n, status, ids, note, _ in rows:
            db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=n, prompt=f"p{n}", status=status, source="fix",
                                issue_ids=ids, hunks=[], note=note, test={}))
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=9, prompt="p9", status="live", source="manual",
                            issue_ids=[169], note="Fix for #1", test={}))

    def notes():
        with session_scope() as db:
            return {v.number: v.note for v in db.query(AgentVersion).filter_by(agent_id=agent_id)}

    with session_scope() as db:
        dry = loop_stages.refresh_all_notes(db, dry_run=True, project_id=project_id)
        db.rollback()
    assert dry[project_id]["versions"] == 4
    assert notes()[2] == "Fix for #169, #167, #168"  # a dry run writes nothing

    script = _script("refresh_draft_notes")
    with session_scope() as db:
        report = loop_stages.refresh_all_notes(db, project_id=project_id)
    assert report[project_id]["versions"] == 4
    after = notes()
    for n, _, _, _, want in rows:
        assert after[n] == want, n
    assert after[9] == "Fix for #1"  # a manual version is not the loop's
    with session_scope() as db:
        assert loop_stages.refresh_all_notes(db, project_id=project_id) == {}  # idempotent
    assert callable(script.main)


# a changed re-send that is not scored marks the old scores stale

import asyncio  # noqa: E402
import json  # noqa: E402

from app.eval import engine  # noqa: E402
from app.models import CallLog, Score  # noqa: E402

TURNS = [{"role": "agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 1.5},
         {"role": "caller", "content": "My balance please.", "start_time": 2.0, "end_time": 3.0}]


@pytest.fixture()
def calls_client(client, monkeypatch):
    client.scored = Asked()
    monkeypatch.setattr(recording_service, "_spawn_recording_fetch", lambda call_id: None)
    return client


def add(client, ext, turns=TURNS, raw=None, **fields):
    r = client.post("/api/v1/calls/add", data={"external_id": ext, "transcript": raw if raw is not None else json.dumps(turns), **fields})
    assert r.status_code == 200, r.text
    return r.json()


def _scored(cid):
    with session_scope() as db:
        call = db.get(CallLog, cid)
        call.status, call.success, call.unscored = "completed", True, 0
        db.add(Score(project_id=call.project_id, call_log_id=cid, metric_name="Polite", metric_type="llm_judge", eval_type="binary",
                     status="ok", value=True, passed=True, explanation="Quoted: 'Hello, how can I help?'"))


def _meta(client, cid):
    return client.get(f"/api/v1/calls/{cid}").json()["metadata"]


def test_a_changed_resend_without_scoring_marks_the_old_scores_stale(calls_client):
    c = calls_client
    ext = f"stale-{secrets.token_hex(4)}"
    cid = add(c, ext)["id"]
    _scored(cid)
    add(c, ext, evaluate="false")  # identical: the scores still fit
    assert not _meta(c, cid).get("scores_stale")
    changed = [{**TURNS[0], "content": "Hi there."}, TURNS[1]]
    add(c, ext, changed, evaluate="false")
    assert _meta(c, cid).get("scores_stale") is True
    with session_scope() as db:  # verdicts are not touched
        assert db.get(CallLog, cid).success is True
        assert db.query(Score).filter_by(call_log_id=cid).one().passed is True
    # a sender cannot set or clear it
    add(c, ext, changed, evaluate="false", metadata=json.dumps({"scores_stale": False}))
    assert _meta(c, cid).get("scores_stale") is True


def test_a_changed_resend_that_is_scored_is_not_marked_and_scoring_clears_the_mark(calls_client, monkeypatch):
    c = calls_client
    ext = f"stale2-{secrets.token_hex(4)}"
    cid = add(c, ext)["id"]
    assert c.scored == [cid]
    _scored(cid)
    add(c, ext, [{**TURNS[0], "content": "Hi there."}, TURNS[1]])  # evaluate=true: scored again
    assert not _meta(c, cid).get("scores_stale") and c.scored == [cid, cid]
    _scored(cid)
    add(c, ext, [{**TURNS[0], "content": "Good day."}, TURNS[1]], evaluate="false")
    assert _meta(c, cid)["scores_stale"] is True

    async def no_scores(metrics, data, resolver, on_result=None):
        return []

    monkeypatch.setattr(engine, "score_all", no_scores)
    asyncio.run(engine.evaluate_call(cid, [123456]))  # scoring some metrics only: the others are still stale
    assert _meta(c, cid)["scores_stale"] is True
    asyncio.run(engine.evaluate_call(cid))
    assert "scores_stale" not in _meta(c, cid)


def test_a_new_conversation_or_one_never_scored_is_not_marked(calls_client):
    c = calls_client
    ext = f"stale3-{secrets.token_hex(4)}"
    cid = add(c, ext, evaluate="false")["id"]
    add(c, ext, [{**TURNS[0], "content": "Hi there."}, TURNS[1]], evaluate="false")
    assert not _meta(c, cid).get("scores_stale")


# a plain-text transcript keeps the duration it has


def test_a_plain_text_transcript_keeps_the_conversations_duration(calls_client):
    c = calls_client
    ext = f"dur-{secrets.token_hex(4)}"
    cid = add(c, ext)["id"]
    with session_scope() as db:
        call = db.get(CallLog, cid)
        call.duration_s, call.recording_path = 3.0, "local://rec.mp3"
    out = add(c, ext, raw="Agent: Hello\nCaller: My balance please.", evaluate="false")
    assert out["duration_s"] == 3.0
    untimed = [{"role": "agent", "content": "Hi"}, {"role": "caller", "content": "Balance?"}]
    assert add(c, ext, untimed, evaluate="false")["duration_s"] == 3.0
    # a duration sent with it, or turn times, still win
    assert add(c, ext, raw="Agent: Hello", duration_s="7.5", evaluate="false")["duration_s"] == 7.5
    assert add(c, ext, TURNS, evaluate="false")["duration_s"] == 3.0
    # a new chat with no timing has none
    assert add(c, f"dur-new-{secrets.token_hex(4)}", raw="Agent: Hello", evaluate="false")["duration_s"] in (0, 0.0, None)
