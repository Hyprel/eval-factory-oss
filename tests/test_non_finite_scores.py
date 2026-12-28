# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A metric that returns NaN or infinity gets an error of its own; it never fails the request or the other scores."""
import asyncio
import json
import secrets

import pytest
from app.db import session_scope
from app.eval import engine
from app.eval.judge import coerce_value, json_safe
from app.main import app
from app.models import CallLog, Score
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

TURNS = [{"role": "agent", "content": "Hello"}, {"role": "user", "content": "Hi"}]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Non-finite")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def stored_call(pid):
    with session_scope() as db:
        call = CallLog(project_id=pid, source="api", external_id=f"nan-{secrets.token_hex(4)}", status="completed", transcript=TURNS)
        db.add(call)
        db.flush()
        return call.id


@pytest.mark.parametrize("eval_type", ["numeric", "score", "binary"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 10**400])
def test_coerce_refuses_what_is_not_finite(eval_type, value):
    with pytest.raises(ValueError):
        coerce_value(eval_type, value)


@pytest.mark.parametrize("text", ["nan", "inf", "-Infinity"])
def test_coerce_refuses_the_words_too(text):
    with pytest.raises(ValueError):
        coerce_value("numeric", text)


def test_finite_values_are_unchanged():
    assert coerce_value("numeric", 1.5) == 1.5 and coerce_value("numeric", "2") == 2
    assert coerce_value("score", 4) == 4 and coerce_value("binary", 0) is False


def test_json_safe_cleans_nested_values():
    assert json_safe({"a": [float("nan"), 1.5, {"b": float("inf")}], "c": "nan", "d": True}) == {"a": [None, 1.5, {"b": None}], "c": "nan", "d": True}


@pytest.mark.parametrize("code", ["_result = float('nan')", "_result = float('inf')", "_result = 1\n_evidence = [{'timestamp': '00:01', 'quote': float('nan')}]"])
def test_preview_answers(client, code):
    r = client.post("/api/v1/metrics/preview", json={
        "metric": {"name": "x", "type": "custom_code", "eval_type": "numeric", "code": code}, "call_ids": [stored_call(client.pid)]})
    assert r.status_code == 200, r.text
    result = r.json()["results"][0]
    if "_evidence" in code:
        assert result["status"] == "ok" and result["value"] == 1
    else:
        assert result["status"] == "error" and result["value"] is None and "finite" in result["explanation"]


def test_a_nan_metric_does_not_stop_the_other_scores(client):
    ids = {}
    for name, code in (("NaN", "_result = float('nan')"), ("Good", "_result = 7")):
        r = client.post("/api/v1/metrics", json={"name": f"{name} {secrets.token_hex(3)}", "type": "custom_code", "eval_type": "numeric", "code": code})
        assert r.status_code in (200, 201), r.text
        ids[name] = r.json()["id"]
    cid = stored_call(client.pid)
    asyncio.run(engine.evaluate_call(cid))
    with session_scope() as db:
        rows = {s.metric_id: (s.status, s.value) for s in db.scalars(select(Score).where(Score.call_log_id == cid))}
        assert db.get(CallLog, cid).status == "completed"
    assert rows[ids["Good"]] == ("ok", 7)
    assert rows[ids["NaN"]] == ("error", None)


def test_a_library_score_that_is_nan_is_an_error(monkeypatch):
    async def run(*_a, **_k):
        return engine.Verdict(value=float("nan"), details={"raw": float("nan")})

    monkeypatch.setattr(engine, "judge", run)
    out = asyncio.run(engine.score_one({"type": "llm_judge", "eval_type": "numeric", "prompt": "x"}, {}, object()))
    assert out["status"] == "error" and out["value"] is None and out["passed"] is None
    json.dumps(out, allow_nan=False)
