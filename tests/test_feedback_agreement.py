# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Agreement compares the metric's current result on each labelled call with that label's correct value, so it
moves after a re-score, and "Suggest a better prompt" learns from the disagreements that are still there."""
import secrets

import pytest
from app.db import session_scope
from app.main import app
from app.models import CallLog, Metric, Score
from app.routers import metrics as metrics_router
from app.services import scores
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified
from conftest import sign_in

TRANSCRIPT = [{"role": "agent", "content": "Hello, how can I help?"}, {"role": "caller", "content": "Bye."}]


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Agree {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def _metric(client, eval_type: str, values: list) -> tuple[int, list[int]]:
    """A judge metric with one scored call per value."""
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    tag = secrets.token_hex(3)
    with session_scope() as db:
        m = Metric(project_id=pid, name=f"Judge {tag}", slug=f"judge_{tag}", type="llm_judge", eval_type=eval_type, prompt="Did the agent help?")
        db.add(m)
        db.flush()
        calls = []
        for i, value in enumerate(values):
            call = CallLog(project_id=pid, external_id=f"agree-{tag}-{i}", status="completed", transcript=TRANSCRIPT)
            db.add(call)
            db.flush()
            db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m.id, metric_name=m.name, eval_type=eval_type, status="ok", value=value))
            calls.append(call.id)
        return m.id, calls


def _rescore(metric_id: int, call_id: int, value, status: str = "ok") -> None:
    with session_scope() as db:
        s = db.scalars(select(Score).where(Score.metric_id == metric_id, Score.call_log_id == call_id)).one()
        s.value, s.status = value, status
        flag_modified(s, "value")  # 1 == True to SQLAlchemy: without this, True -> 1 would not be written


def _label(client, metric_id, call_id, agrees, expected=None):
    r = client.post("/api/v1/feedback", json={"metric_id": metric_id, "call_log_id": call_id, "agrees": agrees, "expected_value": expected})
    assert r.status_code == 200, r.text


def _feedback(client, mid):
    return client.get(f"/api/v1/metrics/{mid}/feedback").json()


def _stats(client, mid):
    return next(m for m in client.get("/api/v1/metrics").json() if m["id"] == mid)["stats"]


def test_agreement_follows_the_current_result_after_a_rescore(client):
    mid, (a, b, c) = _metric(client, "binary", [True, False, True])
    _label(client, mid, a, agrees=False)  # judge said Yes, reviewer: wrong, so No is correct
    _label(client, mid, b, agrees=True)  # judge said No, reviewer: right
    _label(client, mid, c, agrees=True)

    fb = _feedback(client, mid)
    assert fb["total"] == 3 and fb["compared"] == 3 and fb["agreement"] == pytest.approx(0.667, abs=1e-3)
    assert {lab["call_log_id"]: lab["matches_now"] for lab in fb["labels"]} == {a: False, b: True, c: True}
    assert _stats(client, mid)["agreement"] == pytest.approx(0.667, abs=1e-3)

    _rescore(mid, a, False)  # a better prompt, re-scored: now matches the reviewer
    fb = _feedback(client, mid)
    assert fb["agreement"] == 1.0 and all(lab["matches_now"] for lab in fb["labels"])
    stats = _stats(client, mid)
    assert stats["agreement"] == 1.0 and stats["labels"] == 3

    _rescore(mid, b, True)  # and a regression on a call the reviewer had agreed with
    fb = _feedback(client, mid)
    assert fb["agreement"] == pytest.approx(0.667, abs=1e-3)
    assert {lab["call_log_id"]: lab["matches_now"] for lab in fb["labels"]}[b] is False


def test_results_that_cannot_be_compared_are_left_out(client):
    mid, (a, b, c) = _metric(client, "numeric", [3, 5, 7])
    _label(client, mid, a, agrees=False)  # wrong, but no correct number given
    _label(client, mid, b, agrees=True)
    _label(client, mid, c, agrees=False, expected=8)

    fb = _feedback(client, mid)
    # a: the current result is the very value the reviewer rejected, so it still disagrees
    assert {lab["call_log_id"]: lab["matches_now"] for lab in fb["labels"]} == {a: False, b: True, c: False}
    assert fb["compared"] == 3 and fb["agreement"] == pytest.approx(0.333, abs=1e-3)

    _rescore(mid, a, 4)  # a different number: unknown whether it is right now
    _rescore(mid, c, None, status="error")  # an errored result has nothing to compare
    fb = _feedback(client, mid)
    assert {lab["call_log_id"]: lab["matches_now"] for lab in fb["labels"]} == {a: None, b: True, c: None}
    assert fb["total"] == 3 and fb["compared"] == 1 and fb["agreement"] == 1.0
    assert _stats(client, mid)["agreement"] == 1.0


def test_improve_learns_from_current_disagreements(client, monkeypatch):
    seen = {}

    async def fake_improve(llm, metric, examples):
        seen["examples"] = examples
        return {"diagnosis": "", "prompt": metric["prompt"], "changes": []}

    monkeypatch.setattr(metrics_router.generation, "improve_metric", fake_improve)
    mid, (a, b) = _metric(client, "binary", [True, True])
    _label(client, mid, a, agrees=False)  # Wrong at labelling time
    _label(client, mid, b, agrees=True)  # Right at labelling time

    _rescore(mid, a, False)  # the re-score fixed a
    r = client.post(f"/api/v1/metrics/{mid}/improve")
    assert r.status_code == 422 and "no disagreement" in r.json()["detail"].lower()

    _rescore(mid, b, False)  # ... and broke b, which every stored label calls right
    r = client.post(f"/api/v1/metrics/{mid}/improve")
    assert r.status_code == 200, r.text
    first = seen["examples"][0]
    assert first["call_log_id"] == b
    assert first["agrees"] is False and first["judged_value"] is False and first["expected_value"] is True
    other = seen["examples"][1]
    assert other["call_log_id"] == a and other["agrees"] is True and other["judged_value"] is False


def test_true_is_not_one_after_a_type_change(client):
    """A binary metric changed to a score: a label saying True does not match a current score of 1."""
    mid, (a, b) = _metric(client, "binary", [True, False])
    _label(client, mid, a, agrees=True)
    _label(client, mid, b, agrees=True)
    _rescore(mid, a, 1)
    _rescore(mid, b, 0)
    fb = _feedback(client, mid)
    assert {lab["call_log_id"]: lab["matches_now"] for lab in fb["labels"]} == {a: False, b: False}
    assert fb["agreement"] == 0.0


def test_numbers_compare_numerically(client):
    mid, (a,) = _metric(client, "numeric", [4])
    _label(client, mid, a, agrees=False, expected=4.0)
    assert _feedback(client, mid)["labels"][0]["matches_now"] is True


def test_improve_says_when_nothing_could_be_compared(client):
    mid, (a,) = _metric(client, "binary", [True])
    _label(client, mid, a, agrees=False)
    _rescore(mid, a, None, status="error")
    r = client.post(f"/api/v1/metrics/{mid}/improve")
    assert r.status_code == 422
    detail = r.json()["detail"].lower()
    assert "could be compared" in detail and "match every label" not in detail


def test_metric_list_queries_only_labelled_scores(client, monkeypatch):
    """GET /metrics reads the current result of labelled calls only: unlabelled scores never reach Python."""
    mid, calls = _metric(client, "binary", [True] * 30)
    _label(client, mid, calls[0], agrees=True)
    asked, real = set(), scores.scores_of

    def read(db, call_ids):
        asked.update(call_ids)
        return real(db, call_ids)

    monkeypatch.setattr(scores, "scores_of", read)
    listed = client.get("/api/v1/metrics").json()
    assert next(m for m in listed if m["id"] == mid)["stats"]["agreement"] == 1.0
    assert asked == {calls[0]}
