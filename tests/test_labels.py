# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Labels belong to people: one active label each per metric version and conversation, with the text its reviewer saw."""
import hashlib
import secrets
import threading

import pytest
from app import analytics_store
from app.config import settings
from app.db import session_scope
from app.main import app
from app.models import CallLog, Feedback, HumanLabel, Metric, Score
from app.services import conversations, labels
from app.services.errors import AnalyticsUnavailable
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

SAID = [{"role": "agent", "content": "Hello.", "start_time": 0}, {"role": "caller", "content": "My number is 9876543210.", "start_time": 2}]


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def org():
    return f"Labels {secrets.token_hex(3)}"


@pytest.fixture()
def asha(client, org):
    return sign_in(None, org, email=f"Asha.{org[-6:]}@example.test", name="Asha")


@pytest.fixture()
def ravi(client, org):
    return sign_in(None, org, email=f"ravi.{org[-6:]}@example.test", name="Ravi")


@pytest.fixture()
def scored(client, asha):
    return make_scored(client, asha)


def make_scored(client, headers, value=True, copied=True):
    """(metric id, conversation id) with one result."""
    pid = client.get("/api/v1/auth/me", headers=headers).json()["project"]["id"]
    tag = secrets.token_hex(4)
    with session_scope() as db:
        m = Metric(project_id=pid, name=tag, slug=tag, type="llm_judge", eval_type="binary", prompt="Helpful?", version=4)
        call = CallLog(project_id=pid, external_id=tag, status="completed", transcript=SAID)
        db.add_all([m, call])
        db.flush()
        if copied:
            conversations.set_transcript(db, call, SAID)
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m.id, metric_name=tag, metric_version=2, eval_type="binary", status="ok", value=value, passed=value))
        return m.id, call.id


def give(client, headers, scored, agrees=True, status=200, **more):
    r = client.post("/api/v1/feedback", json={"metric_id": scored[0], "call_log_id": scored[1], "agrees": agrees, **more}, headers=headers)
    assert r.status_code == status, r.text
    return r.json()


def listed(client, headers, mid):
    return client.get(f"/api/v1/metrics/{mid}/feedback", headers=headers).json()


def on_page(client, headers, scored):
    """What the conversation page shows for the result."""
    return next(s for s in client.get(f"/api/v1/calls/{scored[1]}", headers=headers).json()["scores"] if s["metric_id"] == scored[0])["feedback"]


def stored(scored):
    with session_scope() as db:
        found = list(db.scalars(select(HumanLabel).where(HumanLabel.metric_id == scored[0]).order_by(HumanLabel.created_at)))
        db.expunge_all()
        return found


def test_two_people_disagree_and_one_changes_their_mind(client, asha, ravi, scored):
    hers, his = give(client, asha, scored, True, comment="fine"), give(client, ravi, scored, False)
    assert hers["id"] != his["id"] and his["history"] == [] and his["expected_value"] is False and hers["metric_version"] == 2
    fb = listed(client, asha, scored[0])
    assert {x["reviewer"]: x["matches_now"] for x in fb["labels"]} == {"Asha": True, "Ravi": False}
    assert (fb["total"], fb["compared"], fb["agreement"], fb["disagreements"]) == (2, 2, 0.5, 1)

    changed = give(client, ravi, scored, True, comment="on second thought")
    [old] = changed["history"]
    assert old["agrees"] is False and old["at"] == his["updated_at"]
    assert [(r.reviewer, r.agrees, r.archived_reason) for r in stored(scored)] == [("Asha", True, None), ("Ravi", False, "replaced"), ("Ravi", True, None)]
    fb = listed(client, asha, scored[0])
    assert fb["agreement"] == 1.0 and fb["total"] == 2
    assert next(x for x in fb["labels"] if x["reviewer"] == "Asha")["history"] == []
    assert next(m for m in client.get("/api/v1/metrics", headers=asha).json() if m["id"] == scored[0])["stats"]["labels"] == 2


def test_the_same_address_in_other_letters_is_the_same_person(client, org, scored):
    for name, email in (("Asha", "KEY@example.test"), ("Asha R", "key@example.test")):
        give(client, sign_in(None, org, email=email, name=name), scored)
    assert [r.archived_reason for r in stored(scored)] == ["replaced", None]


def test_a_new_metric_version_gets_a_label_of_its_own(client, asha, scored):
    give(client, asha, scored)
    with session_scope() as db:
        db.scalars(select(Score).where(Score.metric_id == scored[0])).one().metric_version = 3
    assert give(client, asha, scored, False)["metric_version"] == 3
    assert [(r.metric_version, r.archived_at) for r in stored(scored)] == [(2, None), (3, None)]


def test_removing_a_label(client, asha, ravi, scored):
    hers, his = give(client, asha, scored), give(client, ravi, scored, False)
    r = client.delete(f"/api/v1/feedback/{hers['id']}", headers=ravi)
    assert r.status_code == 403 and "Someone else" in r.json()["detail"]
    assert client.delete(f"/api/v1/feedback/{his['id']}", headers=ravi).status_code == 200
    assert client.delete(f"/api/v1/feedback/{his['id']}", headers=ravi).status_code == 404
    assert [(r.reviewer, r.archived_reason) for r in stored(scored)] == [("Asha", None), ("Ravi", "removed")]
    assert [x["reviewer"] for x in listed(client, asha, scored[0])["labels"]] == ["Asha"]


def test_the_conversation_page_shows_and_removes_the_newest_label(client, asha, ravi, scored):
    """ScoresPanel reads `feedback` of each result and removes it by its id."""
    hers = give(client, asha, scored, comment="fine")
    his = give(client, ravi, scored, False, comment="wrong")
    shown = on_page(client, ravi, scored)
    assert (shown["id"], shown["reviewer"], shown["agrees"], shown["comment"], shown["expected_value"]) == (his["id"], "Ravi", False, "wrong", False)
    assert client.delete(f"/api/v1/feedback/{shown['id']}", headers=ravi).status_code == 200
    assert on_page(client, ravi, scored)["id"] == hers["id"]
    assert client.delete(f"/api/v1/feedback/{hers['id']}", headers=asha).status_code == 200
    assert on_page(client, ravi, scored) is None


def test_nothing_crosses_projects_and_viewers_only_read(client, org, asha, scored):
    hers = give(client, asha, scored)
    stranger = sign_in(None, f"Other {org}", email=f"asha.{org[-6:]}@example.test", name="Asha")  # the same person, elsewhere
    assert client.delete(f"/api/v1/feedback/{hers['id']}", headers=stranger).status_code == 404
    assert client.get(f"/api/v1/metrics/{scored[0]}/feedback", headers=stranger).status_code == 404
    give(client, stranger, scored, status=404)
    give(client, stranger, (make_scored(client, stranger)[0], scored[1]), status=404)
    viewer = sign_in(None, org, role="viewer")
    give(client, viewer, scored, status=403)
    assert client.delete(f"/api/v1/feedback/{hers['id']}", headers=viewer).status_code == 403
    assert len(stored(scored)) == 1


def test_the_text_stays_as_the_reviewer_saw_it(client, asha, scored):
    give(client, asha, scored)
    with session_scope() as db:
        conversations.set_transcript(db, db.get(CallLog, scored[1]), [{"role": "agent", "content": "Changed.", "start_time": 0}])
    [label] = stored(scored)
    assert label.pinned_text == "[00:00] Agent: Hello.\n[00:02] Caller: My number is 9876543210."
    assert label.pinned_sha256 == hashlib.sha256(label.pinned_text.encode()).hexdigest() and label.judged_state == "pass"


def test_odd_characters_do_not_stop_a_label(client, asha):
    scored = make_scored(client, asha, copied=False)
    with session_scope() as db:
        db.get(CallLog, scored[1]).transcript = [{"role": "agent", "content": "a\x00b \ud800", "start_time": 0}]
    give(client, asha, scored)
    assert stored(scored)[0].pinned_text == "[00:00] Agent: ab ?"


@pytest.mark.parametrize("copied", [False, True])
def test_what_is_kept_is_masked(client, asha, monkeypatch, copied):
    """A conversation stored before masking: its old column still has the number, its copy in ClickHouse does not."""
    scored = make_scored(client, asha, copied=False)
    monkeypatch.setattr(settings, "pii_masking", True)
    if copied:
        with session_scope() as db:
            call = db.get(CallLog, scored[1])
            conversations.copy_legacy(db, call, [{**t, "content": t["content"].replace("9876543210", "[PHONE_1]")} for t in call.transcript])
    out = give(client, asha, scored, False, expected_value="call 9876543210", comment="ring 9876543210")
    [label] = stored(scored)
    assert "9876543210" not in f"{label.pinned_text} {label.comment} {label.expected_value} {out}"
    assert "Hello." in label.pinned_text


def test_without_clickhouse_nothing_is_saved(client, asha, scored, monkeypatch):
    def down(*_a, **_k):
        raise AnalyticsUnavailable("down")

    monkeypatch.setattr(analytics_store, "read_steps", down)
    give(client, asha, scored, status=503)
    assert stored(scored) == []


def test_many_clicks_at_once_leave_one_label(client, asha, ravi, scored):
    threads = [threading.Thread(target=give, args=(client, who, scored, n % 2 == 0)) for n in range(6) for who in (asha, ravi)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    found = stored(scored)
    assert len(found) == 12 and sorted(r.reviewer for r in found if r.archived_at is None) == ["Asha", "Ravi"]
    assert {len(x["history"]) for x in listed(client, asha, scored[0])["labels"]} == {5}


def test_a_label_of_an_unknown_person_can_be_removed(client, asha, scored):
    given = give(client, asha, scored)
    with session_scope() as db:
        db.get(HumanLabel, given["id"]).reviewer_key = labels.UNKNOWN
    assert client.delete(f"/api/v1/feedback/{given['id']}", headers=asha).status_code == 200


def test_blanking_keeps_verdict_and_reviewer(client, asha, ravi, scored):
    other = make_scored(client, asha)
    give(client, asha, other, comment="stays")
    give(client, asha, scored, False, comment="first")
    give(client, asha, scored, False, comment="second")
    give(client, ravi, scored)
    with session_scope() as db:
        assert labels.blank_labels(db, scored[1]) == 3
        db.delete(db.get(CallLog, scored[1]))
    found = stored(scored)
    assert [(r.reviewer, r.agrees, r.archived_reason) for r in found] == [("Asha", False, "replaced"), ("Asha", False, "conversation_deleted"), ("Ravi", True, "conversation_deleted")]
    for r in found:
        assert (r.pinned_text, r.pinned_sha256, r.judged_value, r.expected_value, r.comment, r.conversation_id) == (None, None, None, None, "", None)
    assert listed(client, asha, scored[0])["labels"] == []
    assert stored(other)[0].comment == "stays" and stored(other)[0].pinned_text
    with session_scope() as db:
        assert db.scalars(select(Feedback).where(Feedback.metric_id == scored[0])).all() == []


def test_older_labels_get_their_text(client, asha, scored):
    give(client, asha, scored)
    with session_scope() as db:
        label = db.scalars(select(HumanLabel).where(HumanLabel.metric_id == scored[0])).one()
        label.pinned_text = label.pinned_sha256 = None
    with session_scope() as db:
        call = db.get(CallLog, scored[1])
        assert labels.pin_missing(db, [call]) == 1 and labels.pin_missing(db, [call]) == 0
    assert "Hello." in stored(scored)[0].pinned_text and stored(scored)[0].pinned_sha256
