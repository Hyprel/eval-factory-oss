# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Track 3b contract, the API's side (research/ui-audit/build/tracks/3-conversations.md, section 3b), black box over HTTP.
No API change is expected for the conversation page, so every test here must pass on the branch it started from: a
failure means the page can no longer rely on what the contract says it relies on. What the page does with the answers
(quote marks, grouping, tabs, times) is checked in the browser by e2e/tests/x07-conversation-page.spec.ts.

What GET /calls/{id} must keep giving the page:

- a result is "failed" only as status ok with passed false, "could not be scored" only as status error (passed null,
  and `error_kind` set), "not applicable" only as status not_applicable; nothing else carries `error_kind`; the server
  never merges two results into one, so the page can group errors itself;
- errors with one cause share an `error_kind` (billing, rate_limit ...) and a cause-free error text differs only in
  digits and ids; a different cause has a different kind;
- the transcript roles are agent, caller (shown as Customer) and human_agent, whatever the sender called them;
- `evidence` is a list of {timestamp, quote}, kept word for word; a masked transcript is masked in the same words the
  quotes were read from;
- `span_count` is the number of spans (the Trace tab shows only above 0); `has_recording` is true only with a recording;
- `title`, `title_source`, a start time with an offset, and the project's time zone, which the page writes every time in.

All data is synthetic."""
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

import pytest
from app.config import settings
from app.db import session_scope
from app.main import app
from app.model_errors import KINDS
from app.models import CallLog, Score, Span
from app.services import scoring
from background import idle, worker  # noqa: F401  (the real jobs run, for the conversations that are really scored)
from conftest import sign_in
from fastapi.testclient import TestClient

AGENT = {"role": "agent", "content": "Thank you for calling Meridian Bank, how can I help?"}
CUSTOMER = {"role": "caller", "content": "My card was declined at the pharmacy."}

BILLING = "Judge failed: Error code: 400 - {'error': {'message': 'Your credit balance is too low to access the Anthropic API.'}}"
RATE_LIMIT_A = "Judge failed: Error code: 429 - {'type': 'error', 'error': {'type': 'rate_limit_error', 'message': 'Number of request tokens has exceeded your per-minute rate limit. Retry in 12 seconds (request req_011CTa1b2c3d4e5f6a7b8c9d)'}}"
RATE_LIMIT_B = "Judge failed: Error code: 429 - {'type': 'error', 'error': {'type': 'rate_limit_error', 'message': 'Number of request tokens has exceeded your per-minute rate limit. Retry in 47 seconds (request req_011CTz9y8x7w6v5u4t3s2r1q)'}}"


@pytest.fixture()
def client(monkeypatch):
    async def score(call_id):
        return None

    monkeypatch.setattr(scoring, "_score_and_alert", score)
    with TestClient(app) as c:
        sign_in(c, f"Page contract {secrets.token_hex(3)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def make(client, *, transcript=None, scores=(), spans=0, started=None, metadata=None, **extra) -> int:
    """One stored conversation with the results given as (metric name, status, passed, explanation, evidence)."""
    with session_scope() as db:
        call = CallLog(project_id=client.pid, source="api", external_id=f"page-{secrets.token_hex(5)}", status="completed",
                       transcript=[AGENT, CUSTOMER] if transcript is None else transcript, call_metadata=metadata or {},
                       call_started_at=started or datetime(2026, 12, 9, 6, 40, tzinfo=timezone.utc), **extra)
        db.add(call)
        db.flush()
        for i, (name, status, passed, explanation, evidence) in enumerate(scores):
            db.add(Score(project_id=client.pid, call_log_id=call.id, metric_name=name, metric_slug=f"m{i}", status=status, passed=passed,
                         explanation=explanation, evidence=evidence or []))
        for _ in range(spans):
            at = datetime.now(timezone.utc)
            db.add(Span(project_id=client.pid, call_log_id=call.id, trace_id=secrets.token_hex(16), span_id=secrets.token_hex(8),
                        name="step", kind="LLM", start_time=at, end_time=at))
        return call.id


def detail(client, call_id) -> dict:
    r = client.get(f"/api/v1/calls/{call_id}")
    assert r.status_code == 200, r.text
    return r.json()


def by_name(d) -> dict:
    return {s["metric_name"]: s for s in d["scores"]}


# what a result is


def test_failed_errored_and_not_applicable_results_are_told_apart_by_status_and_passed(client):
    cid = make(client, scores=[
        ("Greeting Used", "ok", True, "Greeted by name.", []),
        ("Payment Date Captured", "ok", False, "No date was asked for.", [{"timestamp": "00:12", "quote": "I will note that down"}]),
        ("Identity Verified First", "error", None, RATE_LIMIT_A, []),
        ("Handed Off When Required", "not_applicable", None, "The caller never asked for a person.", []),
    ])
    s = by_name(detail(client, cid))
    assert (s["Greeting Used"]["status"], s["Greeting Used"]["passed"]) == ("ok", True)
    assert (s["Payment Date Captured"]["status"], s["Payment Date Captured"]["passed"]) == ("ok", False), "a failed result must be status ok with passed false"
    assert (s["Identity Verified First"]["status"], s["Identity Verified First"]["passed"]) == ("error", None), "an errored result must never be pass or fail"
    assert (s["Handed Off When Required"]["status"], s["Handed Off When Required"]["passed"]) == ("not_applicable", None)


def test_only_an_errored_result_carries_an_error_kind(client):
    cid = make(client, scores=[
        ("Failed One", "ok", False, "No.", []),
        ("Passed One", "ok", True, "Yes.", []),
        ("Skipped One", "not_applicable", None, "n/a", []),
        ("Errored One", "error", None, BILLING, []),
    ])
    s = by_name(detail(client, cid))
    for name in ("Failed One", "Passed One", "Skipped One"):
        assert s[name]["error_kind"] is None, f"{name} is not an error but has error_kind {s[name]['error_kind']!r}"
    assert s["Errored One"]["error_kind"] in KINDS
    assert s["Errored One"]["error_kind"] == "billing"


def test_errors_with_one_cause_share_a_kind_that_differs_only_in_numbers_and_ids(client):
    cid = make(client, scores=[
        ("Metric A", "error", None, RATE_LIMIT_A, []),
        ("Metric B", "error", None, RATE_LIMIT_B, []),
        ("Metric C", "error", None, BILLING, []),
    ])
    d = detail(client, cid)
    s = by_name(d)
    assert s["Metric A"]["error_kind"] == s["Metric B"]["error_kind"] == "rate_limit", (s["Metric A"]["error_kind"], s["Metric B"]["error_kind"])
    assert s["Metric C"]["error_kind"] == "billing"
    assert s["Metric A"]["explanation"] != s["Metric B"]["explanation"], "the server must keep each message as it was"
    assert [x["metric_name"] for x in d["scores"] if x["status"] == "error"].count("Metric A") == 1
    assert len([x for x in d["scores"] if x["status"] == "error"]) == 3, "the server must not merge results: the page groups them"


def test_a_failed_metric_whose_text_looks_like_an_error_is_still_a_failure_without_an_error_kind(client):
    cid = make(client, scores=[("Rate Limit Policy Followed", "ok", False, "The agent said: rate limit exceeded, call back later.", [])])
    (only,) = detail(client, cid)["scores"]
    assert (only["status"], only["passed"], only["error_kind"]) == ("ok", False, None)


# who spoke


def test_roles_are_agent_caller_and_human_agent_whatever_the_sender_called_them(client):
    turns = [
        {"role": "assistant", "content": "Hello, this is the Meridian assistant."},
        {"role": "customer", "content": "I need a replacement card."},
        {"role": "human agent", "content": "I am a person; I will take it from here."},
        {"role": "user", "content": "Thank you."},
    ]
    r = client.post("/api/v1/calls/add", data={"external_id": f"roles-{secrets.token_hex(4)}", "transcript": json.dumps(turns), "evaluate": "false"})
    assert r.status_code == 200, r.text
    roles = [t["role"] for t in detail(client, r.json()["id"])["transcript"]]
    assert roles == ["agent", "caller", "human_agent", "caller"], roles


# quotes


def test_evidence_is_kept_word_for_word_with_its_time(client):
    quote = "I will   note that down, ‘thanks’ — “ok”"
    cid = make(client, scores=[("Payment Date Captured", "ok", False, "No date.", [{"timestamp": "00:12", "quote": quote}, {"timestamp": "01:02", "quote": ""}])])
    (score,) = detail(client, cid)["scores"]
    assert score["evidence"] == [{"timestamp": "00:12", "quote": quote}, {"timestamp": "01:02", "quote": ""}], score["evidence"]


@pytest.fixture()
def masked_client(monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")

    async def score(call_id):
        return None

    monkeypatch.setattr(scoring, "_score_and_alert", score)
    with TestClient(app) as c:
        sign_in(c, f"Masked page {secrets.token_hex(3)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def test_a_masked_transcript_is_masked_where_the_quotes_are_read_from(masked_client):
    email = "qa.person@example.test"
    turns = [AGENT, {"role": "caller", "content": f"Please email the receipt to {email} today"}]
    r = masked_client.post("/api/v1/calls/add", data={"external_id": f"mask-{secrets.token_hex(4)}", "transcript": json.dumps(turns), "evaluate": "false"})
    assert r.status_code == 200, r.text
    cid = r.json()["id"]
    d = detail(masked_client, cid)
    said = d["transcript"][1]["content"]
    assert email not in said, f"masking is off, this test proves nothing: {said!r}"
    assert "receipt" in said and said != turns[1]["content"]
    assert email not in d["title"]
    # the judge reads the masked transcript, so what it quotes is the masked words; the server hands them back as stored
    masked_quote = said.split("receipt", 1)[0] + "receipt"
    with session_scope() as db:
        db.add(Score(project_id=masked_client.pid, call_log_id=cid, metric_name="Receipt Handling", metric_slug="receipt", status="ok", passed=False,
                     explanation="x", evidence=[{"timestamp": "", "quote": masked_quote}, {"timestamp": "", "quote": f"email the receipt to {email}"}]))
    (score,) = detail(masked_client, cid)["scores"]
    assert score["evidence"][0]["quote"] == masked_quote and masked_quote in said
    assert score["evidence"][1]["quote"] not in said, "a quote with the raw address is not in the masked transcript"


# traces and audio


def test_span_count_is_the_number_of_spans(client):
    assert detail(client, make(client))["span_count"] == 0
    assert detail(client, make(client, spans=3))["span_count"] == 3


def test_has_recording_only_when_there_is_a_recording(client):
    without = detail(client, make(client))
    assert (without["has_recording"], without["recording_missing"]) == (False, False)
    with_url = detail(client, make(client, recording_url="https://recordings.example.test/a.mp3"))
    assert with_url["has_recording"] is True


# heading and times


def test_the_heading_and_the_times_the_page_needs(client):
    cid = make(client, metadata={"summary": "Card declined at pharmacy"}, started=datetime(2026, 12, 9, 6, 40, tzinfo=timezone.utc))
    d = detail(client, cid)
    assert (d["title"], d["title_source"]) == ("Card declined at pharmacy", "summary")
    started = datetime.fromisoformat(d["call_started_at"])
    assert started.tzinfo is not None and started == datetime(2026, 12, 9, 6, 40, tzinfo=timezone.utc), d["call_started_at"]
    assert d["duration_s"] >= 0 and isinstance(d["created_at"], str)
    project = client.get("/api/v1/auth/me").json()["project"]
    assert isinstance(project["timezone"], str) and project["timezone"], "the page writes every time in the project's time zone"


def test_the_project_time_zone_can_be_set_and_is_given_back(client):
    r = client.patch("/api/v1/settings", json={"timezone": "America/Santiago"})
    assert r.status_code == 200, r.text
    assert client.get("/api/v1/auth/me").json()["project"]["timezone"] == "America/Santiago"


FIXTURE = Path(__file__).resolve().parents[2] / "e2e" / "fixtures" / "api" / "call-detail.json"


def test_the_browser_mock_has_the_keys_of_a_real_conversation_answer(client):
    """e2e/fixtures/api/call-detail.json is one real GET /calls/{id}, which e2e/tests/x07-conversation-page.spec.ts builds every
    mocked conversation from. This fails when the route's keys change, so the browser mock cannot drift from the server.
    To refresh the file after a deliberate change: VB_WRITE_FIXTURE=1 pytest tests/contract/test_conversation_page_contract.py"""
    timed = [{"role": "agent", "content": "Thank you for calling Meridian Bank.", "start_time": 0.5, "end_time": 3.0},
             {"role": "caller", "content": "My card was declined at the pharmacy.", "start_time": 3.8, "end_time": 6.0}]
    cid = make(client, transcript=timed, metadata={"summary": "Card declined at pharmacy"}, duration_s=36, scores=[
        ("Payment Date Captured", "ok", False, "No date was asked for.", [{"timestamp": "00:03", "quote": "My card was declined"}]),
        ("Identity Verified First", "error", None, RATE_LIMIT_A, []),
    ])
    d = detail(client, cid)
    if os.environ.get("VB_WRITE_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps({**d, "scores": [d["scores"][0]]}, indent=2, sort_keys=True) + "\n")
    shape = json.loads(FIXTURE.read_text())
    assert set(shape) == set(d), "refresh e2e/fixtures/api/call-detail.json (see this test's docstring)"
    assert set(shape["scores"][0]) == set(d["scores"][0]) == set(d["scores"][1]), "refresh e2e/fixtures/api/call-detail.json (the keys of a result changed)"
    assert set(shape["transcript"][0]) == set(d["transcript"][0])


# which results decide the outcome (`decides`), and what Recent failures names


@pytest.fixture()
def admin():
    """A project of its own, with nothing of the scoring replaced: what is uploaded is judged by the real jobs."""
    with TestClient(app) as c:
        sign_in(c, f"Decides {secrets.token_hex(3)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def ok(response) -> dict:
    assert response.status_code < 300, response.text
    return response.json()


def new_agent(client) -> int:
    return ok(client.post("/api/v1/agents", json={"name": f"agent-{secrets.token_hex(3)}", "provider": "custom", "channel": "voice", "description": "Help."}))["id"]


def new_metric(client, name, role=None, agent_id=None, code="_result = False") -> int:
    """A code metric, so that pass, fail and error come from the real scoring without a model. No role given: the server's own."""
    body = {"name": name, "type": "custom_code", "eval_type": "binary", "code": code, "category": "Test", "pass_condition": {"op": "==", "value": True},
            **({"role": role} if role else {}), **({"agent_id": agent_id} if agent_id else {})}
    return ok(client.post("/api/v1/metrics", json=body))["id"]


def set_role(client, metric_id, role):
    ok(client.patch(f"/api/v1/metrics/{metric_id}", json={"role": role}))


def judged(client, agent_id) -> int:
    """One conversation really scored, on the agent's own metrics only (a new project's ready-made ones stay out)."""
    ok(client.put(f"/api/v1/agents/{agent_id}/metrics-scope", json={"own_only": True}))
    cid = ok(client.post("/api/v1/calls/add", data={"external_id": f"decides-{secrets.token_hex(4)}", "agent_id": str(agent_id),
                                                    "transcript": json.dumps([AGENT, CUSTOMER]), "evaluate": "true"}))["id"]
    idle(90)
    return cid


def decides_of(client, cid) -> dict:
    return {s["metric_name"]: s["decides"] for s in detail(client, cid)["scores"]}


def recent_failure(client, cid):
    """The metrics Recent failures names for this conversation; None when it is not listed."""
    return next((f["failed_metrics"] for f in ok(client.get("/api/v1/monitor"))["recent_failures"] if f["id"] == cid), None)


def test_decides_is_true_only_for_a_counting_deciding_metric_of_this_agent_and_an_experts_review(admin):
    mine, theirs = new_agent(admin), new_agent(admin)
    ids = {
        "Deciding Own": new_metric(admin, "Deciding Own", "deciding", mine),
        "Deciding For All": new_metric(admin, "Deciding For All", "deciding"),
        "Observed": new_metric(admin, "Observed", "observational", mine),
        "Role Left Out": new_metric(admin, "Role Left Out", None, mine),
        "Informing": new_metric(admin, "Informing", "informational", mine),
        "Off For This Agent": new_metric(admin, "Off For This Agent", "deciding"),
        "Switched Off": new_metric(admin, "Switched Off", "deciding", mine),
        "Another Agents": new_metric(admin, "Another Agents", "deciding", theirs),
    }
    with session_scope() as db:
        call = CallLog(project_id=admin.pid, agent_id=mine, source="api", external_id=f"decides-{secrets.token_hex(5)}", status="completed",
                       transcript=[AGENT, CUSTOMER], call_started_at=datetime.now(timezone.utc))
        db.add(call)
        db.flush()
        for name, mid in ids.items():
            db.add(Score(project_id=admin.pid, call_log_id=call.id, metric_id=mid, metric_name=name, metric_slug=f"m{mid}", status="ok", passed=False,
                         value=False, explanation="No.", evidence=[]))
        cid = call.id
    ok(admin.put(f"/api/v1/agents/{mine}/metrics/{ids['Off For This Agent']}", json={"on": False}))
    ok(admin.put(f"/api/v1/agents/{mine}/metrics/{ids['Switched Off']}", json={"on": False}))
    ok(admin.post(f"/api/v1/calls/{cid}/sme", json={"reason": "The agent never verified the customer."}))

    scores = detail(admin, cid)["scores"]
    assert all(type(s["decides"]) is bool for s in scores), [(s["metric_name"], s.get("decides")) for s in scores]
    expected = {"Deciding Own": True, "Deciding For All": True, "Observed": False, "Role Left Out": False, "Informing": False,
                "Off For This Agent": False, "Switched Off": False, "Another Agents": False, "SME review": True}
    assert decides_of(admin, cid) == expected


def test_recent_failures_names_only_the_deciding_metric_that_failed(admin):
    agent = new_agent(admin)
    new_metric(admin, "Decides Fails", "deciding", agent)
    new_metric(admin, "Decides Passes", "deciding", agent, code="_result = True")
    new_metric(admin, "Observed Fails One", "observational", agent)
    new_metric(admin, "Observed Fails Two", "observational", agent)
    new_metric(admin, "Observed Passes", "observational", agent, code="_result = True")
    cid = judged(admin, agent)

    d = detail(admin, cid)
    assert d["success"] is False, d["success"]
    assert {s["metric_name"]: (s["passed"], s["decides"]) for s in d["scores"]} == {
        "Decides Fails": (False, True), "Decides Passes": (True, True), "Observed Fails One": (False, False),
        "Observed Fails Two": (False, False), "Observed Passes": (True, False)}
    assert recent_failure(admin, cid) == ["Decides Fails"]


def test_changing_a_metrics_role_changes_recent_failures_and_decides_at_once(admin):
    agent = new_agent(admin)
    new_metric(admin, "Greeting", "deciding", agent, code="_result = True")
    watcher = new_metric(admin, "Closing", "observational", agent)
    cid = judged(admin, agent)
    assert (detail(admin, cid)["success"], recent_failure(admin, cid)) == (True, None), "only an Observational metric failed"

    set_role(admin, watcher, "deciding")
    assert decides_of(admin, cid) == {"Greeting": True, "Closing": True}
    assert (detail(admin, cid)["success"], recent_failure(admin, cid)) == (False, ["Closing"])

    set_role(admin, watcher, "observational")
    assert decides_of(admin, cid) == {"Greeting": True, "Closing": False}
    assert (detail(admin, cid)["success"], recent_failure(admin, cid)) == (True, None)


def test_an_experts_fail_is_named_and_an_observational_fail_beside_it_is_not(admin):
    agent = new_agent(admin)
    new_metric(admin, "Greeting", "deciding", agent, code="_result = True")
    watcher = new_metric(admin, "Closing", "observational", agent)
    cid = judged(admin, agent)
    ok(admin.post(f"/api/v1/calls/{cid}/sme", json={"reason": "Wrong account was read out."}))
    assert recent_failure(admin, cid) == ["SME review"]
    assert decides_of(admin, cid) == {"Greeting": True, "Closing": False, "SME review": True}

    set_role(admin, watcher, "deciding")
    assert sorted(recent_failure(admin, cid)) == ["Closing", "SME review"]


def test_a_deciding_error_beside_an_observational_fail_is_not_a_failure(admin):
    agent = new_agent(admin)
    new_metric(admin, "Broken Check", "deciding", agent, code="raise ValueError('this check is broken')")
    new_metric(admin, "Closing", "observational", agent)
    cid = judged(admin, agent)
    d = detail(admin, cid)
    assert {s["metric_name"]: (s["status"], s["decides"]) for s in d["scores"]} == {"Broken Check": ("error", True), "Closing": ("ok", False)}
    assert (d["success"], d["unscored"]) == (None, 1)
    assert recent_failure(admin, cid) is None
