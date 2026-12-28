# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""an Incomplete call said "Score again once the judge is reachable" whatever the judge's error was. Each
errored score now carries error_kind (billing, auth, model, rate_limit, network, other), read from the stored error,
so the call page can say what to do."""
import secrets
from datetime import datetime, timezone

import pytest
from app.db import session_scope
from app.main import app
from app.model_errors import classify, score_error_kind
from app.models import CallLog, Score
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.mark.parametrize(("text", "kind"), [
    ("Judge failed: Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'Your credit "
     "balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits.'}}", "billing"),
    ("Judge failed: Error code: 429 - {'error': {'message': 'You exceeded your current quota, please check your plan and "
     "billing details.', 'type': 'insufficient_quota', 'code': 'insufficient_quota'}}", "billing"),
    ("Judge failed: openrouter/openai/gpt-4.1 failed: Error code: 402 - {'error': {'message': 'Insufficient credits'}}", "billing"),
    ("Judge failed: Error code: 401 - {'type': 'error', 'error': {'type': 'authentication_error', 'message': 'invalid x-api-key'}}", "auth"),
    ("Judge failed: Error code: 401 - {'error': {'message': 'Incorrect API key provided: sk-abc'}}", "auth"),
    ("No Anthropic credential. Add one under Settings → Credentials.", "auth"),
    ("No LLM key found. Add an OpenAI, Anthropic, OpenRouter or Groq key under Settings → Credentials.", "auth"),
    ("Judge failed: Error code: 404 - {'type': 'error', 'error': {'type': 'not_found_error', 'message': 'model: claude-sonnet-9'}}", "model"),
    ("Judge failed: Error code: 404 - {'error': {'message': 'The model `gpt-9` does not exist or you do not have access to it.', "
     "'code': 'model_not_found'}}", "model"),
    ("Judge failed: Error code: 403 - {'type': 'error', 'error': {'type': 'permission_error', 'message': 'Your API key does not "
     "have permission to use the specified resource.'}}", "model"),
    ("Choose the judge model under Settings → Models.", "model"),
    ("Judge failed: Error code: 429 - {'type': 'error', 'error': {'type': 'rate_limit_error', 'message': 'Number of request "
     "tokens has exceeded your per-minute rate limit'}}", "rate_limit"),
    ("Judge failed: Error code: 529 - {'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'Overloaded'}}", "rate_limit"),
    ("Judge failed: custom_openai/claude-sonnet-5-5 failed: Connection error", "network"),
    ("Judge failed: anthropic/claude-sonnet-5-5 failed: Request timed out.", "network"),
    ("Judge failed: anthropic/claude-sonnet-5-5: the key's base_url is refused: 127.0.0.1 is a private address", "network"),
    ("Judge failed: the judge returned no value", "other"),
    ("Trigger code failed: NameError: x", "other"),
    ("", "other"),
])
def test_classify(text, kind):
    assert classify(text) == kind


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, "Judge error kinds")
        yield c


def test_call_scores_carry_the_error_kind(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        call = CallLog(project_id=project_id, source="api", external_id=f"ek-{secrets.token_hex(4)}", status="completed",
                       transcript=[], unscored=2, success=None, call_started_at=datetime.now(timezone.utc))
        db.add(call)
        db.flush()
        for i, (status, text) in enumerate([
            ("ok", "Greeted the caller."),
            ("error", "Judge failed: Error code: 400 - {'error': {'message': 'Your credit balance is too low to access the Anthropic API.'}}"),
            ("error", "Judge failed: the judge returned no value"),
        ]):
            db.add(Score(project_id=project_id, call_log_id=call.id, metric_name=f"M{i}", metric_slug=f"m{i}", status=status,
                         passed=True if status == "ok" else None, explanation=text))
        call_id = call.id
    scores = client.get(f"/api/v1/calls/{call_id}").json()["scores"]
    assert [s["error_kind"] for s in scores] == [None, "billing", "other"]


@pytest.mark.parametrize(("metric_type", "text", "kind"), [
    ("custom_code", "Metric code timed out after 5s", "code"),
    ("custom_code", "The metric sandbox did not answer (ConnectError)", "code"),
    ("custom_code", "The metric sandbox answered HTTP 502 without a result", "code"),
    ("custom_code", "Code returned an unusable value: bad", "code"),
    ("llm_judge", "Trigger code failed: Metric code timed out after 5s", "code"),
    ("llm_judge", "Judge failed: anthropic/claude-sonnet-5-5 failed: Connection error", "network"),
    ("deepeval", "DeepEval failed: Error code: 401 - invalid x-api-key", "auth"),
    ("llm_judge", "No Anthropic credential. Add one under Settings → Credentials.", "auth"),
])
def test_code_errors_are_not_judge_errors(metric_type, text, kind):
    assert score_error_kind(metric_type, text) == kind


def test_a_code_metric_timeout_is_not_a_judge_problem(client):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        call = CallLog(project_id=project_id, source="api", external_id=f"ek-{secrets.token_hex(4)}", status="completed",
                       transcript=[], unscored=1, success=None, call_started_at=datetime.now(timezone.utc))
        db.add(call)
        db.flush()
        db.add(Score(project_id=project_id, call_log_id=call.id, metric_name="Code", metric_slug="code", metric_type="custom_code",
                     status="error", passed=None, explanation="Metric code timed out after 5s"))
        call_id = call.id
    [score] = client.get(f"/api/v1/calls/{call_id}").json()["scores"]
    assert score["error_kind"] == "code"
