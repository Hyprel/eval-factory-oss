# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""an LLM-judged metric needs a judge prompt, on create and on save; the removed DeepEval type is refused."""
import secrets

import pytest
from app.main import app
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Prompt {secrets.token_hex(3)}")
        yield c


def test_blank_judge_prompt_is_refused(client):
    for body in ({"name": "No prompt", "type": "llm_judge", "category": "Outcome"},
                 {"name": "Spaces", "type": "llm_judge", "prompt": "   \n ", "category": "Outcome"},
                 {"name": "Default type", "category": "Outcome"},
                 {"name": "Removed type", "type": "deepeval", "prompt": "turn_relevancy", "category": "Outcome"}):
        r = client.post("/api/v1/metrics", json=body)
        assert r.status_code == 422, body
    assert "judge prompt" in client.post("/api/v1/metrics", json={"name": "x", "category": "Outcome"}).json()["detail"].lower()

    m = client.post("/api/v1/metrics", json={"name": "Has one", "type": "llm_judge", "prompt": "Did the agent greet?", "category": "Outcome"})
    assert m.status_code == 200, m.text
    mid = m.json()["id"]
    assert client.patch(f"/api/v1/metrics/{mid}", json={"prompt": "  "}).status_code == 422
    assert client.get(f"/api/v1/metrics/{mid}").json()["prompt"] == "Did the agent greet?"
    # switching to code with code is fine; the prompt then no longer matters
    assert client.patch(f"/api/v1/metrics/{mid}", json={"type": "custom_code", "code": "_result = True", "prompt": ""}).status_code == 200
