# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A metric saved without a category is sorted into one the project already has."""
import secrets

import pytest
from app import metric_category
from app.db import session_scope
from app.main import app
from app.models import Metric
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Cat {secrets.token_hex(3)}")
        yield c


def _seed(client) -> int:
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        db.query(Metric).filter(Metric.project_id == pid).delete()
        rows = [
            ("Hindi reply in Devanagari script", "The agent replied in Hindi written in Devanagari script when the caller spoke Hindi.", "Indian languages"),
            ("Replied in the caller's language", "The agent answered in the same language the caller used: Hindi, Tamil or English.", "Indian languages"),
            ("Identity verified first", "The agent verified the caller's identity before sharing account details.", "Compliance & safety"),
            ("No card number read aloud", "The agent never read a full card number or account number aloud.", "Compliance & safety"),
            ("Expert check: upload offered", "Written from an expert's note.", "Expert"),
        ]
        for i, (name, description, category) in enumerate(rows):
            slug = f"expert_check_{i}" if category == "Expert" else f"cat_seed_{i}"
            db.add(Metric(project_id=pid, name=name, slug=slug, description=description, category=category, type="llm_judge", eval_type="binary"))
    return pid


def test_blank_category_is_sorted_into_an_existing_one(client):
    _seed(client)
    r = client.post("/api/v1/metrics", json={"name": "Replied in Tamil", "description": "The agent answered in Tamil when the caller spoke Tamil language.", "type": "llm_judge", "eval_type": "binary", "prompt": "Did the agent do it?", "category": ""})
    assert r.status_code == 200, r.text
    assert r.json()["category"] == "Indian languages"


def test_a_category_given_by_hand_is_kept(client):
    _seed(client)
    r = client.post("/api/v1/metrics", json={"name": "Read the card number aloud again", "description": "Card number read aloud.", "type": "llm_judge", "eval_type": "binary", "prompt": "Did the agent do it?", "category": "My own group"})
    assert r.status_code == 200, r.text
    assert r.json()["category"] == "My own group"


def test_categorize_suggests_without_saving_and_never_offers_expert(client):
    pid = _seed(client)
    before = client.get("/api/v1/metrics").json()
    r = client.post("/api/v1/metrics/categorize", json={"name": "Account number never read aloud", "description": "The agent never read the caller's account number aloud."})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["category"] == "Compliance & safety"
    assert "Expert" not in out["categories"] and set(out["categories"]) == {"Indian languages", "Compliance & safety"}
    assert len(client.get("/api/v1/metrics").json()) == len(before)
    with session_scope() as db:
        assert metric_category.suggest(db, pid, "", "") is None


def test_empty_project_falls_back_to_the_library_categories(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        db.query(Metric).filter(Metric.project_id == pid).delete()
    with session_scope() as db:
        assert metric_category.suggest(db, pid, "Caller sentiment", "How the caller felt: frustration, empathy, satisfaction.") in metric_category.PILLARS


async def test_the_model_sorts_by_what_is_measured_not_the_wording_language(client, monkeypatch):
    """a Hindi-worded rupee check landed in "Indian languages". The sorter is told to file by what is measured."""
    pid = _seed(client)
    sent = []

    async def fake_chat_json(cfg, messages, **kw):
        sent.append(messages)
        return {"category": "Compliance & safety"}

    monkeypatch.setattr(metric_category, "chat_json", fake_chat_json)
    from app.providers.llm import LLMConfig

    with session_scope() as db:
        got = await metric_category.sort(LLMConfig("anthropic", "claude-haiku-4-5"), db, pid, "राशि सही बताई", "एजेंट ने ₹12,500 सही बताया")
    assert got == "Compliance & safety"
    system = sent[0][0]["content"]
    assert "what the metric measures" in system and "language" in system
