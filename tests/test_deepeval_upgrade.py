# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""DeepEval was removed: every stored metric of type "deepeval" becomes an LLM judge with a prompt of its own, as a new
version (starter_upgrade.upgrade_deepeval_metrics, run at every start)."""
import secrets

import pytest
from app.db import session_scope
from app.eval import library
from app.main import app
from app.models import Metric, MetricVersion
from app.services.scores import definition
from app.starter_upgrade import upgrade_deepeval_metrics
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Upgrade {secrets.token_hex(3)}")
        yield c


def _stored(client, name, prompt, criteria="", eval_type="numeric", rule=None):
    made = client.post("/api/v1/metrics", json={"name": name, "prompt": "p", "category": "Outcome"})
    assert made.status_code == 200, made.text
    with session_scope() as db:
        m = db.get(Metric, made.json()["id"])
        m.type, m.prompt, m.criteria, m.eval_type, m.pass_condition = "deepeval", prompt, criteria, eval_type, rule
        db.flush()
        # the version written at the time records the DeepEval definition, not the one the create above recorded
        db.scalars(select(MetricVersion).where(MetricVersion.metric_id == m.id, MetricVersion.version == m.version)).one().snapshot = definition(db, m)
    return made.json()["id"]


def test_stored_deepeval_metrics_become_llm_judges_once(client):
    ready = _stored(client, "Relevancy", "turn_relevancy", rule={"op": ">=", "value": 0.8})
    custom = _stored(client, "Greets", "conversational_geval", criteria="The agent greets the caller by name.")
    broken = _stored(client, "Role", "role_adherence", eval_type="binary", rule={"op": "==", "value": True})
    with session_scope() as db:
        assert set(upgrade_deepeval_metrics(db)) >= {ready, custom, broken}
    with session_scope() as db:
        assert upgrade_deepeval_metrics(db) == []
        a, b, c = (db.get(Metric, i) for i in (ready, custom, broken))
        assert {a.type, b.type, c.type} == {"llm_judge"}
        assert a.prompt == library.TURN_RELEVANCY and a.pass_condition == {"op": ">=", "value": 0.8}
        assert b.prompt.endswith("The agent greets the caller by name.") and b.eval_type == "numeric"
        assert (c.eval_type, c.pass_condition) == ("numeric", {"op": ">=", "value": 0.5})
        for m in (a, b, c):
            versions = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == m.id).order_by(MetricVersion.version)).all()
            assert versions[-1].version == m.version and versions[-1].snapshot["type"] == "llm_judge"
            assert len(versions) == len({v.version for v in versions}) >= 2


def test_restoring_a_version_that_used_deepeval_gives_the_llm_judge_it_became(client):
    mid = _stored(client, "Relevancy again", "turn_relevancy", rule={"op": ">=", "value": 0.8})
    with session_scope() as db:
        was = db.get_one(Metric, mid).version
        upgrade_deepeval_metrics(db)  # keeps what it was as the version "Original"
    restored = client.post(f"/api/v1/metrics/{mid}/versions/{was}/restore")
    assert restored.status_code == 200, restored.text
    got = restored.json()
    assert (got["type"], got["prompt"], got["eval_type"], got["pass_condition"]) == ("llm_judge", library.TURN_RELEVANCY, "numeric", {"op": ">=", "value": 0.8})


def test_a_deepeval_version_that_names_nothing_to_judge_by_is_refused(client):
    mid = _stored(client, "Nameless", "")
    with session_scope() as db:
        was = db.get_one(Metric, mid).version
        upgrade_deepeval_metrics(db)
    before = client.get(f"/api/v1/metrics/{mid}").json()
    refused = client.post(f"/api/v1/metrics/{mid}/versions/{was}/restore")
    assert refused.status_code == 422 and "DeepEval" in refused.json()["detail"], refused.text
    assert client.get(f"/api/v1/metrics/{mid}").json()["version"] == before["version"]
