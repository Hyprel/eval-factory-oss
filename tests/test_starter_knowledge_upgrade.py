# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Projects that exist already get the starter metrics that read the knowledge base (starter_upgrade.upgrade_knowledge_metrics,
run at every start), where their judge definition is still as shipped."""
import secrets

import pytest
from app.db import session_scope
from app.eval import judge
from app.eval.builtin import RETIRED_STARTER_PROMPTS, STARTER_METRICS
from app.eval.context import build_data
from app.main import app
from app.models import Metric, MetricVersion, Project
from app.seed import seed_project
from app.starter_upgrade import upgrade_knowledge_metrics
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

KEYS = ("unsupported_claims", "instruction_adherence")
SPECS = {s["builtin_key"]: s for s in STARTER_METRICS if s["builtin_key"] in KEYS}
OLD = {"unsupported_claims": RETIRED_STARTER_PROMPTS["unsupported_claims"][0], "instruction_adherence": SPECS["instruction_adherence"]["prompt"]}


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Knowledge {secrets.token_hex(3)}")
        yield c


def _as_before(client) -> dict[str, int]:
    """The two starters as an earlier release left them in this project: the old definition and no history."""
    ids = {}
    with session_scope() as db:
        made = client.get("/api/v1/metrics").json()
        project = db.get_one(Project, db.get_one(Metric, made[0]["id"]).project_id)
        seed_project(db, project)
        for m in db.scalars(select(Metric).where(Metric.project_id == project.id, Metric.builtin_key.in_(KEYS))):
            m.prompt, m.uses_knowledge = OLD[m.builtin_key], False
            for v in db.scalars(select(MetricVersion).where(MetricVersion.metric_id == m.id)):
                db.delete(v)
            ids[m.builtin_key] = m.id
    return ids


def _versions(db, mid):
    return db.scalars(select(MetricVersion).where(MetricVersion.metric_id == mid).order_by(MetricVersion.version)).all()


def _upgrade() -> list[int]:
    with session_scope() as db:
        return upgrade_knowledge_metrics(db)


def test_a_shipped_copy_is_upgraded_once_and_restore_undoes_it(client):
    ids = _as_before(client)
    with session_scope() as db:
        db.get_one(Metric, ids["unsupported_claims"]).name = "Our own name"
        db.get_one(Metric, ids["unsupported_claims"]).prompt = OLD["unsupported_claims"].replace("\n", "  \r\n")
    assert set(ids.values()) <= set(_upgrade())
    with session_scope() as db:
        for key, mid in ids.items():
            m = db.get_one(Metric, mid)
            assert (m.uses_knowledge, m.prompt) == (True, SPECS[key]["prompt"])
            first, last = _versions(db, mid)
            assert (first.note, first.snapshot["uses_knowledge"], last.snapshot["uses_knowledge"]) == ("Original", False, True)
            assert last.version == m.version and last.note
        assert db.get_one(Metric, ids["unsupported_claims"]).name == "Our own name"
        original = _versions(db, ids["unsupported_claims"])[0].version
    assert not set(ids.values()) & set(_upgrade())
    restored = client.post(f"/api/v1/metrics/{ids['unsupported_claims']}/versions/{original}/restore")
    assert restored.status_code == 200 and restored.json()["uses_knowledge"] is False
    assert not set(ids.values()) & set(_upgrade())


@pytest.mark.parametrize("change", [{"prompt": "Our own prompt"}, {"pass_condition": {"op": ">=", "value": 2}}, {"trigger": "automatic"}])
def test_an_edited_copy_is_left_alone(client, change):
    mid = _as_before(client)["instruction_adherence"]
    with session_scope() as db:
        for name, value in change.items():
            setattr(db.get_one(Metric, mid), name, value)
    assert mid not in _upgrade()


def test_new_projects_read_the_knowledge_base_and_turning_it_off_stays_off(client):
    with session_scope() as db:
        made = client.get("/api/v1/metrics").json()
        project = db.get_one(Project, db.get_one(Metric, made[0]["id"]).project_id)
        seed_project(db, project)
        m = db.scalars(select(Metric).where(Metric.project_id == project.id, Metric.builtin_key == "instruction_adherence")).one()
        assert m.uses_knowledge
        mid = m.id
    assert client.patch(f"/api/v1/metrics/{mid}", json={"uses_knowledge": False}).status_code == 200
    assert mid not in _upgrade()


@pytest.mark.parametrize("key", KEYS)
def test_the_judge_is_given_the_documents_and_runs_without_any(key):
    data = build_data(source="production", mode="chat", transcript=[{"role": "agent", "content": "Cancel 2 hours before.", "start_time": 3}],
                      duration_s=20, ended_reason="", agent={"description": "Answer booking questions."})
    asked = lambda documents: judge.build_judge_messages(SPECS[key], {**data, "knowledge": documents})[1]["content"]  # noqa: E731
    assert "Cancellations need 2 hours' notice." in asked([{"doc_id": 7, "name": "policy.md", "text": "Cancellations need 2 hours' notice."}])
    assert "Cancel 2 hours before." in asked([]) and "## Knowledge document" not in asked([])
