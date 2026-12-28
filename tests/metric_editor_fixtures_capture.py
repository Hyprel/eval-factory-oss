# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Writes e2e/fixtures/metric-editor/real-routes.json: the answers the real routes give, for the editor's browser tests.
Not collected by the suite. Regenerate with `/tmp/vb-test-slot .claude/skills/verify-voice-bench/scripts/verify.sh test tests/metric_editor_fixtures_capture.py -q`."""
import json
import secrets
from pathlib import Path

from app.db import session_scope
from app.main import app
from app.models import Metric
from fastapi.testclient import TestClient
from sqlalchemy import JSON
from conftest import sign_in

OUT = Path(__file__).resolve().parent.parent / "e2e" / "fixtures" / "metric-editor" / "real-routes.json"
API = "/api/v1"


def test_capture():
    with TestClient(app) as c:
        sign_in(c, "Meridian Bank")
        pid = c.get(f"{API}/auth/me").json()["project"]["id"]
        tag = secrets.token_hex(3)
        made = {}

        def create(key, **body):
            r = c.post(f"{API}/metrics", json={"name": key, "type": "llm_judge", "prompt": "Decide.", "category": "Outcome", **body})
            assert r.status_code == 200, r.text
            made[key] = r.json()["id"]

        create("Call outcome", eval_type="enum", enum_values=["resolved", "escalated", "abandoned"], pass_condition={"op": "==", "value": "resolved"})
        create("Politeness", eval_type="score", pass_condition={"op": ">=", "value": 4})
        create("Greeting", eval_type="binary")
        create("Call length", eval_type="numeric", pass_condition={"op": "<=", "value": 600})
        stored = {
            "One label": dict(eval_type="enum", enum_values=["only"], pass_condition={"op": "==", "value": "only"}),
            "Blank score": dict(eval_type="score", pass_condition={"op": ">=", "value": ""}),
            "Null score": dict(eval_type="score", pass_condition={"op": ">=", "value": None}),
            "Null rule": dict(eval_type="binary", pass_condition=JSON.NULL),
        }
        with session_scope() as db:
            for name, fields in stored.items():
                m = Metric(project_id=pid, name=name, slug=f"{name.lower().replace(' ', '_')}_{tag}", type="custom_code", code="_result = True", category="Outcome", **fields)
                db.add(m)
                db.flush()
                made[name] = m.id
        metrics = {name: c.get(f"{API}/metrics/{mid}").json() for name, mid in made.items()}
        rename = {name: c.patch(f"{API}/metrics/{mid}", json={"name": f"{name} (renamed)"}).json() for name, mid in made.items()}
        stale = c.patch(f"{API}/metrics/{made['Politeness']}", json={"description": "x", "base_updated_at": "2020-01-01T00:00:00Z"})
        refused = c.post(f"{API}/metrics", json={"name": "No value", "type": "llm_judge", "prompt": "p", "eval_type": "score", "pass_condition": {"op": ">=", "value": ""}})
        out = {
            "me": c.get(f"{API}/auth/me").json(),
            "projects": c.get(f"{API}/projects").json(),
            "features": c.get(f"{API}/features").json(),
            "settings": c.get(f"{API}/settings").json(),
            "reference": c.get(f"{API}/metrics/reference").json(),
            "agents": c.get(f"{API}/agents").json(),
            "calls": c.get(f"{API}/calls").json(),
            "backfill": c.get(f"{API}/metrics/{made['Politeness']}/backfill", params={"calls": 50}).json(),
            "metrics": metrics,
            "renamed": rename,
            "conflict": {"status": stale.status_code, "body": stale.json()},
            "refused": {"status": refused.status_code, "body": refused.json()},
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
