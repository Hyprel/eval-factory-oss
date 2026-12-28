# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""selfhost/load_examples.py against the real API: the example agents, and each call linked to its own."""
import importlib.util
import io
import json
import secrets
import urllib.error
from pathlib import Path

import pytest
from app.main import app
from conftest import sign_in
from fastapi.testclient import TestClient

EXAMPLES = Path(__file__).resolve().parents[1] / "selfhost" / "examples"
CALLS = sorted((EXAMPLES / "calls").glob("*.json"))
AGENTS = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((EXAMPLES / "agents").glob("*.json"))]


@pytest.fixture
def run(monkeypatch):
    """Runs the script with its HTTP calls answered by the app; `.api` is the signed-in client."""
    spec = importlib.util.spec_from_file_location("load_examples", EXAMPLES.parent / "load_examples.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    with TestClient(app) as api, TestClient(app) as plain:
        sign_in(api, f"Examples {secrets.token_hex(3)}")
        key = api.post("/api/v1/api-keys", json={"name": "examples", "scope": "admin"}).json()["key"]

        def urlopen(req, timeout=None):
            r = plain.request(req.get_method(), req.full_url.removeprefix("http://bench.test"), content=req.data, headers=dict(req.header_items()))
            if r.status_code >= 400:
                raise urllib.error.HTTPError(req.full_url, r.status_code, "", {}, io.BytesIO(r.content))
            return io.BytesIO(r.content)

        monkeypatch.setattr(script.urllib.request, "urlopen", urlopen)

        def go(*args, api_key=key):
            monkeypatch.setattr("sys.argv", ["load_examples.py", "--url", "http://bench.test", "--api-key", api_key, "--no-evaluate", *args])
            return script.main()

        go.api = api
        yield go


def test_every_call_has_an_agent_file_and_none_is_unused():
    assert {f.name.split("-")[0] for f in CALLS} == {a["group"] for a in AGENTS}
    for agent in AGENTS:
        assert set(agent) == {"group", "name", "language", "description"} and len(agent["description"]) > 500


def test_loading_links_each_call_and_loading_again_adds_nothing(run):
    assert run() == 0 and run() == 0
    agents = {a["id"]: a for a in run.api.get("/api/v1/agents").json()}
    assert sorted(a["name"] for a in agents.values()) == sorted(a["name"] for a in AGENTS)
    group = {a["name"]: a["group"] for a in AGENTS}
    calls = run.api.get("/api/v1/calls", params={"limit": 200}).json()
    assert len(calls) == len(CALLS)
    assert all(c["external_id"].split("-")[1] == group[agents[c["agent_id"]]["name"]] for c in calls)


def test_no_agents_and_a_refused_key(run, capsys):
    assert run("--no-agents") == 0
    assert run.api.get("/api/v1/agents").json() == []
    assert run(api_key="cb_wrong") == 1
    assert "refused" in capsys.readouterr().err
