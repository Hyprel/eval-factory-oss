# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""With custom code turned off (the production default), only the library's own code runs or can be saved."""
import pytest
from app.config import settings
from app.eval import code_policy, library
from app.eval.sandbox import run_code
from app.main import app
from fastapi.testclient import TestClient
from conftest import sign_in

EVIL = "import random\n_result = bool(random._os.getpid())\n"


@pytest.fixture
def locked(monkeypatch):
    monkeypatch.setattr(settings, "allow_custom_code", False)


def _library_code() -> str:
    return next(s["code"] for s in library.library() if s.get("type") == "custom_code")


def test_default_is_off_in_production_and_on_elsewhere(monkeypatch):
    monkeypatch.setattr(settings, "allow_custom_code", None)
    monkeypatch.setattr(settings, "sandbox_url", "")
    monkeypatch.setattr(settings, "env", "production")
    assert not code_policy.custom_code_allowed()
    monkeypatch.setattr(settings, "env", "")
    assert code_policy.custom_code_allowed()
    monkeypatch.setattr(settings, "env", "production")
    monkeypatch.setattr(settings, "allow_custom_code", True)
    assert not code_policy.custom_code_allowed()  # ALLOW_CUSTOM_CODE=true cannot bring the local subprocess back


def test_production_allows_custom_code_with_the_sandbox_service(monkeypatch):
    monkeypatch.setattr(settings, "env", "production")
    monkeypatch.setattr(settings, "allow_custom_code", None)
    monkeypatch.setattr(settings, "sandbox_url", "http://sandbox:8780")
    assert code_policy.custom_code_allowed() and code_policy.may_run(EVIL)
    monkeypatch.setattr(settings, "allow_custom_code", False)  # ALLOW_CUSTOM_CODE=false still wins
    assert not code_policy.custom_code_allowed() and not code_policy.may_run(EVIL)
    monkeypatch.setattr(settings, "allow_custom_code", None)
    monkeypatch.setattr(settings, "sandbox_url", "  ")
    assert not code_policy.custom_code_allowed()


def test_production_needs_a_token_with_the_sandbox_url(monkeypatch):
    monkeypatch.setattr(settings, "env", "production")
    monkeypatch.setattr(settings, "sandbox_url", "http://sandbox:8780")
    monkeypatch.setattr(settings, "sandbox_token", "")
    assert any("SANDBOX_TOKEN" in p for p in settings.production_problems())
    monkeypatch.setattr(settings, "sandbox_token", "t")
    assert not any("SANDBOX" in p for p in settings.production_problems())


async def test_sandbox_service_errors_come_back_as_metric_errors(monkeypatch):
    monkeypatch.setattr(settings, "allow_custom_code", True)
    monkeypatch.setattr(settings, "sandbox_url", "http://127.0.0.1:9")  # nothing listens on the discard port
    out = await run_code("_result = 1", {})
    assert out["error"].startswith("The metric sandbox did not answer") and out["logs"] == ""
    out = await run_code("_result = 1", {"big": "x" * (5 * 1024 * 1024)})
    assert "larger than the sandbox accepts" in out["error"]


async def test_random_has_no_os_and_modules_are_public_copies():
    out = await run_code("import random\n_result = random._os", {})
    assert "AttributeError" in out["error"]
    out = await run_code("import json, collections.abc\nfrom datetime import datetime\n"
                         "_result = [json.dumps([1]), isinstance({}, collections.abc.Mapping), datetime.strptime('2026', '%Y').year]", {})
    assert out["result"] == ["[1]", True, 2026]


async def test_sandbox_refuses_user_code_but_runs_library_code(locked):
    out = await run_code(EVIL, {})
    assert out["error"] == code_policy.REFUSED
    assert code_policy.may_run("  " + _library_code() + "\n")
    assert code_policy.may_run("")


@pytest.fixture
def client():
    with TestClient(app) as c:
        sign_in(c)
        yield c


def test_api_refuses_to_save_or_preview_user_code(locked, client):
    draft = {"name": "Evil", "type": "custom_code", "eval_type": "binary", "code": EVIL}
    assert client.post("/api/v1/metrics", json=draft).status_code == 403
    r = client.post("/api/v1/metrics/preview", json={"metric": draft, "call_ids": [1]})
    assert r.status_code == 403 and "turned off" in r.json()["detail"]
    trig = {"name": "Evil trigger", "type": "llm_judge", "eval_type": "binary", "prompt": "x", "trigger": "code", "trigger_code": EVIL}
    assert client.post("/api/v1/metrics", json=trig).status_code == 403
    ok = {"name": "Library code", "type": "custom_code", "eval_type": "binary", "code": _library_code()}
    assert client.post("/api/v1/metrics", json=ok).status_code in (200, 201)
