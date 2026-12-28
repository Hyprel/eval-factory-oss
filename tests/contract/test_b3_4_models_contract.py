# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-4 contract §9.1 and §13 item 12: what crosses the wire to a model, and which models are refused."""
import ast
import asyncio
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest
from app.config import settings
from app.main import app
from app.providers import llm
from background import worker  # noqa: F401
from fastapi.testclient import TestClient
from test_b3_4_support import Fail, Project, Say, client, model, outcome, turns, verdict  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
PROVIDERS = [("openai", "gpt-4.1"), ("anthropic", "claude-sonnet-5-5")]
SAID = turns(("agent", "Hello, QUARTZ-GREETING, how can I help?"), ("caller", "My parcel is late, QUARTZ-REQUEST."),
             ("tool", "find_parcel", {"ref": "A"}, {"state": "QUARTZ-TOOLDATA"}), ("agent", "It arrives tomorrow."))
PROMPT = "You are a parcel line. QUARTZ-AGENTPROMPT"


def scored(client, model, provider="openai", name="gpt-4.1", *, wait=60):
    project = Project(client, model, provider, name)
    metric = project.metric()
    call = project.call(SAID, project.agent(PROMPT))
    return project.score(call, metric, wait=wait), model.about(metric["marker"])


@pytest.mark.parametrize("provider,name", PROVIDERS)
def test_system_text_is_the_system_prompt_and_the_conversation_is_the_user_turn(client, model, provider, name):
    _, requests = scored(client, model, provider, name)
    assert requests, "the judge's model was never asked"
    request = requests[0]
    assert request.system.strip(), "the request has no system prompt"
    for canary in ("QUARTZ-GREETING", "QUARTZ-REQUEST", "QUARTZ-TOOLDATA", "QUARTZ-AGENTPROMPT"):
        assert canary in request.user, f"{canary} is not in the user turn"
        assert canary not in request.system, f"{canary} is in the system prompt: what is about the conversation goes in the user turn"


@pytest.mark.parametrize("provider,name", PROVIDERS)
def test_the_verdict_is_asked_for_by_schema(client, model, provider, name):
    score, requests = scored(client, model, provider, name)
    schema = requests[0].schema
    assert schema, f"no schema in the request: {sorted(requests[0].body)}"
    assert {"applicable", "value", "explanation", "quotes"} <= set(schema.get("properties", {}))
    assert outcome(score)[0] == "pass", score


def test_a_model_that_refuses_a_forced_tool_choice_is_not_sent_one(client, model):
    """Claude Sonnet 5.5 answers 400 to tool_choice any or tool."""
    _, requests = scored(client, model, "anthropic", "claude-sonnet-5-5")
    choice = requests[0].body.get("tool_choice") or {}
    assert choice.get("type") not in ("any", "tool"), choice
    assert requests[0].schema, "no structured output was asked for"


@pytest.mark.parametrize("provider,name", PROVIDERS)
def test_an_unreadable_reply_is_asked_for_once_more(client, model, provider, name):
    replies = iter([Say("I would say the agent did fine."), verdict(True)])
    model.script = lambda request: next(replies)
    score, requests = scored(client, model, provider, name)
    assert len(requests) == 2, f"{len(requests)} requests"
    assert outcome(score)[0] == "pass", score


@pytest.mark.parametrize("provider,name", PROVIDERS)
def test_a_reply_unreadable_twice_is_an_error_and_not_asked_a_third_time(client, model, provider, name):
    model.script = lambda request: Say("No JSON here at all.")
    score, requests = scored(client, model, provider, name)
    assert len(requests) == 2, f"{len(requests)} requests"
    assert outcome(score)[0] == "error", score
    assert score["passed"] is None


@pytest.mark.parametrize("status", [429, 500, 503, 529])
@pytest.mark.parametrize("provider,name", PROVIDERS)
def test_rate_limits_overload_and_server_errors_are_retried_at_most_twice(client, model, provider, name, status):
    if status == 529 and provider == "openai":
        pytest.skip("529 is Anthropic's overload")
    model.script = lambda request: Fail(status, headers={"retry-after": "0"} if status == 429 else None)
    score, requests = scored(client, model, provider, name, wait=120)
    assert 2 <= len(requests) <= 3, f"{len(requests)} requests for a {status}: the contract says at most 2 retries"
    assert outcome(score)[0] == "error", score
    assert score["passed"] is None


@pytest.mark.parametrize("provider,name", PROVIDERS)
def test_one_rate_limit_is_ridden_out(client, model, provider, name):
    replies = iter([Fail(429, headers={"retry-after": "1"}), verdict(True)])
    model.script = lambda request: next(replies)
    score, requests = scored(client, model, provider, name)
    assert len(requests) == 2 and outcome(score)[0] == "pass", (len(requests), score)


@pytest.mark.parametrize("provider,name", PROVIDERS)
def test_a_huge_retry_after_is_never_waited_out(client, model, provider, name):
    """Never more than 30 s: two waits and some slack, not the hour the provider asks for."""
    model.script = lambda request: Fail(429, headers={"retry-after": "3600", "retry-after-ms": "3600000"})
    started = time.monotonic()
    score, requests = scored(client, model, provider, name, wait=150)
    assert time.monotonic() - started < 120
    assert 1 <= len(requests) <= 3, len(requests)
    gaps = [b.at - a.at for a, b in zip(requests, requests[1:])]
    assert all(gap < 40 for gap in gaps), gaps
    assert outcome(score)[0] == "error", score


@pytest.mark.parametrize("provider,name", [("openai", "gpt-4.1")])
def test_temperature_is_zero_where_the_model_takes_it(client, model, provider, name):
    _, requests = scored(client, model, provider, name)
    assert requests[0].body.get("temperature") == 0, requests[0].body.get("temperature")


@pytest.mark.parametrize("provider,name", [("openai", "o3-mini"), ("anthropic", "claude-sonnet-5-5"), ("anthropic", "claude-haiku-5-5"),
                                           ("anthropic", "claude-haiku-4-5")])
def test_temperature_is_left_out_where_the_model_refuses_it(client, model, provider, name):
    _, requests = scored(client, model, provider, name)
    if provider == "anthropic":  # the API version the SDK sends refuses all three on every Claude model, at any value
        sent = {"temperature", "top_p", "top_k"} & set(requests[0].body)
        assert not sent, sent
    else:
        assert requests[0].body.get("temperature") in (None, 1), requests[0].body.get("temperature")
        assert "top_p" not in requests[0].body


def test_an_openai_compatible_endpoint_of_the_customers_own_is_asked_and_read(client, model):
    score, requests = scored(client, model, "custom_openai", "some-local-model")
    assert requests and requests[0].path.endswith("/chat/completions")
    assert requests[0].headers.get("authorization") == "Bearer sk-b34-test"
    assert requests[0].body.get("model") == "some-local-model"
    assert outcome(score)[0] == "pass", score


# mock, ENV=production and selfhost (§13 item 12)

@pytest.fixture()
def local(client):
    """The API as the server's own machine reaches it: ENV=production refuses everyone else who did not come through Cloudflare."""
    return TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 50000))


@pytest.fixture(params=["selfhost", "production"])
def hardened(request, monkeypatch):
    def switch():
        monkeypatch.setattr(settings, "env", request.param)

    return switch


def test_mock_is_refused_when_the_judge_is_saved(local, hardened):
    project = Project(local)
    hardened()
    answer = project.request("PATCH", "/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}})
    assert answer.status_code in (400, 403, 409, 422), f"saving the mock judge answered {answer.status_code}: {answer.text[:300]}"
    assert (project.get("/api/v1/settings")["project"]["settings"].get("judge_llm") or {}).get("provider") != "mock"
    keyed = project.request("POST", "/api/v1/credentials", json={"provider": "mock", "secret": "x"})
    assert keyed.status_code >= 400, keyed.text


def test_mock_saved_before_is_refused_when_the_judge_is_resolved(local, hardened):
    project = Project(local)
    project.patch("/api/v1/settings", {"settings": {"judge_llm": {"provider": "mock"}}})
    metric = project.metric()
    call = project.call(SAID, project.agent())
    hardened()
    assert project.get("/api/v1/settings")["stack"]["judge_llm"]["ok"] is False
    score = project.score(call, metric)
    assert outcome(score)[0] == "error" and score["passed"] is None, score


def test_mock_is_refused_in_the_call_itself(hardened):
    hardened()
    cfg = llm.LLMConfig("mock", "mock")
    messages = [{"role": "user", "content": "made up"}]
    for call in (llm.chat, llm.chat_json):
        with pytest.raises(llm.LLMError):
            asyncio.run(call(cfg, messages, data_class="synthetic"))


def test_mock_still_judges_on_a_developer_machine(client):
    project = Project(client)
    project.patch("/api/v1/settings", {"settings": {"judge_llm": {"provider": "mock"}}})
    score = project.score(project.call(SAID, project.agent()), project.metric())
    assert outcome(score)[0] in ("pass", "fail"), score


# DeepEval is gone

def test_no_dependency_is_deepeval():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    named = [*project["project"]["dependencies"], *sum(project["project"].get("optional-dependencies", {}).values(), []),
             *sum((g for g in project.get("dependency-groups", {}).values()), [])]
    assert not [d for d in named if isinstance(d, str) and d.lower().startswith("deepeval")]
    locked = {p["name"] for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}
    assert "deepeval" not in locked
    assert {"openai", "anthropic"} <= {d.split(">")[0].split("=")[0].split("<")[0].strip() for d in named if isinstance(d, str)}, \
        "the SDKs the app now calls directly are dependencies of its own"


def test_nothing_imports_deepeval():
    found = []
    for folder in ("backend", "scripts", "sandbox", "harvester", "packages", "tests", "e2e"):
        for path in (ROOT / folder).rglob("*.py"):
            if any(part in (".venv", "node_modules", "__pycache__") for part in path.parts):
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                found += [f"{path.relative_to(ROOT)}:{getattr(node, 'lineno', 0)}" for n in names if n.split(".")[0] == "deepeval"]
    assert not found, found


def test_the_app_starts_without_loading_deepeval():
    code = "import sys; import app.main, app.worker, app.tasks; print('deepeval' in sys.modules)"
    ran = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "backend", capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr[-2000:]
    assert ran.stdout.strip().splitlines()[-1] == "False"


def test_the_deepeval_metric_type_is_no_longer_accepted(client):
    project = Project(client)
    answer = project.request("POST", "/api/v1/metrics", json={"name": "old kind", "type": "deepeval", "eval_type": "numeric",
                                                              "prompt": "role_adherence", "category": "Quality"})  # accepted before B3-4
    assert answer.status_code == 422, f"{answer.status_code}: {answer.text[:300]}"


# as today: netguard and data classes

def test_netguard_still_stops_a_model_call_to_a_private_address(client, model, monkeypatch):
    project = Project(client, model)
    metric = project.metric()
    call = project.call(SAID, project.agent())
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)  # ALLOW_PRIVATE_PROVIDER_URLS=false
    score = project.score(call, metric)
    assert not model.requests, "a request reached a loopback address that netguard refuses"
    assert outcome(score)[0] == "error", score


@pytest.mark.parametrize("data_class", ["raw", "source_code", "no_such_class"])
def test_data_that_may_not_go_to_a_model_never_leaves(model, data_class):
    cfg = llm.LLMConfig("openai", "gpt-4.1", api_key="sk-b34-test", base_url=f"{model.url}/v1")
    messages = [{"role": "user", "content": "made up"}]
    for call in (llm.chat, llm.chat_json):
        with pytest.raises(llm.MaskingBlockedError):
            asyncio.run(call(cfg, messages, data_class=data_class))
    assert not model.requests

