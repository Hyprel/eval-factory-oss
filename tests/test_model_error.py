# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import asyncio
import json

from app.main import model_failed
from app.providers.llm import LLMError


def test_model_failure_is_a_readable_424():
    res = asyncio.run(model_failed(None, LLMError("Anthropic returned 400: Your credit balance is too low to access the Anthropic API.")))
    assert res.status_code == 424
    assert "out of credit" in json.loads(res.body)["detail"]


def test_other_model_failures_keep_the_provider_message():
    res = asyncio.run(model_failed(None, LLMError("Anthropic returned 529: overloaded")))
    assert res.status_code == 424
    assert "overloaded" in json.loads(res.body)["detail"]
