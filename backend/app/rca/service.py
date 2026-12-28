# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The root-cause analysis on conversations a caller gives it, without the database: the same prompt, checks and voting as
the loop's job (root_cause.py)."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .. import root_cause
from ..models import KnowledgeText, RootCause
from ..providers.llm import LLMConfig
from ..root_cause import MetricDefinition
from .types import RepoSnapshot

CONCURRENCY = 3
LLMCaller = Callable[..., Awaitable[dict[str, Any]]]  # called as providers.llm.chat_json is


@dataclass(frozen=True)
class Conversation:
    call_id: int
    transcript: Sequence[Mapping[str, Any]]  # turns as stored: {role, content, start_time, data}
    why_failed: str = ""
    ended_reason: str = ""
    latency: Mapping[str, Any] = field(default_factory=dict)
    dynamic_variables: Mapping[str, Any] = field(default_factory=dict)
    agent_snapshot: Mapping[str, Any] = field(default_factory=dict)  # {system_prompt, tools}: what the platform sent
    agent_prompt: str | None = None  # what this one ran on; None: the one given for all
    knowledge: Sequence[KnowledgeText] | None = None  # same


def _conversation(source: Any) -> Conversation:
    """A Conversation, or one made from a mapping or a CallLog row with the same names (`id` for `call_id`)."""
    if isinstance(source, Conversation):
        return source

    def read(name: str) -> Any:
        return source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)

    return Conversation(call_id=int(read("call_id") or read("id")), transcript=list(read("transcript") or []), why_failed=read("why_failed") or "",
                        ended_reason=read("ended_reason") or "", latency=read("latency") or {}, dynamic_variables=read("dynamic_variables") or {},
                        agent_snapshot=read("agent_snapshot") or {}, agent_prompt=read("agent_prompt"), knowledge=read("knowledge"))


async def diagnose_conversations(
    conversations: Sequence[Conversation | Mapping[str, Any] | Any],
    *,
    metric: MetricDefinition,
    agent_prompt: str,
    knowledge: Sequence[KnowledgeText] = (),
    snapshot: RepoSnapshot | None = None,
    allow_source_code: bool = False,
    llm: LLMConfig,
    call: LLMCaller | None = None,
    guidance: str = "",
) -> RootCause:
    """Why these conversations failed `metric`: one model call each, then the cause most of them agree on. `results` keeps
    their order. Pass one conversation to get its own verdict.

    `snapshot` is read only with `allow_source_code=True`, which a caller sets after checking that the agent's repository
    has `send_code` on; without it the code is left out, and no verdict about the code can come back."""
    cases = [root_cause.build_case(c, call_id=c.call_id, metric=metric, why_failed=c.why_failed,
                                   prompt=agent_prompt if c.agent_prompt is None else c.agent_prompt, prompt_note="as the agent has them",
                                   knowledge=knowledge if c.knowledge is None else c.knowledge, config={}, guidance=guidance)
             for c in map(_conversation, conversations)]
    read = snapshot if allow_source_code is True else None
    if read is not None:
        cases = root_cause.with_code(cases, read)
    free = asyncio.Semaphore(CONCURRENCY)

    async def one(case: root_cause.Case) -> root_cause.CitedResult:
        async with free:
            return await root_cause.analyse(case, llm, call)

    results = await asyncio.gather(*(one(c) for c in cases))
    return root_cause.combine(results, llm.describe(), root_cause.repository_of(read))
