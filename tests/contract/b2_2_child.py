# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""app.worker with stand-ins for everything outside, for tests that kill it: `python -m b2_2_child --queue fast`. Every call to
the outside is one line in $CALLS_FILE. $HANG names one that never comes back, after how many calls: "judge:2"; $BLOCK one that
keeps the whole process busy. $HANG_IN names a function of ours that stops for good, and at which call: "app.services.scores:_restate:2".
$RESTATE_BATCH is services/scores.py's, and how many conversations the copy of older results takes at once. $LIMIT shortens a task's time limit ("score_conversation:1"), $GRACE the time at a stop, $HUNG the watchdog's patience."""
import asyncio
import dataclasses
import gc
import itertools
import json
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import psycopg

# off until stand_ins() has imported the app: that makes a large heap that stays, and the collector would walk it again and again
gc.disable()

CALLS = Path(os.environ["CALLS_FILE"])
HANG, _, AFTER = os.environ.get("HANG", "").partition(":")


async def called(what: str, detail: str = "") -> None:
    with CALLS.open("a") as f:
        f.write(f"{what} {detail}\n")
    if what == os.environ.get("BLOCK"):
        time.sleep(3600)
    if what == HANG and sum(line.startswith(what) for line in CALLS.read_text().splitlines()) > int(AFTER or 0):
        await asyncio.sleep(3600)


def stay_inside() -> None:
    """No test reaches another machine, whatever a stand-in forgets."""
    look_up = socket.getaddrinfo

    def local(host, *args, **kwargs):
        if host not in ("127.0.0.1", "localhost", "::1", None):
            raise socket.gaierror(f"a test may not reach {host}")
        return look_up(host, *args, **kwargs)

    socket.getaddrinfo = local


def stand_ins() -> None:
    from app import fixer, netguard, stack, tasks, voicesim, worker
    from app.eval import judge
    from app.integrations.elevenlabs import ElevenLabsClient
    from app.providers import llm
    from app.services import alerts, backfill, jobs, scores, sim_jobs
    from procrastinate.retry import RetryDecision

    gc.freeze()
    gc.enable()

    tasks.STALLED_S = 3
    worker.BEAT_S = 1
    worker.GRACE_S = float(os.environ.get("GRACE", worker.GRACE_S))
    worker.HUNG_S = float(os.environ.get("HUNG", worker.HUNG_S))
    tasks.OVERRUN_S = float(os.environ.get("OVERRUN", tasks.OVERRUN_S))
    retry_decision = jobs.Spec.get_retry_decision

    def soon(self, *, exception, job):
        return retry_decision(self, exception=exception, job=job) and RetryDecision(retry_in={"seconds": 0})

    jobs.Spec.get_retry_decision = soon
    if limit := os.environ.get("LIMIT"):
        name, _, seconds = limit.partition(":")
        jobs.JOBS[name] = dataclasses.replace(jobs.JOBS[name], limit_s=float(seconds))
    if batch := os.environ.get("RESTATE_BATCH"):
        scores.RESTATE_BATCH = backfill.LOCKED_AT_ONCE = int(batch)
    if where := os.environ.get("HANG_IN"):
        module, name, at = where.split(":")
        owner, times = sys.modules[module], itertools.count(1)
        real = getattr(owner, name)

        def stops(*args, **kwargs):
            if next(times) == int(at):
                with CALLS.open("a") as f:
                    f.write(f"stopped in {name}\n")
                time.sleep(3600)
            return real(*args, **kwargs)

        setattr(owner, name, stops)
    if os.environ.get("FAR_DATABASE"):  # each commit of the worker itself takes a moment, as over a network
        commit = psycopg.AsyncConnection.commit

        async def slowly(self):
            await asyncio.sleep(0.1)
            await commit(self)

        psycopg.AsyncConnection.commit = slowly
    if os.environ.get("ON_CONNECT"):
        evaluate = alerts.evaluate

        async def look():
            row = await tasks.app.connector.execute_query_one_async("SELECT current_setting('TimeZone') AS zone, current_schema() AS schema")
            await called("connection", f"{row['zone']} {row['schema']}")

        def evaluate_and_look(project_id):
            looking.append(asyncio.ensure_future(look()))
            evaluate(project_id)

        looking: list[asyncio.Future] = []
        alerts.evaluate = evaluate_and_look

    async def verdict(cfg, messages, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        await called("judge", next((w for w in text.split() if w.startswith("CHECK-")), "?"))
        return {"applicable": True, "value": True, "explanation": "Synthetic verdict.", "evidence": []}

    async def judge_turn(cfg, messages, tools=None, **kwargs):
        said = "\n".join(m["content"] if isinstance(m["content"], str) else "\n".join(p["text"] for p in m["content"]) for m in messages)
        reply = {**await verdict(cfg, [{"content": said}]), "quotes": [], "items": []}
        return {"text": json.dumps(reply), "tool_calls": [], "raw": None, "stop": "end"}

    async def place_call(key, target, caller, **kwargs):
        await called("phone", target)
        raise voicesim.VoiceSimError("nobody answered")

    async def nothing(*args, **kwargs):
        return None

    async def write_prompt(self, agent_id, prompt):
        await called("prompt", agent_id)

    async def copy(agent_id):
        return "uat-copy", False

    async def model(*args, **kwargs):
        await called("loop model")
        raise RuntimeError("the model is away")

    fixer.propose = fixer.test = model
    voicesim.place_call = place_call
    sim_jobs.ensure_uat_agent = copy
    ElevenLabsClient.set_system_prompt = write_prompt
    stack.require_secret = lambda *args, **kwargs: SimpleNamespace(value="not-a-key", meta={})
    llm.chat_json = verdict
    judge.chat_turn = judge_turn
    stack.judge_llm = lambda db, project, override=None: llm.LLMConfig("mock", "mock")

    if os.environ.get("WEBHOOK") == "real":  # a receiver of the test on this machine, which netguard refuses
        async def request(method, url, **kwargs):
            async with httpx.AsyncClient() as client:
                return await client.request(method, url, **kwargs)
    else:
        async def request(method, url, **kwargs):
            await called("webhook", url)
            raise AssertionError("this test has no receiver")

    netguard.request = request
    if stop := os.environ.get("STOP_BEFORE"):
        guard = tasks.guard

        async def stopping(call_next, context, worker):
            if context.job.task_name == stop:
                await called(f"before {stop}")
                await asyncio.sleep(3600)
            return await guard(call_next, context, worker)

        tasks.guard = stopping


if __name__ == "__main__":
    from app.worker import main

    stay_inside()
    stand_ins()
    sys.exit(main())
