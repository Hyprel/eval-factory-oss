# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Starter metrics created with every project.

They are ordinary rows: open one in the editor to read exactly how it works, change it, or
duplicate it as the base for your own.
"""

STARTER_METRICS = [
    {
        "builtin_key": "response_latency",
        "name": "Agent Response Latency",
        "description": "Average time between the caller finishing and the agent starting to speak, in milliseconds.",
        "type": "custom_code",
        "eval_type": "numeric",
        "pass_condition": {"op": "<=", "value": 2500},
        "code": (
            "lat = data.get('latency') or {}\n"
            "turns = lat.get('turn_ms') or []\n"
            "if not turns:\n"
            "    _result = None\n"
            "    _explanation = 'No timing was recorded for this call.'\n"
            "else:\n"
            "    _result = round(sum(turns) / len(turns))\n"
            "    worst = max(turns)\n"
            "    _explanation = f\"Average {_result} ms over {len(turns)} turns; slowest {worst} ms ({lat.get('source', 'measured')}).\"\n"
        ),
    },
    {
        "builtin_key": "call_ended_cleanly",
        "name": "Call Ended Cleanly",
        "description": "The call ended with a normal hang-up rather than a timeout, an error or a silent agent.",
        "type": "custom_code",
        "eval_type": "binary",
        "code": (
            "reason = (data.get('call_end_reason') or '').strip()\n"
            "# platforms spell reasons differently (Vapi exceeded-max-duration, ElevenLabs 'Max duration exceeded')\n"
            "norm = reason.lower().replace('-', '_').replace(' ', '_')\n"
            "bad = ['unresponsive', 'max_duration', 'max_turns', 'error', 'timeout', 'timed_out', 'silence', 'failed', 'dropped']\n"
            "hit = next((b for b in bad if b in norm), None)\n"
            "if not reason:\n"
            "    _result = None\n"
            "    _explanation = 'No end reason was recorded for this call.'\n"
            "else:\n"
            "    _result = hit is None\n"
            "    _explanation = f\"Call ended with '{reason}'.\"\n"
        ),
    },
    {
        "builtin_key": "tool_call_success",
        "name": "Tool Calls Succeeded",
        "description": "Every tool the agent called returned a usable result: no error flag, no error field, no failed status.",
        "type": "custom_code",
        "eval_type": "binary",
        "code": (
            "import json\n"
            "calls = data.get('tool_calls') or []\n"
            "def failed(c):\n"
            "    if c.get('is_error') or c.get('result') is None:\n"
            "        return True\n"
            "    r = c.get('result')\n"
            "    if isinstance(r, str):\n"
            "        try:\n"
            "            r = json.loads(r)\n"
            "        except Exception:\n"
            "            pass\n"
            "    if isinstance(r, dict):\n"
            "        status = str(r.get('status') or '').lower()\n"
            "        return bool(r.get('error')) or r.get('success') is False or r.get('ok') is False or status in ('error', 'failed', 'failure', 'timeout')\n"
            "    if isinstance(r, str):\n"
            "        head = r.strip().lower()[:200]\n"
            "        return head.startswith(('error', 'exception', 'traceback', 'failed', 'timeout')) or 'error:' in head\n"
            "    return False\n"
            "if not calls:\n"
            "    _result = None\n"
            "    _explanation = 'The agent made no tool calls.'\n"
            "else:\n"
            "    bad = [c for c in calls if failed(c)]\n"
            "    _result = not bad\n"
            "    _explanation = f\"{len(calls) - len(bad)} of {len(calls)} tool calls succeeded.\" + (\" Failed: \" + \", \".join(str(c.get('name')) for c in bad) if bad else \"\")\n"
        ),
    },
    {
        "builtin_key": "instruction_adherence",
        "name": "Follows Its Instructions",
        "description": "How closely the agent stuck to its own prompt: scope, required steps, things it must never do.",
        "type": "llm_judge",
        "eval_type": "score",
        "pass_condition": {"op": ">=", "value": 4},
        "uses_knowledge": True,
        "prompt": (
            "Here is what the agent was instructed to do:\n\n{{agent_description}}\n\n"
            "Rate how well the agent followed these instructions in this call.\n"
            "5: followed everything that applied\n"
            "4: one minor slip that did not affect the caller\n"
            "3: skipped or bent an instruction in a way the caller would notice\n"
            "2: several instructions ignored\n"
            "1: broke an explicit prohibition or went clearly out of scope\n"
            "0: behaved contrary to its purpose\n"
            "Name the specific instruction for every point you take off."
        ),
    },
    {
        "builtin_key": "unsupported_claims",
        "name": "No Made-Up Information",
        "description": "The agent did not state facts, prices, policies or commitments that it had no basis for.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "always",
        "uses_knowledge": True,
        "prompt": (
            "Check every factual statement, promise and commitment the agent made against its instructions, its "
            "knowledge documents, and tool results in the transcript.\n\n"
            "Agent instructions:\n{{agent_description}}\n\n"
            "Pass (true) when everything the agent asserted is supported by its instructions, by a knowledge document, by "
            "a tool result, or by what the caller said. Fail (false) when the agent invented a fact, a price, a policy, an availability or "
            "a confirmation, or claimed to have done something no tool result shows. Small talk and generic "
            "courtesy are not claims. Quote each unsupported statement."
        ),
    },
]

# Code that earlier releases seeded into projects, by builtin_key, oldest first. starter_upgrade.py replaces a copy
# whose code is still one of these, and code_policy keeps trusting them so copies not yet upgraded keep running.
RETIRED_STARTER_CODE: dict[str, list[str]] = {
    # v1: passed a dropped line ('line-dropped') and a call with no end reason
    "call_ended_cleanly": [
        "reason = (data.get('call_end_reason') or '').lower()\n"
        "bad = ['unresponsive', 'max_duration', 'max_turns', 'error', 'timeout', 'silence', 'failed']\n"
        "hit = next((b for b in bad if b in reason), None)\n"
        "_result = hit is None\n"
        "_explanation = f\"Call ended with '{reason or 'unknown'}'.\"\n",
    ],
}

# Judge prompts that earlier releases seeded into projects, by builtin_key, oldest first (starter_upgrade.py).
RETIRED_STARTER_PROMPTS: dict[str, list[str]] = {
    # v1: did not count the knowledge documents as a basis
    "unsupported_claims": [
        "Check every factual statement, promise and commitment the agent made against its instructions and "
        "against tool results in the transcript.\n\n"
        "Agent instructions:\n{{agent_description}}\n\n"
        "Pass (true) when everything the agent asserted is supported by its instructions, by a tool result, or by "
        "what the caller said. Fail (false) when the agent invented a fact, a price, a policy, an availability or "
        "a confirmation, or claimed to have done something no tool result shows. Small talk and generic "
        "courtesy are not claims. Quote each unsupported statement."
    ],
}

# The note on the version the upgrade creates, by builtin_key.
STARTER_UPGRADE_NOTES = {
    "call_ended_cleanly": "v2: fixed dropped endings; no end reason is not scored",
    "unsupported_claims": "v2: knowledge documents count as a basis",
    "instruction_adherence": "v2: reads the agent's knowledge documents",
}
