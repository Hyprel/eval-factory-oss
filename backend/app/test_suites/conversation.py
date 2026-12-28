# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""One test conversation: a model plays the customer, and either the chat target or a model plays the agent."""
from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel

from .. import intake_mask
from ..providers import llm
from ..providers.llm import LLMConfig
from ..transcript import tool_call, tool_result
from . import target as chat

DEFAULT_BEHAVIOR = "Friendly and clear."
_GIVES = {"transfer", "handoff", "handover", "forward", "escalate"}
_FILLERS = {"to", "a", "an", "the", "live", "real"}
_TALK = {"call", "chat", "conversation"}
_CUSTOMER = _TALK | {"session", "caller", "customer", "user", "patient", "client", "member", "guest", "visitor", "contact"}  # who is handed over
_TAKERS = {"agent", "human", "person", "operator", "representative", "rep", "specialist", "support", "staff", "team", "desk", "queue", "sales", "manager",
           "supervisor", "department", "number", "nurse", "doctor", "billing", "fraud", "tier", "front"}  # who takes over, when no "to" says so
_THINGS = {"account", "wallet", "ledger", "ticket", "file", "card", "folder", "email",  # what a "to" can name that is no one
           "savings", "checking", "bank", "beneficiary", "payee", "balance", "recipient", "contact", "iban", "upi", "loan", "credit", "mortgage", "vault",
           "paypal", "venmo", "zelle"}
# the agent saying it hands the customer to a person; the simulated customer's `transferred` covers other wordings
_HANDING_OVER = re.compile(r"\b(?:(?:transferring|connecting) you|(?:i'll|i will|let me) (?:now )?(?:transfer|connect) you (?:to|with)|putting you through)\b", re.IGNORECASE)


def _hands_off(tool: str) -> bool:
    """Whether a tool of this name gives the customer to someone else: transfer_call, transfer_patient_to_nurse,
    escalate_to_tier_2. Not transfer_funds or cancel_transfer_call, which would end the conversation early."""
    words = re.findall(r"[a-z]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tool).lower().replace("hand_off", "handoff").replace("hand off", "handoff"))
    if not words:
        return False
    if words[0] not in _GIVES:  # call_transfer, warm_transfer
        return words[-1] in {"transfer", "handoff", "handover"} and set(words[:-1]) <= _CUSTOMER | {"live", "warm", "cold", "human", "agent"}
    if len(words) == 1:
        return words[0] not in {"forward", "escalate"}
    # what is handed over, then to whom: transfer_call_to_payment_team, not transfer_file_to_nurse
    split = words.index("to") if "to" in words else len(words)
    given = [w for w in words[1:split] if w not in _FILLERS]
    taker = [w for w in words[split:] if w not in _FILLERS]
    if not taker:
        return bool(given) and set(given) <= _CUSTOMER | _TAKERS
    if not set(given) <= _CUSTOMER:
        return False
    return taker[-1] not in _THINGS and not (taker[-1] == "number" and _THINGS & set(taker))  # not an account number


def agent_ends(case: Mapping[str, Any], words: str, tools: Sequence[str]) -> str:
    """Why what the agent said, or the tools it used, end the conversation; "" when they do not."""
    if any(phrase.casefold() in words.casefold() for phrase in case["exit_phrases"]):
        return "exit_phrase"
    handed_over = any(map(_hands_off, tools)) or bool(_HANDING_OVER.search(words.replace("\u2019", "'")))
    return "agent_transfer" if handed_over and case["stop_on_transfer"] else ""


class CustomerTurn(BaseModel):
    message: str
    goal_settled: bool
    transferred: bool


class ScriptPick(BaseModel):
    line: int  # an index into the lines offered, -1 when none applies
    message: str
    goal_settled: bool
    transferred: bool


@dataclass
class Talk:
    """What was said so far. It is kept when the bot or the model fails halfway."""

    turns: list[dict[str, Any]] = field(default_factory=list)
    sent: int = 0  # customer turns
    ended: str = ""
    latencies_ms: list[int] = field(default_factory=list)
    began: float = field(default_factory=time.monotonic)

    def now(self) -> float:
        return round(time.monotonic() - self.began, 3)

    def say(self, role: str, content: str) -> None:
        at = self.now()
        self.turns.append({"role": role, "content": content, "start_time": at, "end_time": at})


def _spoken(turns: list[dict[str, Any]], mine: str) -> list[dict[str, Any]]:
    """The conversation as chat messages for the side that plays `mine`. Tool turns are never shown."""
    return [{"role": "assistant" if t["role"] == mine else "user", "content": t["content"]} for t in turns if t["role"] in ("caller", "agent")]


def _persona(case: Mapping[str, Any]) -> str:
    profile = case["profile"] or {}
    facts = "\n".join(f"- {name}: {value}" for name, value in profile.get("testing_agent_variables", {}).items()) or "(none)"
    return (
        "You play a customer chatting with a business's assistant. This is a test with made-up data.\n"
        f"Write only as the customer, in this language: {case['language']}.\n"
        f"How you behave: {(case['persona'] or {}).get('behavior') or DEFAULT_BEHAVIOR}\n"
        "Facts about you. Use only these and never invent a name, number, date or other value. When asked for something "
        f"that is not listed, say that you do not have it.\n{facts}"
    )


class Customer:
    """The simulated customer. It is never given the expected outcome or the main agent's variables."""

    def __init__(self, cfg: LLMConfig, case: Mapping[str, Any]) -> None:
        self.cfg, self.case = cfg, case
        self.script = case["mode"] == "script"
        script = case["script"] or {}
        self.pool: list[dict[str, Any]] = list(script.get("turns") or []) if self.script else []
        self.first = str(script.get("first_message") or "").strip() if self.script else ""

    async def next(self, talk: Talk) -> Optional[str]:
        """The next message, or None when the conversation is over (talk.ended says why)."""
        return await (self._scripted(talk) if self.script else self._free(talk))

    async def _ask(self, system: str, talk: Talk, schema: type[BaseModel]) -> dict[str, Any]:
        history = _spoken(talk.turns, "caller") or [{"role": "user", "content": "(The chat is open. Write your first message.)"}]
        if history[0]["role"] == "assistant":
            history.insert(0, {"role": "user", "content": "(The chat is open.)"})
        return await llm.chat_json(self.cfg, [{"role": "system", "content": system}, *history], max_tokens=800, name="test customer",
                                   schema=schema, data_class="test_conversation")

    def _over(self, talk: Talk, said: Mapping[str, Any]) -> bool:
        if not talk.sent:
            return False
        if said["transferred"] and self.case["stop_on_transfer"]:
            talk.ended = "agent_transfer"
        elif said["goal_settled"]:
            talk.ended = "goal_settled"
        return bool(talk.ended)

    async def _free(self, talk: Talk) -> Optional[str]:
        said = await self._ask(
            f"{_persona(self.case)}\nWhat you want: {self.case['goal']}\n"
            "Answer with JSON: message (your next message), goal_settled (true when what you want is done or clearly refused, "
            "and you have nothing more to say), transferred (true when the assistant has handed you, or says it is handing you, to a person).", talk, CustomerTurn)
        if self._over(talk, said):
            return None
        if not said["message"].strip():
            talk.ended = "goal_settled"
            return None
        return said["message"].strip()

    async def _scripted(self, talk: Talk) -> Optional[str]:
        if not talk.sent:
            if self.first:
                return self.first
            return await self._line(talk, self.pool[:1], forced=True)
        if not self.pool:
            talk.ended = "script_done"
            return None
        last = next((t["content"] for t in reversed(talk.turns) if t["role"] == "agent"), "").casefold()
        obvious = [line for line in self.pool if line["when"].strip() and re.search(rf"(?<!\w){re.escape(line['when'].strip().casefold())}(?!\w)", last)]
        if len(obvious) == 1:
            return await self._line(talk, obvious, forced=True)
        return await self._line(talk, self.pool, forced=False)

    async def _line(self, talk: Talk, offered: list[dict[str, Any]], *, forced: bool) -> Optional[str]:
        """Send one of the offered lines, asking the model only to choose one or to paraphrase it."""
        if forced and offered[0]["mode"] == "fixed":
            return self._use(offered[0], offered[0]["say"])
        listed = "\n".join(f"{i}. when: {line['when'] or '(any time)'} | you then: {line['say']} | "
                           f"{'send these exact words' if line['mode'] == 'fixed' else 'say this in your own words'}" for i, line in enumerate(offered))
        said = await self._ask(
            f"{_persona(self.case)}\nYour role: {self.case['script'].get('role') or 'a customer'}\nLines of your script:\n{listed}\n"
            + ("Send line 0 now. " if forced else "Choose the line whose 'when' matches the assistant's last message, or -1 when none does. ")
            + "Answer with JSON: line (its number), message (what you send: the line in your own words, or your own short reply when line is -1), "
            "goal_settled (true when the matter is closed and you have nothing more to say), transferred (true when the assistant has handed "
            "you to a person).", talk, ScriptPick)
        index = 0 if forced else said["line"]
        if not forced and self._over(talk, said):
            return None
        if 0 <= index < len(offered):
            line = offered[index]
            return self._use(line, line["say"] if line["mode"] == "fixed" else said["message"].strip() or line["say"])
        if not said["message"].strip():
            talk.ended = "goal_settled"
            return None
        return said["message"].strip()

    def _use(self, line: dict[str, Any], words: str) -> str:
        """A line is used once; the lines that follow it can now be chosen."""
        self.pool.remove(line)
        self.pool.extend(line.get("then") or [])
        return words


async def converse(talk: Talk, *, cfg: LLMConfig, case: Mapping[str, Any], agent: Mapping[str, Any],
                   target: Optional[Mapping[str, Any]], secret: Optional[chat.Secret]) -> None:
    """Fill `talk` until the conversation ends. A failing bot or model raises, with what was said left in `talk`."""
    customer, session = Customer(cfg, case), f"test-{uuid4().hex}"
    variables = (case["profile"] or {}).get("main_agent_variables", {})
    while True:
        message = await customer.next(talk)
        if message is None:
            return
        talk.say("caller", message)
        talk.sent += 1
        tools: list[str] = []
        if target is not None:
            reply = await chat.send(target, secret, session, message, variables, history=_spoken(talk.turns, "agent"), number=talk.sent)
            talk.latencies_ms.append(reply.latency_ms)
            for i, call in enumerate(reply.tool_calls):
                call_id, at = f"{talk.sent}-{i}", talk.now()
                talk.turns.append({**tool_call(call["name"], call.get("arguments") or {}, call_id, at)})
                if call.get("output") is not None:
                    talk.turns.append({**tool_result(call["output"], call_id, at, call["name"])})
                tools.append(str(call["name"]))
            words = reply.content
        else:
            # no limit but the one Anthropic requires: a model that thinks first would spend it before it answers
            turn = await llm.chat_turn(
                cfg, [{"role": "system", "content": f"You are {agent['name']}, a business's chat assistant. Follow the instructions below. "
                       f"You have no tools. Reply with your next message only.\n\n{agent['description']}"}, *_spoken(talk.turns, "agent")],
                max_tokens=2000 if cfg.provider == "anthropic" else None, effort=None, think=False, name="test agent", data_class="test_conversation")
            words = turn["text"].strip()
            if not words or turn.get("stop") == "length":  # not something the agent said: nothing may be graded on it
                raise llm.LLMError("The model playing the agent gave an empty or cut-off reply")
        talk.say("agent", words)
        talk.ended = agent_ends(case, words, tools) or ("max_turns" if talk.sent >= case["max_turns"] else "")
        if talk.ended:
            return


async def masked_with(project_id: int, case_name: str, turns: Sequence[Mapping[str, Any]], kept: Any) -> Any:
    """`kept`, a JSON value about a conversation, masked in one pass with it as it is stored: what makes a word of it a
    reference is often said in another turn, or in the case's name. A server's config may skip `metadata`, so the caller
    masks the result alone as well."""
    together = await intake_mask.mask_record_async(project_id, {"transcript": list(turns), "metadata": {"test_case": case_name, "kept": kept}})
    return together["metadata"]["kept"]
