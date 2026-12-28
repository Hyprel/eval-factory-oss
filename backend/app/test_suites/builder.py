# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The builder chat: a model reads the agent and proposes profiles and cases. It stores nothing."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Optional, TypedDict

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..enums import TestCaseMode
from ..models import Agent, Metric, Project, Script, Suite, SuiteCase, SuitePersona, SuiteProfile
from ..providers import llm
from ..services import test_suites as service

QUESTIONS = 2
MADE_UP = "Any value you did not give is made up: check the test profiles against your test accounts before you run."
LEFT_OUT = "I could not draft a set that holds together, so none is shown. Say what to change and I will try again."


class ProposedProfile(TypedDict):
    name: str
    main_agent_variables: dict[str, str]
    testing_agent_variables: dict[str, str]


class ProposedCase(TypedDict):
    name: str
    mode: TestCaseMode
    goal: str
    script: Script
    expected_outcome: list[str]
    persona_name: Optional[str]
    profile_name: Optional[str]
    max_turns: int


class Proposal(TypedDict):
    profiles: list[ProposedProfile]
    cases: list[ProposedCase]


class BuilderReply(TypedDict):
    reply: str
    proposal: Optional[Proposal]


# what the model is asked for: variables as pairs, since a strict schema allows no free keys


class _Variable(BaseModel):
    name: str
    value: str


class _Profile(BaseModel):
    name: str
    main_agent_variables: list[_Variable]
    testing_agent_variables: list[_Variable]


class _Line(BaseModel):
    when: str
    say: str
    mode: Literal["fixed", "intent"]


class _Turn(_Line):
    then: list[_Line]


class _Script(BaseModel):
    role: str
    first_message: str
    turns: list[_Turn]


class _Case(BaseModel):
    name: str
    mode: Literal["goal", "script"]
    goal: str
    script: _Script
    expected_outcome: list[str]
    persona_name: Optional[str]
    profile_name: Optional[str]
    max_turns: int


class _Proposal(BaseModel):
    profiles: list[_Profile]
    cases: list[_Case]


class _Answer(BaseModel):
    reply: str
    proposal: Optional[_Proposal]


INSTRUCTIONS = """You help someone write test cases for their chat agent. A simulated customer will play each case against it.
Ask at most two short questions in the whole conversation, then propose. When you only ask, set proposal to null.
`reply` is shown as plain text: a few short sentences, no Markdown.

A proposal has test profiles and cases.
- A profile is one made-up test account. testing_agent_variables are what the customer knows; main_agent_variables are what the agent is given.
  Invent plainly fictional values. Variable names are letters, digits and _, not starting with a digit.
- A case in mode "goal" says what the customer wants in `goal`, with an empty script. A case in mode "script" has a role, a first_message and
  turns: {when (what the agent has just said), say, mode "fixed" (these exact words) or "intent" (own words), then (lines that may follow)}.
- expected_outcome is a list of statements about the conversation, each one true or false on its own.
- {{name}} in any text of a case is filled from its profile, so the profile named by profile_name must have that variable.
- persona_name is one of the personas listed, or null. profile_name is a profile you propose or one listed, or null."""


def _context(db: Session, project: Project, agent: Agent, suite: Optional[Suite]) -> tuple[str, set[str], dict[str, dict[str, Any]]]:
    """What the model reads, the persona names, and the project's profiles by name."""
    personas = db.scalars(select(SuitePersona).where(SuitePersona.project_id == project.id).order_by(SuitePersona.id)).all()
    profiles = db.scalars(select(SuiteProfile).where(SuiteProfile.project_id == project.id).order_by(SuiteProfile.id)).all()
    metrics = db.scalars(select(Metric).where(Metric.project_id == project.id, Metric.agent_id.is_(None) | (Metric.agent_id == agent.id)).order_by(Metric.id)).all()
    cases = db.scalars(select(SuiteCase.name).where(SuiteCase.suite_id == suite.id)).all() if suite else []

    def listed(lines: Sequence[str]) -> str:
        return "\n".join(f"- {line}" for line in lines) or "(none)"

    known = {p.name: {"main_agent_variables": p.main_agent_variables, "testing_agent_variables": p.testing_agent_variables} for p in profiles}
    text = (
        f"The agent is \"{agent.name}\", language {agent.language or 'en'}. Its instructions:\n<instructions>\n{(agent.description or '(none written)')[:20000]}\n</instructions>\n\n"
        f"Personas:\n{listed([f'{p.name}: {p.behavior}' for p in personas])}\n\n"
        f"Test profiles:\n{listed([f'{name}: variables ' + (', '.join({**v['main_agent_variables'], **v['testing_agent_variables']}) or '(none)') for name, v in known.items()])}\n\n"
        f"Metrics the project scores with:\n{listed([m.name for m in metrics])}\n\n"
        f"Cases the suite already has:\n{listed(list(cases))}"
    )
    return text, {p.name for p in personas}, known


def _checked(proposal: dict[str, Any], personas: set[str], known: dict[str, dict[str, Any]]) -> tuple[Proposal, list[str]]:
    """The proposal as the page saves it, and what stops it from being saved or run."""
    problems: list[str] = []
    profiles: list[ProposedProfile] = []
    named = dict(known)
    for given in proposal["profiles"]:
        name = given["name"].strip()
        if not name or name in named:
            problems.append(f"Profile name \"{name}\" is blank or already in use.")
        made: ProposedProfile = {"name": name,
                                 "main_agent_variables": {v["name"]: v["value"] for v in given["main_agent_variables"]},
                                 "testing_agent_variables": {v["name"]: v["value"] for v in given["testing_agent_variables"]}}
        problems += [f"Profile \"{name}\": \"{v}\" is not a variable name." for v in {**made["main_agent_variables"], **made["testing_agent_variables"]}
                     if not service.VARIABLE.match(v)]
        profiles.append(made)
        named[name] = dict(made)
    cases: list[ProposedCase] = []
    for case in proposal["cases"]:
        name = case["name"].strip()
        if not name:
            problems.append("Every case needs a name.")
        if case["mode"] == "goal" and not case["goal"].strip():
            problems.append(f"Case \"{name}\" is in goal mode and has no goal.")
        if case["mode"] == "script" and not case["script"]["turns"]:
            problems.append(f"Case \"{name}\" is in script mode and has no turn.")
        if case["persona_name"] is not None and case["persona_name"] not in personas:
            problems.append(f"Case \"{name}\": there is no persona \"{case['persona_name']}\".")
        if case["profile_name"] is not None and case["profile_name"] not in named:
            problems.append(f"Case \"{name}\": there is no profile \"{case['profile_name']}\".")
        _, missing = service.filled({**case, "profile": named.get(case["profile_name"] or "")})
        problems += [f"Case \"{name}\": its profile gives no value for {{{{{field}}}}}." for field in missing]
        cases.append({**case, "name": name, "max_turns": min(max(case["max_turns"], 1), 50)})  # type: ignore[typeddict-item]
    if not cases:
        problems.append("The proposal has no case.")
    return {"profiles": profiles, "cases": cases}, problems


async def chat(db: Session, project: Project, agent: Agent, suite: Optional[Suite], messages: list[dict[str, str]]) -> BuilderReply:
    cfg = service.model(db, project)
    context, personas, known = _context(db, project, agent, suite)
    db.close()  # not held while the model writes
    asked = sum(m["role"] == "assistant" for m in messages)
    system = f"{INSTRUCTIONS}\n\n{context}" + ("\n\nYou have asked enough: propose now." if asked >= QUESTIONS else "")
    said: list[dict[str, Any]] = [{"role": "system", "content": system}, *messages]

    async def ask() -> _Answer:
        reply = await llm.chat_json(cfg, said, max_tokens=8000, name="test builder", schema=_Answer, data_class="test_conversation")
        return _Answer.model_validate(reply)

    answer = await ask()
    if answer.proposal is None:
        return {"reply": answer.reply, "proposal": None}
    proposal, problems = _checked(answer.proposal.model_dump(), personas, known)
    if problems:  # once
        said += [{"role": "assistant", "content": answer.model_dump_json()},
                 {"role": "user", "content": "That proposal cannot be saved as it is. Send it again, corrected:\n" + "\n".join(problems)}]
        answer = await ask()
        if answer.proposal is None:
            return {"reply": f"{answer.reply}\n\n{LEFT_OUT}", "proposal": None}
        proposal, problems = _checked(answer.proposal.model_dump(), personas, known)
        if problems:
            return {"reply": LEFT_OUT, "proposal": None}
    made_up = any(p["main_agent_variables"] or p["testing_agent_variables"] for p in proposal["profiles"])
    return {"reply": f"{answer.reply}\n\n{MADE_UP}" if made_up else answer.reply, "proposal": proposal}
