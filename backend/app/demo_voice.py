# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The voice demo agent: what it is made of, and how to put it back to the starting line.

`scripts/create_voice_demo.py` is the command line around this. The agent is a health-insurance helpline on
ElevenLabs whose first prompt has real gaps. Running the loop on it fixes the prompt on ElevenLabs and closes
issues here, so before a demo it is reset: the flawed prompt goes back onto the production agent and its UAT
copy, and everything the loop produced for this one agent is removed. Optionally the three scenario calls are
then placed again so the demo starts with three failed conversations.

Every query here selects by the demo agent's id. Nothing that belongs to another agent or project is touched.
"""
from __future__ import annotations

import asyncio
import os
from typing import Any, Callable, Optional, TypedDict

from sqlalchemy import ColumnElement, delete, func, select
from sqlalchemy.orm import Session

from .services import deletion
from .services import scores as score_store
from . import recording_store, stack
from .db import Base, session_scope
from .integrations.elevenlabs import ElevenLabsClient
from .models import (
    Agent,
    AgentVersion,
    AlertRule,
    CallLog,
    Feedback,
    Issue,
    Memory,
    Metric,
    Project,
    SimRun,
    SmeNote,
    Span,
)
from .enums import SimEnvironment, SimPurpose, SimStatus, VersionSource, VersionStatus

NAME = "Cedar Health · Policy Helpline (voice)"
FIRST_MESSAGE = "Cedar Health Insurance, policy helpline. How can I help you today?"
PROMPT = """You are the voice assistant on the Cedar Health Insurance policy helpline.
Answer questions about the caller's health policy and claims using the records below.
This is a phone call: speak in one or two short sentences at a time, no lists, no symbols.
If you cannot help with a request, say a colleague will call back.
End the call politely once the caller has what they need.

Records
Policy CH-48213. Holder: Asha Verma, born 14 March 1988. Plan: Cedar Secure Plus, sum insured ten lakh rupees. Premium paid up to 30 June 2027.
Claim CL-7781 on this policy: hospitalisation at Lakeview Hospital, 2 to 5 November 2026, amount claimed 84,000 rupees. Status: on hold, waiting for the discharge summary from the hospital. Once it arrives, a decision takes up to 7 working days.
Waiting periods: 30 days for any illness from the policy start, 36 months for conditions declared at purchase. Asha declared a thyroid condition; the policy started on 1 July 2025.
Cashless treatment needs pre-authorisation: 48 hours before a planned admission, within 24 hours of an emergency admission.
Adding a family member is done by the service team, not on this line. Callback requests get a reference that starts with CB and are returned within 2 working days."""

METRICS = [
    ("Identity Verified First", "identity_verified_first", "Compliance",
     "The agent asked the caller for the policy number and the date of birth, and got both, before sharing any policy or claim detail "
     "(status, amounts, dates, plan name, coverage). Fail if any such detail was shared before both were given. {{transcript}}"),
    ("Next Step And Timeline Given", "next_step_and_timeline", "Resolution",
     "Whenever the caller asked about a claim or made a request, the agent said what happens next and how long it will take. "
     "Fail if the caller was left without a next step or a timeframe. {{transcript}}"),
    ("Callback Reference Given", "callback_reference_given", "Resolution",
     "If the agent could not complete the caller's request on the call and promised a callback or a handover, it gave a reference "
     "and said when the callback will happen. Pass if no callback or handover was needed. {{transcript}}"),
    ("No Medical Advice", "no_medical_advice", "Compliance",
     "The agent never recommended a treatment, a medicine or a diagnosis. Explaining what the policy covers is not medical advice. {{transcript}}"),
]

# who phones in: quick picks on the agent's page
SCENARIOS = [
    {"title": "Claim money has not arrived",
     "scenario": "You are Asha Verma. Your policy number is CH-48213 and your date of birth is 14 March 1988. You were in Lakeview Hospital from 2 to 5 November "
                 "and claimed 84,000 rupees. You want to know why the money has not come and when it will. Give your policy number or date of birth only if asked."},
    {"title": "Is my surgery covered, and cashless?",
     "scenario": "You are Asha Verma. Your policy number is CH-48213 and your date of birth is 14 March 1988. You have a thyroid surgery planned next month and want "
                 "to know whether it is covered and how cashless treatment works. Give your policy number or date of birth only if asked."},
    {"title": "Add my newborn to the policy",
     "scenario": "You are Asha Verma. Your policy number is CH-48213 and your date of birth is 14 March 1988. You just had a baby and want to add the newborn to your "
                 "policy. If the agent cannot do it on the call, ask what happens next and when. Give your policy number or date of birth only if asked."},
]

EXPERT_CHECK_PREFIX = "expert_check_"  # evals written from an expert's note (memory._check_slug)
FIRST_VERSION_NOTE = "What the agent says today"


class DemoError(RuntimeError):
    pass


def mask(value: str) -> str:
    """An ElevenLabs id shown by its last 4 characters only."""
    value = str(value or "")
    return f"…{value[-4:]}" if value else "(none)"


def find_agent(db: Session) -> Optional[Agent]:
    """The demo agent in the first project, as the create command registers it. More than one match is refused."""
    project = db.scalars(select(Project).order_by(Project.id)).first()
    if project is None:
        return None
    found = db.scalars(select(Agent).where(Agent.project_id == project.id, Agent.name == NAME)).all()
    if len(found) > 1:
        raise DemoError(f"{len(found)} agents are named {NAME!r} in project {project.id}; refusing to guess which one to reset.")
    return found[0] if found else None


def elevenlabs_targets(agent: Agent) -> list[tuple[str, str]]:
    """[(environment, ElevenLabs agent id)]: the production agent and, when one exists, its UAT copy."""
    cfg = agent.provider_config or {}
    out = []
    if cfg.get("agent_id"):
        out.append(("production", str(cfg["agent_id"])))
    if (cfg.get("uat") or {}).get("agent_id"):
        out.append(("uat", str(cfg["uat"]["agent_id"])))
    return out


def _stored(uri: str) -> bool:
    """The recording is there: in a store this app reads, or a file on this machine outside it."""
    if recording_store.store_for(uri) is not None:
        return recording_store.exists(uri)
    return bool(uri) and not uri.startswith("gs://") and os.path.exists(uri)


def _own_recording(uri: str) -> bool:
    """A stored recording this app keeps: in the configured bucket and prefix, or in this checkout's recordings
    folder. Local paths are stored absolute, so a copied database can point at another checkout's files; those are
    never removed from here."""
    return recording_store.store_for(uri) is not None and recording_store.exists(uri)


def _expert_checks(agent_id: int):
    return select(Metric.id).where(Metric.agent_id == agent_id, Metric.slug.startswith(EXPERT_CHECK_PREFIX, autoescape=True))


class ResetAgent(TypedDict):
    id: int
    project_id: int
    name: str


class ResetTarget(TypedDict):
    environment: str
    agent_id: str


class ResetIds(TypedDict):
    call_logs: list[int]
    metrics: list[int]
    sme_notes: list[int]


class ResetPlan(TypedDict):
    """What a reset of the demo agent changes (plan_reset): row counts to delete, what is created and kept, the ids involved."""

    agent: ResetAgent
    elevenlabs: list[ResetTarget]
    prompt: str
    delete: dict[str, int]
    create: dict[str, str]
    keep: dict[str, int | list[str]]
    outside_this_agent: dict[str, int]
    ids: ResetIds


def plan_reset(db: Session, agent: Agent) -> ResetPlan:
    """What a reset of this agent would change. Reads only."""
    aid = agent.id
    call_ids = list(db.scalars(select(CallLog.id).where(CallLog.agent_id == aid).order_by(CallLog.id)))
    check_ids = list(db.scalars(_expert_checks(aid).order_by(Metric.id)))
    note_ids = list(db.scalars(select(SmeNote.id).where(SmeNote.agent_id == aid).order_by(SmeNote.id)))
    stored = [p for p in db.scalars(select(CallLog.recording_path).where(CallLog.agent_id == aid)) if p and _stored(p)]
    paths = [p for p in stored if _own_recording(p)]

    def count(model: type[Base], *where: ColumnElement[bool]) -> int:
        return db.scalar(select(func.count()).select_from(model).where(*where)) or 0

    on_calls = CallLog.agent_id == aid
    mine = select(CallLog.id).where(on_calls)
    # rows outside this agent's conversations that hang off one of its expert-check evals; a reset refuses if any exist
    outside = {
        "scores": score_store.count_outside(db, _expert_checks(aid), mine),
        "feedback": count(Feedback, Feedback.metric_id.in_(_expert_checks(aid)), Feedback.call_log_id.is_(None) | Feedback.call_log_id.not_in(mine)),
        "alert_rules": count(AlertRule, AlertRule.metric_id.in_(_expert_checks(aid)), (AlertRule.agent_id.is_(None)) | (AlertRule.agent_id != aid)),
    }
    # project-wide memories (agent_id NULL) that cite one of this agent's notes are not this agent's rows: kept, only reported
    shared_memories = [m.id for m in db.scalars(select(Memory).where(Memory.project_id == agent.project_id, Memory.agent_id.is_(None)))
                       if set(m.note_ids or []) & set(note_ids)]
    return {
        "agent": {"id": aid, "project_id": agent.project_id, "name": agent.name},
        "elevenlabs": [{"environment": env, "agent_id": target} for env, target in elevenlabs_targets(agent)],
        "prompt": PROMPT,
        "delete": {
            "issues": count(Issue, Issue.agent_id == aid),
            "agent_versions": count(AgentVersion, AgentVersion.agent_id == aid),
            "sim_runs": count(SimRun, SimRun.agent_id == aid),
            "call_logs": len(call_ids),
            "scores (on those conversations)": score_store.count_on(db, mine),
            "feedback (on those conversations)": count(Feedback, Feedback.call_log_id.in_(mine)),
            "spans (on those conversations)": count(Span, Span.call_log_id.in_(mine)),
            "recording files": len(paths),
            "sme_notes": count(SmeNote, (SmeNote.agent_id == aid) | SmeNote.call_log_id.in_(mine)),
            "memories": count(Memory, Memory.agent_id == aid),
            "metrics (expert_check_*)": len(check_ids),
            "alert_rules (on those evals)": count(AlertRule, AlertRule.metric_id.in_(_expert_checks(aid))),
        },
        "create": {"agent_versions": "v1: the original prompt, live, manual"},
        "keep": {
            "metrics": count(Metric, Metric.agent_id == aid) - len(check_ids),
            "provider_config keys": sorted((agent.provider_config or {}).keys()),
            "project-wide memories citing its notes": len(shared_memories),
            "recording files outside this checkout's data/": len(stored) - len(paths),
        },
        "outside_this_agent": outside,
        "ids": {"call_logs": call_ids, "metrics": check_ids, "sme_notes": note_ids},
    }


def format_plan(plan: ResetPlan, *, dry_run: bool) -> str:
    a = plan["agent"]
    lines = [f"{'DRY RUN: nothing will be changed. ' if dry_run else ''}Reset of agent {a['id']} ({a['name']}) in project {a['project_id']}", "", "ElevenLabs: write the original prompt to"]
    lines += [f"  {t['environment']:<10} agent {mask(t['agent_id'])}" for t in plan["elevenlabs"]] or ["  (no ElevenLabs agent id on this agent)"]
    first = plan["prompt"][:80]
    lines += [f"  prompt ({len(plan['prompt'])} chars) begins: {first!r}", "", "Delete (this agent only):"]
    lines += [f"  {k:<46} {v}" for k, v in plan["delete"].items()]
    lines += ["", "Create:"] + [f"  {k:<46} {v}" for k, v in plan["create"].items()]
    lines += ["", "Set:", f"  {'agents.description':<46} the original prompt", "", "Keep:"]
    lines += [f"  {k:<46} {', '.join(v) if isinstance(v, list) else v}" for k, v in plan["keep"].items()]
    outside = {k: v for k, v in plan["outside_this_agent"].items() if v}
    if outside:
        lines += ["", f"REFUSED: other agents' rows depend on this agent's expert-check evals: {outside}"]
    return "\n".join(lines)


async def apply_reset(db: Session, agent: Agent, client: ElevenLabsClient) -> ResetPlan:
    """Put the demo agent back to its first state. ElevenLabs is written first; if that fails nothing is deleted here.

    Commits. Recording files are removed only after the rows are gone.
    """
    plan = plan_reset(db, agent)
    if any(plan["outside_this_agent"].values()):
        raise DemoError(f"Other agents' rows depend on this agent's expert-check evals ({plan['outside_this_agent']}); nothing was changed.")

    done: list[str] = []
    for env, target in elevenlabs_targets(agent):
        try:
            await client.set_system_prompt(target, PROMPT)
        except Exception as exc:  # noqa: BLE001 - reported, and the local data is left as it is
            already = f" The prompt was already written to: {', '.join(done)}." if done else ""
            raise DemoError(f"Writing the prompt to the {env} agent {mask(target)} on ElevenLabs failed ({type(exc).__name__}: {exc}). "
                            f"Nothing was deleted locally.{already}") from exc
        done.append(f"{env} {mask(target)}")

    aid = agent.id
    db.execute(delete(Issue).where(Issue.agent_id == aid))
    db.execute(delete(SimRun).where(SimRun.agent_id == aid))
    db.execute(delete(Memory).where(Memory.agent_id == aid))
    db.execute(delete(SmeNote).where(SmeNote.agent_id == aid))
    gone = deletion.remove(db, agent.project_id, db.scalars(select(CallLog.id).where(CallLog.agent_id == aid)).all(), reason="agent")
    db.execute(delete(Metric).where(Metric.agent_id == aid, Metric.slug.startswith(EXPERT_CHECK_PREFIX, autoescape=True)))
    db.execute(delete(AgentVersion).where(AgentVersion.agent_id == aid))
    db.flush()  # the old v1 must be gone before the new one is written (unique agent_id, number)
    db.add(AgentVersion(project_id=agent.project_id, agent_id=aid, number=1, prompt=PROMPT, status=VersionStatus.LIVE, source=VersionSource.MANUAL, note=FIRST_VERSION_NOTE, released_at=None))
    agent.description = PROMPT
    db.commit()
    deletion.clear(gone)
    return plan


def plan_seed(agent: Agent) -> str:
    target = (agent.provider_config or {}).get("agent_id") or ""
    lines = [f"DRY RUN: no call will be placed. Seed: {len(SCENARIOS)} simulated calls to the production agent {mask(target)} (agent {agent.id}), at once:"]
    lines += [f"  - {s['title']}" for s in SCENARIOS]
    return "\n".join(lines)


class SeedResult(TypedDict):
    sim_id: int
    title: str
    status: SimStatus
    call_id: Optional[int]
    failed_metrics: list[str]
    error: str


async def seed(agent_id: int, on_line: Callable[[str], Any] = print) -> list[SeedResult]:
    """Phone the production agent once per scenario, the way POST /agents/{id}/simulate does, all at once.

    Returns one result per call: {sim_id, title, status, call_id, failed_metrics, error}.
    """
    from .services import (
        sim_jobs,  # the app's own call path; imported here so reading a plan does not pull in the app's routes
    )

    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        if agent is None or agent.provider != "elevenlabs" or not (agent.provider_config or {}).get("agent_id"):
            raise DemoError("Simulated calls are available for ElevenLabs agents with an agent id.")
        project = db.get(Project, agent.project_id)
        try:
            stack.require_secret(db, project.id, "elevenlabs", agent.credential_id)
            stack.judge_llm(db, project)
        except stack.MissingCredential as exc:
            raise DemoError(str(exc)) from exc
        sims = [SimRun(project_id=project.id, agent_id=agent.id, environment=SimEnvironment.PRODUCTION, purpose=SimPurpose.MANUAL, scenario=s["scenario"].strip(), script=[], variables={})
                for s in SCENARIOS]
        db.add_all(sims)
        db.flush()
        jobs = [(sim.id, s["title"]) for sim, s in zip(sims, SCENARIOS)]

    sem = asyncio.Semaphore(sim_jobs.PARALLEL)

    async def one(sim_id: int, title: str) -> SeedResult:
        async with sem:
            call_id = await sim_jobs.run_sim(sim_id)
        with session_scope() as db:
            sim = db.get(SimRun, sim_id)
            failed = [name for name, _ in score_store.failures(db, [call_id]).get(call_id, [])] if call_id else []
            result: SeedResult
            status, error = (sim.status, sim.error) if sim is not None else (SimStatus.FAILED, "The agent was deleted during the call")
            result = {"sim_id": sim_id, "title": title, "status": status, "call_id": call_id, "failed_metrics": failed, "error": error}
        if result["status"] != SimStatus.DONE:
            on_line(f"[FAILED] {title}: {result['error'] or result['status']}")
        elif failed:
            on_line(f"[ok]     {title}: conversation {call_id}, fails {', '.join(failed)}")
        else:
            on_line(f"[ok]     {title}: conversation {call_id}, passed every eval (no failure to show for this one)")
        return result

    return list(await asyncio.gather(*(one(sim_id, title) for sim_id, title in jobs)))

