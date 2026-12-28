# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Voice: simulated calls to an agent, the UAT copy a draft is tested on, and the production checks after a release.

A simulated call is a real call. A caller voiced by text-to-speech phones the agent on its own platform,
the platform records it, and the conversation is pulled in and scored like any customer's.

UAT: the customer has one agent and no test environment, so the platform keeps one for them: a copy of the
agent on the same platform, carrying the draft prompt. The conversations that failed are phoned in again
against that copy; only a pass unlocks the release to the production agent.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence, TypedDict

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..services import conversations as conversation_store
from ..services import scores as score_store
from .. import loop_stages, platform_ids, stack
from ..db import get_db, let_go_on_error
from ..declared import DeclaredRoute
from ..deps import Principal, current, owned
from ..models import (
    Agent,
    CallLog,
    SimRun,
    SimRunRow,
)
from ..services.loop_jobs import VersionAnswer, _version_out
from ..enums import CallStatus, SimEnvironment, SimPurpose, VersionStatus
from ..services import jobs, sim_jobs


log = logging.getLogger(__name__)


router = APIRouter(route_class=DeclaredRoute)


class SimCall(TypedDict):
    """The conversation a simulated call produced."""

    id: int
    external_id: str
    success: Optional[bool]
    unscored: int
    status: CallStatus
    duration_s: float
    failed_metrics: list[str]


class SimRunOut(SimRunRow):
    call: Optional[SimCall]  # null until the call has produced its conversation


class Rechecked(TypedDict):
    diagnosed: int
    remaining: int  # failures still waiting for the next press


def _sims_out(db: Session, project_id: int, sims: Sequence[SimRun]) -> list[SimRunOut]:
    ids = [s.call_log_id for s in sims if s.call_log_id]
    # a page of test calls asks again and again while one runs: read them together, without their transcripts
    calls = {c.id: c for c in db.scalars(select(CallLog).options(conversation_store.defer_mirror()).where(CallLog.id.in_(ids)))} if ids else {}
    reasons = score_store.reasons(db, project_id, list(calls.values())) if calls else {}

    def called(call: Optional[CallLog]) -> Optional[SimCall]:
        if call is None:
            return None
        return {"id": call.id, "external_id": call.external_id, "success": call.success, "unscored": call.unscored or 0, "status": call.status,
                "duration_s": call.duration_s, "failed_metrics": reasons.get(call.id, [])}

    return [{**s.as_dict(), "call": called(calls.get(s.call_log_id or 0))} for s in sims]


def _sim_out(db: Session, sim: SimRun) -> SimRunOut:
    return _sims_out(db, sim.project_id, [sim])[0]


def _voice_agent(db: Session, agent_id: int, p: Principal) -> Agent:
    agent = owned(db, Agent, agent_id, p)
    if agent.provider != "elevenlabs" or not (agent.provider_config or {}).get("agent_id"):
        raise HTTPException(422, "Simulated calls are available for ElevenLabs agents.")
    try:
        stack.require_secret(db, p.project_id, "elevenlabs", agent.credential_id)
    except stack.MissingCredential as exc:
        raise HTTPException(422, str(exc)) from exc
    return agent


class SimIn(BaseModel):
    scenario: str = Field(default="", max_length=4000)
    script: list[str] = Field(default_factory=list, max_length=12)
    environment: str = "production"
    variables: dict = Field(default_factory=dict)


@router.post("/agents/{agent_id}/simulate")
async def simulate(agent_id: int, body: SimIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SimRunOut:
    """Phone the agent with a simulated caller. The call appears under Conversations when it ends."""
    platform_ids.require_hosted(owned(db, Agent, agent_id, p), "phone")
    agent = _voice_agent(db, agent_id, p)
    script = [s.strip() for s in body.script if s.strip()]
    if not script:
        if not body.scenario.strip():
            raise HTTPException(422, "Describe who is calling and why, or give the caller's lines.")
        try:
            stack.judge_llm(db, p.project)
        except stack.MissingCredential as exc:
            raise HTTPException(422, f"{exc} The caller is played by the model; without one, give the caller's lines instead.") from exc
    environment = SimEnvironment.UAT if body.environment == SimEnvironment.UAT else SimEnvironment.PRODUCTION
    if environment == SimEnvironment.UAT and not ((agent.provider_config or {}).get("uat") or {}).get("agent_id"):
        raise HTTPException(409, "This agent has no UAT copy yet. Run UAT on a draft first.")
    sim = SimRun(project_id=p.project_id, agent_id=agent.id, environment=environment, purpose=SimPurpose.MANUAL, scenario=body.scenario.strip(), script=script, variables=body.variables or {})
    db.add(sim)
    db.flush()
    jobs.enqueue(db, "run_simulation", lock=f"agent:{agent.id}", sim_id=sim.id)
    db.commit()
    return _sim_out(db, sim)


@router.get("/agents/{agent_id}/simulations")
def simulations(agent_id: int, limit: int = 20, p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[SimRunOut]:
    agent = owned(db, Agent, agent_id, p)
    rows = db.scalars(select(SimRun).where(SimRun.agent_id == agent.id).order_by(SimRun.id.desc()).limit(max(1, min(limit, 100)))).all()
    return _sims_out(db, p.project_id, rows)


@router.get("/simulations/{sim_id}")
def simulation(sim_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SimRunOut:
    return _sim_out(db, owned(db, SimRun, sim_id, p))


@router.post("/agents/{agent_id}/versions/{number}/uat")
async def run_uat(agent_id: int, number: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> VersionAnswer:
    platform_ids.require_hosted(owned(db, Agent, agent_id, p), "run UAT calls for")
    return await sim_jobs.start_uat(agent_id, number, p, db)


@router.post("/agents/{agent_id}/versions/{number}/confirm")
async def confirm(agent_id: int, number: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> VersionAnswer:
    """Send check calls to the production agent after a release, instead of waiting for customers to call.

    They are scored by the same online evals; the issue closes or reopens on what those say. An agent with no
    voice platform is checked by replay instead: simulated conversations on the released prompt, marked as such.
    """

    agent = owned(db, Agent, agent_id, p)
    if sim_jobs._is_voice(agent):
        agent = _voice_agent(db, agent_id, p)
    version = sim_jobs._draft(db, agent, number)
    with let_go_on_error(db):
        db.refresh(version, with_for_update={"key_share": True})  # two presses at once start one run
        if version.status != VersionStatus.LIVE:
            raise HTTPException(409, "Only the version that is live can be checked in production")
        if ((version.test or {}).get("confirm") or {}).get("status") == "running":
            raise HTTPException(409, "Production checks are already running")
        if sim_jobs._is_voice(agent):
            version.test = {**(version.test or {}), "confirm": {"status": "running", "started_at": sim_jobs._now(), "steps": [], "sim_ids": []}}
        else:
            sim_jobs._replay_llm(db, p.project)  # no model configured: say so now, not in the job
            version.test = {**(version.test or {}), "confirm": {"status": "running", "mode": "replay", "started_at": sim_jobs._now(), "steps": [], "call_ids": []}}
        jobs.enqueue(db, "run_confirm", agent_id=agent.id, number=number, count=loop_stages.VERIFY_MIN)
        db.commit()
    return {"version": _version_out(version)}


_rechecking: set[int] = set()  # agents whose waiting failures a request is diagnosing right now


@router.post("/agents/{agent_id}/loop/recheck")
async def recheck(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Rechecked:
    """Diagnose the failing live conversations (check calls included) that released issues are still waiting on: each
    reopens its issue unless diagnosis puts it down to another cause, which becomes its own issue. At most
    RECHECK_LIMIT per request, oldest first; `remaining` says how many are left for the next press."""
    agent_id = owned(db, Agent, agent_id, p).id
    db.close()
    if agent_id in _rechecking:
        raise HTTPException(409, "These failures are already being diagnosed")
    _rechecking.add(agent_id)
    try:
        diagnosed = await loop_stages.recheck(agent_id, limit=loop_stages.RECHECK_LIMIT)
        remaining = await run_in_threadpool(sim_jobs._advance, agent_id)
    finally:
        _rechecking.discard(agent_id)
    return {"diagnosed": diagnosed, "remaining": remaining}
