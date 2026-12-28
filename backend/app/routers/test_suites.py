# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Test suites: personas, test profiles, suites, cases, runs, the builder chat and the chat target's test
."""
from __future__ import annotations

import asyncio
import json
import math
from typing import Annotated, Any, Literal, NotRequired, Optional, TypedDict, TypeVar, Union
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictBool, model_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, current, owned
from ..enums import Channel, SorCategory, TestCaseMode
from ..eval import sandbox
from ..models import Agent, Metric, Suite, SuiteCase, SuiteCaseRow, SuitePersona, SuitePersonaRow, SuiteProfile, SuiteProfileRow, SuiteResultRow, SuiteRow, SuiteRun, SuiteRunRow, VoiceChecks, VoiceTriggers
from ..services import test_suites as service
from ..services import sor_ledger
from ..test_suites import builder
from ..test_suites import target as chat
from ..test_suites.builder import BuilderReply
from ..test_suites.target import ChatTarget

router = APIRouter(route_class=DeclaredRoute)
MOST_SHOWN = 64 * 1024  # of a bot's answer in a Test turn

# "pass" is a Python keyword
RunCounts = TypedDict("RunCounts", {"queued": int, "running": int, "pass": int, "fail": int, "inconclusive": int, "no_verdict": int})


class RunListRow(SuiteRunRow):
    suite_name: str
    agent_name: str
    counts: RunCounts


class ResultRow(SuiteResultRow):
    case_name: str  # as the run's snapshot has it: the case may be gone or changed


class RunDetail(RunListRow):
    snapshot: dict[str, Any]
    results: list[ResultRow]


class SuiteListRow(SuiteRow):
    agent_name: str
    case_count: int
    last_run: Optional[RunListRow]


class CaseRow(SuiteCaseRow):
    voice_triggers: Optional[VoiceTriggers]
    voice_checks: Optional[VoiceChecks]


class SuiteDetail(SuiteListRow):
    cases: list[CaseRow]


class VoiceKeys(TypedDict):
    cartesia: bool
    deepgram: bool


class ChatRequestSent(TypedDict):
    method: str
    url: str
    headers: dict[str, str]  # the key's value is masked
    body: JsonValue


class ChatToolCall(TypedDict):
    name: str
    arguments: NotRequired[JsonValue]
    output: NotRequired[JsonValue]


class ChatTargetCheck(TypedDict):
    ok: bool
    latency_ms: Optional[int]
    reply: str
    error: str
    request: Optional[ChatRequestSent]  # None when it could not be built
    status: Optional[int]
    response_body: JsonValue
    tool_calls: list[ChatToolCall]
    logs: str  # what a Python adapter printed


class ChatTargetIn(ChatTarget):
    """The form's unsaved target, and what to send it."""

    message: Optional[str] = Field(default=None, max_length=8000)  # none: Hello
    variables: Optional[dict[str, Any]] = None


class VoiceConfigIn(BaseModel):
    """An absent field has the default; the voice, the provider's first."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["cartesia", "deepgram", "local_indian"] = "cartesia"
    voice: str = ""
    pace: float = Field(default=1.0, ge=0.7, le=1.3, strict=True)
    noise: Literal["clean", "cafe_20db", "mumbai_traffic_12db"] = "clean"
    phone_line_8khz: StrictBool = True

    @model_validator(mode="after")
    def _voice_of_the_provider(self) -> "VoiceConfigIn":
        allowed = service.VOICES[self.provider]
        if "voice" not in self.model_fields_set:
            self.voice = allowed[0]
        elif self.voice not in allowed:
            raise ValueError(f"the voice of {self.provider} is one of: {', '.join(allowed)}")
        return self


class PersonaIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    behavior: str = ""
    language: str = Field(default="en", min_length=1, max_length=20)
    voice_config: Optional[VoiceConfigIn] = None


class PersonaPatch(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    behavior: Optional[str] = None
    language: Optional[str] = Field(default=None, min_length=1, max_length=20)
    voice_config: Optional[VoiceConfigIn] = None  # null clears it


class ProfileIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    main_agent_variables: dict[str, Any] = {}
    testing_agent_variables: dict[str, Any] = {}


class ProfilePatch(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    main_agent_variables: Optional[dict[str, Any]] = None
    testing_agent_variables: Optional[dict[str, Any]] = None


class SuiteIn(BaseModel):
    agent_id: int
    name: str = Field(min_length=1, max_length=200)
    description: str = ""


class SuitePatch(BaseModel):
    agent_id: Optional[int] = None
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    description: Optional[str] = None


class ScriptLineIn(BaseModel):
    when: str = ""
    say: str = ""
    mode: Literal["fixed", "intent"] = "fixed"


class ScriptTurnIn(ScriptLineIn):
    then: list[ScriptLineIn] = []


class ScriptIn(BaseModel):
    role: str = ""
    first_message: str = ""
    turns: list[ScriptTurnIn] = []


class VoiceTriggersIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    barge_in: StrictBool = False
    dtmf: str = Field(default="", max_length=64, pattern=r"^[0-9*#A-D]*$")
    silence_ms: Optional[int] = Field(default=None, ge=1, le=60000, strict=True)


class VoiceAssertionIn(BaseModel):
    model_config = ConfigDict(extra="allow")  # what else it holds is read by voice_eval.evaluate_voice

    kind: Literal["tool_called", "tool_not_called", "tool_order", "state_equals"]


Limit = Optional[Union[Annotated[int, Field(ge=0, strict=True)], Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)]]]


class VoiceThresholdsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_latency_ms: Limit = None
    max_dead_air_ms: Limit = None
    max_overlaps: Limit = None
    max_unanswered_turns: Limit = None


class VoiceChecksIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assertions: list[VoiceAssertionIn] = Field(default=[], max_length=50)
    thresholds: Optional[VoiceThresholdsIn] = None


class CaseIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    mode: TestCaseMode = TestCaseMode.GOAL
    goal: str = ""
    script: Optional[ScriptIn] = None
    expected_outcome: list[str] = []
    metric_ids: list[int] = []
    persona_id: Optional[int] = None
    profile_id: Optional[int] = None
    language: str = Field(default="en", min_length=1, max_length=20)
    max_turns: int = Field(default=15, ge=1, le=50)
    exit_phrases: list[str] = []
    stop_on_transfer: bool = True
    voice_triggers: Optional[VoiceTriggersIn] = None
    voice_checks: Optional[VoiceChecksIn] = None


class CasePatch(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    mode: Optional[TestCaseMode] = None
    goal: Optional[str] = None
    script: Optional[ScriptIn] = None
    expected_outcome: Optional[list[str]] = None
    metric_ids: Optional[list[int]] = None
    persona_id: Optional[int] = None  # null clears it
    profile_id: Optional[int] = None  # null clears it
    language: Optional[str] = Field(default=None, min_length=1, max_length=20)
    max_turns: Optional[int] = Field(default=None, ge=1, le=50)
    exit_phrases: Optional[list[str]] = None
    stop_on_transfer: Optional[bool] = None
    position: Optional[int] = Field(default=None, ge=0, le=1_000_000)
    voice_triggers: Optional[VoiceTriggersIn] = None  # null clears it
    voice_checks: Optional[VoiceChecksIn] = None  # null clears it


class RunIn(BaseModel):
    case_ids: Optional[list[int]] = None
    persona_ids: Optional[list[int]] = None  # none: each case's own
    profile_ids: Optional[list[int]] = None
    persona_id: Optional[int] = None  # a list of one
    profile_id: Optional[int] = None
    repeats: int = Field(default=1, ge=1, le=5)
    channel: Channel = Channel.CHAT
    offline_voice: StrictBool = False

    @model_validator(mode="after")
    def _offline_is_voice(self) -> "RunIn":
        if self.offline_voice and self.channel != Channel.VOICE:
            raise ValueError("offline_voice is for a voice run")
        return self


class BuilderMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class BuilderIn(BaseModel):
    agent_id: int
    suite_id: Optional[int] = None
    messages: list[BuilderMessage] = Field(min_length=1, max_length=40)


def _case_values(body: CaseIn | CasePatch, exclude_unset: bool = False) -> dict[str, Any]:
    values = body.model_dump(exclude_unset=exclude_unset, exclude=set(service.VOICE_FIELDS))
    for field in ("expected_outcome", "exit_phrases"):
        if values.get(field) is not None:
            values[field] = [line.strip() for line in values[field] if line.strip()]
    if "script" in values and (values["script"] is not None or not exclude_unset):
        values["script"] = values["script"] or ScriptIn().model_dump()
    return values


def _voice_values(body: CaseIn | CasePatch) -> dict[str, Any]:
    """The voice fields that were sent, as they are stored: voice_checks keeps only what it was given."""
    out: dict[str, Any] = {}
    if "voice_triggers" in body.model_fields_set:
        out["voice_triggers"] = body.voice_triggers.model_dump() if body.voice_triggers else None
    if "voice_checks" in body.model_fields_set:
        out["voice_checks"] = body.voice_checks.model_dump(exclude_unset=True) if body.voice_checks else None
    return out


def _own_ids(db: Session, p: Principal, case: SuiteCase) -> None:
    """Every row a case names belongs to this project; a metric deleted since it was chosen leaves the case."""
    if case.persona_id is not None:
        owned(db, SuitePersona, case.persona_id, p)
    if case.profile_id is not None:
        owned(db, SuiteProfile, case.profile_id, p)
    for metric_id in case.metric_ids:
        owned(db, Metric, metric_id, p)
    case.metric_ids = service.in_use(db, case.metric_ids)


@router.get("/test-personas")
def list_personas(p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[SuitePersonaRow]:
    return [row.as_dict() for row in service.personas(db, p)]


@router.post("/test-personas")
def create_persona(body: PersonaIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SuitePersonaRow:
    if not body.name.strip():
        raise HTTPException(422, "name is required")
    persona = SuitePersona(project_id=p.project_id, name=body.name.strip(), behavior=body.behavior, language=body.language,
                           voice_config=body.voice_config.model_dump() if body.voice_config else None)
    return service.save(db, persona, "persona").as_dict()


@router.patch("/test-personas/{persona_id}")
def update_persona(persona_id: int, body: PersonaPatch, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SuitePersonaRow:
    persona = owned(db, SuitePersona, persona_id, p)
    for field, value in body.model_dump(exclude_unset=True, exclude_none=True, exclude={"voice_config"}).items():
        setattr(persona, field, value)
    if "voice_config" in body.model_fields_set:
        persona.voice_config = body.voice_config.model_dump() if body.voice_config else None
    if not persona.name.strip():
        raise HTTPException(422, "name is required")
    return service.save(db, persona, "persona").as_dict()


@router.delete("/test-personas/{persona_id}")
def delete_persona(persona_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    db.delete(owned(db, SuitePersona, persona_id, p))
    db.commit()
    return {"ok": True}


@router.post("/test-personas/{persona_id}/fork")
def fork_persona(persona_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SuitePersonaRow:
    of = owned(db, SuitePersona, persona_id, p)
    copy = SuitePersona(project_id=p.project_id, name=service.copy_name(db, p.project_id, of.name), behavior=of.behavior, language=of.language,
                        voice_config=of.voice_config)
    return service.save(db, copy, "persona").as_dict()


@router.get("/test-profiles")
def list_profiles(p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[SuiteProfileRow]:
    rows = db.scalars(select(SuiteProfile).where(SuiteProfile.project_id == p.project_id).order_by(SuiteProfile.id))
    return [row.as_dict() for row in rows]


@router.post("/test-profiles")
def create_profile(body: ProfileIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SuiteProfileRow:
    if not body.name.strip():
        raise HTTPException(422, "name is required")
    profile = SuiteProfile(project_id=p.project_id, name=body.name.strip(),
                           main_agent_variables=service.variables(body.main_agent_variables, "main_agent_variables"),
                           testing_agent_variables=service.variables(body.testing_agent_variables, "testing_agent_variables"))
    return service.save(db, profile, "test profile").as_dict()


@router.patch("/test-profiles/{profile_id}")
def update_profile(profile_id: int, body: ProfilePatch, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SuiteProfileRow:
    profile = owned(db, SuiteProfile, profile_id, p)
    if body.name is not None:
        if not body.name.strip():
            raise HTTPException(422, "name is required")
        profile.name = body.name.strip()
    if body.main_agent_variables is not None:
        profile.main_agent_variables = service.variables(body.main_agent_variables, "main_agent_variables")
    if body.testing_agent_variables is not None:
        profile.testing_agent_variables = service.variables(body.testing_agent_variables, "testing_agent_variables")
    return service.save(db, profile, "test profile").as_dict()


@router.delete("/test-profiles/{profile_id}")
def delete_profile(profile_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    db.delete(owned(db, SuiteProfile, profile_id, p))
    db.commit()
    return {"ok": True}


@router.get("/test-suites")
def list_suites(agent_id: Optional[int] = None, p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[SuiteListRow]:
    q = select(Suite).where(Suite.project_id == p.project_id).order_by(Suite.id.desc())
    if agent_id is not None:
        q = q.where(Suite.agent_id == agent_id)
    return service.suite_rows(db, db.scalars(q).all())


@router.post("/test-suites")
def create_suite(body: SuiteIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SuiteListRow:
    owned(db, Agent, body.agent_id, p)
    if not body.name.strip():
        raise HTTPException(422, "name is required")
    suite = Suite(project_id=p.project_id, agent_id=body.agent_id, name=body.name.strip(), description=body.description)
    def audit() -> None:
        sor_ledger.record(db, p, action="test_suite.create", category=SorCategory.EVALUATION, entity_type="test_suite",
                          entity_id=suite.id, entity_name=suite.name, summary=f"Created test suite '{suite.name}'",
                          after={"name": suite.name, "description": suite.description, "agent_id": suite.agent_id})

    return service.suite_rows(db, [service.save(db, suite, "suite", audit)])[0]


@router.post("/test-suites/builder/chat")
async def builder_chat(body: BuilderIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> BuilderReply:
    """A draft of profiles and cases for the person to review. Nothing is stored."""
    agent = owned(db, Agent, body.agent_id, p)
    suite = owned(db, Suite, body.suite_id, p) if body.suite_id is not None else None
    return await builder.chat(db, p.project, agent, suite, [{"role": m.role, "content": m.content} for m in body.messages])


@router.get("/test-suites/{suite_id}")
def get_suite(suite_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SuiteDetail:
    suite = owned(db, Suite, suite_id, p)
    return service.suite_detail(db, suite)


@router.patch("/test-suites/{suite_id}")
def update_suite(suite_id: int, body: SuitePatch, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SuiteListRow:
    suite = owned(db, Suite, suite_id, p)
    if body.agent_id is not None:
        owned(db, Agent, body.agent_id, p)
    for field, value in body.model_dump(exclude_unset=True, exclude_none=True).items():
        setattr(suite, field, value)
    if not suite.name.strip():
        raise HTTPException(422, "name is required")
    return service.suite_rows(db, [service.save(db, suite, "suite")])[0]


@router.delete("/test-suites/{suite_id}")
def delete_suite(suite_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    db.delete(owned(db, Suite, suite_id, p))
    db.commit()
    return {"ok": True}


@router.post("/test-suites/{suite_id}/cases")
def create_case(suite_id: int, body: CaseIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> CaseRow:
    suite = owned(db, Suite, suite_id, p)
    last = db.scalar(select(func.max(SuiteCase.position)).where(SuiteCase.suite_id == suite.id))
    case = SuiteCase(project_id=p.project_id, suite_id=suite.id, position=0 if last is None else last + 1)
    for field, value in _case_values(body).items():
        setattr(case, field, value)
    case.script = service.join_script(case.script, _voice_values(body))
    _own_ids(db, p, case)
    service.check_case(case)
    db.add(case)
    db.commit()
    return service.case_row(case)


@router.patch("/test-cases/{case_id}")
def update_case(case_id: int, body: CasePatch, p: Principal = Depends(current), db: Session = Depends(get_db)) -> CaseRow:
    case = owned(db, SuiteCase, case_id, p)
    script, voice = service.split_script(case.script)
    given = {k: v for k, v in _case_values(body, exclude_unset=True).items() if v is not None or k in ("persona_id", "profile_id")}
    for field, value in given.items():
        setattr(case, field, value)
    case.script = service.join_script(given.get("script") or script, {**voice, **_voice_values(body)})
    _own_ids(db, p, case)
    service.check_case(case)
    db.commit()
    return service.case_row(case)


@router.delete("/test-cases/{case_id}")
def delete_case(case_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    db.delete(owned(db, SuiteCase, case_id, p))
    db.commit()
    return {"ok": True}


@router.get("/test-voice-keys")
def voice_keys(p: Principal = Depends(current), db: Session = Depends(get_db)) -> VoiceKeys:
    """Whether this project has each speech key a voice run can need."""
    have = service.speech_keys(db, p.project_id)
    return {"cartesia": have["cartesia"], "deepgram": have["deepgram"]}


_Chosen = TypeVar("_Chosen", SuitePersona, SuiteProfile)


def _chosen(db: Session, p: Principal, model: type[_Chosen], one: Optional[int], many: Optional[list[int]], field: str) -> list[_Chosen]:
    if one is not None and many:
        raise HTTPException(422, f"Send {field} or {field}s, not both")
    ids = many or ([] if one is None else [one])
    return [owned(db, model, i, p) for i in dict.fromkeys(ids)]


@router.post("/test-suites/{suite_id}/runs")
def start_run(suite_id: int, body: RunIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> RunListRow:
    suite = owned(db, Suite, suite_id, p)
    cases = service.cases_of(db, suite.id)
    if body.case_ids is not None:
        wanted = {owned(db, SuiteCase, i, p).id for i in body.case_ids}
        cases = [c for c in cases if c.id in wanted]
        if len(cases) != len(wanted):
            raise HTTPException(422, "Those cases are not all in this suite")
    personas = _chosen(db, p, SuitePersona, body.persona_id, body.persona_ids, "persona_id")
    profiles = _chosen(db, p, SuiteProfile, body.profile_id, body.profile_ids, "profile_id")
    try:
        run = service.launch(db, p.project, suite, cases, personas=personas, profiles=profiles, repeats=body.repeats,
                             channel=body.channel, offline_voice=body.offline_voice,
                             before_commit=lambda run_id: sor_ledger.record(
                                 db, p, action="test_suite.run", category=SorCategory.EVALUATION, entity_type="test_run", entity_id=run_id,
                                 entity_name=suite.name, summary=f"Started a run of test suite '{suite.name}'",
                                 after={"suite_id": suite.id, "cases": len(cases), "repeats": body.repeats}))
    except service.LaunchRefused as exc:
        raise HTTPException(422, exc.detail) from None
    return service.run_rows(db, [run])[0]


@router.get("/test-runs")
def list_runs(suite_id: Optional[int] = None, agent_id: Optional[int] = None, limit: int = Query(default=50, ge=1, le=200),
              p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[RunListRow]:
    q = select(SuiteRun).where(SuiteRun.project_id == p.project_id).order_by(SuiteRun.id.desc()).limit(limit)
    if suite_id is not None:
        q = q.where(SuiteRun.suite_id == suite_id)
    if agent_id is not None:
        q = q.where(SuiteRun.agent_id == agent_id)
    return service.run_rows(db, db.scalars(q).all())


@router.get("/test-runs/{run_id}")
def get_run(run_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> RunDetail:
    return service.run_detail(db, owned(db, SuiteRun, run_id, p))


def _deep(value: Any, left: int = 100) -> bool:
    if not isinstance(value, (dict, list)):
        return False
    return left == 0 or any(_deep(v, left - 1) for v in (value.values() if isinstance(value, dict) else value))


def _clean(value: Any, left: int = 100) -> Any:
    """What cannot be sent on as JSON (half an emoji, NaN, a value nested too deep) as text that can."""
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (dict, list)) and not left:
        return "(nested too deep to show)"
    if isinstance(value, dict):
        return {_clean(k): _clean(v, left - 1) for k, v in value.items()}
    return [_clean(v, left - 1) for v in value] if isinstance(value, list) else value


def _shown(body: Any) -> Any:
    """The bot's answer as it is, or as cut text when it is long or could not be sent on as JSON (NaN, nested too deep)."""
    if isinstance(body, str):
        text = body
    else:
        try:
            text = json.dumps(body, ensure_ascii=False, allow_nan=False)
        except ValueError:
            return json.dumps(body, ensure_ascii=False)[:MOST_SHOWN]
    data = text.encode("utf-8", "replace")
    return body if len(data) <= MOST_SHOWN and not _deep(body) else data[:MOST_SHOWN].decode("utf-8", "ignore")


def _checked(seen: Optional[chat.Seen], *, reply: str = "", tool_calls: Optional[list[Any]] = None, error: str = "") -> ChatTargetCheck:
    seen = seen or chat.Seen()
    return _clean({"ok": not error, "latency_ms": seen.latency_ms, "reply": reply, "error": error, "request": seen.request,
                   "status": seen.status, "response_body": _shown(seen.body), "tool_calls": tool_calls or [], "logs": seen.logs}, 110)


@router.post("/agents/{agent_id}/chat-target/test")
async def test_chat_target(agent_id: int, body: ChatTargetIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> ChatTargetCheck:
    """One message to the bot with the form's unsaved values."""
    owned(db, Agent, agent_id, p)
    variables = service.variables(body.variables or {}, "variables")
    target = await asyncio.to_thread(chat.check, db, p.project_id, body)  # it looks the name up
    project_id = p.project_id
    sandbox.TENANT.set(str(project_id))
    try:
        secret = chat.secret_of(db, project_id, target)
        db.close()  # not held while the bot answers
        reply = await chat.send(target, secret, f"connection-test-{uuid4().hex}", "Hello" if body.message is None else body.message, variables)
    except chat.TargetError as exc:
        return _checked(exc.seen, error=str(exc))
    return _checked(reply.seen, reply=reply.content, tool_calls=reply.tool_calls)
