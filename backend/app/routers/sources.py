# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Pull sources: the connectors on this server, the sources a project set up with them, and their runs (contract §7.5,
docs/backend/app/pull.md). Connector code is never imported here; services.pull asks a subprocess. Admins only."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal, Optional, TypedDict, cast

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..connectors.base import RejectionReason
from ..db import get_db
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, current, owned
from ..enums import SorCategory, SourceRunStartedBy, SourceRunStatus
from ..evalcore.schema import Capability, Environment, ExternalIdSource
from ..models import Agent, Credential, Source, SourceRun, utcnow
from ..permissions import KEY_REFUSED
from ..services import jobs, pull
from ..services import sor_ledger
from .auth import add_connector_credential, connector_key_taken

router = APIRouter(route_class=DeclaredRoute)

DEFAULT_LOOKBACK = timedelta(hours=24)
# far from datetime's limits, so a cursor still converts between time zones
FIRST_START, LAST_START = datetime(1970, 1, 1, tzinfo=timezone.utc), datetime(2100, 1, 1, tzinfo=timezone.utc)
RowId = Annotated[int, Field(ge=1, le=2**31 - 1)]  # the id columns are 32-bit
MaxPerRun = Annotated[int, Field(ge=1, le=2000)]


class Connector(TypedDict):
    name: str
    display_name: str  # what a person picks; never blank
    custom: bool  # false for what HypRel ships
    description: str
    file: str
    config_schema: dict[str, Any]
    secret_names: list[str]
    secret_labels: dict[str, str]  # every secret name has a label
    error: str  # why it cannot be picked; "" when it can


class RejectionRow(TypedDict):
    ref: str
    reason_code: RejectionReason
    detail: str


class IntakeReportRow(TypedDict):
    accepted: int
    updated: int
    skipped: int
    rejected: list[RejectionRow]
    warnings: list[str]
    unread_fields: list[str]
    missing_capabilities: list[Capability]


class ConversationRow(TypedDict):
    """An evalcore `Conversation` as JSON."""

    schema_version: int
    id: Optional[int]
    source_type: str
    external_id: str
    external_id_source: ExternalIdSource
    channel: Literal["voice", "chat"]
    environment: Environment
    agent_id: Optional[int]
    agent_version: Optional[str]
    started_at: Optional[str]
    ended_at: Optional[str]
    end_reason: Optional[str]
    recording_url: str
    customer_number: str
    tags: list[str]
    dynamic_variables: dict[str, Any]
    latency: dict[str, Any]
    metadata: dict[str, Any]
    steps: list[Annotated[dict[str, Any], "one of evalcore's step kinds, told apart by `kind`"]]
    capabilities: list[Capability]


class DryRunPreview(TypedDict):
    last_cutoff: str
    cutoff: str
    report: IntakeReportRow
    conversations: list[ConversationRow]


class SourceRunRow(TypedDict):
    id: int
    started_by: SourceRunStartedBy
    status: SourceRunStatus
    last_cutoff: str
    cutoff: str
    accepted: int
    updated: int
    skipped: int
    rejected: int
    rejections: list[RejectionRow]
    warnings: list[str]
    error: str
    started_at: str
    duration_ms: int


class SourceRow(TypedDict):
    id: int
    name: str
    connector: str
    agent_id: Optional[int]
    credential_id: Optional[int]
    config: dict[str, Any]
    poll_interval_minutes: int
    quiet_window_minutes: int
    enabled: bool
    evaluate: bool
    max_conversations_per_run: int
    created_at: str
    last_cutoff: str
    latest_run: Optional[SourceRunRow]


class NewCredential(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    secret: dict[str, str]  # secret name to value; a refusal never quotes it


class SourceIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    connector: str = Field(min_length=1, max_length=30)
    agent_id: Optional[RowId] = None
    credential_id: Optional[RowId] = None
    new_credential: Optional[NewCredential] = None  # a key saved together with the source, instead of `credential_id`
    config: dict[str, Any] = Field(default_factory=dict)
    poll_interval_minutes: int = Field(default=120, ge=5, le=10080)
    quiet_window_minutes: int = Field(default=20, ge=1, le=10080)
    evaluate: bool = True
    max_conversations_per_run: MaxPerRun = pull.MAX_PER_RUN
    start_at: Optional[AwareDatetime] = Field(default=None, ge=FIRST_START, le=LAST_START)

    @model_validator(mode="after")
    def _one_key(self) -> "SourceIn":
        if self.credential_id is not None and self.new_credential is not None:
            raise ValueError("send credential_id or new_credential, not both")
        return self


class SourcePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")  # `connector` and `start_at` cannot change

    name: str = Field(default="", min_length=1, max_length=200)
    agent_id: Optional[RowId] = None
    credential_id: Optional[RowId] = None
    config: dict[str, Any] = Field(default_factory=dict)
    poll_interval_minutes: int = Field(default=120, ge=5, le=10080)
    quiet_window_minutes: int = Field(default=20, ge=1, le=10080)
    evaluate: bool = True
    max_conversations_per_run: MaxPerRun = pull.MAX_PER_RUN
    enabled: bool = False


def _iso(at: datetime) -> str:
    return (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).isoformat()


def _run_row(run: SourceRun) -> SourceRunRow:
    return SourceRunRow(id=run.id, started_by=run.started_by, status=run.status, last_cutoff=_iso(run.last_cutoff), cutoff=_iso(run.cutoff),
                        accepted=run.accepted, updated=run.updated, skipped=run.skipped, rejected=run.rejected,
                        rejections=run.rejections, warnings=run.warnings, error=run.error,
                        started_at=_iso(run.started_at), duration_ms=run.duration_ms)


def _source_row(source: Source, latest: Optional[SourceRun]) -> SourceRow:
    return SourceRow(id=source.id, name=source.name, connector=source.connector, agent_id=source.agent_id,
                     credential_id=source.credential_id, config=source.config or {}, poll_interval_minutes=source.poll_interval_minutes,
                     quiet_window_minutes=source.quiet_window_minutes, enabled=source.enabled, evaluate=source.evaluate,
                     max_conversations_per_run=pull.max_per_run(source), created_at=_iso(source.created_at), last_cutoff=source.cursor["last_cutoff"],
                     latest_run=_run_row(latest) if latest else None)


def _latest(db: Session, ids: list[int]) -> dict[int, SourceRun]:
    rows = db.scalars(select(SourceRun).where(SourceRun.source_id.in_(ids)).ext(postgresql.distinct_on(SourceRun.source_id))
                      .order_by(SourceRun.source_id, SourceRun.started_at.desc(), SourceRun.id.desc()))
    return {run.source_id: run for run in rows}


def _check(db: Session, p: Principal, connector: str, config: dict[str, Any], credential_id: Optional[int]) -> None:
    """422 unless the connector can be used, `config` fits it, and the credential holds every key it needs."""
    try:  # NaN, Infinity or a lone surrogate would be stored, and then no answer could carry the source
        json.dumps(config, allow_nan=False, ensure_ascii=False).encode()
    except ValueError:
        raise HTTPException(422, "config: numbers must be finite and text must be valid") from None
    credential = None
    if credential_id is not None:
        credential = db.get(Credential, credential_id)
        if credential is None or credential.project_id != p.project_id or credential.provider != "connector":
            raise HTTPException(422, "credential_id: pick one of this project's connector credentials")
    probe = Source(project_id=p.project_id, credential_id=credential_id)
    try:
        held = set(pull.secrets_of(db, probe)) if credential else set()
    except Exception:  # noqa: BLE001 - the error may quote the secret
        raise HTTPException(422, "credential_id: this credential cannot be read; save it again") from None
    db.commit()  # no transaction stays open while the connector loads
    if missing := sorted(set(pull.check_config(connector, config)) - held):
        raise HTTPException(422, f"credential_id: the credential needs the keys {', '.join(missing)}")


def _plain_text(label: str, text: str) -> None:
    """422 for text Postgres cannot keep: a null character, or a lone surrogate that is not UTF-8."""
    try:
        text.encode()
    except UnicodeEncodeError:
        raise HTTPException(422, f"{label}: not valid text") from None
    if "\x00" in text:
        raise HTTPException(422, f"{label}: not valid text")


def _refuse_taken(db: Session, p: Principal, name: str, source_id: Optional[int] = None) -> None:
    query = select(Source.id).where(Source.project_id == p.project_id, Source.name == name, Source.id != (source_id or 0))
    if db.scalar(query) is not None:
        raise HTTPException(409, "A source of this name exists already")


def _record_source(db: Session, p: Principal, verb: str, source_id: int, name: str, *, before: Any = None, after: Any = None) -> None:
    sor_ledger.record(db, p, action=f"source.{verb}", category=SorCategory.INGESTION, entity_type="source", entity_id=source_id,
                      entity_name=name, summary=f"{'Started a run of' if verb == 'run' else verb.capitalize() + 'd'} data source '{name}'",
                      before=before, after=after)


def _save(db: Session, p: Principal, name: str, credential_id: Optional[int], agent_id: Optional[int] = None, key_name: Optional[str] = None,
          source_id: int = 0, *, source: Source, before: Optional[dict[str, Any]] = None) -> None:
    """Commit with the ledger's entry; when a unique name or a key lost a race, say which."""
    try:
        db.flush()
        after = _source_row(source, None)
        _record_source(db, p, "update" if before else "create", source.id, source.name, before=before,
                       after={k: v for k, v in after.items() if k != "latest_run"})
        db.commit()
    except IntegrityError:
        db.rollback()
        if key_name is not None and db.scalar(select(Credential.id).where(Credential.project_id == p.project_id, Credential.provider == "connector", Credential.name == key_name)):
            raise connector_key_taken(key_name) from None
        if db.scalar(select(Source.id).where(Source.project_id == p.project_id, Source.name == name, Source.id != source_id)):
            raise HTTPException(409, "A source of this name exists already") from None
        if credential_id is not None and db.get(Credential, credential_id) is None:  # deleted between the check and the save
            raise HTTPException(422, "credential_id: that credential was deleted; pick another") from None
        if agent_id is not None and db.get(Agent, agent_id) is None:
            raise HTTPException(404, f"Agent {agent_id} not found") from None
        raise


def _wrong_secret_names(connector: str, config: dict[str, Any], given: dict[str, str]) -> None:
    """422 naming the secret names the connector needs. The names sent that it does not use are counted, never quoted: one of
    them may be the secret itself, pasted into the wrong box."""
    needed = set(pull.check_config(connector, config))
    missing, extra = sorted(needed - set(given)), len(set(given) - needed)
    if missing or extra:
        uses = f"{connector} uses only {', '.join(sorted(needed))}" if needed else f"{connector} uses no secrets"
        said = ([f"missing {', '.join(missing)}"] if missing else []) + ([f"{uses}, and {extra} other {'name was' if extra == 1 else 'names were'} sent"] if extra else [])
        raise HTTPException(422, f"new_credential.secret: {'; '.join(said)}")


@router.get("/connectors")
def list_connectors(p: Principal = Depends(current)) -> list[Connector]:
    return [Connector(**c) for c in pull.list_connectors()]


@router.get("/sources")
def list_sources(agent_id: Optional[RowId] = None, p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[SourceRow]:
    query = select(Source).where(Source.project_id == p.project_id).order_by(Source.id)
    if agent_id is not None:
        query = query.where(Source.agent_id == owned(db, Agent, agent_id, p).id)
    sources = list(db.scalars(query))
    latest = _latest(db, [s.id for s in sources])
    return [_source_row(s, latest.get(s.id)) for s in sources]


@router.post("/sources", status_code=201)
def create_source(body: SourceIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SourceRow:
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "name: must not be empty")
    _plain_text("name", name)
    if body.new_credential is not None:
        if p.api_key is not None:  # the same refusal as POST /credentials: no API key makes a key
            raise HTTPException(403, KEY_REFUSED)
        _plain_text("new_credential.name", body.new_credential.name)
    _refuse_taken(db, p, name)
    if body.agent_id is not None:
        owned(db, Agent, body.agent_id, p)
    key = body.new_credential
    key_name = key.name.strip() if key else None
    if key and not key_name:
        raise HTTPException(422, "new_credential.name: must not be empty")
    if key:
        try:
            json.dumps(body.config, allow_nan=False, ensure_ascii=False).encode()
        except ValueError:
            raise HTTPException(422, "config: numbers must be finite and text must be valid") from None
        db.commit()  # no transaction stays open while the connector loads
        _wrong_secret_names(body.connector, body.config, key.secret)
    else:
        _check(db, p, body.connector, body.config, body.credential_id)
    start = body.start_at or utcnow() - DEFAULT_LOOKBACK
    source = Source(project_id=p.project_id, name=name, connector=body.connector, agent_id=body.agent_id, credential_id=body.credential_id,
                    config=body.config, poll_interval_minutes=body.poll_interval_minutes, quiet_window_minutes=body.quiet_window_minutes,
                    evaluate=body.evaluate, enabled=False,
                    cursor={"last_cutoff": _iso(start), "max_conversations_per_run": body.max_conversations_per_run})
    if key and key_name:  # the key and the source are saved together, or neither is
        saved = add_connector_credential(db, p.project_id, key_name, key.secret)
        try:
            db.flush()
        except IntegrityError:  # the same key name, taken a moment ago
            db.rollback()
            raise connector_key_taken(key_name) from None
        source.credential_id = saved.id
    db.add(source)
    _save(db, p, name, body.credential_id, body.agent_id, key_name, source=source)
    return _source_row(source, None)


@router.patch("/sources/{source_id}")
def update_source(source_id: int, body: SourcePatch, p: Principal = Depends(current), db: Session = Depends(get_db)) -> SourceRow:
    source = owned(db, Source, source_id, p)
    before = {k: v for k, v in _source_row(source, None).items() if k != "latest_run"}
    changes = body.model_dump(exclude_unset=True)
    if "name" in changes:
        changes["name"] = changes["name"].strip()
        if not changes["name"]:
            raise HTTPException(422, "name: must not be empty")
        _plain_text("name", changes["name"])
        _refuse_taken(db, p, changes["name"], source.id)
    if changes.get("agent_id") is not None:
        owned(db, Agent, changes["agent_id"], p)
    if "config" in changes or "credential_id" in changes:  # turning a broken connector's source off must still work
        _check(db, p, source.connector, changes.get("config", source.config or {}), changes.get("credential_id", source.credential_id))
        source = owned(db, Source, source_id, p)
    if "max_conversations_per_run" in changes:  # a finishing run writes `cursor` too: lock the row, then merge
        db.refresh(source, with_for_update={"key_share": True})
        source.cursor = {**source.cursor, "max_conversations_per_run": changes.pop("max_conversations_per_run")}
    for key, value in changes.items():
        setattr(source, key, value)
    _save(db, p, source.name, source.credential_id, source.agent_id, source_id=source.id, source=source, before=before)
    return _source_row(source, _latest(db, [source.id]).get(source.id))


@router.delete("/sources/{source_id}")
def delete_source(source_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    source = owned(db, Source, source_id, p)
    gone, name = {k: v for k, v in _source_row(source, None).items() if k != "latest_run"}, source.name
    db.delete(source)  # its runs go with it; its conversations stay
    _record_source(db, p, "delete", source_id, name, before=gone)
    db.commit()
    return {"ok": True}


@router.post("/sources/{source_id}/dry-run")
def dry_run(source_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> DryRunPreview:
    made = pull.dry_run_source(db, owned(db, Source, source_id, p))
    return DryRunPreview(last_cutoff=_iso(made["last_cutoff"]), cutoff=_iso(made["cutoff"]),
                         report=cast(IntakeReportRow, made["report"].model_dump(mode="json")), conversations=[cast(ConversationRow, c.model_dump(mode="json")) for c in made["conversations"]])


@router.post("/sources/{source_id}/run", status_code=202)
def run_source(source_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Ok:
    source = owned(db, Source, source_id, p)
    if not jobs.enqueue(db, "pull_source", source_id=source.id, started_by=SourceRunStartedBy.MANUAL.value):
        raise HTTPException(409, "A run of this source is already waiting")
    _record_source(db, p, "run", source.id, source.name)
    db.commit()
    return {"ok": True}


@router.get("/sources/{source_id}/runs")
def list_runs(source_id: int, limit: int = Query(50, ge=1, le=200), p: Principal = Depends(current),
              db: Session = Depends(get_db)) -> list[SourceRunRow]:
    owned(db, Source, source_id, p)
    rows = db.scalars(select(SourceRun).where(SourceRun.source_id == source_id)
                      .order_by(SourceRun.started_at.desc(), SourceRun.id.desc()).limit(limit))
    return [_run_row(r) for r in rows]
