# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A project's PII masking policy: read it, save it, and try a draft on a sample (backend/app/intake_mask.py).

Which detectors run is the deployment's choice (PIIMASK_CONFIG): nothing here can set them. Validation errors on these
routes never echo the input (main.bad_path_id)."""
from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal, TypedDict

from fastapi import APIRouter, Depends, HTTPException
from piimask.config import ConfigError
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictBool, StrictInt, StringConstraints
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from .. import intake_mask
from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current
from ..enums import SorCategory
from ..models import PiiPolicy, utcnow
from ..services import sor_ledger

router = APIRouter(route_class=DeclaredRoute)

MAX_SAMPLE_BYTES = 100_000
MAX_RULES = 50

TypeName = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9_]{1,31}$")]
HintKey = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]{1,64}$")]
Name = Annotated[str, StringConstraints(min_length=1, max_length=100)]
Short = Annotated[str, StringConstraints(min_length=1, max_length=500)]
Confidence = Annotated[float, Field(ge=0, le=1)]
Action = Literal["mask", "keep"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PiiTypeAction(_Strict):
    action: Action
    min_confidence: Confidence | None = None


class PiiCustomPattern(_Strict):
    name: Name
    type: TypeName
    pattern: Short
    confidence: Confidence | None = None
    flags: Annotated[str, StringConstraints(max_length=8)] | None = None


class PiiContextRule(_Strict):
    name: Name
    type: TypeName
    cues: Annotated[list[Short], Field(min_length=1, max_length=50)]
    value_shape: Literal["digits", "alphanumeric", "custom"]
    pattern: Short | None = None
    max_gap_chars: Annotated[StrictInt, Field(ge=0, le=1000)] | None = None
    confidence: Confidence | None = None


class PiiAllow(_Strict):
    terms: Annotated[list[Short], Field(max_length=1000)] | None = None
    use_default_orgs: StrictBool | None = None


class PiiPolicyIn(_Strict):
    preset: Literal["default", "keep_context", "ids_and_contacts"] | None = None
    types: Annotated[dict[TypeName, Action | PiiTypeAction], Field(max_length=200)] | None = None
    custom_patterns: Annotated[list[PiiCustomPattern], Field(max_length=MAX_RULES)] | None = None
    context_rules: Annotated[list[PiiContextRule], Field(max_length=MAX_RULES)] | None = None
    allowlist: PiiAllow | None = None
    key_hints: Annotated[dict[HintKey, TypeName], Field(max_length=200)] | None = None

    def knobs(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class PiiPreviewIn(_Strict):
    policy: PiiPolicyIn
    sample: str | list[Any] | dict[str, Any]


# the words a validation error's `loc` may repeat: field names and pydantic's own branch names, never a client's key
_LOC_WORDS = frozenset({"body", "query", "path", "header", "[key]", "str", "list[any]", "dict[str,any]", "literal['mask','keep']", "PiiTypeAction"}
                       | {name for model in (PiiTypeAction, PiiCustomPattern, PiiContextRule, PiiAllow, PiiPolicyIn, PiiPreviewIn)
                          for name in model.model_fields})


def safe_loc(loc: tuple[int | str, ...]) -> list[int | str]:
    return [part if isinstance(part, int) or part in _LOC_WORDS else "<key>" for part in loc]


class PiiTypeRow(TypedDict):
    name: str
    group: str
    description: str
    action: str


class PiiPresetRow(TypedDict):
    id: str
    types: dict[str, str]


class PiiPolicyView(TypedDict):
    version: int
    policy: dict[str, Any]
    types: list[PiiTypeRow]
    presets: list[PiiPresetRow]
    model: str


class PiiFound(TypedDict):
    type: str
    tag: str
    path: str


class PiiPreviewed(TypedDict):
    masked: JsonValue
    entities: list[PiiFound]
    quarantined: bool
    reason: str | None


def _view(policy: dict[str, Any], version: int) -> PiiPolicyView:
    presets: list[PiiPresetRow] = [{"id": name, "types": types} for name, types in intake_mask.PRESETS.items()]
    return {"version": version, "policy": policy, "types": [PiiTypeRow(**r) for r in intake_mask.type_rows(policy)],
            "presets": presets, "model": intake_mask.model_name()}


def _check(policy: dict[str, Any]) -> None:
    """422 when piimask refuses the policy. Its messages can name a key or type: quoted text is cut."""
    try:
        intake_mask.effective_config(policy, {})
    except ConfigError as exc:
        raise HTTPException(422, re.sub(r"'[^']*'|\"[^\"]*\"", "…", str(exc))) from None


@router.get("/pii-policy")
def get_policy(p: Principal = Depends(current), db: Session = Depends(get_db)) -> PiiPolicyView:
    row = db.scalar(select(PiiPolicy).where(PiiPolicy.project_id == p.project_id))
    return _view(dict(row.policy), row.version) if row else _view({}, 0)


@router.put("/pii-policy")
def put_policy(body: PiiPolicyIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> PiiPolicyView:
    """Replace the project's policy. The next delivery uses it."""
    policy = body.knobs()
    _check(policy)
    had = db.scalar(select(PiiPolicy.policy).where(PiiPolicy.project_id == p.project_id))
    stmt = insert(PiiPolicy).values(project_id=p.project_id, policy=policy, version=1, updated_at=utcnow())
    stmt = stmt.on_conflict_do_update(index_elements=[PiiPolicy.project_id],
                                      set_={"policy": stmt.excluded.policy, "version": PiiPolicy.version + 1, "updated_at": stmt.excluded.updated_at})
    version = db.execute(stmt.returning(PiiPolicy.version)).scalar_one()
    sor_ledger.record(db, p, action="pii_policy.update", category=SorCategory.GOVERNANCE, entity_type="pii_policy",
                      entity_id=p.project_id, entity_name="PII policy", summary=f"Updated the PII policy (version {version})",
                      before=had, after=policy)
    db.commit()
    return _view(policy, version)


@router.post("/pii-policy/preview")
async def preview_policy(body: PiiPreviewIn, p: Principal = Depends(current)) -> PiiPreviewed:
    """What a draft policy makes of a sample. Nothing is written and the sample is not logged."""
    sample = body.sample
    if len((sample if isinstance(sample, str) else json.dumps(sample, ensure_ascii=False)).encode("utf-8", "replace")) > MAX_SAMPLE_BYTES:
        raise HTTPException(413, "The sample is larger than 100 kB")
    policy = body.policy.knobs()
    _check(policy)
    try:  # a lone UTF-16 surrogate is valid in JSON and cannot be written back out
        json.dumps(sample, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return {"masked": None, "entities": [], "quarantined": True, "reason": "the sample holds a character that is not valid Unicode"}
    try:
        out = await intake_mask.preview_async(p.project_id, policy, sample)
    except intake_mask.PreviewBusyError:
        raise HTTPException(429, "Too many preview requests in flight for this project; try again shortly") from None
    return {"masked": out["masked"], "entities": out["entities"], "quarantined": out["quarantined"], "reason": out["reason"]}
