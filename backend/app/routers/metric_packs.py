# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Metric packs (contract §10): metrics carried to another project as a YAML file (eval/packs.py)."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..declared import DeclaredRoute
from ..deps import Principal, current, owned
from ..eval import dependencies, extraction, packs
from ..models import Metric, MetricVersion
from ..seed import slugify, unique_slug
from ..services import scores as scores_service
from .metrics import MetricIn, MetricOut, _complete, _rule_and_labels_complete, _out, _validate

router = APIRouter(route_class=DeclaredRoute)

class PackImported(TypedDict):
    installed: list[MetricOut]


def _live(db: Session, project_id: int) -> list[dict[str, Any]]:
    rows = db.scalars(select(Metric).where(Metric.project_id == project_id, Metric.archived_at.is_(None)).order_by(Metric.id))
    return [dict(m.as_dict()) for m in rows]


@router.get("/metrics/export", response_class=Response, responses={200: {"content": {"application/yaml": {}}}})
def export_metrics(ids: list[str] = Query(default=[]), p: Principal = Depends(current), db: Session = Depends(get_db)) -> Response:
    """These metrics (`ids=1,2`), or all of them, as a pack."""
    try:
        wanted = [int(part) for given in ids for part in given.split(",") if part.strip()]
    except ValueError:
        raise HTTPException(422, "ids are metric numbers, separated by commas") from None
    metrics = _live(db, p.project_id)
    if wanted:
        by_id = {m["id"]: m for m in metrics}
        for mid in wanted:
            if mid not in by_id:
                owned(db, Metric, mid, p)  # 404 for another project's or none; an archived one is not exported either
                raise HTTPException(404, f"Metric {mid} not found")
        metrics = [by_id[mid] for mid in dict.fromkeys(wanted)]
    if not metrics:
        raise HTTPException(422, "There are no metrics to export")
    if len(metrics) > packs.MAX_METRICS:
        raise HTTPException(422, f"A metric pack holds at most {packs.MAX_METRICS} metrics: pick which ones")
    # a slug the name makes needs no saying; a renamed metric keeps the one its readers use
    content = packs.dump([{**m, "slug": None} if m["slug"] == slugify(m["name"]) else m for m in metrics]).encode()
    if len(content) > packs.MAX_BYTES:
        raise HTTPException(422, "These metrics make a pack over 1 MB: pick fewer")
    return Response(content, media_type="application/yaml", headers={"Content-Disposition": 'attachment; filename="metrics.yaml"'})


def _definition(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The columns of one imported metric, checked as the editor's save checks them. 422 naming what is wrong."""
    name = str(entry.get("name"))[:200]
    # before MetricIn, which drops an unknown key of a field and reads "yes" as true
    if "extraction" in entry and (wrong := extraction.check_fields(entry["extraction"])):
        raise HTTPException(422, f"\"{name}\": {wrong}")
    if not isinstance(entry.get("uses_knowledge", False), bool):
        raise HTTPException(422, f"\"{name}\": uses_knowledge is true or false")
    try:
        body = MetricIn(**{k: v for k, v in entry.items() if k != "slug"})
        _validate(body)
    except ValidationError as exc:
        wrong = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise HTTPException(422, f"\"{name}\": {wrong}") from None
    except HTTPException as exc:
        raise HTTPException(exc.status_code, f"\"{name}\": {exc.detail}") from None
    except (ValueError, TypeError, RecursionError, MemoryError, SystemError) as exc:  # code Python cannot even compile
        raise HTTPException(422, f"\"{name}\": cannot be read ({type(exc).__name__})") from None
    return body.model_dump(exclude_unset=True, exclude_none=True)


@router.post("/metrics/import")
def import_metrics(file: UploadFile = File(...), p: Principal = Depends(current), db: Session = Depends(get_db)) -> PackImported:
    """Every metric of the pack, switched off, or none of them. A name already taken gets another slug, and the metrics
    of the pack that read it read the new one."""
    try:
        entries = packs.load(file.file.read(packs.MAX_BYTES + 1))
        definitions = [_definition(e) for e in entries]
        existing = _live(db, p.project_id)
        taken = set(db.scalars(select(Metric.slug).where(Metric.project_id == p.project_id)))
        # its metrics read each other by the slug their name makes, or by the one the pack says (a renamed metric)
        old = [e.get("slug") or slugify(d["name"]) for e, d in zip(entries, definitions)]
        new: list[str] = []
        for base in old:
            slug, n = base, 2
            while slug in taken:
                slug, n = f"{base}_{n}", n + 1
            taken.add(slug)
            new.append(slug)
        twice = {s for s in old if old.count(s) > 1}
        moved = {a: b for a, b in zip(old, new) if a != b and a not in twice}
        for d in definitions:
            if unclear := sorted(dependencies.reads(d, list(twice))):
                raise packs.PackError(f"\"{d['name']}\" reads \"{unclear[0]}\", and the pack has two metrics of that name.")
        definitions = [packs.renamed(d, moved) for d in definitions]
    except packs.PackError as exc:
        raise HTTPException(422, str(exc)) from None
    made: list[Metric] = []
    for definition, slug in zip(definitions, new):
        m = Metric(project_id=p.project_id, slug=unique_slug(db, p.project_id, slug), **{**definition, "enabled": False, "agent_id": None})
        m.pass_condition = m.pass_condition or {}
        _complete(m)
        _rule_and_labels_complete(m)
        db.add(m)
        db.flush()
        db.add(MetricVersion(metric_id=m.id, version=1, snapshot=scores_service.definition(db, m), note="Imported from a pack"))
        made.append(m)
    rows = [*existing, *(dict(m.as_dict()) for m in made)]
    for m in made:
        others = [r for r in rows if r["id"] != m.id]
        if wrong := dependencies.third_wave(dict(m.as_dict()), others):
            raise HTTPException(422, wrong)  # nothing is committed, so nothing is made
    db.commit()
    return {"installed": [_out(m) for m in made]}
