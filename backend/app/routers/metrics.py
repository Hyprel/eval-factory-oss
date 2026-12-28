# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Metric authoring: definitions, versions, try-it-out previews, human feedback and prompt improvement.

An edit that changes what a metric measures starts a new scoring version, and dashboards count only its results (contract
§8.2). When only the pass rule changed, old answers are judged again without a model before the new version counts."""
from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, NotRequired, Optional, TypedDict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..services import scores as score_store
from .. import analytics_store, generation, metric_category, stack, windows
from ..db import get_db, page_queries
from ..declared import DeclaredRoute, Ok
from ..deps import Principal, current, owned
from ..eval import engine
from ..eval import library as metric_library
from ..eval import dependencies, extraction
from ..eval.code_policy import may_run, refused_message
from ..eval.judge import build_judge_messages
from ..eval.sandbox_runner import ALLOWED
from ..eval.verdict import OPS, describe_condition
from ..models import (
    utcnow,
    METRIC_TYPES,
    Agent,
    AgentMetricOff,
    CallLog,
    Feedback,
    Metric,
    MetricRow,
    MetricVersion,
    MetricVersionRow,
)
from ..seed import unique_slug
from ..simulation import production
from ..starter_upgrade import as_llm_judge
from ..enums import EvalType, MetricRole, MetricType, Role, ScoreStatus, SorCategory, Trigger
from ..services import copied, jobs
from ..services import sor_ledger
from ..services import alerts as alert_service
from ..services import labels as label_service
from ..services.health import Health
from ..services import scores as scores_service
from ..services.errors import AnalyticsUnavailable, Busy

log = logging.getLogger(__name__)

router = APIRouter(route_class=DeclaredRoute)


class TemplateVariable(TypedDict):
    name: str
    description: str


class CodeDataField(TypedDict):
    name: str
    type: str
    description: str


TEMPLATE_VARIABLES: list[TemplateVariable] = [
    {"name": "transcript", "description": "The call as text, one line per turn with [mm:ss] timestamps. Added automatically when the prompt does not mention it."},
    {"name": "agent_description", "description": "The agent's prompt or description."},
    {"name": "call_end_reason", "description": "How the call ended (caller_hangup, agent_hangup, max_duration ...)."},
    {"name": "call_duration", "description": "Length of the call in seconds."},
    {"name": "dynamic_variables", "description": "Variables sent with this call. Use dynamic_variables.name for one value. Added automatically when the prompt does not mention {{dynamic_variables}}."},
    {"name": "metadata", "description": "Metadata sent with a production call. Use metadata.key for one value."},
    {"name": "tool_calls", "description": "Tool calls with arguments and results, as JSON."},
    {"name": "latency", "description": "Response-time measurements, as JSON."},
    {"name": "metrics.<slug>.value", "description": "Another metric's result on the same call. Also .passed and .explanation. Such metrics are evaluated after the ones they read."},
]


CODE_DATA_FIELDS: list[CodeDataField] = [
    {"name": "transcript", "type": "str", "description": "Formatted transcript."},
    {"name": "transcript_json", "type": "list", "description": "Turns: {role: agent|caller|tool_call|tool_result, content, start_time, end_time, data?}."},
    {"name": "call_duration", "type": "float", "description": "Seconds."},
    {"name": "call_end_reason", "type": "str", "description": "How the call ended."},
    {"name": "latency", "type": "dict", "description": "{turn_ms: [..], avg_ms, p50_ms, p95_ms, max_ms, source}."},
    {"name": "tool_calls", "type": "list", "description": "{name, arguments, result, is_error?, time}."},
    {"name": "stats", "type": "dict", "description": "agent_turns, caller_turns, agent_words, caller_words, talk_ratio."},
    {"name": "agent_description", "type": "str", "description": "The agent's prompt."},
    {"name": "dynamic_variables / metadata", "type": "dict", "description": "Per-call variables."},
    {"name": "metrics", "type": "dict", "description": "Other metrics' results: {slug: {value, passed, status, explanation}}."},
    {"name": "source / mode", "type": "str", "description": "production, and voice | text."},
]


class ExtractionIn(BaseModel):
    """One field an extract_code metric has the model fill."""

    name: str = Field(min_length=1, max_length=64)
    type: Literal["string", "number", "boolean", "date", "enum", "list"]
    description: str = ""
    enum_values: Optional[list[str]] = None


class MetricIn(BaseModel):
    name: Optional[str] = Field(default=None, max_length=200)
    description: Optional[str] = None
    agent_id: Optional[int] = None
    type: Optional[str] = None
    eval_type: Optional[str] = None
    enum_values: Optional[list[str]] = None
    prompt: Optional[str] = None
    criteria: Optional[str] = Field(default=None, max_length=5000)  # ConversationalGEval's criteria
    code: Optional[str] = None
    trigger: Optional[str] = None
    trigger_prompt: Optional[str] = None
    trigger_code: Optional[str] = None
    pass_condition: Optional[dict] = None
    model: Optional[dict] = None
    enabled: Optional[bool] = None
    category: Optional[str] = Field(default=None, max_length=60)
    note: Optional[str] = None  # version note
    role: Optional[MetricRole] = None  # deciding: only a signed-in admin
    uses_knowledge: Optional[bool] = None
    extraction: Optional[list[ExtractionIn]] = Field(default=None, max_length=30)
    # the metric's updated_at when the editor loaded it: a save over a newer one is refused with 409
    base_updated_at: Optional[str] = None


EDIT_CONFLICT = "This metric was changed by someone else since you opened it. Reload the page to see their changes, then make yours again."


NOT_SAVED = {"note", "base_updated_at"}

ADMIN_DECIDES = "Only a signed-in admin can make a metric Deciding."


def _may_decide(p: Principal) -> bool:
    """A person's choice: a Deciding metric passes and fails conversations (an API key has no role)."""
    return p.user is not None and p.role == Role.ADMIN


def _reverdict(db: Session, m: Metric, *, decides: bool, agent_id: Optional[int] = None) -> None:
    """Bring stored outcomes in line after a change of where the metric counts. `decides`: it is or was Deciding, so
    conversations without a result of it change too (incomplete, or no longer)."""
    ids = (score_store.with_results(db, m.project_id, agent_id=agent_id) if decides
           else engine.calls_scored_by(db, [m.id], agent_id=agent_id))
    engine.reconcile_calls(db, ids)


def _stale(m: Metric, base: Optional[str]) -> bool:
    if not base or m.updated_at is None:  # pyright: ignore[reportUnnecessaryComparison]
        return False
    try:
        seen = datetime.fromisoformat(base.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(422, "base_updated_at must be the metric's updated_at as the API returned it") from exc
    if seen.tzinfo is None:
        seen = seen.replace(tzinfo=timezone.utc)
    have = m.updated_at if m.updated_at.tzinfo else m.updated_at.replace(tzinfo=timezone.utc)
    return seen != have


def _validate(body: MetricIn) -> None:
    accepted = [t for t in METRIC_TYPES if t != MetricType.DEEPEVAL]  # DeepEval was removed (starter_upgrade.py)
    if body.type is not None and body.type not in accepted:
        raise HTTPException(422, f"type must be one of {', '.join(accepted)}")
    if body.eval_type is not None and body.eval_type not in tuple(EvalType):
        raise HTTPException(422, "eval_type must be binary, score, numeric or enum")
    if body.trigger is not None and body.trigger not in tuple(Trigger):
        raise HTTPException(422, "trigger must be always, automatic, custom or code")
    if body.pass_condition:
        if body.pass_condition.get("op") not in OPS or "value" not in body.pass_condition:
            raise HTTPException(422, f"pass_condition needs an op ({', '.join(OPS)}) and a value")
    for label, src in (("Code", body.code), ("Trigger code", body.trigger_code)):
        if src is not None and src.strip():
            try:
                compile(src, "<metric>", "exec")
            except SyntaxError as exc:
                raise HTTPException(422, f"{label} has a syntax error on line {exc.lineno}: {exc.msg}") from exc
            if not may_run(src):
                raise HTTPException(403, refused_message())


def _waves(db: Session, m: Metric) -> None:
    """422 when saving `m` would need a third wave of scoring, or close a circle (eval/dependencies.py)."""
    db.flush()
    others = db.scalars(select(Metric).where(Metric.project_id == m.project_id, Metric.id != m.id, Metric.archived_at.is_(None)))
    if wrong := dependencies.third_wave(dict(m.as_dict()), [dict(o.as_dict()) for o in others]):
        raise HTTPException(422, wrong)


def _complete(m: Metric) -> None:
    """What a metric needs to be scored at all, checked on the values it is saved with."""
    if (m.type or MetricType.LLM_JUDGE) == MetricType.LLM_JUDGE and not (m.prompt or "").strip():
        raise HTTPException(422, "An LLM judge metric needs a judge prompt: say what counts as a pass and a fail.")
    if m.type == MetricType.EXTRACT_CODE:
        if not (m.extraction and (m.code or "").strip()):
            raise HTTPException(422, "An extract-and-code metric needs the fields to extract and the code that decides.")
        if wrong := extraction.check_fields(m.extraction):
            raise HTTPException(422, wrong)



def _blank(v: Any) -> bool:
    """No usable value: nothing, only spaces, not a number, or a list with nothing in it. 0 and False are values."""
    if v is None:
        return True
    if isinstance(v, str):
        return not v.strip()
    if isinstance(v, float):
        return v != v
    if isinstance(v, list):
        return not v or any(_blank(x) for x in v)
    return False


def _rule_and_labels_complete(m: Metric, before: Optional[dict[str, Any]] = None) -> None:
    """A rule with an operator needs the value it compares with, and a label metric needs two different labels.
    On a save, only what this save changed is checked: a metric stored before these checks still saves otherwise
    (it can be renamed, switched on or off) and keeps running."""
    if before is None or m.pass_condition != before["pass_condition"]:
        rule = m.pass_condition or {}
        if rule and _blank(rule.get("value")):
            raise HTTPException(422, "pass_condition needs a value to compare with: a pass score, a number, a label, or at least one label for \"is one of\".")
    if m.eval_type == EvalType.ENUM and (before is None or (m.eval_type, m.enum_values) != (before["eval_type"], before["enum_values"])):
        if len({str(v).strip() for v in (m.enum_values or []) if str(v).strip()}) < 2:
            raise HTTPException(422, "enum_values needs at least two different labels: a metric that answers with one of a set of labels has nothing to choose between with fewer.")



class MetricStats(TypedDict):
    evaluations: int
    pass_rate: Optional[float]
    not_applicable: int
    not_derivable: int  # the conversation did not hold what the metric needs
    errors: int
    window: Literal["all_time"]
    labels: int
    agreement: Optional[float]
    agreement_labels: int


class MetricScoring(TypedDict):
    """Which results count, and what scoring the other conversations costs."""

    version: int  # only results of this version count
    judging: int  # old results that are still to be judged by the new pass rule; until all are, the old rule counts. 0: none
    coverage: Optional[score_store.Coverage]  # customers' conversations with a result of this version, of all the metric is on for
    to_score: Optional[int]  # those without one: what "Score the others" is about
    model_calls: Optional[int]  # how many of those ask the judge model: all, or none for a code metric. None, as above: not known now
    copying: int  # older conversations whose results are still being copied: until that is done, `to_score` is not known. 0: none
    several_per_call: bool  # a judge looks things up and is asked again: no number of model calls is a limit


class MetricOut(MetricRow):
    pass_rule: str
    certified: bool  # False for every metric a model judges (V1 certifies none): what blocks a release or a CI run refuses it
    stats: NotRequired[MetricStats]  # on a read, not on what a save or an install answers
    scoring: NotRequired[MetricScoring]  # on a read and after an edit
    health: NotRequired[Optional[Health]]  # in the list: the last 30 days, as /monitor opens; null if informational


def _out(m: Metric, stats: Optional[MetricStats] = None, scoring: Optional[MetricScoring] = None) -> MetricOut:
    rule = "informational" if m.role == MetricRole.INFORMATIONAL else describe_condition(m.eval_type, m.pass_condition)
    d: MetricOut = {**m.as_dict(), "pass_rule": rule, "certified": m.type == MetricType.CUSTOM_CODE}
    d["pass_condition"] = d["pass_condition"] or {}  # a row stored with null is no rule, not an answer the declared type refuses
    if stats is not None:
        d["stats"] = stats
    if scoring is not None:
        d["scoring"] = scoring
    return d


def _metric(db: Session, mid: int, p: Principal, *, lock: bool = False) -> Metric:
    """`lock`: for an edit. Two at once: the second waits here, then sees what the first one saved."""
    m = owned(db, Metric, mid, p)
    if lock:
        db.refresh(m, with_for_update={"key_share": True})
        db.refresh(p.project)  # its default judge may be what the edit waited behind
    if m.archived_at is not None:
        raise HTTPException(404, f"Metric {mid} not found")
    return m


@router.get("/metrics")
def list_metrics(p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[MetricOut]:
    return _read(db, p, db.scalars(select(Metric).where(Metric.project_id == p.project_id, Metric.archived_at.is_(None)).order_by(Metric.id)).all())


def _read(db: Session, p: Principal, metrics: Sequence[Metric]) -> list[MetricOut]:
    if not metrics:
        return []
    ids = [m.id for m in metrics]
    matches = label_service._label_matches(db, ids)
    # customers' conversations only: a score on a UAT call judged a draft. Only results that count now: none from agents the
    # metric is switched off for (they come back when it is switched on again)
    with analytics_store.page(), page_queries(db):
        found = score_store.standings(db, p.project_id, production())
        healths = alert_service.metric_health(db, p.project_id, metrics, windows.for_project(p.project, 30).start)
    copying = _copying(db, p.project_id)
    live, waiting = score_store.live_versions(db, ids), score_store.waiting(db, ids)
    out = [_out(m, _stats(found.get(m.id), matches.get(m.id, [])), _scoring(m, live[m.id], waiting.get(m.id), found.get(m.id), copying=copying)) for m in metrics]
    for m, shown in zip(metrics, out):
        shown["health"] = healths[m.id]
    return out


def _stats(found: Optional[score_store.Standing], matches: list[Optional[bool]]) -> MetricStats:
    """`matches`: what _label_matches says of this metric."""
    agreement, compared = label_service._agreement(matches)
    # counted as /monitor counts them: "evaluations" are usable results; not-applicable ones and errors apart, so the
    # pass rate and its denominator agree. All time here; /monitor shows a 30-day window
    t = found.tally if found else None
    return {
        "evaluations": t.measured if t else 0,
        "pass_rate": round(t.passed / (t.passed + t.failed), 3) if t and t.passed + t.failed else None,
        "not_applicable": t.not_applicable if t else 0,
        "not_derivable": t.not_derivable if t else 0,
        "errors": t.errored if t else 0,
        "window": "all_time",
        "labels": len(matches),
        "agreement": agreement,
        "agreement_labels": compared,
    }


def _copying(db: Session, project_id: int) -> int:
    """0 once every conversation was reached, though some may have failed: they are never scored again by "Score the others"."""
    return copied.not_copied(db, project_id).total if copied.of(db, project_id).under_way else 0


def _scoring(m: Metric, version: int, todo: Optional[score_store.Restatement], found: Optional[score_store.Standing], *,
             known: bool = True, copying: int = 0) -> MetricScoring:
    """`copying`: how many older conversations the copy has not reached; what is missing is not known until it is through.
    `known`: False when ClickHouse could not be asked. A metric that is switched off is on for no conversation."""
    coverage = (found.coverage if found else score_store.Coverage(scored=0, eligible=0)) if known else None
    left = coverage["eligible"] - coverage["scored"] if coverage and not copying else None
    return {"version": version, "judging": todo.results if todo else 0, "coverage": coverage, "to_score": left,
            "model_calls": 0 if m.type == MetricType.CUSTOM_CODE else left, "copying": copying, "several_per_call": m.type != MetricType.CUSTOM_CODE}


# what the ledger may keep of a check written from an expert's note: nothing that says what the conversation said
_CHECK_KEEPS = ("id", "agent_id", "type", "eval_type", "role", "enabled", "version", "archived_at")


def _record_metric(db: Session, p: Principal, verb: str, m: Metric, *, before: Any = None, after: Any = None) -> None:
    """The ledger cannot be blanked when a conversation is deleted (services/deletion.py), so a check written from an
    expert's note on one is recorded by its id and settings, never by its name or text."""
    name = m.name
    if m.slug.startswith("expert_check_"):  # memory.expert_checks, also once archived
        name = f"Expert check {m.id}"
        before, after = ({k: state[k] for k in _CHECK_KEEPS if k in state} if state else None for state in (before, after))
    sor_ledger.record(db, p, action=f"metric.{verb}", category=SorCategory.CONFIGURATION, entity_type="metric", entity_id=m.id,
                      entity_name=name, summary=f"{verb.capitalize()}d metric '{name}'", before=before, after=after)


JOB_AFTER_S = 60  # by then the save has judged the results itself, and the job finds nothing to do


def _save(db: Session, p: Principal, m: Metric, todo: Optional[score_store.Restatement]) -> MetricOut:
    """Commit an edit and have old results judged by the new pass rule: here when they are few, else by the job. The job is
    queued in the edit's own transaction either way, so a restart or a ClickHouse that is down only delays it. The edit is
    saved whatever happens to them: until all are judged, every page keeps the old rule."""
    few = todo is not None and todo.results <= score_store.RESTATE_IN_SAVE
    if todo:
        jobs.enqueue(db, "restate_metric", metric_id=todo.metric_id, from_version=todo.from_version, to_version=todo.to_version,
                     schedule_in_s=JOB_AFTER_S if few else 0)
    db.commit()
    known, found = True, None
    try:
        with analytics_store.page():
            if todo and few:
                score_store.restate_metric(todo.metric_id, todo.from_version, todo.to_version)
            found = score_store.standings(db, p.project_id, production()).get(m.id)
    except (AnalyticsUnavailable, Busy):
        log.warning("metric %s is saved; its results could not be judged or counted now", m.id, exc_info=True)
        known = False
    return _out(m, scoring=_scoring(m, score_store.live_versions(db, [m.id])[m.id], score_store.waiting(db, [m.id]).get(m.id), found, known=known,
                                    copying=_copying(db, p.project_id)))


class MetricReference(TypedDict):
    template_variables: list[TemplateVariable]
    code_data_fields: list[CodeDataField]
    code_contract: str
    trigger_contract: str
    trigger_template: str
    code_template: str
    allowed_imports: list[str]


@router.get("/metrics/reference")
def reference(_: Principal = Depends(current)) -> MetricReference:
    """What a metric prompt or metric code can read."""
    return {
        "template_variables": TEMPLATE_VARIABLES,
        "code_data_fields": CODE_DATA_FIELDS,
        "code_contract": "Assign `_result` (bool, number or label). Optional: `_explanation` (str), `_evidence` ([{timestamp, quote}]), `_applicable = False` or `_result = None` to skip the call.",
        "trigger_contract": "Trigger code receives the same `data`. Assign `_result`: truthy means the metric runs on this call, falsy skips it (shown as not applicable). Optional `_explanation` says why.",
        "trigger_template": "# only score calls that lasted at least 30 seconds and used a tool\n_result = data['call_duration'] >= 30 and len(data['tool_calls']) > 0\n",
        "code_template": "turns = [t for t in data['transcript_json'] if t['role'] == 'agent']\n_result = len(turns) > 0\n_explanation = f'The agent spoke {len(turns)} times.'\n",
        "allowed_imports": sorted(ALLOWED),
    }


class InstallIn(BaseModel):
    keys: list[str] = Field(min_length=1, max_length=100)
    agent_id: Optional[int] = None
    roles: dict[str, MetricRole] = Field(default_factory=dict)  # by key; deciding is kept only from a signed-in admin


class LibraryItem(TypedDict):
    key: str
    name: str
    description: str
    category: str
    type: MetricType
    eval_type: EvalType
    enum_values: list[str]
    pass_rule: str
    needs: list[str]
    prompt: str
    code: str
    trigger: Trigger
    trigger_prompt: str
    trigger_code: str
    installed_metric_id: Optional[int]
    source: Optional[dict[str, Any]]  # where an imported entry came from (an import script); none for a built-in one


class MetricLibrary(TypedDict):
    categories: list[str]
    items: list[LibraryItem]


@router.get("/metrics/library")
def get_library(p: Principal = Depends(current), db: Session = Depends(get_db)) -> MetricLibrary:
    """Ready-made evals, code and LLM, with which ones this project already has."""
    installed = dict(db.execute(select(Metric.builtin_key, Metric.id).where(Metric.project_id == p.project_id, Metric.builtin_key.is_not(None), Metric.archived_at.is_(None))).all())
    # a card lists what this project still lacks: "llm_key" only while the judge has no key it can use
    has_key = stack.has_judge_key(db, p.project)
    items: list[LibraryItem] = []
    for spec in metric_library.library():
        items.append({
            "key": spec["builtin_key"], "name": spec["name"], "description": spec.get("description", ""), "category": spec["category"],
            "type": spec["type"], "eval_type": spec["eval_type"], "enum_values": spec.get("enum_values") or [],
            "pass_rule": describe_condition(spec["eval_type"], spec.get("pass_condition")),
            "needs": [n for n in spec["needs"] if not (n == "llm_key" and has_key)],
            "prompt": spec.get("prompt", ""), "code": spec.get("code", ""), "trigger": spec.get("trigger", Trigger.ALWAYS),
            "trigger_prompt": spec.get("trigger_prompt", ""), "trigger_code": spec.get("trigger_code", ""),
            "installed_metric_id": installed.get(spec["builtin_key"]), "source": spec.get("source"),
        })
    return {"categories": metric_library.categories(), "items": items}


def install_from_library(db: Session, project_id: int, keys: list[str], agent_id: Optional[int] = None,
                         roles: Optional[dict[str, MetricRole]] = None) -> tuple[list[Metric], list[str]]:
    have = set(db.scalars(select(Metric.builtin_key).where(Metric.project_id == project_id, Metric.builtin_key.is_not(None), Metric.archived_at.is_(None))))
    installed, skipped = [], []
    for key in keys:
        spec = metric_library.find(key)
        if spec is None or key in have:
            skipped.append(key)
            continue
        m = Metric(project_id=project_id, agent_id=agent_id, slug=unique_slug(db, project_id, spec["name"]), **metric_library.metric_fields(spec))
        m.role = (roles or {}).get(key, MetricRole.OBSERVATIONAL)
        db.add(m)
        db.flush()
        db.add(MetricVersion(metric_id=m.id, version=1, snapshot=scores_service.definition(db, m), note="Added from the library"))
        have.add(key)
        installed.append(m)
    return installed, skipped


class LibraryInstalled(TypedDict):
    installed: list[MetricOut]
    skipped: list[str]


@router.post("/metrics/library/install")
def install_library(body: InstallIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> LibraryInstalled:
    if body.agent_id is not None:
        owned(db, Agent, body.agent_id, p)
    roles = {key: role for key, role in body.roles.items() if role != MetricRole.DECIDING or _may_decide(p)}
    installed, skipped = install_from_library(db, p.project_id, body.keys, body.agent_id, roles)
    if deciding := next((m for m in installed if m.role == MetricRole.DECIDING), None):
        _reverdict(db, deciding, decides=True)
    db.commit()
    return {"installed": [_out(m) for m in installed], "skipped": skipped}


class CategorizeIn(BaseModel):
    name: str = ""
    description: str = ""
    prompt: str = ""
    metric_id: Optional[int] = None


def _sorter(db: Session, p: Principal) -> Optional[Any]:
    """The judge model that sorts metrics into categories; None when the project has no model key (sorting is then local)."""
    try:
        return stack.judge_llm(db, p.project)
    except Exception:   # noqa: BLE001
        return None


class Categorized(TypedDict):
    category: Optional[str]
    categories: list[str]


@router.post("/metrics/categorize")
async def categorize(body: CategorizeIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> Categorized:
    """Which of the project's categories a metric with this wording belongs in. Nothing is saved."""
    return {
        "category": await metric_category.sort(_sorter(db, p), db, p.project_id, body.name, body.description, body.prompt, exclude_id=body.metric_id),
        "categories": metric_category.categories(db, p.project_id),
    }


@router.post("/metrics")
async def create_metric(body: MetricIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> MetricOut:
    _validate(body)
    if not body.name:
        raise HTTPException(422, "name is required")
    if body.agent_id is not None:
        owned(db, Agent, body.agent_id, p)
    if body.role == MetricRole.DECIDING and not _may_decide(p):
        raise HTTPException(403, ADMIN_DECIDES)
    m = Metric(project_id=p.project_id, name=body.name, slug=unique_slug(db, p.project_id, body.name))
    for k, v in body.model_dump(exclude_unset=True, exclude=NOT_SAVED).items():
        if v is not None or k not in ("role", "uses_knowledge", "extraction"):
            setattr(m, k, v)
    m.pass_condition = m.pass_condition or {}  # null, like none, is no rule
    _complete(m)
    _rule_and_labels_complete(m)
    if not (m.category or "").strip():   # saved without a category: sort it into one the project already has
        m.category = await metric_category.sort(_sorter(db, p), db, p.project_id, m.name, m.description or "", m.prompt or "") or ""
    db.add(m)
    _waves(db, m)
    db.flush()
    db.add(MetricVersion(metric_id=m.id, version=1, snapshot=scores_service.definition(db, m), note=body.note or "Created"))
    if m.role == MetricRole.DECIDING:
        db.flush()
        _reverdict(db, m, decides=True)
    db.flush()
    _record_metric(db, p, "create", m, after=m.as_dict())
    db.commit()
    return _out(m)


@router.get("/metrics/{mid}")
def get_metric(mid: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> MetricOut:
    return _read(db, p, [_metric(db, mid, p)])[0]


@router.patch("/metrics/{mid}")
def update_metric(mid: int, body: MetricIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> MetricOut:
    _validate(body)
    m = _metric(db, mid, p, lock=True)
    if _stale(m, body.base_updated_at):
        raise HTTPException(409, EDIT_CONFLICT)
    if body.agent_id is not None:
        owned(db, Agent, body.agent_id, p)
    if body.role == MetricRole.DECIDING and m.role != MetricRole.DECIDING and not _may_decide(p):
        raise HTTPException(403, ADMIN_DECIDES)
    was = m.as_dict()
    before = scores_service.definition(db, m)
    before["pass_condition"] = before["pass_condition"] or {}  # a stored null is no rule, so saving it as no rule changes nothing
    scope_before, enabled_before, role_before = m.agent_id, m.enabled, m.role
    if not db.scalars(select(MetricVersion).where(MetricVersion.metric_id == m.id)).first():
        db.add(MetricVersion(metric_id=m.id, version=m.version, snapshot=before, note="Original"))
    for k, v in body.model_dump(exclude_unset=True, exclude=NOT_SAVED).items():
        if v is not None or k not in ("role", "uses_knowledge", "extraction"):
            setattr(m, k, v)
    m.pass_condition = m.pass_condition or {}
    if {"type", "prompt", "criteria", "code", "extraction"} & body.model_fields_set:
        _complete(m)  # only when this save touches them: an older metric saved blank can still be switched on or off
    if {"prompt", "code", "trigger_prompt", "trigger_code"} & body.model_fields_set:
        _waves(db, m)
    if {"eval_type", "enum_values", "pass_condition"} & body.model_fields_set:
        _rule_and_labels_complete(m, before)
    after = scores_service.definition(db, m)
    if after != before:  # only changes to what the metric measures create a version
        m.version += 1
        db.add(MetricVersion(metric_id=m.id, version=m.version, snapshot=after, note=body.note or ""))
    # "Applies to" and the on/off switch change which results count (none is deleted): verdicts follow at once, with no model
    # calls. So they do for a new pass rule, unless old results are judged by it first: then all change together
    todo = score_store.metric_edited(db, m) if after != before else score_store.waiting(db, [m.id]).get(m.id)
    ruled = (m.pass_condition, m.eval_type) != (before["pass_condition"], before["eval_type"])
    if (m.enabled and not enabled_before) or m.agent_id != scope_before:
        m.switched_on_at = utcnow()
    moved = (m.agent_id, m.enabled) != (scope_before, enabled_before) or m.role != role_before
    if moved or (ruled and todo is None):
        db.flush()
        _reverdict(db, m, decides=moved and MetricRole.DECIDING in (role_before, m.role))
    db.flush()
    _record_metric(db, p, "update", m, before=was, after=m.as_dict())
    return _save(db, p, m, todo)


class MetricDeleted(Ok):
    scores_removed: int  # always 0 now: they stay on their conversations, marked, and count nowhere
    calls: int


@router.delete("/metrics/{mid}")
def delete_metric(mid: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> MetricDeleted:
    """Archive the metric: it scores and counts no more, its name is free again, and the verdicts of the conversations it
    scored are recomputed without it. Its versions and results stay. 409 while another metric reads it."""
    m = _metric(db, mid, p, lock=True)
    others = db.scalars(select(Metric).where(Metric.project_id == p.project_id, Metric.archived_at.is_(None)))
    if read_by := dependencies.readers(m.slug, [dict(o.as_dict()) for o in others]):
        raise HTTPException(409, f"Read by {', '.join(read_by)}. Change or delete those first.")
    was = m.as_dict()
    score_store.archive_metric(db, m)
    db.flush()
    affected = engine.calls_scored_by(db, [m.id])
    _reverdict(db, m, decides=m.role == MetricRole.DECIDING)
    _record_metric(db, p, "delete", m, before=was)
    db.commit()
    return {"ok": True, "scores_removed": 0, "calls": len(affected)}


@router.post("/metrics/{mid}/duplicate")
def duplicate_metric(mid: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> MetricOut:
    src = _metric(db, mid, p)
    data = src.as_dict(exclude=("id", "created_at", "updated_at", "slug", "version", "builtin_key", "role"))  # a copy starts Observational
    data["name"] = f"{src.name} (copy)"
    # a copy of an expert's check holds the same words: its slug keeps the prefix `_record_metric` goes by
    base = f"{src.slug.split('~')[0]}_copy" if src.slug.startswith("expert_check_") else data["name"]
    m = Metric(slug=unique_slug(db, p.project_id, base), **data)
    db.add(m)
    db.flush()
    db.add(MetricVersion(metric_id=m.id, version=1, snapshot=scores_service.definition(db, m), note=f"Copied from {src.name}"))
    db.commit()
    return _out(m)


@router.get("/metrics/{mid}/versions")
def versions(mid: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> list[MetricVersionRow]:
    _metric(db, mid, p)
    rows = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == mid).order_by(MetricVersion.version.desc())).all()
    return [v.as_dict() for v in rows]


@router.post("/metrics/{mid}/versions/{version}/restore")
def restore(mid: int, version: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> MetricOut:
    m = _metric(db, mid, p, lock=True)
    v = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == mid, MetricVersion.version == version)).first()
    if not v:
        raise HTTPException(404, "Version not found")
    rule_before = (m.pass_condition or {}, m.eval_type)
    # a field versions did not keep yet goes back to its default, which is how `_changed` reads such a snapshot
    for k, val in {"category": "", "criteria": "", "uses_knowledge": False, "extraction": [], **v.snapshot}.items():
        if k in scores_service.VERSIONED and k != "role":  # only a person, on purpose, makes a metric decide
            setattr(m, k, val)
    note = f"Restored version {version}"
    if m.type == MetricType.DEEPEVAL:  # a version from before DeepEval was removed: restored as what it was upgraded to
        if not ((m.prompt or "").strip() or (m.criteria or "").strip()):
            raise HTTPException(422, f"Version {version} used DeepEval, which was removed, and names no metric or criteria to judge by, so it cannot be restored.")
        as_llm_judge(m)
        note += " (it used DeepEval: restored as an LLM judge)"
    _waves(db, m)
    m.version += 1
    db.add(MetricVersion(metric_id=m.id, version=m.version, snapshot=scores_service.definition(db, m), note=note))
    todo = score_store.metric_edited(db, m)
    if (m.pass_condition or {}, m.eval_type) != rule_before and todo is None:
        engine.reconcile_calls(db, engine.calls_scored_by(db, [m.id]))
    return _save(db, p, m, todo)


class AgentMetricIn(BaseModel):
    on: bool


class AgentMetricRow(TypedDict):
    id: int
    name: str
    description: str
    type: MetricType
    eval_type: EvalType
    category: str
    scope: Literal["agent", "project"]
    on: bool
    off_for_project: bool


class AgentMetricList(TypedDict):
    agent_id: int
    own_only: bool
    metrics: list[AgentMetricRow]


def _agent_metrics(db: Session, agent: Agent) -> AgentMetricList:
    own_only = (agent.provider_config or {}).get("eval_scope") == "agent"
    rows: list[AgentMetricRow] = []
    for m, on in engine.agent_metrics(db, agent.project_id, agent.id):
        if m.archived_at is not None:
            continue
        scope: Literal["agent", "project"] = "agent" if m.agent_id else "project"
        rows.append({
            "id": m.id, "name": m.name, "description": m.description, "type": m.type, "eval_type": m.eval_type, "category": m.category,
            "scope": scope, "on": on, "off_for_project": scope == "project" and not m.enabled,
        })
    return {"agent_id": agent.id, "own_only": own_only, "metrics": rows}


@router.get("/agents/{agent_id}/metrics")
def agent_metrics(agent_id: int, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AgentMetricList:
    """Every metric that can score this agent's conversations, and whether it does."""
    return _agent_metrics(db, owned(db, Agent, agent_id, p))


def _switched_on(db: Session, agent: Agent, metric_ids: Iterable[int]) -> None:
    """These project-wide metrics start on this agent now: its older conversations are not late for them."""
    # two switches at once: the second waits here, then adds to what the first one wrote
    db.refresh(agent, ["metrics_on_at"], with_for_update={"key_share": True})
    now = utcnow().isoformat()
    agent.metrics_on_at = {**(agent.metrics_on_at or {}), **{str(i): now for i in metric_ids}}


class AgentMetricScopeIn(BaseModel):
    own_only: bool


@router.put("/agents/{agent_id}/metrics-scope")
def set_agent_metric_scope(agent_id: int, body: AgentMetricScopeIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AgentMetricList:
    """Score this agent on its own metrics only, or on the project-wide ones as well."""
    agent = owned(db, Agent, agent_id, p)
    cfg = dict(agent.provider_config or {})
    if body.own_only:
        cfg["eval_scope"] = "agent"
    else:
        if cfg.pop("eval_scope", None):  # the project-wide metrics start on this agent again
            _switched_on(db, agent, db.scalars(select(Metric.id).where(Metric.project_id == p.project_id, Metric.agent_id.is_(None))))
    agent.provider_config = cfg
    db.flush()
    engine.reconcile_calls(db, score_store.with_results(db, p.project_id, agent_id=agent.id))
    db.commit()
    return _agent_metrics(db, agent)


@router.put("/agents/{agent_id}/metrics/{mid}")
def set_agent_metric(agent_id: int, mid: int, body: AgentMetricIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> AgentMetricList:
    """Switch one metric on or off for one agent. A metric written for this agent is switched itself; a project-wide
    one keeps running for the other agents."""
    agent = owned(db, Agent, agent_id, p)
    m = _metric(db, mid, p)
    if m.agent_id and m.agent_id != agent.id:
        raise HTTPException(422, "This metric belongs to another agent. Change who it applies to on the metric page.")
    if m.agent_id:
        if body.on and not m.enabled:
            m.switched_on_at = utcnow()
        m.enabled = body.on
    else:
        if body.on and not m.enabled:
            raise HTTPException(409, "This metric is switched off for the whole project. Switch it on on the Metrics page first.")
        row = db.scalars(select(AgentMetricOff).where(AgentMetricOff.agent_id == agent.id, AgentMetricOff.metric_id == m.id)).first()
        if body.on and row:
            _switched_on(db, agent, [m.id])
            db.delete(row)
        elif not body.on and not row:
            db.add(AgentMetricOff(agent_id=agent.id, metric_id=m.id))
    db.flush()
    _reverdict(db, m, decides=m.role == MetricRole.DECIDING, agent_id=agent.id)  # its results stop (or start again) counting
    db.commit()
    return _agent_metrics(db, agent)


class PreviewIn(BaseModel):
    metric: Optional[dict] = None  # unsaved draft; falls back to the stored metric
    metric_id: Optional[int] = None
    call_ids: list[int] = []


class PreviewResponse(TypedDict):
    results: list[engine.PreviewResult]
    labelled: int
    agreement: Optional[float]


@router.post("/metrics/preview")
async def preview(body: PreviewIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> PreviewResponse:
    """Evaluate a metric definition against chosen calls without saving anything."""
    stored = _metric(db, body.metric_id, p) if body.metric_id else None
    draft = {**(stored.as_dict() if stored else {}), **(body.metric or {})}
    if not draft.get("name"):
        draft["name"] = "Draft metric"
    _validate(MetricIn(**{k: v for k, v in draft.items() if k in MetricIn.model_fields}))
    if not body.call_ids:
        raise HTTPException(422, "Pick at least one call to try the metric on")
    if len(body.call_ids) > 50:
        raise HTTPException(422, "Preview is limited to 50 calls at a time")
    results = await engine.preview(p.project_id, draft, body.call_ids)
    # include human labels so the editor can show agreement for this draft
    labels: dict[tuple[str, int], Feedback] = {}
    if stored:
        for f in db.scalars(select(Feedback).where(Feedback.metric_id == stored.id)):
            labels[("call", f.call_log_id)] = f
    agree = total = 0
    for r in results:
        f = labels.get((r["target"], r["id"]))
        if not f:
            continue
        expected = f.expected_value if f.expected_value is not None else (f.judged_value if f.agrees else None)
        r["human_label"] = {"agrees_with_stored": f.agrees, "expected_value": expected, "comment": f.comment}
        if expected is not None and r["status"] == ScoreStatus.OK:
            total += 1
            r["human_label"]["matches_draft"] = label_service._same_value(r["value"], expected)
            agree += 1 if r["human_label"]["matches_draft"] else 0
    return {"results": results, "labelled": total, "agreement": round(agree / total, 3) if total else None}


class PromptPreviewIn(BaseModel):
    metric: dict
    call_id: int


class JudgeMessage(TypedDict):
    role: str
    content: str


class PromptPreview(TypedDict):
    messages: list[JudgeMessage]


def _messages(sections: list[dict[str, Any]]) -> list[JudgeMessage]:
    return [{"role": m["role"], "content": m["content"]} for m in sections]


@router.post("/metrics/render-prompt")
def render_prompt(body: PromptPreviewIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> PromptPreview:
    """Show exactly what the judge would be sent for one call."""
    call = owned(db, CallLog, body.call_id, p)
    data = engine.data_for_call(call, db.get(Agent, call.agent_id) if call.agent_id else None)
    engine.add_context(db, data, call)
    engine.add_steps(data, call)
    return {"messages": _messages(build_judge_messages(body.metric, data))}


class DraftIn(BaseModel):
    # stripped before the length check: spaces alone are no description
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=5)]
    agent_id: Optional[int] = None


@router.post("/metrics/draft")
async def draft(body: DraftIn, p: Principal = Depends(current), db: Session = Depends(get_db)) -> generation.MetricDraft:
    """Write a first version of a metric from a plain-language description. Nothing is saved."""
    agent = owned(db, Agent, body.agent_id, p).as_dict() if body.agent_id else None
    try:
        llm = stack.judge_llm(db, p.project)
        engine.TENANT.set(str(p.project_id))  # drafted code is test-run in the sandbox
        samples = generation.sample_calls(db, p.project_id, body.agent_id)
        db.close()  # hand the connection back: model calls and sandbox runs follow
        # no category here: it would be a fourth model call; the editor and the save sort the metric instead
        return await generation.draft_metric(llm, body.description, agent, samples=samples)
    except stack.MissingCredential as exc:
        raise HTTPException(422, str(exc)) from exc
    except generation.DraftError as exc:
        # 424, not 502: Cloudflare replaces a 502's body with its own page, hiding the message
        raise HTTPException(424, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(424, f"Drafting failed: {exc}") from exc  # 424 for the same reason
