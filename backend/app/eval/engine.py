# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Scores a conversation with the project's metrics."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Annotated, Any, Awaitable, Callable, Mapping, NotRequired, Optional, Sequence, TypedDict, TypeVar, cast

from pydantic import JsonValue
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import analytics_store, intake_mask, memory, platform_ids, recording_store, stack, telemetry
from ..config import settings
from ..db import session_scope
from ..models import Agent, AgentMetricOff, CallLog, Metric, Project, TestCheck
from ..services import conversations, runs
from ..services.context import CallContext, context_for
from ..services.scores import (NOT_COUNTED, OUT_OF_DATE, REMOVED, RERULED, calls_scored_by, live_run, mirror_results, not_counted_labels,
                               publish_results, reconcile_calls, reconcile_project, scored_results,
                               stored_results)
from ..providers.llm import ContextTooLong, LLMConfig
from ..recordings import MAX_BYTES
from . import audio_judge
from .context import build_data, referenced_vars
from .dependencies import depends_on_metrics
from .extraction import extract
from .judge import Verdict, coerce_value, json_safe, judge
from .sandbox import TENANT, run_batch, run_code
from .verdict import passes
from ..enums import Audience, CallEnvironment, CallStatus, EvalType, MetricType, ScoreMetricType, ScoreStatus

__all__ = ["NOT_COUNTED", "OUT_OF_DATE", "REMOVED", "RERULED", "agent_metrics", "calls_scored_by", "metric_dict", "not_counted_labels",
           "preview", "reconcile_calls", "reconcile_project", "score_all", "score_one", "select_metrics", "stored_results",
           "together"]

log = logging.getLogger(__name__)
T = TypeVar("T")

_PARALLEL = 6
LEAD_WAIT_S = 20  # how long the other judge calls wait for the first one to have written the prompt cache
EVIDENCE_MAX = 8  # entries a code metric's evidence keeps; the rest are counted on the result


def metric_dict(m: Metric) -> dict[str, Any]:
    return {**m.as_dict()}


def no_ai_turns(transcript: Sequence[Any]) -> bool:
    """Human support staff spoke and the AI agent never did, so there is nothing of the agent's to judge."""
    roles = {t.get("role") for t in transcript if isinstance(t, dict)}
    return "human_agent" in roles and "agent" not in roles


async def _code_trigger(metric: Mapping[str, Any], data: dict[str, Any]) -> Optional[Verdict]:
    """Deterministic gate: returns a verdict when the metric should not be evaluated on this call."""
    if metric.get("trigger") != "code" or not (metric.get("trigger_code") or "").strip():
        return None
    out = await run_code(metric["trigger_code"], data)
    if out.get("error"):
        return Verdict(status=ScoreStatus.ERROR, explanation=f"Trigger code failed: {out['error']}", details={"logs": out.get("logs", "")})
    if out.get("applicable", True) and out.get("result"):
        return None
    return Verdict(status=ScoreStatus.NOT_APPLICABLE, explanation=out.get("explanation") or "The trigger code returned false for this call.")


Evidence = Annotated[dict[str, Any], "an entry the judge model or the metric's code wrote: usually {timestamp, quote}, whatever else they add"]


class ScoreResult(TypedDict):
    """One metric's verdict on one conversation, as the scorer makes it (a Score row is made from it)."""

    metric_id: Optional[int]
    metric_name: str
    metric_slug: str
    metric_version: int
    metric_type: ScoreMetricType
    eval_type: EvalType
    status: ScoreStatus
    value: Optional[JsonValue]
    passed: Optional[bool]
    explanation: str
    evidence: list[Evidence]
    details: dict[str, Any]
    latency_ms: int


class HumanLabel(TypedDict):
    """The reviewer's label on the stored metric's result for the same conversation (Try it out)."""

    agrees_with_stored: bool
    expected_value: Optional[JsonValue]
    comment: str
    matches_draft: NotRequired[bool]


class PreviewResult(ScoreResult):
    target: str
    id: int
    label: str
    human_label: NotRequired[HumanLabel]


def _code_data(data: Mapping[str, Any]) -> dict[str, Any]:
    """What metric code is given: all but the judge's record, which holds retrievals and spans (code reads transcript_json)."""
    return {k: v for k, v in data.items() if k != "steps"}


async def _gated(metric: Mapping[str, Any], data: dict[str, Any]) -> Optional[Verdict]:
    """The verdict of a metric that is not to be evaluated on this call, else None."""
    if metric.get("type") != MetricType.CUSTOM_CODE and no_ai_turns(data.get("transcript_json") or []):
        verdict = Verdict(status=ScoreStatus.NOT_APPLICABLE, explanation="A person answered this conversation: the AI agent has no turns to grade.")
        verdict.details["reason_code"] = "no_ai_turns"
        return verdict
    if (metric.get("builtin_key") == "instruction_adherence" and "agent_description" in referenced_vars(metric.get("prompt") or "")
            and not str(data.get("agent_description") or "").strip()):
        return Verdict(status=ScoreStatus.NOT_APPLICABLE,
                       explanation="No instructions are recorded for this agent, so there is nothing to hold it to.")
    started = time.monotonic()
    if (gate := await _code_trigger(metric, _code_data(data))) is not None:
        gate.latency_ms = int((time.monotonic() - started) * 1000)
    return gate


def _code_verdict(metric: Mapping[str, Any], out: Mapping[str, Any]) -> Verdict:
    """What the metric's own code answered."""
    verdict = Verdict()
    if out.get("logs"):
        verdict.details["logs"] = out["logs"]
    if out.get("error"):
        verdict.status, verdict.explanation = ScoreStatus.ERROR, out["error"]
    elif not out.get("applicable", True) or out.get("result") is None:
        verdict.status, verdict.explanation = ScoreStatus.NOT_APPLICABLE, out.get("explanation", "")
    else:
        try:
            verdict.value = coerce_value(metric.get("eval_type") or EvalType.BINARY, out["result"], metric.get("enum_values"))
            verdict.explanation = out.get("explanation", "")
            given = [e for e in (out.get("evidence") or []) if isinstance(e, dict)]
            verdict.evidence = given[:EVIDENCE_MAX]
            if len(given) > EVIDENCE_MAX:
                verdict.details["cuts"] = [{"what": "evidence", "left_out": len(given) - EVIDENCE_MAX}]
        except (ValueError, TypeError) as exc:
            verdict.status, verdict.explanation = ScoreStatus.ERROR, f"Code returned an unusable value: {exc}"
    return verdict


def _unread(verdict: Verdict, metric: Mapping[str, Any], details: Mapping[str, Any]) -> None:
    """A pass, a fail or "does not apply" decided without a field, when part of the record was too long to show the model,
    is no verdict: what the field needed may be in the part left out. A number nothing passes or fails is still reported."""
    missing = sorted(details.get("not_extracted") or {})
    if (verdict.status == ScoreStatus.ERROR or not missing or not any("step" in c for c in details.get("cuts") or [])
            or (verdict.status == ScoreStatus.OK
                and passes(metric.get("eval_type") or EvalType.BINARY, verdict.value, metric.get("pass_condition")) is None)):
        return
    verdict.status, verdict.value = ScoreStatus.ERROR, None
    verdict.details["reason_code"] = "judge_uncertain"
    verdict.explanation = (f"Part of a tool result or retrieval was too long to show the model, and {', '.join(missing)} may be in it, "
                           "so no verdict is shown.")


async def _extract_and_decide(llm: LLMConfig, metric: Mapping[str, Any], data: dict[str, Any]) -> Verdict:
    """extract_code (contract §10): the model fills the fields, each proven by a quote, and the code alone decides."""
    try:
        values, proof, details = await extract(llm, metric, data, data_class="masked")
    except ContextTooLong:
        return Verdict(status=ScoreStatus.ERROR, details={"reason_code": "context_too_long", "judge_model": llm.describe()},
                       explanation="The conversation does not fit this judge model's context window. Nothing was cut to make it fit.")
    except Exception as exc:
        return Verdict(status=ScoreStatus.ERROR, explanation=f"Judge failed: {exc}", details={"judge_model": llm.describe()})
    verdict = _code_verdict(metric, await run_code(metric.get("code") or "", {**_code_data(data), "extracted": values}))
    _unread(verdict, metric, details)
    verdict.evidence = [*proof, *verdict.evidence]
    if cuts := [*details.pop("cuts", []), *verdict.details.get("cuts", [])]:
        details["cuts"] = cuts
    verdict.details = {**verdict.details, **details}
    return verdict


def _result(metric: Mapping[str, Any], verdict: Verdict) -> ScoreResult:
    eval_type = metric.get("eval_type") or EvalType.BINARY
    if verdict.value is not None and json_safe(verdict.value) != verdict.value:  # a library score that is NaN
        verdict.status, verdict.value = ScoreStatus.ERROR, None
        verdict.explanation = "The metric returned a value that is not a finite number."
    passed = passes(eval_type, verdict.value, metric.get("pass_condition")) if verdict.status == ScoreStatus.OK else None
    return {
        "metric_id": metric.get("id"),
        "metric_name": metric.get("name", ""),
        "metric_slug": metric.get("slug", ""),
        "metric_version": metric.get("version", 1),
        "metric_type": metric.get("type", ScoreMetricType.LLM_JUDGE),
        "eval_type": eval_type,
        "status": verdict.status,
        "value": verdict.value,
        "passed": passed,
        "explanation": verdict.explanation,
        "evidence": json_safe(verdict.evidence),
        "details": json_safe(verdict.details),
        "latency_ms": verdict.latency_ms,
    }


async def score_one(metric: Mapping[str, Any], data: dict[str, Any], llm: Optional[LLMConfig], llm_error: str = "") -> ScoreResult:
    """Evaluate one metric definition against one conversation. Pure: no database access."""
    started = time.monotonic()
    if (gate := await _gated(metric, data)) is not None:
        return _result(metric, gate)
    if metric.get("type") == MetricType.CUSTOM_CODE:
        verdict = _code_verdict(metric, await run_code(metric.get("code") or "", _code_data(data)))
    elif llm is None:
        verdict = Verdict(status=ScoreStatus.ERROR, explanation=llm_error or "No judge model is configured.")
    elif metric.get("type") == MetricType.EXTRACT_CODE:
        verdict = await _extract_and_decide(llm, metric, data)
    else:
        verdict = await judge(llm, metric, data, data_class="masked")
    verdict.latency_ms = verdict.latency_ms or int((time.monotonic() - started) * 1000)
    return _result(metric, verdict)


def _as_read(results: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Results as the metrics that read other metrics see them."""
    return {r["metric_slug"]: {"value": r["value"], "passed": r["passed"], "status": r["status"], "explanation": r["explanation"]} for r in results}


async def together(*calls: Awaitable[T]) -> list[T]:
    """asyncio.gather that leaves nothing running: when one call raises, the others are cancelled and waited for before the
    error goes on. A sandbox run left behind would be cancelled by asyncio.run's teardown, which then never returns."""
    tasks = [asyncio.ensure_future(c) for c in calls]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def score_all(metrics: Sequence[Mapping[str, Any]], data: dict[str, Any], llm_for: Callable[[Mapping[str, Any]], tuple[Optional[LLMConfig], str]],
                    on_result: Optional[Callable[[ScoreResult], None]] = None) -> list[ScoreResult]:
    """Two waves: independent metrics first, then the ones that read other metrics' results. The code metrics of a wave
    go to the sandbox in one request."""
    sem = asyncio.Semaphore(_PARALLEL)
    # The first request about a conversation writes the provider's prompt cache and the rest read it (contract §9.2), so
    # one request per model and prompt prefix goes ahead alone.
    cached: dict[tuple[str, str, bool], asyncio.Event] = {}

    def keep(result: ScoreResult) -> ScoreResult:
        if on_result:
            on_result(result)
        return result

    async def run(metric: Mapping[str, Any]) -> ScoreResult:
        llm, err = llm_for(metric)
        lead = None
        if llm is not None:
            prefix = (llm.provider, llm.model, bool(metric.get("uses_knowledge")))
            if prefix in cached:
                with contextlib.suppress(TimeoutError):  # a lead that hangs holds nobody back for good
                    await asyncio.wait_for(cached[prefix].wait(), LEAD_WAIT_S)
            else:
                lead = cached[prefix] = asyncio.Event()
        try:
            async with sem:
                result = await score_one(metric, data, llm, err)
        finally:
            if lead:
                lead.set()
        return keep(result)

    async def run_coded(coded: Sequence[Mapping[str, Any]]) -> list[ScoreResult]:
        async def gated(metric: Mapping[str, Any]) -> Optional[Verdict]:
            async with sem:
                return await _gated(metric, data)

        gates = await together(*(gated(m) for m in coded))
        rules = {str(i): m.get("code") or "" for i, (m, gate) in enumerate(zip(coded, gates)) if gate is None}
        started = time.monotonic()
        answers = await run_batch(rules, _code_data(data)) if rules else {}
        took = int((time.monotonic() - started) * 1000)
        out: list[ScoreResult] = []
        for i, (metric, gate) in enumerate(zip(coded, gates)):
            if gate is None:
                gate = _code_verdict(metric, answers[str(i)])
                gate.latency_ms = took
            out.append(keep(_result(metric, gate)))
        return out

    async def wave(of: Sequence[Mapping[str, Any]]) -> list[ScoreResult]:
        coded = [m for m in of if m.get("type") == MetricType.CUSTOM_CODE]
        ran, batched = await together(together(*(run(m) for m in of if m.get("type") != MetricType.CUSTOM_CODE)), run_coded(coded))
        return [*ran, *batched]

    second = [m for m in metrics if depends_on_metrics(m)]
    results = await wave([m for m in metrics if not depends_on_metrics(m)])
    if second:
        # Results already stored for this conversation (set by the caller when only some metrics are
        # being re-scored) stay visible; this pass's results replace them.
        data["metrics"] = {**(data.get("metrics") or {}), **_as_read(results)}
        results += await wave(second)
    order = {m.get("id"): i for i, m in enumerate(metrics)}
    return sorted(results, key=lambda r: order.get(r["metric_id"], 0))


def agent_metrics(db: Session, project_id: int, agent_id: Optional[int]) -> list[tuple[Metric, bool]]:
    """Every metric that can score this agent's calls, and whether it does. The one rule for scoring and the agent's Metrics tab.

    A metric written for one agent never applies to another's calls, or to unlinked ones. It is off when switched off
    for the project, switched off for this agent (AgentMetricOff), or project-wide while the agent is scored on its own
    metrics only (provider_config.eval_scope = "agent").
    """
    agent = db.get(Agent, agent_id) if agent_id else None
    own_only = bool(agent and (agent.provider_config or {}).get("eval_scope") == "agent")
    off = set(db.scalars(select(AgentMetricOff.metric_id).where(AgentMetricOff.agent_id == agent_id))) if agent_id else set()
    rows = db.scalars(select(Metric).where(Metric.project_id == project_id).order_by(Metric.id))
    return [(m, bool(m.enabled) and m.id not in off and not (own_only and not m.agent_id)) for m in rows if not m.agent_id or m.agent_id == agent_id]


def select_metrics(db: Session, project_id: int, *, agent_id: Optional[int], only_ids: Optional[list[int]] = None) -> list[Metric]:
    """The metrics to run on a call: every one switched on for the agent, or only those of them asked for by id.

    Asking for a metric by id never runs one that is off for this agent (switched off for the project or the agent,
    or project-wide while the agent is scored on its own metrics only), nor one written for another agent.
    """
    on = [m for m, is_on in agent_metrics(db, project_id, agent_id) if is_on]
    if only_ids is not None:
        wanted = set(only_ids)
        return [m for m in on if m.id in wanted]
    return on


def data_for_call(call: CallLog, agent: Optional[Agent]) -> dict[str, Any]:
    data = build_data(
        source="production",
        mode=conversations.channel_of(call),
        transcript=conversations.mirrored(call),
        duration_s=call.duration_s,
        ended_reason=call.ended_reason,
        agent=agent.as_dict() if agent else None,
        latency=call.latency,
        metadata=call.call_metadata,
        dynamic_variables=call.dynamic_variables,
        started_at=call.call_started_at,
    )
    data["is_contact_center"] = bool(agent and agent.provider == platform_ids.CONTACT_CENTER)
    return data


def add_context(db: Session, data: dict[str, Any], call: CallLog) -> CallContext:
    """Give `data` the prompt and knowledge the conversation ran on, as a later scoring reads them (contract §7)."""
    ran_on = context_for(db, call)
    data["agent_description"], data["knowledge"] = ran_on.agent_prompt, ran_on.knowledge
    data["agent_prompt"] = ran_on.agent_prompt  # what code reads as call.agent_prompt
    return ran_on


def add_steps(data: dict[str, Any], call: CallLog) -> None:
    """The stored steps, for the judge: retrievals and traced spans are among them, and the transcript holds neither."""
    if call.content_version:
        data["steps"] = analytics_store.read_steps([conversations.ref_of(call)])[call.id]


def judged_on(result: ScoreResult, ran_on: CallContext) -> None:
    result["details"] = {**result["details"], "context_sha256": ran_on.sha256, "context": ran_on.pinned}


def _add_guidance(db: Session, data: dict[str, Any], call: CallLog) -> dict[str, Any]:
    """What subject-matter experts taught the judge about this agent; the key is absent when there is nothing."""
    text = memory.guidance(db, call.project_id, call.agent_id, Audience.JUDGE)
    if text:
        data["sme_guidance"] = text
    return data


Resolver = Callable[[Mapping[str, Any]], tuple[Optional[LLMConfig], str]]  # a metric's judge model, or why there is none


def llm_resolver(db: Session, project: Project, metrics: Sequence[Mapping[str, Any]]) -> Resolver:
    """Resolve judge models up front so no database handle is held across awaits."""
    cache: dict[Any, tuple[Optional[LLMConfig], str]] = {}
    for m in metrics:
        if m.get("type") == MetricType.CUSTOM_CODE:
            continue
        override = m.get("model") or {}
        key = (override.get("provider"), override.get("model"))
        if key not in cache:
            try:
                cache[key] = (stack.judge_llm(db, project, override), "")
            except Exception as exc:
                cache[key] = (None, str(exc))
    return lambda m: cache.get(((m.get("model") or {}).get("provider"), (m.get("model") or {}).get("model")), (None, "No judge model is configured."))


async def _audio_delivery(call_id: int, project_id: int, cfg: LLMConfig, uri: str, agent_channel: str) -> list[TestCheck]:
    """What listening to the call's recording tells about the agent's delivery. Observed only, so nothing that goes wrong
    here reaches the conversation's status or outcome; a recording that cannot be read gives nothing."""
    try:
        size = await recording_store.size(uri)
        if size is None or size > MAX_BYTES:
            return []
        heard = await audio_judge.judge_audio(
            await recording_store.read(uri), model=audio_judge.OpenAIAudioModel(cfg), data_class="call_audio",
            agent_channel="left" if agent_channel == "left" else "right", allow_mono=True, allow_call_audio=True)
        checks = audio_judge.to_checks(heard)
        if settings.pii_masking:  # a reason may repeat what was said
            for check in checks:
                check["explanation"] = (await asyncio.to_thread(
                    intake_mask.mask_delivery, project_id, f"call-{call_id}-audio", check.get("explanation") or ""))[0]
        return checks
    except Exception as exc:  # noqa: BLE001 - the message may quote the call, so only its type is logged
        log.warning("conversation %s could not be listened to (%s)", call_id, type(exc).__name__)
        return []


async def evaluate_call(call_id: int, only_ids: Optional[list[int]] = None) -> Optional[bool]:
    """Score one conversation with its metrics (or only `only_ids`); True/False is whether it passed, None when it
    could not be decided (no pass rule, or a metric with one errored)."""
    with telemetry.job("score conversation", source="eval", call_id=call_id, metrics=",".join(map(str, only_ids or [])) or None):
        return await _evaluate_call(call_id, only_ids)


async def _evaluate_call(call_id: int, only_ids: Optional[list[int]]) -> Optional[bool]:
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if not call:
            return None
        telemetry.set_agent(call.agent_id)
        project = db.get_one(Project, call.project_id)
        agent = db.get(Agent, call.agent_id) if call.agent_id else None
        metrics = [metric_dict(m) for m in select_metrics(db, call.project_id, agent_id=call.agent_id, only_ids=only_ids)]
        data = data_for_call(call, agent)
        ran_on = add_context(db, data, call)
        scored_on = conversations.inputs_sha256(call)
        _add_guidance(db, data, call)
        if only_ids:
            data["metrics"] = stored_results(db, call_log_id=call_id)
        resolver = llm_resolver(db, project, metrics)
        project_id = call.project_id
        retry = call.status == CallStatus.FAILED and not only_ids  # its last scoring did not finish
        listen = None
        if (only_ids is None and call.environment != CallEnvironment.TEST and call.recording_path
                and settings.allow_audio_judging):
            try:
                if cfg := audio_judge.audio_model_config(db, project):
                    listen = (cfg, call.recording_path, str((call.call_metadata or {}).get("agent_channel") or ""))
            except Exception as exc:  # noqa: BLE001 - listening never stops the scoring
                log.warning("conversation %s: no audio model (%s)", call_id, type(exc).__name__)
        call.status = CallStatus.EVALUATING
    TENANT.set(str(project_id))  # the code sandbox shares its workers fairly between projects
    try:
        with session_scope() as db:
            call = db.get(CallLog, call_id)
            if call is None:
                return None
            conversations.ensure_in_clickhouse(db, call)
            add_steps(data, call)
            version, run_id = call.content_version, live_run(db, project_id, metrics)
            # under a run, a re-score's, a job that is tried again keeps what it already paid for
            done = scored_results(call, run_id, scored_on) if retry or runs.under() else []

        def arrived(result: ScoreResult) -> None:  # each verdict is kept as it arrives
            judged_on(result, ran_on)
            with session_scope() as db:
                if (now := db.get(CallLog, call_id)) is not None:
                    # the same inputs under a newer version (only the summary changed meanwhile) are still these
                    on = now.content_version if conversations.inputs_sha256(now) == scored_on else version
                    publish_results(db, now, [result], run_id, content_version=on, inputs_sha256=scored_on)

        had = {r["metric_id"] for r in done}
        if done:
            data["metrics"] = {**(data.get("metrics") or {}), **_as_read(done)}
        results = [*cast("list[ScoreResult]", done), *await score_all([m for m in metrics if m["id"] not in had], data, resolver, arrived)]
        heard = await _audio_delivery(call_id, project_id, *listen) if listen else []
    except Exception as exc:
        with session_scope() as db:
            call = db.get(CallLog, call_id)
            if call is not None:
                call.status, call.error = CallStatus.FAILED, str(exc)
        raise
    with session_scope() as db:
        call = db.get(CallLog, call_id)
        if call is None:
            log.info("Conversation %s was deleted while it was scored", call_id)
            return None
        mirror_results(db, call, results)
        reconcile_calls(db, [call_id])  # also drops results of metrics that stopped applying since the last run
        call = db.get_one(CallLog, call_id)
        success = call.success
        call.status = CallStatus.COMPLETED
        if not only_ids and "scores_stale" in (call.call_metadata or {}):
            # scored in full on the current transcript: the results are no longer from an earlier version of it
            call.call_metadata = {k: v for k, v in call.call_metadata.items() if k != "scores_stale"}
        if heard:
            call.call_metadata = {**(call.call_metadata or {}), "audio_delivery": heard}
    return success


def data_to_judge(db: Session, call: CallLog) -> tuple[dict[str, Any], CallContext]:
    """What a trial of a metric reads of a conversation: what scoring it would, but nothing is stored."""
    data = _add_guidance(db, data_for_call(call, db.get(Agent, call.agent_id) if call.agent_id else None), call)
    ran_on = add_context(db, data, call)
    add_steps(data, call)
    return data, ran_on


async def preview(project_id: int, draft: dict[str, Any], call_ids: list[int]) -> list[PreviewResult]:
    """Try a metric definition (saved or not) against chosen conversations without storing anything."""

    def read() -> tuple[list[tuple[int, dict[str, Any], CallContext, str]], Optional[LLMConfig], str]:
        targets: list[tuple[int, dict[str, Any], CallContext, str]] = []
        with session_scope() as db:
            project = db.get_one(Project, project_id)
            for cid in call_ids:
                call = db.get(CallLog, cid)
                if call and call.project_id == project_id:
                    data, ran_on = data_to_judge(db, call)
                    data["metrics"] = stored_results(db, call_log_id=cid)  # earlier results, for drafts that read other metrics
                    targets.append((cid, data, ran_on, f"Call {call.external_id or cid}"))
            llm, err = (None, "") if draft.get("type") == "custom_code" else llm_resolver(db, project, [draft])(draft)
        return targets, llm, err

    targets, llm, err = await asyncio.to_thread(read)  # it asks ClickHouse
    TENANT.set(str(project_id))
    sem = asyncio.Semaphore(_PARALLEL)

    async def one(cid: int, data: dict[str, Any], ran_on: CallContext, label: str) -> PreviewResult:
        async with sem:
            result = await score_one(draft, data, llm, err)
        judged_on(result, ran_on)
        return {"target": "call", "id": cid, "label": label, **result}

    return await together(*(one(*t) for t in targets))


def reconcile_all(db: Session, *, dry_run: bool = False, project_id: Optional[int] = None) -> dict[int, dict[str, Any]]:
    """reconcile_project on every project (or one): {project_id: {calls, scores_removed, passed_changed, verdicts_changed}}
    for the projects with something to change. Run by scripts/clean_stale_scores.py."""
    q = select(Project.id).order_by(Project.id)
    if project_id is not None:
        q = q.where(Project.id == project_id)
    report = {}
    for pid in db.scalars(q).all():
        row = reconcile_project(db, pid, dry_run=dry_run)
        if row["calls"]:
            report[pid] = row
    return report
