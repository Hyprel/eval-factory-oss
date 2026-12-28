# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The starter "Call Ended Cleanly" metric and the upgrade of projects' existing copies."""
import pytest
from app.config import settings
from app.db import session_scope
from app.eval import code_policy
from app.eval.builtin import RETIRED_STARTER_CODE, STARTER_METRICS
from app.eval.sandbox import run_code
from app.models import CallLog, Metric, MetricVersion, Project, Score
from app.seed import init_db, seed_project
from app.starter_upgrade import rescore_starter_calls, upgrade_starter_metrics
from sqlalchemy import select

KEY = "call_ended_cleanly"
NEW_CODE = next(s["code"] for s in STARTER_METRICS if s["builtin_key"] == KEY)
OLD_CODE = RETIRED_STARTER_CODE[KEY][0]


async def _verdict(reason):
    data = {} if reason is ... else {"call_end_reason": reason}
    out = await run_code(NEW_CODE, data)
    assert not out.get("error"), out
    return out["result"], out.get("explanation", "")


@pytest.mark.parametrize("reason", ["line-dropped", "call-dropped", "Dropped", "exceeded-max-duration", "Max duration exceeded",
                                    "silence-timed-out", "pipeline-error-openai-llm-failed", "twilio-failed-to-connect-call",
                                    "unresponsive", "max_turns"])
async def test_bad_endings_fail(reason):
    result, explanation = await _verdict(reason)
    assert result is False
    assert reason.lower() in explanation.lower()


@pytest.mark.parametrize("reason", ["customer-ended-call", "assistant-ended-call", "caller_hangup", "agent_hangup", "Call ended by remote party"])
async def test_normal_endings_pass(reason):
    result, _ = await _verdict(reason)
    assert result is True


@pytest.mark.parametrize("reason", ["", "   ", None, ...])
async def test_no_end_reason_is_not_scored(reason):
    result, explanation = await _verdict(reason)
    assert result is None  # the engine turns a None result into not_applicable
    assert "no end reason" in explanation.lower()


async def test_old_code_was_the_bug():
    """The retired code passed a dropped line and an empty reason: the copies the upgrade replaces."""
    assert (await run_code(OLD_CODE, {"call_end_reason": "line-dropped"}))["result"] is True
    assert (await run_code(OLD_CODE, {"call_end_reason": ""}))["result"] is True


def test_retired_starter_code_still_runs_when_custom_code_is_off(monkeypatch):
    """Copies not yet upgraded keep running on a server that runs only shipped code."""
    monkeypatch.setattr(settings, "allow_custom_code", False)
    assert code_policy.may_run(OLD_CODE)
    assert code_policy.may_run(NEW_CODE)


@pytest.fixture
def projects():
    """Three projects whose starter copy is: untouched old code, old code edited by a user, old code with CRLF/trailing
    whitespace (an editor round-trip, still unmodified)."""
    init_db()
    ids = {}
    with session_scope() as db:
        for label in ("untouched", "edited", "crlf"):
            p = Project(name=f"Starter {label}", settings={})
            db.add(p)
            db.flush()
            seed_project(db, p)
            m = db.scalars(select(Metric).where(Metric.project_id == p.id, Metric.builtin_key == KEY)).one()
            if label == "untouched":
                m.code = OLD_CODE
            elif label == "edited":
                m.code = OLD_CODE.replace("'failed'", "'failed', 'voicemail'")
            else:
                m.code = OLD_CODE.replace("\n", "  \r\n")
            m.role = "deciding"  # a person's choice: its fail then fails the conversation
            ids[label] = m.id
    return ids


def _metric(mid):
    with session_scope() as db:
        m = db.get(Metric, mid)
        versions = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == mid).order_by(MetricVersion.version)).all()
        return m.code, m.version, [(v.version, v.note, v.snapshot.get("code")) for v in versions]


def test_new_projects_get_the_new_code():
    init_db()
    with session_scope() as db:
        p = Project(name="Starter new", settings={})
        db.add(p)
        db.flush()
        seed_project(db, p)
        m = db.scalars(select(Metric).where(Metric.project_id == p.id, Metric.builtin_key == KEY)).one()
        assert m.code == NEW_CODE


def test_dry_run_changes_nothing(projects):
    with session_scope() as db:
        report = upgrade_starter_metrics(db, dry_run=True)
    assert {projects["untouched"], projects["crlf"]} <= set(report["upgraded"])
    assert projects["edited"] in report["skipped_modified"]
    code, version, versions = _metric(projects["untouched"])
    assert code == OLD_CODE and version == 1 and versions == []


def test_upgrade_replaces_unmodified_copies_only_and_is_idempotent(projects):
    with session_scope() as db:
        report = upgrade_starter_metrics(db)
    assert {projects["untouched"], projects["crlf"]} <= set(report["upgraded"])
    assert projects["edited"] in report["skipped_modified"]

    for label in ("untouched", "crlf"):
        code, version, versions = _metric(projects[label])
        assert code == NEW_CODE and version == 2
        assert [v[0] for v in versions] == [1, 2]
        assert versions[0][1] == "Original" and versions[0][2] != NEW_CODE  # the old code is kept, so it can be restored
        assert "no end reason is not scored" in versions[1][1] and versions[1][2] == NEW_CODE

    edited_code, edited_version, edited_versions = _metric(projects["edited"])
    assert "'voicemail'" in edited_code and edited_version == 1 and edited_versions == []

    with session_scope() as db:
        again = upgrade_starter_metrics(db)
    assert again["upgraded"] == []
    assert {projects["untouched"], projects["crlf"]} <= set(again["already_current"])
    assert _metric(projects["untouched"])[1] == 2  # no third version


def test_upgrade_keeps_existing_version_history(projects):
    """A copy with history (e.g. edited and then restored to the original) gets the next version number."""
    mid = projects["untouched"]
    with session_scope() as db:
        m = db.get(Metric, mid)
        m.version = 3
        db.add(MetricVersion(metric_id=mid, version=1, snapshot={"code": OLD_CODE}, note="Original"))
        db.add(MetricVersion(metric_id=mid, version=3, snapshot={"code": OLD_CODE}, note="Restored version 1"))
    with session_scope() as db:
        upgrade_starter_metrics(db)
    code, version, versions = _metric(mid)
    assert code == NEW_CODE and version == 4
    assert [v[0] for v in versions] == [1, 3, 4]


def test_rerun_leaves_a_restored_original_alone(projects):
    """A user who restores the old version after the upgrade chose it: a later run must not upgrade it again."""
    mid = projects["untouched"]
    with session_scope() as db:
        upgrade_starter_metrics(db)
    with session_scope() as db:  # what POST /metrics/{id}/versions/1/restore does
        m = db.get(Metric, mid)
        v1 = db.scalars(select(MetricVersion).where(MetricVersion.metric_id == mid, MetricVersion.version == 1)).one()
        m.code = v1.snapshot["code"]
        m.version += 1
        db.add(MetricVersion(metric_id=mid, version=m.version, snapshot=v1.snapshot, note="Restored version 1"))
    with session_scope() as db:
        report = upgrade_starter_metrics(db)
    assert mid in report["previously_upgraded"] and mid not in report["upgraded"]
    code, version, _ = _metric(mid)
    assert code == OLD_CODE and version == 3


def _scored_call(project_id, metric_id, reason, *, passed=True):
    """A call scored by the old code: stored as passed, whatever its end reason."""
    with session_scope() as db:
        call = CallLog(project_id=project_id, source="api", external_id=f"vb027-{reason}-{metric_id}-{id(object())}", status="completed",
                       transcript=[{"role": "agent", "content": "Hello", "start_time": 0}], ended_reason=reason, success=passed)
        db.add(call)
        db.flush()
        m = db.get(Metric, metric_id)
        db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=metric_id, metric_name=m.name, metric_slug=m.slug,
                     metric_type="custom_code", eval_type="binary", status="ok", value=True, passed=passed,
                     explanation=f"Call ended with '{reason}'."))
        return call.id


def _call(cid):
    with session_scope() as db:
        call = db.get(CallLog, cid)
        s = db.scalars(select(Score).where(Score.call_log_id == cid)).one()
        return call.success, s.status, s.passed


async def test_rescore_corrects_stored_calls(projects):
    with session_scope() as db:
        pid = {k: db.get(Metric, v).project_id for k, v in projects.items()}
    dropped = _scored_call(pid["untouched"], projects["untouched"], "line-dropped")
    clean = _scored_call(pid["untouched"], projects["untouched"], "customer-ended-call")
    empty = _scored_call(pid["crlf"], projects["crlf"], "")
    edited = _scored_call(pid["edited"], projects["edited"], "line-dropped")

    with session_scope() as db:
        dry = upgrade_starter_metrics(db, dry_run=True)
    counts = await rescore_starter_calls(dry, dry_run=True)
    assert counts["calls"] >= 3 and counts["rescored"] == 0
    assert _call(dropped) == (True, "ok", True)  # dry run: nothing written

    with session_scope() as db:
        report = upgrade_starter_metrics(db)
    counts = await rescore_starter_calls(report)
    assert counts["rescored"] >= 3 and counts["errors"] == 0
    assert _call(dropped) == (False, "ok", False)
    assert _call(clean) == (True, "ok", True)
    assert _call(empty) == (None, "not_applicable", None)
    assert _call(edited) == (True, "ok", True)  # an edited copy is neither upgraded nor re-scored


async def test_rescore_leaves_simulated_check_calls_alone(projects):
    """A replayed check's stored result (e.g. not applicable for timing) is not overwritten by a plain re-score."""
    with session_scope() as db:
        pid = db.get(Metric, projects["untouched"]).project_id
    sim = _scored_call(pid, projects["untouched"], "line-dropped")
    with session_scope() as db:
        db.get(CallLog, sim).environment = "simulation"
    with session_scope() as db:
        report = upgrade_starter_metrics(db)
    await rescore_starter_calls(report)
    assert _call(sim) == (True, "ok", True)  # untouched: still the stored result
