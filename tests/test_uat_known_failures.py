"""UAT regressions: a check that already has its own unfixed root cause does not block a fix for something else."""
import secrets

from app.db import session_scope
from app.models import Agent, AgentVersion, CallLog, Issue, Metric, Project, Score
from app.services.sim_jobs import _verdicts
from app.seed import init_db


def _score(db, pid, call, metric, passed):
    db.add(Score(project_id=pid, call_log_id=call.id, metric_id=metric.id, metric_name=metric.name, status="ok", passed=passed))


def test_known_failing_check_is_not_a_regression_but_a_new_one_is():
    init_db()
    tag = secrets.token_hex(3)
    with session_scope() as db:
        project = Project(name=f"UAT {tag}", settings={})
        db.add(project)
        db.flush()
        pid = project.id
        agent = Agent(project_id=pid, name="A", provider="mock")
        db.add(agent)
        db.flush()
        target, known, other = (Metric(project_id=pid, agent_id=agent.id, name=f"{n} {tag}", slug=f"{n}_{tag}", type="custom_code", eval_type="binary", code="result = True")
                                for n in ("target", "known", "other"))
        db.add_all([target, known, other])
        old, new = CallLog(project_id=pid, agent_id=agent.id, source="api", external_id=f"old-{tag}"), CallLog(project_id=pid, agent_id=agent.id, source="api", external_id=f"new-{tag}")
        db.add_all([old, new])
        db.flush()
        fixing = Issue(project_id=pid, agent_id=agent.id, title="target", cause=f"t-{tag}", metric_id=target.id, metric_name=target.name, status="open", evidence=[{"call_id": old.id, "quote": "", "span": "", "note": ""}])
        tracked = Issue(project_id=pid, agent_id=agent.id, title="known", cause=f"k-{tag}", metric_id=known.id, metric_name=known.name, status="escalated", evidence=[])
        db.add_all([fixing, tracked])
        db.flush()
        version = AgentVersion(project_id=pid, agent_id=agent.id, number=2, prompt="p", issue_ids=[fixing.id])
        db.add(version)
        _score(db, pid, old, target, False)
        _score(db, pid, old, known, True)
        _score(db, pid, old, other, True)
        _score(db, pid, new, target, True)
        _score(db, pid, new, known, False)  # fails, but it has its own root cause
        _score(db, pid, new, other, True)
        db.flush()
        rows, regressions = _verdicts(db, version, [(old.id, new.id)])
        assert rows[0]["passed"] == 1 and regressions == []

        db.query(Score).filter(Score.call_log_id == new.id, Score.metric_id == other.id).update({"passed": False})
        db.flush()
        _, regressions = _verdicts(db, version, [(old.id, new.id)])
        assert [r["metric_name"] for r in regressions] == [other.name]
