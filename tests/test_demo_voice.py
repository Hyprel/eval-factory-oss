# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Resetting and seeding the voice demo agent.

No ElevenLabs here: the client is a stub that records what it is asked to write, and the simulated call, the
platform's transcript and the judge are stubbed as in test_voice_uat. What is tested is that a reset removes
exactly the demo agent's loop data and nothing of a second agent in the same project, that ElevenLabs is
written first and a failed write leaves everything in place, that a dry run changes nothing, and that seeding
places one simulated call per scenario and reports the ones that failed.
"""
import hashlib
import importlib.util
import secrets
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from background import worker  # noqa: F401
from app.services import deletion, scoring
from app.services import recording as recording_service
from app import demo_voice, memory, stack, voicesim
from app.config import settings
from app.db import Base, engine, session_scope
from app.integrations.elevenlabs import ElevenLabsClient
from app.main import app
from app.models import (
    Agent,
    AgentVersion,
    CallLog,
    Issue,
    Memory,
    Metric,
    Project,
    Score,
    SimRun,
    SmeNote,
)
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from conftest import needs_script, sign_in
from held import Hold, Work

ROOT = Path(__file__).resolve().parent.parent


class StubElevenLabs:
    """Stands in for ElevenLabsClient: records each prompt write, and fails for the ids it is told to."""

    def __init__(self, fail_for=()):
        self.prompts: list[tuple[str, str]] = []
        self.fail_for = set(fail_for)

    async def set_system_prompt(self, agent_id, prompt):
        if agent_id in self.fail_for:
            raise RuntimeError("ElevenLabs returned 500")
        self.prompts.append((agent_id, prompt))
        return {}


class Untouchable:
    def __getattr__(self, name):
        raise AssertionError(f"ElevenLabs was called ({name}) during a dry run")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Nothing in this file may reach ElevenLabs, even by mistake."""
    async def refuse(*_a, **_k):
        raise AssertionError("a real ElevenLabs call was attempted")

    for name in ("set_system_prompt", "get_agent", "duplicate_agent", "create_agent"):
        monkeypatch.setattr(ElevenLabsClient, name, refuse)
    monkeypatch.setattr(voicesim, "place_call", refuse)
    monkeypatch.setattr(voicesim, "wait_for_conversation", refuse)


MADE: list[int] = []


@pytest.fixture(autouse=True)
def cleanup():
    """Agents made here are removed after each test, so other test files see the shared project as they left it."""
    yield
    while MADE:
        agent_id = MADE.pop()
        with session_scope() as db:
            agent = db.get(Agent, agent_id)
            if agent is not None:
                for call in db.scalars(select(CallLog).where(CallLog.agent_id == agent_id)).all():
                    Path(call.recording_path).unlink(missing_ok=True) if call.recording_path else None
                    db.delete(call)
                db.delete(agent)


def project_id(client) -> int:
    return client.get("/api/v1/auth/me").json()["project"]["id"]


def build_agent(pid: int, name: str, el_id: str, uat_id: str = "") -> int:
    """An agent with everything a run of the loop leaves behind: issues, four versions, simulated calls,
    conversations with scores and a recording, an expert note, a memory from it and an expert-check eval."""
    tag = secrets.token_hex(3)
    with session_scope() as db:
        cfg = {"agent_id": el_id, "sim_scenarios": demo_voice.SCENARIOS, "eval_scope": "agent", **({"uat": {"agent_id": uat_id}} if uat_id else {})}
        agent = Agent(project_id=pid, name=name, description="A fixed prompt", provider="elevenlabs", provider_config=cfg)
        db.add(agent)
        db.flush()
        metrics = [Metric(project_id=pid, agent_id=agent.id, name=n, slug=f"{s}_{tag}", prompt=p, category=c, pass_condition={"op": "==", "value": True})
                   for n, s, c, p in demo_voice.METRICS]
        db.add_all(metrics)
        for n, status, source in ((1, "retired", "manual"), (2, "draft", "fix"), (3, "live", "fix"), (4, "draft", "fix")):
            db.add(AgentVersion(project_id=pid, agent_id=agent.id, number=n, prompt=f"prompt v{n}", status=status, source=source))
        calls = []
        for i in range(3):
            call = CallLog(project_id=pid, agent_id=agent.id, source="elevenlabs", external_id=f"conv_{tag}_{i}", transcript=[{"role": "agent", "content": "Hi"}])
            db.add(call)
            db.flush()
            path = settings.recordings_dir / f"call-{call.id}.mp3"
            path.write_bytes(b"ID3" + b"\0" * 32)
            call.recording_path = str(path)
            db.add(Score(project_id=pid, call_log_id=call.id, metric_id=metrics[0].id, metric_name=metrics[0].name, status="ok", passed=False))
            calls.append(call)
        note = SmeNote(project_id=pid, agent_id=agent.id, call_log_id=calls[0].id, reason="Shared claim details before checking identity.")
        db.add(note)
        db.flush()
        check = Metric(project_id=pid, agent_id=agent.id, name="Expert check", slug=f"expert_check_{note.id}", prompt="x {{transcript}}", category="Expert")
        db.add(check)
        db.flush()
        db.add(Score(project_id=pid, call_log_id=calls[0].id, metric_id=check.id, metric_name=check.name, status="ok", passed=False))
        db.add(Memory(project_id=pid, agent_id=agent.id, text="Check identity first.", note_ids=[note.id]))
        db.add(Issue(project_id=pid, agent_id=agent.id, title="No identity check", cause=f"no_idv_{tag}", metric_id=metrics[0].id, metric_name=metrics[0].name,
                     status="verified", evidence=[{"call_id": calls[0].id, "quote": "", "span": "", "note": ""}]))
        db.add(SimRun(project_id=pid, agent_id=agent.id, environment="production", purpose="confirm", status="done", call_log_id=calls[1].id))
        MADE.append(agent.id)
        return agent.id


def counts(agent_id: int) -> dict:
    with session_scope() as db:
        call_ids = select(CallLog.id).where(CallLog.agent_id == agent_id)

        def n(model, *where):
            return db.scalar(select(func.count()).select_from(model).where(*where))

        return {
            "issues": n(Issue, Issue.agent_id == agent_id),
            "versions": n(AgentVersion, AgentVersion.agent_id == agent_id),
            "sims": n(SimRun, SimRun.agent_id == agent_id),
            "calls": n(CallLog, CallLog.agent_id == agent_id),
            "scores": n(Score, Score.call_log_id.in_(call_ids)),
            "notes": n(SmeNote, SmeNote.agent_id == agent_id),
            "memories": n(Memory, Memory.agent_id == agent_id),
            "metrics": n(Metric, Metric.agent_id == agent_id),
            "checks": n(Metric, Metric.agent_id == agent_id, Metric.slug.startswith("expert_check_")),
            "recordings": sum(1 for p in db.scalars(select(CallLog.recording_path).where(CallLog.agent_id == agent_id)) if p and Path(p).exists()),
        }


def snapshot() -> str:
    """Every row of every table, hashed: equal before and after means nothing changed."""
    h = hashlib.sha256()
    with engine.connect() as conn:
        for table in Base.metadata.sorted_tables:
            for row in conn.execute(text(f'SELECT * FROM "{table.name}" ORDER BY 1')):
                h.update(repr(tuple(row)).encode())
    return h.hexdigest()


def recording_paths(agent_id: int) -> list[Path]:
    with session_scope() as db:
        return [Path(p) for p in db.scalars(select(CallLog.recording_path).where(CallLog.agent_id == agent_id)) if p]


def recordings_scoped(plan: dict, elsewhere: Path) -> bool:
    return plan["delete"]["recording files"] == 3 and plan["keep"]["recording files outside this checkout's data/"] == 1 and elsewhere.exists()


FULL = {"issues": 1, "versions": 4, "sims": 1, "calls": 3, "scores": 4, "notes": 1, "memories": 1, "metrics": 5, "checks": 1, "recordings": 3}


async def test_reset_removes_only_this_agents_rows(client):
    pid = project_id(client)
    demo = build_agent(pid, f"Demo {secrets.token_hex(3)}", "el_prod_demo", "el_uat_demo")
    other = build_agent(pid, f"Other {secrets.token_hex(3)}", "el_prod_other", "el_uat_other")
    assert counts(demo) == FULL and counts(other) == FULL
    demo_files = recording_paths(demo)
    elsewhere = Path(tempfile.mkdtemp(prefix="other-checkout-")) / "call-1.mp3"  # a copied database can point at another checkout's files
    elsewhere.write_bytes(b"ID3" + b"\0" * 32)
    with session_scope() as db:
        db.add(CallLog(project_id=pid, agent_id=demo, source="elevenlabs", external_id=f"conv_elsewhere_{demo}", recording_path=str(elsewhere)))
    with session_scope() as db:
        other_before = {"agent": db.get(Agent, other).as_dict(), "versions": [v.as_dict() for v in db.scalars(select(AgentVersion).where(AgentVersion.agent_id == other))]}

    stub = StubElevenLabs()
    with session_scope() as db:
        plan = await demo_voice.apply_reset(db, db.get(Agent, demo), stub)
    assert recordings_scoped(plan, elsewhere)
    assert plan["delete"]["call_logs"] == 4 and plan["delete"]["issues"] == 1 and plan["delete"]["metrics (expert_check_*)"] == 1

    # ElevenLabs got the original prompt on the production agent and on its UAT copy, and on nothing else
    assert stub.prompts == [("el_prod_demo", demo_voice.PROMPT), ("el_uat_demo", demo_voice.PROMPT)]

    assert counts(demo) == {"issues": 0, "versions": 1, "sims": 0, "calls": 0, "scores": 0, "notes": 0, "memories": 0, "metrics": 4, "checks": 0, "recordings": 0}
    assert not any(p.exists() for p in demo_files)
    assert elsewhere.exists()
    with session_scope() as db:
        agent = db.get(Agent, demo)
        v = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == demo)).one()
        assert (v.number, v.prompt, v.status, v.source, v.released_at) == (1, demo_voice.PROMPT, "live", "manual", None)
        assert agent.description == demo_voice.PROMPT
        assert agent.provider_config["agent_id"] == "el_prod_demo" and agent.provider_config["uat"]["agent_id"] == "el_uat_demo"
        assert agent.provider_config["sim_scenarios"] == demo_voice.SCENARIOS
        assert sorted(m.name for m in db.scalars(select(Metric).where(Metric.agent_id == demo))) == sorted(m[0] for m in demo_voice.METRICS)

    # the second agent in the same project is exactly as it was
    assert counts(other) == FULL
    assert all(p.exists() for p in recording_paths(other))
    with session_scope() as db:
        assert db.get(Agent, other).as_dict() == other_before["agent"]
        assert [v.as_dict() for v in db.scalars(select(AgentVersion).where(AgentVersion.agent_id == other))] == other_before["versions"]


def test_a_check_that_appears_during_the_reset_goes_too(client, monkeypatch):
    """The reset has looked for checks; then an expert writes a note and the loop its check. The reset cannot begin its transaction again."""
    demo = build_agent(project_id(client), f"Demo {secrets.token_hex(3)}", "el_prod_late", "el_uat_late")
    hold, real = Hold(), deletion._lock_used

    def lock_used(*args, **kwargs):
        hold.wait()
        return real(*args, **kwargs)

    monkeypatch.setattr(deletion, "_lock_used", lock_used)

    async def reset():
        with session_scope() as db:
            await demo_voice.apply_reset(db, db.get(Agent, demo), StubElevenLabs())

    resetting = Work(reset)
    resetting.reaches(hold)
    with session_scope() as db:
        call = db.scalars(select(CallLog).where(CallLog.agent_id == demo).order_by(CallLog.id.desc())).first()
        db.add(SmeNote(project_id=call.project_id, agent_id=demo, call_log_id=call.id, reason="It did not say goodbye."))
        db.flush()
        assert len(memory.expert_checks(db, call)) == 1
    hold.go.set()
    resetting.end()
    left = counts(demo)
    assert (left["calls"], left["checks"], left["notes"], left["metrics"]) == (0, 0, 0, 4)


async def test_failed_elevenlabs_write_leaves_local_data(client):
    pid = project_id(client)
    demo = build_agent(pid, f"Demo {secrets.token_hex(3)}", "el_prod_fail", "el_uat_fail")
    before = snapshot()
    stub = StubElevenLabs(fail_for={"el_uat_fail"})
    with session_scope() as db:
        with pytest.raises(demo_voice.DemoError, match="Nothing was deleted locally"):
            await demo_voice.apply_reset(db, db.get(Agent, demo), stub)
    assert snapshot() == before
    assert counts(demo) == FULL
    assert stub.prompts == [("el_prod_fail", demo_voice.PROMPT)]  # production was written before the UAT copy failed; the error says so


@needs_script("create_voice_demo.py")
async def test_dry_run_changes_nothing(client, capsys, monkeypatch):
    """The script's --reset --dry-run on the demo agent: prints the plan, writes nothing, calls nothing."""
    with session_scope() as db:
        first = db.scalars(select(Project).order_by(Project.id)).first().id
    demo = build_agent(first, demo_voice.NAME, "el_prod_dry_1234", "el_uat_dry_5678")
    spec = importlib.util.spec_from_file_location("create_voice_demo", ROOT / "scripts" / "create_voice_demo.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "ElevenLabsClient", lambda *_a, **_k: Untouchable())
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no secret is needed for a dry run")))

    before = snapshot()
    await script.reset(dry_run=True, yes=False)
    await script.seed(dry_run=True)
    assert snapshot() == before
    assert counts(demo) == FULL
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "…1234" in out and "…5678" in out
    assert "el_prod_dry" not in out and "el_uat_dry" not in out  # ids masked to their last 4 characters
    assert repr(demo_voice.PROMPT[:80]) in out


@needs_script("create_voice_demo.py")
async def test_reset_without_confirmation_changes_nothing(client, monkeypatch, capsys):
    with session_scope() as db:
        first = db.scalars(select(Project).order_by(Project.id)).first().id
    build_agent(first, demo_voice.NAME, "el_prod_conf", "")
    spec = importlib.util.spec_from_file_location("create_voice_demo", ROOT / "scripts" / "create_voice_demo.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "ElevenLabsClient", lambda *_a, **_k: Untouchable())
    before = snapshot()
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda _p="": "Cedar Health")  # not the exact name
    with pytest.raises(SystemExit):
        await script.reset(dry_run=False, yes=False)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))  # piped: refused without --yes
    with pytest.raises(SystemExit):
        await script.reset(dry_run=False, yes=False)
    assert snapshot() == before


async def test_seed_places_three_calls_and_reports_failures(client, monkeypatch):
    pid = project_id(client)
    demo = build_agent(pid, f"Demo {secrets.token_hex(3)}", "el_prod_seed", "el_uat_seed")
    with session_scope() as db:
        start = db.scalar(select(func.max(SimRun.id))) or 0
    placed = []

    async def place_call(api_key, agent_id, next_line, *, variables=None, max_turns=8, max_seconds=240.0, voice="", log=lambda _m: None):
        placed.append(agent_id)
        return {"conversation_id": f"conv_{secrets.token_hex(5)}", "history": [], "ended_reason": "caller_hangup", "seconds": 5.0, "variables": variables}

    async def wait_for_conversation(client, conversation_id, log=lambda _m: None):
        with session_scope() as db:
            scenario = db.scalars(select(SimRun.scenario).where(SimRun.external_id == conversation_id)).first() or ""
        if "newborn" in scenario:
            raise voicesim.VoiceSimError("The line dropped")
        return {"conversation_id": conversation_id, "agent_id": "x", "status": "done", "metadata": {"call_duration_secs": 5},
                "transcript": [{"role": "agent", "message": "Your claim is on hold.", "time_in_call_secs": 0}, {"role": "user", "message": "Why?", "time_in_call_secs": 2}]}

    async def score(call_id):
        with session_scope() as db:
            call = db.get(CallLog, call_id)
            metric = db.scalars(select(Metric).where(Metric.agent_id == call.agent_id).order_by(Metric.id)).first()
            db.add(Score(project_id=call.project_id, call_log_id=call.id, metric_id=metric.id, metric_name=metric.name, status="ok", passed=False))
            call.success, call.status = False, "completed"

    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(voicesim, "place_call", place_call)
    monkeypatch.setattr(voicesim, "wait_for_conversation", wait_for_conversation)
    monkeypatch.setattr(scoring, "score_now", score)
    monkeypatch.setattr(scoring, "_score", lambda call_id, only_ids=None: score(call_id))
    monkeypatch.setattr(recording_service, "_fetch_recording", nothing)
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: SimpleNamespace(value="test-key"))

    lines: list[str] = []
    results = await demo_voice.seed(demo, on_line=lines.append)

    assert placed == ["el_prod_seed"] * 3  # the production agent, never the UAT copy
    with session_scope() as db:
        sims = db.scalars(select(SimRun).where(SimRun.agent_id == demo, SimRun.id > start).order_by(SimRun.id)).all()
        assert [s.scenario for s in sims] == [s["scenario"] for s in demo_voice.SCENARIOS]
        assert all((s.environment, s.purpose) == ("production", "manual") for s in sims)
    assert len(lines) == 3
    by_title = {r["title"]: r for r in results}
    assert by_title["Add my newborn to the policy"]["status"] == "failed" and "line dropped" in by_title["Add my newborn to the policy"]["error"]
    assert [r["status"] for r in results].count("done") == 2
    assert all(r["failed_metrics"] == ["Identity Verified First"] for r in results if r["status"] == "done")
    assert sum(line.startswith("[FAILED]") for line in lines) == 1


async def test_seed_reports_a_call_whose_agent_was_deleted_meanwhile(client, monkeypatch):
    demo = build_agent(project_id(client), f"Demo {secrets.token_hex(3)}", "el_prod_gone", "el_uat_gone")
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: SimpleNamespace(value="test-key"))

    async def run_sim(sim_id):
        with session_scope() as db:
            sim = db.get(SimRun, sim_id)
            if sim is not None:
                db.delete(sim)

    monkeypatch.setattr("app.services.sim_jobs.run_sim", run_sim)
    lines: list[str] = []
    results = await demo_voice.seed(demo, on_line=lines.append)
    assert [r["status"] for r in results] == ["failed"] * 3 and all("deleted" in r["error"] for r in results)
    assert all(line.startswith("[FAILED]") for line in lines)
