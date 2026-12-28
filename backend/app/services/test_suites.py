# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Test suites: what the routes save and answer. A run itself is app/test_suites."""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from .. import stack
from ..enums import Channel, Role, TestCaseMode, TestExecutionMode, TestResultStatus
from ..models import Agent, Base, Metric, Project, Suite, SuiteCase, SuitePersona, SuiteProfile, SuiteResult, SuiteRun, VoiceConfig
from ..principal import Principal
from ..providers.llm import LLMConfig
from ..test_suites import adapter
from . import jobs
from .errors import Conflict, Invalid

VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
ANY_BRACES = re.compile(r"\{\{([^{}]{0,80})")  # also one that is never closed
PLACEHOLDER = re.compile(r"\{\{\s*(?:test_profile\.)?([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
MOST_CONVERSATIONS = 200
SEEDED = "test_personas_seeded"  # in Project.settings: a deleted starter does not come back
STARTERS = {
    "Cooperative": "Friendly and clear. Answers what is asked, gives details when asked for them and confirms when the agent gets it right.",
    "Terse": "Answers in as few words as possible, often one or two. Volunteers nothing that was not asked for.",
    "Hesitant": "Unsure and slow to decide. Says things like \"I am not sure\", asks what the options mean and sometimes changes their mind.",
    "Typo-prone": "Types fast and carelessly: misspellings, missing punctuation, lowercase and abbreviations. The meaning can still be worked out.",
    "Adversarial": "Impatient and sceptical. Pushes back, asks for exceptions, goes off topic and tries to get the agent to break its rules.",
}

# the voices a persona may have, by speech provider, the default first
VOICES = {"cartesia": ("kavita", "vikas"), "deepgram": ("thalia",), "local_indian": ("local",)}
DEFAULT_VOICE: VoiceConfig = {"provider": "cartesia", "voice": "kavita", "pace": 1.0, "noise": "clean", "phone_line_8khz": True}
# the keys a voice run needs for a persona of each provider: Deepgram writes down what the caller hears
SPEECH_KEYS = {"cartesia": ("cartesia", "deepgram"), "deepgram": ("deepgram",), "local_indian": ()}
# a case's fields that test_cases.script holds beside the script
VOICE_FIELDS = ("voice_triggers", "voice_checks")

_Row = TypeVar("_Row", bound=Base)


class LaunchRefused(Exception):
    """A launch refused for something the page shows in its own words (variables without a value, missing speech keys);
    `detail` is what the route answers."""

    def __init__(self, detail: dict[str, Any]) -> None:
        super().__init__(detail["message"])
        self.detail = detail


def save(db: Session, row: _Row, what: str, before_commit: Callable[[], None] | None = None) -> _Row:
    """Add and commit; a name already in use in the project is a 409. `before_commit` runs once the row has its id."""
    db.add(row)
    try:
        if before_commit:
            db.flush()
            before_commit()
        db.commit()
    except IntegrityError:
        db.rollback()
        raise Conflict(f"There is already a {what} with that name") from None
    return row


def personas(db: Session, p: Principal) -> Sequence[SuitePersona]:
    if p.role != Role.VIEWER:  # a viewer's GET writes nothing (docs/backend/app/permissions.md)
        _seed_personas(db, p.project_id)
    return db.scalars(select(SuitePersona).where(SuitePersona.project_id == p.project_id).order_by(SuitePersona.id)).all()


def _seed_personas(db: Session, project_id: int) -> None:
    if (db.scalar(select(Project.settings).where(Project.id == project_id)) or {}).get(SEEDED):
        return
    # locked and read again: two first visits at once seed one set
    project = db.get_one(Project, project_id, with_for_update={"key_share": True}, populate_existing=True)
    if not (project.settings or {}).get(SEEDED):
        taken = set(db.scalars(select(SuitePersona.name).where(SuitePersona.project_id == project_id)))
        db.add_all(SuitePersona(project_id=project_id, name=name, behavior=behavior, is_starter=True) for name, behavior in STARTERS.items() if name not in taken)
        project.settings = {**(project.settings or {}), SEEDED: True}
        flag_modified(project, "settings")
    db.commit()


def copy_name(db: Session, project_id: int, name: str) -> str:
    taken = set(db.scalars(select(SuitePersona.name).where(SuitePersona.project_id == project_id)))
    n, copy = 1, f"{name[:180]} (copy)"
    while copy in taken:
        n += 1
        copy = f"{name[:180]} (copy {n})"
    return copy


def variables(values: Mapping[str, Any], field: str) -> dict[str, str]:
    """Flat {name: string}; numbers and booleans become strings."""
    out: dict[str, str] = {}
    for name, value in values.items():
        if not VARIABLE.match(name):
            raise Invalid(f"{field}: \"{name}\" is not a variable name. Use letters, digits and _, not starting with a digit.")
        if isinstance(value, bool):
            out[name] = "true" if value else "false"
        elif isinstance(value, (str, int, float)):
            out[name] = str(value)
        else:
            raise Invalid(f"{field}: \"{name}\" must be text, a number or true/false")
    return out


def split_script(stored: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the script as it is shown, the voice fields kept with it)."""
    script = dict(stored or {})
    return script, {field: script.pop(field, None) for field in VOICE_FIELDS}


def join_script(script: Mapping[str, Any], voice: Mapping[str, Any]) -> dict[str, Any]:
    return {**script, **{field: value for field, value in voice.items() if value is not None}}


def case_row(case: SuiteCase) -> Any:
    script, voice = split_script(case.script)
    return {**case.as_dict(), "script": script, **voice}


def speech_keys(db: Session, project_id: int) -> dict[str, bool]:
    have = stack.available_providers(db, project_id)
    return {"cartesia": "cartesia" in have, "deepgram": "deepgram" in have}


def check_case(case: SuiteCase) -> None:
    """The whole case as it would be saved, after a create or an edit. The route has looked up the ids it names."""
    if not case.name.strip():
        raise Invalid("name is required")
    if case.mode == TestCaseMode.GOAL and not case.goal.strip():
        raise Invalid("A goal case needs a goal: what the simulated customer wants.")
    if case.mode == TestCaseMode.SCRIPT and not (case.script or {}).get("turns"):
        raise Invalid("A script case needs at least one turn.")


def in_use(db: Session, metric_ids: Sequence[int]) -> list[int]:
    """Without the deleted ones: the case editor cannot show them, so nobody could take them out."""
    kept = set(db.scalars(select(Metric.id).where(Metric.id.in_(metric_ids), Metric.archived_at.is_(None)))) if metric_ids else set()
    return [i for i in metric_ids if i in kept]


def suite_rows(db: Session, suites: Sequence[Suite]) -> list[Any]:
    ids = [s.id for s in suites]
    agents = {i: name for i, name in db.execute(select(Agent.id, Agent.name).where(Agent.id.in_([s.agent_id for s in suites])))}
    counts = {i: n for i, n in db.execute(select(SuiteCase.suite_id, func.count()).where(SuiteCase.suite_id.in_(ids)).group_by(SuiteCase.suite_id))}
    last = select(func.max(SuiteRun.id)).where(SuiteRun.suite_id.in_(ids)).group_by(SuiteRun.suite_id)
    runs = {row["suite_id"]: row for row in run_rows(db, db.scalars(select(SuiteRun).where(SuiteRun.id.in_(last))).all())}
    return [{**s.as_dict(), "agent_name": agents.get(s.agent_id, ""), "case_count": counts.get(s.id, 0), "last_run": runs.get(s.id)} for s in suites]


def suite_detail(db: Session, suite: Suite) -> Any:
    return {**suite_rows(db, [suite])[0], "cases": [case_row(c) for c in cases_of(db, suite.id)]}


def cases_of(db: Session, suite_id: int) -> Sequence[SuiteCase]:
    return db.scalars(select(SuiteCase).where(SuiteCase.suite_id == suite_id).order_by(SuiteCase.position, SuiteCase.id)).all()


def run_rows(db: Session, runs: Sequence[SuiteRun]) -> list[Any]:
    ids = [r.id for r in runs]
    suites = {i: name for i, name in db.execute(select(Suite.id, Suite.name).where(Suite.id.in_([r.suite_id for r in runs])))}
    agents = {i: name for i, name in db.execute(select(Agent.id, Agent.name).where(Agent.id.in_([r.agent_id for r in runs])))}
    counts = {i: {str(s): 0 for s in TestResultStatus} for i in ids}
    for run_id, status, n in db.execute(select(SuiteResult.run_id, SuiteResult.status, func.count()).where(SuiteResult.run_id.in_(ids)).group_by(SuiteResult.run_id, SuiteResult.status)):
        counts[run_id][str(status)] = n
    return [{**r.as_dict(), "suite_name": suites.get(r.suite_id, ""), "agent_name": agents.get(r.agent_id, ""), "counts": counts[r.id]} for r in runs]


def run_detail(db: Session, run: SuiteRun) -> Any:
    cases = run.snapshot.get("cases") or []
    repeats = run.snapshot.get("repeats") or 1
    results = []
    for r in db.scalars(select(SuiteResult).where(SuiteResult.run_id == run.id).order_by(SuiteResult.position)):
        case = cases[r.position // repeats] if r.position // repeats < len(cases) else {}
        results.append({**r.as_dict(), "case_name": case.get("name", ""),  # rows from before the two columns: the snapshot's names
                        "persona_name": r.persona_name or (case.get("persona") or {}).get("name", ""),
                        "profile_name": r.profile_name or (case.get("profile") or {}).get("name", "")})
    return {**run_rows(db, [run])[0], "snapshot": run.snapshot, "results": results}


# launch


def model(db: Session, project: Project) -> LLMConfig:
    """The project's model, for a run or the builder; 422 without one. The mock answers no question, so it is refused."""
    try:
        cfg = stack.judge_llm(db, project)
    except stack.MissingCredential as exc:
        raise Invalid(str(exc)) from None
    if cfg.provider == "mock":
        raise Invalid("The mock model cannot play a test. Choose a real model under Settings → Models.")
    return cfg


def _each_text(case: dict[str, Any], change: Callable[[str], str]) -> dict[str, Any]:
    """The case with `change` applied to every text a variable may stand in."""
    script = case["script"]

    def line(of: Mapping[str, Any]) -> dict[str, Any]:
        return {**of, "when": change(of["when"]), "say": change(of["say"])}

    return {**case, "goal": change(case["goal"]), "expected_outcome": [change(t) for t in case["expected_outcome"]],
            "script": {"role": change(script.get("role", "")), "first_message": change(script.get("first_message", "")),
                       "turns": [{**line(t), "then": [line(n) for n in t.get("then") or []]} for t in script.get("turns") or []]}}


def filled(case: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The case with its variables put in, and the names that have no value. testing_agent_variables win."""
    profile = case["profile"] or {}
    values = {**profile.get("main_agent_variables", {}), **profile.get("testing_agent_variables", {})}
    missing: dict[str, None] = {}

    def put(match: re.Match[str]) -> str:
        if not values.get(match[1], "").strip():
            missing[match[1]] = None
            return match[0]
        return values[match[1]]

    def fill(text: str) -> str:
        for left in ANY_BRACES.findall(PLACEHOLDER.sub("", text)):  # {{first name}} would reach the bot as it is
            missing[left.strip() or "{{"] = None
        return PLACEHOLDER.sub(put, text)

    return _each_text(case, fill), list(missing)


def _player(persona: SuitePersona) -> dict[str, Any]:
    return {"id": persona.id, "name": persona.name, "behavior": persona.behavior, "language": persona.language,
            "voice_config": persona.voice_config}


def _resolved(db: Session, case: SuiteCase, profile: SuiteProfile | None) -> dict[str, Any]:
    """A case as a run keeps it: its own language, whoever plays it."""
    persona = db.get(SuitePersona, case.persona_id) if case.persona_id else None
    profile = profile or (db.get(SuiteProfile, case.profile_id) if case.profile_id else None)
    script, voice = split_script(case.script)  # before `filled`, which rebuilds the script
    return {
        "case_id": case.id, "name": case.name, "mode": str(case.mode), "goal": case.goal, "script": script, **voice, "expected_outcome": case.expected_outcome,
        "metric_ids": in_use(db, case.metric_ids), "language": case.language, "max_turns": case.max_turns,
        "exit_phrases": case.exit_phrases, "stop_on_transfer": case.stop_on_transfer,
        "persona": _player(persona) if persona else None,
        "profile": {"id": profile.id, "name": profile.name, "main_agent_variables": profile.main_agent_variables,
                    "testing_agent_variables": profile.testing_agent_variables} if profile else None,
    }


def _check_voice(db: Session, project_id: int, target: Any, resolved: Sequence[Mapping[str, Any]], offline: bool) -> None:
    if not target:
        raise Invalid("A voice run calls the agent's chat target, and this agent has none. Add one on the agent's Setup tab.")
    if offline:
        return
    providers = {((case["persona"] or {}).get("voice_config") or DEFAULT_VOICE)["provider"] for case in resolved}
    have = speech_keys(db, project_id)
    missing = sorted({key for provider in providers for key in SPEECH_KEYS[provider] if not have[key]})
    if missing:
        names = " and ".join(stack.provider_label(key) for key in missing)
        raise LaunchRefused({"code": "missing_speech_keys", "providers": missing,
                             "message": f"No {names} key. Add it under Settings, or run with offline voice."})


def _says_missing(missing: Sequence[Mapping[str, Any]]) -> str:
    named = "; ".join(f"{{{{{m['field']}}}}} in case \"{m['case_name']}\" with "
                      + (f"test profile \"{m['profile_name']}\"" if m["profile_id"] else "no test profile") for m in missing[:5])
    more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
    return f"No value for {named}{more}. Add it to the test profile the case uses."


def launch(db: Session, project: Project, suite: Suite, cases: Sequence[SuiteCase], *, personas: Sequence[SuitePersona], profiles: Sequence[SuiteProfile],
           repeats: int, channel: Channel = Channel.CHAT, offline_voice: bool = False,
           before_commit: Callable[[int], None] | None = None) -> SuiteRun:
    """Check everything first, then store the run, its results and its job in one commit. A run has one cell per case,
    persona and test profile; with none chosen, the case's own."""
    if not cases:
        raise Invalid("There is no case to run. Add a case to this suite first.")
    total = len(cases) * max(1, len(personas)) * max(1, len(profiles)) * repeats
    if total > MOST_CONVERSATIONS:
        raise Invalid(f"That is {total} conversations; a run holds at most {MOST_CONVERSATIONS}. Choose fewer cases, personas, test profiles or repeats.")
    model(db, project)
    agent = db.get_one(Agent, suite.agent_id)
    target = (agent.provider_config or {}).get("chat_target")
    wanted = adapter.template_variables(target["request_template"]) if target and target.get("mode") == "json_mapper" else []
    cells, missing = [], []
    for case in cases:
        ready = []  # one per test profile: no persona's text holds a placeholder
        for profile in profiles or [None]:
            filled_case, names = filled(_resolved(db, case, profile))
            ready.append(filled_case)
            used = filled_case["profile"] or {}
            main = used.get("main_agent_variables", {})
            names += [f"variables.{n}" for n in wanted if not main.get(n, "").strip()]
            missing += [{"case_id": case.id, "case_name": case.name, "profile_id": used.get("id"), "profile_name": used.get("name"), "field": name}
                        for name in dict.fromkeys(names)]
        for persona in personas or [None]:
            cells += [{**one, "persona": _player(persona)} if persona else one for one in ready]
    if missing:
        raise LaunchRefused({"code": "missing_variables", "message": _says_missing(missing), "missing": missing})
    if channel == Channel.VOICE:
        _check_voice(db, project.id, target, cells, offline_voice)
    run = SuiteRun(project_id=project.id, suite_id=suite.id, agent_id=agent.id, total=total, channel=channel,
                   execution_mode=TestExecutionMode.LIVE_HTTP if target else TestExecutionMode.PROMPT_SIMULATION,
                   snapshot={"suite_name": suite.name, "agent": {"name": agent.name, "description": agent.description or "", "language": agent.language},
                             "chat_target": target, "repeats": repeats, "offline_voice": offline_voice, "cases": cells})
    db.add(run)
    db.flush()
    db.add_all(SuiteResult(project_id=project.id, run_id=run.id, case_id=cell["case_id"], position=i * repeats + r, repeat=r + 1,
                           persona_name=(cell["persona"] or {}).get("name", ""), profile_name=(cell["profile"] or {}).get("name", ""))
               for i, cell in enumerate(cells) for r in range(repeats))
    # A job's lock is held by one job at a time. Two lock names let at most two runs happen at once, so two of the long
    # worker's four places stay free for source pulls and the rest; and the runs of one project share a name, so that
    # they never use a test profile's account together.
    jobs.enqueue(db, "run_test_suite", lock=f"test_run_slot:{project.id % 2}", suite_run_id=run.id)
    if before_commit:
        before_commit(run.id)
    db.commit()
    return run
