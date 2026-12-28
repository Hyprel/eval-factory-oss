# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for Test suites V1.1, section 1, "Matrix runs": the
cells of a run and their order, the V1 bodies, the limit of 200, the preflight over every (case, profile), the names kept
with each result, the migration, one conversation per test profile at a time, one run per project at a time and at most
two test-suite jobs at once."""
import asyncio
import itertools
import re
import threading
import time
from collections.abc import Callable

from alembic import command
from app import migrate as migrations
from app import tasks
from app.db import session_scope
from app.services import jobs
from procrastinate.worker import Worker
from test_b2_1_support import stores  # noqa: F401  (a database of the test's own)
from test_suites_support import FEE_REPLY, Clinic, bot, client, clinic, empty_queue, model, sql  # noqa: F401


def ordered(run: dict) -> list[dict]:
    return sorted(run["results"], key=lambda r: r["position"])


def cells(run: dict) -> list[tuple]:
    return [(r["case_id"], r["persona_name"], r["profile_name"], r["repeat"]) for r in ordered(run)]


def snapshot_names(run: dict) -> list[tuple[str, str]]:
    """(persona, profile) of each result as `cases[position // repeats]` of the snapshot says."""
    cases, repeats = run["snapshot"]["cases"], run["snapshot"]["repeats"]
    return [((cases[r["position"] // repeats]["persona"] or {}).get("name", ""),
             (cases[r["position"] // repeats]["profile"] or {}).get("name", "")) for r in ordered(run)]


def nothing_started(clinic) -> None:
    assert (clinic.count("test_suite_runs"), clinic.count("test_run_results")) == (0, 0)
    assert sql("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'run_test_suite'")[0][0] == 0


def missing_rows(response) -> list[tuple]:
    assert response.status_code == 422, (response.status_code, response.text[:600])
    detail = response.json()["detail"]
    assert detail["code"] == "missing_variables", detail
    return [(m["case_id"], m["profile_id"], m["field"]) for m in detail["missing"]]


# cells

def test_a_matrix_runs_every_cell_in_the_order_case_persona_profile_repeat(clinic, bot, model):
    pharmacy = bot(lambda r: {"content": f"SERVED {r['body']['variables']['who']}. {FEE_REPLY}"})
    suite = clinic.suite(clinic.live_agent(pharmacy))
    plain = model._reply

    def as_persona(kind, said, body):  # the simulated customer says which persona it was told to be
        if kind == "simulator" and (told := re.findall(r"PERSONA-[A-Z]+", said)):
            model.caller_line = f"I am {told[-1]} and want to cancel."
        return plain(kind, said, body)

    model._reply = as_persona
    first = clinic.case(suite, "Created first")
    second = clinic.case(suite, "Created second")
    clinic.ok(clinic.patch(f"/test-cases/{first}", {"position": 9}))  # suite order is not the order of creation
    ann = clinic.persona("PERSONA-ANN", name="Ann")
    ben = clinic.persona("PERSONA-BEN", name="Ben")
    asha = clinic.profile(main={"who": "asha"}, name="Asha")
    ravi = clinic.profile(main={"who": "ravi"}, name="Ravi")

    run = clinic.run(suite, case_ids=[first, second], persona_ids=[ben, ann], profile_ids=[ravi, asha], repeats=2)
    expected = list(itertools.product([second, first], ["Ben", "Ann"], ["Ravi", "Asha"], [1, 2]))
    assert run["total"] == 16 == len(run["results"]), run["total"]
    assert cells(run) == expected, "case in suite order, then persona and profile as sent, then repeat"
    assert [r["position"] for r in ordered(run)] == list(range(16))
    assert len(run["snapshot"]["cases"]) == 8, "one entry per cell"
    assert snapshot_names(run) == [(persona, profile) for _, persona, profile, _ in expected]
    assert run["status"] == "completed", run["error"]
    for result, (_, persona, profile, _repeat) in zip(ordered(run), expected):
        said = [t["content"] for t in clinic.transcript(result)]
        assert said[0] == f"I am PERSONA-{persona.upper()} and want to cancel.", (result["position"], said)
        assert said[1].startswith(f"SERVED {profile.lower()}."), (result["position"], said)


def test_each_cell_is_filled_from_its_own_profile(clinic, bot):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    clinic.script(suite, "I am {{who}}, booking {{ref}}.", max_turns=1)
    asha = clinic.profile(main={"ref": "A-1"}, testing={"who": "Asha"})
    ravi = clinic.profile(main={"ref": "R-2"}, testing={"who": "Ravi"})

    run = clinic.run(suite, profile_ids=[ravi, asha])
    assert [c["script"]["first_message"] for c in run["snapshot"]["cases"]] == ["I am Ravi, booking R-2.", "I am Asha, booking A-1."]
    assert sorted((r["body"]["message"], r["body"]["variables"]["ref"]) for r in pharmacy.seen) == \
        [("I am Asha, booking A-1.", "A-1"), ("I am Ravi, booking R-2.", "R-2")]


def test_an_empty_list_means_each_cases_own_and_a_repeated_id_counts_once(clinic):
    suite = clinic.suite(clinic.agent())
    ann, ben, cat = (clinic.persona(f"Behaves as {n}.", name=n) for n in ("Ann", "Ben", "Cat"))
    asha, ravi = clinic.profile(name="Asha"), clinic.profile(name="Ravi")
    one = clinic.case(suite, "one", persona_id=ann, profile_id=asha)
    two = clinic.case(suite, "two", persona_id=ben)

    def launched(**body) -> dict:
        return clinic.detail(clinic.ok(clinic.launch(suite, **body))["id"])

    own = launched(persona_ids=[], profile_ids=[])
    assert own["total"] == 2 and cells(own) == [(one, "Ann", "Asha", 1), (two, "Ben", "", 1)], cells(own)

    some = launched(profile_ids=[ravi, asha])  # personas: each case's own
    assert cells(some) == [(one, "Ann", "Ravi", 1), (one, "Ann", "Asha", 1), (two, "Ben", "Ravi", 1), (two, "Ben", "Asha", 1)], cells(some)
    assert some["total"] == 4

    twice = launched(persona_ids=[cat, ann, cat, ann], profile_ids=[ravi, ravi], case_ids=[one])
    assert twice["total"] == 2 and cells(twice) == [(one, "Cat", "Ravi", 1), (one, "Ann", "Ravi", 1)], cells(twice)
    assert clinic.count("test_run_results") == 2 + 4 + 2


def test_a_v1_body_behaves_as_before(clinic):
    """persona_id and profile_id, or nothing: the V1 launch."""
    suite = clinic.suite(clinic.agent())
    ann, ben = clinic.persona("Behaves as Ann.", name="Ann"), clinic.persona("Behaves as Ben.", name="Ben")
    asha, ravi = clinic.profile(name="Asha"), clinic.profile(name="Ravi")
    one = clinic.case(suite, "one", persona_id=ann, profile_id=asha)
    two = clinic.case(suite, "two")

    def launched(**body) -> dict:
        return clinic.detail(clinic.ok(clinic.launch(suite, **body))["id"])

    nothing = launched()
    assert nothing["total"] == 2 and cells(nothing) == [(one, "Ann", "Asha", 1), (two, "", "", 1)], cells(nothing)
    chosen = launched(persona_id=ben, profile_id=ravi, repeats=2)
    assert chosen["total"] == 4
    assert cells(chosen) == [(one, "Ben", "Ravi", 1), (one, "Ben", "Ravi", 2), (two, "Ben", "Ravi", 1), (two, "Ben", "Ravi", 2)]
    assert snapshot_names(chosen) == [("Ben", "Ravi")] * 4 and len(chosen["snapshot"]["cases"]) == 2
    single = launched(persona_id=ben, persona_ids=[], profile_id=ravi, profile_ids=[])  # an empty list is not "both"
    assert cells(single) == [(one, "Ben", "Ravi", 1), (two, "Ben", "Ravi", 1)], cells(single)


def test_the_single_form_and_a_list_together_are_422(clinic):
    suite = clinic.suite(clinic.agent())
    clinic.case(suite)
    persona, other_persona = clinic.persona("One."), clinic.persona("Two.")
    profile, other_profile = clinic.profile(), clinic.profile()
    for body in ({"persona_id": persona, "persona_ids": [other_persona]}, {"persona_id": persona, "persona_ids": [persona]},
                 {"profile_id": profile, "profile_ids": [other_profile]}, {"profile_id": profile, "profile_ids": [profile]}):
        refused = clinic.launch(suite, **body)
        assert refused.status_code == 422, (body, refused.status_code, refused.text[:400])
    nothing_started(clinic)


def test_an_id_of_another_project_is_404(client, model):
    empty_queue()
    owner, stranger = Clinic(client, model), Clinic(client, model)
    theirs_persona, theirs_profile = owner.persona("Theirs."), owner.profile()
    suite = stranger.suite(stranger.agent())
    stranger.case(suite)
    persona, profile = stranger.persona("Mine."), stranger.profile()
    for body in ({"persona_ids": [theirs_persona]}, {"persona_ids": [persona, theirs_persona]}, {"profile_ids": [theirs_profile]},
                 {"profile_ids": [profile, theirs_profile]}, {"persona_ids": [99999999]}, {"profile_ids": [99999999]}):
        refused = stranger.launch(suite, **body)
        assert refused.status_code == 404, (body, refused.status_code, refused.text[:400])
    nothing_started(stranger)
    empty_queue()


# the limit

def test_exactly_200_conversations_are_accepted_and_more_are_refused(clinic):
    suite = clinic.suite(clinic.agent())
    cases = [clinic.case(suite, f"case {i:02d}") for i in range(2)]
    personas = [clinic.persona(f"Behaviour {i}.") for i in range(5)]
    profiles = [clinic.profile() for _ in range(5)]

    refused = clinic.launch(suite, persona_ids=personas, profile_ids=profiles, repeats=5)  # 2 x 5 x 5 x 5
    assert refused.status_code == 422, (refused.status_code, refused.text[:400])
    sentence = refused.json()["detail"]
    assert isinstance(sentence, str) and re.search(r"\b250\b", sentence) and re.search(r"\b200\b", sentence), sentence
    nothing_started(clinic)

    accepted = clinic.ok(clinic.launch(suite, case_ids=cases, persona_ids=personas[:4], profile_ids=profiles, repeats=5))
    assert accepted["total"] == 200 and clinic.count("test_run_results") == 200


def test_201_conversations_are_refused_and_nothing_is_stored_or_queued(clinic):
    suite = clinic.suite(clinic.agent())
    for i in range(67):
        clinic.case(suite, f"case {i:02d}")
    personas = [clinic.persona(f"Behaviour {i}.") for i in range(3)]

    refused = clinic.launch(suite, persona_ids=personas)
    assert refused.status_code == 422, (refused.status_code, refused.text[:400])
    sentence = refused.json()["detail"]
    assert isinstance(sentence, str) and re.search(r"\b201\b", sentence) and re.search(r"\b200\b", sentence), sentence
    nothing_started(clinic)


# preflight

def test_preflight_has_one_row_per_case_profile_and_field_however_many_personas(clinic, bot):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    one = clinic.case(suite, "Cancel inside a day", goal="Cancel {{ref}} for {{who}}.")
    two = clinic.case(suite, "Move a visit", goal="Move {{ref}}.")
    personas = [clinic.persona(f"Behaviour {i}.") for i in range(3)]
    full = clinic.profile(main={"ref": "A-1", "who": "Asha"}, name="Asha full")
    hollow = clinic.profile(testing={"other": "x"}, name="Ravi hollow")

    refused = clinic.launch(suite, persona_ids=personas, profile_ids=[full, hollow], repeats=2)
    rows = missing_rows(refused)
    assert sorted(rows) == sorted([(one, hollow, "ref"), (one, hollow, "who"), (two, hollow, "ref")]), rows
    message = refused.json()["detail"]["message"]
    assert "Ravi hollow" in message and "Cancel inside a day" in message and "Move a visit" in message, message
    assert "Asha full" not in message, message
    nothing_started(clinic)
    assert pharmacy.seen == []


def test_the_preflight_message_names_the_first_five_and_counts_the_rest(clinic):
    suite = clinic.suite(clinic.agent())
    cases = {clinic.case(suite, f"Visit-{name}", goal="Cancel {{ref}}."): f"Visit-{name}" for name in ("alpha", "bravo", "charlie")}
    profiles = {clinic.profile(name=f"Patient-{name}"): f"Patient-{name}" for name in ("kilo", "lima", "mike")}

    refused = clinic.launch(suite, profile_ids=list(profiles))
    rows = missing_rows(refused)
    assert sorted(rows) == sorted((c, p, "ref") for c in cases for p in profiles), rows
    message = refused.json()["detail"]["message"]
    assert re.search(r"\b4 more\b", message), message
    first_five = [(cases[c], profiles[p]) for c, p, _ in rows[:5]]
    for case_name, profile_name in first_five:
        assert case_name in message and profile_name in message, (case_name, profile_name, message)
    for c, p, _ in rows[5:]:
        for name, shown in ((cases[c], [n for n, _ in first_five]), (profiles[p], [n for _, n in first_five])):
            if name not in shown:
                assert name not in message, f"only the first five are named: {message}"
    nothing_started(clinic)


def mapped(clinic, bot_url: str, template: dict) -> int:
    agent = clinic.agent()
    clinic.target(agent, bot_url, mode="json_mapper", request_template=template, reply_path="content")
    return agent


def test_a_json_mapper_template_needs_its_variables_among_the_main_ones(clinic, bot):
    pharmacy = bot()
    suite = clinic.suite(mapped(clinic, pharmacy.url, {"q": "{{message}}", "who": "{{variables.customer_id}}", "n": "Ref: {{variables.ref}}."}))
    case = clinic.case(suite, "Cancel a visit")
    testing_only = clinic.profile(main={"ref": "  "}, testing={"customer_id": "C-1", "ref": "A-1"}, name="Testing only")
    good = clinic.profile(main={"customer_id": "C-2", "ref": "A-2"}, name="Complete")
    personas = [clinic.persona("One."), clinic.persona("Two.")]

    refused = clinic.launch(suite, profile_ids=[good, testing_only], persona_ids=personas)
    rows = missing_rows(refused)
    assert sorted(rows) == [(case, testing_only, "variables.customer_id"), (case, testing_only, "variables.ref")], rows
    assert "Testing only" in refused.json()["detail"]["message"]
    nothing_started(clinic)

    bare = missing_rows(clinic.launch(suite))  # no profile at all
    assert sorted(bare, key=str) == [(case, None, "variables.customer_id"), (case, None, "variables.ref")], bare
    nothing_started(clinic)

    assert clinic.ok(clinic.launch(suite, profile_id=good))["total"] == 1
    assert pharmacy.seen == []


# the names kept with each result

def test_the_names_are_kept_at_launch_and_a_v1_row_reads_them_from_the_snapshot(clinic):
    suite = clinic.suite(clinic.agent())
    ann = clinic.persona("Behaves as Ann.", name="Ann")
    asha = clinic.profile(name="Asha")
    clinic.case(suite, "Cancel")
    clinic.case(suite, "Move")
    run_id = clinic.ok(clinic.launch(suite, persona_ids=[ann], profile_ids=[asha]))["id"]
    kept = sql("SELECT persona_name, profile_name FROM test_run_results WHERE run_id = :r", r=run_id)
    assert [tuple(r) for r in kept] == [("Ann", "Asha")] * 2, kept
    bare = clinic.ok(clinic.launch(suite))["id"]  # no persona and no profile anywhere
    assert [tuple(r) for r in sql("SELECT persona_name, profile_name FROM test_run_results WHERE run_id = :r", r=bare)] == [("", "")] * 2

    clinic.ok(clinic.patch(f"/test-personas/{ann}", {"name": "Annabel"}))
    clinic.ok(clinic.delete(f"/test-profiles/{asha}"))
    assert [(r["persona_name"], r["profile_name"]) for r in clinic.detail(run_id)["results"]] == [("Ann", "Asha")] * 2
    sql("UPDATE test_run_results SET persona_name = '', profile_name = '' WHERE run_id = :r", r=run_id)  # as a V1 row is
    assert [(r["persona_name"], r["profile_name"]) for r in clinic.detail(run_id)["results"]] == [("Ann", "Asha")] * 2


def test_the_migration_adds_the_names_to_a_database_that_has_results(stores):  # noqa: F811
    stores.upgrade_to("c3f1a0b2d409")
    project = stores.project()
    agent = _insert_agent(stores, project)
    suite = stores.one("INSERT INTO test_suites (project_id, agent_id, name, description, created_at, updated_at) "
                       "VALUES (:p, :a, 'Cancellations', '', now(), now()) RETURNING id", p=project, a=agent)
    run = stores.one("INSERT INTO test_suite_runs (project_id, suite_id, agent_id, status, execution_mode, channel, snapshot, total, error, created_at) "
                     "VALUES (:p, :s, :a, 'completed', 'live_http', 'chat', '{}', 1, '', now()) RETURNING id", p=project, s=suite, a=agent)
    insert = ("INSERT INTO test_run_results (project_id, run_id, position, repeat, status, checks, metrics, error, created_at) "
              "VALUES (:p, :r, :n, 1, 'pass', '[]', '{}', '', now())")
    stores.sql(insert, p=project, r=run, n=0)

    stores.upgrade_to("c3f1a0b2d410")
    assert stores.sql("SELECT version_num FROM alembic_version")[0][0] == "c3f1a0b2d410"
    stores.sql(insert, p=project, r=run, n=1)  # the release before this one leaves the columns out
    assert [tuple(r) for r in stores.sql("SELECT position, status, persona_name, profile_name FROM test_run_results ORDER BY position")] == \
        [(0, "pass", "", ""), (1, "pass", "", "")]
    columns = stores.sql("SELECT column_name, data_type, character_maximum_length, is_nullable, column_default FROM information_schema.columns "
                         "WHERE table_name = 'test_run_results' AND column_name IN ('persona_name', 'profile_name') ORDER BY column_name")
    assert [(c.column_name, c.data_type, c.character_maximum_length, c.is_nullable) for c in columns] == \
        [("persona_name", "character varying", 200, "NO"), ("profile_name", "character varying", 200, "NO")]
    assert all(c.column_default and c.column_default.startswith("''") for c in columns), columns
    migrations.migrate(stores.engine)
    with stores.engine.begin() as conn:
        command.check(migrations.alembic_config(conn))  # models.py and the migrations agree


def _insert_agent(stores, project: int) -> int:  # noqa: F811
    """One agents row, with an empty value of the right type in every column that needs one."""
    rows = stores.sql("SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'agents' AND is_nullable = 'NO' "
                      "AND column_default IS NULL AND column_name NOT IN ('id', 'project_id', 'name')")
    empty = {"json": "'{}'", "jsonb": "'{}'", "boolean": "false", "integer": "0", "timestamp with time zone": "now()", "double precision": "0"}
    names = ", ".join(f'"{r[0]}"' for r in rows)
    values = ", ".join(empty.get(r[1], "''") for r in rows)
    return stores.one(f"INSERT INTO agents (project_id, name, {names}) VALUES (:p, 'Front desk', {values}) RETURNING id", p=project)


# fairness

def _long_worker(done: Callable[[], bool], within_s: float = 90.0) -> None:
    """The real worker of the long lane, as `app.worker --queue long` runs it (four places), until `done`."""

    async def never(self) -> None:
        await asyncio.Event().wait()

    async def go() -> None:
        with tasks.jobs_loop():
            async with tasks.app.open_async():
                worker = asyncio.create_task(tasks.app.run_worker_async(queues=["long"], concurrency=4, install_signal_handlers=False,
                                                                        worker_middleware=[tasks.guard]))
                until = time.monotonic() + within_s
                try:
                    while not done() and time.monotonic() < until:
                        assert not worker.done(), worker.exception()
                        await asyncio.sleep(0.1)
                finally:
                    worker.cancel()
                    await asyncio.wait([worker], timeout=30)

    real = Worker._periodic_deferrer
    Worker._periodic_deferrer = never  # type: ignore[method-assign]
    try:
        asyncio.run(go())
    finally:
        Worker._periodic_deferrer = real  # type: ignore[method-assign]


def overlaps(a: list[float], b: list[float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def most_at_once(spans) -> int:
    edges = sorted([(start, 1) for start, _ in spans] + [(end, -1) for _, end in spans])
    return max(itertools.accumulate(step for _, step in edges))


def slow_bot(bot, key: Callable[[dict], object], delay: float):
    """A bot that takes `delay` over each message, and the time each conversation (`key` of the request body) spent with it:
    from its first message arriving to its last answer leaving."""
    spans: dict = {}
    lock = threading.Lock()

    def answer(request):
        name, began = key(request["body"]), time.monotonic()
        with lock:
            spans.setdefault(name, [began, began])
        time.sleep(delay)
        with lock:
            spans[name][1] = time.monotonic()
        return {"content": FEE_REPLY}

    return bot(answer), spans


def test_one_conversation_per_test_profile_at_a_time_and_a_waiting_one_takes_no_place(clinic, bot):
    """Five cases of one profile come first, then two of another and two with none. With four places: one of each profile
    and both without a profile are talking before the first conversation has ended."""
    pharmacy, spans = slow_bot(bot, lambda body: (body["variables"].get("who", ""), body["session_id"]), 0.5)
    suite = clinic.suite(clinic.live_agent(pharmacy))
    asha, ravi = clinic.profile(main={"who": "asha"}), clinic.profile(main={"who": "ravi"})
    for profile in (asha, asha, asha, asha, asha, ravi, ravi):
        clinic.case(suite, max_turns=2, profile_id=profile)
    for _ in range(2):
        clinic.case(suite, max_turns=2)

    run = clinic.run(suite)
    assert [r["status"] for r in run["results"]] == ["no_verdict"] * 9, run["results"]
    of = {who: sorted(span for (name, _), span in spans.items() if name == who) for who in ("asha", "ravi", "")}
    assert [len(of[who]) for who in ("asha", "ravi", "")] == [5, 2, 2], spans
    for who in ("asha", "ravi"):
        assert most_at_once(of[who]) == 1, f"two conversations used {who}'s account at once: {of[who]}"
    assert any(overlaps(a, b) for a in of["asha"] for b in of["ravi"]), f"different profiles never overlapped: {of}"
    first_end = of["asha"][0][1]
    for who, span in (("ravi", of["ravi"][0]), ("no profile", of[""][0]), ("no profile", of[""][1])):
        assert span[0] < first_end, f"a conversation of {who} waited behind the ones waiting for Asha's profile: {of}"
    assert most_at_once(spans.values()) == 4, spans


def test_conversations_without_a_profile_still_run_four_at_once(clinic, bot):
    pharmacy, spans = slow_bot(bot, lambda body: body["session_id"], 0.5)
    suite = clinic.suite(clinic.live_agent(pharmacy))
    for _ in range(6):
        clinic.case(suite)
    run = clinic.run(suite)
    assert [r["status"] for r in run["results"]] == ["no_verdict"] * 6, run["results"]
    assert len(spans) == 6 and most_at_once(spans.values()) == 4, spans


def test_one_run_per_project_at_a_time_two_projects_at_once_and_another_long_job_still_gets_a_place(client, model, bot):
    """Two queued runs of each of three projects and one source pull, on the long worker's four places."""
    empty_queue()
    pharmacy, spans = slow_bot(bot, lambda body: body["variables"]["which"], 0.8)
    owners: list[Clinic] = []
    while len(owners) < 3 or len({o.pid % 2 for o in owners}) < 2:  # both lock slots must be in play
        owners.append(Clinic(client, model))
    runs: list[tuple[Clinic, int, str]] = []
    for n, owner in enumerate(owners):
        agent = owner.live_agent(pharmacy)
        for m in (1, 2):
            suite = owner.suite(agent)
            which = f"project-{n}-run-{m}"
            owner.case(suite, max_turns=2, profile_id=owner.profile(main={"which": which}))
            runs.append((owner, owner.ok(owner.launch(suite))["id"], which))
    locks = sql("SELECT (args->>'suite_run_id')::int, lock FROM procrastinate_jobs WHERE task_name = 'run_test_suite'")
    assert dict(locks) == {run_id: f"test_run_slot:{owner.pid % 2}" for owner, run_id, _ in runs}
    with session_scope() as db:
        jobs.enqueue(db, "pull_source", source_id=999999999, started_by="schedule")  # no such source: a long job that is soon done

    ids = [run_id for _, run_id, _ in runs]

    def all_done() -> bool:
        return not sql("SELECT count(*) FROM test_suite_runs WHERE id = ANY(:ids) AND status IN ('queued', 'running')", ids=ids)[0][0]

    _long_worker(all_done)
    finished = []
    for owner, run_id, _ in runs:
        run = owner.detail(run_id)
        assert run["status"] == "completed" and [r["status"] for r in run["results"]] == ["no_verdict"], (run["status"], run["results"])
        finished.append(run["finished_at"])
    assert len(spans) == len(runs), spans
    for n in range(len(owners)):
        first, second = spans[f"project-{n}-run-1"], spans[f"project-{n}-run-2"]
        assert not overlaps(first, second), f"two runs of one project overlapped: {spans}"
    assert most_at_once(spans.values()) == 2, f"test runs talking to the bot at once: {spans}"

    [pulled] = sql("SELECT min(e.at) FROM procrastinate_events e JOIN procrastinate_jobs j ON j.id = e.job_id "
                   "WHERE j.task_name = 'pull_source' AND e.type = 'started'")[0]
    assert pulled is not None, "the source pull never started"
    first_done = sql("SELECT min(finished_at) FROM test_suite_runs WHERE id = ANY(:ids)", ids=ids)[0][0]
    assert pulled < first_done, "the source pull waited until a test run had ended"
    empty_queue()
