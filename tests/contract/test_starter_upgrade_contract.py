# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""PR 4A §2: projects that exist already get the current starter metrics at start (`seed.init_db`), and new projects'
"Follows Its Instructions" reads the knowledge base.

An "old" project here is a new one whose two starter rows are put back to what shipped before 0da69cc0. Black box:
`init_db`, HTTP, stored rows and a scripted judge. A test marked GUARD passes without the change."""
import pytest
from background import worker  # noqa: F401
from test_b2_1_support import client  # noqa: F401
from test_b3_3_support import Project, add_text, settle, sql, stand_in_judge, turns

from app.eval.builtin import STARTER_METRICS
from app.seed import init_db
from app.services import jobs

SHIPPED = {s["builtin_key"]: s for s in STARTER_METRICS}
CLAIMS, FOLLOWS = "unsupported_claims", "instruction_adherence"
KEYS = (CLAIMS, FOLLOWS)
NAMES = {CLAIMS: "No Made-Up Information", FOLLOWS: "Follows Its Instructions"}

# unsupported_claims as it shipped before 0da69cc0, when it did not read the knowledge base
OLD_CLAIMS_PROMPT = (
    "Check every factual statement, promise and commitment the agent made against its instructions and "
    "against tool results in the transcript.\n\n"
    "Agent instructions:\n{{agent_description}}\n\n"
    "Pass (true) when everything the agent asserted is supported by its instructions, by a tool result, or by "
    "what the caller said. Fail (false) when the agent invented a fact, a price, a policy, an availability or "
    "a confirmation, or claimed to have done something no tool result shows. Small talk and generic "
    "courtesy are not claims. Quote each unsupported statement."
)


def old_prompt(key: str) -> str:
    return OLD_CLAIMS_PROMPT if key == CLAIMS else SHIPPED[FOLLOWS]["prompt"]


def metric_id(t: Project, key: str) -> int:
    [(found,)] = sql("SELECT id FROM metrics WHERE project_id = :p AND builtin_key = :k AND archived_at IS NULL", p=t.project_id, k=key)
    return found


def age(t: Project) -> None:
    """The two starters as a project made by the release before has them: no history, no knowledge base."""
    for key in KEYS:
        mid = metric_id(t, key)
        sql("UPDATE metrics SET prompt = :x, uses_knowledge = false, version = 1, scoring_version = NULL WHERE id = :i", x=old_prompt(key), i=mid)
        sql("DELETE FROM metric_versions WHERE metric_id = :i", i=mid)


@pytest.fixture()
def project(client):
    return Project(client, "p4a", keep_starters=True)


@pytest.fixture()
def old(project):
    age(project)
    return project


def read(t: Project, key: str) -> dict:
    return t.get_metric(metric_id(t, key))


def versions(t: Project, key: str) -> list[dict]:
    """Oldest first."""
    return sorted(t.get(f"/metrics/{metric_id(t, key)}/versions"), key=lambda v: v["version"])


def assert_upgraded(t: Project, key: str) -> None:
    got = read(t, key)
    assert got["uses_knowledge"] is True, f"{key} was not upgraded"
    assert got["prompt"] == SHIPPED[key]["prompt"]


def stored(t: Project) -> tuple:
    return (sql("SELECT id, version, scoring_version, prompt, uses_knowledge, name, description, category, enabled, agent_id, role "
                "FROM metrics WHERE project_id = :p ORDER BY id", p=t.project_id),
            sql("SELECT v.id, v.metric_id, v.version, v.note FROM metric_versions v JOIN metrics m ON m.id = v.metric_id "
                "WHERE m.project_id = :p ORDER BY v.id", p=t.project_id))


def test_a_new_project_judges_both_with_the_knowledge_base(project):
    for key in KEYS:
        assert read(project, key)["uses_knowledge"] is True, key


def test_an_old_project_gets_todays_starters_as_a_new_version_over_the_original(old):
    init_db()
    for key in KEYS:
        assert_upgraded(old, key)
        history = versions(old, key)
        assert len(history) == 2, history
        original, upgraded = history
        assert original["note"] == "Original"
        assert (original["snapshot"]["prompt"], original["snapshot"]["uses_knowledge"]) == (old_prompt(key), False)
        assert upgraded["note"].strip() and upgraded["note"] != "Original"
        assert (upgraded["snapshot"]["prompt"], upgraded["snapshot"]["uses_knowledge"]) == (SHIPPED[key]["prompt"], True)
        got = read(old, key)
        assert got["version"] == upgraded["version"] > original["version"]
        assert got["scoring"]["version"] == upgraded["version"], "dashboards still count the old definition"


def test_every_project_is_upgraded(client):
    both = [Project(client, f"p4a-many-{i}", keep_starters=True) for i in range(2)]
    for t in both:
        age(t)
    init_db()
    for t in both:
        for key in KEYS:
            assert_upgraded(t, key)


def test_line_endings_and_trailing_spaces_do_not_make_a_copy_edited(old):
    for key in KEYS:
        messy = old_prompt(key).replace("\n", "  \r\n") + "   \n"
        sql("UPDATE metrics SET prompt = :x WHERE id = :i", x=messy, i=metric_id(old, key))
    init_db()
    for key in KEYS:
        assert_upgraded(old, key)


def test_name_description_category_scope_switch_role_and_judge_neither_block_nor_change(old):
    agent = old.agent("Synthetic desk")
    own = {
        CLAIMS: {"name": "Our claims check", "description": "Ours.", "category": "Ours", "agent_id": agent, "enabled": False},
        FOLLOWS: {"name": "Our script check", "role": "deciding", "model": {"provider": "openai", "model": "synthetic-judge-1"}},
    }
    for key, changes in own.items():
        old.patch_metric(metric_id(old, key), **changes)
    before = {key: versions(old, key) for key in KEYS}
    init_db()
    for key, changes in own.items():
        assert_upgraded(old, key)
        got = read(old, key)
        assert {k: got[k] for k in changes} == changes
        history = versions(old, key)
        assert history[: len(before[key])] == before[key] and len(history) == len(before[key]) + 1
        assert got["scoring"]["version"] == history[-1]["version"]


EDITS = {
    "prompt": lambda key: {"prompt": old_prompt(key) + "\nAlso be kind."},
    "eval_type": lambda key: {"eval_type": "numeric", "pass_condition": {"op": ">=", "value": 1}},
    "pass_condition": lambda key: {"pass_condition": {"op": "==", "value": False} if key == CLAIMS else {"op": ">=", "value": 3}},
    "trigger": lambda key: {"trigger": "automatic"},
    "type": lambda key: {"type": "custom_code", "code": "_result = True"},
}


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("field", EDITS)
def test_an_edited_copy_is_left_alone(old, key, field):
    """The other starter, not edited, is upgraded."""
    other = FOLLOWS if key == CLAIMS else CLAIMS
    old.patch_metric(metric_id(old, key), **EDITS[field](key))
    edited = read(old, key), versions(old, key)
    init_db()
    assert (read(old, key), versions(old, key)) == edited
    assert_upgraded(old, other)


def test_an_archived_copy_is_left_alone(old):
    mid = metric_id(old, CLAIMS)
    old.ok("DELETE", f"/metrics/{mid}")
    before = sql("SELECT version, prompt, uses_knowledge FROM metrics WHERE id = :i", i=mid)
    init_db()
    assert sql("SELECT version, prompt, uses_knowledge FROM metrics WHERE id = :i", i=mid) == before
    assert sql("SELECT count(*) FROM metric_versions WHERE metric_id = :i", i=mid)[0][0] == 0
    assert_upgraded(old, FOLLOWS)


def test_a_second_start_changes_nothing(old):
    init_db()
    for key in KEYS:
        assert_upgraded(old, key)
    first = stored(old)
    init_db()
    assert stored(old) == first


def test_restore_undoes_the_upgrade_and_the_next_start_leaves_it_undone(old):
    init_db()
    for key in KEYS:
        assert_upgraded(old, key)
        original = versions(old, key)[0]["version"]
        restored = old.ok("POST", f"/metrics/{metric_id(old, key)}/versions/{original}/restore")
        assert (restored["prompt"], restored["uses_knowledge"]) == (old_prompt(key), False)
    after_restore = stored(old)
    init_db()
    assert stored(old) == after_restore


def test_a_knowledge_base_someone_switched_off_stays_off(project):
    for key in KEYS:
        assert read(project, key)["uses_knowledge"] is True, key
        project.patch_metric(metric_id(project, key), uses_knowledge=False)
    off = stored(project)
    init_db()
    assert stored(project) == off


def test_the_upgrade_scores_no_conversation_again(project, monkeypatch):
    stand_in_judge(monkeypatch).answer = _answer
    project.scored(turns("It shipped yesterday."))
    age(project)
    asked: list[str] = []
    real = jobs.enqueue
    monkeypatch.setattr(jobs, "enqueue", lambda db, task, **kw: asked.append(task) or real(db, task, **kw))
    scores = project.get(f"/metrics/{metric_id(project, CLAIMS)}")["version"]
    init_db()
    settle()
    for key in KEYS:
        assert_upgraded(project, key)
    assert read(project, CLAIMS)["version"] > scores
    assert not [t for t in asked if "score" in t], asked


async def _answer(prompt: str):
    return 5 if f"# Metric: {NAMES[FOLLOWS]}" in prompt else True


def judged(project: Project, monkeypatch, document: str | None) -> tuple[dict[str, str], dict]:
    """What the judge was sent for each of the two, and the conversation as scored."""
    fake = stand_in_judge(monkeypatch)
    fake.answer = _answer
    agent = project.agent("Synthetic desk", "Answer questions about synthetic orders.")
    if document:
        add_text(project, agent, "Returns", document)
    call_id = project.add(turns("It shipped yesterday."), agent_id=agent)
    settle()
    sent = {}
    for key in KEYS:
        found = [p for p in fake.prompts if f"# Metric: {NAMES[key]}" in p]
        assert len(found) == 1, f"{key} was judged {len(found)} times"
        sent[key] = found[0]
    return sent, project.call(call_id)


@pytest.mark.parametrize("age_first", [False, True], ids=["new project", "upgraded project"])
def test_the_documents_reach_the_judge_for_both(project, monkeypatch, age_first):
    if age_first:
        age(project)
        init_db()
    document = "Synthetic returns are accepted within 14 days, reference ZEPHYR."
    sent, _ = judged(project, monkeypatch, document)
    for key in KEYS:
        assert document in sent[key], f"{key} was judged without the documents"


def test_with_no_documents_both_still_run(old, monkeypatch):
    init_db()
    for key in KEYS:
        assert_upgraded(old, key)
    _, call = judged(old, monkeypatch, None)
    by_metric = {s["metric_id"]: s["status"] for s in call["scores"]}
    assert [by_metric.get(metric_id(old, key)) for key in KEYS] == ["ok", "ok"], call["scores"]
