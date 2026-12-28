# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-4 contract §10, the packs bullet, and §13 item 17."""
import pytest
import yaml
from app.config import settings
from background import worker  # noqa: F401
from test_b3_4_support import Project, client, model  # noqa: F401

FORMAT = "format: hyprel.metric-pack/1"
SAME = ("name", "description", "type", "eval_type", "enum_values", "prompt", "code", "pass_condition", "trigger", "trigger_prompt", "trigger_code",
        "uses_knowledge", "extraction", "category")
NEVER = {"id", "ids", "project_id", "agent", "agent_id", "agent_ids", "model", "judge", "role", "roles", "provider", "api_key", "key", "credential_id",
         "secret", "base_url"}


def export(project: Project, *metrics) -> str:
    ids = [str(m["id"]) for m in metrics]
    answer = project.request("GET", "/api/v1/metrics/export", params={"ids": ",".join(ids)})
    if answer.status_code == 422:
        answer = project.request("GET", "/api/v1/metrics/export", params=[("ids", i) for i in ids])
    assert answer.status_code == 200, f"{answer.status_code}: {answer.text[:500]}"
    return answer.text


def bring(project: Project, pack: str):
    return project.request("POST", "/api/v1/metrics/import", files={"file": ("pack.yaml", pack.encode(), "application/yaml")})


def metrics_of(project: Project) -> list[dict]:
    return project.get("/api/v1/metrics")


def ids_of(project: Project) -> set[int]:
    return {m["id"] for m in metrics_of(project)}


def made_since(project: Project, before: set[int]) -> list[dict]:
    """What was made after `before` was read: a new project has starter metrics of its own."""
    return [m for m in metrics_of(project) if m["id"] not in before]


def keys_in(value) -> set[str]:
    if isinstance(value, dict):
        return {str(k) for k in value} | set().union(*map(keys_in, value.values()), set())
    if isinstance(value, list):
        return set().union(*map(keys_in, value), set())
    return set()


@pytest.fixture()
def source(client, model):
    """A project with a judge, a code and an extraction metric, each as far from the defaults as the API allows."""
    project = Project(client, model)
    agent = project.agent()
    made = [
        project.metric("Tone of the close", "Pick how the call ended.", description="How it ended", eval_type="enum", enum_values=["warm", "flat", "rude"],
                       pass_condition={"op": "in", "value": ["warm"]}, trigger="custom", trigger_prompt="Only when the caller says goodbye.",
                       uses_knowledge=True, agent_id=agent, model={"provider": "openai", "model": "gpt-4.1-mini"}, role="deciding"),
        project.code_metric("Short call", "_result = data['call_duration'] < 300", trigger="code", trigger_code="_result = True",
                            description="Under five minutes"),
        project.metric("Amount agreed", type="extract_code", extraction=[{"name": "amount", "type": "number", "description": "The amount"},
                                                                         {"name": "tier", "type": "enum", "description": "The plan",
                                                                          "enum_values": ["gold", "silver"]}],
                       code="_result = data['extracted']['amount'] is not None"),
    ]
    return project, [project.get(f"/api/v1/metrics/{m['id']}") for m in made]


def test_a_pack_holds_the_metrics_and_nothing_of_the_project(source, model):
    project, made = source
    pack = export(project, *made)
    assert pack.splitlines()[0].strip() == FORMAT, pack[:200]
    read = yaml.safe_load(pack)
    assert not keys_in(read) & NEVER, keys_in(read) & NEVER
    for secret in ("sk-b34-test", model.url, "gpt-4.1-mini", "deciding"):
        assert secret not in pack, secret
    for metric in made:
        assert metric["name"] in pack


def test_an_exported_pack_imports_the_same_metrics_off_and_observational(client, model, source):
    project, made = source
    other = Project(client, model)
    before = ids_of(other)
    answer = bring(other, export(project, *made))
    assert answer.status_code < 300, f"{answer.status_code}: {answer.text[:600]}"
    got = {m["name"]: m for m in made_since(other, before)}
    assert sorted(got) == sorted(m["name"] for m in made)
    for metric in made:
        new = got[metric["name"]]
        different = {k: (metric.get(k), new.get(k)) for k in SAME if metric.get(k) != new.get(k)}
        assert not different, f"{metric['name']}: {different}"
        assert new["enabled"] is False and new["role"] == "observational", new
        assert not new["agent_id"] and not new["model"], (new["agent_id"], new["model"])


def test_an_import_never_overwrites_a_taken_slug_gets_a_suffix(source):
    project, made = source
    before = {m["id"]: m for m in metrics_of(project)}
    answer = bring(project, export(project, *made))
    assert answer.status_code < 300, answer.text[:600]
    after = metrics_of(project)
    assert len(after) == len(before) + 3 and len({m["slug"] for m in after}) == len(after), [m["slug"] for m in after]
    for metric in after:
        if metric["id"] in before:
            assert {k: metric[k] for k in SAME if k in metric} == {k: before[metric["id"]][k] for k in SAME if k in metric}
            assert metric["enabled"] == before[metric["id"]]["enabled"] and metric["slug"] == before[metric["id"]]["slug"]


def refused(client, model, pack: str, *say: str):
    other = Project(client, model)
    before = ids_of(other)
    answer = bring(other, pack)
    assert answer.status_code in (413, 422), f"{answer.status_code}: {answer.text[:500]}"
    for word in say:
        assert word in answer.text, answer.text[:500]
    assert made_since(other, before) == [], "something was made of a refused pack"


def edited(pack: str, change) -> str:
    read = yaml.safe_load(pack)
    change(read)
    body = {k: v for k, v in read.items() if k != "format"}
    return f"{FORMAT}\n" + yaml.safe_dump(body, sort_keys=False, allow_unicode=True)


def test_an_unknown_field_is_refused_by_name(client, model, source):
    project, made = source
    pack = export(project, *made)
    refused(client, model, edited(pack, lambda p: p["metrics"][1].update(favourite_colour="red")), "favourite_colour")
    refused(client, model, edited(pack, lambda p: p.update(exported_by_person="x")), "exported_by_person")


@pytest.mark.parametrize("field", [{"role": "deciding"}, {"model": {"provider": "openai", "model": "gpt-4.1"}}, {"agent_id": 1}, {"enabled": True}],
                         ids=["role", "judge", "agent", "enabled"])
def test_a_pack_cannot_say_what_only_a_person_here_decides(client, model, source, field):
    project, made = source
    pack = edited(export(project, made[0]), lambda p: p["metrics"][0].update(field))
    other = Project(client, model)
    before = ids_of(other)
    answer = bring(other, pack)
    if answer.status_code < 300:
        [new] = made_since(other, before)
        assert new["role"] == "observational" and new["enabled"] is False and not new["model"] and not new["agent_id"], new
        pytest.fail(f"an unknown field {list(field)} was accepted")
    assert answer.status_code == 422 and made_since(other, before) == [], answer.text[:500]


def test_a_yaml_object_tag_is_refused_and_runs_nothing(client, model, source, tmp_path):
    project, made = source
    canary = tmp_path / "ran"
    pack = export(project, made[0]) + f"\nevil: !!python/object/apply:os.system ['touch {canary}']\n"
    refused(client, model, pack)
    assert not canary.exists(), "the pack ran a command"


def copies(pack: str, n: int) -> str:
    return edited(pack, lambda p: p.update(metrics=[{**p["metrics"][0], "name": f"copy {i}"} for i in range(n)]))


def test_201_metrics_are_refused_and_200_are_taken(client, model, source):
    project, made = source
    plain = project.code_metric("plain", "_result = True")
    pack = export(project, plain)
    refused(client, model, copies(pack, 201))
    other = Project(client, model)
    before = ids_of(other)
    answer = bring(other, copies(pack, 200))
    assert answer.status_code < 300, answer.text[:500]
    assert len(made_since(other, before)) == 200


def test_a_pack_over_one_megabyte_is_refused(client, model, source):
    project, made = source
    refused(client, model, export(project, made[0]) + "\n# " + "x" * 1_100_000 + "\n")


def test_one_wrong_metric_and_nothing_is_made(client, model, source):
    project, made = source
    refused(client, model, edited(export(project, *made), lambda p: p["metrics"][2].update(type="no_such_type")))


@pytest.mark.parametrize("pack", ["format: hyprel.metric-pack/9\nmetrics: []\n", "metrics: []\n", "format: [unclosed", "just words"],
                         ids=["a later format", "no format", "broken yaml", "not a pack"])
def test_what_is_not_a_pack_is_refused(client, model, pack):
    refused(client, model, pack)


def test_a_pack_with_code_needs_custom_code_to_be_allowed(client, model, source, monkeypatch):
    project, made = source
    with_code, judge_only = export(project, made[1]), export(project, made[0])
    other = Project(client, model)
    before = ids_of(other)
    monkeypatch.setattr(settings, "allow_custom_code", False)
    answer = bring(other, with_code)
    assert answer.status_code in (403, 422), f"{answer.status_code}: {answer.text[:500]}"
    assert made_since(other, before) == []
    assert bring(other, judge_only).status_code < 300


def test_another_projects_metric_cannot_be_exported(client, model, source):
    project, made = source
    export(project, made[0])  # the control: its own project may
    other = Project(client, model)
    answer = other.request("GET", "/api/v1/metrics/export", params={"ids": str(made[0]["id"])})
    assert answer.status_code == 404, f"{answer.status_code}: {answer.text[:300]}"
