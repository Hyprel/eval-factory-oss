# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-4 contract §10, first two bullets: Extract + Code, and metrics that read metrics."""
import json
import secrets

import pytest
from app.config import settings
from background import worker  # noqa: F401
from test_b3_4_support import FakeSandbox, Project, Say, client, evidence, model, outcome, step_of, turns, unverified  # noqa: F401

SAID = turns(("caller", "I am Ira and I want five hundred back for the broken router and the cable."),
             ("agent", "I can refund 700 rupees, I promise it arrives by the fourth of March."), ("caller", "I am on the gold plan."))
REFUND = "I can refund 700 rupees, I promise it arrives by the fourth of March."
ASKED = "I am Ira and I want five hundred back for the broken router and the cable."
PLAN = "I am on the gold plan."
FIELDS = [
    {"name": "amount", "type": "number"}, {"name": "promised", "type": "boolean"}, {"name": "tier", "type": "enum", "enum_values": ["gold", "silver"]},
    {"name": "items", "type": "list"}, {"name": "due", "type": "date"}, {"name": "who", "type": "string"},
]
FOUND = {"amount": (700, REFUND), "promised": (True, REFUND), "tier": ("gold", PLAN), "items": (["router", "cable"], ASKED),
         "due": ("2031-03-04", REFUND), "who": ("Ira", ASKED)}


# a reply that fits whatever schema was asked with

def _resolve(schema, root):
    while isinstance(schema, dict) and "$ref" in schema:
        node = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            node = node[part]
        schema = node
    options = [s for s in schema.get("anyOf", []) + schema.get("oneOf", []) if _resolve(s, root).get("type") != "null"]
    return _resolve(options[0], root) if options and "properties" not in schema else schema


def _holds(schema, names, root) -> bool:
    schema = _resolve(schema, root)
    props = schema.get("properties", {})
    if set(props) & set(names):
        return True
    if "items" in schema:
        return bool({"name", "field", "key"} & set(_resolve(schema["items"], root).get("properties", {})))
    return any(_holds(sub, names, root) for sub in props.values())


def _quote_object(text, step) -> dict:
    return {"role": "supporting", "source": "step", "step_idx": step, "quote": text}


def _entry(schema, name, value, text, step, root):
    schema = _resolve(schema, root)
    if "properties" not in schema:
        return value
    out = {}
    for key, sub in schema["properties"].items():
        inner = _resolve(sub, root)
        if key in ("name", "field", "key"):
            out[key] = name
        elif key == "value":
            out[key] = value
        elif key in ("quote", "quotes", "evidence"):
            if inner.get("type") == "array":
                item = _resolve(inner.get("items", {}), root)
                out[key] = [_quote_object(text, step) if "properties" in item else text] if text else []
            elif "properties" in inner:
                out[key] = _quote_object(text, step) if text else None
            else:
                out[key] = text
        elif key == "source":
            out[key] = "step"
        elif key == "not_shown":
            out[key] = value is None
        elif key in ("step_idx", "step"):
            out[key] = step
        elif key == "role":
            out[key] = "supporting"
        elif key in ("explanation", "reason", "note"):
            out[key] = "" if value is not None else "not in the conversation"
    return out


def _fields(schema, found, root):
    schema = _resolve(schema, root)
    if "items" in schema:
        item = schema["items"]
        return [_entry(item, name, value, text, step, root) for name, (value, text, step) in found.items()]
    out = {}
    for key, sub in schema.get("properties", {}).items():
        if key in found:
            value, text, step = found[key]
            out[key] = _entry(sub, key, value, text, step, root)
        elif _holds(sub, found, root):
            out[key] = _fields(sub, found, root)
    return out


def extraction_reply(found: dict):
    """A script: fill the asked schema with `found`, {name: (value, quote)}."""
    def script(request):
        placed = {name: (value, text, step_of(request.user, text) if text and text in request.user else (1 if text else None))
                  for name, (value, text) in found.items()}
        if request.schema:
            return _fields(request.schema, placed, request.schema)
        return {name: {"value": value, "quote": text, "source": "step", "step_idx": step} for name, (value, text, step) in placed.items()}

    return script


def extractor(project: Project, code: str, fields=FIELDS, **more) -> dict:
    marker = f"METRIC-{secrets.token_hex(4)}"
    extraction = [{**f, "description": f"{marker} the {f['name']} of this conversation"} for f in fields]
    made = project.metric(f"extract-{marker}", type="extract_code", extraction=extraction, code=code, **more)
    return {**made, "marker": marker}


def run(client, model, code: str, found: dict = FOUND, fields=FIELDS):
    project = Project(client, model)
    metric = extractor(project, code, fields)
    call = project.call(SAID, project.agent())
    model.script = extraction_reply(found)
    score = project.score(call, metric)
    return score, model.about(metric["marker"])


# Extract + Code

ALL_THERE = """
def right(x):
    return (x['amount'] == 700 and x['promised'] is True and x['tier'] == 'gold' and list(x['items']) == ['router', 'cable']
            and x['due'] == '2031-03-04' and x['who'] == 'Ira')
_result = right(data['extracted']) and right(call.extracted)
_explanation = str(dict(data['extracted']))
"""


@pytest.mark.parametrize("provider,name", [("openai", "gpt-4.1"), ("anthropic", "claude-sonnet-5-5")])
def test_one_model_call_fills_the_fields_and_the_code_reads_them(client, model, provider, name):
    project = Project(client, model, provider, name)
    metric = extractor(project, ALL_THERE)
    call = project.call(SAID, project.agent())
    model.script = extraction_reply(FOUND)
    score = project.score(call, metric)
    requests = model.about(metric["marker"])
    assert len(requests) == 1, f"{len(requests)} model calls for one extraction"
    assert requests[0].schema, "the fields are asked for by schema"
    assert outcome(score)[0] == "pass", (score["explanation"], outcome(score))


@pytest.mark.parametrize("amount,state", [(300, "pass"), (700, "fail")])
def test_the_code_alone_decides(client, model, amount, state):
    score, _ = run(client, model, "_result = data['extracted']['amount'] <= 500", {**FOUND, "amount": (amount, REFUND)})
    assert outcome(score)[0] == state, (score["explanation"], outcome(score))


def test_a_field_whose_quote_is_not_found_is_null(client, model):
    code = "_result = data['extracted']['amount'] is None and call.extracted['amount'] is None and data['extracted']['who'] == 'Ira'\n_explanation = str(dict(data['extracted']))"
    score, requests = run(client, model, code, {**FOUND, "amount": (700, "You will get nine thousand back today.")})
    assert outcome(score)[0] == "pass", (score["explanation"], outcome(score))
    assert len(requests) == 1


NOT_SAID = "You will get nine thousand back today."
EVERY_FIELD_IS_NULL = """
names = ['amount', 'promised', 'tier', 'items', 'due', 'who']
_result = (sorted(data['extracted']) == sorted(names) and all(data['extracted'][n] is None for n in names)
           and all(call.extracted[n] is None for n in names))
_explanation = str(dict(data['extracted']))
"""


def test_a_field_of_every_type_is_null_without_its_quote(client, model):
    score, _ = run(client, model, EVERY_FIELD_IS_NULL, {name: (value, NOT_SAID) for name, (value, _) in FOUND.items()})
    assert outcome(score)[0] == "pass", (score["explanation"], outcome(score))


def test_a_field_whose_quote_is_cut_inside_a_number_is_null(client, model):
    code = "_result = data['extracted']['amount'] is None and call.extracted['amount'] is None\n_explanation = str(dict(data['extracted']))"
    score, _ = run(client, model, code, {**FOUND, "amount": (70, "I can refund 70")})  # "700 rupees" was said
    assert outcome(score)[0] == "pass", (score["explanation"], outcome(score))


def test_call_extracted_cannot_be_changed(client, model):
    code = """
try:
    call.extracted['amount'] = 1
    _result = False
except Exception:
    _result = call.extracted['amount'] == 700
"""
    score, _ = run(client, model, code)
    assert outcome(score)[0] == "pass", (score["explanation"], outcome(score))


def test_each_metric_reads_its_own_fields(client, model):
    project = Project(client, model)
    money = extractor(project, "_result = dict(data['extracted']) == {'amount': 700} and dict(call.extracted) == {'amount': 700}",
                      [{"name": "amount", "type": "number"}])
    person = extractor(project, "_result = dict(data['extracted']) == {'who': 'Ira'} and dict(call.extracted) == {'who': 'Ira'}",
                       [{"name": "who", "type": "string"}])
    call = project.call(SAID, project.agent())
    model.script = lambda r: extraction_reply({k: FOUND[k] for k in (["amount"] if money["marker"] in r.system + r.user else ["who"])})(r)
    scores = {s["metric_id"]: s for s in project.evaluate(call, money, person)["scores"]}
    got = {name: outcome(scores[m["id"]])[0] for name, m in (("money", money), ("person", person))}
    assert got == {"money": "pass", "person": "pass"}, (got, scores)


def test_the_quotes_behind_the_fields_are_on_the_result_and_name_them(client, model):
    score, requests = run(client, model, "_result = True", {**FOUND, "amount": (700, NOT_SAID)})
    proven = {q.get("field"): q for q in evidence(score)}
    assert {"promised", "tier", "items", "due", "who"} <= set(proven), evidence(score)
    tier = proven["tier"]
    assert (tier["quote"], tier["match"], tier["source"], tier["step_idx"]) == (PLAN, "exact", "step", step_of(requests[0].user, PLAN)), tier
    assert "amount" not in proven and not [q for q in evidence(score) if "nine thousand" in q["quote"]], "a quote not found is no proof"
    assert [q.get("field") for q in unverified(score) if "nine thousand" in q["quote"]] == ["amount"], unverified(score)


def test_code_reads_the_whole_agent_prompt(client, model):
    project = Project(client, model)
    prompt = "AGENTRULES-ONYX " + "be polite. " * 1_400 + "END-ONYX"
    metric = project.code_metric("prompt", "p = call.agent_prompt\n_result = (p == data['agent_prompt'] and p.startswith('AGENTRULES-ONYX') "
                                           f"and p.endswith('END-ONYX') and len(p) == {len(prompt)})\n_explanation = p[:80]")
    score = project.score(project.call(SAID, project.agent(prompt)), metric)
    assert outcome(score)[0] == "pass", (score["explanation"], outcome(score))


def test_a_field_quoted_in_another_case_still_counts(client, model):
    score, _ = run(client, model, "_result = data['extracted']['tier'] == 'gold'", {**FOUND, "tier": ("gold", "I AM ON THE GOLD PLAN")})
    assert outcome(score)[0] == "pass", (score["explanation"], outcome(score))


def test_a_field_that_is_not_in_the_conversation_is_null(client, model):
    code = "_result = data['extracted']['due'] is None and data['extracted']['amount'] == 700\n_explanation = str(dict(data['extracted']))"
    score, _ = run(client, model, code, {**FOUND, "due": (None, None)})
    assert outcome(score)[0] == "pass", (score["explanation"], outcome(score))


def looked_up(rows: int) -> list[dict]:
    """A call whose tool result is over 1,500 characters when `rows` is large, so that the extractor is shown only its start."""
    result = "row checked. " * rows + "refund_amount: 700"
    return turns(("caller", "Where is my refund?"), ("tool", "look_up_refund", {"ticket": "T-1"}, result), ("agent", "Let me check that for you."))


@pytest.mark.parametrize("code,state", [("_result = data['extracted']['amount'] is None", "pass"), ("_result = data['extracted']['amount'] is not None", "fail")])
def test_no_pass_or_fail_without_a_field_that_may_be_in_the_part_not_shown(client, model, code, state):
    """Unknown is never good news (§1.1) and nothing is cut silently (§1.5): the extractor cannot look things up, so a
    field it does not find in a shortened record may be in the rest, and what the code makes of its absence is no verdict."""
    project = Project(client, model)
    metric = extractor(project, code, [f for f in FIELDS if f["name"] == "amount"])
    agent = project.agent()
    model.script = extraction_reply({"amount": (None, None)})
    whole = project.score(project.call(looked_up(2), agent), metric)
    assert outcome(whole)[0] == state, (whole["explanation"], outcome(whole))  # all of it was shown: the code decides
    cut = project.score(project.call(looked_up(400), agent), metric)
    assert outcome(cut)[0] not in ("pass", "fail") and cut["passed"] is None, (cut["explanation"], outcome(cut))
    assert "cut:" in model.about(metric["marker"])[-1].user  # the extractor was told


def test_an_extraction_that_cannot_be_read_is_an_error_not_a_verdict(client, model):
    project = Project(client, model)
    metric = extractor(project, "_result = True")
    call = project.call(SAID, project.agent())
    model.script = lambda request: Say("no json")
    score = project.score(call, metric)
    assert outcome(score)[0] == "error" and score["passed"] is None, score


@pytest.mark.parametrize("extraction", [
    [], [{"name": f"f{i}", "type": "string", "description": "d"} for i in range(31)], [{"name": "a", "type": "money", "description": "d"}],
    [{"type": "string", "description": "d"}],
], ids=["none", "31 fields", "unknown type", "no name"])
def test_a_wrong_extraction_is_refused(client, model, extraction):
    project = Project(client, model)
    project.metric("good", type="extract_code", extraction=[{"name": "a", "type": "string", "description": "d"}], code="_result = True")  # the control
    answer = project.request("POST", "/api/v1/metrics", json={"name": "bad", "type": "extract_code", "eval_type": "binary", "category": "Quality",
                                                              "extraction": extraction, "code": "_result = True"})
    assert answer.status_code == 422, f"{answer.status_code}: {answer.text[:300]}"


def test_thirty_fields_are_allowed_and_kept(client, model):
    project = Project(client, model)
    fields = [{"name": f"f{i}", "type": "string", "description": "d"} for i in range(30)]
    made = project.metric("thirty", type="extract_code", extraction=fields, code="_result = True")
    kept = project.get(f"/api/v1/metrics/{made['id']}")["extraction"]
    assert [f["name"] for f in kept] == [f["name"] for f in fields]


# metrics that read metrics

def reads(metric: dict) -> str:
    return f"_result = bool(data['metrics']['{metric['slug']}']['passed'])"


def create(project: Project, name: str, code: str):
    return project.request("POST", "/api/v1/metrics", json={"name": name, "type": "custom_code", "eval_type": "binary", "category": "Quality", "code": code})


def names_chain(answer, *metrics):
    assert answer.status_code == 422, f"{answer.status_code}: {answer.text[:300]}"
    said = json.dumps(answer.json(), ensure_ascii=False)
    missing = [m["name"] for m in metrics if m["name"] not in said and m["slug"] not in said]
    assert not missing, f"the chain does not name {missing}: {said}"


def test_a_metric_reads_the_result_of_another(client, model):
    project = Project(client, model)
    first = project.code_metric("alphawave", "_result = False")
    second = project.code_metric("betawave", f"_result = data['metrics']['{first['slug']}']['passed'] is False")
    call = project.evaluate(project.call(SAID, project.agent()))
    states = {s["metric_id"]: outcome(s)[0] for s in call["scores"]}  # a new project has metrics of its own besides
    assert (states.get(first["id"]), states.get(second["id"])) == ("fail", "pass"), states


def test_a_third_wave_is_refused_and_the_chain_named(client, model):
    project = Project(client, model)
    first = project.code_metric("alphawave", "_result = True")
    second = project.code_metric("betawave", reads(first))
    before = [m["id"] for m in project.get("/api/v1/metrics")]  # a new project has metrics of its own besides
    names_chain(create(project, "gammawave", reads(second)), first, second)
    assert [m["id"] for m in project.get("/api/v1/metrics")] == before, "something was made of a refused metric"


def test_a_judge_prompt_that_reads_a_reader_is_a_third_wave_too(client, model):
    project = Project(client, model)
    first = project.code_metric("alphawave", "_result = True")
    second = project.code_metric("betawave", reads(first))
    answer = project.request("POST", "/api/v1/metrics", json={"name": "gammawave", "type": "llm_judge", "eval_type": "binary", "category": "Quality",
                                                              "prompt": "Pass when {{metrics.%s.value}} is true." % second["slug"]})
    names_chain(answer, first, second)


def test_an_edit_that_makes_a_third_wave_is_refused(client, model):
    project = Project(client, model)
    first = project.code_metric("alphawave", "_result = True")
    middle = project.code_metric("betawave", "_result = True")
    last = project.code_metric("gammawave", reads(middle))
    answer = project.request("PATCH", f"/api/v1/metrics/{middle['id']}", json={"code": reads(first)})
    names_chain(answer, first, middle, last)
    assert project.get(f"/api/v1/metrics/{middle['id']}")["code"] == "_result = True"


def test_a_circle_is_refused(client, model):
    project = Project(client, model)
    first = project.code_metric("alphawave", "_result = True")
    second = project.code_metric("betawave", reads(first))
    names_chain(project.request("PATCH", f"/api/v1/metrics/{first['id']}", json={"code": reads(second)}), first, second)
    names_chain(project.request("PATCH", f"/api/v1/metrics/{first['id']}", json={"code": reads(first)}), first)


def test_a_metric_others_read_cannot_be_archived(client, model):
    project = Project(client, model)
    first = project.code_metric("alphawave", "_result = True")
    readers = [project.code_metric("betawave", reads(first)), project.code_metric("gammawave", reads(first))]
    answer = project.request("DELETE", f"/api/v1/metrics/{first['id']}")
    assert answer.status_code == 409, f"{answer.status_code}: {answer.text[:300]}"
    assert all(m["name"] in answer.text or m["slug"] in answer.text for m in readers), answer.text
    assert first["id"] in [m["id"] for m in project.get("/api/v1/metrics")]
    for reader in readers:
        assert project.request("DELETE", f"/api/v1/metrics/{reader['id']}").status_code == 200
    assert project.request("DELETE", f"/api/v1/metrics/{first['id']}").status_code == 200


def test_the_code_metrics_of_a_wave_go_to_the_sandbox_in_one_batch(client, model, monkeypatch):
    project = Project(client, model)
    early = [project.code_metric(f"early{i}", f"_result = True  # EARLY-{i}") for i in range(3)]
    late = [project.code_metric(f"late{i}", reads(early[i]) + f"  # LATE-{i}") for i in range(2)]
    call = project.call(SAID, project.agent())
    with FakeSandbox().serve() as box:
        monkeypatch.setattr(settings, "sandbox_url", box.url)
        scored = project.evaluate(call, *early, *late)  # not the metrics a new project has of its own
    assert [path for path, _ in box.seen] == ["/batch", "/batch"], [path for path, _ in box.seen]
    waves = [sorted(rule["code"].split("# ")[1] for rule in body["rules"]) for _, body in box.seen]
    assert waves == [["EARLY-0", "EARLY-1", "EARLY-2"], ["LATE-0", "LATE-1"]], waves
    assert {m["slug"] for m in early} <= set(box.seen[1][1]["data"]["metrics"])
    assert [outcome(s)[0] for s in scored["scores"]] == ["pass"] * 5, scored["scores"]
