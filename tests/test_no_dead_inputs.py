# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A field an API request model accepts must share its name with some attribute read, dict key or getattr in backend/app.

Name-based AST scan of backend/app: it cannot tell two fields with one name apart, so it can miss a dead field.
It does not prove a read has any effect.
"""
import ast
from collections import Counter
from functools import lru_cache
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "backend" / "app"

# read in a way the scan cannot see; each needs the file that reads it
EXEMPT = {
    "MetricIn.trigger_prompt": "simulation.py reads it as a dict key of the metric",
    "PiiPolicyIn.custom_patterns": "intake_mask.py loops over the key names",
    "PiiPolicyIn.context_rules": "intake_mask.py loops over the key names",
}
# dead today. Only ever delete lines: wire the field up, or remove it from the form and the API.
KNOWN_DEAD: set[str] = set()


@lru_cache
def scan(app: Path = APP) -> tuple[set[str], set[str]]:
    """(every `Model.field` a route accepts, those nothing reads)."""
    trees = [ast.parse(p.read_text()) for p in app.rglob("*.py") if "migrations" not in p.parts]
    models, columns, params = {}, set(), set()
    for tree in trees:
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef):
                fields = [s for s in n.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
                models[n.name] = ({getattr(b, "id", getattr(b, "attr", "")) for b in n.bases}, [s.target.id for s in fields])
                columns |= {s.target.id for s in fields if "Mapped" in ast.dump(s.annotation)}
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and any("router" in ast.dump(d) for d in n.decorator_list):
                for a in n.args.args + n.args.kwonlyargs:
                    if a.annotation is not None:
                        params |= {x.id for x in ast.walk(a.annotation) if isinstance(x, ast.Name)}

    def is_model(name: str) -> bool:
        return name in models and ("BaseModel" in models[name][0] or any(is_model(b) for b in models[name][0]))

    attrs, keys = Counter(), Counter()
    for tree in trees:
        own = set()  # `x.f = other or x.f` does not use f
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Attribute):
                        own |= {id(v) for v in ast.walk(n.value) if isinstance(v, ast.Attribute) and v.attr == t.attr}
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load) and id(n) not in own:
                attrs[n.attr] += 1
            elif isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load) and isinstance(n.slice, ast.Constant):
                keys[n.slice.value] += 1
            elif isinstance(n, ast.Call) and n.args:
                if isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "pop") and isinstance(n.args[0], ast.Constant):
                    keys[n.args[0].value] += 1
                elif getattr(n.func, "id", "") == "getattr" and len(n.args) > 1 and isinstance(n.args[1], ast.Constant):
                    attrs[n.args[1].value] += 1

    accepted, unread = set(), set()
    for model in filter(is_model, params):
        for field in models[model][1]:
            accepted.add(f"{model}.{field}")
            # a DB column is used by attribute access; a dict key of the same name is someone else's data
            if not attrs[field] and (field in columns or not keys[field]):
                unread.add(f"{model}.{field}")
    return accepted, unread


def test_no_new_dead_input():
    _, unread = scan()
    new = sorted(unread - KNOWN_DEAD - set(EXEMPT))
    assert not new, f"accepted by the API, read by nothing: {', '.join(new)}. Make the backend read each one, or remove it from the request model and the form."


def test_the_lists_only_shrink():
    accepted, unread = scan()
    assert not KNOWN_DEAD - unread, "no longer dead (or gone): delete these from KNOWN_DEAD"
    assert not set(EXEMPT) - accepted, "gone: delete these from EXEMPT"
    assert not set(EXEMPT) - unread, "the scan now sees these: delete them from EXEMPT"


def _app(tmp_path: Path, reads: str) -> Path:
    (tmp_path / "routes.py").write_text(
        "from pydantic import BaseModel\n"
        "class ThingIn(BaseModel):\n    name: str\n    colour: str\n"
        "@router.post('/things')\ndef make(body: ThingIn):\n" + reads
    )
    return tmp_path


def test_scan_flags_a_field_nothing_reads(tmp_path):
    accepted, unread = scan(_app(tmp_path, "    return body.name\n"))
    assert accepted == {"ThingIn.name", "ThingIn.colour"}
    assert unread == {"ThingIn.colour"}


def test_scan_passes_when_every_field_is_read(tmp_path):
    _, unread = scan(_app(tmp_path, "    return body.name, body.colour\n"))
    assert unread == set()
