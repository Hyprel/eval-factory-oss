# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The names app.trackers offers, what the package may import, and the shape of its data classes and protocol."""
import ast
import dataclasses
import importlib
import inspect
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import app.trackers
import pytest
from app.enums import Cause
from app.trackers import (
    CodeRef,
    Evidence,
    ExportedFile,
    RemoteTicket,
    Ticket,
    TicketFacts,
    Tracker,
    TrackerCapabilities,
)

PACKAGE = Path(__file__).resolve().parent.parent / "backend" / "app" / "trackers"

HOMES = {
    "types": ["TicketState", "Evidence", "CodeRef", "TicketFacts", "Ticket", "Tracker", "TrackerCapabilities", "RemoteTicket"],
    "states": ["TicketState", "IllegalMove", "NeedsPerson", "allowed", "move"],
    "fingerprint": ["fingerprint", "marker"],
    "ticket": ["Evidence", "CodeRef", "TicketFacts", "Ticket", "build"],
    "file_export": ["ExportedFile", "export"],
}


@pytest.mark.parametrize(("module", "name"), [(m, n) for m, names in HOMES.items() for n in names])
def test_a_name_is_the_same_object_in_the_package_and_in_its_module(module, name):
    home = importlib.import_module(f"app.trackers.{module}")
    assert getattr(home, name) is getattr(app.trackers, name)


def test_fingerprint_in_the_package_is_the_function_not_the_module():
    importlib.import_module("app.trackers.fingerprint")
    assert callable(app.trackers.fingerprint)


def _imported(path: Path) -> list[str]:
    """Every import in the file as a dotted name, relative ones resolved: `from ..enums import Cause` is app.enums.Cause."""
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            parents = {0: [], 1: ["app", "trackers"], 2: ["app"]}[node.level]
            base = [*parents, *([node.module] if node.module else [])]
            names += [".".join([*base, alias.name]) for alias in node.names]
    return names


def test_the_package_imports_only_the_standard_library_itself_and_the_enums():
    files = sorted(PACKAGE.glob("*.py"))
    assert {"__init__.py", "types.py", "states.py", "fingerprint.py", "ticket.py", "file_export.py"} <= {f.name for f in files}
    refused = [
        f"{f.name}: {name}"
        for f in files
        for name in _imported(f)
        if name.split(".")[0] not in sys.stdlib_module_names and not f"{name}.".startswith(("app.trackers.", "app.enums."))
    ]
    assert refused == []


EVIDENCE = Evidence(101, "I never got the code")
CODE_REF = CodeRef("abc1234", "prompts/agent.md", "12-40")
FACTS = TicketFacts(7, "Asha", 42, "Confirms address", Cause.NOT_FOLLOWED, "It skips the address.", 8, 10, (EVIDENCE,), (CODE_REF,))
TICKET = Ticket("Asha: It skips the address.", "It skips the address.", "8 of 10", (EVIDENCE,), (CODE_REF,), 0, "vb" + "a" * 24, "a" * 64)
FIELDS = [
    (EVIDENCE, ["conversation_id", "quote"]),
    (CODE_REF, ["commit", "path", "lines"]),
    (FACTS, ["agent_id", "agent_name", "metric_id", "metric_name", "cause", "claim", "failed", "total", "evidence", "code_refs"]),
    (TICKET, ["title", "claim", "facts_line", "evidence", "code_refs", "not_shown", "marker", "fingerprint"]),
    (ExportedFile("a.md", "text\n"), ["name", "content"]),
    (TrackerCapabilities(True, True, False), ["find", "comment", "webhooks"]),
    (RemoteTicket("KEY-1", "Open", datetime(2026, 12, 26, tzinfo=UTC)), ["key", "status", "updated_at"]),
]


@pytest.mark.parametrize(("value", "fields"), FIELDS, ids=lambda v: type(v).__name__)
def test_a_data_class_has_the_documented_fields_and_none_can_be_assigned(value, fields):
    assert [f.name for f in dataclasses.fields(value)] == fields
    for name in fields:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(value, name, getattr(value, name))


@pytest.mark.parametrize(("method", "parameters"), [
    ("create", ["ticket"]),
    ("find", ["marker"]),
    ("comment", ["key", "text"]),
    ("fetch", ["key"]),
    ("parse_webhook", ["headers", "body"]),
])
def test_each_tracker_method_is_async_and_takes_the_documented_arguments(method, parameters):
    function = getattr(Tracker, method)
    assert inspect.iscoroutinefunction(function)
    assert list(inspect.signature(function).parameters) == ["self", *parameters]


def test_tracker_is_a_protocol_with_capabilities_as_a_plain_attribute():
    assert Protocol in Tracker.__bases__
    assert "capabilities" in Tracker.__annotations__
