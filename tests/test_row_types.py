# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""`class Agent(Base, Dictable[AgentRow])`: the TypedDict a model's `as_dict()` is typed as names exactly the table's
columns, each with the type the column holds (backend/app/models.py, docs/backend/app/declared.md). A column added,
renamed, or made nullable fails here, not as a blank page in the frontend."""
import types
import typing

import app.insights_models  # noqa: F401  (registers the Insights tables)
import app.tracker_models  # noqa: F401  (registers the repository and ticket tables)
import pytest
from app.db import Base
from app.enums import EnumString
from app.models import Agent, Dictable
from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String


def typed_models() -> list[tuple[type, type]]:
    found = []
    for mapper in Base.registry.mappers:
        for base in getattr(mapper.class_, "__orig_bases__", ()):
            if typing.get_origin(base) is Dictable and typing.get_args(base):
                found.append((mapper.class_, typing.get_args(base)[0]))
    return sorted(found, key=lambda pair: pair[0].__name__)  # registry.mappers is a set: pytest-xdist needs the same order in every worker


def held(column) -> object:
    """The Python type as_dict() gives for the column: a datetime becomes its ISO string, an enum column gives its enum."""
    t = column.type
    if isinstance(t, EnumString):
        return t.enum
    for sql, python in ((Boolean, bool), (Integer, int), (Float, float), (DateTime, str), (String, str)):
        if isinstance(t, sql):
            return python
    raise AssertionError(f"{column.table.name}.{column.name} has the type {t}, which tests/test_row_types.py does not know: add it to held()")


def test_the_typed_models_are_found():
    """An empty list would make the test below check nothing."""
    assert Agent in dict(typed_models())


@pytest.mark.parametrize("model,row", typed_models(), ids=lambda x: getattr(x, "__name__", ""))
def test_a_rows_typeddict_is_its_tables_columns(model, row):
    fields = typing.get_type_hints(row)
    columns = {a.columns[0].name: a.columns[0] for a in model.__mapper__.column_attrs if a.columns[0].name not in model._hidden}
    where = f"{row.__name__} (the TypedDict of {model.__name__}.as_dict())"
    assert fields.keys() == columns.keys(), (
        f"{where}: missing {sorted(columns.keys() - fields.keys())}, not columns {sorted(fields.keys() - columns.keys())}. "
        "A TypedDict key per column, named as the column is in the table (and listed in `_hidden` when as_dict() leaves it out)."
    )
    for name, column in columns.items():
        annotation = fields[name]
        union = typing.get_origin(annotation) in (typing.Union, types.UnionType)
        members = list(typing.get_args(annotation)) if union else [annotation]
        nullable, parts = type(None) in members, [m for m in members if m is not type(None)]
        if not isinstance(column.type, JSON):
            assert parts == [held(column)], f"{where}.{name} is {annotation}, the column holds {held(column)}"
        assert nullable == bool(column.nullable), f"{where}.{name} is {'' if nullable else 'not '}Optional, the column is {'' if column.nullable else 'not '}nullable"
