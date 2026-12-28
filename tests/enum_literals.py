# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Finds a raw string literal where an enum column's value should be written as the enum member.

`find(paths)` parses each file (no import of the code under test) and returns every `Violation`: a string literal that
is compared with, assigned to, or passed as the value of a column declared with `EnumString(...)` in models.py or
insights_models.py. The same finder is used by tests/test_enums.py (it must find nothing) and by the codemod that
rewrote the code (it replaced what the finder found).

What it sees: a model class named in the code (`Issue.status == "open"`, `.in_(("open", "fixed"))`,
`Issue(status="open")`, `update(Issue).values(status="open")`), and any object's attribute with an enum column's
name (`issue.status == "open"`, `call.status = "failed"`) when the literal is one of that enum's values.
What it does not see: a value that reaches the column through a variable, a dict (`{"status": "open"}`), a function
that is not typed with the enum, or a raw SQL string; basedpyright covers the typed ones and the CHECK constraint
catches the rest when a row is written."""
import ast
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Iterator, Optional

from app.db import Base
from app.enums import EnumString

COLUMN_METHODS = {"in_", "not_in", "notin_", "is_distinct_from", "is_not_distinct_from", "isnot_distinct_from"}
COMPARE = (ast.Eq, ast.NotEq, ast.In, ast.NotIn)


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    col: int
    end_line: int
    end_col: int
    kind: str  # compare | in_ | kwarg | assign | values
    attr: str
    value: str
    enums: tuple[type[StrEnum], ...]  # the enums this attribute can be, by name
    certain: bool  # the receiver is a model class or a model constructor, not just an attribute with the right name
    receiver: str = ""  # the source of `x` in `x.status`, for an attribute that only has the right name

    @property
    def members(self) -> list[str]:
        """Every member that has this value, one per enum the attribute can be: `IssueStatus.OPEN`."""
        return [f"{e.__name__}.{m.name}" for e in self.enums for m in e if m.value == self.value]

    def message(self) -> str:
        names = "/".join(e.__name__ for e in self.enums)
        if self.members:
            return f"{self.path}:{self.line}: raw {self.value!r} for {names} ({self.attr}): write {' or '.join(self.members)}"
        return f"{self.path}:{self.line}: {self.value!r} is not a value of {names} ({self.attr}): a typo, or a new value that needs a member and a migration"


def enum_columns() -> dict[tuple[str, str], type[StrEnum]]:
    """(model class name, attribute) -> enum, for every column declared with EnumString."""
    import app.insights_models  # noqa: F401  (registers its tables)
    import app.tracker_models  # noqa: F401  (registers its tables)
    import app.models  # noqa: F401

    out: dict[tuple[str, str], type[StrEnum]] = {}
    for mapper in sorted(Base.registry.mappers, key=lambda m: m.class_.__name__):  # the same order every run: messages name the enums in it
        for attr in mapper.column_attrs:
            col = attr.columns[0]
            if isinstance(col.type, EnumString):
                out[(mapper.class_.__name__, attr.key)] = col.type.enum  # type: ignore[attr-defined]
    return out


def _last(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _strings(node: ast.AST) -> Iterator[ast.Constant]:
    """The str constants a value can be: itself, the branches of `a if c else b` and `a or b`, and the items of a tuple, list or set."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node
    elif isinstance(node, ast.IfExp):
        yield from _strings(node.body)
        yield from _strings(node.orelse)
    elif isinstance(node, ast.BoolOp):
        for v in node.values:
            yield from _strings(v)
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        for v in node.elts:
            yield from _strings(v)


class _Finder(ast.NodeVisitor):
    def __init__(self, path: str, columns: dict[tuple[str, str], type[StrEnum]], members_only: bool = True) -> None:
        self.path = path
        self.members_only = members_only
        self.columns = columns
        self.classes = {c for c, _ in columns}
        self.by_attr: dict[str, list[type[StrEnum]]] = {}
        for (_, attr), e in columns.items():
            if e not in self.by_attr.setdefault(attr, []):
                self.by_attr[attr].append(e)
        self.found: list[Violation] = []

    def add(self, const: ast.Constant, kind: str, attr: str, enums: list[type[StrEnum]], certain: bool, receiver: str = "") -> None:
        if not certain and self.members_only:  # an attribute with the right name: only a value of one of its enums counts
            enums = [e for e in enums if const.value in {m.value for m in e}]
            if not enums:
                return
        self.found.append(Violation(self.path, const.lineno, const.col_offset, const.end_lineno or const.lineno,
                                    const.end_col_offset or 0, kind, attr, const.value, tuple(enums), certain, receiver))

    def target(self, node: ast.AST) -> Optional[tuple[str, list[type[StrEnum]], bool, str]]:
        """(attribute, its enums, certain, receiver source) when `node` is `Model.attr` or `anything.attr` with an enum column's name."""
        if not isinstance(node, ast.Attribute) or node.attr not in self.by_attr:
            return None
        owner = _last(node.value)
        if owner in self.classes and (owner, node.attr) in self.columns:
            return node.attr, [self.columns[(owner, node.attr)]], True, ""
        if owner in self.classes:  # another column of a model class that is not an enum
            return None
        return node.attr, self.by_attr[node.attr], False, ast.unparse(node.value)

    def visit_Compare(self, node: ast.Compare) -> None:
        sides = [node.left, *node.comparators]
        for op, a, b in zip(node.ops, sides, sides[1:]):
            if not isinstance(op, COMPARE):
                continue
            for column, other in ((a, b), (b, a)):
                t = self.target(column)
                if t is not None:
                    attr, enums, certain, receiver = t
                    for const in _strings(other):
                        self.add(const, "compare", attr, enums, certain, receiver)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr in COLUMN_METHODS and node.args:
            t = self.target(f.value)
            if t is not None and t[2]:
                for const in _strings(node.args[0]):
                    self.add(const, "in_", t[0], t[1], True)
        owner = _last(f)
        if owner in self.classes:  # Issue(status="open")
            for kw in node.keywords:
                if kw.arg and (owner, kw.arg) in self.columns:
                    for const in _strings(kw.value):
                        self.add(const, "kwarg", kw.arg, [self.columns[(owner, kw.arg)]], True)
        if isinstance(f, ast.Attribute) and f.attr == "values":  # update(Issue).where(...).values(status="open")
            model = self._statement_model(f.value)
            if model is not None:
                for kw in node.keywords:
                    if kw.arg and (model, kw.arg) in self.columns:
                        for const in _strings(kw.value):
                            self.add(const, "values", kw.arg, [self.columns[(model, kw.arg)]], True)
        self.generic_visit(node)

    def _statement_model(self, node: ast.AST) -> Optional[str]:
        while isinstance(node, ast.Call):
            if _last(node.func) in ("update", "insert") and node.args:
                return _last(node.args[0]) if _last(node.args[0]) in self.classes else None
            node = node.func.value if isinstance(node.func, ast.Attribute) else node.func
        return None

    def _assigned(self, target: ast.AST, value: ast.AST) -> None:
        if isinstance(target, ast.Tuple):  # a, b = x, y  and  a, b = (x, y) if c else (z, w)
            if isinstance(value, ast.IfExp):
                self._assigned(target, value.body)
                self._assigned(target, value.orelse)
            elif isinstance(value, ast.Tuple) and len(value.elts) == len(target.elts):
                for t, v in zip(target.elts, value.elts):
                    self._assigned(t, v)
            return
        t = self.target(target)
        if t is not None:
            for const in _strings(value):
                self.add(const, "assign", t[0], t[1], t[2], t[3])

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._assigned(target, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        t = self.target(node.target)
        if t is not None and node.value is not None:
            for const in _strings(node.value):
                self.add(const, "assign", t[0], t[1], t[2], t[3])
        self.generic_visit(node)


def find_source(source: str, path: str, columns: Optional[dict[tuple[str, str], type[StrEnum]]] = None, members_only: bool = True) -> list[Violation]:
    finder = _Finder(path, columns or enum_columns(), members_only)
    finder.visit(ast.parse(source, filename=path))
    return finder.found


def find(paths: list[Path], root: Path) -> list[Violation]:
    columns = enum_columns()
    out: list[Violation] = []
    for p in sorted(paths):
        out.extend(find_source(p.read_text(), str(p.relative_to(root)), columns))
    return out
