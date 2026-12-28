"""Contract: which restored conversations the backup install test expects to still have their recording.

A conversation that arrives while the backup runs can be in the copied database only as its raw payload. It is replayed
later without audio, so the install test must not ask for its sound. No database or Docker: run with --noconftest.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "selfhost" / "scripts"


@pytest.fixture(scope="module")
def install_test() -> ModuleType:
    """The script as a module; its main() stays behind the __name__ guard."""
    name = "install_test_under_contract"
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / "install_test.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


CASES = [
    pytest.param("observed-0", False, False, id="observed"),
    pytest.param("sent-0", True, True, id="before-backup-with-recording"),
    pytest.param("sent-0", False, True, id="before-backup-recording-lost"),
    pytest.param("sent-1000", False, False, id="during-backup-replayed-without-audio"),
    pytest.param("sent-1000", True, True, id="during-backup-with-recording"),
]


@pytest.mark.parametrize(("external_id", "has_recording", "expected"), CASES)
def test_should_expect_recording(install_test: ModuleType, external_id: str, has_recording: bool, expected: bool) -> None:
    row = {"id": 7, "external_id": external_id, "has_recording": has_recording}
    before = copy.deepcopy(row)

    assert install_test._should_expect_recording(row) is expected
    assert row == before


def _recording_loop() -> ast.For:
    tree = ast.parse((SCRIPTS / "install_test.py").read_text(encoding="utf-8"))
    complete = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "complete")
    return next(
        loop
        for loop in ast.walk(complete)
        if isinstance(loop, ast.For)
        and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sound" for n in ast.walk(loop))
    )


def _run_loop(install_test: ModuleType, rows: list[dict[str, Any]], lost: frozenset[int] = frozenset()) -> tuple[list[int], list[int]]:
    """Runs the loop of complete() over these rows. Answers the ids put to the helper and the ids whose sound was read."""
    asked: list[int] = []
    read: list[int] = []

    def spy(row: dict[str, Any]) -> bool:
        asked.append(row["id"])
        return install_test._should_expect_recording(row)

    def sound(_browser: object, call: int) -> bytes:
        read.append(call)
        assert call not in lost, f"the recording of conversation {call} answers 404"
        number = next(int(r["external_id"].split("-")[1]) for r in rows if r["id"] == call)
        return install_test.tone(number)

    names = {**vars(install_test), "rows": rows, "b": object(), "sound": sound, "_should_expect_recording": spy}
    exec(compile(ast.Module(body=[_recording_loop()], type_ignores=[]), "complete()", "exec"), names)
    return asked, read


def test_complete_reads_only_the_recordings_the_helper_expects(install_test: ModuleType) -> None:
    cases = [(c.values[0], c.values[1], c.values[2]) for c in CASES]
    rows = [{"id": n, "external_id": external_id, "has_recording": has} for n, (external_id, has, _) in enumerate(cases)]

    asked, read = _run_loop(install_test, rows)

    assert asked, "complete() does not call _should_expect_recording"
    assert read == [n for n, (_, _, expected) in enumerate(cases) if expected]


@pytest.mark.parametrize(("external_id", "has_recording"), [("sent-0", False), ("sent-1000", True)])
def test_complete_still_fails_on_a_lost_recording(install_test: ModuleType, external_id: str, has_recording: bool) -> None:
    rows = [{"id": 1, "external_id": external_id, "has_recording": has_recording}]

    with pytest.raises(AssertionError, match="answers 404"):
        _run_loop(install_test, rows, lost=frozenset({1}))


def test_backup_docstring_says_a_conversation_can_come_back_without_audio() -> None:
    doc = ast.get_docstring(ast.parse((SCRIPTS / "backup.py").read_text(encoding="utf-8")))
    assert doc
    text = " ".join(doc.split()).lower()

    sentences = [s for s in text.split(". ") if "replay" in s]
    assert sentences, "backup.py does not say that a conversation can be replayed"
    near = " ".join(text[max(0, text.index(s) - 300) : text.index(s) + len(s) + 300] for s in sentences)
    assert any(w in near for w in ("arriv", "while", "during")), "not tied to conversations arriving during the backup"
    assert any(w in near for w in ("without audio", "without its audio", "without a recording", "without its recording", "without the audio", "without the recording", "no audio", "no recording", "without sound", "without its sound")), "does not say the audio is missing"
