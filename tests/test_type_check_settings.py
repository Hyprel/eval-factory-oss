# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""CI's type check reads its folders from pyproject.toml. Taking one out turns the check off for it, and CI stays green:
the recorded errors of a folder that is not read are ignored too."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_python_folder_we_ship_is_type_checked():
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["basedpyright"]
    assert set(settings["include"]) >= {"backend/app", "harvester/harvester", "sandbox", "scripts"}
    assert not {"exclude", "ignore"} & set(settings), "a file left out here is not checked at all; record its errors in the baseline instead"
