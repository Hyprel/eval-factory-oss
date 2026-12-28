"""The tests read gold sets by paths relative to this folder, wherever pytest was started."""
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _package_dir(monkeypatch):
    monkeypatch.chdir(Path(__file__).parent)
