# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Under pytest-xdist (`pytest -n 2`) every worker has a database of its own; in one process there is one."""
import os

from sqlalchemy.engine import make_url


def test_a_worker_has_a_database_of_its_own():
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    name = make_url(os.environ["DATABASE_URL"]).database
    assert name.endswith("_test")  # the only kind of database conftest ever drops
    assert worker is None or f"_{worker}_test" in name
