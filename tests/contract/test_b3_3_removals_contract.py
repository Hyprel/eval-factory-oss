# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-3 removes what #114 left of the Intent Harvester (bucket3-contract.md §4.5 item 9, §8): the `run_harvest` job,
`harvest_jobs`, the settings and every query of its table. Routes, pages and docs are #114's and its own tests."""
import re

from test_b2_1_support import ROOT, client, stores  # noqa: F401


def test_02_no_setting_or_job_of_it_is_left(client):
    from app import tasks
    from app.config import settings
    from app.services import jobs

    assert not [k for k in jobs.JOBS if "harvest" in k]
    assert not [k for k in tasks.app.tasks if "harvest" in k]
    assert not [k for k in type(settings).model_fields if "harvester" in k]


def test_03_no_code_of_it_and_no_query_of_its_table_is_left():
    """Its model and the classification of its columns stay while the table does; nothing may use them to read or write."""
    used = re.compile(r"harvest_jobs|run_harvest|\b(?:select|update|delete|insert|get|get_one|query|add)\(\s*HarvesterRun\b|"
                      r"\b(?:FROM|INTO|UPDATE|JOIN)\s+harvester_runs\b")
    app = ROOT / "backend" / "app"
    found = [str(p.relative_to(ROOT)) for p in app.rglob("*.py") if "migrations" not in p.parts and used.search(p.read_text())]
    assert not found, found
    assert not (app / "services" / "harvest_jobs.py").exists()
    assert (ROOT / "harvester" / "harvester").is_dir(), "the standalone tool stays"


def test_04_the_runs_table_stays_one_release(stores):
    stores.migrate()
    assert stores.one("SELECT to_regclass('harvester_runs')") is not None
