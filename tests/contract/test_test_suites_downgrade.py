# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The test suites migration goes back on a database that holds test conversations."""
from __future__ import annotations

from alembic import command
from app import migrate as migrations
from test_b2_1_support import stores  # noqa: F401


def test_the_downgrade_keeps_test_conversations_out_of_production(stores):  # noqa: F811
    stores.upgrade_to("c3f1a0b2d409")
    project = stores.project()
    stores.sql("INSERT INTO call_logs (project_id, source, external_id, status, unscored, transcript, duration_s, ended_reason, "
               "recording_url, recording_path, customer_number, latency, metadata, dynamic_variables, error, environment, created_at, started_at, "
               "started_at_source) VALUES (:p, 'api', 'rehearsal', 'completed', 0, '[]', 0, '', '', '', '', '{}', '{}', '{}', '', 'test', now(), now(), 'received')", p=project)
    with stores.engine.begin() as conn:
        command.downgrade(migrations.alembic_config(conn), "c3f1a0b2d408")
    assert stores.sql("SELECT environment FROM call_logs")[0][0] == "simulation"
