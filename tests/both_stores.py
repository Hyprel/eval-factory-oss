# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""For tests that put conversations and results into Postgres by hand. Dashboards read ClickHouse and leave out what is not
there yet, so such a test copies its rows with the product's own command. Holds no tests."""
from app.services import backfill


def copy_to_clickhouse(project_id: int) -> None:
    """Only conversations that are not copied yet: a result added to one that is stays in Postgres alone."""
    backfill.run(project_id)
