# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""`python -m app.backfill_analytics [--project N] [--batch 500]`: copy conversations and results stored before
ClickHouse into it. Safe to stop and run again."""
from __future__ import annotations

import argparse
import logging
import sys

from . import database_check, insights_models, models, tracker_models  # noqa: F401  registers every table
from .services import backfill


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="backfill_analytics", description="Copy older conversations and results into ClickHouse.")
    parser.add_argument("--project", type=int, help="only this project")
    parser.add_argument("--batch", type=int, default=500, help="conversations per commit")
    args = parser.parse_args(argv)
    database_check.check_startup()
    copied = backfill.run(args.project, max(1, args.batch))
    left = backfill.remaining(args.project)
    for project, conversation, error in backfill.failures(args.project):
        print(f"conversation {conversation} of project {project} was not copied ({error})")
    print(f"copied {copied}, remaining {left}")
    return 1 if left else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    sys.exit(main())
