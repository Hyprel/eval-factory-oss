# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""join the two lines of migrations that began at 45718c42191f

One has agent snapshots, root causes and saved payloads, the other key scopes and intake. With both as parents, a database
that ran either line runs the other one now; giving one line the other as its parent would leave such a database stuck.

Revision ID: 5b8e3d7f1a26
Revises: c7e2ba02c7cb, 9e4b2f7a6c13
"""

revision = "5b8e3d7f1a26"
down_revision = ("c7e2ba02c7cb", "9e4b2f7a6c13")


def upgrade() -> None:
    pass
