# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Tables behind code-aware root causes and ticket filing. Kept apart from models.py; importing this module registers them.

  AgentRepository  where an agent's code is, and whether it may be sent to a model
  TrackerLink      which ticket in a ticket system stands for a problem; the ticket's text is not kept
"""
from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, ForeignKey, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base
from .enums import EnumString, RepoSourceKind
from .models import Dictable, created, pk, utcnow
from .trackers.types import TicketState


class AgentRepository(Base, Dictable):
    __tablename__ = "agent_repositories"
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), primary_key=True, autoincrement=False)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    source: Mapped[RepoSourceKind] = mapped_column(EnumString(RepoSourceKind, 10))
    repository: Mapped[str] = mapped_column(Text)  # owner/repo for github, a directory name for local
    branch: Mapped[str] = mapped_column(Text, default="", server_default="")
    path: Mapped[str] = mapped_column(Text, default="", server_default="")  # the part of the repository to read
    send_code: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class TrackerLink(Base, Dictable):
    __tablename__ = "tracker_links"
    __table_args__ = (UniqueConstraint("project_id", "tracker", "fingerprint"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))  # the unique key indexes it
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    issue_id: Mapped[Optional[int]] = mapped_column(ForeignKey("issues.id", ondelete="SET NULL"), nullable=True, index=True)
    tracker: Mapped[str] = mapped_column(Text)  # the ticket system's name
    fingerprint: Mapped[str] = mapped_column(Text)  # app.trackers.fingerprint
    state: Mapped[TicketState] = mapped_column(EnumString(TicketState, 20), default=TicketState.DRAFT, server_default=TicketState.DRAFT.value)
    project_key: Mapped[str] = mapped_column(Text)
    issue_type_id: Mapped[str] = mapped_column(Text)
    board_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    external_key: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # None until the ticket is filed
    url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_by: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
