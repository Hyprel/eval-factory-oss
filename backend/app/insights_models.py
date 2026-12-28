"""Tables behind the Insights page. Kept apart from models.py; importing this module registers them.

  InsightFacet   a question asked of every conversation ("What did the caller want?")
  InsightItem    one conversation's answer to one facet: the text, its vector, and where it sits on the map
  InsightMap     the latest clustering of a facet's items: groups, their names, and what is needed to place
                 a new item without re-clustering
"""
from datetime import datetime
from typing import NotRequired, Optional, TypedDict

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base
from .enums import EnumString, FacetKind, Fit
from .models import Dictable, created, pk, utcnow


class InsightFacetRow(TypedDict):
    id: int
    project_id: int
    key: str
    name: str
    instruction: str
    kind: FacetKind
    auto: bool
    created_at: str


class InsightFacet(Base, Dictable[InsightFacetRow]):
    __tablename__ = "insight_facets"
    __table_args__ = (UniqueConstraint("project_id", "key"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    key: Mapped[str] = mapped_column(String(80))
    name: Mapped[str] = mapped_column(String(120))
    # custom: what the judge model is asked about each conversation. builtin: a description for the page.
    instruction: Mapped[str] = mapped_column(Text, default="")
    kind: Mapped[FacetKind] = mapped_column(EnumString(FacetKind, 20), default=FacetKind.CUSTOM)  # builtin | custom
    # custom only: also read each new conversation as it arrives (one judge-model request per conversation)
    auto: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = created()


class InsightItem(Base):
    __tablename__ = "insight_items"
    __table_args__ = (UniqueConstraint("facet_id", "call_log_id"),)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    facet_id: Mapped[int] = mapped_column(ForeignKey("insight_facets.id", ondelete="CASCADE"), index=True)
    call_log_id: Mapped[int] = mapped_column(ForeignKey("call_logs.id", ondelete="CASCADE"), index=True)
    # The facet's value for this conversation. Empty when the facet does not apply: the row then only records
    # that the conversation was read, so it is not read (and paid for) again.
    text: Mapped[str] = mapped_column(Text, default="")
    source_hash: Mapped[str] = mapped_column(String(40), default="")  # of what the value was taken from
    vector: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)  # float32, unit length
    model: Mapped[str] = mapped_column(String(160), default="")  # the embedding model that made `vector`
    # Placement on the facet's current map; all empty until the map is built or when the item has no vector.
    map_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # no foreign key
    group_no: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    sub_no: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # 0: its group has no sub-groups
    x: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sim: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # similarity to the sub-group's centre
    fit: Mapped[Optional[Fit]] = mapped_column(EnumString(Fit, 10), nullable=True)  # fit | loose | none
    live: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)  # placed after the map was built
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class InsightMapSub(TypedDict):
    no: int
    keywords: list[str]
    name: str  # "" until the judge model names it


class InsightMapGroup(TypedDict):
    """One group of a map, as _rebuild writes it and _save_names names it. A row stored by an older build may lack some keys."""

    no: int
    keywords: list[str]
    name: NotRequired[str]
    description: NotRequired[str]
    colour: NotRequired[int]
    samples: NotRequired[list[str]]
    subs: NotRequired[list[InsightMapSub]]


class InsightMapRow(TypedDict):
    id: int
    project_id: int
    facet_id: int
    model: str
    item_count: int
    groups: list[InsightMapGroup]
    loose_below: float
    none_below: float
    named_by: str
    built_at: str


class InsightMap(Base, Dictable[InsightMapRow]):
    __tablename__ = "insight_maps"
    _hidden = ("arrays",)
    id: Mapped[int] = pk()
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    facet_id: Mapped[int] = mapped_column(ForeignKey("insight_facets.id", ondelete="CASCADE"), unique=True)
    model: Mapped[str] = mapped_column(String(160), default="")
    item_count: Mapped[int] = mapped_column(Integer, default=0)
    # [{no, keywords, name, description, subs: [{no, keywords, name}]}], biggest group first
    groups: Mapped[list] = mapped_column(JSON, default=list)
    loose_below: Mapped[float] = mapped_column(Float, default=0.0)
    none_below: Mapped[float] = mapped_column(Float, default=0.0)
    named_by: Mapped[str] = mapped_column(String(160), default="")  # "" = keywords only, else provider/model
    # numpy .npz: per leaf its group, sub-group, centre, 2D anchor, radius, local axes and scale
    arrays: Mapped[bytes] = mapped_column(LargeBinary, default=b"")
    built_at: Mapped[datetime] = created()
