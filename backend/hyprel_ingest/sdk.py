# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What a pull connector is: one class that reads a customer's system and builds conversations (contract §7.2)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, SecretStr

from app.evalcore.schema import Conversation

C = TypeVar("C", bound=BaseModel)


def readable(name: str) -> str:
    """`patient_bigquery` as "Patient bigquery": underscores to spaces, first letter a capital."""
    text = name.replace("_", " ").strip() or name
    return text[:1].upper() + text[1:]


class Cursor(BaseModel):
    """Everything up to `last_cutoff` has been read."""

    last_cutoff: AwareDatetime


class OtlpTraces(BaseModel):
    """Traces a connector read instead of conversations: an OTLP/JSON ExportTraceServiceRequest."""

    payload: dict[str, Any]


class PairColumns(BaseModel):
    """The columns of a table with one row per user message and bot reply."""

    model_config = ConfigDict(extra="forbid")

    time: str = "event_time"
    user: str = "user_message"
    bot: str = "bot_response"


class PullConnector(ABC, Generic[C]):
    name: ClassVar[str]  # ^[a-z][a-z0-9_]{0,29}$, not the source name of a live connector
    display_name: ClassVar[str] = ""  # what a person picks, at most 60 characters on one line; blank: made from `name`
    description: ClassVar[str] = ""
    Config: ClassVar[type[BaseModel]]  # extra="forbid"; holds no secret
    secret_names: ClassVar[tuple[str, ...]] = ()  # keys that must be in the bound credential
    secret_labels: ClassVar[dict[str, str]] = {}  # a label per secret name, at most 60 characters; one without is made from the name
    sample_rows: ClassVar[list[dict[str, Any]]]  # made-up rows, at least one conversation

    @abstractmethod
    def fetch(self, config: C, secrets: Mapping[str, SecretStr], cursor: Cursor, cutoff: datetime) -> Iterator[Conversation | OtlpTraces]:
        """Every conversation whose last event is in (last_cutoff, cutoff], with all its turns. Reads the customer's
        system, yields raw text, writes no file and logs no row or secret. Ends in `yield from self.build(...)`."""

    @abstractmethod
    def build(self, rows: Iterable[Mapping[str, Any]], config: C) -> Iterator[Conversation | OtlpTraces]:
        """Pure: rows in, conversations out."""
