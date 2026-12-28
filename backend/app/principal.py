# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Who is calling. No web framework here, so services can take one."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .enums import ApiKeyScope
from .models import ApiKey, Project


@dataclass
class Principal:
    project: Project
    user: Optional[dict] = None  # {"id", "email", "name"} from Better Auth; None for an API key
    role: str = ""  # admin | viewer (enums.Role) in the open project; "" for an API key
    api_key: Optional[ApiKey] = None
    client_ip: str = ""  # of the request, for the audit ledger
    request_id: str = ""

    @property
    def project_id(self) -> int:
        return self.project.id

    @property
    def intake_only(self) -> bool:
        """An Ingest key: it sends conversations, and may not read, move or overwrite what others stored (services.ingest.for_ingest_key)."""
        return self.api_key is not None and self.api_key.scope != ApiKeyScope.ADMIN
