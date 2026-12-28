# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What a service says went wrong. main.py turns each into its HTTP answer, so no service knows about HTTP."""


class DomainError(Exception):
    status = 500
    headers: dict[str, str] = {}

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class NotFound(DomainError):
    status = 404


class Conflict(DomainError):
    status = 409


class Invalid(DomainError):
    status = 422


class UpstreamFailed(DomainError):
    status = 502


class AnalyticsUnavailable(DomainError):
    status = 503
    headers = {"Retry-After": "5"}


class Busy(DomainError):
    status = 503
    headers = {"Retry-After": "1"}
