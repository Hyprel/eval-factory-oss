# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Checks, while the test suite runs, that every JSON answer of a declared route is what its declaration says, and that no
request asks ClickHouse on the event loop: while ClickHouse is slow, nobody else would get an answer.

conftest.py calls `install()`. Production does not have this: the image holds no tests/ (docs/backend/app/declared.md).
"""
import asyncio
import functools
from contextvars import ContextVar
from typing import Any, TypeAliasType, get_args

from app import analytics_store
from app.declared import DeclaredRoute
from fastapi import FastAPI
from fastapi.routing import iter_route_contexts
from pydantic import ConfigDict, TypeAdapter, ValidationError
from starlette.responses import Response

failures: list[str] = []  # an answer that was not what its route declared; conftest.py fails the test that caused each
checked: dict[str, int] = {}  # "app.routers.catalog.list_agents" -> how many of its answers were checked

_adapters: dict[Any, TypeAdapter] = {}
# The ways in store what they are sent on the event loop, on `main` too. Known, and not to be joined by any other route.
INTAKE = ("/api/v1/calls/add", "/api/v1/calls/sync", "/api/v1/hooks/", "/observability/v1/", "/v1/traces", "/api/public/otel/v1/traces")
_request: ContextVar[str] = ContextVar("request", default="")  # threads that a request starts with to_thread have it too


def declared(route: DeclaredRoute, status: int) -> Any:
    """What the route declares for this status: its return annotation for its own, `responses={200: {"model": Row}}` for another."""
    if status == (route.status_code or 200):
        return route.body_model
    return route.responses.get(status, {}).get("model")


def check(model: Any, body: bytes) -> list[str]:
    """What is wrong with this JSON body for the route's declaration: one line per problem, empty when it fits."""
    if model not in _adapters:
        # extra="forbid" on the root reaches every nested TypedDict, which has no config of its own; the alias is how a
        # TypedDict gets a config at all. strict: "7" is not an int, 1 is not a bool. JSON mode: a str is an enum member.
        _adapters[model] = TypeAdapter(TypeAliasType("Declared", model), config=ConfigDict(extra="forbid", strict=True))
    try:
        _adapters[model].validate_json(body)
    except ValidationError as exc:
        return [f"{'.'.join(map(str, e['loc'])) or 'the body'}: {e['msg']} ({e['type']})" for e in exc.errors()]
    return []


class ResponseCheck:
    """ASGI middleware, outermost: sees the answer as the client does, and what route made it (scope["route"])."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        _request.set(f"{scope['method']} {scope['path']}")
        start: dict[str, Any] = {}
        chunks: list[bytes] = []

        async def spy(message) -> None:
            if message["type"] == "http.response.start":
                start.update(message)
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
            await send(message)

        await self.app(scope, receive, spy)
        route = scope.get("route")
        if not isinstance(route, DeclaredRoute) or route.body_model is None:
            return
        status, where = start.get("status", 500), f"{scope['method']} {scope['path']}"
        fn = f"{route.endpoint.__module__}.{route.endpoint.__name__}"
        model = declared(route, status)
        if model is None and status >= 300:
            return  # an error or a redirect the declaration does not cover
        json_type = dict(start["headers"]).get(b"content-type", b"").startswith(b"application/json")
        if model is None:
            found = [f"status {status}, which the route does not declare: add responses={{{status}: {{\"model\": ...}}}}"]
        elif not json_type:
            if any(isinstance(m, type) and issubclass(m, Response) for m in get_args(route.returns)):
                return  # `-> Row | FileResponse`: the declaration says the body may be something else
            found = ["a body that is not application/json"]
        else:
            found = check(model, b"".join(chunks))
            checked[fn] = checked.get(fn, 0) + 1
        if found:
            message = f"{where} ({fn}) answered something its declaration does not describe:\n  " + "\n  ".join(found)
            failures.append(message)
            raise AssertionError(message)


def unchecked(app: FastAPI) -> list[str]:
    """The routes of app/ with a declared body that no test has called."""
    names = {f"{c.endpoint.__module__}.{c.endpoint.__name__}" for c in iter_route_contexts(app.routes)
             if isinstance(c.original_route, DeclaredRoute) and c.original_route.body_model is not None}
    return sorted(n for n in names - checked.keys() if n.startswith("app."))


def _off_the_loop(ask: Any) -> Any:
    @functools.wraps(ask)
    def checked_first(*args: Any, **kwargs: Any) -> Any:
        if _request.get():
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                said = f"{_request.get()} asks ClickHouse on the event loop: use asyncio.to_thread, or a route that is not async"
                if not _request.get().split(" ", 1)[1].startswith(INTAKE) and said not in failures:
                    failures.append(said)
        return ask(*args, **kwargs)

    return checked_first


def install() -> None:
    """Put ResponseCheck in front of every FastAPI app built from now on."""
    for name in ("_query", "_command", "_insert"):
        setattr(analytics_store, name, _off_the_loop(getattr(analytics_store, name)))
    build = FastAPI.build_middleware_stack
    FastAPI.build_middleware_stack = lambda self: ResponseCheck(build(self))  # pyright: ignore[reportAttributeAccessIssue]
