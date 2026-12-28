# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Routes that declare what they return, with the answer left exactly as the function built it (docs/backend/app/declared.md).

The return annotation of a route function is its declaration: a TypedDict (a plain dict at runtime), a list of them. A
router made with `APIRouter(route_class=DeclaredRoute)` puts that type into OpenAPI as the success response and keeps
`response_model=None`, so FastAPI neither filters nor re-serialises the answer: the same bytes and headers as before.
`response_model=` would drop a key nobody declared, reorder keys and change how dates and floats are written.

tests/test_declared_responses.py fails for a route without a declaration, and tests/response_check.py checks each JSON
answer against its declaration while the suite runs. Nothing is checked in production.
"""
import inspect
import types
from collections.abc import Callable
from typing import Any, Literal, TypedDict, Union, get_args, get_origin

from fastapi.datastructures import DefaultPlaceholder
from fastapi.dependencies.utils import get_typed_return_annotation
from fastapi.routing import APIRoute
from starlette.responses import Response


class Ok(TypedDict):
    """What a delete answers."""

    ok: Literal[True]


def json_body(returns: Any) -> Any:
    """The part of a return annotation that describes the JSON body: it without any Response class (`-> Row | JSONResponse`
    is a function that sometimes answers with a response of its own). None when no body is described."""
    if get_origin(returns) in (Union, types.UnionType):
        kept = [a for a in get_args(returns) if not (isinstance(a, type) and issubclass(a, Response))]
        return Union[tuple(kept)] if kept else None
    return None if isinstance(returns, type) and issubclass(returns, Response) else returns


class DeclaredRoute(APIRoute):
    returns: Any  # the return annotation with its forward references resolved; inspect.Signature.empty when there is none
    body_model: Any  # what `returns` says about the JSON body, or None

    def __init__(self, path: str, endpoint: Callable[..., Any], *, response_model: Any = None, responses: dict[int | str, dict[str, Any]] | None = None, **kwargs: Any) -> None:
        if response_model is not None and not isinstance(response_model, DefaultPlaceholder):
            raise TypeError(f"{path}: a DeclaredRoute never filters its answer, so response_model is not allowed. Declare the answer as the return annotation.")
        empty = inspect.signature(endpoint).return_annotation is inspect.Signature.empty
        self.returns = inspect.Signature.empty if empty else get_typed_return_annotation(endpoint)
        self.body_model = None if empty or self.returns is None else json_body(self.returns)
        if self.body_model is not None:
            code = kwargs.get("status_code") or 200
            responses = {**(responses or {}), code: {"model": self.body_model, **(responses or {}).get(code, {})}}
        super().__init__(path, endpoint, response_model=None, responses=responses, **kwargs)
