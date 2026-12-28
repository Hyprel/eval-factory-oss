# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Every route says what it returns, and saying it does not change the answer (docs/backend/app/declared.md)."""
import collections.abc
import inspect
import types
import typing
from enum import StrEnum
from typing import Annotated, Any, NotRequired, TypedDict, Union, get_args, get_origin

import pytest
import response_check
from app.declared import DeclaredRoute
from fastapi import APIRouter, FastAPI
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient
from pydantic import BaseModel, JsonValue

HOW_TO = "docs/backend/app/declared.md"


# what counts as a declaration


def is_response_class(t) -> bool:
    return isinstance(t, type) and issubclass(t, Response)


def members(t) -> list:
    return list(get_args(t)) if get_origin(t) in (Union, types.UnionType) else [t]


def typed_dicts(t, seen=None):
    """Every TypedDict class reachable from the type t, through lists, unions and fields."""
    seen = set() if seen is None else seen
    if typing.is_typeddict(t):
        if t not in seen:
            seen.add(t)
            for field in typing.get_type_hints(t, include_extras=True).values():
                typed_dicts(field, seen)
    else:
        for arg in get_args(t):
            typed_dicts(arg, seen)
    return seen


ABSTRACT = (collections.abc.Mapping, collections.abc.Sequence, collections.abc.Iterable, collections.abc.Collection)


def vague(t, *, field: bool = False, seen: frozenset = frozenset()) -> str | None:
    """Why t says (almost) nothing about a JSON body, or None. A TypedDict field may be a free-form `dict[str, Any]`
    (a settings blob); the body of a route and the items of its list may not."""
    if t is JsonValue:
        return None if field else "JsonValue, which is any JSON"
    if isinstance(t, typing.TypeAliasType):
        return vague(t.__value__, field=field, seen=seen)
    origin, args = get_origin(t), get_args(t)
    if t in (Any, object):
        return "Any"
    if t in (dict, list, tuple, set, frozenset) or (origin or t) in ABSTRACT and not args:
        return f"a bare {getattr(t, '__name__', t)}"
    if isinstance(t, type) and issubclass(t, BaseModel):
        return f"the pydantic model {t.__name__}, which lets undeclared keys through: use a TypedDict"
    if origin is Annotated and args[0] == dict[str, Any] and any(isinstance(a, str) and a for a in args[1:]):
        return None if field else f"{args[0]}: a body with any keys and any values"
    if origin in (Annotated, NotRequired, typing.Required):
        return vague(args[0], field=field, seen=seen)
    if origin in (Union, types.UnionType):
        return next(filter(None, (vague(a, field=field, seen=seen) for a in args)), None)
    if origin is list and args[0] == dict[str, Any]:
        return (f"{t}, rows with any keys and any values: name their keys in a TypedDict, or say why nobody can: "
                'list[Annotated[dict[str, Any], "the platform\'s own turns"]]')
    if origin in (list, set, frozenset, tuple, *ABSTRACT[1:]):
        return next(filter(None, (vague(a, field=field, seen=seen) for a in args if a is not ...)), None)
    if origin in (dict, collections.abc.Mapping):
        if args[1] in (Any, object):
            return None if field else f"{t}: a body with any keys and any values"
        return vague(args[1], field=field, seen=seen)
    if typing.is_typeddict(t) and t not in seen:
        for name, ft in typing.get_type_hints(t, include_extras=True).items():
            if why := vague(ft, field=True, seen=seen | {t}):
                return f"{t.__name__}.{name} is {why}"
    return None


def problem(route) -> str | None:
    """Why this route does not declare what it returns, or None."""
    if not isinstance(route, DeclaredRoute):
        return "its router is not an APIRouter(route_class=DeclaredRoute)"
    if route.returns is inspect.Signature.empty:
        return "the function has no return annotation"
    if route.returns is JSONResponse:
        return "it returns a JSONResponse, which says nothing about the body: declare that too (`-> Row | JSONResponse`)"
    if all(is_response_class(m) for m in members(route.returns)):
        # a file, a stream, a redirect or a body proxied from elsewhere: it must say what it carries instead
        code = route.status_code or 200
        content = route.responses.get(code, {}).get("content", {})
        if "application/json" in content:
            return "it returns a Response with a JSON body: declare the body too (`-> Row | JSONResponse`)"
        if not route.include_in_schema or content:
            return None
        return (f"it returns {route.returns.__name__}, which says nothing about the body: add "
                f'responses={{{code}: {{"content": {{"<media type>": {{}}}}}}}} and response_class=Response, or include_in_schema=False')
    if route.body_model is None:
        return "its return annotation names no body (`-> None` is only for status 204)" if (route.status_code or 200) != 204 else None
    why = vague(route.body_model)
    return f"its return annotation is {why}" if why else None


def served_routes():
    """Every API route of the real app, one per (method, path), that app/ defines (not one a test adds to the app)."""
    from app.main import app

    return [c for c in iter_route_contexts(app.routes) if isinstance(c.original_route, APIRoute) and c.endpoint.__module__.startswith("app.")]


def where(ctx) -> str:
    return f"{'/'.join(sorted(ctx.methods - {'HEAD'}))} {ctx.path} ({ctx.endpoint.__module__}.{ctx.endpoint.__name__})"


# the routes of the real app


def test_every_route_declares_what_it_returns():
    found = [f"{where(c)}: {why}" for c in served_routes() if (why := problem(c.original_route))]
    assert not found, (
        "These routes do not say what they return:\n  " + "\n  ".join(found)
        + f"\nGive the function a return annotation (a TypedDict, or a list of them) and make its router an APIRouter(route_class=DeclaredRoute) ({HOW_TO})."
    )


def test_every_api_address_is_a_route_the_check_can_see():
    """`app.add_route` and `app.mount` serve answers no declaration describes."""
    from app.main import app

    others = {c.path for c in iter_route_contexts(app.routes) if not isinstance(c.original_route, APIRoute)}
    assert others <= {"/assets", "/docs", "/docs/oauth2-redirect", "/openapi.json", "/redoc"}


def test_only_these_routes_answer_with_something_else_than_json():
    """Their answers are not checked, so another one is added here on purpose."""
    found = {c.endpoint.__name__ for c in served_routes() if c.original_route.body_model is None}
    assert found <= {"call_recording", "auth_proxy", "spa", "export_metrics", "export_ticket"}


def test_each_declared_type_has_a_name_of_its_own():
    """OpenAPI names a type by its class name, and the frontend's generated types are those names."""
    named = collections.defaultdict(set)
    for ctx in served_routes():
        route = ctx.original_route
        if isinstance(route, DeclaredRoute) and route.body_model is not None:
            for td in typed_dicts(route.body_model):
                named[td.__name__].add(f"{td.__module__}.{td.__qualname__}")
    clashes = {name: sorted(places) for name, places in named.items() if len(places) > 1}
    assert not clashes, f"Two TypedDicts share a name, so OpenAPI could not tell them apart: {clashes}. Rename one."


# the mechanism, on a small app of its own


class Colour(StrEnum):
    RED = "red"
    BLUE = "blue"


class Inner(TypedDict):
    a: int
    b: float | None


class Row(TypedDict):
    id: int
    name: str
    colour: Colour
    inner: Inner
    tags: list[str]
    note: NotRequired[str]


GOOD = {"tags": ["z", "a"], "name": "n", "id": 7, "inner": {"b": 0.1 + 0.2, "a": 1}, "colour": Colour.BLUE}


def small_app(*, route_class=DeclaredRoute, **kwargs) -> tuple[FastAPI, APIRouter]:
    router = APIRouter(route_class=route_class, **kwargs)
    app = FastAPI()
    return app, router


def finish(app: FastAPI, router: APIRouter) -> TestClient:
    app.include_router(router, prefix="/api")
    return TestClient(app)


def test_a_declaration_does_not_change_the_answer():
    """Same bytes and same headers as the route had without a declaration: key order, float digits, an enum member,
    a key the declaration does not know. (`response_model=Row` is what FastAPI would do instead; the last lines show
    it changes the answer, which is why the declaration goes in OpenAPI only.)"""
    body = {**GOOD, "undeclared": [1, 2], "when": "2026-01-02T03:04:05+00:00"}

    plain_app, plain = small_app(route_class=APIRoute)
    plain.get("/row")(lambda: body)
    declared_app, declared = small_app()

    @declared.get("/row")
    def row() -> Row:
        return body  # pyright: ignore[reportReturnType]

    before = finish(plain_app, plain).get("/api/row")
    with pytest.raises(AssertionError, match="undeclared"):  # the test-suite check sees the extra key ...
        finish(declared_app, declared).get("/api/row")
    response_check.failures.clear()
    after = TestClient(declared_app, raise_server_exceptions=False).get("/api/row")  # ... and the client still gets it
    response_check.failures.clear()
    assert after.content == before.content
    assert after.headers == before.headers
    assert after.status_code == before.status_code == 200

    filtered_app = FastAPI()
    filtered_app.get("/api/row", response_model=Row)(lambda: body)
    assert TestClient(filtered_app).get("/api/row").content != before.content


def test_the_declaration_is_in_openapi():
    app, router = small_app()

    @router.get("/row")
    def row() -> Row:
        return GOOD  # pyright: ignore[reportReturnType]

    @router.get("/rows", status_code=201)
    def rows() -> list[Row]:
        return [GOOD]  # pyright: ignore[reportReturnType]

    finish(app, router)
    schema = app.openapi()
    ok = schema["paths"]["/api/row"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    assert ok == {"$ref": "#/components/schemas/Row"}
    created = schema["paths"]["/api/rows"]["get"]["responses"]["201"]["content"]["application/json"]["schema"]
    assert created["items"] == {"$ref": "#/components/schemas/Row"}
    parts = schema["components"]["schemas"]
    assert parts["Colour"]["enum"] == ["red", "blue"]
    assert parts["Row"]["required"] == ["id", "name", "colour", "inner", "tags"]  # `note` is NotRequired
    assert "additionalProperties" not in parts["Row"]  # the declaration does not promise a closed object to a client


BAD = {
    "a field renamed": ({k: v for k, v in GOOD.items() if k != "name"} | {"nam": "n"}, "name"),
    "a field removed": ({k: v for k, v in GOOD.items() if k != "tags"}, "tags"),
    "an extra field": (GOOD | {"surprise": 1}, "surprise"),
    "an extra field inside a nested object": (GOOD | {"inner": {"a": 1, "b": None, "c": 2}}, "inner"),
    "a wrong type": (GOOD | {"id": "7"}, "id"),
    "a number where a string goes": (GOOD | {"name": 5}, "name"),
    "null where null is not allowed": (GOOD | {"name": None}, "name"),
    "a value outside the enum": (GOOD | {"colour": "green"}, "colour"),
    "a wrong item in a list": (GOOD | {"tags": ["a", 1]}, "tags"),
}


@pytest.mark.parametrize("what", BAD)
def test_the_check_refuses_an_answer_that_is_not_what_was_declared(what):
    body, field = BAD[what]
    app, router = small_app()

    @router.get("/row")
    def row() -> Row:
        return body  # pyright: ignore[reportReturnType]

    client = finish(app, router)
    with pytest.raises(AssertionError) as caught:
        client.get("/api/row")
    message = str(caught.value)
    assert "GET /api/row" in message and "row" in message and field in message, message
    assert len(response_check.failures) == 1  # a client that does not raise (raise_server_exceptions=False) is caught too
    response_check.failures.clear()


def test_the_check_accepts_what_is_declared_and_counts_it():
    app, router = small_app()

    @router.get("/row")
    def row() -> Row:
        return GOOD | {"note": "optional keys may be there"}  # pyright: ignore[reportReturnType]

    @router.get("/rows")
    def rows() -> list[Row]:
        return []

    client = finish(app, router)
    before = sum(response_check.checked.values())
    assert client.get("/api/row").status_code == 200 and client.get("/api/rows").json() == []
    assert sum(response_check.checked.values()) == before + 2


def test_a_declared_route_never_filters():
    app, router = small_app()
    with pytest.raises(TypeError, match="response_model"):
        router.get("/row", response_model=Row)(lambda: GOOD)


def test_a_function_that_sometimes_answers_with_its_own_response_still_declares_its_body():
    app, router = small_app()

    @router.get("/row")
    def row(fail: bool = False) -> Row | JSONResponse:
        return JSONResponse({"detail": "no"}, status_code=422) if fail else GOOD  # pyright: ignore[reportReturnType]

    client = finish(app, router)
    assert client.get("/api/row?fail=true").json() == {"detail": "no"}  # a 422 is not the declared answer: not checked
    assert client.get("/api/row").status_code == 200
    ok = app.openapi()["paths"]["/api/row"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    assert ok == {"$ref": "#/components/schemas/Row"}


def test_a_file_a_stream_a_redirect_and_a_proxy_say_what_they_carry(tmp_path):
    song = tmp_path / "song.mp3"
    song.write_bytes(b"ID3")
    app, router = small_app()

    @router.get("/file", response_class=Response, responses={200: {"content": {"audio/mpeg": {"schema": {"type": "string", "format": "binary"}}}}})
    def file() -> FileResponse:
        return FileResponse(song, media_type="audio/mpeg")

    @router.get("/stream", response_class=Response, responses={200: {"content": {"text/plain": {"schema": {"type": "string"}}}}})
    def stream() -> StreamingResponse:
        return StreamingResponse(iter([b"a", b"b"]), media_type="text/plain")

    @router.get("/go", status_code=307, response_class=Response, responses={307: {"description": "to the file", "content": {"text/plain": {}}}})
    def go() -> RedirectResponse:
        return RedirectResponse("/api/file")

    @router.get("/proxy", include_in_schema=False)
    def proxy() -> Response:
        return Response(b"whatever the other service said")

    @router.get("/unsaid")
    def unsaid() -> Response:
        return Response(b"x")

    client = finish(app, router)
    assert client.get("/api/file").content == b"ID3"
    assert client.get("/api/stream").content == b"ab"
    assert client.get("/api/go", follow_redirects=False).headers["location"] == "/api/file"
    assert client.get("/api/proxy").content == b"whatever the other service said"

    schema = app.openapi()["paths"]
    assert list(schema["/api/file"]["get"]["responses"]["200"]["content"]) == ["audio/mpeg"]  # no `application/json: {}` next to it
    assert "/api/proxy" not in schema
    by_name = {c.endpoint.__name__: c.original_route for c in iter_route_contexts(app.routes) if isinstance(c.original_route, APIRoute)}
    assert [n for n, r in by_name.items() if problem(r)] == ["unsaid"]


class AnyField(TypedDict):
    x: Any


class FreeForm(TypedDict):
    settings: dict[str, Any]
    turns: list[Annotated[dict[str, Any], "the platform's own turns"]]


class Rows(TypedDict):
    rows: list[dict[str, Any]]


class MaybeAny(TypedDict):
    x: NotRequired[Any]


class Pydantic(BaseModel):
    id: int


class WithPydantic(TypedDict):
    x: Pydantic


class Tree(TypedDict):
    name: str
    children: "list[Tree]"


@pytest.mark.parametrize("returns, says", [
    (Rows, "Rows.rows is list[dict"), (MaybeAny, "MaybeAny.x is Any"), (WithPydantic, "the pydantic model Pydantic"), (list[Pydantic], "the pydantic model Pydantic"),
    (JSONResponse, "a JSONResponse"), (JsonValue, "any JSON"), (collections.abc.Mapping, "a bare Mapping"), (tuple[Any, ...], "Any"),
])
def test_a_declaration_that_lets_anything_through_does_not_count(returns, says):
    app, router = small_app()
    router.add_api_route("/x", _returning(returns))
    [route] = [r for r in router.routes if isinstance(r, DeclaredRoute)]
    assert says in (problem(route) or "")


def test_a_type_that_contains_itself_can_be_declared():
    app, router = small_app()
    router.add_api_route("/tree", _returning(Tree))
    [route] = [r for r in router.routes if isinstance(r, DeclaredRoute)]
    assert problem(route) is None


def _returning(returns):
    def answer():
        return None

    answer.__annotations__["return"] = returns
    return answer


class Ignored(TypedDict):
    ignored: str


@pytest.mark.parametrize("sends, says", [
    (lambda: JSONResponse({"ignored": "x"}, status_code=200), None),
    (lambda: JSONResponse({"ignored": 7}, status_code=200), "ignored"),
    (lambda: JSONResponse({"ignored": "x"}, status_code=202), "status 202, which the route does not declare"),
    (lambda: Response(b"done", media_type="text/plain", status_code=201), "not application/json"),
    (lambda: JSONResponse({"detail": "no"}, status_code=422), None),
])
def test_every_success_status_is_checked_and_a_json_route_sends_json(sends, says):
    app, router = small_app()

    @router.post("/hook", status_code=201, responses={200: {"model": Ignored}})
    def hook() -> Row:
        return sends()

    client = finish(app, router)
    if says is None:
        client.post("/api/hook")
        return
    with pytest.raises(AssertionError, match=says):
        client.post("/api/hook")
    response_check.failures.clear()


def test_a_bare_dict_a_missing_annotation_and_any_do_not_count_as_declarations():
    app, router = small_app()

    @router.get("/none")
    def none():
        return {}

    @router.get("/bare")
    def bare() -> dict:
        return {}

    @router.get("/anything")
    def anything() -> dict[str, Any]:
        return {}

    @router.get("/anylist")
    def anylist() -> list[dict[str, Any]]:
        return []

    @router.get("/anyrows")
    def anyrows() -> dict[str, dict[str, Any]]:
        return {}

    @router.get("/counts")
    def counts() -> dict[str, int]:
        return {}

    @router.get("/field")
    def field() -> AnyField:
        return {"x": 1}

    @router.get("/free")
    def free() -> FreeForm:  # a free-form field inside a typed body is fine
        return {"settings": {}, "turns": []}

    finish(app, router)
    by_name = {c.endpoint.__name__: c.original_route for c in iter_route_contexts(app.routes) if isinstance(c.original_route, APIRoute)}
    assert {n for n, r in by_name.items() if problem(r)} == {"none", "bare", "anything", "anylist", "anyrows", "field"}
    assert "no return annotation" in problem(by_name["none"])
    assert "any keys and any values" in problem(by_name["anything"])
