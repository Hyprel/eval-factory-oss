# Routes that declare what they return (`declared.py`)

A route used to answer with a plain dict, so OpenAPI said "anything" and the frontend types were written by hand. A renamed
field reached a person as a blank page. Now the **return annotation of a route function is its declaration**, and three
things use it:

- OpenAPI shows the type (enums as enums), so `/docs` and the generated frontend types are right.
- During the test suite every JSON answer is checked against it: a missing key, an extra key or a wrong type fails the test
  that made the request.
- A test fails for a route that has no declaration.

Nothing is filtered or re-serialised. The route class passes `response_model=None` to FastAPI, so the function's dict goes out
as the same bytes with the same headers as before. Nothing is checked in production: the check lives in `tests/`
(`tests/response_check.py`), which the image does not contain.

## Declaring a router

1. `router = APIRouter(route_class=DeclaredRoute)` (from `app.declared`). Never pass `response_model=` to a route of it: it
   raises, because it would filter the answer.
2. Annotate each function. The type is a `TypedDict` (or a list of them) with every key the function answers with:

   ```python
   class Webhook(TypedDict):
       token: str
       path: str

   @router.get("/agents/{agent_id}/webhook")
   def agent_webhook(...) -> Webhook:
   ```

3. A value the code can leave empty is `Optional[...]`. A value that comes from a platform (Vapi, ElevenLabs) is `Optional`
   unless the code makes sure it is there. A free-form settings blob is `dict[str, Any]`. A list of rows names their keys;
   only where nobody can (a platform's own data) it says why: `list[Annotated[dict[str, Any], "the platform's own turns"]]`.
   Use TypedDicts, not pydantic models: a model lets an undeclared key through.
4. A key that is built at run time (`counts[place] += 1`) gets its set from a `Literal` or an enum, so the checker sees it
   (`ISSUE_PLACE` in `catalog.py`).
5. A delete answers `Ok` (`{"ok": true}`).

**A row of a model.** `as_dict()` is typed by the model: `class Agent(Base, Dictable[AgentRow])`, where `AgentRow` is a
`TypedDict` of the model's columns, written above the class. `tests/test_row_types.py` fails when its keys, types or
nullability differ from the table's columns. A route that adds keys extends the row: `class AgentWithStats(AgentRow, AgentStats)`.
A function that takes the row as a `dict` takes `Mapping[str, Any]` (a `TypedDict` is not a `dict` to the checker).

**Not a JSON body.**

| The route returns | Annotate | Add |
| --- | --- | --- |
| a file or a stream | `-> FileResponse` / `StreamingResponse` | `response_class=Response, responses={200: {"content": {"audio/mpeg": {...}}}}` |
| a redirect | `-> RedirectResponse` | `status_code=307, response_class=Response, responses={307: {"content": {"text/plain": {}}}}` |
| a body from another service | `-> Response` | `include_in_schema=False` |
| a row, or sometimes its own response | `-> Row \| JSONResponse` | nothing: the Response part is left out of the declaration |
| nothing (status 204) | `-> None` | `status_code=204` |

**Errors** (404, 409, 422) stay as they are: `HTTPException` is not part of the declaration, and an answer with another status
that is no success (300 and up) is not checked. **A second success status** is declared next to the first and checked as well:
`status_code=201, responses={200: {"model": Ignored}}` for a webhook that answers 200 to what it ignores.

## What fails and what to do

- A route with no annotation, a bare `dict`, `Any`, or a Response without a media type fails
  `tests/test_declared_responses.py` and the message names the route.
- A route that no test calls is not checked. The end of a whole run names them. Add a test that calls it (see
  `tests/test_remote_agents.py`).
- A declaration that is wider than the answer passes (`Optional` for a value that is never empty, a free-form
  `dict[str, Any]` field). The check proves that the answer fits, not that the type is tight.
- A route that answers with something else than JSON is listed by name in `tests/test_declared_responses.py`.
- A declared field that the answer does not carry, or a key the declaration lacks, fails the test that called the route.

## The frontend

`frontend/src/lib/api.gen.ts` is generated from the backend's OpenAPI by `scripts/gen-api-types.sh` (a small
`openapi-typescript` package in `api-types/`, with its own TypeScript 5 because the frontend runs 7). Commit the file after a
backend change. CI regenerates it and fails when it differs. A converted router's hand-written types in `frontend/src/lib/`
become aliases of `components["schemas"][...]`, so `tsc` fails when a page reads a field the backend does not declare.
A field of an enum column is declared as the enum. In the generated file each enum also takes any other string, because after a
rollback the backend sends a value it does not know (`db.md`, section 10): give every lookup by status a fallback.
A `get<T>()` call still asserts its `T`: give it the generated type, not a copy.
