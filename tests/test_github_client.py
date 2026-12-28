# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The read-only GitHub client. Nothing reaches the network and nothing waits: netguard.request is replaced by a fake
GitHub, _sleep by a list of the waits, and time.time() by a fixed clock. The fake tokens are put together at run time,
because scripts/oss/forbidden.txt blocks strings shaped like real ones."""
import asyncio
import logging

import httpx
import pytest
from app.github_sync import client as gh
from app.github_sync.client import Branch, GitHubClient, GitHubError, Listing, Repository

SECRET = "Zq7" * 12
FINE = "github_pat_" + SECRET
INSTALLATION = "ghs_" + SECRET
CLASSIC = "ghp_" + SECRET
OAUTH = "gho_" + SECRET
APP_USER = "ghu_" + SECRET
HEX = "0123456789abcdef0123456789abcdef01234567"  # the shape of a token from before the prefixes
USERS = [CLASSIC, OAUTH, APP_USER, HEX]
API = "https://api.github.com"
SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER_SHA = "f" * 40
NOW = 1_800_000_000.25  # a fraction, so that rounding up shows

NOT_A_TOKEN = "Enter a valid GitHub access token (no spaces, control characters, or URLs)."
BAD_REPOSITORY = "A repository is written as owner/repo."
BAD_REF = "A ref is written as heads/<branch>, tags/<tag> or a full commit SHA."
REJECTED = "GitHub rejected the token. It may have expired or been revoked. Create a new one and test again."
FORBIDDEN = ("GitHub does not let this token read that. Give it read-only access to Metadata and Contents. An organization may "
             "have to approve the token first.")
MOVED = ("GitHub says this has moved, probably because the repository was renamed or transferred. Pick it again from the list.")
UNREADABLE = "GitHub's answer could not be read."
UNREACHABLE = "GitHub could not be reached. Try again later."
LIMITED_SOMETIME = "GitHub is limiting requests. Try again in a few minutes."


def repo(full_name, *, private=True, default_branch="main", **extra):
    owner, _, name = full_name.partition("/")
    return {"id": 1296269, "node_id": "MDEwOlJlcG9zaXRvcnkx", "name": name, "full_name": full_name, "private": private,
            "owner": {"login": owner, "id": 1, "type": "Organization"}, "html_url": f"https://git.example/{full_name}",
            "description": None, "fork": False, "default_branch": default_branch, "archived": False, **extra}


def branch(name, sha=SHA):
    return {"name": name, "commit": {"sha": sha, "url": f"https://git.example/commits/{sha}"}, "protected": False}


def installed(*repositories):
    """The answer an installation token gets for its repositories."""
    return {"total_count": len(repositories), "repository_selection": "selected", "repositories": list(repositories)}


def ok(body, **headers):
    return httpx.Response(200, json=body, headers=headers)


def sha_answer(text):
    return httpx.Response(200, content=text if isinstance(text, bytes) else text.encode(), headers={"Content-Type": "application/vnd.github.sha; charset=utf-8"})


def status(code, headers=None):
    return httpx.Response(code, headers=headers, json={"message": "words of GitHub", "documentation_url": "https://git.example/docs"})


def link(**urls):
    return ", ".join(f'<{url}>; rel="{rel}"' for rel, url in urls.items())


NEXT = {"Link": link(next=f"{API}/anything?page=2", last=f"{API}/anything?page=9")}


class Call:
    def __init__(self, method, url, headers, params, timeout, extra):
        self.method, self.url, self.timeout, self.extra = method, url, timeout, extra
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self.params = {k: str(v) for k, v in (params or {}).items()}


class FakeGitHub:
    """Stands in for netguard.request. `answers` are given in order (a response, or an exception to raise); `serve`, a
    function of the call, answers when they are used up."""

    def __init__(self):
        self.calls, self.answers, self.serve, self.sleeps = [], [], None, []

    async def __call__(self, method, url, *, headers=None, params=None, timeout=None, **extra):
        call = Call(method, url, headers, params, timeout, extra)
        self.calls.append(call)
        await asyncio.sleep(0)  # let calls that run at the same time take turns
        if self.answers:
            answer = self.answers.pop(0)
        else:
            assert self.serve, f"an unexpected request: {url} {call.params}"
            answer = self.serve(call)
        if isinstance(answer, Exception):
            raise answer
        return answer

    @property
    def urls(self):
        return [c.url for c in self.calls]


@pytest.fixture()
def github(monkeypatch):
    fake = FakeGitHub()

    async def no_sleep(seconds):
        fake.sleeps.append(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(gh.netguard, "request", fake)
    monkeypatch.setattr(gh, "_sleep", no_sleep)
    monkeypatch.setattr(gh.time, "time", lambda: NOW)
    return fake


async def failure(awaitable) -> GitHubError:
    """The GitHubError of a call that has to fail. None of them may lead to the error behind it, which holds the token."""
    with pytest.raises(GitHubError) as caught:
        await awaitable
    error = caught.value
    assert error.__cause__ is None and error.__context__ is None
    if error.reason != "rate_limited":
        assert error.retry_after_s is None
    return error


def said(error):
    return error.reason, str(error)


def names(listing):
    return [item.name for item in listing.items]


CALLS = {
    "check": lambda c: c.check(),
    "list_repositories": lambda c: c.list_repositories(),
    "list_branches": lambda c: c.list_branches("acme/app"),
    "resolve_commit": lambda c: c.resolve_commit("acme/app", "heads/main"),
}


# tokens


@pytest.mark.parametrize("token", [
    "github_pat_" + "a" * 20, "github_pat_" + "Z" * 500, "github_pat_11AB_" + "9" * 20,
    "ghs_" + "a" * 20, "ghs_" + "Z" * 2000, "ghs_12_ey-J." + "9" * 20,
    "ghp_" + "a" * 36, "gho_" + "a" * 36, "ghu_" + "a" * 36, HEX, "a" * 20, "Z" * 2000,
])
@pytest.mark.parametrize("around", ["{}", " \n{}\t\r\n"])
async def test_a_token_that_can_be_used_is_sent_without_the_whitespace_around_it(github, token, around):
    github.answers = [ok([])]
    await GitHubClient(around.format(token)).list_branches("acme/app")
    assert github.calls[0].headers["authorization"] == "Bearer " + token


@pytest.mark.parametrize(("token", "message"), [
    ("", NOT_A_TOKEN), (" \n", NOT_A_TOKEN), ("ghp_", NOT_A_TOKEN), ("https://git.example/acme/app", NOT_A_TOKEN),
    ("a" * 19, NOT_A_TOKEN), ("a" * 2001, NOT_A_TOKEN),
    ("ghp_" + "a" * 20 + " " + "a" * 20, NOT_A_TOKEN), ("ghp_" + "a" * 20 + "\r\nX-Other: 1", NOT_A_TOKEN),
    ("gho_" + "a" * 20 + "é", NOT_A_TOKEN),
    ("github_pat_" + "a" * 19, NOT_A_TOKEN), ("github_pat_" + "a" * 501, NOT_A_TOKEN),
    ("ghs_" + "a" * 19, NOT_A_TOKEN), ("ghs_" + "a" * 2001, NOT_A_TOKEN),
    ("github_pat_" + "a" * 20 + "-", NOT_A_TOKEN), ("github_pat_" + "a" * 20 + ".", NOT_A_TOKEN), ("ghs_" + "a" * 20 + "/", NOT_A_TOKEN),
    ("github_pat_" + "a" * 20 + "é", NOT_A_TOKEN), ("ghs_" + "a" * 20 + "٣", NOT_A_TOKEN),
    ("github_pat_" + "a" * 20 + " " + "a" * 20, NOT_A_TOKEN), ("ghs_" + "a" * 20 + "\n" + "a" * 20, NOT_A_TOKEN),
    ("ghs_" + "a" * 20 + "\r\nX-Other: 1", NOT_A_TOKEN),
    ("Bearer ghs_" + "a" * 36, NOT_A_TOKEN), ("Bearer " + "a" * 40, NOT_A_TOKEN),
])
def test_any_other_token_is_refused_before_a_request(github, token, message):
    with pytest.raises(GitHubError) as caught:
        GitHubClient(token)
    assert said(caught.value) == ("bad_token", message)
    assert caught.value.retry_after_s is None and caught.value.__cause__ is None and caught.value.__context__ is None
    assert github.calls == []


# requests


@pytest.mark.parametrize("token", [FINE, INSTALLATION])
async def test_every_request_is_a_get_to_the_one_host_with_the_four_headers(github, token):
    rows = [repo("acme/app")]
    page = rows if token == FINE else installed(*rows)
    github.answers = [
        ok(page), ok([]),                             # check
        status(429, {"Retry-After": "1"}), ok(page, **NEXT), ok(page),  # list_repositories: one repeated, two pages
        ok([branch("main")]), sha_answer(SHA),        # list_branches, resolve_commit
    ]
    c = GitHubClient(token)
    for call in CALLS.values():
        await call(c)
    assert len(github.calls) == 7
    for i, call in enumerate(github.calls):
        assert call.method == "GET" and call.timeout == 15
        assert call.url.startswith(API + "/") and "?" not in call.url
        assert call.extra == {}  # nothing that loosens the address check
        assert call.headers == {
            "authorization": "Bearer " + token, "x-github-api-version": "2022-11-28", "user-agent": "voice-bench",
            "accept": "application/vnd.github.sha" if i == 6 else "application/vnd.github+json"}


@pytest.mark.parametrize("name", [
    "", "acme", "acme/", "/app", "acme/a/b", "acme/..", "acme/.", "-acme/app", "_acme/app", "acme/app\n", " acme/app", "acme /app",
    "https://git.example/acme/app", "acmé/app", "acme/äpp", "acme/a٣", "a" * 101 + "/app", "acme/" + "a" * 101, "ac.me/app", "acme/a%2Fb", "acme/a?b",
])
async def test_a_repository_that_is_not_owner_and_repo_is_refused_before_a_request(github, name):
    c = GitHubClient(FINE)
    assert said(await failure(c.list_branches(name))) == ("bad_request", BAD_REPOSITORY)
    assert said(await failure(c.resolve_commit(name, "heads/main"))) == ("bad_request", BAD_REPOSITORY)
    assert github.calls == []


@pytest.mark.parametrize("name", ["a/b", "9acme/.github", "Ac-me_1/my.app-2_x", "a" * 100 + "/" + "b" * 100])
async def test_a_repository_name_goes_into_the_path_as_it_is(github, name):
    github.answers = [ok([]), sha_answer(SHA)]
    c = GitHubClient(FINE)
    await c.list_branches(name)
    await c.resolve_commit(name, "heads/main")
    assert github.urls == [f"{API}/repos/{name}/branches", f"{API}/repos/{name}/commits/heads%2Fmain"]


# check


@pytest.mark.parametrize(("token", "kind", "path", "params"), [
    (FINE, "fine_grained", "/user/repos", {"sort": "full_name", "direction": "asc", "per_page": "100", "page": "1"}),
    (INSTALLATION, "app_installation", "/installation/repositories", {"per_page": "100", "page": "1"}),
    *((token, "user", "/user/repos", {"sort": "full_name", "direction": "asc", "per_page": "100", "page": "1"}) for token in USERS),
])
async def test_check_reads_the_first_private_repository_in_githubs_order(github, token, kind, path, params):
    rows = [repo("acme/site", private=False), repo("acme/voice"), repo("acme/agent")]
    github.answers = [ok(installed(*rows) if token == INSTALLATION else rows, **NEXT), ok([branch("main")], **NEXT)]
    found = await GitHubClient(token).check()
    assert (found.kind, found.repository, found.private_checked) == (kind, "acme/voice", True)
    assert found.detail == ("Reading works: acme/voice and its branches can be read. GitHub does not say whether a token can also write, "
                            "so give it read-only permissions.")
    assert [(c.url, c.params) for c in github.calls] == [(API + path, params), (f"{API}/repos/acme/voice/branches", {"per_page": "1"})]


@pytest.mark.parametrize("token", [FINE, INSTALLATION, CLASSIC])
@pytest.mark.parametrize(("headers", "truncated"), [({}, False), (NEXT, True)])
async def test_check_answers_the_page_it_read_by_name_and_asks_nothing_more(github, token, headers, truncated):
    rows = [repo(n) for n in ("acme/beta", "acme/Zeta", "Acme/alpha", "acme/Beta")]
    github.answers = [ok(installed(*rows) if token == INSTALLATION else rows, **headers), ok([branch("main")])]
    found = await GitHubClient(token).check()
    assert [r.name for r in found.repositories] == ["Acme/alpha", "acme/Beta", "acme/beta", "acme/Zeta"]
    assert found.truncated is truncated and found.repository == "acme/beta"  # read in GitHub's order, shown by name
    assert len(github.calls) == 2


async def test_check_says_that_only_a_public_repository_was_read(github):
    github.answers = [ok([repo("acme/site", private=False), repo("acme/docs", private=False)]), ok([])]  # no branches: read all the same
    found = await GitHubClient(FINE).check()
    assert (found.kind, found.repository, found.private_checked) == ("fine_grained", "acme/site", False)
    assert found.detail == ("Reading works for acme/site, which is public. Access to private repositories was not checked. GitHub does not say "
                            "whether a token can also write, so give it read-only permissions.")
    assert github.urls == [f"{API}/user/repos", f"{API}/repos/acme/site/branches"]


@pytest.mark.parametrize(("token", "page"), [(FINE, []), (INSTALLATION, installed())])
async def test_check_of_a_token_that_sees_no_repository(github, token, page):
    github.answers = [ok(page)]
    assert said(await failure(GitHubClient(token).check())) == (
        "no_access", "The token works, but it can't see any repository. Give it access to at least one.")
    assert len(github.calls) == 1


LISTED_ONLY = "The token can list acme/app but not read it. Give it read-only access to Contents."


@pytest.mark.parametrize(("answer", "reason", "message"), [
    (status(403), "no_access", LISTED_ONLY),
    (status(403, {"X-RateLimit-Remaining": "4999"}), "no_access", LISTED_ONLY),
    (status(404), "no_access", LISTED_ONLY),
    (status(403, {"X-RateLimit-Remaining": "0"}), "rate_limited", LIMITED_SOMETIME),
    (status(401), "bad_token", REJECTED),
    (status(409), "bad_answer", "GitHub gave an unexpected answer (HTTP 409)."),
    (status(301), "moved", MOVED),
    (status(502), "unreachable", "GitHub could not answer (HTTP 502). Try again later."),
    (ok({"name": "main"}), "bad_answer", UNREADABLE),
])
async def test_check_when_the_repository_cannot_be_read(github, answer, reason, message):
    github.answers = [ok([repo("acme/app")]), answer]
    assert said(await failure(GitHubClient(FINE).check())) == (reason, message)
    assert len(github.calls) == 2


@pytest.mark.parametrize(("code", "reason", "message"), [
    (403, "no_access", FORBIDDEN), (404, "bad_answer", "GitHub gave an unexpected answer (HTTP 404)."), (401, "bad_token", REJECTED),
])
async def test_check_when_the_list_of_repositories_fails(github, code, reason, message):
    github.answers = [status(code)]
    assert said(await failure(GitHubClient(FINE).check())) == (reason, message)
    assert len(github.calls) == 1


# lists

FINE_REPOSITORIES = (FINE, "list_repositories", "/user/repos", {"sort": "full_name", "direction": "asc"})
INSTALLATION_REPOSITORIES = (INSTALLATION, "list_repositories", "/installation/repositories", {})
FINE_BRANCHES = (FINE, "list_branches", "/repos/acme/app/branches", {})
INSTALLATION_BRANCHES = (INSTALLATION, "list_branches", "/repos/acme/app/branches", {})
USER_REPOSITORIES = [(token, "list_repositories", "/user/repos", {"sort": "full_name", "direction": "asc"}) for token in USERS]


@pytest.mark.parametrize(("token", "method", "path", "fixed"), [FINE_REPOSITORIES, INSTALLATION_REPOSITORIES, FINE_BRANCHES, INSTALLATION_BRANCHES, *USER_REPOSITORIES])
@pytest.mark.parametrize(("total", "read", "requests", "truncated"), [
    (0, 0, 1, False), (1, 1, 1, False), (100, 100, 1, False), (101, 101, 2, False), (1000, 1000, 10, False), (1001, 1000, 10, True),
])
async def test_a_list_is_read_page_by_page_up_to_ten(github, token, method, path, fixed, total, read, requests, truncated):
    every = [f"acme/r{i:04}" for i in range(total)]

    def serve(call):
        page, size = int(call.params["page"]), int(call.params["per_page"])
        part = every[(page - 1) * size:page * size]
        links = {"prev": page - 1, "first": 1} if page > 1 else {}
        if page * size < total:
            links |= {"next": page + 1, "last": -(-total // size)}
        headers = {"Link": link(**{rel: f"{call.url}?per_page={size}&page={n}" for rel, n in links.items()})} if links else {}
        if method == "list_branches":
            return ok([branch(n) for n in part], **headers)
        rows = [repo(n) for n in part]
        return ok(installed(*rows) if token == INSTALLATION else rows, **headers)

    github.serve = serve
    listing = await CALLS[method](GitHubClient(token))
    assert isinstance(listing.items, list) and names(listing) == every[:read] and listing.truncated is truncated
    assert [(c.url, c.params) for c in github.calls] == [(API + path, {**fixed, "per_page": "100", "page": str(n)}) for n in range(1, requests + 1)]


async def test_the_fields_of_a_repository_and_a_branch(github):
    github.answers = [ok([repo("acme/app", private=True, default_branch="trunk"), repo("acme/site", private=False)]),
                      ok([branch("main", SHA), branch("feature/refunds", OTHER_SHA)])]
    c = GitHubClient(FINE)
    repositories, branches = await c.list_repositories(), await c.list_branches("acme/app")
    assert [(r.name, r.default_branch, r.private) for r in repositories.items] == [("acme/app", "trunk", True), ("acme/site", "main", False)]
    assert [(b.name, b.commit_sha) for b in branches.items] == [("feature/refunds", OTHER_SHA), ("main", SHA)]


async def test_a_short_page_with_a_next_link_is_not_the_last(github):
    github.answers = [ok([branch("a")], **NEXT), ok([], **NEXT), ok([branch("b")])]
    assert names(await GitHubClient(FINE).list_branches("acme/app")) == ["a", "b"]
    assert [c.params["page"] for c in github.calls] == ["1", "2", "3"]


async def test_an_entry_that_moved_to_the_next_page_is_there_once_as_first_read(github):
    github.answers = [ok([branch("main", SHA), branch("dev", SHA)], **NEXT), ok([branch("main", OTHER_SHA), branch("Main", OTHER_SHA)])]
    listing = await GitHubClient(FINE).list_branches("acme/app")
    assert [(b.name, b.commit_sha) for b in listing.items] == [("dev", SHA), ("Main", OTHER_SHA), ("main", SHA)]


async def test_items_are_sorted_without_regard_to_case_then_by_name(github):
    github.answers = [ok([repo(n) for n in ("acme/Zeta", "acme/beta", "acme/alpha")], **NEXT), ok([repo(n) for n in ("acme/Beta", "Acme/gamma")])]
    assert names(await GitHubClient(FINE).list_repositories()) == ["acme/alpha", "acme/Beta", "acme/beta", "Acme/gamma", "acme/Zeta"]


@pytest.mark.parametrize("method", ["list_repositories", "list_branches"])
async def test_a_failing_second_page_fails_the_whole_list(github, method):
    first = [repo("acme/app")] if method == "list_repositories" else [branch("main")]
    github.answers = [ok(first, **NEXT), status(500)]
    assert (await failure(CALLS[method](GitHubClient(FINE)))).reason == "unreachable"


async def test_the_next_page_is_never_asked_from_the_address_github_sent(github):
    github.answers = [ok([branch("a")], Link=link(next="https://elsewhere.example/steal?page=7")), ok([branch("b")])]
    await GitHubClient(FINE).list_branches("acme/app")
    assert [(c.url, c.params) for c in github.calls] == [(f"{API}/repos/acme/app/branches", {"per_page": "100", "page": n}) for n in "12"]


# search


def test_search_finds_a_part_of_the_name_and_asks_github_nothing(github):
    listing = Listing(items=[Repository(name=n, default_branch="main", private=True) for n in ("acme/Voice-web", "acme/api", "acme/billing-voice-agent")], truncated=True)
    found = gh.search(listing, " VOICE ")
    assert isinstance(found, Listing) and names(found) == ["acme/Voice-web", "acme/billing-voice-agent"] and found.truncated is True
    assert names(gh.search(listing, "voice-agent")) == ["acme/billing-voice-agent"]
    assert names(gh.search(listing, "main")) == []  # only the name counts
    assert names(listing) == ["acme/Voice-web", "acme/api", "acme/billing-voice-agent"] and listing.truncated is True
    assert github.calls == []


@pytest.mark.parametrize("text", ["", " \t\n"])
def test_search_for_nothing_returns_every_entry_in_the_same_order(text):
    listing = Listing(items=[Branch(name=n, commit_sha=SHA) for n in ("main", "dev")], truncated=False)
    found = gh.search(listing, text)
    assert [(b.name, b.commit_sha) for b in found.items] == [("main", SHA), ("dev", SHA)] and found.truncated is False


# resolve_commit


@pytest.mark.parametrize(("ref", "sent"), [
    ("heads/main", "heads%2Fmain"), ("heads/feature/refunds", "heads%2Ffeature%2Frefunds"), ("tags/v1.4", "tags%2Fv1.4"),
    ("heads/50%#a&b", "heads%2F50%25%23a%26b"), ("heads/größe", "heads%2Fgr%C3%B6%C3%9Fe"), ("tags/" + "a" * 255, "tags%2F" + "a" * 255),
    (SHA, SHA), (SHA.upper(), SHA),
])
@pytest.mark.parametrize("answer", [SHA, SHA.upper()])
async def test_a_ref_becomes_the_commit_github_answers_with(github, ref, sent, answer):
    github.answers = [sha_answer(answer)]
    assert await GitHubClient(FINE).resolve_commit("acme/app", ref) == SHA
    assert [(c.url, c.params, c.headers["accept"]) for c in github.calls] == [(f"{API}/repos/acme/app/commits/{sent}", {}, "application/vnd.github.sha")]


@pytest.mark.parametrize("ref", [
    "", "HEAD", "main", "refs/heads/main", "Heads/main", "remotes/main", SHA[:7], SHA[:39], SHA + "0", "g" * 40, "１" * 40, SHA + "\n", " " + SHA,
    "heads/", "tags/", "heads", "heads//a", "heads/a/", "heads/a//b", "heads/a..b", "tags/../x", " heads/main", "heads/main ", "heads/main\n",
    "heads/a b", "heads/a\tb", "heads/a\u00a0b", "heads/a\x00b", "heads/a\x1bb", "heads/a\x7fb", "heads/a\x9bb", "heads/a\ud800b",
    "heads/a~b", "heads/a^b", "heads/a:b", "heads/a?b", "heads/a*b", "heads/a[b", "heads/a\\b", "heads/" + "a" * 256, "tags/" + "a" * 256,
])
async def test_any_other_ref_is_refused_before_a_request(github, ref):
    assert said(await failure(GitHubClient(FINE).resolve_commit("acme/app", ref))) == ("bad_request", BAD_REF)
    assert github.calls == []


@pytest.mark.parametrize("answer", ["", "main", SHA[:39], SHA + "0", "g" * 40, '{"sha": "' + SHA + '"}', b"\xff" * 40])
async def test_an_answer_that_is_no_sha_cannot_be_read(github, answer):
    github.answers = [sha_answer(answer)]
    assert said(await failure(GitHubClient(FINE).resolve_commit("acme/app", "heads/main"))) == ("bad_answer", UNREADABLE)


async def test_another_commit_than_the_one_asked_for_is_refused(github):
    github.answers = [sha_answer(OTHER_SHA)]
    assert said(await failure(GitHubClient(FINE).resolve_commit("acme/app", SHA))) == ("bad_answer", UNREADABLE)


# rate limits

LIMITS = [(429, {}), (403, {"X-RateLimit-Remaining": "0"}), (403, {})]  # the last is one through its Retry-After alone


@pytest.mark.parametrize(("code", "headers"), LIMITS)
@pytest.mark.parametrize("wait", [0, 60])
async def test_a_short_retry_after_is_waited_for_once(github, code, headers, wait):
    github.answers = [status(code, {**headers, "Retry-After": str(wait)}), ok([branch("main")])]
    assert names(await GitHubClient(FINE).list_branches("acme/app")) == ["main"]
    assert sum(github.sleeps) == wait
    first, second = github.calls
    assert (first.url, first.params, first.headers) == (second.url, second.params, second.headers)


@pytest.mark.parametrize(("code", "headers"), LIMITS)
@pytest.mark.parametrize(("retry_after", "reset", "seconds", "message"), [
    ("61", None, 61, "GitHub is limiting requests. Try again in 61 seconds."),
    ("61", "1800000300", 61, "GitHub is limiting requests. Try again in 61 seconds."),
    ("1.5", None, None, LIMITED_SOMETIME), ("-1", None, None, LIMITED_SOMETIME), ("soon", "later", None, LIMITED_SOMETIME),
    ("Fri, 15 Jan 2027 08:00:30 GMT", None, None, LIMITED_SOMETIME),
    ("1.5", "1800000030", 30, "GitHub is limiting requests. Try again in 30 seconds."),
    ("-1", "1800000030", 30, "GitHub is limiting requests. Try again in 30 seconds."),
])
async def test_any_other_retry_after_raises_at_once(github, code, headers, retry_after, reset, seconds, message):
    github.answers = [status(code, {**headers, "Retry-After": retry_after, **({"X-RateLimit-Reset": reset} if reset else {})})]
    error = await failure(GitHubClient(FINE).list_branches("acme/app"))
    assert said(error) == ("rate_limited", message) and error.retry_after_s == seconds
    assert len(github.calls) == 1 and github.sleeps == []


@pytest.mark.parametrize(("code", "headers"), LIMITS[:2])
@pytest.mark.parametrize(("reset", "seconds", "message"), [
    (None, None, LIMITED_SOMETIME), ("", None, LIMITED_SOMETIME), ("nan", None, LIMITED_SOMETIME), ("inf", None, LIMITED_SOMETIME),
    ("1800000030", 30, "GitHub is limiting requests. Try again in 30 seconds."),  # 29.75 seconds from now
    ("1800003000", 3000, "GitHub is limiting requests. Try again in 50 minutes."),
    ("1799999000", 0, "GitHub is limiting requests. Try again in 0 seconds."),
])
async def test_without_retry_after_the_reset_time_is_told_but_not_waited_for(github, code, headers, reset, seconds, message):
    github.answers = [status(code, {**headers, **({} if reset is None else {"X-RateLimit-Reset": reset})})]
    error = await failure(GitHubClient(FINE).resolve_commit("acme/app", "heads/main"))
    assert said(error) == ("rate_limited", message) and error.retry_after_s == seconds
    assert seconds is None or type(error.retry_after_s) is int
    assert len(github.calls) == 1 and github.sleeps == []


@pytest.mark.parametrize(("seconds", "when"), [(119, "119 seconds"), (120, "2 minutes"), (121, "3 minutes")])
async def test_from_two_minutes_on_the_message_counts_minutes(github, seconds, when):
    github.answers = [status(429, {"Retry-After": str(seconds)})]
    error = await failure(GitHubClient(FINE).list_repositories())
    assert str(error) == f"GitHub is limiting requests. Try again in {when}." and error.retry_after_s == seconds


@pytest.mark.parametrize(("again", "seconds"), [({"Retry-After": "0"}, 0), ({"Retry-After": "7"}, 7), ({}, None), ({"X-RateLimit-Reset": "1800000030"}, 30)])
async def test_a_request_is_repeated_only_once(github, again, seconds):
    github.answers = [status(429, {"Retry-After": "0"}), status(429, again)]
    error = await failure(GitHubClient(FINE).list_branches("acme/app"))
    assert error.reason == "rate_limited" and error.retry_after_s == seconds
    assert len(github.calls) == 2 and sum(github.sleeps) == 0


def limited_pages(*waits):
    """The answers of a list with one page for each entry: the seconds it asks for before it is given, or None."""
    answers = []
    for i, wait in enumerate(waits):
        if wait is not None:
            answers.append(status(429, {"Retry-After": str(wait)}))
        answers.append(ok([branch(f"b{i}")], **(NEXT if i < len(waits) - 1 else {})))
    return answers


async def test_one_call_waits_sixty_seconds_in_total(github):
    c = GitHubClient(FINE)
    github.answers = limited_pages(None, 40, None, None, 20)
    assert names(await c.list_branches("acme/app")) == ["b0", "b1", "b2", "b3", "b4"]
    assert sum(github.sleeps) == 60

    github.sleeps.clear()
    github.calls.clear()
    github.answers = limited_pages(None, 40, None, None, 30)  # the same client: this call starts from zero
    error = await failure(c.list_branches("acme/app"))
    assert said(error) == ("rate_limited", "GitHub is limiting requests. Try again in 30 seconds.") and error.retry_after_s == 30
    assert sum(github.sleeps) == 40 and len(github.calls) == 6


async def test_both_requests_of_check_share_the_sixty_seconds(github):
    github.answers = [status(429, {"Retry-After": "40"}), ok([repo("acme/app")]), status(403, {"Retry-After": "30"})]
    error = await failure(GitHubClient(FINE).check())
    assert error.reason == "rate_limited" and error.retry_after_s == 30
    assert sum(github.sleeps) == 40 and len(github.calls) == 3


async def test_calls_that_run_at_the_same_time_each_have_their_own_sixty_seconds(github):
    seen = set()

    def serve(call):
        if call.url in seen:
            return ok([branch("main")])
        seen.add(call.url)
        return status(429, {"Retry-After": "40"})

    github.serve = serve
    c = GitHubClient(FINE)
    found = await asyncio.gather(*(c.list_branches(f"acme/{n}") for n in ("a", "b", "c")))
    assert [names(f) for f in found] == [["main"]] * 3 and sum(github.sleeps) == 120


# errors


@pytest.mark.parametrize("method", ["list_repositories", "list_branches", "resolve_commit"])
@pytest.mark.parametrize(("code", "headers", "reason", "message"), [
    (401, {}, "bad_token", REJECTED), (401, {"Retry-After": "1"}, "bad_token", REJECTED),
    (403, {}, "no_access", FORBIDDEN), (403, {"X-RateLimit-Remaining": "59"}, "no_access", FORBIDDEN),
    *((code, {"Location": "https://elsewhere.example/x"}, "moved", MOVED) for code in (301, 302, 307, 308)),
    (500, {}, "unreachable", "GitHub could not answer (HTTP 500). Try again later."),
    (503, {"Retry-After": "1"}, "unreachable", "GitHub could not answer (HTTP 503). Try again later."),
    *((code, {}, "bad_answer", f"GitHub gave an unexpected answer (HTTP {code}).") for code in (201, 204, 303, 304, 400, 418)),
])
async def test_what_each_status_means(github, method, code, headers, reason, message):
    github.answers = [status(code, headers)]
    assert said(await failure(CALLS[method](GitHubClient(FINE)))) == (reason, message)
    assert len(github.calls) == 1 and github.sleeps == []


@pytest.mark.parametrize(("method", "code", "reason", "message"), [
    ("list_repositories", 404, "bad_answer", "GitHub gave an unexpected answer (HTTP 404)."),
    ("list_repositories", 409, "bad_answer", "GitHub gave an unexpected answer (HTTP 409)."),
    ("list_branches", 404, "not_found", "GitHub can't find acme/app, or the token has no access to it."),
    ("list_branches", 409, "bad_answer", "GitHub gave an unexpected answer (HTTP 409)."),
    ("list_branches", 422, "bad_answer", "GitHub gave an unexpected answer (HTTP 422)."),
    ("resolve_commit", 404, "not_found", "GitHub can't find acme/app, or the token has no access to it."),
    ("resolve_commit", 409, "not_found", "acme/app has no commits yet."),
    ("resolve_commit", 422, "not_found", "acme/app has no heads/main."),
])
async def test_what_a_status_means_depends_on_the_call(github, method, code, reason, message):
    github.answers = [status(code)]
    assert said(await failure(CALLS[method](GitHubClient(FINE)))) == (reason, message)


async def test_a_ref_that_is_not_there_is_named_as_it_was_given(github):
    github.answers = [status(422)]
    error = await failure(GitHubClient(FINE).resolve_commit("acme/app", SHA.upper()))
    assert said(error) == ("not_found", f"acme/app has no {SHA.upper()}.")


@pytest.mark.parametrize("method", CALLS)
@pytest.mark.parametrize(("raised", "message"), [
    (httpx.ConnectError("refused"), UNREACHABLE), (httpx.ReadTimeout("too slow"), UNREACHABLE), (httpx.RemoteProtocolError("cut off"), UNREACHABLE),
    (gh.netguard.UnsafeURL("The host is not allowed."), "GitHub was not called: The host is not allowed."),
    (gh.netguard.ProxyRefused("The proxy may not be asked."), "GitHub was not called: The proxy may not be asked."),
])
async def test_no_answer_at_all_is_not_tried_again(github, method, raised, message):
    github.answers = [raised]
    assert said(await failure(CALLS[method](GitHubClient(FINE)))) == ("unreachable", message)
    assert len(github.calls) == 1 and github.sleeps == []


def without(row, key):
    return {k: v for k, v in row.items() if k != key}


@pytest.mark.parametrize(("token", "method", "body"), [
    (FINE, "list_repositories", installed(repo("acme/app"))), (FINE, "list_repositories", None), (FINE, "list_repositories", ["acme/app"]),
    (INSTALLATION, "list_repositories", [repo("acme/app")]), (INSTALLATION, "list_repositories", {"total_count": 0}),
    (INSTALLATION, "list_repositories", {"total_count": 0, "repositories": None}),
    *((FINE, "list_repositories", [repo("acme/ok"), without(repo("acme/app"), key)]) for key in ("full_name", "default_branch", "private")),
    *((FINE, "list_repositories", [repo("acme/app", **{key: value})]) for key, value in (("default_branch", None), ("private", "true"), ("private", 1))),
    *((FINE, "list_repositories", [{**repo("acme/app"), "full_name": value}]) for value in (7, "acme", "acme/..", "acme/app/branches", "acme/app\n")),
    (FINE, "list_branches", {"message": "words"}), (FINE, "list_branches", ["main"]),
    *((FINE, "list_branches", [branch("ok"), without(branch("main"), key)]) for key in ("name", "commit")),
    *((FINE, "list_branches", [{**branch("main"), **wrong}]) for wrong in ({"name": 7}, {"commit": None}, {"commit": SHA}, {"commit": {}}, {"commit": {"sha": 7}})),
])
async def test_an_answer_of_another_shape_cannot_be_read(github, token, method, body):
    github.answers = [ok(body)]
    assert said(await failure(CALLS[method](GitHubClient(token)))) == ("bad_answer", UNREADABLE)


async def test_check_does_not_ask_for_a_repository_whose_name_is_no_name(github):
    github.answers = [ok([{**repo("acme/app"), "full_name": "acme/../../user"}])]
    assert said(await failure(GitHubClient(FINE).check())) == ("bad_answer", UNREADABLE)
    assert len(github.calls) == 1


@pytest.mark.parametrize("method", ["check", "list_repositories", "list_branches"])
@pytest.mark.parametrize("content", [b"", b"<html>sign in</html>", b"[", b'["\xff\xfe"]'])
async def test_an_answer_that_is_no_json_cannot_be_read(github, method, content):
    github.answers = [httpx.Response(200, content=content)]
    assert said(await failure(CALLS[method](GitHubClient(FINE)))) == ("bad_answer", UNREADABLE)


# the log


def logged(caplog):
    return [r for r in caplog.records if r.name == "app.github_sync.client"]


async def test_an_answer_other_than_200_is_logged_once(github, caplog):
    caplog.set_level(logging.DEBUG)
    c = GitHubClient(FINE)
    github.answers = [status(404, {"X-GitHub-Request-Id": "C0DE:1A2B", "X-Served-By": "a-machine"}), status(422, {"X-GitHub-Request-Id": "C0DE:3C4D"})]
    await failure(c.list_branches("acme/app"))
    await failure(c.resolve_commit("acme/app", "heads/feature/refunds"))
    first, second = logged(caplog)
    assert first.levelno == second.levelno == logging.WARNING
    text = first.getMessage()
    assert "/repos/acme/app/branches" in text and "404" in text and "C0DE:1A2B" in text
    assert "per_page" not in text and "?" not in text and "a-machine" not in text and "words of GitHub" not in text
    text = second.getMessage()
    assert "/repos/acme/app/commits/heads%2Ffeature%2Frefunds" in text and "422" in text and "C0DE:3C4D" in text


async def test_a_limited_answer_is_logged_also_when_the_request_is_repeated(github, caplog):
    caplog.set_level(logging.DEBUG)
    github.answers = [status(429, {"Retry-After": "1", "X-GitHub-Request-Id": "C0DE:5E6F"}), ok([branch("main")])]
    await GitHubClient(FINE).list_branches("acme/app")
    [record] = logged(caplog)
    assert record.levelno == logging.WARNING and "429" in record.getMessage() and "C0DE:5E6F" in record.getMessage()


async def test_a_good_answer_is_not_logged(github, caplog):
    caplog.set_level(logging.DEBUG)
    github.answers = [ok([branch("main")])]
    await GitHubClient(FINE).list_branches("acme/app")
    assert logged(caplog) == []


# the token


@pytest.mark.parametrize("token", [FINE, INSTALLATION, CLASSIC, OAUTH])
async def test_the_token_is_nowhere_but_in_its_header(github, caplog, token):
    caplog.set_level(logging.DEBUG)
    c = GitHubClient(token)
    page = installed(repo("acme/app")) if token == INSTALLATION else [repo("acme/app")]
    good = {"check": [ok(page), ok([])], "list_repositories": [ok(page)], "list_branches": [ok([branch("main")])], "resolve_commit": [sha_answer(SHA)]}
    request = httpx.Request("GET", API, headers={"Authorization": f"Bearer {token}"})
    echo = {"X-Echo": token}
    bad = [
        lambda: httpx.Response(401, headers=echo, json={"message": f"Bad credentials {token}"}, request=request),
        lambda: httpx.Response(403, headers=echo, text=token, request=request),
        lambda: httpx.Response(404, headers=echo, text=token, request=request),
        lambda: httpx.Response(418, headers=echo, text=token, request=request),
        lambda: httpx.Response(429, headers=echo, text=token, request=request),
        lambda: httpx.Response(302, headers={"Location": f"https://elsewhere.example/{token}"}, request=request),
        lambda: httpx.Response(500, headers=echo, text=token, request=request),
        lambda: httpx.Response(200, headers=echo, text=token, request=request),  # neither JSON nor a SHA
        lambda: httpx.ConnectError(f"refused {token}", request=request),
        lambda: httpx.ReadTimeout(f"too slow {token}", request=request),
        lambda: gh.netguard.UnsafeURL("The host is not allowed."),
    ]
    shown = [str(c), repr(c)]
    for method, call in CALLS.items():
        github.answers = list(good[method])
        result = await call(c)
        shown += [str(result), repr(result), *(repr(item) for item in getattr(result, "items", []))]
        for answer in bad:
            github.answers = [answer()]
            error = await failure(call(c))
            shown += [str(error), repr(error), repr(error.args), repr(vars(error))]
    for refused in ("Bearer " + SECRET, SECRET + " " + SECRET, "github_pat_" + SECRET + "-", "ghs_" + SECRET + "/"):
        with pytest.raises(GitHubError) as caught:
            GitHubClient(refused)
        shown += [str(caught.value), repr(caught.value), repr(caught.value.args), repr(vars(caught.value))]
    assert len(github.calls) == 5 + 4 * len(bad)
    shown += [c.url + repr(c.params) for c in github.calls]
    shown += [logging.Formatter().format(r) + repr(vars(r)) for r in caplog.records]
    assert logged(caplog)
    assert [text for text in shown if SECRET in text] == []
