# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What a hostile or broken sender can do to the webhooks and the intake API. No platform is called."""
import asyncio
import gzip
import json
import secrets
import time
from urllib.parse import urlencode

import httpx
import pytest
from app import elevenlabs_import, intake_body
from app.db import engine, session_scope
from app.main import app
from app.routers import calls_intake
from app.routers import el_webhook, sarvam_webhook
from conftest import sign_in
from fastapi import HTTPException
from fastapi.testclient import TestClient
from app.models import RawPayload
from sqlalchemy import select
from starlette.requests import ClientDisconnect

SECRET = "whsec_" + "ab12" * 8
VAPI = "/observability/v1/vapi/observe"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(elevenlabs_import, "complete", nothing)
    monkeypatch.setattr(elevenlabs_import, "_in_flight", set())


@pytest.fixture()
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        sign_in(c, f"Attack {secrets.token_hex(3)}")

        def agent(provider, **cfg):
            r = c.post("/api/v1/agents", json={"name": provider, "provider": provider, "provider_config": cfg})
            assert r.status_code == 200, r.text
            return r.json()["id"]

        agent("elevenlabs", agent_id="agent_a")
        agent("sarvam", app_id="app-a")
        c.bolna = [agent("bolna", agent_id=f"bol-{n}") for n in "ab"]
        c.paths = {"bolna": c.get(f"/api/v1/agents/{c.bolna[0]}/webhook").json()["path"], "vapi": VAPI}
        for name in ("elevenlabs", "sarvam"):
            c.get(f"/api/v1/integrations/{name}-webhook")
            c.paths[name] = c.put(f"/api/v1/integrations/{name}-webhook/secret", json={"secret": SECRET}).json()["path"]
        c.key = c.post("/api/v1/api-keys", json={"name": "ingest"}).json()["key"]
        yield c


def send(c, name, body):
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    headers = {"elevenlabs": lambda: {"ElevenLabs-Signature": el_webhook.sign(SECRET, raw)}, "sarvam": lambda: sarvam_webhook.sign(SECRET, raw),
               "bolna": dict, "vapi": lambda: {"X-API-Key": c.key}}[name]()
    return c.post(c.paths[name], content=raw, headers={"content-type": "application/json", **headers})


def bolna(cid, **more):
    return {"id": cid, "agent_id": "bol-a", "status": "completed", "transcript": "assistant: Hello\nuser: I lost my card", **more}


def vapi(cid, **more):
    return {"message": {"type": "end-of-call-report", "call": {"id": cid}, "artifact": {"messages": [{"role": "bot", "message": "Hello"}, {"role": "user", "message": "Hi"}]}, **more}}


def elevenlabs(cid, **more):
    return {"type": "post_call_transcription", "data": {"conversation_id": cid, "agent_id": "agent_a", "transcript": [{"role": "agent", "message": "Hello"}, {"role": "user", "message": "Hi"}], **more}}


def sarvam(cid, **more):
    return {"app_id": "app-a", "interaction_id": cid, "interaction_transcript": [{"role": "agent", "en_text": "Hello"}, {"role": "user", "en_text": "Hi"}], **more}


MAKE = {"bolna": bolna, "vapi": vapi, "elevenlabs": elevenlabs, "sarvam": sarvam}


@pytest.mark.parametrize("stamp", ["²", "9" * 5000])
def test_a_timestamp_that_is_no_number_is_refused(client, stamp):
    for name, headers in (("elevenlabs", {"ElevenLabs-Signature": f"t={stamp},v0=aa"}), ("sarvam", {"Sarvam-Timestamp": stamp, "Sarvam-Signature": "sha256=aa"})):
        r = client.post(client.paths[name], content=b"{}", headers={k: v.encode("latin-1") for k, v in headers.items()})
        assert r.status_code == 401, (name, r.status_code)


@pytest.mark.parametrize("name", list(MAKE))
def test_a_body_that_cannot_be_read_is_refused(client, name):
    for raw in (b"", b"{", b"[]", b"null", b"1", b"\xff\xfe{}", b"[" * 100_000):
        assert send(client, name, raw).status_code in (400, 422), raw[:10]
    assert send(client, name, b'{"x":"' + b"A" * (33 * 1024 * 1024) + b'"}').status_code == 413


@pytest.mark.parametrize(("name", "odd"), [
    ("elevenlabs", {"transcript": "abc"}), ("elevenlabs", {"metadata": "x"}), ("elevenlabs", {"metadata": {"start_time_unix_secs": 1e30}}), ("elevenlabs", {"conversation_id": "a\x00b"}),
    ("sarvam", {"interaction_transcript": 5}), ("sarvam", {"interaction_id": "c" * 900}), ("bolna", {"telephony_data": "x"}), ("bolna", {"id": "a\x00b"}),
    ("vapi", {"call": "x"}), ("vapi", {"artifact": {"messages": [1]}}), ("vapi", {"call": {"id": "c" * 900}}), ("vapi", {"startedAt": 5}),
])
def test_a_field_of_the_wrong_type_is_refused(client, name, odd):
    body = MAKE[name]("odd")
    (body["message"] if name == "vapi" else body["data"] if name == "elevenlabs" else body).update(odd)
    refused(send(client, name, body), name)


def refused(answer, name):
    """A webhook says "not stored" with a 200 (contract §6.4): a platform turns off one that keeps failing."""
    if name in ("elevenlabs", "sarvam", "bolna"):
        assert (answer.status_code, answer.json()["stored"]) == (200, False), answer.text
    else:
        assert answer.status_code == 422, answer.text


@pytest.mark.parametrize("name", list(MAKE))
def test_the_original_is_kept_when_it_cannot_be_read_but_not_when_it_is_refused_unread(client, name):
    """Limits come before saving, and saving before parsing: a delivery that our parser fails on can be parsed again."""
    def kept():
        with session_scope() as db:
            return [r.status for r in db.scalars(select(RawPayload).where(RawPayload.source == name, RawPayload.project_id == pid).order_by(RawPayload.id))]

    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    assert send(client, name, b'{"x":"' + b"A" * (33 * 1024 * 1024) + b'"}').status_code == 413
    if name in ("elevenlabs", "sarvam"):
        assert client.post(client.paths[name], content=json.dumps(MAKE[name]("forged"))).status_code == 401
    assert kept() == []
    odd = {"elevenlabs": {"metadata": "x"}, "sarvam": {"interaction_transcript": 5}, "bolna": {"telephony_data": "x"}, "vapi": {"call": "x"}}[name]
    body = MAKE[name]("odd")
    (body["message"] if name == "vapi" else body["data"] if name == "elevenlabs" else body).update(odd)
    refused(send(client, name, body), name)
    assert kept() == ["failed"]
    assert send(client, name, MAKE[name]("fine")).status_code in (200, 201) and kept() == ["failed", "stored"]


def test_values_json_cannot_carry_do_not_break_the_list_of_conversations(client):
    """An Ingest key could store a NaN or half a surrogate pair, and every page listing that conversation answered 500."""
    nan, text = float("nan"), "a\x00b \ud800"
    key = {"X-API-Key": client.key}
    turns = [{"role": "agent", "content": "Hello", "start_time": 0, "end_time": 1}, {"role": "user", "content": text, "start_time": 2, "end_time": nan}]
    sent = [
        client.post("/observability/v1/observe", content=json.dumps({"call_id": "p1", "transcript_json": turns, "metadata": {"score": nan, "t": text}}), headers={**key, "content-type": "application/json"}),
        client.post("/api/v1/calls/add", data={"transcript": "Agent: Hi\nCaller: Hello", "external_id": "p2", "duration_s": "nan", "metadata": '{"a": Infinity, "b": "\\ud800"}'}, headers=key),
        send(client, "vapi", vapi("p3", cost=nan, endedReason="r" * 500)),
        send(client, "bolna", bolna("p4", total_cost=float("inf"), summary=text, user_number="9" * 900)),
    ]
    assert [r.status_code for r in sent] == [201, 200, 201, 200], [r.text for r in sent]
    listed = client.get("/api/v1/calls?limit=100")
    assert listed.status_code == 200 and {c["external_id"] for c in listed.json()} == {"p1", "p2", "p3", "p4"}
    for call in listed.json():
        assert client.get(f"/api/v1/calls/{call['id']}").status_code == 200


def test_a_turn_that_is_not_text_is_stored_as_text(client):
    cid = send(client, "elevenlabs", elevenlabs("t1", transcript=[{"role": "user", "message": {"a": 1}}])).json()["id"]
    assert client.get(f"/api/v1/calls/{cid}").json()["transcript"][0]["content"] == "{'a': 1}"


def test_a_bolna_token_cannot_change_another_agents_conversation(client):
    other = client.get(f"/api/v1/agents/{client.bolna[1]}/webhook").json()["path"]
    cid = client.post(other, json=bolna("mine", agent_id="bol-b")).json()["id"]
    forged = bolna("mine", transcript="assistant: FORGED\nuser: FORGED")
    del forged["agent_id"]
    assert send(client, "bolna", forged).json()["stored"] is False
    call = client.get(f"/api/v1/calls/{cid}").json()
    assert call["agent_id"] == client.bolna[1] and "FORGED" not in json.dumps(call["transcript"])


@pytest.mark.parametrize("name", list(MAKE))
def test_no_database_connection_is_held_while_a_body_arrives(client, monkeypatch, name):
    """Sixty senders that never finished their body took every connection, and the whole server stood still."""
    held = []

    async def reading(*_a):
        held.append(engine.pool.checkedout())  # pyright: ignore[reportAttributeAccessIssue]
        raise HTTPException(408, "late")

    for module in (calls_intake, el_webhook, sarvam_webhook):
        monkeypatch.setattr(module, "read_body", reading)
    monkeypatch.setattr("app.routers.compat.read_body", reading)
    until = time.monotonic() + 5  # the set-up requests give theirs back a moment after they answer
    while engine.pool.checkedout() and time.monotonic() < until:  # pyright: ignore[reportAttributeAccessIssue]
        time.sleep(0.01)
    assert send(client, name, b"{}").status_code == 408
    assert held == [0]


async def test_a_body_that_does_not_arrive_is_given_up(monkeypatch):
    monkeypatch.setattr(intake_body, "READ_SECONDS", 0.05)

    class Stalled:
        async def stream(self):
            yield b"{"
            await asyncio.sleep(30)

    start = time.monotonic()
    with pytest.raises(HTTPException) as exc:
        await intake_body.read_body(Stalled(), 1000)  # type: ignore[arg-type]
    assert exc.value.status_code == 408 and time.monotonic() - start < 5


async def test_a_sender_that_hangs_up_is_no_server_error():
    class Gone:
        async def stream(self):
            yield b"{"
            raise ClientDisconnect

    with pytest.raises(HTTPException) as exc:
        await intake_body.read_body(Gone(), 1000)  # type: ignore[arg-type]
    assert exc.value.status_code == 400


# the intake API: traces and conversations, with a project key

OBSERVE = "/observability/v1/observe/"
FORM, MULTIPART = "application/x-www-form-urlencoded", "multipart/form-data; boundary=b"
INTAKE = [("/v1/traces", "application/json"), ("/v1/traces", "application/x-protobuf"), ("/api/public/otel/v1/traces", "application/json"),
          (OBSERVE, "application/json"), (OBSERVE, FORM), (OBSERVE, MULTIPART), (OBSERVE, "text/plain")]


async def drive(key, path, media, *chunks, then="done"):
    """(status, answer, connections held at each read, bytes the app took) of a request sent in `chunks` to the whole
    app. `then`: after them the sender is "done", "stalls" or "hangs up"."""
    chunks, held, took, sent = list(chunks), [], [], []

    async def receive():
        held.append(engine.pool.checkedout())  # pyright: ignore[reportAttributeAccessIssue]
        if chunks:
            took.append(len(chunks[0]))
            return {"type": "http.request", "body": chunks.pop(0), "more_body": bool(chunks) or then != "done"}
        if then == "stalls":
            await asyncio.sleep(30)
        return {"type": "http.disconnect"}

    async def answer(message):
        sent.append(message)

    until = time.monotonic() + 5  # the set-up requests give theirs back a moment after they answer
    while engine.pool.checkedout() and time.monotonic() < until:  # pyright: ignore[reportAttributeAccessIssue]
        await asyncio.sleep(0.01)
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
             "headers": [(b"host", b"x"), (b"content-type", media.encode()), (b"x-api-key", key.encode())], "client": ("127.0.0.1", 1), "server": ("x", 80)}
    await app(scope, receive, answer)
    return sent[0]["status"], b"".join(m.get("body", b"") for m in sent[1:]).decode(), held, sum(took)


@pytest.mark.parametrize(("path", "media"), INTAKE)
async def test_a_slow_sender_to_the_intake_api_is_given_up(client, monkeypatch, path, media):
    """408 after the deadline, and no database connection held until then."""
    monkeypatch.setattr(intake_body, "READ_SECONDS", 0.1)
    start = time.monotonic()
    status, said, held, _ = await drive(client.key, path, media, b"{", then="stalls")
    assert status == 408 and "did not arrive in time" in said and time.monotonic() - start < 10
    assert len(held) >= 2 and set(held) == {0}


@pytest.mark.parametrize(("path", "media"), INTAKE)
async def test_a_body_without_end_is_cut_off_at_the_limit(client, path, media):
    """No Content-Length says how much is coming: reading stops soon after the limit, not at the end of what is sent."""
    limit = 5 if path == OBSERVE else 20
    status, said, _, took = await drive(client.key, path, media, *[b"A" * 1024 * 1024] * 60)
    assert status == 413 and limit * 1024 * 1024 < took <= (limit + 2) * 1024 * 1024
    assert ("larger than 20971520 bytes" if limit == 20 else "too large") in said


@pytest.mark.parametrize(("path", "media"), INTAKE)
async def test_a_sender_to_the_intake_api_that_hangs_up_is_no_server_error(client, path, media):
    assert (await drive(client.key, path, media, b"{", then="hangs up"))[0] == 400


async def test_the_sign_in_route_gives_up_on_an_endless_or_slow_body(client, monkeypatch):
    """Open to anyone, and held in memory before it is passed on."""
    path = "/api/auth/sign-in/email"
    status, _, _, took = await drive("", path, "application/json", *[b"A" * 256 * 1024] * 40)
    assert status == 413 and took <= 2 * 1024 * 1024
    monkeypatch.setattr(intake_body, "READ_SECONDS", 0.1)
    status, _, held, _ = await drive("", path, "application/json", b"{", then="stalls")
    assert status == 408 and set(held) == {0}


def test_traces_keep_their_own_limit_and_compression(client):
    key, body = {"X-API-Key": client.key, "content-type": "application/json"}, b'{"resourceSpans": []}'
    post = lambda content, **headers: client.post("/v1/traces", content=content, headers={**key, **headers})  # noqa: E731
    assert post(body).status_code == post(gzip.compress(body), **{"content-encoding": "gzip"}).status_code == 200
    declared = post(b"{}", **{"content-length": str(20 * 1024 * 1024 + 1)})  # refused on the sender's word, before reading
    inflated = post(gzip.compress(b" " * (20 * 1024 * 1024 + 1)), **{"content-encoding": "gzip"})
    for r in (declared, inflated):
        assert r.status_code == 413 and "larger than 20971520 bytes" in r.json()["detail"]
    assert post(gzip.compress(body)[:-9], **{"content-encoding": "gzip"}).status_code == 400
    assert post(body, **{"content-encoding": "br"}).status_code == 415


@pytest.mark.parametrize("how", ["urlencoded", "multipart", "multipart with a file"])
def test_a_conversation_sent_as_a_form_is_stored(client, how):
    said = "Grüße & 100% = नमस्ते"
    fields = {"call_id": f"form {how}", "transcript_json": json.dumps([{"role": "agent", "content": "Hello"}, {"role": "user", "content": said}]),
              "metadata": '{"queue": "a&b"}', "call_ended_reason": "customer-ended-call", "customer_number": "+49 30 1234"}
    if how == "urlencoded":
        sent = {"content": urlencode(fields), "headers": {"content-type": FORM}}
    else:
        more = {"voice_recording": ("a.wav", b"\x00\xff" * 700_000, "audio/wav")} if "file" in how else {}  # past 1 MB a file goes to disk
        built = httpx.Request("POST", "http://x", files={**{k: (None, v) for k, v in fields.items()}, **more})
        sent = {"content": built.read(), "headers": {"content-type": built.headers["content-type"]}}
    r = client.post(OBSERVE, content=sent["content"], headers={**sent["headers"], "X-API-Key": client.key})
    assert r.status_code == 201, r.text
    call = client.get(f"/api/v1/calls/{r.json()['id']}").json()
    assert [t["content"] for t in call["transcript"]] == ["Hello", said]
    assert (call["external_id"], call["metadata"]["queue"], call["ended_reason"], call["customer_number"]) == (f"form {how}", "a&b", "customer-ended-call", "+49 30 1234")


@pytest.mark.parametrize(("media", "body", "status"), [("multipart/form-data", b"--b\r\n", 400), (MULTIPART, b"--b\r\nnonsense", 422), (FORM, b"call_id=x", 422), (FORM, b"", 422), ("text/plain", b"hello", 422)])
def test_a_form_that_holds_no_conversation_is_refused(client, media, body, status):
    assert client.post(OBSERVE, content=body, headers={"content-type": media, "X-API-Key": client.key}).status_code == status
