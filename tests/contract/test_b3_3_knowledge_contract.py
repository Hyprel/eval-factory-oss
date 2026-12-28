# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-3 knowledge base and pinned context (bucket3-contract.md §5.3, §5.4, §7, §13 item 6). Every file is made here.
What the judge is given needs `eval/engine.py`: see the engine file."""
import hashlib
import io
import json
import secrets
import struct
import zipfile
import zlib
from xml.sax.saxutils import escape

import pytest
from background import worker  # noqa: F401
from test_b2_1_support import client, stores  # noqa: F401
from test_b2_5_support import in_clickhouse, in_files, in_postgres
from test_b2_5_support import settle as erase
from test_b3_3_support import (B2_5_HEAD, Project, add_text, context_of, one, platform_call, settle, snapshot_of, sql, trace_of,
                               turns, vapi_report)

LIMIT = 40_960
NO_TEXT = "This PDF has no text in it"

# -- files --------------------------------------------------------------------------------------------------------------


def _pdf(objects: list[bytes], trailer: str = "") -> bytes:
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R {trailer}>>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def _stream(data: bytes, extra: str = "") -> bytes:
    return f"<< {extra}/Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"


def _page(resources: str) -> list[bytes]:
    return [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << {resources} >> >>".encode()]


FONT = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"


def text_pdf(text: str) -> bytes:
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    return _pdf([*_page("/Font << /F1 5 0 R >>"), _stream(content), FONT])


def scan_pdf() -> bytes:
    """One page that is only a picture."""
    picture = _stream(bytes(range(64)), "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 8 ")
    return _pdf([*_page("/XObject << /Im1 5 0 R >>"), _stream(b"q 612 0 0 792 0 0 cm /Im1 Do Q"), picture])


def _rc4(key: bytes, data: bytes) -> bytes:
    s, j = list(range(256)), 0
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) % 256
        s[i], s[j] = s[j], s[i]
    i = j = 0
    out = bytearray()
    for byte in data:
        i = (i + 1) % 256
        j = (j + s[i]) % 256
        s[i], s[j] = s[j], s[i]
        out.append(byte ^ s[(s[i] + s[j]) % 256])
    return bytes(out)


def encrypted_pdf(text: str) -> bytes:
    """The standard security handler, 40-bit (PDF 1.4 §3.5), with a user password nobody types in."""
    pad = bytes.fromhex("28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A")
    user, owner = (b"user-secret" + pad)[:32], (b"owner-secret" + pad)[:32]
    permissions, ident = -4, hashlib.md5(b"b33-contract").digest()
    o = _rc4(hashlib.md5(owner).digest()[:5], user)
    key = hashlib.md5(user + o + struct.pack("<i", permissions) + ident).digest()[:5]
    u = _rc4(key, pad)
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    object_key = hashlib.md5(key + struct.pack("<I", 4)[:3] + b"\x00\x00").digest()[:10]
    encrypt = f"<< /Filter /Standard /V 1 /R 2 /Length 40 /P {permissions} /O <{o.hex()}> /U <{u.hex()}> >>".encode()
    return _pdf([*_page("/Font << /F1 5 0 R >>"), _stream(_rc4(object_key, content)), FONT, encrypt],
                f"/Encrypt 6 0 R /ID [<{ident.hex()}> <{ident.hex()}>] ")


_TYPES = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" '
          'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
         'Target="word/document.xml"/></Relationships>')
_OPEN = ('<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
         "<w:body><w:p><w:r><w:t>")
_CLOSE = "</w:t></w:r></w:p></w:body></w:document>"


def docx(text: str) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _TYPES)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("word/document.xml", _OPEN + escape(text) + _CLOSE)
    return out.getvalue()


def zip_bomb(gigabytes: int = 1) -> bytes:
    """A .docx of about a megabyte whose text is a gigabyte."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("[Content_Types].xml", _TYPES)
        z.writestr("_rels/.rels", _RELS)
        with z.open("word/document.xml", "w", force_zip64=True) as body:
            body.write(_OPEN.encode())
            chunk = b"a" * (1 << 20)
            for _ in range(gigabytes * 1024):
                body.write(chunk)
            body.write(_CLOSE.encode())
    return out.getvalue()


# -- helpers --------------------------------------------------------------------------------------------------------------


def knowledge(t: Project, agent: int, **kwargs) -> dict:
    return t.get(f"/agents/{agent}/knowledge", **kwargs)


def upload(t: Project, agent: int, name: str, data: bytes, **kwargs):
    return t.request("POST", f"/agents/{agent}/knowledge", files={"file": (name, data, "application/octet-stream")}, **kwargs)


def stored(agent: int) -> list:
    return sql("SELECT id, name, kind, text, bytes, sha256, project_id FROM knowledge_documents WHERE agent_id = :a ORDER BY created_at, id", a=agent)


def statuses(t: Project, agent: int) -> list[str]:
    return [d["status"] for d in sorted(knowledge(t, agent)["documents"], key=lambda d: d["id"])]


# -- tests ----------------------------------------------------------------------------------------------------------------


def test_01_text_is_taken_out_of_each_kind_of_file(client):
    t = Project(client)
    agent = t.agent("Desk")
    files = [("hours.pdf", text_pdf("Synthetic pdf says open till nine"), "Synthetic pdf says open till nine"),
             ("returns.docx", docx("Synthetic docx says return in thirty days"), "Synthetic docx says return in thirty days"),
             ("plain.txt", "Synthetic txt says café at gate 7".encode(), "Synthetic txt says café at gate 7"),
             ("notes.md", b"# Synthetic\n\nmd says no refunds on gift cards", "md says no refunds on gift cards")]
    made = []
    for name, data, words in files:
        answer = upload(t, agent, name, data)
        assert answer.status_code == 201, f"{name}: {answer.status_code} {answer.text[:300]}"
        doc = answer.json()
        assert set(doc) >= {"id", "name", "kind", "bytes", "status", "reason", "created_at"} and doc["status"] == "used" and not doc["reason"], doc
        assert doc["kind"] == name.rsplit(".", 1)[1] and doc["name"], doc
        made.append(doc)
        row = next(r for r in stored(agent) if r.id == doc["id"])
        assert words in row.text and doc["bytes"] == row.bytes == len(row.text.encode()), (name, row.text[:200])
        assert row.project_id == t.project_id and row.sha256
    listed = knowledge(t, agent)
    assert [d["id"] for d in listed["documents"]] == [d["id"] for d in made], "oldest first"
    assert listed["limit_bytes"] == LIMIT and listed["used_bytes"] == sum(d["bytes"] for d in made), listed
    pasted = add_text(t, agent, "Pasted", "Synthetic pasted text.")
    assert (pasted["name"], pasted["kind"], pasted["bytes"], pasted["status"]) == ("Pasted", "text", len("Synthetic pasted text."), "used"), pasted


@pytest.mark.parametrize("name,make,says", [
    ("scan.pdf", scan_pdf, NO_TEXT),
    ("locked.pdf", lambda: encrypted_pdf("Synthetic secret"), ""),
    ("broken.pdf", lambda: b"%PDF-1.7\nthis is not a document", ""),
    ("broken.docx", lambda: b"PK\x03\x04 this is not a zip", ""),
    ("tool.exe", lambda: b"MZ\x90\x00synthetic", ""),
    ("picture.png", lambda: b"\x89PNG\r\n\x1a\n" + zlib.compress(b"synthetic"), ""),
    ("bomb.docx", zip_bomb, ""),
], ids=["scan", "encrypted", "broken-pdf", "broken-docx", "unknown", "picture", "zip-bomb"])
def test_02_a_file_without_readable_text_is_refused_and_nothing_is_stored(client, name, make, says):
    t = Project(client)
    agent = t.agent("Desk")
    add_text(t, agent, "Before", "Synthetic text already there.")
    data = make()
    assert len(data) <= 10 * 1024 * 1024
    answer = upload(t, agent, name, data)
    assert answer.status_code == 422, f"{answer.status_code} {answer.text[:300]}"
    assert says in answer.text, answer.text
    assert [r.name for r in stored(agent)] == ["Before"]
    assert [d["name"] for d in knowledge(t, agent)["documents"]] == ["Before"]


def test_03_too_large_or_empty_uploads_are_refused(client):
    t = Project(client)
    agent = t.agent("Desk")
    large = upload(t, agent, "large.txt", b"a" * (10 * 1024 * 1024 + 1))
    assert large.status_code in (413, 422), f"{large.status_code} {large.text[:300]}"
    for body in ({}, {"name": "x"}, {"text": "x"}, {"name": "x", "text": ""}):
        answer = t.request("POST", f"/agents/{agent}/knowledge", json=body)
        assert answer.status_code == 422, f"{body}: {answer.status_code} {answer.text[:300]}"
    assert not stored(agent)


def test_04_documents_are_taken_oldest_first_while_they_fit_whole(client):
    t = Project(client)
    agent = t.agent("Desk")
    big = add_text(t, agent, "thirty", "a" * 30 * 1024)
    add_text(t, agent, "twenty", "b" * 20 * 1024)
    add_text(t, agent, "five", "c" * 5 * 1024)
    assert statuses(t, agent) == ["used", "not_used", "used"]
    listed = knowledge(t, agent)
    out = next(d for d in listed["documents"] if d["name"] == "twenty")
    assert out["reason"].startswith("Too long") and "Judges do not read it" in out["reason"], out
    assert "20 KB" in out["reason"], out
    assert listed["used_bytes"] == 35 * 1024
    assert [r.bytes for r in stored(agent)] == [30 * 1024, 20 * 1024, 5 * 1024], "a document was cut"
    t.ok("DELETE", f"/agents/{agent}/knowledge/{big['id']}")
    assert t.request("DELETE", f"/agents/{agent}/knowledge/{big['id']}").status_code == 404
    assert statuses(t, agent) == ["used", "used"]
    assert knowledge(t, agent)["used_bytes"] == 25 * 1024


def test_05_the_limit_is_in_bytes_of_utf8_to_the_byte(client):
    t = Project(client)
    exact, over, split = t.agent("Exact"), t.agent("Over"), t.agent("Split")
    assert add_text(t, exact, "all", "é" * (LIMIT // 2))["status"] == "used"  # 20,480 characters, 40,960 bytes
    assert add_text(t, exact, "one more", "a")["status"] == "not_used"
    assert add_text(t, over, "one over", "é" * (LIMIT // 2) + "a")["status"] == "not_used"
    assert add_text(t, over, "small", "b" * 100)["status"] == "used", "a later, smaller one still fits"
    assert knowledge(t, over)["used_bytes"] == 100
    first = add_text(t, split, "hindi", "अ" * 13_333 + "a")  # 40,000 bytes in 13,334 characters
    second = add_text(t, split, "rest", "b" * 960)
    third = add_text(t, split, "byte", "c")
    assert [first["bytes"], second["bytes"], third["bytes"]] == [40_000, 960, 1]
    assert statuses(t, split) == ["used", "used", "not_used"] and knowledge(t, split)["used_bytes"] == LIMIT


def test_06_admins_write_viewers_read_and_no_other_project_sees_it(client):
    t, stranger = Project(client), Project(client, "other")
    agent, sibling = t.agent("Desk"), t.agent("Night")
    doc = add_text(t, agent, "Hours", "Synthetic hours.")
    url = f"/agents/{agent}/knowledge"
    for headers in (stranger.admin, stranger.key):
        assert t.request("GET", url, as_=headers).status_code == 404
        assert t.request("POST", url, as_=headers, json={"name": "x", "text": "y"}).status_code == 404
        assert t.request("DELETE", f"{url}/{doc['id']}", as_=headers).status_code == 404
    theirs = stranger.agent("Theirs")
    assert stranger.request("DELETE", f"/agents/{theirs}/knowledge/{doc['id']}").status_code == 404, "another project's document id"
    assert t.request("DELETE", f"/agents/{sibling}/knowledge/{doc['id']}").status_code == 404, "another agent's document id"
    assert [d["id"] for d in knowledge(t, agent, as_=t.viewer)["documents"]] == [doc["id"]]
    assert knowledge(t, sibling)["documents"] == []
    assert t.request("POST", url, as_=t.viewer, json={"name": "x", "text": "y"}).status_code == 403
    assert t.request("DELETE", f"{url}/{doc['id']}", as_=t.viewer).status_code == 403
    assert upload(t, agent, "x.txt", b"text", as_=t.viewer).status_code == 403
    from app.security import hash_token, new_token

    raw = new_token("cb_")
    sql("INSERT INTO api_keys (project_id, name, prefix, key_hash, scope, created_at) VALUES (:p, 'sender', :x, :h, 'ingest', now())",
        p=t.project_id, x=raw[:7], h=hash_token(raw))
    sent = t.request("POST", url, as_={"X-API-Key": raw}, json={"name": "x", "text": "y"})
    assert sent.status_code in (401, 403), f"an ingest key wrote knowledge: {sent.status_code}"
    assert [r.name for r in stored(agent)] == ["Hours"]


def test_07_only_masked_text_is_kept(stores):
    stores.migrate()
    project_id = stores.project()
    headers = {"X-API-Key": stores.api_key(project_id)}
    mail, phone = "asha.private@example.com", "+91 98765 43210"
    text = f"Write to {mail} or call {phone} about synthetic orders."
    with stores.server(PII_MASKING="true", PIIMASK_TAG_KEY="contract-tag-key", PIIMASK_CONFIG="") as (http, _):
        agent = http.post("/api/v1/agents", headers=headers, json={"name": "Desk", "provider": "custom", "channel": "voice"})
        assert agent.status_code in (200, 201), agent.text
        url = f"/api/v1/agents/{agent.json()['id']}/knowledge"
        for answer in (http.post(url, headers=headers, json={"name": "contact", "text": text}),
                       http.post(url, headers=headers, files={"file": ("contact.pdf", text_pdf(text), "application/pdf")})):
            assert answer.status_code == 201, answer.text
        listed = http.get(url, headers=headers).text
    kept = [r[0] for r in stores.sql("SELECT text FROM knowledge_documents")]
    assert len(kept) == 2 and all("synthetic orders" in k and "[EMAIL_" in k for k in kept), kept
    for raw in (mail, "98765 43210"):
        assert raw not in listed and not any(raw in k for k in kept), raw
        tables = [r[0] for r in stores.sql("SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema() "
                                           "AND table_type = 'BASE TABLE'")]
        assert not [n for n in tables if stores.one(f'SELECT count(*) FROM "{n}" x WHERE strpos(x::text, :v) > 0', v=raw)], raw


def test_08_the_old_knowledge_base_text_becomes_the_first_document(stores):
    stores.upgrade_to(B2_5_HEAD)
    project_id = stores.project()
    old = "Synthetic old knowledge: the shop opens at nine."
    agent_id = stores.one("INSERT INTO agents (project_id, name, description, language, provider, provider_config, loop_jobs, created_at, updated_at) "
                          "VALUES (:p, 'Desk', '', 'en', 'custom', CAST(:c AS json), '{}', now(), now()) RETURNING id",
                          p=project_id, c=json.dumps({"knowledge_base": old, "channel": "voice"}))
    stores.migrate()
    headers = {"X-API-Key": stores.api_key(project_id)}
    with stores.server() as (http, _):
        url = f"/api/v1/agents/{agent_id}/knowledge"
        first = http.get(url, headers=headers)
        assert first.status_code == 200, first.text
        assert [(d["bytes"], d["status"]) for d in first.json()["documents"]] == [(len(old), "used")], first.text
        later = http.post(url, headers=headers, json={"name": "new", "text": "Synthetic new text."})
        assert later.status_code == 201, later.text
        assert [d["bytes"] for d in http.get(url, headers=headers).json()["documents"]] == [len(old), len("Synthetic new text.")]
    assert [r[0] for r in stores.sql("SELECT text FROM knowledge_documents WHERE agent_id = :a ORDER BY created_at, id", a=agent_id)][0] == old


# -- pinning ------------------------------------------------------------------------------------------------------------


def told(call_id: int) -> str:
    prompt, knowledge, _, _ = context_of(call_id)
    return f"{prompt} {knowledge}"


def pinned_setup(t: Project) -> tuple[int, dict]:
    t.code_metric("Greets", "A")
    agent = t.agent("Desk", "OLD-PROMPT-ALPHA: always greet.")
    return agent, add_text(t, agent, "Hours", "OLD-KNOWLEDGE-ALPHA: open till nine.")


def change(t: Project, agent: int, old_doc: dict) -> None:
    t.ok("PATCH", f"/agents/{agent}", json={"description": "NEW-PROMPT-BETA: never greet."})
    t.ok("DELETE", f"/agents/{agent}/knowledge/{old_doc['id']}")
    add_text(t, agent, "Hours", "NEW-KNOWLEDGE-BETA: open till five.")


def has_the_old(said: str) -> bool:
    return "OLD-PROMPT-ALPHA" in said and "OLD-KNOWLEDGE-ALPHA" in said and "NEW-PROMPT-BETA" not in said and "NEW-KNOWLEDGE-BETA" not in said


def test_09_conversations_share_a_snapshot_and_keep_the_rules_of_the_day(client):
    t = Project(client)
    agent, old_doc = pinned_setup(t)
    first, second = t.scored(turns("All good."), agent_id=agent), t.scored(turns("All good."), agent_id=agent)
    shot = snapshot_of(first)
    assert shot and snapshot_of(second)["id"] == shot["id"], "one agent, one prompt and knowledge: one snapshot"
    assert (shot["project_id"], shot["agent_id"]) == (t.project_id, agent) and "OLD-PROMPT-ALPHA" in shot["agent_prompt"], dict(shot)
    held = shot["knowledge"]
    assert [(k["doc_id"], k["name"]) for k in held] == [(old_doc["id"], "Hours")] and "OLD-KNOWLEDGE-ALPHA" in held[0]["text"], held
    _, _, sha, pinned = context_of(first)
    assert pinned == "call_time" and has_the_old(told(first)), told(first)

    change(t, agent, old_doc)
    t.rescore(first)
    assert has_the_old(told(first)) and context_of(first)[2:] == (sha, "call_time")
    assert snapshot_of(first)["id"] == shot["id"]

    newest = t.scored(turns("All good."), agent_id=agent)
    assert "NEW-PROMPT-BETA" in told(newest) and "NEW-KNOWLEDGE-BETA" in told(newest)
    assert snapshot_of(newest)["id"] != shot["id"] and context_of(newest)[2] != sha


def test_10_the_context_is_pinned_when_the_conversation_is_first_stored(client):
    t = Project(client)
    agent, old_doc = pinned_setup(t)
    call_id = t.add(turns("All good."), agent_id=agent, evaluate=False)
    assert snapshot_of(call_id), "no snapshot when it was stored"
    change(t, agent, old_doc)
    assert has_the_old(told(call_id)), told(call_id)


def test_11_the_platforms_prompt_wins_over_the_agents(client):
    t = Project(client)
    agent, _ = pinned_setup(t)
    call_id = platform_call(t, agent)
    assert "PLATFORM-PROMPT-GAMMA" in snapshot_of(call_id)["agent_prompt"]
    assert "PLATFORM-PROMPT-GAMMA" in told(call_id) and "OLD-PROMPT-ALPHA" not in told(call_id)


@pytest.mark.parametrize("system", ["", "PLATFORM-PROMPT-GAMMA: the one the call ran on."], ids=["agents-prompt", "platforms-prompt"])
def test_14_a_trace_that_arrives_later_leaves_the_rules_of_the_first_delivery(client, system):
    t = Project(client)
    agent, old_doc = pinned_setup(t)
    session = f"vapi-{secrets.token_hex(6)}"
    call_id = vapi_report(t, agent, session, system)
    shot, sha = snapshot_of(call_id), context_of(call_id)[2]
    change(t, agent, old_doc)
    trace_of(t, agent, call_id, session)
    t.rescore(call_id)
    prompt, knowledge, after, pinned = context_of(call_id)
    assert (system or "OLD-PROMPT-ALPHA") in prompt and "NEW-PROMPT-BETA" not in prompt, prompt
    assert "OLD-KNOWLEDGE-ALPHA" in knowledge and "NEW-KNOWLEDGE-BETA" not in knowledge, knowledge
    assert (after, pinned, snapshot_of(call_id)["id"]) == (sha, "call_time", shot["id"])


def test_15_a_second_prompt_from_the_platform_is_taken_and_the_knowledge_stays_the_calls(client):
    t = Project(client)
    agent, old_doc = pinned_setup(t)
    session = f"vapi-{secrets.token_hex(6)}"
    call_id = vapi_report(t, agent, session, "PLATFORM-PROMPT-ONE: greet first.")
    add_text(t, agent, "Refunds", "LATER-KNOWLEDGE-DELTA: refunds take a week.")
    assert vapi_report(t, agent, session, "PLATFORM-PROMPT-TWO: ask the name first.") == call_id
    for _ in ("as it was stored", "after a re-score"):
        prompt, knowledge, _, pinned = context_of(call_id)
        assert "PLATFORM-PROMPT-TWO" in prompt and "PLATFORM-PROMPT-ONE" not in prompt, prompt
        assert "OLD-KNOWLEDGE-ALPHA" in knowledge and "LATER-KNOWLEDGE-DELTA" not in knowledge, knowledge
        assert pinned == "call_time"
        assert [k["doc_id"] for k in snapshot_of(call_id)["knowledge"]] == [old_doc["id"]]
        t.rescore(call_id)


@pytest.mark.parametrize("with_agent", [True, False], ids=["agent", "no-agent"])
def test_16_deleting_a_conversation_leaves_neither_of_the_platforms_prompts(client, with_agent):
    t = Project(client)
    t.code_metric("Greets", "A")
    agent = t.agent("Desk", "The agent's own prompt.") if with_agent else None
    session = f"vapi-{secrets.token_hex(6)}"
    first, second = (f"platformprompt{secrets.token_hex(8)}" for _ in range(2))
    call_id = vapi_report(t, agent, session, f"{first} greet first.")
    assert vapi_report(t, agent, session, f"{second} ask the name first.") == call_id
    assert in_postgres(second), "the prompt the call ran on is nowhere: there is nothing to delete"
    if with_agent:
        assert second in snapshot_of(call_id)["agent_prompt"]
    t.ok("DELETE", f"/calls/{call_id}")
    erase()  # also the erase that is due ten minutes later
    left = {words: found for words in (first, second) if (found := in_postgres(words) + in_clickhouse(words, hidden=True) + in_files(words))}
    assert not left, f"still there after the delete: {left}"


def test_12_an_older_conversation_has_the_present_rules_and_says_so(client):
    t = Project(client)
    agent, old_doc = pinned_setup(t)
    call_id = t.scored(turns("All good."), agent_id=agent)
    sql("UPDATE call_logs SET context_snapshot_id = NULL WHERE id = :i", i=call_id)  # as one stored before B3-3
    change(t, agent, old_doc)
    said = told(call_id)
    assert "NEW-PROMPT-BETA" in said and "NEW-KNOWLEDGE-BETA" in said and context_of(call_id)[3] == "current", said


def test_13_deleting_an_agent_takes_its_knowledge_and_unused_snapshots(client):
    t = Project(client)
    t.code_metric("Greets", "A")
    agent = t.agent("Desk", "The first prompt.")
    stays = t.agent("Night", "Night prompt.")
    for one_agent in (agent, stays):
        add_text(t, one_agent, "Hours", f"Synthetic hours of agent {one_agent}.")
    first = t.scored(turns("All good."), agent_id=agent)
    t.ok("PATCH", f"/agents/{agent}", json={"description": "The second prompt."})
    second = t.scored(turns("All good."), agent_id=agent)
    kept_call = t.scored(turns("All good."), agent_id=stays)

    def snapshot(call_id: int):
        return one("SELECT context_snapshot_id FROM call_logs WHERE id = :i", i=call_id)

    referred, dropped, other = snapshot(first), snapshot(second), snapshot(kept_call)
    assert len({referred, dropped, other}) == 3 and referred and dropped and other
    t.ok("DELETE", f"/calls/{second}")
    settle()
    t.ok("DELETE", f"/agents/{agent}")
    settle()
    assert one("SELECT count(*) FROM knowledge_documents WHERE agent_id = :a", a=agent) == 0
    assert one("SELECT count(*) FROM knowledge_documents WHERE agent_id = :a", a=stays) == 1
    left = {r[0] for r in sql("SELECT id FROM context_snapshots WHERE project_id = :p", p=t.project_id)}
    assert other in left, "another agent's snapshot went"
    assert dropped not in left, "a snapshot nobody refers to stayed"
    if snapshot(first) is not None:  # its conversation is still there, so its snapshot is
        assert referred in left
