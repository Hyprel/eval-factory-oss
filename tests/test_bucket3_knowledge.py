# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Bucket 3, B3-3: an agent's knowledge base and the snapshot a conversation is judged by (bucket3-contract.md §7)."""
from __future__ import annotations

import io
import secrets
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

from app.config import settings
from app.connectors.base import ParsedConversation
from app.db import session_scope
from app.models import CallLog, ContextSnapshot, KnowledgeDocument
from app.services import context, conversations, deletion
from pypdf import PdfWriter
from sqlalchemy import func, select, update
from test_b2_1_review_fixes import agent, client, conversation, deliver  # noqa: F401  (client is a fixture)


def pdf(text: str) -> bytes:
    """One page with this line of text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
               b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream), b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % at for at in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, table)
    return bytes(out)


def blank_pdf(password: str = "") -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    if password:
        writer.encrypt(password)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def docx(xml: str) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml)
    return out.getvalue()


def word(*paragraphs: str) -> bytes:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    return docx(f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')


def upload(client, agent_id: int, name: str, data: bytes):  # noqa: F811
    return client.post(f"/api/v1/agents/{agent_id}/knowledge", files={"file": (name, data)})


def listed(client, agent_id: int) -> dict:  # noqa: F811
    got = client.get(f"/api/v1/agents/{agent_id}/knowledge")
    assert got.status_code == 200, got.text
    return got.json()


def texts(agent_id: int) -> list[str]:
    with session_scope() as db:
        return list(db.scalars(select(KnowledgeDocument.text).where(KnowledgeDocument.agent_id == agent_id).order_by(KnowledgeDocument.id)))


def test_each_kind_of_document_is_kept_as_its_text(client):  # noqa: F811
    agent_id = agent(client, "Docs")
    for name, data in (("a.pdf", pdf("Refunds take five days")), ("b.docx", word("Opening hours", "9 to 5")), ("c.txt", b"plain"),
                       ("d.md", b"# Head")):
        made = upload(client, agent_id, name, data)
        assert made.status_code == 201, made.text
        assert made.json()["kind"] == name.rsplit(".", 1)[1] and made.json()["status"] == "used"
    typed = client.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "Note", "text": "  Be kind.  "})
    assert typed.status_code == 201 and typed.json()["kind"] == "text"
    assert texts(agent_id) == ["Refunds take five days", "Opening hours\n9 to 5", "plain", "# Head", "Be kind."]


def test_a_file_that_cannot_be_read_stores_nothing(client):  # noqa: F811
    agent_id = agent(client, "Bad docs")
    bomb = docx("<w:document>" + " " * (60 * 1024 * 1024) + "</w:document>")
    assert len(bomb) < 1024 * 1024
    for name, data, says in (("scan.pdf", blank_pdf(), "may be a scan"), ("locked.pdf", blank_pdf("secret"), "encrypted"),
                             ("bomb.docx", bomb, "more than 50 MB"), ("broken.pdf", b"%PDF-1.4 nothing", "cannot be read"),
                             ("sheet.xlsx", b"PK", "PDF, DOCX, TXT"), ("binary.txt", b"\x00\x01", "not text")):
        refused = upload(client, agent_id, name, data)
        assert refused.status_code == 422 and says in refused.json()["detail"], (name, refused.text)
    assert client.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "Empty", "text": " "}).status_code == 422
    assert listed(client, agent_id)["documents"] == []


def test_documents_are_taken_oldest_first_and_a_delete_settles_again(client):  # noqa: F811
    agent_id = agent(client, "Long docs")
    ids = [upload(client, agent_id, f"{kb}.txt", b"a" * kb * 1024).json()["id"] for kb in (30, 20, 5)]
    found = listed(client, agent_id)
    assert [d["status"] for d in found["documents"]] == ["used", "not_used", "used"]
    assert found["documents"][1]["reason"] == "Too long: 20 KB of text, and 10 KB is free. Judges do not read it."
    assert (found["used_bytes"], found["limit_bytes"]) == (35 * 1024, 40_960)
    assert client.delete(f"/api/v1/agents/{agent_id}/knowledge/{ids[0]}").status_code == 200
    assert client.delete(f"/api/v1/agents/{agent_id}/knowledge/{ids[0]}").status_code == 404
    assert [d["status"] for d in listed(client, agent_id)["documents"]] == ["used", "used"]
    other = agent(client, "Other")
    assert client.delete(f"/api/v1/agents/{other}/knowledge/{ids[1]}").status_code == 404


def of(call_id: int) -> context.CallContext:
    with session_scope() as db:
        return context.context_for(db, db.get_one(CallLog, call_id))


def snapshots(pid: int) -> int:
    with session_scope() as db:
        return db.scalar(select(func.count()).select_from(ContextSnapshot).where(ContextSnapshot.project_id == pid)) or 0


def test_a_conversation_keeps_the_prompt_and_knowledge_of_its_day(client):  # noqa: F811
    """A rescore next month judges by the rules of the day."""
    agent_id = agent(client, "Orders", description="Refunds need a manager.")
    client.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "Policy", "text": "30 days."})
    call_id = deliver(client.pid, conversation("api", f"ctx-{secrets.token_hex(3)}", agent_id=agent_id), via="api")
    assert client.patch(f"/api/v1/agents/{agent_id}", json={"description": "Refunds are automatic."}).status_code == 200
    client.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "New", "text": "60 days."})
    kept = of(call_id)
    assert (kept.agent_prompt, [k["text"] for k in kept.knowledge], kept.pinned) == ("Refunds need a manager.", ["30 days."], "call_time")

    later = deliver(client.pid, conversation("api", f"ctx-{secrets.token_hex(3)}", agent_id=agent_id), via="api")
    assert of(later).agent_prompt == "Refunds are automatic." and of(later).sha256 != kept.sha256
    unlinked = deliver(client.pid, conversation("api", f"ctx-{secrets.token_hex(3)}"), via="api")
    assert of(unlinked).pinned == "current"


def test_deletion_takes_the_documents_and_snapshots_with_it(client):  # noqa: F811
    agent_id = agent(client, "Gone", description="Sell nothing.")
    client.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "Policy", "text": "No refunds."})
    first, second = (deliver(client.pid, conversation("api", f"del-{secrets.token_hex(3)}", agent_id=agent_id), via="api") for _ in range(2))
    assert snapshots(client.pid) == 1
    with session_scope() as db:
        deletion.delete_conversation(db, first, reason="user")
    assert snapshots(client.pid) == 1  # the other conversation still points at it
    with session_scope() as db:
        deletion.delete_conversation(db, second, reason="user")
    assert snapshots(client.pid) == 0

    third = deliver(client.pid, conversation("api", f"del-{secrets.token_hex(3)}", agent_id=agent_id), via="api")
    assert client.delete(f"/api/v1/agents/{agent_id}").status_code == 200
    assert texts(agent_id) == []
    assert snapshots(client.pid) == 1 and of(third).agent_prompt == "Sell nothing."  # a later rescore judges by it still
    with session_scope() as db:
        deletion.delete_conversation(db, third, reason="user")
    assert snapshots(client.pid) == 0


def platform(client, external_id: str, agent_id: int, prompt: str) -> int:  # noqa: F811
    """A platform's delivery that says which prompt the conversation ran on."""
    said = conversation("vapi", external_id, agent_id=agent_id)
    record = {"external_id": external_id, "transcript": conversations.transcript_of_steps(said.steps), "agent_snapshot": {"system_prompt": prompt}}
    return deliver(client.pid, ParsedConversation(**dict(said), record=record))


def kept(call_id: int) -> tuple[str, list[str], str]:
    found = of(call_id)
    return found.agent_prompt, [k["text"] for k in found.knowledge], found.pinned


def test_a_trace_that_arrives_later_does_not_bring_in_todays_rules(client):  # noqa: F811
    agent_id = agent(client, "Traced", description="Always greet.")
    client.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "Policy", "text": "30 days."})
    external_id = f"late-{secrets.token_hex(3)}"
    call_id = deliver(client.pid, conversation("vapi", external_id, agent_id=agent_id))
    client.patch(f"/api/v1/agents/{agent_id}", json={"description": "Never greet."})
    client.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "New", "text": "60 days."})

    assert deliver(client.pid, conversation("otel", external_id), via="otel") == call_id
    assert kept(call_id) == ("Always greet.", ["30 days."], "call_time")


def test_a_second_platform_prompt_replaces_only_the_prompt(client):  # noqa: F811
    agent_id = agent(client, "Twice")
    client.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "Policy", "text": "30 days."})
    external_id = f"twice-{secrets.token_hex(3)}"
    call_id = platform(client, external_id, agent_id, "The first prompt.")
    client.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "New", "text": "60 days."})

    assert platform(client, external_id, agent_id, "The second prompt.") == call_id
    assert kept(call_id) == ("The second prompt.", ["30 days."], "call_time")


def test_deleting_a_conversation_leaves_no_earlier_prompt_of_it(client):  # noqa: F811
    agent_id = agent(client, "Erased")
    external_id = f"erased-{secrets.token_hex(3)}"
    call_id = platform(client, external_id, agent_id, "The first prompt.")
    platform(client, external_id, agent_id, "The second prompt.")
    assert snapshots(client.pid) == 1
    with session_scope() as db:
        deletion.delete_conversation(db, call_id, reason="user")
    assert snapshots(client.pid) == 0


def test_a_snapshot_another_session_is_pinning_is_not_dropped(client):  # noqa: F811
    """The delete must see the pointer the other session has not committed yet: else the foreign key sets it to null."""
    agent_id = agent(client, "Raced")
    first = platform(client, f"raced-{secrets.token_hex(3)}", agent_id, "Shared prompt.")
    second = deliver(client.pid, conversation("api", f"raced-{secrets.token_hex(3)}"), via="api")
    with session_scope() as db:
        shared = db.get_one(CallLog, first).context_snapshot_id

    def drop() -> None:
        with session_scope() as other:
            other.execute(update(CallLog).where(CallLog.id == first).values(context_snapshot_id=None))
            context.drop_unused(other, client.pid, ContextSnapshot.id == shared)

    with ThreadPoolExecutor(1) as pool:
        with session_scope() as db:  # pins the snapshot the other is about to drop, and commits only after it started
            db.get_one(ContextSnapshot, shared, with_for_update={"read": True, "key_share": True})
            db.get_one(CallLog, second).context_snapshot_id = shared
            db.flush()
            dropping = pool.submit(drop)
            time.sleep(1)
        dropping.result(timeout=30)
    with session_scope() as db:
        assert db.get_one(CallLog, second).context_snapshot_id == shared


def test_a_word_text_box_is_read_once(client):  # noqa: F811
    """Word writes a box twice, the second time for older readers, and its paragraphs are inside another paragraph."""
    box = "<w:txbxContent><w:p><w:r><w:t>In the box</w:t></w:r></w:p></w:txbxContent>"
    body = ('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"><w:body><w:p><w:r><w:t>Before</w:t></w:r><w:r>'
            f'<mc:AlternateContent><mc:Choice Requires="wps">{box}</mc:Choice><mc:Fallback>{box}</mc:Fallback></mc:AlternateContent>'
            "</w:r></w:p></w:body></w:document>")
    agent_id = agent(client, "Boxed")
    assert upload(client, agent_id, "boxed.docx", docx(body)).status_code == 201
    assert texts(agent_id) == ["Before\nIn the box"]


def test_a_text_too_large_to_mask_is_listed_as_too_long_and_not_kept(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    agent_id = agent(client, "Huge")
    made = client.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "Manual", "text": "word " * 120_000})
    assert made.status_code == 201, made.text
    assert made.json()["status"] == "not_used" and made.json()["reason"] == "Too long: 586 KB of text, and 40 KB is free. Judges do not read it."
    assert texts(agent_id) == [""]
