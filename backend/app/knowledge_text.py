# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The text of an uploaded knowledge document (contract §7). A file from outside can be built to exhaust whoever reads it,
so it is read in a process of its own, limited in time and memory: `python -m app.knowledge_text <kind>`, the file on
stdin, one JSON line on stdout."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

SECONDS = 30
MEMORY_BYTES = 512 * 1024 * 1024
MAX_UNZIPPED = 50 * 1024 * 1024
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"  # an older reader's copy of a text box
NO_TEXT = "This PDF has no text in it (it may be a scan)"


class Unreadable(ValueError):
    """The file cannot be read; the message is for the person who sent it."""


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise Unreadable("This PDF is encrypted: save it without a password and add it again.")
    text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if not text:
        raise Unreadable(NO_TEXT)
    return text


def _docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(info.file_size for info in archive.infolist()) > MAX_UNZIPPED:
            raise Unreadable("This file unpacks to more than 50 MB.")
        with archive.open("word/document.xml") as part:
            xml = part.read(MAX_UNZIPPED + 1)  # the size a zip declares need not be the size it unpacks to
    if len(xml) > MAX_UNZIPPED or b"<!DOCTYPE" in xml:  # a document of Word's has no DTD, and one can define bombs
        raise Unreadable("This file cannot be read as a Word document.")
    paragraphs: list[list[str]] = []

    def walk(node: ElementTree.Element, into: list[str]) -> None:
        if node.tag == _FALLBACK:
            return
        if node.tag == f"{_W}p":  # also one inside another, as in a text box: its text is its own, not its parent's
            into = []
            paragraphs.append(into)
        if node.tag in (f"{_W}t", f"{_W}tab", f"{_W}br"):
            into.append(node.text or "" if node.tag == f"{_W}t" else "\t" if node.tag == f"{_W}tab" else "\n")
        for child in node:
            walk(child, into)

    walk(ElementTree.fromstring(xml), [])
    return "\n".join("".join(parts) for parts in paragraphs)


def _plain(data: bytes) -> str:
    text = data.decode("utf-8-sig")
    if "\x00" in text:
        raise Unreadable("This file is not text.")
    return text


_READERS = {"pdf": _pdf, "docx": _docx, "txt": _plain, "md": _plain}


def read(kind: str, data: bytes) -> str:
    """The document's text. Unreadable: with the reason."""
    try:
        done = subprocess.run([sys.executable, "-m", "app.knowledge_text", kind], input=data, capture_output=True, timeout=SECONDS,
                              cwd=Path(__file__).resolve().parent.parent, env={})
    except subprocess.TimeoutExpired as exc:
        raise Unreadable(f"Reading this file took more than {SECONDS} seconds.") from exc
    try:
        answer = json.loads(done.stdout)
    except ValueError as exc:  # killed by a limit, or crashed
        raise Unreadable("This file cannot be read: it is broken, or too large once unpacked.") from exc
    if "error" in answer:
        raise Unreadable(answer["error"])
    return answer["text"]


def _main(kind: str) -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (SECONDS, SECONDS))
    if sys.platform != "darwin":  # macOS refuses an address-space limit
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    try:
        answer = {"text": _READERS[kind](sys.stdin.buffer.read()).replace("\x00", "")}
    except Unreadable as exc:
        answer = {"error": str(exc)}
    except Exception:  # noqa: BLE001  whatever a broken or hostile file raises in a parser
        answer = {"error": "This file cannot be read: it is broken, or not the kind its name says."}
    sys.stdout.write(json.dumps(answer))


if __name__ == "__main__":
    _main(sys.argv[1])
