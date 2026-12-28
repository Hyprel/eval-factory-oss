# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""export(): the layout of the file, and that no text in it turns into Markdown or HTML. The file is rendered with
markdown-it, as a reader's Markdown viewer would, and the elements and their text are compared."""
import unicodedata

import pytest
from app.trackers import CodeRef, Evidence, Ticket, export
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

FINGERPRINT = "f3dfe2dfb24023427f58329864b26365d11cf02f375c0f2fe086a341dc699b9e"
MARKER = "vbf3dfe2dfb24023427f583298"
MARKDOWN = MarkdownIt("commonmark").enable(["table", "strikethrough"])


def ticket(title="Asha skips it", claim="The agent skips it", facts_line="Eight of ten failed", evidence=(), code_refs=(), not_shown=0) -> Ticket:
    return Ticket(title=title, claim=claim, facts_line=facts_line, evidence=evidence, code_refs=code_refs, not_shown=not_shown,
                  marker=MARKER, fingerprint=FINGERPRINT)


def one_space(text: str) -> str:
    return " ".join(text.split())


def rendered(content: str) -> BeautifulSoup:
    return BeautifulSoup(MARKDOWN.render(content), "html.parser")


def outline(content: str) -> list[tuple[str, str]]:
    """The top-level elements of the rendered file with their text, white space aside."""
    return [(element.name, one_space(element.get_text())) for element in rendered(content).find_all(True, recursive=False)]


def elements(content: str) -> set[str]:
    return {element.name for element in rendered(content).find_all(True)}


def test_the_whole_file():
    # Only letters and spaces in the escaped texts, so every correct escaping gives this same file.
    file = export(ticket(
        evidence=(Evidence(101, "where is it?\n  *I* asked"), Evidence(205, "no")),
        code_refs=(CodeRef("abc1234", "Makefile", "12-40"), CodeRef("DEF56789", "Dockerfile", "7")),
        not_shown=3,
    ))
    assert file.name == "vbf3dfe2dfb24023427f583298.md"
    assert file.content == """\
# Asha skips it

The agent skips it

Eight of ten failed

## Quotes

Conversation 101:

```
where is it?
  *I* asked
```

Conversation 205:

```
no
```

## Code

- Makefile:12-40 (abc1234)
- Dockerfile:7 (DEF56789)

3 more quotes are not shown.

vbf3dfe2dfb24023427f583298
"""


def test_a_part_without_content_is_left_out():
    assert export(ticket()).content == """\
# Asha skips it

The agent skips it

Eight of ten failed

vbf3dfe2dfb24023427f583298
"""


def test_one_hidden_quote_has_the_same_sentence():
    assert export(ticket(not_shown=1)).content.endswith("\n\n1 more quotes are not shown.\n\nvbf3dfe2dfb24023427f583298\n")


@pytest.mark.parametrize("quote", [
    "# x",
    "[a](http://x)",
    "![a](http://x)",
    "<script>alert(1)</script>",
    "</code></pre><b>x</b>",
    "- x",
    "&amp; \\* **x**",
    "a ``` b",
    "```\n# out\n```",
    "`" * 10 + "\n# out",
    "~~~\n# out",
    "a\n\n# b\n\n    c\td",
])
def test_a_quote_is_only_ever_text_in_a_code_block(quote):
    content = export(ticket(evidence=(Evidence(101, quote), Evidence(102, "after")))).content
    assert [code.get_text() for code in rendered(content).select("pre > code")] == [quote + "\n", "after\n"]
    assert outline(content) == [
        ("h1", "Asha skips it"),
        ("p", "The agent skips it"),
        ("p", "Eight of ten failed"),
        ("h2", "Quotes"),
        ("p", "Conversation 101:"),
        ("pre", one_space(quote)),
        ("p", "Conversation 102:"),
        ("pre", "after"),
        ("p", MARKER),
    ]
    assert elements(content) == {"h1", "h2", "p", "pre", "code"}


@pytest.mark.parametrize(("quote", "run"), [("plain", 2), ("a ``` b ```` c", 4), ("`" * 10, 10), ("``\x00``", 4), ("``\r``\x85`", 5)])
def test_a_fence_is_longer_than_any_run_of_backticks_in_the_quote(quote, run):
    content = export(ticket(evidence=(Evidence(101, quote),))).content
    [fence] = [token for token in MARKDOWN.parse(content) if token.type == "fence"]
    assert set(fence.markup) == {"`"}
    assert len(fence.markup) > run


# Each means something in Markdown or HTML, at the start of a line or anywhere.
TRICKS = [
    "# * _ [ ] ( ) < > & | ~ \\ `",
    "&amp; &#35; &copy;",
    "![i](u) and [a](http://x)",
    "<b>bold</b> <!-- hidden --> <br>",
    "<https://a.example>",
    "**a** __b__ _c_ *d* ~~e~~ `f` ``g``",
    "already \\* escaped \\\\* twice",
    "ends with a backslash \\",
    "ends with a hash #",
    "# x",
    "- x",
    "+ x",
    "1. x",
    "1) x",
    "> x",
    "---",
    "```",
    "~~~",
    "[a]: http://x",
    "| a | b |",
]


@pytest.mark.parametrize("text", TRICKS)
def test_every_text_shows_as_its_own_characters(text):
    content = export(ticket(title=text, claim=text, facts_line=f'8 of 10 failed "{text}".', code_refs=(CodeRef("abc1234", text, "12"),))).content
    assert outline(content) == [
        ("h1", text),
        ("p", text),
        ("p", f'8 of 10 failed "{text}".'),
        ("h2", "Code"),
        ("ul", f"{text}:12 (abc1234)"),
        ("p", MARKER),
    ]
    assert elements(content) == {"h1", "h2", "p", "ul", "li"}


@pytest.mark.parametrize("claim", [
    "first\n===",
    "first\n---",
    "first\n# second",
    "- a\n- b",
    "first\n\n1. a\n2. b",
    "> a\n> b",
    "    four spaces",
    "first\n\n    four spaces",
    "first\n\n\ttab",
    "first\n\n\x00    four spaces",
    "a | b\n--- | ---\n1 | 2",
    "first\n\n[a]: http://x",
    "```\nx\n```",
    "first\n~~~\nx",
    "first\n\n<div>\nx\n</div>",
    "first\\\nsecond",
])
def test_the_lines_of_a_claim_stay_plain_lines(claim):
    content = export(ticket(claim=claim)).content
    # A claim may keep its line breaks, so it may be several paragraphs or hold a <br>.
    assert elements(content) <= {"h1", "p", "br"}
    parts = outline(content)
    assert parts[0] == ("h1", "Asha skips it")
    assert parts[-2:] == [("p", "Eight of ten failed"), ("p", MARKER)]
    assert " ".join(text for _, text in parts[1:-2]) == one_space(claim.replace("\x00", ""))


def test_a_title_and_a_path_are_put_on_one_line():
    content = export(ticket(title="Asha\n\n# skips\t it", code_refs=(CodeRef("abc1234", "a\n\n- b  c", "12"),))).content
    assert outline(content) == [
        ("h1", "Asha # skips it"),
        ("p", "The agent skips it"),
        ("p", "Eight of ten failed"),
        ("h2", "Code"),
        ("ul", "a - b c:12 (abc1234)"),
        ("p", MARKER),
    ]
    assert len(rendered(content).find_all("li")) == 1


@pytest.mark.parametrize("address", ["https://example.com", "www.example.com", "https:\x00//example.com", "w\x1bww.example.com"])
def test_a_bare_web_address_does_not_become_a_link(address):
    text = f"see {address} now"
    content = export(ticket(title=text, claim=text, facts_line=text, code_refs=(CodeRef("abc1234", text, "12"),))).content
    assert "://" not in content
    assert "www." not in content
    shown = text.replace("\x00", "").replace("\x1b", "")
    assert outline(content)[:3] == [("h1", shown), ("p", shown), ("p", shown)]


def test_control_characters_are_removed_from_every_text():
    controls = "".join(c for c in map(chr, range(0x110000)) if unicodedata.category(c) == "Cc" and c not in "\n\t")
    text = f"be{controls}fore"
    content = export(ticket(title=text, claim=text, facts_line=text, evidence=(Evidence(101, text),),
                            code_refs=(CodeRef("abc1234", text, "12"),))).content
    assert not set(controls) & set(content)
    assert outline(content) == [
        ("h1", "before"),
        ("p", "before"),
        ("p", "before"),
        ("h2", "Quotes"),
        ("p", "Conversation 101:"),
        ("pre", "before"),
        ("h2", "Code"),
        ("ul", "before:12 (abc1234)"),
        ("p", MARKER),
    ]


def test_a_quote_keeps_its_lines_and_tabs():
    content = export(ticket(evidence=(Evidence(101, "one\r\n\ttwo\nthree"),))).content
    assert "\n```\none\n\ttwo\nthree\n```\n" in content
