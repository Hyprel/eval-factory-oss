# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What the page's source, the test ids and the docs say. CI's `lint` job runs this file with --noconftest, without a
database, on every pull request: one that changes only these files runs no `backend` job. So a test that reads them
belongs here, and takes nothing from conftest."""
import hashlib
import re
import struct
from pathlib import Path

import pytest
from app.services.jobs import INTERRUPTED

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "frontend" / "src" / "components" / "TestCalls.tsx"
FRONTEND = ROOT / "frontend" / "src"
HARVESTER_WORDS = re.compile(r"intent[-_ ]?harvester|IntentHarvester|Harvester(?:Status|RunBrief|RunRow|Run|Overview|Gate|Industry|ListSummary|Stats)\b", re.I)


def test_the_page_knows_an_interrupted_call_by_the_servers_text():
    assert re.findall(r'^const INTERRUPTED = "(.*)";$', PAGE.read_text(encoding="utf-8"), re.M) == [INTERRUPTED]


def test_the_page_knows_a_call_that_ran_into_its_time_limit():
    begins = re.findall(r'^const TIMED_OUT = "(.*)";$', PAGE.read_text(encoding="utf-8"), re.M)
    assert len(begins) == 1
    assert f'reason = f"{begins[0]}{{_span(spec.limit_s)}}."' in (ROOT / "backend" / "app" / "tasks.py").read_text(encoding="utf-8")


def test_the_frontend_has_no_page_type_or_generated_route_for_it():
    """Only the Traces source filter still says it: stored traces of past runs carry the source `harvester`."""
    texts = [*frontend_files(), *(p for p in FRONTEND.rglob("*") if p.suffix in {".json", ".html", ".txt"})]  # fonts are not text
    named = {str(p.relative_to(ROOT)) for p in FRONTEND.rglob("*") if p.is_file() and "harvest" in p.name.lower()}
    named |= {str(p.relative_to(ROOT)) for p in texts if "harvest" in p.read_text(encoding="utf-8").lower()}
    assert named == {"frontend/src/components/Traces.tsx"}, named
    assert "harvest" not in (ROOT / "frontend" / "src" / "App.tsx").read_text(encoding="utf-8").lower()


def frontend_files() -> list[Path]:
    return [p for p in FRONTEND.rglob("*") if p.is_file() and p.suffix in {".ts", ".tsx", ".css"} and "node_modules" not in p.parts]


def test_no_frontend_file_is_named_after_the_harvester():
    assert [p.name for p in FRONTEND.rglob("*") if "harvester" in p.name.lower()] == []


def test_no_frontend_page_row_dot_or_link_names_the_harvester():
    hits = [f"{p.relative_to(ROOT)}:{n}" for p in frontend_files() if p.name != "api.gen.ts"
            for n, line in enumerate(p.read_text().splitlines(), 1) if HARVESTER_WORDS.search(line)]
    assert hits == []
    assert not re.search(r"intent[-_]harvester", (ROOT / "frontend/src/lib/api.gen.ts").read_text(), re.I)


def test_the_sidebar_test_id_and_the_docs_page_are_gone():
    assert "nav-intent-harvester" not in (ROOT / "e2e/TESTIDS.md").read_text()
    assert not (ROOT / "docs/intent-harvester.md").exists()
    for doc in ("README.md", "AGENTS.md", "docs/architecture.md"):
        assert "intent-harvester.md" not in (ROOT / doc).read_text()


def test_a_page_says_one_old_result_in_the_singular():
    said = (ROOT / "frontend/src/components/metric/ScoringStatus.tsx").read_text()
    assert re.search(r'judging === 1 \? "1 old result is"', said)


# The agent form and the first-setup card (track 4b)


def page_file(rel: str) -> str:
    return (FRONTEND / rel).read_text(encoding="utf-8")


def test_get_started_is_a_component_of_its_own_and_overview_takes_it_with_one_line():
    assert (FRONTEND / "components" / "GetStarted.tsx").is_file(), "components/GetStarted.tsx is missing"
    overview = page_file("pages/Overview.tsx")
    assert len(re.findall(r"<GetStarted\b|\buseFirstSetup\(", overview)) == 1, "Overview.tsx must take the card with one line: <GetStarted /> or the hook useFirstSetup()"
    assert re.search(r"import\s*\{[^}]*\b(GetStarted|useFirstSetup)\b[^}]*\}\s*from\s*[\"']\.\./components/GetStarted[\"']", overview), "Overview.tsx must import from ../components/GetStarted"


def test_get_started_builds_on_the_ui_parts():
    text = page_file("components/GetStarted.tsx")
    assert not re.search(r"from\s*[\"'][^\"']*legacy", text), "GetStarted.tsx must not import legacy.tsx"
    assert not re.search(r"<(button|input|select|textarea)\b", text), "GetStarted.tsx must use the ui parts, not raw form elements"
    assert 'data-testid="get-started' in text or "get-started" in text
    for step in ("model_key", "agent", "conversation", "result"):
        assert step in text, f"the step {step} is not in GetStarted.tsx"


def test_the_new_test_ids_are_listed_for_the_next_person():
    ids = (ROOT / "e2e" / "TESTIDS.md").read_text(encoding="utf-8")
    for tid in ("get-started", "get-started-step", "get-started-action"):
        assert f"`{tid}`" in ids, f"e2e/TESTIDS.md does not list `{tid}`"
    for value in ("model_key", "conversation", "current"):
        assert value in ids, f"e2e/TESTIDS.md does not say what data-step / data-state hold ({value})"


def test_the_agent_form_has_no_git_link_language_or_knowledge_base_input_and_keeps_channel():
    form = page_file("components/AgentForm.tsx")
    assert "agent-form-git-url" not in form and "Git link" not in form, "the Git link input is still in the agent form"
    assert "agent-form-language" not in form and 'label="Language"' not in form, "the Language input is still in the agent form"
    assert "agent-form-knowledge-base" not in form and "knowledge_base" not in form, "knowledge is documents now: the form has no box for it and never names it"
    assert "agent-form-channel" in form, "the Chat or Voice choice keeps its test id"
    assert re.search(r"\bChat\b", form) and re.search(r"\bVoice\b", form)


# Insights (track 5b)


def test_the_3d_cost_view_is_gone_from_the_source():
    """The flat map stays; its 3D cost view, the entry that opens it and its address (?dim=3d) are deleted, code and all."""
    src = FRONTEND
    assert not (src / "components" / "insights" / "Map3D.tsx").exists(), "frontend/src/components/insights/Map3D.tsx is still there"
    left = []
    for path in list(src.rglob("*.ts")) + list(src.rglob("*.tsx")):
        text = path.read_text()
        for needle in ("Map3D", "3D · cost", '"3d"', "dim=3d"):
            if needle in text:
                left.append(f"{path.relative_to(ROOT)} still has {needle!r}")
    assert not left, "\n".join(left)
    assert (src / "components" / "insights" / "MapCanvas.tsx").exists()  # the flat map is kept


# The connector and source docs

OFF_BY_DEFAULT = re.compile(r"default[^.\n]{0,40}(leaves?( it| sources)? out|does not (have|include|turn))|sources[^.\n]{0,60}off by default|five defaults plus", re.I)


@pytest.mark.parametrize("doc", ["docs/backend/hyprel_ingest.md"])
def test_the_docs_say_where_to_put_a_file_and_what_to_restart(doc):
    """Text presence only: the folder variable, and the three services within reach of the word restart."""
    text = (ROOT / doc).read_text(encoding="utf-8")
    assert "CONNECTORS_DIR" in text, f"expected {doc} to name CONNECTORS_DIR, got no mention"
    windows = [text[max(0, m.start() - 500):m.end() + 500] for m in re.finditer(r"restart", text, re.IGNORECASE)]
    assert any(all(s in w for s in ("backend", "worker-slow", "worker-long")) for w in windows), \
        f"expected {doc} to say to restart backend, worker-slow and worker-long near the word restart, got none"


@pytest.mark.parametrize("where", ["ingest-doc"])
def test_no_text_says_that_sources_are_off_by_default(where):
    text = (ROOT / "docs/backend/hyprel_ingest.md").read_text()
    assert not (found := OFF_BY_DEFAULT.search(text)), f"still says: {found[0]!r}"


# The "Space Grotesk" look (track 7, research/ui-audit/build/tracks/7-space-theme.md): the three font files are the real
# variable files, copied unchanged, with their licences; index.css declares them with the right weights, swap and tokens; the
# old families are gone; no font is asked of another host; the contract's colours are in index.css. What the browser draws is
# e2e/tests/x12-space-theme.spec.ts.

APP = ROOT / "frontend"
FONTS = FRONTEND / "fonts"
CSS = FRONTEND / "index.css"

# name -> (family, weight axis range, sha256 of the file in research/ui-audit/style-showdown/fonts/: "copied unchanged")
FONT_FILES = {
    "SpaceGrotesk-Variable.woff2": ("Space Grotesk", (300, 700), "028b32d9addf3b865277f21bbdfc8ffa64d0d17edf907d042927e24e0b4f4e07"),
    "InterVariable.woff2": ("Inter", (100, 900), "693b77d4f32ee9b8bfc995589b5fad5e99adf2832738661f5402f9978429a8e3"),
    "JetBrainsMono-Variable.woff2": ("JetBrains Mono", (100, 800), "0d602772cecf113025815b882c533a0478208941364e595b535504377f49e65d"),
}
FONT_LICENCES = {
    "SpaceGrotesk-OFL.txt": ("Space Grotesk", "564ce565c371c5e5bbf286006565a7c9aa55a9f56e7ca58d56e05d649dd61a72"),
    "Inter-OFL.txt": ("Inter", "262481e844521b326f5ecd053e59b98c8b2da78c8ee1bdbb6e8174305e54935a"),
    "JetBrainsMono-OFL.txt": ("JetBrains Mono", "b2fe5e8987594e9ffd1d2ca52a2f5d73eb8335243893c5d6254b5ad69269591d"),
}
FONT_TOKENS = {
    "--font-display": ["Space Grotesk", "Inter", "sans-serif"],
    "--font-sans": ["Inter", "sans-serif"],
    "--font-mono": ["JetBrains Mono", "Inter", "monospace"],
}
THEME_TEST_IDS = ["app-nav", "nav-active", "chart-rate-line", "chart-rate-area"]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def source_files(*suffixes: str) -> list[Path]:
    return sorted(p for p in FRONTEND.rglob("*") if p.is_file() and p.suffix in suffixes and "node_modules" not in p.parts)


def lockfiles() -> list[Path]:
    return [p for p in (APP / "pnpm-lock.yaml", ROOT / "pnpm-lock.yaml") if p.exists()]


# The font files

def woff2_tables(blob: bytes) -> dict[str, bytes]:
    """The tables of a WOFF2 file, by tag (tables that were transformed, glyf and loca, come back as stored)."""
    assert blob[:4] == b"wOF2", "not a WOFF2 file (the signature is not wOF2)"
    num_tables, total_compressed = struct.unpack(">H", blob[12:14])[0], struct.unpack(">I", blob[20:24])[0]
    known = ("cmap head hhea hmtx maxp name OS/2 post cvt fpgm glyf loca prep CFF VORG EBDT EBLC gasp hdmx kern LTSH PCLT VDMX vhea vmtx "
             "BASE GDEF GPOS GSUB EBSC JSTF MATH CBDT CBLC COLR CPAL SVG sbix acnt avar bdat bloc bsln cvar fdsc feat fmtx fvar gvar hsty "
             "just lcar mort morx opbd prop trak Zapf Silf Glat Gloc Feat Sill").split()
    pos, entries = 48, []
    for _ in range(num_tables):
        flags = blob[pos]
        pos += 1
        if flags & 0x3F == 0x3F:
            tag, pos = blob[pos:pos + 4].decode("latin-1"), pos + 4
        else:
            tag = known[flags & 0x3F]
        version = flags >> 6

        def base128() -> int:
            nonlocal pos
            value = 0
            for _ in range(5):
                byte = blob[pos]
                pos += 1
                value = (value << 7) | (byte & 0x7F)
                if not byte & 0x80:
                    return value
            raise AssertionError("a broken length in the WOFF2 table directory")

        original = base128()
        transformed = tag in ("glyf", "loca") and version == 0 or tag not in ("glyf", "loca") and version != 0
        entries.append((tag, base128() if transformed else original))
    compressed = blob[pos:pos + total_compressed]
    size = sum(length for _, length in entries)
    try:
        import brotli  # type: ignore[import-not-found]

        raw = brotli.decompress(compressed)
    except ImportError:
        import pyarrow as pa  # a dependency of the backend

        raw = pa.Codec("brotli").decompress(compressed, decompressed_size=size, asbytes=True)
    tables, at = {}, 0
    for tag, length in entries:
        tables[tag] = raw[at:at + length]
        at += length
    return tables


def weight_range(blob: bytes) -> tuple[int, int] | None:
    fvar = woff2_tables(blob).get("fvar")
    if fvar is None:
        return None
    offset, _, count, size = struct.unpack(">HHHH", fvar[4:12])
    for i in range(count):
        tag, low, _default, high = struct.unpack(">4siii", fvar[offset + i * size:offset + i * size + 16])
        if tag == b"wght":
            return round(low / 65536), round(high / 65536)
    return None


@pytest.mark.parametrize("name", FONT_FILES)
def test_the_font_file_is_the_real_variable_file_copied_unchanged(name):
    family, weights, sha = FONT_FILES[name]
    path = FONTS / name
    assert path.is_file(), f"frontend/src/fonts/{name} is missing (the {family} variable file, copied from style-showdown/fonts/)"
    blob = path.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == sha, f"{name} is not the file in style-showdown/fonts/: it must be copied unchanged"
    assert weight_range(blob) == weights, f"{name} has the weight axis {weight_range(blob)}, a {family} variable file has {weights}"


@pytest.mark.parametrize("name", FONT_LICENCES)
def test_the_licence_sits_beside_the_fonts(name):
    family, sha = FONT_LICENCES[name]
    path = FONTS / name
    assert path.is_file(), f"frontend/src/fonts/{name} is missing: each font's -OFL.txt licence goes beside the file"
    text = read(path)
    assert "SIL Open Font License" in text and family in text, f"{name} is not the {family} licence"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, f"{name} is not the licence text in style-showdown/fonts/"


def test_the_fonts_folder_holds_these_six_files_and_nothing_else():
    found = sorted(p.name for p in FONTS.iterdir()) if FONTS.is_dir() else []
    assert found == sorted([*FONT_FILES, *FONT_LICENCES]), f"frontend/src/fonts/ holds {found}"


# index.css

def strip_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def css_rules(css: str) -> list[tuple[str, dict[str, str]]]:
    """Every rule at any depth as (selector, declarations); a rule's nested rules are listed on their own."""
    out: list[tuple[str, dict[str, str]]] = []

    def walk(text: str, prelude_of_parent: str | None) -> dict[str, str]:
        decls: dict[str, str] = {}
        i, start, n = 0, 0, len(text)
        while i < n:
            c = text[i]
            if c == ";":
                piece = text[start:i]
                if ":" in piece and not piece.strip().startswith("@"):
                    k, _, v = piece.partition(":")
                    decls[k.strip()] = f"{decls[k.strip()]}\n{v.strip()}" if k.strip() in decls else v.strip()
                start = i + 1
            elif c == "{":
                depth, j = 1, i + 1
                while j < n and depth:
                    depth += (text[j] == "{") - (text[j] == "}")
                    j += 1
                selector = text[start:i].strip()
                inner = walk(text[i + 1:j - 1], selector)
                out.append((selector, inner))
                i, start = j - 1, j
            i += 1
        tail = text[start:].strip()
        if ":" in tail and not tail.startswith("@"):
            k, _, v = tail.partition(":")
            decls[k.strip()] = f"{decls[k.strip()]}\n{v.strip()}" if k.strip() in decls else v.strip()
        return decls

    walk(strip_comments(css), None)
    return out


def split_families(value: str) -> list[str]:
    return [part.strip().strip("\"'") for part in re.split(r",(?=(?:[^\"']*[\"'][^\"']*[\"'])*[^\"']*$)", value) if part.strip()]


def test_font_face_declares_the_three_files_with_swap_and_full_weight_ranges():
    faces = [d for sel, d in css_rules(read(CSS)) if sel == "@font-face"]
    by_family = {}
    for d in faces:
        by_family.setdefault(d.get("font-family", "").strip("\"'"), []).append(d)
    for name, (family, weights, _) in FONT_FILES.items():
        got = by_family.get(family, [])
        assert len(got) == 1, f"index.css needs one @font-face for {family}, it has {len(got)}"
        d = got[0]
        assert re.sub(r"\s+", " ", d.get("font-weight", "")) == f"{weights[0]} {weights[1]}", f"{family}: font-weight is '{d.get('font-weight')}', it must be '{weights[0]} {weights[1]}'"
        assert d.get("font-display") == "swap", f"{family}: font-display is '{d.get('font-display')}', it must be swap"
        urls = re.findall(r"url\(\s*[\"']?([^)\"']+)[\"']?\s*\)", d.get("src", ""))
        assert len(urls) == 1 and urls[0].endswith(name), f"{family}: src must be the one file {name}, it is {d.get('src')}"
        assert not re.match(r"^(https?:)?//", urls[0]), f"{family}: src {urls[0]} points to another host"
        assert (CSS.parent / urls[0]).resolve() == (FONTS / name).resolve(), f"{family}: src {urls[0]} does not reach frontend/src/fonts/{name}"
        assert "woff2" in d.get("src", ""), f"{family}: src must say format(\"woff2\")"


@pytest.mark.parametrize("token", FONT_TOKENS)
def test_the_font_tokens_have_the_contracts_families_and_only_those(token):
    found = [d[token] for _, d in css_rules(read(CSS)) if token in d]
    assert found, f"index.css does not define {token}"
    for value in [v for block in found for v in block.split("\n")]:
        assert split_families(value) == FONT_TOKENS[token], f"{token}: {value} must be exactly {FONT_TOKENS[token]}"


# the old families, and any other host

OLD_FAMILIES = re.compile(r"bricolage|newsreader|--font-serif|font-serif|accent-serif", re.I)


def test_the_old_families_are_gone_from_css_code_package_json_and_lockfile():
    places = [*source_files(".css", ".ts", ".tsx", ".js", ".jsx", ".html"), APP / "index.html", APP / "package.json", *lockfiles()]
    hits = []
    for path in places:
        for number, line in enumerate(read(path).splitlines(), 1):
            if OLD_FAMILIES.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:110]}")
    assert not hits, "Bricolage Grotesque, Newsreader, --font-serif and .accent-serif must be removed everywhere:\n" + "\n".join(hits[:25])


def test_the_fonts_come_from_the_three_files_not_from_a_font_package():
    texts = [read(APP / "package.json"), read(CSS), *[read(p) for p in lockfiles()]]
    assert not any("@fontsource" in t for t in texts), "a @fontsource package is a font from npm: the three files in frontend/src/fonts/ are the only source"


FONT_HOSTS = re.compile(r"fonts\.googleapis|fonts\.gstatic|typekit|fontawesome|bunny\.net|rsms\.me|cdn\.jsdelivr|unpkg\.com|cdnjs", re.I)


def test_no_font_or_stylesheet_is_asked_of_another_host():
    hits = []
    for path in [*source_files(".css", ".ts", ".tsx", ".html"), APP / "index.html"]:
        for number, line in enumerate(read(path).splitlines(), 1):
            if FONT_HOSTS.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:110]}")
    index = read(APP / "index.html")
    hits += [f"frontend/index.html: {m}" for m in re.findall(r"<link[^>]+href=[\"'](?:https?:)?//[^\"']+", index)]
    hits += [f"frontend/src/index.css: @font-face src {u}" for u in re.findall(r"url\(\s*[\"']?((?:https?:)?//[^)\"']+)", read(CSS))]
    assert not hits, "No request to another host:\n" + "\n".join(hits)


# the colours

def colours(text: str) -> list[tuple[int, int, int, float]]:
    """Every colour written in `text` as (r, g, b, alpha): #hex, rgb()/rgba() with spaces or commas, and color-mix(..., N%, transparent)."""
    out = []
    for h in re.findall(r"#([0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b", text):
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        out.append((int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), round(int(h[6:8], 16) / 255, 3) if len(h) == 8 else 1.0))
    for r, g, b, a in re.findall(r"rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)", text):
        alpha = 1.0 if not a else float(a[:-1]) / 100 if a.endswith("%") else float(a)
        out.append((int(r), int(g), int(b), alpha))
    for h, pct in re.findall(r"color-mix\(\s*in\s+\w+\s*,\s*#([0-9a-fA-F]{6})\s+(\d+(?:\.\d+)?)%\s*,\s*transparent\s*\)", text):
        out.append((int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), float(pct) / 100))
    return out


def rgb(h: str, alpha: float = 1.0) -> tuple[int, int, int, float]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16), alpha


def has(found: list[tuple[int, int, int, float]], want: tuple[int, int, int, float]) -> bool:
    return any(c[:3] == want[:3] and abs(c[3] - want[3]) <= 0.012 for c in found)


def theme_rules() -> tuple[list[tuple[str, dict[str, str]]], list[tuple[str, dict[str, str]]]]:
    everything = css_rules(read(CSS))
    paper = [r for r in everything if re.search(r"data-theme=[\"']?paper", r[0]) and ":not(" not in r[0]]
    night = [r for r in everything if not re.search(r"data-theme=[\"']?paper", r[0]) or ":not(" in r[0]]
    return paper, night


def text_of(group: list[tuple[str, dict[str, str]]]) -> str:
    return "\n".join(f"{k}: {v}" for _, d in group for k, v in d.items())


# role -> (light, dark) as the contract's table gives them; rgba(...) with alpha for the dark fills
THEME_COLOURS = {
    "canvas": (rgb("#f0f1f9"), rgb("#0e1122")),
    "card": (rgb("#ffffff"), rgb("#161a30")),
    "hairline": (rgb("#dfe2ef"), rgb("#2a3050")),
    "hairline, stronger": (rgb("#c9cde1"), rgb("#3d456c")),
    "well": (rgb("#eceef7"), rgb("#222845")),
    "selected row": (rgb("#e9edfd"), rgb("#222a52")),
    "text, strong": (rgb("#151a31"), rgb("#eef0fc")),
    "text, secondary": (rgb("#434a6b"), rgb("#c0c6e6")),
    "text, faint": (rgb("#5b6284"), rgb("#99a1c8")),
    "primary button and accent": (rgb("#3b5bdb"), rgb("#6c8cff")),
    "nav frame": (rgb("#171c36"), rgb("#070916")),
    "nav text, other": (rgb("#b6bddf"), rgb("#a9b1d8")),
    "good text": (rgb("#05704a"), rgb("#63e2ad")),
    "good fill": (rgb("#e2f7ec"), (99, 226, 173, 0.12)),
    "good line": (rgb("#b7e8d0"), (99, 226, 173, 0.25)),
    "bad text": (rgb("#b4231b"), rgb("#ff948a")),
    "bad fill": (rgb("#fdecea"), (255, 148, 138, 0.13)),
    "bad line": (rgb("#f8c9c5"), (255, 148, 138, 0.30)),
    "warn text": (rgb("#8a3b07"), rgb("#f7c566")),
    "warn fill": (rgb("#fff3d6"), (247, 197, 102, 0.11)),
    "warn line": (rgb("#f6dca0"), (247, 197, 102, 0.26)),
}


@pytest.mark.parametrize("role", THEME_COLOURS)
def test_the_contracts_colour_is_in_index_css(role):
    light, dark = THEME_COLOURS[role]
    paper, night = theme_rules()
    assert has(colours(text_of(paper)), light), f"light {role}: {light} is not written in a data-theme=\"paper\" rule of index.css"
    assert has(colours(text_of(night)), dark), f"dark {role}: {dark} is not written in the default (night) rules of index.css"


@pytest.mark.parametrize("token,light,dark", [
    ("--color-canvas", "#f0f1f9", "#0e1122"),
    ("--color-panel", "#ffffff", "#161a30"),
    ("--color-line", "#dfe2ef", "#2a3050"),
    ("--color-sidebar", "#171c36", "#070916"),
])
def test_the_named_tokens_keep_their_names_and_take_the_contracts_values(token, light, dark):
    paper, night = theme_rules()
    for label, group, want in (("light (paper)", paper, light), ("dark (night)", night, dark)):
        values = [d[token] for _, d in group if token in d]
        assert values, f"{label}: {token} is not defined"
        assert any(has(colours(v), rgb(want)) for v in values), f"{label}: {token} is {values}, it must be {want}"


def test_the_new_test_ids_are_listed_in_testids_md():
    text = read(ROOT / "e2e" / "TESTIDS.md")
    missing = [t for t in THEME_TEST_IDS if f"`{t}`" not in text]
    assert not missing, f"e2e/TESTIDS.md does not list: {missing}"
