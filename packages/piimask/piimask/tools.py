"""Admin tools: words (vocabulary review), bench (speed and memory), compare (side-by-side model benchmark).

Nothing here sends data anywhere. `words` prints words from your own transcripts to your own screen and files;
`bench` and `compare` print counts, timings and case ids, never transcript text unless --show-text is given.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from .bulk import file_format, read_records, to_plain, Limits
from .config import Config
from .engine import Masker


def _rss_mb() -> float:
    """Current resident memory in MB (Linux /proc, macOS via ps); falls back to the peak."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    try:
        return round(int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).split()[0]) / 1024, 1)
    except Exception:
        return peak_rss_mb()


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024) if sys.platform == "darwin" else r / 1024, 1)     # macOS reports bytes, Linux KB


def iter_texts(folder: str | Path, limit: int | None = None):
    """Yield (file, text) for every supported file under folder."""
    n = 0
    meta: dict = {}
    for p in sorted(Path(folder).rglob("*")):
        fmt = file_format(p.name) if p.is_file() and not p.name.startswith(".") else None
        if not fmt:
            continue
        for _rid, rec in read_records(p, fmt, Limits(), meta):
            yield str(p.relative_to(folder)), to_plain(rec)
            n += 1
            if limit and n >= limit:
                return


def synthetic_texts(n: int, seed: int = 3, lines: tuple[int, int] = (18, 26)):
    """n transcript-sized texts (about 3 KB) built from generated English and Hindi call lines."""
    import random
    from . import synth, synth_hi
    from .gold import load_gold
    with tempfile.TemporaryDirectory() as d:
        synth.write(Path(d) / "en.yaml", 300, seed)
        synth_hi.write(Path(d) / "hi.yaml", 300, seed + 1)
        cases = load_gold(Path(d) / "en.yaml") + load_gold(Path(d) / "hi.yaml")
    rnd = random.Random(seed)
    return [("synthetic", "\n".join(rnd.choice(cases).text for _ in range(rnd.randint(*lines)))) for _ in range(n)]


# bench
def _pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def run_bench(config: str | None, input_dir: str | None, synthetic: int, limit: int | None, warmup: int = 3) -> dict:
    cfg = Config.load(config) if config else Config()
    rss0 = _rss_mb()
    t0 = time.perf_counter()
    m = Masker(cfg)
    load_s = time.perf_counter() - t0
    rss_loaded = _rss_mb()
    docs = list(iter_texts(input_dir, limit)) if input_dir else synthetic_texts(synthetic or 200)
    if not docs:
        raise SystemExit("no supported files found (txt, json, jsonl, csv)")
    for _f, t in docs[:warmup]:
        m.mask_record(t, "w")
    ms, chars = [], 0
    t_all = time.perf_counter()
    for _f, t in docs:
        a = time.perf_counter()
        m.mask_record(t, "0")
        ms.append((time.perf_counter() - a) * 1000)
        chars += len(t)
    wall = time.perf_counter() - t_all
    return {
        "config": config or "(defaults)", "detectors": [getattr(d, "name", type(d).__name__) for d in m.detectors],
        "python": platform.python_version(), "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs",
        "documents": len(docs), "avg_chars": round(chars / len(docs)), "load_seconds": round(load_s, 2),
        "memory_before_mb": rss0, "memory_after_load_mb": rss_loaded, "memory_model_cost_mb": round(rss_loaded - rss0, 1),
        "memory_peak_mb": peak_rss_mb(),
        "ms_p50": round(statistics.median(ms), 1), "ms_p95": round(_pct(ms, 0.95), 1), "ms_p99": round(_pct(ms, 0.99), 1), "ms_max": round(max(ms), 1),
        "docs_per_second_one_worker": round(len(docs) / wall, 2), "chars_per_second": round(chars / wall),
    }


def format_bench(r: dict, workers: int | None = None) -> str:
    per_hour = r["docs_per_second_one_worker"] * 3600
    L = [f"machine: {r['machine']}, Python {r['python']}", f"config: {r['config']}   detectors: {', '.join(r['detectors'])}",
         f"documents: {r['documents']} (average {r['avg_chars']} characters)", "",
         f"model load time        {r['load_seconds']} s", f"memory after load      {r['memory_after_load_mb']} MB (model and rules cost {r['memory_model_cost_mb']} MB)",
         f"memory peak            {r['memory_peak_mb']} MB", "",
         f"time per document      median {r['ms_p50']} ms, 95th percentile {r['ms_p95']} ms, 99th {r['ms_p99']} ms, slowest {r['ms_max']} ms",
         f"throughput, 1 worker   {r['docs_per_second_one_worker']} documents/s  (about {per_hour:,.0f} per hour)"]
    if workers:
        L.append(f"throughput, {workers} workers  roughly x{workers} if each worker fits in memory (peak above is per worker)")
    return "\n".join(L)


# compare
def run_compare(configs: list[str], gold: list[str], out: str, all_phases: bool, show_text: bool, bench_docs: int) -> str:
    """Each config runs in its own process, so memory and load time are honest. Writes a Markdown report and a JSON file."""
    results = []
    for c in configs:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp = tf.name
        cmd = [sys.executable, "-m", "piimask", "_compare_one", "--config", c, "--gold", *gold, "--json", tmp, "--bench-docs", str(bench_docs)]
        if all_phases:
            cmd.append("--all-phases")
        print(f"running {c} ...", file=sys.stderr)
        subprocess.run(cmd, check=True)
        results.append(json.loads(Path(tmp).read_text(encoding="utf-8")))
        os.unlink(tmp)
    md = _report_md(results, gold, show_text)
    Path(out).write_text(md, encoding="utf-8")
    Path(out).with_suffix(".json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return md


def compare_one(config: str, gold: list[str], json_path: str, all_phases: bool, bench_docs: int):
    from .evaluate import evaluate
    from .gold import load_gold
    cfg = Config.load(config)
    t0 = time.perf_counter()
    m = Masker(cfg)
    load_s = time.perf_counter() - t0
    out = {"config": config, "detectors": [getattr(d, "name", type(d).__name__) for d in m.detectors], "load_seconds": round(load_s, 2), "sets": {}}
    allc = []
    for g in gold:
        cases = load_gold(g)
        if not all_phases:
            cases = [c for c in cases if c.phase == 1]
        rep = evaluate(m, cases, cfg)
        keep = {k: rep[k] for k in ("cases", "passed", "perfect", "gold_pii_spans", "leaked_spans", "recall_loose", "recall_strict", "over_mask_spans",
                                    "keep_violations", "wrong_type", "latency_ms_per_case", "per_type")}
        keep["failing_cases"] = [{"id": r["case_id"] if "case_id" in r else r.get("id"), "leaks": len(r["leaks"]), "over_masks": len(r["over_masks"]),
                                  "wrong_type": len(r["wrong_type"]), "keep_violations": len(r["keep_violations"]),
                                  "texts": {"leaks": r["leaks"], "over_masks": r["over_masks"]}} for r in rep["case_reports"] if not r["passed"] or r["over_masks"]]
        out["sets"][Path(g).name] = keep
        allc += cases
    # speed on realistic-size documents
    docs = synthetic_texts(bench_docs)
    for _f, t in docs[:3]:
        m.mask_record(t, "w")
    ms = []
    for _f, t in docs:
        a = time.perf_counter()
        m.mask_record(t, "0")
        ms.append((time.perf_counter() - a) * 1000)
    out["speed"] = {"docs": len(docs), "ms_p50": round(statistics.median(ms), 1), "ms_p95": round(_pct(ms, 0.95), 1), "docs_per_second": round(len(docs) / (sum(ms) / 1000), 2)}
    out["memory_peak_mb"] = peak_rss_mb()
    Path(json_path).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def _report_md(results: list[dict], gold: list[str], show_text: bool) -> str:
    names = [Path(r["config"]).stem for r in results]
    L = [f"# Model benchmark report", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} on {platform.system()} {platform.machine()}, {os.cpu_count()} CPUs, Python {platform.python_version()}.", "",
         "Each configuration was run in its own process. Recall is the share of real PII spans found; 'left visible' counts PII spans still readable after masking; "
         "'over-masks' counts text masked that should have stayed. Scores on synthetic sets are development scores. Only a labelled set of real calls gives a number you can quote.", ""]
    L += ["## Summary (all gold sets together)", "", "| Configuration | Detectors | Recall (loose) | PII left visible | Over-masks | Load time | Time per transcript (p50 / p95) | Memory peak |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        g = sum(s["gold_pii_spans"] for s in r["sets"].values()); lv = sum(s["leaked_spans"] for s in r["sets"].values())
        om = sum(s["over_mask_spans"] for s in r["sets"].values())
        rec = sum((s["recall_loose"] or 0) * s["gold_pii_spans"] for s in r["sets"].values()) / g if g else 0
        L.append(f"| {Path(r['config']).stem} | {', '.join(r['detectors'])} | {rec:.3f} | {lv} / {g} | {om} | {r['load_seconds']} s | {r['speed']['ms_p50']} / {r['speed']['ms_p95']} ms | {r['memory_peak_mb']} MB |")
    L += ["", "## Per gold set", ""]
    for gname in [Path(g).name for g in gold]:
        L += [f"### {gname}", "", "| Configuration | Cases passed | Recall (loose) | Left visible | Over-masks | Wrong type |", "| --- | --- | --- | --- | --- | --- |"]
        for r in results:
            s = r["sets"][gname]
            L.append(f"| {Path(r['config']).stem} | {s['passed']}/{s['cases']} | {s['recall_loose']} | {s['leaked_spans']}/{s['gold_pii_spans']} | {s['over_mask_spans']} | {s['wrong_type']} |")
        L.append("")
    L += ["## Recall by PII type (loose, all sets pooled by the first set that has the type)", "", "| Type | Gold spans | " + " | ".join(names) + " |", "| --- | --- | " + " | ".join("---" for _ in names) + " |"]
    types = sorted({t for r in results for s in r["sets"].values() for t in s["per_type"]})
    for t in types:
        row, gold_n = [], 0
        for r in results:
            n = sum(s["per_type"].get(t, {}).get("gold", 0) for s in r["sets"].values())
            hit = sum((s["per_type"].get(t, {}).get("loose_recall") or 0) * s["per_type"].get(t, {}).get("gold", 0) for s in r["sets"].values())
            gold_n = max(gold_n, n)
            row.append(f"{hit / n:.2f}" if n else "n/a")
        L.append(f"| {t} | {gold_n} | " + " | ".join(row) + " |")
    L += ["", "## Cases that failed or over-masked", ""]
    for r in results:
        L.append(f"### {Path(r['config']).stem}")
        any_f = False
        for gname, s in r["sets"].items():
            for f in s["failing_cases"][:40]:
                any_f = True
                extra = f" | {f['texts']}" if show_text else ""
                L.append(f"- {gname} / {f['id']}: {f['leaks']} left visible, {f['over_masks']} over-masked, {f['wrong_type']} wrong type{extra}")
        if not any_f:
            L.append("- none")
        L.append("")
    L += ["## How to read this", "", "- Pick the configuration with the fewest 'left visible' first, then fewest over-masks, then check time per transcript and memory against your target machine.",
          "- A model that raises recall on the held-out real set but doubles time per transcript may still be the right choice if your volume allows it.",
          "- Run this on your real labelled calls before deciding. Never paste real transcript text into a report that leaves the team (the report omits it unless --show-text is used)."]
    return "\n".join(L) + "\n"


# words
def run_words(config: str | None, input_dir: str, out_dir: str, min_count: int, limit: int | None) -> dict:
    """Which words does the tool mask as names or places, and how often do they appear in lowercase?
    Everyday words (verbs, fillers) appear in lowercase almost always; real names are capitalised. A person who knows the
    agents' language reviews the list and keeps only the everyday words."""
    cfg = Config.load(config) if config else Config()
    m = Masker(cfg)
    masked = Counter()
    kind = defaultdict(Counter)
    seen, lower = Counter(), Counter()
    import re
    word_re = re.compile(r"[^\W\d_]{2,}", re.U)
    n = 0
    for _f, text in iter_texts(input_dir, limit):
        n += 1
        for w in word_re.findall(text):
            seen[w.lower()] += 1
            if w == w.lower():
                lower[w.lower()] += 1
        for s in m.detect(text):
            if s.type in ("PERSON", "LOCATION") and cfg.action(s.type) == "mask":
                for w in word_re.findall(text[s.start:s.end]):
                    masked[w.lower()] += 1
                    kind[w.lower()][s.type] += 1
    rows = []
    for w, c in masked.most_common():
        share = lower[w] / seen[w] if seen[w] else 0
        rows.append({"word": w, "masked": c, "seen": seen[w], "lowercase_share": round(share, 2), "as": "/".join(sorted(kind[w]))})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "words_to_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["word", "masked", "seen", "lowercase_share", "as", "keep_as_common_word"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "keep_as_common_word": ""})
    cand = [r["word"] for r in rows if r["masked"] >= min_count and r["lowercase_share"] >= 0.9 and len(r["word"]) >= 3]
    (out / "candidate_common_words.txt").write_text("\n".join(cand) + ("\n" if cand else ""), encoding="utf-8")
    return {"documents": n, "distinct_words_masked": len(rows), "candidates": len(cand), "dir": str(out)}
