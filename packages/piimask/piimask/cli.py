"""Command line: run, eval, ui, models, selfcheck, fetch-models."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__
from .config import Config
from .engine import Masker


def _cfg(path: str | None) -> Config:
    return Config.load(path) if path else Config()


def cmd_run(a):
    cfg = _cfg(a.config)
    for t in (a.mask or []):
        cfg.types[t].action = "mask"
    for t in (a.keep or []):
        cfg.types[t].action = "keep"
    cfg.validate()
    m = Masker(cfg)
    src = Path(a.input)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in {".json", ".jsonl", ".csv", ".txt"}) if src.is_dir() else [src]
    out = Path(a.output)
    if src.is_dir() or out.is_dir() or not out.suffix:
        out.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = (out / (f.stem + ".masked.json")) if out.is_dir() else out
        t0 = time.perf_counter()
        res = m.mask_file(f, dest, mode=a.mode)
        n = len(res["records"]) if a.mode == "envelope" else "-"
        print(f"{f} -> {dest}  records={n}  {time.perf_counter() - t0:.2f}s", file=sys.stderr)
    return 0


def cmd_eval(a):
    from .evaluate import evaluate, format_report
    from .gold import load_gold
    cfg = _cfg(a.config)
    cases = []
    for g in a.gold:
        cases += load_gold(g)
    if not a.all_phases:
        cases = [c for c in cases if c.phase == 1]
    rep = evaluate(Masker(cfg), cases, cfg)
    print(format_report(rep, verbose=not a.brief))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    if a.min_recall is not None and (rep["recall_loose"] or 0) < a.min_recall:
        print(f"FAIL: recall {rep['recall_loose']} < {a.min_recall}", file=sys.stderr)
        return 1
    return 0


def cmd_bench(a):
    from . import tools
    r = tools.run_bench(a.config, a.input, a.synthetic, a.limit)
    print(tools.format_bench(r, a.workers))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=2), encoding="utf-8")
    return 0


def cmd_compare(a):
    from . import tools
    md = tools.run_compare(a.configs, a.gold, a.out, a.all_phases, a.show_text, a.bench_docs)
    print(md.split("## Per gold set")[0])
    print(f"full report: {a.out}  (and {Path(a.out).with_suffix('.json')})")
    return 0


def cmd__compare_one(a):
    from . import tools
    tools.compare_one(a.config, a.gold, a.json, a.all_phases, a.bench_docs)
    return 0


def cmd_words(a):
    from . import tools
    r = tools.run_words(a.config, a.input, a.out, a.min_count, a.limit)
    print(f"read {r['documents']} documents; {r['distinct_words_masked']} distinct words were masked as names or places; "
          f"{r['candidates']} look like everyday words.\nReview {r['dir']}/words_to_review.csv, then paste the everyday words from "
          f"candidate_common_words.txt into the 'Hindi and Hinglish words that are never names' box (Never mask tab).")
    return 0


def cmd_user(a):
    import getpass
    from .auth import Users
    U = Users(a.users)
    if a.what == "list":
        print("\n".join(f"{u['name']}  ({u['role']})" for u in U.listing()) or "no users")
        return 0
    if not a.name:
        print("give a username", file=sys.stderr); return 2
    if a.what == "remove":
        print("removed" if U.remove(a.name) else "no such user"); return 0
    pw = getpass.getpass("Password (8+ characters): ")
    if pw != getpass.getpass("Again: "):
        print("passwords differ", file=sys.stderr); return 2
    try:
        U.set(a.name, pw, a.role)
    except ValueError as e:
        print(e, file=sys.stderr); return 2
    print(f"saved {a.name}")
    return 0


def cmd_ui(a):
    from .ui.server import serve
    serve(a.config, a.host, a.port, a.gold, a.workdir, a.token, a.users)
    return 0


def cmd_models(a):
    if a.what == "list":
        from .models import REGISTRY
        for k, v in REGISTRY.items():
            print(f"{k}\n   threshold={v['threshold']}  labels={len(v['label_map'])}")
        return 0
    from transformers import AutoConfig
    from .models import REGISTRY
    cfg = AutoConfig.from_pretrained(a.target, local_files_only=Path(a.target).is_dir())
    labels = sorted({l.split("-")[-1].upper() for l in cfg.id2label.values() if l != "O"})
    known = REGISTRY.get(a.target, {}).get("label_map", {})
    print("labels in checkpoint:", labels)
    print("unmapped:", [l for l in labels if l not in known] if known else "(model not in registry; supply label_map in config)")
    return 0


def cmd_fetch(a):
    from huggingface_hub import snapshot_download
    dest = Path(a.dest)
    for mid in a.models:
        p = dest / mid.replace("/", "__")
        snapshot_download(repo_id=mid, local_dir=str(p))
        print(f"{mid} -> {p}")
    print("Point the detector config at these directories. No internet is needed afterwards.")
    return 0


def cmd_selfcheck(a):
    """Prove the install works on this machine: runs the frozen gold set and reports speed and memory."""
    from .evaluate import evaluate, format_report
    from .gold import load_gold
    cfg = _cfg(a.config)
    from importlib import resources
    gold = a.gold or [str(resources.files("piimask.data").joinpath(f"selfcheck_hard_{k}.yaml")) for k in ("en", "hinglish", "hindi")]
    cases = [c for g in gold for c in load_gold(g) if c.phase == 1]
    t0 = time.perf_counter()
    m = Masker(cfg)
    load = time.perf_counter() - t0
    rep = evaluate(m, cases, cfg)
    print(f"piimask {__version__}  python {sys.version.split()[0]}  model load {load:.2f}s")
    print(format_report(rep, verbose=False))
    ok = rep["leaked_spans"] == 0
    print("SELFCHECK", "OK" if ok else "FAILED (leaks on the gold set)")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser("piimask", description="Local PII masking engine")
    ap.add_argument("--version", action="version", version=__version__)
    sp = ap.add_subparsers(dest="cmd", required=True)

    r = sp.add_parser("run", help="mask a file or folder")
    r.add_argument("--config"); r.add_argument("--in", dest="input", required=True); r.add_argument("--out", dest="output", required=True)
    r.add_argument("--mode", choices=["envelope", "masked"], default="envelope")
    r.add_argument("--mask", nargs="*", help="force these types to be masked"); r.add_argument("--keep", nargs="*", help="leave these types unmasked")
    r.set_defaults(fn=cmd_run)

    e = sp.add_parser("eval", help="score on gold cases")
    e.add_argument("--config"); e.add_argument("--gold", nargs="+", default=["gold/hard_en.yaml"])
    e.add_argument("--all-phases", action="store_true"); e.add_argument("--brief", action="store_true")
    e.add_argument("--json"); e.add_argument("--min-recall", type=float)
    e.set_defaults(fn=cmd_eval)

    bn = sp.add_parser("bench", help="measure speed and memory on this machine")
    bn.add_argument("--config"); bn.add_argument("--input", help="folder of real transcripts (txt/json/jsonl/csv); default is generated ones")
    bn.add_argument("--synthetic", type=int, default=200); bn.add_argument("--limit", type=int); bn.add_argument("--workers", type=int); bn.add_argument("--json")
    bn.set_defaults(fn=cmd_bench)

    cp = sp.add_parser("compare", help="benchmark several configs side by side and write a report")
    cp.add_argument("--configs", nargs="+", required=True); cp.add_argument("--gold", nargs="+", default=["gold/hard_en.yaml", "gold/hard_hinglish.yaml", "gold/hard_hindi.yaml"])
    cp.add_argument("--out", default="benchmark_report.md"); cp.add_argument("--all-phases", action="store_true"); cp.add_argument("--show-text", action="store_true")
    cp.add_argument("--bench-docs", type=int, default=100)
    cp.set_defaults(fn=cmd_compare)

    c1 = sp.add_parser("_compare_one"); c1.add_argument("--config", required=True); c1.add_argument("--gold", nargs="+", required=True)
    c1.add_argument("--json", required=True); c1.add_argument("--all-phases", action="store_true"); c1.add_argument("--bench-docs", type=int, default=100)
    c1.set_defaults(fn=cmd__compare_one)

    wd = sp.add_parser("words", help="list words wrongly masked as names, for the Hinglish word guard")
    wd.add_argument("--config"); wd.add_argument("--input", required=True); wd.add_argument("--out", default="words_review")
    wd.add_argument("--min-count", type=int, default=3); wd.add_argument("--limit", type=int)
    wd.set_defaults(fn=cmd_words)

    u = sp.add_parser("ui", help="open the local configuration UI")
    u.add_argument("--config", default="configs/default.yaml"); u.add_argument("--host", default="127.0.0.1"); u.add_argument("--port", type=int, default=8765)
    u.add_argument("--gold", nargs="*", default=["gold"], help="files or folders of gold .yaml; falls back to the packaged sets")
    u.add_argument("--workdir", help="where bulk jobs are stored (default ~/.piimask/jobs, or $PIIMASK_WORKDIR)")
    u.add_argument("--users", help="users file (default ~/.piimask/users.json). When it has users, the UI shows a login page")
    u.add_argument("--token", help="access token; generated automatically when --host is not loopback")
    u.set_defaults(fn=cmd_ui)

    us = sp.add_parser("user", help="manage UI logins")
    us.add_argument("what", choices=["add", "remove", "list", "passwd"]); us.add_argument("name", nargs="?"); us.add_argument("--users"); us.add_argument("--role", choices=["admin", "user"])
    us.set_defaults(fn=cmd_user)

    m = sp.add_parser("models", help="list or inspect Hugging Face models")
    m.add_argument("what", choices=["list", "inspect"]); m.add_argument("target", nargs="?")
    m.set_defaults(fn=cmd_models)

    f = sp.add_parser("fetch-models", help="download models for offline use (needs internet once)")
    f.add_argument("models", nargs="+"); f.add_argument("--dest", default="models")
    f.set_defaults(fn=cmd_fetch)

    s = sp.add_parser("selfcheck", help="verify this machine")
    s.add_argument("--config"); s.add_argument("--gold", nargs="+", default=None, help="default: the packaged English, Hinglish and Hindi sets")
    s.set_defaults(fn=cmd_selfcheck)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
