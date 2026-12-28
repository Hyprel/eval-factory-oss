"""Scoring harness: recall, precision, leaks, over-masking, latency, memory."""
from __future__ import annotations

import json
import resource
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field

from .config import Config
from .engine import EntityTable, Masker
from .gold import GoldCase
from .types import MASK, Span


def _overlap(a0, a1, b0, b1) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


@dataclass
class CaseReport:
    id: str
    passed: bool
    perfect: bool
    leaks: list[dict] = field(default_factory=list)       # gold PII left visible
    over_masks: list[dict] = field(default_factory=list)  # masked text that is not PII
    keep_violations: list[dict] = field(default_factory=list)
    wrong_type: list[dict] = field(default_factory=list)
    tag_issues: list[str] = field(default_factory=list)
    ms: float = 0.0
    tags: list[str] = field(default_factory=list)
    lang: str = "en"


def score_case(masker: Masker, case: GoldCase, cfg: Config) -> tuple[CaseReport, list[Span], dict]:
    t0 = time.perf_counter()
    spans = masker.detect(case.text)
    ms = (time.perf_counter() - t0) * 1000
    text = case.text
    masked_pred = [s for s in spans if cfg.action(s.type) == MASK]
    gold_mask = [g for g in case.spans if cfg.action(g.type) == MASK]

    leaks, wrong = [], []
    for g in gold_mask:
        glen = g.end - g.start
        cov = sum(_overlap(g.start, g.end, s.start, s.end) for s in masked_pred)
        cov_frac = min(1.0, cov / glen)
        if cov_frac < 0.999:
            leaks.append({"type": g.type, "text": text[g.start:g.end], "covered": round(cov_frac, 2)})
        else:
            best = max(masked_pred, key=lambda s: _overlap(g.start, g.end, s.start, s.end))
            if best.type != g.type:
                wrong.append({"gold": g.type, "pred": best.type, "text": text[g.start:g.end]})

    over, keepv = [], []
    for s in masked_pred:
        hit = any(_overlap(s.start, s.end, g.start, g.end) for g in case.spans)
        khit = [k for k in case.keep if _overlap(s.start, s.end, k[0], k[1])]
        if khit:
            keepv.append({"type": s.type, "text": text[s.start:s.end]})
        elif not hit:
            over.append({"type": s.type, "text": text[s.start:s.end]})

    # tag consistency: spans with the same gold entity id must share a tag, different ids must not
    table = EntityTable.for_config(cfg)
    tag_of = {}
    for s in spans:
        tag_of[(s.start, s.end)] = (s.type, table.assign(s.type, text[s.start:s.end]))
    ids: dict[str, set] = defaultdict(set)
    for g in case.spans:
        if g.eid:
            m = max(spans, key=lambda s: _overlap(g.start, g.end, s.start, s.end), default=None)
            if m and _overlap(g.start, g.end, m.start, m.end):
                ids[f"{g.type}#{g.eid}"].add(tag_of[(m.start, m.end)])
    tag_issues = [f"{k} split across {sorted(f'{a}_{b}' for a, b in v)}" for k, v in ids.items() if len(v) > 1]
    by_tag: dict[tuple, set] = defaultdict(set)
    for k, v in ids.items():
        for t in v:
            by_tag[t].add(k)
    tag_issues += [f"tag {t[0]}_{t[1]} merges {sorted(v)}" for t, v in by_tag.items() if len(v) > 1]

    passed = not leaks and not keepv
    perfect = passed and not over and not wrong and not tag_issues
    rep = CaseReport(case.id, passed, perfect, leaks, over, keepv, wrong, tag_issues, ms, case.tags, case.lang)
    return rep, spans, {"gold_mask": len(gold_mask)}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def evaluate(masker: Masker, cases: list[GoldCase], cfg: Config | None = None) -> dict:
    cfg = cfg or masker.cfg
    reports, per = [], defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tp_loose": 0})
    total_ms, total_chars = 0.0, 0
    for c in cases:
        rep, spans, _ = score_case(masker, c, cfg)
        reports.append(rep)
        total_ms += rep.ms
        total_chars += len(c.text)
        matched_pred = set()
        for g in c.spans:
            strict = next((i for i, s in enumerate(spans) if (s.start, s.end, s.type) == (g.start, g.end, g.type)), None)
            loose = next((i for i, s in enumerate(spans) if s.type == g.type and _overlap(g.start, g.end, s.start, s.end)
                          and _overlap(g.start, g.end, s.start, s.end) / (g.end - g.start) >= 0.5), None)
            if strict is not None:
                per[g.type]["tp"] += 1
                matched_pred.add(strict)
            else:
                per[g.type]["fn"] += 1
            if loose is not None:
                per[g.type]["tp_loose"] += 1
                matched_pred.add(loose)
        for i, s in enumerate(spans):
            if i not in matched_pred and cfg.action(s.type) == MASK and not any(
                    _overlap(s.start, s.end, g.start, g.end) for g in c.spans):
                per[s.type]["fp"] += 1
    types = {}
    tp = fp = fn = tpl = 0
    for t, d in sorted(per.items()):
        gold_n = d["tp"] + d["fn"]
        types[t] = {"gold": gold_n, "strict_recall": round(d["tp"] / gold_n, 3) if gold_n else None,
                    "loose_recall": round(d["tp_loose"] / gold_n, 3) if gold_n else None, "false_positives": d["fp"]}
        tp += d["tp"]; fp += d["fp"]; fn += d["fn"]; tpl += d["tp_loose"]
    gold_total = tp + fn
    n_leaks = sum(len(r.leaks) for r in reports)
    return {
        "client": cfg.client, "config_version": cfg.version,
        "detectors": [getattr(d, "name", type(d).__name__) for d in masker.detectors],
        "cases": len(reports),
        "passed": sum(r.passed for r in reports),
        "perfect": sum(r.perfect for r in reports),
        "gold_pii_spans": gold_total,
        "leaked_spans": n_leaks,
        "recall_loose": round(tpl / gold_total, 3) if gold_total else None,
        "recall_strict": round(tp / gold_total, 3) if gold_total else None,
        "over_mask_spans": sum(len(r.over_masks) for r in reports),
        "keep_violations": sum(len(r.keep_violations) for r in reports),
        "wrong_type": sum(len(r.wrong_type) for r in reports),
        "tag_issues": sum(len(r.tag_issues) for r in reports),
        "latency_ms_per_case": round(total_ms / max(1, len(reports)), 1),
        "chars_per_second": round(total_chars / (total_ms / 1000), 0) if total_ms else None,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024), 1),
        "per_type": types,
        "case_reports": [r.__dict__ for r in reports],
    }


def format_report(rep: dict, verbose: bool = True) -> str:
    L = []
    L.append(f"detectors: {', '.join(rep['detectors'])}")
    L.append(f"cases passed (no leak, no keep violation): {rep['passed']}/{rep['cases']}   perfect: {rep['perfect']}/{rep['cases']}")
    L.append(f"recall loose {rep['recall_loose']}  strict {rep['recall_strict']}   leaked spans {rep['leaked_spans']}/{rep['gold_pii_spans']}   "
             f"over-masks {rep['over_mask_spans']}   keep-violations {rep['keep_violations']}   wrong-type {rep['wrong_type']}   tag-issues {rep['tag_issues']}")
    L.append(f"speed {rep['latency_ms_per_case']} ms/case ({rep['chars_per_second']} chars/s)   peak RSS {rep['peak_rss_mb']} MB")
    if verbose:
        L.append("")
        L.append(f"{'type':14}{'gold':>5}{'recall(loose)':>15}{'recall(strict)':>16}{'FP':>5}")
        for t, d in rep["per_type"].items():
            L.append(f"{t:14}{d['gold']:>5}{str(d['loose_recall']):>15}{str(d['strict_recall']):>16}{d['false_positives']:>5}")
        L.append("")
        for r in rep["case_reports"]:
            flag = "PASS" if r["passed"] else "FAIL"
            if r["perfect"]:
                flag = "PERFECT"
            L.append(f"[{flag}] {r['id']}")
            for k, label in (("leaks", "leak"), ("keep_violations", "masked a keep-span"), ("over_masks", "over-mask"),
                             ("wrong_type", "wrong type"), ("tag_issues", "tag")):
                for x in r[k]:
                    L.append(f"    {label}: {x}")
    return "\n".join(L)
