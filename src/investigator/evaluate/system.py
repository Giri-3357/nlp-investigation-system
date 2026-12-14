"""End-to-end evaluation of the question-answering system on the gold questions (Step 8)."""
import csv
from collections import defaultdict

import numpy as np

from .gold import evidence_hit, resolve, route_correct, score
from .metrics import bootstrap_ci

CONFIGS = [   # name, engine options; one change at a time from the full system
    ("B1 baseline: BM25 + QA", {"router": False, "multistep": False, "structured": False, "graph": False,
                                "rerank": False, "selfcheck": False, "generate": False, "method": "bm25"}),
    ("B2 hybrid + reranker + QA", {"router": False, "multistep": False, "structured": False, "graph": False,
                                   "selfcheck": False, "generate": False, "rerank": True}),
    ("FULL (extractive)", {"generate": False}),
    ("FULL - router", {"generate": False, "router": False}),
    ("FULL - multi-step", {"generate": False, "multistep": False}),
    ("FULL - XBRL look-up", {"generate": False, "structured": False}),
    ("FULL - graph", {"generate": False, "graph": False}),
    ("FULL + reranker", {"generate": False, "rerank": True}),
    ("FULL - self-check", {"generate": False, "selfcheck": False}),
    ("FULL + generation (LLM)", {"generate": True}),
]
DEFAULTS = {"router": True, "multistep": True, "structured": True, "graph": True, "selfcheck": True, "rerank": False,
            "generate": False, "method": "hybrid", "k": 6}


def run(engine, gold, factbook, store, configs, log=print):
    expected = {g["qid"]: resolve(g["answer_spec"], factbook, store) for g in gold}
    unavailable = [q for q, e in expected.items() if not e.available]
    if unavailable:
        log(f"  {len(unavailable)} question(s) skipped, expected answer not available: {', '.join(unavailable)}")
    gold = [g for g in gold if expected[g["qid"]].available]
    results = {}
    base = dict(engine.opt)   # the engine's own settings (e.g. nli_context) stay unless a configuration changes them
    for name, opts in configs:
        engine.opt = {**base, **DEFAULTS, **opts}
        if opts.get("generate") and engine.llm is None:
            log(f"  skip {name}: no generator model")
            continue
        rows = []
        for g in gold:
            exp = expected[g["qid"]]
            a = engine.ask(g["question"])
            correct, reason = score(a, exp)
            rows.append({"qid": g["qid"], "type": g["type"], "question": g["question"], "correct": correct,
                         "reason": reason, "abstained": a.abstained, "verdict": a.verdict,
                         "support_rate": a.support_rate, "confidence": a.confidence, "seconds": a.seconds,
                         "evidence_hit": evidence_hit(a, exp), "route_ok": route_correct(g["type"], a.plan.type),
                         "routed_as": a.plan.type, "mode": a.mode, "answer": a.text, "steps": " | ".join(a.steps)})
        results[name] = {"options": engine.opt, "summary": summarise(rows), "rows": rows}
        s = results[name]["summary"]
        log(f"  {name:<30} accuracy {s['accuracy'][0]:.3f} [{s['accuracy'][1]:.2f}, {s['accuracy'][2]:.2f}]  "
            f"faithful {s['faithfulness']:.2f}  abstain P/R {s['abstain_precision']:.2f}/{s['abstain_recall']:.2f}  "
            f"{s['median_seconds']:.2f} s/question")
    engine.opt = {**base, **DEFAULTS}
    return results


def summarise(rows):
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r["correct"])
    answered = [r for r in rows if not r["abstained"]]
    should = [r for r in rows if r["type"] == "unanswerable"]
    abstained = [r for r in rows if r["abstained"]]
    ev = [r["evidence_hit"] for r in rows if r["evidence_hit"] is not None]
    routes = [r["route_ok"] for r in rows if r["route_ok"] is not None]
    conf = [(r["confidence"], r["correct"]) for r in answered]
    hi = [c for p, c in conf if p >= 0.6]
    lo = [c for p, c in conf if p < 0.6]
    return {"n": len(rows), "accuracy": bootstrap_ci([r["correct"] for r in rows]),
            "by_type": {t: float(np.mean(v)) for t, v in sorted(by_type.items())},
            "answered": len(answered),
            "faithfulness": float(np.mean([r["support_rate"] for r in answered])) if answered else 0.0,
            "abstain_precision": sum(1 for r in abstained if r["type"] == "unanswerable") / len(abstained) if abstained else 0.0,
            "abstain_recall": sum(1 for r in should if r["abstained"]) / len(should) if should else 0.0,
            "evidence_recall": float(np.mean(ev)) if ev else None,
            "router_accuracy": float(np.mean(routes)) if routes else None,
            "accuracy_when_confident": float(np.mean(hi)) if hi else None,
            "accuracy_when_unsure": float(np.mean(lo)) if lo else None,
            "median_seconds": float(np.median([r["seconds"] for r in rows])),
            "p95_seconds": float(np.percentile([r["seconds"] for r in rows], 95))}


def write_rows(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["config", "qid", "type", "question", "correct", "reason", "abstained", "verdict", "support_rate",
            "confidence", "evidence_hit", "routed_as", "route_ok", "mode", "seconds", "answer", "steps"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for name, res in results.items():
            for r in res["rows"]:
                w.writerow([name] + [r.get(c, "") for c in cols[1:]])
