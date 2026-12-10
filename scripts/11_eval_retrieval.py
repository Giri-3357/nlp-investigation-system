"""Step 3 evaluation: baselines, the full system, ablations, on silver queries from XBRL facts.

  python scripts/11_eval_retrieval.py                  # methods, filters, collapse (a few minutes)
  python scripts/11_eval_retrieval.py --ablations      # + BM25 tokenisation ablations (rebuilds 4 indexes)
  python scripts/11_eval_retrieval.py --grid           # + BM25 k1/b sensitivity
  python scripts/11_eval_retrieval.py --no-dense       # BM25 only (before the embeddings are built)

Writes reports/results/retrieval_eval.json, retrieval_per_query.csv (for failure analysis)
and silver_queries.csv (the question set, for the report appendix).
"""
import argparse
import csv
import json

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.evaluate.metrics import paired_difference, summarise
from investigator.evaluate.retrieval import encoder_latency, evaluate, write_per_query
from investigator.evaluate.silver import generate
from investigator.ingest.store import Store
from investigator.retrieve.bm25 import BM25Index
from investigator.retrieve.load import open_retriever, retrieval_cfg
from investigator.retrieve.search import Retriever, index_texts
from investigator.retrieve.text import Tokenizer

RAW = {"company": "none", "period": "none", "collapse": False, "sections": False}
FULL = {"company": "hard", "period": "soft", "collapse": True, "sections": True}
CONFIGS = [
    {"name": "bm25 (raw)", "method": "bm25", **RAW},
    {"name": "dense (raw)", "method": "dense", **RAW},
    {"name": "hybrid (raw)", "method": "hybrid", **RAW},
    {"name": "hybrid +company", "method": "hybrid", **RAW, "company": "hard"},
    {"name": "hybrid +company +period(soft)", "method": "hybrid", **RAW, "company": "hard", "period": "soft"},
    {"name": "hybrid +company +period(hard)", "method": "hybrid", **RAW, "company": "hard", "period": "hard"},
    {"name": "hybrid FULL (+collapse, sections)", "method": "hybrid", **FULL},
    {"name": "bm25 FULL", "method": "bm25", **FULL},
    {"name": "dense FULL", "method": "dense", **FULL},
]
ABLATIONS = {   # BM25 index variants, each compared with "bm25 FULL"
    "bm25 FULL - period tokens": ({"periods": False}, True),
    "bm25 FULL - plural folding": ({"fold_plurals": False}, True),
    "bm25 FULL - stop words kept": ({"stopwords": False}, True),
    "bm25 FULL - no context header": ({}, False),
}


def print_table(results):
    print(f"\n{'configuration':<36} {'hit@1':<19} {'hit@10':<19} {'MRR@10':<19} {'nDCG@10':>7} {'ms':>5}")
    for name, r in results.items():
        s = r["summary"]
        cell = lambda m: f"{s[m][0]:.3f} [{s[m][1]:.2f}, {s[m][2]:.2f}]"
        print(f"{name:<36} {cell('hit@1'):<19} {cell('hit@10'):<19} {cell('mrr@10'):<19} {s['ndcg@10'][0]:>7.3f} "
              f"{r['latency']['median_ms']:>5.0f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--n-annual", type=int, default=150)
    ap.add_argument("--n-quarter", type=int, default=100)
    ap.add_argument("--n-instant", type=int, default=50)
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--no-dense", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    retriever, notes = open_retriever(cfg, store, dense=not args.no_dense)
    for n in notes:
        print(f"[note] {n}")
    queries = generate(store, args.n_annual, args.n_quarter, args.n_instant)
    results_dir = cfg["root"] / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "silver_queries.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["qid", "query", "ticker", "scope", "period", "xbrl_tag", "value", "value_formats", "n_relevant"])
        for q in queries:
            w.writerow([q["qid"], q["query"], q["ticker"], q["scope"], q["period"], q["tag"], q["value"],
                        " ".join(q["value_keys"]), len(q["relevant"])])

    configs = CONFIGS
    if retriever.dense is None:
        configs = [c for c in CONFIGS if c["method"] == "bm25"]
        print("[note] BM25 configurations only (no dense index)")
    print(f"\n== Evaluating {len(queries)} queries (95% bootstrap intervals in brackets)")
    results = evaluate(retriever, queries, configs)

    if args.ablations:
        print("\n== BM25 ablations (each rebuilds an index in memory, about a minute each)")
        ids, texts_h = index_texts(store, with_header=True)
        _, texts_b = index_texts(store, with_header=False)
        for name, (tok_args, header) in ABLATIONS.items():
            idx = BM25Index(Tokenizer(**tok_args)).build(ids, texts_h if header else texts_b)
            variant = Retriever(store, retriever.meta, idx, cfg=retrieval_cfg(cfg))
            results.update(evaluate(retriever, queries, [{"name": name, "method": "bm25", **FULL,
                                                          "retriever": variant}]))

    if args.grid:
        print("\n== BM25 k1/b sensitivity (MRR@10, bm25 FULL)")
        grid = {}
        for k1 in (0.6, 0.9, 1.2, 1.5, 2.0):
            row = []
            for b in (0.3, 0.5, 0.75, 0.9):
                res = evaluate(retriever, queries, [{"name": f"k1={k1} b={b}", "method": "bm25", **FULL,
                                                     "k1": k1, "b": b}], log=lambda *_: None)
                grid[f"k1={k1},b={b}"] = res[f"k1={k1} b={b}"]["summary"]["mrr@10"][0]
                row.append(grid[f"k1={k1},b={b}"])
            print(f"  k1={k1:<4}" + "".join(f"  b={b}: {v:.3f}" for b, v in zip((0.3, 0.5, 0.75, 0.9), row)))
    else:
        grid = None

    print_table(results)

    paired = {}
    pairs = [("bm25 (raw)", "bm25 FULL"), ("hybrid (raw)", "hybrid FULL (+collapse, sections)"), ("bm25 FULL", "hybrid FULL (+collapse, sections)"),
             ("dense FULL", "hybrid FULL (+collapse, sections)"), ("bm25 (raw)", "dense (raw)"),
             ("hybrid +company +period(soft)", "hybrid +company +period(hard)")]
    print("\n== Paired differences in MRR@10 (B - A, 95% CI; an interval excluding 0 is a real difference)")
    for a, b in pairs:
        if a in results and b in results:
            d = paired_difference(results[a]["rows"], results[b]["rows"])
            paired[f"{b} vs {a}"] = d
            print(f"  {b:<36} vs {a:<32} {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")

    full = "hybrid FULL (+collapse, sections)" if "hybrid FULL (+collapse, sections)" in results else "bm25 FULL"
    print(f"\n== {full} by question type")
    by_scope = {}
    for scope in ("annual", "quarter", "instant"):
        rows = [r for r, q in zip(results[full]["rows"], queries) if q["scope"] == scope]
        if rows:
            s = summarise(rows)
            by_scope[scope] = s
            print(f"  {scope:<8} n={len(rows):<4} hit@10 {s['hit@10'][0]:.3f}  MRR@10 {s['mrr@10'][0]:.3f}")

    enc_ms = encoder_latency(retriever, queries)
    if enc_ms:
        print(f"\nQuery embedding takes {enc_ms:.0f} ms per query on this machine (add it to dense/hybrid latency).")

    write_per_query(results_dir / "retrieval_per_query.csv", queries, results)
    summary = {name: {k: v for k, v in r.items() if k != "rows"} for name, r in results.items()}
    (results_dir / "retrieval_eval.json").write_text(json.dumps(
        {"n_queries": len(queries), "configs": summary, "paired_mrr10": paired, "by_scope": by_scope,
         "bm25_grid_mrr10": grid, "query_encoder_ms": enc_ms, "notes": notes}, indent=2), encoding="utf-8")
    store.close()
    print(f"\nSaved: {results_dir / 'retrieval_eval.json'}, retrieval_per_query.csv, silver_queries.csv")


if __name__ == "__main__":
    main()
