"""Running retrieval configurations over a query set (Step 3 evaluation, reused in Step 8)."""
import csv
import time

import numpy as np

from ..retrieve.dense import encode
from .metrics import per_query, summarise


def query_vectors(retriever, queries, batch_size=32):
    if retriever.dense is None:
        return None
    texts = [retriever.query_prefix + q["query"] for q in queries]
    return encode(retriever.encoder, texts, batch_size)


def run_config(retriever, queries, config, qvecs=None, k=10):
    """Per-query metrics for one configuration: dict(method, company, period, collapse, k1, b)."""
    rows, times = [], []
    for n, q in enumerate(queries):
        out = retriever.search(q["query"], k=k, method=config.get("method", "hybrid"),
                               company=config.get("company", "hard"), period=config.get("period", "soft"),
                               collapse=config.get("collapse", True), sections=config.get("sections", True),
                               k1=config.get("k1"), b=config.get("b"),
                               qvec=None if qvecs is None else qvecs[n], with_text=False)
        times.append(out.ms)
        ranked = [r.chunk_id for r in out.results]
        row = per_query(ranked, q["relevant"])
        row.update(qid=q["qid"], top1=ranked[0] if ranked else "", n_relevant=len(q["relevant"]),
                   parsed=out.info.describe())
        rows.append(row)
    return rows, {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def encoder_latency(retriever, queries, n=20):
    if retriever.dense is None:
        return None
    t = []
    for q in queries[:n]:
        t0 = time.perf_counter()
        encode(retriever.encoder, [retriever.query_prefix + q["query"]])
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def evaluate(retriever, queries, configs, k=10, log=print):
    qvecs = query_vectors(retriever, queries) if any(c.get("method") in ("dense", "hybrid") for c in configs) else None
    results = {}
    for c in configs:
        if c.get("method") in ("dense", "hybrid") and retriever.dense is None:
            log(f"  skip {c['name']}: no dense index")
            continue
        rows, latency = run_config(c.get("retriever", retriever), queries, c, qvecs, k)
        results[c["name"]] = {"config": {kk: v for kk, v in c.items() if kk != "retriever"},
                              "summary": summarise(rows), "latency": latency, "rows": rows}
        s = results[c["name"]]["summary"]
        log(f"  {c['name']:<34} hit@1 {s['hit@1'][0]:.3f}  hit@10 {s['hit@10'][0]:.3f}  mrr@10 {s['mrr@10'][0]:.3f}  "
            f"ndcg@10 {s['ndcg@10'][0]:.3f}   {latency['median_ms']:.0f} ms")
    return results


def write_per_query(path, queries, results):
    """One row per query and configuration, for failure analysis."""
    by_qid = {q["qid"]: q for q in queries}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["qid", "query", "scope", "period", "config", "first_relevant_rank", "hit@10", "n_relevant",
                    "top1_chunk", "parsed_filters"])
        for name, res in results.items():
            for r in res["rows"]:
                q = by_qid[r["qid"]]
                w.writerow([r["qid"], q["query"], q.get("scope", ""), q.get("period", ""), name,
                            r["first_relevant_rank"] or "", r["hit@10"], r["n_relevant"], r["top1"], r["parsed"]])
