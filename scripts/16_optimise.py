"""Step 7 (requirement G): resource use and optimisations, measured.

  python scripts/16_optimise.py           # about 5-10 minutes
  python scripts/16_optimise.py --quick

Measures: index sizes; memory of each model; latency of each stage; vector compression
(float16, int8, binary + rescoring) against exact search; reranker candidate pool size;
dynamic int8 quantisation of the reranker; and adaptive compute (questions answered from
structured data skip the expensive models). Writes reports/results/optimisation.json.
"""
import argparse
import copy
import json
import os
import time

import numpy as np

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.evaluate.metrics import per_query
from investigator.evaluate.silver import generate
from investigator.ingest.store import Store
from investigator.retrieve.bm25 import top_k
from investigator.retrieve.dense import encode
from investigator.retrieve.load import bm25_path, open_retriever, retrieval_cfg


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except ImportError:
        return None


def timed(fn, n=1):
    t0 = time.perf_counter()
    for _ in range(n):
        out = fn()
    return out, (time.perf_counter() - t0) * 1000 / n


def vector_precision(retriever, queries, qvecs):
    """Exact float32 search versus compressed vectors (same company filter, dense only)."""
    m32 = retriever.dense.matrix
    present = retriever.dense.present
    scale = np.abs(m32).max(axis=0) / 127 + 1e-12
    m8 = np.round(m32 / scale).astype(np.int8)
    bits = np.packbits(m32 > 0, axis=1)
    variants = {"float32 (exact)": m32.nbytes, "float16": m32.astype(np.float16).nbytes, "int8 (per-dimension scale)": m8.nbytes,
                "binary + float rescoring of top 100": bits.nbytes}
    out = {k: {"memory_mb": v / 1e6, "overlap@10": [], "hit@10": [], "ms": []} for k, v in variants.items()}
    m16 = m32.astype(np.float16)
    for q, v in zip(queries, qvecs):
        mask = present & retriever.meta.company_mask([q["ticker"]])
        exact, ms = timed(lambda: top_k(m32 @ v, 10, mask))
        results = {"float32 (exact)": (exact, ms)}
        results["float16"] = timed(lambda: top_k((m16 @ v.astype(np.float16)).astype(np.float32), 10, mask))
        results["int8 (per-dimension scale)"] = timed(lambda: top_k(m8.astype(np.float32) @ (v * scale), 10, mask))

        def binary():
            qb = np.packbits(v > 0)
            ham = np.unpackbits(np.bitwise_xor(bits, qb), axis=1).sum(axis=1)
            cand = top_k(-ham.astype(np.float32), 100, mask)
            return cand[np.argsort(-(m32[cand] @ v))][:10]
        results["binary + float rescoring of top 100"] = timed(binary)
        ex = set(exact.tolist())
        for name, (idx, t) in results.items():
            ids = [retriever.meta.ids[i] for i in idx]
            out[name]["overlap@10"].append(len(ex & set(idx.tolist())) / 10)
            out[name]["hit@10"].append(per_query(ids, q["relevant"])["hit@10"])
            out[name]["ms"].append(t)
    return {k: {"memory_mb": round(v["memory_mb"], 1), "overlap@10": float(np.mean(v["overlap@10"])),
                "hit@10": float(np.mean(v["hit@10"])), "ms": float(np.median(v["ms"]))} for k, v in out.items()}


def rerank_pool(retriever, reranker, queries, qvecs, pools=(10, 20, 50)):
    out = {}
    base = []
    for q, v in zip(queries, qvecs):
        r = retriever.search(q["query"], k=10, qvec=v, with_text=False)
        base.append(per_query([x.chunk_id for x in r.results], q["relevant"]))
    out["no reranker"] = {"hit@1": float(np.mean([b["hit@1"] for b in base])),
                          "mrr@10": float(np.mean([b["mrr@10"] for b in base])), "ms": 0.0}
    for pool in pools:
        rows, times = [], []
        for q, v in zip(queries, qvecs):
            r = retriever.search(q["query"], k=pool, qvec=v)
            texts = [x.header + "\n" + x.body[:1500] for x in r.results]
            s, ms = timed(lambda: reranker.scores(q["query"], texts))
            order = [r.results[i].chunk_id for i in np.argsort(-s)][:10]
            rows.append(per_query(order, q["relevant"]))
            times.append(ms)
        out[f"rerank top {pool}"] = {"hit@1": float(np.mean([x["hit@1"] for x in rows])),
                                     "mrr@10": float(np.mean([x["mrr@10"] for x in rows])),
                                     "ms": float(np.median(times))}
    return out


def quantised_reranker(reranker, retriever, queries, qvecs):
    import torch
    q8 = copy.copy(reranker)
    import warnings
    with warnings.catch_warnings():          # torch.ao.quantization is deprecated in favour of torchao, still works
        warnings.simplefilter("ignore")
        q8.model = torch.ao.quantization.quantize_dynamic(copy.deepcopy(reranker.model), {torch.nn.Linear},
                                                          dtype=torch.qint8)
    t32, t8, same_top, corr = [], [], [], []
    for q, v in zip(queries, qvecs):
        r = retriever.search(q["query"], k=20, qvec=v)
        texts = [x.header + "\n" + x.body[:1500] for x in r.results]
        if len(texts) < 2:
            continue
        a, ta = timed(lambda: reranker.scores(q["query"], texts))
        b, tb = timed(lambda: q8.scores(q["query"], texts))
        t32.append(ta)
        t8.append(tb)
        same_top.append(int(np.argmax(a) == np.argmax(b)))
        ra, rb = np.argsort(np.argsort(-a)), np.argsort(np.argsort(-b))
        corr.append(float(np.corrcoef(ra, rb)[0, 1]))
    size = lambda m: sum(p.numel() * p.element_size() for p in m.state_dict().values() if hasattr(p, "numel"))
    return {"fp32_ms_per_20_passages": float(np.median(t32)), "int8_ms_per_20_passages": float(np.median(t8)),
            "speed_up": float(np.median(t32) / max(np.median(t8), 1e-9)), "same_top1": float(np.mean(same_top)),
            "rank_correlation": float(np.mean(corr)), "fp32_mb": size(reranker.model) / 1e6}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    res = {}
    mem0 = rss_mb()
    retriever, notes = open_retriever(cfg, store, log=lambda *_: None)
    for n in notes:
        print(f"[note] {n}")
    rc = retrieval_cfg(cfg)
    emb = store.query("SELECT COUNT(*) AS n, SUM(LENGTH(vec)) AS b FROM embeddings WHERE model = ?", (rc["embedding_model"],))[0]
    res["sizes_mb"] = {"database": cfg["paths"]["database"].stat().st_size / 1e6,
                       "bm25_index_file": bm25_path(cfg).stat().st_size / 1e6 if bm25_path(cfg).exists() else None,
                       "bm25_in_memory": retriever.bm25.size_mb(), "embeddings_in_db": (emb["b"] or 0) / 1e6}
    res["memory_mb"] = {"python + indexes + embedding model": (rss_mb() - mem0) if mem0 else None}
    print("== Sizes (MB): " + ", ".join(f"{k} {v:.0f}" for k, v in res["sizes_mb"].items() if v is not None))

    n = 40 if args.quick else 100
    queries = generate(store, n_annual=n // 2, n_quarter=n // 2, n_instant=0, log=lambda *_: None)
    print(f"\n== Stage latency (median over {len(queries)} questions)")
    lat = {}
    lat["bm25 search"] = float(np.median([timed(lambda: retriever.search(q["query"], method="bm25", with_text=False))[1]
                                          for q in queries[:30]]))
    if retriever.dense is not None:
        _, enc_ms = timed(lambda: encode(retriever.encoder, [retriever.query_prefix + queries[0]["query"]]), 5)
        lat["query embedding"] = enc_ms
        qvecs = encode(retriever.encoder, [retriever.query_prefix + q["query"] for q in queries])
        lat["dense search"] = float(np.median([timed(lambda: retriever.search(q["query"], method="dense", qvec=v,
                                                                               with_text=False))[1]
                                               for q, v in zip(queries[:30], qvecs)]))
        lat["hybrid search"] = float(np.median([timed(lambda: retriever.search(q["query"], qvec=v, with_text=False))[1]
                                                for q, v in zip(queries[:30], qvecs)]))
    from investigator.models.load import load_models
    before = rss_mb()
    m = load_models(cfg, generator=not args.quick, log=lambda *_: None)
    res["memory_mb"]["transformer models"] = (rss_mb() - before) if before else None
    sample = [q["query"] for q in queries[:10]]
    passages = [x.header + "\n" + x.body for x in retriever.search(sample[0], k=20).results]
    if m["reranker"]:
        lat["rerank 20 passages"] = timed(lambda: m["reranker"].scores(sample[0], passages), 3)[1]
    if m["qa"]:
        lat["extractive QA, 4 passages"] = timed(lambda: m["qa"].answer(sample[0], [p for p in passages[:4]]), 3)[1]
    if m["nli"]:
        lat["NLI self-check, 6 pairs"] = timed(lambda: m["nli"].probabilities([(p[:2000], sample[0]) for p in passages[:6]]), 3)[1]
    if m["generator"]:
        lat["LLM answer (220 tokens max)"] = timed(lambda: m["generator"].generate("Answer briefly.", passages[0][:1500] +
                                                                                     "\nQuestion: " + sample[0]))[1]
    res["latency_ms"] = lat
    for k, v in lat.items():
        print(f"  {k:<32} {v:>9.1f} ms")

    if retriever.dense is not None:
        print("\n== Vector compression (dense search, same company filter)")
        res["vectors"] = vector_precision(retriever, queries, qvecs)
        for k, v in res["vectors"].items():
            print(f"  {k:<38} {v['memory_mb']:>7.1f} MB  overlap@10 {v['overlap@10']:.3f}  hit@10 {v['hit@10']:.3f}  "
                  f"{v['ms']:.1f} ms")
        if m["reranker"]:
            print("\n== Reranker candidate pool (hybrid FULL, silver questions)")
            res["rerank_pool"] = rerank_pool(retriever, m["reranker"], queries[:40 if args.quick else 60], qvecs)
            for k, v in res["rerank_pool"].items():
                print(f"  {k:<16} hit@1 {v['hit@1']:.3f}  MRR@10 {v['mrr@10']:.3f}  {v['ms']:.0f} ms")
            try:
                print("\n== Dynamic int8 quantisation of the reranker")
                res["quantised_reranker"] = quantised_reranker(m["reranker"], retriever, queries[:30], qvecs)
                q = res["quantised_reranker"]
                print(f"  fp32 {q['fp32_ms_per_20_passages']:.0f} ms, int8 {q['int8_ms_per_20_passages']:.0f} ms "
                      f"(x{q['speed_up']:.2f}); same top-1 {q['same_top1']:.0%}; rank correlation {q['rank_correlation']:.3f}")
            except Exception as e:
                print(f"  skipped: {type(e).__name__}: {e}")

    per_q = cfg["root"] / "reports" / "results" / "system_per_query.csv"
    if per_q.exists():
        import csv
        rows = [r for r in csv.DictReader(open(per_q, encoding="utf-8-sig")) if r["config"] == "FULL (extractive)"]
        groups = {}
        for r in rows:
            key = "structured/graph path" if ("XBRL" in r["steps"] or "graph" in r["steps"]) else "search + models path"
            groups.setdefault(key, []).append(float(r["seconds"]))
        res["adaptive_compute"] = {k: {"questions": len(v), "median_seconds": float(np.median(v))} for k, v in groups.items()}
        print("\n== Adaptive compute (full system): " + "; ".join(
            f"{k}: {v['questions']} questions, median {v['median_seconds']:.2f} s" for k, v in res["adaptive_compute"].items()))
    out = cfg["root"] / "reports" / "results" / "optimisation.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    store.close()
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
