"""Step 7b (requirement G): the remaining design choices, measured.

  python scripts/18_experiments.py             # about 30-40 minutes on a laptop CPU
  python scripts/18_experiments.py --quick     # about 10-15 minutes, fewer questions
  python scripts/18_experiments.py --only chunks,embeddings     # a subset: chunks, embeddings, context, models

  1. Chunk size       BM25 over the same filings cut into units of 0.5x, 1x, 2x and 4x the stored size,
                      compared at a fixed reading budget (bigger units contain more, but cost more to read)
  2. Embedding model  bge-small (used) against all-MiniLM-L6-v2 and a static embedding model, ranking the same
                      candidate pools (the relevant chunks plus BM25's top 35), so the corpus is not re-embedded
  3. Context length   extractive QA reading 1, 2, 4 or 8 passages; the generator given 1, 3 or 6 passages
  4. Model size       cross-encoder rerankers with 2, 6 and 12 layers (same training data), quality against time
                      (NLI model sizes are compared in scripts/19_eval_selfcheck.py)

Questions are silver questions generated from XBRL facts (never the gold questions).
Writes reports/results/experiments.json.
"""
import argparse
import json
import time

import numpy as np

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.evaluate.experiments import chunk_variant, found_within_budget, words, words_to_answer
from investigator.evaluate.metrics import per_query, summarise
from investigator.evaluate.silver import generate, number_keys
from investigator.ingest.store import Store
from investigator.models import model_cfg
from investigator.models.pairs import Reranker, try_load
from investigator.retrieve.bm25 import BM25Index, top_k
from investigator.retrieve.dense import encode
from investigator.retrieve.load import open_retriever, retrieval_cfg

EMBEDDING_MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/static-retrieval-mrl-en-v1"]
RERANKERS = ["cross-encoder/ms-marco-TinyBERT-L2-v2", "cross-encoder/ms-marco-MiniLM-L6-v2",
             "cross-encoder/ms-marco-MiniLM-L12-v2"]
BUDGETS = (500, 1000, 2000)


def ms_since(t0):
    return (time.perf_counter() - t0) * 1000


def n_params(model):
    try:
        return int(sum(p.numel() for p in model.parameters()))
    except Exception:
        return None


def short(r):
    return {k: [round(x, 4) for x in v] for k, v in r.items()}


# ----------------------------------------------------------------------------- 1. chunk size
def chunk_sizes(store, queries, log=print):
    rows = store.query("SELECT c.doc_id, c.seq, c.section, c.kind, c.body, d.ticker FROM chunks c "
                       "JOIN documents d ON d.doc_id = c.doc_id WHERE c.doc_id NOT LIKE '%companyfacts%' "
                       "ORDER BY c.doc_id, c.seq")
    rows = [dict(r, ticker=r["ticker"] or "", body=r["body"] or "", section=r["section"] or "", kind=r["kind"] or "text")
            for r in rows]
    out = {}
    for factor in (0.5, 1, 2, 4):
        units = chunk_variant(rows, factor)
        tickers = np.array([t for t, _ in units], dtype=object)
        texts = [x for _, x in units]
        lengths = [words(x) for x in texts]
        index = {}
        for i, (t, x) in enumerate(units):
            for key in number_keys(x):
                index.setdefault((t, key), set()).add(i)
        t0 = time.perf_counter()
        bm = BM25Index().build(list(range(len(texts))), texts)
        build_s = (time.perf_counter() - t0)
        rows_q, budgets, to_answer, lat = [], {b: [] for b in BUDGETS}, [], []
        for q in queries:
            relevant = set().union(*(index.get((q["ticker"], k), set()) for k in q["value_keys"]))
            if not relevant:
                continue
            t1 = time.perf_counter()
            s = bm.scores(q["query"])
            ranked = list(top_k(s, 50, (tickers == q["ticker"]) & (s > 0)))
            lat.append(ms_since(t1))
            rows_q.append(per_query(ranked[:10], relevant))
            for b in BUDGETS:
                budgets[b].append(found_within_budget(ranked, relevant, lengths, b))
            to_answer.append(words_to_answer(ranked, relevant, lengths))
        name = f"{factor:g}x stored size"
        found = [w for w in to_answer if w is not None]
        out[name] = {"units": len(units), "mean_words": float(np.mean(lengths)), "questions": len(rows_q),
                     "build_seconds": build_s, "index_mb": bm.size_mb(), "median_ms": float(np.median(lat)) if lat else None,
                     **short(summarise(rows_q, ("hit@1", "hit@10", "mrr@10"))),
                     **{f"found within {b} words": float(np.mean(budgets[b])) for b in BUDGETS},
                     "median words read to the answer": float(np.median(found)) if found else None}
        r = out[name]
        log(f"  {name:<18} {r['units']:>7} units, {r['mean_words']:>5.0f} words each | hit@1 {r['hit@1'][0]:.3f} "
            f"hit@10 {r['hit@10'][0]:.3f} MRR {r['mrr@10'][0]:.3f} | found within 1000 words "
            f"{r['found within 1000 words']:.3f} | build {build_s:.0f} s, {r['index_mb']:.0f} MB")
    return out


# ----------------------------------------------------------------------------- 2. embedding model
def embedding_models(cfg, store, retriever, queries, models, log=print):
    from investigator.retrieve.dense import load_encoder
    current = retrieval_cfg(cfg)["embedding_model"]
    pos = retriever.position
    pools, all_ids = [], set()
    for q in queries:
        rel = sorted(c for c in q["relevant"] if c in pos and retriever.dense.present[pos[c]])[:5]
        if not rel:
            continue
        neg = [r.chunk_id for r in retriever.search(q["query"], k=35, method="bm25", company="hard", period="off",
                                                     collapse=False, with_text=False).results]
        ids = list(dict.fromkeys(rel + neg))
        pools.append((q, ids, set(rel)))
        all_ids.update(ids)
    all_ids = sorted(all_ids)
    texts = {}
    for i in range(0, len(all_ids), 500):
        part = all_ids[i:i + 500]
        for r in store.query(f"SELECT chunk_id, header, body FROM chunks WHERE chunk_id IN ({','.join('?' * len(part))})",
                             tuple(part)):
            texts[r["chunk_id"]] = r["header"] + "\n" + r["body"]
    n_corpus = store.query("SELECT COUNT(*) AS n FROM chunks")[0]["n"]
    log(f"  {len(pools)} questions, {len(all_ids)} distinct chunks in their candidate pools")
    out = {}

    def evaluate(name, vec_of, qvecs, rate, dim, params, note):
        rows = []
        for (q, ids, rel), qv in zip(pools, qvecs):
            m = np.stack([vec_of(c) for c in ids])
            order = [ids[i] for i in np.argsort(-(m @ qv), kind="stable")]
            rows.append(per_query(order[:10], rel))
        out[name] = {**short(summarise(rows, ("hit@1", "hit@10", "mrr@10"))), "chunks_per_second": rate,
                     "dimensions": dim, "parameters": params, "note": note,
                     "hours to embed the corpus": n_corpus / rate / 3600 if rate else None,
                     "vector MB for the corpus (float16)": n_corpus * dim * 2 / 1e6}
        r = out[name]
        log(f"  {name:<48} hit@1 {r['hit@1'][0]:.3f} MRR {r['mrr@10'][0]:.3f} | {rate:>7.1f} chunks/s, "
            f"{dim} dims, {r['hours to embed the corpus']:.2f} h for the corpus")

    # the model in use: stored vectors; speed measured on a sample of the same texts
    sample = [texts[c] for c in all_ids[:64]]
    t0 = time.perf_counter()
    encode(retriever.encoder, sample)
    rate = len(sample) / (time.perf_counter() - t0)
    qv = encode(retriever.encoder, [retriever.query_prefix + q["query"] for q, _, _ in pools])
    matrix = retriever.dense.matrix
    evaluate(f"{current} (in use)", lambda c: matrix[pos[c]], qv, rate, matrix.shape[1],
             n_params(retriever.encoder), "stored vectors; query instruction prefix")
    for name in models:
        try:                      # one model that fails to download or run must not stop the others
            enc = load_encoder(name)
            t0 = time.perf_counter()
            vecs = encode(enc, [texts[c] for c in all_ids])
            rate = len(all_ids) / (time.perf_counter() - t0)
            lookup = {c: v for c, v in zip(all_ids, vecs)}
            qv = encode(enc, [q["query"] for q, _, _ in pools])
            evaluate(name, lambda c: lookup[c], qv, rate, vecs.shape[1], n_params(enc), "embedded here, no prefix")
        except Exception as e:
            log(f"  {name}: skipped ({type(e).__name__}: {str(e)[:120]})")
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return {"pools": {"questions": len(pools), "distinct_chunks": len(all_ids),
                      "candidates": "relevant chunks (up to 5) + BM25 top 35, same company"}, "models": out}


# ----------------------------------------------------------------------------- 3. context length
def context_length(retriever, qa, generator, queries, n_gen, log=print):
    out = {"qa": {}, "generator": {}}
    evidence = []
    for q in queries:
        res = retriever.search(q["query"], k=8)
        evidence.append((q, [r.header + "\n" + r.body for r in res.results], [r.chunk_id in q["relevant"] for r in res.results]))
    if qa is not None:
        for n in (1, 2, 4, 8):
            correct, recall, lat = [], [], []
            for q, passages, rel in evidence:
                t0 = time.perf_counter()
                spans = qa.answer(q["query"], passages[:n])
                lat.append(ms_since(t0))
                best = max(spans, key=lambda s: s.score) if spans else None
                correct.append(1.0 if best and number_keys(best.text) & set(q["value_keys"]) else 0.0)
                recall.append(1.0 if any(rel[:n]) else 0.0)
            out["qa"][f"{n} passages"] = {"answer correct": float(np.mean(correct)), "evidence in context": float(np.mean(recall)),
                                          "median_ms": float(np.median(lat)), "questions": len(correct)}
            log(f"  QA, {n} passage(s): correct {np.mean(correct):.3f}, figure in the context {np.mean(recall):.3f}, "
                f"{np.median(lat):.0f} ms")
    if generator is not None and n_gen:
        system = ("Answer the question using only the numbered evidence. Cite every sentence like [1]. "
                  "If the evidence does not answer it, reply INSUFFICIENT EVIDENCE.")
        for n in (1, 3, 6):
            correct, secs, tokens = [], [], []
            for q, passages, _ in evidence[:n_gen]:
                user = "\n\n".join(f"[{i + 1}] {p[:1200]}" for i, p in enumerate(passages[:n])) + f"\n\nQuestion: {q['query']}"
                tokens.append(len(generator.tokenizer(user)["input_ids"]))
                t0 = time.perf_counter()
                text = generator.generate(system, user)
                secs.append(time.perf_counter() - t0)
                correct.append(1.0 if number_keys(text) & set(q["value_keys"]) else 0.0)
            out["generator"][f"{n} passages"] = {"answer correct": float(np.mean(correct)),
                                                 "prompt tokens": float(np.mean(tokens)),
                                                 "median_seconds": float(np.median(secs)), "questions": len(correct)}
            log(f"  generator, {n} passage(s): correct {np.mean(correct):.3f}, {np.mean(tokens):.0f} prompt tokens, "
                f"{np.median(secs):.1f} s")
    return out


# ----------------------------------------------------------------------------- 4. model size
def model_sizes(retriever, queries, names, log=print):
    cands = []
    for q in queries:
        res = retriever.search(q["query"], k=20)
        cands.append((q, [r.chunk_id for r in res.results], [r.header + "\n" + r.body[:1500] for r in res.results]))
    base = [per_query(ids[:10], q["relevant"]) for q, ids, _ in cands]
    out = {"no reranker (hybrid order)": {**short(summarise(base, ("hit@1", "mrr@10"))), "median_ms": 0.0,
                                          "parameters": 0}}
    log(f"  {'no reranker (hybrid order)':<42} hit@1 {out['no reranker (hybrid order)']['hit@1'][0]:.3f}")
    for name in names:
        model = try_load(Reranker, name, log=log)
        if model is None:
            out[name] = {"error": "could not be loaded"}
            continue
        rows, lat = [], []
        try:
            for q, ids, texts in cands:
                t0 = time.perf_counter()
                s = model.scores(q["query"], texts) if texts else np.array([])
                lat.append(ms_since(t0))
                order = [ids[i] for i in np.argsort(-s, kind="stable")]
                rows.append(per_query(order[:10], q["relevant"]))
        except Exception as e:
            log(f"  {name}: skipped ({type(e).__name__}: {str(e)[:120]})")
            out[name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        out[name] = {**short(summarise(rows, ("hit@1", "mrr@10"))), "median_ms": float(np.median(lat)),
                     "parameters": n_params(model.model)}
        r = out[name]
        log(f"  {name:<42} hit@1 {r['hit@1'][0]:.3f} MRR {r['mrr@10'][0]:.3f} | {r['median_ms']:.0f} ms per question, "
            f"{(r['parameters'] or 0) / 1e6:.1f}M parameters")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="chunks,embeddings,context,models")
    ap.add_argument("--embedding-models", default=",".join(EMBEDDING_MODELS))
    ap.add_argument("--rerankers", default=",".join(RERANKERS))
    ap.add_argument("--no-llm", action="store_true", help="skip the generator part of the context-length test")
    args = ap.parse_args()
    only = set(args.only.split(","))
    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    results_dir = cfg["root"] / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "experiments.json"
    res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    t_start = time.perf_counter()

    n = 100 if args.quick else 200
    queries = generate(store, n_annual=n // 2, n_quarter=n // 2, n_instant=0, log=lambda *_: None)
    print(f"{len(queries)} silver questions (generated from XBRL; not the gold questions)")
    retriever, notes = open_retriever(cfg, store, log=lambda *_: None)
    for note in notes:
        print(f"[note] {note}")

    def save():
        res["seconds"] = time.perf_counter() - t_start
        out_path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")

    if "chunks" in only:
        print("\n== 1. Chunk size (BM25, company filter)")
        res["chunk_size"] = chunk_sizes(store, queries)
        save()
    if "embeddings" in only and retriever.dense is not None:
        print("\n== 2. Embedding model (same candidate pools)")
        models = [m for m in args.embedding_models.split(",") if m]
        res["embedding_model"] = embedding_models(cfg, store, retriever, queries[:50 if args.quick else 100], models)
        save()
    if "context" in only:
        print("\n== 3. Context length")
        from investigator.models.llm import Generator
        from investigator.models.qa import ExtractiveQA
        names = model_cfg(cfg)
        qa = try_load(ExtractiveQA, names["qa"])
        gen = None if args.no_llm else try_load(Generator, names["generator"])
        res["context_length"] = context_length(retriever, qa, gen, queries[:20 if args.quick else 40],
                                               n_gen=3 if args.quick else 5)
        save()
    if "models" in only:
        print("\n== 4. Model size (rerankers of one family)")
        names = [m for m in args.rerankers.split(",") if m]
        res["model_size"] = model_sizes(retriever, queries[:20 if args.quick else 40], names)
        save()
    store.close()
    print(f"\nSaved: {out_path}  ({(time.perf_counter() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
