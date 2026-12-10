"""Ranking metrics from scratch, with bootstrap confidence intervals.

  hit@k   1 if any relevant chunk is in the top k (the question can be answered from the top k)
  mrr@k   1 / rank of the first relevant chunk (0 if none in the top k)
  ndcg@k  graded by position: sum of 1/log2(rank+1) over relevant ranks, divided by the best possible
  recall@k  share of all relevant chunks found in the top k

With many relevant chunks per question (the same figure in several filings), hit@k and MRR
are the most meaningful: one good chunk is enough to answer. Recall@k is reported but is
naturally low when a figure appears in 30 chunks.
"""
import math

import numpy as np


def per_query(ranked_ids, relevant, ks=(1, 5, 10)):
    first = next((i for i, c in enumerate(ranked_ids, 1) if c in relevant), None)
    out = {"first_relevant_rank": first}
    for k in ks:
        top = ranked_ids[:k]
        hits = [1 if c in relevant else 0 for c in top]
        dcg = sum(h / math.log2(i + 1) for i, h in enumerate(hits, 1))
        idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
        out[f"hit@{k}"] = 1.0 if any(hits) else 0.0
        out[f"mrr@{k}"] = 1.0 / first if first and first <= k else 0.0
        out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
        out[f"recall@{k}"] = sum(hits) / len(relevant) if relevant else 0.0
    return out


def bootstrap_ci(values, n_boot=1000, seed=13, alpha=0.05):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return (float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def summarise(rows, metrics=("hit@1", "hit@5", "hit@10", "mrr@10", "ndcg@10", "recall@10")):
    return {m: bootstrap_ci([r[m] for r in rows]) for m in metrics}


def paired_difference(rows_a, rows_b, metric="mrr@10", n_boot=2000, seed=13):
    """Mean difference B - A over the same queries with a bootstrap CI; an interval that excludes 0
    means the difference is unlikely to be chance."""
    d = [b[metric] - a[metric] for a, b in zip(rows_a, rows_b)]
    return bootstrap_ci(d, n_boot=n_boot, seed=seed)
