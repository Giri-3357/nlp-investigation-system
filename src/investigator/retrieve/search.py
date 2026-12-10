"""The retriever (Step 3): one entry point for BM25, dense and hybrid search with filters.

    search(query, method="hybrid", company="hard", period="soft", collapse=True)

  * company filter (hard): a query that names corpus companies only searches their chunks.
  * period filter: "hard" keeps only chunks of the asked period; "soft" lets matching chunks
    jump `period_boost` places up the ranking. Soft is the default because a figure for
    fiscal 2024 is also printed, as the comparison year, in the fiscal 2025 10-K.
  * hybrid = Reciprocal Rank Fusion of the BM25 and dense rankings:
        RRF(d) = sum over rankings of 1 / (rrf_k + rank(d))
    It needs no score calibration between the two methods (BM25 scores are unbounded,
    cosine similarities are not), which is why it is the usual fusion baseline.
  * duplicate collapse: near-duplicate chunks (Step 2.4) are shown once, with the number
    of other filings that contain the same text.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .bm25 import top_k
from .dense import DEFAULT_QUERY_PREFIX, encode
from .meta import CompanyLexicon, parse_query


@dataclass
class Result:
    rank: int
    chunk_id: str
    score: float
    header: str = ""
    body: str = ""
    duplicates: int = 0
    period_match: bool = False


@dataclass
class SearchOutput:
    query: str
    info: object
    results: list = field(default_factory=list)
    ms: float = 0.0
    candidates: int = 0


class Retriever:
    def __init__(self, store, meta, bm25=None, dense=None, encoder=None, cfg=None):
        self.store, self.meta, self.bm25, self.dense, self.encoder = store, meta, bm25, dense, encoder
        c = cfg or {}
        self.k1, self.b = c.get("bm25", {}).get("k1", 1.2), c.get("bm25", {}).get("b", 0.75)
        self.pool, self.rrf_k = c.get("pool", 100), c.get("rrf_k", 60)
        self.period_boost, self.section_boost = c.get("period_boost", 20), c.get("section_boost", 10)
        self.query_prefix = c.get("query_prefix", DEFAULT_QUERY_PREFIX)
        self.lexicon = CompanyLexicon(store)
        self.position = {cid: n for n, cid in enumerate(meta.ids)}
        self.group = np.full(len(meta.ids), -1)
        for r in store.query("SELECT item_id, group_id FROM duplicates WHERE level = 'chunk'"):
            n = self.position.get(r["item_id"])
            if n is not None:
                self.group[n] = r["group_id"]
        if bm25 is not None:
            assert bm25.ids == meta.ids, "BM25 index and metadata are not aligned"

    # ------------------------------------------------------------ rankings
    def _bm25(self, query, mask, k1=None, b=None):
        s = self.bm25.scores(query, k1 or self.k1, b if b is not None else self.b)
        return top_k(s, self.pool, mask & (s > 0))

    def _dense(self, query, mask, qvec=None):
        if qvec is None:
            qvec = encode(self.encoder, [self.query_prefix + query])[0]
        return top_k(self.dense.scores(qvec), self.pool, mask)

    def _rrf(self, rankings):
        fused = {}
        for ranking in rankings:
            for r, n in enumerate(ranking, 1):
                fused[n] = fused.get(n, 0.0) + 1.0 / (self.rrf_k + r)
        order = sorted(fused, key=lambda n: -fused[n])
        return np.array(order, dtype=np.int64), fused

    # ------------------------------------------------------------ search
    def search(self, query, k=10, method="hybrid", company="hard", period="soft", collapse=True,
               sections=True, k1=None, b=None, qvec=None, with_text=True):
        t0 = time.perf_counter()
        info = parse_query(query, self.lexicon)
        mask = np.ones(len(self.meta), dtype=bool)
        if company == "hard" and info.tickers:
            mask &= self.meta.company_mask(info.tickers)
        pmatch = self.meta.period_mask(info.periods) if info.periods else None
        if period == "hard" and pmatch is not None:
            mask &= pmatch

        if method == "bm25":
            ranking = self._bm25(query, mask, k1, b)
            scores = {}
        elif method == "dense":
            ranking = self._dense(query, mask, qvec)
            scores = {}
        elif method == "hybrid":
            ranking, scores = self._rrf([self._bm25(query, mask, k1, b), self._dense(query, mask, qvec)])
        else:
            raise ValueError(f"unknown method {method}")

        # soft preferences: matching chunks move up a fixed number of places
        shift = np.zeros(len(ranking))
        if period == "soft" and pmatch is not None and len(ranking):
            shift += self.period_boost * pmatch[ranking]
        if sections and info.section_hints and len(ranking):
            for pattern in info.section_hints:
                shift += self.section_boost * self.meta.section_mask(pattern)[ranking]
        if shift.any():
            ranking = ranking[np.argsort(np.arange(len(ranking)) - shift, kind="stable")]

        results, seen_groups, dup_count = [], {}, {}
        for n in ranking:
            g = self.group[n]
            if collapse and g >= 0:
                if g in seen_groups:
                    dup_count[seen_groups[g]] += 1
                    continue
                seen_groups[g] = n
            dup_count[n] = 0
            results.append(n)
            if len(results) == k:
                break
        out = SearchOutput(query=query, info=info, candidates=int(mask.sum()))
        for rank, n in enumerate(results, 1):
            out.results.append(Result(rank=rank, chunk_id=self.meta.ids[n], score=float(scores.get(n, 0.0)),
                                      duplicates=dup_count.get(n, 0),
                                      period_match=bool(pmatch[n]) if pmatch is not None else False))
        if with_text and out.results:
            rows = {r["chunk_id"]: r for r in self.store.query(
                f"SELECT chunk_id, header, body FROM chunks WHERE chunk_id IN ({','.join('?' * len(out.results))})",
                tuple(r.chunk_id for r in out.results))}
            for r in out.results:
                r.header, r.body = rows[r.chunk_id]["header"], rows[r.chunk_id]["body"]
        out.ms = (time.perf_counter() - t0) * 1000
        return out


def index_texts(store, with_header=True):
    """(ids, texts) of every chunk in a fixed order, as indexed by BM25 and the dense model."""
    rows = store.query("SELECT chunk_id, header, body FROM chunks ORDER BY chunk_id")
    ids = [r["chunk_id"] for r in rows]
    texts = [(r["header"] + "\n" + r["body"]) if with_header else r["body"] for r in rows]
    return ids, texts
