"""BM25 written from scratch (Step 3.1), on a sparse term-frequency matrix.

    score(q, d) = sum over query terms t of  idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))        (Lucene's variant: never negative)

k1 controls how quickly repeated terms stop adding score; b how strongly long chunks are
penalised. The raw counts are stored once; the weighted matrix for a given (k1, b) is
computed on demand, so a parameter sweep does not need re-tokenising the corpus.
Scoring a query is then a sum of a few sparse columns, a few milliseconds for 90,000 chunks.
"""
import hashlib
import json
import time
import zlib
from collections import Counter

import numpy as np
from scipy import sparse

from .text import Tokenizer


def corpus_signature(ids, texts, tokenizer):
    h = hashlib.sha1(json.dumps(tokenizer.config(), sort_keys=True).encode())
    for i, t in zip(ids, texts):
        h.update(i.encode())
        h.update(zlib.crc32(t.encode("utf-8")).to_bytes(4, "little"))
    return h.hexdigest()


class BM25Index:
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer or Tokenizer()
        self.ids, self.vocab, self.tf = [], {}, None
        self.doc_len, self.df, self.signature = None, None, None
        self._weights = {}

    # ------------------------------------------------------------ build
    def build(self, ids, texts, log=None):
        t0 = time.perf_counter()
        vocab, indptr, indices, data = {}, [0], [], []
        for n, text in enumerate(texts, 1):
            for term, count in Counter(self.tokenizer(text)).items():
                indices.append(vocab.setdefault(term, len(vocab)))
                data.append(count)
            indptr.append(len(indices))
            if log and n % 20000 == 0:
                log(f"  tokenised {n}/{len(texts)} chunks")
        self.ids, self.vocab = list(ids), vocab
        self.tf = sparse.csr_matrix((np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32),
                                     np.asarray(indptr, dtype=np.int64)), shape=(len(self.ids), len(vocab)))
        self.doc_len = np.asarray(self.tf.sum(axis=1)).ravel().astype(np.float32)
        self.df = np.bincount(self.tf.indices, minlength=len(vocab)).astype(np.float32)
        self._weights = {}
        self.build_seconds = time.perf_counter() - t0
        return self

    # ------------------------------------------------------------ scoring
    def idf(self):
        n = len(self.ids)
        return np.log1p((n - self.df + 0.5) / (self.df + 0.5)).astype(np.float32)

    def weights(self, k1=1.2, b=0.75):
        key = (round(k1, 4), round(b, 4))
        if key not in self._weights:
            tf = self.tf
            avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 1.0
            norm = k1 * (1.0 - b + b * self.doc_len / avgdl)                  # one value per chunk
            rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
            w = tf.data * (k1 + 1.0) / (tf.data + norm[rows]) * self.idf()[tf.indices]
            self._weights = {key: sparse.csr_matrix((w.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape).tocsc()}
        return self._weights[key]

    def query_terms(self, query):
        counts = Counter(t for t in self.tokenizer(query) if t in self.vocab)
        return {self.vocab[t]: c for t, c in counts.items()}

    def scores(self, query, k1=1.2, b=0.75):
        """BM25 score of every chunk (numpy array aligned with self.ids)."""
        terms = self.query_terms(query)
        if not terms:
            return np.zeros(len(self.ids), dtype=np.float32)
        cols = np.fromiter(terms.keys(), dtype=np.int64)
        qtf = np.fromiter(terms.values(), dtype=np.float32)
        return np.asarray(self.weights(k1, b)[:, cols] @ qtf).ravel()

    # ------------------------------------------------------------ persistence
    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, data=self.tf.data, indices=self.tf.indices, indptr=self.tf.indptr,
                            shape=np.asarray(self.tf.shape))
        terms = [None] * len(self.vocab)
        for t, j in self.vocab.items():
            terms[j] = t
        path.with_suffix(".json").write_text(json.dumps(
            {"ids": self.ids, "terms": terms, "tokenizer": self.tokenizer.config(), "signature": self.signature}),
            encoding="utf-8")

    @classmethod
    def load(cls, path):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        z = np.load(path)
        idx = cls(Tokenizer(**meta["tokenizer"]))
        idx.ids, idx.signature = meta["ids"], meta["signature"]
        idx.vocab = {t: j for j, t in enumerate(meta["terms"])}
        idx.tf = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        idx.doc_len = np.asarray(idx.tf.sum(axis=1)).ravel().astype(np.float32)
        idx.df = np.bincount(idx.tf.indices, minlength=len(idx.vocab)).astype(np.float32)
        return idx

    def size_mb(self):
        return (self.tf.data.nbytes + self.tf.indices.nbytes + self.tf.indptr.nbytes) / 1e6


def top_k(scores, k, mask=None):
    """Indices of the k highest scores (descending), ignoring masked-out positions and zero scores."""
    s = scores if mask is None else np.where(mask, scores, -np.inf)
    valid = np.isfinite(s)
    if not valid.any():
        return np.array([], dtype=np.int64)
    k = min(k, int(valid.sum()))
    part = np.argpartition(-s, k - 1)[:k]
    order = part[np.argsort(-s[part], kind="stable")]
    return order[np.isfinite(s[order])]
