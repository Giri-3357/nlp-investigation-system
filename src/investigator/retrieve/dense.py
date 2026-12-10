"""Dense retrieval with sentence embeddings (Step 3.2).

Each chunk (context header + body) is embedded once with a small bi-encoder
(default BAAI/bge-small-en-v1.5: 33M parameters, 384 dimensions, strong on retrieval
benchmarks for its size). Vectors are L2-normalised, so cosine similarity is a dot
product, and stored as float16 in the database (90,000 x 384 x 2 bytes = 69 MB).
Search is an exact matrix-vector product: about 10 ms for 90,000 chunks, so no
approximate index (FAISS) is needed at this scale; Step 8 can compare one.

Embedding is incremental like the MinHash and entity steps: a chunk is embedded again
only when its text or the model changes, and progress is saved every few batches.
"""
import time
import zlib

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_encoder(model_name=DEFAULT_MODEL):
    from ..models import quiet
    quiet()
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError("sentence-transformers is not installed: pip install -r requirements.txt") from e
    return SentenceTransformer(model_name)


def encode(encoder, texts, batch_size=32):
    vecs = encoder.encode(list(texts), batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                          show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def crc(text):
    return zlib.crc32(text.encode("utf-8"))


def update_embeddings(store, encoder, model_name, ids, texts, batch_size=32, save_every=1024, limit=None, log=print):
    """Embed chunks that have no vector for this model yet, or whose text changed."""
    have = {r["chunk_id"]: r["content_crc"] for r in
            store.query("SELECT chunk_id, content_crc FROM embeddings WHERE model = ?", (model_name,))}
    todo = [(i, t) for i, t in zip(ids, texts) if have.get(i) != crc(t)]
    if limit:
        todo = todo[:limit]
    log(f"{len(todo)} chunks to embed with {model_name} ({len(have)} already done)")
    t0, done = time.perf_counter(), 0
    for start in range(0, len(todo), save_every):
        part = todo[start:start + save_every]
        vecs = encode(encoder, [t for _, t in part], batch_size)
        with store.conn:
            store.conn.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                                   [(i, model_name, crc(t), v.astype(np.float16).tobytes())
                                    for (i, t), v in zip(part, vecs)])
        done += len(part)
        rate = done / (time.perf_counter() - t0)
        log(f"  {done}/{len(todo)} chunks ({rate:.0f}/s, about {(len(todo) - done) / rate / 60:.1f} min left)")
    with store.conn:     # vectors of chunks that no longer exist
        store.conn.execute("DELETE FROM embeddings WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks)")
    return {"embedded": done, "seconds": time.perf_counter() - t0}


class DenseIndex:
    def __init__(self, ids, matrix, model_name):
        self.ids, self.matrix, self.model_name = ids, matrix, model_name
        self.present = np.abs(matrix).sum(axis=1) > 0          # chunks that have a vector

    @classmethod
    def load(cls, store, model_name, ids):
        """Vectors aligned with ids; chunks without a vector get zeros (and can never be retrieved)."""
        pos = {i: n for n, i in enumerate(ids)}
        rows = store.query("SELECT chunk_id, vec FROM embeddings WHERE model = ?", (model_name,))
        dim = len(rows[0]["vec"]) // 2 if rows else 0
        m = np.zeros((len(ids), dim), dtype=np.float32)
        for r in rows:
            n = pos.get(r["chunk_id"])
            if n is not None:
                m[n] = np.frombuffer(r["vec"], dtype=np.float16)
        return cls(ids, m, model_name)

    def scores(self, query_vec):
        s = self.matrix @ query_vec.astype(np.float32)
        return np.where(self.present, s, -np.inf)

    def coverage(self):
        return float(self.present.mean()) if len(self.present) else 0.0

    def size_mb(self):
        return self.matrix.size * 2 / 1e6
