"""Building and opening the indexes, shared by the scripts."""
from .bm25 import BM25Index, corpus_signature
from .dense import DEFAULT_MODEL, DEFAULT_QUERY_PREFIX, DenseIndex, load_encoder
from .meta import ChunkMeta
from .search import Retriever, index_texts
from .text import Tokenizer


def retrieval_cfg(cfg):
    """Retrieval settings with defaults. The query instruction is specific to BGE models; other
    models (e.g. sentence-transformers/all-MiniLM-L6-v2) get none unless the config sets one."""
    r = dict(cfg.get("retrieval") or {})
    r.setdefault("embedding_model", DEFAULT_MODEL)
    r.setdefault("query_prefix", DEFAULT_QUERY_PREFIX if "bge" in r["embedding_model"].lower() else "")
    return r


def bm25_path(cfg):
    return cfg["paths"]["processed"] / "bm25" / "bm25_index.npz"


def build_or_load_bm25(cfg, store, ids=None, texts=None, tokenizer=None, force=False, log=print):
    """Load the cached BM25 index if the corpus and tokenizer are unchanged, otherwise rebuild it."""
    if ids is None:
        ids, texts = index_texts(store)
    tokenizer = tokenizer or Tokenizer()
    signature = corpus_signature(ids, texts, tokenizer)
    path = bm25_path(cfg)
    if path.exists() and not force:
        try:
            idx = BM25Index.load(path)
            if idx.signature == signature:
                log(f"BM25 index loaded ({len(idx.ids)} chunks, {len(idx.vocab)} terms)")
                return idx, False
        except Exception as e:                       # a damaged cache is simply rebuilt
            log(f"[warn] could not read the BM25 cache ({e}); rebuilding")
    log(f"Building the BM25 index over {len(ids)} chunks ...")
    idx = BM25Index(tokenizer).build(ids, texts, log=log)
    idx.signature = signature
    idx.save(path)
    log(f"BM25 index built in {idx.build_seconds:.0f}s: {len(idx.vocab)} terms, {idx.tf.nnz} postings, "
        f"{idx.size_mb():.0f} MB in memory")
    return idx, True


def open_retriever(cfg, store, dense=True, log=print):
    """(retriever, notes). Falls back to BM25 only when the dense model or vectors are missing."""
    rc = retrieval_cfg(cfg)
    ids, texts = index_texts(store)
    bm25, _ = build_or_load_bm25(cfg, store, ids, texts, log=log)
    meta = ChunkMeta(store, ids)
    notes, dense_index, encoder = [], None, None
    if dense:
        dense_index = DenseIndex.load(store, rc["embedding_model"], ids)
        if dense_index.coverage() == 0:
            notes.append("no embeddings yet: run scripts/09_build_indexes.py (dense and hybrid unavailable)")
            dense_index = None
        else:
            if dense_index.coverage() < 0.999:
                notes.append(f"only {dense_index.coverage():.1%} of chunks have embeddings; run 09_build_indexes.py")
            try:
                encoder = load_encoder(rc["embedding_model"])
            except Exception as e:
                notes.append(f"could not load the embedding model ({e}); dense and hybrid unavailable")
                dense_index = None
    return Retriever(store, meta, bm25, dense_index, encoder, rc), notes
