"""Step 3: build the BM25 index and the chunk embeddings.

  python scripts/09_build_indexes.py --limit 1000    # trial: BM25 + 1,000 embeddings, shows the speed
  python scripts/09_build_indexes.py                 # everything (embeddings: 20-60 minutes on a laptop CPU)
  python scripts/09_build_indexes.py --skip-dense    # BM25 only

Both steps are incremental: the BM25 index is cached until the chunks change, and only
chunks without an embedding are embedded. Interrupt and re-run at any time.
The first run downloads the embedding model from Hugging Face (about 130 MB).
"""
import argparse
import time

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.ingest.store import Store
from investigator.retrieve.dense import load_encoder, update_embeddings
from investigator.retrieve.load import build_or_load_bm25, retrieval_cfg
from investigator.retrieve.search import index_texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--limit", type=int, help="embed at most this many chunks (trial run)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--force-bm25", action="store_true", help="rebuild the BM25 index even if it is up to date")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rc = retrieval_cfg(cfg)
    store = Store(cfg["paths"]["database"])
    t0 = time.perf_counter()
    ids, texts = index_texts(store)
    print(f"{len(ids)} chunks in the database")

    print("\n== BM25 (Step 3.1)")
    bm25, _ = build_or_load_bm25(cfg, store, ids, texts, force=args.force_bm25)
    lengths = bm25.doc_len
    print(f"  vocabulary {len(bm25.vocab)} terms; chunk length in index terms: median {int(sorted(lengths)[len(lengths) // 2])}, "
          f"max {int(lengths.max())}")

    if not args.skip_dense:
        print(f"\n== Dense embeddings (Step 3.2): {rc['embedding_model']}")
        t1 = time.perf_counter()
        encoder = load_encoder(rc["embedding_model"])
        print(f"  model loaded in {time.perf_counter() - t1:.0f}s; max input length "
              f"{getattr(encoder, 'max_seq_length', '?')} tokens (longer chunks are truncated)")
        run = update_embeddings(store, encoder, rc["embedding_model"], ids, texts, batch_size=args.batch_size,
                                limit=args.limit)
        if run["embedded"]:
            print(f"  embedded {run['embedded']} chunks in {run['seconds'] / 60:.1f} min "
                  f"({run['embedded'] / max(run['seconds'], 1e-9):.1f} chunks/s)")
        n = store.query("SELECT COUNT(*) AS n FROM embeddings WHERE model = ?", (rc["embedding_model"],))[0]["n"]
        print(f"  coverage: {n}/{len(ids)} chunks have an embedding ({n / max(len(ids), 1):.1%})")
        if n < len(ids):
            left = len(ids) - n
            if run["embedded"]:
                print(f"  remaining {left} chunks: about {left / (run['embedded'] / run['seconds']) / 60:.0f} min "
                      f"at this speed. Run the command again without --limit.")
    store.close()
    print(f"\nDone in {(time.perf_counter() - t0) / 60:.1f} min. Try: python scripts/10_search.py \"your question\"")


if __name__ == "__main__":
    main()
