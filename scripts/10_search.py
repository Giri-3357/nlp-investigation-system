"""Step 3: search the corpus from the command line.

  python scripts/10_search.py "What was NVIDIA's revenue in fiscal 2024?"
  python scripts/10_search.py "export control risks" --method bm25 -k 5
  python scripts/10_search.py "AMD gross margin Q3 FY2024" --period hard
  python scripts/10_search.py "Intel foundry losses" --compare        # BM25 vs dense vs hybrid side by side

It prints how the question was understood (companies, periods), then the chunks with
their citation header. A '*' marks chunks from the asked period.
"""
import argparse
import re
import textwrap

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.ingest.store import Store
from investigator.retrieve.load import open_retriever


def show(out, method, width=110):
    print(f"\n== {method}: {len(out.results)} results in {out.ms:.0f} ms (searched {out.candidates} chunks)")
    for r in out.results:
        flags = (" *" if r.period_match else "  ") + (f" (+{r.duplicates} copies)" if r.duplicates else "")
        print(f"{r.rank:>2}.{flags} {r.header}")
        snippet = re.sub(r"\s+", " ", r.body)[:300]
        print(textwrap.indent(textwrap.fill(snippet, width - 6), "      "))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--config")
    ap.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--company", choices=["hard", "none"], default="hard")
    ap.add_argument("--period", choices=["soft", "hard", "none"], default="soft")
    ap.add_argument("--no-collapse", action="store_true", help="show near-duplicate chunks separately")
    ap.add_argument("--compare", action="store_true", help="run BM25, dense and hybrid")
    args = ap.parse_args()

    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    retriever, notes = open_retriever(cfg, store, dense=args.compare or args.method != "bm25", log=lambda *_: None)
    for n in notes:
        print(f"[note] {n}")
    methods = ["bm25", "dense", "hybrid"] if args.compare else [args.method]
    if retriever.dense is None and any(m != "bm25" for m in methods):
        print("[note] using BM25 only")
        methods = ["bm25"]
    first = True
    for m in methods:
        out = retriever.search(args.query, k=args.k, method=m, company=args.company, period=args.period,
                               collapse=not args.no_collapse)
        if first:
            print(f"Query: {args.query}\nUnderstood as: {out.info.describe()}")
            first = False
        show(out, m)
    store.close()


if __name__ == "__main__":
    main()
