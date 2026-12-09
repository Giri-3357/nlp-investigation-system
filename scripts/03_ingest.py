"""Step 2: parse, chunk and store every file in the manifest (incremental).

Examples
  python scripts/03_ingest.py                     # new and changed files only
  python scripts/03_ingest.py --force             # re-process everything (after changing the chunker)
  python scripts/03_ingest.py --doc NVDA_companyfacts   # one document
"""
import argparse
import time

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.ingest.pipeline import ingest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--doc", nargs="*", help="only these doc_ids")
    ap.add_argument("--force", action="store_true", help="re-process unchanged documents too")
    args = ap.parse_args()

    cfg = load_config(args.config)
    t0 = time.perf_counter()
    stats = ingest(cfg, doc_ids=args.doc, force=args.force)
    print(f"\nSummary: {dict(stats)} in {time.perf_counter() - t0:.1f} s")
    print(f"Database: {cfg['paths']['database']}")
    if stats.get("errors"):
        print(f"Errors listed in {cfg['paths']['ingest_errors']}")


if __name__ == "__main__":
    main()
