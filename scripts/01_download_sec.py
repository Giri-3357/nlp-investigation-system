"""Step 1: download SEC filings, 8-K earnings exhibits and XBRL company facts.

Examples
  python scripts/01_download_sec.py --dry-run                      # show what would be downloaded
  python scripts/01_download_sec.py --tickers NVDA AMD --max-per-form 2   # small test run
  python scripts/01_download_sec.py                                # full corpus from the config
Re-running is safe: files already in data/manifest.csv are skipped.
"""
import argparse

import _bootstrap  # noqa: F401
from investigator.acquire.pipeline import download_corpus, make_client
from investigator.config import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="path to a YAML config (default: configs/default.yaml)")
    ap.add_argument("--tickers", nargs="*", help="override the tickers in the config")
    ap.add_argument("--forms", nargs="*", help="override the forms in the config, e.g. 10-K 8-K")
    ap.add_argument("--max-per-form", type=int, help="newest N filings per form and company (test runs)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded, download nothing")
    args = ap.parse_args()

    cfg = load_config(args.config)
    client = make_client(cfg)
    manifest, stats = download_corpus(cfg, client, tickers=args.tickers, forms=args.forms,
                                      max_per_form=args.max_per_form, dry_run=args.dry_run)
    print("\nSummary:", dict(stats))
    print(f"Manifest: {cfg['paths']['manifest']} ({len(manifest)} files)")


if __name__ == "__main__":
    main()
