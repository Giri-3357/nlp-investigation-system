"""Step 1 (manual sources): add hand-collected files such as annual-report PDFs.

1. Save the PDFs under data/raw/manual/ (any folder inside the project works).
2. List each one in data/manual_sources.csv with columns:
     path,url,ticker,company,title,published,terms_note
   e.g.  data/raw/manual/nvda_2024_annual_report.pdf,https://...,NVDA,NVIDIA Corp,NVIDIA 2024 Annual Report,2024-04-01,"Investor relations site; reused for research with citation"
3. Run:  python scripts/02_register_manual.py
"""
import argparse

import _bootstrap  # noqa: F401
from investigator.acquire.pipeline import register_manual
from investigator.config import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    manifest, stats = register_manual(cfg)
    if not stats:
        print(f"No files listed yet. Add rows to {cfg['paths']['manual_sources']} (see the docstring above).")
    print("Summary:", dict(stats))
    print(f"Manifest: {cfg['paths']['manifest']} ({len(manifest)} files)")


if __name__ == "__main__":
    main()
