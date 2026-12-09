"""Step 2 check: corpus statistics, section coverage and random chunk samples.

  python scripts/04_inspect.py --samples 5
"""
import argparse

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.ingest.inspect import corpus_report


def print_table(rows):
    if not rows:
        print("  (none)")
        return
    cols = list(rows[0])
    widths = {c: max(len(str(c)), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  " + "  ".join(str(c).ljust(widths[c]) for c in cols))
    for r in rows:
        print("  " + "  ".join(str(r[c]).ljust(widths[c]) for c in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    r = corpus_report(load_config(args.config), args.samples, args.seed)
    for key in ("documents_by_format", "documents_by_form", "documents_by_ticker"):
        print(f"\n== {key.replace('_', ' ')}")
        print_table(r[key])
    print("\n== chunk sizes (tokens)")
    print_table([{"kind": k, **v} for k, v in r["chunk_tokens"].items()])
    print("\n== 10-K section coverage (documents where the section was found)")
    print_table([{"section": k, "found": v} for k, v in r["10k_section_coverage"].items()])
    if r["10q_mdna_coverage"]:
        print(f"\n== 10-Q coverage\n  {r['10q_mdna_coverage']}")
    print("\n== 10-K/10-Q filings without any Item section (amendments can be fine; investigate the rest)")
    print_table(r["filings_without_items"])
    print(f"\n== fiscal labels\n  {r['fiscal_labels']}")
    print(f"\n== XBRL facts stored\n  {r['n_facts']}")
    if r["ingest_ms_per_document"]:
        ms = r["ingest_ms_per_document"]
        print(f"\n== ingest time per document\n  median {ms['median']:.0f} ms, p95 {ms['p95']:.0f} ms")
    print("\n== documents with no chunks (investigate these)")
    print_table(r["empty_documents"])
    print("\n== random chunks: read them. Clean? Complete sentences? Correct header?")
    for s in r["samples"]:
        print(f"\n--- {s['chunk_id']} ({s['kind']}, {s['n_tokens']} tokens)\n{s['header']}\n{s['body'][:800]}")


if __name__ == "__main__":
    main()
