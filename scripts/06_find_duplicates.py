"""Step 2.4: exact and near-duplicate detection (MinHash + LSH) for documents and chunks.

  python scripts/06_find_duplicates.py                 # both levels + planted evaluation
  python scripts/06_find_duplicates.py --level chunk --threshold 0.85

Re-runs are fast: signatures are cached and recomputed only for new or changed text.
Writes the duplicates table, reports/results/dedup_eval.json and
reports/results/dedup_pairs_to_label.csv (label the last column by hand to measure precision).
"""
import argparse
import json
import re
from collections import Counter

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.ingest.store import Store
from investigator.process.dedup import export_pairs_for_labelling, find_duplicates, planted_evaluation

ITEM = re.compile(r"Item (\d+[A-C]?)\b")


def section_type(section):
    if section.startswith("page "):
        return "PDF page"
    m = ITEM.search(section)
    return f"Item {m.group(1)}" if m else section if section in ("Front matter", "Full text") else "other"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--level", choices=["both", "doc", "chunk"], default="both")
    ap.add_argument("--threshold", type=float, default=0.8, help="chunk level (estimated Jaccard)")
    ap.add_argument("--doc-threshold", type=float, default=0.9,
                    help="document level: consecutive 10-Qs share about 80%% of their wording, so 0.8 would "
                         "flag different quarters; true copies are near 1.0")
    ap.add_argument("--no-eval", action="store_true", help="skip the planted-duplicate evaluation")
    ap.add_argument("--export", type=int, default=50, help="pairs exported for manual precision labelling")
    args = ap.parse_args()

    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    report = {"threshold_chunk": args.threshold, "threshold_doc": args.doc_threshold}
    levels = ["doc", "chunk"] if args.level == "both" else [args.level]
    for level in levels:
        threshold = args.doc_threshold if level == "doc" else args.threshold
        print(f"\n== {level}-level near-duplicates (estimated Jaccard >= {threshold})")
        if level == "doc":
            print("  (first run: about 1-3 minutes, progress every 100 documents)")
        stats, items, sigs, groups = find_duplicates(store, level, threshold=threshold)
        report[level] = stats
        print(f"  {stats['items']} items, {stats['new_signatures']} new signatures, {stats['groups']} groups, "
              f"{stats['items_in_groups']} items in groups ({stats['share_in_groups']:.1%}), "
              f"{stats['exact_duplicates']} exact copies of their canonical item")
        if level == "doc":
            for g in groups:
                canon = min(g, key=lambda i: items[i][2])
                for i in sorted(g, key=lambda i: items[i][2]):
                    if i != canon:
                        print(f"    {items[i][0]}  ~  {items[canon][0]}")
        biggest = sorted(groups, key=len, reverse=True)[:5]
        if biggest:
            print("  largest groups (size: canonical item | start of text):")
        for g in biggest:
            canon = min(g, key=lambda i: items[i][2])
            print(f"    {len(g):>5}: {items[canon][0]} | {' '.join(items[canon][1].split())[:110]}")

        if level == "chunk":
            dup_ids = {r["item_id"] for r in store.query("SELECT item_id FROM duplicates WHERE level = 'chunk'")}
            total, dup = Counter(), Counter()
            for r in store.query("SELECT chunk_id, section FROM chunks"):
                t = section_type(r["section"])
                total[t] += 1
                dup[t] += r["chunk_id"] in dup_ids
            print("  share of chunks that have a near-duplicate, by section type:")
            for t, n in total.most_common(12):
                print(f"    {t:<14} {dup[t] / n:6.1%}  of {n}")
            report["chunk_share_by_section"] = {t: dup[t] / n for t, n in total.items()}

            if not args.no_eval:
                print("\n== Planted evaluation: near-copies of 300 real chunks, plus random pairs")
                ev = planted_evaluation(items, threshold=args.threshold)
                report["planted_evaluation"] = ev
                if "skipped" in ev:
                    print(f"  skipped: {ev['skipped']}")
                    ev = None
            if not args.no_eval and ev:
                print(f"  {'perturbation':<24} recall  mean est. J  mean true J")
                for kind, r in ev.items():
                    if isinstance(r, dict) and "recall" in r:
                        print(f"  {kind:<24} {r['recall']:.3f}   {r['mean_estimated_jaccard']:.3f}        "
                              f"{r['mean_true_jaccard']:.3f}")
                neg = ev["random_pairs_different_documents"]
                print(f"  false-positive rate on {neg['n_pairs']} random pairs from different documents: "
                      f"{neg['false_positive_rate']:.3f}")
                print(f"  MinHash estimate error on planted pairs: mean {ev['estimate_error_mean_abs']:.3f}, "
                      f"95th percentile {ev['estimate_error_p95_abs']:.3f}")
                print(f"  LSH candidate probability by Jaccard: {ev['lsh_curve']}")

            pairs_path = cfg["root"] / "reports" / "results" / "dedup_pairs_to_label.csv"
            n = export_pairs_for_labelling(store, pairs_path, n=args.export)
            print(f"\n  {n} detected pairs exported for manual labelling: {pairs_path}")
    store.close()

    out = cfg["root"] / "reports" / "results" / "dedup_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nResults: {out}")


if __name__ == "__main__":
    main()
