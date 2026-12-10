"""Score your hand labels: precision with 95% Wilson confidence intervals.

Fill the last column of each sheet in reports/results/ with y or n, save, then run:
  python scripts/08_score_labels.py

Sheets scored (when present):
  dedup_pairs_to_label.csv       Step 2.4  "is_duplicate (y/n)"
  ner_sample_to_label.csv        Step 2.5  "correct (y/n)" per entity label
  relations_sample_to_label.csv  Step 2.5  "correct (y/n)" per predicate
"""
import argparse
import json

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.process.labels import score_csv

SHEETS = [
    ("dedup_pairs_to_label.csv", "is_duplicate (y/n)", None, "Near-duplicate pairs (Step 2.4)"),
    ("ner_sample_to_label.csv", "correct (y/n)", "label", "Entity mentions by label (Step 2.5)"),
    ("ner_sample_to_label.csv", "correct (y/n)", "source", "Entity mentions by source (Step 2.5)"),
    ("relations_sample_to_label.csv", "correct (y/n)", "predicate", "Relations by predicate (Step 2.5)"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    folder = cfg["root"] / "reports" / "results"
    out = {}
    for name, column, group, title in SHEETS:
        path = folder / name
        if not path.exists():
            continue
        scores = score_csv(path, column, group)
        print(f"\n== {title}: {name}")
        if not scores:
            print("  no rows labelled yet (write y or n in the last column)")
            continue
        print(f"  {'group':<16} {'correct/labelled':<18} precision  95% CI")
        for g, (c, n, p, lo, hi) in sorted(scores.items(), key=lambda kv: (kv[0] != "(all)", kv[0])):
            print(f"  {g:<16} {f'{c}/{n}':<18} {p:.2f}       [{lo:.2f}, {hi:.2f}]")
        out[f"{name} by {group or 'all'}"] = {g: {"correct": c, "labelled": n, "precision": p, "ci95": [lo, hi]}
                     for g, (c, n, p, lo, hi) in scores.items()}
    (folder / "label_scores.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {folder / 'label_scores.json'}")


if __name__ == "__main__":
    main()
