"""Step 5 (requirement E): find contradictions between documents and classify them.

  python scripts/13_find_contradictions.py               # all three detectors (5-10 minutes)
  python scripts/13_find_contradictions.py --no-textual  # numeric detectors only (seconds); keeps the textual results

Writes the contradictions table, reports/results/contradictions.json and a sheet to label
(contradictions_to_label.csv) for the precision of the textual detector.
"""
import argparse
import csv
import json
import random

import _bootstrap  # noqa: F401
from investigator import contradict
from investigator.config import load_config
from investigator.ingest.store import Store
from investigator.retrieve.load import open_retriever
from investigator.retrieve.numbers import NumberIndex
from investigator.retrieve.xbrl import FactBook


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--no-textual", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=1500)
    ap.add_argument("--per-company", type=int, default=300)
    args = ap.parse_args()
    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    facts, numbers = FactBook(store), NumberIndex(store)

    print("== 1. XBRL restatements (same metric and period, different values in two filings)")
    restated = contradict.xbrl_restatements(store, numbers)
    splits = sum(1 for c in restated if c["label"] == "stock_split")
    print(f"  {len(restated)} found: {len(restated) - splits} restatements or recasts, {splits} explained by stock splits")
    for c in sorted(restated, key=lambda c: -c["rel_diff"])[:8]:
        print(f"    {c['ticker']:<5} {c['explanation'][:150]}")

    print("\n== 2. Text versus XBRL (figures extracted in Step 2.5)")
    tv, stats = contradict.text_vs_xbrl(store, facts)
    labels = ("consistent", "basis_difference", "unit_difference", "entity_difference", "period_difference",
              "scope_difference", "mismatch")
    total = {k: sum(v.get(k, 0) for v in stats.values()) for k in labels}
    compared = sum(total.values())
    if compared:
        explained = sum(total[k] for k in labels[1:-1])
        print(f"  {compared} text figures had an XBRL value for the same company, metric and period: "
              f"{total['consistent']} agree ({total['consistent'] / compared:.1%}); {explained} differ for an explained "
              f"reason (basis {total['basis_difference']}, unit {total['unit_difference']}, other company "
              f"{total['entity_difference']}, part of the year {total['period_difference']}, part of the company "
              f"{total['scope_difference']}); {total['mismatch']} unexplained")
        for m, v in sorted(stats.items(), key=lambda kv: -sum(kv[1].values())):
            print(f"    {m:<20} " + ", ".join(f"{k} {n}" for k, n in v.items()))
    textual = []
    if not args.no_textual:
        print("\n== 3. Textual contradictions (similar passages, NLI on sentence pairs)")
        retriever, notes = open_retriever(cfg, store, log=lambda *_: None)
        for n in notes:
            print(f"[note] {n}")
        if retriever.dense is None:
            print("  skipped: needs the embeddings (scripts/09_build_indexes.py)")
        else:
            from investigator.models.load import load_models
            nli = load_models(cfg, reranker=False, qa=False, nli=True)["nli"]
            if nli is None:
                print("  skipped: the NLI model could not be loaded")
            else:
                textual = contradict.textual_contradictions(store, retriever.dense, retriever.meta, nli,
                                                            per_company=args.per_company, max_pairs=args.max_pairs)
                labels = {}
                for c in textual:
                    labels[c["label"]] = labels.get(c["label"], 0) + 1
                print(f"  {len(textual)} contradictory pairs: " + ", ".join(f"{k} {v}" for k, v in labels.items()))
                for c in textual[:5]:
                    print(f"    {c['ticker']} {c['period_a']} vs {c['period_b']} ({c['label']}, {c['score']:.2f})\n"
                          f"      A: {c['sentence_a'][:140]}\n      B: {c['sentence_b'][:140]}")
    results = cfg["root"] / "reports" / "results"
    previous = {}
    if args.no_textual and (results / "contradictions.json").exists():   # keep the textual results of the last full run
        previous = json.loads((results / "contradictions.json").read_text(encoding="utf-8"))
        contradict.save(store, restated + tv, kinds=["xbrl_restatement", "text_vs_xbrl"])
    else:
        contradict.save(store, restated + tv + textual)
    results.mkdir(parents=True, exist_ok=True)
    sheet = results / "contradictions_to_label.csv"
    if not args.no_textual or not sheet.exists():     # never overwrite a sheet that may already be labelled
        rng = random.Random(13)
        sample = rng.sample(textual, min(30, len(textual))) + rng.sample(tv, min(20, len(tv)))
        with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["kind", "label", "ticker", "period_a", "period_b", "sentence_a", "sentence_b", "explanation",
                        "real contradiction (y/n)"])
            for c in sample:
                w.writerow([c["kind"], c["label"], c["ticker"], c["period_a"], c["period_b"], c["sentence_a"] or "",
                            c["sentence_b"] or "", c["explanation"], ""])
    (results / "contradictions.json").write_text(json.dumps(
        {"xbrl_restatements": len(restated), "stock_splits": splits, "text_vs_xbrl": {"compared": compared, **total, "by_metric": stats},
         "textual": previous.get("textual") if previous else
         {"found": len(textual), "by_label": {k: sum(1 for c in textual if c["label"] == k)
                                              for k in ("conflict", "change_over_time")}},
         "examples": {"restatements": restated[:5],
                      "textual": previous.get("examples", {}).get("textual", []) if previous else textual[:5]}},
        indent=2, default=str), encoding="utf-8")
    store.close()
    print(f"\nSaved: contradictions table, {results / 'contradictions.json'}, contradictions_to_label.csv")


if __name__ == "__main__":
    main()
