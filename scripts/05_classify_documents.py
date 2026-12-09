"""Step 2.3: evaluate document-type classifiers, then label every document.

  python scripts/05_classify_documents.py

Prints a comparison table (majority / keyword rules / TF-IDF + logistic regression, each on
full text and with cover-page words masked), saves the full results to
reports/results/doc_classifier.json, the model to models/doc_classifier.joblib, and fills
documents.doc_class and documents.class_conf in the database.
"""
import argparse

import _bootstrap  # noqa: F401
from joblib import dump

from investigator.config import load_config
from investigator.ingest.store import Store
from investigator.process.classify import run_classification, save_results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--max-words", type=int, default=2000, help="words read from the start of each document")
    ap.add_argument("--min-class-count", type=int, default=10, help="classes with fewer documents are not trained on")
    ap.add_argument("--threshold", type=float, default=0.6, help="below this confidence a prediction is 'uncertain'")
    ap.add_argument("--labels", choices=["merged", "fine"], default="merged",
                    help="merged (default): press releases and EX-99.2 exhibits form one class 'earnings_release'; "
                         "fine: EDGAR's filing slots as separate classes")
    args = ap.parse_args()

    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    model, results, predictions = run_classification(
        store, max_words=args.max_words, min_class_count=args.min_class_count, threshold=args.threshold,
        seed=cfg["project"].get("seed", 13), scheme=args.labels)
    store.close()

    print("\n== Macro-F1 with company-grouped cross-validation (unseen companies in each test fold)")
    print(f"  {'method':<10} {'text':<20} {'macro-F1 (fold mean +- sd)':<28} accuracy")
    for key, r in results["runs"].items():
        method, mode = key.split("/")
        print(f"  {method:<10} {mode:<20} {r['macro_f1_fold_mean']:.3f} +- {r['macro_f1_fold_sd']:.3f}{'':<14}"
              f"{r['accuracy']:.3f}")

    for key in ("tfidf_lr/full_text", "tfidf_lr/masked_cover_words"):
        r = results["runs"][key]
        print(f"\n== Per class: {key}")
        print(f"  {'class':<24} precision  recall  f1     support")
        for c, m in r["per_class"].items():
            print(f"  {c:<24} {m['precision']:.3f}      {m['recall']:.3f}   {m['f1']:.3f}  {m['support']}")
        cm = r["confusion_matrix"]
        print("  confusion matrix (rows = true, columns = predicted):")
        print("  " + " " * 24 + " ".join(f"{c[:10]:>11}" for c in cm["labels"]))
        for c, row in zip(cm["labels"], cm["matrix"]):
            print(f"  {c:<24}" + " ".join(f"{v:>11}" for v in row))

    print("\n== Documents of classes too small to train on (out-of-scope test)")
    for p in results["out_of_scope_predictions"] or []:
        print(f"  {p['doc_id']}: gold={p['gold']}  predicted={p['predicted']}  "
              f"(best guess {p['best_guess']}, confidence {p['confidence']:.2f})")
    if not results["out_of_scope_predictions"]:
        print("  (none)")
    print(f"\n{results['n_uncertain']} documents labelled 'uncertain' (confidence below {args.threshold})")

    out = cfg["root"] / "reports" / "results" / f"doc_classifier_{args.labels}.json"
    save_results(results, out)
    model_path = cfg["root"] / "models" / "doc_classifier.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(model, model_path)
    print(f"Results: {out}\nModel:   {model_path}")


if __name__ == "__main__":
    main()
