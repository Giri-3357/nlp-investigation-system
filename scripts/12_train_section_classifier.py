"""Step 4 (requirement C): fine-tune a transformer to recognise filing sections, against baselines.

  python scripts/12_train_section_classifier.py            # all five methods (20-40 minutes on a laptop CPU)
  python scripts/12_train_section_classifier.py --quick    # smaller data, one epoch (about 5 minutes)

Train and test companies are disjoint. Writes reports/results/section_classifier.json.
"""
import argparse
import json
import time
from collections import Counter

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.ingest.store import Store
from investigator.models import model_cfg
from investigator.models.finetune import (fine_tune, linear_probe, load_examples, majority, scores, split_by_company,
                                          tfidf_lr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--skip-full", action="store_true", help="skip full fine-tuning (the slowest method)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    base = model_cfg(cfg)["classifier_base"]
    per_train, per_test, epochs = (150, 100, 1) if args.quick else (400, 250, args.epochs)

    examples = load_examples(store)
    train, test, test_companies = split_by_company(examples, max_train_per_class=per_train, max_test_per_class=per_test)
    labels = sorted({e["label"] for e in train} & {e["label"] for e in test})
    train = [e for e in train if e["label"] in labels]
    test = [e for e in test if e["label"] in labels]
    print(f"{len(examples)} labelled passages; train {len(train)} ({len(set(e['ticker'] for e in train))} companies), "
          f"test {len(test)} (companies {', '.join(test_companies)})")
    print("  classes (train): " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(e['label'] for e in train).items())))
    y = [e["label"] for e in test]
    results = {}

    def report(name, pred, info=None):
        s = scores(y, pred, labels)
        s.update(info or {})
        results[name] = s
        extra = f"  trainable {s['trainable_params']:,}  {s['seconds'] / 60:.1f} min" if "trainable_params" in s else ""
        print(f"  {name:<28} accuracy {s['accuracy']:.3f}  macro-F1 {s['macro_f1']:.3f} "
              f"[{s['macro_f1_ci95'][0]:.2f}, {s['macro_f1_ci95'][1]:.2f}]{extra}")

    print("\n== Results on unseen companies")
    report("majority class", majority(train, test))
    t0 = time.perf_counter()
    report("TF-IDF + logistic regression", tfidf_lr(train, test), {"seconds": time.perf_counter() - t0})
    try:
        pred, info = linear_probe(base, train, test)
        report("frozen MiniLM + LR (probe)", pred, info)
        pred, info = fine_tune(base, train, test, labels, mode="lora", epochs=epochs)
        report(f"LoRA r=8 ({epochs} epoch)", pred, info)
        if not args.skip_full:
            pred, info = fine_tune(base, train, test, labels, mode="full", epochs=epochs)
            report(f"full fine-tuning ({epochs} epoch)", pred, info)
    except Exception as e:
        print(f"[note] transformer methods skipped: {type(e).__name__}: {e}")

    best = max(results, key=lambda k: results[k]["macro_f1"])
    print(f"\nBest: {best}. Per-class F1:")
    for lab, f1 in results[best]["per_class_f1"].items():
        print(f"  {lab:<22} {f1:.3f}")
    out = cfg["root"] / "reports" / "results" / "section_classifier.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"base_model": base, "train_size": len(train), "test_size": len(test),
                               "test_companies": test_companies, "labels": labels, "results": results}, indent=2),
                   encoding="utf-8")
    store.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
