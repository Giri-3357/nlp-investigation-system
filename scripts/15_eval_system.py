"""Step 8: evaluate the whole system on the 68 hand-written questions (eval/gold_queries.csv).

  python scripts/15_eval_system.py               # baselines, full system, ablations, + LLM (30-45 minutes)
  python scripts/15_eval_system.py --skip-llm    # without the generation run (about 15 minutes)
  python scripts/15_eval_system.py --quick       # baseline, full, full + LLM only

Writes reports/results/system_eval.json and system_per_query.csv (every answer, for failure analysis).
"""
import argparse
import json

import _bootstrap  # noqa: F401
from investigator.answer.engine import AnswerEngine
from investigator.config import load_config
from investigator.evaluate import gold as gold_mod
from investigator.evaluate.metrics import paired_difference
from investigator.evaluate.system import CONFIGS, run, write_rows
from investigator.ingest.store import Store
from investigator.models.load import load_models
from investigator.retrieve.load import open_retriever
from investigator.retrieve.xbrl import FactBook


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--questions", help="CSV of questions (default eval/gold_queries.csv)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    gold = gold_mod.load(args.questions or (cfg["root"] / "eval" / "gold_queries.csv"))
    print(f"{len(gold)} questions: " + ", ".join(f"{t} {sum(1 for g in gold if g['type'] == t)}"
                                                 for t in dict.fromkeys(g["type"] for g in gold)))
    retriever, notes = open_retriever(cfg, store, log=lambda *_: None)
    for n in notes:
        print(f"[note] {n}")
    m = load_models(cfg, generator=not args.skip_llm)
    engine = AnswerEngine(store, retriever, m["reranker"], m["qa"], m["nli"], m["generator"])
    configs = CONFIGS
    if args.quick:
        configs = [c for c in CONFIGS if c[0].startswith(("B1", "FULL (", "FULL +"))]
    if args.skip_llm:
        configs = [c for c in configs if not c[1].get("generate")]
    print("\n== Running configurations (95% bootstrap interval for accuracy)")
    results = run(engine, gold, FactBook(store), store, configs)

    full = "FULL (extractive)"
    print(f"\n{'configuration':<30}" + "".join(f"{t[:11]:>12}" for t in results[full]["summary"]["by_type"]) + "     all")
    for name, r in results.items():
        bt = r["summary"]["by_type"]
        print(f"{name:<30}" + "".join(f"{bt.get(t, 0):>12.2f}" for t in results[full]["summary"]["by_type"]) +
              f"{r['summary']['accuracy'][0]:>8.2f}")
    s = results[full]["summary"]
    print(f"\nFull system: router accuracy {s['router_accuracy']:.2f}; evidence contained the answer for "
          f"{s['evidence_recall']:.0%} of checkable questions; faithfulness {s['faithfulness']:.2f}; "
          f"accuracy when confidence >= 0.6: {s['accuracy_when_confident']}, below: {s['accuracy_when_unsure']}")
    paired = {}
    print("\n== Paired differences in accuracy versus the full system (95% CI)")
    for name in results:
        if name != full:
            d = paired_difference(results[name]["rows"], results[full]["rows"], metric="correct")
            paired[f"FULL vs {name}"] = d
            print(f"  FULL vs {name:<30} {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
    out = cfg["root"] / "reports" / "results"
    write_rows(out / "system_per_query.csv", results)
    (out / "system_eval.json").write_text(json.dumps(
        {"n_questions": len(gold), "configs": {k: {"options": v["options"], "summary": v["summary"]}
                                                for k, v in results.items()},
         "paired_vs_full": paired, "notes": notes}, indent=2, default=str), encoding="utf-8")
    failures = [r for r in results[full]["rows"] if not r["correct"]]
    print(f"\n{len(failures)} failures of the full system (see system_per_query.csv):")
    for r in failures[:12]:
        print(f"  {r['qid']:<4} {r['type']:<13} {r['reason']:<38} routed as {r['routed_as']}")
    store.close()
    print(f"\nSaved: {out / 'system_eval.json'}, system_per_query.csv")


if __name__ == "__main__":
    main()
