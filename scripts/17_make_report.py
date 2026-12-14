"""Collect every result into one report draft: reports/RESULTS.md (tables for the written report).

  python scripts/17_make_report.py

Reads the JSON files in reports/results/ and the database; missing parts are marked as such.
"""
import argparse
import json
from datetime import date

import _bootstrap  # noqa: F401
from investigator.config import load_config
from investigator.ingest.store import Store


def load(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def ci(x):
    return f"{x[0]:.3f} [{x[1]:.2f}, {x[2]:.2f}]" if isinstance(x, (list, tuple)) else (f"{x:.3f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = cfg["root"] / "reports" / "results"
    store = Store(cfg["paths"]["database"])
    md = [f"# Results: Intelligent Multi-Document Investigation System\n\nGenerated {date.today().isoformat()} by "
          f"`scripts/17_make_report.py` from `reports/results/`. Numbers come from your own runs.\n"]

    q = store.query
    md.append("## 1. Corpus (Step 1, requirement A)\n")
    forms = q("SELECT form, COUNT(*) AS n FROM documents GROUP BY form ORDER BY n DESC")
    md.append(table(["form", "documents"], [(r["form"] or "XBRL / manual", r["n"]) for r in forms]))
    kinds = q("SELECT kind, COUNT(*) AS n FROM chunks GROUP BY kind")
    md.append("\n" + table(["chunk kind", "chunks"], [(r["kind"], r["n"]) for r in kinds]))
    md.append(f"\nCompanies: {q('SELECT COUNT(DISTINCT ticker) AS n FROM documents')[0]['n']}; XBRL facts: "
              f"{q('SELECT COUNT(*) AS n FROM facts')[0]['n']:,}.\n")

    md.append("## 2. Document processing (Steps 2.3-2.5)\n")
    for name, title in (("doc_classifier_merged.json", "Document type classifier"),):
        d = load(res / name)
        if d:
            rows = [(k, ci(v.get("macro_f1", v.get("f1_macro", "")))) for k, v in (d.get("evaluations") or d).items()
                    if isinstance(v, dict) and ("macro_f1" in v or "f1_macro" in v)]
            md.append(f"**{title}**\n\n" + (table(["method", "macro-F1"], rows) if rows else "see " + name) + "\n")
    dd = load(res / "dedup_eval.json")
    if dd:
        md.append("**Near-duplicates:** see `dedup_eval.json` (planted evaluation and duplicate shares).\n")
    ent = load(res / "entities.json")
    if ent:
        md.append(f"**Entities:** {sum(ent['mentions_by_label'].values()):,} mentions; ORG linking rate "
                  f"{ent['org_link_rate']:.1%}; relations: " +
                  ", ".join(f"{k} {v}" for k, v in ent["relations_by_predicate"].items()) + ".\n")
    labels = load(res / "label_scores.json")
    if labels:
        rows = [(sheet, g, f"{v['correct']}/{v['labelled']}", f"{v['precision']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")
                for sheet, groups in labels.items() for g, v in groups.items()]
        md.append("**Hand-labelled precision**\n\n" + table(["sheet", "group", "correct", "precision (95% CI)"], rows) + "\n")
    else:
        md.append("*Hand-labelled precision: not yet scored (label the sheets, run `08_score_labels.py`).*\n")

    md.append("## 3. Retrieval (Step 3, requirement B)\n")
    r = load(res / "retrieval_eval.json")
    if r:
        rows = [(k, ci(v["summary"]["hit@1"]), ci(v["summary"]["hit@10"]), ci(v["summary"]["mrr@10"]),
                 f"{v['summary']['ndcg@10'][0]:.3f}", f"{v['latency']['median_ms']:.0f}") for k, v in r["configs"].items()]
        md.append(f"{r['n_queries']} silver questions generated from XBRL facts.\n\n" +
                  table(["configuration", "hit@1", "hit@10", "MRR@10", "nDCG@10", "ms"], rows))
        if r.get("paired_mrr10"):
            md.append("\n" + table(["comparison (MRR@10)", "difference [95% CI]"],
                                   [(k, f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]") for k, v in r["paired_mrr10"].items()]))
        md.append("")
    else:
        md.append("*Not run yet: `11_eval_retrieval.py`.*\n")

    md.append("## 4. Transformer fine-tuning (Step 4, requirement C)\n")
    s = load(res / "section_classifier.json")
    if s:
        rows = [(k, f"{v['accuracy']:.3f}", f"{v['macro_f1']:.3f} [{v['macro_f1_ci95'][0]:.2f}, {v['macro_f1_ci95'][1]:.2f}]",
                 f"{v.get('trainable_params', ''):,}" if v.get("trainable_params") else "",
                 f"{v['seconds'] / 60:.1f}" if v.get("seconds") else "") for k, v in s["results"].items()]
        md.append(f"Section classification, base model `{s['base_model']}`; {s['train_size']} training and "
                  f"{s['test_size']} test passages; test companies {', '.join(s['test_companies'])} (unseen in training).\n\n"
                  + table(["method", "accuracy", "macro-F1 [95% CI]", "trainable parameters", "minutes"], rows) + "\n")
    else:
        md.append("*Not run yet: `12_train_section_classifier.py`.*\n")

    md.append("## 5. Contradictions (Step 5, requirement E)\n")
    c = load(res / "contradictions.json")
    if c:
        tv = c["text_vs_xbrl"]
        md.append(f"- XBRL restatements: {c['xbrl_restatements']} (of which {c.get('stock_splits', 'n/a')} are "
                  f"explained by stock splits)\n- Text vs XBRL: {tv['compared']} comparable figures, "
                  f"{tv.get('consistent', 0)} agree; differences explained by basis (non-GAAP) {tv.get('basis_difference', 0)}, "
                  f"unit {tv.get('unit_difference', 0)}, another company {tv.get('entity_difference', 0)}, part of the year "
                  f"{tv.get('period_difference', 0)}, part of the company {tv.get('scope_difference', 0)}; "
                  f"unexplained {tv.get('mismatch', 0)}\n- Textual (NLI): {c['textual']['found']} pairs " +
                  str(c["textual"]["by_label"]) + "\n")
    else:
        md.append("*Not run yet: `13_find_contradictions.py`.*\n")

    md.append("## 6. End-to-end question answering (Steps 6 and 8, requirements D and F)\n")
    e = load(res / "system_eval.json")
    if e:
        cfgs = e["configs"]
        types = list(next(iter(cfgs.values()))["summary"]["by_type"])
        rows = [(k, ci(v["summary"]["accuracy"]), *[f"{v['summary']['by_type'].get(t, 0):.2f}" for t in types],
                 f"{v['summary']['faithfulness']:.2f}", f"{v['summary']['abstain_precision']:.2f}/{v['summary']['abstain_recall']:.2f}",
                 f"{v['summary']['median_seconds']:.2f}") for k, v in cfgs.items()]
        md.append(f"{e['n_questions']} hand-written questions.\n\n" +
                  table(["configuration", "accuracy [95% CI]", *types, "faithfulness", "abstain P/R", "s/question"], rows))
        full = cfgs.get("FULL (extractive)", {}).get("summary", {})
        if full:
            md.append(f"\nFull system: router accuracy {full.get('router_accuracy')}, evidence recall "
                      f"{full.get('evidence_recall')}, accuracy when confidence >= 0.6: {full.get('accuracy_when_confident')}, "
                      f"below 0.6: {full.get('accuracy_when_unsure')}.")
        if e.get("paired_vs_full"):
            md.append("\n" + table(["comparison (accuracy)", "difference [95% CI]"],
                                   [(k, f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]") for k, v in e["paired_vs_full"].items()]))
        md.append("\nFailure analysis: `reports/results/system_per_query.csv` (filter `correct = 0`).\n")
    else:
        md.append("*Not run yet: `15_eval_system.py`.*\n")

    md.append("## 7. Resource optimisation (Step 7, requirement G)\n")
    o = load(res / "optimisation.json")
    if o:
        md.append(table(["stage", "median ms"], [(k, f"{v:.1f}") for k, v in o.get("latency_ms", {}).items()]))
        if o.get("vectors"):
            md.append("\n" + table(["vectors", "MB", "overlap@10 with exact", "hit@10", "ms"],
                                   [(k, v["memory_mb"], f"{v['overlap@10']:.3f}", f"{v['hit@10']:.3f}", f"{v['ms']:.1f}")
                                    for k, v in o["vectors"].items()]))
        if o.get("rerank_pool"):
            md.append("\n" + table(["reranking", "hit@1", "MRR@10", "ms"],
                                   [(k, f"{v['hit@1']:.3f}", f"{v['mrr@10']:.3f}", f"{v['ms']:.0f}") for k, v in o["rerank_pool"].items()]))
        if o.get("quantised_reranker"):
            qr = o["quantised_reranker"]
            md.append(f"\nDynamic int8 quantisation of the reranker: x{qr['speed_up']:.2f} faster, same top-1 for "
                      f"{qr['same_top1']:.0%} of questions, rank correlation {qr['rank_correlation']:.3f}.")
        md.append("\nSizes (MB): " + ", ".join(f"{k} {v:.0f}" for k, v in o.get("sizes_mb", {}).items() if v) + "\n")
    else:
        md.append("*Not run yet: `16_optimise.py`.*\n")

    md.append("## 8. Design choices measured (Step 7b, requirement G)\n")
    x = load(res / "experiments.json")
    if x:
        if x.get("chunk_size"):
            md.append("Chunk size (BM25 with company filter; silver questions):\n\n" + table(
                ["unit size", "units", "words each", "hit@1", "hit@10", "MRR@10", "found within 500 / 1000 / 2000 words",
                 "index MB"],
                [(k, v["units"], f"{v['mean_words']:.0f}", ci(v["hit@1"]), ci(v["hit@10"]), ci(v["mrr@10"]),
                  " / ".join(f"{v[f'found within {b} words']:.3f}" for b in (500, 1000, 2000)), f"{v['index_mb']:.0f}")
                 for k, v in x["chunk_size"].items()]) + "\n")
        em = (x.get("embedding_model") or {}).get("models")
        if em:
            md.append("Embedding model (ranking the same candidate pools):\n\n" + table(
                ["model", "hit@1", "MRR@10", "chunks/s", "dimensions", "hours for the corpus"],
                [(k, ci(v["hit@1"]), ci(v["mrr@10"]), f"{v['chunks_per_second']:.1f}", v["dimensions"],
                  f"{v['hours to embed the corpus']:.2f}") for k, v in em.items() if "error" not in v]) + "\n")
        cl = x.get("context_length") or {}
        if cl.get("qa"):
            md.append("Context length, extractive QA:\n\n" + table(
                ["passages read", "answer correct", "figure in the context", "median ms"],
                [(k, f"{v['answer correct']:.3f}", f"{v['evidence in context']:.3f}", f"{v['median_ms']:.0f}")
                 for k, v in cl["qa"].items()]) + "\n")
        if cl.get("generator"):
            md.append("Context length, generator:\n\n" + table(
                ["passages given", "answer correct", "prompt tokens", "median seconds"],
                [(k, f"{v['answer correct']:.3f}", f"{v['prompt tokens']:.0f}", f"{v['median_seconds']:.1f}")
                 for k, v in cl["generator"].items()]) + "\n")
        if x.get("model_size"):
            md.append("Model size, rerankers of one family:\n\n" + table(
                ["reranker", "parameters", "hit@1", "MRR@10", "median ms"],
                [(k, f"{(v.get('parameters') or 0) / 1e6:.1f}M", ci(v["hit@1"]), ci(v.get("mrr@10", "-")),
                  f"{v['median_ms']:.0f}") for k, v in x["model_size"].items() if "error" not in v]) + "\n")
    else:
        md.append("*Not run yet: `18_experiments.py`.*\n")

    md.append("## 9. Independent test of the self-check (requirement F)\n")
    sc = load(res / "selfcheck_eval.json")
    if sc:
        kinds = ["wrong_number", "wrong_company", "wrong_period", "negated", "added_detail"]
        md.append(f"{sc['claims']} claims built from XBRL facts and the filing sentences that state them: "
                  f"{sc['true_claims']} true, the rest broken in one known way.\n\n" + table(
                      ["verifier", "parameters", "true claims accepted", "wrong claims rejected (recall) [95% CI]",
                       "precision", "F1", *kinds, "ms/claim"],
                      [(k, f"{v['parameters'] / 1e6:.0f}M" if v["parameters"] else "-", f"{v['true_claims_accepted']:.2f}",
                        ci(v["recall_ci"]), f"{v['precision']:.2f}", f"{v['f1']:.2f}",
                        *[f"{v['rejected_by_type'].get(t, 0):.2f}" for t in kinds], f"{v['ms_per_claim']:.0f}")
                       for k, v in sc["verifiers"].items()]) + "\n")
    else:
        md.append("*Not run yet: `19_eval_selfcheck.py`.*\n")
    out = cfg["root"] / "reports" / "RESULTS.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    store.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
