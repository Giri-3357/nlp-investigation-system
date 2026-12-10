"""Step 2.5: named entities, entity linking, relations and the knowledge graph.

  python -m spacy download en_core_web_sm      # once
  python scripts/07_extract_entities.py        # all text chunks not processed yet (5-15 minutes)
  python scripts/07_extract_entities.py --limit 2000    # quick trial run
  python scripts/07_extract_entities.py --force         # re-process everything
  python scripts/07_extract_entities.py --relations-only  # only re-run the relation patterns (about a minute)

Writes the mentions and relations tables, data/processed/knowledge_graph.graphml,
reports/results/entities.json, and two sheets to label by hand:
reports/results/ner_sample_to_label.csv and relations_sample_to_label.csv.
"""
import argparse
import json

import _bootstrap  # noqa: F401
from investigator.acquire.pipeline import make_client
from investigator.config import load_config
from investigator.ingest.store import Store
from investigator.process.entities import build_alias_table, build_metric_matcher, load_nlp
from investigator.process.extract import (entity_report, export_mention_sample, export_relation_sample,
                                         extract_corpus, recompute_relations)
from investigator.process.relations import build_graph, graph_summary, save_graph


def sec_ticker_file(cfg, refresh=False):
    """The SEC's ticker file (about 10,000 company names) for entity linking, downloaded once."""
    path = cfg["paths"]["raw"] / "sec" / "company_tickers.json"
    if path.exists() and not refresh:
        return path
    try:
        client = make_client(cfg)
        client.download("https://www.sec.gov/files/company_tickers.json", path)
        print(f"Downloaded the SEC ticker file for entity linking: {path}")
    except Exception as e:  # offline: link to the corpus companies only
        print(f"[warn] could not download the SEC ticker file ({e}); linking to corpus companies only")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--force", action="store_true", help="re-process chunks that were already done")
    ap.add_argument("--limit", type=int, help="process at most this many chunks (trial runs)")
    ap.add_argument("--processes", type=int, default=1, help="spaCy worker processes (1 is safest on Windows)")
    ap.add_argument("--refresh-aliases", action="store_true", help="download the SEC ticker file again")
    ap.add_argument("--relations-only", action="store_true",
                    help="recompute relations from the stored mentions (after a change in relations.py)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    store = Store(cfg["paths"]["database"])
    aliases = build_alias_table(store, sec_ticker_file(cfg, args.refresh_aliases),
                                cfg.get("entities", {}).get("extra_aliases"))
    print(f"Alias table: {len(aliases)} company names ({len(aliases.ambiguous)} ambiguous, not linked)")
    if args.relations_only:
        run = recompute_relations(store, aliases)
    else:
        nlp = load_nlp(cfg.get("entities", {}).get("spacy_model", "en_core_web_sm"))
        matchers = build_metric_matcher(nlp, aliases)
        run = extract_corpus(store, nlp, aliases, matchers, force=args.force, limit=args.limit,
                             n_process=args.processes)
    if run["processed"]:
        print(f"Processed {run['processed']} chunks in {run['seconds'] / 60:.1f} min "
              f"({run['processed'] / max(run['seconds'], 1e-9):.0f} chunks/s)")

    r = entity_report(store)
    print("\n== mentions by label")
    for label, n in r["mentions_by_label"].items():
        print(f"  {label:<8} {n}")
    print("  by source: " + ", ".join(f"{k} {v}" for k, v in r["mentions_by_source"].items()))
    print(f"\n== entity linking: {r['org_linked']}/{r['org_mentions']} ORG mentions linked to a CIK "
          f"({r['org_link_rate']:.1%})")
    print(f"  plus {r['org_known_no_cik']} mentions of known companies without a CIK (Samsung, SK hynix ...)")
    print("  most mentioned linked companies:")
    for x in r["top_linked"]:
        print(f"    {x['n']:>6}  {x['norm']} (CIK {x['cik']})")
    print(f"  found only by the gazetteer (the model missed them): {r['linked_only_by_gazetteer']} "
          f"({r['linked_only_by_gazetteer'] / max(r['org_linked'], 1):.1%} of linked mentions)")
    print("  most mentioned in OTHER companies' filings (mentions, number of filers):")
    for x in r["top_linked_by_others"]:
        print(f"    {x['n']:>6}  {x['norm']} ({x['filers']} filers)")
    print("  most frequent UNLINKED organisation names (add aliases or accept as non-companies):")
    for x in r["top_unlinked"]:
        print(f"    {x['n']:>6}  {x['text']}")
    print("\n== metrics and periods")
    print("  " + ", ".join(f"{x['norm']} {x['n']}" for x in r["top_metrics"]))
    print("  " + ", ".join(f"{x['norm']} {x['n']}" for x in r["top_periods"]))

    print("\n== relations")
    for p, n in r["relations_by_predicate"].items():
        print(f"  {p:<14} {n}")
    print(f"  distinct company/person triples: {r['distinct_company_triples']}")
    if r["reports_total"]:
        print(f"  REPORTS facts: {r['reports_total']}; period stated in the sentence: {r['reports_with_period']} "
              f"({r['reports_with_period'] / r['reports_total']:.1%}), only from the chunk header: "
              f"{r['reports_with_header_period_only']}")
        print("  REPORTS by metric: " + ", ".join(f"{x['metric']}/{x['value_kind']} {x['n']}"
                                                 for x in r["reports_by_metric"]))

    g = build_graph(store)
    summary = graph_summary(g)
    r["graph"] = summary
    print(f"\n== knowledge graph: {summary['nodes']} nodes, {summary['edges']} edges "
          f"({summary['edges_seen_in_2plus_filings']} supported by 2+ filings)")
    print("  " + ", ".join(f"{k} {v}" for k, v in summary["edges_by_predicate"].items()))
    print("  best-supported edges (filings / sentences):")
    for t in summary["top_triples"]:
        print(f"    {t['filings']:>4} / {t['sentences']:<5} {t['subject']} --{t['predicate']}--> {t['object']}")

    results = cfg["root"] / "reports" / "results"
    save_graph(g, cfg["paths"]["processed"] / "knowledge_graph.graphml")
    n1 = export_mention_sample(store, results / "ner_sample_to_label.csv")
    n2 = export_relation_sample(store, results / "relations_sample_to_label.csv")
    (results / "entities.json").write_text(json.dumps(r, indent=2, default=str), encoding="utf-8")
    store.close()
    print(f"\nLabel by hand: {n1} mentions -> {results / 'ner_sample_to_label.csv'}")
    print(f"               {n2} relations -> {results / 'relations_sample_to_label.csv'}")
    print("Then run: python scripts/08_score_labels.py")


if __name__ == "__main__":
    main()
