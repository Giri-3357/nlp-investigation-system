"""Corpus statistics and sanity checks: read these before moving on to Phase 2."""
import random
import re
import statistics

from .store import Store

KEY_10K_ITEMS = ["Item 1", "Item 1A", "Item 7", "Item 8"]
ITEM_NUMBER = re.compile(r"Item (\d+[A-C]?)\b")


def _percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def corpus_report(cfg, n_samples=5, seed=13):
    store = Store(cfg["paths"]["database"])
    q = store.query
    r = {
        "documents_by_format": q("SELECT format, COUNT(*) AS n FROM documents GROUP BY format ORDER BY n DESC"),
        "documents_by_form": q("SELECT form, COUNT(*) AS n, SUM(n_chunks) AS chunks FROM documents "
                               "GROUP BY form ORDER BY n DESC"),
        "documents_by_ticker": q("SELECT ticker, COUNT(*) AS n, SUM(n_chunks) AS chunks FROM documents "
                                 "GROUP BY ticker ORDER BY ticker"),
        "empty_documents": q("SELECT doc_id FROM documents WHERE n_chunks = 0"),
        "n_facts": q("SELECT COUNT(*) AS n FROM facts")[0]["n"],
    }

    tokens = {}
    for row in q("SELECT kind, n_tokens FROM chunks"):
        tokens.setdefault(row["kind"], []).append(row["n_tokens"])
    r["chunk_tokens"] = {
        kind: {"count": len(v), "min": min(v), "median": statistics.median(v), "p95": _percentile(v, 0.95), "max": max(v)}
        for kind, v in tokens.items()
    }

    # Did the section splitter find the sections we will query most?
    tenk = q("SELECT doc_id FROM documents WHERE form IN ('10-K', '10-K/A')")
    items = {}
    for row in q("SELECT DISTINCT c.doc_id, c.section FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
                 "WHERE d.form IN ('10-K', '10-K/A')"):
        m = ITEM_NUMBER.search(row["section"])
        if m:
            items.setdefault(row["doc_id"], set()).add(m.group(1))
    r["10k_section_coverage"] = {
        item: f"{sum(1 for d in tenk if item.split()[-1] in items.get(d['doc_id'], set()))}/{len(tenk)}"
        for item in KEY_10K_ITEMS} if tenk else {}

    tenq = q("SELECT doc_id FROM documents WHERE form IN ('10-Q', '10-Q/A')")
    with_mdna = q("SELECT COUNT(DISTINCT c.doc_id) AS n FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
                  "WHERE d.form IN ('10-Q', '10-Q/A') AND c.section LIKE 'Part I Item 2%'")[0]["n"]
    r["10q_mdna_coverage"] = f"{with_mdna}/{len(tenq)} 10-Q documents have Part I Item 2 (MD&A)" if tenq else ""

    # Filings in which no Item section was recognised at all: check their headings by hand.
    r["filings_without_items"] = q(
        "SELECT doc_id, form, n_sections, n_chunks FROM documents WHERE form IN ('10-K', '10-K/A', '10-Q', '10-Q/A') "
        "AND doc_id NOT IN (SELECT doc_id FROM chunks WHERE section LIKE '%Item %') ORDER BY doc_id")

    filings = q("SELECT COUNT(*) AS n, SUM(fiscal_year IS NOT NULL) AS labelled FROM documents "
                "WHERE form IN ('10-K', '10-Q', '10-K/A', '10-Q/A')")[0]
    r["fiscal_labels"] = f"{filings['labelled'] or 0}/{filings['n']} 10-K/10-Q documents have a fiscal-year label"

    ms = [row["ingest_ms"] for row in q("SELECT ingest_ms FROM documents WHERE ingest_ms IS NOT NULL")]
    r["ingest_ms_per_document"] = {"median": statistics.median(ms), "p95": _percentile(ms, 0.95)} if ms else {}

    all_ids = [row["chunk_id"] for row in q("SELECT chunk_id FROM chunks")]
    picked = random.Random(seed).sample(all_ids, min(n_samples, len(all_ids)))
    r["samples"] = [q("SELECT chunk_id, kind, n_tokens, header, body FROM chunks WHERE chunk_id = ?", (cid,))[0]
                    for cid in picked]
    store.close()
    return r
