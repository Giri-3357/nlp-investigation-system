"""Step 2.5 runner: entities + relations over all text chunks, incremental and resumable.

Only text chunks are processed: table rows and XBRL fact sentences are already structured.
Each chunk is marked in `entity_runs` with ENTITY_VERSION and a checksum of its text, so a
re-run only handles new or changed chunks, and an interrupted run continues where it
stopped (results are saved in batches). Results of chunks that no longer exist are removed.
"""
import csv
import random
import time
import zlib

from .entities import ENTITY_VERSION, extract_mentions
from .relations import extract_relations


def crc(text):
    return zlib.crc32(text.encode("utf-8"))


def remove_orphans(store):
    """Mentions and relations of chunks deleted by a re-ingest."""
    with store.conn:
        n = 0
        for table in ("mentions", "relations", "entity_runs"):
            n += store.conn.execute(f"DELETE FROM {table} WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks)").rowcount
    return n


def chunks_to_process(store, force=False, limit=None):
    rows = store.query("SELECT c.chunk_id, c.body, c.header, d.company, d.cik, d.ticker FROM chunks c "
                       "JOIN documents d ON d.doc_id = c.doc_id WHERE c.kind = 'text' ORDER BY c.chunk_id")
    if not force:
        done = {(r["chunk_id"], r["content_crc"]) for r in
                store.query("SELECT chunk_id, content_crc FROM entity_runs WHERE version = ?", (ENTITY_VERSION,))}
        rows = [r for r in rows if (r["chunk_id"], crc(r["body"])) not in done]
    return rows[:limit] if limit else rows


def _save(store, batch):
    ids = [(row["chunk_id"],) for row, _, _ in batch]
    with store.conn:
        store.conn.executemany("DELETE FROM mentions WHERE chunk_id = ?", ids)
        store.conn.executemany("DELETE FROM relations WHERE chunk_id = ?", ids)
        store.conn.executemany(
            "INSERT INTO mentions VALUES (?,?,?,?,?,?,?,?)",
            [(row["chunk_id"], m["start"], m["end"], m["label"], m["text"], m["norm"], m["cik"], m["source"])
             for row, mentions, _ in batch for m in mentions])
        store.conn.executemany(
            "INSERT INTO relations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(r["subject"], r["subject_cik"], r["predicate"], r["object"], r["object_cik"], r["value"], r["unit"],
              r["value_kind"], r["period"], r["context_period"], r["basis"], r["qualifier"], row["chunk_id"],
              r["sentence"], r["method"])
             for row, _, rels in batch for r in rels])
        store.conn.executemany("INSERT OR REPLACE INTO entity_runs VALUES (?, ?, ?)",
                               [(row["chunk_id"], ENTITY_VERSION, crc(row["body"])) for row, _, _ in batch])


def extract_corpus(store, nlp, aliases, matchers, force=False, limit=None, batch_size=256, n_process=1,
                   save_every=2000, log=print):
    removed = remove_orphans(store)
    if removed:
        log(f"Removed {removed} results of chunks that no longer exist")
    rows = chunks_to_process(store, force, limit)
    log(f"{len(rows)} text chunks to process (version {ENTITY_VERSION})")
    if not rows:
        return {"processed": 0, "seconds": 0.0}
    t0, batch, done = time.perf_counter(), [], 0
    stream = ((r["body"], r) for r in rows)
    for doc, row in nlp.pipe(stream, as_tuples=True, batch_size=batch_size, n_process=n_process):
        mentions = extract_mentions(doc, aliases, matchers)
        filer_cik = row["cik"] or aliases.ticker_to_cik.get((row["ticker"] or "").upper())   # manual PDFs
        rels = extract_relations(row["body"], mentions, row["company"], filer_cik, row["header"])
        batch.append((row, mentions, rels))
        if len(batch) >= save_every:
            _save(store, batch)
            done += len(batch)
            batch = []
            rate = done / (time.perf_counter() - t0)
            log(f"  {done}/{len(rows)} chunks ({rate:.0f}/s, about {(len(rows) - done) / rate / 60:.1f} min left)")
    if batch:
        _save(store, batch)
        done += len(batch)
    return {"processed": done, "seconds": time.perf_counter() - t0}


def recompute_relations(store, aliases, batch=5000, log=print):
    """Re-run only the relation patterns on the stored mentions (after a change in relations.py):
    about a minute, instead of running spaCy again over every chunk."""
    rows = store.query("SELECT c.chunk_id, c.body, c.header, d.company, d.cik, d.ticker FROM chunks c "
                       "JOIN documents d ON d.doc_id = c.doc_id JOIN entity_runs e ON e.chunk_id = c.chunk_id "
                       "WHERE c.kind = 'text' ORDER BY c.chunk_id")
    log(f"Recomputing relations for {len(rows)} chunks from stored mentions")
    t0, done = time.perf_counter(), 0
    for start in range(0, len(rows), batch):
        part = rows[start:start + batch]
        ids = [r["chunk_id"] for r in part]
        ments = {}
        for m in store.query(f"SELECT * FROM mentions WHERE chunk_id IN ({','.join('?' * len(ids))}) "
                             f"ORDER BY chunk_id, start_char", tuple(ids)):
            ments.setdefault(m["chunk_id"], []).append(
                {"start": m["start_char"], "end": m["end_char"], "label": m["label"], "text": m["text"],
                 "norm": m["norm"], "cik": m["cik"], "source": m["source"]})
        out = []
        for r in part:
            filer_cik = r["cik"] or aliases.ticker_to_cik.get((r["ticker"] or "").upper())
            out.append((r, None, extract_relations(r["body"], ments.get(r["chunk_id"], []), r["company"], filer_cik,
                                                   r["header"])))
        with store.conn:
            store.conn.executemany("DELETE FROM relations WHERE chunk_id = ?", [(r["chunk_id"],) for r in part])
            store.conn.executemany(
                "INSERT INTO relations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(x["subject"], x["subject_cik"], x["predicate"], x["object"], x["object_cik"], x["value"], x["unit"],
                  x["value_kind"], x["period"], x["context_period"], x["basis"], x["qualifier"], r["chunk_id"],
                  x["sentence"], x["method"]) for r, _, rels in out for x in rels])
        done += len(part)
        log(f"  {done}/{len(rows)} chunks")
    return {"processed": done, "seconds": time.perf_counter() - t0}


# ------------------------------------------------------------------ statistics
def entity_report(store, top=15):
    q = store.query
    r = {
        "mentions_by_label": {x["label"]: x["n"] for x in
                              q("SELECT label, COUNT(*) AS n FROM mentions GROUP BY label ORDER BY n DESC")},
        "mentions_by_source": {x["source"]: x["n"] for x in
                               q("SELECT source, COUNT(*) AS n FROM mentions GROUP BY source ORDER BY n DESC")},
        "org_mentions": q("SELECT COUNT(*) AS n FROM mentions WHERE label = 'ORG'")[0]["n"],
        "org_linked": q("SELECT COUNT(*) AS n FROM mentions WHERE label = 'ORG' AND cik IS NOT NULL")[0]["n"],
        "top_linked": q("SELECT norm, cik, COUNT(*) AS n FROM mentions WHERE label = 'ORG' AND cik IS NOT NULL "
                        "GROUP BY cik ORDER BY n DESC LIMIT ?", (top,)),
        "top_linked_by_others": q("SELECT m.norm, m.cik, COUNT(*) AS n, COUNT(DISTINCT d.cik) AS filers FROM mentions m "
                                  "JOIN chunks c ON c.chunk_id = m.chunk_id JOIN documents d ON d.doc_id = c.doc_id "
                                  "WHERE m.label = 'ORG' AND m.cik IS NOT NULL AND m.cik != d.cik "
                                  "GROUP BY m.cik ORDER BY n DESC LIMIT ?", (top,)),
        "linked_only_by_gazetteer": q("SELECT COUNT(*) AS n FROM mentions WHERE source = 'gazetteer' "
                                      "AND cik IS NOT NULL")[0]["n"],
        "org_known_no_cik": q("SELECT COUNT(*) AS n FROM mentions WHERE label = 'ORG' AND cik IS NULL "
                              "AND source != 'model'")[0]["n"],
        "top_unlinked": q("SELECT text, COUNT(*) AS n FROM mentions WHERE label = 'ORG' AND cik IS NULL "
                          "AND source = 'model' GROUP BY lower(text) ORDER BY n DESC LIMIT ?", (top,)),
        "top_metrics": q("SELECT norm, COUNT(*) AS n FROM mentions WHERE label = 'METRIC' GROUP BY norm "
                         "ORDER BY n DESC LIMIT ?", (top,)),
        "top_periods": q("SELECT norm, COUNT(*) AS n FROM mentions WHERE label = 'PERIOD' GROUP BY norm "
                         "ORDER BY n DESC LIMIT ?", (top,)),
        "relations_by_predicate": {x["predicate"]: x["n"] for x in
                                   q("SELECT predicate, COUNT(*) AS n FROM relations GROUP BY predicate ORDER BY n DESC")},
        "distinct_company_triples": q("SELECT COUNT(*) AS n FROM (SELECT DISTINCT subject, predicate, object FROM relations "
                                      "WHERE predicate != 'REPORTS')")[0]["n"],
        "reports_total": q("SELECT COUNT(*) AS n FROM relations WHERE predicate = 'REPORTS'")[0]["n"],
        "reports_with_period": q("SELECT COUNT(*) AS n FROM relations WHERE predicate = 'REPORTS' "
                                 "AND period IS NOT NULL")[0]["n"],
        "reports_with_header_period_only": q("SELECT COUNT(*) AS n FROM relations WHERE predicate = 'REPORTS' "
                                             "AND period IS NULL AND context_period IS NOT NULL")[0]["n"],
        "reports_by_metric": q("SELECT object AS metric, value_kind, COUNT(*) AS n FROM relations "
                               "WHERE predicate = 'REPORTS' GROUP BY object, value_kind ORDER BY n DESC LIMIT ?", (top,)),
    }
    r["org_link_rate"] = r["org_linked"] / r["org_mentions"] if r["org_mentions"] else 0.0
    return r


# ------------------------------------------------------------------ labelling sheets
def _context(body, start, end, width=110):
    left = body[max(0, start - width):start].replace("\n", " ")
    right = body[end:end + width].replace("\n", " ")
    return f"...{left}[[{body[start:end]}]]{right}..."


def _sample_unique(rng, candidates, n, fetch, key):
    """Random rows without repeating the same evidence twice: about half of the chunks are near-duplicates
    (Step 2.4), and labelling the same risk-factor sentence from five 10-Ks wastes labels."""
    rng.shuffle(candidates)
    picked, seen = [], set()
    for c in candidates:
        row = fetch(c["rid"])
        k = key(row)
        if k in seen:
            continue
        seen.add(k)
        picked.append(row)
        if len(picked) == n:
            break
    return picked


def export_mention_sample(store, path, per_label=None, seed=13):
    """Stratified random mentions for precision labelling: fill 'correct (y/n)' and, if wrong, 'right label'."""
    per_label = per_label or {"ORG": 30, "PERSON": 10, "GPE": 10, "PRODUCT": 10, "METRIC": 10, "PERIOD": 15,
                              "MONEY": 5}
    rng = random.Random(seed)
    fetch = lambda rid: store.query("SELECT m.*, c.body FROM mentions m JOIN chunks c ON c.chunk_id = m.chunk_id "
                                    "WHERE m.rowid = ?", (rid,))[0]
    rows = []
    for label, n in per_label.items():
        candidates = store.query("SELECT rowid AS rid FROM mentions WHERE label = ?", (label,))
        for m in _sample_unique(rng, candidates, n, fetch,
                                lambda m: (m["text"], _context(m["body"], m["start_char"], m["end_char"]))):
            rows.append([m["chunk_id"], m["label"], m["source"], m["text"], m["norm"] or "", m["cik"] or "",
                         _context(m["body"], m["start_char"], m["end_char"]), "", ""])
    _write(path, ["chunk_id", "label", "source", "text", "normalised", "cik", "context", "correct (y/n)",
                  "right label"], rows)
    return len(rows)


def export_relation_sample(store, path, per_predicate=10, seed=13):
    rng = random.Random(seed)
    fetch = lambda rid: store.query("SELECT * FROM relations WHERE rowid = ?", (rid,))[0]
    rows = []
    for (predicate,) in store.conn.execute("SELECT DISTINCT predicate FROM relations ORDER BY predicate").fetchall():
        candidates = store.query("SELECT rowid AS rid FROM relations WHERE predicate = ?", (predicate,))
        for r in _sample_unique(rng, candidates, per_predicate, fetch,
                                lambda r: (r["subject"], r["object"], r["sentence"])):
            value = "" if r["value"] is None else f"{r['value']:g} {r['unit'] or ''} ({r['value_kind'] or ''})"
            if r["qualifier"]:
                value = (value + " " + r["qualifier"]).strip()
            period = r["period"] or (f"filing: {r['context_period']}" if r["context_period"] else "")
            rows.append([r["chunk_id"], r["subject"], r["predicate"], r["object"], value, period, r["sentence"], ""])
    _write(path, ["chunk_id", "subject", "predicate", "object", "value", "period", "sentence", "correct (y/n)"], rows)
    return len(rows)


def _write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:     # utf-8-sig: opens cleanly in Excel
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
