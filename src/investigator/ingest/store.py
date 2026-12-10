"""SQLite store for documents, chunks and XBRL facts (Step 2.6).

Incremental by design (Step 2.7): a document is identified by doc_id and versioned by
the SHA-256 of its raw bytes. Unchanged documents are skipped; changed ones replace
their old chunks in one transaction; nothing else is touched.
"""
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    format TEXT, source_type TEXT,
    ticker TEXT, cik INTEGER, company TEXT,
    form TEXT, accession TEXT, exhibit_type TEXT,
    filing_date TEXT, period TEXT, fiscal_year INTEGER, fiscal_period TEXT,
    title TEXT, url TEXT, path TEXT,
    n_sections INTEGER, n_chunks INTEGER, n_chars INTEGER,
    ingest_ms REAL, pipeline_version TEXT, ingested_at TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id),
    seq INTEGER, section TEXT, page INTEGER, kind TEXT,
    n_tokens INTEGER, header TEXT, body TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS facts (
    source_doc TEXT NOT NULL,
    cik INTEGER, ticker TEXT, taxonomy TEXT, tag TEXT, label TEXT, unit TEXT,
    period_start TEXT, period_end TEXT, val REAL,
    accn TEXT, fy INTEGER, fp TEXT, form TEXT, filed TEXT, frame TEXT
);
CREATE INDEX IF NOT EXISTS idx_facts_key ON facts(cik, tag, period_end);
CREATE INDEX IF NOT EXISTS idx_facts_accn ON facts(accn);

-- Phase 2a, Step 2.4: MinHash signatures (cached, recomputed only when the text changes)
CREATE TABLE IF NOT EXISTS minhash (
    item_id TEXT NOT NULL, level TEXT NOT NULL,        -- level: 'doc' or 'chunk'
    content_crc INTEGER NOT NULL, sig BLOB NOT NULL,
    PRIMARY KEY (item_id, level)
);
-- Step 2.4 results: every item that has at least one (near-)duplicate
CREATE TABLE IF NOT EXISTS duplicates (
    level TEXT NOT NULL, item_id TEXT NOT NULL, group_id INTEGER NOT NULL,
    canonical_id TEXT NOT NULL, similarity REAL, exact INTEGER,
    PRIMARY KEY (level, item_id)
);
CREATE INDEX IF NOT EXISTS idx_duplicates_group ON duplicates(level, group_id);

-- Phase 2b, Step 2.5: entity mentions (char offsets into chunks.body) and relation triples
CREATE TABLE IF NOT EXISTS mentions (
    chunk_id TEXT NOT NULL, start_char INTEGER, end_char INTEGER,
    label TEXT, text TEXT, norm TEXT, cik INTEGER, source TEXT
);
CREATE INDEX IF NOT EXISTS idx_mentions_chunk ON mentions(chunk_id);
CREATE INDEX IF NOT EXISTS idx_mentions_label_norm ON mentions(label, norm);
CREATE INDEX IF NOT EXISTS idx_mentions_cik ON mentions(cik);
CREATE TABLE IF NOT EXISTS relations (
    subject TEXT, subject_cik INTEGER, predicate TEXT, object TEXT, object_cik INTEGER,
    value REAL, unit TEXT, value_kind TEXT, period TEXT, context_period TEXT, basis TEXT, qualifier TEXT,
    chunk_id TEXT, sentence TEXT, method TEXT
);
CREATE INDEX IF NOT EXISTS idx_relations_predicate ON relations(predicate);
CREATE INDEX IF NOT EXISTS idx_relations_subject ON relations(subject_cik);
CREATE INDEX IF NOT EXISTS idx_relations_chunk ON relations(chunk_id);
CREATE TABLE IF NOT EXISTS entity_runs (chunk_id TEXT PRIMARY KEY, version TEXT, content_crc INTEGER);

-- Phase 3, Step 3.2: chunk embeddings (float16, L2-normalised), one row per chunk and model
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id TEXT NOT NULL, model TEXT NOT NULL, content_crc INTEGER NOT NULL, vec BLOB NOT NULL,
    PRIMARY KEY (chunk_id, model)
);

-- Step 5: contradictions between documents (numeric and textual)
CREATE TABLE IF NOT EXISTS contradictions (
    kind TEXT, label TEXT, ticker TEXT, metric TEXT, period_a TEXT, period_b TEXT,
    value_a REAL, value_b REAL, rel_diff REAL, source_a TEXT, source_b TEXT,
    chunk_a TEXT, chunk_b TEXT, sentence_a TEXT, sentence_b TEXT, score REAL, explanation TEXT
);
CREATE INDEX IF NOT EXISTS idx_contradictions_ticker ON contradictions(ticker, metric);
"""

# Columns added after Phase 1. Existing databases get them through _migrate().
MIGRATIONS = {
    "documents": [("doc_class", "TEXT"), ("class_conf", "REAL")],
}

DOC_COLUMNS = ["doc_id", "sha256", "format", "source_type", "ticker", "cik", "company", "form", "accession",
               "exhibit_type", "filing_date", "period", "fiscal_year", "fiscal_period", "title", "url", "path",
               "n_sections", "n_chunks", "n_chars", "ingest_ms", "pipeline_version", "ingested_at"]
FACT_COLUMNS = ["cik", "ticker", "taxonomy", "tag", "label", "unit", "period_start", "period_end", "val",
                "accn", "fy", "fp", "form", "filed", "frame"]


class Store:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self):
        """Add new columns to an existing database without touching its data."""
        for table, columns in MIGRATIONS.items():
            have = {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})")}
            for name, sql_type in columns:
                if name not in have:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
        self.conn.commit()

    def close(self):
        self.conn.close()

    def status(self, doc_id, sha256):
        row = self.conn.execute("SELECT sha256 FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if row is None:
            return "new"
        return "unchanged" if row["sha256"] == sha256 else "changed"

    def fiscal_for_accession(self, accession):
        """(fiscal_year, fiscal_period) of a filing, read from the XBRL facts it reported."""
        if not accession:
            return None
        row = self.conn.execute(
            "SELECT fy, fp, COUNT(*) AS n FROM facts WHERE accn = ? AND fy IS NOT NULL "
            "GROUP BY fy, fp ORDER BY n DESC LIMIT 1", (accession,)).fetchone()
        return (row["fy"], row["fp"]) if row else None

    def replace_document(self, doc, chunks, fiscal=None, ingest_ms=None, pipeline_version=""):
        m = doc.meta
        fy, fp = fiscal if fiscal else (None, None)
        with self.conn:  # one transaction: all or nothing
            self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
            self.conn.execute("DELETE FROM facts WHERE source_doc = ?", (doc.doc_id,))
            self.conn.execute(
                f"INSERT OR REPLACE INTO documents ({','.join(DOC_COLUMNS)}) VALUES ({','.join('?' * len(DOC_COLUMNS))})",
                (doc.doc_id, m.get("sha256", ""), doc.format, m.get("source_type"), m.get("ticker"),
                 _int(m.get("cik")), m.get("company"), m.get("form"), m.get("accession") or None,
                 m.get("exhibit_type") or None, m.get("filing_date") or None, m.get("period") or None, fy, fp,
                 doc.title, m.get("url"), m.get("path"), len(doc.sections), len(chunks), doc.n_chars,
                 ingest_ms, pipeline_version, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            self.conn.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
                [(c.chunk_id, c.doc_id, c.seq, c.section, c.page, c.kind, c.n_tokens, c.header, c.body)
                 for c in chunks])
            if doc.facts:
                self.conn.executemany(
                    f"INSERT INTO facts VALUES ({','.join('?' * (len(FACT_COLUMNS) + 1))})",
                    [(doc.doc_id, *[f.get(k) for k in FACT_COLUMNS]) for f in doc.facts])

    def query(self, sql, params=()):
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def document_texts(self, max_words=None, exclude_formats=("json",)):
        """{doc_id: text}: chunk bodies in reading order (optionally only the first max_words words).

        Consecutive chunks overlap by a few sentences; that is harmless for classification
        and for shingle-based duplicate detection (shingles are a set).
        """
        placeholders = ",".join("?" * len(exclude_formats)) or "''"
        rows = self.conn.execute(
            f"SELECT c.doc_id, c.body FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
            f"WHERE d.format NOT IN ({placeholders}) ORDER BY c.doc_id, c.seq", tuple(exclude_formats))
        texts, counts = {}, {}
        for doc_id, body in rows:
            if max_words and counts.get(doc_id, 0) >= max_words:
                continue
            words = body.split()
            if max_words:
                words = words[: max_words - counts.get(doc_id, 0)]
            texts.setdefault(doc_id, []).append(" ".join(words))
            counts[doc_id] = counts.get(doc_id, 0) + len(words)
        return {d: "\n".join(parts) for d, parts in texts.items()}


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
