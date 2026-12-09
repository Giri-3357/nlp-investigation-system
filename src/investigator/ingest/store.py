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
"""

FACT_COLUMNS = ["cik", "ticker", "taxonomy", "tag", "label", "unit", "period_start", "period_end", "val",
                "accn", "fy", "fp", "form", "filed", "frame"]


class Store:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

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
                "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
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


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
