"""The manifest: one row per raw file, recording where it came from (provenance).

It is the single source of truth for the corpus. Ingestion reads it; the datasheet
summarises it; citations point back to its URLs. Commit it to git.
"""
import csv
from pathlib import Path

COLUMNS = [
    "doc_id", "source_type", "format", "ticker", "cik", "company", "form", "accession",
    "filing_date", "period", "items", "exhibit_type", "title", "url", "path",
    "sha256", "bytes", "retrieved_at", "terms_note",
]

SEC_TERMS = ("Public SEC EDGAR filing, accessed under the SEC fair-access policy; "
             "authored by the filer, cite by accession number")


class Manifest:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = {}
        if self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.rows[row["doc_id"]] = row

    def __contains__(self, doc_id):
        return doc_id in self.rows

    def __len__(self):
        return len(self.rows)

    def add(self, row):
        unknown = set(row) - set(COLUMNS)
        if unknown:
            raise KeyError(f"Unknown manifest columns: {sorted(unknown)}")
        if not row.get("doc_id"):
            raise ValueError("doc_id is required")
        self.rows[row["doc_id"]] = {c: "" if row.get(c) is None else str(row.get(c)) for c in COLUMNS}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            for doc_id in sorted(self.rows):
                writer.writerow(self.rows[doc_id])
        tmp.replace(self.path)  # atomic: a crash never leaves a half-written manifest

    def __iter__(self):
        return iter(self.rows.values())
