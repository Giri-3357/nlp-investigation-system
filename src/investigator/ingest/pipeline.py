"""Step 2 pipeline: manifest -> parse -> chunk -> store, one document at a time.

`add_document()` is the incremental entry point required by requirement A: it touches
only the document it is given. `ingest()` simply calls it for every manifest row.
"""
import csv
import time
from collections import Counter

from ..acquire.edgar import base_form
from ..acquire.manifest import Manifest
from .chunker import Chunker, TokenCounter
from .parsers import parse_document
from .store import Store


def period_label(meta, fiscal):
    """'FY2024', 'Q2 FY2024', or a date when no fiscal label is known."""
    if meta.get("source_type") == "xbrl_companyfacts":
        return ""
    if fiscal and fiscal[0]:
        fy, fp = fiscal
        return f"FY{fy}" if fp in (None, "", "FY") else f"{fp} FY{fy}"
    if base_form(meta.get("form", "")) == "8-K" or not meta.get("period"):
        return f"filed {meta['filing_date']}" if meta.get("filing_date") else ""
    return f"period ending {meta['period']}"


class Ingestor:
    def __init__(self, cfg):
        self.cfg = cfg
        chunk_cfg = dict(cfg["chunking"])
        counter = TokenCounter(chunk_cfg.pop("tokenizer", None))
        self.chunker = Chunker(counter=counter, **chunk_cfg)
        self.store = Store(cfg["paths"]["database"])
        self.version = cfg["project"].get("pipeline_version", "")

    def close(self):
        self.store.close()

    def add_document(self, meta, force=False):
        """Parse, chunk and store one manifest row. Returns (status, n_chunks, ms)."""
        status = self.store.status(meta["doc_id"], meta["sha256"])
        if status == "unchanged":
            if not force:
                return "unchanged", 0, 0.0
            status = "reprocessed"
        t0 = time.perf_counter()
        doc = parse_document(meta, self.cfg)
        fiscal = self.store.fiscal_for_accession(meta.get("accession"))
        chunks = self.chunker.chunk_document(doc, period_label(meta, fiscal))
        ms = (time.perf_counter() - t0) * 1000
        self.store.replace_document(doc, chunks, fiscal, ms, self.version)
        return status, len(chunks), ms


def ingest(cfg, doc_ids=None, force=False, log=print):
    manifest = Manifest(cfg["paths"]["manifest"])
    rows = [r for r in manifest if not doc_ids or r["doc_id"] in doc_ids]
    # XBRL facts first: they supply the fiscal-year labels used in other documents' headers.
    rows.sort(key=lambda r: (r["source_type"] != "xbrl_companyfacts", r["doc_id"]))

    ingestor = Ingestor(cfg)
    stats, errors = Counter(), []
    try:
        for meta in rows:
            try:
                status, n_chunks, ms = ingestor.add_document(meta, force=force)
            except Exception as e:  # one bad file must not stop the run
                errors.append({"doc_id": meta["doc_id"], "path": meta["path"], "error": f"{type(e).__name__}: {e}"})
                stats["errors"] += 1
                log(f"[error] {meta['doc_id']}: {type(e).__name__}: {e}")
                continue
            stats[status] += 1
            if status != "unchanged":
                log(f"[{status}] {meta['doc_id']}: {n_chunks} chunks in {ms:.0f} ms")
    finally:
        ingestor.close()

    err_path = cfg["paths"]["ingest_errors"]
    err_path.parent.mkdir(parents=True, exist_ok=True)
    with open(err_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["doc_id", "path", "error"])
        writer.writeheader()
        writer.writerows(errors)
    return stats
