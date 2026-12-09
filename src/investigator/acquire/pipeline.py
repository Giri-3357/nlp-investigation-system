"""Step 1 pipeline: decide what to download, download each file once, record provenance.

Re-running is safe: anything already in the manifest (and on disk) is skipped, so an
interrupted download can simply be restarted.
"""
import csv
import hashlib
import re
import time
from collections import Counter

from ..config import absolute_from_root, relative_to_root
from .edgar import EdgarClient, EdgarError, archive_url, base_form, companyfacts_url, select_filings
from .manifest import SEC_TERMS, Manifest

TEXT_EXTENSIONS = {".htm": "html", ".html": "html", ".txt": "txt", ".pdf": "pdf", ".xml": "xml", ".json": "json",
                   ".docx": "docx"}
MANUAL_COLUMNS = ["path", "url", "ticker", "company", "title", "published", "terms_note"]


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def file_format(filename):
    for ext, fmt in TEXT_EXTENSIONS.items():
        if filename.lower().endswith(ext):
            return fmt
    return None


def make_client(cfg, session=None):
    s = cfg["sec"]
    return EdgarClient(s["user_agent"], s.get("min_interval_s", 0.15), s.get("timeout_s", 60),
                       s.get("max_retries", 3), session=session)


def download_corpus(cfg, client, tickers=None, forms=None, max_per_form=None, dry_run=False, log=print):
    c = cfg["corpus"]
    tickers = [t.upper() for t in (tickers or c["tickers"])]
    forms = forms or c["forms"]
    manifest = Manifest(cfg["paths"]["manifest"])
    stats = Counter()

    tmap = client.ticker_map()
    for ticker in tickers:
        if ticker not in tmap:
            log(f"[skip] {ticker}: not found in the SEC ticker file")
            stats["unknown_ticker"] += 1
            continue
        cik, title = tmap[ticker]
        company, rows = client.filings(cik, c["filed_from"])
        company = company or title
        chosen = select_filings(rows, forms, c["filed_from"], c["filed_to"],
                                c.get("include_amendments", True), c.get("eightk_items"))
        if max_per_form:  # quick test runs: newest N per form
            per_form, limited = Counter(), []
            for r in sorted(chosen, key=lambda r: r["filingDate"], reverse=True):
                if per_form[r["form"]] < max_per_form:
                    limited.append(r)
                    per_form[r["form"]] += 1
            chosen = limited
        log(f"{ticker} (CIK {cik}, {company}): {len(chosen)} filings selected")

        ctx = dict(cfg=cfg, client=client, manifest=manifest, ticker=ticker, cik=cik, company=company,
                   dry_run=dry_run, stats=stats, log=log)
        for r in chosen:
            try:
                if base_form(r["form"]) == "8-K":
                    _get_exhibits(r, **ctx)
                else:
                    _get_primary(r, **ctx)
            except EdgarError as e:
                log(f"  [error] {r['form']} {r['accessionNumber']}: {e}")
                stats["errors"] += 1
        if c.get("companyfacts", True):
            try:
                _get_companyfacts(**ctx)
            except EdgarError as e:
                log(f"  [error] companyfacts: {e}")
                stats["errors"] += 1
        if not dry_run:
            manifest.save()  # save after each company, so progress survives interruptions

    stats["requests"] = client.n_requests
    return manifest, stats


def _filing_id(ticker, r):
    return f"{ticker}_{r['form'].replace('/', '')}_{r['filingDate']}_{r['accessionNumber'].replace('-', '')}"


def _have(cfg, manifest, doc_id):
    return doc_id in manifest and absolute_from_root(cfg, manifest.rows[doc_id]["path"]).exists()


def _get_primary(r, cfg, client, manifest, ticker, cik, company, dry_run, stats, log):
    doc_id = _filing_id(ticker, r)
    if _have(cfg, manifest, doc_id):
        stats["already_have"] += 1
        return
    filename = r["primaryDocument"]
    fmt = file_format(filename)
    if fmt is None:
        log(f"  [skip] {doc_id}: unsupported file type {filename}")
        stats["unsupported"] += 1
        return
    url = archive_url(cik, r["accessionNumber"], filename)
    if dry_run:
        log(f"  would download {url}")
        stats["would_download"] += 1
        return
    dest = cfg["paths"]["raw"] / ticker / r["accessionNumber"].replace("-", "") / filename
    sha, size = client.download(url, dest)
    manifest.add(_filing_row(cfg, doc_id, r, ticker, cik, company, url, dest, sha, size, fmt))
    stats["downloaded"] += 1


def _get_exhibits(r, cfg, client, manifest, ticker, cik, company, dry_run, stats, log):
    prefix = _filing_id(ticker, r) + "_"
    if any(doc_id.startswith(prefix) for doc_id in manifest.rows):
        stats["already_have"] += 1
        return
    if dry_run:
        log(f"  would list exhibits of 8-K {r['accessionNumber']} ({r['filingDate']})")
        stats["would_download"] += 1
        return
    exhibits = client.exhibits(cik, r["accessionNumber"], cfg["corpus"].get("eightk_exhibit_prefix", "EX-99"))
    if not exhibits:
        log(f"  [note] 8-K {r['accessionNumber']}: no {cfg['corpus'].get('eightk_exhibit_prefix', 'EX-99')} exhibit")
        stats["no_exhibit"] += 1
    for exhibit_type, filename in exhibits:
        fmt = file_format(filename)
        if fmt is None:
            continue  # images, etc.
        doc_id = prefix + slug(exhibit_type)
        url = archive_url(cik, r["accessionNumber"], filename)
        dest = cfg["paths"]["raw"] / ticker / r["accessionNumber"].replace("-", "") / filename
        sha, size = client.download(url, dest)
        row = _filing_row(cfg, doc_id, r, ticker, cik, company, url, dest, sha, size, fmt)
        row.update(source_type="edgar_exhibit", exhibit_type=exhibit_type)
        manifest.add(row)
        stats["downloaded"] += 1


def _get_companyfacts(cfg, client, manifest, ticker, cik, company, dry_run, stats, log):
    doc_id = f"{ticker}_companyfacts"
    if _have(cfg, manifest, doc_id):
        stats["already_have"] += 1
        return
    url = companyfacts_url(cik)
    if dry_run:
        log(f"  would download {url}")
        stats["would_download"] += 1
        return
    dest = cfg["paths"]["raw"] / ticker / "companyfacts.json"
    sha, size = client.download(url, dest)
    manifest.add({
        "doc_id": doc_id, "source_type": "xbrl_companyfacts", "format": "json", "ticker": ticker, "cik": cik,
        "company": company, "form": "XBRL", "title": f"{company} XBRL company facts", "url": url,
        "path": relative_to_root(cfg, dest), "sha256": sha, "bytes": size, "retrieved_at": now_utc(),
        "terms_note": SEC_TERMS + "; values as filed in XBRL",
    })
    stats["downloaded"] += 1


def _filing_row(cfg, doc_id, r, ticker, cik, company, url, dest, sha, size, fmt):
    return {
        "doc_id": doc_id, "source_type": "edgar_filing", "format": fmt, "ticker": ticker, "cik": cik,
        "company": company, "form": r["form"], "accession": r["accessionNumber"], "filing_date": r["filingDate"],
        "period": r.get("reportDate", ""), "items": r.get("items", ""), "exhibit_type": "",
        "title": f"{company} {r['form']} filed {r['filingDate']}", "url": url,
        "path": relative_to_root(cfg, dest), "sha256": sha, "bytes": size, "retrieved_at": now_utc(),
        "terms_note": SEC_TERMS,
    }


# ------------------------------------------------------------------ manual files (PDFs)
def ensure_manual_template(cfg):
    path = cfg["paths"]["manual_sources"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(MANUAL_COLUMNS)
    return path


def register_manual(cfg, log=print):
    """Add hand-collected files (e.g. annual-report PDFs) listed in data/manual_sources.csv."""
    path = ensure_manual_template(cfg)
    manifest = Manifest(cfg["paths"]["manifest"])
    stats = Counter()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not (row.get("path") or "").strip():
                continue
            file_path = absolute_from_root(cfg, row["path"].strip())
            if not file_path.exists():
                log(f"[missing] {file_path}")
                stats["missing"] += 1
                continue
            fmt = file_format(file_path.name)
            if fmt is None:
                log(f"[skip] unsupported file type: {file_path.name}")
                stats["unsupported"] += 1
                continue
            body = file_path.read_bytes()
            ticker = (row.get("ticker") or "MISC").upper()
            doc_id = f"{ticker}_{fmt}_{slug(row.get('title') or file_path.stem)[:50]}"
            if not row.get("url") or not row.get("terms_note"):
                log(f"[warn] {doc_id}: add the source url and terms_note for provenance")
            manifest.add({
                "doc_id": doc_id, "source_type": "manual", "format": fmt, "ticker": ticker,
                "company": row.get("company") or ticker, "form": "REPORT", "filing_date": row.get("published", ""),
                "title": row.get("title", ""), "url": row.get("url", ""), "path": relative_to_root(cfg, file_path),
                "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body), "retrieved_at": now_utc(),
                "terms_note": row.get("terms_note", ""),
            })
            stats["registered"] += 1
    manifest.save()
    return manifest, stats
