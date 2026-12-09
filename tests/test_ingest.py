"""End to end on the fake SEC server: download -> manifest -> ingest -> SQLite, then incremental updates."""
import csv
import hashlib
import shutil

from conftest import ACC_10K

from investigator.acquire.manifest import Manifest
from investigator.acquire.pipeline import download_corpus, make_client, register_manual
from investigator.config import absolute_from_root, load_config
from investigator.ingest.inspect import corpus_report
from investigator.ingest.pipeline import Ingestor, ingest
from investigator.ingest.store import Store

QUIET = lambda *_: None  # noqa: E731


def _build(project, fake_session, fixtures_dir):
    cfg = load_config(project)
    download_corpus(cfg, make_client(cfg, session=fake_session), log=QUIET)
    # one hand-collected PDF, registered the documented way
    pdf_dir = cfg["root"] / "data" / "raw" / "manual"
    pdf_dir.mkdir(parents=True)
    shutil.copy(fixtures_dir / "sample_report.pdf", pdf_dir / "acme_annual_report_2023.pdf")
    with open(cfg["paths"]["manual_sources"], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "url", "ticker", "company", "title", "published", "terms_note"])
        w.writerow(["data/raw/manual/acme_annual_report_2023.pdf", "https://example.com/ar2023.pdf", "ACME",
                    "ACME CORP", "Acme Annual Report 2023", "2024-03-30", "Investor relations site; research use"])
    register_manual(cfg, log=QUIET)
    return cfg


def test_ingest_all_formats(project, fake_session, fixtures_dir):
    cfg = _build(project, fake_session, fixtures_dir)
    stats = ingest(cfg, log=QUIET)
    assert stats["new"] == 8 and not stats.get("errors")

    store = Store(cfg["paths"]["database"])
    formats = {r["format"] for r in store.query("SELECT DISTINCT format FROM documents")}
    assert formats == {"html", "pdf", "json"}                       # three source types
    assert store.query("SELECT COUNT(*) AS n FROM facts")[0]["n"] == 9

    tenk_id = f"ACME_10-K_2024-02-21_{ACC_10K.replace('-', '')}"
    doc = store.query("SELECT fiscal_year, fiscal_period FROM documents WHERE doc_id = ?", (tenk_id,))[0]
    assert (doc["fiscal_year"], doc["fiscal_period"]) == (2023, "FY")   # label taken from the XBRL facts
    headers = {r["header"] for r in store.query("SELECT header FROM chunks WHERE doc_id = ?", (tenk_id,))}
    assert "[ACME CORP | 10-K | FY2023 | Part II Item 7]" in headers

    pdf_pages = store.query("SELECT DISTINCT page FROM chunks c JOIN documents d USING (doc_id) WHERE d.format = 'pdf'")
    assert sorted(r["page"] for r in pdf_pages) == [1, 2, 3, 4]       # page numbers kept for citations
    store.close()


def test_rerun_is_incremental_and_changes_are_picked_up(project, fake_session, fixtures_dir):
    cfg = _build(project, fake_session, fixtures_dir)
    ingest(cfg, log=QUIET)
    assert ingest(cfg, log=QUIET)["unchanged"] == 8                   # nothing re-processed

    # A document changes on disk: update its file and manifest hash, re-ingest -> only it is replaced.
    manifest = Manifest(cfg["paths"]["manifest"])
    row = manifest.rows["ACME_companyfacts"]
    path = absolute_from_root(cfg, row["path"])
    path.write_text(path.read_text(encoding="utf-8").replace("26974000000", "26975000000"), encoding="utf-8")
    row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.save()
    stats = ingest(cfg, log=QUIET)
    assert stats["changed"] == 1 and stats["unchanged"] == 7

    store = Store(cfg["paths"]["database"])
    assert store.query("SELECT COUNT(*) AS n FROM facts")[0]["n"] == 9  # old facts replaced, not duplicated
    assert store.query("SELECT COUNT(*) AS n FROM facts WHERE val = 26975000000")[0]["n"] == 1
    store.close()


def test_add_single_document(project, fake_session, fixtures_dir):
    cfg = _build(project, fake_session, fixtures_dir)
    ingest(cfg, log=QUIET)
    row = dict(Manifest(cfg["paths"]["manifest"]).rows["ACME_pdf_acme-annual-report-2023"])
    ingestor = Ingestor(cfg)
    try:
        assert ingestor.add_document(row)[0] == "unchanged"
        status, n_chunks, ms = ingestor.add_document(row, force=True)
        assert status == "reprocessed" and n_chunks > 0 and ms > 0    # forced re-processing of one file only
    finally:
        ingestor.close()


def test_inspect_report(project, fake_session, fixtures_dir):
    cfg = _build(project, fake_session, fixtures_dir)
    ingest(cfg, log=QUIET)
    r = corpus_report(cfg, n_samples=3)
    assert r["10k_section_coverage"]["Item 7"] == "3/3"
    assert len(r["samples"]) == 3
    assert r["filings_without_items"] == []
    assert r["10q_mdna_coverage"].startswith("1/1")
    assert "2/4" in r["fiscal_labels"]   # 10-K FY2023 and 10-Q Q1 have XBRL facts; the 2021 10-K and 10-K/A do not
