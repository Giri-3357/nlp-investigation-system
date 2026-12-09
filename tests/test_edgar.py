import hashlib
import time

import pytest
from conftest import ACC_8K, ACC_10K, FakeSession, edgar_routes

from investigator.acquire.edgar import EdgarClient, select_filings
from investigator.acquire.manifest import Manifest
from investigator.acquire.pipeline import download_corpus, make_client
from investigator.config import absolute_from_root, load_config


def test_user_agent_is_required():
    with pytest.raises(ValueError):
        EdgarClient("CHANGE ME your.email@example.com")
    with pytest.raises(ValueError):
        EdgarClient("no email here")


def test_rate_limit_refuses_too_fast_settings():
    with pytest.raises(ValueError):
        EdgarClient("A B a@b.c", min_interval_s=0.05)


def test_requests_are_spaced_out():
    client = EdgarClient("A B a@b.c", min_interval_s=0.1, session=FakeSession(edgar_routes()))
    t0 = time.monotonic()
    for _ in range(3):
        client.ticker_map()
    assert time.monotonic() - t0 >= 0.2  # 3 requests -> at least 2 waits


def test_user_agent_header_is_sent():
    session = FakeSession(edgar_routes())
    EdgarClient("Jane Doe jane@uni.edu", session=session)
    assert session.headers["User-Agent"] == "Jane Doe jane@uni.edu"


def test_filings_reads_older_pages_only_when_needed():
    session = FakeSession(edgar_routes())
    client = EdgarClient("A B a@b.c", min_interval_s=0.1, session=session)
    name, rows = client.filings(1234567, filed_from="2021-01-01")
    assert name == "ACME CORP"
    assert any(r["filingDate"] == "2021-02-20" for r in rows)          # from page 001
    assert not any("submissions-002" in u for u in session.requested)   # page 002 ends in 2014


def test_select_filings_applies_forms_dates_items_and_amendments():
    client = EdgarClient("A B a@b.c", min_interval_s=0.1, session=FakeSession(edgar_routes()))
    _, rows = client.filings(1234567, filed_from="2021-01-01")
    chosen = select_filings(rows, ["10-K", "10-Q", "8-K"], "2021-01-01", "2025-06-30", True, ["2.02"])
    forms = sorted(r["form"] for r in chosen)
    assert forms == ["10-K", "10-K", "10-K/A", "10-Q", "8-K"]         # no Form 4, no 2019 10-K, no CEO 8-K
    no_amend = select_filings(rows, ["10-K"], "2021-01-01", "2025-06-30", False, None)
    assert all(not r["form"].endswith("/A") for r in no_amend)


def test_exhibits_found_from_index_page():
    client = EdgarClient("A B a@b.c", min_interval_s=0.1, session=FakeSession(edgar_routes()))
    found = client.exhibits(1234567, ACC_8K)
    assert found == [("EX-99.1", "acme-ex991.htm"), ("EX-99.2", "acme-ex992.htm")]


def test_download_corpus_end_to_end_and_rerun_is_idempotent(project, fake_session):
    cfg = load_config(project)
    client = make_client(cfg, session=fake_session)
    manifest, stats = download_corpus(cfg, client, log=lambda *_: None)

    ids = sorted(r["doc_id"] for r in manifest)
    assert f"ACME_10-K_2024-02-21_{ACC_10K.replace('-', '')}" in ids
    assert any(i.endswith("_ex-99-1") for i in ids) and any(i.endswith("_ex-99-2") for i in ids)
    assert "ACME_companyfacts" in ids
    assert any("_10-KA_" in i for i in ids)
    assert stats["downloaded"] == len(ids) == 7   # 2 x 10-K, 10-K/A, 10-Q, 2 exhibits, company facts

    for row in manifest:                          # provenance: file exists and hash matches
        data = absolute_from_root(cfg, row["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
        assert row["url"].startswith("https://") and row["retrieved_at"] and row["terms_note"]

    n_before = client.n_requests
    manifest2, stats2 = download_corpus(cfg, client, log=lambda *_: None)
    assert stats2["downloaded"] == 0 and len(manifest2) == len(ids)
    assert client.n_requests - n_before == 3      # only tickers + submissions (2 pages) again


def test_dry_run_downloads_nothing(project, fake_session):
    cfg = load_config(project)
    manifest, stats = download_corpus(cfg, make_client(cfg, session=fake_session), dry_run=True,
                                      log=lambda *_: None)
    assert stats["downloaded"] == 0 and stats["would_download"] > 0
    assert len(Manifest(cfg["paths"]["manifest"])) == 0
