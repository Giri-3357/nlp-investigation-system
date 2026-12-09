"""Shared test fixtures: a temporary project and a fake SEC server (no network needed)."""
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIXTURES = Path(__file__).parent / "fixtures"

CIK = 1234567
ACC_10K = "0001234567-24-000012"
ACC_10Q = "0001234567-24-000030"
ACC_8K = "0001234567-24-000011"
ACC_8K_OTHER = "0001234567-24-000020"
ACC_10KA = "0001234567-24-000025"
ACC_OLD_10K = "0001234567-21-000004"


class FakeResponse:
    def __init__(self, status_code, content):
        self.status_code = status_code
        self.content = content if isinstance(content, bytes) else content.encode()
        self.text = self.content.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    """Answers EDGAR URLs from a dict; records every URL requested."""

    def __init__(self, routes):
        self.routes = routes
        self.headers = {}
        self.requested = []

    def get(self, url, timeout=None):
        self.requested.append(url)
        if url in self.routes:
            return FakeResponse(200, self.routes[url])
        return FakeResponse(404, "not found")


def _cols(rows):
    keys = ["accessionNumber", "filingDate", "reportDate", "form", "primaryDocument", "items"]
    return {k: [r[i] for r in rows] for i, k in enumerate(keys)}


def edgar_routes():
    tenk_html = (FIXTURES / "sample_10k.html").read_text(encoding="utf-8")
    recent = _cols([
        (ACC_10K, "2024-02-21", "2023-12-31", "10-K", "acme-20231231.htm", ""),
        (ACC_8K, "2024-02-21", "2024-02-21", "8-K", "acme-8k.htm", "2.02,9.01"),
        (ACC_8K_OTHER, "2024-03-15", "2024-03-14", "8-K", "acme-8k-ceo.htm", "5.02"),   # not earnings
        (ACC_10KA, "2024-04-01", "2023-12-31", "10-K/A", "acme-10ka.htm", ""),
        (ACC_10Q, "2024-05-01", "2024-03-31", "10-Q", "acme-20240331.htm", ""),
        ("0001234567-24-000040", "2024-05-02", "", "4", "form4.xml", ""),                 # insider form
    ])
    older = _cols([
        (ACC_OLD_10K, "2021-02-20", "2020-12-31", "10-K", "acme-20201231.htm", ""),
        ("0001234567-19-000003", "2019-02-20", "2018-12-31", "10-K", "acme-20181231.htm", ""),  # too old
    ])
    base = f"https://www.sec.gov/Archives/edgar/data/{CIK}"
    index_8k = """<html><body><table class="tableFile" summary="Document Format Files">
      <tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
      <tr><td>1</td><td>8-K</td><td><a href="/ix?doc=/Archives/x/acme-8k.htm">acme-8k.htm</a> iXBRL</td><td>8-K</td><td>30000</td></tr>
      <tr><td>2</td><td>PRESS RELEASE</td><td><a href="/Archives/x/acme-ex991.htm">acme-ex991.htm</a></td><td>EX-99.1</td><td>90000</td></tr>
      <tr><td>3</td><td>CFO COMMENTARY</td><td><a href="/Archives/x/acme-ex992.htm">acme-ex992.htm</a></td><td>EX-99.2</td><td>40000</td></tr>
      <tr><td>4</td><td></td><td><a href="/Archives/x/logo.jpg">logo.jpg</a></td><td>GRAPHIC</td><td>5000</td></tr>
    </table></body></html>"""
    press = ("<html><body><p>ACME REPORTS FOURTH QUARTER AND FISCAL 2023 RESULTS</p>"
             "<p>Record quarterly revenue of $7.1 billion, up 22% from a year ago. Fiscal 2023 revenue was "
             "$26.97 billion. GAAP earnings per diluted share for the year were $1.74.</p></body></html>")
    return {
        "https://www.sec.gov/files/company_tickers.json": json.dumps(
            {"0": {"cik_str": CIK, "ticker": "ACME", "title": "Acme Corp"}}),
        f"https://data.sec.gov/submissions/CIK{CIK:010d}.json": json.dumps({
            "name": "ACME CORP",
            "filings": {"recent": recent, "files": [
                {"name": "CIK0001234567-submissions-001.json", "filingFrom": "2015-01-01", "filingTo": "2021-03-01"},
                {"name": "CIK0001234567-submissions-002.json", "filingFrom": "2005-01-01", "filingTo": "2014-12-31"},
            ]}}),
        "https://data.sec.gov/submissions/CIK0001234567-submissions-001.json": json.dumps(older),
        f"{base}/{ACC_10K.replace('-', '')}/acme-20231231.htm": tenk_html,
        f"{base}/{ACC_10KA.replace('-', '')}/acme-10ka.htm": tenk_html.replace("$26.9 billion", "$27.0 billion"),
        f"{base}/{ACC_10Q.replace('-', '')}/acme-20240331.htm":
            "<html><body><p>PART I</p><p>Item 2. Management's Discussion and Analysis</p>"
            "<p>Revenue for the first quarter of fiscal 2024 was $7.19 billion, up 18% from a year ago. "
            "Data center revenue was $4.3 billion.</p></body></html>",
        f"{base}/{ACC_OLD_10K.replace('-', '')}/acme-20201231.htm": tenk_html.replace("fiscal 2023", "fiscal 2020"),
        f"{base}/{ACC_8K.replace('-', '')}/{ACC_8K}-index.htm": index_8k,
        f"{base}/{ACC_8K.replace('-', '')}/acme-ex991.htm": press,
        f"{base}/{ACC_8K.replace('-', '')}/acme-ex992.htm": "<html><body><p>CFO commentary: gross margin was 56.9%.</p></body></html>",
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{CIK:010d}.json":
            (FIXTURES / "companyfacts_sample.json").read_text(encoding="utf-8"),
    }


@pytest.fixture
def project(tmp_path):
    """A temporary project folder with its own config (real User-Agent, one ticker, fast rate)."""
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg["sec"]["user_agent"] = "Test Student test.student@example.edu"
    cfg["sec"]["min_interval_s"] = 0.1
    cfg["corpus"]["tickers"] = ["ACME"]
    cfg["chunking"]["target_tokens"] = 80
    cfg["chunking"]["overlap_tokens"] = 16
    cfg["chunking"]["min_tokens"] = 10
    (tmp_path / "configs").mkdir()
    path = tmp_path / "configs" / "test.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture
def fake_session():
    return FakeSession(edgar_routes())


@pytest.fixture
def fixtures_dir():
    return FIXTURES


@pytest.fixture
def copy_fixture(tmp_path):
    def _copy(name):
        dest = tmp_path / name
        shutil.copy(FIXTURES / name, dest)
        return dest
    return _copy
