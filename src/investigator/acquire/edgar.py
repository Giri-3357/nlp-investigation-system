"""Polite client for SEC EDGAR (Step 1).

SEC fair-access rules ("Accessing EDGAR Data", sec.gov):
  * declare a User-Agent with a name and a contact email address;
  * stay under 10 requests per second.
This client enforces both: it refuses to start without a real User-Agent and waits
`min_interval_s` between requests. It also backs off on HTTP 429/503.

Endpoints used (all public, no API key):
  * https://www.sec.gov/files/company_tickers.json            ticker -> CIK
  * https://data.sec.gov/submissions/CIK##########.json        filing history
  * https://www.sec.gov/Archives/edgar/data/<cik>/<acc>/<file>  filing documents
  * https://www.sec.gov/Archives/edgar/data/<cik>/<acc>/<accession>-index.htm  exhibit list
  * https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json  XBRL facts
"""
import hashlib
import time

import requests
from bs4 import BeautifulSoup

DATA = "https://data.sec.gov"
WWW = "https://www.sec.gov"
SUBMISSION_FIELDS = ["accessionNumber", "filingDate", "reportDate", "form", "primaryDocument", "items"]


class EdgarError(RuntimeError):
    pass


class EdgarClient:
    def __init__(self, user_agent, min_interval_s=0.15, timeout_s=60, max_retries=3, session=None):
        if not user_agent or "CHANGE ME" in user_agent or "@" not in user_agent:
            raise ValueError(
                "Set sec.user_agent in configs/default.yaml to 'Your Name your.email@domain'. "
                "The SEC requires automated tools to identify themselves."
            )
        if min_interval_s < 0.1:
            raise ValueError("min_interval_s below 0.1 s would exceed the SEC limit of 10 requests/second")
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.n_requests = 0
        self._last_request = 0.0

    # ------------------------------------------------------------------ HTTP
    def get(self, url):
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval_s - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            self.n_requests += 1
            r = self.session.get(url, timeout=self.timeout_s)
            if r.status_code in (429, 503) and attempt < self.max_retries:
                time.sleep(5 * 2 ** attempt)  # back off: 5 s, 10 s, 20 s
                continue
            if r.status_code == 403:
                raise EdgarError(f"403 Forbidden for {url}. Check sec.user_agent (name + email) and your request rate.")
            if r.status_code == 404:
                raise EdgarError(f"404 Not Found: {url}")
            r.raise_for_status()
            return r
        raise EdgarError(f"Gave up after {self.max_retries} retries: {url}")

    # ------------------------------------------------------------- lookups
    def ticker_map(self):
        """{'NVDA': (1045810, 'NVIDIA CORP'), ...} from the SEC's ticker file."""
        data = self.get(f"{WWW}/files/company_tickers.json").json()
        return {row["ticker"].upper(): (int(row["cik_str"]), row["title"]) for row in data.values()}

    def filings(self, cik, filed_from="0000-00-00"):
        """All filings of a company as a list of dicts (recent block + older pages if needed)."""
        sub = self.get(f"{DATA}/submissions/CIK{int(cik):010d}.json").json()
        rows = _columns_to_rows(sub["filings"]["recent"])
        # Older filings live in extra files. Only fetch pages that reach our date range.
        for extra in sub["filings"].get("files", []):
            if extra.get("filingTo", "9999-99-99") >= filed_from:
                rows += _columns_to_rows(self.get(f"{DATA}/submissions/{extra['name']}").json())
        return sub.get("name", ""), rows

    def exhibits(self, cik, accession, prefix="EX-99"):
        """[(exhibit_type, filename), ...] for exhibits whose type starts with `prefix`."""
        acc = accession.replace("-", "")
        url = f"{WWW}/Archives/edgar/data/{int(cik)}/{acc}/{accession}-index.htm"
        soup = BeautifulSoup(self.get(url).text, "lxml")
        rows = soup.select("table.tableFile tr") or soup.find_all("tr")
        found = []
        for tr in rows:
            cells = tr.find_all("td")
            if len(cells) < 4:
                continue
            doc_type = cells[3].get_text(strip=True).upper()
            link = cells[2].find("a")
            if link and doc_type.startswith(prefix.upper()):
                # Link text is the file name, sometimes followed by "iXBRL".
                filename = link.get_text(" ", strip=True).split()[0]
                found.append((doc_type, filename))
        return found

    # ------------------------------------------------------------ download
    def download(self, url, dest):
        """Save raw bytes untouched. Returns (sha256, size)."""
        body = self.get(url).content
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        return hashlib.sha256(body).hexdigest(), len(body)


def archive_url(cik, accession, filename):
    return f"{WWW}/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{filename}"


def companyfacts_url(cik):
    return f"{DATA}/api/xbrl/companyfacts/CIK{int(cik):010d}.json"


def _columns_to_rows(block):
    """EDGAR stores filings column-wise ({'form': [...], 'filingDate': [...]}); turn them into rows."""
    n = len(block.get("accessionNumber", []))
    cols = {k: block.get(k) or [""] * n for k in SUBMISSION_FIELDS}
    return [{k: cols[k][i] for k in SUBMISSION_FIELDS} for i in range(n)]


def base_form(form):
    return form[:-2] if form.endswith("/A") else form


def select_filings(rows, forms, filed_from, filed_to, include_amendments=True, eightk_items=None):
    """Keep filings of the wanted forms, inside the date range, and (for 8-K) with the wanted items."""
    wanted_items = set(eightk_items or [])
    out = []
    for r in rows:
        form = r["form"]
        if base_form(form) not in forms:
            continue
        if form.endswith("/A") and not include_amendments:
            continue
        if not (filed_from <= r["filingDate"] <= filed_to):
            continue
        if base_form(form) == "8-K" and wanted_items:
            items = {i.strip() for i in (r.get("items") or "").split(",") if i.strip()}
            if not items & wanted_items:
                continue
        out.append(r)
    return out
