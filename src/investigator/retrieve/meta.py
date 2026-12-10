"""Chunk metadata for filtering, and query understanding (Step 3.3: temporal and company filters).

Every chunk gets: company ticker, base form, fiscal year and quarter, period end date.
10-Ks and 10-Qs carry their fiscal labels from XBRL (Phase 1). Earnings releases (8-K)
have none, so they inherit the label of the same company's next 10-Q or 10-K filed within
75 days: a release in late February is the Q4 results that the 10-K repeats weeks later.

A query is parsed for companies (names, short names and tickers of the corpus companies)
and periods ("fiscal 2024" -> FY2024, "Q3 FY25" -> FY2025-Q3, "in 2023" -> CY2023).
"""
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from ..process.entities import DEFAULT_ALIASES, PERIOD_PATTERNS, normalize_company, normalize_period

FACTS_SECTION = re.compile(r"fiscal (\d{4}) (FY|Q[1-4])")
SECTION_HINTS = [   # (query words, section pattern): a soft preference, never a filter
    (re.compile(r"\brisks?\b|\bthreats?\b|\buncertaint", re.I), re.compile(r"item 1a|risk factors", re.I)),
    (re.compile(r"\blegal proceedings|\blitigation|\blawsuits?\b", re.I), re.compile(r"item 3\b|legal proceedings|item 1\b.*legal", re.I)),
    (re.compile(r"\bcompetit", re.I), re.compile(r"item 1\b|business|competition", re.I)),
    (re.compile(r"\bcybersecurity\b", re.I), re.compile(r"item 1c|cybersecurity", re.I)),
]


def base_form(form):
    form = (form or "").upper()
    return form[:-2] if form.endswith("/A") else form


class ChunkMeta:
    """Column arrays aligned with a list of chunk ids (the order used by the indexes)."""

    def __init__(self, store, ids=None):
        rows = store.query(
            "SELECT c.chunk_id, c.doc_id, c.kind, c.section, d.ticker, d.form, d.exhibit_type, d.filing_date, "
            "d.period, d.fiscal_year, d.fiscal_period, d.source_type FROM chunks c "
            "JOIN documents d ON d.doc_id = c.doc_id ORDER BY c.chunk_id")
        if ids is not None:
            by_id = {r["chunk_id"]: r for r in rows}
            rows = [by_id[i] for i in ids]
        inferred = infer_8k_fiscal(store)
        self.ids = [r["chunk_id"] for r in rows]
        self.doc_id = np.array([r["doc_id"] for r in rows], dtype=object)
        self.ticker = np.array([r["ticker"] or "" for r in rows], dtype=object)
        self.kind = np.array([r["kind"] or "" for r in rows], dtype=object)
        self.section = np.array([r["section"] or "" for r in rows], dtype=object)
        self.form = np.array([base_form(r["form"]) for r in rows], dtype=object)
        fy, fp, end = [], [], []
        for r in rows:
            y, q, e = r["fiscal_year"], r["fiscal_period"], r["period"]
            if r["source_type"] == "xbrl_companyfacts":
                m = FACTS_SECTION.search(r["section"] or "")
                y, q, e = (int(m[1]), m[2], None) if m else (None, None, None)
            elif not y and r["doc_id"] in inferred:
                y, q, e = inferred[r["doc_id"]]
            fy.append(int(y) if y else 0)
            fp.append(q or "")
            end.append(e or r["filing_date"] or "")
        self.fy, self.fp = np.array(fy), np.array(fp, dtype=object)
        self.period_end = np.array(end, dtype=object)
        self.end_year = np.array([int(e[:4]) if e[:4].isdigit() else 0 for e in end])
        self.end_date = np.array([np.datetime64(e[:10], "D") if re.fullmatch(r"\d{4}-\d{2}-\d{2}", e[:10]) else
                                  np.datetime64("NaT", "D") for e in end], dtype="datetime64[D]")
        self._section_cache = {}

    def __len__(self):
        return len(self.ids)

    def company_mask(self, tickers):
        return np.isin(self.ticker, list(tickers))

    def period_mask(self, periods):
        """Chunks that belong to any of the normalised periods."""
        m = np.zeros(len(self.ids), dtype=bool)
        for p in periods:
            m |= self._one_period(p)
        return m

    def _one_period(self, p):
        if mm := re.fullmatch(r"FY(\d{4})-Q([1-4])", p):
            y, q = int(mm[1]), f"Q{mm[2]}"
            match_q = (self.fp == q) | ((q == "Q4") & (self.fp == "FY"))      # the 10-K reports Q4
            return (self.fy == y) & match_q
        if mm := re.fullmatch(r"FY(\d{4})", p):        # a year means the annual report: 10-K, Q4 release
            return (self.fy == int(mm[1])) & np.isin(self.fp, ["FY", "Q4"])
        if mm := re.fullmatch(r"CY(\d{4})(?:-Q[1-4])?", p):
            return (self.end_year == int(mm[1])) | (self.fy == int(mm[1]))
        if mm := re.search(r"(\d{4}-\d{2}-\d{2})$", p):                        # 3M-ending-..., asof-...
            gap = np.abs((self.end_date - np.datetime64(mm[1], "D")).astype("timedelta64[D]").astype(float))
            return np.nan_to_num(gap, nan=1e9) <= 10
        return np.ones(len(self.ids), dtype=bool)

    def section_mask(self, pattern):
        if pattern.pattern not in self._section_cache:
            self._section_cache[pattern.pattern] = np.array([bool(pattern.search(s)) for s in self.section])
        return self._section_cache[pattern.pattern]


def infer_8k_fiscal(store, max_days=75):
    """{8-K doc_id: (fiscal_year, fiscal_period, period_end)} from the next 10-Q/10-K of the same company."""
    docs = store.query("SELECT doc_id, ticker, form, filing_date, period, fiscal_year, fiscal_period FROM documents "
                       "WHERE filing_date IS NOT NULL ORDER BY filing_date")
    periodic = {}
    for d in docs:
        if base_form(d["form"]) in ("10-K", "10-Q") and d["fiscal_year"]:
            periodic.setdefault(d["ticker"], []).append(d)
    out = {}
    for d in docs:
        if base_form(d["form"]) != "8-K":
            continue
        filed = date.fromisoformat(d["filing_date"])
        for p in periodic.get(d["ticker"], []):
            gap = (date.fromisoformat(p["filing_date"]) - filed).days
            if 0 <= gap <= max_days:
                fp = "Q4" if p["fiscal_period"] in ("FY", None, "") else p["fiscal_period"]
                out[d["doc_id"]] = (p["fiscal_year"], fp, p["period"])
                break
    return out


# ------------------------------------------------------------------ query understanding
@dataclass
class QueryInfo:
    text: str
    tickers: list = field(default_factory=list)
    periods: list = field(default_factory=list)
    section_hints: list = field(default_factory=list)

    def describe(self):
        parts = [f"companies={','.join(self.tickers) or '-'}", f"periods={','.join(self.periods) or '-'}"]
        if self.section_hints:
            parts.append("section hint=" + "/".join(p.pattern for p in self.section_hints))
        return "; ".join(parts)


class CompanyLexicon:
    """Normalised company names, short names and tickers of the corpus companies -> ticker."""

    def __init__(self, store):
        self.names = {}
        for r in store.query("SELECT DISTINCT ticker, company FROM documents WHERE ticker IS NOT NULL AND ticker != ''"):
            t = r["ticker"].upper()
            self.names[t.lower()] = t
            if r["company"]:
                self.names[normalize_company(r["company"])] = t
            for alias in DEFAULT_ALIASES.get(t, []):
                self.names[normalize_company(alias)] = t
        self.names = {k: v for k, v in self.names.items() if len(k) >= 2}
        self.max_words = max((len(k.split()) for k in self.names), default=1)

    def find(self, query):
        words = normalize_company(query).split()
        found, i = [], 0
        while i < len(words):
            for n in range(min(self.max_words, len(words) - i), 0, -1):
                t = self.names.get(" ".join(words[i:i + n]))
                if t:
                    if t not in found:
                        found.append(t)
                    i += n
                    break
            else:
                i += 1
        return found


def find_periods(query):
    """All periods in the query, longest match first, without overlaps ("fiscal 2023 and fiscal 2024")."""
    spans = []
    for rx, _ in PERIOD_PATTERNS:
        for m in rx.finditer(query):
            spans.append((m.start(), m.end()))
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    kept = []
    for s, e in spans:
        if all(e <= a or s >= b for a, b in kept):
            kept.append((s, e))
    out = []
    for s, e in sorted(kept):
        p = normalize_period(query[s:e])
        if p and p not in out:
            out.append(p)
    return out


def parse_query(query, lexicon):
    return QueryInfo(text=query, tickers=lexicon.find(query), periods=find_periods(query),
                     section_hints=[sec for words, sec in SECTION_HINTS if words.search(query)])
