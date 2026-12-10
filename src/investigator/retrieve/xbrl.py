"""Structured look-up of reported figures in the XBRL facts (used by the router, answers and contradictions).

Only facts from filings that are in the corpus are used, and only the period a filing
reports on (not its comparison columns). Fourth quarters are not filed separately (the
10-K reports the full year), so Q4 = full year - Q1 - Q2 - Q3 is derived for flow metrics.
"""
import re
from collections import defaultdict
from datetime import date

from ..process.entities import DEFAULT_ALIASES

METRIC_TAGS = {   # canonical metric (as in entities.METRICS) -> XBRL tags, first found wins
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "net_income": ["NetIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "operating_expenses": ["OperatingExpenses"],
    "rd_expense": ["ResearchAndDevelopmentExpense"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "inventory": ["InventoryNet"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
}
KIND = {"eps_diluted": "eps", "cash": "instant", "inventory": "instant"}
METRIC_NAMES = {"revenue": "revenue", "net_income": "net income", "gross_profit": "gross profit",
                "operating_income": "operating income", "operating_expenses": "operating expenses",
                "rd_expense": "research and development expenses", "eps_diluted": "diluted earnings per share",
                "cash": "cash and cash equivalents", "inventory": "inventories",
                "operating_cash_flow": "operating cash flow", "capex": "capital expenditures",
                "gross_margin": "gross margin"}
ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth"}


def short_name(ticker, fallback=None):
    return (DEFAULT_ALIASES.get(ticker) or [fallback or ticker])[0]


def period_text(period):
    if m := re.fullmatch(r"FY(\d{4})-Q([1-4])", period or ""):
        return f"the {ORDINAL[int(m[2])]} quarter of fiscal {m[1]}"
    if m := re.fullmatch(r"FY(\d{4})", period or ""):
        return f"fiscal {m[1]}"
    return period or "the reported period"


def format_value(val, metric):
    if metric == "gross_margin":
        return f"{val * 100:.1f}%"
    if KIND.get(metric) == "eps":
        return f"${val:.2f}"
    v, sign = abs(val), "-" if val < 0 else ""
    if v >= 1e9:
        return f"{sign}${v / 1e9:.{2 if v < 1e10 else 1}f} billion"
    if v >= 1e6:
        return f"{sign}${v / 1e6:,.0f} million"
    return f"{sign}${v:,.0f}"


def _days(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


class FactBook:
    """{(ticker, metric, period): fact} with period FY2024, FY2024-Q3, ... for corpus filings."""

    def __init__(self, store):
        tags = sorted({t for ts in METRIC_TAGS.values() for t in ts})
        in_corpus = {r["accession"] for r in store.query("SELECT accession FROM documents WHERE accession IS NOT NULL")}
        rows = [r for r in store.query(
            f"SELECT ticker, tag, unit, period_start, period_end, val, accn, fy, fp, form, filed FROM facts "
            f"WHERE taxonomy = 'us-gaap' AND tag IN ({','.join('?' * len(tags))}) AND fy IS NOT NULL",
            tuple(tags)) if r["accn"] in in_corpus]
        latest = defaultdict(str)
        for r in rows:
            latest[(r["accn"], r["tag"])] = max(latest[(r["accn"], r["tag"])], r["period_end"])
        tag_rank = {t: i for ts in METRIC_TAGS.values() for i, t in enumerate(ts)}
        tag_metric = {t: m for m, ts in METRIC_TAGS.items() for t in ts}
        self.facts = {}
        for r in sorted(rows, key=lambda r: (tag_rank[r["tag"]], r["filed"] or "")):
            if r["period_end"] != latest[(r["accn"], r["tag"])]:
                continue
            metric = tag_metric[r["tag"]]
            form = (r["form"] or "").upper()
            if KIND.get(metric) == "instant":
                if r["period_start"]:
                    continue
                period = f"FY{r['fy']}" if form.startswith("10-K") else f"FY{r['fy']}-{r['fp']}"
            else:
                if not r["period_start"]:
                    continue
                d = _days(r["period_start"], r["period_end"])
                if form.startswith("10-K") and 350 <= d <= 380:
                    period = f"FY{r['fy']}"
                elif form.startswith("10-Q") and 80 <= d <= 100 and r["fp"] in ("Q1", "Q2", "Q3"):
                    period = f"FY{r['fy']}-{r['fp']}"
                else:
                    continue
            self.facts.setdefault((r["ticker"], metric, period), dict(r, metric=metric, period=period, derived=False))
        self._derive()
        self.years = defaultdict(set)
        for (t, _, p) in self.facts:
            self.years[t].add(int(p[2:6]))

    def _derive(self):
        """Q4 for flow metrics, and gross margin as a ratio."""
        for (t, m, p), f in list(self.facts.items()):
            if KIND.get(m) is None and re.fullmatch(r"FY\d{4}", p):
                qs = [self.facts.get((t, m, f"{p}-Q{i}")) for i in (1, 2, 3)]
                if all(qs) and (t, m, f"{p}-Q4") not in self.facts:
                    self.facts[(t, m, f"{p}-Q4")] = dict(f, val=f["val"] - sum(q["val"] for q in qs),
                                                         period=f"{p}-Q4", derived=True)
        for (t, m, p), f in list(self.facts.items()):
            if m == "gross_profit" and (t, "revenue", p) in self.facts and self.facts[(t, "revenue", p)]["val"]:
                rev = self.facts[(t, "revenue", p)]
                self.facts[(t, "gross_margin", p)] = dict(f, metric="gross_margin", val=f["val"] / rev["val"],
                                                          unit="ratio", derived=True)

    def get(self, ticker, metric, period):
        return self.facts.get((ticker, metric, period))

    def covers(self, ticker, period):
        """Is this fiscal year inside what the corpus has for the company?"""
        m = re.search(r"(\d{4})", period or "")
        return bool(m) and int(m[1]) in self.years.get(ticker, set())

    def latest_years(self, ticker, n=3):
        return sorted(self.years.get(ticker, set()))[-n:]
