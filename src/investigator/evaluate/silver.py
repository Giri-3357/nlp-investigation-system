"""Silver-standard retrieval queries generated from XBRL facts (Step 3 evaluation).

Hand-labelling relevance for hundreds of queries is not feasible, so the ground truth is
built from what the companies themselves reported:

  question  "What was NVIDIA's total revenue in fiscal 2024?"   (template, varied wording)
  answer    us-gaap:Revenues = 60,922,000,000 USD, 10-K for FY2024
  relevant  every NVIDIA chunk that contains that figure in a format filings use:
            60,922,000,000 / 60,922 (in millions) / 60,922,000 (in thousands) / $60.9 billion

Why it is a fair test: the query never contains the number, so a method only scores by
finding text that states it. Known biases, to write in the report: the questions are
factual look-ups of headline metrics (no multi-hop or opinion questions), and a chunk that
states the number in an unusual format counts as irrelevant. Hand-written questions with
pooled relevance labels (Step 8) complement this set.
"""
import random
import re
from collections import defaultdict
from datetime import date

from ..process.entities import DEFAULT_ALIASES

METRICS = {   # XBRL tag -> (how people ask, kind)
    "Revenues": (["total revenue", "revenue", "net revenue"], "flow"),
    "RevenueFromContractWithCustomerExcludingAssessedTax": (["total revenue", "revenue", "net sales"], "flow"),
    "NetIncomeLoss": (["net income", "net income (loss)", "bottom-line profit"], "flow"),
    "GrossProfit": (["gross profit", "gross margin in dollars"], "flow"),
    "OperatingIncomeLoss": (["operating income", "income from operations"], "flow"),
    "ResearchAndDevelopmentExpense": (["research and development expenses", "R&D spending", "R&D expense"], "flow"),
    "EarningsPerShareDiluted": (["diluted earnings per share", "diluted EPS"], "eps"),
    "CashAndCashEquivalentsAtCarryingValue": (["cash and cash equivalents"], "instant"),
    "InventoryNet": (["inventories", "inventory"], "instant"),
}
ANNUAL = ["What was {co}'s {m} in fiscal {fy}?", "How much {m} did {co} report for fiscal year {fy}?",
          "{co} {m} FY{fy}", "Tell me {co}'s {m} for fiscal {fy}."]
QUARTER = ["What was {co}'s {m} in the {ordinal} quarter of fiscal {fy}?", "{co} {m} Q{q} FY{fy}",
           "How much {m} did {co} report in Q{q} of fiscal {fy}?"]
INSTANT = ["How much {m} did {co} have at the end of fiscal {fy}?", "{co} {m} at the end of FY{fy}"]
ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth"}
NUMBER = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s*billion)?", re.I)


def short_name(ticker, company):
    return (DEFAULT_ALIASES.get(ticker) or [company])[0]


def _days(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def number_keys(text):
    """Normalised numbers in a text: '60,922' -> '60922', '$60.9 billion' -> '60.9b', '11.93' -> '11.93'.

    Integers of up to 4 digits written without a thousands separator ("2024", "1934") are years
    or counts, not amounts, so they get a 'plain:' key that no value matches.
    """
    keys = set()
    for m in NUMBER.finditer(text):
        raw, dec, billion = m.group(1), m.group(2) or "", m.group(3)
        whole = raw.replace(",", "")
        if not dec and not billion and "," not in raw and len(whole) <= 4:
            keys.add("plain:" + whole)
            continue
        keys.add(whole + dec + ("b" if billion else ""))
    return keys


def value_keys(val, kind):
    """Formats in which a filing may print an XBRL value; only distinctive ones (enough digits)."""
    v = abs(float(val))
    if kind == "eps":
        s = f"{v:.2f}"
        return {s} if len(s.replace(".", "").lstrip("0")) >= 3 else set()
    keys = set()
    for divisor in (1, 1e3, 1e6):
        scaled = v / divisor
        if abs(scaled - round(scaled)) < 1e-6 and len(str(int(round(scaled)))) >= 4:
            keys.add(str(int(round(scaled))))
    if v >= 1e9:
        for digits in (1, 2):
            s = f"{v / 1e9:.{digits}f}"
            if len(s.replace(".", "")) >= 3:
                keys.add(s + "b")
    return keys


def candidate_facts(store):
    """Current-period facts (not comparatives) of the headline metrics, one per (company, metric, period)."""
    rows = store.query(
        f"SELECT ticker, tag, unit, period_start, period_end, val, accn, fy, fp, form, filed FROM facts "
        f"WHERE taxonomy = 'us-gaap' AND tag IN ({','.join('?' * len(METRICS))}) AND fy IS NOT NULL "
        f"AND (form LIKE '10-K%' OR form LIKE '10-Q%')", tuple(METRICS))
    in_corpus = {r["accession"] for r in store.query("SELECT accession FROM documents WHERE accession IS NOT NULL")}
    rows = [r for r in rows if r["accn"] in in_corpus]          # companyfacts go back to 2009; keep our filings
    latest = defaultdict(str)
    for r in rows:
        latest[(r["accn"], r["tag"])] = max(latest[(r["accn"], r["tag"])], r["period_end"])
    out = {}
    for r in rows:
        if r["period_end"] != latest[(r["accn"], r["tag"])]:
            continue                                            # a comparative from an earlier period
        kind = METRICS[r["tag"]][1]
        if kind == "instant":
            if r["period_start"] or not r["form"].startswith("10-K"):
                continue
            scope = "instant"
        else:
            if not r["period_start"]:
                continue
            d = _days(r["period_start"], r["period_end"])
            if r["form"].startswith("10-K") and 350 <= d <= 380 and r["fp"] == "FY":
                scope = "annual"
            elif r["form"].startswith("10-Q") and 80 <= d <= 100 and r["fp"] in ("Q1", "Q2", "Q3"):
                scope = "quarter"
            else:
                continue
        metric = "revenue" if r["tag"].startswith("Revenue") else r["tag"]
        out.setdefault((r["ticker"], metric, scope, r["fy"], r["fp"]), dict(r, kind=kind, scope=scope))
    return list(out.values())


def generate(store, n_annual=150, n_quarter=100, n_instant=50, seed=13, log=print):
    """Silver queries: [{qid, query, ticker, period, tag, value, relevant: set(chunk_id)}]."""
    rng = random.Random(seed)
    companies = {r["ticker"]: r["company"] for r in store.query("SELECT DISTINCT ticker, company FROM documents")}
    facts = candidate_facts(store)
    by_scope = defaultdict(list)
    for f in facts:
        by_scope[f["scope"]].append(f)
    chosen = []
    for scope, n in (("annual", n_annual), ("quarter", n_quarter), ("instant", n_instant)):
        pool = sorted(by_scope[scope], key=lambda f: (f["ticker"], f["tag"], f["fy"], f["fp"]))
        rng.shuffle(pool)
        chosen += pool                                          # taken in order until each quota is filled

    # number index per company: normalised number -> chunk ids containing it
    wanted = {f["ticker"] for f in chosen}
    index = defaultdict(lambda: defaultdict(set))
    for r in store.query("SELECT c.chunk_id, c.body, d.ticker FROM chunks c JOIN documents d ON d.doc_id = c.doc_id"):
        if r["ticker"] in wanted:
            for key in number_keys(r["body"]):
                index[r["ticker"]][key].add(r["chunk_id"])

    queries, dropped, per_scope = [], defaultdict(int), defaultdict(int)
    limits = {"annual": n_annual, "quarter": n_quarter, "instant": n_instant}
    for f in chosen:
        if per_scope[f["scope"]] >= limits[f["scope"]]:
            continue
        keys = value_keys(f["val"], f["kind"])
        relevant = set().union(*(index[f["ticker"]].get(k, set()) for k in keys)) if keys else set()
        if not relevant:
            dropped["no relevant chunk" if keys else "value not distinctive"] += 1
            continue
        co = short_name(f["ticker"], companies.get(f["ticker"], f["ticker"]))
        m = rng.choice(METRICS[f["tag"]][0])
        if f["scope"] == "quarter":
            q = int(f["fp"][1])
            text = rng.choice(QUARTER).format(co=co, m=m, fy=f["fy"], q=q, ordinal=ORDINAL[q])
            period = f"FY{f['fy']}-Q{q}"
        else:
            text = rng.choice(INSTANT if f["scope"] == "instant" else ANNUAL).format(co=co, m=m, fy=f["fy"])
            period = f"FY{f['fy']}"
        per_scope[f["scope"]] += 1
        queries.append({"qid": f"S{len(queries) + 1:03d}", "query": text, "ticker": f["ticker"], "scope": f["scope"],
                        "period": period, "tag": f["tag"], "value": f["val"], "value_keys": sorted(keys),
                        "relevant": relevant})
    log(f"Silver queries: {len(queries)} ({dict(per_scope)}); skipped: {dict(dropped)}")
    return queries
